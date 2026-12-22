#!/usr/bin/env python3
"""Experiment: Smith Delay Bank + 2-DOF PTOS + 3-Model IMM Kalman Filter.

Breaks the linear bandwidth-vs-noise / speed-vs-overshoot trade-off via:
  1. 4-hypothesis Smith delay bank (D in {0, 1, 2, 3}) with ego-compensated
     measurements y = z - inflight(D).
  2. 3-Model Interacting Multiple Model (IMM) filter per delay hypothesis:
       - Mode 0: Stationary (v = 0, tiny Q) -> ultra-quiet steady hold
       - Mode 1: Constant Velocity (moderate Q) -> clean strafe tracking
       - Mode 2: Maneuvering / Reversal (high Q) -> fast ADAD / step adaptation
     Exact scalar covariance Kalman update + Bayesian likelihood weighting
     (r^2 / S_m), so white noise stays in Mode 0 while real reversals trigger
     Mode 2 in 2-3 frames.
  3. 2-DOF PTOS (Proximate Time-Optimal Servo) nonlinear gain curve:
       kp(r) = kp_lo * r^2/(r^2 + db^2) + (kp_hi - kp_lo) * r^4/(r^4 + r_acq^4)
     Delivers near-deadbeat fast acquisition for large errors (high SNR) and
     smooth low-bandwidth braking near the target (zero overshoot, low wobble).
  4. Mode-gated velocity feedforward: u_ff = k_ff * (1 - w_stat * mu_0) * v_hat,
     suppressing velocity noise leakage on stationary targets with zero phase
     lag on moving targets.

Evaluated on the exact shared exp_harness.py benchmark (TRAIN_SEEDS for CMA-ES,
held-out TEST_SEEDS for final comparison against Hybrid-C).
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_harness import (  # noqa: E402
    Obs, evaluate, robust_score, full_report, format_report,
    TRAIN_SEEDS, TEST_SEEDS, TRAJ_LIST,
)
from opt_cmaes2 import CMAES  # noqa: E402

RESULTS = os.path.join(HERE, "experiment_ptos_imm_results.json")
RING = 8
BANK = (0, 1, 2, 3)

# Parameter bounds: (lo, hi)
SPEC = [
    ("r_meas",      1.0,  25.0),   # measurement variance R (px^2)
    ("q_stat",      0.001, 0.5),   # mode 0 (stationary) pos process variance
    ("q_cv",        0.005, 1.5),   # mode 1 (CV) vel process variance
    ("q_man",       0.5,  30.0),   # mode 2 (maneuver) vel process variance
    ("p_stay0",     0.70, 0.995),  # Markov stay prob for stationary
    ("p_stay1",     0.70, 0.995),  # Markov stay prob for CV
    ("p_stay2",     0.40, 0.96),   # Markov stay prob for maneuver
    ("j_lam",       0.40, 0.95),   # delay bank EMA decay
    ("hyst",        0.02, 0.45),   # delay bank switch hysteresis
    ("kp_lo",       0.15, 0.70),   # near-target tracking gain
    ("kp_hi",       0.55, 1.05),   # far-target PTOS acquisition gain
    ("db",          0.20, 4.00),   # soft deadzone radius (px)
    ("r_acq",       4.0,  28.0),   # PTOS fast-acquisition onset radius (px)
    ("lead",        0.0,  1.80),   # extra velocity prediction horizon (frames)
    ("k_ff",        0.0,  0.95),   # velocity feedforward gain
    ("w_stat",      0.0,  1.00),   # stationary-mode suppression on FF
    ("max_step",    18.0, 45.0),   # per-frame vector clamp (px)
    ("res_decay",   0.85, 1.00),   # residual carry decay
    ("reinit_gate", 14.0, 45.0),   # innovation jump gate (px)
]

DEFAULTS = {
    "r_meas": 6.0,
    "q_stat": 0.03,
    "q_cv": 0.08,
    "q_man": 6.0,
    "p_stay0": 0.94,
    "p_stay1": 0.94,
    "p_stay2": 0.75,
    "j_lam": 0.72,
    "hyst": 0.20,
    "kp_lo": 0.36,
    "kp_hi": 0.92,
    "db": 1.3,
    "r_acq": 10.0,
    "lead": 0.75,
    "k_ff": 0.30,
    "w_stat": 0.85,
    "max_step": 32.0,
    "res_decay": 0.95,
    "reinit_gate": 25.0,
}


def emit_leaky(movement: float, residual: float, decay: float):
    carried = residual * decay
    if movement * carried < 0.0:
        carried = 0.0
    val = movement + carried
    e = int(math.trunc(val))
    if e > 127:
        return 127, min(256.0, val - 127.0)
    if e < -127:
        return -127, max(-256.0, val + 127.0)
    return e, val - float(e)


class _ImmBankHyp:
    __slots__ = (
        "px", "py", "vx", "vy",
        "p00", "p01", "p11",
        "mu", "J", "fresh",
    )

    def __init__(self):
        self.px = [0.0, 0.0, 0.0]
        self.py = [0.0, 0.0, 0.0]
        self.vx = [0.0, 0.0, 0.0]
        self.vy = [0.0, 0.0, 0.0]
        self.p00 = [10.0, 10.0, 10.0]
        self.p01 = [0.0, 0.0, 0.0]
        self.p11 = [0.0, 4.0, 16.0]
        self.mu = [0.4, 0.4, 0.2]
        self.J = 0.0
        self.fresh = True


class PtOsImmController:
    def __init__(self, params=None):
        p = dict(DEFAULTS)
        if params:
            p.update(params)
        self.p = p
        # 3x3 Markov transition matrix Pi[i][j] = P(mode j at k | mode i at k-1)
        s0, s1, s2 = p["p_stay0"], p["p_stay1"], p["p_stay2"]
        # From stationary: mostly stay, small prob to CV or maneuver
        # From CV: mostly stay, small prob to stationary or maneuver
        # From maneuver: transition back to CV (0.7) or stationary (0.3)
        self.pi = (
            (s0, (1.0 - s0) * 0.65, (1.0 - s0) * 0.35),
            ((1.0 - s1) * 0.45, s1, (1.0 - s1) * 0.55),
            ((1.0 - s2) * 0.25, (1.0 - s2) * 0.75, s2),
        )
        self.reset()

    def reset(self):
        self.ring_x = [0.0] * RING
        self.ring_y = [0.0] * RING
        self.head = 0
        self.res_x = 0.0
        self.res_y = 0.0
        self.has = False
        self.prev_class = -1
        self.hyps = [_ImmBankHyp() for _ in BANK]
        self.sel = 1

    def _inflight(self, D: int):
        sx = 0.0
        sy = 0.0
        for k in range(1, D + 1):
            i = (self.head - k) % RING
            sx += self.ring_x[i]
            sy += self.ring_y[i]
        return sx, sy

    def _push(self, dx: float, dy: float):
        self.ring_x[self.head] = dx
        self.ring_y[self.head] = dy
        self.head = (self.head + 1) % RING

    def _seed_hyp(self, h: _ImmBankHyp, zx: float, zy: float, D: int):
        ix, iy = self._inflight(D)
        x0 = zx - ix
        y0 = zy - iy
        R = self.p["r_meas"]
        for m in range(3):
            h.px[m] = x0
            h.py[m] = y0
            h.vx[m] = 0.0
            h.vy[m] = 0.0
            h.p00[m] = R
            h.p01[m] = 0.0
            h.p11[m] = 0.0 if m == 0 else (4.0 if m == 1 else 25.0)
        h.mu = [0.20, 0.40, 0.40]
        h.J = 0.0
        h.fresh = True

    def _predict_coast(self, h: _ImmBankHyp):
        q_stat = self.p["q_stat"]
        q_cv = self.p["q_cv"]
        q_man = self.p["q_man"]
        qs = (q_stat, q_cv, q_man)
        for m in range(3):
            if m == 0:
                h.vx[0] = 0.0
                h.vy[0] = 0.0
                h.p00[0] += qs[0]
                h.p01[0] = 0.0
                h.p11[0] = 0.0
            else:
                h.px[m] += h.vx[m]
                h.py[m] += h.vy[m]
                p00, p01, p11 = h.p00[m], h.p01[m], h.p11[m]
                q = qs[m]
                h.p00[m] = p00 + 2.0 * p01 + p11 + 0.25 * q
                h.p01[m] = p01 + p11 + 0.5 * q
                h.p11[m] = p11 + q

    def _imm_step(self, h: _ImmBankHyp, yx: float, yy: float):
        P = self.p
        pi = self.pi
        R = P["r_meas"]
        qs = (P["q_stat"], P["q_cv"], P["q_man"])

        # 1. Mixing probabilities
        mu = h.mu
        c_bar = [
            mu[0] * pi[0][0] + mu[1] * pi[1][0] + mu[2] * pi[2][0],
            mu[0] * pi[0][1] + mu[1] * pi[1][1] + mu[2] * pi[2][1],
            mu[0] * pi[0][2] + mu[1] * pi[1][2] + mu[2] * pi[2][2],
        ]
        # Mixed states & covariances for j in {0, 1, 2}
        mpx = [0.0, 0.0, 0.0]
        mpy = [0.0, 0.0, 0.0]
        mvx = [0.0, 0.0, 0.0]
        mvy = [0.0, 0.0, 0.0]
        mp00 = [0.0, 0.0, 0.0]
        mp01 = [0.0, 0.0, 0.0]
        mp11 = [0.0, 0.0, 0.0]

        for j in range(3):
            cb = c_bar[j]
            if cb < 1e-12:
                mpx[j], mpy[j] = h.px[j], h.py[j]
                mvx[j], mvy[j] = h.vx[j], h.vy[j]
                mp00[j], mp01[j], mp11[j] = h.p00[j], h.p01[j], h.p11[j]
                continue
            inv_cb = 1.0 / cb
            w0 = mu[0] * pi[0][j] * inv_cb
            w1 = mu[1] * pi[1][j] * inv_cb
            w2 = mu[2] * pi[2][j] * inv_cb
            pxj = w0 * h.px[0] + w1 * h.px[1] + w2 * h.px[2]
            pyj = w0 * h.py[0] + w1 * h.py[1] + w2 * h.py[2]
            vxj = w1 * h.vx[1] + w2 * h.vx[2] if j > 0 else 0.0
            vyj = w1 * h.vy[1] + w2 * h.vy[2] if j > 0 else 0.0
            mpx[j], mpy[j], mvx[j], mvy[j] = pxj, pyj, vxj, vyj

            ws = (w0, w1, w2)
            p00 = p01 = p11 = 0.0
            for i in range(3):
                wi = ws[i]
                dpx = h.px[i] - pxj
                dpy = h.py[i] - pyj
                dp2 = 0.5 * (dpx * dpx + dpy * dpy)
                p00 += wi * (h.p00[i] + dp2)
                if j > 0:
                    dvx = h.vx[i] - vxj
                    dvy = h.vy[i] - vyj
                    dv2 = 0.5 * (dvx * dvx + dvy * dvy)
                    dpv = 0.5 * (dpx * dvx + dpy * dvy)
                    p01 += wi * (h.p01[i] + dpv)
                    p11 += wi * (h.p11[i] + dv2)
            mp00[j], mp01[j], mp11[j] = p00, p01, p11

        # 2. Predict & Update each mode
        log_lik = [0.0, 0.0, 0.0]
        r2_blend = 0.0
        for j in range(3):
            if j == 0:
                px_p = mpx[0]
                py_p = mpy[0]
                vx_p = 0.0
                vy_p = 0.0
                p00 = mp00[0] + qs[0]
                p01 = 0.0
                p11 = 0.0
            else:
                px_p = mpx[j] + mvx[j]
                py_p = mpy[j] + mvy[j]
                vx_p = mvx[j]
                vy_p = mvy[j]
                q = qs[j]
                p00 = mp00[j] + 2.0 * mp01[j] + mp11[j] + 0.25 * q
                p01 = mp01[j] + mp11[j] + 0.5 * q
                p11 = mp11[j] + q

            rx = yx - px_p
            ry = yy - py_p
            r2 = rx * rx + ry * ry
            r2_blend += c_bar[j] * r2

            S = p00 + R
            inv_S = 1.0 / max(S, 1e-6)
            # 2D Gaussian log-likelihood (isotropic S): -log(S) - r2/(2*S)
            log_lik[j] = -math.log(max(S, 1e-6)) - 0.5 * r2 * inv_S

            k0 = p00 * inv_S
            k1 = p01 * inv_S

            h.px[j] = px_p + k0 * rx
            h.py[j] = py_p + k0 * ry
            if j > 0:
                h.vx[j] = vx_p + k1 * rx
                h.vy[j] = vy_p + k1 * ry
                # Joseph-safe scalar covariance update
                h.p00[j] = max(1e-4, (1.0 - k0) * p00)
                h.p01[j] = (1.0 - k0) * p01
                h.p11[j] = max(1e-4, p11 - k1 * p01)
            else:
                h.vx[0] = 0.0
                h.vy[0] = 0.0
                h.p00[0] = max(1e-4, (1.0 - k0) * p00)
                h.p01[0] = 0.0
                h.p11[0] = 0.0

        # 3. Mode probability update (numerically stable log-domain)
        m_max = max(log_lik)
        w_raw = [
            c_bar[j] * math.exp(max(-50.0, log_lik[j] - m_max))
            for j in range(3)
        ]
        w_sum = w_raw[0] + w_raw[1] + w_raw[2]
        if w_sum > 1e-18:
            inv_w = 1.0 / w_sum
            h.mu = [w_raw[0] * inv_w, w_raw[1] * inv_w, w_raw[2] * inv_w]
        else:
            h.mu = [0.34, 0.33, 0.33]

        # Delay-bank innovation cost
        j_lam = P["j_lam"]
        h.J = j_lam * h.J + (1.0 - j_lam) * min(r2_blend, 400.0)

        # Jump re-init guard (only on massive step jumps beyond reinit_gate)
        rg = P["reinit_gate"]
        if r2_blend > rg * rg:
            for j in range(3):
                h.px[j] = yx
                h.py[j] = yy
                h.vx[j] = 0.0
                h.vy[j] = 0.0
                h.p00[j] = R
                h.p01[j] = 0.0
                h.p11[j] = 0.0 if j == 0 else (4.0 if j == 1 else 25.0)
            h.mu = [0.15, 0.35, 0.50]

    def step(self, obs: Obs):
        P = self.p
        valid = obs.valid
        class_changed = (
            valid and self.prev_class >= 0 and obs.target_class != self.prev_class
        )
        if valid:
            self.prev_class = obs.target_class

        if not valid:
            if self.has:
                for h in self.hyps:
                    self._predict_coast(h)
            self.res_x = 0.0
            self.res_y = 0.0
            self._push(0.0, 0.0)
            return 0, 0

        zx = obs.det_x - obs.screen_cx
        zy = obs.det_y - obs.screen_cy

        if not self.has:
            for D, h in zip(BANK, self.hyps):
                self._seed_hyp(h, zx, zy, D)
            self.sel = 1
            self.has = True
        else:
            if class_changed:
                for h in self.hyps:
                    self._predict_coast(h)
            else:
                for D, h in zip(BANK, self.hyps):
                    ix, iy = self._inflight(D)
                    yx = zx - ix
                    yy = zy - iy
                    if h.fresh:
                        # Two-point velocity init on second frame
                        dx0 = yx - h.px[1]
                        dy0 = yy - h.py[1]
                        for m in range(3):
                            h.px[m] = yx
                            h.py[m] = yy
                            if m > 0:
                                h.vx[m] = 0.5 * dx0
                                h.vy[m] = 0.5 * dy0
                        h.fresh = False
                    else:
                        self._imm_step(h, yx, yy)

                best = min(range(len(BANK)), key=lambda i: self.hyps[i].J)
                if (best != self.sel
                        and self.hyps[best].J < (1.0 - P["hyst"]) * self.hyps[self.sel].J):
                    self.sel = best

        # Combined IMM estimate from selected delay hypothesis
        h = self.hyps[self.sel]
        mu = h.mu
        px = mu[0] * h.px[0] + mu[1] * h.px[1] + mu[2] * h.px[2]
        py = mu[0] * h.py[0] + mu[1] * h.py[1] + mu[2] * h.py[2]
        vx = mu[1] * h.vx[1] + mu[2] * h.vx[2]
        vy = mu[1] * h.vy[1] + mu[2] * h.vy[2]

        D = BANK[self.sel]
        H = float(D) + P["lead"]
        ex = px + H * vx
        ey = py + H * vy

        # 2-DOF PTOS nonlinear gain curve
        r2 = ex * ex + ey * ey
        db = P["db"]
        g_lo = r2 / (r2 + db * db) if db > 0.0 else 1.0
        r4 = r2 * r2
        ra = P["r_acq"]
        ra4 = ra * ra * ra * ra
        g_hi = r4 / (r4 + ra4)
        kp_lo = P["kp_lo"]
        kp_hi = max(kp_lo, P["kp_hi"])
        kp_eff = kp_lo * g_lo + (kp_hi - kp_lo) * g_hi

        # Mode-gated velocity feedforward
        ff_gain = P["k_ff"] * (1.0 - P["w_stat"] * mu[0])

        ux = kp_eff * ex + ff_gain * vx
        uy = kp_eff * ey + ff_gain * vy

        # Radial max-step clamp
        ms = P["max_step"]
        mag = math.hypot(ux, uy)
        if mag > ms:
            s = ms / mag
            ux *= s
            uy *= s

        dx, self.res_x = emit_leaky(ux, self.res_x, P["res_decay"])
        dy, self.res_y = emit_leaky(uy, self.res_y, P["res_decay"])
        for hh in self.hyps:
            for m in range(3):
                hh.px[m] -= dx
                hh.py[m] -= dy
        self._push(float(dx), float(dy))
        return dx, dy


def _vec_to_params(vec):
    return {name: float(np.clip(v, lo, hi)) for (name, lo, hi), v in zip(SPEC, vec)}


def _eval_worker(args):
    vec, mode = args
    p = _vec_to_params(vec)
    rs, evs = robust_score(lambda: PtOsImmController(p), TRAIN_SEEDS)
    if mode == "balanced":
        # Explicitly push ALL FOUR goals: MAE + fast settle + low overshoot + low wobble
        settle = sum(evs[d]["step_settle_frames"] for d in evs) / 3.0
        osc = sum(evs[d]["avg_osc_pct"] for d in evs) / 3.0
        over = sum(evs[d]["step_overshoot_px"] for d in evs) / 3.0
        chat = sum(evs[d]["stationary_cmd_activity"] for d in evs) / 3.0
        sine = sum(evs[d]["per_traj"]["sine_wave"]["mae"] for d in evs) / 3.0
        return rs + 0.015 * settle + 0.025 * osc + 0.04 * over + 0.4 * chat + 0.05 * sine
    return rs


def run_opt(gens: int, pop: int, mode: str, seed: int = 42):
    x0 = np.array([DEFAULTS[name] for name, _, _ in SPEC], dtype=float)
    lo = np.array([a for _, a, _ in SPEC], dtype=float)
    hi = np.array([b for _, _, b in SPEC], dtype=float)
    # Normalize to [0, 1] for CMA-ES
    np.random.seed(seed)
    u0 = (x0 - lo) / (hi - lo)
    es = CMAES(u0, sigma0=0.18, popsize=pop)
    best_f = 1e9
    best_p = dict(DEFAULTS)
    n_workers = min(pop, os.cpu_count() or 4)
    with mp.Pool(n_workers) as pool:
        for g in range(gens):
            us = es.ask()
            vecs = [lo + np.clip(u, 0.0, 1.0) * (hi - lo) for u in us]
            fits = pool.map(_eval_worker, [(v, mode) for v in vecs])
            es.tell(us, fits)
            gi = int(np.argmin(fits))
            if fits[gi] < best_f:
                best_f = float(fits[gi])
                best_p = _vec_to_params(vecs[gi])
            if (g + 1) % 10 == 0 or g == 0:
                print(f"  [{mode}] gen {g+1:3d}/{gens} best_fit={best_f:.4f}", flush=True)
    return best_p, best_f


def summarize(p):
    rs_tr, _ = robust_score(lambda: PtOsImmController(p), TRAIN_SEEDS)
    rs_te, evs = robust_score(lambda: PtOsImmController(p), TEST_SEEDS)
    return {
        "params": p,
        "robust_score": {"train": rs_tr, "test": rs_te},
        "test": {str(d): evs[d] for d in (0, 1, 2)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=45)
    ap.add_argument("--pop", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    print("=== Optimizing PTOS + 3-Model IMM (balanced 4-goal objective) ===", flush=True)
    p_bal, _ = run_opt(args.gens, args.pop, "balanced", seed=42)
    res_bal = summarize(p_bal)

    print("=== Optimizing PTOS + 3-Model IMM (pure robust_score objective) ===", flush=True)
    p_rs, _ = run_opt(args.gens, args.pop, "robust", seed=137)
    res_rs = summarize(p_rs)

    out = {
        "name": "ptos_imm",
        "wall_clock_s": time.time() - t0,
        "balanced": res_bal,
        "robust": res_rs,
    }
    with open(RESULTS, "w") as f:
        json.dump(out, f, indent=2)

    for tag, r in [("PTOS+IMM (balanced)", res_bal), ("PTOS+IMM (robust)", res_rs)]:
        print(f"\n=== {tag} | test robust_score = {r['robust_score']['test']:.4f} ===")
        for d in ("0", "1", "2"):
            print(format_report(f"  delay {d}", r["test"][d]))
            ev = r["test"][d]
            print(f"    stat_activity={ev['stationary_cmd_activity']:.3f} rise={ev['step_rise_frames']:.1f}f")


if __name__ == "__main__":
    main()
