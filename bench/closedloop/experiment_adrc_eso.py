#!/usr/bin/env python3
"""Experiment: Smith Delay Bank + Nonlinear ADRC (3rd-order ESO + fal/fhan).

Active Disturbance Rejection Control (ADRC) adapted to delayed discrete-time
aim tracking:
  1. 4-hypothesis Smith delay bank (D in {0, 1, 2, 3}) with ego-compensated
     measurement y = z - inflight(D).
  2. 3rd-order discrete Extended State Observer (ESO) per delay hypothesis:
       z1: filtered target position in commanded frame
       z2: target velocity
       z3: target acceleration / lumped disturbance (captures ADAD curvature
           and sharp reversals directly without waiting for slow beta!)
     Observer innovation uses Han's nonlinear fal(e, alpha, delta) so small
     white detector noise (|e| < delta) gets gentle linear gain while sudden
     jumps / reversals (|e| > delta) converge rapidly.
  3. 2-DOF Nonlinear Control Law:
       - Predicted error with velocity + damped acceleration lookahead:
           e_pred = z1 + H * z2 + 0.5 * k_acc * H^2 * z3
       - Han's nonlinear feedback u_fb = kp_lo * fal_quiet + kp_hi * PTOS_far
         plus optional fhan-style velocity braking to suppress overshoot.
       - Direct velocity + acceleration disturbance feedforward cancellation.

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
    Obs, evaluate, robust_score, format_report,
    TRAIN_SEEDS, TEST_SEEDS,
)
from opt_cmaes2 import CMAES  # noqa: E402

RESULTS = os.path.join(HERE, "experiment_adrc_eso_results.json")
RING = 8
BANK = (0, 1, 2, 3)

SPEC = [
    ("w0",          0.08, 0.75),   # ESO bandwidth parameter (poles at 1 - w0)
    ("eso_alpha1",  0.35, 1.00),   # fal exponent for velocity channel
    ("eso_alpha2",  0.25, 1.00),   # fal exponent for accel/disturbance channel
    ("eso_delta",   0.50, 12.0),   # fal linear-zone threshold (px)
    ("z3_decay",    0.30, 0.98),   # damping on acceleration state z3
    ("j_lam",       0.40, 0.95),   # delay bank EMA decay
    ("hyst",        0.02, 0.45),   # delay bank hysteresis
    ("kp_lo",       0.15, 0.75),   # near-target feedback gain
    ("kp_hi",       0.55, 1.05),   # far-target PTOS/fal acquisition gain
    ("db",          0.20, 4.00),   # soft deadzone radius (px)
    ("r_acq",       4.0,  28.0),   # fast-acquisition radius (px)
    ("lead",        0.0,  1.80),   # extra prediction horizon (frames)
    ("k_acc",       0.0,  1.00),   # acceleration lookahead weight
    ("k_ff_v",      0.0,  0.95),   # velocity disturbance cancellation gain
    ("k_ff_a",      0.0,  0.80),   # acceleration disturbance cancellation gain
    ("v_db",        0.0,  1.50),   # soft speed gate on FF (quiets stationary)
    ("max_step",    18.0, 45.0),   # per-frame vector clamp (px)
    ("res_decay",   0.85, 1.00),   # residual carry decay
    ("reinit_gate", 14.0, 45.0),   # innovation jump gate (px)
]

DEFAULTS = {
    "w0": 0.24,
    "eso_alpha1": 0.75,
    "eso_alpha2": 0.60,
    "eso_delta": 3.5,
    "z3_decay": 0.72,
    "j_lam": 0.72,
    "hyst": 0.20,
    "kp_lo": 0.36,
    "kp_hi": 0.92,
    "db": 1.3,
    "r_acq": 10.0,
    "lead": 0.75,
    "k_acc": 0.30,
    "k_ff_v": 0.30,
    "k_ff_a": 0.15,
    "v_db": 0.35,
    "max_step": 32.0,
    "res_decay": 0.95,
    "reinit_gate": 25.0,
}


def fal(e: float, alpha: float, delta: float) -> float:
    """Han's nonlinear fal(e, alpha, delta) function (continuous at |e|=delta)."""
    ae = abs(e)
    if ae <= delta:
        return e / (delta ** (1.0 - alpha))
    return math.copysign(ae ** alpha, e)


def fal_boost(e: float, alpha: float, delta: float) -> float:
    """Super-linear variant: gentle linear gain inside delta, stronger outside
    (inverse of standard sub-linear fal, ideal for noise rejection + fast step)."""
    ae = abs(e)
    if ae <= delta:
        return e
    # Smoothly grow beyond delta with exponent 1/alpha > 1? No, cap with ratio:
    # Using classic fal normalized at delta so small errors are attenuated:
    # For alpha in (0, 1], |e| < delta -> linear slope = 1; |e| > delta -> sublinear.
    return fal(e, alpha, delta) * (delta ** (1.0 - alpha))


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


class _EsoHyp:
    __slots__ = ("z1x", "z2x", "z3x", "z1y", "z2y", "z3y", "J", "fresh", "n")

    def __init__(self):
        self.z1x = self.z2x = self.z3x = 0.0
        self.z1y = self.z2y = self.z3y = 0.0
        self.J = 0.0
        self.fresh = True
        self.n = 0


class AdrcEsoController:
    def __init__(self, params=None):
        p = dict(DEFAULTS)
        if params:
            p.update(params)
        self.p = p
        # Discrete 3rd-order ESO gains placing all 3 observer poles at (1 - w0):
        # Characteristic polynomial (z - (1 - w0))^3 = z^3 - 3(1-w0)z^2 + 3(1-w0)^2 z - (1-w0)^3
        w = p["w0"]
        self.b1 = 3.0 * w
        self.b2 = 3.0 * w * w
        self.b3 = w * w * w
        self.reset()

    def reset(self):
        self.ring_x = [0.0] * RING
        self.ring_y = [0.0] * RING
        self.head = 0
        self.res_x = 0.0
        self.res_y = 0.0
        self.has = False
        self.prev_class = -1
        self.hyps = [_EsoHyp() for _ in BANK]
        self.sel = 1

    def _inflight(self, D: int):
        sx = sy = 0.0
        for k in range(1, D + 1):
            i = (self.head - k) % RING
            sx += self.ring_x[i]
            sy += self.ring_y[i]
        return sx, sy

    def _push(self, dx: float, dy: float):
        self.ring_x[self.head] = dx
        self.ring_y[self.head] = dy
        self.head = (self.head + 1) % RING

    def _predict(self, h: _EsoHyp):
        zd = self.p["z3_decay"]
        h.z1x += h.z2x + 0.5 * h.z3x
        h.z2x += h.z3x
        h.z3x *= zd
        h.z1y += h.z2y + 0.5 * h.z3y
        h.z2y += h.z3y
        h.z3y *= zd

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
                    self._predict(h)
            self.res_x = 0.0
            self.res_y = 0.0
            self._push(0.0, 0.0)
            return 0, 0

        zx = obs.det_x - obs.screen_cx
        zy = obs.det_y - obs.screen_cy

        if not self.has:
            for D, h in zip(BANK, self.hyps):
                ix, iy = self._inflight(D)
                h.z1x = zx - ix
                h.z1y = zy - iy
                h.z2x = h.z3x = 0.0
                h.z2y = h.z3y = 0.0
                h.J = 0.0
                h.fresh = True
                h.n = 1
            self.sel = 1
            self.has = True
        else:
            for h in self.hyps:
                self._predict(h)

            if not class_changed:
                j_lam = P["j_lam"]
                rg2 = P["reinit_gate"] * P["reinit_gate"]
                a1 = P["eso_alpha1"]
                a2 = P["eso_alpha2"]
                delta = P["eso_delta"]
                b1, b2, b3 = self.b1, self.b2, self.b3

                for D, h in zip(BANK, self.hyps):
                    ix, iy = self._inflight(D)
                    yx = zx - ix
                    yy = zy - iy
                    rx = yx - h.z1x
                    ry = yy - h.z1y
                    r2 = rx * rx + ry * ry
                    h.J = j_lam * h.J + (1.0 - j_lam) * min(r2, 400.0)
                    h.n += 1

                    if h.fresh:
                        h.z2x += 0.55 * rx
                        h.z2y += 0.55 * ry
                        h.z1x += rx
                        h.z1y += ry
                        h.fresh = False
                        continue

                    if r2 > rg2:
                        h.z1x = yx
                        h.z1y = yy
                        h.z2x = h.z3x = 0.0
                        h.z2y = h.z3y = 0.0
                        h.fresh = True
                        h.n = 1
                        continue

                    # Growing-memory startup floor for position/velocity channels
                    fn = float(h.n)
                    g1 = max(b1, 2.0 * (2.0 * fn - 1.0) / (fn * (fn + 1.0)))
                    g2 = max(b2, 6.0 / (fn * (fn + 1.0)))

                    # Radial nonlinear scaling (preserves 2D direction, avoids axis coupling)
                    rmag = math.sqrt(r2)
                    if rmag > 1e-9:
                        # Smoothly ramp ESO gains when innovation exceeds noise floor delta:
                        # inside delta -> gentle gain; outside delta -> fal-boosted convergence
                        t_hi = (rmag * rmag) / (rmag * rmag + delta * delta)
                        s1 = (1.0 - 0.5 * (1.0 - a1) * (1.0 - t_hi))
                        s2 = (a2 + (1.0 - a2) * t_hi)
                        # Clamp total position gain < 0.95 for stability
                        k1 = min(0.95, g1 * (1.0 + (1.0 - a1) * t_hi))
                        k2 = g2 * s1
                        k3 = b3 * s2
                    else:
                        k1, k2, k3 = g1, g2, b3

                    h.z1x += k1 * rx
                    h.z2x += k2 * rx
                    h.z3x += k3 * rx
                    h.z1y += k1 * ry
                    h.z2y += k2 * ry
                    h.z3y += k3 * ry

                best = min(range(len(BANK)), key=lambda i: self.hyps[i].J)
                if (best != self.sel
                        and self.hyps[best].J < (1.0 - P["hyst"]) * self.hyps[self.sel].J):
                    self.sel = best

        h = self.hyps[self.sel]
        D = BANK[self.sel]
        H = float(D) + P["lead"]
        ka = P["k_acc"]
        ex = h.z1x + H * h.z2x + 0.5 * ka * H * H * h.z3x
        ey = h.z1y + H * h.z2y + 0.5 * ka * H * H * h.z3y

        # 2-DOF PTOS nonlinear gain curve
        r2 = ex * ex + ey * ey
        db = P["db"]
        g_lo = r2 / (r2 + db * db) if db > 0.0 else 1.0
        r4 = r2 * r2
        ra = P["r_acq"]
        g_hi = r4 / (r4 + ra ** 4)
        kp_lo = P["kp_lo"]
        kp_hi = max(kp_lo, P["kp_hi"])
        kp_eff = kp_lo * g_lo + (kp_hi - kp_lo) * g_hi

        # Soft speed gate on disturbance feedforward; scale velocity FF by
        # (1 - kp_eff) so PTOS high-gain acquisition never double-counts v.
        v2 = h.z2x * h.z2x + h.z2y * h.z2y
        vdb = P["v_db"]
        gv = v2 / (v2 + vdb * vdb) if vdb > 0.0 else 1.0
        one_minus_kp = max(0.0, 1.0 - kp_eff)

        ux = kp_eff * ex + gv * (one_minus_kp * P["k_ff_v"] * h.z2x + P["k_ff_a"] * h.z3x)
        uy = kp_eff * ey + gv * (one_minus_kp * P["k_ff_v"] * h.z2y + P["k_ff_a"] * h.z3y)

        ms = P["max_step"]
        mag = math.hypot(ux, uy)
        if mag > ms:
            s = ms / mag
            ux *= s
            uy *= s

        dx, self.res_x = emit_leaky(ux, self.res_x, P["res_decay"])
        dy, self.res_y = emit_leaky(uy, self.res_y, P["res_decay"])
        for hh in self.hyps:
            hh.z1x -= dx
            hh.z1y -= dy
        self._push(float(dx), float(dy))
        return dx, dy


def _vec_to_params(vec):
    return {name: float(np.clip(v, lo, hi)) for (name, lo, hi), v in zip(SPEC, vec)}


def _eval_worker(args):
    vec, mode = args
    p = _vec_to_params(vec)
    rs, evs = robust_score(lambda: AdrcEsoController(p), TRAIN_SEEDS)
    if mode == "balanced":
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
    rs_tr, _ = robust_score(lambda: AdrcEsoController(p), TRAIN_SEEDS)
    rs_te, evs = robust_score(lambda: AdrcEsoController(p), TEST_SEEDS)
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
    print("=== Optimizing Smith + Nonlinear ADRC (3rd-order ESO + PTOS) [balanced] ===", flush=True)
    p_bal, _ = run_opt(args.gens, args.pop, "balanced", seed=42)
    res_bal = summarize(p_bal)

    print("=== Optimizing Smith + Nonlinear ADRC (3rd-order ESO + PTOS) [robust] ===", flush=True)
    p_rs, _ = run_opt(args.gens, args.pop, "robust", seed=137)
    res_rs = summarize(p_rs)

    out = {
        "name": "adrc_eso",
        "wall_clock_s": time.time() - t0,
        "balanced": res_bal,
        "robust": res_rs,
    }
    with open(RESULTS, "w") as f:
        json.dump(out, f, indent=2)

    for tag, r in [("ADRC+ESO (balanced)", res_bal), ("ADRC+ESO (robust)", res_rs)]:
        print(f"\n=== {tag} | test robust_score = {r['robust_score']['test']:.4f} ===")
        for d in ("0", "1", "2"):
            print(format_report(f"  delay {d}", r["test"][d]))
            ev = r["test"][d]
            print(f"    stat_activity={ev['stationary_cmd_activity']:.3f} rise={ev['step_rise_frames']:.1f}f")


if __name__ == "__main__":
    main()
