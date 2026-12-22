#!/usr/bin/env python3
"""Hybrid-D controller experiment: low-jitter, low-wobble, ADAD-responsive upgrade
to Hybrid-C on the exact same exp_harness.py benchmark (same seeds, trajectories,
and unmodified robust_score).

Key structural upgrades over Hybrid-C:
  1. Soft speed gate (v_db) on SMC velocity feedforward:
       gv = v^2 / (v^2 + v_db^2)
     Stops alpha-beta velocity noise from leaking into mouse output on
     stationary targets (which drove Hybrid-C's +50% stationary chatter).
  2. Innovation-adaptive beta (beta_hi, r0_v) + reversal boost (rev_boost):
     Keeps ultra-quiet beta (~0.003) on stationary/constant-velocity targets,
     but rapidly adapts velocity when the target reverses direction (ADAD /
     sine_wave, where Hybrid-C regressed +62%).
  3. IMM softmax delay-bank blending (j_tau):
     Replaces hard integer switching among D={0,1,2,3} with smooth
     softmax(-J / tau) blending so fractional plant delays are represented
     continuously with zero switching jumps.
  4. Residual decay (res_decay) + missed-frame velocity coast decay:
     Prevents sub-pixel residual accumulator from firing spurious 1px ticks
     during steady hold, and damps velocity cleanly across detection dropouts.

Usage:
  python3 bench/closedloop/experiment_hybrid_d.py --gens 60 --pop 16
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
from exp_harness import (Obs, ReferenceController, run_episode, evaluate,  # noqa: E402
                         robust_score, full_report, format_report,
                         TRAIN_SEEDS, TEST_SEEDS, TRAJ_LIST)
from experiment_hybrid_c import HybridCController, summary_of  # noqa: E402
from sim import emit_mouse_delta  # noqa: E402
from opt_cmaes2 import CMAES  # noqa: E402

RESULTS = os.path.join(HERE, "experiment_hybrid_d_results.json")
HYBRID_C_RESULTS = os.path.join(HERE, "experiment_hybrid_c_results.json")
RING = 8
BANK = (0, 1, 2, 3)


class _AxisPair:
    __slots__ = ("px", "py", "vx", "vy", "J", "fresh", "n")

    def __init__(self):
        self.px = self.py = self.vx = self.vy = 0.0
        self.J = 0.0
        self.fresh = False
        self.n = 0


class HybridDController:
    def __init__(self, params=None):
        p = dict(DEFAULTS)
        if params:
            p.update(params)
        self.p = p
        self.cands = BANK
        a1, a2 = p["a1"], p["a2"]
        b1, b2 = p["b1"], p["b2"]
        denom_sum = 1.0 + b1 + b2
        if abs(denom_sum) < 1e-12:
            denom_sum = 1e-12
        self.biq_stable = (abs(a2) < 1.0 and a1 + a2 > -1.0 and a1 - a2 < 1.0)
        if self.biq_stable:
            g = (1.0 + a1 + a2) / denom_sum
            self.bb0 = g
            self.bb1 = g * b1
            self.bb2 = g * b2
            self.ba1 = a1
            self.ba2 = a2
        self.reset()

    def reset(self):
        self.ring_x = [0.0] * RING
        self.ring_y = [0.0] * RING
        self.head = 0
        self.res_x = self.res_y = 0.0
        self.has = False
        self.prev_class = -1
        self.f = [_AxisPair() for _ in self.cands]
        self.sel = 1
        self.s1_x = self.s2_x = 0.0
        self.s1_y = self.s2_y = 0.0
        self.biq_init = False

    def _inflight(self, D):
        D = min(max(D, 0.0), float(RING))
        n = int(D)
        frac = D - n
        sx = sy = 0.0
        for k in range(1, n + 1):
            i = (self.head - k) % RING
            sx += self.ring_x[i]
            sy += self.ring_y[i]
        if frac > 0.0 and n < RING:
            i = (self.head - n - 1) % RING
            sx += frac * self.ring_x[i]
            sy += frac * self.ring_y[i]
        return sx, sy

    def _biquad_x(self, y):
        ef = self.bb0 * y + self.s1_x
        self.s1_x = self.bb1 * y - self.ba1 * ef + self.s2_x
        self.s2_x = self.bb2 * y - self.ba2 * ef
        return ef

    def _biquad_y(self, y):
        ef = self.bb0 * y + self.s1_y
        self.s1_y = self.bb1 * y - self.ba1 * ef + self.s2_y
        self.s2_y = self.bb2 * y - self.ba2 * ef
        return ef

    def _init_biquad(self, ex, ey):
        self.s2_x = (self.bb2 - self.ba2) * ex
        self.s1_x = (self.bb1 - self.ba1) * ex + self.s2_x
        self.s2_y = (self.bb2 - self.ba2) * ey
        self.s1_y = (self.bb1 - self.ba1) * ey + self.s2_y
        self.biq_init = True

    def step(self, obs: Obs):
        P = self.p
        a, b = P["alpha"], P["beta"]
        valid = obs.valid
        class_changed = (valid and self.prev_class >= 0
                         and obs.target_class != self.prev_class)
        if valid:
            self.prev_class = obs.target_class

        if valid and not self.has:
            zx = obs.det_x - obs.screen_cx
            zy = obs.det_y - obs.screen_cy
            for D, f in zip(self.cands, self.f):
                ix, iy = self._inflight(D)
                f.px, f.py = zx - ix, zy - iy
                f.vx = f.vy = 0.0
                f.J = 0.0
                f.fresh = True
                f.n = 1
            self.has = True
        elif self.has:
            use_meas = valid and not class_changed
            if use_meas:
                zx = obs.det_x - obs.screen_cx
                zy = obs.det_y - obs.screen_cy
            coast_decay = P["coast_decay"]
            for D, f in zip(self.cands, self.f):
                f.px += f.vx
                f.py += f.vy
                if not use_meas:
                    if not valid:
                        f.vx *= coast_decay
                        f.vy *= coast_decay
                    continue
                ix, iy = self._inflight(D)
                rx = zx - ix - f.px
                ry = zy - iy - f.py
                r2 = rx * rx + ry * ry
                f.J = P["j_lam"] * f.J + (1.0 - P["j_lam"]) * min(r2, 400.0)
                f.n += 1
                if f.fresh:
                    f.vx += P["v_init"] * rx
                    f.vy += P["v_init"] * ry
                    f.px += rx
                    f.py += ry
                    f.fresh = False
                    continue
                if r2 > P["reinit_gate"] ** 2:
                    f.px += rx
                    f.py += ry
                    f.vx = f.vy = 0.0
                    f.fresh = True
                    f.n = 1
                    continue
                n = f.n
                if P["sched"] > 0.5 and n > 0:
                    a_n = 2.0 * (2 * n - 1) / (n * (n + 1.0))
                    b_n = 6.0 / (n * (n + 1.0))
                    aa = max(a, a_n)
                    bb = max(b, b_n)
                else:
                    aa = a
                    bb = b
                # Innovation-adaptive alpha
                if P["alpha_hi"] > 0.0:
                    r0_sq = P["r0"] * P["r0"]
                    t = r2 / (r2 + r0_sq)
                    aa = aa + (P["alpha_hi"] - aa) * t
                # Innovation-adaptive beta + reversal maneuver boost
                if P["beta_hi"] > 0.0:
                    r0v_sq = P["r0_v"] * P["r0_v"]
                    tv = r2 / (r2 + r0v_sq)
                    # Boost velocity adaptation when innovation opposes current velocity
                    dot = rx * f.vx + ry * f.vy
                    if dot < 0.0:
                        tv = min(1.0, tv * (1.0 + P["rev_boost"]))
                    bb = bb + (P["beta_hi"] - bb) * tv
                f.px += aa * rx
                f.py += aa * ry
                f.vx += bb * rx
                f.vy += bb * ry
            if use_meas and P["j_tau"] <= 0.0:
                best = min(range(len(self.f)), key=lambda i: self.f[i].J)
                if best != self.sel and self.f[best].J < (1.0 - P["hyst"]) * self.f[self.sel].J:
                    self.sel = best

        if not self.has:
            self._push(0.0, 0.0)
            return 0, 0

        # IMM softmax delay-bank blending vs hard switching
        lead = P["lead"]
        j_tau = P["j_tau"]
        if j_tau > 0.0:
            min_J = min(f.J for f in self.f)
            inv_tau = 1.0 / j_tau
            ws = [math.exp(-min(40.0, (f.J - min_J) * inv_tau)) for f in self.f]
            w_sum = sum(ws)
            ex = ey = vx = vy = 0.0
            for w, D, f in zip(ws, self.cands, self.f):
                wn = w / w_sum
                H = D + lead
                ex += wn * (f.px + H * f.vx)
                ey += wn * (f.py + H * f.vy)
                vx += wn * f.vx
                vy += wn * f.vy
        else:
            f = self.f[self.sel]
            D = self.cands[self.sel]
            H = D + lead
            vx, vy = f.vx, f.vy
            ex = f.px + H * f.vx
            ey = f.py + H * f.vy

        # Biquad phase correction (optional when w_biq > 0)
        w_biq = P["w_biq"]
        if self.biq_stable and w_biq > 0.0:
            if not self.biq_init:
                self._init_biquad(ex, ey)
                ebx, eby = ex, ey
            else:
                ebx = self._biquad_x(ex)
                eby = self._biquad_y(ey)
            ex_blend = w_biq * ebx + (1.0 - w_biq) * ex
            ey_blend = w_biq * eby + (1.0 - w_biq) * ey
        else:
            ex_blend = ex
            ey_blend = ey

        # Soft deadzone on error
        g = 1.0
        if P["db"] > 0.0:
            e2 = ex_blend * ex_blend + ey_blend * ey_blend
            g = e2 / (e2 + P["db"] * P["db"])

        # Soft speed gate on feedforward velocity (stops stationary chatter)
        gv = 1.0
        if P["v_db"] > 0.0:
            v2 = vx * vx + vy * vy
            gv = v2 / (v2 + P["v_db"] * P["v_db"])

        kp = P["kp"]
        geq = P["geq"]
        ux = kp * g * ex_blend + (1.0 - kp) * geq * gv * vx
        uy = kp * g * ey_blend + (1.0 - kp) * geq * gv * vy

        # Vector slew limit
        m = math.sqrt(ux * ux + uy * uy)
        if m > P["max_step"]:
            s = P["max_step"] / m
            ux *= s
            uy *= s

        # Residual decay before emit (prevents tiny noise accumulation into 1px ticks)
        res_decay = P["res_decay"]
        self.res_x *= res_decay
        self.res_y *= res_decay

        dx, self.res_x = emit_mouse_delta(ux, self.res_x)
        dy, self.res_y = emit_mouse_delta(uy, self.res_y)

        for ff in self.f:
            ff.px -= dx
            ff.py -= dy
        self._push(float(dx), float(dy))
        return dx, dy

    def _push(self, dx, dy):
        self.ring_x[self.head] = dx
        self.ring_y[self.head] = dy
        self.head = (self.head + 1) % RING


DEFAULTS = dict(
    alpha=0.110, beta=0.003, v_init=0.545,
    alpha_hi=0.459, r0=9.216,
    beta_hi=0.12, r0_v=5.0, rev_boost=1.0,
    reinit_gate=25.86, j_lam=0.706, hyst=0.213, j_tau=1.5,
    b1=1.878, b2=0.968, a1=1.300, a2=0.961, w_biq=0.067,
    kp=0.412, lead=0.832, max_step=26.5, db=1.228, v_db=0.35,
    geq=0.453, sched=1.0, coast_decay=0.95, res_decay=0.95,
)

SPACE = [
    ("alpha",       0.03,  0.60, 0.110),
    ("beta",        0.001, 0.15, 0.004),
    ("v_init",      0.0,   1.0,  0.545),
    ("alpha_hi",    0.05,  1.0,  0.459),
    ("r0",          0.5,   15.0, 9.216),
    ("beta_hi",     0.001, 0.50, 0.10),
    ("r0_v",        0.5,   15.0, 4.5),
    ("rev_boost",   0.0,   4.0,  1.0),
    ("reinit_gate", 6.0,   35.0, 25.86),
    ("j_lam",       0.5,   0.98, 0.706),
    ("j_tau",       0.05,  20.0, 1.5),
    ("b1",          0.0,   2.0,  1.878),
    ("b2",          0.0,   1.9,  0.968),
    ("a1",          0.0,   2.0,  1.300),
    ("a2",          0.0,   0.99, 0.961),
    ("w_biq",       0.0,   0.5,  0.05),
    ("kp",          0.1,   1.5,  0.412),
    ("lead",       -0.5,   2.0,  0.832),
    ("max_step",    6.0,   45.0, 26.5),
    ("db",          0.0,   6.0,  1.228),
    ("v_db",        0.0,   2.5,  0.35),
    ("geq",         0.0,   2.0,  0.453),
    ("coast_decay", 0.5,   1.0,  0.95),
    ("res_decay",   0.5,   1.0,  0.95),
]


def _sig(z):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


def decode(z):
    d = dict(DEFAULTS)
    d.update({n: lo + _sig(zi) * (hi - lo) for (n, lo, hi, _), zi in zip(SPACE, z)})
    return d


def encode(d):
    out = []
    for n, lo, hi, init in SPACE:
        x = d.get(n, init)
        q = min(1 - 1e-6, max(1e-6, (x - lo) / (hi - lo)))
        out.append(math.log(q / (1 - q)))
    return np.array(out)


class _FactoryD:
    def __init__(self, params):
        self.params = params

    def __call__(self):
        return HybridDController(self.params)


class _FactoryC:
    def __init__(self, params):
        self.params = params

    def __call__(self):
        return HybridCController(self.params)


def _fitness_unmodified(z):
    params = decode(z)
    sc, _ = robust_score(_FactoryD(params), TRAIN_SEEDS)
    return sc if math.isfinite(sc) else 1e9


def _fitness_lowjitter(z):
    """Unmodified robust_score + explicit small smoothness penalty on cmd_reversal & osc."""
    params = decode(z)
    sc, evs = robust_score(_FactoryD(params), TRAIN_SEEDS)
    if not math.isfinite(sc):
        return 1e9
    rev = sum(evs[d]["avg_cmd_reversal_pct"] for d in evs) / 3.0
    osc = sum(evs[d]["avg_osc_pct"] for d in evs) / 3.0
    return sc + 0.005 * rev + 0.01 * osc


def optimise(fitness_fn, gens, popsize, sigma0, seed=1, x0=None, label="hybrid_d"):
    np.random.seed(seed)
    z0 = encode(x0 or {})
    es = CMAES(z0, sigma0=sigma0, popsize=popsize)
    best, best_z = float("inf"), z0
    ncpu = min(mp.cpu_count(), 8)
    with mp.Pool(ncpu) as pool:
        f0 = pool.map(fitness_fn, [z0])[0]
        best = f0
        print(f"[{label}] init fitness {f0:.4f}", flush=True)
        for g in range(gens):
            t0 = time.time()
            sols = es.ask()
            fits = pool.map(fitness_fn, sols)
            es.tell(sols, fits)
            i = int(np.argmin(fits))
            if fits[i] < best:
                best, best_z = fits[i], sols[i].copy()
            if g % 5 == 0 or g == gens - 1:
                print(f"[{label}] gen {g:3d} min {fits[i]:.4f} best {best:.4f} "
                      f"sigma {es.sigma:.3f} ({time.time() - t0:.1f}s)", flush=True)
    return best, decode(best_z)


def print_comparison(name, make_fn):
    rep = full_report(make_fn)
    rs_tr, _ = robust_score(make_fn, TRAIN_SEEDS)
    rs_te, _ = robust_score(make_fn, TEST_SEEDS)
    s = summary_of(rep, {"train": rs_tr, "test": rs_te})
    print(f"\n=== {name} ===")
    print(f"  robust_score       : train={rs_tr:.4f}  test={rs_te:.4f}")
    print(f"  test_avg_mae d0/1/2: {s['test_avg_mae'][0]:.3f} / {s['test_avg_mae'][1]:.3f} / {s['test_avg_mae'][2]:.3f}")
    print(f"  sine_wave MAE d0/1/2: {s['per_traj_mae'][0]['sine_wave']:.3f} / {s['per_traj_mae'][1]['sine_wave']:.3f} / {s['per_traj_mae'][2]['sine_wave']:.3f}")
    print(f"  stationary MAE d0/1/2: {s['per_traj_mae'][0]['stationary']:.3f} / {s['per_traj_mae'][1]['stationary']:.3f} / {s['per_traj_mae'][2]['stationary']:.3f}")
    print(f"  step_overshoot px  : {s['step_overshoot_px'][0]:.2f} / {s['step_overshoot_px'][1]:.2f} / {s['step_overshoot_px'][2]:.2f}")
    print(f"  step_settle frames : {s['step_settle_frames'][0]:.1f} / {s['step_settle_frames'][1]:.1f} / {s['step_settle_frames'][2]:.1f}")
    print(f"  stationary_activity: {s['stationary_cmd_activity'][0]:.3f} / {s['stationary_cmd_activity'][1]:.3f} / {s['stationary_cmd_activity'][2]:.3f}")
    print(f"  cmd_reversal_pct   : {s['cmd_reversal_pct'][0]:.1f}% / {s['cmd_reversal_pct'][1]:.1f}% / {s['cmd_reversal_pct'][2]:.1f}%")
    print(f"  avg_osc_pct        : {s['avg_osc_pct'][0]:.1f}% / {s['avg_osc_pct'][1]:.1f}% / {s['avg_osc_pct'][2]:.1f}%")
    return s, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=45)
    ap.add_argument("--pop", type=int, default=16)
    args = ap.parse_args()

    t_start = time.time()
    with open(HYBRID_C_RESULTS) as fh:
        hc_data = json.load(fh)
    hc_params = hc_data["params"]

    print("--- Step 1: Baseline Hybrid-C & Quick Feature Ablation (no re-tuning) ---", flush=True)
    hc_sum, _ = print_comparison("Hybrid-C (Current Production)", _FactoryC(hc_params))

    # Build Hybrid-D starting from exact Hybrid-C params + individual features
    base_d = dict(DEFAULTS)
    base_d.update(hc_params)
    base_d.update(beta_hi=0.0, rev_boost=0.0, j_tau=0.0, v_db=0.0, coast_decay=1.0, res_decay=1.0)

    quick_tests = [
        ("+v_db=0.35 (speed gate)",            dict(v_db=0.35)),
        ("+res_decay=0.85",                    dict(res_decay=0.85)),
        ("+IMM softmax j_tau=2.0",             dict(j_tau=2.0)),
        ("+adaptive beta_hi=0.08,r0_v=4,rev=1", dict(beta_hi=0.08, r0_v=4.0, rev_boost=1.0)),
        ("+all4 (before CMA-ES)",              dict(v_db=0.35, res_decay=0.90, j_tau=2.0,
                                                    beta_hi=0.08, r0_v=4.0, rev_boost=1.0,
                                                    coast_decay=0.95)),
    ]
    for nm, ov in quick_tests:
        p = dict(base_d)
        p.update(ov)
        sc_te, evs = robust_score(_FactoryD(p), TEST_SEEDS)
        print(f"  [ablation {nm:38s}] test_score={sc_te:.4f} "
              f"mae_d0={evs[0]['avg_mae']:.3f} sine_d0={evs[0]['per_traj']['sine_wave']['mae']:.3f} "
              f"stat_act={evs[0]['stationary_cmd_activity']:.3f} rev={evs[0]['avg_cmd_reversal_pct']:.1f}%",
              flush=True)

    print("\n--- Step 2: CMA-ES Optimization (Unmodified robust_score) ---", flush=True)
    seed_d = dict(base_d)
    seed_d.update(v_db=0.35, res_decay=0.95, j_tau=2.0, beta_hi=0.08, r0_v=4.0, rev_boost=1.0, coast_decay=0.95)
    _, params_std = optimise(_fitness_unmodified, args.gens, args.pop, 0.45, seed=1, x0=seed_d, label="hybrid_d_std")
    hd_std_sum, hd_std_rep = print_comparison("Hybrid-D (CMA-ES: unmodified robust_score)", _FactoryD(params_std))

    print("\n--- Step 3: CMA-ES Optimization (Low-Jitter smoothness objective) ---", flush=True)
    _, params_smooth = optimise(_fitness_lowjitter, args.gens, args.pop, 0.45, seed=2, x0=seed_d, label="hybrid_d_smooth")
    hd_sm_sum, hd_sm_rep = print_comparison("Hybrid-D-Smooth (CMA-ES: robust_score + rev/osc penalty)", _FactoryD(params_smooth))

    out = {
        "name": "experiment_hybrid_d",
        "hybrid_c_summary": hc_sum,
        "hybrid_d_std": {"params": params_std, "summary": hd_std_sum},
        "hybrid_d_smooth": {"params": params_smooth, "summary": hd_sm_sum},
        "wall_clock_s": time.time() - t_start,
    }
    with open(RESULTS, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"\nSaved results to {RESULTS} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
