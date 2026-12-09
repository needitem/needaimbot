#!/usr/bin/env python3
"""Hybrid-C dual-estimator controller experiment.

Combines three independently researched strengths:
  1. Smith predictor alpha-beta (best overall): delay bank, ego-compensated
     measurements, class-flip gating, re-init on outliers.
  2. H-infinity biquad phase-lead (best sine_wave): TDF-II biquad F(q) with
     F(1)=1 and phase lead at the sine frequency, applied to the predicted error.
  3. SMC boundary-layer feedforward (best slow_strafe): geq*vhat equivalent-
     control feedforward treats target velocity as a matched disturbance.

Architecture:
  Smith alpha-beta -> p_hat, v_hat   (position/velocity in commanded frame)
  e_smith = p_hat + H * v_hat        (predicted error at landing)
  e_biq   = biquad(e_smith)           (phase-corrected error via TDF-II)
  e_blend = w_biq * e_biq + (1 - w_biq) * e_smith
  g       = e^2 / (e^2 + db^2)       (soft deadzone)
  u       = kp * g * e_blend + (1 - kp) * (geq * v_hat)   (Smith + SMC FF)
  vector clamp, integer emit with residual carry.

Growing-memory startup (from cascade): a_n=2(2n-1)/(n(n+1)), b_n=6/(n(n+1)),
  used as max(alpha, a_n), max(beta, b_n) for the first N frames after init.

Usage:
  python3 bench/closedloop/experiment_hybrid_c.py              # optimise + report
  python3 bench/closedloop/experiment_hybrid_c.py --eval-only  # re-score saved params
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
from sim import emit_mouse_delta  # noqa: E402
from opt_cmaes2 import CMAES  # noqa: E402

RESULTS = os.path.join(HERE, "experiment_hybrid_c_results.json")
RING = 8
BANK = (0, 1, 2, 3)


# ----------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    # Smith estimator
    alpha=0.174, beta=0.029, v_init=0.370,
    alpha_hi=0.527, r0=6.860,
    reinit_gate=21.287,
    j_lam=0.813, hyst=0.083,
    # Biquad (TDF-II, from H-inf optimal)
    b1=1.873, b2=0.936,
    a1=1.849, a2=0.941,
    # Blend
    w_biq=0.3,
    # Control
    kp=1.044, lead=0.309, max_step=21.346, db=3.213,
    # SMC feedforward
    geq=0.5,
    # Growing-memory startup
    sched=1.0,
)


class _AxisPair:
    """Alpha-beta state for one delay hypothesis (both axes)."""
    __slots__ = ("px", "py", "vx", "vy", "J", "fresh", "n")

    def __init__(self):
        self.px = self.py = self.vx = self.vy = 0.0
        self.J = 0.0
        self.fresh = False
        self.n = 0  # frame count since init (for growing memory)


class HybridCController:
    def __init__(self, params=None):
        p = dict(DEFAULTS)
        if params:
            p.update(params)
        self.p = p
        self.cands = BANK
        # Precompute biquad coefficients with stability check
        a1, a2 = p["a1"], p["a2"]
        b1, b2 = p["b1"], p["b2"]
        # Stability: denominator roots inside unit circle
        # Triangle: a2 < 1, a1+a2 > -1, a1-a2 < 1
        denom_sum = 1.0 + b1 + b2
        if abs(denom_sum) < 1e-12:
            denom_sum = 1e-12
        self.biq_stable = (abs(a2) < 1.0 and a1 + a2 > -1.0 and a1 - a2 < 1.0)
        if self.biq_stable:
            g = (1.0 + a1 + a2) / denom_sum  # F(1) = 1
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
        self.sel = 1  # start on 1-frame delay hypothesis
        # Biquad TDF-II states (per axis)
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
        """TDF-II biquad on x-axis error."""
        ef = self.bb0 * y + self.s1_x
        self.s1_x = self.bb1 * y - self.ba1 * ef + self.s2_x
        self.s2_x = self.bb2 * y - self.ba2 * ef
        return ef

    def _biquad_y(self, y):
        """TDF-II biquad on y-axis error."""
        ef = self.bb0 * y + self.s1_y
        self.s1_y = self.bb1 * y - self.ba1 * ef + self.s2_y
        self.s2_y = self.bb2 * y - self.ba2 * ef
        return ef

    def _init_biquad(self, ex, ey):
        """Initialize biquad to steady state for constant input (F(1)=1)."""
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
            for D, f in zip(self.cands, self.f):
                f.px += f.vx
                f.py += f.vy
                if not use_meas:
                    continue
                ix, iy = self._inflight(D)
                rx = zx - ix - f.px
                ry = zy - iy - f.py
                r2 = rx * rx + ry * ry
                f.J = P["j_lam"] * f.J + (1.0 - P["j_lam"]) * min(r2, 400.0)
                f.n += 1
                if f.fresh:
                    # Two-point velocity init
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
                # Growing-memory startup gains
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
                    rn = math.sqrt(r2) / P["r0"]
                    t = rn * rn / (1.0 + rn * rn)
                    aa = aa + (P["alpha_hi"] - aa) * t
                f.px += aa * rx
                f.py += aa * ry
                f.vx += bb * rx
                f.vy += bb * ry
            if use_meas:
                best = min(range(len(self.f)), key=lambda i: self.f[i].J)
                if best != self.sel and self.f[best].J < (1.0 - P["hyst"]) * self.f[self.sel].J:
                    self.sel = best

        if not self.has:
            self._push(0.0, 0.0)
            return 0, 0

        f = self.f[self.sel]
        D = self.cands[self.sel]
        H = D + P["lead"]
        vx, vy = f.vx, f.vy
        ex = f.px + H * f.vx
        ey = f.py + H * f.vy

        # Biquad phase correction on the predicted error
        if self.biq_stable:
            if not self.biq_init:
                self._init_biquad(ex, ey)
                ebx, eby = ex, ey  # first frame: pass through
            else:
                ebx = self._biquad_x(ex)
                eby = self._biquad_y(ey)
            # Blend: w_biq * biquad + (1-w_biq) * smith
            w = P["w_biq"]
            ex_blend = w * ebx + (1.0 - w) * ex
            ey_blend = w * eby + (1.0 - w) * ey
        else:
            ex_blend = ex
            ey_blend = ey

        # Soft deadzone
        g = 1.0
        if P["db"] > 0.0:
            e2 = ex_blend * ex_blend + ey_blend * ey_blend
            g = e2 / (e2 + P["db"] ** 2)

        # Control: kp * g * e_blend + (1-kp) * geq * v_hat (SMC feedforward)
        kp = P["kp"]
        geq = P["geq"]
        ux = kp * g * ex_blend + (1.0 - kp) * geq * vx
        uy = kp * g * ey_blend + (1.0 - kp) * geq * vy

        # Vector slew limit
        m = math.sqrt(ux * ux + uy * uy)
        if m > P["max_step"]:
            s = P["max_step"] / m
            ux *= s
            uy *= s

        # Integer emit with residual carry
        dx, self.res_x = emit_mouse_delta(ux, self.res_x)
        dy, self.res_y = emit_mouse_delta(uy, self.res_y)

        # Update all filters: our move leaves the commanded frame
        for ff in self.f:
            ff.px -= dx
            ff.py -= dy
        self._push(float(dx), float(dy))
        return dx, dy

    def _push(self, dx, dy):
        self.ring_x[self.head] = dx
        self.ring_y[self.head] = dy
        self.head = (self.head + 1) % RING


# ----------------------------------------------------------------------------
# Parameter space (sigmoid-bounded)
# ----------------------------------------------------------------------------
SPACE = [
    # Smith estimator
    ("alpha",      0.03, 0.95, 0.174),
    ("beta",       0.001, 0.4, 0.029),
    ("v_init",     0.0, 1.0, 0.370),
    ("alpha_hi",   0.05, 1.0, 0.527),
    ("r0",         0.5, 12.0, 6.860),
    ("reinit_gate", 4.0, 30.0, 21.287),
    ("j_lam",      0.5, 0.99, 0.813),
    ("hyst",       0.0, 0.6, 0.083),
    # Biquad coefficients
    ("b1",         0.0, 2.0, 1.873),
    ("b2",         0.0, 1.9, 0.936),
    ("a1",         0.0, 2.0, 1.849),
    ("a2",         0.0, 0.99, 0.941),
    # Blend weight
    ("w_biq",      0.0, 1.0, 0.3),
    # Control
    ("kp",         0.1, 1.5, 1.044),
    ("lead",       -1.0, 2.0, 0.309),
    ("max_step",   4.0, 45.0, 21.346),
    ("db",         0.0, 6.0, 3.213),
    # SMC feedforward
    ("geq",        0.0, 2.0, 0.5),
    # Growing-memory startup
    ("sched",      0.0, 1.0, 1.0),
]


def _sig(z):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


def decode(z):
    return {n: lo + _sig(zi) * (hi - lo) for (n, lo, hi, _), zi in zip(SPACE, z)}


def encode(d):
    out = []
    for n, lo, hi, init in SPACE:
        x = d.get(n, init)
        q = min(1 - 1e-6, max(1e-6, (x - lo) / (hi - lo)))
        out.append(math.log(q / (1 - q)))
    return np.array(out)


class _Factory:
    """Picklable controller factory."""

    def __init__(self, params):
        self.params = params

    def __call__(self):
        return HybridCController(self.params)


def _fitness(z):
    params = decode(z)
    sc, _ = robust_score(_Factory(params), TRAIN_SEEDS)
    return sc if math.isfinite(sc) else 1e9


def optimise(gens, popsize, sigma0, log, seed=0, x0=None):
    np.random.seed(seed)
    z0 = encode(x0 or {})
    es = CMAES(z0, sigma0=sigma0, popsize=popsize)
    best, best_z = float("inf"), z0
    ncpu = min(mp.cpu_count(), 12)
    with mp.Pool(ncpu) as pool:
        f0 = pool.map(_fitness, [z0])[0]
        best = f0
        log(f"[hybrid_c] init score {f0:.4f}")
        for g in range(gens):
            t0 = time.time()
            sols = es.ask()
            fits = pool.map(_fitness, sols)
            es.tell(sols, fits)
            i = int(np.argmin(fits))
            if fits[i] < best:
                best, best_z = fits[i], sols[i].copy()
            log(f"[hybrid_c] gen {g:3d} min {fits[i]:.4f} med {np.median(fits):.4f} "
                f"best {best:.4f} sigma {es.sigma:.3f} ({time.time() - t0:.1f}s)")
    return best, decode(best_z)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def summary_of(rep, rs):
    t = {d: rep[f"test_delay{d}"] for d in (0, 1, 2)}
    return {
        "test_avg_mae": {d: t[d]["avg_mae"] for d in t},
        "test_avg_rms": {d: t[d]["avg_rms"] for d in t},
        "step_overshoot_px": {d: t[d]["step_overshoot_px"] for d in t},
        "step_overshoot_pct": {d: t[d]["step_overshoot_pct"] for d in t},
        "step_settle_frames": {d: t[d]["step_settle_frames"] for d in t},
        "avg_osc_pct": {d: t[d]["avg_osc_pct"] for d in t},
        "cmd_reversal_pct": {d: t[d]["avg_cmd_reversal_pct"] for d in t},
        "stationary_cmd_activity": {d: t[d]["stationary_cmd_activity"] for d in t},
        "per_traj_mae": {d: {k: v["mae"] for k, v in t[d]["per_traj"].items()} for d in t},
        "robust_score": rs,
    }


def trace(make, traj, seed, delay, n=60, start=25):
    ep = run_episode(make(), traj, seed, plant_delay=delay)
    xs = ep.ex[start:start + n]
    cs = ep.cmd_x[start:start + n]
    return " ".join(f"{e:+.1f}" for e in xs), " ".join(str(c) for c in cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--gens", type=int, default=55)
    ap.add_argument("--pop", type=int, default=14)
    args = ap.parse_args()
    logf = open(os.path.join(HERE, "experiment_hybrid_c.log"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t_start = time.time()
    if args.eval_only:
        with open(RESULTS) as fh:
            prev = json.load(fh)
        params = prev["params"]
    else:
        sc, params = optimise(args.gens, args.pop, 0.5, log, seed=1)
        log(f"[hybrid_c] best train robust_score {sc:.4f}")
        log(f"[hybrid_c] best params {json.dumps({k: round(v, 5) for k, v in params.items()})}")

    make = _Factory(params)
    log(f"params {params}")

    ref_rep = full_report(ReferenceController)
    cand_rep = full_report(make)
    rs = {}
    for nm, seeds in (("train", TRAIN_SEEDS), ("test", TEST_SEEDS)):
        rs[nm] = {"reference": robust_score(ReferenceController, seeds)[0],
                  "candidate": robust_score(make, seeds)[0]}
    for k in cand_rep:
        log(format_report(f"reference {k}", ref_rep[k]))
        log(format_report(f"candidate {k}", cand_rep[k]))
    log(f"robust_score {rs}")

    # Ablations (train seeds only)
    abl = {}
    ablation_configs = {
        "full": {},
        "no_biquad_w0": {"w_biq": 0.0},
        "full_biquad_w1": {"w_biq": 1.0},
        "no_smc_ff": {"geq": 0.0},
        "no_growing_memory": {"sched": 0.0},
        "no_deadzone_db0": {"db": 0.0},
        "no_adaptive_alpha": {"alpha_hi": -1.0},
        "lead0": {"lead": 0.0},
        "no_vinit": {"v_init": 0.0},
    }
    for name, over in ablation_configs.items():
        pp = dict(params)
        pp.update(over)
        sc_abl, evs = robust_score(_Factory(pp), TRAIN_SEEDS)
        abl[name] = {"train_robust_score": sc_abl,
                     "train_mae_delay": {d: evs[d]["avg_mae"] for d in evs},
                     "step_overshoot_px_delay": {d: evs[d]["step_overshoot_px"] for d in evs},
                     "stationary_activity_delay0": evs[0]["stationary_cmd_activity"]}
        log(f"ablation {name:28s} score {sc_abl:.4f} mae " +
            " ".join(f"d{d}={evs[d]['avg_mae']:.3f}" for d in evs))

    # Traces
    traces = {}
    for traj in ("step_response", "fast_strafe", "sine_wave"):
        for d in (0, 2):
            for nm, mk in (("reference", ReferenceController), ("candidate", make)):
                e, c = trace(mk, traj, TEST_SEEDS[0], d)
                traces[f"{traj}_d{d}_{nm}"] = {"ex": e, "cmd_x": c}
                log(f"trace {traj} d{d} {nm}\n  ex : {e}\n  cmd: {c}")

    ref_sum = summary_of(ref_rep, {k: rs[k]["reference"] for k in rs})
    cand_sum = summary_of(cand_rep, {k: rs[k]["candidate"] for k in rs})
    pct = {d: 100.0 * (cand_sum["test_avg_mae"][d] - ref_sum["test_avg_mae"][d])
           / ref_sum["test_avg_mae"][d] for d in (0, 1, 2)}

    out = {
        "name": "experiment_hybrid_c",
        "approach": ("Hybrid-C dual-estimator: Smith alpha-beta delay-bank for "
                     "ego-compensated position/velocity estimation + H-inf biquad "
                     "TDF-II phase-lead on predicted error (F(1)=1) for harmonic "
                     "rejection + SMC boundary-layer equivalent-control feedforward "
                     "(geq*vhat). Growing-memory startup from cascade (optimal LS "
                     "gains for first N frames). Control: "
                     "u = kp*g(e)*e_blend + (1-kp)*geq*vhat, vector slew clamp."),
        "params": params,
        "fitness_definition": "exp_harness.robust_score(make_controller, TRAIN_SEEDS) "
                              "unmodified (0.5/0.3/0.2 MAE at delay 0/1/2 + 0.05*mean "
                              "step overshoot px + 0.3*mean stationary cmd activity)",
        "reference": ref_rep,
        "candidate": cand_rep,
        "robust_score": rs,
        "summary": {"reference": ref_sum, "candidate": cand_sum,
                    "test_mae_change_pct": pct},
        "ablations": abl,
        "traces_test_seed_frames25_85": traces,
        "wall_clock_s": time.time() - t_start,
    }
    with open(RESULTS, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    log(f"test MAE change % {pct}  (wrote {RESULTS}, {time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
