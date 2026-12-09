#!/usr/bin/env python3
"""Hybrid-A controller: Enhanced Smith Predictor combining the best elements
from six independently researched controller experiments.

Base: Smith Predictor (experiment_smith.py)
  - 4-hypothesis delay bank (D=0,1,2,3), innovation-based selection with hysteresis
  - Alpha-beta filter in commanded frame with innovation-adaptive alpha
  - Control: u = kp*g(e)*e + (1-kp)*v, g = soft deadzone e^2/(e^2+db^2)

Enhancements:
  1. Growing-memory startup (from experiment_cascade.py)
     After re-init, use optimal least-squares gains a_n, b_n for the first N
     frames, taking max(alpha, a_n) and max(beta, b_n). Converges much faster
     than fixed alpha/beta after track breaks (+316% degradation without it).

  2. Adaptive median prefilter (from experiment_structural.py)
     Before the alpha-beta update, apply speed-dependent median filtering:
       |v| < med_v_lo -> median5 (heavy noise suppression)
       |v| < med_v_hi -> median3
       |v| >= med_v_hi -> passthrough (preserve responsiveness)
     Reduces noise on stationary targets without adding lag on fast strafes.

  3. Acquire/track gain switching (from experiment_structural.py)
     Two parameter sets with hysteresis:
       Acquire mode (|error| > acq_thresh): higher kp, less deadzone
       Track mode   (|error| < acq_thresh - acq_hyst): lower kp, more db
     Prevents oscillation at the boundary via hysteresis.

  4. PI integrator (from experiment_structural.py)
     Leaky integrator accumulating small persistent errors:
       I += ki * error (with anti-windup when slew-limited, i_leak for drift)
     Final: u = kp*g*e + (1-kp)*v + I
     Handles slow systematic biases the proportional path misses.

Run:  python3 bench/closedloop/experiment_hybrid_a.py            (optimise + report)
      python3 bench/closedloop/experiment_hybrid_a.py --eval-only (re-score saved params)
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

RESULTS = os.path.join(HERE, "experiment_hybrid_a_results.json")
RING = 8
BANK = (0, 1, 2, 3)


# ----------------------------------------------------------------------------
# Smith Predictor defaults + enhancement defaults
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    # --- Smith Predictor core (from experiment_smith optimised params) ---
    alpha=0.174, beta=0.029, kp=1.044, lead=0.309, max_step=21.35,
    reinit_gate=21.29, db=3.213, alpha_hi=0.527, r0=6.86, v_init=0.370,
    j_lam=0.813, hyst=0.083,
    # --- Adaptive median prefilter (from structural) ---
    med_v_lo=0.93, med_v_hi=7.61,
    # --- Acquire/track gain switching (from structural) ---
    acq_thresh=25.6, acq_hyst=1.2,
    kp_acq=1.0, db_acq=0.5,
    # --- PI integrator (from structural) ---
    ki=0.013, i_max=1.22, i_leak=1.0,
)


# ----------------------------------------------------------------------------
# Per-axis filter state for one delay hypothesis
# ----------------------------------------------------------------------------
class _AxisPair:
    __slots__ = ("px", "py", "vx", "vy", "J", "fresh", "n")

    def __init__(self):
        self.px = self.py = self.vx = self.vy = 0.0
        self.J = 0.0
        self.fresh = False
        self.n = 0  # growing-memory counter


# ----------------------------------------------------------------------------
# Hybrid-A Controller
# ----------------------------------------------------------------------------
class HybridAController:
    def __init__(self, params=None):
        p = dict(DEFAULTS)
        if params:
            p.update(params)
        self.p = p
        self.cands = BANK
        self.reset()

    def reset(self):
        self.ring_x = [0.0] * RING
        self.ring_y = [0.0] * RING
        self.head = 0
        self.res_x = self.res_y = 0.0
        self.has = False
        self.prev_class = -1
        self.f = [_AxisPair() for _ in self.cands]
        self.sel = 1  # start on the nominal 1-frame hypothesis
        # Adaptive median buffer
        self.mbuf_x = []
        self.mbuf_y = []
        # PI integrator state
        self.i_x = self.i_y = 0.0
        self.sat_prev = False
        # Acquire/track mode
        self.acq = 0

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

    def _adaptive_median(self, raw_x, raw_y, vel_mag):
        """Speed-adaptive median filter: heavy smoothing when slow,
        pass-through when fast."""
        P = self.p
        self.mbuf_x.append(raw_x)
        self.mbuf_y.append(raw_y)
        if len(self.mbuf_x) > 5:
            self.mbuf_x.pop(0)
            self.mbuf_y.pop(0)
        # Select window size based on velocity
        if vel_mag < P["med_v_lo"]:
            w = 5
        elif vel_mag < P["med_v_hi"]:
            w = 3
        else:
            w = 1
        w = min(w, len(self.mbuf_x))
        if w % 2 == 0:
            w -= 1
        if w <= 1:
            return raw_x, raw_y
        sx = sorted(self.mbuf_x[-w:])
        sy = sorted(self.mbuf_y[-w:])
        return sx[w // 2], sy[w // 2]

    def step(self, obs: Obs):
        P = self.p
        a, b = P["alpha"], P["beta"]
        valid = obs.valid
        class_changed = (valid and self.prev_class >= 0
                         and obs.target_class != self.prev_class)
        if valid:
            self.prev_class = obs.target_class

        if valid and not self.has:
            # First valid detection: initialise all hypotheses
            zx = obs.det_x - obs.screen_cx
            zy = obs.det_y - obs.screen_cy
            for D, f in zip(self.cands, self.f):
                ix, iy = self._inflight(D)
                f.px, f.py = zx - ix, zy - iy
                f.vx = f.vy = 0.0
                f.J = 0.0
                f.fresh = True
                f.n = 1  # growing-memory: first sample
            self.has = True
            # Reset adaptive median buffer
            self.mbuf_x = []
            self.mbuf_y = []
            # Reset PI integrator
            self.i_x = self.i_y = 0.0
            self.sat_prev = False
            self.acq = 0
        elif self.has:
            use_meas = valid and not class_changed
            if use_meas:
                zx = obs.det_x - obs.screen_cx
                zy = obs.det_y - obs.screen_cy
                # Apply adaptive median to measurement using selected
                # hypothesis velocity for speed estimate
                f_sel = self.f[self.sel]
                vel_mag = math.sqrt(f_sel.vx ** 2 + f_sel.vy ** 2)
                med_x, med_y = self._adaptive_median(zx, zy, vel_mag)
            for D, f in zip(self.cands, self.f):
                # Predict
                f.px += f.vx
                f.py += f.vy
                if not use_meas:
                    continue
                # Innovate: use median-filtered measurement
                ix, iy = self._inflight(D)
                rx = med_x - ix - f.px
                ry = med_y - iy - f.py
                r2 = rx * rx + ry * ry
                # Update bank innovation metric
                f.J = P["j_lam"] * f.J + (1.0 - P["j_lam"]) * min(r2, 400.0)

                if f.fresh:
                    # Second sample after (re)init: two-point velocity
                    f.vx += P["v_init"] * rx
                    f.vy += P["v_init"] * ry
                    f.px += rx
                    f.py += ry
                    f.fresh = False
                    f.n = min(f.n + 1, 1000)
                    continue
                if r2 > P["reinit_gate"] ** 2:
                    # Step / re-acquisition
                    f.px += rx
                    f.py += ry
                    f.vx = f.vy = 0.0
                    f.fresh = True
                    f.n = 1  # reset growing-memory counter
                    continue

                # Growing-memory startup schedule (from cascade)
                f.n = min(f.n + 1, 1000)
                n = f.n
                a_n = 2.0 * (2 * n - 1) / (n * (n + 1.0))
                b_n = 6.0 / (n * (n + 1.0))

                # Innovation-adaptive alpha
                aa = a
                if P["alpha_hi"] > 0.0:
                    rn = math.sqrt(r2) / P["r0"]
                    t = rn * rn / (1.0 + rn * rn)
                    aa = a + (P["alpha_hi"] - a) * t

                # Take max with growing-memory gains
                aa = max(aa, a_n)
                bb = max(b, b_n)

                f.px += aa * rx
                f.py += aa * ry
                f.vx += bb * rx
                f.vy += bb * ry

            # Bank selection with hysteresis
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
        e_mag = math.sqrt(ex * ex + ey * ey)

        # Acquire/track gain switching with hysteresis
        if self.acq and e_mag < P["acq_thresh"] - P["acq_hyst"]:
            self.acq = 0
        elif not self.acq and e_mag > P["acq_thresh"]:
            self.acq = 1

        if self.acq:
            kp = P["kp_acq"]
            db = P["db_acq"]
        else:
            kp = P["kp"]
            db = P["db"]

        # Soft deadzone
        g = 1.0
        if db > 0.0:
            e2 = ex * ex + ey * ey
            g = e2 / (e2 + db ** 2)

        # Control law
        ux = kp * g * ex + (1.0 - kp) * vx
        uy = kp * g * ey + (1.0 - kp) * vy

        # PI integrator contribution
        P_ki = P["ki"]
        if P_ki > 0.0:
            self.i_x *= P["i_leak"]
            self.i_y *= P["i_leak"]
            # Anti-windup: don't integrate in the direction of the integrator
            # when last output was slew-limited
            if not (self.sat_prev and ex * self.i_x > 0):
                self.i_x += P_ki * ex
            if not (self.sat_prev and ey * self.i_y > 0):
                self.i_y += P_ki * ey
            self.i_x = min(max(self.i_x, -P["i_max"]), P["i_max"])
            self.i_y = min(max(self.i_y, -P["i_max"]), P["i_max"])
            ux += self.i_x
            uy += self.i_y

        # Vector slew clamp
        m = math.sqrt(ux * ux + uy * uy)
        self.sat_prev = m > P["max_step"] and P["max_step"] > 0
        if m > P["max_step"]:
            s = P["max_step"] / m
            ux *= s
            uy *= s

        # Integer emit with sub-pixel carry
        dx, self.res_x = emit_mouse_delta(ux, self.res_x)
        dy, self.res_y = emit_mouse_delta(uy, self.res_y)
        # Update all hypotheses: our own move leaves the commanded frame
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
# No-growing-memory ablation controller
# ----------------------------------------------------------------------------
class _NoGMController(HybridAController):
    """Controller with growing-memory startup disabled (ablation)."""
    def step(self, obs):
        # Set all hypothesis counters to 1000 (steady-state) before each step
        for f in self.f:
            f.n = 1000
        return super().step(obs)


# ----------------------------------------------------------------------------
# Parameter space (sigmoid-bounded, as opt_cmaes2)
# ----------------------------------------------------------------------------
SPACE = [
    # Smith core (12 params)
    ("alpha",      0.03,  0.95,  0.174),
    ("beta",       0.001, 0.4,   0.029),
    ("kp",         0.1,   1.5,   1.044),
    ("lead",       -1.0,  2.0,   0.309),
    ("max_step",   4.0,   45.0,  21.35),
    ("reinit_gate", 4.0,  30.0,  21.29),
    ("db",         0.0,   6.0,   3.213),
    ("alpha_hi",   0.05,  1.0,   0.527),
    ("r0",         0.5,   12.0,  6.86),
    ("v_init",     0.0,   1.0,   0.370),
    ("j_lam",      0.5,   0.99,  0.813),
    ("hyst",       0.0,   0.6,   0.083),
    # Adaptive median (2 params)
    ("med_v_lo",   0.0,   4.0,   0.93),
    ("med_v_hi",   1.0,   12.0,  7.61),
    # Acquire/track gains (4 params)
    ("acq_thresh", 4.0,   40.0,  25.6),
    ("acq_hyst",   0.0,   15.0,  1.2),
    ("kp_acq",     0.3,   1.5,   1.0),
    ("db_acq",     0.0,   4.0,   0.5),
    # PI integrator (3 params)
    ("ki",         0.0,   0.15,  0.013),
    ("i_max",      0.3,   6.0,   1.22),
    ("i_leak",     0.85,  1.0,   1.0),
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
        return HybridAController(self.params)


class _NoGMFactory:
    """Picklable factory for the no-growing-memory ablation."""
    def __init__(self, params):
        self.params = params

    def __call__(self):
        return _NoGMController(self.params)


def _fitness(z):
    params = decode(z)
    sc, _ = robust_score(_Factory(params), TRAIN_SEEDS)
    return sc


def optimise(gens, popsize, sigma0, log_fn, seed=0, x0=None):
    np.random.seed(seed)
    z0 = encode(x0 or {})
    es = CMAES(z0, sigma0=sigma0, popsize=popsize)
    best, best_z = float("inf"), z0.copy()
    ncpu = max(2, mp.cpu_count())
    with mp.Pool(ncpu) as pool:
        f0 = pool.map(_fitness, [z0])[0]
        best = f0
        best_z = z0.copy()
        log_fn(f"init score {f0:.4f} ({len(SPACE)} params, {gens}x{popsize}, {ncpu} workers)")
        for g in range(gens):
            t0 = time.time()
            sols = es.ask()
            fits = pool.map(_fitness, sols)
            es.tell(sols, fits)
            i = int(np.argmin(fits))
            if fits[i] < best:
                best, best_z = fits[i], sols[i].copy()
            log_fn(f"gen {g:3d}/{gens} min {fits[i]:.4f} med {np.median(fits):.4f} "
                   f"best {best:.4f} sigma {es.sigma:.3f} ({time.time() - t0:.1f}s)")
    return best, decode(best_z)


# ----------------------------------------------------------------------------
# Reporting helpers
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
    logf = open(os.path.join(HERE, "experiment_hybrid_a.log"), "a")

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
        # Starting point: Smith's optimised params + enhancement defaults
        x0 = dict(DEFAULTS)
        sc, params = optimise(args.gens, args.pop, 0.5, log, seed=1, x0=x0)
        log(f"best train robust_score {sc:.4f}")
        log(f"params: {params}")

    make = _Factory(params)
    log(f"final params: {params}")

    # Full evaluation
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

    # Ablations (train seeds only, robust_score)
    abl = {}
    abl_cfg = {
        "full": dict(),
        "no_adaptive_median": dict(med_v_lo=0.0, med_v_hi=0.0),
        "no_acq_track": dict(kp_acq=params.get("kp", 1.044),
                             db_acq=params.get("db", 3.213)),
        "no_pi_integrator": dict(ki=0.0),
        "no_softdeadzone_db0": dict(db=0.0, db_acq=0.0),
        "no_adaptive_alpha": dict(alpha_hi=-1.0),
        "lead0": dict(lead=0.0),
        "no_two_point_vinit": dict(v_init=0.0),
    }
    for name, over in abl_cfg.items():
        pp = dict(params)
        if over:
            pp.update(over)
        sc, evs = robust_score(_Factory(pp), TRAIN_SEEDS)
        abl[name] = {"train_robust_score": sc,
                     "train_mae_delay": {d: evs[d]["avg_mae"] for d in evs},
                     "step_overshoot_px_delay": {d: evs[d]["step_overshoot_px"] for d in evs},
                     "stationary_activity_delay0": evs[0]["stationary_cmd_activity"]}
        log(f"ablation {name:28s} score {sc:.4f} mae " +
            " ".join(f"d{d}={evs[d]['avg_mae']:.3f}" for d in evs))

    # Growing-memory ablation (special: needs different controller class)
    sc, evs = robust_score(_NoGMFactory(params), TRAIN_SEEDS)
    abl["no_growing_memory"] = {
        "train_robust_score": sc,
        "train_mae_delay": {d: evs[d]["avg_mae"] for d in evs},
        "step_overshoot_px_delay": {d: evs[d]["step_overshoot_px"] for d in evs},
        "stationary_activity_delay0": evs[0]["stationary_cmd_activity"]}
    log(f"ablation {'no_growing_memory':28s} score {sc:.4f} mae " +
        " ".join(f"d{d}={evs[d]['avg_mae']:.3f}" for d in evs))

    # Sanity traces
    traces = {}
    for traj in ("step_response", "fast_strafe"):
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
        "name": "experiment_hybrid_a",
        "approach": ("Hybrid-A: Enhanced Smith Predictor combining delay bank + "
                     "alpha-beta core with growing-memory startup (from cascade), "
                     "adaptive median prefilter (from structural), acquire/track "
                     "gain switching (from structural), and PI integrator with "
                     "anti-windup (from structural). CMA-ES optimised 21 params "
                     "on robust_score(TRAIN_SEEDS)."),
        "params": params,
        "enhancements": {
            "growing_memory": "a_n=2(2n-1)/(n(n+1)), b_n=6/(n(n+1)), take max with alpha/beta",
            "adaptive_median": f"med_v_lo={params.get('med_v_lo',0):.2f}, "
                               f"med_v_hi={params.get('med_v_hi',0):.2f}",
            "acq_track": f"acq_thresh={params.get('acq_thresh',0):.2f}, "
                         f"kp_acq={params.get('kp_acq',0):.3f}, "
                         f"db_acq={params.get('db_acq',0):.3f}",
            "pi_integrator": f"ki={params.get('ki',0):.4f}, "
                             f"i_max={params.get('i_max',0):.2f}, "
                             f"i_leak={params.get('i_leak',0):.4f}",
        },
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
