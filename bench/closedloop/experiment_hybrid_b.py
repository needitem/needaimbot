#!/usr/bin/env python3
"""Hybrid-B: mode-switching controller with regime detection + per-mode gains.

Design:
  Uses Smith's alpha-beta filter with delay bank as the core estimator (shared
  across all modes). On top, a soft regime detector classifies the current motion
  into one of four regimes using the velocity estimate and error magnitude:

    1. STATIONARY  |v_hat| small for several frames   -> big deadband, low gain
    2. RAMP/STRAFE |v_hat| large, stable direction    -> high FF, small deadband
    3. OSCILLATING sign-change rate in v_hat is high   -> moderate prediction/gain
    4. STEP        large |error| (acquisition burst)   -> high kp, no deadband

  Each regime carries its own parameter set (kp, db, ff_gain, max_step). Soft
  sigmoid weights avoid discontinuous switching (blended via EMA).

Control law (per frame):
  1. Run alpha-beta bank (identical to SmithController) -> p, v, D_sel
  2. Compute regime weights from speed, osc_rate, err_mag (soft sigmoids)
  3. Blend per-mode kp, db, ff, max_step via weights
  4. Apply Smith-style control: e = p + H*v, deadzone g, u = kp*g*e + ff*v
  5. Vector clamp, integer emit with residual carry

Run:  python3 bench/closedloop/experiment_hybrid_b.py          (optimise + report)
      python3 bench/closedloop/experiment_hybrid_b.py --eval-only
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

RESULTS = os.path.join(HERE, "experiment_hybrid_b_results.json")
RING = 8
BANK = (0, 1, 2, 3)
SIGN_BUF = 16  # ring buffer for velocity sign history


# ---------------------------------------------------------------------------
# Alpha-beta bank state (identical to SmithController)
# ---------------------------------------------------------------------------
class _AxisPair:
    __slots__ = ("px", "py", "vx", "vy", "J", "fresh")

    def __init__(self):
        self.px = self.py = self.vx = self.vy = 0.0
        self.J = 0.0
        self.fresh = False


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    # --- Estimator (shared, from Smith best) ---
    alpha=0.174, beta=0.029, v_init=0.370,
    j_lam=0.813, hyst=0.083,
    reinit_gate=21.3, alpha_hi=0.527, r0=6.86,
    # --- Mode thresholds ---
    v_stat=0.3,         # speed below this -> stationary weight rises
    v_ramp=1.5,         # speed above this -> ramp weight rises
    blend_scale=0.5,    # sigmoid sharpness for all mode weights
    osc_thresh=0.25,    # sign-change rate above this -> oscillating
    step_thresh=8.0,    # |error| above this -> step/acquisition mode
    blend_rate=0.3,     # EMA rate for weight smoothing
    # --- Stationary mode ---
    kp_stat=0.5, db_stat=3.5, ff_stat=0.0, max_step_stat=8.0,
    # --- Ramp mode ---
    kp_ramp=0.9, db_ramp=0.3, ff_ramp=0.95, max_step_ramp=25.0,
    # --- Oscillating mode ---
    kp_osc=0.6, db_osc=1.0, ff_osc=0.4, max_step_osc=15.0,
    # --- Step/default mode ---
    kp_step=1.1, db_step=0.0, ff_step=0.2, max_step_step=30.0,
    # --- Shared control ---
    lead=0.3,
)


def _sig_fn(x):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


class HybridBController:
    def __init__(self, params=None):
        p = dict(DEFAULTS)
        if params:
            p.update(params)
        self.p = p
        self.cands = BANK
        self.reset()

    def reset(self):
        p = self.p
        # Alpha-beta bank
        self.ring_x = [0.0] * RING
        self.ring_y = [0.0] * RING
        self.head = 0
        self.res_x = self.res_y = 0.0
        self.has = False
        self.prev_class = -1
        self.f = [_AxisPair() for _ in self.cands]
        self.sel = 1  # start on 1-frame delay hypothesis

        # Regime detection state
        self.sign_buf_x = [0] * SIGN_BUF
        self.sign_buf_y = [0] * SIGN_BUF
        self.sign_head = 0
        self.sign_count = 0  # how many entries filled

        # Smooth mode weights (EMA'd)
        self.w_stat = 1.0  # start stationary
        self.w_ramp = 0.0
        self.w_osc = 0.0
        self.w_step = 0.0

        # Speed EMA for smoother regime detection
        self.speed_ema = 0.0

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

    def _push(self, dx, dy):
        self.ring_x[self.head] = dx
        self.ring_y[self.head] = dy
        self.head = (self.head + 1) % RING

    def _push_sign(self, vx, vy):
        """Push velocity signs into ring buffer for oscillation detection."""
        sx = 1 if vx > 0 else (-1 if vx < 0 else 0)
        sy = 1 if vy > 0 else (-1 if vy < 0 else 0)
        self.sign_buf_x[self.sign_head] = sx
        self.sign_buf_y[self.sign_head] = sy
        self.sign_head = (self.sign_head + 1) % SIGN_BUF
        if self.sign_count < SIGN_BUF:
            self.sign_count += 1

    def _osc_rate(self):
        """Compute sign-change rate over the filled part of the ring buffer."""
        n = self.sign_count
        if n < 3:
            return 0.0
        changes = 0
        total = 0
        for axis_buf in (self.sign_buf_x, self.sign_buf_y):
            prev = 0
            for k in range(n):
                i = (self.sign_head - n + k) % SIGN_BUF
                s = axis_buf[i]
                if s == 0:
                    continue
                if prev != 0 and s != prev:
                    changes += 1
                if prev != 0:
                    total += 1
                prev = s
        if total == 0:
            return 0.0
        return changes / total

    def _update_weights(self, speed, osc_rate, err_mag):
        """Compute target mode weights using soft sigmoids, then EMA smooth."""
        P = self.p
        bs = max(P["blend_scale"], 0.01)

        # Raw weights via sigmoids
        raw_stat = _sig_fn((P["v_stat"] - speed) / bs)
        raw_step = _sig_fn((err_mag - P["step_thresh"]) / bs) * (1.0 - raw_stat)
        raw_osc = _sig_fn((osc_rate - P["osc_thresh"]) / bs) * (1.0 - raw_stat) * (1.0 - raw_step)
        raw_ramp = max(0.0, 1.0 - raw_stat - raw_step - raw_osc)

        # Normalise (should already sum to ~1 but ensure)
        total = raw_stat + raw_ramp + raw_osc + raw_step
        if total > 0:
            raw_stat /= total
            raw_ramp /= total
            raw_osc /= total
            raw_step /= total

        # EMA smooth to avoid discontinuities
        a = P["blend_rate"]
        self.w_stat = (1 - a) * self.w_stat + a * raw_stat
        self.w_ramp = (1 - a) * self.w_ramp + a * raw_ramp
        self.w_osc = (1 - a) * self.w_osc + a * raw_osc
        self.w_step = (1 - a) * self.w_step + a * raw_step

    def step(self, obs: Obs):
        P = self.p
        a, b = P["alpha"], P["beta"]
        valid = obs.valid
        class_changed = (valid and self.prev_class >= 0
                         and obs.target_class != self.prev_class)
        if valid:
            self.prev_class = obs.target_class

        # --- Alpha-beta bank (identical to Smith) ---
        if valid and not self.has:
            zx = obs.det_x - obs.screen_cx
            zy = obs.det_y - obs.screen_cy
            for D, f in zip(self.cands, self.f):
                ix, iy = self._inflight(D)
                f.px, f.py = zx - ix, zy - iy
                f.vx = f.vy = 0.0
                f.J = 0.0
                f.fresh = True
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
                    continue
                aa = a
                if P["alpha_hi"] > 0.0:
                    rn = math.sqrt(r2) / P["r0"]
                    t = rn * rn / (1.0 + rn * rn)
                    aa = a + (P["alpha_hi"] - a) * t
                f.px += aa * rx
                f.py += aa * ry
                f.vx += b * rx
                f.vy += b * ry
            if use_meas:
                best = min(range(len(self.f)), key=lambda i: self.f[i].J)
                if best != self.sel and self.f[best].J < (1.0 - P["hyst"]) * self.f[self.sel].J:
                    self.sel = best

        if not self.has:
            self._push(0.0, 0.0)
            return 0, 0

        # --- Selected filter's estimates ---
        f = self.f[self.sel]
        D = self.cands[self.sel]
        vx, vy = f.vx, f.vy

        # --- Regime detection ---
        speed = math.sqrt(vx * vx + vy * vy)
        self.speed_ema = 0.8 * self.speed_ema + 0.2 * speed
        self._push_sign(vx, vy)
        osc_rate = self._osc_rate()

        # Error magnitude in delay-compensated frame
        H = D + P["lead"]
        ex = f.px + H * vx
        ey = f.py + H * vy
        err_mag = math.sqrt(ex * ex + ey * ey)

        self._update_weights(self.speed_ema, osc_rate, err_mag)

        # --- Blend per-mode parameters ---
        ws, wr, wo, wt = self.w_stat, self.w_ramp, self.w_osc, self.w_step
        kp = ws * P["kp_stat"] + wr * P["kp_ramp"] + wo * P["kp_osc"] + wt * P["kp_step"]
        db = ws * P["db_stat"] + wr * P["db_ramp"] + wo * P["db_osc"] + wt * P["db_step"]
        ff = ws * P["ff_stat"] + wr * P["ff_ramp"] + wo * P["ff_osc"] + wt * P["ff_step"]
        ms = ws * P["max_step_stat"] + wr * P["max_step_ramp"] + wo * P["max_step_osc"] + wt * P["max_step_step"]

        # --- Control law ---
        g = 1.0
        if db > 0.0:
            e2 = ex * ex + ey * ey
            g = e2 / (e2 + db * db)

        ux = kp * g * ex + ff * vx
        uy = kp * g * ey + ff * vy

        m = math.sqrt(ux * ux + uy * uy)
        if m > ms:
            s = ms / m
            ux *= s
            uy *= s

        dx, self.res_x = emit_mouse_delta(ux, self.res_x)
        dy, self.res_y = emit_mouse_delta(uy, self.res_y)
        for ff_obj in self.f:
            ff_obj.px -= dx
            ff_obj.py -= dy
        self._push(float(dx), float(dy))
        return dx, dy


# ---------------------------------------------------------------------------
# Parameter space (sigmoid-bounded for CMA-ES)
# ---------------------------------------------------------------------------
SPACE = [
    # Estimator (shared)
    ("alpha",       0.03,  0.95,  0.174),
    ("beta",        0.001, 0.4,   0.029),
    ("v_init",      0.0,   1.0,   0.370),
    ("j_lam",       0.5,   0.99,  0.813),
    ("hyst",        0.0,   0.6,   0.083),
    ("reinit_gate", 4.0,   30.0,  21.3),
    ("alpha_hi",    0.05,  1.0,   0.527),
    ("r0",          0.5,   12.0,  6.86),
    # Mode thresholds
    ("v_stat",      0.05,  2.0,   0.3),
    ("v_ramp",      0.5,   5.0,   1.5),
    ("blend_scale", 0.05,  3.0,   0.5),
    ("osc_thresh",  0.05,  0.6,   0.25),
    ("step_thresh", 2.0,   25.0,  8.0),
    ("blend_rate",  0.05,  0.8,   0.3),
    # Stationary
    ("kp_stat",     0.1,   1.5,   0.5),
    ("db_stat",     0.5,   8.0,   3.5),
    ("ff_stat",     0.0,   0.5,   0.0),
    ("max_step_stat", 3.0, 15.0,  8.0),
    # Ramp
    ("kp_ramp",     0.3,   1.5,   0.9),
    ("db_ramp",     0.0,   3.0,   0.3),
    ("ff_ramp",     0.3,   1.5,   0.95),
    ("max_step_ramp", 8.0, 45.0,  25.0),
    # Oscillating
    ("kp_osc",      0.2,   1.2,   0.6),
    ("db_osc",      0.0,   4.0,   1.0),
    ("ff_osc",      0.0,   1.0,   0.4),
    ("max_step_osc", 5.0,  30.0,  15.0),
    # Step
    ("kp_step",     0.5,   1.5,   1.1),
    ("db_step",     0.0,   2.0,   0.0),
    ("ff_step",     0.0,   0.8,   0.2),
    ("max_step_step", 10.0, 45.0, 30.0),
    # Shared control
    ("lead",        -1.0,  2.0,   0.3),
]


def decode(z):
    return {n: lo + _sig_fn(zi) * (hi - lo) for (n, lo, hi, _), zi in zip(SPACE, z)}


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
        return HybridBController(self.params)


def _fitness(z):
    params = decode(z)
    sc, _ = robust_score(_Factory(params), TRAIN_SEEDS)
    return sc if math.isfinite(sc) else 1e9


def optimise(gens, popsize, sigma0, log, seed=0, x0=None):
    np.random.seed(seed)
    z0 = encode(x0 or {})
    es = CMAES(z0, sigma0=sigma0, popsize=popsize)
    best, best_z = float("inf"), z0.copy()
    ncpu = min(mp.cpu_count(), 6)
    log(f"[hybrid_b] CMA-ES dim={len(SPACE)} pop={popsize} gens={gens} "
        f"sigma0={sigma0} workers={ncpu}")

    with mp.Pool(ncpu) as pool:
        f0 = pool.map(_fitness, [z0])[0]
        best = f0
        best_z = z0.copy()
        log(f"[hybrid_b] init score {f0:.4f}")
        for g in range(gens):
            t0 = time.time()
            sols = es.ask()
            fits = pool.map(_fitness, sols)
            es.tell(sols, fits)
            i = int(np.argmin(fits))
            if fits[i] < best:
                best, best_z = fits[i], sols[i].copy()
            dt = time.time() - t0
            if g % 5 == 0 or g == gens - 1:
                log(f"[hybrid_b] gen {g:3d} min {fits[i]:.4f} med {np.median(fits):.4f} "
                    f"best {best:.4f} sigma {es.sigma:.3f} ({dt:.1f}s)")
    return best, decode(best_z)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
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
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma0", type=float, default=0.4)
    args = ap.parse_args()

    logf = open(os.path.join(HERE, "experiment_hybrid_b.log"), "a")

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
        sc, params = optimise(args.gens, args.pop, args.sigma0, log, seed=1)
        log(f"[hybrid_b] best train robust_score {sc:.4f}")
        log(f"[hybrid_b] params {json.dumps({k: round(v, 4) for k, v in params.items()})}")

    make = _Factory(params)

    # --- Full report ---
    log("running full reports...")
    ref_rep = full_report(ReferenceController)
    cand_rep = full_report(make)
    rs = {}
    for nm, seeds in (("train", TRAIN_SEEDS), ("test", TEST_SEEDS)):
        rs[nm] = {"reference": robust_score(ReferenceController, seeds)[0],
                  "candidate": robust_score(make, seeds)[0]}
    for key in sorted(cand_rep):
        log(format_report(f"reference {key}", ref_rep[key]))
        log(format_report(f"hybrid_b  {key}", cand_rep[key]))
    log(f"robust_score {rs}")

    # --- Sanity traces ---
    traces = {}
    for traj in ("step_response", "fast_strafe", "stationary"):
        for d in (0, 2):
            for nm, mk in (("reference", ReferenceController), ("hybrid_b", make)):
                e, c = trace(mk, traj, TEST_SEEDS[0], d)
                traces[f"{traj}_d{d}_{nm}"] = {"ex": e, "cmd_x": c}

    # --- Summary ---
    ref_sum = summary_of(ref_rep, {k: rs[k]["reference"] for k in rs})
    cand_sum = summary_of(cand_rep, {k: rs[k]["candidate"] for k in rs})
    pct = {d: 100.0 * (cand_sum["test_avg_mae"][d] - ref_sum["test_avg_mae"][d])
           / ref_sum["test_avg_mae"][d] for d in (0, 1, 2)}
    log(f"test MAE change % {pct}")

    out = {
        "name": "experiment_hybrid_b",
        "approach": ("Hybrid-B mode-switching controller: Smith alpha-beta bank estimator "
                     "(delay identification via 4-hypothesis innovation bank) with soft "
                     "regime detection (stationary / ramp / oscillating / step). Per-mode "
                     "parameter sets (kp, deadband, feedforward, max_step) blended via "
                     "sigmoid weights and EMA smoothing. Thresholds and all per-mode "
                     "parameters CMA-ES optimised on robust_score."),
        "params": params,
        "fitness_definition": ("exp_harness.robust_score(make_controller, TRAIN_SEEDS) "
                               "unmodified (0.5/0.3/0.2 MAE at delay 0/1/2 + 0.05*mean "
                               "step overshoot px + 0.3*mean stationary cmd activity)"),
        "reference": ref_rep,
        "candidate": cand_rep,
        "robust_score": rs,
        "summary": {"reference": ref_sum, "candidate": cand_sum,
                    "test_mae_change_pct": pct},
        "traces_test_seed_frames25_85": traces,
        "wall_clock_s": time.time() - t_start,
    }
    with open(RESULTS, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    log(f"wrote {RESULTS} ({time.time() - t_start:.0f}s)")
    logf.close()


if __name__ == "__main__":
    main()
