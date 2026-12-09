#!/usr/bin/env python3
"""Smith-predictor controller experiment (explicit internal plant model +
ego-compensated target predictor), scored with the shared exp_harness.

Structure (per axis, x and y share parameters, coupled only by the vector
max-step clamp and the outlier/re-init test):

  Internal plant model
    The camera is modelled as the running sum of the integer commands we have
    emitted, of which the most recent D are "in flight" (emitted, not yet
    visible in the detection). Everything is kept in a COMMANDED frame:
        p = target position - (sum of ALL commands emitted so far)
    so no unbounded cumulative sum is needed (float32-safe).
    Measurement in the commanded frame:
        y = (det - screen_centre) - inflight(D)
    inflight(D) = sum of the last D emitted commands (ring of 8). This is the
    exact ego compensation when D equals the true emit->visible delay.

  Target predictor (world frame, because p differs from the world position
  only by the known emitted sum)
    alpha-beta (steady-state constant-velocity Kalman) on y:
        predict  p += v            (target moves; our own moves are removed
                                    when emitted, see below)
        update   r = y - p;  p += a*r;  v += b*r
    Gating: frame with a class change -> skip update (one-frame +-7.5 px y
    spike in the sim); invalid frame -> coast; |r| > reinit_gate -> re-init
    p = y, v = 0 (step / genuine re-acquisition). obs.track_break alone does
    NOT reset the filter: in world frame a big screen jump caused by our own
    camera move is not a new target.

  Delay identification (variant "bank")
    One filter per candidate delay D in {0,1,2,3}; each sees y_D. The filter
    whose D matches the plant has white innovations; a wrong D sees our own
    recent moves as target motion. J_D = EMA of r_D^2 (x+y); control uses
    argmin J_D with hysteresis. On constant-velocity motion a wrong D is
    absorbed into p (bias (D_true-D)*v) and cancelled by the horizon H=D, so
    identification only matters (and only works) in transients.

  Control law on the delay-free model (predictor-deadbeat, softened)
    e = p + (D + L)*v               predicted offset when this command lands
    u = kp * g(e) * e + (1-kp) * v  g = soft deadzone |e|^2/(|e|^2+db^2)
    vector clamp |u| <= max_step, integer emit with residual carry
    (sim.emit_mouse_delta); then p -= u_emitted, push u_emitted to the ring.
    On a constant ramp the steady state is exact for any kp (u = v, p = v - Dv).

Run:  python3 bench/closedloop/experiment_smith.py            (optimise + report)
      python3 bench/closedloop/experiment_smith.py --eval-only (re-score saved params)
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

RESULTS = os.path.join(HERE, "experiment_smith_results.json")
RING = 8
BANK = (0, 1, 2, 3)


# ----------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    alpha=0.35, beta=0.05, kp=0.7, lead=0.0, max_step=12.0, reinit_gate=9.0,
    db=0.0, d_hat=1.0, v_init=0.7,            # d_hat used only when bank=False
    j_lam=0.9, hyst=0.2,          # bank selection EMA and hysteresis
    alpha_hi=-1.0, r0=4.0,        # optional innovation-adaptive alpha (off if <0)
)


class _AxisPair:
    """alpha-beta state for one delay hypothesis (both axes)."""
    __slots__ = ("px", "py", "vx", "vy", "J", "fresh")

    def __init__(self):
        self.px = self.py = self.vx = self.vy = 0.0
        self.J = 0.0
        self.fresh = False


class SmithController:
    def __init__(self, params=None, bank=True, gate_class=True, coast=True,
                 reinit=True):
        p = dict(DEFAULTS)
        if params:
            p.update(params)
        self.p = p
        self.bank = bank
        self.gate_class = gate_class
        self.coast = coast
        self.reinit = reinit
        self.cands = BANK if bank else (p["d_hat"],)
        self.reset()

    def reset(self):
        self.ring_x = [0.0] * RING
        self.ring_y = [0.0] * RING
        self.head = 0
        self.res_x = self.res_y = 0.0
        self.has = False
        self.prev_class = -1
        self.f = [_AxisPair() for _ in self.cands]
        self.sel = 0
        if self.bank:   # start on the nominal 1-frame hypothesis
            self.sel = 1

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
            self.has = True
        elif self.has:
            use_meas = valid and not (self.gate_class and class_changed)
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
                    # second sample after (re)init: two-point velocity
                    f.vx += P["v_init"] * rx
                    f.vy += P["v_init"] * ry
                    f.px += rx
                    f.py += ry
                    f.fresh = False
                    continue
                if self.reinit and r2 > P["reinit_gate"] ** 2:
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
            if self.bank and use_meas:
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
        if not valid and not self.coast:
            vx = vy = 0.0
            ex, ey = 0.0, 0.0
        else:
            ex = f.px + H * f.vx
            ey = f.py + H * f.vy
        g = 1.0
        if P["db"] > 0.0:
            e2 = ex * ex + ey * ey
            g = e2 / (e2 + P["db"] ** 2)
        kp = P["kp"]
        ux = kp * g * ex + (1.0 - kp) * vx
        uy = kp * g * ey + (1.0 - kp) * vy
        m = math.sqrt(ux * ux + uy * uy)
        if m > P["max_step"]:
            s = P["max_step"] / m
            ux *= s
            uy *= s
        dx, self.res_x = emit_mouse_delta(ux, self.res_x)
        dy, self.res_y = emit_mouse_delta(uy, self.res_y)
        for ff in self.f:           # our own move leaves the commanded frame
            ff.px -= dx
            ff.py -= dy
        self._push(float(dx), float(dy))
        return dx, dy

    def _push(self, dx, dy):
        self.ring_x[self.head] = dx
        self.ring_y[self.head] = dy
        self.head = (self.head + 1) % RING


# ----------------------------------------------------------------------------
# Parameter spaces (sigmoid-bounded, as opt_cmaes2)
# ----------------------------------------------------------------------------
SPACE_COMMON = [
    ("alpha", 0.03, 0.95, 0.35),
    ("beta", 0.001, 0.4, 0.05),
    ("kp", 0.1, 1.2, 0.7),
    ("lead", -1.0, 2.0, 0.0),
    ("max_step", 4.0, 45.0, 12.0),
    ("reinit_gate", 4.0, 30.0, 9.0),
    ("db", 0.0, 4.0, 1.0),
    ("alpha_hi", 0.05, 1.0, 0.6),
    ("r0", 0.5, 12.0, 4.0),
    ("v_init", 0.0, 1.0, 0.7),
]
SPACES = {
    "bank": SPACE_COMMON + [("j_lam", 0.5, 0.99, 0.9), ("hyst", 0.0, 0.6, 0.2)],
    "fixed": SPACE_COMMON + [("d_hat", 0.0, 3.0, 1.0)],
}


def _sig(z):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


def decode(space, z):
    return {n: lo + _sig(zi) * (hi - lo) for (n, lo, hi, _), zi in zip(space, z)}


def encode(space, d):
    out = []
    for n, lo, hi, init in space:
        x = d.get(n, init)
        q = min(1 - 1e-6, max(1e-6, (x - lo) / (hi - lo)))
        out.append(math.log(q / (1 - q)))
    return np.array(out)


class _Factory:
    """Picklable controller factory."""

    def __init__(self, params, **kw):
        self.params, self.kw = params, kw

    def __call__(self):
        return SmithController(self.params, **self.kw)


def _fitness(args):
    variant, z = args
    params = decode(SPACES[variant], z)
    sc, _ = robust_score(_Factory(params, bank=(variant == "bank")), TRAIN_SEEDS)
    return sc


def optimise(variant, gens, popsize, sigma0, log, seed=0, x0=None):
    np.random.seed(seed)
    space = SPACES[variant]
    z0 = encode(space, x0 or {})
    es = CMAES(z0, sigma0=sigma0, popsize=popsize)
    best, best_z = float("inf"), z0
    with mp.Pool(2) as pool:
        f0 = pool.map(_fitness, [(variant, z0)])[0]
        best = f0
        log(f"[{variant}] init score {f0:.4f}")
        for g in range(gens):
            t0 = time.time()
            sols = es.ask()
            fits = pool.map(_fitness, [(variant, s) for s in sols])
            es.tell(sols, fits)
            i = int(np.argmin(fits))
            if fits[i] < best:
                best, best_z = fits[i], sols[i].copy()
            log(f"[{variant}] gen {g:3d} min {fits[i]:.4f} med {np.median(fits):.4f} "
                f"best {best:.4f} sigma {es.sigma:.3f} ({time.time() - t0:.1f}s)")
    return best, decode(space, best_z)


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
    ap.add_argument("--gens", type=int, default=45)
    ap.add_argument("--pop", type=int, default=14)
    args = ap.parse_args()
    logf = open(os.path.join(HERE, "experiment_smith.log"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t_start = time.time()
    if args.eval_only:
        with open(RESULTS) as fh:
            prev = json.load(fh)
        params = prev["params"]
        variant = prev["variant"]
        variants = prev.get("variants", {})
    else:
        variants = {}
        # stage 1: delay bank; stage 2: single fixed assumed delay
        for v, gens in (("bank", args.gens), ("fixed", max(10, args.gens * 2 // 3))):
            sc, prm = optimise(v, gens, args.pop, 0.6, log, seed=1)
            variants[v] = {"train_robust_score": sc, "params": prm}
            log(f"[{v}] best train robust_score {sc:.4f} params {prm}")
        variant = min(variants, key=lambda k: variants[k]["train_robust_score"])
        params = variants[variant]["params"]

    bank = variant == "bank"
    make = _Factory(params, bank=bank)
    log(f"selected variant {variant} (train-only selection) params {params}")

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

    # ablations (train seeds only, robust_score)
    abl = {}
    abl_cfg = {
        "full": (dict(), dict(bank=bank)),
        "no_class_gate": (dict(), dict(bank=bank, gate_class=False)),
        "no_coast": (dict(), dict(bank=bank, coast=False)),
        "no_reinit": (dict(), dict(bank=bank, reinit=False)),
        "no_softdeadzone_db0": (dict(db=0.0), dict(bank=bank)),
        "no_adaptive_alpha": (dict(alpha_hi=-1.0), dict(bank=bank)),
        "lead0": (dict(lead=0.0), dict(bank=bank)),
        "no_two_point_vinit": (dict(v_init=0.0), dict(bank=bank)),
    }
    if bank:
        for d in (0.0, 1.0, 2.0):
            abl_cfg[f"fixed_D{int(d)}_same_params"] = (dict(d_hat=d), dict(bank=False))
    else:
        abl_cfg["bank_same_params"] = (dict(), dict(bank=True))
    for name, (over, kw) in abl_cfg.items():
        pp = dict(params)
        pp.update(over)
        sc, evs = robust_score(_Factory(pp, **kw), TRAIN_SEEDS)
        abl[name] = {"train_robust_score": sc,
                     "train_mae_delay": {d: evs[d]["avg_mae"] for d in evs},
                     "step_overshoot_px_delay": {d: evs[d]["step_overshoot_px"] for d in evs},
                     "stationary_activity_delay0": evs[0]["stationary_cmd_activity"]}
        log(f"ablation {name:28s} score {sc:.4f} mae " +
            " ".join(f"d{d}={evs[d]['avg_mae']:.3f}" for d in evs))

    # sanity traces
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
        "name": "experiment_smith",
        "approach": ("Smith predictor: internal plant model (in-flight ring of emitted "
                     "integer commands, assumed delay D) gives ego-compensated "
                     "measurements in the commanded frame; alpha-beta CV target "
                     "predictor with class-flip gating, coasting and step re-init; "
                     "D identified online from a 4-hypothesis innovation bank "
                     "(variant 'bank') or fixed (variant 'fixed'); predictor-deadbeat "
                     "control u = kp*g(e)*(p+(D+L)v) + (1-kp)v with vector slew clamp."),
        "variant": variant,
        "params": params,
        "variants": variants,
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
        "cuda_port_notes": CUDA_NOTES,
        "caveats": CAVEATS,
        "wall_clock_s": time.time() - t_start,
    }
    with open(RESULTS, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    log(f"test MAE change % {pct}  (wrote {RESULTS}, {time.time() - t_start:.0f}s)")


CUDA_NOTES = """
Per-track POD state (per axis x,y unless noted):
  float ring[8]  (emitted integer commands, shared head index int8)
  float residual (sub-count carry, as today)
  per delay hypothesis D in {0,1,2,3} (bank variant; fixed variant = 1 hypothesis):
     float p, v   (commanded-frame position / world velocity)
     float J      (one per hypothesis, shared over axes: EMA of r^2)
  int8 sel (selected hypothesis), int8 has_track, int8 prev_class, int8 fresh per D
  => 8+1+4*2 floats per axis + 4 J  = ~38 floats total for the bank, ~22 for fixed.
Per frame:
  1. class_changed = valid && prev_class>=0 && cls!=prev_class; prev_class=cls.
  2. if first valid: p_D = z - inflight(D), v_D=0, J_D=0 for all D.
     else for each D: p+=v; if valid && !class_changed:
         r = z - inflight(D) - p;  J = lam*J + (1-lam)*min(|r|^2,400)
         if fresh (2nd sample after init): v += v_init*r, p += r, fresh=0
         elif |r| > reinit_gate: p += r, v = 0, fresh=1
         else: t = (|r|/r0)^2/(1+(|r|/r0)^2); a = alpha+(alpha_hi-alpha)*t;
               p += a*r; v += beta*r
     sel = argmin J with hysteresis (switch only if J_best < (1-hyst)*J_sel).
     inflight(D) = sum of last D ring entries (integer D -> no interpolation).
  3. e = p_sel + (D_sel+lead)*v_sel; g = |e|^2/(|e|^2+db^2);
     u = kp*g*e + (1-kp)*v_sel; clamp |u|<=max_step (vector);
     emit = emit_mouse_delta(u, residual).
  4. for every D: p -= emit; push emit into ring.
  Missed frame: step 2 coasts (p += v), steps 3-4 identical (coast move).
  obs.track_break is ignored (world-frame gating handles real jumps).
All quantities are bounded (|p| ~ screen size, ring entries <= max_step),
no cumulative sums -> float32 safe.
"""

CAVEATS = [
    "sim.py target trajectories are indexed by frame, not by time: frame-period jitter "
    "and stalls do not change per-frame target motion, so the controller ignores "
    "period_ms/rate_scale/deadtime_frames. On the real rig the CV model should be "
    "advanced by dt (v in px/ms) and the in-flight window should be in time, not frames.",
    "Delay candidates are integer frames; the real rig's ~1.5-frame delay is not "
    "representable exactly by the bank (fractional ring interpolation exists for the "
    "fixed variant). Untested at fractional true delays because the harness only "
    "supports integer plant_delay.",
    "Class flips in the sim are one-frame +-7.5 px y spikes; gating on obs.target_class "
    "change exploits that model exactly. If a real head/body flip shifts the aim point "
    "persistently, the gate costs only one frame of update per flip.",
    "Track breaks are ignored by design; in the sim they never denote a different "
    "target. A real multi-target scene needs re-init on genuine target switches.",
]


if __name__ == "__main__":
    main()
