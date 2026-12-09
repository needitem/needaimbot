#!/usr/bin/env python3
"""Sliding-mode control (SMC) experiment for the 2-axis aim loop.

Variants (all discrete-time, per axis, same structure for x and y):
  bl     boundary-layer SMC:  u = geq*vhat + kl*s + K*sat(s/phi)
         vhat = ego-compensated velocity (alpha-beta observer on the
         delay-compensated error, see below) = equivalent control.
  sta    super-twisting:      u = k1*sig05(s; eps) + v,  v += k2*sat(s/eps)
         sig05 = |s|^0.5 sign(s) outside |s|<eps, linear s/sqrt(eps) inside
         (continuous linear zone against discretisation chatter at 143 Hz).
         v (integral state) is the disturbance = target-velocity estimate.
  hyb    hybrid: u = K*sat(s/phi) + v, v += k2*sat(s/eps)
         (STA disturbance estimate + boundary-layer proportional action).

Common front end (identical for every variant):
  * Delay compensation: z = y - P(dhat), P = sum of the last dhat emitted
    commands (ring of 8 per axis, fractional interpolation). If dhat equals
    the true plant delay, z obeys the delay-free model z+ = z + w - u
    (w = target velocity), which is also what makes it ego-compensated.
  * Pre-filter on z (predict/correct, no ego pollution):
        zpred = zhat + dhat_dist - u_prev
        r     = clip(z - zpred, +-gate)          (Huber-style outlier clip)
        zhat  = zpred + alpha*r ; (bl only) vhat += beta*r
  * Sliding variable s = deadband(zhat + Lf*dist_est, db)
    (Lf = lead frames: predicts the error at the instant the command lands /
    the metric samples it; the optimum is ~ true_delay - 1).
  * Vector slew limit |u| <= max_step (track-break avoidance), integer emit
    with sub-pixel residual carry (sim.emit_mouse_delta).
  * Track break: snap zhat to z, reset velocity / integral states.
  * Missed detection: coast on prediction (no correction), keep emitting.
  * Class flip: the y measurement of that frame is skipped (one-frame 7.5 px
    spike in sim; the controller only uses obs.target_class to detect it).

Usage:  python3 bench/closedloop/experiment_smc.py [--eval-only] [--quick]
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

RESULTS_PATH = os.path.join(HERE, "experiment_smc_results.json")
RING = 8


def _sat(x):
    return -1.0 if x < -1.0 else (1.0 if x > 1.0 else x)


def _sig05(s, eps):
    """|s|^0.5 sign(s) with a linear zone |s|<eps (continuous at the edge)."""
    a = abs(s)
    if a < eps:
        return s / math.sqrt(eps)
    return math.copysign(math.sqrt(a), s)


# ----------------------------------------------------------------------------
# Parameter spaces (name, lo, hi, init)
# ----------------------------------------------------------------------------
COMMON = [
    ("alpha",    0.05, 1.0,  0.35),   # pre-filter correction gain
    ("gate",     1.5,  30.0, 6.0),    # innovation clip [px]
    ("dhat",     0.0,  3.0,  1.0),    # assumed in-flight frames (ring)
    ("lead",    -1.5,  3.0,  0.0),    # Lf lead frames in s
    ("max_step", 4.0,  12.0, 9.9),    # slew limit [px/frame]
    ("db",       0.0,  3.0,  0.3),    # quasi-sliding band (deadband on s)
]
SPACES = {
    "bl": COMMON + [
        ("beta", 0.0, 0.3, 0.05),     # observer velocity gain
        ("geq",  0.0, 1.5, 1.0),      # equivalent-control weight on vhat
        ("K",    0.0, 12.0, 3.0),     # switching gain (reaching law magnitude)
        ("phi",  0.2, 20.0, 5.0),     # boundary-layer width [px]
        ("kl",   0.0, 1.2, 0.2),      # linear reaching term (Gao q)
    ],
    "sta": COMMON + [
        ("k1",  0.0, 4.0, 1.0),
        ("k2",  0.0, 1.0, 0.1),
        ("eps", 0.05, 10.0, 1.0),
    ],
    "hyb": COMMON + [
        ("K",   0.0, 12.0, 3.0),
        ("phi", 0.2, 20.0, 5.0),
        ("k2",  0.0, 1.0, 0.1),
        ("eps", 0.05, 10.0, 1.0),
    ],
}


class SMCController:
    """Harness protocol: reset(), step(obs) -> (dx, dy). Uses only Obs."""

    def __init__(self, variant="sta", **p):
        self.variant = variant
        self.p = dict(p)
        for k, v in p.items():
            setattr(self, k, float(v))
        for k in ("beta", "geq", "K", "phi", "kl", "k1", "k2", "eps"):
            if not hasattr(self, k):
                setattr(self, k, 0.0)
        self.phi = max(self.phi, 1e-3)
        self.eps = max(self.eps, 1e-3)
        self.reset()

    def reset(self):
        self.zhat = [0.0, 0.0]     # filtered delay-compensated error
        self.vhat = [0.0, 0.0]     # observer velocity (bl)
        self.v = [0.0, 0.0]        # STA / hybrid integral (disturbance est.)
        self.res = [0.0, 0.0]      # sub-pixel residual
        self.uprev = [0.0, 0.0]    # last emitted command
        self.ring = [[0.0] * RING, [0.0] * RING]
        self.head = 0
        self.has_track = False
        self.prev_class = -1

    # ---- helpers ---------------------------------------------------------
    def _inflight(self, ax):
        w = min(max(self.dhat, 0.0), float(RING))
        n = int(w)
        r = self.ring[ax]
        s = 0.0
        for k in range(1, n + 1):
            s += r[(self.head - k) % RING]
        f = w - n
        if f > 0.0 and n + 1 <= RING:
            s += f * r[(self.head - n - 1) % RING]
        return s

    def _dist(self, ax):
        if self.variant == "bl":
            return self.vhat[ax]
        return self.v[ax]

    # ---- main step -------------------------------------------------------
    def step(self, obs: Obs):
        fresh = obs.track_break or not self.has_track
        if obs.track_break:
            self.has_track = False
        class_flip = (obs.valid and self.prev_class >= 0
                      and obs.target_class != self.prev_class)
        if obs.valid:
            self.prev_class = obs.target_class
        meas = (obs.det_x - obs.screen_cx, obs.det_y - obs.screen_cy) if obs.valid else None

        s_ax = [0.0, 0.0]
        u = [0.0, 0.0]
        for ax in (0, 1):
            d = self._dist(ax)
            zpred = self.zhat[ax] + d - self.uprev[ax]
            if meas is not None:
                z = meas[ax] - self._inflight(ax)
                if fresh:
                    self.zhat[ax] = z
                    self.vhat[ax] = 0.0
                    self.v[ax] = 0.0
                elif ax == 1 and class_flip:
                    self.zhat[ax] = zpred
                else:
                    r = z - zpred
                    g = self.gate
                    r = -g if r < -g else (g if r > g else r)
                    self.zhat[ax] = zpred + self.alpha * r
                    if self.variant == "bl":
                        self.vhat[ax] += self.beta * r
            elif self.has_track:
                self.zhat[ax] = zpred
            else:
                s_ax[ax] = None
                continue
            s = self.zhat[ax] + self.lead * self._dist(ax)
            a = abs(s) - self.db
            s = math.copysign(a, s) if a > 0.0 else 0.0
            s_ax[ax] = s
            if self.variant == "bl":
                u[ax] = (self.geq * self.vhat[ax] + self.kl * s
                         + self.K * _sat(s / self.phi))
            elif self.variant == "sta":
                u[ax] = self.k1 * _sig05(s, self.eps) + self.v[ax]
            else:  # hyb
                u[ax] = self.K * _sat(s / self.phi) + self.v[ax]

        if meas is not None:
            self.has_track = True

        if s_ax[0] is None:  # no track yet and no measurement
            self._push(0, 0)
            return 0, 0

        # vector slew limit
        mag = math.hypot(u[0], u[1])
        saturated = mag > self.max_step
        if saturated:
            sc = self.max_step / mag
            u[0] *= sc
            u[1] *= sc

        # integral update (STA / hybrid) with conditional integration
        if self.variant != "bl" and meas is not None:
            vmax = self.max_step
            for ax in (0, 1):
                s = s_ax[ax]
                if ax == 1 and class_flip:
                    continue
                inc = self.k2 * _sat(s / self.eps)
                if saturated and inc * u[ax] > 0.0:
                    continue  # anti-windup: do not push further into the limit
                vv = self.v[ax] + inc
                self.v[ax] = -vmax if vv < -vmax else (vmax if vv > vmax else vv)

        dx, self.res[0] = emit_mouse_delta(u[0], self.res[0])
        dy, self.res[1] = emit_mouse_delta(u[1], self.res[1])
        self._push(dx, dy)
        return dx, dy

    def _push(self, dx, dy):
        self.ring[0][self.head] = float(dx)
        self.ring[1][self.head] = float(dy)
        self.head = (self.head + 1) % RING
        self.uprev[0] = float(dx)
        self.uprev[1] = float(dy)


# ----------------------------------------------------------------------------
# Optimisation plumbing
# ----------------------------------------------------------------------------
def to_params(variant, z):
    sp = SPACES[variant]
    out = {}
    for (n, lo, hi, _), zi in zip(sp, z):
        out[n] = lo + (hi - lo) / (1.0 + math.exp(-max(-50.0, min(50.0, zi))))
    return out


def from_params(variant, p):
    sp = SPACES[variant]
    z = []
    for n, lo, hi, _ in sp:
        q = (p[n] - lo) / (hi - lo)
        q = min(max(q, 1e-6), 1 - 1e-6)
        z.append(math.log(q / (1 - q)))
    return np.array(z)


class Maker:
    """Picklable controller factory."""

    def __init__(self, variant, params):
        self.variant, self.params = variant, dict(params)

    def __call__(self):
        return SMCController(self.variant, **self.params)


def fitness(args):
    variant, params = args
    sc, _ = robust_score(Maker(variant, params), TRAIN_SEEDS)
    return sc if math.isfinite(sc) else 1e9


def optimise(variant, pool, gens, popsize, log, seed=0, x0=None):
    np.random.seed(seed)
    init = x0 if x0 is not None else {n: i for n, _, _, i in SPACES[variant]}
    es = CMAES(from_params(variant, init), sigma0=0.6, popsize=popsize)
    best = (fitness((variant, init)), init)
    log(f"[{variant}] init score {best[0]:.4f}")
    t0 = time.time()
    for g in range(gens):
        zs = es.ask()
        ps = [to_params(variant, z) for z in zs]
        fs = pool.map(fitness, [(variant, p) for p in ps])
        es.tell(zs, fs)
        i = int(np.argmin(fs))
        if fs[i] < best[0]:
            best = (fs[i], ps[i])
        log(f"[{variant}] gen {g:3d} best {best[0]:.4f} gen-min {fs[i]:.4f} "
            f"sigma {es.sigma:.3f} {time.time() - t0:.0f}s")
    log(f"[{variant}] best params " + json.dumps({k: round(v, 4) for k, v in best[1].items()}))
    return best


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------
def summarise(ev):
    return {k: ev[k] for k in ("avg_mae", "avg_rms", "avg_p95", "avg_osc_pct",
                                "avg_cmd_reversal_pct", "step_overshoot_px",
                                "step_overshoot_pct", "step_settle_frames",
                                "stationary_cmd_activity")} | {
        "per_traj_mae": {t: ev["per_traj"][t]["mae"] for t in ev["per_traj"]}}


def quick_eval(make):
    sc, evs = robust_score(make, TRAIN_SEEDS)
    return {"robust_score_train": sc,
            "train_mae_d0": evs[0]["avg_mae"], "train_mae_d1": evs[1]["avg_mae"],
            "train_mae_d2": evs[2]["avg_mae"],
            "stationary_activity_d0": evs[0]["stationary_cmd_activity"],
            "slow_strafe_mae_d0": evs[0]["per_traj"]["slow_strafe"]["mae"],
            "fast_strafe_mae_d0": evs[0]["per_traj"]["fast_strafe"]["mae"],
            "step_overshoot_px_avg": sum(evs[d]["step_overshoot_px"] for d in evs) / 3,
            "cmd_reversal_pct_d0": evs[0]["avg_cmd_reversal_pct"]}


def trace_text(make, traj, seed, delay, frames=None, axis="x"):
    ep = run_episode(make(), traj, seed, plant_delay=delay)
    e = ep.ex if axis == "x" else ep.ey
    c = ep.cmd_x if axis == "x" else ep.cmd_y
    rng = frames if frames is not None else range(len(e))
    return " ".join(f"{e[i]:+.1f}/{c[i]:d}" for i in rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="tiny optimisation smoke test")
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--popsize", type=int, default=12)
    ap.add_argument("--variants", default="bl,sta,hyb")
    args = ap.parse_args()

    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    variants = args.variants.split(",")
    prev = None
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            prev = json.load(f)

    t0 = time.time()
    ablations = {}
    bests = {}
    if args.eval_only:
        if prev is None:
            sys.exit("no saved results; run without --eval-only first")
        for v in variants:
            bests[v] = (None, prev["ablations"]["variants"][v]["params"])
    else:
        gens = 2 if args.quick else args.gens
        pop = 4 if args.quick else args.popsize
        with mp.Pool(2) as pool:
            for v in variants:
                sc, p = optimise(v, pool, gens, pop, log, seed=1)
                bests[v] = (sc, p)

    # ---- variant comparison (train seeds only) --------------------------
    var_res = {}
    for v, (_, p) in bests.items():
        q = quick_eval(Maker(v, p))
        var_res[v] = {"params": p} | q
        log(f"[{v}] train robust {q['robust_score_train']:.4f} "
            + " ".join(f"{k}={val:.3f}" for k, val in q.items() if k != "robust_score_train"))
    winner = min(var_res, key=lambda v: var_res[v]["robust_score_train"])
    wp = var_res[winner]["params"]
    log(f"winner (train robust_score): {winner}")
    ablations["variants"] = var_res

    # ---- trade-off sweeps around each variant's best (train seeds) -------
    sweeps = {}
    for v, (_, p) in bests.items():
        knobs = {"bl": [("phi", [0.25, 0.5, 2, 4]), ("K", [0.5, 2]), ("db", [0, 2])],
                 "sta": [("eps", [0.1, 0.3, 3, 10]), ("k2", [0.3, 3]), ("k1", [0.5, 2]),
                         ("alpha", [None])],
                 "hyb": [("phi", [0.25, 4]), ("eps", [0.1, 10]), ("k2", [0.3, 3])]}[v]
        rows = []
        for knob, mults in knobs:
            for m in mults:
                q = dict(p)
                if knob == "alpha":
                    q["alpha"] = 1.0          # no pre-filter: raw z into the SMC
                    tag = "alpha=1 (no prefilter)"
                elif knob == "db" and m in (0, 2):
                    q["db"] = float(m)
                    tag = f"db={m}"
                else:
                    q[knob] = p[knob] * m
                    tag = f"{knob}x{m}"
                r = quick_eval(Maker(v, q))
                rows.append({"setting": tag} | r)
                log(f"  sweep {v} {tag:24s} robust {r['robust_score_train']:.4f} "
                    f"stat_act {r['stationary_activity_d0']:.3f} "
                    f"slow_mae {r['slow_strafe_mae_d0']:.3f} "
                    f"fast_mae {r['fast_strafe_mae_d0']:.3f} "
                    f"ovs {r['step_overshoot_px_avg']:.2f}")
        sweeps[v] = rows
    ablations["tradeoff_sweeps"] = sweeps

    # ---- textbook STA (no linear zone, no prefilter, no delay comp) ------
    tb = dict(var_res["sta"]["params"]) if "sta" in var_res else None
    if tb is not None:
        tb.update(alpha=1.0, eps=1e-3, db=0.0, gate=1e3, dhat=0.0, lead=0.0)
        r = quick_eval(Maker("sta", tb))
        ablations["textbook_sta"] = {"params": tb} | r
        log(f"  textbook STA (eps~0, no prefilter, no dead-time comp): robust "
            f"{r['robust_score_train']:.4f} stat_act {r['stationary_activity_d0']:.3f}")
    # delay-compensation ablation on winner
    for tag, upd in (("no_delay_comp(dhat=0)", {"dhat": 0.0}),
                     ("no_lead(lead=0)", {"lead": 0.0}),
                     ("dhat=2(matches deadtime_frames)", {"dhat": 2.0})):
        q = dict(wp)
        q.update(upd)
        r = quick_eval(Maker(winner, q))
        ablations.setdefault("winner_delay_ablation", {})[tag] = r
        log(f"  winner {tag:32s} robust {r['robust_score_train']:.4f} "
            f"d0 {r['train_mae_d0']:.3f} d1 {r['train_mae_d1']:.3f} d2 {r['train_mae_d2']:.3f}")

    # ---- full reports ---------------------------------------------------
    ref_rep = full_report(ReferenceController)
    cand_make = Maker(winner, wp)
    cand_rep = full_report(cand_make)
    rs = {}
    for nm, mk in (("reference", ReferenceController), ("candidate", cand_make)):
        rs[nm] = {"train": robust_score(mk, TRAIN_SEEDS)[0],
                  "test": robust_score(mk, TEST_SEEDS)[0]}
    for key in ("test_delay0", "test_delay1", "test_delay2"):
        log(format_report(f"reference {key}", ref_rep[key]))
        log(format_report(f"candidate[{winner}] {key}", cand_rep[key]))
    log(f"robust_score reference {rs['reference']}  candidate {rs['candidate']}")

    # ---- sanity traces ----------------------------------------------------
    traces = {}
    for d in (0, 2):
        for nm, mk in (("ref", ReferenceController), ("smc", cand_make)):
            traces[f"step_d{d}_{nm}"] = trace_text(mk, "step_response", 42, d, range(26, 60))
            traces[f"fast_d{d}_{nm}"] = trace_text(mk, "fast_strafe", 42, d, range(0, 40))
    for nm, mk in (("ref", ReferenceController), ("smc", cand_make)):
        traces[f"stationary_d0_{nm}"] = trace_text(mk, "stationary", 42, 0, range(100, 160))
    for k, v in traces.items():
        log(f"trace {k} (err/cmd x): {v}")

    summary = {}
    for d in (0, 1, 2):
        r, c = ref_rep[f"test_delay{d}"], cand_rep[f"test_delay{d}"]
        summary[f"delay{d}"] = {
            "ref_avg_mae": r["avg_mae"], "cand_avg_mae": c["avg_mae"],
            "mae_change_pct": 100.0 * (c["avg_mae"] - r["avg_mae"]) / r["avg_mae"],
            "ref": summarise(r), "cand": summarise(c)}

    out = {
        "name": "experiment_smc",
        "approach": ("Discrete sliding-mode control on a Smith-predicted (delay-compensated, "
                     "ego-compensated) error with a predict/correct pre-filter; variants: "
                     "boundary-layer SMC with alpha-beta equivalent control, super-twisting "
                     "(linear zone, conditional-integration anti-windup), hybrid "
                     "STA-integral + boundary-layer. Winner selected on train robust_score."),
        "winner_variant": winner,
        "params": wp,
        "fitness_definition": ("exp_harness.robust_score(make_controller, TRAIN_SEEDS) unmodified: "
                               "0.5*MAE_d0+0.3*MAE_d1+0.2*MAE_d2 + 0.05*mean step overshoot px "
                               "+ 0.3*mean stationary cmd activity; CMA-ES (opt_cmaes2.CMAES), "
                               f"popsize {args.popsize}, {args.gens} generations per variant, "
                               "sigmoid-bounded parameters"),
        "reference": ref_rep,
        "candidate": cand_rep,
        "robust_score": rs,
        "summary": summary,
        "ablations": ablations,
        "traces": traces,
        "cuda_port_notes": CUDA_NOTES,
        "caveats": CAVEATS,
        "wallclock_s": time.time() - t0,
    }
    if args.eval_only and prev is not None:
        out["fitness_definition"] = prev.get("fitness_definition", out["fitness_definition"])
    if not args.quick:
        with open(RESULTS_PATH, "w") as f:
            json.dump(out, f, indent=1)
        log(f"saved {RESULTS_PATH}")
    log(f"total {time.time() - t0:.0f}s")


CUDA_NOTES = {
    "state_per_axis": ["zhat (filtered delay-compensated error)",
                       "v (STA/hybrid integral = target velocity estimate) or vhat (bl observer)",
                       "residual (sub-pixel carry)", "uprev (last emitted int)",
                       "ring[8] of emitted ints (existing inflight ring can be widened to 8)"],
    "state_shared": ["ring head", "has_track", "prev_class"],
    "per_frame_math": [
        "fresh = track_break || !has_track; class_flip = prev_class>=0 && cls!=prev_class",
        "per axis: d = v (sta/hyb) or vhat (bl); zpred = zhat + d - uprev",
        "  if valid: z = (det - center) - inflight_sum(dhat)  [fractional, like inflight_sum]",
        "    fresh: zhat=z, v=vhat=0;  y&&class_flip: zhat=zpred;",
        "    else r=clamp(z-zpred,+-gate); zhat=zpred+alpha*r; (bl) vhat+=beta*r",
        "  else if has_track: zhat=zpred (coast)",
        "  s = zhat + lead*d; s = sign(s)*max(|s|-db,0)",
        "  bl : u = geq*vhat + kl*s + K*clamp(s/phi,-1,1)",
        "  sta: u = k1*(|s|<eps ? s*rsqrt(eps) : sign(s)*sqrt(|s|)) + v",
        "  hyb: u = K*clamp(s/phi,-1,1) + v",
        "vector clamp |u|<=max_step (sat flag)",
        "sta/hyb, valid frames, not y-on-class-flip: inc=k2*clamp(s/eps,-1,1); "
        "skip if sat && inc*u>0; v=clamp(v+inc,+-max_step)",
        "emit_mouse_delta per axis, push ints to ring, uprev=int",
    ],
    "float32": "all quantities are O(1..100) px; no accumulation besides v (clamped) and "
               "residual (bounded by emit); float32-safe. sqrt/rsqrt only for sta.",
    "rate_scaling": "none: the sim's target moves per frame index, not per ms; on the real rig "
                    "gains in px/frame would need the same rate rescale as today (confirm).",
}

CAVEATS = [
    "Textbook SMC guarantees (finite-time convergence, exact disturbance rejection, "
    "insensitivity to matched disturbances) assume continuous time, no delay and no "
    "measurement noise. Here the sign/sqrt terms act on a noisy, pre-filtered signal and "
    "a linear zone / boundary layer is needed, so the deployed law is effectively a "
    "nonlinear PI (+ alpha-beta observer) with saturating gains; only the 'integral of "
    "sign estimates the matched disturbance (target velocity)' property survives, and only "
    "asymptotically (no finite-time claim).",
    "Delay is handled by a Smith-style in-flight subtraction with ONE fixed assumed delay "
    "(dhat) for all plant delays 0/1/2; the lead parameter trades the plant_delay=0 metric "
    "(post-move error, optimum lead ~ -1) against delayed plants (optimum ~ delay-1).",
    "Track breaks reset the velocity/integral state (honest: a fresh track may be a "
    "different target); max_step bounded to [4,12] to respect the track-break slew limit.",
    "Class flips: the y sample of the flip frame is skipped. In sim.py a flip is a one-frame "
    "7.5 px spike; on the real rig a flip may be a persistent aim-point change, in which "
    "case skipping one sample only delays re-targeting by one frame (to confirm on rig).",
    "Frame period / rate_scale are ignored: in sim.py the target moves per frame index, so "
    "per-frame gains are already correct; real-time behaviour under stalls is untested.",
]


if __name__ == "__main__":
    main()
