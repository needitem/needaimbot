#!/usr/bin/env python3
"""Dual-rate controller experiment: slow loop at detection rate (~143 fps)
plus a trivial fast loop emitting at the 1 kHz mouse rate (K=7 ticks/frame).

Slow loop (once per detection frame, would live in the CUDA kernel):
  * ego-compensated world-frame position measurement
        T_meas = (det - screen_c) + (C_emitted_total - inflight(Da))
    where inflight(Da) = commands emitted during the last Da frames (assumed
    not yet visible; Da is ONE fixed tunable, never told the plant delay),
  * per-axis alpha-beta tracker (expanding-memory start-up gains, coasting
    with velocity decay on missed frames, y update skipped on the class-flip
    frame, re-init on track_break like production's fresh_track),
  * a per-frame plan: position correction  corr = clamp(kp*g(E)),
        E = p + L*v - C_emitted_total          (error after in-flight lands)
    and a velocity stream  vs = kv * v  (px per frame).
Fast loop (per 1 ms tick, host mouse thread, no measurement):
    out_j = corr * w[j] + vs / K  (+ residual carry, trunc to int)
  w = per-profile weights (geometric rho^j normalised; rho=1 uniform,
  rho->0 everything at tick 0; or min-jerk).

A second variant ("refspread") uses the production controller
(sim.compute_aim_movement via ReferenceController) as the slow loop and only
spreads its per-frame output over the ticks (+ optional extra velocity
stream gain).

Usage:
  python3 bench/closedloop/experiment_dualrate.py            # optimise + report
  python3 bench/closedloop/experiment_dualrate.py --eval-only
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
                         episode_metrics, TRAIN_SEEDS, TEST_SEEDS, TRAJ_LIST)
from sim import emit_mouse_delta  # noqa: E402
from opt_cmaes2 import CMAES, sigmoid, inv_sigmoid  # noqa: E402

RESULTS = os.path.join(HERE, "experiment_dualrate_results.json")
K_FAST = 7


# ----------------------------------------------------------------------------
# Shaping profiles
# ----------------------------------------------------------------------------
def profile_weights(K, rho, kind="geom"):
    if K == 1:
        return [1.0]
    if kind == "minjerk":
        s = lambda t: 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5  # noqa: E731
        w = [s((j + 1) / K) - s(j / K) for j in range(K)]
    elif kind == "impulse":
        w = [1.0] + [0.0] * (K - 1)
    else:
        rho = max(1e-4, min(1.0, rho))
        w = [rho ** j for j in range(K)]
    t = sum(w)
    return [x / t for x in w]


# ----------------------------------------------------------------------------
# Candidate: clean alpha-beta estimator + dual-rate plan
# ----------------------------------------------------------------------------
DR_PARAMS = [  # name, lo, hi, x0
    ("alpha",     0.02, 0.9,  0.35),   # position gain of alpha-beta
    ("beta",      0.002, 0.3, 0.04),   # velocity gain (px/frame per px innovation)
    ("sched",     0.0,  1.0,  0.5),    # expanding-memory start-up gain blend
    ("da",        0.0,  3.0,  1.0),    # assumed invisible window (frames)
    ("lead",      0.0,  4.0,  1.0),    # prediction horizon for E (frames)
    ("kp",        0.1,  1.0,  0.6),    # per-frame position correction gain
    ("soft",      0.0,  6.0,  1.0),    # gain softness: g(E)=E*|E|/(|E|+soft)
    ("deadband",  0.0,  2.0,  0.3),    # |E| below -> no correction
    ("max_step",  3.0,  30.0, 10.0),   # per-frame correction clamp (px)
    ("rho",       0.05, 1.0,  0.6),    # shaping profile ratio
    ("kv",        0.0,  1.5,  1.0),    # velocity stream gain
    ("coast",     0.0,  1.0,  0.8),    # velocity decay per missed frame
]


class DualRateController:
    """Only uses Obs fields. step() returns K (dx,dy) pairs (tuple if K==1)."""

    def __init__(self, params, K=K_FAST, profile="geom", stream=True,
                 coast=True, tb_reset=True, class_skip=True):
        self.p = dict(params)
        self.K = int(K)
        self.profile = profile
        self.stream = stream          # False: velocity part emitted with correction profile
        self.coast_on = coast         # False: emit nothing on missed frames
        self.tb_reset = tb_reset
        self.class_skip = class_skip
        self.w = profile_weights(self.K, self.p["rho"], profile)
        self.reset()

    def reset(self):
        self.hist = []                 # per-tick emitted (dx, dy)
        self.C = [0.0, 0.0]            # cumulative emitted
        self.pos = [0.0, 0.0]
        self.vel = [0.0, 0.0]
        self.n = 0                     # measurements since (re)init
        self.res = [0.0, 0.0]
        self.prev_class = -1

    # commands emitted in the last `frames` frames (fractional) = not yet visible
    def _inflight(self, frames):
        ticks = max(0.0, frames) * self.K
        n = int(ticks)
        fr = ticks - n
        h = self.hist
        sx = sy = 0.0
        L = len(h)
        for k in range(1, min(n, L) + 1):
            sx += h[L - k][0]
            sy += h[L - k][1]
        if fr > 0 and n + 1 <= L:
            sx += fr * h[L - n - 1][0]
            sy += fr * h[L - n - 1][1]
        return sx, sy

    def step(self, obs: Obs):
        p = self.p
        K = self.K
        if obs.track_break and self.tb_reset:
            self.n = 0
        class_changed = (self.prev_class >= 0 and obs.target_class != self.prev_class)
        self.prev_class = obs.target_class

        if obs.valid:
            ix, iy = self._inflight(p["da"])
            meas = (obs.det_x - obs.screen_cx + self.C[0] - ix,
                    obs.det_y - obs.screen_cy + self.C[1] - iy)
            if self.n == 0:
                self.pos = list(meas)
                self.vel = [0.0, 0.0]
                self.n = 1
            else:
                self.n += 1
                nn = self.n
                a = max(p["alpha"], p["sched"] * 2.0 * (2 * nn - 1) / (nn * (nn + 1)))
                b = max(p["beta"], p["sched"] * 6.0 / (nn * (nn + 1)))
                a = min(a, 1.0)
                for ax in (0, 1):
                    pred = self.pos[ax] + self.vel[ax]
                    if ax == 1 and class_changed and self.class_skip:
                        self.pos[ax] = pred
                        continue
                    r = meas[ax] - pred
                    self.pos[ax] = pred + a * r
                    self.vel[ax] += b * r
        else:
            if self.n > 0:
                for ax in (0, 1):
                    self.pos[ax] += self.vel[ax]
                    self.vel[ax] *= p["coast"]
            if not self.coast_on or self.n == 0:
                return self._emit([0.0, 0.0], [0.0, 0.0])

        if self.n == 0:
            return self._emit([0.0, 0.0], [0.0, 0.0])

        # plan
        E = [self.pos[ax] + p["lead"] * self.vel[ax] - self.C[ax] for ax in (0, 1)]
        mag = math.hypot(E[0], E[1])
        if mag < p["deadband"] or mag < 1e-9:
            corr = [0.0, 0.0]
        else:
            g = p["kp"] * mag / (mag + p["soft"]) if p["soft"] > 0 else p["kp"]
            corr = [E[0] * g, E[1] * g]
            cm = math.hypot(corr[0], corr[1])
            if cm > p["max_step"]:
                s = p["max_step"] / cm
                corr = [corr[0] * s, corr[1] * s]
        vs = [p["kv"] * self.vel[0], p["kv"] * self.vel[1]]
        return self._emit(corr, vs)

    def _emit(self, corr, vs):
        K = self.K
        out = []
        for j in range(K):
            if self.stream:
                mx = corr[0] * self.w[j] + vs[0] / K
                my = corr[1] * self.w[j] + vs[1] / K
            else:
                mx = (corr[0] + vs[0]) * self.w[j]
                my = (corr[1] + vs[1]) * self.w[j]
            dx, self.res[0] = emit_mouse_delta(mx, self.res[0])
            dy, self.res[1] = emit_mouse_delta(my, self.res[1])
            out.append((dx, dy))
            self.hist.append((dx, dy))
            self.C[0] += dx
            self.C[1] += dy
        if len(self.hist) > 8 * K:
            del self.hist[:len(self.hist) - 8 * K]
        return out if K > 1 else out[0]


# ----------------------------------------------------------------------------
# Variant B: production controller as slow loop, output spread over ticks
# ----------------------------------------------------------------------------
RS_PARAMS = [
    ("rho",  0.05, 1.0, 0.5),   # shaping profile for the reference move
    ("kv",   -0.5, 1.5, 0.3),   # extra velocity stream gain (uses state.vel)
]


class RefSpreadController:
    def __init__(self, params, K=K_FAST, profile="geom"):
        self.p = dict(params)
        self.K = int(K)
        self.ref = ReferenceController()
        self.w = profile_weights(self.K, self.p["rho"], profile)
        self.reset()

    def reset(self):
        self.ref.reset()
        self.res = [0.0, 0.0]

    def step(self, obs):
        K = self.K
        mv = self.ref.step(obs)          # integer per-frame command (incl. its own residual)
        s = self.ref.state
        vx = self.p["kv"] * s.vel_x if obs.valid else 0.0
        vy = self.p["kv"] * s.vel_y if obs.valid else 0.0
        out = []
        tot = [0, 0]
        for j in range(K):
            mx = mv[0] * self.w[j] + vx / K
            my = mv[1] * self.w[j] + vy / K
            dx, self.res[0] = emit_mouse_delta(mx, self.res[0])
            dy, self.res[1] = emit_mouse_delta(my, self.res[1])
            out.append((dx, dy))
            tot[0] += dx
            tot[1] += dy
        # keep the reference's in-flight ring consistent with what was emitted
        i = (s.inflight_head - 1) % len(s.inflight_x)
        s.inflight_x[i] = float(tot[0])
        s.inflight_y[i] = float(tot[1])
        return out if K > 1 else out[0]


# ----------------------------------------------------------------------------
# Optimisation
# ----------------------------------------------------------------------------
def decode(z, specs):
    return {nm: lo + sigmoid(float(z[i])) * (hi - lo) for i, (nm, lo, hi, _) in enumerate(specs)}


def encode(vals, specs):
    return np.array([inv_sigmoid((vals[nm] - lo) / (hi - lo)) for nm, lo, hi, _ in specs])


def make_factory(kind, params, K, **kw):
    if kind == "dualrate":
        return lambda: DualRateController(params, K, **kw)
    if kind == "refspread":
        return lambda: RefSpreadController(params, K, **kw)
    if kind == "reference":
        return ReferenceController
    raise ValueError(kind)


def fitness(kind, params, K=K_FAST):
    """robust_score at K plus a chatter correction: cmd_activity is per tick,
    so at K=7 the harness's 0.3*chatter penalty is 7x weaker per frame than at
    K=1; add 0.3*(K-1)*chatter to restore the per-frame weight."""
    sc, evs = robust_score(make_factory(kind, params, K), TRAIN_SEEDS, subticks=K)
    chatter = sum(evs[d]["stationary_cmd_activity"] for d in evs) / 3.0
    return sc + 0.3 * (K - 1) * chatter, sc


def _fit_worker(args):
    kind, specs, z = args
    params = decode(z, specs)
    try:
        f, sc = fitness(kind, params)
    except Exception as e:  # pragma: no cover
        print("eval error", e, flush=True)
        f, sc = 1e9, 1e9
    return f, sc


def optimise(kind, specs, popsize, gens, x0=None, seed=0, log=print):
    np.random.seed(seed)
    z0 = encode(x0 or {nm: v for nm, _, _, v in specs}, specs)
    es = CMAES(z0, sigma0=0.6, popsize=popsize)
    best = (float("inf"), None, None)
    f0, sc0 = fitness(kind, decode(z0, specs))
    best = (f0, decode(z0, specs), sc0)
    log(f"[{kind}] x0 fitness {f0:.4f} (robust {sc0:.4f})")
    t0 = time.time()
    with mp.Pool(2) as pool:
        for g in range(gens):
            zs = es.ask()
            res = pool.map(_fit_worker, [(kind, specs, z) for z in zs])
            fs = [r[0] for r in res]
            es.tell(zs, fs)
            i = int(np.argmin(fs))
            if fs[i] < best[0]:
                best = (fs[i], decode(zs[i], specs), res[i][1])
            log(f"[{kind}] gen {g + 1}/{gens} best-in-gen {fs[i]:.4f} best {best[0]:.4f} "
                f"(robust {best[2]:.4f}) sigma {es.sigma:.3f} t={time.time() - t0:.0f}s")
    log(f"[{kind}] best params {json.dumps({k: round(v, 4) for k, v in best[1].items()})}")
    return best


# ----------------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------------
def trace(factory, traj, seed, delay, K, lo, hi):
    ep = run_episode(factory(), traj, seed, 300, delay, K)
    return {"traj": traj, "seed": seed, "delay": delay, "K": K,
            "frames": [lo, hi], "track_breaks": ep.track_breaks,
            "ex": [round(v, 2) for v in ep.ex[lo * K:hi * K]],
            "cmd_x": ep.cmd_x[lo * K:hi * K]}


def track_breaks(factory, traj, K, delay, seeds=TRAIN_SEEDS):
    return sum(run_episode(factory(), traj, s, 300, delay, K).track_breaks for s in seeds) / len(seeds)


def per_traj_mae(ev):
    return {t: round(m["mae"], 3) for t, m in ev["per_traj"].items()}


def summary_block(rep):
    out = {}
    for d in (0, 1, 2):
        ev = rep[f"test_delay{d}"]
        out[f"delay{d}"] = {
            "avg_mae": ev["avg_mae"], "avg_rms": ev["avg_rms"], "avg_p95": ev["avg_p95"],
            "per_traj_mae": per_traj_mae(ev),
            "step_overshoot_px": ev["step_overshoot_px"],
            "step_overshoot_pct": ev["step_overshoot_pct"],
            "step_settle_frames": ev["step_settle_frames"],
            "avg_osc_pct": ev["avg_osc_pct"],
            "avg_cmd_reversal_pct": ev["avg_cmd_reversal_pct"],
            "stationary_cmd_activity": ev["stationary_cmd_activity"],
            "stationary_cmd_activity_per_frame": ev["stationary_cmd_activity"] * ev["subticks"],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--rs-gens", type=int, default=8)
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)

    t_start = time.time()
    prev = None
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            prev = json.load(f)

    if args.eval_only:
        if prev is None:
            sys.exit("no saved results; run without --eval-only first")
        best_dr = prev["params"]
        best_rs = prev["ablations"]["refspread_variant"]["params"]
        opt_log = prev.get("optimisation", {})
    else:
        t = time.time()
        fitness("dualrate", {nm: v for nm, _, _, v in DR_PARAMS})
        log(f"one fitness evaluation (K=7, 3 delays, 5 seeds, 6 trajs): {time.time() - t:.1f}s")
        f_rs, best_rs, sc_rs = optimise("refspread", RS_PARAMS, 8, args.rs_gens, log=log)
        f_dr, best_dr, sc_dr = optimise("dualrate", DR_PARAMS, args.pop, args.gens, log=log)
        opt_log = {"dualrate": {"fitness": f_dr, "robust_k7": sc_dr, "pop": args.pop, "gens": args.gens},
                   "refspread": {"fitness": f_rs, "robust_k7": sc_rs, "pop": 8, "gens": args.rs_gens}}

    log("=== final evaluation ===")
    ref = {"k1": full_report(ReferenceController, 1), "k7": full_report(ReferenceController, 7)}
    cand = {"k1": full_report(make_factory("dualrate", best_dr, 1), 1),
            "k7": full_report(make_factory("dualrate", best_dr, 7), 7)}
    for lab, rep in (("reference", ref), ("candidate", cand)):
        for k in ("k1", "k7"):
            for key in ("test_delay0", "test_delay1", "test_delay2"):
                log(format_report(f"{lab} {k} {key}", rep[k][key]))

    rs = {}
    for lab, kind, prm in (("reference", "reference", None), ("candidate", "dualrate", best_dr),
                           ("refspread", "refspread", best_rs)):
        rs[lab] = {}
        for split, seeds in (("train", TRAIN_SEEDS), ("test", TEST_SEEDS)):
            for K in (1, 7):
                rs[lab][f"{split}_k{K}"] = robust_score(make_factory(kind, prm, K), seeds, K)[0]
    log("robust_score " + json.dumps(rs, indent=1))

    # ---------------- ablations (train seeds only for selection-type questions)
    abl = {}
    def ev3(factory, K, seeds=TRAIN_SEEDS):
        return {f"delay{d}": round(evaluate(factory, seeds, d, K)["avg_mae"], 4) for d in (0, 1, 2)}

    def ev_full(factory, K, seeds=TRAIN_SEEDS):
        o = {}
        for d in (0, 1, 2):
            e = evaluate(factory, seeds, d, K)
            o[f"delay{d}"] = {"avg_mae": round(e["avg_mae"], 4), "per_traj_mae": per_traj_mae(e),
                              "step_overshoot_px": round(e["step_overshoot_px"], 3),
                              "step_settle_frames": e["step_settle_frames"],
                              "stationary_cmd_activity": round(e["stationary_cmd_activity"], 4)}
        return o

    # inter-frame gap: reference K=1 vs K=7 vs refspread vs candidate, per trajectory (train)
    abl["interframe_gap_train"] = {
        "reference_k1": ev_full(ReferenceController, 1),
        "reference_k7": ev_full(ReferenceController, 7),
        "refspread_k7": ev_full(make_factory("refspread", best_rs, 7), 7),
        "candidate_k1": ev_full(make_factory("dualrate", best_dr, 1), 1),
        "candidate_k7": ev_full(make_factory("dualrate", best_dr, 7), 7),
    }
    abl["refspread_variant"] = {"params": best_rs,
                                "note": "production controller as slow loop, its per-frame integer "
                                        "output spread with geometric profile + kv*vel stream"}
    # profile shape at fixed other params
    prof = {}
    for nm, kw in (("impulse_tick0", {"profile": "impulse"}),
                   ("geom_rho0.3", {"profile": "geom", "rho": 0.3}),
                   ("geom_rho0.6", {"profile": "geom", "rho": 0.6}),
                   ("uniform", {"profile": "geom", "rho": 1.0}),
                   ("minjerk", {"profile": "minjerk"}),
                   ("tuned", {})):
        prm = dict(best_dr)
        if "rho" in kw:
            prm["rho"] = kw.pop("rho")
        prof[nm] = ev_full(make_factory("dualrate", prm, 7, **kw), 7)
    abl["profile_k7_train"] = prof
    # velocity stream vs velocity emitted with the correction profile
    abl["no_velocity_stream_k7_train"] = ev_full(make_factory("dualrate", best_dr, 7, stream=False), 7)
    abl["all_at_tick0_k7_train"] = ev_full(make_factory("dualrate", best_dr, 7, profile="impulse",
                                                        stream=False), 7)
    # coasting through misses
    abl["coasting"] = {}
    for K in (1, 7):
        abl["coasting"][f"k{K}_on"] = ev3(make_factory("dualrate", best_dr, K), K)
        abl["coasting"][f"k{K}_off"] = ev3(make_factory("dualrate", best_dr, K, coast=False), K)
    abl["class_skip_off_k7"] = ev3(make_factory("dualrate", best_dr, 7, class_skip=False), 7)
    abl["track_break_reset_off_k7"] = ev3(make_factory("dualrate", best_dr, 7, tb_reset=False), 7)
    # assumed delay sweep
    abl["da_sweep_k7"] = {}
    for da in (0.0, 0.5, 1.0, 1.5, 2.0):
        prm = dict(best_dr, da=da)
        abl["da_sweep_k7"][f"da{da}"] = ev3(make_factory("dualrate", prm, 7), 7)
    # max_step sweep with track breaks on step / fast strafe
    ms = {}
    for m in (6.0, 10.0, 14.0, 20.0, 30.0):
        prm = dict(best_dr, max_step=m)
        f = make_factory("dualrate", prm, 7)
        o = {}
        for d in (0, 2):
            e = evaluate(f, TRAIN_SEEDS, d, 7)
            o[f"delay{d}"] = {"avg_mae": round(e["avg_mae"], 4),
                              "step_mae": round(e["per_traj"]["step_response"]["mae"], 3),
                              "step_overshoot_px": round(e["step_overshoot_px"], 2),
                              "step_settle_frames": e["step_settle_frames"],
                              "step_track_breaks": track_breaks(f, "step_response", 7, d),
                              "fast_strafe_track_breaks": track_breaks(f, "fast_strafe", 7, d)}
        ms[f"max_step{m}"] = o
    abl["max_step_sweep_k7_train"] = ms
    abl["track_breaks_per_episode_train"] = {
        lab: {f"{t}_d{d}": track_breaks(fac, t, K, d)
              for t in ("step_response", "fast_strafe") for d in (0, 2)}
        for lab, fac, K in (("reference_k1", ReferenceController, 1),
                            ("reference_k7", ReferenceController, 7),
                            ("candidate_k1", make_factory("dualrate", best_dr, 1), 1),
                            ("candidate_k7", make_factory("dualrate", best_dr, 7), 7))}

    # traces (sanity)
    traces = []
    for fac, lab in ((make_factory("dualrate", best_dr, 7), "candidate"),
                     (ReferenceController, "reference")):
        for d in (0, 2):
            tr = trace(fac, "step_response", 42, d, 7, 28, 48)
            tr["controller"] = lab
            traces.append(tr)
            tr = trace(fac, "fast_strafe", 42, d, 7, 100, 106)
            tr["controller"] = lab
            traces.append(tr)
    abl["traces_seed42"] = traces

    def pct(a, b):
        return 100.0 * (a - b) / b

    summary = {}
    for K in ("k1", "k7"):
        r, c = summary_block(ref[K]), summary_block(cand[K])
        summary[K] = {"reference": r, "candidate": c,
                      "avg_mae_change_pct": {d: pct(c[d]["avg_mae"], r[d]["avg_mae"])
                                             for d in ("delay0", "delay1", "delay2")}}
    robust = {"reference": {"train": {"k1": rs["reference"]["train_k1"], "k7": rs["reference"]["train_k7"]},
                            "test": {"k1": rs["reference"]["test_k1"], "k7": rs["reference"]["test_k7"]}},
              "candidate": {"train": {"k1": rs["candidate"]["train_k1"], "k7": rs["candidate"]["train_k7"]},
                            "test": {"k1": rs["candidate"]["test_k1"], "k7": rs["candidate"]["test_k7"]}},
              "refspread": {"train": {"k1": rs["refspread"]["train_k1"], "k7": rs["refspread"]["train_k7"]},
                            "test": {"k1": rs["refspread"]["test_k1"], "k7": rs["refspread"]["test_k7"]}}}

    out = {
        "name": "dualrate",
        "approach": ("Dual-rate: per-frame slow loop = ego-compensated world-frame alpha-beta "
                     "tracker (assumed invisible window da, coasting, class-flip skip, "
                     "track_break re-init) producing a plan {position correction, velocity "
                     "stream}; 1 kHz fast loop spreads the correction with a geometric profile "
                     "and streams v/K per tick with residual carry."),
        "params": best_dr,
        "fitness_definition": ("robust_score(factory, TRAIN_SEEDS, subticks=7) + 0.3*(7-1)*mean "
                               "stationary cmd_activity (restores per-frame chatter weight, since "
                               "cmd_activity is averaged per tick). CMA-ES (opt_cmaes2.CMAES, "
                               "sigmoid-bounded), Pool(2)."),
        "optimisation": opt_log,
        "reference": ref,
        "candidate": cand,
        "robust_score": robust,
        "summary": summary,
        "ablations": abl,
        "cuda_port_notes": CUDA_NOTES,
        "caveats": CAVEATS,
        "wall_clock_s": time.time() - t_start,
    }
    with open(RESULTS, "w") as f:
        json.dump(out, f, indent=1)
    log(f"saved {RESULTS} ({time.time() - t_start:.0f}s)")


CUDA_NOTES = {
    "slow_loop_state": ("per axis: pos, vel (alpha-beta, float), n_meas (int), prev_class; global: "
                        "C_emitted (cumulative emitted counts, int64/double), ring of per-tick "
                        "emitted counts covering >= da frames (or per-frame sums + the host's "
                        "report of what it actually emitted), residual carry lives on the host."),
    "slow_loop_math": ("if track_break: n=0. meas = det - screen_c + C_emitted - inflight(da). "
                       "n==0: pos=meas, vel=0. else: pred=pos+vel; r=meas-pred; "
                       "a=max(alpha, sched*2(2n-1)/(n(n+1))), b=max(beta, sched*6/(n(n+1))); "
                       "pos=pred+a*r; vel+=b*r (y: pos=pred on class-change frame). missed: "
                       "pos+=vel; vel*=coast. E=pos+lead*vel-C_emitted; corr=E*kp*|E|/(|E|+soft) "
                       "(0 if |E|<deadband), clamp |corr|<=max_step; vs=kv*vel."),
    "plan_struct": ("struct AimPlan { uint32 seq; float corr_x, corr_y; float vs_x, vs_y; "
                    "uint8 profile_id_or_rho_q8; } -- 21 bytes, written once per frame. "
                    "C_emitted must be the host's authoritative count, so the host returns "
                    "the emitted totals (or the GPU keeps C as sum of planned corr+vs, which "
                    "differs from emitted only by the residual < 1 count)."),
    "fast_loop_per_tick": ("on new plan: j=0, latch corr, vs; per 1 ms tick: "
                           "mx = corr_x*w[j] + vs_x/K + res_x; dx=trunc(mx); res_x=mx-dx "
                           "(same for y); j=min(j+1,K-1) -> after K ticks only the stream continues "
                           "(w[j]=0 for j>=K) so a late/stalled frame keeps following at vs; "
                           "missed frames: slow loop still publishes a coast plan. w[] is a "
                           "precomputed 8-entry table. ~6 flops per tick per axis."),
    "host_thread_changes": ("Makcu sender thread becomes a 1 kHz timer loop (clock_nanosleep "
                            "absolute deadlines, SCHED_FIFO already in place) reading the latest "
                            "AimPlan via a seqlock/atomic double-buffer; emits a move only when "
                            "dx|dy != 0. K should be derived from the measured frame period "
                            "(period_ms/1ms), not hard-coded."),
}

CAVEATS = [
    "The harness takes the detection once per frame at tick 0, so spreading motion within a frame "
    "cannot change the frame-to-frame apparent displacement the track-break model sees; track-break "
    "effects of smoother motion are therefore not measurable here (only per-frame slew matters).",
    "Trajectories are indexed by frame, not by time: a 8-15 ms stall frame does not make the target "
    "move further. The candidate therefore works in per-frame units and ignores period_ms; a real "
    "port should scale vel by dt and K by period/1 ms. Stalls are not modelled as extra ticks.",
    "cmd_activity is averaged per tick at K=7 (7x smaller than per-frame); the fitness adds the "
    "missing 6/7 weight. Unmodified robust_score is reported at K=1 and K=7.",
    "plant_delay in the harness is a whole number of frames; the real 10.2 ms ~= 1.5 frames is in "
    "between; da is a single fixed value scored at delays 0/1/2.",
    "track_break in the harness has no effect on the detection itself; the candidate re-initialises "
    "its tracker on track_break (production semantics); ablation track_break_reset_off shows the "
    "effect of ignoring it, which would be unsafe in reality (target switch).",
]


if __name__ == "__main__":
    main()
