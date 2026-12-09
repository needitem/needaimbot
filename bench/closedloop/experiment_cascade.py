#!/usr/bin/env python3
"""Cascaded (outer position loop -> inner relative-velocity loop) aim controller.

Plant per axis (harness, delay d unknown to the controller):
    e[k+1] = e[k] + w[k] - u[k-d]       e = target - crosshair (px),
                                         w = target world motion (px/frame)
Architecture (per axis, vector slew clamp on the sum):

  estimator   world-velocity estimate v_hat and filtered screen position x_hat,
              both ego-compensated with an ASSUMED delay D (tunable, fractional):
              the command that becomes visible in detection k is u[k-1-D]
              (ring lag 1+D); the last D commands are still in flight.
                predict : x_hat += v_hat - u_seen          (u_seen = ring lag 1+D)
                update  : r = z - x_hat ; x_hat += a*r ; v_hat += b*r       ('ab')
                          (variants: 'ls' = LS slope over <=8 ego-comp positions,
                                     'ema' = median3 + EMA of ego-comp deltas)
  outer loop  e_now  = x_hat - sum(in-flight last D commands)
              e_pred = e_now + L * v_ff
              v_dem  = sign(e) * min(kp*|e|^2/(|e|+soft), sqrt(2*A*|e|), max_step)
              (linear near 0, constant-deceleration sqrt profile, slew-saturated)
  inner loop  regulates the RELATIVE (screen-space) velocity s = de/dt towards
              -v_dem.  s_meas = EMA of raw screen deltas (deliberately NOT
              ego-compensated: it *is* the relative velocity).
                eps = s_meas + v_dem
                u   = v_ff + v_dem + Kv*eps + Ki*I        (v_ff = target velocity FF,
                                                           the disturbance estimate)
                I  += eps unless the command saturates (conditional-integration
                      anti-windup), |I| <= Imax.
              Kv = Ki = 0 is the "inner loop only as feedforward" ablation.

Only Obs fields are used.  O(1) state per axis: x_hat, v_hat, s_meas, I, z_prev,
residual + an 8-entry command ring (shared) (+ 8-entry position ring for 'ls').

Usage:
  python3 bench/closedloop/experiment_cascade.py            # full run
  python3 bench/closedloop/experiment_cascade.py --eval-only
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
from sim import emit_mouse_delta                       # noqa: E402
from exp_harness import (Obs, ReferenceController, run_episode, evaluate,  # noqa: E402
                         robust_score, full_report, format_report,
                         TRAIN_SEEDS, TEST_SEEDS, episode_metrics)
from opt_cmaes2 import CMAES                           # noqa: E402

RESULTS_PATH = os.path.join(HERE, "experiment_cascade_results.json")
RING = 8


# ----------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    est="ab",          # 'ab' | 'ls' | 'ema'
    alpha=0.25,        # position correction gain
    beta=0.03,         # velocity correction gain ('ab')
    ls_n=8,            # 'ls' window (<=8)
    v_ema=0.15,        # 'ema'/'ls' velocity smoothing
    D=0.0,             # assumed plant delay (frames, fractional) for ego-comp
    gate=12.0,         # innovation outlier gate (px)
    kp=0.6,            # outer linear gain
    soft=0.5,          # outer softness (px)
    A=4.0,             # outer decel (px/frame^2) for sqrt profile
    L=0.0,             # lead (frames) applied to e via v_ff
    max_step=10.0,     # vector slew limit (px/frame)
    ff_gain=1.0,       # gain on v_hat in the command
    vgate=0.3,         # FF soft gate: v_ff = ff_gain*v*|v|/(|v|+vgate)
    Kv=0.0,            # inner P gain on relative-velocity error
    Ki=0.0,            # inner I gain
    Imax=4.0,          # integrator clamp
    s_ema=0.3,         # screen (relative) velocity EMA
    keep_vel_on_break=0,
    coast=1,           # on miss: keep commanding from prediction
    sched=1,           # growing-memory start-up gains after (re)start
)


class CascadeController:
    def __init__(self, **p):
        self.p = dict(DEFAULTS)
        self.p.update(p)
        self.reset()

    def reset(self):
        self.ring_x = [0.0] * RING
        self.ring_y = [0.0] * RING
        self.head = 0
        self.init = False
        self.xh = [0.0, 0.0]
        self.vh = [0.0, 0.0]
        self.vls = [0.0, 0.0]
        self.sm = [0.0, 0.0]
        self.I = [0.0, 0.0]
        self.zprev = [None, None]
        self.res = [0.0, 0.0]
        self.rej = [0, 0]
        self.n = [0, 0]
        self.prev_class = -1
        self.pos_ring = [[None] * RING, [None] * RING]   # ego-comp positions ('ls')
        self.med = [[], []]
        self.mprev = [None, None]

    # ring helpers (lag 1 = most recent command)
    def _at(self, ring, lag):
        lag = min(max(lag, 1.0), float(RING - 1))
        n = int(math.floor(lag))
        f = lag - n
        a = ring[(self.head - n) % RING]
        if f > 0.0:
            a = (1.0 - f) * a + f * ring[(self.head - n - 1) % RING]
        return a

    def _sum(self, ring, frames):
        w = min(max(frames, 0.0), float(RING - 2))
        n = int(math.floor(w))
        s = 0.0
        for k in range(1, n + 1):
            s += ring[(self.head - k) % RING]
        f = w - n
        if f > 0.0:
            s += f * ring[(self.head - n - 1) % RING]
        return s

    def _reset_axis(self, i, z):
        p = self.p
        self.xh[i] = z
        if not p["keep_vel_on_break"]:
            self.vh[i] = 0.0
            self.vls[i] = 0.0
        self.sm[i] = 0.0
        self.I[i] = 0.0
        self.zprev[i] = z
        self.rej[i] = 0
        self.n[i] = 1
        pr = self.pos_ring[i]
        for k in range(RING):
            pr[k] = None
        pr[0] = z
        self.med[i] = [z]
        self.mprev[i] = z

    def step(self, obs: Obs):
        p = self.p
        D = p["D"]
        rings = (self.ring_x, self.ring_y)
        # ---- 1. predict (ego-compensated): command newly visible in z_k = lag 1+D
        if self.init:
            for i in (0, 1):
                seen = self._at(rings[i], 1.0 + D)
                self.xh[i] += self.vh[i] - seen
                if p["est"] == "ls":
                    pr = self.pos_ring[i]
                    for k in range(RING - 1, 0, -1):
                        pr[k] = None if pr[k - 1] is None else pr[k - 1] - seen
                    pr[0] = None
                if p["est"] == "ema" and self.mprev[i] is not None:
                    self.mprev[i] -= seen
                    self.med[i] = [m - seen for m in self.med[i]]
        # ---- 2. update
        if obs.valid:
            z = (obs.det_x - obs.screen_cx, obs.det_y - obs.screen_cy)
            if obs.track_break or not self.init:
                self._reset_axis(0, z[0])
                self._reset_axis(1, z[1])
                self.init = True
            else:
                class_changed = (self.prev_class >= 0 and obs.target_class != self.prev_class)
                for i in (0, 1):
                    if i == 1 and class_changed:
                        self.zprev[1] = None            # skip y this frame
                        continue
                    self._update_axis(i, z[i])
            self.prev_class = obs.target_class
        else:
            for i in (0, 1):
                self.zprev[i] = None
        if not self.init or (not obs.valid and not p["coast"]):
            self._push(0, 0)
            return 0, 0
        # ---- 3. outer + inner
        u = [0.0, 0.0]
        eps = [0.0, 0.0]
        for i in (0, 1):
            e_now = self.xh[i] - self._sum(rings[i], D)
            v = self.vh[i]
            av = abs(v)
            v_ff = p["ff_gain"] * v * av / (av + p["vgate"] + 1e-9)
            e = e_now + p["L"] * v_ff
            ae = abs(e)
            vd = min(p["kp"] * ae * ae / (ae + p["soft"] + 1e-9),
                     math.sqrt(2.0 * p["A"] * ae), p["max_step"])
            vd = math.copysign(vd, e)
            eps[i] = self.sm[i] + vd
            u[i] = v_ff + vd + p["Kv"] * eps[i] + p["Ki"] * self.I[i]
        mag = math.hypot(u[0], u[1])
        sat = mag > p["max_step"]
        if sat:
            s = p["max_step"] / mag
            u[0] *= s
            u[1] *= s
        elif p["Ki"] > 0.0:
            for i in (0, 1):
                self.I[i] = min(max(self.I[i] + eps[i], -p["Imax"]), p["Imax"])
        dx, self.res[0] = emit_mouse_delta(u[0], self.res[0])
        dy, self.res[1] = emit_mouse_delta(u[1], self.res[1])
        self._push(dx, dy)
        return dx, dy

    def _update_axis(self, i, z):
        p = self.p
        r = z - self.xh[i]
        if abs(r) > p["gate"]:
            self.rej[i] += 1
            if self.rej[i] >= 2:
                self._reset_axis(i, z)
            return
        self.rej[i] = 0
        # screen-space (relative) velocity for the inner loop
        if self.zprev[i] is not None:
            self.sm[i] += p["s_ema"] * ((z - self.zprev[i]) - self.sm[i])
        self.zprev[i] = z
        # growing-memory (least-squares) start-up schedule after a (re)start,
        # fading to the steady-state gains: O(1), one counter per axis.
        n = self.n[i] = min(self.n[i] + 1, 1000)
        a_n = 2.0 * (2 * n - 1) / (n * (n + 1.0))
        b_n = 6.0 / (n * (n + 1.0))
        if not p["sched"]:
            a_n = b_n = 0.0
        self.xh[i] += max(p["alpha"], a_n) * r
        est = p["est"]
        if est == "ab":
            self.vh[i] += max(p["beta"], b_n) * r
        elif est == "ls":
            pr = self.pos_ring[i]
            pr[0] = z
            n = int(p["ls_n"])
            sw = st = stt = sz = stz = 0.0
            for k in range(n):
                if pr[k] is None:
                    continue
                t = -float(k)
                sw += 1; st += t; stt += t * t; sz += pr[k]; stz += t * pr[k]
            den = sw * stt - st * st
            if sw >= 3 and den > 1e-9:
                slope = (sw * stz - st * sz) / den
                self.vls[i] += p["v_ema"] * (slope - self.vls[i])
            self.vh[i] = self.vls[i]
        elif est == "ema":
            m = self.med[i]
            m.append(z)
            if len(m) > 3:
                m.pop(0)
            zm = sorted(m)[len(m) // 2] if len(m) == 3 else z
            if self.mprev[i] is not None:
                d = min(max(zm - self.mprev[i], -60.0), 60.0)
                self.vls[i] += p["v_ema"] * (d - self.vls[i])
            self.mprev[i] = zm
            self.vh[i] = self.vls[i]

    def _push(self, dx, dy):
        self.ring_x[self.head] = float(dx)
        self.ring_y[self.head] = float(dy)
        self.head = (self.head + 1) % RING


# ----------------------------------------------------------------------------
# Parameter spaces (sigmoid-bounded, as in opt_cmaes2.py)
# ----------------------------------------------------------------------------
BOUNDS = {
    "alpha": (0.02, 0.8), "beta": (0.001, 0.3), "D": (0.0, 2.5),
    "gate": (4.0, 40.0), "ff_gain": (0.5, 1.3), "vgate": (0.0, 3.0),
    "Kv": (0.0, 1.5), "Ki": (0.0, 0.3), "Imax": (0.5, 10.0), "s_ema": (0.05, 1.0),
    "L": (0.0, 4.0), "kp": (0.1, 1.2), "soft": (0.0, 6.0), "A": (0.3, 30.0),
    "max_step": (4.0, 20.0), "v_ema": (0.02, 0.6),
}
EST_KEYS = {"ab": ["alpha", "beta"], "ls": ["alpha", "v_ema"], "ema": ["alpha", "v_ema"]}
INNER_KEYS = ["D", "gate", "ff_gain", "vgate"]
PI_KEYS = ["Kv", "Ki", "Imax", "s_ema"]
OUTER_KEYS = ["kp", "soft", "A", "L", "max_step"]


def _sig(x):
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, x))))


def encode(params, keys):
    z = []
    for k in keys:
        lo, hi = BOUNDS[k]
        q = min(max((params[k] - lo) / (hi - lo), 1e-6), 1 - 1e-6)
        z.append(math.log(q / (1 - q)))
    return np.array(z)


def decode(z, keys, base):
    p = dict(base)
    for k, zi in zip(keys, z):
        lo, hi = BOUNDS[k]
        p[k] = lo + _sig(float(zi)) * (hi - lo)
    return p


def make(params):
    return lambda: CascadeController(**params)


# ----------------------------------------------------------------------------
# Fitness functions
# ----------------------------------------------------------------------------
def fit_robust(params):
    return robust_score(make(params), TRAIN_SEEDS)[0]


INNER_TRAJS = ["stationary", "slow_strafe", "fast_strafe", "sine_wave", "diagonal"]


def fit_inner(params):
    """Outer loop OPEN (kp=A=0): mean |true relative velocity| = |e[k+1]-e[k]|
    (2-D), i.e. how well v_ff (+inner PI) matches the target's world velocity.
    Delays weighted 0.5/0.3/0.2 like robust_score."""
    p = dict(params, kp=0.0, A=0.0)
    tot = 0.0
    for d, w in ((0, 0.5), (1, 0.3), (2, 0.2)):
        acc = 0.0
        for t in INNER_TRAJS:
            for sd in TRAIN_SEEDS:
                ep = run_episode(CascadeController(**p), t, sd, plant_delay=d)
                ex, ey = ep.ex, ep.ey
                acc += sum(math.hypot(ex[k + 1] - ex[k], ey[k + 1] - ey[k])
                           for k in range(len(ex) - 1)) / (len(ex) - 1)
        tot += w * acc / (len(INNER_TRAJS) * len(TRAIN_SEEDS))
    return tot


def fit_outer(params):
    """Step response + stationary only, robust_score-style weighting."""
    tot = 0.0
    for d, w in ((0, 0.5), (1, 0.3), (2, 0.2)):
        ev = evaluate(make(params), TRAIN_SEEDS, d, trajs=["stationary", "step_response"])
        tot += (w * ev["avg_mae"] + 0.05 / 3 * ev["step_overshoot_px"]
                + 0.3 / 3 * ev["stationary_cmd_activity"])
    return tot


FITS = {"robust": fit_robust, "inner": fit_inner, "outer": fit_outer}


def _worker(args):
    fit, keys, base, z = args
    try:
        return FITS[fit](decode(z, keys, base))
    except Exception as ex:          # pragma: no cover
        print("eval error", ex, flush=True)
        return 1e9


def cmaes(pool, fit, keys, base, gens, popsize, sigma0=0.6, seed=0, label=""):
    np.random.seed(seed)
    es = CMAES(encode(base, keys), sigma0=sigma0, popsize=popsize)
    best_f, best_p = FITS[fit](base), dict(base)
    t0 = time.time()
    for g in range(gens):
        xs = es.ask()
        fs = pool.map(_worker, [(fit, keys, base, x) for x in xs])
        es.tell(xs, fs)
        i = int(np.argmin(fs))
        if fs[i] < best_f:
            best_f, best_p = fs[i], decode(xs[i], keys, base)
        print(f"[{label}] gen {g:3d} best {best_f:.4f} gen-min {fs[i]:.4f} "
              f"sigma {es.sigma:.3f} {time.time() - t0:.0f}s", flush=True)
    return best_p, best_f


# ----------------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------------
def rs_pair(mk):
    return {"train": robust_score(mk, TRAIN_SEEDS)[0], "test": robust_score(mk, TEST_SEEDS)[0]}


def brief(params):
    sc, evs = robust_score(make(params), TRAIN_SEEDS)
    return {"robust_train": sc,
            "mae_train_d0_d1_d2": [evs[d]["avg_mae"] for d in (0, 1, 2)],
            "overshoot_px_d0_d1_d2": [evs[d]["step_overshoot_px"] for d in (0, 1, 2)],
            "stationary_cmd_activity_d0": evs[0]["stationary_cmd_activity"]}


def summary(ref, cand):
    out = {}
    for d in (0, 1, 2):
        r, c = ref[f"test_delay{d}"], cand[f"test_delay{d}"]
        out[f"delay{d}"] = {
            "avg_mae": {"reference": r["avg_mae"], "candidate": c["avg_mae"],
                        "pct_change": 100.0 * (c["avg_mae"] - r["avg_mae"]) / r["avg_mae"]},
            "avg_rms": {"reference": r["avg_rms"], "candidate": c["avg_rms"]},
            "step_overshoot_px": {"reference": r["step_overshoot_px"], "candidate": c["step_overshoot_px"]},
            "step_overshoot_pct": {"reference": r["step_overshoot_pct"], "candidate": c["step_overshoot_pct"]},
            "step_settle_frames": {"reference": r["step_settle_frames"], "candidate": c["step_settle_frames"]},
            "avg_osc_pct": {"reference": r["avg_osc_pct"], "candidate": c["avg_osc_pct"]},
            "avg_cmd_reversal_pct": {"reference": r["avg_cmd_reversal_pct"], "candidate": c["avg_cmd_reversal_pct"]},
            "stationary_cmd_activity": {"reference": r["stationary_cmd_activity"],
                                        "candidate": c["stationary_cmd_activity"]},
            "per_traj_mae": {t: {"reference": r["per_traj"][t]["mae"], "candidate": c["per_traj"][t]["mae"]}
                             for t in r["per_traj"]},
        }
    return out


def traces(params):
    """Signed x-error traces for sanity inspection (seed 42)."""
    out = {}
    for t, rng in (("step_response", (26, 60)), ("fast_strafe", (0, 40))):
        for d in (0, 2):
            for nm, mk in (("candidate", make(params)), ("reference", ReferenceController)):
                ep = run_episode(mk(), t, 42, plant_delay=d)
                out[f"{t}_d{d}_{nm}"] = {
                    "frames": list(rng),
                    "ex": [round(v, 2) for v in ep.ex[rng[0]:rng[1]]],
                    "cmd_x": ep.cmd_x[rng[0]:rng[1]],
                    "ex_mean_after_frame40": sum(ep.ex[40:]) / len(ep.ex[40:]),
                    "track_breaks": ep.track_breaks}
    return out


def velocity_lag_check():
    """What the reference's fixed ego lag (2.85 frames = assumed delay 1.85) does
    to the ego-compensated velocity on the zero-delay sim. Ego-comp delta with
    assumed delay D is dz + u[k-1-D]; with the true d=0, dz = w - u[k-1], so the
    velocity error is u[k-1-D] - u[k-1]: a command-derivative artefact that
    appears whenever the command changes (step slews, P-loop corrections)."""
    u = [0.0] * 5 + [10.0] * 4 + [5.0, 2.0, 1.0] + [0.0] * 8   # a typical step slew
    res = {}
    for D in (0.0, 1.0, 1.85):
        errs = []
        for k in range(6, len(u)):
            n = int(math.floor(1 + D))
            f = (1 + D) - n
            seen = (1 - f) * u[k - n] + f * u[k - n - 1]
            errs.append(round(seen - u[k - 1], 2))
        res[f"assumed_D={D}"] = errs
    res["command_sequence"] = u[5:]
    return res


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--scale", type=float, default=1.4, help="generation budget multiplier")
    args = ap.parse_args()
    t_start = time.time()

    def G(n):
        return max(2, int(round(n * args.scale)))

    if args.eval_only:
        saved = json.load(open(RESULTS_PATH))
        best = saved["params"]
        stages = saved.get("stages", {})
        variants = saved.get("variants", {})
    else:
        stages, variants = {}, {}
        base = dict(DEFAULTS, D=0.5)
        with mp.Pool(2) as pool:
            # 1. inner loop alone (outer open): estimator + FF + inner PI
            k_in = EST_KEYS["ab"] + INNER_KEYS + PI_KEYS
            p_in, f_in = cmaes(pool, "inner", k_in, base, G(20), 14, label="inner")
            stages["inner_separate"] = {"fitness": f_in, "params": p_in}
            # 2. outer loop alone on step + stationary, inner fixed
            p_out, f_out = cmaes(pool, "outer", OUTER_KEYS, p_in, G(16), 10, label="outer")
            stages["outer_separate"] = {"fitness": f_out, "params": p_out}
            stages["separate_tuned"] = {"params": p_out, **brief(p_out)}
            print("separate-tuned:", stages["separate_tuned"], flush=True)
            # 3. joint, from the separate result
            k_all = EST_KEYS["ab"] + INNER_KEYS + PI_KEYS + OUTER_KEYS
            p_j, f_j = cmaes(pool, "robust", k_all, p_out, G(40), 16, sigma0=0.4, label="joint-ab-PI")
            variants["ab_PI"] = {"params": p_j, **brief(p_j)}
            # 4. structural variants, each jointly re-tuned (fair comparison)
            k_ff = EST_KEYS["ab"] + INNER_KEYS + OUTER_KEYS
            p_ff, _ = cmaes(pool, "robust", k_ff, dict(p_j, Kv=0.0, Ki=0.0), G(25), 14,
                            sigma0=0.4, label="joint-ab-FFonly")
            variants["ab_FFonly"] = {"params": p_ff, **brief(p_ff)}
            k_p = EST_KEYS["ab"] + INNER_KEYS + ["Kv", "s_ema"] + OUTER_KEYS
            p_p, _ = cmaes(pool, "robust", k_p, dict(p_j, Ki=0.0), G(25), 14,
                           sigma0=0.4, label="joint-ab-P")
            variants["ab_P"] = {"params": p_p, **brief(p_p)}
            for est in ("ls", "ema"):
                k_e = EST_KEYS[est] + INNER_KEYS + PI_KEYS + OUTER_KEYS
                p_e, _ = cmaes(pool, "robust", k_e, dict(p_j, est=est, v_ema=0.15), G(25), 14,
                               sigma0=0.4, label=f"joint-{est}-PI")
                variants[f"{est}_PI"] = {"params": p_e, **brief(p_e)}
        best_name = min(variants, key=lambda k: variants[k]["robust_train"])
        best = variants[best_name]["params"]
        stages["selected_variant"] = best_name
        print("selected (train robust_score):", best_name, flush=True)

    # ---- ablations at the final parameters (no re-fit)
    abl = {"final": brief(best)}
    for nm, ch in (("inner_off_Kv0_Ki0", dict(Kv=0.0, Ki=0.0)),
                   ("Ki0", dict(Ki=0.0)),
                   ("ff_off", dict(ff_gain=0.0)),
                   ("assumed_D_0", dict(D=0.0)),
                   ("assumed_D_1", dict(D=1.0)),
                   ("assumed_D_1.85_like_reference_ego_lag", dict(D=1.85)),
                   ("no_sqrt_profile_A_large", dict(A=1e6)),
                   ("no_startup_schedule", dict(sched=0)),
                   ("no_coast_on_miss", dict(coast=0)),
                   ("keep_velocity_on_track_break", dict(keep_vel_on_break=1)),
                   ("no_outlier_gate", dict(gate=1e6))):
        abl[nm] = brief(dict(best, **ch))
        print("ablation", nm, abl[nm], flush=True)
    abl["note"] = ("No re-fit: each row changes one thing at the final params. "
                   "Jointly re-tuned structural variants are in 'variants'.")
    abl["ego_lag_velocity_artefact"] = velocity_lag_check()

    print("full reports...", flush=True)
    ref_rep = full_report(ReferenceController)
    cand_rep = full_report(make(best))
    for key in ("test_delay0", "test_delay1", "test_delay2"):
        print(format_report("reference " + key, ref_rep[key]))
        print(format_report("candidate " + key, cand_rep[key]))
    rs = {"reference": rs_pair(ReferenceController), "candidate": rs_pair(make(best))}
    print("robust_score", rs, flush=True)
    tr = traces(best)
    for k, v in tr.items():
        print(k, "ex:", v["ex"][:24], "mean(ex[40:])", round(v["ex_mean_after_frame40"], 2))

    res = {
        "name": "cascade",
        "approach": ("Cascaded control: ego-compensated alpha-beta (growing-memory start-up) "
                     "estimator of target position/world velocity with a tunable assumed delay; "
                     "outer loop maps predicted, in-flight-corrected position error to a "
                     "relative-velocity demand (linear/softened near 0, sqrt constant-decel "
                     "profile, slew-saturated); inner loop = target-velocity feedforward + "
                     "P(I) on measured screen-space (relative) velocity error with "
                     "conditional-integration anti-windup; vector slew clamp."),
        "params": best,
        "fitness_definition": ("CMA-ES on exp_harness.robust_score(TRAIN_SEEDS) unmodified "
                               "(0.5/0.3/0.2 MAE at plant delay 0/1/2 + 0.05*step overshoot px "
                               "+ 0.3*stationary cmd activity). Separate stages: inner = mean "
                               "|true relative velocity| with outer loop open on 5 moving/static "
                               "trajectories; outer = robust-style score on step+stationary only."),
        "reference": ref_rep, "candidate": cand_rep,
        "robust_score": rs,
        "summary": summary(ref_rep, cand_rep),
        "stages": stages, "variants": variants,
        "ablations": abl, "traces_seed42": tr,
        "cuda_port_notes": CUDA_NOTES, "caveats": CAVEATS,
        "wallclock_s": time.time() - t_start,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(res, f, indent=1)
    print(f"saved {RESULTS_PATH}  ({time.time() - t_start:.0f}s)")


CUDA_NOTES = {
    "state_per_axis": ["x_hat (filtered screen error, seen-camera frame)",
                       "v_hat (target world velocity, px/frame)",
                       "s_meas (EMA of raw screen delta = relative velocity)", "I (inner integrator)",
                       "z_prev (last raw detection, or invalid flag)", "n (start-up counter, int)",
                       "rej (consecutive gate rejects, int)", "residual (sub-pixel carry)"],
    "state_shared": ["command ring float[8] per axis + head", "prev_class", "initialised flag"],
    "per_frame": [
        "seen = ring_at(lag=1+D) (fractional interp between the two neighbouring entries)",
        "if init: x_hat += v_hat - seen",
        "if valid: if track_break or !init -> x_hat=z, v_hat=0, s=0, I=0, n=1, z_prev=z",
        "  else per axis (skip y on class change): r=z-x_hat; if |r|>gate {rej++; if rej>=2 reset axis; skip}",
        "  s += s_ema*((z-z_prev)-s); z_prev=z; n=min(n+1,1000)",
        "  a_n=2(2n-1)/(n(n+1)); b_n=6/(n(n+1)); x_hat += max(alpha,a_n)*r; v_hat += max(beta,b_n)*r",
        "else (miss): z_prev invalid; coast (command still computed from the prediction)",
        "v_ff = ff_gain*v_hat*|v_hat|/(|v_hat|+vgate);  e = x_hat - ring_sum(D) + L*v_ff",
        "vd = sign(e)*min(kp*e^2/(|e|+soft), sqrt(2*A*|e|), max_step)",
        "eps = s + vd; u = v_ff + vd + Kv*eps + Ki*I",
        "vector clamp |u|<=max_step; if not clamped: I=clamp(I+eps, +-Imax)",
        "emit_mouse_delta per axis, push (dx,dy) into the ring",
    ],
    "float32": ("All state is bounded (x_hat lives in the screen frame, never a cumulative "
                "world position); counters are clamped; sqrt argument >= 0. The Python model "
                "runs in float64; float32 behaviour was not separately verified."),
    "rate": ("The sim's trajectories are per FRAME, so velocities are px/frame and "
             "rate_scale is ignored. On the rig v_hat should be kept per ms (or rescaled "
             "by rate_scale) so frame stalls do not under-lead -- not evaluated here."),
}

CAVEATS = [
    "Simulation only; the rig's plant delay (~1.5 frames measured) is bracketed by scoring one "
    "parameter set at plant delay 0/1/2.",
    "The sim's track_break is never a real target switch; velocity is still reset on a break "
    "(rig-safe choice). The keep_velocity_on_track_break ablation shows what that costs in-sim.",
    "A class flip in the sim is a one-frame 7.5 px y spike; the controller skips the y update on "
    "the class-change frame. On the rig a class change is a persistent aim-point change, which "
    "would then be absorbed by the outlier-gate/re-init path within 2 frames - not validated.",
    "Frame-period variation (stalls) is ignored by the controller because sim targets move per frame.",
    "Selection used train seeds only; test seeds are reported once.",
]


if __name__ == "__main__":
    main()
