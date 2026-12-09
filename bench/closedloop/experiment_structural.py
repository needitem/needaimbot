#!/usr/bin/env python3
"""Structural ablation + re-optimisation of the existing nonlinear P(D) aim
controller (sim.compute_aim_movement) under the shared exp_harness protocol.

Stage A  ablation of every layer at the production tuning (no optimisation)
Stage B  structural variants behind switches, each briefly re-tuned
Stage C  CMA-ES on robust_score(TRAIN_SEEDS) for (i) the ORIGINAL structure
         (control: "was it just the new fitness?") and (ii) the best variant
Final    full_report for reference / retuned original / candidate

`struct_compute` is a copy of sim.compute_aim_movement with feature switches;
with SCfg() defaults it reproduces ReferenceController bit-for-bit (asserted at
start-up on all 6 trajectories x train seeds x plant delays 0 and 2).

Usage:  python3 bench/closedloop/experiment_structural.py [--eval-only]
"""
import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim import (AimConfig, AimState, INFLIGHT_MAX, K_DERIV_ALPHA,  # noqa: E402
                 K_JCAD_ALPHA, K_JCAD_BASE_DB, K_JCAD_JITTER_DB,
                 K_JCAD_JITTER_THRESHOLD, K_ACCEL_EMA, K_FINE_TRACK_BOOST,
                 K_FINE_TRACK_RANGE, K_SEM_DECAY, K_SEM_RATE, K_SEM_MAX,
                 K_PAGS_ALPHA, K_PAGS_ACQUIRE_THRESHOLD, K_PAGS_ACQUIRE_MULT,
                 K_PAGS_OSC_THRESHOLD, K_PAGS_OSC_MULT, apply_median_prefilter,
                 clamp_max_step, emit_mouse_delta, inflight_at, inflight_sum,
                 lead_gate, nonlinear_p_move, one_euro_alpha, push_inflight)
from exp_harness import (TRAIN_SEEDS, TEST_SEEDS, TRAJ_LIST, Obs,  # noqa: E402
                         ReferenceController, evaluate, format_report,
                         full_report, robust_score, run_episode)
from opt_cmaes2 import CMAES  # noqa: E402

OUT_JSON = os.path.join(HERE, "experiment_structural_results.json")
LOG = os.path.join(HERE, "experiment_structural.log")


# ----------------------------------------------------------------------------
# Config / state with structural switches
# ----------------------------------------------------------------------------
@dataclass
class SCfg(AimConfig):
    # --- switches (defaults == production structure) ---
    sw_pags: int = 1      # 0 off | 1 PAGS (production) | 2 acquire/track gain sets
    sw_sem: int = 1       # 0 off | 1 SEM (production) | 2 PI integrator w/ anti-windup
    sw_fine: int = 1      # fine-track kp boost near zero error
    sw_akp: int = 1       # adaptive kp (large/small error multipliers)
    sw_dterm: int = 1     # D term
    sw_predict: int = 1   # predict_frames setpoint shift
    sw_ff: int = 1        # ff_gain velocity feed-forward output term
    sw_median: int = 1    # 0 none | 1 fixed median3 | 2 adaptive median 5/3/1
    sw_coast: int = 0     # emit coast_gain*vel on missed frames instead of 0
    sw_keepvel: int = 0   # keep velocity estimate across a track break
    # --- new tunables ---
    dt_scale: float = 1.0     # scales the runtime dead-time window
    ego_lag: float = 2.85     # replaces K_FF_EGO_LAG
    acq_thresh: float = 15.0  # sw_pags=2: enter acquire above |e|
    acq_hyst: float = 5.0     #   leave acquire below |e| - hyst
    kp_acq_x: float = 0.70
    kp_acq_y: float = 0.50
    soft_acq_x: float = 1.66
    soft_acq_y: float = 11.5
    ki_x: float = 0.01        # sw_sem=2
    ki_y: float = 0.01
    i_max: float = 3.0
    i_leak: float = 1.0
    med_v_lo: float = 0.75    # sw_median=2: |vel| < lo -> median5
    med_v_hi: float = 4.0     #              |vel| > hi -> no median
    coast_gain: float = 1.0


@dataclass
class SState(AimState):
    i_x: float = 0.0
    i_y: float = 0.0
    sat_prev: int = 0
    acq: int = 0
    mbuf_x: list = field(default_factory=list)
    mbuf_y: list = field(default_factory=list)


def _median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def adaptive_median(raw_x, raw_y, s: SState, cfg: SCfg):
    s.mbuf_x.append(raw_x)
    s.mbuf_y.append(raw_y)
    if len(s.mbuf_x) > 5:
        s.mbuf_x.pop(0)
        s.mbuf_y.pop(0)
    sp = math.hypot(s.vel_x, s.vel_y)
    w = 5 if sp < cfg.med_v_lo else (3 if sp < cfg.med_v_hi else 1)
    w = min(w, len(s.mbuf_x))
    if w % 2 == 0:
        w -= 1
    return _median(s.mbuf_x[-w:]), _median(s.mbuf_y[-w:])


def struct_compute(raw_cx, raw_cy, screen_cx, screen_cy, cfg: SCfg, s: SState,
                   target_class, r, deadtime_frames):
    """sim.compute_aim_movement with switches. scale_x = scale_y = 1 (verified
    in sim: camera sensitivity cancels). r = rate scale; the same fields as
    rescale_aim_config_for_rate are scaled locally (plus the new kp_acq/ki)."""
    kp_x, kp_y, max_step = cfg.kp_x, cfg.kp_y, cfg.max_step
    min_cut, pred, ffg = cfg.oneeuro_min_cutoff, cfg.predict_frames, cfg.ff_gain
    kpa_x, kpa_y, ki_x, ki_y = cfg.kp_acq_x, cfg.kp_acq_y, cfg.ki_x, cfg.ki_y
    if r != 1.0:
        kp_x *= r; kp_y *= r; max_step *= r; min_cut *= r
        pred /= r; ffg /= r
        kpa_x *= r; kpa_y *= r; ki_x *= r; ki_y *= r
    if not cfg.sw_predict:
        pred = 0.0
    if not cfg.sw_ff:
        ffg = 0.0

    fresh_track = (s.has_track == 0)
    class_changed = (not fresh_track and s.prev_class >= 0
                     and target_class != s.prev_class)
    if class_changed:
        s.prev_raw_x = raw_cx
        s.prev_raw_y = raw_cy
    s.prev_class = target_class

    inf_x, inf_y = 0.0, 0.0
    dtw = deadtime_frames * cfg.dt_scale if cfg.dt_scale != 1.0 else deadtime_frames
    use_comp = (dtw > 0)
    if use_comp:
        inf_x, inf_y = inflight_sum(s, dtw)

    target_cx, target_cy = raw_cx, raw_cy
    if cfg.oneeuro_enabled != 0.0:
        in_x, in_y = raw_cx, raw_cy
        carry_x, carry_y = s.filt_x, s.filt_y
        if s.has_track:
            ad = K_DERIV_ALPHA
            de_x = in_x - s.filt_x
            s.dfilt_x = ad * de_x + (1 - ad) * s.dfilt_x
            ax = one_euro_alpha(min_cut + cfg.oneeuro_beta * abs(s.dfilt_x))
            s.filt_x = ax * in_x + (1 - ax) * carry_x
            de_y = in_y - s.filt_y
            s.dfilt_y = ad * de_y + (1 - ad) * s.dfilt_y
            ay = one_euro_alpha(min_cut + cfg.oneeuro_beta * abs(s.dfilt_y))
            s.filt_y = ay * in_y + (1 - ay) * carry_y
        else:
            s.filt_x = in_x
            s.filt_y = in_y
            s.dfilt_x = 0.0
            s.dfilt_y = 0.0
        target_cx = s.filt_x
        target_cy = s.filt_y

    if cfg.jcad_enabled != 0.0:
        if fresh_track:
            s.jcad_ew_mean = 0.0
            s.jcad_ew_var = 0.0
        else:
            jdx = raw_cx - s.prev_raw_x
            jdy = raw_cy - s.prev_raw_y
            jcad_disp = math.sqrt(jdx * jdx + jdy * jdy)
            ja = K_JCAD_ALPHA
            s.jcad_ew_mean = ja * jcad_disp + (1 - ja) * s.jcad_ew_mean
            jdiff = jcad_disp - s.jcad_ew_mean
            s.jcad_ew_var = ja * jdiff * jdiff + (1 - ja) * s.jcad_ew_var

    lead_active = (ffg > 0 or pred > 0)
    if lead_active:
        if cfg.sw_median == 1:
            med_x, med_y = apply_median_prefilter(raw_cx, raw_cy, s)
        elif cfg.sw_median == 2:
            if fresh_track:
                s.mbuf_x = []
                s.mbuf_y = []
            med_x, med_y = adaptive_median(raw_cx, raw_cy, s, cfg)
        else:
            med_x, med_y = raw_cx, raw_cy
        if s.has_track:
            ax_v, ay_v = inflight_at(s, cfg.ego_lag)
            max_drift = 60.0
            dvx = (med_x - s.prev_raw_x) + ax_v
            dvy = (med_y - s.prev_raw_y) + ay_v
            dvx = min(max(dvx, -max_drift), max_drift)
            dvy = min(max(dvy, -max_drift), max_drift)
            a = cfg.ff_v_ema
            s.vel_x = (1 - a) * s.vel_x + a * dvx
            s.vel_y = (1 - a) * s.vel_y + a * dvy
        else:
            if not cfg.sw_keepvel:
                s.vel_x = s.vel_y = 0.0
                s.accel_x = s.accel_y = 0.0
                s.prev_vel_x = s.prev_vel_y = 0.0
            s.med_initialized = 0
        dax = s.vel_x - s.prev_vel_x
        day = s.vel_y - s.prev_vel_y
        max_accel = 15.0
        s.accel_x = (1 - K_ACCEL_EMA) * s.accel_x + K_ACCEL_EMA * min(max(dax, -max_accel), max_accel)
        s.accel_y = (1 - K_ACCEL_EMA) * s.accel_y + K_ACCEL_EMA * min(max(day, -max_accel), max_accel)
        s.prev_vel_x = s.vel_x
        s.prev_vel_y = s.vel_y
        s.prev_raw_x = med_x
        s.prev_raw_y = med_y

    s.has_track = 1

    error_x = target_cx - screen_cx - cfg.shoot_offset_x
    error_y = target_cy - screen_cy - cfg.shoot_offset_y
    if use_comp:
        error_x -= inf_x
        error_y -= inf_y

    if cfg.jcad_enabled != 0.0:
        mean_sq = s.jcad_ew_mean ** 2
        J = s.jcad_ew_var / (mean_sq + 1e-6)
        sat_J = min(J / K_JCAD_JITTER_THRESHOLD, 1.0)
        db = K_JCAD_BASE_DB + K_JCAD_JITTER_DB * sat_J
        if math.sqrt(error_x ** 2 + error_y ** 2) < db:
            error_x = error_y = 0.0

    if pred > 0:
        g = lead_gate(s, error_x, error_y, cfg.lead_vgate)
        t = pred
        error_x += g * (t * s.vel_x + 0.5 * t * t * s.accel_x)
        error_y += g * (t * s.vel_y + 0.5 * t * t * s.accel_y)

    max_derr = 150.0
    de_x = min(max(error_x - s.prev_err_x, -max_derr), max_derr)
    de_y = min(max(error_y - s.prev_err_y, -max_derr), max_derr)
    if fresh_track:
        s.derr_x = s.derr_y = 0.0
    else:
        s.derr_x = 0.6 * de_x + 0.4 * s.derr_x
        s.derr_y = 0.6 * de_y + 0.4 * s.derr_y
    s.prev_err_x = error_x
    s.prev_err_y = error_y

    ff_x, ff_y = 0.0, 0.0
    if ffg > 0:
        g = lead_gate(s, error_x, error_y, cfg.lead_vgate)
        ff_x = ffg * g * s.vel_x
        ff_y = ffg * g * s.vel_y

    err_mag_kp = math.sqrt(error_x ** 2 + error_y ** 2)
    kp_scale = 1.0
    if cfg.sw_akp:
        if err_mag_kp > cfg.akp_large_thresh:
            kp_scale = cfg.akp_large_mult
        elif err_mag_kp < cfg.akp_small_thresh:
            kp_scale = cfg.akp_small_mult

    soft_x, soft_y = cfg.p_softness_x, cfg.p_softness_y
    if cfg.sw_pags == 2:
        if fresh_track:
            s.acq = 1 if err_mag_kp > cfg.acq_thresh - cfg.acq_hyst else 0
        elif s.acq and err_mag_kp < cfg.acq_thresh - cfg.acq_hyst:
            s.acq = 0
        elif not s.acq and err_mag_kp > cfg.acq_thresh:
            s.acq = 1
        if s.acq:
            kp_x, kp_y, soft_x, soft_y = kpa_x, kpa_y, cfg.soft_acq_x, cfg.soft_acq_y

    fb = K_FINE_TRACK_BOOST if cfg.sw_fine else 1.0
    kd_x = cfg.kd_x if cfg.sw_dterm else 0.0
    kd_y = cfg.kd_y if cfg.sw_dterm else 0.0
    movement_x = (nonlinear_p_move(error_x, kp_x * kp_scale, soft_x, fb, K_FINE_TRACK_RANGE)
                  + kd_x * s.derr_x + ff_x) * 1.0
    movement_y = (nonlinear_p_move(error_y, kp_y * kp_scale, soft_y, fb, K_FINE_TRACK_RANGE)
                  + kd_y * s.derr_y + ff_y) * 1.0

    if cfg.sw_sem == 1:
        if fresh_track:
            s.sem_x = s.sem_y = 0.0
        s.sem_x *= K_SEM_DECAY
        s.sem_y *= K_SEM_DECAY
        if error_x * s.sem_x < 0:
            s.sem_x = 0.0
        s.sem_x += K_SEM_RATE * error_x
        s.sem_x = min(max(s.sem_x, -K_SEM_MAX), K_SEM_MAX)
        if error_y * s.sem_y < 0:
            s.sem_y = 0.0
        s.sem_y += K_SEM_RATE * error_y
        s.sem_y = min(max(s.sem_y, -K_SEM_MAX), K_SEM_MAX)
        movement_x += s.sem_x * 1.0
        movement_y += s.sem_y * 1.0
    elif cfg.sw_sem == 2:
        # PI integrator on the (dead-time compensated, lead-shifted) error.
        # Anti-windup: clamp + conditional integration (no integration in
        # the direction of the integrator when last output was slew-limited).
        if fresh_track:
            s.i_x = s.i_y = 0.0
        s.i_x *= cfg.i_leak
        s.i_y *= cfg.i_leak
        if not (s.sat_prev and error_x * s.i_x > 0):
            s.i_x += ki_x * error_x
        if not (s.sat_prev and error_y * s.i_y > 0):
            s.i_y += ki_y * error_y
        s.i_x = min(max(s.i_x, -cfg.i_max), cfg.i_max)
        s.i_y = min(max(s.i_y, -cfg.i_max), cfg.i_max)
        movement_x += s.i_x
        movement_y += s.i_y

    if cfg.sw_pags == 1:
        if fresh_track:
            s.pags_flip_rate_x = s.pags_flip_rate_y = 0.0
            s.pags_prev_sign_x = s.pags_prev_sign_y = 0
            s.pags_gain_mult = 1.0
        sign_x = 1 if error_x > 0 else (-1 if error_x < 0 else 0)
        sign_y = 1 if error_y > 0 else (-1 if error_y < 0 else 0)
        flip_x = 1.0 if (s.pags_prev_sign_x != 0 and sign_x != 0
                         and sign_x != s.pags_prev_sign_x) else 0.0
        flip_y = 1.0 if (s.pags_prev_sign_y != 0 and sign_y != 0
                         and sign_y != s.pags_prev_sign_y) else 0.0
        s.pags_flip_rate_x = K_PAGS_ALPHA * flip_x + (1 - K_PAGS_ALPHA) * s.pags_flip_rate_x
        s.pags_flip_rate_y = K_PAGS_ALPHA * flip_y + (1 - K_PAGS_ALPHA) * s.pags_flip_rate_y
        if sign_x != 0:
            s.pags_prev_sign_x = sign_x
        if sign_y != 0:
            s.pags_prev_sign_y = sign_y
        err_mag = math.sqrt(error_x ** 2 + error_y ** 2)
        flip_rate = max(s.pags_flip_rate_x, s.pags_flip_rate_y)
        if err_mag > K_PAGS_ACQUIRE_THRESHOLD:
            target_mult = K_PAGS_ACQUIRE_MULT
        elif flip_rate > K_PAGS_OSC_THRESHOLD:
            target_mult = K_PAGS_OSC_MULT
        else:
            target_mult = 1.0
        s.pags_gain_mult = 0.3 * target_mult + 0.7 * s.pags_gain_mult
        movement_x *= s.pags_gain_mult
        movement_y *= s.pags_gain_mult

    pre = movement_x * movement_x + movement_y * movement_y
    movement_x, movement_y = clamp_max_step(movement_x, movement_y, max_step)
    movement_y *= cfg.aim_y_scale
    movement_x, movement_y = clamp_max_step(movement_x, movement_y, max_step)
    s.sat_prev = 1 if (max_step > 0 and pre > max_step * max_step) else 0

    out_dx, s.residual_x = emit_mouse_delta(movement_x, s.residual_x)
    out_dy, s.residual_y = emit_mouse_delta(movement_y, s.residual_y)
    push_inflight(s, float(out_dx), float(out_dy))
    return out_dx, out_dy


class StructController:
    def __init__(self, cfg: SCfg = None):
        self.cfg = cfg if cfg is not None else SCfg()
        self.state = SState()

    def reset(self):
        self.state = SState()

    def step(self, obs: Obs):
        s, cfg = self.state, self.cfg
        if obs.track_break and s.has_track:
            s.has_track = 0
        if not obs.valid:
            s.frames_since_seen += 1
            if cfg.sw_coast and s.has_track:
                mx, my = cfg.coast_gain * s.vel_x, cfg.coast_gain * s.vel_y
                mx, my = clamp_max_step(mx, my, cfg.max_step)
                dx, s.residual_x = emit_mouse_delta(mx, s.residual_x)
                dy, s.residual_y = emit_mouse_delta(my, s.residual_y)
                push_inflight(s, float(dx), float(dy))
                return dx, dy
            push_inflight(s, 0.0, 0.0)
            return 0, 0
        s.frames_since_seen = 0
        return struct_compute(obs.det_x, obs.det_y, obs.screen_cx, obs.screen_cy,
                              cfg, s, obs.target_class, obs.rate_scale,
                              obs.deadtime_frames)


class _Maker:
    """Picklable controller factory."""
    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self):
        return StructController(dataclasses.replace(self.cfg))


def make_cfg(params: dict) -> SCfg:
    return SCfg(**params)


# ----------------------------------------------------------------------------
# Bit-exact reproduction check
# ----------------------------------------------------------------------------
def assert_reproduces_reference():
    for d in (0, 2):
        for t in TRAJ_LIST:
            for sd in TRAIN_SEEDS:
                a = run_episode(ReferenceController(), t, sd, plant_delay=d)
                b = run_episode(StructController(), t, sd, plant_delay=d)
                assert a.cmd_x == b.cmd_x and a.cmd_y == b.cmd_y and a.err == b.err, \
                    f"mismatch {t} seed {sd} delay {d}"
    return True


# ----------------------------------------------------------------------------
# Parameter space (bounded via sigmoid, as in opt_cmaes2)
# ----------------------------------------------------------------------------
BOUNDS = {
    "kp_x": (0.2, 1.5), "kp_y": (0.1, 1.2),
    "p_softness_x": (1.0, 20.0), "p_softness_y": (1.0, 25.0),
    "kd_x": (0.0, 0.2), "kd_y": (0.0, 0.2),
    "ff_gain": (0.0, 2.0), "predict_frames": (0.0, 10.0),
    "oneeuro_min_cutoff": (0.005, 0.3), "oneeuro_beta": (0.0005, 0.1),
    "max_step": (4.0, 20.0),
    "akp_large_thresh": (5.0, 50.0), "akp_small_thresh": (0.3, 6.0),
    "akp_large_mult": (0.6, 2.0), "akp_small_mult": (0.3, 1.5),
    "ff_v_ema": (0.02, 0.6), "lead_vgate": (0.5, 20.0),
    # new tunables
    "dt_scale": (0.0, 1.6), "ego_lag": (1.0, 4.0),
    "acq_thresh": (4.0, 40.0), "acq_hyst": (0.0, 15.0),
    "kp_acq_x": (0.2, 1.5), "kp_acq_y": (0.1, 1.5),
    "soft_acq_x": (1.0, 20.0), "soft_acq_y": (1.0, 25.0),
    "ki_x": (0.0, 0.3), "ki_y": (0.0, 0.3), "i_max": (0.5, 8.0), "i_leak": (0.8, 1.0),
    "med_v_lo": (0.0, 4.0), "med_v_hi": (1.0, 12.0), "coast_gain": (0.0, 1.5),
}
# the 17 live parameters of the original structure (deadtime_frames is dead:
# overwritten per frame by the runtime estimate; see brief / fidelity gap #1)
ORIG_PARAMS = ["kp_x", "kp_y", "p_softness_x", "p_softness_y", "kd_x", "kd_y",
               "ff_gain", "predict_frames", "oneeuro_min_cutoff", "oneeuro_beta",
               "max_step", "akp_large_thresh", "akp_small_thresh",
               "akp_large_mult", "akp_small_mult", "ff_v_ema", "lead_vgate"]
CORE = ["kp_x", "kp_y", "p_softness_x", "p_softness_y", "ff_gain",
        "predict_frames", "oneeuro_min_cutoff", "ff_v_ema", "max_step"]

# Stage B variants: (name, switches, extra tunables)
VARIANTS = [
    ("B0_original", {}, []),
    ("B1_acq_track", {"sw_pags": 2},
     ["acq_thresh", "acq_hyst", "kp_acq_x", "kp_acq_y", "soft_acq_x", "soft_acq_y"]),
    ("B2_pi_integrator", {"sw_sem": 2}, ["ki_x", "ki_y", "i_max", "i_leak"]),
    ("B3a_median_off", {"sw_median": 0}, []),
    ("B3b_adaptive_median", {"sw_median": 2}, ["med_v_lo", "med_v_hi"]),
    ("B4_dt_ego_tunable", {}, ["dt_scale", "ego_lag"]),
    ("B5_coast_keepvel", {"sw_coast": 1, "sw_keepvel": 1}, ["coast_gain"]),
    ("B6_pruned", {"sw_pags": 0, "sw_akp": 0, "sw_dterm": 0, "sw_fine": 0}, []),
]
GROUPS = {  # mutually exclusive alternatives: pick at most one per group
    "B3a_median_off": "median", "B3b_adaptive_median": "median",
    "B1_acq_track": "pags", "B6_pruned": "pags",
}


def init_value(name):
    return getattr(SCfg(), name)


def to_params(z, names):
    out = {}
    for zi, n in zip(z, names):
        lo, hi = BOUNDS[n]
        out[n] = lo + (hi - lo) / (1.0 + math.exp(-max(-500.0, min(500.0, float(zi)))))
    return out


def from_params(p, names):
    z = []
    for n in names:
        lo, hi = BOUNDS[n]
        q = min(max((p[n] - lo) / (hi - lo), 1e-6), 1 - 1e-6)
        z.append(math.log(q / (1 - q)))
    return np.array(z)


def _fit_job(args):
    base, names, z = args
    p = dict(base)
    p.update(to_params(z, names))
    sc, _ = robust_score(_Maker(SCfg(**p)), TRAIN_SEEDS)
    return sc


def log(msg):
    print(msg, flush=True)


def cmaes_run(pool, label, base, names, start, gens, popsize, sigma0=0.35, seed=0):
    """Minimise robust_score(TRAIN_SEEDS). base: fixed fields (switches etc.),
    names: tuned fields, start: dict of starting values."""
    np.random.seed(seed)
    z0 = from_params(start, names)
    es = CMAES(z0, sigma0=sigma0, popsize=popsize)
    best_sc = _fit_job((base, names, z0))
    best_z = z0.copy()
    log(f"[{label}] start score {best_sc:.4f} ({len(names)} params, {gens}x{popsize})")
    t0 = time.time()
    for g in range(gens):
        sols = es.ask()
        fits = pool.map(_fit_job, [(base, names, z) for z in sols])
        es.tell(sols, fits)
        i = int(np.argmin(fits))
        if fits[i] < best_sc:
            best_sc, best_z = fits[i], sols[i].copy()
        log(f"[{label}] gen {g + 1}/{gens} best {best_sc:.4f} gen-min {fits[i]:.4f} "
            f"sigma {es.sigma:.3f} ({time.time() - t0:.0f}s)")
    p = dict(base)
    p.update(to_params(best_z, names))
    return best_sc, p


# ----------------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------------
def quick_metrics(params):
    sc, evs = robust_score(_Maker(SCfg(**params)), TRAIN_SEEDS)
    return {"robust_score_train": sc,
            "mae_d0": evs[0]["avg_mae"], "mae_d1": evs[1]["avg_mae"], "mae_d2": evs[2]["avg_mae"],
            "overshoot_px_d0": evs[0]["step_overshoot_px"],
            "overshoot_px_d2": evs[2]["step_overshoot_px"],
            "stationary_cmd_activity_d0": evs[0]["stationary_cmd_activity"],
            "per_traj_mae_d0": {t: evs[0]["per_traj"][t]["mae"] for t in TRAJ_LIST}}


def summarize(rep, rs):
    out = {"robust_score": rs}
    for d in (0, 1, 2):
        ev = rep[f"test_delay{d}"]
        out[f"test_delay{d}"] = {
            "avg_mae": ev["avg_mae"], "avg_rms": ev["avg_rms"], "avg_p95": ev["avg_p95"],
            "per_traj_mae": {t: ev["per_traj"][t]["mae"] for t in TRAJ_LIST},
            "step_overshoot_px": ev["step_overshoot_px"],
            "step_overshoot_pct": ev["step_overshoot_pct"],
            "step_settle_frames": ev["step_settle_frames"],
            "avg_osc_pct": ev["avg_osc_pct"],
            "avg_cmd_reversal_pct": ev["avg_cmd_reversal_pct"],
            "stationary_cmd_activity": ev["stationary_cmd_activity"]}
    return out


def trace_check(params, label):
    """Signed x-error traces (seed 42) for step_response and fast_strafe."""
    res = {}
    for t in ("step_response", "fast_strafe"):
        for d in (0, 2):
            ep = run_episode(_Maker(SCfg(**params))(), t, 42, plant_delay=d)
            ex = ep.ex
            seg = ex[25:70] if t == "step_response" else ex[100:300]
            k = f"{t}_d{d}"
            res[k] = {
                "track_breaks": ep.track_breaks,
                "mean_signed_ex": sum(seg) / len(seg),
                "min_ex": min(seg), "max_ex": max(seg),
                "ex_samples": [round(v, 1) for v in (ex[28:60] if t == "step_response" else ex[150:182])]}
            log(f"  trace {label} {k}: breaks {ep.track_breaks} mean {res[k]['mean_signed_ex']:+.2f} "
                f"range [{res[k]['min_ex']:+.1f},{res[k]['max_ex']:+.1f}] ex: {res[k]['ex_samples']}")
    return res


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------
ABLATIONS = [
    ("baseline", {}), ("PAGS off", {"sw_pags": 0}), ("SEM off", {"sw_sem": 0}),
    ("JCAD off", {"jcad_enabled": 0.0}), ("fine-track boost off", {"sw_fine": 0}),
    ("adaptive kp off", {"sw_akp": 0}), ("D term off", {"sw_dterm": 0}),
    ("predict_frames shift off", {"sw_predict": 0}), ("ff_gain term off", {"sw_ff": 0}),
    ("One Euro off", {"oneeuro_enabled": 0.0}), ("median prefilter off", {"sw_median": 0}),
    ("adaptive median (5/3/1)", {"sw_median": 2}),
    ("dead-time window x0", {"dt_scale": 0.0}), ("dead-time window x0.5", {"dt_scale": 0.5}),
    ("dead-time window x1", {"dt_scale": 1.0}),
    ("ego lag 1", {"ego_lag": 1.0}), ("ego lag 2", {"ego_lag": 2.0}), ("ego lag 2.85", {"ego_lag": 2.85}),
    ("coast on miss", {"sw_coast": 1}), ("keep vel across break", {"sw_keepvel": 1}),
    ("PI integrator (untuned, replaces SEM)", {"sw_sem": 2}),
]


def _abl_job(item):
    name, p = item
    m = quick_metrics(p)
    m["name"] = name
    m["overrides"] = p
    return m


def stage_a(pool):
    log("=== Stage A: ablation at production tuning (train seeds) ===")
    rows = pool.map(_abl_job, ABLATIONS)
    base = rows[0]["robust_score_train"]
    for r in rows:
        r["delta_pct_vs_baseline"] = 100.0 * (r["robust_score_train"] - base) / base
        pt = r["per_traj_mae_d0"]
        log(f"  {r['name']:38s} score {r['robust_score_train']:.4f} ({r['delta_pct_vs_baseline']:+6.1f}%) "
            f"MAE d0/1/2 {r['mae_d0']:.3f}/{r['mae_d1']:.3f}/{r['mae_d2']:.3f} "
            f"os d0/d2 {r['overshoot_px_d0']:.1f}/{r['overshoot_px_d2']:.1f} "
            f"stat {r['stationary_cmd_activity_d0']:.3f} | "
            + " ".join(f"{t[:5]} {pt[t]:.2f}" for t in TRAJ_LIST))
    return rows


def stage_b(pool, gens, popsize):
    log("=== Stage B: structural variants, short re-tune each (core + own params) ===")
    out = []
    for name, sw, extra in VARIANTS:
        names = CORE + extra
        start = {n: init_value(n) for n in names}
        sc, p = cmaes_run(pool, name, dict(sw), names, start, gens, popsize, seed=1)
        out.append({"name": name, "switches": sw, "tuned": names, "score": sc,
                    "untuned_score": quick_metrics(dict(sw))["robust_score_train"],
                    "params": p})
        log(f"  -> {name}: untuned {out[-1]['untuned_score']:.4f} tuned {sc:.4f}")
    return out


def pick_combo(brows):
    """Union of the Stage-B variants that beat B0 under the same budget
    (at most one per mutually exclusive group). Train seeds only."""
    b0 = next(r for r in brows if r["name"] == "B0_original")["score"]
    chosen = {}
    for r in sorted(brows, key=lambda r: r["score"]):
        if r["name"] == "B0_original" or r["score"] >= b0 - 0.005:
            continue
        grp = GROUPS.get(r["name"], r["name"])
        if grp not in chosen:
            chosen[grp] = r
    return list(chosen.values()), b0


def stage_c(pool, res, gens_orig, gens_combo, popsize):
    log("=== Stage C: CMA-ES on robust_score(TRAIN_SEEDS) ===")
    prod = {n: init_value(n) for n in ORIG_PARAMS}
    sc_o, p_o = cmaes_run(pool, "C_original", {}, ORIG_PARAMS, prod, gens_orig, popsize, seed=2)
    chosen, _ = pick_combo(res["ablations"]["stage_b"])
    chosen.sort(key=lambda r: r["score"])
    base, extra = {}, []
    for r in chosen:
        base.update(r["switches"])
        extra += [n for n in r["tuned"] if n not in CORE and n not in extra]
    names = ORIG_PARAMS + extra
    start = dict(prod)
    if chosen:  # core from the best chosen variant, extras from their own variant
        start.update({n: chosen[0]["params"][n] for n in CORE})
        for r in chosen:
            start.update({n: r["params"][n] for n in r["tuned"] if n not in CORE})
    log(f"[C_combo] switches {base} from {[r['name'] for r in chosen]}")
    sc_c, p_c = cmaes_run(pool, "C_combo", base, names, start, gens_combo, popsize, seed=3)
    return {"original": {"score": sc_o, "params": p_o, "tuned": ORIG_PARAMS},
            "combo": {"score": sc_c, "params": p_c, "tuned": names,
                      "variants": [r["name"] for r in chosen]}}


def final_eval(res):
    log("=== Final evaluation (full_report: train+test, delay 0/1/2) ===")
    entries = {"reference": ReferenceController,
               "retuned_original": _Maker(SCfg(**res["stage_c"]["original"]["params"])),
               "candidate": _Maker(SCfg(**res["stage_c"]["combo"]["params"]))}
    summ, rsd = {}, {}
    for k, mk in entries.items():
        rep = full_report(mk)
        res[k] = rep
        rsd[k] = {"train": robust_score(mk, TRAIN_SEEDS)[0], "test": robust_score(mk, TEST_SEEDS)[0]}
        summ[k] = summarize(rep, rsd[k])
        for d in (0, 1, 2):
            log(format_report(f"{k} test delay={d}", rep[f"test_delay{d}"]))
        log(f"{k} robust_score train {rsd[k]['train']:.4f} test {rsd[k]['test']:.4f}")
    ref = summ["reference"]
    for k in ("retuned_original", "candidate"):
        for d in (0, 1, 2):
            a, b = ref[f"test_delay{d}"]["avg_mae"], summ[k][f"test_delay{d}"]["avg_mae"]
            summ[k][f"test_delay{d}"]["mae_change_pct_vs_reference"] = 100.0 * (b - a) / a
        summ[k]["robust_score_change_pct_vs_reference"] = {
            s: 100.0 * (rsd[k][s] - rsd["reference"][s]) / rsd["reference"][s] for s in ("train", "test")}
    res["robust_score"] = rsd
    res["summary"] = summ
    res["traces"] = {"candidate": trace_check(res["stage_c"]["combo"]["params"], "candidate"),
                     "retuned_original": trace_check(res["stage_c"]["original"]["params"], "retuned_orig"),
                     "reference": trace_check({}, "reference")}
    res["params"] = {"candidate": res["stage_c"]["combo"]["params"],
                     "retuned_original": res["stage_c"]["original"]["params"]}


def load():
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            return json.load(f)
    return {}


def save(res):
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=1, default=float)


STATIC = {
    "name": "experiment_structural",
    "approach": ("Structural ablation of the existing nonlinear P(D) controller "
                 "(sim.compute_aim_movement copied with feature switches, bit-exact "
                 "vs ReferenceController at defaults), structural variants (acquire/track "
                 "gain sets replacing PAGS, PI integrator with anti-windup replacing SEM, "
                 "adaptive/no median, tunable dead-time window scale and ego lag, coast on "
                 "miss / keep velocity across breaks, pruning), then CMA-ES re-optimisation "
                 "of (i) the original structure and (ii) the union of helpful variants."),
    "fitness_definition": ("exp_harness.robust_score(make_controller, TRAIN_SEEDS) unmodified: "
                           "0.5*MAE(d0)+0.3*MAE(d1)+0.2*MAE(d2) + 0.05*mean step overshoot px "
                           "+ 0.3*mean stationary cmd activity over delays 0/1/2. Pure numpy "
                           "CMA-ES (opt_cmaes2.CMAES), sigmoid-bounded params, best-ever sample "
                           "kept. Selection between variants on train seeds only."),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true",
                    help="skip optimisation, re-score saved params")
    ap.add_argument("--stages", default="ABCF")
    ap.add_argument("--b-gens", type=int, default=8)
    ap.add_argument("--c-gens-orig", type=int, default=30)
    ap.add_argument("--c-gens-combo", type=int, default=36)
    ap.add_argument("--pop", type=int, default=14)
    args = ap.parse_args()
    stages = "F" if args.eval_only else args.stages
    t0 = time.time()
    assert_reproduces_reference()
    log("struct_compute(SCfg()) reproduces ReferenceController bit-for-bit "
        "(6 traj x 5 train seeds x delay 0,2)")
    res = load()
    res.update(STATIC)
    res.setdefault("ablations", {})
    with mp.Pool(2) as pool:
        if "A" in stages:
            res["ablations"]["stage_a"] = stage_a(pool)
            save(res)
        if "B" in stages:
            res["ablations"]["stage_b"] = stage_b(pool, args.b_gens, 12)
            save(res)
        if "C" in stages:
            res["stage_c"] = stage_c(pool, res, args.c_gens_orig, args.c_gens_combo, args.pop)
            save(res)
    if "F" in stages:
        final_eval(res)
        save(res)
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
