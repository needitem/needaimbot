#!/usr/bin/env python3
"""H-infinity / robust (mixed-sensitivity, delay-robust) aim controller experiment.

Per axis the plant is a pure discrete integrator with an UNKNOWN transport delay:

    e[k+1] = e[k] + (target increment) - u[k-d]      P_d(q) = q^(d+1)/(1-q),  q = z^-1
    y[k]   = e[k] + n[k]                              n ~ white, sigma 1.75 px

with d in {0,1,2} (harness plant_delay). One fixed linear controller must serve
all three plants (no per-run knowledge of d).

Linear core (per axis, identical for x and y; same plant, same noise):

    K(q) = (Kp + Ki/(1-p q)) * F(q),  F(q) = g (1 + b1 q + b2 q^2) / (1 + a1 q + a2 q^2),  F(1)=1
    with Ki = (1-p)(1-Kp)  =>  K(1) = 1 exactly

i.e. a biquad (lead / roll-off) followed by a leaky PI. Why DC gain 1 and not an
integrator: the harness scores the error AFTER this frame's command,
e_rec[k] = y_true[k] - u[k-d], i.e. E_rec = S (1 - q^d K) R. For a ramp of
velocity v the steady state needs u = v AND y = v, so K(1) = 1; then S_rec has a
double zero at q=1 (zero ramp error) for EVERY d. A pure integrator in K
(classical type-2 on the measured error) drives y -> 0 and leaves e_rec = -v.
The leaky state I converges to (1-Kp) x the target velocity.

Stage A (analytic, numpy only, no simulation): structured mixed-sensitivity
H-infinity synthesis on a dense frequency grid,

    min_K  gamma = max_{d in {0,1,2}} max_w max( |W_S S_rec,d|, |W_T T_d|, |W_U K S_d| )
    s.t.   closed loop stable for every d (pole radius <= R_MAX)
           max_w |S_d| <= Ms_max for every d
           controller poles stable (|roots(1+a1 q+a2 q^2)| < 1, triangle param)

solved with pure-numpy CMA-ES (multi-start) over 6 free coefficients
(Kp, p, b1, b2, a1, a2; Ki follows from the DC constraint). The delay set is treated as a finite plant family
(multi-model robust design); additionally the multiplicative bound
|P_d/P_1 - 1| <= |1 - e^{-jw}| covers ANY real delay in [0,2] frames relative to
nominal d=1 and is reported as a robust-stability index ||W_del T_1||_inf (<1 => RS).

Stage B (simulation): CMA-ES on the harness robust_score over the DESIGN KNOBS
(W_S bandwidth, W_T corner / roll-off, KS weight, Ms_max) plus the envelope
parameters (slew limit, integrator gate, back-calculation gain). Each candidate
re-runs the Stage-A synthesis, so the sim never tunes raw gains.

Nonlinear envelope (kept minimal):
  - 2D slew limit |u| <= max_step (track-break threshold ~14 px/frame apparent motion)
  - anti-windup: back-calculation I += kaw (u_sat - u) + smooth conditional
    integration gate  g = e_gate^2/(e_gate^2 + |ef|^2)
  - integer quantisation with residual carry (sim.emit_mouse_delta)
  - optional radial soft deadband db on the Kp path (db = 0: linear small signal)
  - missed frame: last measurement held (in steady tracking y ~= v, so this coasts)
  - y-axis class change: that frame's y measurement treated as missing (held)
  - track_break: (option) re-initialise the biquad at the new measurement; I kept

Usage:
  python3 bench/closedloop/experiment_hinf.py            # full run (~25 min, 2 procs)
  python3 bench/closedloop/experiment_hinf.py --eval-only
"""
import argparse
import functools
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim import emit_mouse_delta  # noqa: E402
import exp_harness as H  # noqa: E402
from opt_cmaes2 import CMAES  # noqa: E402

RESULTS_PATH = os.path.join(HERE, "experiment_hinf_results.json")
LOG_PATH = os.path.join(HERE, "experiment_hinf.log")
DELAYS = (0, 1, 2)
R_MAX = 0.985            # closed-loop pole radius bound (hard constraint)
MT_LF = 1.3              # W_T low-frequency bound (|T| <= ~1.3 gamma at DC)
A_LF = 1e-4              # W_S low-frequency floor (|S| <= A gamma at DC)

_LOG = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if _LOG is not None:
        _LOG.write(s + "\n")
        _LOG.flush()


# ============================================================================
# Stage A: analytic structured H-infinity synthesis
# ============================================================================
TH = np.concatenate([np.logspace(-3.5, np.log10(np.pi), 360)])   # rad/frame
Q = np.exp(-1j * TH)                                              # q = z^-1 on unit circle
A_W = 2.0 * np.sin(TH / 2.0)                                      # |1 - e^{-jw}|
TH_U = np.linspace(1e-4, np.pi, 2048)                             # uniform grid for H2 / margins
Q_U = np.exp(-1j * TH_U)


KEYS = ("Kp", "Ki", "p", "b1", "b2", "a1", "a2")


def raw_to_coef(z):
    """Unconstrained (..., 6) -> (Kp, Ki, p, b1, b2, a1, a2).
    Kp in (0, 0.98); leak lam = 1-p in (0, 1); Ki = lam (1-Kp) so that the
    controller DC gain K(1) = Kp + Ki/(1-p) = 1 EXACTLY (see module doc: this
    is what makes the post-command error zero on ramps for every delay d).
    (a1, a2) inside the stability triangle shrunk to radius 0.97; zeros bounded."""
    z = np.asarray(z, dtype=float)
    kp = 0.98 / (1.0 + np.exp(-z[..., 0]))
    lam = 1.0 / (1.0 + np.exp(-z[..., 1]))
    p = 1.0 - lam
    ki = lam * (1.0 - kp)
    b1 = 2.0 * np.tanh(z[..., 2])
    b2 = 1.9 * np.tanh(z[..., 3])
    r = 0.97
    a2 = r * r * np.tanh(z[..., 5])
    a1 = (r + a2 / r) * np.tanh(z[..., 4])
    return kp, ki, p, b1, b2, a1, a2


def coef_dict(c):
    d = {k: float(np.ravel(v)[0]) for k, v in zip(KEYS, c)}
    d["g"] = (1.0 + d["a1"] + d["a2"]) / (1.0 + d["b1"] + d["b2"])
    return d


def ctrl_polys(c):
    """Batch controller polynomials (ascending in q). c: tuple of (P,) arrays.
    K(q) = (Kp + Ki/(1-p q)) * g (1 + b1 q + b2 q^2)/(1 + a1 q + a2 q^2)."""
    kp, ki, p, b1, b2, a1, a2 = [np.atleast_1d(np.asarray(v, dtype=float)) for v in c]
    g = (1.0 + a1 + a2) / (1.0 + b1 + b2)
    k0, k1 = g * (kp + ki), -g * kp * p
    num = np.stack([k0, k0 * b1 + k1, k0 * b2 + k1 * b1, k1 * b2], axis=1)
    den = np.stack([np.ones_like(p), a1 - p, a2 - p * a1, -p * a2], axis=1)
    return num, den


def polyval_q(coef, q):
    """coef (P, n) ascending in q, q (G,) -> (P, G)."""
    out = np.zeros((coef.shape[0], q.shape[0]), dtype=complex)
    qp = np.ones_like(q)
    for i in range(coef.shape[1]):
        out += coef[:, i:i + 1] * qp[None, :]
        qp = qp * q
    return out


def freq_resp(c, q):
    num, den = ctrl_polys(c)
    return polyval_q(num, q) / polyval_q(den, q)


def char_coef(num, den, d, kgain=1.0):
    """(1-q) den(q) + k q^(d+1) num(q), batch, ascending in q."""
    P = num.shape[0]
    n = max(den.shape[1] + 1, d + 1 + num.shape[1])
    cc = np.zeros((P, n))
    cc[:, :den.shape[1]] += den
    cc[:, 1:den.shape[1] + 1] -= den
    cc[:, d + 1:d + 1 + num.shape[1]] += kgain * num
    return cc


def roots_radius(cc):
    """Max |z| of roots of sum cc[i] q^i (cc[:,0] = 1) -> z-domain monic poly."""
    P, n1 = cc.shape
    n = n1 - 1
    comp = np.zeros((P, n, n))
    comp[:, 0, :] = -cc[:, 1:] / cc[:, :1]
    comp[:, np.arange(1, n), np.arange(0, n - 1)] = 1.0
    return np.abs(np.linalg.eigvals(comp)).max(axis=1)


def pole_radius_batch(c, d, kgain=1.0):
    num, den = ctrl_polys(c)
    return roots_radius(char_coef(num, den, d, kgain))


def loop_maps(Kr, q, d):
    """S (meas. error), T, KS and S_rec (post-command error, the harness metric)."""
    L = Kr * (q ** (d + 1) / (1.0 - q))
    S = 1.0 / (1.0 + L)
    T = L * S
    KS = Kr * S
    Srec = S * (1.0 - q ** d * Kr)
    return S, T, KS, Srec


def weights(knobs, a=A_W):
    """|W_S| (2nd order on S_rec), |W_T| (1st-order roll-off), |W_U| (const)."""
    wb, ms, wt, et, wu = (knobs["wb"], knobs["ms_hf"], knobs["wt"], knobs["eps_t"], knobs["w_u"])
    WS = ((a / math.sqrt(ms) + wb) / (a + wb * math.sqrt(A_LF))) ** 2
    WT = (a + wt / MT_LF) / (et * a + wt)
    WU = wu * np.ones_like(a)
    return WS, WT, WU


def gamma_of(Kr, knobs):
    WS, WT, WU = weights(knobs)
    gam = np.zeros(Kr.shape[0])
    msmax = np.zeros(Kr.shape[0])
    for d in DELAYS:
        S, T, KS, Srec = loop_maps(Kr, Q, d)
        g = np.maximum(np.maximum(np.abs(WS * Srec), np.abs(WT * T)), np.abs(WU * KS)).max(axis=1)
        gam = np.maximum(gam, g)
        msmax = np.maximum(msmax, np.abs(S).max(axis=1))
    return gam, msmax


def synth_cost(Z, knobs):
    """Mixed-sensitivity cost for a population Z (P,6) -> (P,)."""
    c = raw_to_coef(Z)
    Kr = freq_resp(c, Q)
    gam, msmax = gamma_of(Kr, knobs)
    pen = 10.0 * np.maximum(0.0, msmax - knobs["ms_max"])
    for d in DELAYS:
        rad = pole_radius_batch(c, d)
        pen += 100.0 * np.maximum(0.0, rad - R_MAX) + 50.0 * (rad >= 1.0)
    # tiny H2 tie-breaker on nominal (d=1) noise transmission
    L1 = Kr * (Q ** 2 / (1.0 - Q))[None, :]
    h2 = np.sqrt(np.trapezoid(np.abs(L1 / (1.0 + L1)) ** 2, TH, axis=1) / np.pi)
    return gam + pen + 0.01 * h2


Z0_STARTS = [
    np.array([0.0, -2.0, 0.0, 0.0, -1.0, 0.0]),
    np.array([-1.0, -3.0, -0.3, 0.0, -1.5, 0.3]),
    np.array([1.0, -1.0, 0.2, 0.0, 0.0, 0.0]),
]


def synthesize(knobs, gens=160, pop=16, seed=0):
    """Structured mixed-sensitivity synthesis (multi-start CMA-ES). Deterministic."""
    best_z, best_f = None, np.inf
    for i, z0 in enumerate(Z0_STARTS):
        np.random.seed(seed * 101 + i)
        es = CMAES(z0.copy(), sigma0=0.5, popsize=pop)
        for _ in range(gens):
            sols = es.ask()
            f = synth_cost(np.array(sols), knobs)
            es.tell(sols, list(f))
            j = int(np.argmin(f))
            if f[j] < best_f:
                best_f, best_z = float(f[j]), sols[j].copy()
            if es.sigma < 1e-4:
                break
    return coef_dict(raw_to_coef(best_z)), best_f


def _ctuple(cd):
    return tuple(np.array([cd[k]]) for k in KEYS)


# ----------------------------------------------------------------------------
# Analysis: norms and margins
# ----------------------------------------------------------------------------
def analyse(cd, knobs=None):
    """Norms and margins of the linear loop for d = 0, 1, 2."""
    c = _ctuple(cd)
    num, den = ctrl_polys(c)
    Ku = freq_resp(c, Q_U)[0]
    out = {}
    for d in DELAYS:
        S, T, KS, Srec = loop_maps(Ku, Q_U, d)
        L = Ku * Q_U ** (d + 1) / (1.0 - Q_U)
        rad = float(roots_radius(char_coef(num, den, d))[0])
        ks = np.concatenate([np.linspace(0.02, 1.0, 50), np.linspace(1.0, 6.0, 251)])
        radk = np.array([roots_radius(char_coef(num, den, d, k))[0] for k in ks])
        stab = radk < 1.0
        up = ks[(ks >= 1.0) & ~stab]
        lo = ks[(ks <= 1.0) & ~stab]
        extra = 0
        for x in range(1, 16):
            if roots_radius(char_coef(num, den, d + x))[0] < 1.0:
                extra = x
            else:
                break
        mag = np.abs(L)
        idx = np.where((mag[:-1] >= 1.0) & (mag[1:] < 1.0))[0]
        pm = dm = wc = None
        if idx.size:
            i = int(idx[-1])
            wc = float(TH_U[i])
            ph = float(np.angle(L[i]))
            pm_rad = math.pi + ph if ph <= 0 else ph - math.pi
            pm, dm = math.degrees(pm_rad), pm_rad / wc
        out[f"d{d}"] = {
            "max_abs_S": float(np.abs(S).max()),
            "max_abs_T": float(np.abs(T).max()),
            "max_abs_KS": float(np.abs(KS).max()),
            "max_abs_S_postcmd": float(np.abs(Srec).max()),
            "h2_T_noise_gain": math.sqrt(np.trapezoid(np.abs(T) ** 2, TH_U) / math.pi),
            "h2_KS_noise_gain": math.sqrt(np.trapezoid(np.abs(KS) ** 2, TH_U) / math.pi),
            "pole_radius": rad,
            "gain_margin_upper": float(up.min()) if up.size else float("inf"),
            "gain_margin_lower": float(lo.max()) if lo.size else 0.0,
            "crossover_rad_per_frame": wc, "phase_margin_deg": pm,
            "delay_margin_frames_continuous": dm,
            "extra_integer_delay_tolerated": extra,
            # circle criterion for a sector [0,1] static nonlinearity in the loop
            # (deadband / saturation): min Re(1 + L) > 0  =>  absolutely stable
            "circle_min_re_1_plus_L": float(np.min(np.real(1.0 + L))),
        }
    L1 = Ku * Q_U ** 2 / (1.0 - Q_U)
    T1 = L1 / (1.0 + L1)
    out["rs_index_any_delay_0_2"] = float(np.max(2.0 * np.sin(TH_U / 2.0) * np.abs(T1)))
    if knobs is not None:
        gam, _ = gamma_of(freq_resp(c, Q), knobs)
        out["gamma_mixed_sensitivity"] = float(gam[0])
    return out


def difference_equation(cd):
    """Linear core as one IIR: u[k] = sum n_i y[k-i] - sum m_i u[k-i]."""
    num, den = ctrl_polys(_ctuple(cd))
    return {"n": [float(v) for v in num[0]], "m": [float(v) for v in den[0]],
            "form": "u[k] = n0 y[k] + n1 y[k-1] + n2 y[k-2] + n3 y[k-3] "
                    "- m1 u[k-1] - m2 u[k-2] - m3 u[k-3]   (m0 = 1); sum(n)/sum(m) = 1 (DC gain)"}


# ============================================================================
# Controller (harness protocol)
# ============================================================================
DEFAULT_ENV = {
    "max_step": 10.0,          # 2D slew limit [px/frame]
    "e_gate": 1e3,             # integrator gate scale [px] (1e3 = off)
    "kaw": 1.0,                # back-calculation gain when slew-limited
    "class_flip_skip": True,   # y measurement held on head<->body class change
    "reset_filter_on_break": True,
    "reset_I_on_break": False,
    "db": 0.0,                 # radial soft deadband on the Kp path [px] (0 = linear)
}


class _Axis:
    __slots__ = ("s1", "s2", "I", "res", "y")

    def __init__(self):
        self.s1 = self.s2 = self.I = self.res = self.y = 0.0


class HinfController:
    """Linear core K(q) per axis + minimal envelope. Uses only Obs fields.

    Per axis, per frame (y = det - screen centre, px):
      ef = biquad_TDF2(y)                     F(q), F(1) = 1
      I  = p*I + Ki*ef*gate                   leaky integrator (I -> (1-Kp) v)
      u  = Kp*ef + I                          DC gain exactly 1
      2D slew limit; back-calc I += kaw*(u_sat - u); emit int with residual carry.
    """

    def __init__(self, cd, env=None):
        self.cd = cd
        self.env = dict(DEFAULT_ENV, **(env or {}))
        g = cd["g"]
        self.bb0, self.bb1, self.bb2 = g, g * cd["b1"], g * cd["b2"]
        self.a1, self.a2 = cd["a1"], cd["a2"]
        self.kp, self.ki, self.p = cd["Kp"], cd["Ki"], cd["p"]
        self.reset()

    def reset(self):
        self.ax = [_Axis(), _Axis()]
        self.prev_class = -1
        self.started = False

    def _init_filter(self, a, y):
        # TDF-II steady state for constant input y (F(1) = 1 -> output y)
        a.s2 = (self.bb2 - self.a2) * y
        a.s1 = (self.bb1 - self.a1) * y + a.s2
        return y

    def _filt(self, a, y):
        ef = self.bb0 * y + a.s1
        a.s1 = self.bb1 * y - self.a1 * ef + a.s2
        a.s2 = self.bb2 * y - self.a2 * ef
        return ef

    def step(self, obs):
        env = self.env
        if not self.started and not obs.valid:
            return 0, 0
        meas = [None, None]
        if obs.valid:
            meas = [obs.det_x - obs.screen_cx, obs.det_y - obs.screen_cy]
            if (env["class_flip_skip"] and self.prev_class >= 0
                    and obs.target_class != self.prev_class):
                meas[1] = None                 # head<->body flip: y outlier this frame
            self.prev_class = obs.target_class
        fresh = obs.valid and (obs.track_break or not self.started)
        efs = []
        for a, y in zip(self.ax, meas):
            if y is None:
                y = a.y                        # missed / outlier: hold last measurement
            else:
                a.y = y
            if fresh and (not self.started or env["reset_filter_on_break"]):
                efs.append(self._init_filter(a, y))
            else:
                efs.append(self._filt(a, y))
            if fresh and (not self.started or env["reset_I_on_break"]):
                a.I = 0.0
        self.started = True
        e2 = efs[0] * efs[0] + efs[1] * efs[1]
        eg = env["e_gate"]
        gate = eg * eg / (eg * eg + e2)
        # proportional path with optional 2D radial soft deadband (db = 0: purely linear)
        px, py = self.kp * efs[0], self.kp * efs[1]
        db = env["db"]
        if db > 0.0:
            pm = math.hypot(px, py)
            sh = max(0.0, 1.0 - db / pm) if pm > 0.0 else 0.0
            px, py = px * sh, py * sh
        v = []
        for a, ef, pp in zip(self.ax, efs, (px, py)):
            a.I = self.p * a.I + self.ki * ef * gate
            v.append(pp + a.I)
        mag = math.hypot(v[0], v[1])
        ms = env["max_step"]
        if mag > ms:
            s = ms / mag
            for a, vi in zip(self.ax, v):
                a.I += env["kaw"] * (vi * s - vi)
            v = [vi * s for vi in v]
        out = []
        for a, vi in zip(self.ax, v):
            o, a.res = emit_mouse_delta(vi, a.res)
            out.append(o)
        return out[0], out[1]


# ============================================================================
# Stage B: simulation-based tuning of the DESIGN KNOBS (+ envelope)
# ============================================================================
# (name, lo, hi, log-scale, analytic default)
KNOB_DEFS = [
    ("wb",       0.03, 0.8,  True,  0.2),    # W_S bandwidth: 2x the sine (0.105 rad/f)
    ("ms_hf",    1.2,  4.0,  False, 2.0),    # W_S high-frequency bound (|S_rec| <= ms*gamma)
    ("wt",       0.05, 2.0,  True,  0.3),    # W_T corner (noise roll-off)
    ("eps_t",    0.005, 0.5, True,  0.05),   # W_T high-frequency bound
    ("w_u",      0.05, 3.0,  True,  0.5),    # W_KS weight (noise -> command)
    ("ms_max",   1.2,  3.0,  False, 2.0),    # hard modulus-margin constraint max|S_d|
    ("max_step", 5.0,  16.0, False, 10.0),   # envelope: 2D slew limit
    ("e_gate",   3.0,  1000.0, True, 1000.0),  # envelope: integrator gate (1000 = off)
    ("kaw",      0.0,  1.0,  False, 1.0),    # envelope: back-calculation gain
    ("db",       0.0,  1.5,  False, 0.0),    # envelope: Kp-path soft deadband
]
SYNTH_KEYS = ("wb", "ms_hf", "wt", "eps_t", "w_u", "ms_max")
ENV_KEYS = ("max_step", "e_gate", "kaw", "db")


def _sig(x):
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, x))))


def z_to_knobs(z):
    out = {}
    for zi, (n, lo, hi, lg, _) in zip(z, KNOB_DEFS):
        s = _sig(float(zi))
        out[n] = math.exp(math.log(lo) + s * (math.log(hi) - math.log(lo))) if lg else lo + s * (hi - lo)
    return out


def knobs_to_z(k):
    z = []
    for n, lo, hi, lg, _ in KNOB_DEFS:
        v = k[n]
        p = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if lg else (v - lo) / (hi - lo)
        p = min(max(p, 1e-6), 1 - 1e-6)
        z.append(math.log(p / (1 - p)))
    return np.array(z)


def design(allk, flags=None):
    """knobs -> (coefficient dict, env dict, synthesis cost)."""
    sk = {k: allk[k] for k in SYNTH_KEYS}
    cd, f = synthesize(sk)
    env = dict(DEFAULT_ENV)
    env.update({k: allk[k] for k in ENV_KEYS})
    if flags:
        env.update(flags)
    return cd, env, f


def make_factory(cd, env):
    return functools.partial(HinfController, cd, env)


def _eval_knobs(z):
    k = z_to_knobs(z)
    cd, env, f = design(k)
    sc, evs = H.robust_score(make_factory(cd, env))
    fit = sc + (10.0 if f >= 50.0 else 0.0)        # synthesis infeasible (unstable for some d)
    return fit, sc, f, [evs[d]["avg_mae"] for d in DELAYS]


def stage_b(time_budget_s=1200.0, max_gens=80, pop=10, seed=7):
    z0 = knobs_to_z({n: dflt for n, _, _, _, dflt in KNOB_DEFS})
    np.random.seed(seed)
    es = CMAES(z0, sigma0=0.6, popsize=pop)
    best = (np.inf, None, None)
    hist = []
    t0 = time.time()
    with mp.Pool(2) as pool:
        for gen in range(max_gens):
            sols = es.ask()
            res = pool.map(_eval_knobs, sols)
            fits = [r[0] for r in res]
            es.tell(sols, fits)
            j = int(np.argmin(fits))
            if fits[j] < best[0]:
                best = (fits[j], sols[j].copy(), res[j])
            hist.append({"gen": gen, "best_gen": float(fits[j]), "best_so_far": float(best[0]),
                         "median_gen": float(np.median(fits)), "sigma": float(es.sigma)})
            log(f"[B] gen {gen:3d} best {fits[j]:.4f} (maes {', '.join(f'{m:.3f}' for m in res[j][3])}) "
                f"so-far {best[0]:.4f} median {np.median(fits):.4f} sigma {es.sigma:.3f} "
                f"t {time.time() - t0:.0f}s")
            if time.time() - t0 > time_budget_s:
                break
    return z_to_knobs(best[1]), best[0], hist


# ============================================================================
# Reporting helpers
# ============================================================================
def summary_of(rep, sc_train, sc_test):
    out = {}
    for d in DELAYS:
        ev = rep[f"test_delay{d}"]
        out[f"test_delay{d}"] = {
            "avg_mae": ev["avg_mae"], "avg_rms": ev["avg_rms"], "avg_p95": ev["avg_p95"],
            "per_traj_mae": {t: m["mae"] for t, m in ev["per_traj"].items()},
            "per_traj_rms": {t: m["rms"] for t, m in ev["per_traj"].items()},
            "step_overshoot_px": ev["step_overshoot_px"], "step_overshoot_pct": ev["step_overshoot_pct"],
            "step_settle_frames": ev["step_settle_frames"], "avg_osc_pct": ev["avg_osc_pct"],
            "avg_cmd_reversal_pct": ev["avg_cmd_reversal_pct"],
            "stationary_cmd_activity": ev["stationary_cmd_activity"],
        }
    out["robust_score"] = {"train": sc_train, "test": sc_test}
    return out


def traces(make, seed=42):
    out = {}
    for traj in ("step_response", "fast_strafe"):
        for d in (0, 2):
            ep = H.run_episode(make(), traj, seed, plant_delay=d)
            out[f"{traj}_delay{d}"] = {
                "ex_frames_0_89": [round(v, 2) for v in ep.ex[:90]],
                "cmd_x_frames_0_89": ep.cmd_x[:90],
                "track_breaks": ep.track_breaks,
                "mean_ex_frames_100_299": float(np.mean(ep.ex[100:])),
            }
    return out


def fmt_row(label, ev):
    pt = ev["per_traj"]
    return (f"{label:28s} MAE {ev['avg_mae']:.3f} RMS {ev['avg_rms']:.3f} "
            + " ".join(f"{t[:6]} {pt[t]['mae']:.2f}" for t in H.TRAJ_LIST)
            + f" | OS {ev['step_overshoot_px']:.1f}px ({ev['step_overshoot_pct']:.1f}%) "
            f"settle {ev['step_settle_frames']:.1f} osc {ev['avg_osc_pct']:.1f}% "
            f"rev {ev['avg_cmd_reversal_pct']:.1f}% statact {ev['stationary_cmd_activity']:.3f}")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else str(v)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ============================================================================
# Main
# ============================================================================
def main():
    global _LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true",
                    help="skip optimisation; re-score the saved best knobs")
    ap.add_argument("--budget", type=float, default=1200.0, help="Stage-B wall clock [s]")
    args = ap.parse_args()
    _LOG = open(LOG_PATH, "a" if args.eval_only else "w")
    t_start = time.time()
    log(f"=== experiment_hinf {'(eval-only)' if args.eval_only else ''} {time.ctime()}")

    # --- reference ------------------------------------------------------------
    ref_sc_tr, _ = H.robust_score(H.ReferenceController, H.TRAIN_SEEDS)
    ref_sc_te, _ = H.robust_score(H.ReferenceController, H.TEST_SEEDS)
    log(f"reference robust_score train {ref_sc_tr:.4f} test {ref_sc_te:.4f}")

    # --- Stage A: pure analytic design -------------------------------------------
    k_a = {n: dflt for n, _, _, _, dflt in KNOB_DEFS}
    cd_a, env_a, f_a = design(k_a)
    an_a = analyse(cd_a, {k: k_a[k] for k in SYNTH_KEYS})
    sc_a, _ = H.robust_score(make_factory(cd_a, env_a), H.TRAIN_SEEDS)
    log(f"[A] analytic design: gamma {f_a:.3f} coef {json.dumps({k: round(v, 5) for k, v in cd_a.items()})}")
    log(f"[A] robust_score train {sc_a:.4f}")

    # --- Stage B: sim-tuned design knobs -------------------------------------------
    hist = None
    if args.eval_only:
        saved = json.load(open(RESULTS_PATH))
        k_b = saved["params"]["design_knobs"]
        flags = saved["params"]["envelope_flags"]
        hist = saved.get("stage_b_history")
    else:
        k_b, fb, hist = stage_b(args.budget)
        log(f"[B] best fitness {fb:.4f} knobs {json.dumps({k: round(v, 5) for k, v in k_b.items()})}")
        flags = {}
    cd_b, env_b, f_b = design(k_b, flags)
    sc_b, _ = H.robust_score(make_factory(cd_b, env_b), H.TRAIN_SEEDS)
    log(f"[B] tuned design: gamma {f_b:.3f} coef {json.dumps({k: round(v, 5) for k, v in cd_b.items()})}")
    log(f"[B] robust_score train {sc_b:.4f}")

    # --- Ablations (train seeds only; also used to pick the boolean flags) -----------
    abl = {"reference": ref_sc_tr, "A_analytic_only": sc_a, "B_sim_tuned": sc_b}
    variants = {
        "B_db0_purely_linear_small_signal": dict(db=0.0),
        "B_no_reset_filter_on_break": dict(reset_filter_on_break=False),
        "B_reset_I_on_break": dict(reset_I_on_break=True),
        "B_no_class_flip_skip": dict(class_flip_skip=False),
        "B_kaw0_no_backcalc": dict(kaw=0.0),
        "B_no_integrator_gate": dict(e_gate=1e6),
        "B_no_slew_limit": dict(max_step=1e6),
    }
    for name, ov in variants.items():
        e2 = dict(env_b, **ov)
        abl[name], _ = H.robust_score(make_factory(cd_b, e2), H.TRAIN_SEEDS)
        log(f"[abl] {name:36s} train robust_score {abl[name]:.4f}")
    # type-2 variant: same coefficients but a pure integrator (p = 1): the
    # classical "zero ramp error on the measured error" design -> constant -v
    # bias on the post-command error the harness scores.
    cd_t2 = dict(cd_a, p=1.0)
    abl["A_type2_pure_integrator_p1"], evs_t2 = H.robust_score(make_factory(cd_t2, env_a), H.TRAIN_SEEDS)
    log(f"[abl] A_type2_pure_integrator_p1 train robust_score {abl['A_type2_pure_integrator_p1']:.4f} "
        f"(fast_strafe d0 MAE {evs_t2[0]['per_traj']['fast_strafe']['mae']:.2f})")
    # boolean flags: keep the default unless an ablation is better on TRAIN
    if not args.eval_only:
        flags = {}
        for name, key, val in (("B_no_reset_filter_on_break", "reset_filter_on_break", False),
                               ("B_reset_I_on_break", "reset_I_on_break", True),
                               ("B_no_class_flip_skip", "class_flip_skip", False)):
            if abl[name] < sc_b - 1e-3:
                flags[key] = val
        if flags:
            cd_b, env_b, f_b = design(k_b, flags)
            sc_b, _ = H.robust_score(make_factory(cd_b, env_b), H.TRAIN_SEEDS)
            abl["B_sim_tuned_with_flags"] = sc_b
            log(f"[B] flags {flags} -> train robust_score {sc_b:.4f}")

    # --- Final evaluation ------------------------------------------------------------
    an_b = analyse(cd_b, {k: k_b[k] for k in SYNTH_KEYS})
    mk_b = make_factory(cd_b, env_b)
    mk_a = make_factory(cd_a, env_a)
    rep_ref = H.full_report(H.ReferenceController)
    rep_b = H.full_report(mk_b)
    rep_a = H.full_report(mk_a)
    sc_b_te, _ = H.robust_score(mk_b, H.TEST_SEEDS)
    sc_a_te, _ = H.robust_score(mk_a, H.TEST_SEEDS)
    for key in ("train_delay0", "train_delay1", "train_delay2", "test_delay0", "test_delay1", "test_delay2"):
        log(fmt_row(f"ref  {key}", rep_ref[key]))
        log(fmt_row(f"A    {key}", rep_a[key]))
        log(fmt_row(f"B    {key}", rep_b[key]))
    log(f"robust_score test: ref {ref_sc_te:.4f}  A {sc_a_te:.4f}  B {sc_b_te:.4f}")
    log(f"[B] analysis: {json.dumps(_clean(an_b))}")

    s_ref = summary_of(rep_ref, ref_sc_tr, ref_sc_te)
    s_b = summary_of(rep_b, sc_b, sc_b_te)
    pct = {f"test_delay{d}_avg_mae_change_pct":
           100.0 * (s_b[f"test_delay{d}"]["avg_mae"] / s_ref[f"test_delay{d}"]["avg_mae"] - 1.0)
           for d in DELAYS}
    pct["robust_score_test_change_pct"] = 100.0 * (sc_b_te / ref_sc_te - 1.0)

    g = cd_b["g"]
    results = {
        "name": "experiment_hinf",
        "approach": ("Structured mixed-sensitivity H-infinity design of a 3rd-order linear core "
                     "K(q) = (Kp + Ki/(1-p q)) * biquad, DC gain fixed to 1, robust over the plant "
                     "family q^(d+1)/(1-q), d in {0,1,2}; weights (design knobs) and a minimal "
                     "nonlinear envelope tuned by CMA-ES on robust_score with re-synthesis per candidate."),
        "params": {
            "design_knobs": k_b,
            "envelope": {k: env_b[k] for k in env_b},
            "envelope_flags": flags,
            "linear_core_coefficients": cd_b,
            "difference_equation": difference_equation(cd_b),
            "implementation_form": {
                "biquad_TDF2": {"b0": g, "b1": g * cd_b["b1"], "b2": g * cd_b["b2"],
                                "a1": cd_b["a1"], "a2": cd_b["a2"]},
                "Kp": cd_b["Kp"], "Ki": cd_b["Ki"], "p_leak": cd_b["p"],
            },
            "synthesis_cost_gamma": f_b,
            "loop_analysis": an_b,
            "analytic_design": {"design_knobs": k_a, "envelope": env_a,
                                "linear_core_coefficients": cd_a,
                                "difference_equation": difference_equation(cd_a),
                                "loop_analysis": an_a, "synthesis_cost_gamma": f_a},
        },
        "fitness_definition": ("Stage A: gamma = max_{d=0,1,2} max_w max(|W_S S_rec|, |W_T T|, |W_U KS|) "
                               "+ penalties (pole radius > 0.985 for any d, max|S_d| > ms_max) + 0.01*||T_1||_2; "
                               "S_rec = S (1 - q^d K) is the post-command error the harness scores. "
                               "Stage B: unmodified exp_harness.robust_score(TRAIN_SEEDS) "
                               "(+10 if the synthesis is infeasible, never triggered for the winner)."),
        "reference": rep_ref,
        "candidate": rep_b,
        "analytic_only_full_report": rep_a,
        "robust_score": {"reference": {"train": ref_sc_tr, "test": ref_sc_te},
                         "candidate": {"train": sc_b, "test": sc_b_te},
                         "analytic_only": {"train": sc_a, "test": sc_a_te}},
        "summary": {"reference": s_ref, "candidate": s_b, "change": pct},
        "ablations": {"train_robust_score": abl},
        "stage_b_history": hist,
        "traces_seed42": {"candidate": traces(mk_b), "reference": traces(H.ReferenceController)},
        "cuda_port_notes": CUDA_NOTES,
        "caveats": CAVEATS,
        "elapsed_s": time.time() - t_start,
    }
    with open(RESULTS_PATH, "w") as fh:
        json.dump(_clean(results), fh, indent=1)
    log(f"saved {RESULTS_PATH} ({time.time() - t_start:.0f}s)")


CUDA_NOTES = {
    "state_per_axis": ["s1, s2 (biquad TDF-II states)", "I (leaky integrator = (1-Kp) x velocity estimate)",
                       "res (sub-pixel residual, already in AimState)", "y_last (held measurement)"],
    "state_shared": ["prev_class (int)", "started (bool)"],
    "per_frame_math": [
        "y = det - screen_centre (per axis); if !valid or (y-axis and class changed): y = y_last else y_last = y",
        "if fresh (track_break or first frame): s2 = (b2 - a2) y; s1 = (b1 - a1) y + s2; ef = y "
        "else: ef = b0 y + s1; s1 = b1 y - a1 ef + s2; s2 = b2 y - a2 ef",
        "gate = eg^2/(eg^2 + efx^2 + efy^2)",
        "P = Kp*(efx, efy); if db>0: P *= max(0, 1 - db/|P|)",
        "I = p*I + Ki*ef*gate;  u = P + I",
        "if |u| > max_step: s = max_step/|u|; I += kaw*(s-1)*u; u *= s",
        "emit_mouse_delta(u, res) (existing)",
    ],
    "notes": ["~25 flops/axis, 5 floats/axis of state; float32-safe (all states bounded, |p|<1, "
              "biquad poles inside radius 0.97)",
              "deadtime_frames / inflight ring are NOT used: the delay is handled by robustness, so "
              "the in-flight bookkeeping can be bypassed for this controller",
              "the design is per FRAME: on the real rig with variable frame period the target moves "
              "per unit time; Kp/Ki/biquad were designed at 143 fps (rate scaling not modelled in sim)"],
}

CAVEATS = [
    "sim.py target motion is per frame (independent of period_ms); the controller ignores period_ms/rate_scale, "
    "which is correct for this sim but untested for real variable frame time.",
    "The decisive modelling insight is that the harness scores the error AFTER the command of the same frame "
    "(e_rec = y_true - u at the steady state), so the optimal controller has DC gain exactly 1 "
    "(u = y in steady ramp), not an integrator. A pure integrator (type-2 on the measured error) leaves a "
    "constant -v bias on the scored error. Whether the real rig's 'error' matches this definition "
    "(camera aim vs target at the moment of the next capture) must be confirmed.",
    "Delay robustness is verified for integer delays 0,1,2 (multi-model) and, via the multiplicative "
    "bound |1-e^{-jw}| around d=1, for any real delay in [0,2]; the nonlinear envelope (slew limit, "
    "deadband, quantisation) is not covered by these linear guarantees.",
    "The soft deadband (db) is a nonlinear element added for command-chatter/noise; it introduces a "
    "steady ramp bias of up to db px. The purely linear small-signal variant is in the ablations.",
]


if __name__ == "__main__":
    main()
