#!/usr/bin/env python3
"""Shared evaluation harness for controller experiments (experiment_*.py).

Wraps sim.py's world/noise/camera models (imported, not rewritten) behind a
controller-agnostic episode loop so that structurally different controllers
are scored with identical noise streams and identical metric definitions.

With plant_delay=0 and subticks=1 the loop is step-for-step identical to
sim.run_sim / opt_cmaes2.run_sim_custom (same RNG draw order), so the
ReferenceController reproduces the official sim numbers exactly.

Extensions over sim.run_sim (both default OFF):
  plant_delay : int frames. A command emitted at frame k reaches the camera at
                frame k+plant_delay (FIFO). sim.py applies the command instantly
                (plant_delay=0) although the controller is told
                deadtime_frames~=1.96; the real rig measures emit->visible
                10.2 ms ~= 1.5 frames @143fps, i.e. plant_delay 1..2.
  subticks    : int K. Each frame is split into K mouse ticks (1 kHz HID vs
                143 fps capture ~= 7). The target moves continuously, the
                controller may return K (dx,dy) pairs, and the error is sampled
                at every tick. K=1 is the official metric.

Controller protocol (duck-typed):
  reset()            -> None           called once per episode
  step(obs: Obs)     -> (dx, dy) ints  or a list of K (dx, dy) int pairs
Controllers only ever see Obs (noisy detection); never ground truth.
"""
import dataclasses
import math
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import (AimConfig, AimState, TRAJECTORIES, FPSCamera, NoiseModel,
                 PipelineModel, NetworkModel, TargetTrackingModel,
                 compute_aim_movement, rescale_aim_config_for_rate,
                 push_inflight)

TRAJ_LIST = list(TRAJECTORIES.keys())
TRAIN_SEEDS = [42, 137, 256, 999, 1337]
TEST_SEEDS = [11, 23, 58, 101, 202, 404, 808, 1616, 3232, 6464]
N_FRAMES = 300
MODEL_SIZE = 160
STEP_FRAME = 30          # sim.trajectory_step_response defaults
STEP_SIZE_PX = 40.0


@dataclass
class Obs:
    valid: bool            # False = missed detection / UDP loss (det_* are None)
    det_x: Optional[float]
    det_y: Optional[float]
    track_break: bool      # tracker declared a fresh track this frame
    target_class: int
    conf: float
    period_ms: float       # this frame's capture period
    rate_scale: float      # period / tuned period, clamped+quantised like runtime
    deadtime_frames: float # runtime's adaptive dead-time estimate for this frame
    screen_cx: float
    screen_cy: float


class ReferenceController:
    """Current production controller: sim.compute_aim_movement, driven exactly
    like sim.run_sim does (rate rescale, adaptive deadtime, miss handling)."""

    def __init__(self, cfg: Optional[AimConfig] = None):
        self.cfg = cfg if cfg is not None else AimConfig()
        self.state = AimState()

    def reset(self):
        self.state = AimState()

    def step(self, obs: Obs):
        s = self.state
        if obs.track_break and s.has_track:
            s.has_track = 0
        if not obs.valid:
            s.frames_since_seen += 1
            push_inflight(s, 0.0, 0.0)
            return 0, 0
        s.frames_since_seen = 0
        cfg = dataclasses.replace(self.cfg)
        if obs.rate_scale != 1.0:
            rescale_aim_config_for_rate(cfg, obs.rate_scale)
        cfg.deadtime_frames = obs.deadtime_frames
        return compute_aim_movement(obs.det_x, obs.det_y, obs.screen_cx,
                                    obs.screen_cy, 1.0, 1.0, cfg, s,
                                    obs.target_class, obs.conf)


@dataclass
class Episode:
    traj: str
    seed: int
    err: List[float] = field(default_factory=list)    # |error| per tick
    ex: List[float] = field(default_factory=list)     # signed x error per tick
    ey: List[float] = field(default_factory=list)
    cmd_x: List[int] = field(default_factory=list)    # emitted command per tick
    cmd_y: List[int] = field(default_factory=list)
    subticks: int = 1
    misses: int = 0
    track_breaks: int = 0


def run_episode(controller, traj_name: str, seed: int, n_frames: int = N_FRAMES,
                plant_delay: int = 0, subticks: int = 1) -> Episode:
    camera = FPSCamera()
    rng = random.Random(seed)
    noise = NoiseModel(seed=seed)
    pipeline = PipelineModel(rng)
    network = NetworkModel(rng)
    tracker = TargetTrackingModel(rng)
    traj_fn = TRAJECTORIES[traj_name]
    ep = Episode(traj_name, seed, subticks=subticks)
    cx = cy = MODEL_SIZE / 2.0
    target_class = 0
    K = max(1, int(subticks))
    fifo = [(0, 0)] * (max(0, int(plant_delay)) * K)
    controller.reset()

    for frame in range(n_frames):
        period_ms = pipeline.sample_frame_period_ms()
        world_x, world_y = traj_fn(frame)
        det_x, det_y = camera.world_to_screen(world_x, world_y)
        jx, jy = noise.jitter()
        det_x += jx
        det_y += jy
        conf = noise.confidence()
        target_class, flip_offset = noise.class_flip(target_class)
        det_y += flip_offset
        missed = noise.is_missed()
        if not missed and network.is_frame_lost():
            missed = True
        track_break = tracker.update(det_x, det_y, missed)
        if missed:
            ep.misses += 1
        if track_break:
            ep.track_breaks += 1

        obs = Obs(valid=not missed,
                  det_x=None if missed else det_x,
                  det_y=None if missed else det_y,
                  track_break=bool(track_break), target_class=target_class,
                  conf=conf, period_ms=period_ms,
                  rate_scale=pipeline.compute_rate_scale(period_ms),
                  deadtime_frames=pipeline.compute_deadtime_frames(period_ms),
                  screen_cx=cx, screen_cy=cy)
        out = controller.step(obs)
        if isinstance(out, list):
            moves = [(int(a), int(b)) for a, b in out]
            moves = (moves + [(0, 0)] * K)[:K]
        else:
            moves = [(int(out[0]), int(out[1]))] + [(0, 0)] * (K - 1)

        for j in range(K):
            fifo.append(moves[j])
            dx, dy = fifo.pop(0)
            camera.apply_mouse(dx, dy)
            if K == 1:
                wx, wy = world_x, world_y
            else:
                wx, wy = traj_fn(frame + j / K)
            ax, ay = camera.world_to_screen(wx, wy)
            ex, ey = ax - cx, ay - cy
            ep.ex.append(ex)
            ep.ey.append(ey)
            ep.err.append(math.sqrt(ex * ex + ey * ey))
            ep.cmd_x.append(moves[j][0])
            ep.cmd_y.append(moves[j][1])
    return ep


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _sign_flips(seq):
    """sim.py definition: sign = +1 if v > 0 else -1; count changes."""
    n, prev = 0, 0
    for v in seq:
        cur = 1 if v > 0 else -1
        if prev != 0 and cur != prev:
            n += 1
        prev = cur
    return n


def _reversals(cmd):
    """Direction reversals among consecutive NON-ZERO commands (jitter)."""
    n, tot, prev = 0, 0, 0
    for c in cmd:
        if c == 0:
            continue
        cur = 1 if c > 0 else -1
        if prev != 0:
            tot += 1
            if cur != prev:
                n += 1
        prev = cur
    return n, tot


def _settle(err, start=0, thr=2.0, hold=10):
    """First index >= start from which err stays < thr for `hold` samples,
    relative to start. len(err)-start if never."""
    cnt = 0
    for i in range(start, len(err)):
        if err[i] < thr:
            cnt += 1
            if cnt >= hold:
                return i - hold + 1 - start
        else:
            cnt = 0
    return len(err) - start


def episode_metrics(ep: Episode) -> Dict[str, float]:
    n = len(ep.err)
    K = ep.subticks
    s = sorted(ep.err)
    fx, fy = _sign_flips(ep.ex), _sign_flips(ep.ey)
    rx, tx = _reversals(ep.cmd_x)
    ry, ty = _reversals(ep.cmd_y)
    m = {
        "mae": sum(ep.err) / n,
        "rms": math.sqrt(sum(e * e for e in ep.err) / n),
        "p95": s[int(0.95 * n)],
        "max": s[-1],
        "settle_frames": _settle(ep.err) / K,
        "osc_flips": float(fx + fy),                       # sim.py 'oscillation'
        "osc_pct": 100.0 * (fx + fy) / (2.0 * (n - 1)),    # % of samples w/ error sign flip
        "cmd_reversal_pct": 100.0 * (rx + ry) / max(1, tx + ty),
        "cmd_activity": sum(abs(a) + abs(b) for a, b in zip(ep.cmd_x, ep.cmd_y)) / n,
    }
    if ep.traj == "step_response":
        i0 = STEP_FRAME * K
        post = ep.ex[i0:]
        m["overshoot_px"] = max(0.0, -min(post))
        m["overshoot_pct"] = 100.0 * m["overshoot_px"] / STEP_SIZE_PX
        m["step_settle_frames"] = _settle(ep.err, start=i0) / K
        rise = next((i for i, v in enumerate(post) if abs(v) < 0.1 * STEP_SIZE_PX), len(post))
        m["step_rise_frames"] = rise / K
    return m


def evaluate(make_controller: Callable[[], object], seeds=TRAIN_SEEDS,
             plant_delay: int = 0, subticks: int = 1, n_frames: int = N_FRAMES,
             trajs=TRAJ_LIST) -> Dict:
    """Run all trajectories x seeds. Returns
    {"avg_mae", "per_traj": {traj: {metric: mean over seeds}}, summary keys}.
    avg_mae = mean over trajectories of (mean over seeds of episode MAE) --
    the same number opt_cmaes2.py reports."""
    per = {}
    for t in trajs:
        acc: Dict[str, float] = {}
        for sd in seeds:
            m = episode_metrics(run_episode(make_controller(), t, sd, n_frames,
                                            plant_delay, subticks))
            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + v
        per[t] = {k: v / len(seeds) for k, v in acc.items()}
    nt = len(trajs)
    out = {
        "plant_delay": plant_delay, "subticks": subticks, "seeds": list(seeds),
        "avg_mae": sum(per[t]["mae"] for t in trajs) / nt,
        "avg_rms": sum(per[t]["rms"] for t in trajs) / nt,
        "avg_p95": sum(per[t]["p95"] for t in trajs) / nt,
        "avg_osc_pct": sum(per[t]["osc_pct"] for t in trajs) / nt,
        "avg_cmd_reversal_pct": sum(per[t]["cmd_reversal_pct"] for t in trajs) / nt,
        "per_traj": per,
    }
    if "step_response" in per:
        sr = per["step_response"]
        out["step_overshoot_px"] = sr["overshoot_px"]
        out["step_overshoot_pct"] = sr["overshoot_pct"]
        out["step_settle_frames"] = sr["step_settle_frames"]
        out["step_rise_frames"] = sr["step_rise_frames"]
    if "stationary" in per:
        out["stationary_cmd_activity"] = per["stationary"]["cmd_activity"]
    return out


def robust_score(make_controller, seeds=TRAIN_SEEDS, subticks: int = 1):
    """Common training/ranking objective (lower is better). Blends the official
    zero-delay sim with delayed-plant variants and penalises step overshoot and
    command chatter on a static target, so a controller cannot win by
    exploiting sim.py's missing dead time or by trading jitter for MAE.
    Returns (score, {delay: evaluate-dict})."""
    evs = {d: evaluate(make_controller, seeds, d, subticks) for d in (0, 1, 2)}
    mae = 0.5 * evs[0]["avg_mae"] + 0.3 * evs[1]["avg_mae"] + 0.2 * evs[2]["avg_mae"]
    overshoot = sum(evs[d]["step_overshoot_px"] for d in evs) / 3.0
    chatter = sum(evs[d]["stationary_cmd_activity"] for d in evs) / 3.0
    return mae + 0.05 * overshoot + 0.3 * chatter, evs


def full_report(make_controller, subticks: int = 1) -> Dict:
    """Standard report every experiment must save: train + held-out seeds,
    plant_delay 0 (official sim), 1 and 2 (dead-time robustness)."""
    rep = {}
    for name, seeds in (("train", TRAIN_SEEDS), ("test", TEST_SEEDS)):
        for d in (0, 1, 2):
            rep[f"{name}_delay{d}"] = evaluate(make_controller, seeds, d, subticks)
    return rep


def format_report(label: str, ev: Dict) -> str:
    lines = [f"{label}: avg MAE {ev['avg_mae']:.3f} | RMS {ev['avg_rms']:.3f} | "
             f"osc {ev['avg_osc_pct']:.1f}% | cmd-rev {ev['avg_cmd_reversal_pct']:.1f}% | "
             f"step overshoot {ev.get('step_overshoot_px', 0):.2f}px "
             f"({ev.get('step_overshoot_pct', 0):.1f}%) settle {ev.get('step_settle_frames', 0):.1f}f"]
    for t, m in ev["per_traj"].items():
        lines.append(f"  {t:14s} MAE {m['mae']:6.3f} RMS {m['rms']:6.3f} P95 {m['p95']:6.2f} "
                     f"settle {m['settle_frames']:6.1f} osc {m['osc_pct']:5.1f}% "
                     f"({m['osc_flips']:5.1f}) rev {m['cmd_reversal_pct']:5.1f}%")
    return "\n".join(lines)


if __name__ == "__main__":
    import time
    t0 = time.time()
    for seeds, nm in ((TRAIN_SEEDS, "train"), (TEST_SEEDS, "test")):
        for d in (0, 1, 2):
            print(format_report(f"reference {nm} delay={d}",
                                evaluate(ReferenceController, seeds, d)))
    for nm, seeds in (("train", TRAIN_SEEDS), ("test", TEST_SEEDS)):
        sc, evs = robust_score(ReferenceController, seeds)
        print(f"reference robust_score {nm}: {sc:.4f} (stationary cmd_activity "
              f"{evs[0]['stationary_cmd_activity']:.3f})")
    print(format_report("reference train delay=0 subticks=7",
                        evaluate(ReferenceController, TRAIN_SEEDS, 0, 7)))
    print(f"{time.time() - t0:.1f}s")
