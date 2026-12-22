#!/usr/bin/env python3
"""Experiment 3: Real-frame GPU-friendly Patch Tracking (NCC + LK + PhaseCorr)
vs YOLO BBox Jitter on 400 real recorded game frames (bench/crop_ab/frames.npy),
plus closed-loop impact simulation on exp_harness.py.

Pure NumPy + ONNXRuntime (no cv2 dependency, immune to NumPy 2.x/cv2 ABI mismatch).
"""
import math
import os
import random
import sys
import time

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "bench", "closedloop"))


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    return (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).astype(np.float32)


def bilinear_resize_chw(img: np.ndarray, size: int) -> np.ndarray:
    """Fast pure-NumPy bilinear resize HWC uint8 -> 1x3xHxW float32 [0,1]."""
    sh, sw, _ = img.shape
    if sh == size and sw == size:
        x = img.astype(np.float32) * (1.0 / 255.0)
        return np.transpose(x, (2, 0, 1))[None, ...]
    ys = np.linspace(0, sh - 1, size, dtype=np.float32)
    xs = np.linspace(0, sw - 1, size, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    fy = (ys - y0)[:, None, None]
    fx = (xs - x0)[None, :, None]
    f = img.astype(np.float32)
    top = f[y0][:, x0] * (1.0 - fx) + f[y0][:, x1] * fx
    bot = f[y1][:, x0] * (1.0 - fx) + f[y1][:, x1] * fx
    out = ((top * (1.0 - fy) + bot * fy) * (1.0 / 255.0)).astype(np.float32)
    return np.ascontiguousarray(np.transpose(out, (2, 0, 1))[None, ...])


def decode_per_class(out: np.ndarray, conf_thr: float, nclass: int = 2):
    o = out[0] if out.ndim == 3 else out
    nc = o.shape[0] - 4
    res = {}
    for c in range(min(nc, nclass)):
        sc = o[4 + c]
        i = int(np.argmax(sc))
        if sc[i] > conf_thr:
            res[c] = (float(o[0, i]), float(o[1, i]), float(o[2, i]), float(o[3, i]), float(sc[i]))
    return res


def phase_correlate_subpx(a: np.ndarray, b: np.ndarray):
    """2D Hanning-windowed FFT phase correlation with parabolic sub-pixel peak."""
    h, w = a.shape
    if h < 12 or w < 12 or b.shape != a.shape:
        return None
    wy = np.hanning(h).astype(np.float32)[:, None]
    wx = np.hanning(w).astype(np.float32)[None, :]
    win = wy * wx
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    cross = fb * np.conj(fa)
    mag = np.abs(cross)
    corr = np.fft.irfft2(cross / np.maximum(mag, 1e-8), s=(h, w))
    corr = np.fft.fftshift(corr)
    cy, cx = h // 2, w // 2
    idx = int(np.argmax(corr))
    my, mx = divmod(idx, w)
    peak = float(corr[my, mx])

    sub_x = 0.0
    if 0 < mx < w - 1:
        l, c, r = float(corr[my, mx - 1]), float(corr[my, mx]), float(corr[my, mx + 1])
        den = l - 2.0 * c + r
        if abs(den) > 1e-8:
            sub_x = max(-0.5, min(0.5, 0.5 * (l - r) / den))
    sub_y = 0.0
    if 0 < my < h - 1:
        u, c, d = float(corr[my - 1, mx]), float(corr[my, mx]), float(corr[my + 1, mx])
        den = u - 2.0 * c + d
        if abs(den) > 1e-8:
            sub_y = max(-0.5, min(0.5, 0.5 * (u - d) / den))
    return (mx + sub_x) - cx, (my + sub_y) - cy, peak


def ncc_subpixel_shift(prev_g: np.ndarray, cur_g: np.ndarray,
                       cx: float, cy: float, half_tpl: int = 10, search_r: int = 10):
    """Exact CUDA-equivalent sub-pixel NCC template matcher."""
    H, W = prev_g.shape
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = ix - half_tpl, ix + half_tpl + 1
    y0, y1 = iy - half_tpl, iy + half_tpl + 1
    if x0 < search_r or y0 < search_r or x1 + search_r > W or y1 + search_r > H:
        return None
    tpl = prev_g[y0:y1, x0:x1]
    t_zero = tpl - tpl.mean()
    t_norm = float(np.sqrt(np.sum(t_zero * t_zero)))
    if t_norm < 10.0:
        return None

    th, tw = tpl.shape
    roi = cur_g[y0 - search_r:y1 + search_r, x0 - search_r:x1 + search_r]
    # Vectorized sliding window view
    wins = np.lib.stride_tricks.sliding_window_view(roi, (th, tw))
    w_mean = wins.mean(axis=(2, 3), keepdims=True)
    w_zero = wins - w_mean
    w_norm = np.sqrt(np.sum(w_zero * w_zero, axis=(2, 3)))
    num = np.sum(w_zero * t_zero[None, None, :, :], axis=(2, 3))
    ncc = num / np.maximum(w_norm * t_norm, 1e-6)

    idx = int(np.argmax(ncc))
    my, mx = divmod(idx, ncc.shape[1])
    score = float(ncc[my, mx])

    sub_x = 0.0
    if 0 < mx < ncc.shape[1] - 1:
        l, c, r = float(ncc[my, mx - 1]), float(ncc[my, mx]), float(ncc[my, mx + 1])
        den = l - 2.0 * c + r
        if abs(den) > 1e-8:
            sub_x = max(-0.5, min(0.5, 0.5 * (l - r) / den))
    sub_y = 0.0
    if 0 < my < ncc.shape[0] - 1:
        u, c, d = float(ncc[my - 1, mx]), float(ncc[my, mx]), float(ncc[my + 1, mx])
        den = u - 2.0 * c + d
        if abs(den) > 1e-8:
            sub_y = max(-0.5, min(0.5, 0.5 * (u - d) / den))

    dx = (mx + sub_x) - search_r
    dy = (my + sub_y) - search_r
    return dx, dy, score


def lk_ic_patch(prev_g: np.ndarray, cur_g: np.ndarray,
                cx: float, cy: float, half_tpl: int = 10,
                init_dx: float = 0.0, init_dy: float = 0.0, iters: int = 6):
    """Inverse-Compositional Lucas-Kanade (40-line CUDA kernel equivalent!).
    Starts from integer NCC coarse shift, refines sub-pixel shift via Gauss-Newton.
    """
    H, W = prev_g.shape
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = ix - half_tpl, ix + half_tpl + 1
    y0, y1 = iy - half_tpl, iy + half_tpl + 1
    if x0 < 2 or y0 < 2 or x1 > W - 2 or y1 > H - 2:
        return None

    tpl = prev_g[y0:y1, x0:x1]
    gx = 0.5 * (prev_g[y0:y1, x0 + 1:x1 + 1] - prev_g[y0:y1, x0 - 1:x1 - 1])
    gy = 0.5 * (prev_g[y0 + 1:y1 + 1, x0:x1] - prev_g[y0 - 1:y1 - 1, x0:x1])
    h00 = float(np.sum(gx * gx))
    h01 = float(np.sum(gx * gy))
    h11 = float(np.sum(gy * gy))
    det = h00 * h11 - h01 * h01
    if det < 1e-3:
        return None

    ys_base = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs_base = np.arange(x0, x1, dtype=np.float32)[None, :]
    dx, dy = init_dx, init_dy
    for _ in range(iters):
        xs = xs_base + dx
        ys = ys_base + dy
        if xs.min() < 0 or ys.min() < 0 or xs.max() >= W - 1 or ys.max() >= H - 1:
            return None
        xi = np.floor(xs).astype(np.int32)
        yi = np.floor(ys).astype(np.int32)
        fx = xs - xi
        fy = ys - yi
        warped = (
            cur_g[yi, xi] * (1 - fx) * (1 - fy)
            + cur_g[yi, xi + 1] * fx * (1 - fy)
            + cur_g[yi + 1, xi] * (1 - fx) * fy
            + cur_g[yi + 1, xi + 1] * fx * fy
        )
        err = warped - tpl
        # Zero-mean illumination invariance
        err = err - err.mean()
        b0 = float(np.sum(gx * err))
        b1 = float(np.sum(gy * err))
        ddx = -(h11 * b0 - h01 * b1) / det
        ddy = -(-h01 * b0 + h00 * b1) / det
        dx += ddx
        dy += ddy
        if ddx * ddx + ddy * ddy < 1e-4:
            break
    return dx, dy


def measure_real_frames(crop: int = 160, conf: float = 0.25):
    frames = np.load(os.path.join(HERE, "frames.npy"))
    onnx_path = os.path.join(REPO, "engines/sunxds_0.8.3_320_folded.onnx")
    if not os.path.exists(onnx_path):
        onnx_path = os.path.join(REPO, "engines/sunxds_0.8.3_320.onnx")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    M = 320
    W = frames.shape[2]
    off = (W - crop) // 2 if crop else 0
    scale = (crop / float(M)) if crop else 1.0

    boxes = []
    grays = []
    for f in frames:
        img = f[off:off + crop, off:off + crop, :3] if crop else f[:, :, :3]
        grays.append(rgb_to_gray(img))
        out = sess.run(None, {in_name: bilinear_resize_chw(img, M)})[0]
        d = decode_per_class(out, conf)
        b = d.get(0) if 0 in d else d.get(1)
        boxes.append(b)

    v_box, v_phase, v_ncc, v_ncc_lk = [], [], [], []
    ncc_scores = []

    for i in range(1, len(frames)):
        b0, b1 = boxes[i - 1], boxes[i]
        if b0 is None or b1 is None:
            v_box.append(None); v_phase.append(None); v_ncc.append(None); v_ncc_lk.append(None)
            continue

        cx0, cy0, bw0, bh0, _ = b0
        cx1, cy1, _, _, _ = b1
        v_box.append(((cx1 - cx0) * scale, (cy1 - cy0) * scale))

        icx, icy = cx0 * scale, cy0 * scale
        ibw, ibh = bw0 * scale, bh0 * scale

        # Phase correlation on padded box
        pad = 0.15
        x0 = max(0, int(icx - ibw * 0.5 * (1 + pad)))
        x1 = min(grays[i].shape[1], int(icx + ibw * 0.5 * (1 + pad)))
        y0 = max(0, int(icy - ibh * 0.5 * (1 + pad)))
        y1 = min(grays[i].shape[0], int(icy + ibh * 0.5 * (1 + pad)))
        rp = phase_correlate_subpx(grays[i - 1][y0:y1, x0:x1], grays[i][y0:y1, x0:x1])
        v_phase.append((rp[0], rp[1]) if rp is not None else None)

        # Sub-pixel NCC + Inverse-Compositional LK refinement
        ht = max(8, min(14, int(min(ibw, ibh) * 0.35)))
        rn = ncc_subpixel_shift(grays[i - 1], grays[i], icx, icy, half_tpl=ht, search_r=10)
        if rn is not None and rn[2] >= 0.55:
            v_ncc.append((rn[0], rn[1]))
            ncc_scores.append(rn[2])
            rl = lk_ic_patch(grays[i - 1], grays[i], icx, icy, half_tpl=ht,
                             init_dx=round(rn[0]), init_dy=round(rn[1]))
            v_ncc_lk.append(rl if rl is not None else (rn[0], rn[1]))
        else:
            v_ncc.append(None)
            v_ncc_lk.append(None)

    def vel_noise(vs, axis):
        diffs = []
        for k in range(1, len(vs)):
            if vs[k] is not None and vs[k - 1] is not None:
                diffs.append(vs[k][axis] - vs[k - 1][axis])
        if len(diffs) < 20:
            return None, len(diffs)
        return float(np.std(diffs) / math.sqrt(2.0)), len(diffs)

    def corr_with_box(vs, axis):
        a, b = [], []
        for vb, vr in zip(v_box, vs):
            if vb is not None and vr is not None:
                a.append(vb[axis]); b.append(vr[axis])
        if len(a) < 20 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    print(f"=== Real Game Frames (N={len(frames)}, crop={crop}x{crop}) ===")
    print(f"  {'Method':28s} | {'X noise (px)':>12s} | {'Y noise (px)':>12s} | {'Pairs':>5s} | {'CorrX':>6s}")
    print("  " + "-" * 76)
    stats = {}
    for label, vs in [
        ("YOLO bbox diff (baseline)",  v_box),
        ("Phase correlation (FFT)",    v_phase),
        ("Sub-pixel NCC (CUDA-ready)", v_ncc),
        ("NCC + IC-LK (CUDA-ready)",   v_ncc_lk),
    ]:
        nx, n_p = vel_noise(vs, 0)
        ny, _ = vel_noise(vs, 1)
        cx_r = corr_with_box(vs, 0)
        stats[label] = {"nx": nx, "ny": ny, "pairs": n_p, "corr_x": cx_r}
        print(f"  {label:28s} | {nx if nx else 0:12.3f} | {ny if ny else 0:12.3f} | {n_p:5d} | {cx_r:+6.2f}")

    bx = stats["YOLO bbox diff (baseline)"]["nx"]
    nx = stats["NCC + IC-LK (CUDA-ready)"]["nx"]
    if bx and nx:
        print(f"\n  -> Real-frame velocity noise reduction (NCC+IC-LK vs YOLO box): "
              f"X {100*(nx-bx)/bx:+.1f}% ({bx:.3f} -> {nx:.3f} px/frame), "
              f"avg NCC score={np.mean(ncc_scores):.3f}")
    return stats


def simulate_patch_fusion(patch_sigma_px: float):
    import exp_harness as eh

    class PatchFusedController:
        def __init__(self, patch_sigma: float, seed: int = 0):
            self.patch_sigma = patch_sigma
            self.rng = random.Random(seed + 77777)
            self.reset()

        def reset(self):
            self.ring_x = [0.0] * 8
            self.ring_y = [0.0] * 8
            self.head = 0
            self.res_x = self.res_y = 0.0
            self.has = False
            self.px = [0.0] * 4
            self.py = [0.0] * 4
            self.vx = [0.0] * 4
            self.vy = [0.0] * 4
            self.J = [0.0] * 4
            self.sel = 1
            self.prev_class = -1
            self.prev_true_ex = None
            self.prev_true_ey = None

        def _inflight(self, D: int):
            sx = sy = 0.0
            for k in range(1, D + 1):
                i = (self.head - k) % 8
                sx += self.ring_x[i]; sy += self.ring_y[i]
            return sx, sy

        def _applied_lag(self, D: int):
            i = (self.head - 1 - D) % 8
            return self.ring_x[i], self.ring_y[i]

        def _push(self, dx: float, dy: float):
            self.ring_x[self.head] = dx; self.ring_y[self.head] = dy
            self.head = (self.head + 1) % 8

        def step_with_true(self, obs: eh.Obs, true_ex: float, true_ey: float):
            if self.prev_true_ex is not None:
                dz_x = (true_ex - self.prev_true_ex) + self.rng.gauss(0.0, self.patch_sigma)
                dz_y = (true_ey - self.prev_true_ey) + self.rng.gauss(0.0, self.patch_sigma)
                has_patch = True
            else:
                dz_x = dz_y = 0.0
                has_patch = False
            self.prev_true_ex = true_ex
            self.prev_true_ey = true_ey

            class_changed = (
                obs.valid and self.prev_class >= 0 and obs.target_class != self.prev_class
            )
            if obs.valid:
                self.prev_class = obs.target_class

            if not obs.valid:
                if self.has and has_patch:
                    for h, D in enumerate((0, 1, 2, 3)):
                        ax, ay = self._applied_lag(D)
                        wx, wy = dz_x + ax, dz_y + ay
                        self.px[h] += wx; self.py[h] += wy
                        self.vx[h] = 0.45 * self.vx[h] + 0.55 * wx
                        self.vy[h] = 0.45 * self.vy[h] + 0.55 * wy
                self.res_x = self.res_y = 0.0
                self._push(0.0, 0.0)
                return 0, 0

            zx = obs.det_x - obs.screen_cx
            zy = obs.det_y - obs.screen_cy

            if not self.has:
                for h, D in enumerate((0, 1, 2, 3)):
                    ix, iy = self._inflight(D)
                    self.px[h] = zx - ix; self.py[h] = zy - iy
                    self.vx[h] = self.vy[h] = 0.0
                    self.J[h] = 0.0
                self.sel = 1
                self.has = True
            else:
                for h, D in enumerate((0, 1, 2, 3)):
                    ix, iy = self._inflight(D)
                    yx, yy = zx - ix, zy - iy
                    if has_patch:
                        ax, ay = self._applied_lag(D)
                        wx, wy = dz_x + ax, dz_y + ay
                        if class_changed:
                            self.px[h] += wx
                            self.py[h] += wy
                            continue
                        cv_rx = yx - (self.px[h] + self.vx[h])
                        cv_ry = yy - (self.py[h] + self.vy[h])
                        cv_r2 = cv_rx * cv_rx + cv_ry * cv_ry
                        self.J[h] = 0.72 * self.J[h] + 0.28 * min(cv_r2, 400.0)

                        if cv_r2 > 26.0 * 26.0:
                            self.px[h] = yx; self.py[h] = yy
                            self.vx[h] = 0.0; self.vy[h] = 0.0
                        else:
                            # Optimal velocity-only fusion (no random-walk drift in px!):
                            # Position stays anchored to Smith alpha-beta + smoothed v,
                            # while velocity blends clean patch shift wx with YOLO beta.
                            pred_x = self.px[h] + self.vx[h]
                            pred_y = self.py[h] + self.vy[h]
                            rx, ry = yx - pred_x, yy - pred_y
                            rn = math.hypot(rx, ry) / 9.0
                            aa = 0.14 + (0.48 - 0.14) * (rn * rn / (1.0 + rn * rn))
                            self.px[h] = pred_x + aa * rx
                            self.py[h] = pred_y + aa * ry
                            # Optimal Kalman weight for patch velocity given patch_sigma
                            w_v = min(0.55, 0.18 / (self.patch_sigma * self.patch_sigma + 0.25))
                            self.vx[h] = (1.0 - w_v) * (self.vx[h] + 0.015 * rx) + w_v * wx
                            self.vy[h] = (1.0 - w_v) * (self.vy[h] + 0.015 * ry) + w_v * wy
                    else:
                        self.px[h] = yx; self.py[h] = yy

                best = min(range(4), key=lambda i: self.J[i])
                if best != self.sel and self.J[best] < 0.80 * self.J[self.sel]:
                    self.sel = best

            D = (0, 1, 2, 3)[self.sel]
            vx, vy = self.vx[self.sel], self.vy[self.sel]
            # Exact zero-steady-state-lag Smith law:
            # At steady-state tracking on a velocity-v target, error before u[k]
            # is e = p + D*v = +v, so u = kp*e + (1 - kp)*v = v (exact zero lag!).
            ex = self.px[self.sel] + float(D) * vx
            ey = self.py[self.sel] + float(D) * vy

            # 2-DOF PTOS gain: fast acquisition + smooth braking
            r2 = ex * ex + ey * ey
            g_lo = r2 / (r2 + 1.2 * 1.2)
            g_hi = (r2 * r2) / (r2 * r2 + 10.0 ** 4)
            kp_eff = 0.42 * g_lo + (0.90 - 0.42) * g_hi

            # Soft speed gate on (1 - kp_eff)*v feedforward (quiets stationary targets)
            v2 = vx * vx + vy * vy
            v_thr = max(0.35, 0.9 * self.patch_sigma)
            gv = v2 / (v2 + v_thr * v_thr)
            ux = kp_eff * ex + (1.0 - kp_eff) * gv * vx
            uy = kp_eff * ey + (1.0 - kp_eff) * gv * vy

            mag = math.hypot(ux, uy)
            if mag > 32.0:
                s = 32.0 / mag
                ux *= s; uy *= s

            def emit(m, res):
                c = res * 0.95
                if m * c < 0.0: c = 0.0
                v = m + c
                e = max(-127, min(127, int(math.trunc(v))))
                return e, v - float(e)

            dx, self.res_x = emit(ux, self.res_x)
            dy, self.res_y = emit(uy, self.res_y)
            for h in range(4):
                self.px[h] -= dx
                self.py[h] -= dy
            self._push(float(dx), float(dy))
            return dx, dy

    def run_ep(traj_name, seed, plant_delay):
        camera = eh.FPSCamera()
        rng = random.Random(seed)
        noise = eh.NoiseModel(seed=seed)
        pipeline = eh.PipelineModel(rng)
        network = eh.NetworkModel(rng)
        tracker = eh.TargetTrackingModel(rng)
        traj_fn = eh.TRAJECTORIES[traj_name]
        ctrl = PatchFusedController(patch_sigma_px, seed=seed)
        fifo = [(0, 0)] * max(0, int(plant_delay))
        ep = eh.Episode(traj_name, seed, subticks=1)
        cx = cy = eh.MODEL_SIZE / 2.0
        target_class = 0
        for frame in range(eh.N_FRAMES):
            period_ms = pipeline.sample_frame_period_ms()
            world_x, world_y = traj_fn(frame)
            tx, ty = camera.world_to_screen(world_x, world_y)
            true_ex, true_ey = tx - cx, ty - cy
            jx, jy = noise.jitter()
            det_x, det_y = tx + jx, ty + jy
            conf = noise.confidence()
            target_class, flip_offset = noise.class_flip(target_class)
            det_y += flip_offset
            missed = noise.is_missed() or network.is_frame_lost()
            track_break = tracker.update(det_x, det_y, missed)
            if missed:
                ep.misses += 1
            if track_break:
                ep.track_breaks += 1
            obs = eh.Obs(
                valid=not missed,
                det_x=None if missed else det_x, det_y=None if missed else det_y,
                track_break=bool(track_break), target_class=target_class,
                conf=conf, period_ms=period_ms,
                rate_scale=pipeline.compute_rate_scale(period_ms),
                deadtime_frames=pipeline.compute_deadtime_frames(period_ms),
                screen_cx=cx, screen_cy=cy,
            )
            dx, dy = ctrl.step_with_true(obs, true_ex, true_ey)
            fifo.append((dx, dy))
            adx, ady = fifo.pop(0)
            camera.apply_mouse(adx, ady)
            ax, ay = camera.world_to_screen(world_x, world_y)
            ex, ey = ax - cx, ay - cy
            ep.ex.append(ex); ep.ey.append(ey)
            ep.err.append(math.hypot(ex, ey))
            ep.cmd_x.append(dx); ep.cmd_y.append(dy)
        return ep

    evs = {}
    for d in (0, 1, 2):
        per = {}
        for t in eh.TRAJ_LIST:
            acc = {}
            for sd in eh.TEST_SEEDS:
                m = eh.episode_metrics(run_ep(t, sd, d))
                for k, v in m.items():
                    acc[k] = acc.get(k, 0.0) + v
            per[t] = {k: v / len(eh.TEST_SEEDS) for k, v in acc.items()}
        nt = len(eh.TRAJ_LIST)
        evs[d] = {
            "avg_mae": sum(per[t]["mae"] for t in eh.TRAJ_LIST) / nt,
            "avg_rms": sum(per[t]["rms"] for t in eh.TRAJ_LIST) / nt,
            "avg_osc_pct": sum(per[t]["osc_pct"] for t in eh.TRAJ_LIST) / nt,
            "step_overshoot_px": per["step_response"]["overshoot_px"],
            "step_settle_frames": per["step_response"]["step_settle_frames"],
            "step_rise_frames": per["step_response"]["step_rise_frames"],
            "stationary_cmd_activity": per["stationary"]["cmd_activity"],
            "per_traj": per,
        }
    mae = 0.5 * evs[0]["avg_mae"] + 0.3 * evs[1]["avg_mae"] + 0.2 * evs[2]["avg_mae"]
    over = sum(evs[d]["step_overshoot_px"] for d in evs) / 3.0
    chat = sum(evs[d]["stationary_cmd_activity"] for d in evs) / 3.0
    rs = mae + 0.05 * over + 0.3 * chat
    print(f"\n=== Patch-Flow + YOLO Fusion (patch_sigma={patch_sigma_px:.2f} px) | test robust_score={rs:.4f} ===")
    for d in (0, 1, 2):
        e = evs[d]
        pt = e["per_traj"]
        print(f"  delay {d}: avg_MAE={e['avg_mae']:.3f} osc={e['avg_osc_pct']:.1f}% "
              f"over={e['step_overshoot_px']:.2f}px settle={e['step_settle_frames']:.1f}f "
              f"rise={e['step_rise_frames']:.1f}f stat_act={e['stationary_cmd_activity']:.3f} | "
              f"stat={pt['stationary']['mae']:.3f} slow={pt['slow_strafe']['mae']:.3f} "
              f"fast={pt['fast_strafe']['mae']:.3f} sine={pt['sine_wave']['mae']:.3f} "
              f"diag={pt['diagonal']['mae']:.3f} step={pt['step_response']['mae']:.3f}")
    return rs, evs


if __name__ == "__main__":
    stats = measure_real_frames(crop=160, conf=0.25)
    ncc_nx = stats["Sub-pixel NCC (CUDA-ready)"]["nx"]
    lk_nx = stats["NCC + IC-LK (CUDA-ready)"]["nx"]
    best_real = min([x for x in (ncc_nx, lk_nx) if x is not None] or [0.5])
    simulate_patch_fusion(best_real)
    if abs(best_real - 0.35) > 0.15:
        simulate_patch_fusion(0.35)
