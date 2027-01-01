#pragma once

// Optional aim controller (aim_fast_predict). Trusts the box position as it is and
// predicts only over the display delay:
//   1. Take our own moves out of the measured error -> where the target went by itself.
//   2. Velocity over the last kWinS; lead by about half of velocity x delay. Targets and
//      recoil reverse often, so the full lead overshoots.
//   3. On a still target the velocity is only box noise: no lead, averaged position, lower
//      gain. Slides over to the quick response as the target really starts to move.
//   4. A large move may show up a frame early or late. Act only on the part of the error
//      that every such case agrees on, so it is not sent twice.
//   5. The delay (frames) is re-measured online, only from large moves of our own: box
//      noise alone cannot tell one delay from another.
//   6. The measured recoil of the gun (recoil_* in AimConfig) is known in advance. It is taken
//      out of the target's own motion and cancelled on time; steps 1-4 only see what is left.
//      Waiting to see it leaves the aim several px high for the whole spray.
//      In play the view climbs less than in the measurement (the player pulls down too, or
//      crouches: about half on a recorded Beryl), so the part that is real is fitted while firing.
// Everything here is in screen px and seconds, so it does not depend on the frame rate,
// the sensitivity or the game. Included by pd_controller.cuh.

namespace gpa {
namespace fastc {
__device__ constexpr float kWinS     = 0.035f;    // velocity window
__device__ constexpr float kLeadX    = 0.55f;     // part of velocity x delay that is trusted
__device__ constexpr float kLeadY    = 0.50f;
__device__ constexpr float kGainStill = 0.40f;    // near gain on a still / moving target,
__device__ constexpr float kGainMove = 0.65f;     // per frame at kTunedDt
__device__ constexpr float kGainFar  = 0.85f;
__device__ constexpr float kFarR     = 8.0f;      // px where the gain is halfway to kGainFar
__device__ constexpr float kDeadStill = 2.2f;     // soft deadzone, px
__device__ constexpr float kDeadMove = 1.6f;
__device__ constexpr float kMoveV    = 150.0f;    // px/s where the target counts as half moving
__device__ constexpr int   kAvgStill = 5;         // frames averaged on a still target
__device__ constexpr float kLateFree = 2.7f;      // px of doubt about late moves that is ignored
__device__ constexpr float kTunedDt  = 0.0062f;
__device__ constexpr float kDelayS   = 0.0185f;   // starting guess
__device__ constexpr float kMaxVel   = 1500.0f;   // px/s
__device__ constexpr float kJumpR    = 18.0f;     // px in one frame: another spot, not motion
__device__ constexpr float kDelayMinS = 0.010f;   // range the online delay may move in
__device__ constexpr float kDelayMaxS = 0.030f;
__device__ constexpr int   kLegMin   = 1;         // frames per leg of the delay test
__device__ constexpr int   kLegMax   = 3;
__device__ constexpr float kExcitePx = 5.0f;      // the test counts when one frame of delay changes it by this
__device__ constexpr int   kMinTests = 30;
__device__ constexpr float kPartStart = 0.35f;    // part of the measured recoil expected at first
__device__ constexpr float kPartTrust = 3000.0f;  // weight of that, px^2
__device__ constexpr float kPartTau   = 0.7f;     // s of firing that the fit remembers
__device__ constexpr float kPartWinS  = 0.060f;   // the fit compares frames this far apart
__device__ constexpr float kPartClip  = 20.0f;    // px that may differ from it: more is another box
}  // namespace fastc

// k frames ago, 0 = this frame.
__device__ __forceinline__ int fastIdx(const AimState* s, int k) {
    return (s->fp_head - k + 2 * AimState::kFastHist) % AimState::kFastHist;
}

// Open this frame's slot. `seen` is false on a frame without a target.
__device__ __forceinline__ void fastPush(AimState* s, float zx, float zy, bool seen) {
    s->fp_head = (s->fp_head + 1) % AimState::kFastHist;
    const int i = s->fp_head;
    s->fp_zx[i] = zx;
    s->fp_zy[i] = zy;
    s->fp_cx[i] = s->fp_cum_x;
    s->fp_cy[i] = s->fp_cum_y;
    s->fp_rx[i] = s->fp_rec_x;
    s->fp_ry[i] = s->fp_rec_y;
    s->fp_ok[i] = seen ? 1 : 0;
    if (s->fp_len < AimState::kFastHist) ++s->fp_len;
}

// Target position k frames ago with our own moves and the measured recoil removed, for delay d (>= 1 frames).
__device__ __forceinline__ void fastWorld(const AimState* s, int k, int d, float& wx, float& wy) {
    const int i = fastIdx(s, k);
    const int m = fastIdx(s, k + d - 1);
    wx = s->fp_zx[i] + s->fp_cx[m] - s->fp_part * s->fp_rx[i];
    wy = s->fp_zy[i] + s->fp_cy[m] - s->fp_part * s->fp_ry[i];
}

__device__ __forceinline__ bool fastHas(const AimState* s, int k) {
    return k < s->fp_len && s->fp_ok[fastIdx(s, k)] != 0;
}

// How far our own moves and the recoil turned the view between the last frame that saw the target and
// this one, screen px. Call before this frame is pushed; `missed` frames had no target.
__device__ __forceinline__ void fastShown(const AimState* s, int missed, float& sx, float& sy) {
    sx = sy = 0.0f;
    const int d = s->fp_delay;
    if (d < 1 || missed < 0 || d - 1 + missed >= AimState::kFastHist) return;
    const int was = fastIdx(s, d - 1 + missed);
    sx = (d >= 2 ? s->fp_cx[fastIdx(s, d - 2)] : s->fp_cum_x) - s->fp_cx[was];
    sy = (d >= 2 ? s->fp_cy[fastIdx(s, d - 2)] : s->fp_cum_y) - s->fp_cy[was];
    sx -= s->fp_part * (s->fp_rec_x - s->fp_rx[fastIdx(s, missed)]);
    sy -= s->fp_part * (s->fp_rec_y - s->fp_ry[fastIdx(s, missed)]);
}

// A frame on which the host itself cancels the recoil (GunRecoil: no target to follow).
__device__ __forceinline__ void fastHostRecoil(AimState* s, const AimConfig& cfg) {
    s->fp_cum_x += cfg.recoil_step_x;
    s->fp_cum_y += cfg.recoil_step_y;
}

// zx, zy: aim error without the shoot offset. rec_x, rec_y: recoil still to come before this
// move shows. Returns the wanted move in screen px, without the move that cancels the recoil.
__device__ __forceinline__ void fastStep(AimState* s, float zx, float zy, float off_x, float off_y,
                                         float rec_x, float rec_y,
                                         bool fresh, bool class_changed, float dt,
                                         float& ux, float& uy) {
    using namespace fastc;
    constexpr int DM = AimState::kFastDelays;
    dt = fminf(fmaxf(dt, 0.002f), 0.014f);

    // The delay is a time: after a real change of frame rate, start over.
    if (s->fp_delay < 1 || fabsf(dt - s->fp_dt) > 0.15f * s->fp_dt) {
        s->fp_dt = dt;
        s->fp_tests = 0;
        for (int j = 0; j < 3; ++j) s->fp_J[j] = 0.0f;
        s->fp_delay = min(max(__float2int_rz(kDelayS / dt + 0.5f), 1), DM);
    }

    if (fresh) s->fp_len = 0;
    fastPush(s, zx, zy, true);

    // How far the target moved by itself since the last frame that saw it.
    if (fastHas(s, 1)) {
        float wx, wy, px, py;
        fastWorld(s, 0, s->fp_delay, wx, wy);
        fastWorld(s, 1, s->fp_delay, px, py);
        const float jx = wx - px, jy = wy - py;
        if (class_changed) {
            // Head <-> body: the aim point moved, the target did not. Shift the past.
            for (int k = 1; k < s->fp_len; ++k) {
                s->fp_zx[fastIdx(s, k)] += jx;
                s->fp_zy[fastIdx(s, k)] += jy;
            }
        } else {
            // A real jump is one under any delay. Judged with the current delay alone, the
            // swing of a wrong delay looks like jumps and wipes the history needed to fix it.
            float r2 = jx * jx + jy * jy;
            for (int d = max(1, s->fp_delay - 1); d <= min(DM, s->fp_delay + 1); ++d) {
                float ax, ay, bx, by;
                fastWorld(s, 0, d, ax, ay);
                fastWorld(s, 1, d, bx, by);
                r2 = fminf(r2, (ax - bx) * (ax - bx) + (ay - by) * (ay - by));
            }
            if (r2 > kJumpR * kJumpR) s->fp_len = 1;
        }
    } else if (class_changed) {
        s->fp_len = 1;
    }

    // --- Delay ---
    // With the right delay the target's own path is smooth. Compare the current delay with
    // one frame less and more only: with a wide choice, a fast swing also fits delays that
    // are a whole period off. Several leg lengths, because one alone is blind to a swing
    // whose period matches it.
    {
        const int lo = max(1, __float2int_rz(kDelayMinS / dt + 0.5f));
        const int hi = min(DM, __float2int_rz(kDelayMaxS / dt + 0.5f));
        const int c = s->fp_delay;
        float J[3] = {0.0f, 0.0f, 0.0f};
        float excite = 0.0f;   // what one frame of delay changes in the test, px^2
        int legs = 0;
        for (int n = kLegMin; n <= kLegMax; ++n) {
            if (!fastHas(s, n) || !fastHas(s, 2 * n)) continue;
            ++legs;
            float ax[3], ay[3];
            for (int j = 0; j < 3; ++j) {
                const int d = max(1, c - 1 + j);
                float x0, y0, x1, y1, x2, y2;
                fastWorld(s, 0, d, x0, y0);
                fastWorld(s, n, d, x1, y1);
                fastWorld(s, 2 * n, d, x2, y2);
                ax[j] = x0 - 2.0f * x1 + x2;
                ay[j] = y0 - 2.0f * y1 + y2;
                J[j] += fminf(ax[j] * ax[j], 400.0f) + fminf(ay[j] * ay[j], 400.0f);
            }
            for (int j = 0; j < 3; j += 2) {
                const float dx = ax[j] - ax[1], dy = ay[j] - ay[1];
                excite = fmaxf(excite, dx * dx + dy * dy);
            }
        }
        if (legs == kLegMax - kLegMin + 1 && excite >= kExcitePx * kExcitePx) {
            if (s->fp_tests < 250) ++s->fp_tests;
            const float r = 1.0f / static_cast<float>(s->fp_tests);
            for (int j = 0; j < 3; ++j) s->fp_J[j] += r * (J[j] - s->fp_J[j]);
            if (s->fp_tests >= kMinTests) {
                int step = 0;
                if (c > lo && s->fp_J[0] < 0.85f * s->fp_J[1]) step = -1;
                if (c < hi && s->fp_J[2] < 0.85f * s->fp_J[1] && s->fp_J[2] < s->fp_J[0]) step = 1;
                if (step != 0) {
                    s->fp_delay = c + step;
                    s->fp_tests = 0;
                    for (int j = 0; j < 3; ++j) s->fp_J[j] = 0.0f;
                }
            }
        }
    }

    // --- How much of the measured recoil is real ---
    {
        const int n = min(max(__float2int_rz(kPartWinS / dt + 0.5f), 1), AimState::kFastHist - 2 - DM);
        if (fastHas(s, n)) {
            const float u = s->fp_ry[fastIdx(s, 0)] - s->fp_ry[fastIdx(s, n)];
            if (u > 0.0f) {
                float x0, y0, x1, y1;
                fastWorld(s, 0, s->fp_delay, x0, y0);
                fastWorld(s, n, s->fp_delay, x1, y1);
                const float left = fminf(fmaxf(y0 - y1, -kPartClip), kPartClip);
                const float keep = 1.0f - dt / kPartTau;
                s->fp_ruu = keep * s->fp_ruu + u * u;
                s->fp_ruw = keep * s->fp_ruw + u * (left + s->fp_part * u);
            }
        }
        s->fp_part = fminf(fmaxf((kPartStart * kPartTrust + s->fp_ruw) / (kPartTrust + s->fp_ruu), 0.0f), 1.2f);
    }

    // --- Velocity over the window ---
    const int D = s->fp_delay;
    float w0x, w0y, vx = 0.0f, vy = 0.0f;
    fastWorld(s, 0, D, w0x, w0y);
    const float back = fminf(fminf(kWinS / dt, static_cast<float>(AimState::kFastHist - 2 - DM)),
                             static_cast<float>(s->fp_len - 1));
    int k0 = __float2int_rz(back);
    float frac = back - static_cast<float>(k0);
    if (frac > 0.0f && !fastHas(s, k0 + 1)) frac = 0.0f;
    if (!fastHas(s, k0)) {
        frac = 0.0f;
        while (k0 > 0 && !fastHas(s, k0)) --k0;
    }
    if (k0 > 0 || frac > 0.0f) {
        float wx, wy;
        fastWorld(s, k0, D, wx, wy);
        if (frac > 0.0f) {
            float ox, oy;
            fastWorld(s, k0 + 1, D, ox, oy);
            wx += frac * (ox - wx);
            wy += frac * (oy - wy);
        }
        const float span = fmaxf((static_cast<float>(k0) + frac) * dt, 0.6f * kWinS);
        vx = fminf(fmaxf((w0x - wx) / span, -kMaxVel), kMaxVel);
        vy = fminf(fmaxf((w0y - wy) / span, -kMaxVel), kMaxVel);
    }

    // --- Still or moving (0..1) ---
    float m = (vx * vx + vy * vy) / (kMoveV * kMoveV);
    m = m * m / (1.0f + m * m);
    float ax = w0x, ay = w0y;
    int n = 1;
    while (n < kAvgStill && fastHas(s, n)) {
        float x, y;
        fastWorld(s, n, D, x, y);
        ax += x;
        ay += y;
        ++n;
    }
    ax /= static_cast<float>(n);
    ay /= static_cast<float>(n);
    ax += m * (w0x - ax);
    ay += m * (w0y - ay);

    // --- Error once everything already sent has reached the screen ---
    const float T = static_cast<float>(D) * dt;
    float ex = ax - s->fp_cum_x + s->fp_part * (s->fp_rec_x + rec_x) + m * kLeadX * T * vx - off_x;
    float ey = ay - s->fp_cum_y + s->fp_part * (s->fp_rec_y + rec_y) + m * kLeadY * T * vy - off_y;

    // --- Moves that may be a frame early or late ---
    float sx = ex, sy = ey;   // smallest error among the cases, 0 if they disagree on the side
    for (int d = max(1, D - 1); d <= D + 1; ++d) {
        float x, y;
        fastWorld(s, 0, d, x, y);
        x += ex - w0x;
        y += ey - w0y;
        sx = (x * ex <= 0.0f) ? 0.0f : (fabsf(x) < fabsf(sx) ? x : sx);
        sy = (y * ey <= 0.0f) ? 0.0f : (fabsf(y) < fabsf(sy) ? y : sy);
    }
    const float cutx = fmaxf(0.0f, fabsf(ex - sx) - kLateFree);
    const float cuty = fmaxf(0.0f, fabsf(ey - sy) - kLateFree);
    ex = copysignf(fmaxf(0.0f, fabsf(ex) - cutx), ex);
    ey = copysignf(fmaxf(0.0f, fabsf(ey) - cuty), ey);

    // --- Gain ---
    const float r2 = ex * ex + ey * ey;
    const float q = r2 / (kFarR * kFarR), q2 = q * q;
    const float near = kGainStill + m * (kGainMove - kGainStill);
    const float dead = kDeadStill + m * (kDeadMove - kDeadStill);
    const float g = fminf(1.0f, fminf(1.6f, dt / kTunedDt) *
                                    (near + (kGainFar - near) * q2 / (1.0f + q2))) *
                    (r2 / (r2 + dead * dead));
    ux = g * ex;
    uy = g * ey;
}

}  // namespace gpa
