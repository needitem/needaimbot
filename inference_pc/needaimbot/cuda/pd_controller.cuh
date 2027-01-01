#pragma once

// GPU-side PTOS + 3-Model IMM aim controller:
//   - Smith delay bank (D = 0..5 frames, auto delay ID)
//   - 3-Model Interacting Multiple Model (IMM) Kalman filter per hypothesis:
//       Mode 0: Stationary (v = 0, ultra-low Q -> near-zero idle wobble)
//       Mode 1: Constant Velocity (low Q -> clean strafe tracking)
//       Mode 2: Maneuvering / Reversal (high Q -> fast ADAD / step response)
//   - 2-DOF PTOS nonlinear gain curve (fast deadbeat acquisition + smooth braking)
//   - Mode-gated zero-lag velocity feedforward: (1 - kp_eff) * k_ff * (1 - w_stat * mu0) * v
// CMA-ES optimised: test robust_score 0.9765 (-16.5% vs Hybrid-C 1.1701).

#include "simple_postprocess.h"
#include <cmath>

namespace gpa {

// Delay-bank candidate dead-times (frames).
__device__ constexpr int kBankD[] = {0, 1, 2, 3, 4, 5};
static_assert(sizeof(kBankD) / sizeof(kBankD[0]) == AimState::kBankSize);
static_assert(AimState::kBankSize - 1 <= AimState::kInflightMax);

__device__ __forceinline__ void clampMaxStep(float& mx, float& my, float maxStep) {
    if (maxStep > 0.0f) {
        const float step = sqrtf(mx * mx + my * my);
        if (step > maxStep) {
            const float s = maxStep / step;
            mx *= s;
            my *= s;
        }
    }
}

__device__ __forceinline__ void pushInflight(AimState* s, float dx, float dy) {
    const int i = s->inflight_head;
    s->inflight_x[i] = dx;
    s->inflight_y[i] = dy;
    s->inflight_head = (i + 1) % AimState::kInflightMax;
}

// Sum of emitted moves in the last D frames (integer D, OUTPUT px).
__device__ __forceinline__ void inflightSumI(const AimState* s, int D,
                                             float& sx, float& sy) {
    sx = 0.0f;
    sy = 0.0f;
    const int n = min(max(D, 0), AimState::kInflightMax);
    for (int k = 1; k <= n; ++k) {
        const int i = (s->inflight_head - k + AimState::kInflightMax) % AimState::kInflightMax;
        sx += s->inflight_x[i];
        sy += s->inflight_y[i];
    }
}

// Leaky sub-pixel residual decay (0.95 keeps sub-pixel floor at 0.05 px/frame,
// safe for 240fps / 160-crop / aim_y_scale=0.1 while suppressing idle ticks).
__device__ constexpr float kResidualDecay = 0.95f;

__device__ __forceinline__ int emitMouseDelta(float movement, float* residual) {
    float carried = (*residual) * kResidualDecay;
    if (movement * carried < 0.0f) carried = 0.0f;
    const float value = movement + carried;
    int emit = __float2int_rz(value);
    if (emit > 127) {
        *residual = fminf(256.0f, value - 127.0f);
        return 127;
    }
    if (emit < -127) {
        *residual = fmaxf(-256.0f, value + 127.0f);
        return -127;
    }
    *residual = value - static_cast<float>(emit);
    return emit;
}

// Seed all 3 IMM modes of delay hypothesis h on a fresh track.
__device__ __forceinline__ void immSeedHyp(AimState* s, int h, float x0, float y0,
                                           const AimConfig& cfg) {
    const float R = cfg.r_meas;
    for (int m = 0; m < AimState::kImmModes; ++m) {
        s->bank_px[h][m] = x0;
        s->bank_py[h][m] = y0;
        s->bank_vx[h][m] = 0.0f;
        s->bank_vy[h][m] = 0.0f;
        s->bank_p00[h][m] = R;
        s->bank_p01[h][m] = 0.0f;
        s->bank_p11[h][m] = (m == 0) ? 0.0f : ((m == 1) ? 4.0f : 25.0f);
    }
    s->bank_mu[h][0] = 0.20f;
    s->bank_mu[h][1] = 0.40f;
    s->bank_mu[h][2] = 0.40f;
    s->bank_J[h] = 0.0f;
    s->bank_fresh[h] = 1;
}

// Coast-predict all 3 IMM modes of delay hypothesis h across a missed frame or
// head<->body class flip (no measurement update).
__device__ __forceinline__ void immCoastPredict(AimState* s, int h, const AimConfig& cfg) {
    const float qs[3] = {cfg.q_stat, cfg.q_cv, cfg.q_man};
    // Mode 0: Stationary
    s->bank_vx[h][0] = 0.0f;
    s->bank_vy[h][0] = 0.0f;
    s->bank_p00[h][0] += qs[0];
    s->bank_p01[h][0] = 0.0f;
    s->bank_p11[h][0] = 0.0f;
    // Modes 1 & 2: Constant-velocity / Maneuvering
    for (int m = 1; m < AimState::kImmModes; ++m) {
        s->bank_px[h][m] += s->bank_vx[h][m];
        s->bank_py[h][m] += s->bank_vy[h][m];
        const float p00 = s->bank_p00[h][m];
        const float p01 = s->bank_p01[h][m];
        const float p11 = s->bank_p11[h][m];
        const float q = qs[m];
        s->bank_p00[h][m] = p00 + 2.0f * p01 + p11 + 0.25f * q;
        s->bank_p01[h][m] = p01 + p11 + 0.5f * q;
        s->bank_p11[h][m] = p11 + q;
    }
}

// Register copy of one hypothesis. The step reads and writes every field many
// times; going through AimState* each time costs a global access per use.
struct ImmHyp {
    float px[AimState::kImmModes], py[AimState::kImmModes];
    float vx[AimState::kImmModes], vy[AimState::kImmModes];
    float p00[AimState::kImmModes], p01[AimState::kImmModes], p11[AimState::kImmModes];
    float mu[AimState::kImmModes];
};

__device__ __forceinline__ ImmHyp loadImmHyp(const AimState* s, int h) {
    ImmHyp b;
    for (int m = 0; m < AimState::kImmModes; ++m) {
        b.px[m] = s->bank_px[h][m];
        b.py[m] = s->bank_py[h][m];
        b.vx[m] = s->bank_vx[h][m];
        b.vy[m] = s->bank_vy[h][m];
        b.p00[m] = s->bank_p00[h][m];
        b.p01[m] = s->bank_p01[h][m];
        b.p11[m] = s->bank_p11[h][m];
        b.mu[m] = s->bank_mu[h][m];
    }
    return b;
}

__device__ __forceinline__ void storeImmHyp(AimState* s, int h, const ImmHyp& b) {
    for (int m = 0; m < AimState::kImmModes; ++m) {
        s->bank_px[h][m] = b.px[m];
        s->bank_py[h][m] = b.py[m];
        s->bank_vx[h][m] = b.vx[m];
        s->bank_vy[h][m] = b.vy[m];
        s->bank_p00[h][m] = b.p00[m];
        s->bank_p01[h][m] = b.p01[m];
        s->bank_p11[h][m] = b.p11[m];
        s->bank_mu[h][m] = b.mu[m];
    }
}

// Full Bar-Shalom 3-Model IMM interaction + predict + Kalman update for
// hypothesis h given ego-compensated measurement (yx, yy) in model px.
__device__ __forceinline__ void immStepHyp(AimState* s, int h, float yx, float yy,
                                           const AimConfig& cfg) {
    ImmHyp b = loadImmHyp(s, h);

    const float s0 = cfg.p_stay0;
    const float s1 = cfg.p_stay1;
    const float s2 = cfg.p_stay2;
    const float pi[3][3] = {
        {s0,                   (1.0f - s0) * 0.65f, (1.0f - s0) * 0.35f},
        {(1.0f - s1) * 0.45f,  s1,                  (1.0f - s1) * 0.55f},
        {(1.0f - s2) * 0.25f,  (1.0f - s2) * 0.75f, s2}
    };
    const float R = cfg.r_meas;
    const float qs[3] = {cfg.q_stat, cfg.q_cv, cfg.q_man};

    const float mu0 = b.mu[0];
    const float mu1 = b.mu[1];
    const float mu2 = b.mu[2];

    float c_bar[3];
    for (int j = 0; j < 3; ++j) {
        c_bar[j] = mu0 * pi[0][j] + mu1 * pi[1][j] + mu2 * pi[2][j];
    }

    // 1. Interaction / mixing
    float mpx[3], mpy[3], mvx[3], mvy[3];
    float mp00[3], mp01[3], mp11[3];

    for (int j = 0; j < 3; ++j) {
        const float cb = c_bar[j];
        if (cb < 1e-12f) {
            mpx[j] = b.px[j];
            mpy[j] = b.py[j];
            mvx[j] = b.vx[j];
            mvy[j] = b.vy[j];
            mp00[j] = b.p00[j];
            mp01[j] = b.p01[j];
            mp11[j] = b.p11[j];
            continue;
        }
        const float inv_cb = 1.0f / cb;
        const float ws[3] = {
            mu0 * pi[0][j] * inv_cb,
            mu1 * pi[1][j] * inv_cb,
            mu2 * pi[2][j] * inv_cb
        };
        const float pxj = ws[0] * b.px[0] + ws[1] * b.px[1] + ws[2] * b.px[2];
        const float pyj = ws[0] * b.py[0] + ws[1] * b.py[1] + ws[2] * b.py[2];
        const float vxj = (j > 0) ? (ws[1] * b.vx[1] + ws[2] * b.vx[2]) : 0.0f;
        const float vyj = (j > 0) ? (ws[1] * b.vy[1] + ws[2] * b.vy[2]) : 0.0f;
        mpx[j] = pxj;
        mpy[j] = pyj;
        mvx[j] = vxj;
        mvy[j] = vyj;

        float p00 = 0.0f, p01 = 0.0f, p11 = 0.0f;
        for (int i = 0; i < 3; ++i) {
            const float wi = ws[i];
            const float dpx = b.px[i] - pxj;
            const float dpy = b.py[i] - pyj;
            const float dp2 = 0.5f * (dpx * dpx + dpy * dpy);
            p00 += wi * (b.p00[i] + dp2);
            if (j > 0) {
                const float dvx = b.vx[i] - vxj;
                const float dvy = b.vy[i] - vyj;
                const float dv2 = 0.5f * (dvx * dvx + dvy * dvy);
                const float dpv = 0.5f * (dpx * dvx + dpy * dvy);
                p01 += wi * (b.p01[i] + dpv);
                p11 += wi * (b.p11[i] + dv2);
            }
        }
        mp00[j] = p00;
        mp01[j] = p01;
        mp11[j] = p11;
    }

    // 2. Per-mode predict + scalar Kalman update + 2D Gaussian log-likelihood
    float log_lik[3];
    float r2_blend = 0.0f;

    for (int j = 0; j < 3; ++j) {
        float px_p, py_p, vx_p, vy_p, p00, p01, p11;
        if (j == 0) {
            px_p = mpx[0];
            py_p = mpy[0];
            vx_p = 0.0f;
            vy_p = 0.0f;
            p00 = mp00[0] + qs[0];
            p01 = 0.0f;
            p11 = 0.0f;
        } else {
            px_p = mpx[j] + mvx[j];
            py_p = mpy[j] + mvy[j];
            vx_p = mvx[j];
            vy_p = mvy[j];
            const float q = qs[j];
            p00 = mp00[j] + 2.0f * mp01[j] + mp11[j] + 0.25f * q;
            p01 = mp01[j] + mp11[j] + 0.5f * q;
            p11 = mp11[j] + q;
        }

        const float rx = yx - px_p;
        const float ry = yy - py_p;
        const float r2 = rx * rx + ry * ry;
        r2_blend += c_bar[j] * r2;

        const float S = fmaxf(p00 + R, 1e-6f);
        const float inv_S = 1.0f / S;
        log_lik[j] = -logf(S) - 0.5f * r2 * inv_S;

        const float k0 = p00 * inv_S;
        // One jumped box is not motion. Fade the velocity gain as the innovation
        // grows so an anchor jump or a target step moves the position estimate
        // without injecting a velocity that (D + ff) then multiplies. A reduced
        // k1 leaves p11 larger than optimal, never negative.
        float k1 = p01 * inv_S;
        if (cfg.vel_damp_r > 0.0f) {
            const float q = r2 / (cfg.vel_damp_r * cfg.vel_damp_r);
            k1 /= 1.0f + q * q;
        }

        b.px[j] = px_p + k0 * rx;
        b.py[j] = py_p + k0 * ry;
        if (j > 0) {
            b.vx[j] = vx_p + k1 * rx;
            b.vy[j] = vy_p + k1 * ry;
            b.p00[j] = fmaxf(1e-4f, (1.0f - k0) * p00);
            b.p01[j] = (1.0f - k0) * p01;
            b.p11[j] = fmaxf(1e-4f, p11 - k1 * p01);
        } else {
            b.vx[0] = 0.0f;
            b.vy[0] = 0.0f;
            b.p00[0] = fmaxf(1e-4f, (1.0f - k0) * p00);
            b.p01[0] = 0.0f;
            b.p11[0] = 0.0f;
        }
    }

    // 3. Numerically stable posterior mode probability update
    const float m_max = fmaxf(log_lik[0], fmaxf(log_lik[1], log_lik[2]));
    const float w0 = c_bar[0] * expf(fmaxf(-50.0f, log_lik[0] - m_max));
    const float w1 = c_bar[1] * expf(fmaxf(-50.0f, log_lik[1] - m_max));
    const float w2 = c_bar[2] * expf(fmaxf(-50.0f, log_lik[2] - m_max));
    const float w_sum = w0 + w1 + w2;
    if (w_sum > 1e-18f) {
        const float inv_w = 1.0f / w_sum;
        b.mu[0] = w0 * inv_w;
        b.mu[1] = w1 * inv_w;
        b.mu[2] = w2 * inv_w;
    } else {
        b.mu[0] = 0.34f;
        b.mu[1] = 0.33f;
        b.mu[2] = 0.33f;
    }

    // Delay-bank innovation cost EMA
    s->bank_J[h] = cfg.j_lam * s->bank_J[h] + (1.0f - cfg.j_lam) * fminf(r2_blend, 400.0f);

    // Jump re-init guard (keeps bank_J and sel intact)
    if (r2_blend > cfg.reinit_gate * cfg.reinit_gate) {
        for (int j = 0; j < 3; ++j) {
            b.px[j] = yx;
            b.py[j] = yy;
            b.vx[j] = 0.0f;
            b.vy[j] = 0.0f;
            b.p00[j] = R;
            b.p01[j] = 0.0f;
            b.p11[j] = (j == 0) ? 0.0f : ((j == 1) ? 4.0f : 25.0f);
        }
        b.mu[0] = 0.15f;
        b.mu[1] = 0.35f;
        b.mu[2] = 0.50f;
    }

    storeImmHyp(s, h, b);
}

}  // namespace gpa

#include "fast_controller.cuh"

namespace gpa {

__device__ __forceinline__ void computeAimMovement(
    float raw_center_x, float raw_center_y,
    float screen_center_x, float screen_center_y,
    float movement_scale_x, float movement_scale_y,
    const AimConfig& cfg,
    AimState* s,
    int target_class,
    int& out_dx, int& out_dy)
{
    const bool fresh_track = (s->has_track == 0);
    const bool class_changed =
        (!fresh_track && s->prev_class >= 0 && target_class != s->prev_class);
    if (target_class >= 0) s->prev_class = target_class;

    // Measurement in model px (error from crosshair + shoot offset)
    const float off_x = (movement_scale_x != 0.0f)
        ? cfg.shoot_offset_x / movement_scale_x : 0.0f;
    const float off_y = (movement_scale_y != 0.0f)
        ? cfg.shoot_offset_y / movement_scale_y : 0.0f;

    // Model px -> mouse counts. movement_scale only reaches screen px (the shoot
    // offsets above are screen px); how far one count turns the view depends on the
    // in-game sensitivity. Used both to emit moves and to remove our own moves from
    // the measurement, so a wrong value also corrupts the target velocity.
    const float px_per_count = (cfg.px_per_count > 0.0f) ? cfg.px_per_count : 1.0f;
    const float count_scale_x = movement_scale_x / px_per_count;
    const float count_scale_y = movement_scale_y / px_per_count;
    const float zx = raw_center_x - screen_center_x - off_x;
    const float zy = raw_center_y - screen_center_y - off_y;

    if (cfg.fast_predict != 0.0f) {
        float fx = 0.0f, fy = 0.0f;
        fastStep(s, (raw_center_x - screen_center_x) * movement_scale_x,
                 (raw_center_y - screen_center_y) * movement_scale_y,
                 cfg.shoot_offset_x, cfg.shoot_offset_y,
                 cfg.recoil_ahead_x, cfg.recoil_ahead_y, fresh_track, class_changed,
                 cfg.frame_dt, fx, fy);
        s->has_track = 1;
        out_dx = 0;
        out_dy = 0;
        if (cfg.aim_output_enabled == 0.0f) {
            s->residual_x = 0.0f;
            s->residual_y = 0.0f;
            fastHostRecoil(s, cfg);
        } else {
            fx /= px_per_count;
            fy *= cfg.aim_y_scale / px_per_count;
            clampMaxStep(fx, fy, cfg.max_step / px_per_count);
            // On top of the slew limit, which is there for wrong boxes.
            fx += s->fp_part * cfg.recoil_step_x / px_per_count;
            fy += s->fp_part * cfg.recoil_step_y * cfg.aim_y_scale / px_per_count;
            out_dx = emitMouseDelta(fx, &s->residual_x);
            out_dy = emitMouseDelta(fy, &s->residual_y);
        }
        s->fp_cum_x += static_cast<float>(out_dx) * px_per_count;
        s->fp_cum_y += static_cast<float>(out_dy) * px_per_count;
        pushInflight(s, static_cast<float>(out_dx), static_cast<float>(out_dy));
        return;
    }

    // --- Smith delay bank + 3-Model IMM update ---
    if (fresh_track) {
        for (int h = 0; h < AimState::kBankSize; ++h) {
            float ix = 0.0f, iy = 0.0f;
            inflightSumI(s, kBankD[h], ix, iy);
            const float ix_m = (count_scale_x != 0.0f) ? ix / count_scale_x : 0.0f;
            const float iy_m = (count_scale_y != 0.0f) ? iy / count_scale_y : 0.0f;
            immSeedHyp(s, h, zx - ix_m, zy - iy_m, cfg);
        }
        s->sel = 1;
    } else if (class_changed) {
        for (int h = 0; h < AimState::kBankSize; ++h) {
            immCoastPredict(s, h, cfg);
        }
    } else {
        for (int h = 0; h < AimState::kBankSize; ++h) {
            float ix = 0.0f, iy = 0.0f;
            inflightSumI(s, kBankD[h], ix, iy);
            const float ix_m = (count_scale_x != 0.0f) ? ix / count_scale_x : 0.0f;
            const float iy_m = (count_scale_y != 0.0f) ? iy / count_scale_y : 0.0f;
            const float yx = zx - ix_m;
            const float yy = zy - iy_m;

            if (s->bank_fresh[h]) {
                // Two-point velocity init on second frame
                const float dx0 = yx - s->bank_px[h][1];
                const float dy0 = yy - s->bank_py[h][1];
                for (int m = 0; m < AimState::kImmModes; ++m) {
                    s->bank_px[h][m] = yx;
                    s->bank_py[h][m] = yy;
                    if (m > 0) {
                        s->bank_vx[h][m] = 0.5f * dx0;
                        s->bank_vy[h][m] = 0.5f * dy0;
                    }
                }
                s->bank_fresh[h] = 0;
            } else {
                immStepHyp(s, h, yx, yy, cfg);
            }
        }

        // Select best delay hypothesis (with hysteresis)
        int best = 0;
        float bestJ = s->bank_J[0];
        for (int h = 1; h < AimState::kBankSize; ++h) {
            if (s->bank_J[h] < bestJ) {
                bestJ = s->bank_J[h];
                best = h;
            }
        }
        if (best != s->sel &&
            s->bank_J[best] < (1.0f - cfg.hyst) * s->bank_J[s->sel]) {
            s->sel = best;
        }
    }

    s->has_track = 1;

    // --- Combined IMM state from selected delay hypothesis ---
    const int hi = s->sel;
    const float mu0 = s->bank_mu[hi][0];
    const float mu1 = s->bank_mu[hi][1];
    const float mu2 = s->bank_mu[hi][2];

    const float px = mu0 * s->bank_px[hi][0] + mu1 * s->bank_px[hi][1] + mu2 * s->bank_px[hi][2];
    const float py = mu0 * s->bank_py[hi][0] + mu1 * s->bank_py[hi][1] + mu2 * s->bank_py[hi][2];
    const float vx = mu1 * s->bank_vx[hi][1] + mu2 * s->bank_vx[hi][2];
    const float vy = mu1 * s->bank_vy[hi][1] + mu2 * s->bank_vy[hi][2];

    const float H = static_cast<float>(kBankD[hi]) + cfg.lead;
    const float ex = px + H * vx;
    const float ey = py + H * vy;

    // --- 2-DOF PTOS nonlinear gain curve ---
    // Small errors stay on quiet tracking gain kp_lo with soft deadzone db;
    // large errors ramp smoothly (r^4 / (r^4 + r_acq^4)) to deadbeat kp_hi.
    const float r2 = ex * ex + ey * ey;
    const float g_lo = (cfg.db > 0.0f) ? (r2 / (r2 + cfg.db * cfg.db)) : 1.0f;
    const float r4 = r2 * r2;
    const float ra2 = cfg.r_acq * cfg.r_acq;
    const float g_hi = (ra2 > 0.0f) ? (r4 / (r4 + ra2 * ra2)) : 0.0f;
    const float kp_lo = cfg.kp_lo;
    const float kp_hi = fmaxf(kp_lo, cfg.kp_hi);
    const float kp_eff = kp_lo * g_lo + (kp_hi - kp_lo) * g_hi;

    // --- Mode-gated zero-lag velocity feedforward ---
    // (1 - kp_eff) avoids double-counting v during PTOS acquisition;
    // (1 - w_stat * mu0) suppresses velocity noise on stationary targets.
    const float one_minus_kp = fmaxf(0.0f, 1.0f - kp_eff);
    const float ff_gain = one_minus_kp * cfg.k_ff * (1.0f - cfg.w_stat * mu0);

    float ux = kp_eff * ex + ff_gain * vx;
    float uy = kp_eff * ey + ff_gain * vy;

    // Convert to mouse counts
    ux *= count_scale_x;
    uy *= count_scale_y;

    // Vertical strength trim (before clamp, like the previous controller)
    uy *= cfg.aim_y_scale;

    // Slew limit. max_step is screen px and ux/uy are counts here: a limit fixed
    // in counts would make the top tracking speed depend on the in-game sensitivity.
    clampMaxStep(ux, uy, cfg.max_step / px_per_count);

    // Output gate
    if (cfg.aim_output_enabled == 0.0f) {
        s->residual_x = 0.0f;
        s->residual_y = 0.0f;
        out_dx = 0;
        out_dy = 0;
        pushInflight(s, 0.0f, 0.0f);
        return;
    }

    out_dx = emitMouseDelta(ux, &s->residual_x);
    out_dy = emitMouseDelta(uy, &s->residual_y);
    pushInflight(s, static_cast<float>(out_dx), static_cast<float>(out_dy));

    // Subtract our move from all IMM modes across all delay hypotheses (counts->model px)
    const float dx_m = (count_scale_x != 0.0f)
        ? static_cast<float>(out_dx) / count_scale_x : 0.0f;
    const float dy_m = (count_scale_y != 0.0f)
        ? static_cast<float>(out_dy) / count_scale_y : 0.0f;
    for (int h = 0; h < AimState::kBankSize; ++h) {
        for (int m = 0; m < AimState::kImmModes; ++m) {
            s->bank_px[h][m] -= dx_m;
            s->bank_py[h][m] -= dy_m;
        }
    }
}

}  // namespace gpa
