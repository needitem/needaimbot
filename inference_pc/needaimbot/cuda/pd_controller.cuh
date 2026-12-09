#pragma once

// GPU-side Hybrid-C aim controller: Smith predictor with 4-hypothesis delay
// bank, alpha-beta filter with growing-memory startup, biquad harmonic
// rejection (TDF-II, F(1)=1), soft deadzone, and SMC velocity feedforward.
// CMA-ES optimised; test robust_score 1.170 (-52.4% vs reference).

#include "simple_postprocess.h"
#include <cmath>

namespace gpa {

// Delay-bank candidate dead-times (frames).
__device__ constexpr int kBankD[] = {0, 1, 2, 3};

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
    sx = 0.0f; sy = 0.0f;
    const int n = min(max(D, 0), AimState::kInflightMax);
    for (int k = 1; k <= n; ++k) {
        const int i = (s->inflight_head - k + AimState::kInflightMax) % AimState::kInflightMax;
        sx += s->inflight_x[i];
        sy += s->inflight_y[i];
    }
}

__device__ __forceinline__ int emitMouseDelta(float movement, float* residual) {
    float carried = *residual;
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

__device__ __forceinline__ void computeAimMovement(
    float raw_center_x, float raw_center_y,
    float screen_center_x, float screen_center_y,
    float movement_scale_x, float movement_scale_y,
    const AimConfig& cfg,
    AimState* s,
    int target_class,
    float detection_confidence,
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
    const float zx = raw_center_x - screen_center_x - off_x;
    const float zy = raw_center_y - screen_center_y - off_y;

    const bool valid = true;
    const bool use_meas = valid && !class_changed;

    // --- Delay bank update ---
    if (fresh_track) {
        // First frame: seed all hypotheses
        for (int h = 0; h < AimState::kBankSize; ++h) {
            float ix = 0.0f, iy = 0.0f;
            inflightSumI(s, kBankD[h], ix, iy);
            const float ix_m = (movement_scale_x != 0.0f) ? ix / movement_scale_x : 0.0f;
            const float iy_m = (movement_scale_y != 0.0f) ? iy / movement_scale_y : 0.0f;
            s->bank_px[h] = zx - ix_m;
            s->bank_py[h] = zy - iy_m;
            s->bank_vx[h] = 0.0f;
            s->bank_vy[h] = 0.0f;
            s->bank_J[h] = 0.0f;
            s->bank_fresh[h] = 1;
            s->bank_n[h] = 1;
        }
        s->sel = 1;
        s->biq_init = 0;
    } else {
        // Predict step: p += v for all hypotheses
        for (int h = 0; h < AimState::kBankSize; ++h) {
            s->bank_px[h] += s->bank_vx[h];
            s->bank_py[h] += s->bank_vy[h];
        }

        if (use_meas) {
            for (int h = 0; h < AimState::kBankSize; ++h) {
                float ix = 0.0f, iy = 0.0f;
                inflightSumI(s, kBankD[h], ix, iy);
                const float ix_m = (movement_scale_x != 0.0f) ? ix / movement_scale_x : 0.0f;
                const float iy_m = (movement_scale_y != 0.0f) ? iy / movement_scale_y : 0.0f;

                const float rx = zx - ix_m - s->bank_px[h];
                const float ry = zy - iy_m - s->bank_py[h];
                const float r2 = rx * rx + ry * ry;

                // Innovation cost (EMA)
                s->bank_J[h] = cfg.j_lam * s->bank_J[h]
                             + (1.0f - cfg.j_lam) * fminf(r2, 400.0f);
                s->bank_n[h] += 1;

                // Two-point velocity init on fresh hypothesis
                if (s->bank_fresh[h]) {
                    s->bank_vx[h] += cfg.v_init * rx;
                    s->bank_vy[h] += cfg.v_init * ry;
                    s->bank_px[h] += rx;
                    s->bank_py[h] += ry;
                    s->bank_fresh[h] = 0;
                    continue;
                }

                // Re-init on huge jump
                if (r2 > cfg.reinit_gate * cfg.reinit_gate) {
                    s->bank_px[h] += rx;
                    s->bank_py[h] += ry;
                    s->bank_vx[h] = 0.0f;
                    s->bank_vy[h] = 0.0f;
                    s->bank_fresh[h] = 1;
                    s->bank_n[h] = 1;
                    continue;
                }

                // Alpha-beta update with growing-memory startup and
                // innovation-adaptive alpha
                const int n = s->bank_n[h];
                float aa = cfg.alpha;
                float bb = cfg.beta;
                if (cfg.growing_memory && n > 0) {
                    const float fn = static_cast<float>(n);
                    const float a_n = 2.0f * (2.0f * fn - 1.0f) / (fn * (fn + 1.0f));
                    const float b_n = 6.0f / (fn * (fn + 1.0f));
                    aa = fmaxf(aa, a_n);
                    bb = fmaxf(bb, b_n);
                }
                if (cfg.alpha_hi > 0.0f) {
                    const float rn = sqrtf(r2) / cfg.r0;
                    const float t = rn * rn / (1.0f + rn * rn);
                    aa = aa + (cfg.alpha_hi - aa) * t;
                }

                s->bank_px[h] += aa * rx;
                s->bank_py[h] += aa * ry;
                s->bank_vx[h] += bb * rx;
                s->bank_vy[h] += bb * ry;
            }

            // Select best hypothesis (with hysteresis)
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
    }

    s->has_track = 1;

    // --- Predicted error from selected hypothesis ---
    const int hi = s->sel;
    const float H = static_cast<float>(kBankD[hi]) + cfg.lead;
    const float vx = s->bank_vx[hi];
    const float vy = s->bank_vy[hi];
    float ex = s->bank_px[hi] + H * vx;
    float ey = s->bank_py[hi] + H * vy;

    // --- Biquad phase correction (TDF-II, F(1)=1 constraint) ---
    // Stability check: denominator roots inside unit circle
    const float ba2 = cfg.biq_a2;
    const float ba1 = cfg.biq_a1;
    const bool biq_stable = (fabsf(ba2) < 1.0f && ba1 + ba2 > -1.0f && ba1 - ba2 < 1.0f);
    if (biq_stable && cfg.w_biq > 0.0f) {
        const float denom = 1.0f + cfg.biq_b1 + cfg.biq_b2;
        const float g = (fabsf(denom) > 1e-12f)
            ? (1.0f + ba1 + ba2) / denom : 1.0f;
        const float bb0 = g;
        const float bb1 = g * cfg.biq_b1;
        const float bb2 = g * cfg.biq_b2;

        if (!s->biq_init) {
            // Seed biquad to steady state for constant input
            s->biq_s2_x = (bb2 - ba2) * ex;
            s->biq_s1_x = (bb1 - ba1) * ex + s->biq_s2_x;
            s->biq_s2_y = (bb2 - ba2) * ey;
            s->biq_s1_y = (bb1 - ba1) * ey + s->biq_s2_y;
            s->biq_init = 1;
            // First frame: pass through (biquad output == input)
        } else {
            // X-axis biquad
            const float efx = bb0 * ex + s->biq_s1_x;
            s->biq_s1_x = bb1 * ex - ba1 * efx + s->biq_s2_x;
            s->biq_s2_x = bb2 * ex - ba2 * efx;
            // Y-axis biquad
            const float efy = bb0 * ey + s->biq_s1_y;
            s->biq_s1_y = bb1 * ey - ba1 * efy + s->biq_s2_y;
            s->biq_s2_y = bb2 * ey - ba2 * efy;
            // Blend: w * biquad + (1-w) * smith
            const float w = cfg.w_biq;
            ex = w * efx + (1.0f - w) * ex;
            ey = w * efy + (1.0f - w) * ey;
        }
    }

    // --- Soft deadzone: g = e^2 / (e^2 + db^2) ---
    float g = 1.0f;
    if (cfg.db > 0.0f) {
        const float e2 = ex * ex + ey * ey;
        g = e2 / (e2 + cfg.db * cfg.db);
    }

    // --- Control: u = kp * g * e + (1-kp) * geq * v ---
    float ux = cfg.kp * g * ex + (1.0f - cfg.kp) * cfg.geq * vx;
    float uy = cfg.kp * g * ey + (1.0f - cfg.kp) * cfg.geq * vy;

    // Convert to output px
    ux *= movement_scale_x;
    uy *= movement_scale_y;

    // Vertical strength trim (before clamp, like the previous controller)
    uy *= cfg.aim_y_scale;

    // Slew limit
    clampMaxStep(ux, uy, cfg.max_step);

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

    // Subtract our move from all bank estimates (convert output->model px)
    const float dx_m = (movement_scale_x != 0.0f)
        ? static_cast<float>(out_dx) / movement_scale_x : 0.0f;
    const float dy_m = (movement_scale_y != 0.0f)
        ? static_cast<float>(out_dy) / movement_scale_y : 0.0f;
    for (int h = 0; h < AimState::kBankSize; ++h) {
        s->bank_px[h] -= dx_m;
        s->bank_py[h] -= dy_m;
    }
}

}  // namespace gpa
