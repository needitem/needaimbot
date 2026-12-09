#pragma once

// Hybrid-C aim controller host config: owns the CMA-ES-optimised gains and
// user-facing config knobs, with JSON load/save/print.
// The GPU-side algorithm lives in pd_controller.cuh.
//
// NOTE: the "pd_controller" file and namespace names are historical. They date
// from the old P(D)/OneEuro controller, which was replaced by Hybrid-C (Smith
// predictor + alpha-beta filter + biquad + SMC feedforward) in c450c0c. There is
// no PD control law here any more; the names are kept only to avoid churn.

#include <algorithm>
#include <iostream>

#include "simple_postprocess.h"
#include "json.hpp"

namespace pd_controller {

class Settings {
public:
    // --- Alpha-beta filter ---
    float alpha = 0.110f;
    float beta = 0.003f;
    float v_init = 0.545f;
    float alpha_hi = 0.459f;
    float r0 = 9.216f;
    float reinit_gate = 25.86f;
    float j_lam = 0.706f;
    float hyst = 0.213f;
    int growing_memory = 1;

    // --- Biquad ---
    float biq_b1 = 1.878f;
    float biq_b2 = 0.968f;
    float biq_a1 = 1.300f;
    float biq_a2 = 0.961f;
    float w_biq = 0.067f;

    // --- Control law ---
    float kp = 0.412f;
    float lead = 0.832f;
    float db = 1.228f;
    float geq = 0.453f;
    float max_step = 26.5f;

    // --- Infrastructure ---
    float aim_y_scale = 1.0f;

    static constexpr float kIouStickinessThreshold = 0.3f;

    gpa::AimConfig gpuConfig() const {
        gpa::AimConfig c;
        c.alpha = alpha;
        c.beta = beta;
        c.v_init = v_init;
        c.alpha_hi = alpha_hi;
        c.r0 = r0;
        c.reinit_gate = reinit_gate;
        c.j_lam = j_lam;
        c.hyst = hyst;
        c.growing_memory = growing_memory;
        c.biq_b1 = biq_b1;
        c.biq_b2 = biq_b2;
        c.biq_a1 = biq_a1;
        c.biq_a2 = biq_a2;
        c.w_biq = w_biq;
        c.kp = kp;
        c.lead = lead;
        c.db = db;
        c.geq = geq;
        c.max_step = max_step;
        c.aim_y_scale = aim_y_scale;
        return c;
    }

    // Legacy compatibility: rightGpuConfig/thumbGpuConfig both return the same
    // config since Hybrid-C uses a single gain set (the old controller had
    // separate right-click and thumb-button gain profiles). Migrate callers to
    // gpuConfig() and then delete these.
    [[deprecated("use gpuConfig()")]]
    gpa::AimConfig rightGpuConfig() const { return gpuConfig(); }
    [[deprecated("use gpuConfig()")]]
    gpa::AimConfig thumbGpuConfig() const { return gpuConfig(); }

    void load(const nlohmann::json& j) {
        if (j.contains("aim_alpha")) alpha = j["aim_alpha"];
        if (j.contains("aim_beta")) beta = j["aim_beta"];
        if (j.contains("aim_v_init")) v_init = j["aim_v_init"];
        if (j.contains("aim_alpha_hi")) alpha_hi = j["aim_alpha_hi"];
        if (j.contains("aim_r0")) r0 = j["aim_r0"];
        if (j.contains("aim_reinit_gate")) reinit_gate = j["aim_reinit_gate"];
        if (j.contains("aim_j_lam")) j_lam = j["aim_j_lam"];
        if (j.contains("aim_hyst")) hyst = j["aim_hyst"];
        if (j.contains("aim_growing_memory")) growing_memory = j["aim_growing_memory"].get<int>();

        if (j.contains("aim_biq_b1")) biq_b1 = j["aim_biq_b1"];
        if (j.contains("aim_biq_b2")) biq_b2 = j["aim_biq_b2"];
        if (j.contains("aim_biq_a1")) biq_a1 = j["aim_biq_a1"];
        if (j.contains("aim_biq_a2")) biq_a2 = j["aim_biq_a2"];
        if (j.contains("aim_w_biq")) w_biq = j["aim_w_biq"];

        if (j.contains("aim_kp")) kp = j["aim_kp"];
        if (j.contains("aim_lead")) lead = j["aim_lead"];
        if (j.contains("aim_db")) db = j["aim_db"];
        if (j.contains("aim_geq")) geq = j["aim_geq"];
        if (j.contains("aim_max_step")) max_step = j["aim_max_step"];

        if (j.contains("aim_y_scale")) {
            aim_y_scale = std::clamp(j["aim_y_scale"].get<float>(), 0.0f, 4.0f);
        }
    }

    void save(nlohmann::json& j) const {
        j["aim_alpha"] = alpha;
        j["aim_beta"] = beta;
        j["aim_v_init"] = v_init;
        j["aim_alpha_hi"] = alpha_hi;
        j["aim_r0"] = r0;
        j["aim_reinit_gate"] = reinit_gate;
        j["aim_j_lam"] = j_lam;
        j["aim_hyst"] = hyst;
        j["aim_growing_memory"] = growing_memory;

        j["aim_biq_b1"] = biq_b1;
        j["aim_biq_b2"] = biq_b2;
        j["aim_biq_a1"] = biq_a1;
        j["aim_biq_a2"] = biq_a2;
        j["aim_w_biq"] = w_biq;

        j["aim_kp"] = kp;
        j["aim_lead"] = lead;
        j["aim_db"] = db;
        j["aim_geq"] = geq;
        j["aim_max_step"] = max_step;
        j["aim_y_scale"] = aim_y_scale;
    }

    void print() const {
        std::cout << "[Config] Hybrid-C: alpha=" << alpha
                  << " beta=" << beta << " kp=" << kp
                  << " geq=" << geq << " db=" << db << std::endl;
        std::cout << "[Config] Lead: " << lead
                  << " max_step: " << max_step
                  << " growing_memory: " << growing_memory << std::endl;
        std::cout << "[Config] Biquad: b1=" << biq_b1
                  << " b2=" << biq_b2 << " a1=" << biq_a1
                  << " a2=" << biq_a2 << " w=" << w_biq << std::endl;
        std::cout << "[Config] Vertical assist scale: " << aim_y_scale << std::endl;
    }
};

}  // namespace pd_controller
