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
    // --- 19 tunables (alpha-beta filter, biquad, control law) ---
    // Generated from aim_params.def: the single source of truth for names,
    // types, defaults and JSON keys (shared with gpa::AimConfig).
#define AIM_PARAM(name, type, def, key, desc) type name = def;
#include "aim_params.def"

    // --- Infrastructure ---
    float aim_y_scale = 1.0f;

    static constexpr float kIouStickinessThreshold = 0.3f;

    gpa::AimConfig gpuConfig() const {
        gpa::AimConfig c;
#define AIM_PARAM(name, type, def, key, desc) c.name = name;
#include "aim_params.def"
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
        // get<type>() is what the implicit json -> arithmetic conversion
        // calls, so this matches the former per-field lines exactly.
#define AIM_PARAM(name, type, def, key, desc) \
        if (j.contains(key)) name = j[key].get<type>();
#include "aim_params.def"

        if (j.contains("aim_y_scale")) {
            aim_y_scale = std::clamp(j["aim_y_scale"].get<float>(), 0.0f, 4.0f);
        }
    }

    void save(nlohmann::json& j) const {
#define AIM_PARAM(name, type, def, key, desc) j[key] = name;
#include "aim_params.def"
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
