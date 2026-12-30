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
    // px_per_count (table above) is the aim-down-sights sensitivity; this one is
    // used when aiming without the right button. <= 0 = same as px_per_count.
    float hip_px_per_count = 0.0f;
    // False until a sensitivity is configured. The extra frame of prediction
    // (lead) overshoots when the loop gain is unknown, so it stays off until then.
    bool sens_measured = false;
    // recoil learning: disabled, see simple_main.cpp
    // // Learn each gun's vertical recoil while playing and cancel it in advance
    // // (recoil_learner.hpp). Host side only; needs a measured sensitivity.
    // bool recoil_learn = false;
    // Follow the real sensitivity from the measured one while playing (sens_tracker.hpp).
    bool sens_adapt = false;
    // Use fast_controller.cuh instead of PTOS+IMM. Needs a measured sensitivity.
    bool fast_predict = false;
    // Aim a body at its own head box instead of the fixed body_aim_point. Needs fast_predict.
    bool head_track = false;

    static constexpr float kIouStickinessThreshold = 0.3f;

    gpa::AimConfig gpuConfig() const {
        gpa::AimConfig c;
#define AIM_PARAM(name, type, def, key, desc) c.name = name;
#include "aim_params.def"
        c.aim_y_scale = aim_y_scale;
        c.fast_predict = fastPredictActive() ? 1.0f : 0.0f;
        c.head_track = headTrackActive() ? 1.0f : 0.0f;
        if (!sens_measured) c.lead = 0.0f;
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

    // Screen px per mouse count for the current button state.
    float pxPerCount(bool ads) const {
        return (ads || hip_px_per_count <= 0.0f) ? px_per_count : hip_px_per_count;
    }

    // bool recoilLearnActive() const { return recoil_learn && sens_measured; }
    bool fastPredictActive() const { return fast_predict && sens_measured; }
    bool headTrackActive() const { return head_track && fastPredictActive(); }
    bool sensAdaptActive() const { return sens_adapt && sens_measured; }

    static bool isKey(const std::string& k) {
#define AIM_PARAM(name, type, def, key, desc) if (k == key) return true;
#include "aim_params.def"
        return k == "aim_y_scale" || k == "aim_hip_px_per_count" ||
               /* k == "aim_recoil_learn" || */ k == "aim_sens_adapt" ||
               k == "aim_fast_predict" || k == "aim_head_track";
    }

    void load(const nlohmann::json& j) {
        // get<type>() is what the implicit json -> arithmetic conversion
        // calls, so this matches the former per-field lines exactly.
#define AIM_PARAM(name, type, def, key, desc) \
        if (j.contains(key)) name = j[key].get<type>();
#include "aim_params.def"

        sens_measured = j.contains("aim_px_per_count");

        // Divisor of every emitted move: a bad value would fling the mouse.
        if (!(px_per_count >= 0.05f && px_per_count <= 20.0f)) {
            std::cerr << "[Config] aim_px_per_count=" << px_per_count
                      << " is outside 0.05..20; using 1.0" << std::endl;
            px_per_count = 1.0f;
            sens_measured = false;
        }

        if (j.contains("aim_hip_px_per_count")) {
            hip_px_per_count = j["aim_hip_px_per_count"].get<float>();
            if (hip_px_per_count != 0.0f &&
                !(hip_px_per_count >= 0.05f && hip_px_per_count <= 20.0f)) {
                std::cerr << "[Config] aim_hip_px_per_count=" << hip_px_per_count
                          << " is outside 0.05..20; using aim_px_per_count" << std::endl;
                hip_px_per_count = 0.0f;
            }
        }

        // if (j.contains("aim_recoil_learn")) recoil_learn = j["aim_recoil_learn"].get<bool>();
        if (j.contains("aim_sens_adapt")) sens_adapt = j["aim_sens_adapt"].get<bool>();
        if (j.contains("aim_fast_predict")) fast_predict = j["aim_fast_predict"].get<bool>();
        if (j.contains("aim_head_track")) head_track = j["aim_head_track"].get<bool>();

        if (j.contains("aim_y_scale")) {
            aim_y_scale = std::clamp(j["aim_y_scale"].get<float>(), 0.0f, 4.0f);
        }
    }

    void save(nlohmann::json& j) const {
        // Only what differs from the built-in tuning: writing all of it would
        // pin today's values and hide later changes to aim_params.def.
#define AIM_PARAM(name, type, def, key, desc) if (name != def) j[key] = name;
#include "aim_params.def"
        j["aim_y_scale"] = aim_y_scale;
        // if (recoil_learn) j["aim_recoil_learn"] = true;
        if (sens_adapt) j["aim_sens_adapt"] = true;
        if (fast_predict) j["aim_fast_predict"] = true;
        if (head_track) j["aim_head_track"] = true;
        if (sens_measured) {
            j["aim_px_per_count"] = px_per_count;
            j["aim_hip_px_per_count"] = hip_px_per_count;
        }
    }

    void print() const {
        const float lead = gpuConfig().lead;  // what actually runs
        std::cout << "[Config] PTOS+IMM: kp_lo=" << kp_lo
                  << " kp_hi=" << kp_hi << " r_acq=" << r_acq
                  << " db=" << db << " k_ff=" << k_ff
                  << " w_stat=" << w_stat << std::endl;
        std::cout << "[Config] IMM Q/R: R=" << r_meas
                  << " q_stat=" << q_stat << " q_cv=" << q_cv
                  << " q_man=" << q_man
                  << " p_stay=(" << p_stay0 << "," << p_stay1 << "," << p_stay2 << ")"
                  << std::endl;
        std::cout << "[Config] DelayBank: j_lam=" << j_lam
                  << " hyst=" << hyst << " lead=" << lead
                  << " max_step=" << max_step
                  << " reinit_gate=" << reinit_gate
                  << " vel_damp_r=" << vel_damp_r
                  << " px_per_count(ads/hip)=" << px_per_count << "/"
                  << pxPerCount(false) << std::endl;
        std::cout << "[Config] Aim overrides from config:";
        bool any = false;
#define AIM_PARAM(name, type, def, key, desc)                                  \
        if (std::string(key) != "aim_px_per_count" && this->name != def) {     \
            std::cout << " " << key << "=" << this->name << " (built-in " << def << ")"; \
            any = true;                                                        \
        }
#include "aim_params.def"
        std::cout << (any ? "" : " none") << std::endl;
        std::cout << "[Config] Vertical assist scale: " << aim_y_scale << std::endl;
        std::cout << "[Config] Fast predictor: "
                  << (fastPredictActive() ? "ON (replaces PTOS+IMM)" : fast_predict ? "OFF (measure the sensitivity first)" : "OFF")
                  << std::endl;
        std::cout << "[Config] Aim at the head box: "
                  << (headTrackActive() ? "ON" : head_track ? "OFF (needs aim_fast_predict)" : "OFF")
                  << std::endl;
        // std::cout << "[Config] Recoil learning: "
                  // << (recoilLearnActive() ? "ON" : recoil_learn ? "OFF (measure the sensitivity first)" : "OFF")
                  // << std::endl;
        std::cout << "[Config] Sensitivity tracking: "
                  << (sensAdaptActive() ? "ON" : sens_adapt ? "OFF (measure the sensitivity first)" : "OFF")
                  << std::endl;
    }
};

}  // namespace pd_controller
