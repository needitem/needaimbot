#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace gpa {

constexpr float kHeadDeprioritized  = 1.0f;
constexpr float kAimHEma            = 0.2f;

struct Detection;  // Forward declaration

// GPU State Structures

// PTOS + 3-Model IMM controller state (GPU persistent):
// Smith delay bank (D=0..5), each running a 3-mode
// Interacting Multiple Model Kalman filter (Stationary / CV / Maneuver),
// paired with a 2-DOF PTOS nonlinear gain curve and mode-gated zero-lag
// velocity feedforward. CMA-ES optimised: test robust_score 0.9765
// (-16.5% vs Hybrid-C 1.1701, -60.2% vs reference 2.456).
struct AimState {
    float residual_x = 0.0f;
    float residual_y = 0.0f;
    int frames_since_seen = 0;
    int has_track = 0;
    int prev_class = -1;
    float h_ema = 0.0f;

    // In-flight move ring (OUTPUT px). Sized for the delay bank (D=0..5) plus
    // extra margin, so the full compensation window is covered.
    static constexpr int kInflightMax = 8;
    float inflight_x[kInflightMax] = {};
    float inflight_y[kInflightMax] = {};
    int inflight_head = 0;

    // Delay bank (D = 0..5 frames), each with 3 IMM motion modes
    // (0 = Stationary, 1 = Constant Velocity, 2 = Maneuver/Reversal).
    // The display delay is a time, so it spans more frames at a higher rate: 16 ms
    // is 3 frames at 240 fps but 5 at 330, and a delay the bank does not reach
    // makes the aim swing.
    static constexpr int kBankSize = 6;
    static constexpr int kImmModes = 3;
    float bank_px[kBankSize][kImmModes] = {};
    float bank_py[kBankSize][kImmModes] = {};
    float bank_vx[kBankSize][kImmModes] = {};
    float bank_vy[kBankSize][kImmModes] = {};
    float bank_p00[kBankSize][kImmModes] = {};
    float bank_p01[kBankSize][kImmModes] = {};
    float bank_p11[kBankSize][kImmModes] = {};
    float bank_mu[kBankSize][kImmModes] = {};
    float bank_J[kBankSize] = {};
    int bank_fresh[kBankSize] = {};
    int sel = 1;

    // fast_controller.cuh (aim_fast_predict). Ring of the last frames: aim error and the
    // sum of our own moves before that frame, both screen px.
    static constexpr int kFastHist = 32;
    static constexpr int kFastDelays = 8;
    float fp_zx[kFastHist] = {};
    float fp_zy[kFastHist] = {};
    float fp_cx[kFastHist] = {};
    float fp_cy[kFastHist] = {};
    float fp_rx[kFastHist] = {};   // measured recoil shown up to that frame
    float fp_ry[kFastHist] = {};
    int fp_ok[kFastHist] = {};
    float fp_J[3] = {};   // delay test cost: one frame less, current, one more
    float fp_cum_x = 0.0f;
    float fp_cum_y = 0.0f;
    float fp_rec_x = 0.0f;
    float fp_rec_y = 0.0f;
    float fp_ruu = 0.0f;  // fit of the real recoil against the measured one: sums of U*U and U*W
    float fp_ruw = 0.0f;
    float fp_part = 0.0f; // real / measured, used for everything above
    float fp_dt = 0.0f;
    int fp_head = 0;
    int fp_len = 0;     // frames of the current track in the ring
    int fp_delay = 0;   // frames; 0 = not set yet
    int fp_tests = 0;

    // Where the head box sits, from the body's own aim point, as a share of the body height.
    float head_dx = 0.0f;
    float head_dy = 0.0f;
    int head_known = 0;
};

// PTOS + 3-Model IMM controller configuration. CMA-ES optimised defaults.
struct AimConfig {
    // --- 19 tunables (IMM filter, delay bank, 2-DOF PTOS control law) ---
    // Generated from aim_params.def; table order == field order (GPU layout).
#define AIM_PARAM(name, type, def, key, desc) type name = def;
#include "aim_params.def"

    // --- Infrastructure (preserved from previous controller) ---
    float distance_stickiness_factor = 0.4f;
    int track_persistence_frames = 3;
    float aim_y_scale = 1.0f;
    float aim_output_enabled = 1.0f;
    float shoot_offset_x = 0.0f;
    float shoot_offset_y = 0.0f;
    float fast_predict = 0.0f;           // non-zero: fast_controller.cuh instead of PTOS+IMM
    float frame_dt = 1.0f / 143.0f;      // seconds per frame, from the measured rate
    // Measured recoil of the gun, screen px, + = scene moves down / right. 0 when not firing.
    // Used by fast_controller.cuh only.
    float recoil_shown_x = 0.0f, recoil_shown_y = 0.0f;  // since the last frame, on screen now
    float recoil_ahead_x = 0.0f, recoil_ahead_y = 0.0f;  // from now until this frame's move shows
    float recoil_step_x = 0.0f, recoil_step_y = 0.0f;    // what this frame's move has to cancel
    float head_track = 0.0f;             // non-zero: aim a body at its own head box, remembered while hidden
    float start_confidence = 0.0f;       // score a new target needs; the tracked one only needs conf_threshold
};

struct MouseMovement {
    int dx = 0;
    int dy = 0;
};

// All inference outputs packed into one struct for a single D2H copy
// (cuts the transfer from 3 copies to 1).
struct InferenceResult {
    MouseMovement movement;     // 8 bytes: dx, dy
    int hasTarget;              // 4 bytes: 1 if target found, 0 otherwise
    float targetX1, targetY1;   // 8 bytes: best target bbox (if hasTarget)
    float targetX2, targetY2;   // 8 bytes
    float targetConf;           // 4 bytes: confidence
    int targetClassId;          // 4 bytes: class ID
    // Model-input px -> output px scale that pd_controller's own movement_scale
    // used this frame. The host uses it to put target boxes in
    // output px (recoil learning, sensitivity tracking).
    float movementScaleX, movementScaleY;  // 8 bytes
    // Echo of AimConfig::aim_output_enabled for the frame that produced this
    // result. The host emits the move if and only if this is non-zero, so the
    // moves it sends are exactly the ones the in-flight ring recorded. Reading
    // the live aim key in the completion callback instead would let the two
    // disagree whenever the key moved while the frame was in flight.
    int outputEnabled;          // 4 bytes
    // Total: 48 bytes - still within a single 64B cache line
};

// One-pass fused postprocess, a single one-block kernel launch:
// 1) Decode YOLO output
// 2) Target selection with IoU stickiness
// 3) Hybrid-C aim movement calculation (pd_controller.cuh)
// 4) Pack final InferenceResult (single D2H copy)
cudaError_t postprocessYoloFusedGpu(
    const void* d_raw_output,      // Raw model output (FP32/FP16)
    bool is_fp16,                  // Output tensor is FP16
    int num_boxes,                 // Number of anchor boxes
    int num_classes,               // Number of classes
    float conf_threshold,          // Confidence threshold
    uint32_t allowedClassMask,     // Bitmask of allowed classes
    float max_box_extent,          // Max valid width/height for decoded boxes
    float screen_center_x,         // Crosshair X
    float screen_center_y,         // Crosshair Y
    float movement_scale_x,        // Model-space movement -> source/screen-space scale
    float movement_scale_y,
    int head_class_id,             // Head class ID for priority
    const AimConfig* d_aim_config, // Movement parameters (device pointer)
    float iou_stickiness_threshold, // IoU threshold for target stickiness (0.3 typical)
    float head_y_offset,           // Aim point offset for head (0.0-1.0)
    float body_y_offset,           // Aim point offset for body (0.0-1.0)
    Detection* d_selected_target,  // Persistent selected target (for IoU tracking)
    AimState* d_aim_state,         // Persistent movement state (device)
    InferenceResult* d_inference_result, // Packed output result (required)
    cudaStream_t stream = 0
);

} // namespace gpa

// AimConfig is memcpy'd to the GPU and read by the kernels: guard its layout
// (19 tunables from aim_params.def + 9 infrastructure fields, all 4 bytes).
#include <cstddef>
#include <type_traits>

namespace gpa {
namespace aim_config_layout {
constexpr int kNumTunables = 0
#define AIM_PARAM(name, type, def, key, desc) + 1
#include "aim_params.def"
    ;
#define AIM_PARAM(name, type, def, key, desc) \
    static_assert(sizeof(type) == 4, "AimConfig tunable " #name " must be 4 bytes");
#include "aim_params.def"
}  // namespace aim_config_layout

static_assert(aim_config_layout::kNumTunables == 20, "aim_params.def must have 20 entries");
static_assert(sizeof(AimConfig) == 144, "AimConfig layout changed (GPU-uploaded struct)");
static_assert(offsetof(AimConfig, r_meas) == 0, "AimConfig layout changed");
static_assert(offsetof(AimConfig, kp_lo) == 40, "AimConfig layout changed");
static_assert(offsetof(AimConfig, max_step) == 68, "AimConfig layout changed");
static_assert(offsetof(AimConfig, vel_damp_r) == 72, "AimConfig layout changed");
static_assert(offsetof(AimConfig, px_per_count) == 76, "AimConfig layout changed");
static_assert(offsetof(AimConfig, distance_stickiness_factor) == 80, "AimConfig layout changed");
static_assert(offsetof(AimConfig, shoot_offset_y) == 100, "AimConfig layout changed");
static_assert(offsetof(AimConfig, frame_dt) == 108, "AimConfig layout changed");
static_assert(offsetof(AimConfig, start_confidence) == 140, "AimConfig layout changed");
static_assert(std::is_standard_layout<AimConfig>::value, "AimConfig must be standard-layout");
static_assert(std::is_trivially_copyable<AimConfig>::value, "AimConfig must be trivially copyable");
}  // namespace gpa
