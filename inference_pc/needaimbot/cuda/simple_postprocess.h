#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace gpa {

constexpr float kHeadDeprioritized  = 1.0f;
constexpr float kAimHEma            = 0.2f;

struct Detection;  // Forward declaration

// GPU State Structures

// Hybrid-C controller state (GPU persistent): Smith predictor with 4-hypothesis
// delay bank, alpha-beta filter, growing-memory startup, biquad harmonic
// rejection, and SMC velocity feedforward. CMA-ES optimised, test robust_score
// 1.170 (-52.4% vs reference).
struct AimState {
    float residual_x = 0.0f;
    float residual_y = 0.0f;
    int frames_since_seen = 0;
    int has_track = 0;
    int prev_class = -1;
    float h_ema = 0.0f;

    // In-flight move ring (OUTPUT px). Sized for the delay bank (D=0..3) plus
    // the lead term, so the full compensation window is covered.
    static constexpr int kInflightMax = 8;
    float inflight_x[kInflightMax] = {};
    float inflight_y[kInflightMax] = {};
    int inflight_head = 0;

    // 4-hypothesis delay bank: D = {0, 1, 2, 3} frames of plant delay.
    // Each hypothesis runs its own alpha-beta position/velocity estimator;
    // the one with the lowest innovation cost J is selected. This replaces
    // a single deadtime_frames knob with automatic delay identification.
    static constexpr int kBankSize = 4;
    float bank_px[kBankSize] = {};
    float bank_py[kBankSize] = {};
    float bank_vx[kBankSize] = {};
    float bank_vy[kBankSize] = {};
    float bank_J[kBankSize] = {};
    int bank_fresh[kBankSize] = {};
    int bank_n[kBankSize] = {};
    int sel = 1;

    // Biquad TDF-II filter state (per axis), for harmonic rejection.
    float biq_s1_x = 0.0f, biq_s2_x = 0.0f;
    float biq_s1_y = 0.0f, biq_s2_y = 0.0f;
    int biq_init = 0;
};

// Hybrid-C controller configuration. CMA-ES optimised defaults.
struct AimConfig {
    // --- Alpha-beta filter (replaces One Euro) ---
    float alpha = 0.110f;
    float beta = 0.003f;
    float v_init = 0.545f;
    float alpha_hi = 0.459f;
    float r0 = 9.216f;
    float reinit_gate = 25.86f;
    float j_lam = 0.706f;
    float hyst = 0.213f;
    int growing_memory = 1;

    // --- Biquad harmonic rejection (TDF-II, F(1)=1 constraint) ---
    float biq_b1 = 1.878f;
    float biq_b2 = 0.968f;
    float biq_a1 = 1.300f;
    float biq_a2 = 0.961f;
    float w_biq = 0.067f;

    // --- Control law: u = kp*g*e + (1-kp)*geq*v ---
    float kp = 0.412f;
    float lead = 0.832f;
    float db = 1.228f;
    float geq = 0.453f;
    float max_step = 26.5f;

    // --- Infrastructure (preserved from previous controller) ---
    float distance_stickiness_factor = 0.4f;
    int track_persistence_frames = 3;
    float aim_y_scale = 1.0f;
    float aim_output_enabled = 1.0f;
    float shoot_offset_x = 0.0f;
    float shoot_offset_y = 0.0f;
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
    // used this frame. Only the calibration logger reads it (calib.csv records
    // moves in both spaces); the controller itself needs nothing from here.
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
