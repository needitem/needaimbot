// GPU-based postprocessing for simple inference
// Full optimizations from unified_graph_pipeline:
// - Warp-level primitives for fast reduction
// - Nearest-to-crosshair target selection; head_class_id only shifts the aim-Y
//   point (head vs body offset), it is NOT a selection priority
// - IoU-based target stickiness (hysteresis)
// - Fused target selection + nonlinear P movement calculation
// - Strict garbage value filtering
#include "simple_postprocess.h"
#include "simple_inference.h"
#include "pd_controller.cuh"
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdio>
#include <cmath>
#include <type_traits>

namespace gpa {

// The fused kernel runs as one block. 512 measured fastest on Orin for both the
// 320 and 640 models: fewer warps lose scan parallelism, more only add warps to
// the barrier and the cross-warp reduce.
constexpr int MAX_SELECTION_THREADS = 512;
constexpr int WARP_SIZE = 32;
constexpr int MAX_SELECTION_WARPS = MAX_SELECTION_THREADS / WARP_SIZE;
static_assert((MAX_SELECTION_THREADS % WARP_SIZE) == 0,
              "MAX_SELECTION_THREADS must be multiple of warp size");
// The cross-warp reduce puts one warp result per lane of warp 0.
static_assert(MAX_SELECTION_WARPS <= WARP_SIZE,
              "cross-warp reduce needs at most one warp of warp results");

template<bool kIsFp16>
__device__ __forceinline__ float readValue(const void* buffer, size_t idx);

template<>
__device__ __forceinline__ float readValue<true>(const void* buffer, size_t idx) {
    return __half2float(reinterpret_cast<const __half*>(buffer)[idx]);
}

template<>
__device__ __forceinline__ float readValue<false>(const void* buffer, size_t idx) {
    return reinterpret_cast<const float*>(buffer)[idx];
}

// kVec consecutive values starting at idx in one load. The caller guarantees idx
// and the buffer are kVec-element aligned; 16 bytes is the widest load.
template<bool kIsFp16, int kVec>
__device__ __forceinline__ void readVec(const void* buffer, size_t idx, float (&out)[kVec]) {
    if constexpr (kVec == 1) {
        out[0] = readValue<kIsFp16>(buffer, idx);
    } else if constexpr (kIsFp16) {
        static_assert(kVec == 4 || kVec == 8, "FP16 reads are 8 or 16 bytes");
        using Raw = std::conditional_t<kVec == 8, uint4, uint2>;
        const Raw raw = *reinterpret_cast<const Raw*>(reinterpret_cast<const __half*>(buffer) + idx);
        const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < kVec / 2; ++j) {
            const float2 f = __half22float2(pairs[j]);
            out[2 * j] = f.x;
            out[2 * j + 1] = f.y;
        }
    } else {
        static_assert(kVec == 4, "FP32 reads are 16 bytes");
        const float4 v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(buffer) + idx);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    }
}

// Copy lane src's detection to every lane.
__device__ __forceinline__ void broadcastDetection(Detection& det, unsigned mask, int src) {
    det.x1 = __shfl_sync(mask, det.x1, src);
    det.y1 = __shfl_sync(mask, det.y1, src);
    det.x2 = __shfl_sync(mask, det.x2, src);
    det.y2 = __shfl_sync(mask, det.y2, src);
    det.confidence = __shfl_sync(mask, det.confidence, src);
    det.classId = __shfl_sync(mask, det.classId, src);
}

// Body-priority ranking. head and body are two DIFFERENT anchors on the same
// enemy, and alternating between them adds variance the aim cannot filter out
// (measured: mixed sigma 4.22 px vs body-only 4.00, head-only 3.80), so a body
// candidate outranks any head candidate and head survives only as the fallback
// for "just the head visible over cover".
//
// This used to be expressed by adding 1.0e12f to a head candidate's squared
// distance. That silently destroyed the distance comparison it was riding on:
// at 1e12 the float32 spacing is 65536, so a head 10 px away and a head 100 px
// away (squared distances 100 and 10000) round to the SAME penalised score and
// the "nearest" head was then decided by warp/reduction order. Ranking the two
// keys separately keeps the distance exact at every magnitude.
__device__ __forceinline__ bool distCandidateBetter(
    int candIsHead, float candScore, int curIsHead, float curScore) {
    if (candIsHead != curIsHead) return candIsHead < curIsHead;
    return candScore < curScore;
}

__device__ __forceinline__ void warpReduceDistMin(
    Detection& det, float& score, int& isHead, int& valid) {
    constexpr unsigned kFullMask = 0xFFFFFFFFu;
    // Reduce the keys with the owning lane, then move the winning box once.
    int src = threadIdx.x & (WARP_SIZE - 1);
    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        const float otherScore = __shfl_down_sync(kFullMask, score, offset);
        const int otherValid = __shfl_down_sync(kFullMask, valid, offset);
        const int otherIsHead = __shfl_down_sync(kFullMask, isHead, offset);
        const int otherSrc = __shfl_down_sync(kFullMask, src, offset);
        if (otherValid &&
            (!valid || distCandidateBetter(otherIsHead, otherScore, isHead, score))) {
            src = otherSrc;
            score = otherScore;
            isHead = otherIsHead;
            valid = 1;
        }
    }
    src = __shfl_sync(kFullMask, src, 0);
    broadcastDetection(det, kFullMask, src);
}

__device__ __forceinline__ void warpReduceIouMax(
    Detection& det, float& score, int& valid) {
    constexpr unsigned kFullMask = 0xFFFFFFFFu;
    // Reduce the keys with the owning lane, then move the winning box once.
    int src = threadIdx.x & (WARP_SIZE - 1);
    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        const float otherScore = __shfl_down_sync(kFullMask, score, offset);
        const int otherValid = __shfl_down_sync(kFullMask, valid, offset);
        const int otherSrc = __shfl_down_sync(kFullMask, src, offset);
        if (otherValid && (!valid || otherScore > score)) {
            src = otherSrc;
            score = otherScore;
            valid = 1;
        }
    }
    src = __shfl_sync(kFullMask, src, 0);
    broadcastDetection(det, kFullMask, src);
}

// IoU Calculation (from unified_graph_pipeline.cu)

// Compute Intersection over Union for two bounding boxes
__device__ __forceinline__ float computeBoundingBoxIoU(const Detection& a, const Detection& b) {
    if (a.classId < 0 || b.classId < 0) {
        return 0.0f;
    }

    float a_w = a.x2 - a.x1;
    float a_h = a.y2 - a.y1;
    float b_w = b.x2 - b.x1;
    float b_h = b.y2 - b.y1;

    if (a_w <= 0 || a_h <= 0 || b_w <= 0 || b_h <= 0) {
        return 0.0f;
    }

    // Intersection coordinates
    float inter_x1 = fmaxf(a.x1, b.x1);
    float inter_y1 = fmaxf(a.y1, b.y1);
    float inter_x2 = fminf(a.x2, b.x2);
    float inter_y2 = fminf(a.y2, b.y2);

    float inter_w = inter_x2 - inter_x1;
    float inter_h = inter_y2 - inter_y1;

    if (inter_w <= 0 || inter_h <= 0) {
        return 0.0f;
    }

    float inter_area = inter_w * inter_h;
    float area_a = a_w * a_h;
    float area_b = b_w * b_h;
    float union_area = area_a + area_b - inter_area;

    if (union_area <= 0) {
        return 0.0f;
    }

    return inter_area / union_area;
}

// One-pass Fused Decode + Target Selection + Movement

__device__ __forceinline__ void writeEmptyInferenceResult(InferenceResult* result) {
    result->movement.dx = 0;
    result->movement.dy = 0;
    result->hasTarget = 0;
    // Nothing to send on a no-target frame, so the host must not treat this as an
    // emitted move - the in-flight ring records a zero for the same frame.
    result->outputEnabled = 0;
    result->targetX1 = 0;
    result->targetY1 = 0;
    result->targetX2 = 0;
    result->targetY2 = 0;
    result->targetConf = 0;
    result->targetClassId = -1;
    result->movementScaleX = 0.0f;
    result->movementScaleY = 0.0f;
}

// Combined stickiness score for tracking the same target across frames.
// Returns max of (IoU, distance-based score) when both prev and current
// detections share the same class. Distance score falls off linearly to 0
// at (prev_diag * distance_factor) center separation.
__device__ __forceinline__ float computeStickinessScore(
    const Detection& det, const Detection& prev, float distance_factor) {
    if (prev.classId < 0 || det.classId < 0) return 0.0f;
    const float iou = computeBoundingBoxIoU(det, prev);
    if (distance_factor <= 0.0f || det.classId != prev.classId) {
        return iou;
    }
    const float prev_w = prev.x2 - prev.x1;
    const float prev_h = prev.y2 - prev.y1;
    if (prev_w <= 0.0f || prev_h <= 0.0f) return iou;
    // Squared comparisons keep the common "outside window" path sqrt-free.
    // sqrt is only paid once when the candidate actually scores.
    const float prev_diag_sq = prev_w * prev_w + prev_h * prev_h;
    const float window_sq = fmaxf(prev_diag_sq * distance_factor * distance_factor, 1.0f);
    const float det_cx = (det.x1 + det.x2) * 0.5f;
    const float det_cy = (det.y1 + det.y2) * 0.5f;
    const float prev_cx = (prev.x1 + prev.x2) * 0.5f;
    const float prev_cy = (prev.y1 + prev.y2) * 0.5f;
    const float dx = det_cx - prev_cx;
    const float dy = det_cy - prev_cy;
    const float dist_sq = dx * dx + dy * dy;
    if (dist_sq >= window_sq) {
        return iou;  // outside distance window - no positive distance score
    }
    const float dist_score = 1.0f - sqrtf(dist_sq / window_sq);
    return fmaxf(iou, dist_score);
}

// Box half of the decode, run only for anchors whose best allowed class score
// already passed the confidence test.
template<bool kIsFp16>
__device__ __forceinline__ bool decodeBoxIfValid(
    const void* d_raw_output,
    int box_idx,
    int num_boxes,
    float bestScore,
    int bestClass,
    float max_box_extent,
    Detection& out_det)
{
    const float cx = readValue<kIsFp16>(d_raw_output, static_cast<size_t>(box_idx));
    const float cy = readValue<kIsFp16>(d_raw_output, static_cast<size_t>(num_boxes + box_idx));
    const float w  = readValue<kIsFp16>(d_raw_output, static_cast<size_t>(2 * num_boxes + box_idx));
    const float h  = readValue<kIsFp16>(d_raw_output, static_cast<size_t>(3 * num_boxes + box_idx));

    constexpr float kMaxCoord = 10000.0f;
    if (!isfinite(cx) || !isfinite(cy) || !isfinite(w) || !isfinite(h)) return false;
    if (!(cx >= 0.0f && cx <= kMaxCoord &&
          cy >= 0.0f && cy <= kMaxCoord &&
          w > 0.0f && w <= kMaxCoord &&
          h > 0.0f && h <= kMaxCoord)) {
        return false;
    }

    const float x1 = cx - w * 0.5f;
    const float y1 = cy - h * 0.5f;
    const float x2 = cx + w * 0.5f;
    const float y2 = cy + h * 0.5f;
    if (!((x1 >= -1000.0f && x1 <= kMaxCoord) &&
          (y1 >= -1000.0f && y1 <= kMaxCoord) &&
          (x2 >= -1000.0f && x2 <= kMaxCoord) &&
          (y2 >= -1000.0f && y2 <= kMaxCoord) &&
          (w <= max_box_extent && h <= max_box_extent))) {
        return false;
    }

    out_det.x1 = x1;
    out_det.y1 = y1;
    out_det.x2 = x2;
    out_det.y2 = y2;
    out_det.confidence = bestScore;
    out_det.classId = bestClass;
    return true;
}

// The whole postprocess in ONE block: decode + both candidate rankings + target
// choice + PD controller. The real work is a few thousand score reads that almost
// all fail the confidence test, so a second launch, a global-memory hand-off of
// per-block candidates and a second reduction were pure fixed cost per frame.
// A single block is bound by instruction issue on one SM rather than by memory,
// so the score scan reads kVec anchors per load; with per-anchor scalar reads the
// 640 model (8400 anchors) was slower than the two-launch version it replaced.
template<bool kIsFp16, int kVec>
__global__ void __launch_bounds__(MAX_SELECTION_THREADS)
fusedPostprocessKernel(
    const void* __restrict__ d_raw_output,
    int num_boxes,
    int num_classes,
    float conf_threshold,
    uint32_t allowedClassMask,
    float max_box_extent,
    float screen_center_x,
    float screen_center_y,
    float movement_scale_x,
    float movement_scale_y,
    int head_class_id,
    const AimConfig* __restrict__ d_aim_config,
    float iou_stickiness_threshold,
    float head_y_offset,
    float body_y_offset,
    Detection* __restrict__ d_selected_target,
    AimState* __restrict__ d_aim_state,
    InferenceResult* __restrict__ d_inference_result)
{
    const float distance_stickiness_factor =
        d_aim_config ? d_aim_config->distance_stickiness_factor : 0.0f;
    const float start_confidence = d_aim_config ? d_aim_config->start_confidence : 0.0f;
    const int head_deprioritized = (gpa::kHeadDeprioritized != 0.0f) ? 1 : 0;
    // s_prevTarget is the tracked target as stored (classId -1 if none); the
    // persistence logic keys on that. s_prevScorable is the stricter "has a
    // usable box" test that gates stickiness scoring during the scan.
    __shared__ Detection s_prevTarget;
    __shared__ bool s_prevScorable;
    __shared__ Detection s_warpBestDistDet[MAX_SELECTION_WARPS];
    __shared__ Detection s_warpBestIouDet[MAX_SELECTION_WARPS];
    __shared__ float s_warpBestDist[MAX_SELECTION_WARPS];
    __shared__ uint8_t s_warpBestIsHead[MAX_SELECTION_WARPS];
    __shared__ float s_warpBestIou[MAX_SELECTION_WARPS];
    __shared__ uint8_t s_warpHasDist[MAX_SELECTION_WARPS];
    __shared__ uint8_t s_warpHasIou[MAX_SELECTION_WARPS];
    __shared__ Detection s_warpHead[MAX_SELECTION_WARPS];
    __shared__ float s_warpHeadDist[MAX_SELECTION_WARPS];
    __shared__ uint8_t s_warpHasHead[MAX_SELECTION_WARPS];

    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int warpCount = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;

    if (tid == 0) {
        Detection cached = {};
        cached.classId = -1;
        if (d_selected_target) {
            cached = *d_selected_target;
        }
        const float w = cached.x2 - cached.x1;
        const float h = cached.y2 - cached.y1;
        if (d_aim_state && d_aim_config) {
            d_aim_state->fp_rec_x += d_aim_config->recoil_shown_x;
            d_aim_state->fp_rec_y += d_aim_config->recoil_shown_y;
        }
        // Our own moves shift every box on the screen. Look for the tracked target where
        // they put it, or a fast turn makes it look like another one.
        if (cached.classId >= 0 && d_aim_state && d_aim_config && d_aim_config->fast_predict != 0.0f) {
            float sx, sy;
            fastShown(d_aim_state, d_aim_state->frames_since_seen, sx, sy);
            sx /= movement_scale_x;
            sy /= movement_scale_y;
            cached.x1 -= sx;
            cached.x2 -= sx;
            cached.y1 -= sy;
            cached.y2 -= sy;
        }
        s_prevTarget = cached;
        s_prevScorable =
            cached.classId >= 0 && cached.confidence > 0.0f && w > 0.0f && h > 0.0f;
    }
    __syncthreads();

    const bool prevScorable = s_prevScorable;
    const Detection prevTarget = s_prevTarget;

    Detection bestByDist = {};
    bestByDist.classId = -1;
    float bestDist = FLT_MAX;
    int bestIsHead = 0;
    int hasDist = 0;

    Detection bestByIou = {};
    bestByIou.classId = -1;
    float bestIou = -1.0f;
    int hasIou = 0;

    // The head box of the body tracked so far (one frame late on a new target).
    const bool headTrack = d_aim_config && d_aim_state && d_aim_config->head_track != 0.0f &&
                           d_aim_config->fast_predict != 0.0f && prevScorable &&
                           prevTarget.classId != head_class_id;
    const float bodyW = prevTarget.x2 - prevTarget.x1, bodyH = prevTarget.y2 - prevTarget.y1;
    const bool headKnown = headTrack && d_aim_state->head_known != 0;
    const float headX = (prevTarget.x1 + prevTarget.x2) * 0.5f + (headKnown ? d_aim_state->head_dx * bodyH : 0.0f);
    const float headY = prevTarget.y1 + (body_y_offset + (headKnown ? d_aim_state->head_dy : 0.0f)) * bodyH;
    Detection bestHead = {};
    bestHead.classId = -1;
    float bestHeadDist = FLT_MAX;
    int headFlag = 0;
    int hasHead = 0;

    // Only classes that are both allowed and present can score.
    const int classLimit = (num_classes < 32) ? num_classes : 32;
    uint32_t classMask = (classLimit > 0) ? allowedClassMask : 0u;
    if (classLimit > 0 && classLimit < 32) {
        classMask &= ((1u << classLimit) - 1u);
    }

    // Anchor that passed the score test: decode its box and offer it to both
    // rankings. Classes are scanned in increasing order with a strict '>', so
    // the first of equal class scores wins.
    auto consider = [&](int i, float score, int cls) {
        if (cls < 0 || !(score > conf_threshold)) return;
        Detection det = {};
        if (!decodeBoxIfValid<kIsFp16>(d_raw_output, i, num_boxes, score, cls,
                                       max_box_extent, det)) {
            return;
        }

        const float stickyScore = prevScorable
            ? computeStickinessScore(det, prevTarget, distance_stickiness_factor)
            : 0.0f;
        // A weak detection may continue the tracked target but not start a new one.
        if (score < start_confidence && !(stickyScore > iou_stickiness_threshold)) return;

        const float w = det.x2 - det.x1;
        const float h = det.y2 - det.y1;
        const float centerX = det.x1 + w * 0.5f;
        const float aimY = (det.classId == head_class_id)
            ? (det.y1 + h * head_y_offset)
            : (det.y1 + h * body_y_offset);
        if (headTrack && cls == head_class_id && h < 0.6f * bodyH &&
            centerX > prevTarget.x1 && centerX < prevTarget.x2 &&
            aimY > prevTarget.y1 - 0.1f * bodyH && aimY < prevTarget.y1 + 0.5f * bodyH) {
            const float hx = centerX - headX, hy = aimY - headY, d2 = hx * hx + hy * hy;
            if (!hasHead || d2 < bestHeadDist) {
                bestHeadDist = d2;
                bestHead = det;
                hasHead = 1;
            }
        }
        const float dx = centerX - screen_center_x;
        const float dy = aimY - screen_center_y;
        const float effectiveDist = dx * dx + dy * dy;
        // Body-priority is a separate ranking key, not a distance penalty - see
        // distCandidateBetter(). The distance below stays the true squared
        // distance at every magnitude.
        const int detIsHead =
            (head_deprioritized != 0 && det.classId == head_class_id) ? 1 : 0;
        if (!hasDist ||
            distCandidateBetter(detIsHead, effectiveDist, bestIsHead, bestDist)) {
            bestDist = effectiveDist;
            bestIsHead = detIsHead;
            bestByDist = det;
            hasDist = 1;
        }

        if (prevScorable) {
            if (stickyScore > bestIou) {
                bestIou = stickyScore;
                bestByIou = det;
                hasIou = 1;
            }
        }
    };

    // Each thread reads kVec consecutive anchors per class row in one load; the
    // host picks kVec so that every row stays aligned and num_boxes % kVec == 0.
    const int numVecs = num_boxes / kVec;
    for (int v = tid; v < numVecs; v += blockDim.x) {
        float bestScore[kVec];
        int bestClass[kVec];
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
            bestScore[k] = -1.0f;
            bestClass[k] = -1;
        }
        for (uint32_t m = classMask; m != 0u; m &= (m - 1u)) {
            const int c = __ffs(m) - 1;
            float score[kVec];
            readVec<kIsFp16, kVec>(d_raw_output,
                static_cast<size_t>(4 + c) * static_cast<size_t>(num_boxes) +
                    static_cast<size_t>(v) * kVec,
                score);
#pragma unroll
            for (int k = 0; k < kVec; ++k) {
                if (score[k] > bestScore[k]) {
                    bestScore[k] = score[k];
                    bestClass[k] = c;
                }
            }
        }
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
            consider(v * kVec + k, bestScore[k], bestClass[k]);
        }
    }

    warpReduceDistMin(bestByDist, bestDist, bestIsHead, hasDist);
    warpReduceIouMax(bestByIou, bestIou, hasIou);
    if (headTrack) warpReduceDistMin(bestHead, bestHeadDist, headFlag, hasHead);

    if (lane == 0) {
        s_warpHead[warp] = bestHead;
        s_warpHeadDist[warp] = bestHeadDist;
        s_warpHasHead[warp] = hasHead ? 1u : 0u;
        s_warpBestDistDet[warp] = bestByDist;
        s_warpBestIouDet[warp] = bestByIou;
        s_warpBestDist[warp] = bestDist;
        s_warpBestIsHead[warp] = static_cast<uint8_t>(bestIsHead ? 1u : 0u);
        s_warpBestIou[warp] = bestIou;
        s_warpHasDist[warp] = hasDist ? 1u : 0u;
        s_warpHasIou[warp] = hasIou ? 1u : 0u;
    }
    __syncthreads();

    if (warp != 0) {
        return;
    }

    // Lane k of warp 0 takes warp k's winner. Invalid entries never win the
    // shuffle reduce, so lanes past warpCount only need their flags cleared.
    hasDist = 0;
    hasIou = 0;
    hasHead = 0;
    if (lane < warpCount) {
        hasDist = s_warpHasDist[lane];
        if (hasDist) {
            bestByDist = s_warpBestDistDet[lane];
            bestDist = s_warpBestDist[lane];
            bestIsHead = s_warpBestIsHead[lane];
        }
        hasHead = s_warpHasHead[lane];
        if (hasHead) {
            bestHead = s_warpHead[lane];
            bestHeadDist = s_warpHeadDist[lane];
        }
        hasIou = s_warpHasIou[lane];
        if (hasIou) {
            bestByIou = s_warpBestIouDet[lane];
            bestIou = s_warpBestIou[lane];
        }
    }
    warpReduceDistMin(bestByDist, bestDist, bestIsHead, hasDist);
    warpReduceIouMax(bestByIou, bestIou, hasIou);
    if (headTrack) warpReduceDistMin(bestHead, bestHeadDist, headFlag, hasHead);

    if (lane != 0) {
        return;
    }

    const bool hasDistResult = (hasDist != 0);
    const bool hasIouResult = (hasIou != 0);

    // prevTarget was snapshotted before the scan and nothing has written
    // d_selected_target since. The persistence path keeps it alive across
    // detection gaps so stickiness can re-acquire.
    const int prevFramesSinceSeen = d_aim_state->frames_since_seen;
    const int trackPersistenceFrames = (d_aim_config)
        ? d_aim_config->track_persistence_frames : 0;

    const bool stickyMatch = hasIouResult && bestIou > iou_stickiness_threshold;
    const bool prevValid = (prevTarget.classId >= 0);

    Detection chosenTarget = {};
    chosenTarget.classId = -1;
    bool hasTarget = false;

    if (stickyMatch) {
        // Tracked target re-acquired this frame (IoU stickiness).
        chosenTarget = bestByIou;
        hasTarget = true;
    } else if (hasDistResult) {
        // A target is visible this frame - track the nearest candidate.
        chosenTarget = bestByDist;
        hasTarget = true;
    } else if (prevValid && prevFramesSinceSeen < trackPersistenceFrames) {
        // True detection gap (no candidate this frame) within the bridge
        // window: hold the crosshair still and keep d_selected_target alive so
        // stickiness can cleanly re-acquire when the target reappears.
        d_aim_state->frames_since_seen = prevFramesSinceSeen + 1;
        d_aim_state->residual_x = 0.0f;
        d_aim_state->residual_y = 0.0f;
        // Advance each delay-bank hypothesis's 3-mode IMM prediction during brief
        // detection gaps (matches the closed-loop simulator). Leaving bank_px
        // frozen while the target keeps moving causes an innovation spike on
        // the re-acquire frame.
        if (d_aim_state->has_track && d_aim_config) {
            for (int h = 0; h < AimState::kBankSize; ++h) {
                immCoastPredict(d_aim_state, h, *d_aim_config);
            }
        }
        // We emit nothing this frame, and the in-flight ring must say so. Left
        // un-advanced, the moves from before the gap keep sitting at ring lag 1
        // even though N more frames have passed and they are long since visible
        // - so on the re-acquire frame inflightSum subtracts motion the
        // measurement already contains, and the controller under-corrects.
        //   sim: error -0.1% at the measured 1.5% dropout, -1.0% at 10%
        //   (t8 -3.5%), nothing regresses. It scales with how often detection
        //   drops, i.e. it pays most exactly when tracking is hardest.
        pushInflight(d_aim_state, 0.0f, 0.0f);
        fastPush(d_aim_state, 0.0f, 0.0f, false);
        if (d_aim_config) fastHostRecoil(d_aim_state, *d_aim_config);
        writeEmptyInferenceResult(d_inference_result);
        return;
    }

    if (!hasTarget) {
        if (d_selected_target) {
            Detection emptyTarget = {};
            emptyTarget.classId = -1;
            *d_selected_target = emptyTarget;
        }
        d_aim_state->residual_x = 0.0f;
        d_aim_state->residual_y = 0.0f;
        d_aim_state->frames_since_seen = 0;
        d_aim_state->has_track = 0;
        d_aim_state->prev_class = -1;
        d_aim_state->h_ema = 0.0f;   // belongs to the lost box; reseed on re-acquire
        // Emit nothing, and say so in the ring. The bridge path above already did
        // this; the fully-lost path did not, so a long gap left the pre-gap moves
        // frozen at ring lag 1 and the first frame of the NEXT target subtracted
        // motion the measurement had long since absorbed.
        pushInflight(d_aim_state, 0.0f, 0.0f);
        fastPush(d_aim_state, 0.0f, 0.0f, false);
        if (d_aim_config) fastHostRecoil(d_aim_state, *d_aim_config);
        writeEmptyInferenceResult(d_inference_result);
        return;
    }

    d_aim_state->frames_since_seen = 0;

    // A different enemy is a fresh acquire, even when a target was already being
    // tracked. Without this, stickiness failing and the nearest-candidate rule
    // landing on another target carried the previous track's filter state,
    // velocity and height EMA straight onto the new box - the filters then spent
    // their whole memory dragging the aim across the gap between two objects.
    // The test is deliberately conservative: only a candidate with NO overlap and
    // outside the distance window (score 0) counts as different, so a sticky score
    // that merely fell under the threshold still continues the same track.
    if (!stickyMatch && prevValid) {
        const float continuity = computeStickinessScore(
            chosenTarget, prevTarget,
            d_aim_config ? d_aim_config->distance_stickiness_factor : 0.0f);
        if (!(continuity > 0.0f)) {
            d_aim_state->has_track = 0;
            d_aim_state->prev_class = -1;
            d_aim_state->h_ema = 0.0f;
            d_aim_state->residual_x = 0.0f;
            d_aim_state->residual_y = 0.0f;
        }
    }

    if (d_selected_target) {
        *d_selected_target = chosenTarget;
    }

    AimConfig aim_config = *d_aim_config;
    if (d_aim_state->has_track == 0) d_aim_state->head_known = 0;

    const float raw_center_x = (chosenTarget.x1 + chosenTarget.x2) * 0.5f;
    const float target_h = chosenTarget.y2 - chosenTarget.y1;
    float raw_center_y;
    if (chosenTarget.classId == head_class_id) {
        // head keeps the raw formula: its aim point is already near the box
        // centre, so there is nothing to recover (see gpa::kAimHEma).
        raw_center_y = chosenTarget.y1 + target_h * head_y_offset;
    } else {
        // Same point, quieter observation: y1 + k*h == cy + (k - 0.5)*h, but the
        // centre is the least noisy point on the box and h can then carry its own
        // slow EMA. Re-seed the EMA whenever the height we are averaging does not
        // belong to the same anchor as last frame - a fresh track or a head<->body
        // flip means a DIFFERENT box, and carrying its height over would drag the
        // aim point off by the difference for as long as the EMA takes to catch up.
        const float a = gpa::kAimHEma;
        if (a > 0.0f) {
            const bool reseed = (d_aim_state->has_track == 0) ||
                                (d_aim_state->h_ema <= 0.0f) ||
                                (d_aim_state->prev_class != chosenTarget.classId);
            d_aim_state->h_ema = reseed
                ? target_h
                : d_aim_state->h_ema + a * (target_h - d_aim_state->h_ema);
            const float cy = (chosenTarget.y1 + chosenTarget.y2) * 0.5f;
            raw_center_y = cy + (body_y_offset - 0.5f) * d_aim_state->h_ema;
        } else {
            raw_center_y = chosenTarget.y1 + target_h * body_y_offset;
        }
    }

    // Aim at the body's own head box. The body stays the thing that is tracked, so a head box
    // that comes and goes does not look like motion; only the point to aim at moves.
    if (aim_config.head_track != 0.0f && aim_config.fast_predict != 0.0f &&
        chosenTarget.classId != head_class_id && target_h > 0.0f) {
        // A new target: the scan above looked around the old one. Look once more, or the first
        // move goes to the fixed point and the next one back to the head.
        if (d_aim_state->has_track == 0) {
            hasHead = 0;
            const float px = raw_center_x, py = raw_center_y;
            for (int v = 0; head_class_id >= 0 && ((allowedClassMask >> head_class_id) & 1u) && v < numVecs; ++v) {
                float score[kVec];
                readVec<kIsFp16, kVec>(d_raw_output,
                    static_cast<size_t>(4 + head_class_id) * static_cast<size_t>(num_boxes) +
                        static_cast<size_t>(v) * kVec, score);
                for (int k = 0; k < kVec; ++k) {
                    Detection det = {};
                    if (!(score[k] > conf_threshold) ||
                        !decodeBoxIfValid<kIsFp16>(d_raw_output, v * kVec + k, num_boxes, score[k],
                                                   head_class_id, max_box_extent, det)) continue;
                    const float hx = (det.x1 + det.x2) * 0.5f, hh = det.y2 - det.y1;
                    const float hy = det.y1 + hh * head_y_offset;
                    if (!(hh < 0.6f * target_h && hx > chosenTarget.x1 && hx < chosenTarget.x2 &&
                          hy > chosenTarget.y1 - 0.1f * target_h && hy < chosenTarget.y1 + 0.5f * target_h)) continue;
                    const float d2 = (hx - px) * (hx - px) + (hy - py) * (hy - py);
                    if (!hasHead || d2 < bestHeadDist) { bestHeadDist = d2; bestHead = det; hasHead = 1; }
                }
            }
        }
        const float hy = bestHead.y1 + (bestHead.y2 - bestHead.y1) * head_y_offset;
        const float hx = (bestHead.x1 + bestHead.x2) * 0.5f;
        if (hasHead && hx > chosenTarget.x1 && hx < chosenTarget.x2 &&
            hy > chosenTarget.y1 - 0.1f * target_h && hy < chosenTarget.y1 + 0.5f * target_h) {
            const float ex = (hx - raw_center_x) / target_h, ey = (hy - raw_center_y) / target_h;
            const float a = d_aim_state->head_known ? gpa::kAimHEma : 1.0f;
            d_aim_state->head_dx += a * (ex - d_aim_state->head_dx);
            d_aim_state->head_dy += a * (ey - d_aim_state->head_dy);
            d_aim_state->head_known = 1;
        }
        if (d_aim_state->head_known) {
            const float size = d_aim_state->h_ema > 0.0f ? d_aim_state->h_ema : target_h;
            aim_config.shoot_offset_x -= d_aim_state->head_dx * size * movement_scale_x;
            aim_config.shoot_offset_y -= d_aim_state->head_dy * size * movement_scale_y;
        }
    }

    // The Hybrid-C controller (Smith predictor + alpha-beta filter +
    // SMC feedforward, max-step clamp, integer delta) lives in
    // pd_controller.cuh; this kernel only prepares its inputs and dispatches
    // the result below.
    int emit_dx = 0, emit_dy = 0;
    computeAimMovement(raw_center_x, raw_center_y, screen_center_x, screen_center_y,
                        movement_scale_x, movement_scale_y, aim_config, d_aim_state,
                        chosenTarget.classId, emit_dx, emit_dy);

    d_inference_result->movement.dx = emit_dx;
    d_inference_result->movement.dy = emit_dy;
    d_inference_result->hasTarget = 1;
    d_inference_result->targetX1 = chosenTarget.x1;
    d_inference_result->targetY1 = chosenTarget.y1;
    d_inference_result->targetX2 = chosenTarget.x2;
    d_inference_result->targetY2 = chosenTarget.y2;
    d_inference_result->targetConf = chosenTarget.confidence;
    d_inference_result->movementScaleX = movement_scale_x;
    d_inference_result->movementScaleY = movement_scale_y;
    d_inference_result->targetClassId = chosenTarget.classId;
    // Tell the host whether this move was actually emitted into the in-flight
    // ring. It sends on exactly these frames, so the ring and the mouse agree.
    d_inference_result->outputEnabled = (aim_config.aim_output_enabled != 0.0f) ? 1 : 0;
}

cudaError_t postprocessYoloFusedGpu(
    const void* d_raw_output,
    bool is_fp16,
    int num_boxes,
    int num_classes,
    float conf_threshold,
    uint32_t allowedClassMask,
    float max_box_extent,
    float screen_center_x,
    float screen_center_y,
    float movement_scale_x,
    float movement_scale_y,
    int head_class_id,
    const AimConfig* d_aim_config,
    float iou_stickiness_threshold,
    float head_y_offset,
    float body_y_offset,
    Detection* d_selected_target,
    AimState* d_aim_state,
    InferenceResult* d_inference_result,
    cudaStream_t stream)
{
    if (!d_raw_output || !d_aim_config || !d_aim_state || !d_inference_result) {
        return cudaErrorInvalidValue;
    }
    if (num_boxes <= 0 || num_classes <= 0) {
        return cudaErrorInvalidValue;
    }
    if (!isfinite(conf_threshold) || conf_threshold < 0.0f ||
        !isfinite(max_box_extent) || max_box_extent <= 0.0f ||
        !isfinite(movement_scale_x) || movement_scale_x <= 0.0f ||
        !isfinite(movement_scale_y) || movement_scale_y <= 0.0f) {
        return cudaErrorInvalidValue;
    }

    // Widest score read that keeps every class row aligned: 16 B (8 FP16 / 4
    // FP32 anchors) when the anchor count allows, else 8 B, else scalar.
    using KernelFn = decltype(&fusedPostprocessKernel<true, 1>);
    const size_t elemBytes = is_fp16 ? sizeof(__half) : sizeof(float);
    const uintptr_t base = reinterpret_cast<uintptr_t>(d_raw_output);
    auto rowsAligned = [&](int vec) {
        return (num_boxes % vec) == 0 && (base % (static_cast<size_t>(vec) * elemBytes)) == 0;
    };
    int vec = 1;
    KernelFn kernel = is_fp16 ? fusedPostprocessKernel<true, 1> : fusedPostprocessKernel<false, 1>;
    if (is_fp16 && rowsAligned(8)) {
        vec = 8;
        kernel = fusedPostprocessKernel<true, 8>;
    } else if (rowsAligned(4)) {
        vec = 4;
        kernel = is_fp16 ? fusedPostprocessKernel<true, 4> : fusedPostprocessKernel<false, 4>;
    }

    // One thread per vector read up to the cap: about one read per thread for
    // 320 FP16 (2100 anchors, 4-wide) and two for 640 FP16 (8400, 8-wide).
    const int numVecs = num_boxes / vec;
    int threads = ((numVecs + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
    if (threads > MAX_SELECTION_THREADS) threads = MAX_SELECTION_THREADS;

    kernel<<<1, threads, 0, stream>>>(
        d_raw_output,
        num_boxes,
        num_classes,
        conf_threshold,
        allowedClassMask,
        max_box_extent,
        screen_center_x,
        screen_center_y,
        movement_scale_x,
        movement_scale_y,
        head_class_id,
        d_aim_config,
        iou_stickiness_threshold,
        head_y_offset,
        body_y_offset,
        d_selected_target,
        d_aim_state,
        d_inference_result
    );

    return cudaGetLastError();
}

} // namespace gpa
