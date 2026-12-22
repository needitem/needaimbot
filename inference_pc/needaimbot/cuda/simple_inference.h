// Simple TensorRT inference with optimizations
// - GPU preprocessing (RGB input with bilinear resize)
// - GPU postprocessing (decode + fused target selection + nonlinear P)
// - IoU-based target stickiness (hysteresis)
// - Full CUDA Graph capture (preprocess + inference + postprocess)
// - Pinned host transfers
// - Single D2H transfer (one InferenceResult struct, see simple_postprocess.h)
// - Event-backed callback worker for low-latency completion handling
// - FP16 input/output support (native, no conversion)
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <NvInfer.h>
#include "simple_postprocess.h"

namespace gpa {

struct Detection {
    float x1, y1, x2, y2;  // bbox
    float confidence;
    int classId;
};

class SimpleInference {
public:
    // Raw function pointer - zero overhead (no std::function heap allocation)
    using InferenceCallback = void(*)(const InferenceResult&, void*);

    // Pre-allocated callback data (eliminates per-frame heap allocation)
    struct CallbackData {
        InferenceCallback callback = nullptr;
        void* userData = nullptr;
        InferenceResult* resultPtr = nullptr;
    };

    struct LaunchStats {
        uint64_t graph = 0;
        uint64_t standard = 0;
        uint64_t graphFallback = 0;
    };

    SimpleInference();
    ~SimpleInference();

    bool loadEngine(const std::string& enginePath);

    // Model input dimensions (valid after loadEngine). Used to normalize the
    // pixel-space aim softness to a fixed reference so gains transfer across
    // engine resolutions.
    int inputWidth() const { return m_inputW; }
    int inputHeight() const { return m_inputH; }

    // Set the bytes-per-pixel of incoming frames (3 = RGB, 4 = BGRA). Call before
    // runInferenceWithCallback / captureFullGraphForShape so the preprocess kernel
    // and graph-cache key match the incoming pixel format.
    void setBytesPerPixel(int bpp) {
        if (bpp != 3 && bpp != 4) return;
        m_currentBytesPerPixel = bpp;
    }

    bool captureFullGraphForShape(int sourceWidth, int sourceHeight,
                                  int graphSlotCount,
                                  float confThreshold, int headClassId,
                                  uint32_t allowedClassMask, const AimConfig& aimConfig,
                                  float iouStickinessThreshold, float headYOffset, float bodyYOffset);
    bool isFullGraphReadyForShape(int sourceWidth, int sourceHeight,
                                  int graphSlotCount,
                                  float confThreshold, int headClassId,
                                  uint32_t allowedClassMask, const AimConfig& aimConfig,
                                  float iouStickinessThreshold, float headYOffset, float bodyYOffset) const;

    // Run inference with GPU callback - lowest latency option.
    // mappedDeviceData: optional pre-resolved device alias for pinnedData on
    // unified-memory (Tegra) platforms, avoiding a per-frame cudaHostGetDevicePointer().
    bool runInferenceWithCallback(void* pinnedData, int width, int height,
                                  float confThreshold, int headClassId,
                                  uint32_t allowedClassMask,
                                  const AimConfig& aimConfig,
                                  float iouStickinessThreshold,
                                  float headYOffset, float bodyYOffset,
                                  InferenceCallback callback, void* userData = nullptr,
                                  const void* mappedDeviceData = nullptr);

    int getCallbacksInFlight() const {
        return m_callbacksInFlight.load(std::memory_order_acquire);
    }

    // Shutdown handshake. cudaStreamSynchronize only proves the GPU is done; the
    // completion callback runs afterwards on the worker thread, and so does the
    // post-completion hook. Draining the stream and returning therefore let the
    // caller's callback state (tickets, context, condition variable) be destroyed
    // while the worker was still inside a callback that references it.
    // Call this before tearing any of that down: it refuses further submissions,
    // drains the stream, waits for every completion (callback AND hook) to finish,
    // and drops the hook. Idempotent; safe to call more than once.
    // Returns true only when the pipeline is provably idle. A false return means
    // the wait timed out and a callback may STILL be running against the caller's
    // state - so the caller must not destroy that state; see how simple_main
    // handles it.
    [[nodiscard]] bool quiesceCallbacks(int timeoutMs = 2000);

    // Gate the worker thread's SCHED_FIFO/SCHED_RR request. The thread used to
    // raise its own priority unconditionally, which made realtime_threads_enabled
    // = false a half-truth. Must be set before loadEngine() (which starts it).
    void setRealtimeEnabled(bool enabled) {
        if (m_loaded) return;
        m_realtimeEnabled = enabled;
    }

    // Invoked by the callback worker AFTER a completed frame's slot and the
    // in-flight counter have been released (see callbackWorkerLoop), so a
    // resubmit triggered from here observes an accurate free-slot count instead
    // of racing the still-busy completing slot. Lets the owner kick the next
    // queued frame straight from the completion thread with no main-loop hop.
    // Called at most once per completed frame - keep it non-blocking. Must be
    // set before the first runInferenceWithCallback() so no completion can race
    // the assignment, and cleared by quiesceCallbacks() at shutdown. Optional;
    // unset means no kick (main loop still drives).
    void setPostCompletionHook(std::function<void()> hook) {
        m_postCompletionHook = std::move(hook);
    }

    LaunchStats takeLaunchStats();

    // Per-stage timing (opt-in). Must be enabled before loadEngine().
    void setStageTimingEnabled(bool enabled) {
        if (m_loaded) return;
        m_stageTimingEnabled = enabled;
    }

    // Override the completion-callback worker's CPU core. >=0 pins to that core,
    // <0 leaves it unpinned. Must be set before loadEngine() (which starts the
    // worker). When unset, the worker keeps its default of pinning to last-1.
    static constexpr int kCallbackAffinityUnset = -1000;
    void setCallbackAffinity(int core) {
        if (m_loaded) return;
        m_callbackAffinityCore = core;
    }

    struct StageTimingStats {
        uint64_t samples = 0;
        // Completions whose stage events could not be timed. These are excluded
        // from the totals; a non-zero count means the breakdown below is based
        // on fewer frames than actually ran, which is worth seeing.
        uint64_t droppedSamples = 0;
        // Microsecond totals (host-side conversion of cudaEventElapsedTime millis)
        uint64_t h2dUsTotal = 0;
        uint64_t preprocessUsTotal = 0;
        uint64_t inferenceUsTotal = 0;
        uint64_t postprocessUsTotal = 0;
        uint64_t d2hUsTotal = 0;
        uint64_t h2dUsMax = 0;
        uint64_t preprocessUsMax = 0;
        uint64_t inferenceUsMax = 0;
        uint64_t postprocessUsMax = 0;
        uint64_t d2hUsMax = 0;
    };
    StageTimingStats takeStageTimingStats();

    cudaStream_t getStream() const { return m_stream; }

private:
    static constexpr int kMaxCallbacksInFlight = 4;
    static constexpr int kMaxGraphShapes = 3;  // LRU shape cache size

    class Logger : public nvinfer1::ILogger {
        void log(Severity severity, const char* msg) noexcept override;
    };

    Logger m_logger;
    nvinfer1::IRuntime* m_runtime = nullptr;
    nvinfer1::ICudaEngine* m_engine = nullptr;
    nvinfer1::IExecutionContext* m_context = nullptr;

    // GPU buffers
    void* m_d_rawInput = nullptr;    // Raw RGB HWC uint8 input (dGPU H2D staging)
    void* m_d_chwInput = nullptr;    // CHW float32 or float16 (preprocessed)
    void* m_d_output = nullptr;      // Model output (float32 or float16)
    cudaStream_t m_stream = nullptr;

    // --- Tegra/Orin zero-copy (unified memory) ---
    // On an integrated GPU that can map host memory, the pinned receive buffer is
    // read directly by the preprocess kernel and the result is written straight
    // into mapped pinned memory, eliminating the per-frame H2D and D2H copies.
    bool m_zeroCopy = false;
    // Device cell holding the preprocess source pointer. The preprocess kernel
    // reads *cell, so the graph bakes a STABLE cell address while the source can
    // change. dGPU: this shared cell always holds m_d_rawInput. Tegra: used only
    // by warmup; frames use the per-slot cells below.
    void** m_d_srcPtr = nullptr;
    // dGPU only: per-slot PINNED staging for the per-frame AimConfig H2D copy into
    // m_d_runtimeAimConfig. The copy is issued from the receive thread; a pageable
    // source makes cudaMemcpyAsync stage through a driver buffer and can
    // synchronize, and per-slot staging keeps a pending copy from being clobbered.
    AimConfig* m_h_aimConfigStage = nullptr;   // [kMaxCallbacksInFlight]
    // Tegra only: per-slot graph inputs in MAPPED pinned memory. Slot i's graph
    // bakes the device alias of slot i's cells, and the host refreshes them with
    // plain stores before launching slot i - no per-frame stream memcpy (measured
    // ~16us of submit CPU and ~15us of submit->completion saved at 240Hz). Race-
    // free because a slot is owned exclusively from its m_callbackSlotBusy CAS
    // until its completion callback ran, so no GPU work reads it while written.
    struct SlotInputs {
        const uint8_t* src;  // frame device pointer read by the preprocess
        AimConfig aim;       // movement parameters read by the postprocess
    };
    SlotInputs* m_h_slotInputs = nullptr;  // [kMaxCallbacksInFlight], host view
    SlotInputs* m_d_slotInputs = nullptr;  // device alias of the same memory
    // Cell device addresses that slot i's GPU work reads (per-slot on Tegra,
    // the shared cells on dGPU). Capture and launch must use the same ones.
    const uint8_t* const* srcCellFor(int slot) const;
    const AimConfig* aimCellFor(int slot) const;
    // Tegra: device-side alias of each pinned result buffer (cudaHostGetDevicePointer).
    std::array<InferenceResult*, kMaxCallbacksInFlight> m_d_resultMapped{};
    // Resolve the device pointer for a mapped pinned host buffer. Not cached -
    // UDPCapture may free/replace its mapped pool and a reused host address could
    // otherwise return a freed alias. Returns nullptr if not device-mappable.
    const uint8_t* pinnedDevicePtr(void* hostPtr);

    // GPU fused pipeline buffers
    Detection* m_d_selectedTarget = nullptr;  // Persistent selected target for IoU stickiness
    AimState* m_d_aimState = nullptr;         // Persistent movement state on GPU
    AimConfig* m_d_runtimeAimConfig = nullptr; // Runtime movement parameters read by graph kernels

    // Result buffers (per callback slot for both standard and graph paths)
    std::array<InferenceResult*, kMaxCallbacksInFlight> m_d_inferenceResult{};
    std::array<InferenceResult*, kMaxCallbacksInFlight> m_h_inferenceResultPinned{};

    // Pinned host memory for fast transfers
    uint8_t* m_h_rawPinned = nullptr;

    // Multi-shape CUDA Graph cache. One bucket per (sourceW, sourceH) pair.
    // Each bucket holds one graph per result slot so multiple frames can be
    // in flight on the stream without aliasing result buffers. The graphs run
    // shared device buffers; only H2D length + kernel-arg-baked shape differ.
    struct GraphShapeBucket {
        int sourceW = 0;
        int sourceH = 0;
        int bpp = 3;        // bytes per pixel captured with this bucket (3=RGB, 4=BGRA)
        bool used = false;
        uint64_t lastUseTick = 0;
        int slotCount = 0;
        std::array<cudaGraph_t, kMaxCallbacksInFlight> graphs{};
        std::array<cudaGraphExec_t, kMaxCallbacksInFlight> graphExecs{};
        std::array<cudaGraphNode_t, kMaxCallbacksInFlight> h2dNodes{};
        std::array<size_t, kMaxCallbacksInFlight> rawSizes{};
    };
    std::array<GraphShapeBucket, kMaxGraphShapes> m_shapeBuckets{};
    uint64_t m_graphUseTickCounter = 0;

    // Per-stage CUDA events for timing diagnostics. One event quintuple per
    // result slot - graphs record into these as graph-event nodes. Events
    // are timing-enabled only when m_stageTimingEnabled is true at load time.
    bool m_stageTimingEnabled = false;
    std::array<cudaEvent_t, kMaxCallbacksInFlight> m_stageEvtStart{};
    std::array<cudaEvent_t, kMaxCallbacksInFlight> m_stageEvtPostH2D{};
    std::array<cudaEvent_t, kMaxCallbacksInFlight> m_stageEvtPostPreprocess{};
    std::array<cudaEvent_t, kMaxCallbacksInFlight> m_stageEvtPostInference{};
    std::array<cudaEvent_t, kMaxCallbacksInFlight> m_stageEvtPostPostprocess{};
    std::array<cudaEvent_t, kMaxCallbacksInFlight> m_stageEvtEnd{};
    std::array<std::atomic<bool>, kMaxCallbacksInFlight> m_stageEvtValid{};
    std::atomic<uint64_t> m_stageSamples{0};
    std::atomic<uint64_t> m_stageDroppedSamples{0};
    std::atomic<uint64_t> m_stageH2DUsTotal{0};
    std::atomic<uint64_t> m_stagePreprocessUsTotal{0};
    std::atomic<uint64_t> m_stageInferenceUsTotal{0};
    std::atomic<uint64_t> m_stagePostprocessUsTotal{0};
    std::atomic<uint64_t> m_stageD2HUsTotal{0};
    std::atomic<uint64_t> m_stageH2DUsMax{0};
    std::atomic<uint64_t> m_stagePreprocessUsMax{0};
    std::atomic<uint64_t> m_stageInferenceUsMax{0};
    std::atomic<uint64_t> m_stagePostprocessUsMax{0};
    std::atomic<uint64_t> m_stageD2HUsMax{0};

    int m_inputH = 320;         // Model input height (target)
    int m_inputW = 320;         // Model input width (target)
    size_t m_rawInputCapacityBytes = 0; // Allocated raw-input capacity on device
    float m_crosshairX = 160.0f;
    float m_crosshairY = 160.0f;
    int m_numBoxes = 2100;
    int m_numClasses = 2;
    bool m_loaded = false;
    int m_currentBytesPerPixel = 3;  // 3 = RGB, 4 = BGRA (see setBytesPerPixel)
    bool m_inputFP16 = false;   // Input tensor is FP16
    bool m_outputFP16 = false;  // Output tensor is FP16
    bool m_tensorAddressesBound = false;  // TRT10 static tensor addresses bound once
    bool m_realtimeEnabled = true;        // see setRealtimeEnabled()
    // True only between cudaStreamBeginCapture and cudaStreamEndCapture. Stage
    // timing events must be recorded with cudaEventRecordExternal inside a
    // capture, or they become plain capture-dependency nodes that never record a
    // timestamp at replay - which is what made every stage read back as 0.
    bool m_capturingGraph = false;

    // Cached graph parameters
    float m_cachedConfThreshold = 0.35f;
    int m_cachedHeadClassId = 1;
    uint32_t m_cachedAllowedClassMask = 0xFFFFFFFF;
    AimConfig m_enqueuedRuntimeAimConfig;
    bool m_hasEnqueuedRuntimeAimConfig = false;
    float m_cachedIouThreshold = 0.3f;
    float m_cachedHeadYOffset = 1.0f;
    float m_cachedBodyYOffset = 0.15f;

    std::array<CallbackData, kMaxCallbacksInFlight> m_callbackDataSlots{};
    std::array<std::atomic<bool>, kMaxCallbacksInFlight> m_callbackSlotBusy{};
    std::array<cudaEvent_t, kMaxCallbacksInFlight> m_callbackEvents{};
    // Completion order. The worker used to scan the slot array and take the
    // LOWEST pending index, which is submission order only by accident: with two
    // frames in flight, A in slot 0 completing and its hook submitting C back
    // into slot 0 made the worker wait on C before B, so the mouse saw A, C, B
    // while the GPU computed A, B, C. This FIFO carries the actual submission
    // order; one stream means waiting on the oldest event is also the cheapest.
    std::array<int, kMaxCallbacksInFlight> m_pendingSlots{};
    int m_pendingHead = 0;
    int m_pendingCount = 0;
    std::atomic<int> m_callbacksInFlight{0};
    // Counts a completion from the moment the worker dequeues it until after the
    // post-completion hook has returned. quiesceCallbacks() waits on this as well
    // as on m_callbacksInFlight: the in-flight counter is released BEFORE the
    // hook runs, so it alone would let shutdown race the hook.
    std::atomic<int> m_completionsRunning{0};
    // Cleared by quiesceCallbacks(); checked by runInferenceWithCallback().
    std::atomic<bool> m_acceptSubmissions{true};
    std::atomic<uint64_t> m_graphLaunchCount{0};
    std::atomic<uint64_t> m_standardLaunchCount{0};
    std::atomic<uint64_t> m_graphFallbackCount{0};
    uint32_t m_callbackSlotCursor = 0;
    std::atomic<bool> m_callbackWorkerRunning{false};
    int m_callbackAffinityCore = kCallbackAffinityUnset;  // see setCallbackAffinity()
    std::thread m_callbackWorkerThread;
    std::condition_variable m_callbackWorkerCv;
    std::mutex m_callbackWorkerMutex;
    // Optional kick invoked by the worker after slot/in-flight teardown; see
    // setPostCompletionHook(). Read only on the worker thread after a completion.
    std::function<void()> m_postCompletionHook;

    void callbackWorkerLoop();
    void destroyFullGraphs();              // Destroys every shape bucket
    void destroyBucket(GraphShapeBucket& bucket);
    void releaseAllResources();            // Frees everything loadEngine allocated
    // Validates that the engine matches the layout this pipeline hard-codes
    // (1x3xHxW linear FP32/FP16 in, 1x(4+C)xN linear FP32/FP16 out) instead of
    // assuming it and sizing buffers from the assumption.
    bool validateEngineContract(const nvinfer1::Dims& inputDims,
                                const nvinfer1::Dims& outputDims,
                                nvinfer1::DataType inputType,
                                nvinfer1::DataType outputType);
    void recordStageEvent(cudaEvent_t evt);
    bool uploadRuntimeAimConfig(const AimConfig& aimConfig, int stageSlot,
                                bool force = false);
    // True only when non-shape params match the cached set.
    bool nonShapeParamsMatch(float confThreshold, int headClassId,
                             uint32_t allowedClassMask, const AimConfig& aimConfig,
                             float iouStickinessThreshold, float headYOffset,
                             float bodyYOffset) const;
    int findBucketIndex(int sourceWidth, int sourceHeight) const;
    int pickBucketForCapture(int sourceWidth, int sourceHeight);
    void touchBucket(int bucketIndex);
    bool ensureRawInputCapacity(size_t requiredBytes);
    void recordStageTimings(int slotIndex);

    // Execute full fused pipeline (H2D + preprocess + inference + postprocess + D2H)
    bool executeFusedPipeline(void* rawInput, int width, int height,
                              float confThreshold, int headClassId,
                              uint32_t allowedClassMask, const AimConfig& aimConfig,
                              float iouThreshold, float headYOffset, float bodyYOffset,
                              int resultSlot, const void* mappedDeviceData = nullptr);

    // Execute pipeline without H2D transfer (for CUDA Graph - H2D is done separately)
    bool executeFusedPipelinePostH2D(int width, int height,
                                     float confThreshold, int headClassId,
                                     uint32_t allowedClassMask, const AimConfig& aimConfig,
                                     float iouThreshold, float headYOffset, float bodyYOffset,
                                     int resultSlot);

    // Input size helper (3 = RGB, 4 = BGRA)
    int inputBytesPerPixel() const { return m_currentBytesPerPixel; }
};

} // namespace gpa
