// Simple aimbot - clean implementation
// UDP capture + TensorRT inference + Mouse control via Makcu
// Features: Full GPU pipeline (inference + postprocess + nonlinear P)
// GPU Callback API for lowest latency (no cudaStreamSync wait)
// Minimal CPU usage - frame receive on CPU, inference/postprocess/movement on GPU

// --- Standard library (only what simple_main.cpp itself uses) ---
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <ctime>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>

// --- Project headers ---
#include "needaimbot/cuda/simple_inference.h"
#include "needaimbot/cuda/simple_postprocess.h"
#include "needaimbot/capture/udp_capture.h"
#include "needaimbot/mouse/MakcuConnection.h"
#include "needaimbot/mouse/controller.h"
#include "needaimbot/mouse/pd_controller.hpp"
// Recoil learning is disabled (2026-12-27). Sprays seen in matches mix several guns
// and the hand, so what it learned explained 0-2% of the next spray, replays
// scored the same without it, and with no target in sight it kept pulling the view
// down by the pattern of the last gun, too far after changing guns. To bring it back,
// uncomment every part marked "recoil learning" here, in pd_controller.hpp,
// stats_reporter.hpp and tools/profile_store.py.
// #include "needaimbot/mouse/recoil_learner.hpp"
#include "needaimbot/mouse/gun_recoil.hpp"  // measured per gun, replaces the learning
#include "needaimbot/mouse/reticle_tracker.hpp"
#include "needaimbot/app/live_control.hpp"
// #include "needaimbot/mouse/recoil_store.hpp"  // recoil learning
#include "needaimbot/mouse/sens_tracker.hpp"
#include "needaimbot/app/engine_locator.hpp"
#include "needaimbot/app/runtime_options.hpp"
#include "needaimbot/app/config.hpp"
#include "needaimbot/app/pipeline_metrics.hpp"
#include "needaimbot/app/run_modes.hpp"
#include "needaimbot/app/perf_report.hpp"
#include "needaimbot/app/runtime_diagnostics.hpp"
#include "needaimbot/app/frame_rate_estimator.hpp"
#include "needaimbot/app/stats_reporter.hpp"
#include "needaimbot/app/aim_frame_collector.hpp"
#include "needaimbot/capture/debug_frame_dump.hpp"

// Forward declaration
struct CallbackContext;


// GPU Callback Handler
// This callback runs from the completion worker when GPU inference finishes.
// It only decides *whether* to move (aiming active + target present) and then
// hands the raw (dx, dy) off to the controller, which owns everything about
// *how* the move actually reaches the mouse (see needaimbot/mouse/controller.h).
//
// OPTIMIZATION: Cached config values eliminate pointer indirection in hot path.
// All frequently accessed values are copied to the context struct at init time.


struct CallbackContext {
    // Hardware/collaborator references (only things we can't cache)
    MakcuConnection* makcu;
    UDPCapture* udpCapture;
    controller::MouseController* controller = nullptr;

    // Cached config values (lock-free, no pointer chasing)
    bool forceAimOn = false;
    bool perfStatsEnabled = false;

    // Optional aim-active frame collector (nullptr = off). Not owned; lives in main().
    AimFrameCollector* aimCollector = nullptr;

    // // Recoil feed-forward (nullptr = off). Not owned; lives in main(). Only the
    // // completion worker steps it.
    // RecoilLearner* recoil = nullptr;

    // Measured recoil of the chosen gun (nullptr = off). Not owned; lives in main().
    GunRecoil* gun = nullptr;

    // Real sensitivity against the measured one (nullptr = off). Same ownership.
    SensTracker* sens = nullptr;

    void initFromConfig(const Config& cfg) {
        forceAimOn = cfg.forceAimOn;
        perfStatsEnabled = cfg.perfStatsEnabled;
    }
};

struct CallbackTicket {
    CallbackContext* ctx = nullptr;
    int bufferIndex = -1;
    const void* pinnedRgbData = nullptr;
    unsigned int width = 0;
    unsigned int height = 0;
    uint8_t bytesPerPixel = 4;
    uint8_t pixelFormat = UDP_PIXEL_FORMAT_BGRA;
    bool aimingAtSubmit = false;
    bool followingAtSubmit = true;   // false: targets are ignored (--no-aim)
    uint8_t buttonMaskAtSubmit = 0;
    float pxPerCount = 1.0f;         // sensitivity this frame's move was computed with
    float measuredPxPerCount = 1.0f; // the same without SensTracker's factor
    Clock::time_point submitTime{};
    uint64_t captureUnixMicros = 0;  // game-PC capture wall time, for E2E latency
    std::atomic<bool> busy{false};
};

// GPU callback handler - called immediately when inference completes
// OPTIMIZED: Uses cached config values, no pointer indirection
void inferenceCallback(const gpa::InferenceResult& result, void* userData) {
    auto* ticket = static_cast<CallbackTicket*>(userData);
    if (!ticket || !ticket->ctx) {
        return;
    }

    CallbackContext* ctx = ticket->ctx;
    if (ctx->perfStatsEnabled && ticket->submitTime.time_since_epoch().count() != 0) {
        const int64_t latencyUs = elapsedUs(ticket->submitTime, Clock::now());
        g_callbackLatencySamples.fetch_add(1, std::memory_order_relaxed);
        g_callbackLatencyTotalUs.fetch_add(latencyUs, std::memory_order_relaxed);
        atomicMax(g_callbackLatencyMaxUs, latencyUs);
        g_callbackLatencyHist.record(latencyUs);
    }
    // Capture->inference-complete end-to-end latency (excludes mouse actuation).
    // The game-PC capture time is on the game clock, so add the measured clock
    // offset (game - inference) to map our completion time onto the same clock.
    // Skipped until the first ping/pong round trip has produced an offset.
    if (ctx->perfStatsEnabled && ticket->captureUnixMicros != 0 && ctx->udpCapture) {
        bool offsetValid = false;
        const int64_t offset = ctx->udpCapture->GetClockOffsetMicros(&offsetValid);
        if (offsetValid) {
            const int64_t e2eUs =
                (nowUnixMicros() + offset) - static_cast<int64_t>(ticket->captureUnixMicros);
            // Residual out-of-range means the offset estimate is still settling
            // or a transient; drop so it doesn't poison the stats.
            if (e2eUs >= 0 && e2eUs < 1000000) {
                g_e2eLatencySamples.fetch_add(1, std::memory_order_relaxed);
                g_e2eLatencyTotalUs.fetch_add(e2eUs, std::memory_order_relaxed);
                atomicMax(g_e2eLatencyMaxUs, e2eUs);
                g_e2eLatencyHist.record(e2eUs);
            }
        }
    }

    // Releasing the frame buffer and the ticket is the callback's only
    // non-optional job: the pipeline runs one frame in flight, so a path that
    // returns without doing it stalls submission permanently. A scope guard makes
    // that structural instead of relying on every branch remembering to call it -
    // including the branches that throw.
    struct TicketReleaser {
        CallbackTicket* ticket;
        CallbackContext* ctx;
        ~TicketReleaser() {
            const int completedBuffer = ticket->bufferIndex;
            if (completedBuffer >= 0 && ctx->udpCapture) {
                ctx->udpCapture->ReleaseFrame(completedBuffer);
            }
            ticket->bufferIndex = -1;
            ticket->pinnedRgbData = nullptr;
            ticket->width = 0;
            ticket->height = 0;
            ticket->aimingAtSubmit = false;
            ticket->submitTime = Clock::time_point{};
            ticket->captureUnixMicros = 0;
            ticket->busy.store(false, std::memory_order_release);
            // The next-frame kick is NOT done here, and nothing here wakes the
            // main loop either: at this point the worker has not yet released
            // this frame's inference slot / in-flight counter (that happens after
            // this callback returns), so a submit started now - from this thread
            // or from a woken main thread - would pass the ticket check, consume
            // the newest frame, have runInferenceWithCallback refuse it at max
            // in-flight, and drop it. The kick is driven by SimpleInference's
            // post-completion hook, which runs after that teardown; the main
            // loop's 1ms tick is only the fallback.
        }
    } ticketReleaser{ticket, ctx};

    // Count every completed inference callback (target/no-target)
    g_frameCount.fetch_add(1, std::memory_order_relaxed);

    // Whether this frame's move is emitted is decided ONCE, at submit time, and
    // carried through the GPU controller - which recorded it in the in-flight
    // ring on exactly that basis. Re-deciding here from the live aim key would
    // let the two disagree whenever the key moved while the frame was in flight:
    // the ring would hold a move that was never sent, and the dead-time
    // compensation would then subtract motion that never happened.
    const bool emitMove = (result.outputEnabled != 0);

    const bool controllerMoves = emitMove && result.hasTarget;
    // recoil learning:
    // int recoilDy = 0;
    // if (ctx->recoil) {
        // RecoilLearner::Frame f;
        // f.captureUs = ticket->captureUnixMicros != 0
            // ? static_cast<int64_t>(ticket->captureUnixMicros)
            // : std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
        // f.aiming = ticket->aimingAtSubmit;
        // f.firing = controller::maskShooting(ticket->buttonMaskAtSubmit);
        // f.ads = controller::maskAds(ticket->buttonMaskAtSubmit);
        // f.hasTarget = result.hasTarget != 0;
        // f.classId = result.targetClassId;
        // f.centerX = 0.5f * (result.targetX1 + result.targetX2) * result.movementScaleX;
        // f.top = result.targetY1 * result.movementScaleY;
        // f.bottom = result.targetY2 * result.movementScaleY;
        // f.viewHeight = static_cast<float>(ticket->height);
        // f.controllerDy = controllerMoves ? result.movement.dy : 0;
        // f.pxPerCount = ticket->pxPerCount;
        // recoilDy = ctx->recoil->step(f);
    // }

    GunRecoil::Move gunMove;
    if (ctx->gun) {
        GunRecoil::Frame f;
        f.captureUs = ticket->captureUnixMicros != 0
            ? static_cast<int64_t>(ticket->captureUnixMicros)
            : std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
        f.aiming = ticket->aimingAtSubmit;
        f.firing = controller::maskShooting(ticket->buttonMaskAtSubmit);
        f.ads = controller::maskAds(ticket->buttonMaskAtSubmit);
        f.hasTarget = ticket->followingAtSubmit && result.hasTarget != 0;
        f.pxPerCount = ticket->pxPerCount;
        gunMove = ctx->gun->step(f);
    }

    if (ctx->sens && ticket->captureUnixMicros != 0) {
        const float right = static_cast<float>(ticket->width), bottom = static_cast<float>(ticket->height);
        const float x1 = result.targetX1 * result.movementScaleX, x2 = result.targetX2 * result.movementScaleX;
        const float y1 = result.targetY1 * result.movementScaleY, y2 = result.targetY2 * result.movementScaleY;
        SensTracker::Frame f;
        f.captureUs = static_cast<int64_t>(ticket->captureUnixMicros);
        // The centre of a box cut off by the edge does not move with the target.
        f.valid = controllerMoves && x1 > 1.0f && y1 > 1.0f && x2 < right - 1.0f && y2 < bottom - 1.0f;
        f.ads = controller::maskAds(ticket->buttonMaskAtSubmit);
        f.firing = controller::maskShooting(ticket->buttonMaskAtSubmit);
        f.classId = result.targetClassId;
        f.x = 0.5f * (x1 + x2);
        f.y = 0.5f * (y1 + y2);
        f.dx = controllerMoves ? result.movement.dx : 0;
        f.dy = (controllerMoves ? result.movement.dy : 0) /* + recoilDy */;
        f.measuredPx = ticket->measuredPxPerCount;
        ctx->sens->step(f);
    }

    if (controllerMoves) {
        // Inference is done - hand the result off to the controller, which
        // decides how to turn it into physical mouse motion. (The static shoot-
        // offset aim-shift lives in the GPU controller's error term, not here.)
        ctx->controller->submitAimMovement(result.movement.dx, result.movement.dy /* + recoilDy */);
    } else if (gunMove.dx != 0 || gunMove.dy != 0) {
        ctx->controller->submitAimMovement(gunMove.dx, gunMove.dy);
    }
    // recoil learning:
    // else if (recoilDy != 0) {
    //     // The target was missed for a frame or two mid-spray; the gun still kicks.
    //     ctx->controller->submitAimMovement(0, recoilDy);
    // }

    // Optional aim-active frame collection: runs strictly AFTER submitAimMovement()
    // so zero latency is added to mouse actuation. Uses aimingAtSubmit (not emitMove)
    // because GPU postprocess resets outputEnabled=0 when hasTarget==0; gating on
    // aimingAtSubmit ensures pure missed-detection frames are captured too.
    if (ticket->aimingAtSubmit && ctx->aimCollector && ticket->bufferIndex >= 0) {
        if (ctx->aimCollector->tryHandOff(ticket->bufferIndex, ticket->pinnedRgbData,
                                          ticket->width, ticket->height,
                                          ticket->bytesPerPixel, ticket->pixelFormat,
                                          result, ticket->captureUnixMicros,
                                          ticket->buttonMaskAtSubmit,
                                          controllerMoves ? result.movement.dx : gunMove.dx,
                                          (controllerMoves ? result.movement.dy : gunMove.dy) /* + recoilDy */)) {
            ticket->bufferIndex = -1;  // AimFrameCollector now owns ReleaseFrame()
        }
    }
}

int main(int argc, char* argv[]) {
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);
    std::signal(SIGHUP, signalHandler);  // terminal closed: still shut down cleanly

    std::cout << "=== Simple Aimbot (Full GPU Pipeline) ===" << std::endl;

    RuntimeOptions runtimeOptions;
    if (!parseRuntimeOptions(argc, argv, runtimeOptions)) {
        return 1;
    }
    if (runtimeOptions.helpRequested) {
        return 0;
    }

    // Load config
    Config cfg;
    const std::filesystem::path exePath = engine_locator::currentExecutablePath(argv[0]);
    const std::filesystem::path exeDir =
        exePath.has_parent_path() ? exePath.parent_path() : std::filesystem::current_path();
    const auto repoRoot = engine_locator::findRepoRoot(exeDir);
    std::filesystem::path configPath;
    if (runtimeOptions.hasConfigPath) {
        configPath = runtimeOptions.configPath;
    } else {
        configPath = engine_locator::chooseConfigPath(exeDir);
    }

    configPath = engine_locator::safeAbsolute(configPath);
    const std::string configPathStr = configPath.lexically_normal().string();
    bool configDirty = false;

    if (cfg.load(configPathStr)) {
        std::cout << "[Config] Loaded from " << configPathStr << std::endl;
    } else if (std::filesystem::exists(configPath)) {
        // Do not fall through to defaults: that would overwrite the file, and the
        // tuning and game profiles in it, because of one typo.
        std::cerr << "[Config] Cannot use " << configPathStr
                  << " - fix it and start again (file left unchanged)" << std::endl;
        return 1;
    } else {
        std::cout << "[Config] Using defaults; will save to " << configPathStr << std::endl;
        configDirty = true;
    }

    if (runtimeOptions.buttonTest) {
        return runButtonTest(cfg);
    }

    if (runtimeOptions.collectCalib) {
        return runCollectCalib(cfg, runtimeOptions);
    }

    if (!runtimeOptions.measureSensPath.empty()) {
        return runMeasureSens(cfg, runtimeOptions.measureSensPath);
    }

    const std::string requestedEnginePath = cfg.enginePath;
    auto resolvedEnginePath = engine_locator::resolveEnginePath(cfg.enginePath, configPath, exeDir, repoRoot);
    if (!resolvedEnginePath) {
        std::cerr << "[Config] Engine not found: " << requestedEnginePath << std::endl;
        std::cerr << "[Config] Set engine_path to an existing .engine file in "
                  << configPathStr << std::endl;
        return 1;
    }
    cfg.enginePath = resolvedEnginePath->lexically_normal().string();
    if (cfg.enginePath != requestedEnginePath) {
        std::cout << "[Config] Engine resolved: " << requestedEnginePath
                  << " -> " << cfg.enginePath << std::endl;
        // With a profile active the values in memory are common + profile; saving
        // them would write one game's settings into the common ones.
        if (cfg.activeProfile.empty()) configDirty = true;
    }

    if (configDirty) {
        if (cfg.save(configPathStr)) {
            std::cout << "[Config] Saved normalized config to " << configPathStr << std::endl;
        } else {
            std::cerr << "[Config] Warning: failed to save " << configPathStr << std::endl;
        }
    }

    if (runtimeOptions.noAim) {
        std::cout << "[Config] --no-aim: targets are ignored, only the gun recoil is cancelled" << std::endl;
    }

    DebugFrameDumper debugFrameDumper;
    if (runtimeOptions.debugFrameDump) {
        std::filesystem::path debugDir;
        if (runtimeOptions.hasDebugDir) {
            debugDir = runtimeOptions.debugDir;
        } else if (repoRoot) {
            debugDir = *repoRoot / "inference_pc" / "debug";
        } else {
            debugDir = configPath.parent_path() / "debug";
        }
        debugFrameDumper.enabled = true;
        debugFrameDumper.outputPath = engine_locator::safeAbsolute(debugDir / "received_frame.bmp").lexically_normal();
        debugFrameDumper.nextCaptureTime = Clock::now();
        debugFrameDumper.shootOffsetX = cfg.shootOffsetX;
        debugFrameDumper.shootOffsetY = cfg.shootOffsetY;
        std::cout << "[Debug] Frame dump: ON -> "
                  << debugFrameDumper.outputPath.string()
                  << " (1 Hz, overwrite)" << std::endl;
    }

    cfg.print();
    {
        // The main thread's result speaks for every pipeline thread (same
        // credentials), so report it once instead of each failing silently.
        bool rtGranted = false;
        int rtError = 0;
        if (cfg.realtimeThreadsEnabled) {
            rtGranted = applyRealtimeHint("simple-main", 4, &rtError);
        }
        reportRealtimeStatus(cfg.realtimeThreadsEnabled, rtGranted, rtError);
    }
    if (cfg.cpuAffinityEnabled) {
        pinThreadToCore(cfg.affinityCoreMain);
    }

    // 1. Load TensorRT engine
    gpa::SimpleInference inference;
    inference.setStageTimingEnabled(cfg.stageTimingEnabled);
    inference.setRealtimeEnabled(cfg.realtimeThreadsEnabled);
    if (cfg.cpuAffinityEnabled) {
        inference.setCallbackAffinity(cfg.affinityCoreCallback);
    }
    if (!inference.loadEngine(cfg.enginePath)) {
        std::cerr << "[Simple] Failed to load engine" << std::endl;
        return 1;
    }

    // 2. Initialize Makcu connection
    MakcuConnection makcu(cfg.makcuPort, cfg.makcuBaudrate, cfg.realtimeThreadsEnabled);
    if (!makcu.isOpen()) {
        std::cerr << "[Simple] Failed to open Makcu at " << cfg.makcuPort
                  << " (baudrate: " << cfg.makcuBaudrate << ")" << std::endl;
        return 1;
    }
    std::cout << "[Simple] Makcu connected at " << cfg.makcuBaudrate << " baud"
              << " (move encoding: ASCII km.move)"
              << std::endl;

    // 3. Initialize UDP capture
    UDPCapture udpCapture;
    if (cfg.cpuAffinityEnabled) {
        udpCapture.SetReceiveAffinity(cfg.affinityCoreReceive);
    }
    udpCapture.SetBusySpin(cfg.udpBusySpin);
    udpCapture.SetRealtimeEnabled(cfg.realtimeThreadsEnabled);
    if (cfg.udpBusySpin) {
        std::cout << "[Simple] UDP busy-spin receive: ON (recv core pinned at 100%)"
                  << std::endl;
    }
    if (!udpCapture.Initialize(cfg.udpPort)) {
        std::cerr << "[Simple] Failed to initialize UDP capture" << std::endl;
        return 1;
    }
    // StartCapture() (spins up the receive thread) is deferred until the frame-
    // ready callback below is registered - the callback must be set before the
    // receive thread can observe a completed frame.

    // 4. State - all GPU now, minimal CPU state
    gpa::AimConfig rightGpuAimConfig = cfg.pd.rightGpuConfig();
    gpa::AimConfig thumbGpuAimConfig = cfg.pd.thumbGpuConfig();
    auto selectGpuAimConfig = [&](uint8_t buttonMask) -> const gpa::AimConfig& {
        return controller::maskThumbAiming(buttonMask) ? thumbGpuAimConfig : rightGpuAimConfig;
    };
    const uint32_t allowedClassMask = cfg.getAllowedClassMask();

    // Movement controller: owns the move queue and sender thread.
    // main only ever hands it inference results.
    controller::MouseController movementController;
    controller::Settings controllerSettings;
    controllerSettings.forceAimOn = cfg.forceAimOn;
    controllerSettings.directAimMoveInCallback =
        cfg.directAimMoveInCallback && cfg.mouseMinIntervalMs <= 0;
    controllerSettings.mouseMinIntervalMs = cfg.mouseMinIntervalMs;
    // shoot-offset is applied as a GPU-side aim-reference shift (fed per-frame
    // via frameAimConfig), not through the controller - see the callback above.
    movementController.configure(makcu, controllerSettings);
    movementController.start([&]() {
        if (cfg.realtimeThreadsEnabled) {
            applyRealtimeHint("move-sender", 2);
        }
        if (cfg.cpuAffinityEnabled) {
            pinThreadToCore(cfg.affinityCoreSender);
        }
    });

    // Setup callback context with cached config values
    CallbackContext callbackCtx;
    callbackCtx.makcu = &makcu;
    callbackCtx.udpCapture = &udpCapture;
    callbackCtx.controller = &movementController;
    callbackCtx.initFromConfig(cfg);  // Cache config values (lock-free)

    std::unique_ptr<SensTracker> sensTracker;
    if (cfg.pd.sensAdaptActive()) {
        sensTracker = std::make_unique<SensTracker>();
        callbackCtx.sens = sensTracker.get();
    }
    std::unique_ptr<ReticleTracker> reticleTracker;  // used by the submit path only, under submitMutex
    if (cfg.shootOffsetAuto) reticleTracker = std::make_unique<ReticleTracker>(cfg.shootOffsetAutoDelayMs);
    std::unique_ptr<GunRecoil> gunRecoil;
    if (repoRoot && cfg.pd.sens_measured) {
        const std::string name = cfg.activeProfile.empty() ? "default" : cfg.activeProfile;
        gunRecoil = std::make_unique<GunRecoil>(*repoRoot / "guns" / (name + ".json"));
        callbackCtx.gun = gunRecoil.get();
    }
    // recoil learning:
    // std::unique_ptr<RecoilLearner> recoilLearner;
    // std::filesystem::path recoilPath;
    // if (cfg.pd.recoilLearnActive()) {
        // recoilLearner = std::make_unique<RecoilLearner>();
        // callbackCtx.recoil = recoilLearner.get();
        // recoilPath = recoil_store::pathFor(configPath, cfg.activeProfile);
        // switch (recoil_store::load(recoilPath, *recoilLearner)) {
            // case recoil_store::LoadResult::Loaded:
                // std::cout << "[Recoil] Loaded " << recoilLearner->summary().patterns << " pattern(s) from "
                          // << recoilPath.string() << std::endl;
                // break;
            // case recoil_store::LoadResult::Rejected:
                // std::cerr << "[Recoil] " << recoilPath.string()
                          // << " is damaged or from another version - starting empty" << std::endl;
                // break;
            // case recoil_store::LoadResult::None:
                // break;
        // }
    // }

    // Optional aim-active frame collector (--collect-aim). Declared after
    // udpCapture so its destructor also stops before pinned buffers are freed.
    AimFrameCollector aimCollector;
    callbackCtx.aimCollector = &aimCollector;
    auto startCollecting = [&](bool record, int maxFrames, int intervalMs) {
        std::filesystem::path collectDir;
        if (runtimeOptions.hasCollectAimDir) {
            collectDir = runtimeOptions.collectAimDir;
        } else if (record && repoRoot) {
            // One new folder per recording: frames of different ones must not be joined up.
            char stamp[32] = "run";
            const std::time_t now = std::time(nullptr);
            std::tm local{};
            if (localtime_r(&now, &local)) std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &local);
            collectDir = *repoRoot / "inference_pc" / "datasets" / "record" /
                         (cfg.activeProfile.empty() ? "default" : cfg.activeProfile) / stamp;
        } else if (repoRoot) {
            collectDir = *repoRoot / "inference_pc" / "datasets" / "aim_frames";
        } else {
            collectDir = configPath.parent_path() / "datasets" / "aim_frames";
        }
        collectDir = engine_locator::safeAbsolute(collectDir).lexically_normal();
        aimCollector.start(collectDir, &udpCapture, inference.inputWidth(), inference.inputHeight(),
                           maxFrames, intervalMs);
    };
    if (runtimeOptions.collectAim) {
        startCollecting(runtimeOptions.recordAim, runtimeOptions.collectAimMaxFrames,
                        runtimeOptions.collectAimIntervalMs);
    }

    // Aim and recording can be switched from the menu while running.
    LiveControl liveControl(runtimeOptions.controlFile);
    std::atomic<bool> followTargets{!runtimeOptions.noAim};  // read by the submit path
    std::string shownControl;
    auto applyLiveControl = [&]() {
        if (const auto want = liveControl.changed()) {
            followTargets.store(want->aim, std::memory_order_relaxed);
            if (want->record && !aimCollector.recording()) {
                startCollecting(true, RuntimeOptions::kRecordMaxFrames, 0);
            } else if (!want->record && aimCollector.recording()) {
                aimCollector.stop();
            }
        }
        // What is really on: recording may also have failed or stopped by itself.
        const std::string now = std::string("aim:") + (followTargets.load(std::memory_order_relaxed) ? "on" : "off") +
                                " record:" + (aimCollector.recording() ? "on" : "off");
        if (now != shownControl) std::cout << "\n[Control] " << now << std::endl;
        shownControl = now;
    };
    applyLiveControl();

    constexpr size_t kCallbackTicketCount = 4;
    std::array<CallbackTicket, kCallbackTicketCount> callbackTickets{};
    for (auto& ticket : callbackTickets) {
        ticket.ctx = &callbackCtx;
        ticket.bufferIndex = -1;
        ticket.busy.store(false, std::memory_order_relaxed);
    }
    size_t callbackTicketCursor = 0;
    auto acquireCallbackTicket = [&]() -> CallbackTicket* {
        for (size_t attempt = 0; attempt < callbackTickets.size(); ++attempt) {
            const size_t idx = (callbackTicketCursor + attempt) % callbackTickets.size();
            bool expected = false;
            if (callbackTickets[idx].busy.compare_exchange_strong(
                    expected, true, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                callbackTickets[idx].bufferIndex = -1;
                callbackTicketCursor = (idx + 1) % callbackTickets.size();
                return &callbackTickets[idx];
            }
        }
        return nullptr;
    };
    auto busyCallbackTicketCount = [&]() {
        int busyCount = 0;
        for (const auto& ticket : callbackTickets) {
            if (ticket.busy.load(std::memory_order_acquire)) {
                ++busyCount;
            }
        }
        return busyCount;
    };
    const int maxPipelineInFlight = std::clamp(cfg.maxInFlightFrames, 1, 4);
    const uint32_t frameCreditDepth = static_cast<uint32_t>(std::clamp(cfg.frameCreditDepth, 1, 4));
    const int idleGraphPrecaptureIntervalMs = std::clamp(cfg.idleGraphPrecaptureIntervalMs, 20, 1000);

    // The first stat window opens here (StatsReporter is built further down,
    // once the perf log exists), so startup work below counts towards it.
    const auto statsWindowStart = std::chrono::steady_clock::now();

    std::cout << "[Simple] Full GPU pipeline: ENABLED (inference + decode + target + nonlinear P)" << std::endl;
    std::cout << "[Simple] GPU Callback API: ENABLED (lowest latency, no sync wait)" << std::endl;
    std::cout << "[Simple] Lock-free config cache: ENABLED" << std::endl;
    std::cout << "[Simple] Movement post-processing: shoot-offset" << std::endl;
    std::cout << "[Simple] IoU-based target stickiness: ENABLED" << std::endl;
    std::cout << "[Simple] Pinned receive buffers: " << (udpCapture.IsPinnedMemoryEnabled() ? "ENABLED" : "DISABLED") << std::endl;
    std::cout << "[Simple] Latest-frame in-flight limit: " << maxPipelineInFlight << std::endl;
    std::cout << "[Simple] Frame credit depth: " << frameCreditDepth << std::endl;

    // 5. Pre-capture CUDA graphs for the shapes listed in config (if any).
    // The multi-shape graph cache holds up to kMaxGraphShapes buckets, so any
    // configured shape that matches an incoming frame avoids the first-frame
    // capture cost entirely.
    int preCaptureSuccess = 0;
    for (const auto& shape : cfg.preCaptureShapes) {
        const int w = shape.first;
        const int h = shape.second;
        std::cout << "[Simple] Pre-capturing CUDA graph for " << w << "x" << h
                  << "..." << std::endl;
        if (inference.captureFullGraphForShape(
                w, h, maxPipelineInFlight,
                cfg.confThreshold, cfg.headClassId,
                allowedClassMask, rightGpuAimConfig,
                pd_controller::Settings::kIouStickinessThreshold, cfg.headAimPoint, cfg.bodyAimPoint)) {
            ++preCaptureSuccess;
        } else {
            std::cerr << "[Simple] Pre-capture FAILED for " << w << "x" << h << std::endl;
        }
    }
    std::cout << "[Simple] Full CUDA graph: "
              << (preCaptureSuccess > 0
                      ? "PRE-CAPTURED (" + std::to_string(preCaptureSuccess) + " shape" +
                            (preCaptureSuccess == 1 ? "" : "s") + ")"
                      : std::string("DEFERRED until first frame shape"))
              << std::endl;
    std::cout << "[Simple] Idle CUDA graph pre-capture: "
              << (cfg.idleGraphPrecaptureEnabled ? "ENABLED" : "DISABLED")
              << " (interval=" << idleGraphPrecaptureIntervalMs << "ms)" << std::endl;
    std::cout << "[Simple] Stage timing: "
              << (cfg.stageTimingEnabled ? "ENABLED" : "DISABLED") << std::endl;
    std::cout << "[Simple] Direct callback aim moves: "
              << (movementController.directAimMoveInCallback() ? "ENABLED" : "DISABLED")
              << std::endl;

    // Perf log: full per-window metrics go here (the screen stays user-facing).
    PerfLogWriter perfLog(cfg, configPath);

    std::cout << "\n[Simple] Running... Press Ctrl+C to exit" << std::endl;
    std::cout << "[Simple] Right-click (or Side2) = AIM" << std::endl;

    // 6. Main loop with GPU callback API
    // - Frame submission is event-driven: UDPCapture's receive thread invokes
    //   trySubmitLatestFrame() (below) the instant a frame finishes assembling,
    //   so the newest frame goes straight from network to GPU submit with no
    //   extra hop through the main thread. The main loop itself only drains
    //   (retries a frame that arrived while the pipeline was full) and handles
    //   slow/idle housekeeping (CUDA graph capture, stats, debug dump).
    // - Inference is queued to GPU
    // - Completion callback queues mouse movement without cudaStreamSync wait.
    int recvFramesWindow = 0;
    int submittedFramesWindow = 0;
    int busyDropWindow = 0;
    int submitFailWindow = 0;
    uint64_t creditSentWindow = 0;
    uint32_t nextCreditMinFrameId = 0;
    PerfWindowStats perfWindow;
    StatsReporter statsReporter(cfg, statsWindowStart, udpCapture, inference,
                                movementController, makcu, perfLog, /* recoilLearner.get(), */ sensTracker.get(), gunRecoil.get());
    bool graphCaptureFailedForShape = false;
    unsigned int failedGraphW = 0;
    unsigned int failedGraphH = 0;
    bool idleGraphPrecaptureDone = false;
    auto nextIdleGraphPrecaptureTime = std::chrono::steady_clock::now();

    // Serializes every touch of udpCapture's single-consumer AcquireFramePinned
    // (m_consumedSeq is not atomic) and every call into `inference` (its
    // CUDA-graph-cache state is not internally synchronized), now that both the
    // receive thread (via trySubmitLatestFrame) and the main thread (drain,
    // idle graph pre-capture, debug dump) can reach them. Always try_lock'd from
    // the receive thread's path so a slow main-thread section (graph capture
    // can take hundreds of ms) never stalls the socket; main-thread call sites
    // may block briefly since only they, not the receive thread, wait on it.
    std::mutex submitMutex;
    // Lock handoff for submitMutex. A submit that loses the try_lock sets this,
    // and whoever holds the lock re-runs the submit after unlocking, so a frame
    // that arrived while the lock was busy goes to the GPU as soon as the holder
    // leaves instead of waiting for the next tick or network frame. seq_cst on
    // both sides: it is a store-then-retry-lock vs unlock-then-check handshake,
    // so either the loser's retry gets the lock or the holder sees the flag.
    std::atomic<bool> submitRetryRequested{false};
    // Set by trySubmitLatestFrame (recv thread or drain) when a frame's shape
    // has no captured CUDA graph and the GPU is idle. Packed (width<<32|height).
    // The main loop performs the actual (slow) capture, never the recv thread.
    std::atomic<uint64_t> pendingCaptureShape{0};

    auto isValidFrameInput = [](uint8_t framePixelFormat, uint8_t frameBytesPerPixel) {
        return (framePixelFormat == UDP_PIXEL_FORMAT_RGB && frameBytesPerPixel == 3) ||
               (framePixelFormat == UDP_PIXEL_FORMAT_BGRA && frameBytesPerPixel == 4);
    };
    // A small credit depth lets the Game PC pre-send the newest next frame while
    // the GPU is busy, reducing inter-frame gaps without allowing a deep queue.
    // Callers must hold submitMutex (creditSentWindow is not atomic).
    auto requestFrameCredits = [&]() {
        if (udpCapture.SendFrameCredit(nextCreditMinFrameId, frameCreditDepth)) {
            creditSentWindow += frameCreditDepth;
        }
    };

    // Callers must hold submitMutex - this can call captureFullGraphForShape,
    // which takes hundreds of ms, and touches `inference`'s graph-cache state
    // with no internal locking of its own.
    auto ensureFullGraphReady = [&](unsigned int sourceW, unsigned int sourceH,
                                    const char* logPrefix) {
        const bool graphReady = inference.isFullGraphReadyForShape(
            static_cast<int>(sourceW), static_cast<int>(sourceH),
            maxPipelineInFlight,
            cfg.confThreshold, cfg.headClassId,
            allowedClassMask, rightGpuAimConfig,
            pd_controller::Settings::kIouStickinessThreshold, cfg.headAimPoint, cfg.bodyAimPoint);
        const bool graphFailedForThisShape =
            graphCaptureFailedForShape && failedGraphW == sourceW && failedGraphH == sourceH;
        if (graphReady || graphFailedForThisShape) {
            idleGraphPrecaptureDone = true;
            return true;
        }
        if (inference.getCallbacksInFlight() != 0) {
            return true;
        }

        std::cout << "\n[Simple] " << logPrefix << "Capturing full CUDA graph for source "
                  << sourceW << "x" << sourceH << "..." << std::endl;
        if (inference.captureFullGraphForShape(
                static_cast<int>(sourceW), static_cast<int>(sourceH),
                maxPipelineInFlight,
                cfg.confThreshold, cfg.headClassId,
                allowedClassMask, rightGpuAimConfig,
                pd_controller::Settings::kIouStickinessThreshold, cfg.headAimPoint, cfg.bodyAimPoint)) {
            graphCaptureFailedForShape = false;
            failedGraphW = 0;
            failedGraphH = 0;
            idleGraphPrecaptureDone = true;
            std::cout << "[Simple] Full CUDA graph: ENABLED for source "
                      << sourceW << "x" << sourceH << std::endl;
        } else {
            graphCaptureFailedForShape = true;
            failedGraphW = sourceW;
            failedGraphH = sourceH;
            idleGraphPrecaptureDone = true;
            std::cout << "[Simple] Full CUDA graph: DISABLED for source "
                      << sourceW << "x" << sourceH
                      << " (using standard execution)" << std::endl;
        }
        return false;
    };

    // trySubmitLatestFrame (below) attempts to submit exactly one frame (the
    // newest available) to inference. Called from three places:
    //  (a) UDPCapture's receive thread, via the frame-ready callback, the
    //      instant a new frame is published - the hot path (network -> GPU
    //      submit with no extra hop).
    //  (b) the GPU completion worker's post-completion hook, once a finished
    //      frame's slot is free - the hot path when a frame waited for the GPU.
    //  (c) the main loop's periodic 1ms drain - a fallback, and the only caller
    //      that may do slow work.
    // Never blocks: submitMutex is only try-locked and AcquireFramePinned is
    // called with timeoutMs=0. This is required for (a): the receive thread
    // must keep draining the socket and must never wait on GPU work or on a
    // lock a slow main-thread operation might be holding (CUDA graph capture
    // can take hundreds of ms). A caller that loses the try_lock hands its
    // attempt to the lock holder via submitRetryRequested, and UDPCapture's
    // buffers are newest-wins, so a frame is neither stranded nor lost.
    // Keep-warm state for inference gating. Written/read only inside
    // trySubmitLatestFrame (and its two gate sites), which is serialized by
    // submitMutex, so no atomics needed. shouldInfer() returns whether to run
    // inference for this frame given the live aim state and the keep-warm tail;
    // it refreshes lastAimingActive whenever aiming is truly active.
    // Capture frame-period estimate for the rate rescale; same serialization
    // (only touched inside submitLatestFrameLocked).
    FrameRateEstimator frameRate;
    Clock::time_point lastAimingActive{};
    auto shouldInfer = [&](bool aimingNow) -> bool {
        if (aimingNow) { lastAimingActive = Clock::now(); return true; }
        if (cfg.inferenceKeepwarmMs < 0) return true;   // always-on
        if (cfg.inferenceKeepwarmMs == 0) return false; // strict aim-only gate
        if (lastAimingActive.time_since_epoch().count() == 0) return false;
        return elapsedUs(lastAimingActive, Clock::now())
               < static_cast<int64_t>(cfg.inferenceKeepwarmMs) * 1000;
    };

    // allowSlowWork = false on the two hot-path callers (the receive thread's
    // frame-ready callback and the GPU completion hook). Anything that reads the
    // frame back on the CPU or touches the filesystem is confined to the main
    // loop's drain call: the debug dump used to run inline on the RECEIVE thread,
    // where a full-image read out of write-combined memory plus a BMP write stops
    // the socket being drained for as long as it takes.
    // One submit attempt. Caller holds submitMutex (see trySubmitLatestFrame).
    auto submitLatestFrameLocked = [&](bool allowSlowWork) {
        if (busyCallbackTicketCount() >= maxPipelineInFlight) return;  // Full; the post-completion hook resubmits.

        // Only pull a frame into the inference pipeline while actively aiming
        // (or within the keep-warm tail) - otherwise leave it in UDPCapture's
        // ring (saves GPU/CPU while idle).
        const uint8_t idleButtonMask = makcu.buttonMask();
        if (!shouldInfer(cfg.forceAimOn || controller::maskAiming(idleButtonMask))) return;

        // Top up the sender's credits on every exit from here on, but only after
        // the GPU launch: on the receive thread's path the sendto() syscall used
        // to sit between frame arrival and launch, and it carried a min-frame-id
        // barrier one frame stale because the acquire below had not run yet.
        // Runs before the caller unlocks submitMutex, which guards
        // creditSentWindow and nextCreditMinFrameId.
        struct CreditOnExit {
            decltype(requestFrameCredits)& send;
            ~CreditOnExit() { send(); }
        } creditOnExit{requestFrameCredits};

        void* pinnedRgbData = nullptr;
        void* pinnedDeviceData = nullptr;
        unsigned int width = 0, height = 0;
        uint64_t acquiredFrameId = 0;
        int bufferIndex = -1;
        uint8_t bytesPerPixel = 3;
        uint8_t pixelFormat = UDP_PIXEL_FORMAT_RGB;
        uint64_t acquiredCaptureUnixMicros = 0;

        Clock::time_point acquireStart{};
        if (cfg.perfStatsEnabled) {
            acquireStart = Clock::now();
        }
        // Non-blocking - see the function comment above.
        const bool gotFrame = udpCapture.AcquireFramePinned(
            &pinnedRgbData, &width, &height, &acquiredFrameId, &bufferIndex, /*timeoutMs=*/0,
            &bytesPerPixel, &pixelFormat, &acquiredCaptureUnixMicros, &pinnedDeviceData);
        if (cfg.perfStatsEnabled) {
            perfWindow.recordAcquire(elapsedUs(acquireStart, Clock::now()), gotFrame);
        }
        if (!gotFrame) return;

        if (!pinnedRgbData || width == 0 || height == 0) {
            if (cfg.perfStatsEnabled) {
                ++perfWindow.invalidFrames;
            }
            if (bufferIndex >= 0) udpCapture.ReleaseFrame(bufferIndex);
            return;
        }
        nextCreditMinFrameId = static_cast<uint32_t>(acquiredFrameId + 1);

        if (!isValidFrameInput(pixelFormat, bytesPerPixel)) {
            if (cfg.perfStatsEnabled) {
                ++perfWindow.invalidFrames;
            }
            udpCapture.ReleaseFrame(bufferIndex);
            return;
        }

        // Tell the inference engine the incoming pixel format so the preprocess
        // kernel and graph-cache key match (3 = RGB, 4 = BGRA).
        inference.setBytesPerPixel(bytesPerPixel);

        if (allowSlowWork) {
            const auto nowLocal = Clock::now();
            if (debugFrameDumper.due(nowLocal)) {
                debugFrameDumper.scheduleNext(nowLocal);
                debugFrameDumper.save(pinnedRgbData, width, height, acquiredFrameId);
            }
        }

        // Re-check button state fresh (it may have changed since the top-of-
        // function check above) and select the matching aim config.
        const uint8_t frameButtonMask = makcu.buttonMask();
        const bool aiming = cfg.forceAimOn || controller::maskAiming(frameButtonMask);
        if (!shouldInfer(aiming)) {
            // Not aiming and past the keep-warm tail: skip inference (save power).
            udpCapture.ReleaseFrame(bufferIndex);
            return;
        }
        // Copy (not reference) so the per-frame static shoot-offset can be
        // folded in: while shooting, shift the aim reference point by the
        // configured offset; otherwise leave it at screen center. The GPU
        // controller treats this as a setpoint shift (see AimConfig), so the
        // aim settles at the offset instead of drifting up like an additive
        // per-frame nudge would.
        gpa::AimConfig frameAimConfig = selectGpuAimConfig(frameButtonMask);
        const bool shooting = controller::maskShooting(frameButtonMask);
        const int64_t frameUs = acquiredCaptureUnixMicros != 0 ? static_cast<int64_t>(acquiredCaptureUnixMicros) : nowUnixMicros();
        if (reticleTracker) {
            const auto gun = gunRecoil ? gunRecoil->current() : nullptr;
            const auto offset = reticleTracker->step(
                static_cast<const uint8_t*>(pinnedRgbData), static_cast<int>(width), static_cast<int>(height),
                bytesPerPixel,
                frameUs, aiming && shooting, controller::maskAds(frameButtonMask),
                {cfg.shootOffsetX, cfg.shootOffsetY}, gun ? &gun->sight : nullptr);
            frameAimConfig.shoot_offset_x = offset.x;
            frameAimConfig.shoot_offset_y = offset.y;
        } else if (shooting) {
            frameAimConfig.shoot_offset_x = cfg.shootOffsetX;
            frameAimConfig.shoot_offset_y = cfg.shootOffsetY;
        }
        if (gunRecoil) {
            GunRecoil::Frame f;
            f.captureUs = frameUs;
            f.aiming = aiming;
            f.firing = shooting;
            f.ads = controller::maskAds(frameButtonMask);
            const auto a = gunRecoil->ahead(f);
            frameAimConfig.recoil_shown_x = a.shownX;
            frameAimConfig.recoil_shown_y = a.shownY;
            frameAimConfig.recoil_ahead_x = a.aheadX;
            frameAimConfig.recoil_ahead_y = a.aheadY;
            frameAimConfig.recoil_step_x = a.stepX;
            frameAimConfig.recoil_step_y = a.stepY;
        }
        // Inference also runs while the aim key is up (keep-warm), and nothing is
        // sent on those frames. The GPU has to know, because it records every
        // computed move in the in-flight ring and the dead-time compensation then
        // subtracts it from the next measurement - so a warm-up frame used to
        // leave a move in the ring that the mouse never made. Decided once, here,
        // and echoed back in the result so the callback emits on exactly these
        // frames.
        // The same goes for targets that are to be ignored.
        const bool following = followTargets.load(std::memory_order_relaxed);
        frameAimConfig.aim_output_enabled = aiming && following ? 1.0f : 0.0f;
        frameAimConfig.start_confidence = cfg.confStartThreshold;
        const bool frameAds = controller::maskAds(frameButtonMask);
        const float measuredPxPerCount = cfg.pd.pxPerCount(frameAds);
        frameAimConfig.px_per_count = measuredPxPerCount * (sensTracker ? sensTracker->scale(frameAds) : 1.0f);
        // --- Per-frame dead-time compensation ---
        // inflight_comp subtracts the moves emitted but not yet visible in this
        // measurement, and deadtime_frames says HOW MANY frames' worth. That was a
        // tuned constant, but the real transport delay jitters (measured E2E p50
        // 2.7ms / p95 4.8ms), so a constant is wrong on most frames - and that
        // error shows up as overshoot that no gain setting can remove.
        // This frame's staleness is already known here: capture timestamp vs now.
        // Feeding it in costs nothing on the GPU (deadtime_frames is already
        // fractional and uploaded per frame) and is what lets the ringing/speed
        // trade-off move instead of just sliding along.
        //   sim (3 blocks x60): step overshoot -34%, reach40 -1.7%, error -0.4%,
        //   reversal peak -0.1% - no metric regresses.
        // Only the DEVIATION from this session's own typical staleness is applied,
        // so a constant clock-offset bias cancels out and only jitter is corrected.

        // Frame period from consecutive capture stamps (see FrameRateEstimator).
        // It also records this frame's stamp as the next gap's start; nothing
        // below reads that, so doing it here instead of after the rescale is
        // equivalent.
        const double framePeriodUsEma = frameRate.update(acquiredCaptureUnixMicros);
        const long framePeriodSamples = frameRate.samples();

        // --- Frame-rate normalisation ---
        // Convert the authored gains to whatever rate we are actually getting. Until
        // there is an estimate this is a no-op, so startup behaves as configured.
        // Quantised to 1% so a jittering estimate does not re-upload the struct every
        // frame (uploadRuntimeAimConfig skips unchanged ones).
        // The fast predictor works in seconds, so it needs the real period either way.
        // Rounded to 0.1 ms for the same reason.
        if (framePeriodUsEma > 0.0)
            frameAimConfig.frame_dt = static_cast<float>(std::round(framePeriodUsEma / 100.0) * 1e-4);
        if (cfg.aimRateAdaptive && framePeriodUsEma > 0.0 && cfg.aimTunedFps > 1.0f) {
            const double tunedPeriodUs = 1e6 / static_cast<double>(cfg.aimTunedFps);
            double r = std::clamp(framePeriodUsEma / tunedPeriodUs, kRateScaleMin, kRateScaleMax);
            r = std::round(r * 100.0) / 100.0;
            rescaleAimConfigForRate(frameAimConfig, r);
            static double loggedR = 0.0;
            static Clock::time_point loggedAt{};
            const auto nowTp = Clock::now();
            const bool warm = framePeriodSamples >= kFramePeriodLogAfter;
            const bool firstTime = (loggedR == 0.0);
            const bool moved = std::abs(r - loggedR) >= 0.10;
            const bool quietEnough =
                firstTime || (nowTp - loggedAt) >= std::chrono::seconds(10);
            if (warm && (firstTime || moved) && quietEnough) {
                loggedR = r;
                loggedAt = nowTp;
                std::cout << "[Rate] " << std::fixed << std::setprecision(0)
                          << (1e6 / framePeriodUsEma) << " fps (tuned for " << cfg.aimTunedFps
                          << ") -> gain x" << std::setprecision(2) << r
                          << std::defaultfloat << std::endl;
            }
        }

        const bool graphReady = inference.isFullGraphReadyForShape(
            static_cast<int>(width), static_cast<int>(height),
            maxPipelineInFlight,
            cfg.confThreshold, cfg.headClassId,
            allowedClassMask, rightGpuAimConfig,
            pd_controller::Settings::kIouStickinessThreshold, cfg.headAimPoint, cfg.bodyAimPoint);
        const bool graphFailedForThisShape =
            graphCaptureFailedForShape && failedGraphW == width && failedGraphH == height;
        if (graphReady || graphFailedForThisShape) {
            idleGraphPrecaptureDone = true;
        }
        if (!graphReady && !graphFailedForThisShape) {
            // No graph for this shape yet. Ask the main loop to capture it (that
            // can take hundreds of ms, and this function may be on the receive
            // thread - see the comment above), but do NOT drop the frame: the
            // standard path runs the exact same pipeline, just without the graph
            // replay. Dropping it is what made the first frame after startup or a
            // resolution change cost an extra full round trip before the aim
            // reacted at all.
            pendingCaptureShape.store((static_cast<uint64_t>(width) << 32) | height,
                                      std::memory_order_relaxed);
        }

        recvFramesWindow++;

        CallbackTicket* ticket = acquireCallbackTicket();
        if (!ticket) {
            udpCapture.ReleaseFrame(bufferIndex);
            ++busyDropWindow;
            return;
        }
        ticket->bufferIndex = bufferIndex;
        ticket->pinnedRgbData = pinnedRgbData;
        ticket->width = width;
        ticket->height = height;
        ticket->bytesPerPixel = bytesPerPixel;
        ticket->pixelFormat = pixelFormat;
        ticket->aimingAtSubmit = aiming;
        ticket->followingAtSubmit = following;
        ticket->buttonMaskAtSubmit = frameButtonMask;
        ticket->pxPerCount = frameAimConfig.px_per_count;
        ticket->measuredPxPerCount = measuredPxPerCount;

        // GPU CALLBACK API: Queue inference, callback fires when GPU completes.
        // No cudaStreamSynchronize - mouse movement happens in callback thread.
        Clock::time_point submitStart{};
        if (cfg.perfStatsEnabled) {
            submitStart = Clock::now();
        }
        ticket->submitTime = submitStart;
        ticket->captureUnixMicros = acquiredCaptureUnixMicros;
        bool submitted = inference.runInferenceWithCallback(
            pinnedRgbData, width, height,
            cfg.confThreshold, cfg.headClassId,
            allowedClassMask,
            frameAimConfig,
            pd_controller::Settings::kIouStickinessThreshold,
            cfg.headAimPoint, cfg.bodyAimPoint,
            inferenceCallback, ticket, pinnedDeviceData);
        if (cfg.perfStatsEnabled) {
            perfWindow.recordSubmit(elapsedUs(submitStart, Clock::now()));
        }

        if (submitted) {
            submittedFramesWindow++;
        } else {
            int failedBuffer = ticket->bufferIndex;
            if (failedBuffer >= 0) {
                udpCapture.ReleaseFrame(failedBuffer);
            }
            ticket->bufferIndex = -1;
            ticket->pinnedRgbData = nullptr;
            ticket->width = 0;
            ticket->height = 0;
            ticket->aimingAtSubmit = false;
            ticket->submitTime = Clock::time_point{};
            ticket->captureUnixMicros = 0;
            ticket->busy.store(false, std::memory_order_release);
            if (inference.getCallbacksInFlight() >= maxPipelineInFlight) {
                busyDropWindow++;
            } else {
                submitFailWindow++;
            }
        }
        // On success, buffer is released by callback after GPU work completes.
    };

    auto trySubmitLatestFrame = [&](bool allowSlowWork) {
        do {
            // Refuse new GPU submissions once shutdown has begun. This is called
            // from the receive thread (via the frame-ready callback), which keeps
            // running until udpCapture.StopCapture() joins it - strictly after the
            // main loop's own `while (g_running)` has already exited. Without this
            // check, a frame arriving in that window could launch new GPU work
            // referencing stack-local state (callbackTickets, callbackCtx) that is
            // about to be destroyed, after the shutdown path's one-time
            // cudaStreamSynchronize has already run (see the code near main's
            // `return`, which stops capture - and thus this callback - before that
            // sync for exactly this reason). Re-checked on every handoff pass.
            if (!g_running.load(std::memory_order_relaxed)) return;
            {
                std::unique_lock<std::mutex> lock(submitMutex, std::try_to_lock);
                if (!lock.owns_lock()) {
                    // Hand the attempt to the holder, then retry once: it may have
                    // unlocked and checked the flag before our store landed.
                    submitRetryRequested.store(true);
                    if (!lock.try_lock()) return;
                    // Our own attempt below covers every request made so far.
                    submitRetryRequested.exchange(false);
                }
                submitLatestFrameLocked(allowSlowWork);
            }
            // Bounded: the flag is only set by a caller that lost the try_lock
            // while we held it, i.e. at most once per frame arrival, completion
            // or tick.
        } while (submitRetryRequested.exchange(false));
    };
    // For main-thread sections that hold submitMutex for something other than a
    // submit: call once the lock is released, so a submit handed off meanwhile
    // runs now rather than on the next tick.
    auto runHandedOffSubmit = [&]() {
        if (submitRetryRequested.exchange(false)) trySubmitLatestFrame(/*allowSlowWork=*/false);
    };

    // Let the GPU-completion worker kick the next submit directly, once it has
    // released the finished frame's slot and in-flight counter (see
    // SimpleInference::setPostCompletionHook). This removes the wait for the main
    // loop's 1ms tick / next network frame to re-trigger submission. Registered
    // here - after trySubmitLatestFrame exists and before StartCapture()/the
    // first submit - so no completion can fire before the hook is set.
    auto trySubmitFromHotPath = [&]() { trySubmitLatestFrame(/*allowSlowWork=*/false); };
    inference.setPostCompletionHook(trySubmitFromHotPath);

    // Must be registered before StartCapture() spins up the receive thread.
    udpCapture.SetFrameReadyCallback(trySubmitFromHotPath);
    if (!udpCapture.StartCapture()) {
        std::cerr << "[Simple] Failed to start UDP capture" << std::endl;
        return 1;
    }
    std::cout << "[Simple] UDP capture started on port " << cfg.udpPort << std::endl;

    while (g_running) {
        // Tick. Submission is driven by the receive thread and the
        // post-completion hook; this loop is only the fallback drain plus
        // housekeeping (clock sync 10Hz, idle precapture 10Hz, stats 1Hz).
        // 5ms avoids waking Core 5 and try_lock'ing submitMutex 1000x/s.
        std::this_thread::sleep_for(std::chrono::milliseconds(5));

        // Keep the game<->inference clock offset fresh. Self-throttled to ~10/s,
        // so calling it every ~1ms tick is cheap (~400 B/s).
        //
        if (cfg.perfStatsEnabled) {
            udpCapture.SendClockSyncPing();
        }

        // Drain path: the hot paths are the receive thread's frame-ready callback
        // and the post-completion hook (see trySubmitLatestFrame's comment); this
        // call is the fallback for anything they missed, and the only path that
        // may do slow work (debug dump).
        trySubmitLatestFrame(/*allowSlowWork=*/true);

        // A frame in trySubmitLatestFrame found no CUDA graph captured for its
        // shape - do the (possibly slow) capture here rather than on the receive
        // thread. Capture needs an idle GPU; frames now keep flowing through the
        // standard path meanwhile, so re-arm and retry instead of dropping the
        // request. Holding submitMutex blocks further submissions (the hot path
        // only try-locks), so the in-flight count drains within a frame or two.
        if (const uint64_t packedShape = pendingCaptureShape.exchange(0, std::memory_order_relaxed)) {
            const unsigned int shapeW = static_cast<unsigned int>(packedShape >> 32);
            const unsigned int shapeH = static_cast<unsigned int>(packedShape & 0xffffffffu);
            std::lock_guard<std::mutex> lock(submitMutex);
            // Capture needs an idle GPU, and frames now keep flowing through the
            // standard path while there is no graph - so we have to CREATE the
            // idle window rather than wait to be handed one. Holding submitMutex
            // across the drain does that: the hot path only try-locks, so nothing
            // new is submitted and the in-flight count reaches zero within one
            // inference time. Re-checking without holding the lock (the obvious
            // version) livelocks at a sustained frame rate - a fresh frame
            // re-arms the pipeline in the 1ms between ticks, every tick, and the
            // capture is postponed forever while the standard path it was meant
            // to be a brief bridge out of runs for the whole session.
            const auto drainDeadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
            while (inference.getCallbacksInFlight() != 0 &&
                   std::chrono::steady_clock::now() < drainDeadline) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            if (inference.getCallbacksInFlight() == 0) {
                (void)ensureFullGraphReady(shapeW, shapeH, "");
            } else {
                // GPU did not drain in 50ms - something is wedged. Retry next
                // tick rather than hold the loop here.
                pendingCaptureShape.store(packedShape, std::memory_order_relaxed);
            }
        }
        // Frames that arrived during the drain/capture were handed to us; submit
        // the newest now rather than on the next tick or network frame.
        runHandedOffSubmit();

        const auto now = std::chrono::steady_clock::now();

        // Idle-only housekeeping: graph pre-capture and debug frame dump each
        // pull their own frame directly (the hot path only runs while aiming),
        // so both must serialize against trySubmitLatestFrame via submitMutex.
        const uint8_t idleButtonMask = makcu.buttonMask();
        const bool aimingActiveMain = cfg.forceAimOn || controller::maskAiming(idleButtonMask);
        if (!aimingActiveMain) {
            std::lock_guard<std::mutex> lock(submitMutex);
            if (cfg.idleGraphPrecaptureEnabled && !idleGraphPrecaptureDone &&
                now >= nextIdleGraphPrecaptureTime && busyCallbackTicketCount() == 0) {
                nextIdleGraphPrecaptureTime =
                    now + std::chrono::milliseconds(idleGraphPrecaptureIntervalMs);
                requestFrameCredits();
                void* pinnedRgbData = nullptr;
                unsigned int width = 0, height = 0;
                uint64_t idleFrameId = 0;
                int bufferIndex = -1;
                uint8_t bytesPerPixel = 3;
                uint8_t pixelFormat = UDP_PIXEL_FORMAT_RGB;
                const bool gotIdleFrame = udpCapture.AcquireFramePinned(
                    &pinnedRgbData, &width, &height, &idleFrameId, &bufferIndex, 1,
                    &bytesPerPixel, &pixelFormat);
                if (gotIdleFrame) {
                    nextCreditMinFrameId = static_cast<uint32_t>(idleFrameId + 1);
                    const bool validIdleFrame =
                        pinnedRgbData && width != 0 && height != 0 &&
                        isValidFrameInput(pixelFormat, bytesPerPixel);
                    if (bufferIndex >= 0) {
                        udpCapture.ReleaseFrame(bufferIndex);
                        bufferIndex = -1;
                    }
                    if (validIdleFrame) {
                        inference.setBytesPerPixel(bytesPerPixel);
                        (void)ensureFullGraphReady(width, height, "Idle pre-capture: ");
                    } else if (cfg.perfStatsEnabled) {
                        ++perfWindow.invalidFrames;
                    }
                }
            } else if (debugFrameDumper.due(now)) {
                requestFrameCredits();
                void* pinnedRgbData = nullptr;
                unsigned int width = 0, height = 0;
                uint64_t debugFrameId = 0;
                int bufferIndex = -1;
                uint8_t bytesPerPixel = 3;
                uint8_t pixelFormat = UDP_PIXEL_FORMAT_RGB;
                const bool gotDebugFrame = udpCapture.AcquireFramePinned(
                    &pinnedRgbData, &width, &height, &debugFrameId, &bufferIndex, /*timeoutMs=*/16,
                    &bytesPerPixel, &pixelFormat);
                if (gotDebugFrame) {
                    nextCreditMinFrameId = static_cast<uint32_t>(debugFrameId + 1);
                    const bool validDebugFrame =
                        pinnedRgbData && width != 0 && height != 0 &&
                        isValidFrameInput(pixelFormat, bytesPerPixel);
                    if (validDebugFrame) {
                        debugFrameDumper.save(pinnedRgbData, width, height, debugFrameId);
                        debugFrameDumper.scheduleNext(now);
                    } else {
                        debugFrameDumper.scheduleRetry(now);
                    }
                    if (bufferIndex >= 0) {
                        udpCapture.ReleaseFrame(bufferIndex);
                        bufferIndex = -1;
                    }
                } else {
                    debugFrameDumper.scheduleRetry(now);
                }
            }
        }
        // Idle pre-capture can hold submitMutex for a whole graph capture and the
        // debug dump for a 16ms acquire wait; hand off as after the capture above.
        runHandedOffSubmit();

        // Stats every interval (using atomic g_frameCount from callbacks, plus
        // the window counters/perfWindow above - those are only ever touched
        // while holding submitMutex, so read-and-reset them under the same
        // lock for a mutually consistent snapshot).
        if (statsReporter.due(now)) {
            if (gunRecoil) gunRecoil->reloadIfChanged();  // the gun was switched
            applyLiveControl();
            StatsWindow statsWindow;
            {
                std::lock_guard<std::mutex> lock(submitMutex);
                statsWindow.recvFrames = recvFramesWindow;
                statsWindow.submittedFrames = submittedFramesWindow;
                statsWindow.busyDrops = busyDropWindow;
                statsWindow.submitFails = submitFailWindow;
                statsWindow.creditsSent = creditSentWindow;
                statsWindow.perf = perfWindow;
                recvFramesWindow = 0;
                submittedFramesWindow = 0;
                busyDropWindow = 0;
                submitFailWindow = 0;
                creditSentWindow = 0;
                perfWindow.reset();
            }
            // Held for well under a microsecond, but a submit that lost the race
            // to it would otherwise wait for the next tick.
            runHandedOffSubmit();

            statsReporter.report(now, statsWindow, busyCallbackTicketCount);
        }
    }

    // Stop the receive thread FIRST: trySubmitLatestFrame is reachable from its
    // frame-ready callback and does not stop just because the main loop above
    // exited, so it could otherwise still launch new GPU work referencing
    // stack-local state (callbackTickets, callbackCtx) after this function
    // returns. Once StopCapture() has joined that thread, no more submissions
    // can happen, and the single cudaStreamSynchronize below is guaranteed to
    // drain everything that was ever launched.
    std::cout << "\n[Simple] Shutting down..." << std::endl;
    udpCapture.StopCapture();

    // Drain the GPU **and** the host side of the pipeline before the stack-local
    // callback state (callbackTickets, callbackCtx) goes out of scope.
    // cudaStreamSynchronize alone was not enough: the
    // completion callback and the post-completion hook run on SimpleInference's
    // worker thread AFTER the stream drains, and that thread is only joined much
    // later, in the destructor - so main could return, unwind this frame, and
    // leave the worker touching destroyed objects. quiesceCallbacks() refuses
    // further submissions, drains the stream, waits for every callback and hook
    // to finish, and drops the hook.
    const bool pipelineDrained = inference.quiesceCallbacks();

    if (!pipelineDrained) {
        // The wait timed out, so a callback may still be running against
        // callbackTickets / callbackCtx. Returning normally would
        // unwind this frame and destroy exactly those objects underneath it, and
        // there is no way to cancel a callback that is already in progress. The
        // only honest option left is to stop the process without unwinding: no
        // destructor runs, so nothing the worker might touch is freed.
        // Everything worth keeping is flushed first.
        std::cerr << "\n*** Shutdown could not drain the inference pipeline. Exiting"
                     " without unwinding so the completion thread cannot touch freed"
                     " state. ***" << std::endl;
        perfLog.flush();
        std::cout.flush();
        std::cerr.flush();
        std::_Exit(0);
    }

    aimCollector.stop();
    movementController.stop();

    // Only after the drain above: no callback can be inside step() any more.
    if (reticleTracker) {
        const auto s = reticleTracker->summary();
        std::cout << "\n[Sight] Found in " << (s.frames ? 100 * static_cast<uint64_t>(s.rings + s.dots) / s.frames : 0)
                  << "% of " << s.frames << " firing frames (ring " << s.rings << ", dot " << s.dots << ")";
        if (s.learned) std::cout << ", sits " << std::lround(-s.settledY) << " px above the middle";
        std::cout << std::endl;
    }
    // recoil learning:
    // if (recoilLearner && !recoilPath.empty()) {
        // if (!recoilLearner->learned()) {
            // std::cout << "\n[Recoil] Nothing new learned, file unchanged. Learning needs 0.2 s or more of"
                         // " fire at a detected target with an aim button held." << std::endl;
        // } else if (recoil_store::save(recoilPath, *recoilLearner)) {
            // std::cout << "\n[Recoil] Saved " << recoilLearner->summary().patterns << " pattern(s) to "
                      // << recoilPath.string() << std::endl;
        // } else {
            // std::cerr << "\n[Recoil] Could not write " << recoilPath.string() << std::endl;
        // }
    // }

    return 0;
}
