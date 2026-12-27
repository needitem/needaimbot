#pragma once

// StatsReporter: the once-per-interval status line and perf-log line.  It owns
// the state only reporting needs (window start, previous UDP counters, last
// status-line width) so main()'s loop keeps just the pipeline coordination.
// Header-only, following the existing needaimbot/app/ convention.
//
// The per-window submit counters stay in main(): the submit path writes them
// under submitMutex, so main() takes the snapshot under that lock and hands it
// over as a StatsWindow.  Runs on the main loop, so it does no more work per
// report than the inline block it replaced, and only the elapsed-time check
// between reports.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "config.hpp"
#include "perf_report.hpp"           // PerfLogWriter
#include "pipeline_metrics.hpp"      // g_frameCount, latency atomics, formatWallClock
#include "runtime_diagnostics.hpp"   // PerfWindowStats, LatencyHistogram
#include "../cuda/simple_inference.h"
#include "../capture/udp_capture.h"
#include "../mouse/MakcuConnection.h"
#include "../mouse/controller.h"     // button masks, MouseController
// #include "../mouse/recoil_learner.hpp"
#include "../mouse/gun_recoil.hpp"
#include "../mouse/sens_tracker.hpp"

// One stat window's submit-side counters, snapshotted (and reset) by main()
// under submitMutex.
struct StatsWindow {
    int recvFrames = 0;
    int submittedFrames = 0;
    int busyDrops = 0;
    int submitFails = 0;
    uint64_t creditsSent = 0;
    PerfWindowStats perf;
};

class StatsReporter {
public:
    using TimePoint = std::chrono::steady_clock::time_point;

    // windowStart is when the first stat window opened. Reads the UDP counters
    // now, as the baseline for the first window's deltas.
    StatsReporter(const Config& cfg, TimePoint windowStart,
                  UDPCapture& udpCapture, gpa::SimpleInference& inference,
                  controller::MouseController& movementController,
                  MakcuConnection& makcu, PerfLogWriter& perfLog,
                  // const RecoilLearner* recoil = nullptr,
                  const SensTracker* sens = nullptr,
                  const GunRecoil* gun = nullptr)
        : cfg_(cfg)
        , intervalMs_(std::clamp(cfg.perfStatsIntervalMs, 250, 10000))
        , udpCapture_(udpCapture)
        , inference_(inference)
        , movementController_(movementController)
        , makcu_(makcu)
        , perfLog_(perfLog)
        // , recoil_(recoil)
        , sens_(sens)
        , gun_(gun)
        , lastStatTime_(windowStart)
        , lastUdpReceived_(udpCapture.GetReceivedFrameCount())
        , lastUdpDropped_(udpCapture.GetDroppedFrameCount())
    {}

    // True once the current window has lasted at least the stats interval.
    // Pure query: call report() with the same `now` when it returns true.
    bool due(TimePoint now) const {
        return elapsedMs(now) >= intervalMs_;
    }

    // Print the status line (and the perf-log line when enabled) for the window
    // ending at `now`, then start the next window. Drains the global latency
    // atomics/histograms and the inference/controller per-window stats.
    // inFlight() is evaluated exactly where the perf-log line needs it (and only
    // then), so it reads the in-flight ticket count at the same moment it
    // always did.
    template <typename InFlightFn>
    void report(TimePoint now, const StatsWindow& window, InFlightFn&& inFlight) {
        auto elapsed = elapsedMs(now);

        int completedFrames = g_frameCount.exchange(0, std::memory_order_relaxed);  // Atomic read and reset
        const auto launchStats = inference_.takeLaunchStats();
        const uint64_t callbackLatencySamples =
            g_callbackLatencySamples.exchange(0, std::memory_order_relaxed);
        const int64_t callbackLatencyTotalUs =
            g_callbackLatencyTotalUs.exchange(0, std::memory_order_relaxed);
        const int64_t callbackLatencyMaxUs =
            g_callbackLatencyMaxUs.exchange(0, std::memory_order_relaxed);
        const uint64_t moveQueueDropped = movementController_.takeDroppedCount();
        const double callbackAvgMs = callbackLatencySamples == 0
            ? 0.0
            : static_cast<double>(callbackLatencyTotalUs) / callbackLatencySamples / 1000.0;
        const double callbackMaxMs = static_cast<double>(callbackLatencyMaxUs) / 1000.0;
        // Only drain the 512-bucket histograms when stats are on; with stats
        // off nothing is recorded, so skip the per-window work entirely.
        const LatencyHistogram callbackHist =
            cfg_.perfStatsEnabled ? g_callbackLatencyHist.drain() : LatencyHistogram{};
        const uint64_t e2eSamples =
            g_e2eLatencySamples.exchange(0, std::memory_order_relaxed);
        const int64_t e2eTotalUs = g_e2eLatencyTotalUs.exchange(0, std::memory_order_relaxed);
        const int64_t e2eMaxUs = g_e2eLatencyMaxUs.exchange(0, std::memory_order_relaxed);
        const double e2eAvgMs = e2eSamples == 0
            ? 0.0
            : static_cast<double>(e2eTotalUs) / e2eSamples / 1000.0;
        const double e2eMaxMs = static_cast<double>(e2eMaxUs) / 1000.0;
        const LatencyHistogram e2eHist =
            cfg_.perfStatsEnabled ? g_e2eLatencyHist.drain() : LatencyHistogram{};
        const auto usToMs = [](int64_t us) { return static_cast<double>(us) / 1000.0; };
        uint64_t udpReceivedNow = udpCapture_.GetReceivedFrameCount();
        uint64_t udpReceivedDelta = udpReceivedNow - lastUdpReceived_;
        lastUdpReceived_ = udpReceivedNow;
        uint64_t udpDroppedNow = udpCapture_.GetDroppedFrameCount();
        uint64_t udpDroppedDelta = udpDroppedNow - lastUdpDropped_;
        lastUdpDropped_ = udpDroppedNow;
        const uint8_t statusButtonMask = makcu_.buttonMask();
        const bool aimActive = cfg_.forceAimOn || controller::maskAiming(statusButtonMask);
        const bool shootActive = controller::maskShooting(statusButtonMask);

        // Screen: user-facing health only. FPS = completed inferences/s;
        // drop = UDP frames lost this window. Everything diagnostic goes to
        // the perf log below.
        std::ostringstream status;
        status << std::fixed << std::setprecision(1)
               << "[Simple] FPS:" << (completedFrames * 1000.0f / elapsed)
               << " aim:" << (aimActive ? "ON" : "OFF")
               << " shoot:" << (shootActive ? "ON" : "OFF")
               << " drop:" << udpDroppedDelta;
        // recoil learning: disabled, see simple_main.cpp
        // if (recoil_) {
            // // Confidence of the pattern used last, and which of the known guns it is.
            // const auto r = recoil_->summary();
            // status << " recoil:";
            // if (r.patterns == 0) status << "learning";
            // else if (r.active == 0) status << "ready(" << r.patterns << ")";  // loaded, not fired yet
            // else status << r.confidencePct << "% gun" << r.active << "/" << r.patterns;
        // }

        if (gun_) {
            const std::string name = gun_->active();
            if (!name.empty()) status << " gun:" << name;
        }

        if (sens_) {
            // How far the real sensitivity is above the measured one: scoped / hip.
            status << std::setprecision(2) << " sens:x" << sens_->scale(true) << "/x" << sens_->scale(false)
                   << std::setprecision(1);
        }

        // Perf log: the full per-window metric set (avg/max + percentiles +
        // optional stage breakdown), one timestamped line per window.
        if (cfg_.perfStatsEnabled && perfLog_.isOpen()) {
            const PerfWindowStats& perfSnapshot = window.perf;
            std::ostringstream logline;
            logline << std::fixed << std::setprecision(1)
                    << formatWallClock()
                    << " R:" << (window.recvFrames * 1000.0f / elapsed)
                    << " S:" << (window.submittedFrames * 1000.0f / elapsed)
                    << " D:" << (completedFrames * 1000.0f / elapsed)
                    << " B:" << window.busyDrops
                    << " F:" << window.submitFails
                    << " C:" << udpReceivedDelta
                    << " U:" << udpDroppedDelta
                    << " Cr:" << window.creditsSent
                    << " I:" << inFlight()
                    << " A:" << (aimActive ? "ON" : "OFF")
                    << " Sh:" << (shootActive ? "ON" : "OFF")
                    << " Aw:" << perfSnapshot.averageAcquireMs() << "/" << perfSnapshot.maxAcquireMs() << "ms"
                    << " Awp[" << usToMs(perfSnapshot.acquireHist.percentileUs(0.50)) << "/"
                    << usToMs(perfSnapshot.acquireHist.percentileUs(0.95)) << "/"
                    << usToMs(perfSnapshot.acquireHist.percentileUs(0.99)) << "]ms"
                    << " Su:" << perfSnapshot.averageSubmitUs() << "/" << perfSnapshot.submitMaxUs << "us"
                    << " Cb:" << callbackAvgMs << "/" << callbackMaxMs << "ms"
                    << " Cbp[" << usToMs(callbackHist.percentileUs(0.50)) << "/"
                    << usToMs(callbackHist.percentileUs(0.95)) << "/"
                    << usToMs(callbackHist.percentileUs(0.99)) << "]ms"
                    << " E2E:" << e2eAvgMs << "/" << e2eMaxMs << "ms"
                    << " E2Ep[" << usToMs(e2eHist.percentileUs(0.50)) << "/"
                    << usToMs(e2eHist.percentileUs(0.95)) << "/"
                    << usToMs(e2eHist.percentileUs(0.99)) << "]ms"
                    << " E2En:" << e2eSamples
                    << " NF:" << perfSnapshot.acquireTimeouts
                    << " IF:" << perfSnapshot.invalidFrames
                    << " MD:" << moveQueueDropped
                    << " G:" << launchStats.graph << "/" << launchStats.standard
                    << "/" << launchStats.graphFallback;
            if (cfg_.stageTimingEnabled) {
                const auto st = inference_.takeStageTimingStats();
                auto avgUs = [&](uint64_t total) {
                    return st.samples == 0 ? 0.0 : static_cast<double>(total) / static_cast<double>(st.samples);
                };
                logline << " Stn:" << st.samples;
                if (st.droppedSamples) {
                    // Untimeable completions are excluded from the averages
                    // rather than folded in as 0us. Say how many, or the
                    // breakdown silently describes fewer frames than ran.
                    logline << " StDrop:" << st.droppedSamples;
                }
                logline << " St[h2d:" << avgUs(st.h2dUsTotal) << "/" << st.h2dUsMax
                        << " pre:" << avgUs(st.preprocessUsTotal) << "/" << st.preprocessUsMax
                        << " inf:" << avgUs(st.inferenceUsTotal) << "/" << st.inferenceUsMax
                        << " post:" << avgUs(st.postprocessUsTotal) << "/" << st.postprocessUsMax
                        << " d2h:" << avgUs(st.d2hUsTotal) << "/" << st.d2hUsMax << "us]";
            }
            const std::string line = logline.str();
            perfLog_.writeLine(line);
            perfLog_.maybeFlush(now);
        }

        const std::string statusLine = status.str();
        std::cout << '\r' << statusLine;
        if (lastStatusLineLen_ > statusLine.size()) {
            std::cout << std::string(lastStatusLineLen_ - statusLine.size(), ' ');
        }
        std::cout << std::flush;
        lastStatusLineLen_ = statusLine.size();

        lastStatTime_ = now;
    }

private:
    std::chrono::milliseconds::rep elapsedMs(TimePoint now) const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(now - lastStatTime_).count();
    }

    const Config& cfg_;
    const int intervalMs_;
    UDPCapture& udpCapture_;
    gpa::SimpleInference& inference_;
    controller::MouseController& movementController_;
    MakcuConnection& makcu_;
    PerfLogWriter& perfLog_;
    // const RecoilLearner* recoil_;
    const SensTracker* sens_;
    const GunRecoil* gun_;

    TimePoint lastStatTime_;
    uint64_t lastUdpReceived_;
    uint64_t lastUdpDropped_;
    size_t lastStatusLineLen_ = 0;
};
