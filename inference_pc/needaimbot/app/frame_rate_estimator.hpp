#pragma once

// FrameRateEstimator: the capture frame-period estimate that drives the
// rate-adaptive gain rescale.  It is kept apart from main() because its
// smoothing constants decide how hard the loop gain is modulated, so the
// filter and the reasoning behind it belong in one place.  Header-only,
// following the existing needaimbot/app/ convention.
//
// The frame period is just the gap between consecutive capture stamps - it
// needs no clock offset, so it is estimated outside anything that does. (It
// used to live inside the adaptive dead-time block, which meant the rate
// estimate died with the offset.) One stall must not poison it, hence the
// plausibility window.
//
// Not thread-safe: the owner serializes update() (main() calls it only while
// holding submitMutex).

#include <algorithm>
#include <cstdint>

#include "config.hpp"  // kFramePeriodWarmupSkip

class FrameRateEstimator {
public:
    // Feed one frame's game-PC capture stamp (0 = unknown; ignored) and return
    // the current period EMA in microseconds (0.0 until there is an estimate).
    double update(uint64_t captureUnixMicros) {
        if (captureUnixMicros != 0 && prevCaptureUnixMicros_ != 0) {
            const int64_t periodUs =
                static_cast<int64_t>(captureUnixMicros) - prevCaptureUnixMicros_;
            if (periodUs > 1000 && periodUs < 40000) {
                // Slow on purpose. This drives the gain rescale, so whatever it
                // tracks, the loop gain does too. At alpha 0.05 (20 frames, ~0.1s) it
                // was chasing jitter rather than the rate: on a real capture the
                // resulting scale had sd 0.036 and swung across 0.89 end to end,
                // i.e. the gains were being modulated ~18% several times a second.
                // 0.002 (500 frames, ~2s) puts that at sd 0.006 / span 0.06 while
                // still following a genuine rate change in a couple of seconds.
                //   alpha    0.05   0.02   0.01  0.005  0.002
                //   sd      0.036  0.021  0.016  0.012  0.006
                // The 1/n term makes it a running mean until the window fills, so
                // startup converges immediately instead of over the first 500 frames.
                ++framePeriodSamples_;
                // Skip the first gaps outright: graph capture and first-frame
                // latency make them long, and a running mean that swallows them
                // reads slow for thousands of frames afterwards.
                if (framePeriodSamples_ > kFramePeriodWarmupSkip) {
                    const double n = static_cast<double>(framePeriodSamples_ - kFramePeriodWarmupSkip);
                    const double a = std::max(0.002, 1.0 / n);
                    framePeriodUsEma_ = (framePeriodUsEma_ <= 0.0)
                        ? static_cast<double>(periodUs)
                        : framePeriodUsEma_ + a * (periodUs - framePeriodUsEma_);
                }
            }
        }
        if (captureUnixMicros != 0) {
            prevCaptureUnixMicros_ = static_cast<int64_t>(captureUnixMicros);
        }
        return framePeriodUsEma_;
    }

    // Period EMA in microseconds; 0.0 until the warm-up gaps have passed.
    double periodUsEma() const { return framePeriodUsEma_; }

    // How many plausible gaps the EMA has seen (warm-up gaps included). The
    // rescale itself uses the estimate from the first frame - a warming EMA
    // still beats assuming aim_tuned_fps - but logging should wait for
    // kFramePeriodLogAfter, or it announces the warm-up transient as a rate.
    long samples() const { return framePeriodSamples_; }

private:
    int64_t prevCaptureUnixMicros_ = 0;
    double framePeriodUsEma_ = 0.0;
    long framePeriodSamples_ = 0;
};
