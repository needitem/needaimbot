#pragma once

// Header-only, following the existing needaimbot/app/ convention.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

// Sensitivity and display-delay measurement without a target: keeps the first few frames after each
// injected step so tools/sens.py can measure how far the BACKGROUND moved. Used
// by --measure-sens (run_modes.hpp); reads the write-combined capture buffer on
// the CPU, which is far too slow for normal play.
class StepFrameRecorder {
public:
    static constexpr unsigned kSide = 160;        // centre crop, capture px
    static constexpr int kFramesPerStep = 10;     // covers emit -> visible
    static constexpr size_t kMaxFrames = 4000;    // ~100 MB, ~100 s of steps

    explicit StepFrameRecorder(std::string path) : path_(std::move(path)) {
        recs_.reserve(kMaxFrames);
    }
    StepFrameRecorder(const StepFrameRecorder&) = delete;
    StepFrameRecorder& operator=(const StepFrameRecorder&) = delete;

    // Call once per received frame, from one thread. stepAgeUs: time from the last
    // injected step to the arrival of this frame.
    void onFrame(int64_t injX, uint32_t stepAgeUs, bool ads, const void* data,
                 unsigned w, unsigned h, unsigned bpp) {
        adsAge_ = (seen_ && ads == lastAds_) ? std::min(adsAge_ + 1, 65535) : 0;
        if (seen_ && injX != lastInj_) sinceStep_ = 0;
        seen_ = true;
        lastAds_ = ads;
        lastInj_ = injX;
        if (sinceStep_ >= kFramesPerStep) return;
        const uint8_t lag = static_cast<uint8_t>(sinceStep_++);
        if (!data || (bpp != 3 && bpp != 4) || w < kSide || h < kSide ||
            recs_.size() >= kMaxFrames) return;

        recs_.emplace_back();
        Rec& r = recs_.back();
        r.injX = injX;
        r.adsAge = static_cast<uint16_t>(adsAge_);
        r.ads = ads ? 1 : 0;
        r.lag = lag;
        r.stepAgeUs = stepAgeUs;
        const size_t x0 = (w - kSide) / 2, y0 = (h - kSide) / 2;
        uint8_t row[kSide * 4];
        for (unsigned y = 0; y < kSide; ++y) {
            const uint8_t* src = static_cast<const uint8_t*>(data) +
                ((y0 + y) * static_cast<size_t>(w) + x0) * bpp;
            std::memcpy(row, src, static_cast<size_t>(kSide) * bpp);
            for (unsigned x = 0; x < kSide; ++x) {
                const uint8_t* p = row + static_cast<size_t>(x) * bpp;
                // Symmetric in the outer channels: same result for RGB and BGR.
                r.gray[y * kSide + x] = static_cast<uint8_t>((p[0] + 2 * p[1] + p[2]) >> 2);
            }
        }
    }

    bool dump() {
        std::ofstream f(path_, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(recs_.data()),
                static_cast<std::streamsize>(recs_.size() * sizeof(Rec)));
        f.close();
        return !f.fail();
    }

private:
    struct Rec {              // tools/sens.py FRAME_DTYPE mirrors this layout
        int64_t injX;
        uint16_t adsAge;      // frames since the sights went up / down
        uint8_t ads;
        uint8_t lag;          // frames since the step was injected
        uint32_t stepAgeUs;   // step -> arrival of this frame
        uint8_t gray[kSide * kSide];
    };
    static_assert(sizeof(Rec) == 16 + kSide * kSide, "StepFrameRecorder file layout");

    std::string path_;
    std::vector<Rec> recs_;
    int64_t lastInj_ = 0;
    int adsAge_ = 0;
    int sinceStep_ = kFramesPerStep;
    bool lastAds_ = false;
    bool seen_ = false;
};
