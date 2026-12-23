#pragma once

// Calibration logger: records the raw per-frame detection so
// bench/calibrate.py can measure this rig's real detector noise,
// head-selection rate, dropout and frame timing.  Buffered in memory
// (no hot-path file I/O), written once on shutdown.
//
// Header-only, following the existing needaimbot/app/ convention.

#include <cstring>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

struct CalibRec {
    int64_t t_us;      // since logger start
    int64_t lat_us;    // submit->completion (inference pipeline), -1 if unknown
    uint8_t aiming;
    uint8_t hasTarget;
    int   classId;
    float conf;
    float cx, cy, w, h;   // selected target box: centre + size (model-input px)
    int   emitDx, emitDy; // this frame's proposed mouse move (output counts)
    float mScaleX, mScaleY; // model-px error -> output-count scale (to undo ego)
    long long injX;       // cumulative step-response injection at this frame
    uint64_t captureUs;   // game-PC capture time, 0 = unknown
    uint8_t buttons;      // mouse button mask when the frame was submitted
    int   recoilDy;       // part of emitDy that came from RecoilLearner
    float pxPerCount;     // sensitivity the move was computed with
    uint8_t sent;         // 1 = the controller's move was sent, 0 = recoilDy only
};

class CalibLogger {
public:
    explicit CalibLogger(std::string path) : path_(std::move(path)), start_(Clock::now()) {
        recs_.reserve(200000);   // ~11 min @300fps; bounded, no realloc on the hot path
    }
    ~CalibLogger() { dump(); }
    Clock::time_point start() const { return start_; }
    void record(const CalibRec& r) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (recs_.size() < recs_.capacity()) {
            recs_.push_back(r);
        } else if (!full_) {
            // Dropping rows silently would look like a short session rather than a
            // truncated one, and the analysis would happily average the first half.
            full_ = true;
            std::cerr << "*** [Calib] buffer full at " << recs_.size()
                      << " rows - the rest of this session is NOT recorded ***" << std::endl;
        }
    }
    void dump() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (dumped_ || path_.empty()) return;
        dumped_ = true;
        std::ofstream f(path_);
        if (!f) { std::cerr << "[Calib] cannot open " << path_ << std::endl; return; }
        f << "t_us,lat_us,aiming,hasTarget,classId,conf,cx,cy,w,h,emit_dx,emit_dy,mscale_x,mscale_y,inject_cum_x,capture_us,buttons,recoil_dy,px_per_count,sent\n";
        for (const auto& r : recs_) {
            f << r.t_us << ',' << r.lat_us << ',' << int(r.aiming) << ',' << int(r.hasTarget)
              << ',' << r.classId << ',' << r.conf << ',' << r.cx << ',' << r.cy << ',' << r.w
              << ',' << r.h << ',' << r.emitDx << ',' << r.emitDy
              << ',' << r.mScaleX << ',' << r.mScaleY << ',' << r.injX
              << ',' << r.captureUs << ',' << int(r.buttons) << ',' << r.recoilDy
              << ',' << r.pxPerCount << ',' << int(r.sent) << '\n';
        }
        std::cout << "[Calib] wrote " << recs_.size() << " rows to " << path_ << std::endl;
    }
private:
    std::string path_;
    std::vector<CalibRec> recs_;
    std::mutex mtx_;
    Clock::time_point start_;
    bool dumped_ = false;
    bool full_ = false;
};

// Sensitivity measurement without a target: keeps the first few frames after each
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

    // Call once per completed frame, from one thread.
    void onFrame(int64_t injX, bool ads, const void* data,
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
        uint8_t pad[4];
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
