#pragma once

// Follows the real view sensitivity while playing. A scope with another in-game
// sensitivity changes how far one mouse count turns the view, and if that is more
// than was measured the aim overshoots and swings. The measured value stays the
// starting point; the result is a factor on it, separate for aiming down sights
// and from the hip.
//
// Only large moves of our own are used: a few frames later the view must have moved
// by counts * sensitivity, and a target hardly moves that fast by itself. The factor
// never goes below 1: a target that is followed closely, or a hand moving along,
// makes the sensitivity look too low, and acting on that would cause the swinging
// this is meant to stop.
//
// step() runs on the completion worker only; scale() may be read from any thread.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>

class SensTracker {
public:
    struct Frame {
        int64_t captureUs = 0;
        bool valid = false;           // target seen, whole box in view, aim output on
        bool ads = false;
        bool firing = false;
        int classId = -1;
        float x = 0.0f, y = 0.0f;     // target, screen px
        int dx = 0, dy = 0;           // counts sent for this frame
        float measuredPx = 1.0f;      // measured px per count, without the factor
    };

    float scale(bool ads) const { return scale_[ads].load(std::memory_order_relaxed); }

    void step(const Frame& f) {
        const int64_t gapUs = f.captureUs - lastUs_;
        lastUs_ = f.captureUs;
        if (gapUs <= 0 || gapUs > kMaxGapUs || f.ads != ads_) moves_ = seen_ = 0;
        ads_ = f.ads;
        const int last = at(head_ - 1), now = at(head_);
        const bool jumped = std::fabs(f.x - x_[last]) > kMaxStepPx || std::fabs(f.y - y_[last]) > kMaxStepPx;
        if (!f.valid || f.classId != classId_ || jumped) seen_ = 0;
        classId_ = f.classId;
        steady_ = f.firing ? 0 : std::min(steady_ + 1, kSettle);
        x_[now] = f.x;
        y_[now] = f.y;
        // Kept while no target is seen too: they still move the view.
        ownX_[now] = f.dx * f.measuredPx;
        ownY_[now] = f.dy * f.measuredPx;
        head_ = at(head_ + 1);
        moves_ = std::min(moves_ + 1, kRing);
        if (!f.valid) return;
        seen_ = std::min(seen_ + 1, kRing);
        if (seen_ <= kSpan) return;

        const int before = at(now - kSpan);
        bool added = false;
        for (int d = 0; d < kDelays && moves_ > kSpan + kMinDelay + d; ++d) {
            float ownX = 0.0f, ownY = 0.0f;
            for (int i = 0; i < kSpan; ++i) {
                const int k = at(now - kMinDelay - d - i);
                ownX += ownX_[k];
                ownY += ownY_[k];
            }
            Sums& s = sums_[f.ads][d];
            added |= add(s, x_[now] - x_[before], ownX);
            if (steady_ == kSettle) added |= add(s, y_[now] - y_[before], ownY);  // else recoil moves it too
        }
        if (added) update(f.ads);
    }

private:
    static constexpr int kRing = 32;                // power of two
    static constexpr int kSpan = 8;                 // frames a move is compared over
    static constexpr int kMinDelay = 1, kDelays = 6;  // move sent -> visible, frames
    static constexpr int kSettle = 48;              // after firing, until vertical moves count again
    static constexpr int64_t kMaxGapUs = 7000;      // a frame is missing
    static constexpr float kMaxStepPx = 24.0f;      // more between two frames is another target
    static constexpr float kMinMovePx = 10.0f;      // over kSpan frames
    // Evidence in px^2: how much the measured value counts, and how much is remembered.
    static constexpr float kPrior = 3000.0f, kMemory = 12000.0f;
    static constexpr int kMinSamples = 8;           // a delay with fewer is not judged: one sample always fits
    static constexpr float kMaxScale = 1.7f;

    struct Sums { float xy = 0.0f, xx = 0.0f, yy = 0.0f; int samples = 0; };

    static int at(int i) { return i & (kRing - 1); }

    static bool add(Sums& s, float moved, float own) {
        if (std::fabs(own) < kMinMovePx) return false;
        s.xy -= own * moved;  // our move to the right shifts the target to the left
        s.xx += own * own;
        s.yy += moved * moved;
        s.samples = std::min(s.samples + 1, kMinSamples);
        if (s.xx > kMemory) {
            const float keep = kMemory / s.xx;
            s.xy *= keep;
            s.xx *= keep;
            s.yy *= keep;
        }
        return true;
    }

    // The delay is not known; the right one leaves the least unexplained.
    void update(bool ads) {
        const Sums* best = nullptr;
        float leastError = 1.0f;
        for (const Sums& s : sums_[ads]) {
            if (s.samples < kMinSamples || !(s.yy > 0.0f && s.xy > 0.0f)) continue;
            const float error = 1.0f - s.xy * s.xy / (s.xx * s.yy);
            if (error < leastError) { leastError = error; best = &s; }
        }
        const float scale = best ? (kPrior + best->xy) / (kPrior + best->xx) : 1.0f;
        scale_[ads].store(std::clamp(scale, 1.0f, kMaxScale), std::memory_order_relaxed);
    }

    std::array<std::array<Sums, kDelays>, 2> sums_{};
    std::array<float, kRing> x_{}, y_{}, ownX_{}, ownY_{};
    int head_ = 0, seen_ = 0, moves_ = 0, steady_ = 0;
    int classId_ = -1;
    bool ads_ = false;
    int64_t lastUs_ = 0;
    std::array<std::atomic<float>, 2> scale_{1.0f, 1.0f};
};
