#pragma once

// RecoilLearner: learns each gun's vertical recoil during normal play and emits
// the matching downward move just before the kick becomes visible.
//
// The aim controller can only react to a kick after it is on screen, one display
// delay late, on every shot. Recoil repeats from spray to spray, so it can be fed
// forward instead:
//   recoil(k) = where the target went on screen + what we moved meanwhile,
// k = time since the trigger was pulled. Adding our own moves back makes the
// estimate independent of how much of the recoil was already being cancelled.
//
// It adapts on its own, nothing is configured per gun:
//  - each pattern carries two confidences, regressions of the latest sprays on
//    what it predicted: one for the steady climb, one for the kick of each shot.
//    Recoil that does not repeat drives them to 0 = plain controller.
//  - up to kMaxPatterns guns are remembered. A spray starts on the last one used
//    and switches once the first shots look more like another.
// Only ever moves down, and only while a target is being tracked.
//
// Its moves are added after the controller and not reported to it: the controller
// then sees recoil that has simply become smaller. recoil_store.hpp keeps the
// patterns between runs.
//
// step() must be called once per completed frame, in order, from one thread.
// summary() may be called from any thread.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

class RecoilLearner {
public:
    struct Frame {
        int64_t captureUs = 0;    // capture stamp of the frame
        bool aiming = false;      // moves are being sent for this frame
        bool firing = false;      // left button when the frame was submitted
        bool ads = false;         // right button (its own in-game sensitivity)
        bool hasTarget = false;
        int classId = -1;
        float top = 0.0f;         // target box edges, screen px, + = down
        float bottom = 0.0f;
        float viewHeight = 0.0f;  // height of the captured area, screen px (0 = unknown)
        int controllerDy = 0;     // counts the controller sends for this frame
        float pxPerCount = 1.0f;
    };
    struct Summary { int patterns = 0; int active = 0; int confidencePct = 0; };

    RecoilLearner() { patterns_.reserve(kMaxPatterns); }

    // Returns the extra downward counts to add to this frame's move (>= 0).
    int step(const Frame& f) {
        const int64_t gapUs = f.captureUs - lastUs_;
        const bool contiguous = lastUs_ != 0 && gapUs > 0 && gapUs < kMaxGapUs;
        if (!contiguous) {
            finishSpray();
            inflightCount_ = 0;
            ownPx_ = 0.0;
        }
        lastUs_ = f.captureUs;
        landOwnMoves(f.captureUs);
        if (f.hasTarget) locateTarget(f);

        if (active_ && (!f.aiming || f.ads != ads_)) finishSpray();
        if (active_ && f.firing && releasedAt_ >= 0) finishSpray();  // pulled again
        // The trigger edge must have been seen, or k has no meaning.
        if (!active_ && f.firing && !wasFiring_ && contiguous && f.aiming) beginSpray(f);
        wasFiring_ = f.firing;

        int extra = 0;
        if (active_) {
            const int k = static_cast<int>(std::lround((f.captureUs - startUs_) / kBinUs));
            if (!f.firing && releasedAt_ < 0) releasedAt_ = k;
            if (k >= kBins || (releasedAt_ >= 0 && k >= releasedAt_ + kDelayBins)) {
                finishSpray();
            } else {
                if (f.hasTarget) observe(k);
                if (f.firing) extra = feedForward(k, f.pxPerCount);
            }
        }
        const double sentPx = f.aiming ? (f.controllerDy + extra) * static_cast<double>(f.pxPerCount) : 0.0;
        if (sentPx != 0.0) {
            if (inflightCount_ == kInflight) landOldest();
            inflight_[inflightCount_++] = {f.captureUs, sentPx};
        }
        return extra;
    }

    Summary summary() const {
        const uint32_t s = summary_.load(std::memory_order_relaxed);
        return {static_cast<int>(s >> 16), static_cast<int>((s >> 8) & 0xff), static_cast<int>(s & 0xff)};
    }

    // Patterns worth keeping, oldest first; empty if nothing was learned since the
    // start or none qualifies. serialize() and restore() must not overlap step().
    std::string serialize() const {
        if (!learned_) return {};
        std::vector<const Pattern*> keep;
        for (const Pattern& p : patterns_) {
            const bool repeated = *std::max_element(p.seen.begin(), p.seen.end()) >= kMinSavedSprays;
            if (repeated && Pattern::ratio(p.climbXY, p.climbXX) >= kMinSavedClimb) keep.push_back(&p);
        }
        if (keep.empty()) return {};
        std::sort(keep.begin(), keep.end(), [](const Pattern* a, const Pattern* b) { return a->lastUse < b->lastUse; });
        SavedHeader header;
        header.count = static_cast<uint32_t>(keep.size());
        std::string out(reinterpret_cast<const char*>(&header), sizeof(header));
        for (const Pattern* p : keep) {
            SavedPattern s{{p->climbXY, p->climbXX, p->shapeXY, p->shapeXX}, p->slope, p->seen};
            for (int k = 0; k < kBins; ++k) {
                if (s.seen[k] < 2) { s.seen[k] = 0; s.slope[k] = 0.0f; }  // seen once: not confirmed
            }
            out.append(reinterpret_cast<const char*>(&s), sizeof(s));
        }
        return out;
    }

    // Replaces the patterns with saved ones. False, and nothing changed, if the
    // data does not fit this version or holds impossible values.
    bool restore(std::string_view data) {
        SavedHeader header;
        const SavedHeader expected;
        if (data.size() < sizeof(header)) return false;
        std::memcpy(&header, data.data(), sizeof(header));
        if (header.magic != expected.magic || header.version != expected.version || header.bins != expected.bins ||
            header.count == 0 || header.count > static_cast<uint32_t>(kMaxPatterns) ||
            data.size() != sizeof(header) + header.count * sizeof(SavedPattern)) return false;
        std::vector<Pattern> loaded(header.count);
        for (uint32_t i = 0; i < header.count; ++i) {
            SavedPattern s;
            std::memcpy(&s, data.data() + sizeof(header) + i * sizeof(s), sizeof(s));
            for (const float v : s.sums) if (!(std::fabs(v) < 1e6f)) return false;
            for (const float v : s.slope) if (!(std::fabs(v) <= kMaxSlope)) return false;
            Pattern& p = loaded[i];
            p.slope = s.slope;
            p.seen = s.seen;
            // Half weight: the game may have been patched, new sprays decide soon.
            p.climbXY = 0.5f * s.sums[0];
            p.climbXX = 0.5f * s.sums[1];
            p.shapeXY = 0.5f * s.sums[2];
            p.shapeXX = 0.5f * s.sums[3];
            p.lastUse = i + 1;
        }
        patterns_ = std::move(loaded);
        patterns_.reserve(kMaxPatterns);
        for (Pattern& p : patterns_) updateFeed(p);
        useClock_ = header.count;
        lastPattern_ = selected_ = -1;  // which gun is in hand is not known yet
        active_ = learned_ = false;
        summary_.store(static_cast<uint32_t>(patterns_.size()) << 16, std::memory_order_relaxed);
        return true;
    }

private:
    static constexpr double kBinUs = 1e6 / 240.0;
    static constexpr int kBins = 960;               // 4 s, longer than a magazine
    // Move sent -> visible, rounded up: 11.6 ms was measured on the rig (2.8 bins), and
    // assuming too long costs less than too short. Simulated with true delays of 2..5 bins.
    static constexpr int kDelayBins = 4;
    static constexpr int64_t kMaxGapUs = 50000;
    static constexpr int kMaxMissBins = 6;          // detection gap that is bridged
    static constexpr int kMaxPatterns = 12;         // a gun can take several (attachments, short bursts)
    static constexpr int kInflight = 32;
    static constexpr int kMinLearnBins = 48;        // shorter sprays only adjust confidence
    static constexpr int kMinScoreBins = 16;
    static constexpr int kSelectAfterBins = 20 + kDelayBins;
    static constexpr int kDoubtAfterBins = 40 + kDelayBins;
    static constexpr int kSlopeSpan = 6;
    static constexpr int kClimbHalf = 12;           // +-50 ms: steady climb vs single shots
    static constexpr float kMaxSlope = 6.0f;        // px per bin
    static constexpr double kMaxOwedPx = 4.0;
    static constexpr float kLearnRate = 0.25f;
    static constexpr float kNewPatternError = 0.7f; // unexplained share that makes a new gun
    static constexpr float kSwitchMargin = 0.9f;
    static constexpr float kConfidenceMemory = 0.6f;
    // Trust in a pattern seen once, so that the second spray already uses it. Half
    // the weight of a real comparison: a bad first spray is forgotten quickly.
    static constexpr float kFirstClimb = 0.8f, kFirstShape = 0.4f, kFirstWeight = 0.5f;
    static constexpr int kMinSavedSprays = 3;
    static constexpr float kMinSavedClimb = 0.3f;

    using Series = std::array<float, kBins>;
    using Mask = std::array<uint8_t, kBins>;

    struct Pattern {
        Series slope{};       // learned recoil, px per bin
        Series feed{};        // what is sent: slope weighted by the confidences
        std::array<uint16_t, kBins> seen{};
        // Regression sums of observed on predicted: overall climb / per-shot shape.
        float climbXY = 0, climbXX = 0, shapeXY = 0, shapeXX = 0;
        uint64_t lastUse = 0;
        float score = 0;
        static float ratio(float xy, float xx) { return xx > 0 ? std::clamp(xy / xx, 0.0f, 1.0f) : 0.0f; }
        float shapeGain() const { return ratio(shapeXY, shapeXX); }
        // Shots that come at another moment say little about the climb, so they
        // hold back at most half of it.
        float climbGain() const { return ratio(climbXY, climbXX) * (0.5f + 0.5f * shapeGain()); }
    };
    struct Move { int64_t us; double px; };

    // On disk. The slopes are screen px per bin: they do not depend on the mouse
    // sensitivity or the capture size.
    struct SavedHeader { uint32_t magic = 0x4C435252u, version = 1, bins = kBins, count = 0; };  // "RRCL"
    struct SavedPattern { std::array<float, 4> sums; Series slope; std::array<uint16_t, kBins> seen; };
    static_assert(sizeof(SavedPattern) == 16 + 6 * kBins, "no padding in the file format");

public:
    static constexpr size_t kMaxSavedBytes = sizeof(SavedHeader) + kMaxPatterns * sizeof(SavedPattern);

private:

    void landOldest() {
        ownPx_ += inflight_[0].px;
        std::copy(inflight_.begin() + 1, inflight_.begin() + inflightCount_, inflight_.begin());
        --inflightCount_;
    }
    void landOwnMoves(int64_t nowUs) {
        while (inflightCount_ > 0 && inflight_[0].us + (kDelayBins - 0.5) * kBinUs <= nowUs) landOldest();
    }

    // Target position that ignores the crop edge. A close target sticks out of the
    // captured area, the box is cut there, and its centre then moves less than the
    // target does; rebuild it from the edge that is still visible.
    void locateTarget(const Frame& f) {
        constexpr float kEdge = 1.5f;
        const float height = f.bottom - f.top;
        const bool cutTop = f.viewHeight > 0.0f && f.top <= kEdge;
        const bool cutBottom = f.viewHeight > 0.0f && f.bottom >= f.viewHeight - kEdge;
        const bool cut = cutTop || cutBottom;
        const bool fresh = f.classId != boxClass_ || boxHeight_ <= 0.0f ||
            (!cut && std::fabs(height - boxHeight_) > 0.35f * std::max(height, boxHeight_)) ||
            height > 1.35f * boxHeight_;
        boxClass_ = f.classId;
        if (fresh) boxHeight_ = height;
        else if (!cut) boxHeight_ += 0.2f * (height - boxHeight_);
        targetJumped_ = targetJumped_ || fresh;
        targetY_ = cutTop == cutBottom ? 0.5f * (f.top + f.bottom)
                 : cutBottom           ? f.top + 0.5f * boxHeight_
                                       : f.bottom - 0.5f * boxHeight_;
    }

    void beginSpray(const Frame& f) {
        active_ = true;
        startUs_ = f.captureUs;
        ads_ = f.ads;
        releasedAt_ = lastSeen_ = -1;
        fedTo_ = kDelayBins - 1;
        discontinuityAt_ = 0;
        carry_ = 0.0;
        targetJumped_ = false;
        zeroScore_ = 0.0f;
        selected_ = lastPattern_;
        for (Pattern& p : patterns_) p.score = 0.0f;
        known_.fill(0);
    }

    void observe(int k) {
        const double raw = targetY_ + ownPx_;
        if (lastSeen_ < 0) {
            offset_ = raw;
            path_[k] = 0.0f;
            discontinuityAt_ = k;
        } else {
            const int gap = k - lastSeen_;
            if (gap <= 0) return;  // two frames in one bin
            // Another target, or head <-> body: the step is not recoil.
            const bool same = !targetJumped_ && gap <= kMaxMissBins &&
                std::fabs(raw - lastRaw_) <= 12.0 + 4.0 * (gap - 1);
            if (!same) {
                offset_ += raw - lastRaw_;
                discontinuityAt_ = k;
            }
            const float from = path_[lastSeen_], to = static_cast<float>(raw - offset_);
            for (int i = 1; i <= gap; ++i) {
                path_[lastSeen_ + i] = from + (to - from) * i / gap;
                known_[lastSeen_ + i] = same;
            }
        }
        known_[k] = known_[k] || lastSeen_ < 0;
        lastSeen_ = k;
        lastRaw_ = raw;
        targetJumped_ = false;
        if (k - kSlopeSpan >= discontinuityAt_ && k - kSlopeSpan >= kDelayBins) scorePatterns(k);
    }

    void scorePatterns(int k) {
        const float seen = (path_[k] - path_[k - kSlopeSpan]) / kSlopeSpan;
        zeroScore_ += seen * seen;
        int best = -1;
        for (int j = 0; j < static_cast<int>(patterns_.size()); ++j) {
            Pattern& p = patterns_[j];
            float predicted = 0.0f;
            for (int i = 0; i < kSlopeSpan; ++i) predicted += p.slope[k - i];
            predicted /= kSlopeSpan;
            p.score += (seen - predicted) * (seen - predicted);
            if (best < 0 || p.score < patterns_[best].score) best = j;
        }
        if (k >= kSelectAfterBins && best >= 0 && best != selected_ &&
            (selected_ < 0 || patterns_[best].score < kSwitchMargin * patterns_[selected_].score)) {
            selected_ = best;
            carry_ = 0.0;
        }
    }

    int feedForward(int k, float pxPerCount) {
        const int to = std::min(k + kDelayBins, kBins - 1);
        const int from = std::max(fedTo_ + 1, to - kMaxMissBins);
        fedTo_ = to;
        if (selected_ < 0 || lastSeen_ < 0 || k - lastSeen_ > kMaxMissBins || !(pxPerCount > 0.0f)) return 0;
        const Pattern& p = patterns_[selected_];
        if (k > kDoubtAfterBins && p.score > zeroScore_) return 0;  // worse than assuming no recoil
        double px = 0.0;
        for (int i = from; i <= to; ++i) px += p.feed[i];
        // Never moves up, but owes the negative part: dropping it would add up
        // the noise of the pattern to a constant pull.
        const double counts = px / pxPerCount + carry_;
        const int whole = std::max(0, static_cast<int>(counts));
        carry_ = std::max(counts - whole, -kMaxOwedPx / pxPerCount);
        return whole;
    }

    // Centred moving average over the bins in `use`.
    static void smooth(const Series& in, const Mask& use, int n, int half, Series& out) {
        for (int k = 0; k < n; ++k) {
            float sum = 0.0f;
            int count = 0;
            for (int i = std::max(0, k - half); i <= std::min(n - 1, k + half); ++i) {
                if (use[i]) { sum += in[i]; ++count; }
            }
            out[k] = count ? sum / count : 0.0f;
        }
    }

    void finishSpray() {
        if (!active_) return;
        active_ = false;
        const int n = lastSeen_ + 1;
        Mask& use = use_;
        use.fill(0);
        int valid = 0;
        for (int k = 2; k + 1 < n; ++k) {
            // All four: path_[k - 2] is left over from an older spray if it was not seen.
            if (!(known_[k - 2] && known_[k - 1] && known_[k] && known_[k + 1])) continue;
            observed_[k] = std::clamp((path_[k + 1] - path_[k - 2]) / 3.0f, -kMaxSlope, kMaxSlope);
            use[k] = 1;
            ++valid;
        }
        if (valid < kMinScoreBins) return;
        int j = selected_;
        bool first = false;
        if (valid >= kMinLearnBins) {
            j = closestPattern(n);
            if (j < 0) {
                first = true;
                if (static_cast<int>(patterns_.size()) < kMaxPatterns) {
                    patterns_.emplace_back();
                    j = static_cast<int>(patterns_.size()) - 1;
                } else {
                    j = 0;
                    for (int q = 1; q < kMaxPatterns; ++q) if (patterns_[q].lastUse < patterns_[j].lastUse) j = q;
                    patterns_[j] = Pattern();
                }
            }
        }
        if (j < 0) return;
        Pattern& p = patterns_[j];
        updateConfidence(p, n);
        if (valid >= kMinLearnBins) {
            for (int k = 0; k < n; ++k) {
                if (!use[k]) continue;
                if (p.seen[k] < 1000) ++p.seen[k];
                p.slope[k] += std::max(1.0f / p.seen[k], kLearnRate) * (observed_[k] - p.slope[k]);
            }
            p.lastUse = ++useClock_;
            lastPattern_ = j;
            learned_ = true;
        }
        if (first) trustFirstSpray(p);
        updateFeed(p);
        summary_.store(static_cast<uint32_t>(patterns_.size()) << 16 | static_cast<uint32_t>(j + 1) << 8 |
                           static_cast<uint32_t>(std::lround(100.0f * p.climbGain())),
                       std::memory_order_relaxed);
    }

    // Splits the pattern into its steady climb (a_) and the rest, over seen bins (both_).
    void splitPattern(const Pattern& p) {
        for (int k = 0; k < kBins; ++k) both_[k] = p.seen[k] > 0;
        smooth(p.slope, both_, kBins, kClimbHalf, a_);
    }

    void trustFirstSpray(Pattern& p) {
        splitPattern(p);
        float climb = 0.0f, shape = 0.0f;
        for (int k = 0; k < kBins; ++k) {
            if (!both_[k]) continue;
            climb += a_[k] * a_[k];
            shape += (p.slope[k] - a_[k]) * (p.slope[k] - a_[k]);
        }
        p.climbXX = kFirstWeight * climb;
        p.climbXY = kFirstClimb * p.climbXX;
        p.shapeXX = kFirstWeight * shape;
        p.shapeXY = kFirstShape * p.shapeXX;
    }

    void updateFeed(Pattern& p) {
        splitPattern(p);
        const float climb = p.climbGain(), shape = p.shapeGain();
        for (int k = 0; k < kBins; ++k) {
            p.feed[k] = both_[k] ? climb * a_[k] + shape * (p.slope[k] - a_[k]) : 0.0f;
        }
    }

    // Pattern that explains this spray, or -1 if none does.
    int closestPattern(int n) {
        smooth(observed_, use_, n, 2, a_);
        int best = -1;
        float bestError = kNewPatternError;
        for (int j = 0; j < static_cast<int>(patterns_.size()); ++j) {
            const Pattern& p = patterns_[j];
            smooth(p.slope, use_, n, 2, b_);
            float error = 0.0f, total = 1e-9f;
            for (int k = 0; k < n; ++k) {
                if (!use_[k] || !p.seen[k]) continue;
                error += (a_[k] - b_[k]) * (a_[k] - b_[k]);
                total += a_[k] * a_[k];
            }
            if (total > 1e-6f && error / total < bestError) { bestError = error / total; best = j; }
        }
        return best;
    }

    void updateConfidence(Pattern& p, int n) {
        Mask& both = both_;
        int count = 0;
        for (int k = 0; k < n; ++k) count += both[k] = use_[k] && p.seen[k];
        if (count < kMinScoreBins) return;
        smooth(observed_, both, n, kClimbHalf, a_);
        smooth(p.slope, both, n, kClimbHalf, b_);
        float cxy = 0, cxx = 0, sxy = 0, sxx = 0;
        for (int k = 0; k < n; ++k) {
            if (!both[k]) continue;
            cxy += b_[k] * a_[k];
            cxx += b_[k] * b_[k];
            sxy += (p.slope[k] - b_[k]) * (observed_[k] - a_[k]);
            sxx += (p.slope[k] - b_[k]) * (p.slope[k] - b_[k]);
        }
        p.climbXY = kConfidenceMemory * p.climbXY + cxy;
        p.climbXX = kConfidenceMemory * p.climbXX + cxx;
        p.shapeXY = kConfidenceMemory * p.shapeXY + sxy;
        p.shapeXX = kConfidenceMemory * p.shapeXX + sxx;
    }

    std::vector<Pattern> patterns_;
    int lastPattern_ = -1;
    uint64_t useClock_ = 0;
    bool learned_ = false;  // since the start or the last restore

    int64_t lastUs_ = 0;
    bool wasFiring_ = false;
    std::array<Move, kInflight> inflight_{};
    int inflightCount_ = 0;
    double ownPx_ = 0.0;  // our moves that are already visible

    int boxClass_ = -1;
    float boxHeight_ = 0.0f;  // of the whole target, also while it is cut
    float targetY_ = 0.0f;
    bool targetJumped_ = false;

    // Current spray
    bool active_ = false, ads_ = false;
    int64_t startUs_ = 0;
    int releasedAt_ = -1, lastSeen_ = -1, fedTo_ = 0, discontinuityAt_ = 0, selected_ = -1;
    float zeroScore_ = 0.0f;
    double offset_ = 0.0, lastRaw_ = 0.0, carry_ = 0.0;
    Series path_{};
    Mask known_{};

    // Scratch for finishSpray (kept off the callback thread's stack)
    Series observed_{}, a_{}, b_{};
    Mask use_{}, both_{};

    std::atomic<uint32_t> summary_{0};
};
