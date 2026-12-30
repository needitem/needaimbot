#pragma once

// ReticleTracker: while firing, the gun moves inside the view and its sight (red
// dot, or a ring around a dot) leaves the middle of the screen: about 10 px up on
// some guns, 10 px down on others. The aim controller centres the screen on the
// target, so the sight ends up over or under it.
// This finds the sight in the frame and gives the matching shoot offset.
//
// The shift repeats from spray to spray, so it is also learned against the time
// since the trigger was pulled. That covers the frames where muzzle flash hides
// the sight, about half of them. Until something is learned, and for sights that
// cannot be found (iron sights, hip fire), the configured offset is used.
//
// A gun with a measured SightPath starts from that instead, and nothing is learned:
// guns differ by 30 px, and what one taught would be wrong for the next.
//
// Right after the aim button goes down the gun is still coming up and the sight is
// not in place yet: following it, or the learned shift, would only pull the screen
// off the target. So nothing is searched, learned or shifted for the first
// `raiseMs` after the press.
//
// All coordinates are screen px from the middle of the frame, + = right / down.
// Call step() once per submitted frame, from one thread at a time.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

// Where the sight of a known gun sits after the trigger is pulled, measured from a
// recording (./gun.sh). Each value is the middle of one step; the last one stays.
struct SightPath {
    float stepS = 0.05f;
    std::vector<float> x, y;
    bool cyan = false;     // the sight is a cyan dot, not a red one
    bool empty() const { return y.empty(); }
    float at(const std::vector<float>& v, float t) const {
        const float p = std::clamp(t / stepS - 0.5f, 0.0f, static_cast<float>(v.size() - 1));
        const size_t i = std::min(static_cast<size_t>(p), v.size() - 2);
        return v[i] + (p - i) * (v[i + 1] - v[i]);
    }
};

class ReticleTracker {
public:
    enum class Kind { None, Ring, Dot };
    struct Sight { Kind kind = Kind::None; float x = 0.0f, y = 0.0f, radius = 0.0f, score = 0.0f; };
    struct Offset { float x = 0.0f, y = 0.0f; };
    struct Summary { uint32_t frames = 0, rings = 0, dots = 0; float settledY = 0.0f; bool learned = false; };

    explicit ReticleTracker(int raiseMs = 0) : raiseUs_(static_cast<int64_t>(raiseMs) * 1000) {}

    // `rgb`: packed frame, 3 (RGB) or 4 (BGRA) bytes per pixel. `fallback`: configured offset.
    // `sighted`: the button that raises the gun to the eye is down.
    Offset step(const uint8_t* rgb, int width, int height, int bytesPerPixel,
                int64_t captureUs, bool firing, bool sighted, Offset fallback,
                const SightPath* gun = nullptr) {
        if (!sighted || (gun && gun->empty())) gun = nullptr;
        const bool raised = sightRaised(captureUs, sighted);
        const bool cyanGun = gun && gun->cyan;
        if (!firing) {
            firing_ = false;
            // Still aiming: is this the red dot the gun was measured with, or another sight?
            if (cyanGun && raised) believe(findCyanDot(rgb, width, height, bytesPerPixel, 0), captureUs);
            return {};
        }
        // A long gap means frames were not submitted: treat it as a new spray.
        if (!firing_ || captureUs < lastUs_ || captureUs - lastUs_ > kMaxGapUs) {
            startUs_ = captureUs;
            live_ = {};
            strays_ = 0;
            out_ = {};
        }
        const float dt = firing_ ? std::clamp((captureUs - lastUs_) * 1e-6f, 0.0f, 0.1f) : 0.0f;
        firing_ = true;
        lastUs_ = captureUs;
        const float t = (captureUs - startUs_) * 1e-6f;

        if (!raised) { last_ = {}; return out_; }

        if (cyanGun) {
            last_ = findCyanDot(rgb, width, height, bytesPerPixel, static_cast<int>(std::lround(gun->at(gun->y, t))));
            believe(last_, captureUs);
            if (trust_ < kTrustLeast) { live_ = {}; count(Kind::None); return out_ = {}; }
        }
        const Offset base = gun ? Offset{gun->at(gun->x, t), gun->at(gun->y, t)} : learnedAt(t, fallback);
        // Muzzle sparks look like dots, so dots do not count on a sight with a ring.
        const bool cyan = gun && gun->cyan;
        const bool ringLately = !cyan && captureUs - lastRingUs_ < kRingMemoryUs;
        if (!cyan) last_ = find(rgb, width, height, bytesPerPixel, dotLately_);
        if (last_.kind == Kind::Ring) lastRingUs_ = captureUs;
        else if (last_.kind == Kind::Dot && ringLately) last_ = {};
        if (last_.kind != Kind::None) dotLately_ = last_.kind == Kind::Dot;
        bool used = false;
        if (last_.kind != Kind::None) {
            const float ex = last_.x - base.x, ey = last_.y - base.y;
            // One frame far from the current estimate is a spark or blood; several
            // in the same place are another gun.
            if (std::hypot(ex - live_.x, ey - live_.y) > kStrayPx) {
                strays_ = std::hypot(last_.x - stray_.x, last_.y - stray_.y) < kStrayPx * 0.5f ? strays_ + 1 : 1;
                stray_ = {last_.x, last_.y};
                used = strays_ >= kStraysToBelieve;
            } else {
                strays_ = 0;
                used = true;
            }
            if (used) {
                const float a = 1.0f - std::exp(-dt / kLiveTau);
                live_.x += a * (ex - live_.x);
                live_.y += a * (ey - live_.y);
                if (!gun) learn(t, fallback);
            }
        }
        if (!used) {
            const float keep = std::exp(-dt / kForgetTau);
            live_.x *= keep;
            live_.y *= keep;
        }
        count(last_.kind);
        // The controller sees a change of the offset as target motion: no jumps.
        const Offset sum{base.x + live_.x, base.y + live_.y};
        const Offset want = gun ? sum : clampOffset(sum);
        const float most = (gun ? kGunSpeed : kMaxSpeed) * dt;
        out_.x += std::clamp(want.x - out_.x, -most, most);
        out_.y += std::clamp(want.y - out_.y, -most, most);
        return out_;
    }

    const Sight& lastSight() const { return last_; }
    Summary summary() const {
        Summary s;
        s.frames = frames_.load(std::memory_order_relaxed);
        s.rings = rings_.load(std::memory_order_relaxed);
        s.dots = dots_.load(std::memory_order_relaxed);
        s.settledY = settledY_.load(std::memory_order_relaxed);
        s.learned = learned_.load(std::memory_order_relaxed);
        return s;
    }

    // `dotFirst` only saves time: the ring search is skipped when a dot is there.
    Sight find(const uint8_t* rgb, int width, int height, int bpp, bool dotFirst = false) {
        const int cx = width / 2, cy = height / 2;
        if (!rgb || (bpp != 3 && bpp != 4) || cx < kHalfW || cy < kUp || height - cy < kDown || width - cx < kHalfW) return {};
        const int ri = bpp == 4 ? 2 : 0, bi = 2 - ri;
        for (int y = 0; y < kH; ++y) {
            // The frame is in write-combined memory: byte reads there cost 0.2 ms more.
            std::memcpy(row_.data(), rgb + (static_cast<size_t>(cy - kUp + y) * width + (cx - kHalfW)) * bpp, kW * bpp);
            const uint8_t* p = row_.data();
            uint8_t* v = &bright_[y * kW];
            uint8_t* s = &red_[y * kW];
            uint8_t* n = &green_[y * kW];
            for (int x = 0; x < kW; ++x, p += bpp) {
                const int r = p[ri], g = p[1], b = p[bi], gb = std::max(g, b);
                v[x] = static_cast<uint8_t>(std::max(r, gb));
                s[x] = static_cast<uint8_t>(std::max(0, r - gb));
                n[x] = static_cast<uint8_t>(g);
            }
        }
        if (dotFirst) {
            const Sight dot = findDot();
            return dot.kind != Kind::None ? dot : findRing();
        }
        const Sight ring = findRing();
        return ring.kind != Kind::None ? ring : findDot();
    }

    // Such dots sit up to 40 px above the middle, so the window moves with the measured height.
    Sight findCyanDot(const uint8_t* rgb, int width, int height, int bpp, int aroundY) {
        const int cx = width / 2, cy = height / 2;
        if (!rgb || (bpp != 3 && bpp != 4) || cx < kHalfW || cy < kUp || height - cy < kDown || width - cx < kHalfW) return {};
        const int shift = std::clamp(aroundY, kUp - cy, height - cy - kDown);
        const int ri = bpp == 4 ? 2 : 0, bi = 2 - ri;
        for (int y = 0; y < kH; ++y) {
            std::memcpy(row_.data(), rgb + (static_cast<size_t>(cy + shift - kUp + y) * width + (cx - kHalfW)) * bpp, kW * bpp);
            const uint8_t* p = row_.data();
            uint8_t* s = &red_[y * kW];
            uint8_t* v = &bright_[y * kW];
            for (int x = 0; x < kW; ++x, p += bpp) {
                const int r = p[ri], m = std::min(p[1], p[bi]);
                v[x] = static_cast<uint8_t>(m);
                s[x] = static_cast<uint8_t>(std::max(0, m - r));
            }
        }
        // The dot glows: bright in green and blue, and darker 5 px away on every side.
        // A shoe, a sleeve or a cloud of hit effects stays bright on at least one side.
        static constexpr int kDX[8] = {5, 4, 0, -4, -5, -4, 0, 4}, kDY[8] = {0, 4, 5, 4, 0, -4, -5, -4};
        auto mean = [&](const auto& a, int x, int y, int h) {
            int s = 0;
            for (int j = y - h; j <= y + h; ++j)
                for (int i = x - h; i <= x + h; ++i) s += a[j * kW + i];
            return s / ((2 * h + 1) * (2 * h + 1));
        };
        int best = kCyanFall, bx = 0, by = 0;
        for (int y = kUp + kHighest; y <= kUp + kLowest; ++y) {
            for (int x = kHalfW - kCyanSideX; x <= kHalfW + kCyanSideX; ++x) {
                if (bright_[y * kW + x] < kCyanBright) continue;
                const int in = mean(bright_, x, y, 1);
                if (in < kCyanBright - 10) continue;
                int fall = 255;
                for (int k = 0; k < 8 && fall > best; ++k) fall = std::min(fall, in - mean(bright_, x + kDX[k], y + kDY[k], 1));
                if (fall > best && mean(red_, x, y, 2) >= kCyanTint) { best = fall; bx = x; by = y; }
            }
        }
        if (best == kCyanFall) return {};
        return {Kind::Dot, bx - kHalfW + 0.5f, by - kUp + 0.5f + shift, 0.0f, static_cast<float>(best)};
    }

private:
    static constexpr int kHalfW = 36, kUp = 42, kDown = 42, kW = 2 * kHalfW, kH = kUp + kDown;
    static constexpr int kSideX = 14, kHighest = -20, kLowest = 20;   // where a sight is looked for
    static constexpr int kMinR = 9, kMaxR = 16, kRadii = kMaxR - kMinR + 1;
    static constexpr int kAngles = 24, kHalf = kAngles / 2;
    static constexpr float kRingScore = 0.80f;
    static constexpr int kCyanFall = 14, kCyanBright = 180, kCyanTint = 12, kCyanSideX = 20;
    static constexpr float kGunSpeed = 400.0f;       // px/s, a gun whose sight path was measured
    static constexpr float kTrustTau = 0.15f, kTrustLeast = 0.35f;
    static constexpr int kDotContrast = 35, kDotTries = 4;
    static constexpr float kDotMiddle = 0.15f;       // how much brighter the middle is, of the redness
    static constexpr int kFilledRed = 60;            // mean redness inside a ring: an icon, not a sight
    static constexpr int64_t kMaxGapUs = 150000, kRingMemoryUs = 3000000;
    static constexpr float kMaxSpeed = 150.0f;       // px/s
    static constexpr float kLiveTau = 0.03f, kForgetTau = 0.25f, kLearn = 0.2f;
    static constexpr float kStrayPx = 6.0f, kMaxX = 14.0f, kMaxUp = 20.0f, kMaxDown = 20.0f;
    static constexpr int kStraysToBelieve = 4;
    static constexpr float kBin = 0.05f, kRise = 0.2f;
    static constexpr int kBins = 12;

    // Hip fire has no gun to wait for.
    bool sightRaised(int64_t captureUs, bool sighted) {
        const bool goesOn = sighted && sighted_ && captureUs >= seenUs_ && captureUs - seenUs_ <= kMaxGapUs;
        if (sighted && !goesOn) { sightedUs_ = captureUs; trust_ = 1.0f; trustUs_ = 0; }
        sighted_ = sighted;
        seenUs_ = captureUs;
        return !sighted || captureUs - sightedUs_ >= raiseUs_;
    }

    // A real dot is seen in most frames and stays in place; crosshairs and blood are not.
    void believe(const Sight& s, int64_t us) {
        const bool good = s.kind != Kind::None && std::abs(s.x) <= 14.0f &&
                          std::hypot(s.x - seenAt_.x, s.y - seenAt_.y) < 3.0f;
        seenAt_ = s.kind != Kind::None ? Offset{s.x, s.y} : Offset{99.0f, 99.0f};
        const float dt = trustUs_ && us > trustUs_ ? std::min((us - trustUs_) * 1e-6f, 0.03f) : 0.0f;
        trustUs_ = us;
        // Smoke, blood and recoil hide the dot while firing: that only counts in its favour.
        if (good || !firing_) trust_ += (1.0f - std::exp(-dt / kTrustTau)) * ((good ? 1.0f : 0.0f) - trust_);
    }

    struct Bin { float x = 0.0f, y = 0.0f; bool known = false; };

    static Offset clampOffset(Offset o) {
        return {std::clamp(o.x, -kMaxX, kMaxX), std::clamp(o.y, -kMaxUp, kMaxDown)};
    }

    Offset learnedAt(float t, Offset fallback) const {
        // Between the middles of the two nearest bins.
        const float at = std::clamp(t / kBin - 0.5f, 0.0f, kBins - 1.0f);
        const int i = std::min(kBins - 2, static_cast<int>(at));
        const Offset p = binAt(i, fallback), q = binAt(i + 1, fallback);
        const float f = at - i;
        return {p.x + f * (q.x - p.x), p.y + f * (q.y - p.y)};
    }

    Offset binAt(int i, Offset fallback) const {
        if (curve_[i].known) return {curve_[i].x, curve_[i].y};
        const float rise = std::min(1.0f, (i + 0.5f) * kBin / kRise);
        return {fallback.x * rise, fallback.y * rise};
    }

    void learn(float t, Offset fallback) {
        const int i = std::min(kBins - 1, static_cast<int>(t / kBin));
        Bin& b = curve_[i];
        if (!b.known) { const Offset o = binAt(i, fallback); b.x = o.x; b.y = o.y; b.known = true; }
        // A bin holds several frames of one spray; share the learning rate among them.
        const float a = i == kBins - 1 ? kLearn * 0.1f : kLearn * 0.25f;
        const float dx = a * (last_.x - b.x), dy = a * (last_.y - b.y);
        b.x += dx;
        b.y += dy;
        settledY_.store(curve_[kBins - 1].known ? curve_[kBins - 1].y : b.y, std::memory_order_relaxed);
        learned_.store(true, std::memory_order_relaxed);
    }

    void count(Kind k) {
        frames_.fetch_add(1, std::memory_order_relaxed);
        if (k == Kind::Ring) rings_.fetch_add(1, std::memory_order_relaxed);
        if (k == Kind::Dot) dots_.fetch_add(1, std::memory_order_relaxed);
    }

    // A thin bright circle: at 24 angles, brighter than 2.5 px further in and out.
    Sight findRing() {
        if (!tablesReady_) buildTables();
        for (int h = 0; h < kHalf; ++h) {
            const int o = across_[h];
            uint8_t* m = &ridge_[h * kW * kH];
            for (int y = 3; y < kH - 3; ++y) {
                const uint8_t* v = &bright_[y * kW];
                for (int x = 3; x < kW - 3; ++x) {
                    const int d = v[x] - std::max(v[x + o], v[x - o]);
                    m[y * kW + x] = static_cast<uint8_t>(d > 8 ? std::min(d, 40) : 0);
                }
            }
        }
        float best = 0.0f;
        int bx = 0, by = 0, br = 0;
        for (int r = 0; r < kRadii; ++r) {
            for (int y = kHighest; y <= kLowest; ++y) {
                for (int x = -kSideX; x <= kSideX; ++x) {
                    const float s = ringScore(x, y, r);
                    if (s > best) { best = s; bx = x; by = y; br = r; }
                }
            }
        }
        if (best < kRingScore) return {};
        // Class icons above enemies are red discs with a bright rim.
        int inside = 0, cells = 0;
        const int q = (kMinR + br) * 6 / 10;
        for (int y = -q; y <= q; ++y)
            for (int x = -q; x <= q; ++x)
                if (x * x + y * y <= q * q) { inside += red_[(by + kUp + y) * kW + bx + kHalfW + x]; ++cells; }
        if (inside > kFilledRed * cells) return {};
        float w = 0.0f, sx = 0.0f, sy = 0.0f;
        for (int y = by - 1; y <= by + 1; ++y) {
            for (int x = bx - 1; x <= bx + 1; ++x) {
                const float s = std::max(0.0f, ringScore(x, y, br) - (best - 0.25f));
                w += s; sx += s * x; sy += s * y;
            }
        }
        return {Kind::Ring, sx / w + 0.5f, sy / w + 0.5f, static_cast<float>(kMinR + br), best};
    }

    float ringScore(int x, int y, int r) const {
        const int c = (y + kUp) * kW + x + kHalfW;
        const auto& at = circle_[r];
        int n = 0, sum = 0;
        for (int k = 0; k < kAngles; ++k) {
            const int d = ridge_[(k % kHalf) * kW * kH + c + at[k]];
            n += d != 0;
            sum += d;
            if (k == 7 && n < 5) return 0.0f;
        }
        return n / static_cast<float>(kAngles) + sum / (400.0f * kAngles);
    }

    // A small red spot, clearly redder than what is around it. Armbands and muzzle
    // flash are too, so the best few are checked for the look of a sight.
    Sight findDot() const {
        auto box = [&](int x, int y, int h) {
            int s = 0;
            for (int j = y - h; j <= y + h; ++j)
                for (int i = x - h; i <= x + h; ++i) s += red_[j * kW + i];
            return s;
        };
        std::array<Spot, kDotTries> seen{};
        for (int n = 0; n < kDotTries; ++n) {
            Spot best{};
            for (int y = kUp + kHighest; y <= kUp + kLowest; ++y) {
                for (int x = kHalfW - kSideX; x <= kHalfW + kSideX; ++x) {
                    if (red_[y * kW + x] < kDotContrast) continue;
                    const bool tried = std::any_of(seen.begin(), seen.begin() + n, [&](const Spot& s) {
                        return std::abs(s.x - x) <= 3 && std::abs(s.y - y) <= 3; });
                    if (tried) continue;
                    const int in = box(x, y, 1), mid = box(x, y, 2), out = box(x, y, 4);
                    const int c = in / 9 - (out - mid) / 56;
                    if (c > best.contrast) best = {x, y, c};
                }
            }
            if (best.contrast < kDotContrast) return {};
            if (looksLikeSight(best.x, best.y))
                return {Kind::Dot, best.x - kHalfW + 0.5f, best.y - kUp + 0.5f, 0.0f, static_cast<float>(best.contrast)};
            seen[n] = best;
        }
        return {};
    }

    struct Spot { int x = 0, y = 0, contrast = 0; };

    // Round, 3 to 6 px, and paler in the middle than at its red rim.
    bool looksLikeSight(int bx, int by) const {
        constexpr int kReach = 8, kSide = 2 * kReach + 1;
        int peak = 0, start = 0;
        for (int y = by - 1; y <= by + 1; ++y)
            for (int x = bx - 1; x <= bx + 1; ++x)
                if (red_[y * kW + x] > peak) { peak = red_[y * kW + x]; start = (y - by + kReach) * kSide + x - bx + kReach; }
        // The connected area at least half as red as the peak.
        std::array<bool, kSide * kSide> in{};
        std::array<int, kSide * kSide> todo;
        int found = 1, x0 = kSide, x1 = 0, y0 = kSide, y1 = 0, sx = 0, sy = 0;
        todo[0] = start;
        in[start] = true;
        for (int k = 0; k < found; ++k) {
            const int x = todo[k] % kSide, y = todo[k] / kSide;
            x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y);
            if (x1 - x0 > 5 || y1 - y0 > 5) return false;
            sx += x; sy += y;
            for (int j = std::max(0, y - 1); j <= std::min(kSide - 1, y + 1); ++j) {
                for (int i = std::max(0, x - 1); i <= std::min(kSide - 1, x + 1); ++i) {
                    if (in[j * kSide + i] || red_[(by - kReach + j) * kW + bx - kReach + i] * 2 <= peak) continue;
                    in[j * kSide + i] = true;
                    todo[found++] = j * kSide + i;
                }
            }
        }
        const int w = x1 - x0 + 1, h = y1 - y0 + 1;
        if (w < 3 || h < 3 || std::abs(w - h) > 1) return false;
        const float cx = static_cast<float>(sx) / found, cy = static_cast<float>(sy) / found;
        int middle = 0, rim = 0, nm = 0, nr = 0;
        for (int y = static_cast<int>(cy) - 2; y <= static_cast<int>(cy) + 3; ++y) {
            for (int x = static_cast<int>(cx) - 2; x <= static_cast<int>(cx) + 3; ++x) {
                const float d = std::hypot(x - cx, y - cy);
                const int g = green_[(by - kReach + y) * kW + bx - kReach + x];
                if (d <= 1.0f) { middle += g; ++nm; }
                else if (d > 1.3f && d <= 2.3f) { rim += g; ++nr; }
            }
        }
        return nm && nr && static_cast<float>(middle) / nm - static_cast<float>(rim) / nr >= kDotMiddle * peak;
    }

    void buildTables() {
        // Angle k + 12 is opposite to k: same direction across the line.
        for (int k = 0; k < kAngles; ++k) {
            const double a = 2.0 * 3.14159265358979 * k / kAngles;
            if (k < kHalf)
                across_[k] = static_cast<int>(std::lround(2.5 * std::sin(a))) * kW + static_cast<int>(std::lround(2.5 * std::cos(a)));
            for (int r = 0; r < kRadii; ++r)
                circle_[r][k] = static_cast<int>(std::lround((kMinR + r) * std::sin(a))) * kW
                              + static_cast<int>(std::lround((kMinR + r) * std::cos(a)));
        }
        tablesReady_ = true;
    }

    alignas(64) std::array<uint8_t, kW * 4> row_{};
    float trust_ = 1.0f;            // that the sight on screen is the gun's own red dot
    int64_t trustUs_ = 0;
    Offset seenAt_{99.0f, 99.0f};
public:
    float trust() const { return trust_; }
private:
    std::array<uint8_t, kW * kH> bright_{}, red_{}, green_{};
    std::array<uint8_t, kHalf * kW * kH> ridge_{};
    std::array<int, kHalf> across_{};
    std::array<std::array<int, kAngles>, kRadii> circle_{};
    bool tablesReady_ = false;

    std::array<Bin, kBins> curve_{};
    Offset live_{}, stray_{}, out_{};
    Sight last_{};
    int strays_ = 0;
    bool firing_ = false, dotLately_ = false;
    const int64_t raiseUs_;
    bool sighted_ = false;
    int64_t sightedUs_ = 0, seenUs_ = 0;
    int64_t startUs_ = 0, lastUs_ = 0, lastRingUs_ = -kRingMemoryUs;

    std::atomic<uint32_t> frames_{0}, rings_{0}, dots_{0};
    std::atomic<float> settledY_{0.0f};
    std::atomic<bool> learned_{false};
};
