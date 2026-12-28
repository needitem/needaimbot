#pragma once

// GunRecoil: cancels the measured recoil of the chosen gun while no target is
// detected. With a target the aim controller sees the kick and corrects it, so
// nothing is added then.
//
// The curve is measured once per gun (./gun.sh measure) and stored in
// guns/<profile>.json: how far the scene has moved on screen, in px, against the
// time since the trigger was pulled. Nothing is learned or guessed while playing.
// The file is read again when it changes, so the gun can be switched mid-game.
// It may also hold where the sight sits while firing, for ReticleTracker.
//
// step() runs on the completion worker only; the curve may be swapped from the
// main loop at any time, and current() read from any thread.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include "json.hpp"
#include "reticle_tracker.hpp"  // SightPath

class GunRecoil {
public:
    struct Curve {
        std::string name;
        float stepS = 0.025f;
        std::vector<float> up, side;  // px at 0, stepS, 2 * stepS ... ; + = scene moved down / right
        SightPath sight;              // empty if it was not measured
        float at(const std::vector<float>& v, float t) const {
            const float x = std::clamp(t / stepS, 0.0f, static_cast<float>(v.size() - 1));
            const size_t i = std::min(static_cast<size_t>(x), v.size() - 2);
            return v[i] + (x - i) * (v[i + 1] - v[i]);
        }
    };
    struct Frame {
        int64_t captureUs = 0;
        bool aiming = false, firing = false, ads = false, hasTarget = false;
        float pxPerCount = 1.0f;
    };
    struct Move { int dx = 0, dy = 0; };

    explicit GunRecoil(std::filesystem::path file) : file_(std::move(file)) { reloadIfChanged(); }

    Move step(const Frame& f) {
        const int64_t gap = f.captureUs - lastUs_;
        const bool on = f.aiming && f.firing && f.ads;
        const bool goesOn = on && firing_ && gap >= 0 && gap <= kMaxGapUs;
        lastUs_ = f.captureUs;
        firing_ = on;
        if (!on) return {};
        if (!goesOn) {
            startUs_ = f.captureUs;
            doneS_ = kDelayS;
            restX_ = restY_ = 0.0f;
        }
        const float t = (f.captureUs - startUs_) * 1e-6f + kDelayS;  // when this move will be seen
        const float from = doneS_;
        doneS_ = t;
        const std::shared_ptr<const Curve> c = std::atomic_load(&curve_);
        if (!c || !(f.pxPerCount > 0.0f)) return {};
        if (f.hasTarget) { restX_ = restY_ = 0.0f; return {}; }
        Move m;
        m.dx = whole(restX_, (c->at(c->side, t) - c->at(c->side, from)) / f.pxPerCount);
        m.dy = whole(restY_, (c->at(c->up, t) - c->at(c->up, from)) / f.pxPerCount);
        return m;
    }

    std::shared_ptr<const Curve> current() const { return std::atomic_load(&curve_); }

    // Name of the gun in use, empty if none.
    std::string active() const {
        const auto c = std::atomic_load(&curve_);
        return c ? c->name : std::string();
    }

    // Main loop only. A missing file or "active": "" turns it off; a damaged one too.
    void reloadIfChanged() {
        std::error_code ec;
        const auto stamp = std::filesystem::last_write_time(file_, ec);
        if (ec) {
            if (seen_) std::atomic_store(&curve_, std::shared_ptr<const Curve>());
            seen_ = false;
            return;
        }
        if (seen_ && stamp == stamp_) return;
        seen_ = true;
        stamp_ = stamp;
        std::string error;
        auto c = read(file_, error);
        std::atomic_store(&curve_, c);
        if (!error.empty()) std::cerr << "\n[Gun] " << file_.string() << ": " << error << " - recoil off" << std::endl;
        else {
            std::cout << "\n[Gun] Recoil: " << (c ? c->name : std::string("off"));
            if (c && !c->sight.empty()) std::cout << ", sight " << std::showpos << std::lround(c->sight.y.back()) << std::noshowpos << " px";
            std::cout << std::endl;
        }
    }

private:
    static constexpr float kDelayS = 0.0185f;       // move sent -> visible
    static constexpr int64_t kMaxGapUs = 100000;
    static constexpr int kMaxCounts = 60;           // per frame; the rest follows in the next ones
    static constexpr float kMaxPx = 3000.0f;
    static constexpr float kMaxSightPx = 45.0f;

    static int whole(float& rest, float counts) {
        rest += counts;
        const int n = std::clamp(static_cast<int>(std::lround(rest)), -kMaxCounts, kMaxCounts);
        rest -= n;
        return n;
    }

    static std::shared_ptr<const Curve> read(const std::filesystem::path& path, std::string& error) {
        try {
            std::ifstream in(path);
            const nlohmann::json j = nlohmann::json::parse(in);
            const std::string name = j.value("active", std::string());
            if (name.empty()) return nullptr;
            const auto& g = j.at("guns").at(name);
            auto c = std::make_shared<Curve>();
            c->name = name;
            c->stepS = g.at("step_ms").get<float>() * 1e-3f;
            c->up = g.at("up").get<std::vector<float>>();
            c->side = g.at("side").get<std::vector<float>>();
            const auto bad = [](const std::vector<float>& v) {
                return v.size() < 2 || v.size() > 2000 ||
                       std::any_of(v.begin(), v.end(), [](float x) { return !(std::fabs(x) <= kMaxPx); });
            };
            if (!(c->stepS >= 0.005f && c->stepS <= 0.2f) || bad(c->up) || bad(c->side)) {
                error = "values of \"" + name + "\" are out of range";
                return nullptr;
            }
            if (g.contains("sight_y")) {
                SightPath s;
                s.stepS = g.at("sight_ms").get<float>() * 1e-3f;
                s.x = g.at("sight_x").get<std::vector<float>>();
                s.y = g.at("sight_y").get<std::vector<float>>();
                const auto off = [](const std::vector<float>& v) {
                    return v.size() < 2 || v.size() > 200 ||
                           std::any_of(v.begin(), v.end(), [](float x) { return !(std::fabs(x) <= kMaxSightPx); });
                };
                if (!(s.stepS >= 0.005f && s.stepS <= 0.5f) || off(s.x) || off(s.y) || s.x.size() != s.y.size()) {
                    error = "sight values of \"" + name + "\" are out of range";
                    return nullptr;
                }
                s.cyan = g.value("sight_color", std::string()) == "cyan";
                c->sight = std::move(s);
            }
            return c;
        } catch (const std::exception& e) {
            error = e.what();
            return nullptr;
        }
    }

    std::filesystem::path file_;
    std::filesystem::file_time_type stamp_{};
    bool seen_ = false;
    std::shared_ptr<const Curve> curve_;

    int64_t lastUs_ = 0, startUs_ = 0;
    bool firing_ = false;
    float doneS_ = 0.0f, restX_ = 0.0f, restY_ = 0.0f;
};
