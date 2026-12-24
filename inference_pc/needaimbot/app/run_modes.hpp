#pragma once

// Standalone run modes (--button-test, --collect-calib, --measure-sens) extracted from main().
// Header-only, following the existing needaimbot/app/ convention.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "config.hpp"
#include "runtime_options.hpp"
#include "pipeline_metrics.hpp"  // g_running
#include "../mouse/MakcuConnection.h"
#include "../mouse/controller.h"   // button masks
#include "../capture/udp_capture.h"
#include "step_frame_recorder.hpp"

inline int runButtonTest(Config& cfg) {
    std::cout << "[ButtonTest] Opening Makcu at " << cfg.makcuPort
              << " (baudrate: " << cfg.makcuBaudrate << ")" << std::endl;
    MakcuConnection makcu(cfg.makcuPort, cfg.makcuBaudrate);
    if (!makcu.isOpen()) {
        std::cerr << "[ButtonTest] Failed to open Makcu" << std::endl;
        return 1;
    }

    auto printButtonMask = [](uint8_t mask) {
        std::cout << "\r[ButtonTest] mask=0x"
                  << std::hex << std::uppercase << std::setw(2) << std::setfill('0')
                  << static_cast<int>(mask)
                  << std::dec << std::nouppercase << std::setfill(' ')
                  << " L:" << ((mask & controller::kMakcuLeftMask) ? "ON " : "OFF")
                  << " R:" << ((mask & controller::kMakcuRightMask) ? "ON " : "OFF")
                  << " M:" << ((mask & controller::kMakcuMiddleMask) ? "ON " : "OFF")
                  << " S1:" << ((mask & controller::kMakcuSide1Mask) ? "ON " : "OFF")
                  << " S2:" << ((mask & controller::kMakcuSide2Mask) ? "ON " : "OFF")
                  << "    " << std::flush;
    };

    std::cout << "[ButtonTest] Press mouse buttons. Ctrl+C to exit." << std::endl;
    uint64_t lastSeq = makcu.buttonSequence();
    uint8_t lastMask = makcu.buttonMask();
    printButtonMask(lastMask);
    while (g_running.load(std::memory_order_relaxed)) {
        makcu.waitForButtonEvent(lastSeq, 1000);
        const uint64_t seq = makcu.buttonSequence();
        const uint8_t mask = makcu.buttonMask();
        if (seq != lastSeq || mask != lastMask) {
            lastSeq = seq;
            lastMask = mask;
            printButtonMask(mask);
        }
    }
    std::cout << std::endl;
    return 0;
}

inline int runCollectCalib(Config& cfg, const RuntimeOptions& opts) {
    const int target = opts.collectCalibCount;
    std::error_code ec;
    std::filesystem::create_directories(opts.collectCalibDir, ec);
    UDPCapture cap;
    if (!cap.Initialize(cfg.udpPort) || !cap.StartCapture()) {
        std::cerr << "[Collect] Failed to start UDP capture on port " << cfg.udpPort << std::endl;
        return 1;
    }
    std::cout << "[Collect] Saving up to " << target << " unique RGB frames to "
              << opts.collectCalibDir.string() << std::endl;
    std::cout << "[Collect] Play the game normally (move around, aim at enemies). Ctrl+C to stop early." << std::endl;
    int saved = 0;
    uint64_t lastFid = UINT64_MAX;
    while (g_running.load(std::memory_order_relaxed) && saved < target) {
        cap.SendFrameCredit(0, 2);  // keep the Game PC streaming
        void* px = nullptr;
        unsigned int w = 0, h = 0;
        uint64_t fid = 0;
        int bi = -1;
        uint8_t bpp = 3, fmt = UDP_PIXEL_FORMAT_RGB;
        const bool got = cap.AcquireFramePinned(&px, &w, &h, &fid, &bi, 200, &bpp, &fmt);
        if (got) {
            const bool valid = px && w != 0 && h != 0 && fmt == UDP_PIXEL_FORMAT_RGB && bpp == 3;
            if (valid && fid != lastFid) {  // skip duplicate (latest-frame) re-reads
                lastFid = fid;
                std::ostringstream name;
                name << "f" << std::setw(6) << std::setfill('0') << saved
                     << "_" << w << "x" << h << "_rgb.bin";
                std::ofstream of((opts.collectCalibDir / name.str()).string(),
                                 std::ios::binary);
                if (of) {
                    of.write(reinterpret_cast<const char*>(px),
                             static_cast<std::streamsize>(static_cast<size_t>(w) * h * 3));
                    ++saved;
                    if (saved % 25 == 0 || saved == target) {
                        std::cout << "\r[Collect] " << saved << "/" << target << std::flush;
                    }
                }
            }
            if (bi >= 0) cap.ReleaseFrame(bi);
        }
    }
    std::cout << "\n[Collect] Saved " << saved << " frames to "
              << opts.collectCalibDir.string() << std::endl;
    cap.StopCapture();
    return 0;
}

// Measures in-game mouse sensitivity from the background: nudges the mouse left and
// right while an aim key is held and records the frames around each nudge. Thumb
// (Side2) = normal sensitivity, right button = aiming sensitivity. No engine and no
// aim controller are loaded, so nothing else moves the mouse. tools/sens.py runs
// this and turns the recording into config values.
inline int runMeasureSens(Config& cfg, const std::string& outPath) {
    constexpr int kStepCounts = 12;
    constexpr int kStepsPerButton = 80;
    constexpr auto kStepPeriod = std::chrono::milliseconds(100);
    constexpr auto kSettle = std::chrono::milliseconds(500);    // sights fully up
    constexpr auto kNoFrameLimit = std::chrono::seconds(5);

    MakcuConnection makcu(cfg.makcuPort, cfg.makcuBaudrate, false);
    if (!makcu.isOpen()) {
        std::cerr << "[Sens] 마우스 장치를 열 수 없습니다: " << cfg.makcuPort << std::endl;
        return 1;
    }
    UDPCapture cap;
    cap.SetRealtimeEnabled(false);
    if (!cap.Initialize(cfg.udpPort) || !cap.StartCapture()) {
        std::cerr << "[Sens] UDP 포트 " << cfg.udpPort << " 를 열 수 없습니다" << std::endl;
        return 1;
    }

    std::cout << "\n[Sens] 무늬가 있는 벽이나 풍경을 보고 가만히 서 주세요.\n"
              << "[Sens]   엄지버튼을 누르고 있기 -> 일반 감도\n"
              << "[Sens]   우클릭을 누르고 있기   -> 조준 감도\n"
              << "[Sens] 순서는 상관없습니다. 각각 약 10초씩, 다 되면 저절로 끝납니다. 중단: Ctrl+C\n"
              << std::endl;

    StepFrameRecorder recorder(outPath);
    int steps[2] = {0, 0};          // [0] thumb, [1] right button
    long long injected = 0;         // running total; returned to 0 on exit
    int direction = 1;
    int heldState = -1;             // -1 none, 0 thumb, 1 right
    auto heldSince = Clock::now();
    auto lastStep = heldSince;
    auto lastFrame = heldSince;
    auto lastPrint = heldSince - std::chrono::seconds(1);
    uint64_t lastFid = UINT64_MAX;
    int rc = 0;

    while (g_running.load(std::memory_order_relaxed) &&
           (steps[0] < kStepsPerButton || steps[1] < kStepsPerButton)) {
        cap.SendFrameCredit(0, 2);
        void* px = nullptr;
        unsigned int w = 0, h = 0;
        uint64_t fid = 0;
        int bi = -1;
        uint8_t bpp = 3, fmt = UDP_PIXEL_FORMAT_RGB;
        const bool got = cap.AcquireFramePinned(&px, &w, &h, &fid, &bi, 50, &bpp, &fmt);
        const auto now = Clock::now();

        if (!makcu.isOpen()) {
            std::cerr << "\n[Sens] 마우스 장치 연결이 끊겼습니다" << std::endl;
            rc = 1;
        } else if (got && (w < StepFrameRecorder::kSide || h < StepFrameRecorder::kSide)) {
            std::cerr << "\n[Sens] 캡처 크기 " << w << "x" << h << " 가 너무 작습니다 (최소 160x160)" << std::endl;
            rc = 1;
        } else if (!got && now - lastFrame > kNoFrameLimit) {
            std::cerr << "\n[Sens] 게임 PC 화면이 오지 않습니다. 게임 PC 스트리머가 켜져 있는지 확인하세요" << std::endl;
            rc = 1;
        }

        const uint8_t mask = makcu.buttonMask();
        const int state = controller::maskAds(mask) ? 1 : (controller::maskThumbAiming(mask) ? 0 : -1);
        if (state != heldState) {
            heldState = state;
            heldSince = now;
        }
        if (got) {
            if (fid != lastFid) {
                lastFid = fid;
                lastFrame = now;
                const auto age = std::chrono::duration_cast<std::chrono::microseconds>(now - lastStep).count();
                recorder.onFrame(injected, static_cast<uint32_t>(std::clamp<int64_t>(age, 0, UINT32_MAX)),
                                 controller::maskAds(mask), px, w, h, bpp);
            }
            if (bi >= 0) cap.ReleaseFrame(bi);
        }
        if (rc != 0) break;

        // Only nudge while frames are arriving, or the step could not be seen.
        if (got && state >= 0 && steps[state] < kStepsPerButton &&
            now - heldSince >= kSettle && now - lastStep >= kStepPeriod) {
            makcu.move(direction * kStepCounts, 0);
            injected += direction * kStepCounts;
            direction = -direction;
            lastStep = now;
            ++steps[state];
        }
        if (now - lastPrint >= std::chrono::milliseconds(200)) {
            lastPrint = now;
            std::cout << "\r[Sens] 일반(엄지버튼) " << std::setw(2) << steps[0] << "/" << kStepsPerButton
                      << "   조준(우클릭) " << std::setw(2) << steps[1] << "/" << kStepsPerButton
                      << (state < 0 ? "   버튼을 누르고 계세요"
                          : steps[state] >= kStepsPerButton ? "   완료, 다른 버튼을 누르세요"
                                                            : "   재는 중            ")
                      << "      " << std::flush;
        }
    }
    std::cout << std::endl;
    if (injected != 0) makcu.move(static_cast<int>(-injected), 0);  // leave the view where it was
    cap.StopCapture();
    if (rc != 0) return rc;
    if (!recorder.dump()) {
        std::cerr << "[Sens] 기록을 저장하지 못했습니다: " << outPath << std::endl;
        return 1;
    }
    return 0;
}
