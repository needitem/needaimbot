#pragma once

// Zero-hot-path-overhead frame collector for fine-tuning dataset collection.
//
// Collects raw gameplay frames ONLY while the aimbot is actively engaged
// (emitMove == true), including both hit and missed-detection frames.
//
// Performance guarantees:
//   - tryHandOff() is called AFTER submitAimMovement() has already written the
//     mouse delta to Makcu (0 ns added to aim actuation latency).
//   - 98%+ of frames exit on two relaxed atomic checks (~10 ns, zero locks).
//   - On capture (~5 Hz default while aiming), ownership of the UDP pinned
//     buffer index is transferred to a dedicated background thread pinned to
//     Core 0 at SCHED_OTHER + nice(+10) (completely isolated from RT cores 4-7).
//   - The background thread copies the frame (~100 KB at 160x160), immediately
//     calls udpCapture->ReleaseFrame(bufferIndex) (leaving 4 of 5 pool buffers
//     available at all times), and writes a 24-bit BMP + YOLO pseudo-label +
//     meta.csv entry on Core 0.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "../capture/udp_capture.h"
#include "../cuda/simple_postprocess.h"

class AimFrameCollector {
public:
    ~AimFrameCollector() { stop(); }

    bool start(const std::filesystem::path& outputDir,
               UDPCapture* udpCapture,
               int modelW, int modelH,
               int maxFrames = 2000,
               int intervalMs = 200) {  // 0: every frame while aiming
        if (!udpCapture || maxFrames <= 0) return false;
        stop();  // may be started again while running, each time with its own folder
        udpCapture_ = udpCapture;
        outputDir_ = outputDir;
        imagesDir_ = outputDir_ / "images";
        labelsDir_ = outputDir_ / "labels";
        modelW_ = (modelW > 0) ? static_cast<float>(modelW) : 320.0f;
        modelH_ = (modelH > 0) ? static_cast<float>(modelH) : 320.0f;
        maxFrames_ = maxFrames;
        intervalNs_ = static_cast<int64_t>(intervalMs <= 0 ? 0 : std::max(50, intervalMs)) * 1000000LL;

        std::error_code ec;
        std::filesystem::create_directories(imagesDir_, ec);
        std::filesystem::create_directories(labelsDir_, ec);
        if (ec) {
            std::cerr << "[AimCollect] Failed to create dirs at " << outputDir_.string()
                      << ": " << ec.message() << std::endl;
            return false;
        }

        // Resume numbering across play sessions so earlier captures are never overwritten.
        nextFileIndex_ = findNextIndex();
        fresh_ = nextFileIndex_ == 1;
        if (diskNearlyFull()) {
            std::cerr << "[AimCollect] Less than 20 GB of disk left, not recording" << std::endl;
            removeIfUnused();
            return false;
        }

        const auto metaPath = outputDir_ / "meta.csv";
        const bool writeHeader = !std::filesystem::exists(metaPath);
        metaFile_.open(metaPath, std::ios::out | std::ios::app);
        if (metaFile_.is_open() && writeHeader) {
            metaFile_ << "filename,width,height,has_target,class_id,conf,x1,y1,x2,y2";
            // Timing, buttons and moves let consecutive frames be lined up later.
            if (intervalNs_ == 0) metaFile_ << ",capture_us,buttons,dx,dy";
            metaFile_ << "\n";
            metaFile_.flush();
        }

        hasWork_ = false;
        savedCount_.store(0, std::memory_order_relaxed);
        lastCaptureNs_.store(0, std::memory_order_relaxed);
        slotBusy_.store(false, std::memory_order_relaxed);
        stopRequested_.store(false, std::memory_order_relaxed);
        enabled_.store(true, std::memory_order_release);

        std::cout << "[AimCollect] ON -> " << outputDir_.string()
                  << " (max " << maxFrames_ << " frames/session, every "
                  << (intervalNs_ / 1000000LL) << "ms while aiming, next #"
                  << nextFileIndex_ << ", Core 0 low-prio)" << std::endl;
        worker_ = std::thread([this]() { workerLoop(); });
        return true;
    }

    // Called from inferenceCallback AFTER submitAimMovement().
    // Returns true iff ownership of bufferIndex was transferred (caller must
    // NOT call udpCapture->ReleaseFrame(bufferIndex) in that case).
    bool tryHandOff(int bufferIndex,
                    const void* pinnedData,
                    unsigned int width,
                    unsigned int height,
                    uint8_t bytesPerPixel,
                    uint8_t pixelFormat,
                    const gpa::InferenceResult& result,
                    uint64_t captureUs = 0, uint8_t buttons = 0,
                    int movedX = 0, int movedY = 0) {
        if (!enabled_.load(std::memory_order_acquire)) return false;
        if (bufferIndex < 0 || !pinnedData || width == 0 || height == 0) return false;
        if (bytesPerPixel != 3 && bytesPerPixel != 4) return false;
        if (savedCount_.load(std::memory_order_relaxed) >= maxFrames_.load(std::memory_order_relaxed)) return false;
        if (slotBusy_.load(std::memory_order_acquire)) return false;

        const int64_t nowNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        const int64_t lastNs = lastCaptureNs_.load(std::memory_order_relaxed);
        if (lastNs != 0 && (nowNs - lastNs) < intervalNs_) return false;

        // Claim the single background slot atomically (non-blocking).
        bool expected = false;
        if (!slotBusy_.compare_exchange_strong(expected, true,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
            return false;
        }
        lastCaptureNs_.store(nowNs, std::memory_order_relaxed);

        pending_.bufferIndex = bufferIndex;
        pending_.pinnedData = pinnedData;
        pending_.width = width;
        pending_.height = height;
        pending_.bytesPerPixel = bytesPerPixel;
        pending_.pixelFormat = pixelFormat;
        pending_.result = result;
        pending_.captureUs = captureUs;
        pending_.buttons = buttons;
        pending_.movedX = movedX;
        pending_.movedY = movedY;

        {
            std::lock_guard<std::mutex> lock(cvMutex_);
            // stop() got in between: the worker may be gone, so keep the buffer.
            if (stopRequested_.load(std::memory_order_relaxed)) {
                slotBusy_.store(false, std::memory_order_release);
                return false;
            }
            hasWork_ = true;
        }
        cv_.notify_one();
        return true;
    }

    void stop() {
        if (!enabled_.exchange(false, std::memory_order_acq_rel)) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(cvMutex_);
            stopRequested_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        if (metaFile_.is_open()) {
            metaFile_.flush();
            metaFile_.close();
        }
        std::cout << "[AimCollect] Saved " << savedCount_.load(std::memory_order_relaxed)
                  << " aim-active frames to " << outputDir_.string() << std::endl;
        if (savedCount_.load(std::memory_order_relaxed) == 0) removeIfUnused();
    }

    // False after the disk ran full, too.
    bool recording() const {
        return enabled_.load(std::memory_order_relaxed) && maxFrames_.load(std::memory_order_relaxed) > 0;
    }

    int savedCount() const { return savedCount_.load(std::memory_order_relaxed); }

private:
    struct PendingFrame {
        int bufferIndex = -1;
        const void* pinnedData = nullptr;
        unsigned int width = 0;
        unsigned int height = 0;
        uint8_t bytesPerPixel = 4;
        uint8_t pixelFormat = UDP_PIXEL_FORMAT_BGRA;
        gpa::InferenceResult result{};
        uint64_t captureUs = 0;
        uint8_t buttons = 0;
        int movedX = 0, movedY = 0;
    };

    bool diskNearlyFull() const {
        std::error_code ec;
        const auto space = std::filesystem::space(outputDir_, ec);
        return !ec && space.available < 20ULL * 1000 * 1000 * 1000;
    }

    // Nothing was saved: do not leave a folder that looks like a recording.
    // remove() refuses folders that are not empty.
    void removeIfUnused() const {
        std::error_code ec;
        if (!fresh_ || !std::filesystem::is_empty(imagesDir_, ec) || ec) return;
        std::filesystem::remove(imagesDir_, ec);
        std::filesystem::remove(labelsDir_, ec);
        std::filesystem::remove(outputDir_ / "meta.csv", ec);
        std::filesystem::remove(outputDir_, ec);
    }

    int findNextIndex() const {
        int maxIdx = 0;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(imagesDir_, ec)) {
            if (!entry.is_regular_file()) continue;
            const std::string stem = entry.path().stem().string();
            if (stem.rfind("frame_", 0) == 0 && stem.size() > 6) {
                const int idx = std::atoi(stem.c_str() + 6);
                if (idx > maxIdx) maxIdx = idx;
            }
        }
        return maxIdx + 1;
    }

    static void configureLowPriorityCore0() {
#ifdef __linux__
        // Explicitly drop inherited SCHED_FIFO so disk I/O / WC reads can never
        // interfere with realtime pipeline threads on cores 4-7.
        sched_param param{};
        param.sched_priority = 0;
        pthread_setschedparam(pthread_self(), SCHED_OTHER, &param);
        setpriority(PRIO_PROCESS, 0, 10);
        pthread_setname_np(pthread_self(), "aim-collect");

        const long cpuCount = sysconf(_SC_NPROCESSORS_ONLN);
        if (cpuCount > 1) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(0, &cpuset);
            pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
        }
#endif
    }

    static bool writeBmp24(const std::filesystem::path& path,
                           const uint8_t* pixels,
                           unsigned int width,
                           unsigned int height,
                           uint8_t bpp,
                           uint8_t pixelFormat,
                           std::vector<uint8_t>& rowBuf) {
        const uint32_t rowStride = ((width * 3u) + 3u) & ~3u;
        const uint32_t imgBytes = rowStride * height;
        const uint32_t fileBytes = 54u + imgBytes;

        uint8_t hdr[54] = {};
        hdr[0] = 'B';
        hdr[1] = 'M';
        std::memcpy(hdr + 2, &fileBytes, 4);
        const uint32_t dataOff = 54u;
        std::memcpy(hdr + 10, &dataOff, 4);
        const uint32_t dibSize = 40u;
        std::memcpy(hdr + 14, &dibSize, 4);
        const int32_t wSigned = static_cast<int32_t>(width);
        const int32_t hSigned = -static_cast<int32_t>(height);  // top-down BMP
        std::memcpy(hdr + 18, &wSigned, 4);
        std::memcpy(hdr + 22, &hSigned, 4);
        const uint16_t planes = 1;
        const uint16_t bitsPerPixel = 24;
        std::memcpy(hdr + 26, &planes, 2);
        std::memcpy(hdr + 28, &bitsPerPixel, 2);
        std::memcpy(hdr + 34, &imgBytes, 4);

        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return false;
        if (std::fwrite(hdr, 1, 54, fp) != 54) {
            std::fclose(fp);
            return false;
        }

        rowBuf.assign(rowStride, 0);
        const bool isBgra = (bpp == 4 && pixelFormat == UDP_PIXEL_FORMAT_BGRA);
        for (unsigned int y = 0; y < height; ++y) {
            const uint8_t* srcRow = pixels + static_cast<size_t>(y) * width * bpp;
            uint8_t* dst = rowBuf.data();
            if (isBgra) {
                for (unsigned int x = 0; x < width; ++x) {
                    dst[x * 3 + 0] = srcRow[x * 4 + 0];  // B
                    dst[x * 3 + 1] = srcRow[x * 4 + 1];  // G
                    dst[x * 3 + 2] = srcRow[x * 4 + 2];  // R
                }
            } else {
                // RGB -> BGR for BMP
                for (unsigned int x = 0; x < width; ++x) {
                    dst[x * 3 + 0] = srcRow[x * 3 + 2];  // B
                    dst[x * 3 + 1] = srcRow[x * 3 + 1];  // G
                    dst[x * 3 + 2] = srcRow[x * 3 + 0];  // R
                }
            }
            if (std::fwrite(dst, 1, rowStride, fp) != rowStride) {
                std::fclose(fp);
                return false;
            }
        }
        std::fclose(fp);
        return true;
    }

    void workerLoop() {
        configureLowPriorityCore0();
        std::vector<uint8_t> localCopy;
        std::vector<uint8_t> rowBuf;

        while (true) {
            PendingFrame job;
            {
                std::unique_lock<std::mutex> lock(cvMutex_);
                cv_.wait(lock, [this]() {
                    return hasWork_ || stopRequested_.load(std::memory_order_acquire);
                });
                if (!hasWork_) {
                    if (stopRequested_.load(std::memory_order_acquire)) break;
                    continue;
                }
                job = pending_;
                hasWork_ = false;
            }

            // Copy out of WC pinned buffer and release back to UDP pool immediately.
            const size_t totalBytes =
                static_cast<size_t>(job.width) * job.height * job.bytesPerPixel;
            localCopy.resize(totalBytes);
            std::memcpy(localCopy.data(), job.pinnedData, totalBytes);
            if (udpCapture_ && job.bufferIndex >= 0) {
                udpCapture_->ReleaseFrame(job.bufferIndex);
            }
            slotBusy_.store(false, std::memory_order_release);

            // Format filename and write BMP + YOLO pseudo-label + metadata CSV
            const int idx = nextFileIndex_++;
            std::ostringstream oss;
            oss << "frame_" << std::setw(6) << std::setfill('0') << idx;
            const std::string stem = oss.str();
            const auto bmpPath = imagesDir_ / (stem + ".bmp");
            const auto lblPath = labelsDir_ / (stem + ".txt");

            if (writeBmp24(bmpPath, localCopy.data(), job.width, job.height,
                           job.bytesPerPixel, job.pixelFormat, rowBuf)) {
                // Write YOLO normalized pseudo-label (empty file if missed detection)
                std::ofstream lf(lblPath, std::ios::out | std::ios::trunc);
                if (lf.is_open() && job.result.hasTarget) {
                    const float x1 = std::clamp(job.result.targetX1, 0.0f, modelW_);
                    const float y1 = std::clamp(job.result.targetY1, 0.0f, modelH_);
                    const float x2 = std::clamp(job.result.targetX2, 0.0f, modelW_);
                    const float y2 = std::clamp(job.result.targetY2, 0.0f, modelH_);
                    const float bw = (x2 - x1) / modelW_;
                    const float bh = (y2 - y1) / modelH_;
                    if (bw > 0.0f && bh > 0.0f) {
                        const float cx = 0.5f * (x1 + x2) / modelW_;
                        const float cy = 0.5f * (y1 + y2) / modelH_;
                        lf << job.result.targetClassId << " "
                           << std::fixed << std::setprecision(6)
                           << cx << " " << cy << " " << bw << " " << bh << "\n";
                    }
                }
                const int newCount = savedCount_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (metaFile_.is_open()) {
                    metaFile_ << stem << ".bmp," << job.width << "," << job.height << ","
                              << job.result.hasTarget << "," << job.result.targetClassId << ","
                              << std::fixed << std::setprecision(4) << job.result.targetConf << ","
                              << std::setprecision(2)
                              << job.result.targetX1 << "," << job.result.targetY1 << ","
                              << job.result.targetX2 << "," << job.result.targetY2;
                    if (intervalNs_ == 0) {
                        metaFile_ << "," << job.captureUs << "," << static_cast<int>(job.buttons)
                                  << "," << job.movedX << "," << job.movedY;
                    }
                    metaFile_ << "\n";
                    if ((newCount % 20) == 0) {
                        metaFile_.flush();
                    }
                }
                if ((newCount % 1000) == 0 && diskNearlyFull()) {
                    // tryHandOff() refuses further frames once the count is reached.
                    maxFrames_.store(0, std::memory_order_relaxed);
                    std::cerr << "\n[AimCollect] Less than 20 GB of disk left: recording stopped after "
                              << newCount << " frames" << std::endl;
                }
            }
        }
    }

    UDPCapture* udpCapture_ = nullptr;
    std::filesystem::path outputDir_;
    std::filesystem::path imagesDir_;
    std::filesystem::path labelsDir_;
    std::ofstream metaFile_;
    float modelW_ = 320.0f;
    float modelH_ = 320.0f;
    std::atomic<int> maxFrames_{2000};
    int64_t intervalNs_ = 200000000LL;
    int nextFileIndex_ = 1;
    bool fresh_ = false;  // the folder had no frames when it was opened

    std::atomic<bool> enabled_{false};
    std::atomic<bool> slotBusy_{false};
    std::atomic<bool> stopRequested_{false};
    std::atomic<int> savedCount_{0};
    std::atomic<int64_t> lastCaptureNs_{0};

    PendingFrame pending_{};
    bool hasWork_ = false;
    std::mutex cvMutex_;
    std::condition_variable cv_;
    std::thread worker_;
};
