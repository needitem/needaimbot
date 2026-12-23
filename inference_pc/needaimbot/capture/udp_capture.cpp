#include "udp_capture.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <new>

#include <pthread.h>
#include <sched.h>

namespace {
bool isFrameIdNewer(uint32_t candidate, uint32_t baseline) {
    return static_cast<int32_t>(candidate - baseline) > 0;
}

constexpr auto kFrameIdResetIdleTimeout = std::chrono::seconds(2);

// Wall-clock (system_clock) epoch microseconds - must match the game PC's
// nowUnixMicros() so ping/pong timestamps are comparable across machines.
int64_t nowUnixMicros() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
}  // namespace

UDPCapture::UDPCapture() = default;

UDPCapture::~UDPCapture() {
    Shutdown();
}

UDPCapture::FrameFragments* UDPCapture::acquireFragment() {
    if (m_freeFragmentCount == 0) {
        return nullptr;
    }
    const int idx = m_freeFragmentStack[--m_freeFragmentCount];
    FrameFragments& frag = m_fragmentStorage[static_cast<size_t>(idx)];
    frag.active = false;
    frag.frameId = 0;
    frag.activeListIndex = -1;
    frag.nextInBucket = -1;
    frag.slotIndex = idx;
    return &frag;
}

void UDPCapture::releaseFragment(FrameFragments* frag) {
    if (!frag) return;
    const int idx = frag->slotIndex;
    if (idx < 0 || idx >= static_cast<int>(MAX_FRAGMENT_SLOTS)) return;

    frag->active = false;
    frag->frameId = 0;
    frag->activeListIndex = -1;
    frag->nextInBucket = -1;
    frag->receivedMask = 0;
    frag->useReceivedMask = false;
    frag->totalPackets = 0;
    frag->receivedCount = 0;
    frag->width = 0;
    frag->height = 0;
    frag->bytesPerPixel = 3;
    frag->pixelFormat = UDP_PIXEL_FORMAT_RGB;
    frag->frameBytes = 0;
    frag->bufferIndex = -1;
    frag->dropped = false;
    frag->lastUpdate = std::chrono::steady_clock::time_point{};
    if (m_freeFragmentCount < MAX_FRAGMENT_SLOTS) {
        m_freeFragmentStack[m_freeFragmentCount++] = idx;
    }
}

UDPCapture::FrameFragments* UDPCapture::findFragment(uint32_t frameId) {
    const size_t bucket = static_cast<size_t>(frameId) & (FRAGMENT_BUCKETS - 1);
    int idx = m_bucketHeads[bucket];
    while (idx >= 0) {
        FrameFragments& frag = m_fragmentStorage[static_cast<size_t>(idx)];
        if (frag.active && frag.frameId == frameId) {
            return &frag;
        }
        idx = frag.nextInBucket;
    }
    return nullptr;
}

void UDPCapture::linkFragment(FrameFragments* frag, uint32_t frameId) {
    if (!frag) return;
    const int idx = frag->slotIndex;
    if (idx < 0 || idx >= static_cast<int>(MAX_FRAGMENT_SLOTS)) return;

    const size_t bucket = static_cast<size_t>(frameId) & (FRAGMENT_BUCKETS - 1);
    frag->frameId = frameId;
    frag->active = true;
    frag->activeListIndex = static_cast<int>(m_activeFragmentCount);
    if (m_activeFragmentCount < MAX_FRAGMENT_SLOTS) {
        m_activeFragmentSlots[m_activeFragmentCount] = idx;
    }
    frag->nextInBucket = m_bucketHeads[bucket];
    m_bucketHeads[bucket] = idx;
    ++m_activeFragmentCount;
}

void UDPCapture::unlinkFragment(FrameFragments* frag) {
    if (!frag || !frag->active) return;
    const int idx = frag->slotIndex;
    if (idx < 0 || idx >= static_cast<int>(MAX_FRAGMENT_SLOTS)) {
        frag->active = false;
        return;
    }

    const size_t bucket = static_cast<size_t>(frag->frameId) & (FRAGMENT_BUCKETS - 1);
    int* current = &m_bucketHeads[bucket];
    while (*current >= 0) {
        if (*current == idx) {
            *current = m_fragmentStorage[static_cast<size_t>(idx)].nextInBucket;
            break;
        }
        current = &m_fragmentStorage[static_cast<size_t>(*current)].nextInBucket;
    }

    frag->active = false;
    const int activePos = frag->activeListIndex;
    if (activePos >= 0 && static_cast<size_t>(activePos) < m_activeFragmentCount) {
        const size_t pos = static_cast<size_t>(activePos);
        const size_t last = m_activeFragmentCount - 1;
        const int movedIdx = m_activeFragmentSlots[last];
        m_activeFragmentSlots[pos] = movedIdx;
        if (movedIdx >= 0 && movedIdx < static_cast<int>(MAX_FRAGMENT_SLOTS)) {
            m_fragmentStorage[static_cast<size_t>(movedIdx)].activeListIndex = static_cast<int>(pos);
        }
        m_activeFragmentSlots[last] = -1;
        --m_activeFragmentCount;
    }
    frag->activeListIndex = -1;
    frag->nextInBucket = -1;
}

bool UDPCapture::allocatePinnedBuffers(size_t size) {
    if (size == 0) return false;

    freePinnedBuffers();
    bool pinnedOk = true;
    for (int i = 0; i < NUM_BUFFERS; ++i) {
        // Allocate MAPPED pinned memory (cudaHostAllocMapped) instead of plain
        // cudaMallocHost. On Tegra/Orin (unified memory) this lets the inference
        // engine obtain a device pointer via cudaHostGetDevicePointer() and have
        // the preprocess kernel read the received frame directly - eliminating the
        // per-frame H2D copy. On discrete GPUs the mapped flag is harmless (the
        // engine still stages via H2D). Freed with cudaFreeHost() as before.
        //
        // WriteCombined: this buffer is only ever WRITTEN by the CPU (the per-chunk
        // memcpy in processPacket) and READ by the GPU (preprocess kernel) or the
        // H2D DMA engine (discrete GPU). No CPU code reads the frame back on the hot
        // path, so WC gives fast non-temporal CPU stores and avoids polluting the RT
        // receive core's cache with ~1MB/frame it never re-reads. The only CPU reader
        // is the 1Hz debug frame dump (slow WC reads there, but off the hot path).
        cudaError_t err = cudaHostAlloc(&m_pinnedFrameBuffer[i], size,
                                        cudaHostAllocMapped | cudaHostAllocWriteCombined);
        if (err != cudaSuccess) {
            std::cerr << "[UDPCapture] Pinned alloc failed at buffer " << i
                      << ": " << cudaGetErrorString(err) << "\n";
            pinnedOk = false;
            break;
        }
        void* devPtr = nullptr;
        if (cudaHostGetDevicePointer(&devPtr, m_pinnedFrameBuffer[i], 0) == cudaSuccess) {
            m_pinnedFrameDeviceBuffer[i] = static_cast<uint8_t*>(devPtr);
        } else {
            cudaGetLastError();
            m_pinnedFrameDeviceBuffer[i] = nullptr;
        }
    }

    if (!pinnedOk) {
        for (int i = 0; i < NUM_BUFFERS; ++i) {
            if (m_pinnedFrameBuffer[i]) {
                cudaFreeHost(m_pinnedFrameBuffer[i]);
                m_pinnedFrameBuffer[i] = nullptr;
            }
            m_pinnedFrameDeviceBuffer[i] = nullptr;
        }
        for (int i = 0; i < NUM_BUFFERS; ++i) {
            m_pinnedFrameBuffer[i] = new (std::nothrow) uint8_t[size];
            if (!m_pinnedFrameBuffer[i]) {
                freePinnedBuffers();
                return false;
            }
        }
    }

    m_pinnedBufferSize = size;
    m_pinnedBufferCapacity.store(size, std::memory_order_release);
    m_usePinnedMemory = pinnedOk;
    m_latestBufferIndex.store(-1, std::memory_order_relaxed);
    m_publishSeq.store(0, std::memory_order_relaxed);
    m_consumedSeq.store(0, std::memory_order_relaxed);
    m_reserveCursor = 0;
    m_hasLatestPublishedFrameId = false;
    m_latestPublishedFrameId = 0;
    m_latestPublishTime = std::chrono::steady_clock::time_point{};
    for (int i = 0; i < NUM_BUFFERS; ++i) {
        m_bufferState[i].store(BUFFER_FREE, std::memory_order_relaxed);
        m_bufferWidth[i].store(0, std::memory_order_relaxed);
        m_bufferHeight[i].store(0, std::memory_order_relaxed);
        m_bufferBytesPerPixel[i].store(3, std::memory_order_relaxed);
        m_bufferPixelFormat[i].store(UDP_PIXEL_FORMAT_RGB, std::memory_order_relaxed);
        m_bufferFrameId[i].store(0, std::memory_order_relaxed);
        m_bufferCaptureUnixMicros[i].store(0, std::memory_order_relaxed);
        m_bufferPublishSeq[i].store(0, std::memory_order_relaxed);
    }

    std::cout << "[UDPCapture] Allocated " << (size / 1024) << "KB x " << NUM_BUFFERS
              << (m_usePinnedMemory ? " pinned buffers\n" : " heap buffers (fallback)\n");
    return true;
}

bool UDPCapture::ensurePinnedCapacity(size_t size) {
    // Fast path, taken for every incoming frame: no lock, just the published
    // capacity. Only the (rare) grow path below touches the pool under the mutex.
    if (m_pinnedBufferCapacity.load(std::memory_order_acquire) >= size) return true;

    std::lock_guard<std::mutex> lock(m_poolMutex);
    if (m_pinnedBufferSize >= size && m_pinnedFrameBuffer[0]) return true;

    // Every buffer must be checked in, or the pool would be freed under a
    // consumer that still holds one. The mutex covers the other half of the
    // problem: a consumer merely reading the pointer array right now.
    for (int i = 0; i < NUM_BUFFERS; ++i) {
        if (m_bufferState[i].load(std::memory_order_acquire) != BUFFER_FREE) {
            return false;
        }
    }
    return allocatePinnedBuffers(size);
}

void UDPCapture::freePinnedBuffers() {
    m_pinnedBufferCapacity.store(0, std::memory_order_release);
    for (int i = 0; i < NUM_BUFFERS; ++i) {
        if (m_pinnedFrameBuffer[i]) {
            if (m_usePinnedMemory) {
                cudaFreeHost(m_pinnedFrameBuffer[i]);
            } else {
                delete[] m_pinnedFrameBuffer[i];
            }
            m_pinnedFrameBuffer[i] = nullptr;
        }
        m_pinnedFrameDeviceBuffer[i] = nullptr;
        m_bufferPublishSeq[i].store(0, std::memory_order_relaxed);
        m_bufferState[i].store(BUFFER_FREE, std::memory_order_relaxed);
        m_bufferWidth[i].store(0, std::memory_order_relaxed);
        m_bufferHeight[i].store(0, std::memory_order_relaxed);
        m_bufferBytesPerPixel[i].store(3, std::memory_order_relaxed);
        m_bufferPixelFormat[i].store(UDP_PIXEL_FORMAT_RGB, std::memory_order_relaxed);
        m_bufferFrameId[i].store(0, std::memory_order_relaxed);
        m_bufferCaptureUnixMicros[i].store(0, std::memory_order_relaxed);
    }
    m_pinnedBufferSize = 0;
    m_pinnedBufferCapacity.store(0, std::memory_order_release);
    m_usePinnedMemory = false;
    m_latestBufferIndex.store(-1, std::memory_order_relaxed);
    m_publishSeq.store(0, std::memory_order_relaxed);
    m_consumedSeq.store(0, std::memory_order_relaxed);
    m_reserveCursor = 0;
    m_hasLatestPublishedFrameId = false;
    m_latestPublishedFrameId = 0;
    m_latestPublishTime = std::chrono::steady_clock::time_point{};
}

int UDPCapture::reserveAssemblingBuffer() {
    const int latest = m_latestBufferIndex.load(std::memory_order_acquire);
    for (int attempt = 0; attempt < NUM_BUFFERS; ++attempt) {
        const int idx = (m_reserveCursor + attempt) % NUM_BUFFERS;
        int expected = BUFFER_FREE;
        if (m_bufferState[idx].compare_exchange_strong(
                expected, BUFFER_ASSEMBLING, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            m_reserveCursor = (idx + 1) % NUM_BUFFERS;
            return idx;
        }
    }

    for (int attempt = 0; attempt < NUM_BUFFERS; ++attempt) {
        const int idx = (m_reserveCursor + attempt) % NUM_BUFFERS;
        if (idx == latest) continue;
        int expected = BUFFER_READY;
        if (m_bufferState[idx].compare_exchange_strong(
                expected, BUFFER_ASSEMBLING, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            m_reserveCursor = (idx + 1) % NUM_BUFFERS;
            return idx;
        }
    }

    return -1;
}

void UDPCapture::releaseAssemblingBuffer(int bufferIndex) {
    if (bufferIndex < 0 || bufferIndex >= NUM_BUFFERS) return;
    int expected = BUFFER_ASSEMBLING;
    m_bufferState[bufferIndex].compare_exchange_strong(
        expected, BUFFER_FREE, std::memory_order_acq_rel, std::memory_order_relaxed);
}

bool UDPCapture::publishAssembledBuffer(int bufferIndex, uint16_t width, uint16_t height,
                                        uint32_t frameId, uint8_t bytesPerPixel,
                                        uint8_t pixelFormat, uint64_t captureUnixMicros,
                                        std::chrono::steady_clock::time_point publishTime) {
    if (bufferIndex < 0 || bufferIndex >= NUM_BUFFERS) return false;

    const bool sourceLikelyRestarted =
        m_hasLatestPublishedFrameId &&
        publishTime != std::chrono::steady_clock::time_point{} &&
        (publishTime - m_latestPublishTime) > kFrameIdResetIdleTimeout;
    if (m_hasLatestPublishedFrameId && !sourceLikelyRestarted &&
        !isFrameIdNewer(frameId, m_latestPublishedFrameId)) {
        releaseAssemblingBuffer(bufferIndex);
        m_droppedFrames.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    m_bufferWidth[bufferIndex].store(width, std::memory_order_relaxed);
    m_bufferHeight[bufferIndex].store(height, std::memory_order_relaxed);
    m_bufferBytesPerPixel[bufferIndex].store(bytesPerPixel, std::memory_order_relaxed);
    m_bufferPixelFormat[bufferIndex].store(pixelFormat, std::memory_order_relaxed);
    m_bufferFrameId[bufferIndex].store(frameId, std::memory_order_relaxed);
    m_bufferCaptureUnixMicros[bufferIndex].store(captureUnixMicros, std::memory_order_relaxed);
    // Stamp the generation into the buffer BEFORE it becomes visible, so the
    // consumer can record exactly what it took rather than what it last read
    // from m_publishSeq.
    const uint64_t publishGeneration = m_publishSeq.load(std::memory_order_relaxed) + 1;
    m_bufferPublishSeq[bufferIndex].store(publishGeneration, std::memory_order_relaxed);

    const int prevLatest = m_latestBufferIndex.exchange(bufferIndex, std::memory_order_acq_rel);
    m_bufferState[bufferIndex].store(BUFFER_READY, std::memory_order_release);

    if (prevLatest >= 0 && prevLatest != bufferIndex) {
        int expected = BUFFER_READY;
        m_bufferState[prevLatest].compare_exchange_strong(
            expected, BUFFER_FREE, std::memory_order_acq_rel, std::memory_order_relaxed);
    }

    m_receivedFrames.fetch_add(1, std::memory_order_relaxed);
    m_latestPublishedFrameId = frameId;
    m_hasLatestPublishedFrameId = true;
    m_latestPublishTime = publishTime;
    // Fast path: the event-driven consumer uses timeoutMs=0 + FrameReadyCallback
    // and never sleeps on m_publishCv. Use a seq_cst store-load handshake with
    // m_publishWaiters so we skip m_publishCvMutex + notify_one() completely when
    // nobody is waiting, with zero lost-wakeup window when a blocking caller is.
    m_publishSeq.store(publishGeneration, std::memory_order_seq_cst);
    if (m_publishWaiters.load(std::memory_order_seq_cst) > 0) {
        {
            std::lock_guard<std::mutex> lock(m_publishCvMutex);
        }
        m_publishCv.notify_one();
    }
    return true;
}

void UDPCapture::clearFragmentState() {
    m_activeFragmentCount = 0;
    for (size_t i = 0; i < MAX_FRAGMENT_SLOTS; ++i) {
        m_activeFragmentSlots[i] = -1;
    }
    for (size_t i = 0; i < FRAGMENT_BUCKETS; ++i) {
        m_bucketHeads[i] = -1;
    }
    m_freeFragmentCount = 0;
    for (size_t i = 0; i < MAX_FRAGMENT_SLOTS; ++i) {
        FrameFragments& frag = m_fragmentStorage[i];
        if (frag.bufferIndex >= 0) {
            releaseAssemblingBuffer(frag.bufferIndex);
        }
        if (frag.received.capacity() == 0) {
            frag.received.reserve(64);
        }
        frag.active = false;
        frag.frameId = 0;
        frag.slotIndex = static_cast<int>(i);
        frag.activeListIndex = -1;
        frag.nextInBucket = -1;
        frag.receivedMask = 0;
        frag.useReceivedMask = false;
        frag.totalPackets = 0;
        frag.receivedCount = 0;
        frag.width = 0;
        frag.height = 0;
        frag.bytesPerPixel = 3;
        frag.pixelFormat = UDP_PIXEL_FORMAT_RGB;
        frag.frameBytes = 0;
        frag.bufferIndex = -1;
        frag.dropped = false;
        frag.lastUpdate = std::chrono::steady_clock::time_point{};
        m_freeFragmentStack[m_freeFragmentCount++] = static_cast<int>(i);
    }
}

void UDPCapture::rememberCreditTarget(const sockaddr_in& addr) {
    // Hot path: called for every valid chunk. Skip the mutex once the target is
    // learned and its (addr, port) are unchanged (the common case for an entire
    // session), reducing the per-packet cost to a single atomic load.
    const uint64_t packed =
        (static_cast<uint64_t>(static_cast<uint32_t>(addr.sin_addr.s_addr)) << 16) |
        static_cast<uint64_t>(static_cast<uint16_t>(addr.sin_port));
    if (packed == 0) return;
    if (m_creditTargetEndpoint.load(std::memory_order_relaxed) == packed) {
        return;
    }
    std::lock_guard<std::mutex> lock(m_creditTargetMutex);
    m_creditTargetAddr = addr;
    m_hasCreditTarget = true;
    m_creditTargetEndpoint.store(packed, std::memory_order_release);
}

bool UDPCapture::SendFrameCredit(uint32_t minFrameId, uint32_t credits) {
    if (m_recvSocket < 0 || credits == 0) return false;

    const uint64_t packed = m_creditTargetEndpoint.load(std::memory_order_acquire);
    if (packed == 0) return false;

    sockaddr_in target{};
    target.sin_family = AF_INET;
    target.sin_addr.s_addr = static_cast<in_addr_t>(packed >> 16);
    target.sin_port = static_cast<in_port_t>(packed & 0xFFFFu);

    // Credits are sent back to the source address learned from frame packets;
    // minFrameId is a barrier so the sender never intentionally repeats an old
    // frame after inference has consumed a newer one.
    UDPCreditPacket packet{};
    packet.magic = UDP_CREDIT_MAGIC;
    packet.size = static_cast<uint16_t>(sizeof(UDPCreditPacket));
    packet.flags = 0;
    packet.minFrameId = minFrameId;
    packet.credits = credits;
    packet.sequence = m_creditSeq.fetch_add(1, std::memory_order_relaxed) + 1;

    const int sent = sendto(m_recvSocket, reinterpret_cast<const char*>(&packet),
                            static_cast<int>(sizeof(packet)), 0,
                            reinterpret_cast<sockaddr*>(&target), sizeof(target));
    return sent == static_cast<int>(sizeof(packet));
}

void UDPCapture::SendClockSyncPing() {
    if (m_recvSocket < 0) return;

    // Self-throttle to ~10/s so callers can invoke this every main-loop tick.
    const auto now = std::chrono::steady_clock::now();
    if (m_lastPingTime.time_since_epoch().count() != 0 &&
        (now - m_lastPingTime) < std::chrono::milliseconds(100)) {
        return;
    }

    sockaddr_in target{};
    {
        std::lock_guard<std::mutex> lock(m_creditTargetMutex);
        if (!m_hasCreditTarget) return;  // no game PC learned yet
        target = m_creditTargetAddr;
    }
    m_lastPingTime = now;

    UDPSyncPing ping{};
    ping.magic = UDP_SYNC_PING_MAGIC;
    ping.seq = ++m_pingSeq;
    ping.t1 = static_cast<uint64_t>(nowUnixMicros());
    sendto(m_recvSocket, reinterpret_cast<const char*>(&ping),
           static_cast<int>(sizeof(ping)), 0,
           reinterpret_cast<sockaddr*>(&target), sizeof(target));
}

void UDPCapture::handleSyncPong(const uint8_t* data, int len) {
    if (len < static_cast<int>(sizeof(UDPSyncPong))) return;
    UDPSyncPong pong{};
    std::memcpy(&pong, data, sizeof(pong));
    if (pong.magic != UDP_SYNC_PONG_MAGIC) return;

    const int64_t t1 = static_cast<int64_t>(pong.t1);  // inference send
    const int64_t t2 = static_cast<int64_t>(pong.t2);  // game recv
    const int64_t t3 = static_cast<int64_t>(pong.t3);  // game send
    const int64_t t4 = nowUnixMicros();                // inference recv

    // NTP: offset = ((t2-t1)+(t3-t4))/2, rtt = (t4-t1)-(t3-t2).
    const int64_t rtt = (t4 - t1) - (t3 - t2);
    if (rtt < 0 || rtt > 1000000) return;  // bogus / >1s round trip: ignore
    const int64_t offset = ((t2 - t1) + (t3 - t4)) / 2;

    // Clock filter: keep the offset from the lowest-RTT sample (least queuing
    // noise), and periodically re-open the window so it tracks slow drift.
    const auto now = std::chrono::steady_clock::now();
    if (m_syncBestResetTime.time_since_epoch().count() == 0 ||
        (now - m_syncBestResetTime) > std::chrono::seconds(4)) {
        m_syncBestRttUs = INT64_MAX;
        m_syncBestResetTime = now;
    }
    if (rtt < m_syncBestRttUs) {
        m_syncBestRttUs = rtt;
        m_clockOffsetUs.store(offset, std::memory_order_relaxed);
        m_clockOffsetValid.store(true, std::memory_order_release);
    }
}

int64_t UDPCapture::GetClockOffsetMicros(bool* valid) const {
    if (valid) *valid = m_clockOffsetValid.load(std::memory_order_acquire);
    return m_clockOffsetUs.load(std::memory_order_relaxed);
}

bool UDPCapture::Initialize(unsigned short listenPort) {
    m_recvSocket = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (m_recvSocket < 0) {
        std::cerr << "[UDPCapture] Failed to create receive socket\n";
        return false;
    }

    // Allow immediate rebind after a crash/restart.
    int reuse = 1;
    setsockopt(m_recvSocket, SOL_SOCKET, SO_REUSEADDR, (char*)&reuse, sizeof(reuse));

    int recvBufSize = 32 * 1024 * 1024;
    setsockopt(m_recvSocket, SOL_SOCKET, SO_RCVBUF, (char*)&recvBufSize, sizeof(recvBufSize));
    // The kernel clamps SO_RCVBUF to net.core.rmem_max (often ~208KB on stock
    // Jetson) - a too-small buffer silently drops bursts -> dropped frames.
    // Verify the actual size and warn so the cause is visible.
    int actualBuf = 0;
    socklen_t blen = sizeof(actualBuf);
    if (getsockopt(m_recvSocket, SOL_SOCKET, SO_RCVBUF, &actualBuf, &blen) == 0) {
        // Linux reports double the usable size.
        const int usable = actualBuf / 2;
        if (usable < recvBufSize / 2) {
            std::cerr << "[UDPCapture] WARNING: SO_RCVBUF clamped to " << (usable / 1024)
                      << "KB (requested " << (recvBufSize / 1024)
                      << "KB). Raise it: sudo sysctl -w net.core.rmem_max=33554432\n";
        }
    }

    sockaddr_in bindAddr{};
    bindAddr.sin_family = AF_INET;
    bindAddr.sin_addr.s_addr = INADDR_ANY;
    bindAddr.sin_port = htons(listenPort);
    if (bind(m_recvSocket, reinterpret_cast<sockaddr*>(&bindAddr), sizeof(bindAddr)) < 0) {
        std::cerr << "[UDPCapture] Failed to bind to port " << listenPort << "\n";
        ::close(m_recvSocket);
        m_recvSocket = -1;
        return false;
    }

    // Short recv timeout so stale-fragment cleanup runs promptly during traffic
    // gaps (frees half-assembled frame slots sooner).
    struct timeval timeout;
    timeout.tv_sec = 0;
    timeout.tv_usec = 10000;
    setsockopt(m_recvSocket, SOL_SOCKET, SO_RCVTIMEO, (char*)&timeout, sizeof(timeout));

    constexpr size_t kDefaultBufferSize = 640 * 640 * 4;
    if (!allocatePinnedBuffers(kDefaultBufferSize)) {
        std::cerr << "[UDPCapture] Failed to allocate capture buffers\n";
        ::close(m_recvSocket);
        m_recvSocket = -1;
        return false;
    }

    std::cout << "[UDPCapture] Initialized, listening on port " << listenPort << "\n";
    return true;
}

void UDPCapture::Shutdown() {
    StopCapture();

    if (m_recvSocket >= 0) {
        ::close(m_recvSocket);
        m_recvSocket = -1;
    }

    freePinnedBuffers();
    clearFragmentState();
}

bool UDPCapture::StartCapture() {
    if (m_running.load(std::memory_order_relaxed)) return true;
    if (m_recvSocket < 0) return false;

    clearFragmentState();

    m_latestBufferIndex.store(-1, std::memory_order_relaxed);
    m_publishSeq.store(0, std::memory_order_relaxed);
    m_consumedSeq = 0;
    m_reserveCursor = 0;
    m_hasLatestPublishedFrameId = false;
    m_latestPublishedFrameId = 0;
    m_latestPublishTime = std::chrono::steady_clock::time_point{};
    {
        std::lock_guard<std::mutex> lock(m_creditTargetMutex);
        m_hasCreditTarget = false;
        m_creditTargetAddr = sockaddr_in{};
        m_creditTargetEndpoint.store(0, std::memory_order_release);
    }
    m_creditSeq.store(0, std::memory_order_relaxed);
    m_receivedFrames.store(0, std::memory_order_relaxed);
    m_droppedFrames.store(0, std::memory_order_relaxed);
    for (int i = 0; i < NUM_BUFFERS; ++i) {
        m_bufferState[i].store(BUFFER_FREE, std::memory_order_relaxed);
    }

    m_running.store(true, std::memory_order_relaxed);
    m_recvThread = std::thread(&UDPCapture::receiveThread, this);

    std::cout << "[UDPCapture] Started capture (pinned: "
              << (m_usePinnedMemory ? "enabled" : "disabled") << ")\n";
    return true;
}

void UDPCapture::StopCapture() {
    if (!m_running.load(std::memory_order_relaxed)) return;

    m_running.store(false, std::memory_order_relaxed);
    m_publishCv.notify_all();
    if (m_recvThread.joinable()) {
        m_recvThread.join();
    }

    clearFragmentState();
    std::cout << "[UDPCapture] Stopped capture\n";
}

void UDPCapture::receiveThread() {
    // Best-effort priority/affinity hints for lower receive jitter. The priority
    // request is gated by SetRealtimeEnabled(): it used to run unconditionally,
    // which made realtime_threads_enabled = false untrue for this thread.
    if (m_realtimeEnabled) {
        struct sched_param param;
        param.sched_priority = sched_get_priority_max(SCHED_FIFO);
        if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &param) != 0) {
            param.sched_priority = sched_get_priority_max(SCHED_RR);
            pthread_setschedparam(pthread_self(), SCHED_RR, &param);
        }
    }
    {
        const long cpuCount = sysconf(_SC_NPROCESSORS_ONLN);
        // Configured override wins; otherwise fall back to the built-in default
        // of pinning to the last core. A configured value < 0 means "unpinned".
        int targetCore = (m_receiveAffinityCore != kAffinityUnset)
                             ? m_receiveAffinityCore
                             : (cpuCount > 1 ? static_cast<int>(cpuCount - 1) : -1);
        if (targetCore >= 0 && targetCore < cpuCount) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(targetCore, &cpuset);
            pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
        }
    }

    // A doomed (partial) frame holds one of the NUM_BUFFERS receive buffers for
    // this long. At 244fps frames arrive ~4.1ms apart and a 320x320 frame's
    // fragments occupy ~2.5ms of wire time on 1GbE, so 8ms is still ~2 frame
    // periods of slack for a legitimately slow burst while keeping at most two
    // doomed frames parked at once - which is what the 5-buffer pool can absorb
    // alongside the latest published frame and the one the GPU is reading.
    // (12ms here was sized for 144fps, i.e. under 2 frame periods; at 244 it is
    // nearly 3 and the pool starts running out.)
    constexpr auto kFragmentStaleTimeout = std::chrono::milliseconds(8);
    constexpr uint32_t kCleanupPacketInterval = 64;
    static_assert((kCleanupPacketInterval & (kCleanupPacketInterval - 1)) == 0,
                  "kCleanupPacketInterval must be power-of-two");
    uint32_t packetsSinceCleanup = 0;
    bool frameDone = false;  // set by processPacket when a frame was completed
    FrameFragments* cachedFrag = nullptr;
    uint32_t cachedFrameId = 0;

    auto cleanupStaleFragments =
        [this, kFragmentStaleTimeout, &cachedFrag, &cachedFrameId](
            std::chrono::steady_clock::time_point now) {
        const size_t activeSnapshot = m_activeFragmentCount;
        if (activeSnapshot == 0) return;
        std::array<int, MAX_FRAGMENT_SLOTS> activeSlotsSnapshot{};
        const size_t snapshotCount = std::min(activeSnapshot, MAX_FRAGMENT_SLOTS);
        for (size_t i = 0; i < snapshotCount; ++i) {
            activeSlotsSnapshot[i] = m_activeFragmentSlots[i];
        }

        for (size_t i = 0; i < snapshotCount; ++i) {
            const int slotIdx = activeSlotsSnapshot[i];
            if (slotIdx < 0 || slotIdx >= static_cast<int>(MAX_FRAGMENT_SLOTS)) continue;
            FrameFragments& frag = m_fragmentStorage[static_cast<size_t>(slotIdx)];
            if (!frag.active) continue;
            if ((now - frag.lastUpdate) <= kFragmentStaleTimeout) continue;
            if (frag.bufferIndex >= 0) {
                releaseAssemblingBuffer(frag.bufferIndex);
                frag.bufferIndex = -1;
            }
            if (!frag.dropped) {
                m_droppedFrames.fetch_add(1, std::memory_order_relaxed);
            }
            unlinkFragment(&frag);
            if (cachedFrag == &frag) {
                cachedFrag = nullptr;
                cachedFrameId = 0;
            }
            releaseFragment(&frag);
        }
    };

    auto processPacket = [this, &cachedFrag, &cachedFrameId, &frameDone](
                             const uint8_t* packetData, int packetBytes,
                             std::chrono::steady_clock::time_point packetNow,
                             const sockaddr_in* fromAddr) {
        if (!packetData || packetBytes < 4) return;
        // Clock-sync pong (small control packet) - handle and return before the
        // frame-header path. One magic compare per packet; frame chunks fall
        // straight through.
        {
            uint32_t magic;
            std::memcpy(&magic, packetData, sizeof(magic));
            if (magic == UDP_SYNC_PONG_MAGIC) {
                handleSyncPong(packetData, packetBytes);
                return;
            }
        }
        if (packetBytes < static_cast<int>(sizeof(UDPPacketHeaderV2))) return;

        const auto* v2 = reinterpret_cast<const UDPPacketHeaderV2*>(packetData);
        if (v2->magic != UDP_PACKET_V3_MAGIC ||
            v2->headerSize < sizeof(UDPPacketHeaderV2) ||
            static_cast<size_t>(v2->headerSize) > static_cast<size_t>(packetBytes)) {
            return;
        }
        if (fromAddr) {
            rememberCreditTarget(*fromAddr);
        }

        const uint32_t frameId = v2->frameId;
        const uint16_t chunkIndex = v2->chunkIndex;
        const uint16_t totalChunks = v2->totalChunks;
        const uint32_t chunkSize = v2->chunkSize;
        const uint16_t frameWidth = v2->frameWidth;
        const uint16_t frameHeight = v2->frameHeight;
        const uint8_t bytesPerPixel = v2->bytesPerPixel;
        const uint8_t pixelFormat = v2->pixelFormat;
        const uint64_t captureUnixMicros = v2->captureUnixMicros;
        const size_t payloadOffset = v2->payloadOffset;
        const size_t frameBytes = v2->frameBytes;
        const uint8_t* payload = packetData + v2->headerSize;
        const size_t expectedPayload = static_cast<size_t>(packetBytes) - v2->headerSize;
        if (chunkSize != expectedPayload) return;

        if (totalChunks == 0 || chunkIndex >= totalChunks ||
            frameWidth == 0 || frameHeight == 0 ||
            !((bytesPerPixel == 3 && pixelFormat == UDP_PIXEL_FORMAT_RGB) ||
              (bytesPerPixel == 4 && pixelFormat == UDP_PIXEL_FORMAT_BGRA))) {
            return;
        }
        const size_t expectedFrameBytes =
            static_cast<size_t>(frameWidth) * static_cast<size_t>(frameHeight) *
            static_cast<size_t>(bytesPerPixel);
        if (frameBytes != expectedFrameBytes ||
            payloadOffset > frameBytes ||
            static_cast<size_t>(chunkSize) > frameBytes - payloadOffset) {
            return;
        }
        if (m_hasLatestPublishedFrameId &&
            (packetNow - m_latestPublishTime) <= kFrameIdResetIdleTimeout &&
            !isFrameIdNewer(frameId, m_latestPublishedFrameId)) {
            return;
        }

        FrameFragments* frag = nullptr;
        if (cachedFrag && cachedFrag->active && cachedFrameId == frameId &&
            cachedFrag->frameId == frameId) {
            frag = cachedFrag;
        } else {
            frag = findFragment(frameId);
            if (frag) {
                cachedFrag = frag;
                cachedFrameId = frameId;
            }
        }
        if (!frag) {
            frag = acquireFragment();
            if (!frag) {
                // No free fragment slot: drop this packet/frame.
                m_droppedFrames.fetch_add(1, std::memory_order_relaxed);
                return;
            }

            frag->totalPackets = totalChunks;
            frag->receivedCount = 0;
            frag->width = frameWidth;
            frag->height = frameHeight;
            frag->bytesPerPixel = bytesPerPixel;
            frag->pixelFormat = pixelFormat;
            frag->frameBytes = frameBytes;
            frag->captureUnixMicros = captureUnixMicros;
            frag->dropped = false;
            frag->bufferIndex = -1;
            frag->chunkStride = 0;
            frag->sourceAddr = fromAddr ? fromAddr->sin_addr.s_addr : 0;
            frag->sourcePort = fromAddr ? fromAddr->sin_port : 0;
            frag->useReceivedMask = (totalChunks <= 64);
            if (frag->useReceivedMask) {
                frag->receivedMask = 0;
            } else {
                if (frag->received.size() < totalChunks) {
                    frag->received.resize(totalChunks);
                }
                std::fill(frag->received.begin(), frag->received.begin() + totalChunks, 0);
            }
            frag->lastUpdate = packetNow;

            const size_t frameSize = frag->frameBytes;
            if (!ensurePinnedCapacity(frameSize)) {
                frag->dropped = true;
                m_droppedFrames.fetch_add(1, std::memory_order_relaxed);
            } else {
                frag->bufferIndex = reserveAssemblingBuffer();
                if (frag->bufferIndex < 0) {
                    frag->dropped = true;
                    m_droppedFrames.fetch_add(1, std::memory_order_relaxed);
                }
            }

            linkFragment(frag, frameId);
            cachedFrag = frag;
            cachedFrameId = frameId;
        }
        if (!frag) return;

        frag->lastUpdate = packetNow;
        if (frag->totalPackets != totalChunks ||
            frag->width != frameWidth ||
            frag->height != frameHeight ||
            frag->bytesPerPixel != bytesPerPixel ||
            frag->pixelFormat != pixelFormat ||
            frag->frameBytes != frameBytes) {
            if (!frag->dropped) {
                if (frag->bufferIndex >= 0) {
                    releaseAssemblingBuffer(frag->bufferIndex);
                    frag->bufferIndex = -1;
                }
                frag->dropped = true;
                m_droppedFrames.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        if (frag->dropped || frag->bufferIndex < 0) return;

        // One sender per frame. Frames are keyed by frameId alone, so a second
        // sender - or the same one restarted with its counter reset - could
        // otherwise interleave chunks into the same buffer and publish a frame
        // spliced from two sources.
        if (fromAddr && (frag->sourceAddr != fromAddr->sin_addr.s_addr ||
                         frag->sourcePort != fromAddr->sin_port)) {
            return;
        }

        // Validate the chunk against the sender's fixed layout:
        //   offset == chunkIndex * stride, size == min(stride, frameBytes - offset)
        // Counting chunks alone accepts a frame where two packets wrote the same
        // range: the count reaches totalChunks, the frame is published, and the
        // bytes nobody wrote are whatever the previous frame left in the buffer.
        {
            size_t stride = frag->chunkStride;
            if (stride == 0) {
                if (totalChunks == 1) {
                    stride = frameBytes;
                } else if (chunkIndex + 1 < totalChunks) {
                    stride = chunkSize;                 // a full-size chunk IS the stride
                } else if (chunkIndex > 0 && (payloadOffset % chunkIndex) == 0) {
                    stride = payloadOffset / chunkIndex;  // derive it from the final chunk
                }
                if (stride == 0) return;  // cannot place this chunk yet; wait for another
                // The stride must reproduce the sender's own chunk count.
                if ((frameBytes + stride - 1) / stride != totalChunks) return;
                frag->chunkStride = stride;
            }
            const size_t expectedOffset = static_cast<size_t>(chunkIndex) * stride;
            const size_t expectedSize = (frameBytes - expectedOffset < stride)
                                            ? (frameBytes - expectedOffset)
                                            : stride;
            if (payloadOffset != expectedOffset || chunkSize != expectedSize) {
                if (frag->bufferIndex >= 0) {
                    releaseAssemblingBuffer(frag->bufferIndex);
                    frag->bufferIndex = -1;
                }
                frag->dropped = true;
                m_droppedFrames.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }

        if (frag->useReceivedMask) {
            const uint64_t bit = (1ull << chunkIndex);
            if (frag->receivedMask & bit) return;
            frag->receivedMask |= bit;
        } else {
            if (chunkIndex >= frag->received.size() || frag->received[chunkIndex]) return;
            frag->received[chunkIndex] = 1;
        }

        const size_t frameSize = frag->frameBytes;
        if (frameSize == 0) return;
        const size_t offset = payloadOffset;
        if (offset >= frameSize) return;

        // Bounds-check the chunk against the destination buffer (capacity ==
        // frameSize). frameSize - offset is safe: offset < frameSize above. This
        // rejects a malformed/oversized chunk that would memcpy past the buffer.
        const size_t requestedSize = static_cast<size_t>(chunkSize);
        if (requestedSize == 0 || requestedSize > frameSize - offset) return;

        uint8_t* dst = m_pinnedFrameBuffer[frag->bufferIndex];
        if (!dst) return;
        std::memcpy(dst + offset, payload, requestedSize);
        frag->receivedCount++;

        if (frag->receivedCount == frag->totalPackets) {
            const int publishIdx = frag->bufferIndex;
            const uint16_t publishW = frag->width;
            const uint16_t publishH = frag->height;
            const uint8_t publishBpp = frag->bytesPerPixel;
            const uint8_t publishFormat = frag->pixelFormat;
            const uint64_t publishCaptureUs = frag->captureUnixMicros;
            const bool published = publishAssembledBuffer(
                publishIdx, publishW, publishH, frameId, publishBpp, publishFormat,
                publishCaptureUs, packetNow);

            frag->bufferIndex = -1;
            unlinkFragment(frag);
            if (cachedFrag == frag) {
                cachedFrag = nullptr;
                cachedFrameId = 0;
            }
            releaseFragment(frag);

            frameDone = true;
            // No locks are held at this point (publishAssembledBuffer releases
            // m_publishCvMutex before returning), so the callback can run inline.
            if (published && m_frameReadyCallback) {
                m_frameReadyCallback();
            }
        }
    };

    constexpr unsigned int kRecvBatchPackets = 32;
    constexpr size_t kMaxDatagramBytes = 65536;
    // Heap-allocate the 2MB batch buffer instead of placing it on the thread stack.
    std::vector<uint8_t> batchStorage(static_cast<size_t>(kRecvBatchPackets) * kMaxDatagramBytes);
    std::array<sockaddr_in, kRecvBatchPackets> batchFromAddr{};
    std::array<iovec, kRecvBatchPackets> batchIov{};
    std::array<mmsghdr, kRecvBatchPackets> batchMsgs{};
    for (unsigned int i = 0; i < kRecvBatchPackets; ++i) {
        batchIov[i].iov_base = batchStorage.data() + static_cast<size_t>(i) * kMaxDatagramBytes;
        batchIov[i].iov_len = kMaxDatagramBytes;
        batchMsgs[i].msg_hdr.msg_name = &batchFromAddr[i];
        batchMsgs[i].msg_hdr.msg_iov = &batchIov[i];
        batchMsgs[i].msg_hdr.msg_iovlen = 1;
        batchMsgs[i].msg_hdr.msg_control = nullptr;
        batchMsgs[i].msg_hdr.msg_controllen = 0;
        batchMsgs[i].msg_hdr.msg_flags = 0;
        batchMsgs[i].msg_hdr.msg_namelen = sizeof(sockaddr_in);
        batchMsgs[i].msg_len = 0;
    }

    uint64_t spinIdleCount = 0;
    int prevBatchCount = 0;
    // Busy-spin pacing under realtime scheduling only. A SCHED_FIFO thread that
    // never sleeps is parked by the kernel for 50ms of every second
    // (sched_rt_runtime_us), so it gives the core up on purpose where nothing can
    // arrive: right after a frame, for a quarter of the shortest recent frame gap.
    // With no traffic at all it blocks. Normal (CFS) threads are not throttled and
    // keep spinning: there the pause only costs ~10us (measured 2026-12-23).
    int schedPolicy = SCHED_OTHER;
    sched_param schedParam{};
    pthread_getschedparam(pthread_self(), &schedPolicy, &schedParam);
    const bool paceSpin = m_busySpin && (schedPolicy == SCHED_FIFO || schedPolicy == SCHED_RR);
    using SpinClock = std::chrono::steady_clock;
    constexpr auto kSpinIdleLimit = std::chrono::milliseconds(50);
    constexpr auto kMaxNap = std::chrono::microseconds(4000);
    std::array<SpinClock::duration, 4> frameGaps{};  // zero = unknown: no nap yet
    size_t frameGapPos = 0;
    SpinClock::time_point lastFrameAt{};
    SpinClock::time_point lastPacketAt = SpinClock::now();
    bool spinIdle = false;
    while (m_running.load(std::memory_order_relaxed)) {
        // Only reset entries that the previous recvmmsg() actually populated.
        // In busy-spin idle iterations prevBatchCount == 0, avoiding 32 struct
        // writes on every EAGAIN spin.
        for (int i = 0; i < prevBatchCount; ++i) {
            batchMsgs[static_cast<size_t>(i)].msg_hdr.msg_namelen = sizeof(sockaddr_in);
            batchMsgs[static_cast<size_t>(i)].msg_len = 0;
        }
        prevBatchCount = 0;

        // Busy-spin mode polls with MSG_DONTWAIT instead of sleeping in the
        // kernel, trading a pinned 100%-busy receive core for skipping the
        // IRQ -> scheduler wakeup on each frame's first packet (see SetBusySpin).
        const int batchCount = recvmmsg(
            m_recvSocket, batchMsgs.data(), kRecvBatchPackets,
            m_busySpin && !spinIdle ? MSG_DONTWAIT : MSG_WAITFORONE, nullptr);
        if (batchCount <= 0) {
            int err = errno;
            if (err == ETIMEDOUT || err == EWOULDBLOCK || err == EAGAIN) {
                if (m_busySpin && !spinIdle) {
                    // Spinning: the socket-timeout path never fires, so stale
                    // cleanup piggybacks on a coarse spin counter (~every 1k
                    // yields, well under the fragment stale window).
                    if (((++spinIdleCount) & 0x3FFu) == 0) {
                        const auto now = SpinClock::now();
                        cleanupStaleFragments(now);
                        spinIdle = paceSpin && now - lastPacketAt > kSpinIdleLimit;
                    }
#if defined(__aarch64__)
                    asm volatile("yield");
#endif
                    continue;
                }
                cleanupStaleFragments(std::chrono::steady_clock::now());
                continue;
            }
            if (err == EINTR) {
                continue;
            }
            continue;
        }

        prevBatchCount = batchCount;
        const auto batchNow = std::chrono::steady_clock::now();
        lastPacketAt = batchNow;
        spinIdle = false;
        frameDone = false;
        for (int i = 0; i < batchCount; ++i) {
            if (((++packetsSinceCleanup) & (kCleanupPacketInterval - 1)) == 0) {
                cleanupStaleFragments(batchNow);
            }
            processPacket(batchStorage.data() + static_cast<size_t>(i) * kMaxDatagramBytes,
                          static_cast<int>(batchMsgs[static_cast<size_t>(i)].msg_len),
                          batchNow,
                          &batchFromAddr[static_cast<size_t>(i)]);
        }
        if (paceSpin && frameDone) {
            frameGaps[frameGapPos++ % frameGaps.size()] = batchNow - lastFrameAt;
            lastFrameAt = batchNow;
            // Counted from the frame's arrival, so the submit above is included.
            const auto nap = std::min<SpinClock::duration>(
                *std::min_element(frameGaps.begin(), frameGaps.end()) / 4, kMaxNap);
            const auto left = batchNow + nap - SpinClock::now();
            if (left > SpinClock::duration::zero()) std::this_thread::sleep_for(left);
        }
    }
}

bool UDPCapture::AcquireFramePinned(void** pinnedRgbData, unsigned int* width,
                                    unsigned int* height, uint64_t* outFrameId,
                                    int* bufferIndex, uint32_t timeoutMs,
                                    uint8_t* bytesPerPixel, uint8_t* pixelFormat,
                                    uint64_t* outCaptureUnixMicros,
                                    void** outPinnedDeviceData) {
    if (!m_running.load(std::memory_order_relaxed)) return false;

    const auto deadline = (timeoutMs == 0)
        ? std::chrono::steady_clock::time_point{}
        : std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (m_running.load(std::memory_order_relaxed)) {
        const uint64_t seq = m_publishSeq.load(std::memory_order_acquire);
        if (seq != m_consumedSeq.load(std::memory_order_relaxed)) {
            // Hold the pool lock only while the buffer pointer is dereferenced.
            // The receive thread replaces the whole pool on a resolution
            // increase; the all-FREE check it does cannot see a consumer that is
            // mid-read here.
            std::lock_guard<std::mutex> poolLock(m_poolMutex);
            const int idx = m_latestBufferIndex.load(std::memory_order_acquire);
            if (idx >= 0 && idx < NUM_BUFFERS && m_pinnedFrameBuffer[idx]) {
                int expected = BUFFER_READY;
                if (m_bufferState[idx].compare_exchange_strong(
                        expected, BUFFER_IN_USE, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    // Record the generation of the buffer we actually took, not
                    // the m_publishSeq value read before choosing it.
                    m_consumedSeq.store(m_bufferPublishSeq[idx].load(std::memory_order_relaxed),
                                        std::memory_order_relaxed);
                    if (pinnedRgbData) *pinnedRgbData = m_pinnedFrameBuffer[idx];
                    if (outPinnedDeviceData) *outPinnedDeviceData = m_pinnedFrameDeviceBuffer[idx];
                    if (width) *width = m_bufferWidth[idx].load(std::memory_order_relaxed);
                    if (height) *height = m_bufferHeight[idx].load(std::memory_order_relaxed);
                    if (outFrameId) *outFrameId = m_bufferFrameId[idx].load(std::memory_order_relaxed);
                    if (outCaptureUnixMicros) {
                        *outCaptureUnixMicros =
                            m_bufferCaptureUnixMicros[idx].load(std::memory_order_relaxed);
                    }
                    if (bytesPerPixel) {
                        *bytesPerPixel = static_cast<uint8_t>(
                            m_bufferBytesPerPixel[idx].load(std::memory_order_relaxed));
                    }
                    if (pixelFormat) {
                        *pixelFormat = static_cast<uint8_t>(
                            m_bufferPixelFormat[idx].load(std::memory_order_relaxed));
                    }
                    if (bufferIndex) *bufferIndex = idx;
                    return true;
                }
            }
        }

        if (timeoutMs == 0) return false;
        // The deadline is checked HERE, not left to the wait predicate. A
        // predicate that is momentarily true with no takeable buffer (the newest
        // one is still ASSEMBLING, or was reclaimed) made wait_until return true
        // immediately, every time, and the retry loop then spun without ever
        // consulting the timeout.
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::unique_lock<std::mutex> lock(m_publishCvMutex);
        m_publishWaiters.fetch_add(1, std::memory_order_seq_cst);
        struct WaiterGuard {
            std::atomic<int>& counter;
            ~WaiterGuard() { counter.fetch_sub(1, std::memory_order_release); }
        } waiterGuard{m_publishWaiters};
        if (!m_running.load(std::memory_order_relaxed)) return false;
        m_publishCv.wait_until(lock, deadline, [&]() {
            return !m_running.load(std::memory_order_relaxed) ||
                   (m_publishSeq.load(std::memory_order_seq_cst) !=
                    m_consumedSeq.load(std::memory_order_relaxed));
        });
    }
    return false;
}

void UDPCapture::ReleaseFrame(int bufferIndex) {
    if (bufferIndex < 0 || bufferIndex >= NUM_BUFFERS) return;
    int expected = BUFFER_IN_USE;
    m_bufferState[bufferIndex].compare_exchange_strong(
        expected, BUFFER_FREE, std::memory_order_acq_rel, std::memory_order_relaxed);
}
