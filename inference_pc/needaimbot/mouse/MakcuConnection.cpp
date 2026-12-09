#include "MakcuConnection.h"

#include <iostream>
#include <thread>
#include <mutex>
#include <chrono>
#include <cstring>
#include <cerrno>
#include <stdexcept>

#include <sys/ioctl.h>
#include <sched.h>
#include <pthread.h>
#include <unistd.h>
#include <poll.h>
#include <linux/serial.h>

/* ---------- Makcu-specific constants ---------------------------- */
static const uint32_t BOOT_BAUD = 115200;      // baud rate after initial connection
static const uint32_t WORK_BAUD = 4000000;     // working baud rate – 4 Mbit/s

/* Baud change command (from a.py): 0xDEAD0500A500093D00 */
static const uint8_t BAUD_CHANGE_CMD[9] =
{ 0xDE,0xAD,0x05,0x00,0xA5,0x00,0x09,0x3D,0x00 };

// Listener poll timeout: idle wake-ups are ~20/s instead of ~1000/s next to the
// latency-critical threads, and shutdown waits at most this long for the join.
static constexpr int kListenPollTimeoutMs = 50;
// Back-off when poll() reports a persistent error condition, to avoid a busy spin.
static constexpr int kListenErrorBackoffMs = 10;
// While disconnected the listener retries the full open/handshake this often.
// It runs on the listener thread only, so the move path never waits on it.
static constexpr auto kReconnectInterval = std::chrono::seconds(1);
// "Still disconnected" reminder period, so an unplugged device logs a line every
// few seconds instead of every frame/retry.
static constexpr auto kDisconnectReminderInterval = std::chrono::seconds(5);
// Minimum gap between generic "write failed" logs; the rest are counted.
static constexpr int64_t kWriteErrorLogIntervalNs = 2000000000LL;

namespace {
// errno values that mean the tty is gone (unplugged / hung up / fd invalid),
// as opposed to transient conditions such as EAGAIN.
bool isDisconnectErrno(int err) {
    return err == EIO || err == ENODEV || err == ENXIO || err == EBADF;
}

// On failure *errOut gets the errno that caused it (0 when there is none, e.g.
// a zero-length write). Untouched on success, so the hot path pays nothing.
bool writeAllSerialFd(int fd, const char* data, size_t size, bool failFastOnWouldBlock,
                      int* errOut) {
    if (fd < 0 || !data || size == 0) {
        *errOut = (fd < 0) ? EBADF : 0;
        return false;
    }

    size_t totalWritten = 0;
    while (totalWritten < size) {
        ssize_t written = ::write(fd, data + totalWritten, size - totalWritten);
        if (written > 0) {
            totalWritten += static_cast<size_t>(written);
            continue;
        }
        if (written == 0) {
            *errOut = 0;
            return false;
        }

        if (errno == EINTR) {
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (failFastOnWouldBlock) {
                *errOut = errno;
                return false;
            }
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLOUT;
            pfd.revents = 0;
            int pollRet = poll(&pfd, 1, 1);
            if (pollRet < 0 && errno == EINTR) {
                continue;
            }
            if (pollRet <= 0) {
                continue;
            }
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                *errOut = (pfd.revents & POLLNVAL) ? EBADF : EIO;
                return false;
            }
            continue;
        }
        *errOut = errno;
        return false;
    }

    return true;
}

int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace
// Auto-detect Makcu device - prefer CH343 driver device over cdc_acm
static std::string detectMakcuDevice() {
    // Priority order: CH343 driver device > cdc_acm device
    const char* candidates[] = {
        "/dev/ttyCH343USB0",  // CH343 driver (proper full-duplex support)
        "/dev/ttyCH343USB1",
        "/dev/ttyACM0",       // cdc_acm (fallback, may have RX issues)
        "/dev/ttyACM1",
        nullptr
    };

    for (int i = 0; candidates[i] != nullptr; ++i) {
        if (access(candidates[i], F_OK) == 0) {
            return std::string(candidates[i]);
        }
    }
    return "";
}

MakcuConnection::MakcuConnection(const std::string& port, unsigned int baud_rate,
                                 bool realtime_thread)
    : serial_fd_(-1),
      is_open_(false),
      realtime_thread_(realtime_thread),
      listening_(false),
      port_name_(port),
      baud_rate_(baud_rate)
{
    // Auto-detect Makcu device if port is empty or doesn't exist
    if (port_name_.empty() || access(port_name_.c_str(), F_OK) != 0) {
        std::string detected = detectMakcuDevice();
        if (!detected.empty()) {
            std::cout << "[Makcu] Auto-detected device: " << detected << std::endl;
            port_name_ = detected;
        }
    }

    try {
        if (!initializeMakcuConnection()) {
            throw std::runtime_error("Failed to initialize Makcu connection to " + port_name_);
        }
        std::cout << "[Makcu] Connected at " << baud_rate_ << " baud! PORT: " << port_name_
                  << " (Linux termios)" << std::endl;
    } catch (const std::exception& e) {
        cleanup();
        std::cerr << "[Makcu] Initialization error: " << e.what() << std::endl;
    }
}

bool MakcuConnection::initializeMakcuConnection() {
    // Check device exists
    if (access(port_name_.c_str(), F_OK) != 0) {
        std::cerr << "[Makcu] Device not found: " << port_name_ << std::endl;
        return false;
    }
    std::cout << "[Makcu] Device found: " << port_name_ << std::endl;

    const int fd = openAndHandshake(true);
    if (fd < 0) {
        return false;
    }
    serial_fd_ = fd;

    // Mark as open BEFORE starting listener thread
    is_open_ = true;

    try {
        startListening();
        std::cout << "[Makcu] Button polling started (" << baud_rate_ << " baud)" << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[Makcu] Failed to start listening thread: " << e.what() << std::endl;
        is_open_ = false;
        closeHandle();
        return false;
    }
}

// Full open + baud switch + flush + test-command sequence on a fresh fd. Shared
// by startup and by the listener's reconnect so a replugged device gets exactly
// the init it got at startup. Works on a local fd and never touches serial_fd_,
// so it is safe to run on the listener thread while senders are live.
// verbose=false (reconnect attempts) silences the step logs; the listener prints
// its own throttled status instead. Returns the ready fd, or -1 (nothing leaked).
int MakcuConnection::openAndHandshake(bool verbose) {
    // Step 1: Connect at boot baud rate (115200) and send baud change command
    int fd = open(port_name_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        if (verbose) {
            std::cerr << "[Makcu] Unable to open port: " << port_name_
                      << " (Error: " << strerror(errno) << ")" << std::endl;
        }
        return -1;
    }
    auto fail = [&]() {
        close(fd);
        if (verbose) {
            std::cout << "[Makcu] Port closed successfully." << std::endl;
        }
        return -1;
    };

    // Configure at boot baud rate first
    if (!configurePort(fd, BOOT_BAUD, verbose)) {
        if (verbose) {
            std::cerr << "[Makcu] Failed to configure at boot baud" << std::endl;
        }
        return fail();
    }
    if (verbose) {
        std::cout << "[Makcu] Opened at " << BOOT_BAUD << " baud (boot mode)" << std::endl;
    }

    // Send baud change command
    tcflush(fd, TCIOFLUSH);
    ssize_t w = ::write(fd, BAUD_CHANGE_CMD, sizeof(BAUD_CHANGE_CMD));
    if (w != sizeof(BAUD_CHANGE_CMD)) {
        if (verbose) {
            std::cerr << "[Makcu] Failed to send baud change command" << std::endl;
        }
        return fail();
    }
    tcdrain(fd);
    if (verbose) {
        std::cout << "[Makcu] Sent baud change command" << std::endl;
    }

    // Close and reopen at high speed
    close(fd);
    fd = -1;
    usleep(100000);  // 100ms for device to switch

    // Step 2: Reconnect at working baud rate (4Mbps)
    fd = open(port_name_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        if (verbose) {
            std::cerr << "[Makcu] Unable to reopen port at high speed" << std::endl;
        }
        return -1;
    }

    // Set DTR/RTS
    int modem_bits = TIOCM_DTR | TIOCM_RTS;
    ioctl(fd, TIOCMSET, &modem_bits);
    usleep(50000);  // 50ms
    tcflush(fd, TCIOFLUSH);

    if (!configurePort(fd, WORK_BAUD, verbose)) {
        return fail();
    }
    if (verbose) {
        std::cout << "[Makcu] Configured port at " << WORK_BAUD << " baud (fast mode)" << std::endl;
    }

    // CRITICAL: Thoroughly flush any stale data from previous sessions
    // This fixes the "intermittent connection" issue
    tcflush(fd, TCIOFLUSH);
    usleep(100000);  // 100ms

    // Drain any leftover data by reading until empty
    char drain_buf[256];
    int drain_count = 0;
    while (drain_count < 10) {  // Max 10 attempts
        ssize_t n = ::read(fd, drain_buf, sizeof(drain_buf));
        if (n <= 0) break;
        drain_count++;
        usleep(10000);  // 10ms between reads
    }
    if (drain_count > 0 && verbose) {
        std::cout << "[Makcu] Drained " << drain_count << " stale buffer(s)" << std::endl;
    }

    tcflush(fd, TCIOFLUSH);
    usleep(100000);  // Wait 100ms

    // First, stop any existing streaming mode (from previous session)
    const char* stop_stream = "km.buttons(0)\r";
    const ssize_t stopStreamWrite = ::write(fd, stop_stream, strlen(stop_stream));
    (void)stopStreamWrite;
    tcdrain(fd);
    usleep(100000);
    tcflush(fd, TCIOFLUSH);

    // Test communication with a simple command
    const char* test_cmd = "km.move(0,0)\r\n";
    ssize_t written = ::write(fd, test_cmd, strlen(test_cmd));
    if (written < 0) {
        if (verbose) {
            std::cerr << "[Makcu] Write test failed: " << strerror(errno) << std::endl;
        }
        return fail();
    }
    tcdrain(fd);
    usleep(50000);

    // Read response to verify device is responding
    char resp_buf[64];
    ssize_t resp_len = ::read(fd, resp_buf, sizeof(resp_buf) - 1);
    if (verbose) {
        if (resp_len > 0) {
            resp_buf[resp_len] = '\0';
            std::cout << "[Makcu] Device responded: " << resp_len << " bytes" << std::endl;
        } else {
            std::cout << "[Makcu] Warning: No response to test command (may still work)" << std::endl;
        }
    }
    tcflush(fd, TCIOFLUSH);

    return fd;
}

bool MakcuConnection::configurePort(int fd, int baud_rate, bool verbose) {
    struct termios tty_config;
    if (tcgetattr(fd, &tty_config) != 0) {
        if (verbose) {
            std::cerr << "[Makcu] Failed to get port attributes" << std::endl;
        }
        return false;
    }

    // Set baud rate
    speed_t speed;
    switch (baud_rate) {
        case 115200:  speed = B115200; break;
        case 230400:  speed = B230400; break;
        case 460800:  speed = B460800; break;
        case 500000:  speed = B500000; break;
        case 576000:  speed = B576000; break;
        case 921600:  speed = B921600; break;
        case 1000000: speed = B1000000; break;
        case 1152000: speed = B1152000; break;
        case 1500000: speed = B1500000; break;
        case 2000000: speed = B2000000; break;
        case 2500000: speed = B2500000; break;
        case 3000000: speed = B3000000; break;
        case 3500000: speed = B3500000; break;
        case 4000000: speed = B4000000; break;
        default:
            if (verbose) {
                std::cerr << "[Makcu] Unsupported baud rate: " << baud_rate << std::endl;
            }
            return false;
    }

    cfsetispeed(&tty_config, speed);
    cfsetospeed(&tty_config, speed);

    // 8N1, no flow control
    tty_config.c_cflag &= ~PARENB;        // No parity
    tty_config.c_cflag &= ~CSTOPB;        // 1 stop bit
    tty_config.c_cflag &= ~CSIZE;
    tty_config.c_cflag |= CS8;            // 8 bits
    tty_config.c_cflag &= ~CRTSCTS;       // No hardware flow control
    tty_config.c_cflag |= CREAD | CLOCAL; // Enable read, ignore modem control

    // Raw input
    tty_config.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);

    // Raw output
    tty_config.c_oflag &= ~OPOST;

    // No software flow control
    tty_config.c_iflag &= ~(IXON | IXOFF | IXANY);
    tty_config.c_iflag &= ~(IGNBRK | BRKINT | PARMRK | ISTRIP | INLCR | IGNCR | ICRNL);

    // Read settings: fully non-blocking (poll() gates reads). VTIME=1 would be a
    // 100ms timeout on any bare read() - avoid that footgun.
    tty_config.c_cc[VMIN] = 0;
    tty_config.c_cc[VTIME] = 0;

    if (tcsetattr(fd, TCSANOW, &tty_config) != 0) {
        if (verbose) {
            std::cerr << "[Makcu] Failed to set port attributes" << std::endl;
        }
        return false;
    }

    // Minimize the USB-serial latency timer (default ~16ms of RX buffering).
    // This is the single largest source of button-read latency / TX jitter.
    struct serial_struct ss;
    if (ioctl(fd, TIOCGSERIAL, &ss) == 0) {
        ss.flags |= ASYNC_LOW_LATENCY;
        if (ioctl(fd, TIOCSSERIAL, &ss) == 0 && verbose) {
            std::cout << "[Makcu] ASYNC_LOW_LATENCY enabled" << std::endl;
        }
    }

    return true;
}

void MakcuConnection::cleanup() {
    listening_ = false;
    button_cv_.notify_all();

    // Stop button streaming before closing - prevents stale data on next connect.
    // Under write_mutex_ because the listener may be swapping serial_fd_ in a
    // reconnect until it is joined below.
    {
        std::lock_guard<std::mutex> lock(write_mutex_);
        if (is_open_ && serial_fd_ >= 0) {
            std::cout << "[Makcu] Stopping button streaming..." << std::endl;
            const char* stop_stream = "km.buttons(0)\r";
            const ssize_t stopStreamWrite = ::write(serial_fd_, stop_stream, strlen(stop_stream));
            (void)stopStreamWrite;
            tcdrain(serial_fd_);
            usleep(50000);
            tcflush(serial_fd_, TCIOFLUSH);
        }
    }

    if (listening_thread_.joinable()) {
        try {
            listening_thread_.join();
        } catch (const std::exception& e) {
            std::cerr << "[Makcu] Error joining listening thread: " << e.what() << std::endl;
        }
    }

    // Close port properly for clean reconnection
    closeHandle();
    std::cout << "[Makcu] Cleanup complete" << std::endl;
}

void MakcuConnection::closeHandle() {
    if (serial_fd_ >= 0) {
        close(serial_fd_);
        serial_fd_ = -1;
        std::cout << "[Makcu] Port closed successfully." << std::endl;
    }
    is_open_ = false;
}

MakcuConnection::~MakcuConnection() {
    cleanup();
}

bool MakcuConnection::isOpen() const { return is_open_; }


namespace {
char* appendSignedInt(char* out, int value) {
    unsigned int magnitude = static_cast<unsigned int>(value);
    if (value < 0) {
        *out++ = '-';
        magnitude = 0u - magnitude;
    }

    char digits[10];
    int count = 0;
    do {
        digits[count++] = static_cast<char>('0' + (magnitude % 10u));
        magnitude /= 10u;
    } while (magnitude != 0u);

    while (count > 0) {
        *out++ = digits[--count];
    }
    return out;
}

size_t buildMoveCommand(char* out, int x, int y) {
    char* p = out;
    constexpr char prefix[] = "km.move(";
    std::memcpy(p, prefix, sizeof(prefix) - 1);
    p += sizeof(prefix) - 1;
    p = appendSignedInt(p, x);
    *p++ = ',';
    p = appendSignedInt(p, y);
    *p++ = ')';
    *p++ = '\r';
    *p++ = '\n';
    return static_cast<size_t>(p - out);
}

} // namespace

// ASCII "km.move(x,y)\r\n" only. The MAKCU binary move frame is intentionally NOT
// used - its per-move ACK echo floods the shared serial RX at aiming rates and
// drops button-mask events (thumb/right-click aim keys). See MakcuConnection.h.
void MakcuConnection::move(int x, int y) {
    if (x == 0 && y == 0) return;
    char command[32];
    const size_t cmdSize = buildMoveCommand(command, x, y);
    if (!sendCommandFast(command, cmdSize)) {
        // Fallback to blocking path to avoid silently dropping movement packets.
        sendCommand(command, cmdSize);
    }
}

// Both send paths: the cheap is_open_ check makes a disconnected device cost one
// atomic load per move (the move is dropped; reconnect is the listener's job).
// serial_fd_ is read only under write_mutex_, which the listener also holds to
// close/replace it. A disconnect is marked while still holding the mutex so a
// failure on the old fd can never mark a freshly reconnected port as down.
void MakcuConnection::sendCommand(const char* command, size_t size) {
    if (!command || size == 0) return;

    if (!is_open_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(write_mutex_);
    if (serial_fd_ < 0) return;
    int err = 0;
    if (!writeAllSerialFd(serial_fd_, command, size, false, &err)) {
        if (isDisconnectErrno(err)) {
            markDisconnected("write", err);
        } else {
            logWriteFailure(err);
        }
    }
}

bool MakcuConnection::sendCommandFast(const char* command, size_t size) {
    if (!command || size == 0) return false;

    if (!is_open_.load(std::memory_order_acquire)) return false;
    std::unique_lock<std::mutex> lock(write_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    if (serial_fd_ < 0) return false;
    int err = 0;
    if (writeAllSerialFd(serial_fd_, command, size, true, &err)) return true;
    if (isDisconnectErrno(err)) {
        markDisconnected("write", err);
    }
    return false;
}

// Rate-limited: a device that keeps failing writes without disconnecting used to
// print one line per frame. Any sender thread may get here, hence the CAS.
void MakcuConnection::logWriteFailure(int err) {
    const int64_t now = steadyNowNs();
    int64_t last = last_write_error_log_ns_.load(std::memory_order_relaxed);
    if ((last != 0 && now - last < kWriteErrorLogIntervalNs) ||
        !last_write_error_log_ns_.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
        suppressed_write_errors_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const uint32_t suppressed = suppressed_write_errors_.exchange(0, std::memory_order_relaxed);
    std::cerr << "[Makcu] Write operation failed";
    if (err != 0) {
        std::cerr << " (" << strerror(err) << ")";
    }
    if (suppressed > 0) {
        std::cerr << " [" << suppressed << " more suppressed]";
    }
    std::cerr << std::endl;
}

// Forces the published mask to "nothing held". Without this the last mask read
// before an unplug (e.g. aim key down) would stay asserted forever. Bumps the
// sequence only on an actual change so waiters are not woken for nothing.
void MakcuConnection::releaseButtons() {
    if (button_mask_.exchange(0, std::memory_order_acq_rel) != 0) {
        button_sequence_.fetch_add(1, std::memory_order_acq_rel);
        button_cv_.notify_all();
    }
}

// Callable from any thread. Only flips state; closing the fd and reconnecting
// are left to the listener so a sender never does slow work here. Logs once per
// disconnect: only the caller that actually flips is_open_ prints.
void MakcuConnection::markDisconnected(const char* source, int err) {
    const bool wasOpen = is_open_.exchange(false, std::memory_order_acq_rel);
    releaseButtons();
    if (wasOpen) {
        std::cerr << "[Makcu] Device disconnected (" << source;
        if (err != 0) {
            std::cerr << ": " << strerror(err);
        }
        std::cerr << ") on " << port_name_
                  << " - buttons released, moves dropped; reconnecting in background"
                  << std::endl;
    }
}

bool MakcuConnection::waitForButtonEvent(uint64_t last_sequence, int timeout_ms) {
    if (button_sequence_.load(std::memory_order_acquire) != last_sequence) {
        return true;
    }

    std::unique_lock<std::mutex> lock(button_mutex_);
    auto changed = [&]() {
        return !listening_.load(std::memory_order_acquire) ||
               button_sequence_.load(std::memory_order_acquire) != last_sequence;
    };

    if (timeout_ms <= 0) {
        button_cv_.wait(lock, changed);
        return button_sequence_.load(std::memory_order_acquire) != last_sequence;
    }

    const bool woke = button_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), changed);
    return woke && button_sequence_.load(std::memory_order_acquire) != last_sequence;
}

void MakcuConnection::startListening() {
    listening_ = true;
    listening_thread_ = std::thread(&MakcuConnection::listeningThreadFunc, this);
}

// km.buttons(1) + settle + echo drain on a given fd. Used for the initial port
// and for a reconnected one (before it is published to senders).
void MakcuConnection::enableButtonStreaming(int fd) {
    // Enable streaming mode: km.buttons(1) - raw mode, NO period parameter!
    // CRITICAL: Using period (e.g., km.buttons(1,10)) breaks streaming.
    // The correct format is km.buttons(1)\r with ONLY mode parameter.
    // Reference: EVENTURI project uses exactly this format.
    const char* stream_cmd = "km.buttons(1)\r";
    const ssize_t streamWrite = ::write(fd, stream_cmd, strlen(stream_cmd));
    (void)streamWrite;
    tcdrain(fd);
    usleep(100000);  // 100ms for device to start streaming

    // Drain the echo response
    char drain_buf[128];
    const ssize_t drainRead = ::read(fd, drain_buf, sizeof(drain_buf));
    (void)drainRead;
}

// Listener-thread only. Runs the same open/handshake/streaming sequence as
// startup on a private fd and publishes it only once it is fully ready, so
// senders (which bail on !is_open_) never see a half-initialized port.
bool MakcuConnection::tryReconnect() {
    // Cheap pre-check: while unplugged the node is gone; avoids an open() attempt.
    if (access(port_name_.c_str(), F_OK) != 0) {
        return false;
    }
    const int fd = openAndHandshake(false);
    if (fd < 0) {
        return false;
    }
    enableButtonStreaming(fd);
    {
        std::lock_guard<std::mutex> lock(write_mutex_);
        serial_fd_ = fd;
        is_open_.store(true, std::memory_order_release);
    }
    return true;
}

void MakcuConnection::listeningThreadFunc() {
    std::cout << "[Makcu] Button streaming thread started" << std::endl;

    // Set high priority for this thread. Gated by realtime_thread_ (the
    // realtime_threads_enabled config) like the other pipeline threads; this one
    // used to request SCHED_FIFO unconditionally. Failure is not fatal: fall
    // back to nice(-10) as before and say so once.
    if (realtime_thread_) {
        struct sched_param param;
        param.sched_priority = sched_get_priority_max(SCHED_FIFO);
        const int rtErr = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);
        if (rtErr != 0) {
            errno = 0;
            const int niceRet = nice(-10);
            const bool niceOk = !(niceRet == -1 && errno != 0);
            std::cout << "[Makcu] Warning: SCHED_FIFO for button listener failed ("
                      << strerror(rtErr) << "); running at normal priority"
                      << (niceOk ? " (nice -10)" : "") << std::endl;
        }
    }

    enableButtonStreaming(serial_fd_);

    std::cout << "[Makcu] Button streaming enabled (raw mode)" << std::endl;

    char read_buf[256];
    uint8_t last_mask = 0;

    using SteadyClock = std::chrono::steady_clock;
    SteadyClock::time_point nextReconnect{};
    SteadyClock::time_point nextReminder{};

    while (listening_) {
        if (!is_open_.load(std::memory_order_acquire)) {
            // serial_fd_ is only ever changed by this thread from here on, so the
            // unlocked read is safe; the close itself is done under write_mutex_
            // so no sender can be mid-write on (or later reuse) this fd number.
            if (serial_fd_ >= 0) {
                {
                    std::lock_guard<std::mutex> lock(write_mutex_);
                    close(serial_fd_);
                    serial_fd_ = -1;
                }
                // A mask byte read just before the flag flipped may have been
                // published after the sender cleared it; clear again.
                releaseButtons();
                // Forget the pre-disconnect state so the first mask after a
                // reconnect is published even if it equals the old one.
                last_mask = 0;
                const auto now = SteadyClock::now();
                nextReconnect = now + kReconnectInterval;
                nextReminder = now + kDisconnectReminderInterval;
            }

            const auto now = SteadyClock::now();
            if (now >= nextReconnect) {
                if (tryReconnect()) {
                    std::cout << "[Makcu] Reconnected to " << port_name_ << " at "
                              << baud_rate_ << " baud; button streaming resumed" << std::endl;
                    continue;
                }
                nextReconnect = SteadyClock::now() + kReconnectInterval;
                if (now >= nextReminder) {
                    nextReminder = now + kDisconnectReminderInterval;
                    std::cerr << "[Makcu] Still disconnected from " << port_name_
                              << "; retrying every "
                              << std::chrono::duration_cast<std::chrono::seconds>(kReconnectInterval).count()
                              << "s" << std::endl;
                }
            }
            // Short sleep keeps shutdown (listening_ == false) responsive.
            std::this_thread::sleep_for(std::chrono::milliseconds(kListenPollTimeoutMs));
            continue;
        }

        struct pollfd pfd;
        pfd.fd = serial_fd_;
        pfd.events = POLLIN | POLLERR | POLLHUP;
        pfd.revents = 0;

        // poll() returns as soon as button bytes arrive, so the timeout adds no
        // button latency; it only bounds how long cleanup() waits for this
        // thread to notice listening_ == false (<= kListenPollTimeoutMs).
        int pollRet = poll(&pfd, 1, kListenPollTimeoutMs);
        if (pollRet == 0) {
            continue;
        }
        if (pollRet < 0) {
            if (errno != EINTR) {
                std::this_thread::sleep_for(std::chrono::milliseconds(kListenErrorBackoffMs));
            }
            continue;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            // A hung-up tty (USB unplug) reports these permanently. CLOCAL is set,
            // so a modem-line change cannot cause them on a live port.
            markDisconnected((pfd.revents & POLLNVAL) ? "poll: invalid fd" : "poll: hangup", 0);
            continue;
        }

        // Read incoming data - button events come as single bytes (mask value)
        ssize_t n = ::read(serial_fd_, read_buf, sizeof(read_buf));
        if (n < 0) {
            const int readErr = errno;
            if (isDisconnectErrno(readErr)) {
                markDisconnected("read", readErr);
            }
            // EAGAIN/EINTR: nothing to read this round.
            continue;
        }
        // n == 0 is deliberately NOT treated as a disconnect: with VMIN=0/VTIME=0
        // a live tty also returns 0 when no byte is queued. A real hangup is
        // reported through POLLHUP above.
        if (n > 0) {
            // Process each byte - look for button mask values. ASCII move only,
            // so device output is just button masks (0x00-0x1F) plus printable
            // echo/prompt text, which is skipped below.
            for (ssize_t i = 0; i < n; i++) {
                uint8_t byte = static_cast<uint8_t>(read_buf[i]);

                // Skip printable ASCII chars (echo, prompt)
                if (byte >= 0x20 && byte <= 0x7E) continue;
                // Skip CR/LF
                if (byte == 0x0D || byte == 0x0A) continue;

                // Valid button mask: 0x00-0x1F (5 buttons max)
                if (byte <= 0x1F && byte != last_mask) {
                    last_mask = byte;

                    button_mask_.store(byte, std::memory_order_release);
                    button_sequence_.fetch_add(1, std::memory_order_acq_rel);
                    button_cv_.notify_all();
                }
            }
        }
    }

    // Stop streaming on exit (skipped when the device is gone; cleanup() closes
    // any fd still held).
    if (is_open_.load(std::memory_order_acquire) && serial_fd_ >= 0) {
        const char* stop_cmd = "km.buttons(0)\r";
        const ssize_t stopWrite = ::write(serial_fd_, stop_cmd, strlen(stop_cmd));
        (void)stopWrite;
        tcdrain(serial_fd_);
    }

    std::cout << "[Makcu] Button streaming stopped" << std::endl;
}
