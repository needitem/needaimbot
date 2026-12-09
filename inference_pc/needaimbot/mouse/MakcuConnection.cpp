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

namespace {
bool writeAllSerialFd(int fd, const char* data, size_t size, bool failFastOnWouldBlock) {
    if (fd < 0 || !data || size == 0) return false;

    size_t totalWritten = 0;
    while (totalWritten < size) {
        ssize_t written = ::write(fd, data + totalWritten, size - totalWritten);
        if (written > 0) {
            totalWritten += static_cast<size_t>(written);
            continue;
        }
        if (written == 0) {
            return false;
        }

        if (errno == EINTR) {
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (failFastOnWouldBlock) {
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
                return false;
            }
            continue;
        }
        return false;
    }

    return true;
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

MakcuConnection::MakcuConnection(const std::string& port, unsigned int baud_rate)
    : serial_fd_(-1),
      is_open_(false),
      listening_(false),
      port_name_(port),
      baud_rate_(baud_rate)
{
    memset(&tty_config_, 0, sizeof(tty_config_));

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

    // Step 1: Connect at boot baud rate (115200) and send baud change command
    serial_fd_ = open(port_name_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (serial_fd_ < 0) {
        std::cerr << "[Makcu] Unable to open port: " << port_name_
                  << " (Error: " << strerror(errno) << ")" << std::endl;
        return false;
    }

    // Configure at boot baud rate first
    if (!configurePort(BOOT_BAUD)) {
        std::cerr << "[Makcu] Failed to configure at boot baud" << std::endl;
        closeHandle();
        return false;
    }
    std::cout << "[Makcu] Opened at " << BOOT_BAUD << " baud (boot mode)" << std::endl;

    // Send baud change command
    tcflush(serial_fd_, TCIOFLUSH);
    ssize_t w = ::write(serial_fd_, BAUD_CHANGE_CMD, sizeof(BAUD_CHANGE_CMD));
    if (w != sizeof(BAUD_CHANGE_CMD)) {
        std::cerr << "[Makcu] Failed to send baud change command" << std::endl;
        closeHandle();
        return false;
    }
    tcdrain(serial_fd_);
    std::cout << "[Makcu] Sent baud change command" << std::endl;

    // Close and reopen at high speed
    close(serial_fd_);
    serial_fd_ = -1;
    usleep(100000);  // 100ms for device to switch

    // Step 2: Reconnect at working baud rate (4Mbps)
    serial_fd_ = open(port_name_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (serial_fd_ < 0) {
        std::cerr << "[Makcu] Unable to reopen port at high speed" << std::endl;
        return false;
    }

    // Set DTR/RTS
    int modem_bits = TIOCM_DTR | TIOCM_RTS;
    ioctl(serial_fd_, TIOCMSET, &modem_bits);
    usleep(50000);  // 50ms
    tcflush(serial_fd_, TCIOFLUSH);

    if (!configurePort(WORK_BAUD)) {
        closeHandle();
        return false;
    }
    std::cout << "[Makcu] Configured port at " << WORK_BAUD << " baud (fast mode)" << std::endl;

    // CRITICAL: Thoroughly flush any stale data from previous sessions
    // This fixes the "intermittent connection" issue
    tcflush(serial_fd_, TCIOFLUSH);
    usleep(100000);  // 100ms

    // Drain any leftover data by reading until empty
    char drain_buf[256];
    int drain_count = 0;
    while (drain_count < 10) {  // Max 10 attempts
        ssize_t n = ::read(serial_fd_, drain_buf, sizeof(drain_buf));
        if (n <= 0) break;
        drain_count++;
        usleep(10000);  // 10ms between reads
    }
    if (drain_count > 0) {
        std::cout << "[Makcu] Drained " << drain_count << " stale buffer(s)" << std::endl;
    }

    tcflush(serial_fd_, TCIOFLUSH);
    usleep(100000);  // Wait 100ms

    // First, stop any existing streaming mode (from previous session)
    const char* stop_stream = "km.buttons(0)\r";
    const ssize_t stopStreamWrite = ::write(serial_fd_, stop_stream, strlen(stop_stream));
    (void)stopStreamWrite;
    tcdrain(serial_fd_);
    usleep(100000);
    tcflush(serial_fd_, TCIOFLUSH);

    // Test communication with a simple command
    const char* test_cmd = "km.move(0,0)\r\n";
    ssize_t written = ::write(serial_fd_, test_cmd, strlen(test_cmd));
    if (written < 0) {
        std::cerr << "[Makcu] Write test failed: " << strerror(errno) << std::endl;
        closeHandle();
        return false;
    }
    tcdrain(serial_fd_);
    usleep(50000);

    // Read response to verify device is responding
    char resp_buf[64];
    ssize_t resp_len = ::read(serial_fd_, resp_buf, sizeof(resp_buf) - 1);
    if (resp_len > 0) {
        resp_buf[resp_len] = '\0';
        std::cout << "[Makcu] Device responded: " << resp_len << " bytes" << std::endl;
    } else {
        std::cout << "[Makcu] Warning: No response to test command (may still work)" << std::endl;
    }
    tcflush(serial_fd_, TCIOFLUSH);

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

bool MakcuConnection::configurePort(int baud_rate) {
    if (tcgetattr(serial_fd_, &tty_config_) != 0) {
        std::cerr << "[Makcu] Failed to get port attributes" << std::endl;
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
            std::cerr << "[Makcu] Unsupported baud rate: " << baud_rate << std::endl;
            return false;
    }

    cfsetispeed(&tty_config_, speed);
    cfsetospeed(&tty_config_, speed);

    // 8N1, no flow control
    tty_config_.c_cflag &= ~PARENB;        // No parity
    tty_config_.c_cflag &= ~CSTOPB;        // 1 stop bit
    tty_config_.c_cflag &= ~CSIZE;
    tty_config_.c_cflag |= CS8;            // 8 bits
    tty_config_.c_cflag &= ~CRTSCTS;       // No hardware flow control
    tty_config_.c_cflag |= CREAD | CLOCAL; // Enable read, ignore modem control

    // Raw input
    tty_config_.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);

    // Raw output
    tty_config_.c_oflag &= ~OPOST;

    // No software flow control
    tty_config_.c_iflag &= ~(IXON | IXOFF | IXANY);
    tty_config_.c_iflag &= ~(IGNBRK | BRKINT | PARMRK | ISTRIP | INLCR | IGNCR | ICRNL);

    // Read settings: fully non-blocking (poll() gates reads). VTIME=1 would be a
    // 100ms timeout on any bare read() - avoid that footgun.
    tty_config_.c_cc[VMIN] = 0;
    tty_config_.c_cc[VTIME] = 0;

    if (tcsetattr(serial_fd_, TCSANOW, &tty_config_) != 0) {
        std::cerr << "[Makcu] Failed to set port attributes" << std::endl;
        return false;
    }

    // Minimize the USB-serial latency timer (default ~16ms of RX buffering).
    // This is the single largest source of button-read latency / TX jitter.
    struct serial_struct ss;
    if (ioctl(serial_fd_, TIOCGSERIAL, &ss) == 0) {
        ss.flags |= ASYNC_LOW_LATENCY;
        if (ioctl(serial_fd_, TIOCSSERIAL, &ss) == 0) {
            std::cout << "[Makcu] ASYNC_LOW_LATENCY enabled" << std::endl;
        }
    }

    return true;
}

void MakcuConnection::cleanup() {
    listening_ = false;
    button_cv_.notify_all();

    // Stop button streaming before closing - prevents stale data on next connect
    if (is_open_ && serial_fd_ >= 0) {
        std::cout << "[Makcu] Stopping button streaming..." << std::endl;
        const char* stop_stream = "km.buttons(0)\r";
        const ssize_t stopStreamWrite = ::write(serial_fd_, stop_stream, strlen(stop_stream));
        (void)stopStreamWrite;
        tcdrain(serial_fd_);
        usleep(50000);
        tcflush(serial_fd_, TCIOFLUSH);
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

void MakcuConnection::sendCommand(const char* command, size_t size) {
    if (!command || size == 0) return;

    if (!is_open_ || serial_fd_ < 0) return;
    std::lock_guard<std::mutex> lock(write_mutex_);
    if (!writeAllSerialFd(serial_fd_, command, size, false)) {
        std::cerr << "[Makcu] Write operation failed" << std::endl;
    }
}

bool MakcuConnection::sendCommandFast(const char* command, size_t size) {
    if (!command || size == 0) return false;

    if (!is_open_ || serial_fd_ < 0) return false;
    std::unique_lock<std::mutex> lock(write_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    return writeAllSerialFd(serial_fd_, command, size, true);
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

void MakcuConnection::listeningThreadFunc() {
    std::cout << "[Makcu] Button streaming thread started" << std::endl;

    // Set high priority for this thread
    struct sched_param param;
    param.sched_priority = sched_get_priority_max(SCHED_FIFO);
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &param) != 0) {
        const int niceRet = nice(-10);
        (void)niceRet;
    }

    // Enable streaming mode: km.buttons(1) - raw mode, NO period parameter!
    // CRITICAL: Using period (e.g., km.buttons(1,10)) breaks streaming.
    // The correct format is km.buttons(1)\r with ONLY mode parameter.
    // Reference: EVENTURI project uses exactly this format.
    const char* stream_cmd = "km.buttons(1)\r";
    const ssize_t streamWrite = ::write(serial_fd_, stream_cmd, strlen(stream_cmd));
    (void)streamWrite;
    tcdrain(serial_fd_);
    usleep(100000);  // 100ms for device to start streaming

    // Drain the echo response
    char drain_buf[128];
    const ssize_t drainRead = ::read(serial_fd_, drain_buf, sizeof(drain_buf));
    (void)drainRead;

    std::cout << "[Makcu] Button streaming enabled (raw mode)" << std::endl;

    char read_buf[256];
    uint8_t last_mask = 0;


    while (listening_) {
        if (!is_open_ || serial_fd_ < 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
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
            // These stay asserted (e.g. device unplugged with the fd still open),
            // so poll() would return immediately forever; back off instead of spinning.
            std::this_thread::sleep_for(std::chrono::milliseconds(kListenErrorBackoffMs));
            continue;
        }

        // Read incoming data - button events come as single bytes (mask value)
        ssize_t n = ::read(serial_fd_, read_buf, sizeof(read_buf));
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

    // Stop streaming on exit
    const char* stop_cmd = "km.buttons(0)\r";
    const ssize_t stopWrite = ::write(serial_fd_, stop_cmd, strlen(stop_cmd));
    (void)stopWrite;
    tcdrain(serial_fd_);

    std::cout << "[Makcu] Button streaming stopped" << std::endl;
}
