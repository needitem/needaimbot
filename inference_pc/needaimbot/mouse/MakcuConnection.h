#ifndef MAKCUCONNECTION_H
#define MAKCUCONNECTION_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <mutex>

#include <termios.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>

class MakcuConnection
{
public:
    // realtime_thread gates the button listener's SCHED_FIFO request (wire it to
    // realtime_threads_enabled). It is a constructor argument, not a setter,
    // because the listener thread is started inside the constructor. Defaults to
    // true so existing call sites keep their previous (always-FIFO) behavior.
    MakcuConnection(const std::string& port, unsigned int baud_rate,
                    bool realtime_thread = true);
    ~MakcuConnection();

    // True while the device is connected. Goes false on a detected disconnect
    // (button mask is then forced to 0 and move() drops commands); the listener
    // thread reopens the port about once per second and sets it true again.
    bool isOpen() const;
    // move() always uses the ASCII "km.move(x,y)\r\n" encoding. The MAKCU binary
    // move frame was tried and deliberately dropped: every binary setter echoes
    // an ACK frame ([0x50][0x0D]...) back on the shared serial line, and at aiming
    // rates (~144 Hz) that flood starves/desyncs the button-mask parser so aim-key
    // presses (Side2 thumb, right-click) get dropped. ASCII echoes are printable
    // and skipped cleanly, so ASCII is the only supported encoding. Do NOT add a
    // binary path back without also solving the RX-flood problem (e.g. km.echo(0),
    // which on the test firmware did not reliably fix it). ~20us serial savings
    // are not worth the button-reliability risk.
    void move(int x, int y);
    uint8_t buttonMask() const { return button_mask_.load(std::memory_order_acquire); }
    uint64_t buttonSequence() const { return button_sequence_.load(std::memory_order_acquire); }
    bool waitForButtonEvent(uint64_t last_sequence, int timeout_ms);

private:
    void sendCommand(const char* command, size_t size);
    bool sendCommandFast(const char* command, size_t size);

    void startListening();
    void listeningThreadFunc();

    bool initializeMakcuConnection();
    int openAndHandshake(bool verbose);
    void enableButtonStreaming(int fd);
    bool tryReconnect();
    void markDisconnected(const char* source, int err);
    void releaseButtons();
    void logWriteFailure(int err);
    void cleanup();
    void closeHandle();

    bool configurePort(int fd, int baud_rate, bool verbose);

    // Written only by the constructor/cleanup (listener not running) and by the
    // listener thread under write_mutex_; senders read it only under
    // write_mutex_, so a closed fd number can never be reused by a sender.
    int serial_fd_;

    std::atomic<bool> is_open_;
    const bool realtime_thread_;
    // Throttle for the generic "write failed" log (any thread may hit it).
    std::atomic<int64_t> last_write_error_log_ns_{0};
    std::atomic<uint32_t> suppressed_write_errors_{0};
    std::atomic<bool> listening_;
    std::atomic<uint8_t> button_mask_{0};
    std::atomic<uint64_t> button_sequence_{0};
    std::thread listening_thread_;
    std::mutex write_mutex_;
    std::mutex button_mutex_;
    std::condition_variable button_cv_;
    std::string port_name_;
    unsigned int baud_rate_;
};

#endif // MAKCUCONNECTION_H
