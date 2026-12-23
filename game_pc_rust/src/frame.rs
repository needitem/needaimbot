//! Shared frame slot between the capture and sender threads.
//!
//! [`LatestFrameSlot`] holds a single latest-frame buffer protected by a mutex
//! and a condvar. The capture thread overwrites the slot with each new DDA grab;
//! the sender thread wakes up, swaps the RGB data out, and transmits it over
//! UDP. Only the most recent frame is ever retained -- old frames cannot queue
//! behind inference.

use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// Raw RGB frame data plus metadata written by the capture loop.
pub struct FrameData {
    /// RGB pixel data (3 bytes per pixel, row-major).
    pub rgb: Vec<u8>,
    /// Monotonically increasing sequence number (bumped on each post).
    pub sequence: u64,
    /// Wall-clock capture timestamp in microseconds since the UNIX epoch,
    /// stamped the instant `AcquireNextFrame` returns a new desktop frame.
    pub capture_unix_micros: u64,
    /// Frame width in pixels.
    pub width: u16,
    /// Frame height in pixels.
    pub height: u16,
    /// `true` when a new frame is available that the sender has not consumed.
    pub has_frame: bool,
    /// `true` when the capture loop has exited; the sender should drain and stop.
    pub stopped: bool,
}

impl Default for FrameData {
    fn default() -> Self {
        Self {
            rgb: Vec::new(),
            sequence: 0,
            capture_unix_micros: 0,
            width: 0,
            height: 0,
            has_frame: false,
            stopped: false,
        }
    }
}

/// A single-slot latest-frame buffer shared between the capture thread (writer)
/// and the sender thread (reader).
///
/// # Usage from the sender side
///
/// ```ignore
/// let mut local_rgb: Vec<u8> = Vec::new();
/// loop {
///     let mut data = slot.data.lock().unwrap();
///     // ... wait on slot.cv ...
///     std::mem::swap(&mut local_rgb, &mut data.rgb);
///     data.has_frame = false;
///     drop(data);
///     // send local_rgb over UDP
/// }
/// ```
pub struct LatestFrameSlot {
    pub data: Mutex<FrameData>,
    pub cv: Condvar,
}

impl LatestFrameSlot {
    pub fn new() -> Self {
        Self {
            data: Mutex::new(FrameData::default()),
            cv: Condvar::new(),
        }
    }

    /// Post a new captured frame, replacing any unconsumed previous frame.
    ///
    /// Takes ownership of the `rgb` vec; the caller should pass the buffer in
    /// and re-allocate or reuse a swapped-out buffer from the sender thread.
    pub fn post_frame(
        &self,
        rgb: Vec<u8>,
        width: u16,
        height: u16,
        capture_unix_micros: u64,
    ) {
        let mut data = self.data.lock().unwrap();
        data.rgb = rgb;
        data.width = width;
        data.height = height;
        data.capture_unix_micros = capture_unix_micros;
        data.has_frame = true;
        data.sequence += 1;
        drop(data);
        self.cv.notify_one();
    }

    /// Sender side: sleep until a frame newer than `last_sequence` may be sent,
    /// i.e. one is waiting and `may_send()` holds. Returns `true` then, `false`
    /// on a timeout (call again) or once stopped with nothing left to send.
    ///
    /// Almost every frame is sent inline by the capture thread, so with no frame
    /// waiting this sleeps for long; only a waiting frame is re-checked every
    /// millisecond, because `may_send()` can become true with time alone.
    pub fn wait_sendable(&self, last_sequence: u64, may_send: impl Fn() -> bool) -> bool {
        let is_new = |d: &FrameData| d.has_frame && d.sequence != last_sequence;
        let guard = self.data.lock().unwrap();
        let (guard, _) = self
            .cv
            .wait_timeout_while(guard, Duration::from_millis(100), |d| !is_new(d) && !d.stopped)
            .unwrap();
        if !is_new(&guard) {
            return false;
        }
        let (guard, wait) = self
            .cv
            .wait_timeout_while(guard, Duration::from_millis(1), |d| is_new(d) && !may_send())
            .unwrap();
        // The capture thread may have sent it inline meanwhile.
        is_new(&guard) && !wait.timed_out()
    }

    /// Signal that the capture loop has exited. Wakes all waiters so they can
    /// observe `stopped == true` and shut down.
    pub fn signal_stop(&self) {
        let mut data = self.data.lock().unwrap();
        data.stopped = true;
        drop(data);
        self.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::LatestFrameSlot;
    use std::sync::atomic::{fence, AtomicBool, AtomicI32, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    #[test]
    fn stop_wakes_an_idle_sender() {
        let slot = LatestFrameSlot::new();
        std::thread::scope(|s| {
            let t = s.spawn(|| {
                let start = Instant::now();
                while !slot.data.lock().unwrap().stopped {
                    assert!(!slot.wait_sendable(0, || true));
                }
                start.elapsed()
            });
            std::thread::sleep(Duration::from_millis(10));
            slot.signal_stop();
            assert!(t.join().unwrap() < Duration::from_millis(90));
        });
    }

    #[test]
    fn a_waiting_frame_is_rechecked_without_a_notification() {
        let slot = LatestFrameSlot::new();
        slot.post_frame(vec![0; 3], 1, 1, 0);
        let start = Instant::now();
        while !slot.wait_sendable(0, || start.elapsed() > Duration::from_millis(20)) {}
        assert!(start.elapsed() < Duration::from_millis(60));
    }

    /// Same handshake as main(): a frame is deferred while there is no credit, and
    /// the credit side only notifies when it sees a deferred frame. If a wakeup were
    /// lost the frame would still go out, but only after the 1 ms re-check.
    #[test]
    fn credits_always_release_a_deferred_frame() {
        const FRAMES: u64 = 20_000;
        let slot = LatestFrameSlot::new();
        let (credits, deferred, sent) = (AtomicI32::new(0), AtomicBool::new(false), AtomicU64::new(0));
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut last = 0;
                while last < FRAMES {
                    if !slot.wait_sendable(last, || credits.load(Ordering::Acquire) > 0) {
                        continue;
                    }
                    let mut d = slot.data.lock().unwrap();
                    credits.fetch_sub(1, Ordering::AcqRel);
                    d.has_frame = false;
                    last = d.sequence;
                    deferred.store(false, Ordering::Release);
                    sent.store(last, Ordering::Release);
                }
            });
            s.spawn(|| {
                for i in 0..FRAMES {
                    while sent.load(Ordering::Acquire) < i {
                        std::hint::spin_loop();
                    }
                    credits.fetch_add(1, Ordering::AcqRel);
                    fence(Ordering::SeqCst);
                    if deferred.load(Ordering::Acquire) {
                        drop(slot.data.lock());
                        slot.cv.notify_one();
                    }
                }
            });
            for i in 0..FRAMES {
                while sent.load(Ordering::Acquire) < i {
                    std::hint::spin_loop();
                }
                let mut d = slot.data.lock().unwrap();
                d.has_frame = true;
                d.sequence += 1;
                deferred.store(true, Ordering::Release);
                fence(Ordering::SeqCst);
                drop(d);
                slot.cv.notify_one();
            }
        });
        assert_eq!(sent.load(Ordering::Acquire), FRAMES);
    }
}
