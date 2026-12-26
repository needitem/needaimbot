//! GamePC Screen Capture UDP Streamer — Rust port.
//!
//! Captures the Windows desktop via DXGI Desktop Duplication (DDA) and streams
//! RGB frames over UDP to the Jetson inference PC.  Wire format is
//! byte-identical to the C++ version.

mod capture; // Worker B creates this — DDA capture implementation
mod config;
mod frame; // Worker B creates this — LatestFrameSlot condvar slot
mod pixel;
mod stats;
mod udp;

use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::atomic::{fence, AtomicBool, AtomicI32, AtomicI64, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use socket2::{Domain, Protocol, SockAddr, Socket, Type};

use capture::{enumerate_capture_outputs, CaptureStatus, SimpleCapture};
use config::{clamp_packet_payload_bytes, load_config, parse_args, save_config, Config};
use frame::LatestFrameSlot;
use stats::{print_stats_line, StreamStats};
use udp::{
    read_frame_credit, send_frame_udp, wait_socket_readable, warn_if_payload_exceeds_mtu,
    UDP_PIXEL_FORMAT_RGB,
};

// ---------------------------------------------------------------------------
// Global running flag
// ---------------------------------------------------------------------------

static RUNNING: AtomicBool = AtomicBool::new(true);

// ---------------------------------------------------------------------------
// Windows realtime hints
// ---------------------------------------------------------------------------

/// Apply Windows thread priority hint.
///
/// Deliberately avoids `SetThreadIdealProcessor(cpu_count - 1 - offset)`: on
/// modern Intel hybrid CPUs (12th-14th gen / Core Ultra) the highest logical
/// indices are E-cores. Leaving ideal-processor unset lets Windows Thread
/// Director place `HIGH_PRIORITY_CLASS` + `THREAD_PRIORITY_HIGHEST` threads on
/// available P-cores.
///
/// On non-Windows platforms this is a no-op (the code is cross-compiled for
/// Windows but we keep it compilable everywhere for `cargo check` on the dev
/// host).
#[cfg(target_os = "windows")]
fn apply_windows_realtime_hint(thread_name: Option<&str>, _ideal_processor_offset: u32) {
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };

    unsafe {
        let thread = GetCurrentThread();
        let _ = SetThreadPriority(thread, THREAD_PRIORITY_HIGHEST);
    }

    // SetThreadDescription is optional (Win10 1607+). We skip the dynamic
    // lookup to keep this simple; the name is cosmetic.
    let _ = thread_name;
}

#[cfg(not(target_os = "windows"))]
fn apply_windows_realtime_hint(_thread_name: Option<&str>, _ideal_processor_offset: u32) {
    // No-op on non-Windows (allows `cargo check` on the dev host).
}

/// Enable 1ms timer resolution (Windows only).
#[cfg(target_os = "windows")]
fn enable_high_res_timer() -> bool {
    unsafe {
        windows::Win32::Media::timeBeginPeriod(1) == 0 // TIMERR_NOERROR
    }
}

#[cfg(not(target_os = "windows"))]
fn enable_high_res_timer() -> bool {
    true // no-op
}

/// Disable 1ms timer resolution.
#[cfg(target_os = "windows")]
fn disable_high_res_timer() {
    unsafe {
        windows::Win32::Media::timeEndPeriod(1);
    }
}

#[cfg(not(target_os = "windows"))]
fn disable_high_res_timer() {}

/// Set process priority to HIGH (Windows only).
#[cfg(target_os = "windows")]
fn set_high_priority_class() {
    use windows::Win32::System::Threading::{
        GetCurrentProcess, SetPriorityClass, HIGH_PRIORITY_CLASS,
    };
    unsafe {
        let _ = SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    }
}

#[cfg(not(target_os = "windows"))]
fn set_high_priority_class() {}

/// Opt out of Windows 11 power throttling. While the game covers this console,
/// Windows may otherwise ignore the 1ms timer request and run the process at a
/// power-saving clock.
#[cfg(target_os = "windows")]
fn disable_power_throttling() {
    use windows::Win32::System::Threading::{
        GetCurrentProcess, ProcessPowerThrottling, SetProcessInformation,
        PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
    };
    let set = |control_mask: u32| {
        // StateMask 0 = the controlled throttles are off.
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: control_mask,
            StateMask: 0,
        };
        unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                &state as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
            )
            .is_ok()
        }
    };
    // Fallback: older Windows only knows the first one and rejects unknown bits.
    if !set(PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION)
        && !set(PROCESS_POWER_THROTTLING_EXECUTION_SPEED)
    {
        eprintln!("Warning: could not opt out of Windows power throttling");
    }
}

#[cfg(not(target_os = "windows"))]
fn disable_power_throttling() {}

// ---------------------------------------------------------------------------
// Temporary High Performance power plan (restored on exit / Ctrl-C / close)
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
mod power_plan {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    // GUID_MIN_POWER_SAVINGS (High Performance): 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c
    const HIGH_PERF_GUID: Guid = Guid {
        data1: 0x8c5e7fda,
        data2: 0xe8bf,
        data3: 0x4a96,
        data4: [0x9a, 0x85, 0xa6, 0xe2, 0x3a, 0x8c, 0x63, 0x5c],
    };

    // Ultimate Performance: e9a42b02-d5df-448d-aa00-03f14749eb61
    const ULTIMATE_PERF_GUID: Guid = Guid {
        data1: 0xe9a42b02,
        data2: 0xd5df,
        data3: 0x448d,
        data4: [0xaa, 0x00, 0x03, 0xf1, 0x47, 0x49, 0xeb, 0x61],
    };

    #[link(name = "powrprof")]
    extern "system" {
        fn PowerGetActiveScheme(user_root_power_key: *mut c_void, active_policy_guid: *mut *mut Guid) -> u32;
        fn PowerSetActiveScheme(user_root_power_key: *mut c_void, scheme_guid: *const Guid) -> u32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LocalFree(hmem: *mut c_void) -> *mut c_void;
    }

    impl Guid {
        fn to_text(self) -> String {
            let d = self.data4;
            format!(
                "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                self.data1, self.data2, self.data3, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
            )
        }

        fn from_text(text: &str) -> Option<Self> {
            let hex: String = text.trim().chars().filter(|c| *c != '-').collect();
            if hex.len() != 32 {
                return None;
            }
            let v = u128::from_str_radix(&hex, 16).ok()?;
            Some(Self {
                data1: (v >> 96) as u32,
                data2: (v >> 80) as u16,
                data3: (v >> 64) as u16,
                data4: (v as u64).to_be_bytes(),
            })
        }
    }

    fn note_path() -> String {
        format!("{}power_plan_to_restore.txt", super::get_exe_directory())
    }

    /// The plan an earlier run did not get to restore, if any.
    fn read_note() -> Option<Guid> {
        Guid::from_text(&std::fs::read_to_string(note_path()).ok()?)
            .filter(|g| *g != HIGH_PERF_GUID)
    }

    static SAVED_SCHEME: Mutex<Option<Guid>> = Mutex::new(None);
    static NEEDS_RESTORE: AtomicBool = AtomicBool::new(false);

    pub struct PowerPlanGuard;

    impl PowerPlanGuard {
        /// Switch to High Performance for the lifetime of the streamer, saving
        /// the current power plan so it is restored on exit. The plan is also
        /// written to a file: if an earlier run was killed before it could restore,
        /// High Performance is still active and the file says what to go back to.
        /// Without such a file, High or Ultimate Performance is the user's choice.
        pub fn activate_high_performance() -> Self {
            unsafe {
                let mut active_ptr: *mut Guid = std::ptr::null_mut();
                if PowerGetActiveScheme(std::ptr::null_mut(), &mut active_ptr) != 0
                    || active_ptr.is_null()
                {
                    eprintln!("Warning: failed to query active Windows power plan");
                    return Self;
                }
                let orig = *active_ptr;
                LocalFree(active_ptr as *mut c_void);

                if orig == HIGH_PERF_GUID {
                    if let Some(left) = read_note() {
                        if let Ok(mut slot) = SAVED_SCHEME.lock() {
                            *slot = Some(left);
                        }
                        NEEDS_RESTORE.store(true, Ordering::SeqCst);
                        println!("Power plan: High Performance left by an earlier run (will restore on exit)");
                        return Self;
                    }
                }
                if orig == HIGH_PERF_GUID || orig == ULTIMATE_PERF_GUID {
                    println!("Power plan: already High/Ultimate Performance, leaving it");
                    return Self;
                }

                if let Ok(mut slot) = SAVED_SCHEME.lock() {
                    *slot = Some(orig);
                }
                if let Err(e) = std::fs::write(note_path(), orig.to_text()) {
                    eprintln!("Warning: failed to note the power plan: {}", e);
                }
                if PowerSetActiveScheme(std::ptr::null_mut(), &HIGH_PERF_GUID) == 0 {
                    NEEDS_RESTORE.store(true, Ordering::SeqCst);
                    println!("Power plan: switched to High Performance (will restore on exit)");
                } else {
                    let _ = std::fs::remove_file(note_path());
                    eprintln!("Warning: failed to switch Windows power plan to High Performance");
                }
            }
            Self
        }
    }

    /// Idempotent restore — safe to call from both `Drop` and `SetConsoleCtrlHandler`.
    pub fn restore() {
        // The lock is held until the plan is back: when Ctrl+C is restoring on its
        // own thread, main() waits here instead of ending the process halfway.
        if let Ok(mut slot) = SAVED_SCHEME.lock() {
            if !NEEDS_RESTORE.swap(false, Ordering::SeqCst) {
                return;
            }
            if let Some(orig) = slot.take() {
                unsafe {
                    if PowerSetActiveScheme(std::ptr::null_mut(), &orig) == 0 {
                        let _ = std::fs::remove_file(note_path());
                        println!("Power plan: restored previous Windows power plan");
                    } else {
                        eprintln!("Warning: failed to restore previous Windows power plan");
                    }
                }
            }
        }
    }

    impl Drop for PowerPlanGuard {
        fn drop(&mut self) {
            restore();
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod power_plan {
    pub struct PowerPlanGuard;
    impl PowerPlanGuard {
        pub fn activate_high_performance() -> Self {
            Self
        }
    }
    pub fn restore() {}
}

// ---------------------------------------------------------------------------
// Exe directory helper
// ---------------------------------------------------------------------------

fn get_exe_directory() -> String {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            return parent.to_string_lossy().into_owned() + std::path::MAIN_SEPARATOR_STR;
        }
    }
    String::new()
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    // ---- 1. Load config from exe directory ----
    let exe_dir = get_exe_directory();
    let config_path = format!("{}config.ini", exe_dir);
    let mut config = load_config(&config_path).unwrap_or_else(|e| {
        eprintln!("Warning: failed to read config: {}", e);
        Config::default()
    });

    // ---- 2. Parse CLI args (override config) ----
    let args: Vec<String> = std::env::args().collect();
    match parse_args(&args, &mut config) {
        Ok(false) => {
            // --help printed
            std::process::exit(0);
        }
        Err(e) => {
            eprintln!("Argument error: {}", e);
            std::process::exit(1);
        }
        Ok(true) => {}
    }
    config.packet_payload_bytes = clamp_packet_payload_bytes(config.packet_payload_bytes);

    // ---- 3. Enumerate outputs ----
    let available_outputs = enumerate_capture_outputs();
    if available_outputs.is_empty() {
        eprintln!("No capture outputs found");
        std::process::exit(1);
    }

    // ---- 4. GUI dialog (stub — the Win32 GUI is complex and optional) ----
    if config.use_gui {
        // TODO: Implement Win32 config dialog.  For now, the GUI is skipped
        // when running in CLI/headless mode.  Use --no-gui or UseGUI=0 in
        // config.ini. Printing a note so the operator knows.
        println!("GUI dialog not yet implemented in Rust port; proceeding with config.ini / CLI args");
        config.use_gui = false;
    }

    // Save config after GUI (or after deciding to skip it).
    if let Err(e) = save_config(&config, &config_path) {
        eprintln!("Warning: failed to save config to '{}': {}", config_path, e);
    }

    // ---- 5. Select output ----
    let selected_output = available_outputs
        .iter()
        .find(|o| o.index == config.output_index)
        .unwrap_or_else(|| {
            println!(
                "Invalid output index. Falling back to output {}",
                available_outputs[0].index
            );
            &available_outputs[0]
        });
    let output_index = selected_output.index;

    if selected_output.refresh_hz > 0 && config.target_fps < selected_output.refresh_hz {
        println!(
            "Note: target FPS ({}) is below monitor refresh rate ({}Hz); \
             capture is rate-capped. Set FPS >= refresh for lowest latency",
            config.target_fps, selected_output.refresh_hz
        );
    }
    if config.target_fps <= 0 {
        eprintln!("TargetFPS must be positive");
        std::process::exit(1);
    }
    if config.capture_width <= 0
        || config.capture_height <= 0
        || config.capture_width > u16::MAX as i32
        || config.capture_height > u16::MAX as i32
    {
        eprintln!(
            "CaptureWidth/CaptureHeight must be in range 1..{}",
            u16::MAX
        );
        std::process::exit(1);
    }

    // ---- Signal handling ----
    // Set Ctrl+C handler.
    let _ = ctrlc_handler();

    // ---- 6. Initialize capture ----
    let mut capture_device = SimpleCapture::new();
    if !capture_device.initialize(output_index) {
        eprintln!("Failed to initialize screen capture");
        std::process::exit(1);
    }

    println!("Output: {}", selected_output.label);
    println!(
        "Screen: {}x{}",
        capture_device.screen_width(),
        capture_device.screen_height()
    );

    if config.capture_width > capture_device.screen_width()
        || config.capture_height > capture_device.screen_height()
    {
        eprintln!("Capture region is larger than selected output");
        std::process::exit(1);
    }

    // Compute capture position (center offset or absolute).
    let output_center_x = capture_device.screen_width() / 2;
    let output_center_y = capture_device.screen_height() / 2;
    if config.use_capture_offset {
        config.capture_x =
            output_center_x + config.capture_offset_x - config.capture_width / 2;
        config.capture_y =
            output_center_y + config.capture_offset_y - config.capture_height / 2;
    } else if config.capture_x == 0 && config.capture_y == 0 {
        config.capture_x = (capture_device.screen_width() - config.capture_width) / 2;
        config.capture_y = (capture_device.screen_height() - config.capture_height) / 2;
    }

    let max_capture_x = capture_device.screen_width() - config.capture_width;
    let max_capture_y = capture_device.screen_height() - config.capture_height;
    let requested_x = config.capture_x;
    let requested_y = config.capture_y;
    config.capture_x = config.capture_x.clamp(0, max_capture_x);
    config.capture_y = config.capture_y.clamp(0, max_capture_y);
    if config.capture_x != requested_x || config.capture_y != requested_y {
        println!(
            "Capture region clamped from {},{} to {},{}",
            requested_x, requested_y, config.capture_x, config.capture_y
        );
    }

    println!(
        "Capture region: {},{} {}x{}",
        config.capture_x, config.capture_y, config.capture_width, config.capture_height
    );
    println!(
        "Capture center: {},{} (output center: {},{})",
        config.capture_x + config.capture_width / 2,
        config.capture_y + config.capture_height / 2,
        output_center_x,
        output_center_y
    );
    if config.use_capture_offset {
        println!(
            "Capture offset: {},{} (from selected output center)",
            config.capture_offset_x, config.capture_offset_y
        );
    } else {
        println!("Capture mode: absolute top-left (CaptureX/Y)");
    }

    let wire_bpp: u8 = 3; // RGB = 3 bytes/pixel
    let wire_pixel_format: u8 = UDP_PIXEL_FORMAT_RGB;
    let effective_payload = clamp_packet_payload_bytes(config.packet_payload_bytes);
    warn_if_payload_exceeds_mtu(effective_payload);
    let max_payload = effective_payload as usize;

    // ---- 7. Create UDP socket ----
    let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP)).unwrap_or_else(|e| {
        eprintln!("Failed to create socket: {}", e);
        std::process::exit(1);
    });

    // 2 MB send buffer
    let _ = socket.set_send_buffer_size(2 * 1024 * 1024);
    socket.set_nonblocking(true).unwrap_or_else(|e| {
        eprintln!("Warning: failed to set UDP sender socket to non-blocking mode: {}", e);
    });

    // ---- 8. Bind if local_bind_ip set ----
    if !config.local_bind_ip.is_empty() {
        let bind_ip: Ipv4Addr = config.local_bind_ip.parse().unwrap_or_else(|_| {
            eprintln!("Invalid LocalBindIP: {}", config.local_bind_ip);
            std::process::exit(1);
        });
        let bind_addr = SocketAddrV4::new(bind_ip, 0);
        socket
            .bind(&SockAddr::from(SocketAddr::V4(bind_addr)))
            .unwrap_or_else(|e| {
                eprintln!(
                    "Failed to bind sender socket to {}: {}",
                    config.local_bind_ip, e
                );
                std::process::exit(1);
            });
    }

    // ---- 9. Set destination addr ----
    let dest_ip: Ipv4Addr = config.inference_ip.parse().unwrap_or_else(|_| {
        eprintln!("Invalid InferenceIP: {}", config.inference_ip);
        std::process::exit(1);
    });
    let dest_addr = SocketAddr::V4(SocketAddrV4::new(dest_ip, config.send_port));

    // Print bound address info.
    let bound_ip_text = socket
        .local_addr()
        .ok()
        .and_then(|sa| sa.as_socket_ipv4().map(|v4| v4.ip().to_string()))
        .unwrap_or_else(|| "auto".to_string());

    println!(
        "GamePC Streamer (RGB, {}B payload, UDP V3) started",
        max_payload
    );
    println!("Sending to: {}:{}", config.inference_ip, config.send_port);
    println!("Local bind IP: {}", bound_ip_text);
    println!(
        "Capture: event-driven (synced to presents), FPS cap: {}",
        config.target_fps
    );
    println!("Capture timeout: {}ms", config.capture_timeout_ms);
    println!("Press Ctrl+C to exit\n");

    // ---- OS tuning ----
    let _power_plan_guard = power_plan::PowerPlanGuard::activate_high_performance();
    let high_res_timer = enable_high_res_timer();
    if !high_res_timer {
        eprintln!("Warning: failed to enable 1ms timer resolution");
    }
    set_high_priority_class();
    disable_power_throttling();

    // ---- Shared state ----
    let latest_frame = Arc::new(LatestFrameSlot::new());
    let stats = Arc::new(StreamStats::new());
    let frame_credits = Arc::new(AtomicI32::new(1)); // Bootstrap one credit
    let min_credit_frame_id = Arc::new(AtomicU32::new(0));

    let credit_recovery_timeout =
        Duration::from_millis(config.credit_timeout_ms.clamp(5, 1000) as u64);
    let credit_recovery_us = credit_recovery_timeout.as_micros() as i64;
    let program_start = Instant::now();

    // Shared send serialization so capture-main can send inline when a credit is
    // already ready (zero thread-hop fast path) while sender_thread only handles
    // frames deferred during credit=0 windows.
    // Lock order: send_frame_id -> latest_frame.data. A frame leaves the slot only
    // under send_frame_id, so an older frame can never be sent after a newer one.
    let send_frame_id = Arc::new(Mutex::new(0u32));
    let last_send_attempt_us = Arc::new(AtomicI64::new(-credit_recovery_us));
    let has_deferred_frame = Arc::new(AtomicBool::new(false));

    fn try_consume_credit(credits: &AtomicI32) -> bool {
        let mut cur = credits.load(Ordering::Acquire);
        while cur > 0 {
            match credits.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(next) => cur = next,
            }
        }
        false
    }

    let socket = Arc::new(socket);

    // ---- 10. Credit thread ----
    let credit_socket = Arc::clone(&socket);
    let credit_frame_credits = Arc::clone(&frame_credits);
    let credit_min_id = Arc::clone(&min_credit_frame_id);
    let credit_stats = Arc::clone(&stats);
    let credit_latest = Arc::clone(&latest_frame);
    let credit_has_deferred = Arc::clone(&has_deferred_frame);
    let credit_thread = std::thread::Builder::new()
        .name("udp-credit".into())
        .spawn(move || {
            apply_windows_realtime_hint(Some("udp-credit"), 1);
            while RUNNING.load(Ordering::Relaxed) {
                let notify = || {
                    // The sender only has work while a frame is deferred; waking it
                    // for every credit costs the game a thread switch per frame. The
                    // fence pairs with the one after a frame is deferred: either this
                    // sees the frame, or the sender sees the credit.
                    fence(Ordering::SeqCst);
                    if credit_has_deferred.load(Ordering::Acquire) {
                        // Brief lock synchronizes credit visibility with
                        // wait_sendable's predicate to prevent lost wakeups.
                        drop(credit_latest.data.lock());
                        credit_latest.cv.notify_one();
                    }
                };
                let mut got_any = false;
                while read_frame_credit(
                    &credit_socket,
                    &credit_frame_credits,
                    &credit_min_id,
                    &credit_stats.credit_packets,
                    &notify,
                ) {
                    got_any = true;
                }
                if !got_any {
                    // Block in select(): credits and clock-sync pings wake it at
                    // once, the timeout only bounds how late a shutdown is seen.
                    wait_socket_readable(&credit_socket, 50);
                }
            }
        })
        .expect("failed to spawn credit thread");

    // ---- 11. Sender thread (deferred credit=0 / recovery sends) ----
    let send_socket = Arc::clone(&socket);
    let send_frame_credits = Arc::clone(&frame_credits);
    let send_min_id = Arc::clone(&min_credit_frame_id);
    let send_stats = Arc::clone(&stats);
    let send_latest = Arc::clone(&latest_frame);
    let send_frame_id_thr = Arc::clone(&send_frame_id);
    let send_last_attempt_us = Arc::clone(&last_send_attempt_us);
    let send_has_deferred = Arc::clone(&has_deferred_frame);
    let sender_thread = std::thread::Builder::new()
        .name("udp-send".into())
        .spawn(move || {
            apply_windows_realtime_hint(Some("udp-send"), 0);
            let mut rgb_local: Vec<u8> = Vec::new();
            let mut last_sent_sequence: u64 = 0;

            while RUNNING.load(Ordering::Relaxed) {
                // Wait for a new frame + credit (or recovery timeout).
                if !send_latest.wait_sendable(last_sent_sequence, || {
                    send_frame_credits.load(Ordering::Acquire) > 0
                        || program_start.elapsed().as_micros() as i64
                            - send_last_attempt_us.load(Ordering::Acquire)
                            >= credit_recovery_us
                }) {
                    continue;
                }

                let mut fid_guard = send_frame_id_thr.lock().unwrap();
                let (send_width, send_height, send_capture_unix_micros) = {
                    // Re-check: capture-main may have sent a newer frame inline and
                    // discarded this one, or replaced it, since the wait returned.
                    let mut lock = send_latest.data.lock().unwrap();
                    if !lock.has_frame || lock.sequence == last_sent_sequence {
                        continue;
                    }

                    let consumed_credit = try_consume_credit(&send_frame_credits);
                    let now_us = program_start.elapsed().as_micros() as i64;
                    let is_recovery = !consumed_credit
                        && (now_us - send_last_attempt_us.load(Ordering::Acquire))
                            >= credit_recovery_us;
                    if !consumed_credit && !is_recovery {
                        continue;
                    }
                    if !consumed_credit {
                        send_stats.recovery_sends.fetch_add(1, Ordering::Relaxed);
                    }

                    last_sent_sequence = lock.sequence;
                    std::mem::swap(&mut rgb_local, &mut lock.rgb);
                    lock.has_frame = false;
                    send_has_deferred.store(false, Ordering::Release);
                    (lock.width, lock.height, lock.capture_unix_micros)
                };

                if rgb_local.is_empty() || send_width == 0 || send_height == 0 {
                    continue;
                }

                let frame_size = rgb_local.len();
                if frame_size == 0 || frame_size > u32::MAX as usize {
                    continue;
                }

                send_stats.output_frames.fetch_add(1, Ordering::Relaxed);

                let requested_min = send_min_id.load(Ordering::Acquire);
                if *fid_guard < requested_min {
                    *fid_guard = requested_min;
                }

                let send_start = Instant::now();
                let result = send_frame_udp(
                    &send_socket,
                    &dest_addr,
                    &rgb_local,
                    frame_size,
                    *fid_guard,
                    send_width,
                    send_height,
                    wire_pixel_format,
                    wire_bpp,
                    max_payload,
                    send_capture_unix_micros,
                );
                let send_elapsed = send_start.elapsed();

                send_stats.total_send_us.fetch_add(
                    send_elapsed.as_micros() as i64,
                    Ordering::Relaxed,
                );
                send_stats.total_packets.fetch_add(
                    result.total_packets as u64,
                    Ordering::Relaxed,
                );

                *fid_guard = fid_guard.wrapping_add(1);
                send_last_attempt_us.store(
                    program_start.elapsed().as_micros() as i64,
                    Ordering::Release,
                );

                if result.would_block {
                    send_stats.would_block_drops.fetch_add(1, Ordering::Relaxed);
                }
                if !result.sent {
                    send_stats.dropped_frames.fetch_add(1, Ordering::Relaxed);
                } else {
                    send_stats.sent_frames.fetch_add(1, Ordering::Relaxed);
                    send_stats
                        .total_bytes
                        .fetch_add(frame_size as u64, Ordering::Relaxed);
                }
            }
        })
        .expect("failed to spawn sender thread");

    // Status line. On its own thread: console output can block for milliseconds, or
    // for as long as text is selected in the window, and must not hold up capture.
    // Not joined at exit for the same reason.
    {
        let stats = Arc::clone(&stats);
        let _ = std::thread::Builder::new().name("stats".into()).spawn(move || {
            let mut stats_start = Instant::now();
            while RUNNING.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1001));
                stats_start = print_stats_line(&stats, stats_start, max_payload);
            }
        });
    }

    // ---- 12. Main capture loop ----
    // When TargetFPS >= monitor refresh rate, DDA `AcquireNextFrame` is already
    // paced by monitor presents: do not run an extra software sleep cap (which
    // on Windows has 1ms quantization and shifts past the next present when
    // combined with immediate single-staging GPU readback).
    let rate_cap_active =
        selected_output.refresh_hz <= 0 || config.target_fps < selected_output.refresh_hz;
    let min_capture_interval =
        Duration::from_micros((1_000_000.0 / config.target_fps as f64) as u64);
    let mut last_capture_time = Instant::now() - min_capture_interval;
    let mut frame_data: Vec<u8> = Vec::new();

    // 0 would busy-spin, so clamp to at least 1ms.
    let capture_timeout_ms = config.capture_timeout_ms.clamp(1, 100) as u32;

    apply_windows_realtime_hint(Some("capture-main"), 2);

    while RUNNING.load(Ordering::Relaxed) {
        // Rate cap: only when TargetFPS is intentionally below monitor refresh
        // (or refresh rate is unknown).
        if rate_cap_active {
            let next_allowed = last_capture_time + min_capture_interval;
            let now = Instant::now();
            if now < next_allowed {
                std::thread::sleep(next_allowed - now);
            }
        }

        // Capture
        let t1 = Instant::now();
        let result = capture_device.capture_frame(
            &mut frame_data,
            config.capture_x,
            config.capture_y,
            config.capture_width,
            config.capture_height,
            capture_timeout_ms,
        );
        let t2 = Instant::now();
        stats.capture_attempts.fetch_add(1, Ordering::Relaxed);

        if result.success {
            // Anchor pacing to AcquireNextFrame completion (before GPU readback)
            // so readback time does not push the next capture deadline forward.
            last_capture_time = result.acquired_at.unwrap_or(t2);
            stats.captured_frames.fetch_add(1, Ordering::Relaxed);
            stats.total_capture_us.fetch_add(
                t2.duration_since(t1).as_micros() as i64,
                Ordering::Relaxed,
            );
            stats
                .total_acquire_us
                .fetch_add(result.acquire_us, Ordering::Relaxed);
            stats
                .total_readback_us
                .fetch_add(result.readback_us, Ordering::Relaxed);

            // Fast path: when no send is in progress and a credit is ready,
            // transmit inline on capture-main (avoids LatestFrameSlot mutex,
            // Vec swap, and Windows condvar/thread wakeup latency).
            let mut sent_inline = false;
            if let Ok(mut fid_guard) = send_frame_id.try_lock() {
                if try_consume_credit(&frame_credits) {
                    if has_deferred_frame.load(Ordering::Acquire) {
                        let mut slot_lock = latest_frame.data.lock().unwrap();
                        slot_lock.has_frame = false;
                        has_deferred_frame.store(false, Ordering::Release);
                    }
                    let frame_size = frame_data.len();
                    if frame_size > 0 && frame_size <= u32::MAX as usize {
                        stats.output_frames.fetch_add(1, Ordering::Relaxed);
                        let requested_min = min_credit_frame_id.load(Ordering::Acquire);
                        if *fid_guard < requested_min {
                            *fid_guard = requested_min;
                        }
                        let send_start = Instant::now();
                        let send_res = send_frame_udp(
                            &socket,
                            &dest_addr,
                            &frame_data,
                            frame_size,
                            *fid_guard,
                            config.capture_width as u16,
                            config.capture_height as u16,
                            wire_pixel_format,
                            wire_bpp,
                            max_payload,
                            result.capture_unix_micros,
                        );
                        let send_elapsed = send_start.elapsed();
                        stats.total_send_us.fetch_add(
                            send_elapsed.as_micros() as i64,
                            Ordering::Relaxed,
                        );
                        stats.total_packets.fetch_add(
                            send_res.total_packets as u64,
                            Ordering::Relaxed,
                        );
                        *fid_guard = fid_guard.wrapping_add(1);
                        last_send_attempt_us.store(
                            program_start.elapsed().as_micros() as i64,
                            Ordering::Release,
                        );
                        if send_res.would_block {
                            stats.would_block_drops.fetch_add(1, Ordering::Relaxed);
                        }
                        if !send_res.sent {
                            stats.dropped_frames.fetch_add(1, Ordering::Relaxed);
                        } else {
                            stats.sent_frames.fetch_add(1, Ordering::Relaxed);
                            stats
                                .total_bytes
                                .fetch_add(frame_size as u64, Ordering::Relaxed);
                        }
                    }
                    sent_inline = true;
                }
            }
            if !sent_inline {
                // Slow path: credit=0 or sender_thread busy -> hand off to sender_thread.
                {
                    let mut lock = latest_frame.data.lock().unwrap();
                    std::mem::swap(&mut lock.rgb, &mut frame_data);
                    lock.width = config.capture_width as u16;
                    lock.height = config.capture_height as u16;
                    lock.capture_unix_micros = result.capture_unix_micros;
                    lock.has_frame = true;
                    lock.sequence += 1;
                    has_deferred_frame.store(true, Ordering::Release);
                    fence(Ordering::SeqCst); // see the credit thread's notify
                }
                latest_frame.cv.notify_one();
            }
        } else {
            stats.skipped_frames.fetch_add(1, Ordering::Relaxed);
            stats
                .last_capture_hr
                .store(result.hr as u32, Ordering::Relaxed);
            match result.status {
                CaptureStatus::Timeout => {
                    stats.capture_timeouts.fetch_add(1, Ordering::Relaxed);
                }
                CaptureStatus::AccessLost => {
                    stats.capture_access_lost.fetch_add(1, Ordering::Relaxed);
                }
                CaptureStatus::Failed => {
                    stats.capture_failures.fetch_add(1, Ordering::Relaxed);
                }
                CaptureStatus::Captured => {}
            }
        }
    }

    // ---- Graceful shutdown ----
    println!("\nShutting down...");
    {
        let mut lock = latest_frame.data.lock().unwrap();
        lock.stopped = true;
    }
    latest_frame.cv.notify_all();
    let _ = sender_thread.join();
    let _ = credit_thread.join();

    if high_res_timer {
        disable_high_res_timer();
    }

    // Socket is dropped automatically.
}

// ---------------------------------------------------------------------------
// Ctrl+C / console-close handler
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
fn ctrlc_handler() -> Result<(), Box<dyn std::error::Error>> {
    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(
            handler_routine: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;

    unsafe extern "system" fn console_handler(ctrl_type: u32) -> i32 {
        RUNNING.store(false, Ordering::SeqCst);
        if ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT {
            // Restore now, in case main() is slow to stop. It still exits cleanly.
            power_plan::restore();
            return 1;
        }
        // CTRL_CLOSE_EVENT / CTRL_LOGOFF_EVENT / CTRL_SHUTDOWN_EVENT:
        // Windows may terminate the process before main() unwinds, so restore
        // the power plan and timer resolution immediately here.
        power_plan::restore();
        disable_high_res_timer();
        0
    }

    unsafe {
        SetConsoleCtrlHandler(Some(console_handler), 1);
    }
    Ok(())
}

#[cfg(not(target_os = "windows"))]
fn ctrlc_handler() -> Result<(), Box<dyn std::error::Error>> {
    extern "C" {
        fn signal(sig: std::os::raw::c_int, handler: extern "C" fn(i32)) -> usize;
    }
    extern "C" fn sigint_handler(_sig: i32) {
        RUNNING.store(false, Ordering::SeqCst);
    }
    unsafe {
        signal(2 /* SIGINT */, sigint_handler);
    }
    Ok(())
}
