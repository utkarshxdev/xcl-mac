//! Process-wide logger. The file handle is opened once at startup (before any file
//! hooks are installed) so logging never re-enters the VFS.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Level {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
    Trace = 4,
}

impl Level {
    pub fn parse(s: &str) -> Level {
        match s.to_ascii_lowercase().as_str() {
            "error" => Level::Error,
            "warn" | "warning" => Level::Warn,
            "debug" => Level::Debug,
            "trace" => Level::Trace,
            _ => Level::Info,
        }
    }
    fn tag(self) -> &'static str {
        match self {
            Level::Error => "ERROR",
            Level::Warn => "WARN ",
            Level::Info => "INFO ",
            Level::Debug => "DEBUG",
            Level::Trace => "TRACE",
        }
    }
}

static FILE: Mutex<Option<File>> = Mutex::new(None);
static LEVEL: AtomicU8 = AtomicU8::new(Level::Info as u8);
static ECHO: AtomicBool = AtomicBool::new(true);
static START: OnceLock<Instant> = OnceLock::new();

/// Seconds since the log started (the host's start) – the times log lines carry.
pub fn uptime() -> f64 {
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

pub fn init(path: Option<&Path>, level: Level, echo_stderr: bool) {
    START.get_or_init(Instant::now);
    LEVEL.store(level as u8, Ordering::Relaxed);
    ECHO.store(echo_stderr, Ordering::Relaxed);
    if let Some(p) = path {
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(f) = File::create(p) {
            if let Ok(mut g) = FILE.lock() {
                *g = Some(f);
            }
        }
    }
}

pub fn enabled(level: Level) -> bool {
    level as u8 <= LEVEL.load(Ordering::Relaxed)
}

pub fn write(level: Level, args: std::fmt::Arguments<'_>) {
    if !enabled(level) {
        return;
    }
    #[cfg(test)]
    kept::note(args);
    let t = START.get_or_init(Instant::now).elapsed().as_secs_f64();
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let line = format!("[{t:9.3}][{tid:5}][{}] {args}\n", level.tag());
    if let Ok(mut g) = FILE.try_lock().or_else(|_| FILE.lock()) {
        if let Some(f) = g.as_mut() {
            let _ = f.write_all(line.as_bytes());
            if level <= Level::Warn {
                let _ = f.flush();
            }
        }
    }
    if ECHO.load(Ordering::Relaxed) && level <= Level::Info {
        let _ = std::io::stderr().write_all(format!("xcl: {args}\n").as_bytes());
    }
}

pub fn flush() {
    if let Ok(mut g) = FILE.lock() {
        if let Some(f) = g.as_mut() {
            let _ = f.flush();
        }
    }
}

/// Best-effort file logging from a host callback that can interrupt the logger.
pub(crate) fn try_write(level: Level, args: std::fmt::Arguments<'_>) {
    if !enabled(level) {
        return;
    }
    let Ok(mut file) = FILE.try_lock() else { return };
    put(&mut file, level, args);
}

/// `try_write_soon` tries the log file again this many times while another thread writes, each
/// try `SOON_GAP` after the one before at the earliest, and none begun once `SOON` has passed:
/// about 5 ms – many times what one write holds the file (a line, or a thread dump's one write) –,
/// plus at most the one yield of the processor before the last try.
const SOON_TRIES: u32 = 200;
const SOON_GAP: Duration = Duration::from_micros(25);
const SOON: Duration = Duration::from_millis(5);

/// `try_write` for a line that must not be lost to another thread's write (the exception handler's
/// "the title's stall watchdog … resuming" lines: one fire may be the only record of it): while
/// the log file is busy it is tried again (`SOON_TRIES`, `SOON`), then the line is given up as
/// `try_write` gives it up at once. Never a blocking wait – a thread that holds the file may be
/// suspended, or be the very thread an exception interrupted inside a write – and nothing
/// allocated. False: the file stayed busy (or a panic while it was held poisoned it), the line is
/// lost; true: written, or nothing to write it to (no log file, its level off).
pub(crate) fn try_write_soon(level: Level, args: std::fmt::Arguments<'_>) -> bool {
    if !enabled(level) {
        return true;
    }
    let started = Instant::now();
    let mut tries = 0u32;
    #[cfg(test)]
    let mut waiting = soon_test::Waiting(None);
    let mut file = loop {
        match FILE.try_lock() {
            Ok(file) => break file,
            Err(std::sync::TryLockError::WouldBlock) if tries < SOON_TRIES && started.elapsed() < SOON => {
                tries += 1;
                #[cfg(test)]
                waiting.note();
                std::thread::yield_now();
                // (the next try SOON_GAP after this one at the earliest: the tries span SOON)
                while started.elapsed() < SOON_GAP * tries {
                    std::hint::spin_loop();
                }
            }
            Err(_) => return false,
        }
    };
    #[cfg(test)]
    soon_test::tried(tries);
    put(&mut file, level, args);
    true
}

/// `args` as a line of the log file, if there is one (`file`: the file's lock, held).
fn put(file: &mut Option<File>, level: Level, args: std::fmt::Arguments<'_>) {
    // (tests: the test process has no log file – `init` runs only in host_main –, so the line is
    // recorded here, before the file is looked at: a line that is never put shows as missing)
    #[cfg(test)]
    soon_test::seen(args);
    let Some(file) = file.as_mut() else { return };
    let time = START.get().map_or(0.0, |start| start.elapsed().as_secs_f64());
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let _ = writeln!(file, "[{time:9.3}][{tid:5}][{}] {args}", level.tag());
}

/// (tests) What `try_write_soon` did: the threads in its tries now, and on each thread the last
/// line given to `put` (what it and `try_write` write) – the test process has no log file to read
/// it back from.
#[cfg(test)]
pub(crate) mod soon_test {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// the ids of the threads that found the log file busy and try again now
    static WAITING: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

    thread_local! {
        /// this thread's last line given to `put` (its first 320 bytes, the length) and how many
        /// times the `try_write_soon` that put it tried again first (0: `try_write`'s)
        static SEEN: RefCell<([u8; 320], usize, u32)> = const { RefCell::new(([0; 320], 0, 0)) };
        /// the tries of the `try_write_soon` whose line `put` is given next
        static TRIED: Cell<u32> = const { Cell::new(0) };
    }

    /// this thread's place in `WAITING` while it tries again (taken at its first try again)
    pub(super) struct Waiting(pub(super) Option<usize>);

    impl Waiting {
        pub(super) fn note(&mut self) {
            if self.0.is_some() {
                return;
            }
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            self.0 = WAITING.iter().position(|w| w.compare_exchange(0, tid, Ordering::AcqRel, Ordering::Relaxed).is_ok());
        }
    }

    impl Drop for Waiting {
        fn drop(&mut self) {
            if let Some(i) = self.0 {
                WAITING[i].store(0, Ordering::Release);
            }
        }
    }

    /// `try_write_soon` took the file after `tries` tries again: for the line it gives `put` next
    pub(super) fn tried(tries: u32) {
        TRIED.with(|t| t.set(tries));
    }

    /// `put` was given `args` on this thread
    pub(super) fn seen(args: std::fmt::Arguments<'_>) {
        /// the line's first bytes into a fixed buffer (nothing allocated: an exception handler
        /// writes these lines)
        struct Cut<'a>(&'a mut [u8], usize);
        impl std::fmt::Write for Cut<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                let n = s.len().min(self.0.len() - self.1);
                self.0[self.1..self.1 + n].copy_from_slice(&s.as_bytes()[..n]);
                self.1 += n;
                Ok(())
            }
        }
        let tries = TRIED.with(|t| t.replace(0));
        SEEN.with(|s| {
            let mut s = s.borrow_mut();
            let (buf, len, t) = &mut *s;
            let mut cut = Cut(buf, 0);
            let _ = std::fmt::write(&mut cut, args);
            (*len, *t) = (cut.1, tries);
        });
    }

    /// Whether thread `tid` is in `try_write_soon`'s tries now.
    pub(crate) fn waiting(tid: u32) -> bool {
        WAITING.iter().any(|w| w.load(Ordering::Acquire) == tid)
    }

    /// This thread's last line given to `put` – written, had there been a log file –, and how many
    /// times the `try_write_soon` that put it tried again first – taken (None: no line since the
    /// last look).
    pub(crate) fn take_seen() -> Option<(String, u32)> {
        SEEN.with(|s| {
            let mut s = s.borrow_mut();
            let (buf, len, tries) = &mut *s;
            let line = (*len > 0).then(|| String::from_utf8_lossy(&buf[..*len]).into_owned());
            *len = 0;
            line.map(|l| (l, *tries))
        })
    }

    /// The log file's lock, held by the caller until the guard drops (other threads' log lines
    /// wait or are given up meanwhile; the test process has no log file).
    pub(crate) fn hold_file() -> std::sync::MutexGuard<'static, Option<std::fs::File>> {
        super::FILE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// (tests) The lines `write` is given on a thread that keeps them (`keep`) – what follows the
/// time, the thread and the level: the test process has no log file to read them back from, and a
/// line's text is the only way a test sees what a log call wrote.
#[cfg(test)]
pub(crate) mod kept {
    use std::cell::RefCell;

    thread_local! {
        /// this thread's lines since the last look (None: not kept)
        static LINES: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
    }

    /// This thread's lines are kept while the value lives.
    pub(crate) struct Kept(());

    pub(crate) fn keep() -> Kept {
        LINES.with(|l| *l.borrow_mut() = Some(Vec::new()));
        Kept(())
    }

    impl Kept {
        /// the lines since `keep` or the last `take`, the first first
        pub(crate) fn take(&self) -> Vec<String> {
            LINES.with(|l| l.borrow_mut().as_mut().map(std::mem::take).unwrap_or_default())
        }
    }

    impl Drop for Kept {
        fn drop(&mut self) {
            LINES.with(|l| *l.borrow_mut() = None);
        }
    }

    /// `write` was given `args` on this thread
    pub(super) fn note(args: std::fmt::Arguments<'_>) {
        if LINES.with(|l| l.borrow().is_none()) {
            return;
        }
        // (formatted before the record is taken: an argument that logs as it is formatted is kept
        // first, not a second borrow)
        let line = args.to_string();
        LINES.with(|l| {
            if let Some(v) = l.borrow_mut().as_mut() {
                v.push(line);
            }
        });
    }
}

#[macro_export]
macro_rules! xlog_error { ($($a:tt)*) => { $crate::log::write($crate::log::Level::Error, format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_warn { ($($a:tt)*) => { $crate::log::write($crate::log::Level::Warn, format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_info { ($($a:tt)*) => { $crate::log::write($crate::log::Level::Info, format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_debug { ($($a:tt)*) => { if $crate::log::enabled($crate::log::Level::Debug) { $crate::log::write($crate::log::Level::Debug, format_args!($($a)*)) } } }
#[macro_export]
macro_rules! xlog_trace { ($($a:tt)*) => { if $crate::log::enabled($crate::log::Level::Trace) { $crate::log::write($crate::log::Level::Trace, format_args!($($a)*)) } } }
