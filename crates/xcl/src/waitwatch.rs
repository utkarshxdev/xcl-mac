//! Local diagnostic `XCL_WATCH_WAITS=1`: where the title's threads wait.
//!
//! The title's waits – on handles, condition variables, addresses, completion ports, sleeps,
//! and locks it could not take at once – are wrapped when its imports are resolved
//! (`resolver::resolve_import`, `resolver::get_proc_address`). Each thread notes in a slot of
//! its own, without a lock, what it waits in, since when and the title's call stack there. A
//! watcher thread looks every 5 s: a thread in one wait for 10 s or more, or one that keeps
//! coming back to the same wait from the same place (a polling loop), is logged with that
//! stack. Nothing is suspended – a stuck title is read as it is. MWAITX loops the exception
//! handler emulates (`eh`) are counted by address, with the address they watch, and the busy
//! ones are logged too.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn RtlCaptureStackBackTrace(skip: u32, n: u32, frames: *mut *mut c_void, hash: *mut u32) -> u16;
    fn TryAcquireSRWLockExclusive(lock: usize) -> u8;
    fn TryAcquireSRWLockShared(lock: usize) -> u8;
    fn TryEnterCriticalSection(cs: usize) -> i32;
    fn GetModuleHandleW(name: *const u16) -> usize;
    fn OpenThread(access: u32, inherit: i32, tid: u32) -> usize;
    fn GetExitCodeThread(h: usize, code: *mut u32) -> i32;
    fn CloseHandle(h: usize) -> i32;
    fn GetThreadTimes(h: usize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
}

/// A thread's CPU time so far (ms; kernel + user) and whether it still runs.
unsafe fn thread_cpu(tid: u32) -> Option<(u64, bool)> {
    let h = OpenThread(0x0800, 0, tid); // THREAD_QUERY_LIMITED_INFORMATION
    if h == 0 {
        return None;
    }
    let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    let mut code = 0u32;
    let times = GetThreadTimes(h, &mut c, &mut e, &mut k, &mut u) != 0;
    let alive = GetExitCodeThread(h, &mut code) != 0 && code == 259;
    CloseHandle(h);
    times.then_some(((k + u) / 10_000, alive))
}

/// The functions wrapped, by index (`REAL` holds what each import resolved to).
const KINDS: [&str; 15] = [
    "WaitForSingleObject",
    "WaitForSingleObjectEx",
    "WaitForMultipleObjects",
    "WaitForMultipleObjectsEx",
    "SleepConditionVariableSRW",
    "SleepConditionVariableCS",
    "WaitOnAddress",
    "Sleep",
    "SleepEx",
    "SignalObjectAndWait",
    "GetQueuedCompletionStatus",
    "GetQueuedCompletionStatusEx",
    "AcquireSRWLockExclusive",
    "AcquireSRWLockShared",
    "EnterCriticalSection",
];

static REAL: [AtomicUsize; KINDS.len()] = [const { AtomicUsize::new(0) }; KINDS.len()];

/// XCL's own blocking points (kinds `KINDS.len()` + index): a title thread held inside XCL.
const XCL_KINDS: [&str; 7] = [
    "XCL: waiting for the GPU (fence)",
    "XCL: WaitFrameEventX",
    "XCL: waiting for a pipeline still being built",
    "XCL: building a pipeline on this thread",
    "XCL: building a pipeline (worker)",
    "XCL: waiting for a sparse window's queue",
    "XCL: waiting for the DXIL cache mutex",
];
pub const X_GPU_FENCE: usize = 0;
pub const X_FRAME_EVENT: usize = 1;
pub const X_PIPELINE_WAIT: usize = 2;
pub const X_BUILD_HERE: usize = 3;
pub const X_BUILD_WORKER: usize = 4;
pub const X_SPARSE: usize = 5;
pub const X_DXC_MUTEX: usize = 6;

fn kind_name(k: u32) -> &'static str {
    let i = k as usize - 1;
    KINDS.get(i).or_else(|| XCL_KINDS.get(i - KINDS.len())).copied().unwrap_or("?")
}

/// The calling thread is held in XCL's own `what` (`X_*`) until the guard drops.
pub struct Marker(Option<&'static Slot>);

impl Drop for Marker {
    fn drop(&mut self) {
        leave(self.0);
    }
}

/// The XCL entry point a thread is in, until the guard drops (the one it was in before then).
pub struct Api(Option<(&'static Slot, usize, usize, u64)>);

impl Drop for Api {
    fn drop(&mut self) {
        if let Some((s, p, l, t)) = self.0 {
            s.api_since.store(t, Ordering::Relaxed);
            s.api_len.store(l, Ordering::Relaxed);
            s.api_ptr.store(p, Ordering::Release);
        }
    }
}

/// The calling thread is in XCL's entry point `name` (no stack is taken: cheap).
#[inline]
pub fn api(name: &'static str) -> Api {
    if !on() {
        return Api(None);
    }
    let Some(s) = slot() else { return Api(None) };
    let prev = (s.api_ptr.load(Ordering::Relaxed), s.api_len.load(Ordering::Relaxed), s.api_since.load(Ordering::Relaxed));
    s.api_since.store(now_ms(), Ordering::Relaxed);
    s.api_len.store(name.len(), Ordering::Relaxed);
    s.api_ptr.store(name.as_ptr() as usize, Ordering::Release);
    Api(Some((s, prev.0, prev.1, prev.2)))
}

fn api_of(s: &Slot, now: u64) -> String {
    let p = s.api_ptr.load(Ordering::Acquire);
    if p == 0 {
        return String::new();
    }
    let l = s.api_len.load(Ordering::Relaxed).min(64);
    let name = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(p as *const u8, l) }).into_owned();
    format!(" | inside XCL's {name} for {:.1} s", now.saturating_sub(s.api_since.load(Ordering::Relaxed)) as f64 / 1000.0)
}

/// Mark the calling thread as held in XCL's own `what` (`X_*`), `arg` naming what for.
pub fn xcl(what: usize, arg: u64) -> Marker {
    if !on() {
        return Marker(None);
    }
    start_watcher();
    Marker(unsafe { enter(KINDS.len() + what, arg, true) })
}

/// Whether `XCL_WATCH_WAITS=1`.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WATCH_WAITS").is_ok_and(|v| v.trim() == "1"))
}

/// The wrapper standing for `name` resolved to `real` (None: not watched, or watching is off).
pub fn wrap(name: &str, real: usize) -> Option<usize> {
    if !on() || real == 0 {
        return None;
    }
    let k = KINDS.iter().position(|&n| n == name)?;
    // (the first address resolved is the one called: they are all the same function)
    let _ = REAL[k].compare_exchange(0, real, Ordering::AcqRel, Ordering::Acquire);
    start_watcher();
    let w: usize = match k {
        0 => wait_single as usize,
        1 => wait_single_ex as usize,
        2 => wait_multiple as usize,
        3 => wait_multiple_ex as usize,
        4 => sleep_cv_srw as usize,
        5 => sleep_cv_cs as usize,
        6 => wait_on_address as usize,
        7 => sleep as usize,
        8 => sleep_ex as usize,
        9 => signal_and_wait as usize,
        10 => queued_status as usize,
        11 => queued_status_ex as usize,
        12 => srw_exclusive as usize,
        13 => srw_shared as usize,
        _ => enter_cs as usize,
    };
    Some(w)
}

const SLOTS: usize = 1024;
const FRAMES: usize = 16;

/// One thread's wait state (written only by that thread; read by the watcher).
struct Slot {
    tid: AtomicU32,
    /// `KINDS` index + 1 (0: never waited)
    kind: AtomicU32,
    /// the handle / address / milliseconds waited on
    arg: AtomicU64,
    /// when this state began (ms, `log::uptime`)
    since: AtomicU64,
    /// when the last call in it returned
    last_exit: AtomicU64,
    in_call: AtomicU32,
    calls: AtomicU64,
    /// the title's call stack at the wait (the first frame outside XCL first)
    frames: [AtomicUsize; FRAMES],
    /// (watcher) CPU time (ms) at the last snapshot
    cpu_seen: AtomicU64,
    /// the XCL entry point the thread is in (a `&'static str`: pointer, length) and since when
    api_ptr: AtomicUsize,
    api_len: AtomicUsize,
    api_since: AtomicU64,
    /// (watcher) the state last logged – its start, what and where, and when
    reported: AtomicU64,
    reported_sig: AtomicU64,
    reported_at: AtomicU64,
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            tid: AtomicU32::new(0),
            kind: AtomicU32::new(0),
            arg: AtomicU64::new(0),
            since: AtomicU64::new(0),
            last_exit: AtomicU64::new(0),
            in_call: AtomicU32::new(0),
            calls: AtomicU64::new(0),
            frames: [const { AtomicUsize::new(0) }; FRAMES],
            cpu_seen: AtomicU64::new(0),
            api_ptr: AtomicUsize::new(0),
            api_len: AtomicUsize::new(0),
            api_since: AtomicU64::new(0),
            reported: AtomicU64::new(u64::MAX),
            reported_sig: AtomicU64::new(0),
            reported_at: AtomicU64::new(0),
        }
    }
}

static TABLE: [Slot; SLOTS] = [const { Slot::new() }; SLOTS];
static USED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static MINE: Cell<usize> = const { Cell::new(usize::MAX) };
    static MONITORED: Cell<u64> = const { Cell::new(0) };
}

fn now_ms() -> u64 {
    (crate::log::uptime() * 1000.0) as u64
}

fn slot() -> Option<&'static Slot> {
    let i = MINE.with(|m| {
        if m.get() == usize::MAX {
            let i = USED.fetch_add(1, Ordering::Relaxed);
            m.set(i);
            if let Some(s) = TABLE.get(i) {
                s.tid.store(unsafe { GetCurrentThreadId() }, Ordering::Relaxed);
            }
        }
        m.get()
    });
    TABLE.get(i)
}

/// xcl.exe's image: [base, end)
fn own_image() -> (usize, usize) {
    static R: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *R.get_or_init(|| unsafe {
        let base = GetModuleHandleW(std::ptr::null());
        if base == 0 {
            return (0, 0);
        }
        let pe = base + (*((base + 0x3C) as *const u32)) as usize;
        let size = *((pe + 0x18 + 0x38) as *const u32) as usize;
        (base, base + size)
    })
}

/// `keep_own`: XCL's own frames too (a wait inside XCL), else from the title's first frame.
#[inline(never)]
unsafe fn enter(kind: usize, arg: u64, keep_own: bool) -> Option<&'static Slot> {
    let s = slot()?;
    let mut f = [std::ptr::null_mut::<c_void>(); FRAMES + 4];
    let n = RtlCaptureStackBackTrace(1, f.len() as u32, f.as_mut_ptr(), std::ptr::null_mut()) as usize;
    let (lo, hi) = own_image();
    let first = if keep_own { 1.min(n) } else { f[..n].iter().position(|&p| !(lo..hi).contains(&(p as usize))).unwrap_or(n) };
    let title = &f[first..n];
    let at = |i: usize| title.get(i).map_or(0, |&p| p as usize);
    let now = now_ms();
    let k = kind as u32 + 1;
    // the same wait from the same place again soon after the last one returned: one state
    let same = s.kind.load(Ordering::Relaxed) == k
        && s.frames[0].load(Ordering::Relaxed) == at(0)
        && s.frames[1].load(Ordering::Relaxed) == at(1)
        && now.saturating_sub(s.last_exit.load(Ordering::Relaxed)) < 500;
    if !same {
        s.since.store(now, Ordering::Relaxed);
        s.calls.store(0, Ordering::Relaxed);
        for (i, fr) in s.frames.iter().enumerate() {
            fr.store(at(i), Ordering::Relaxed);
        }
        s.kind.store(k, Ordering::Release);
    }
    s.arg.store(arg, Ordering::Relaxed);
    s.calls.fetch_add(1, Ordering::Relaxed);
    s.in_call.store(1, Ordering::Release);
    Some(s)
}

fn leave(s: Option<&Slot>) {
    if let Some(s) = s {
        s.last_exit.store(now_ms(), Ordering::Relaxed);
        s.in_call.store(0, Ordering::Release);
    }
}

unsafe fn real<T: Copy>(k: usize) -> T {
    std::mem::transmute_copy(&REAL[k].load(Ordering::Relaxed))
}

unsafe extern "system" fn wait_single(h: usize, ms: u32) -> u32 {
    let s = enter(0, h as u64, false);
    let r = real::<unsafe extern "system" fn(usize, u32) -> u32>(0)(h, ms);
    leave(s);
    r
}

unsafe extern "system" fn wait_single_ex(h: usize, ms: u32, alertable: i32) -> u32 {
    let s = enter(1, h as u64, false);
    let r = real::<unsafe extern "system" fn(usize, u32, i32) -> u32>(1)(h, ms, alertable);
    leave(s);
    r
}

unsafe fn first_handle(n: u32, hs: *const usize) -> u64 {
    let first = if n > 0 && !hs.is_null() { *hs as u64 } else { 0 };
    (n as u64) << 48 | (first & 0xFFFF_FFFF_FFFF)
}

unsafe extern "system" fn wait_multiple(n: u32, hs: *const usize, all: i32, ms: u32) -> u32 {
    let s = enter(2, first_handle(n, hs), false);
    let r = real::<unsafe extern "system" fn(u32, *const usize, i32, u32) -> u32>(2)(n, hs, all, ms);
    leave(s);
    r
}

unsafe extern "system" fn wait_multiple_ex(n: u32, hs: *const usize, all: i32, ms: u32, alertable: i32) -> u32 {
    let s = enter(3, first_handle(n, hs), false);
    let r = real::<unsafe extern "system" fn(u32, *const usize, i32, u32, i32) -> u32>(3)(n, hs, all, ms, alertable);
    leave(s);
    r
}

unsafe extern "system" fn sleep_cv_srw(cv: usize, lock: usize, ms: u32, flags: u32) -> i32 {
    let s = enter(4, cv as u64, false);
    let r = real::<unsafe extern "system" fn(usize, usize, u32, u32) -> i32>(4)(cv, lock, ms, flags);
    leave(s);
    r
}

unsafe extern "system" fn sleep_cv_cs(cv: usize, cs: usize, ms: u32) -> i32 {
    let s = enter(5, cv as u64, false);
    let r = real::<unsafe extern "system" fn(usize, usize, u32) -> i32>(5)(cv, cs, ms);
    leave(s);
    r
}

unsafe extern "system" fn wait_on_address(addr: usize, cmp: usize, size: usize, ms: u32) -> i32 {
    let s = enter(6, addr as u64, false);
    let r = real::<unsafe extern "system" fn(usize, usize, usize, u32) -> i32>(6)(addr, cmp, size, ms);
    leave(s);
    r
}

unsafe extern "system" fn sleep(ms: u32) {
    let s = enter(7, ms as u64, false);
    real::<unsafe extern "system" fn(u32)>(7)(ms);
    leave(s);
}

unsafe extern "system" fn sleep_ex(ms: u32, alertable: i32) -> u32 {
    let s = enter(8, ms as u64, false);
    let r = real::<unsafe extern "system" fn(u32, i32) -> u32>(8)(ms, alertable);
    leave(s);
    r
}

unsafe extern "system" fn signal_and_wait(sig: usize, wait: usize, ms: u32, alertable: i32) -> u32 {
    let s = enter(9, wait as u64, false);
    let r = real::<unsafe extern "system" fn(usize, usize, u32, i32) -> u32>(9)(sig, wait, ms, alertable);
    leave(s);
    r
}

unsafe extern "system" fn queued_status(port: usize, bytes: *mut u32, key: *mut usize, ov: *mut usize, ms: u32) -> i32 {
    let s = enter(10, port as u64, false);
    let r = real::<unsafe extern "system" fn(usize, *mut u32, *mut usize, *mut usize, u32) -> i32>(10)(port, bytes, key, ov, ms);
    leave(s);
    r
}

unsafe extern "system" fn queued_status_ex(port: usize, entries: usize, count: u32, removed: *mut u32, ms: u32, alertable: i32) -> i32 {
    let s = enter(11, port as u64, false);
    let r = real::<unsafe extern "system" fn(usize, usize, u32, *mut u32, u32, i32) -> i32>(11)(port, entries, count, removed, ms, alertable);
    leave(s);
    r
}

unsafe extern "system" fn srw_exclusive(lock: usize) {
    if TryAcquireSRWLockExclusive(lock) != 0 {
        return;
    }
    let s = enter(12, lock as u64, false);
    real::<unsafe extern "system" fn(usize)>(12)(lock);
    leave(s);
}

unsafe extern "system" fn srw_shared(lock: usize) {
    if TryAcquireSRWLockShared(lock) != 0 {
        return;
    }
    let s = enter(13, lock as u64, false);
    real::<unsafe extern "system" fn(usize)>(13)(lock);
    leave(s);
}

unsafe extern "system" fn enter_cs(cs: usize) {
    if TryEnterCriticalSection(cs) != 0 {
        return;
    }
    let s = enter(14, cs as u64, false);
    real::<unsafe extern "system" fn(usize)>(14)(cs);
    leave(s);
}

// --- MWAITX loops (`eh::emulate_console_only`)

const MW: usize = 64;
static MW_RIP: [AtomicUsize; MW] = [const { AtomicUsize::new(0) }; MW];
static MW_N: [AtomicU64; MW] = [const { AtomicU64::new(0) }; MW];
static MW_LAST: [AtomicU64; MW] = [const { AtomicU64::new(0) }; MW];
static MW_ADDR: [AtomicU64; MW] = [const { AtomicU64::new(0) }; MW];

/// A MONITORX on this thread: the address its next MWAITX waits for a write to.
pub fn note_monitorx(addr: u64) {
    if on() {
        MONITORED.with(|m| m.set(addr));
    }
}

/// An MWAITX at `rip`.
pub fn note_mwaitx(rip: usize) {
    if !on() {
        return;
    }
    start_watcher();
    let addr = MONITORED.with(|m| m.get());
    let h = (rip >> 2) % MW;
    for i in 0..MW {
        let k = (h + i) % MW;
        let cur = MW_RIP[k].load(Ordering::Relaxed);
        let mine = cur == rip
            || (cur == 0
                && match MW_RIP[k].compare_exchange(0, rip, Ordering::AcqRel, Ordering::Relaxed) {
                    Ok(_) => true,
                    Err(v) => v == rip,
                });
        if mine {
            MW_N[k].fetch_add(1, Ordering::Relaxed);
            MW_ADDR[k].store(addr, Ordering::Relaxed);
            return;
        }
    }
}

// --- XCL's own waits: xcl.exe's imports of WaitOnAddress (Rust's locks, condition variables,
// channels, thread parking), WaitForSingleObject, WaitForMultipleObjects and Sleep go through
// wrappers of their own (what the title resolved may be an HLE function of XCL's, which itself
// waits through these imports)

static REAL_OWN: [AtomicUsize; KINDS.len()] = [const { AtomicUsize::new(0) }; KINDS.len()];

unsafe fn real_own<T: Copy>(k: usize) -> T {
    std::mem::transmute_copy(&REAL_OWN[k].load(Ordering::Relaxed))
}

unsafe extern "system" fn own_wait_single(h: usize, ms: u32) -> u32 {
    let s = if ms != 0 { enter(0, h as u64, true) } else { None };
    let r = real_own::<unsafe extern "system" fn(usize, u32) -> u32>(0)(h, ms);
    leave(s);
    r
}

unsafe extern "system" fn own_wait_multiple(n: u32, hs: *const usize, all: i32, ms: u32) -> u32 {
    let s = if ms != 0 { enter(2, first_handle(n, hs), true) } else { None };
    let r = real_own::<unsafe extern "system" fn(u32, *const usize, i32, u32) -> u32>(2)(n, hs, all, ms);
    leave(s);
    r
}

unsafe extern "system" fn own_wait_on_address(addr: usize, cmp: usize, size: usize, ms: u32) -> i32 {
    let s = if ms != 0 { enter(6, addr as u64, true) } else { None };
    let r = real_own::<unsafe extern "system" fn(usize, usize, usize, u32) -> i32>(6)(addr, cmp, size, ms);
    leave(s);
    r
}

unsafe extern "system" fn own_sleep(ms: u32) {
    let s = if ms != 0 { enter(7, ms as u64, true) } else { None };
    real_own::<unsafe extern "system" fn(u32)>(7)(ms);
    leave(s);
}

/// xcl.exe's import address table entries of those four functions, pointed at the wrappers.
unsafe fn patch_own_imports() {
    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualProtect(at: usize, size: usize, protect: u32, old: *mut u32) -> i32;
    }
    let base = GetModuleHandleW(std::ptr::null());
    if base == 0 {
        return;
    }
    let pe = base + *((base + 0x3C) as *const u32) as usize;
    // PE32+: the data directories at optional header + 0x70, the import table is entry 1
    let imports = *((pe + 0x18 + 0x70 + 8) as *const u32) as usize;
    if imports == 0 {
        return;
    }
    let mut patched = Vec::new();
    let mut desc = base + imports;
    loop {
        let (lookup, name, iat) = (*(desc as *const u32) as usize, *((desc + 12) as *const u32) as usize, *((desc + 16) as *const u32) as usize);
        if name == 0 && iat == 0 {
            break;
        }
        let lookup = if lookup != 0 { lookup } else { iat };
        for i in 0.. {
            let entry = *((base + lookup + 8 * i) as *const u64);
            if entry == 0 {
                break;
            }
            if entry >> 63 != 0 {
                continue;
            }
            let fname = std::ffi::CStr::from_ptr((base + (entry as usize & 0x7FFF_FFFF) + 2) as *const std::ffi::c_char).to_str().unwrap_or("");
            let wrapper: usize = match fname {
                "WaitForSingleObject" => own_wait_single as usize,
                "WaitForMultipleObjects" => own_wait_multiple as usize,
                "WaitOnAddress" => own_wait_on_address as usize,
                "Sleep" => own_sleep as usize,
                _ => continue,
            };
            let k = KINDS.iter().position(|&n| n == fname).unwrap();
            let slot = base + iat + 8 * i;
            let real = *(slot as *const usize);
            if real == wrapper {
                continue;
            }
            REAL_OWN[k].store(real, Ordering::Release);
            let mut old = 0u32;
            if VirtualProtect(slot, 8, 0x04, &mut old) != 0 {
                (*(slot as *const AtomicUsize)).store(wrapper, Ordering::Release);
                VirtualProtect(slot, 8, old, &mut old);
                patched.push(fname);
            }
        }
        desc += 20;
    }
    crate::xlog_info!("[waits] XCL's own waits watched too: {patched:?} in xcl.exe's imports");
}

fn start_watcher() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        unsafe { patch_own_imports() };
        crate::xlog_info!("[waits] XCL_WATCH_WAITS: the title's waits are watched – a thread in one wait, or polling one, for 10 s or more is logged with its stack");
        let _ = std::thread::Builder::new().name("xcl-waitwatch".into()).spawn(|| {
            for tick in 1u64.. {
                std::thread::sleep(std::time::Duration::from_secs(5));
                unsafe { scan() };
                // every 30 s: every thread's state as it is now
                if tick % 6 == 0 {
                    unsafe { snapshot() };
                }
            }
        });
    });
}

unsafe fn scan() {
    let now = now_ms();
    let used = USED.load(Ordering::Relaxed).min(SLOTS);
    let mut lines = 0;
    for s in &TABLE[..used] {
        let kind = s.kind.load(Ordering::Acquire);
        if kind == 0 {
            continue;
        }
        let since = s.since.load(Ordering::Relaxed);
        let in_call = s.in_call.load(Ordering::Acquire) != 0;
        let polling = !in_call && now.saturating_sub(s.last_exit.load(Ordering::Relaxed)) < 1500;
        if !in_call && !polling {
            continue;
        }
        let d = now.saturating_sub(since);
        // (a state once; the same wait from the same place again: at most once a minute)
        let sig = (kind as u64) << 56 ^ s.frames[0].load(Ordering::Relaxed) as u64;
        let again = s.reported_sig.load(Ordering::Relaxed) == sig && now.saturating_sub(s.reported_at.load(Ordering::Relaxed)) < 60_000;
        if d < 10_000 || s.reported.load(Ordering::Relaxed) == since || again {
            continue;
        }
        s.reported.store(since, Ordering::Relaxed);
        s.reported_sig.store(sig, Ordering::Relaxed);
        s.reported_at.store(now, Ordering::Relaxed);
        let frames: Vec<String> = s.frames.iter().map(|f| f.load(Ordering::Relaxed)).take_while(|&f| f != 0).map(crate::modules::describe_address).collect();
        crate::xlog_info!(
            "[waits] thread {} {} {}({:#x}) for {:.0} s{}; from {}",
            s.tid.load(Ordering::Relaxed),
            if in_call { "blocked in" } else { "polling" },
            kind_name(kind),
            s.arg.load(Ordering::Relaxed),
            d as f64 / 1000.0,
            if polling { format!(" ({} calls)", s.calls.load(Ordering::Relaxed)) } else { String::new() },
            frames.join(" < ")
        );
        lines += 1;
        if lines >= 48 {
            break;
        }
    }
    for k in 0..MW {
        let rip = MW_RIP[k].load(Ordering::Relaxed);
        if rip == 0 {
            continue;
        }
        let n = MW_N[k].load(Ordering::Relaxed);
        let d = n - MW_LAST[k].swap(n, Ordering::Relaxed);
        if d >= 100 {
            let addr = MW_ADDR[k].load(Ordering::Relaxed);
            let value = (addr != 0 && crate::gpu::shader::readable(addr as usize, 8)).then(|| (addr as *const u64).read_volatile());
            crate::xlog_info!("[waits] MWAITX at {}: {d} in the last 5 s, watching {addr:#x} (now {value:x?})", crate::modules::describe_address(rip));
        }
    }
}

/// Every thread that ever waited, as it is now: in a wait (how long), polling one, or running
/// since its last wait returned (where that was) – or gone.
unsafe fn snapshot() {
    let now = now_ms();
    let used = USED.load(Ordering::Relaxed).min(SLOTS);
    crate::xlog_info!("[waits] snapshot at {:.1} s: {used} threads", now as f64 / 1000.0);
    crate::xlog_info!("[waits]   title fences behind what their queues were told: {}", crate::hle::d3d12x::fences_pending());
    crate::xlog_info!("[waits]   {}", crate::hle::d3d12x::cpu_writes_probe());
    crate::xlog_info!("[waits]   {}", crate::hle::d3d12x::pso_probe());
    crate::xlog_info!("[waits]   {}", crate::hle::dstorage::probe_line());
    let pend = gpu_waits_pending(now);
    crate::xlog_info!("[waits]   GPU waits not satisfied: {}", if pend.is_empty() { "none".to_string() } else { pend.len().to_string() });
    for p in pend {
        crate::xlog_info!("[waits]     {p}");
    }
    for k in 0..MW {
        let rip = MW_RIP[k].load(Ordering::Relaxed);
        if rip != 0 {
            crate::xlog_info!("[waits]   MWAITX at {}: {} so far, watching {:#x}", crate::modules::describe_address(rip), MW_N[k].load(Ordering::Relaxed), MW_ADDR[k].load(Ordering::Relaxed));
        }
    }
    for s in &TABLE[..used] {
        let kind = s.kind.load(Ordering::Acquire);
        if kind == 0 {
            continue;
        }
        let tid = s.tid.load(Ordering::Relaxed);
        let (cpu, alive) = thread_cpu(tid).unwrap_or((0, false));
        if !alive {
            continue;
        }
        let grew = cpu.saturating_sub(s.cpu_seen.swap(cpu, Ordering::Relaxed));
        let in_call = s.in_call.load(Ordering::Acquire) != 0;
        let last_exit = s.last_exit.load(Ordering::Relaxed);
        let since = s.since.load(Ordering::Relaxed);
        let state = if in_call {
            format!("in {} for {:.1} s", kind_name(kind), now.saturating_sub(since) as f64 / 1000.0)
        } else if now.saturating_sub(last_exit) < 1500 {
            format!("polling {} for {:.1} s ({} calls)", kind_name(kind), now.saturating_sub(since) as f64 / 1000.0, s.calls.load(Ordering::Relaxed))
        } else {
            let running = now.saturating_sub(last_exit);
            format!("RUNNING for {:.1} s since its last wait, {} returned", running as f64 / 1000.0, kind_name(kind))
        };
        let frames: Vec<String> = s.frames.iter().map(|f| f.load(Ordering::Relaxed)).take_while(|&f| f != 0).map(crate::modules::describe_address).collect();
        crate::xlog_info!("[waits]   thread {tid}: {state} ({:#x}){}; at {}", s.arg.load(Ordering::Relaxed), api_of(s, now), frames.join(" < "));
        let _ = (cpu, grew);
    }
}

// --- waits the GPU queues were given (XCL's own and the title's): those whose fence has not
// reached the value yet are listed with each snapshot – a queue held by one of them for long
// stands still, and everything after it on that queue with it

struct GpuWait {
    site: &'static str,
    queue: usize,
    fence: windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    value: u64,
    at: u64,
}

// SAFETY: a fence is free-threaded; only its completed value is asked
unsafe impl Send for GpuWait {}

static GPU_WAITS: std::sync::Mutex<Option<std::collections::VecDeque<GpuWait>>> = std::sync::Mutex::new(None);

/// `queue` was told to wait (on the GPU) until `fence` reaches `value`; `site` says where.
pub fn note_gpu_wait(site: &'static str, queue: usize, fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence, value: u64) {
    if !on() {
        return;
    }
    let mut g = GPU_WAITS.lock().unwrap();
    let q = g.get_or_insert_with(Default::default);
    if q.len() >= 1024 {
        q.pop_front();
    }
    q.push_back(GpuWait { site, queue, fence: fence.clone(), value, at: now_ms() });
}

/// `note_gpu_wait` for a fence the title passed (a raw pointer).
pub unsafe fn note_gpu_wait_raw(site: &'static str, queue: usize, fence: usize, value: u64) {
    if !on() || fence == 0 {
        return;
    }
    let p = fence as *mut c_void;
    if let Some(f) = <windows::Win32::Graphics::Direct3D12::ID3D12Fence as windows::core::Interface>::from_raw_borrowed(&p) {
        note_gpu_wait(site, queue, f, value);
    }
}

/// The GPU waits not satisfied yet (oldest first, one line per site and queue).
fn gpu_waits_pending(now: u64) -> Vec<String> {
    let g = GPU_WAITS.lock().unwrap();
    let Some(q) = g.as_ref() else { return Vec::new() };
    let mut out: Vec<(String, u64)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for w in q.iter() {
        let done = unsafe { w.fence.GetCompletedValue() };
        if done >= w.value {
            continue;
        }
        let fence = <windows::Win32::Graphics::Direct3D12::ID3D12Fence as windows::core::Interface>::as_raw(&w.fence) as usize;
        if !seen.insert((w.site, w.queue, fence)) {
            continue;
        }
        out.push((format!("{} on queue {:#x}: fence {fence:#x} wanted {:#x}, at {:#x}, for {:.1} s", w.site, w.queue, w.value, done, now.saturating_sub(w.at) as f64 / 1000.0), w.at));
    }
    out.sort_by_key(|e| e.1);
    out.into_iter().map(|e| e.0).take(24).collect()
}
