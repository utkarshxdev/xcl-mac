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
const XCL_KINDS: [&str; 8] = [
    "XCL: waiting for the GPU (fence)",
    "XCL: WaitFrameEventX",
    "XCL: waiting for a pipeline still being built",
    "XCL: building a pipeline on this thread",
    "XCL: building a pipeline (worker)",
    "XCL: waiting for a sparse window's queue",
    "XCL: waiting for the DXIL cache mutex",
    "XCL: building a pipeline (big lane)",
];
pub const X_GPU_FENCE: usize = 0;
pub const X_FRAME_EVENT: usize = 1;
pub const X_PIPELINE_WAIT: usize = 2;
pub const X_BUILD_HERE: usize = 3;
pub const X_BUILD_WORKER: usize = 4;
pub const X_SPARSE: usize = 5;
pub const X_DXC_MUTEX: usize = 6;
pub const X_BUILD_BIG: usize = 7;

fn kind_name(k: u32) -> &'static str {
    let i = k as usize - 1;
    if i < KINDS.len() {
        KINDS[i]
    } else if i < KINDS.len() + XCL_KINDS.len() {
        XCL_KINDS[i - KINDS.len()]
    } else {
        ANY.get(i - KINDS.len() - XCL_KINDS.len()).map_or("?", |a| a.0)
    }
}

/// The calling thread is held in XCL's own `what` (`X_*`) until the guard drops.
pub struct Marker(Option<(&'static Slot, bool)>);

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

/// `xcl` for XCL's pipeline states (`X_PIPELINE_WAIT`, `X_BUILD_*`): `hash` the console program,
/// `info` its stage and DXIL size (`program_info`) – named in the waits lines.
#[inline(never)]
pub fn xcl_program(what: usize, hash: u64, info: u64) -> Marker {
    if !on() {
        return Marker(None);
    }
    start_watcher();
    Marker(unsafe { enter_with(KINDS.len() + what, hash, info, true) })
}

/// (pso_async) This thread's pipeline state now has `info` (its translation said its size).
pub fn set_program_info(info: u64) {
    if !on() {
        return;
    }
    if let Some(s) = slot() {
        if pipeline_kind(s.kind.load(Ordering::Relaxed)) && s.in_call.load(Ordering::Relaxed) != 0 {
            s.arg2.store(info, Ordering::Relaxed);
        }
    }
}

/// A program's stage letter (b'C', b'G', b'M'), KB of DXIL and whether estimated, for `xcl_program`.
pub fn program_info(kind: u8, kb: u32, estimated: bool) -> u64 {
    (1 << 63) | ((estimated as u64) << 40) | ((kind as u64) << 32) | kb as u64
}

fn xcl_index(kind: u32) -> Option<usize> {
    (kind as usize).checked_sub(1 + KINDS.len()).filter(|&i| i < XCL_KINDS.len())
}

/// XCL's pipeline states – waits and builds – name a program (`describe_arg`).
fn pipeline_kind(kind: u32) -> bool {
    matches!(xcl_index(kind), Some(X_PIPELINE_WAIT | X_BUILD_HERE | X_BUILD_WORKER | X_BUILD_BIG))
}

fn build_kind(kind: u32) -> bool {
    matches!(xcl_index(kind), Some(X_BUILD_HERE | X_BUILD_WORKER | X_BUILD_BIG))
}

/// What a state's argument says: a pipeline state's program "56c0cd3b82a00c6e, CS, 29059 KB DXIL",
/// else the handle / address / value as before.
fn describe_arg(kind: u32, arg: u64, arg2: u64) -> String {
    if pipeline_kind(kind) && arg2 >> 63 == 1 {
        let kb = arg2 as u32;
        let what = match (arg2 >> 32) as u8 {
            b'C' => "CS",
            b'G' => "VS",
            b'M' => "MS",
            _ => "pipeline",
        };
        let size = match (kb, (arg2 >> 40) & 1) {
            (0, _) => "DXIL size not known".to_string(),
            (k, 1) => format!("~{k} KB DXIL"),
            (k, _) => format!("{k} KB DXIL"),
        };
        return format!("{arg:016x}, {what}, {size}");
    }
    format!("{arg:#x}")
}

/// The threads held in XCL's own states now (alive): "thread 460: XCL: building a pipeline on
/// this thread for 25.3 s (56c0cd3b82a00c6e, CS, 29059 KB DXIL)" (16 at most). Empty when off.
pub fn in_xcl() -> Vec<String> {
    if !on() {
        return Vec::new();
    }
    let now = now_ms();
    let used = USED.load(Ordering::Relaxed).min(SLOTS);
    TABLE[..used].iter().filter_map(|s| in_xcl_entry(s, now)).take(16).collect()
}

/// One thread of `in_xcl`: "thread 460: XCL: building …" (`held_text`) – None unless the slot's
/// thread is in one of XCL's own states now, in a call, and alive.
fn in_xcl_entry(s: &Slot, now: u64) -> Option<String> {
    let kind = s.kind.load(Ordering::Acquire);
    xcl_index(kind)?;
    if s.in_call.load(Ordering::Acquire) == 0 {
        return None;
    }
    let tid = s.tid.load(Ordering::Relaxed);
    unsafe { thread_cpu(tid) }.filter(|t| t.1)?;
    Some(format!("thread {tid}: {}", held_text(s, kind, now)))
}

/// A thread held in XCL's own state `kind`, as `in_xcl` says it: "XCL: waiting for a pipeline
/// still being built for 19.3 s (3b9aa67a004b9371, CS, 222 KB DXIL) (14 calls, this one 1.2 s)"
/// – the calls at its end when the state merged several (`calls_tail`).
fn held_text(s: &Slot, kind: u32, now: u64) -> String {
    format!(
        "{} for {:.1} s ({}){}",
        kind_name(kind),
        now.saturating_sub(s.since.load(Ordering::Relaxed)) as f64 / 1000.0,
        describe_arg(kind, s.arg.load(Ordering::Relaxed), s.arg2.load(Ordering::Relaxed)),
        calls_tail(s, now)
    )
}

/// What an in-call state's text ends with when the state merged several calls (`same_state`: the
/// same wait from the same place again within 500 ms, binds waiting for one pipeline after another):
/// how many, and how long the one it is in now has gone on – a merged "19.3 s" of pipeline waits
/// may be many waits of 1.5 s at most (run 65's thread 472). Nothing for a state of one call: its
/// length is its call's.
fn calls_tail(s: &Slot, now: u64) -> String {
    let calls = s.calls.load(Ordering::Relaxed);
    if calls < 2 {
        return String::new();
    }
    format!(" ({calls} calls, this one {:.1} s)", now.saturating_sub(s.call_since.load(Ordering::Relaxed)) as f64 / 1000.0)
}

/// A thread in a call, as the snapshot says it: "in SleepConditionVariableSRW for 12.0 s" (`owner`:
/// ", held by thread 8" for a critical section) – the calls at its end when the state merged
/// several (`calls_tail`).
fn in_text(s: &Slot, kind: u32, now: u64, owner: &str) -> String {
    format!("in {} for {:.1} s{owner}{}", kind_name(kind), now.saturating_sub(s.since.load(Ordering::Relaxed)) as f64 / 1000.0, calls_tail(s, now))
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
    /// a pipeline state's program: its stage and size (`program_info`; 0: none)
    arg2: AtomicU64,
    /// when this state began (ms, `log::uptime`)
    since: AtomicU64,
    /// when the last call in it returned
    last_exit: AtomicU64,
    in_call: AtomicU32,
    /// the calls in this state (more than one: `same_state` merged them), and when the latest began
    calls: AtomicU64,
    call_since: AtomicU64,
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
            arg2: AtomicU64::new(0),
            since: AtomicU64::new(0),
            last_exit: AtomicU64::new(0),
            in_call: AtomicU32::new(0),
            calls: AtomicU64::new(0),
            call_since: AtomicU64::new(0),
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
/// A wait inside a wait already noted (a title's WaitForSingleObject reaching kernelbase's
/// NtWaitForSingleObject) only counts: the outer one stays what the thread is in.
#[inline(always)]
unsafe fn enter(kind: usize, arg: u64, keep_own: bool) -> Option<(&'static Slot, bool)> {
    enter_with(kind, arg, 0, keep_own)
}

/// `enter` with `arg2` (a pipeline state's program: `program_info`). Its own frame is the one the
/// stack is taken from, so the frames start where they did before 0023.
#[inline(never)]
unsafe fn enter_with(kind: usize, arg: u64, arg2: u64, keep_own: bool) -> Option<(&'static Slot, bool)> {
    let s = slot()?;
    if s.in_call.fetch_add(1, Ordering::AcqRel) > 0 {
        return Some((s, false));
    }
    let mut f = [std::ptr::null_mut::<c_void>(); FRAMES + 4];
    let n = RtlCaptureStackBackTrace(1, f.len() as u32, f.as_mut_ptr(), std::ptr::null_mut()) as usize;
    let (lo, hi) = own_image();
    let first = if keep_own { 1.min(n) } else { f[..n].iter().position(|&p| !(lo..hi).contains(&(p as usize))).unwrap_or(n) };
    let title = &f[first..n];
    let at = |i: usize| title.get(i).map_or(0, |&p| p as usize);
    note_state(s, kind as u32 + 1, arg, arg2, at, now_ms());
    Some((s, true))
}

/// The same wait from the same place again soon after the last one returned is one state – but a
/// build of another program is a state of its own (a worker's builds one after another are not
/// one long build); binds waiting for one pipeline after another stay one polling state. A state
/// in a call says how many calls it merged and how long the current one has gone on (`calls_tail`).
fn same_state(prev: (u32, [usize; 2], u64, u64), kind: u32, frames: [usize; 2], arg: u64, now: u64) -> bool {
    let (k, f, parg, last_exit) = prev;
    k == kind && f == frames && now.saturating_sub(last_exit) < 500 && !(build_kind(kind) && parg != arg)
}

/// A wait begins in `s` (`enter_with`'s state update): a new state unless `same_state`; its
/// argument and the program info `arg2` are the latest call's.
fn note_state(s: &Slot, k: u32, arg: u64, arg2: u64, at: impl Fn(usize) -> usize, now: u64) {
    let prev = (s.kind.load(Ordering::Relaxed), [s.frames[0].load(Ordering::Relaxed), s.frames[1].load(Ordering::Relaxed)], s.arg.load(Ordering::Relaxed), s.last_exit.load(Ordering::Relaxed));
    if !same_state(prev, k, [at(0), at(1)], arg, now) {
        s.since.store(now, Ordering::Relaxed);
        s.calls.store(0, Ordering::Relaxed);
        for (i, fr) in s.frames.iter().enumerate() {
            fr.store(at(i), Ordering::Relaxed);
        }
        s.kind.store(k, Ordering::Release);
    }
    s.arg.store(arg, Ordering::Relaxed);
    s.arg2.store(arg2, Ordering::Relaxed);
    s.call_since.store(now, Ordering::Relaxed);
    s.calls.fetch_add(1, Ordering::Relaxed);
}

fn leave(s: Option<(&Slot, bool)>) {
    if let Some((s, outer)) = s {
        if outer {
            s.last_exit.store(now_ms(), Ordering::Relaxed);
        }
        s.in_call.fetch_sub(1, Ordering::AcqRel);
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
        unsafe { patch_all_modules() };
        crate::xlog_info!("[waits] XCL_WATCH_WAITS: the title's waits are watched – a thread in one wait, or polling one, for 10 s or more is logged with its stack");
        let _ = std::thread::Builder::new().name("xcl-waitwatch".into()).spawn(|| {
            // (syscall names now, while nothing is stuck: GetModuleHandle takes the loader lock)
            let _ = syscall_name(0);
            install_exception_ring();
            start_probe();
            for tick in 1u64.. {
                std::thread::sleep(std::time::Duration::from_secs(5));
                // (modules loaded since: their imports too)
                unsafe { patch_all_modules() };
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
    probe_check(now);
    exception_test_check(now);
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
            "[waits] thread {} {} {}({}) for {:.0} s{}; from {}",
            s.tid.load(Ordering::Relaxed),
            if in_call { "blocked in" } else { "polling" },
            kind_name(kind),
            describe_arg(kind, s.arg.load(Ordering::Relaxed), s.arg2.load(Ordering::Relaxed)),
            d as f64 / 1000.0,
            scan_tail(s, polling, now),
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

/// A thread's state as the snapshot says it (`in_call`, `last_exit`: as the snapshot read them): in
/// a call (`in_text`, after a critical section's owner), polling one, or running since its last
/// wait returned.
unsafe fn snapshot_state(s: &Slot, kind: u32, in_call: bool, last_exit: u64, now: u64) -> String {
    let since = s.since.load(Ordering::Relaxed);
    if in_call {
        let owner = {
            let k = kind as usize - 1;
            if k >= ANY_BASE && matches!(ANY.get(k - ANY_BASE).map(|a| a.1), Some(Wait::Cs)) {
                format!(", held by thread {}", cs_owner(s.arg.load(Ordering::Relaxed) as usize))
            } else {
                String::new()
            }
        };
        in_text(s, kind, now, &owner)
    } else if now.saturating_sub(last_exit) < 1500 {
        format!("polling {} for {:.1} s ({} calls)", kind_name(kind), now.saturating_sub(since) as f64 / 1000.0, s.calls.load(Ordering::Relaxed))
    } else {
        let running = now.saturating_sub(last_exit);
        format!("RUNNING for {:.1} s since its last wait, {} returned", running as f64 / 1000.0, kind_name(kind))
    }
}

/// What the 10-s line's state ends with: a polling state's calls, or – a state in a call that
/// merged several – `calls_tail`.
fn scan_tail(s: &Slot, polling: bool, now: u64) -> String {
    if polling {
        format!(" ({} calls)", s.calls.load(Ordering::Relaxed))
    } else {
        calls_tail(s, now)
    }
}

/// Every thread that ever waited, as it is now: in a wait (how long), polling one, or running
/// since its last wait returned (where that was) – or gone.
unsafe fn snapshot() {
    let now = now_ms();
    let used = USED.load(Ordering::Relaxed).min(SLOTS);
    crate::xlog_info!("[waits] snapshot at {:.1} s: {used} threads, {} exceptions so far", now as f64 / 1000.0, RING_AT.load(Ordering::Relaxed));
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
    // where the threads are on the Unix side (the frame each had at the last snapshot)
    static SEEN: std::sync::Mutex<Option<std::collections::HashMap<u32, u64>>> = std::sync::Mutex::new(None);
    let mut running = Vec::new();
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
        let state = snapshot_state(s, kind, in_call, last_exit, now);
        let frames: Vec<String> = s.frames.iter().map(|f| f.load(Ordering::Relaxed)).take_while(|&f| f != 0).map(crate::modules::describe_address).collect();
        if !in_call && now.saturating_sub(last_exit) >= 1500 {
            running.push(tid);
        }
        crate::xlog_info!("[waits]   thread {tid}: {state} ({}){}; at {}", describe_arg(kind, s.arg.load(Ordering::Relaxed), s.arg2.load(Ordering::Relaxed)), api_of(s, now), frames.join(" < "));
        let _ = (cpu, grew);
    }
    if running.is_empty() {
        return;
    }
    let code = code_ranges();
    let mut seen = SEEN.lock().unwrap();
    let seen = seen.get_or_insert_with(Default::default);
    for tid in running {
        if let Some(u) = unix_side(tid, &code) {
            let same = seen.insert(tid, u.key) == Some(u.key);
            crate::xlog_info!("[waits]   thread {tid} on the Unix side{}: {}", if same { " (the same frame as 30 s ago)" } else { "" }, u.detail);
        }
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

// --- every other module's imports (Wine's DLLs, the CRT, the shader compiler …): their waits
// and contended locks go through wrappers too, so a thread held in a lock some DLL took – not
// the title, not XCL – shows where. Each name may resolve to a few functions (kernel32's,
// kernelbase's, ntdll's): up to `VARIANTS` targets get a wrapper each.

#[derive(Clone, Copy, PartialEq)]
enum Wait {
    /// no timeout argument to tell a poll by
    Always,
    /// milliseconds in argument `n` (0: a poll)
    Ms(usize),
    /// an NT timeout pointer in argument `n` (null: forever; *p == 0: a poll)
    Nt(usize),
    /// a critical section (TryEnterCriticalSection first: only a contended one is noted)
    Cs,
    SrwExclusive,
    SrwShared,
}

/// (name, how to tell a wait from a poll)
const ANY: [(&str, Wait); 32] = [
    ("WaitForSingleObject", Wait::Ms(2)),
    ("WaitForSingleObjectEx", Wait::Ms(2)),
    ("WaitForMultipleObjects", Wait::Ms(4)),
    ("WaitForMultipleObjectsEx", Wait::Ms(4)),
    ("SignalObjectAndWait", Wait::Ms(3)),
    ("EnterCriticalSection", Wait::Cs),
    ("RtlEnterCriticalSection", Wait::Cs),
    ("AcquireSRWLockExclusive", Wait::SrwExclusive),
    ("RtlAcquireSRWLockExclusive", Wait::SrwExclusive),
    ("AcquireSRWLockShared", Wait::SrwShared),
    ("RtlAcquireSRWLockShared", Wait::SrwShared),
    ("SleepConditionVariableSRW", Wait::Ms(3)),
    ("RtlSleepConditionVariableSRW", Wait::Nt(3)),
    ("SleepConditionVariableCS", Wait::Ms(3)),
    ("RtlSleepConditionVariableCS", Wait::Nt(3)),
    ("WaitOnAddress", Wait::Ms(4)),
    ("RtlWaitOnAddress", Wait::Nt(4)),
    ("NtWaitForSingleObject", Wait::Nt(3)),
    ("NtWaitForMultipleObjects", Wait::Nt(5)),
    ("NtWaitForAlertByThreadId", Wait::Nt(2)),
    ("NtDelayExecution", Wait::Nt(2)),
    ("Sleep", Wait::Ms(1)),
    ("SleepEx", Wait::Ms(1)),
    ("GetQueuedCompletionStatus", Wait::Ms(5)),
    ("GetQueuedCompletionStatusEx", Wait::Ms(5)),
    ("NtRemoveIoCompletion", Wait::Nt(5)),
    ("MsgWaitForMultipleObjects", Wait::Ms(4)),
    ("MsgWaitForMultipleObjectsEx", Wait::Ms(3)),
    ("GetMessageW", Wait::Always),
    ("GetMessageA", Wait::Always),
    ("SendMessageW", Wait::Always),
    ("SendMessageA", Wait::Always),
];
const VARIANTS: usize = 4;
static REAL_ANY: [[AtomicUsize; VARIANTS]; ANY.len()] = [const { [const { AtomicUsize::new(0) }; VARIANTS] }; ANY.len()];
const ANY_BASE: usize = KINDS.len() + XCL_KINDS.len();

unsafe fn is_poll(how: Wait, a: &[usize; 6]) -> bool {
    match how {
        Wait::Ms(n) => a[n - 1] as u32 == 0,
        Wait::Nt(n) => {
            let p = a[n - 1];
            p != 0 && *(p as *const i64) == 0
        }
        _ => false,
    }
}

unsafe extern "system" fn any_wrap<const K: usize, const V: usize>(a1: usize, a2: usize, a3: usize, a4: usize, a5: usize, a6: usize) -> usize {
    let real: unsafe extern "system" fn(usize, usize, usize, usize, usize, usize) -> usize = std::mem::transmute(REAL_ANY[K][V].load(Ordering::Relaxed));
    let how = ANY[K].1;
    match how {
        Wait::Cs if TryEnterCriticalSection(a1) != 0 => return 0,
        Wait::SrwExclusive if TryAcquireSRWLockExclusive(a1) != 0 => return 0,
        Wait::SrwShared if TryAcquireSRWLockShared(a1) != 0 => return 0,
        _ => {}
    }
    if is_poll(how, &[a1, a2, a3, a4, a5, a6]) {
        return real(a1, a2, a3, a4, a5, a6);
    }
    let s = enter(ANY_BASE + K, a1 as u64, true);
    let r = real(a1, a2, a3, a4, a5, a6);
    leave(s);
    r
}

/// The wrapper for name `k`, variant `v`.
fn any_wrapper(k: usize, v: usize) -> usize {
    macro_rules! table {
        ($($k:literal),*) => {
            match (k, v) {
                $(
                    ($k, 0) => any_wrap::<$k, 0> as usize,
                    ($k, 1) => any_wrap::<$k, 1> as usize,
                    ($k, 2) => any_wrap::<$k, 2> as usize,
                    ($k, 3) => any_wrap::<$k, 3> as usize,
                )*
                _ => 0,
            }
        };
    }
    table!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)
}

/// Every module of the process (but xcl.exe, whose imports `patch_own_imports` saw to, and the
/// ones done before): its imports of `ANY` pointed at the wrappers. Returns how many entries.
unsafe fn patch_all_modules() -> usize {
    #[link(name = "kernel32")]
    extern "system" {
        fn K32EnumProcessModules(process: usize, modules: *mut usize, cb: u32, needed: *mut u32) -> i32;
        fn K32GetModuleBaseNameW(process: usize, module: usize, name: *mut u16, size: u32) -> u32;
        fn GetCurrentProcess() -> usize;
        fn VirtualProtect(at: usize, size: usize, protect: u32, old: *mut u32) -> i32;
    }
    static DONE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut mods = vec![0usize; 1024];
    let mut needed = 0u32;
    if K32EnumProcessModules(GetCurrentProcess(), mods.as_mut_ptr(), (mods.len() * 8) as u32, &mut needed) == 0 {
        return 0;
    }
    mods.truncate((needed as usize / 8).min(mods.len()));
    let own = own_image().0;
    let mut total = 0;
    let mut names = Vec::new();
    for &base in &mods {
        if base == 0 || base == own || DONE.lock().unwrap().contains(&base) {
            continue;
        }
        DONE.lock().unwrap().push(base);
        let mut buf = [0u16; 128];
        let n = K32GetModuleBaseNameW(GetCurrentProcess(), base, buf.as_mut_ptr(), buf.len() as u32) as usize;
        let name = String::from_utf16_lossy(&buf[..n]).to_ascii_lowercase();
        if name == "ntdll.dll" {
            continue;
        }
        let pe = base + *((base + 0x3C) as *const u32) as usize;
        if *(pe as *const u32) != 0x4550 || *((pe + 0x18) as *const u16) != 0x20B {
            continue;
        }
        let (imports, size) = (*((pe + 0x18 + 0x70 + 8) as *const u32) as usize, *((pe + 0x18 + 0x70 + 12) as *const u32) as usize);
        if imports == 0 || size == 0 {
            continue;
        }
        let mut count = 0;
        let mut desc = base + imports;
        loop {
            let (lookup, dll, iat) = (*(desc as *const u32) as usize, *((desc + 12) as *const u32) as usize, *((desc + 16) as *const u32) as usize);
            if dll == 0 && iat == 0 {
                break;
            }
            let lookup = if lookup != 0 { lookup } else { iat };
            for i in 0..4096usize {
                let entry = *((base + lookup + 8 * i) as *const u64);
                if entry == 0 {
                    break;
                }
                if entry >> 63 != 0 {
                    continue;
                }
                let fname = std::ffi::CStr::from_ptr((base + (entry as usize & 0x7FFF_FFFF) + 2) as *const std::ffi::c_char).to_str().unwrap_or("");
                let Some(k) = ANY.iter().position(|a| a.0 == fname) else { continue };
                let slot = base + iat + 8 * i;
                let target = (*(slot as *const AtomicUsize)).load(Ordering::Acquire);
                if target == 0 || (0..VARIANTS).any(|v| any_wrapper(k, v) == target) {
                    continue;
                }
                // the variant whose real function this is, or a free one
                let v = (0..VARIANTS).find(|&v| REAL_ANY[k][v].load(Ordering::Acquire) == target).or_else(|| (0..VARIANTS).find(|&v| REAL_ANY[k][v].compare_exchange(0, target, Ordering::AcqRel, Ordering::Acquire).is_ok()));
                let Some(v) = v else { continue };
                let w = any_wrapper(k, v);
                let mut old = 0u32;
                if w != 0 && VirtualProtect(slot, 8, 0x04, &mut old) != 0 {
                    (*(slot as *const AtomicUsize)).store(w, Ordering::Release);
                    VirtualProtect(slot, 8, old, &mut old);
                    count += 1;
                }
            }
            desc += 20;
        }
        if count > 0 {
            total += count;
            names.push(format!("{name} {count}"));
        }
    }
    if !names.is_empty() {
        crate::xlog_info!("[waits] waits in other modules watched: {}", names.join(", "));
    }
    total
}

/// The thread that owns critical section `cs` now (RTL_CRITICAL_SECTION.OwningThread at +0x10).
unsafe fn cs_owner(cs: usize) -> usize {
    if cs == 0 || !crate::gpu::shader::readable(cs, 0x28) {
        return 0;
    }
    *((cs + 0x10) as *const usize)
}

// --- the Unix side of a thread ----------------------------------------------------------------
//
// Wine keeps a thread's user-mode registers in its syscall frame from the moment it enters a
// syscall or a Unix library call (D3DMetal, the Mac driver, …) until it is back; CrossOver 26's
// ntdll.so finds that frame at TEB + 0x378 (`gs:[0x30] + 0x378` in both dispatchers). A thread
// that left its last wait long ago and keeps the same frame is blocked on the Unix side – or
// runs without making a syscall. Which syscall, the registers it keeps (a lock it waits for is
// often in one of them) and the return addresses on its stack from there are read without
// suspending it (SuspendThread does not come back for such a thread under Rosetta), and nothing
// here takes the loader lock (no unwinder, no GetModuleHandleEx): module ranges come from the
// PEB list and XCL's own table.

const TEB_SYSCALL_FRAME: usize = 0x378;
/// syscall frame: rip, rsp, syscall number, flags (0x20000: a Unix library call)
const FRAME_RIP: usize = 0x70;
const FRAME_RSP: usize = 0x88;
const FRAME_NUMBER: usize = 0xb0;
const FRAME_FLAGS: usize = 0xb4;

/// Executable sections of the loaded modules: (start, end, module base, module name).
unsafe fn code_ranges() -> Vec<(usize, usize, usize, String)> {
    let mut mods: Vec<(usize, String)> = Vec::new();
    let peb: usize;
    core::arch::asm!("mov {}, gs:[0x60]", out(reg) peb, options(nostack, readonly, preserves_flags));
    let ldr = *((peb + 0x18) as *const usize);
    if ldr != 0 {
        let head = ldr + 0x10;
        let mut e = *(head as *const usize);
        let mut guard = 0;
        while e != 0 && e != head && guard < 1024 {
            guard += 1;
            let base = *((e + 0x30) as *const usize);
            let len = (*((e + 0x58) as *const u16) / 2) as usize;
            let buf = *((e + 0x60) as *const usize) as *const u16;
            if base != 0 && !buf.is_null() && len > 0 && len < 260 {
                mods.push((base, String::from_utf16_lossy(std::slice::from_raw_parts(buf, len)).to_ascii_lowercase()));
            }
            e = *(e as *const usize);
        }
    }
    for m in crate::modules::mapped_modules() {
        mods.push((m.base, m.name.clone()));
    }
    let mut out = Vec::new();
    for (base, name) in mods {
        if !committed(base, 0x40) || *(base as *const u16) != 0x5A4D {
            continue;
        }
        let pe = base + *((base + 0x3C) as *const u32) as usize;
        if !committed(pe, 0x18) || *(pe as *const u32) != 0x4550 {
            continue;
        }
        let sections = (*((pe + 6) as *const u16) as usize).min(96);
        let first = pe + 24 + *((pe + 20) as *const u16) as usize;
        if !committed(first, sections * 40) {
            continue;
        }
        for i in 0..sections {
            let s = first + 40 * i;
            let (size, rva, chars) = (*((s + 8) as *const u32) as usize, *((s + 12) as *const u32) as usize, *((s + 36) as *const u32));
            if chars & 0x2000_0000 != 0 && size != 0 {
                out.push((base + rva, base + rva + size, base, name.clone()));
            }
        }
    }
    out
}

/// A syscall's name by its number, from the `mov r10, rcx; mov eax, n` stubs of ntdll.dll and
/// win32u.dll (read once, when the watcher starts).
fn syscall_name(n: u32) -> String {
    static NAMES: std::sync::OnceLock<std::collections::HashMap<u32, String>> = std::sync::OnceLock::new();
    let names = NAMES.get_or_init(|| unsafe {
        let mut m = std::collections::HashMap::new();
        for dll in ["ntdll.dll", "win32u.dll"] {
            let w: Vec<u16> = dll.encode_utf16().chain(Some(0)).collect();
            let base = GetModuleHandleW(w.as_ptr());
            if base == 0 {
                continue;
            }
            let pe = base + *((base + 0x3C) as *const u32) as usize;
            let dir = *((pe + 0x18 + 0x70) as *const u32) as usize;
            if dir == 0 {
                continue;
            }
            let d = base + dir;
            let count = *((d + 0x18) as *const u32) as usize;
            let funcs = base + *((d + 0x1C) as *const u32) as usize;
            let names = base + *((d + 0x20) as *const u32) as usize;
            let ords = base + *((d + 0x24) as *const u32) as usize;
            for i in 0..count {
                let name = std::ffi::CStr::from_ptr((base + *((names + 4 * i) as *const u32) as usize) as *const std::ffi::c_char).to_string_lossy();
                if !name.starts_with("Nt") {
                    continue;
                }
                let f = base + *((funcs + 4 * *((ords + 2 * i) as *const u16) as usize) as *const u32) as usize;
                let b = std::slice::from_raw_parts(f as *const u8, 8);
                if b[..4] == [0x4C, 0x8B, 0xD1, 0xB8] {
                    m.entry(u32::from_le_bytes([b[4], b[5], b[6], b[7]])).or_insert_with(|| name.into_owned());
                }
            }
        }
        m
    });
    names.get(&n).cloned().unwrap_or_else(|| format!("syscall {n:#x}"))
}

/// Whether the bytes before `v` end in a call instruction (`v` a return address); `v - 7` and on
/// must be readable.
unsafe fn call_before(v: usize) -> bool {
    let b = |k: usize| *((v - k) as *const u8);
    if b(5) == 0xE8 {
        return true;
    }
    // FF /2 (call r/m64): FF D0+r; FF 50+r d8 | FF 14 24; FF 54 24 d8; FF 15 d32 | FF 90+r d32;
    // FF 94 24 d32 | FF 14 25 abs32
    [2usize, 3, 4, 6, 7].iter().any(|&k| b(k) == 0xFF && (b(k - 1) >> 3) & 7 == 2)
}

/// `p` as a critical section someone holds.
unsafe fn held_cs(p: usize) -> Option<String> {
    if p < 0x10000 || p % 8 != 0 || !committed(p, 0x28) {
        return None;
    }
    let (lock_count, recursion, owner) = (*((p + 8) as *const i32), *((p + 12) as *const i32), *((p + 0x10) as *const usize));
    if owner == 0 || owner > 0x10_0000 || owner % 4 != 0 || !(1..=64).contains(&recursion) || lock_count < 0 {
        return None;
    }
    Some(format!("critical section {p:#x} held by thread {owner} (recursion {recursion}, lock count {lock_count})"))
}

/// Thread `tid` as its syscall frame has it.
struct UnixSide {
    /// the syscall (name) or "a Unix library call", registers, critical sections they point to, the return addresses on the stack
    detail: String,
    /// changes whenever the thread enters the Unix side again
    key: u64,
}

unsafe fn unix_side(tid: u32, code: &[(usize, usize, usize, String)]) -> Option<UnixSide> {
    #[link(name = "ntdll")]
    extern "system" {
        fn NtQueryInformationThread(h: *mut c_void, class: u32, info: *mut c_void, len: u32, ret: *mut u32) -> i32;
    }
    let h = OpenThread(0x0040, 0, tid); // THREAD_QUERY_INFORMATION
    if h == 0 {
        return None;
    }
    let mut tbi = [0usize; 6];
    let ok = NtQueryInformationThread(h as *mut c_void, 0, tbi.as_mut_ptr() as *mut c_void, 48, std::ptr::null_mut()) >= 0;
    CloseHandle(h);
    let teb = if ok { tbi[1] } else { 0 };
    if teb == 0 || !committed(teb, 0x1480) {
        return None;
    }
    let frame = *((teb + TEB_SYSCALL_FRAME) as *const usize);
    if frame == 0 || frame % 16 != 0 || !committed(frame, 0xc0) {
        return None;
    }
    let q = |o: usize| *((frame + o) as *const u64);
    let (rip, rsp) = (q(FRAME_RIP) as usize, q(FRAME_RSP) as usize);
    let (number, flags) = (*((frame + FRAME_NUMBER) as *const u32), *((frame + FRAME_FLAGS) as *const u32));
    let what = if flags & 0x20000 != 0 { "a Unix library call".to_string() } else { syscall_name(number) };
    let place = |a: usize| code.iter().find(|r| a >= r.0 && a < r.1).map(|r| format!("{}+{:#x}", r.3, a - r.2));
    // return addresses on the stack from rsp (up to 64 KiB, within the thread's stack)
    let (top, low) = (*((teb + 8) as *const usize), *((teb + 0x1478) as *const usize));
    let mut stack: Vec<(usize, String)> = Vec::new();
    if rsp > low && rsp < top {
        let end = top.min(rsp + 0x10000);
        let mut at = rsp & !7;
        while at + 8 <= end && stack.len() < 24 {
            let v = *(at as *const usize);
            if let Some(r) = code.iter().find(|r| v >= r.0 + 8 && v < r.1) {
                if stack.last().map(|s| s.0) != Some(v) && call_before(v) {
                    stack.push((v, format!("{}+{:#x}", r.3, v - r.2)));
                }
            }
            at += 8;
        }
    }
    let regs = [("rbx", 0x8), ("rsi", 0x20), ("rdi", 0x28), ("rbp", 0x98), ("r12", 0x50), ("r13", 0x58), ("r14", 0x60), ("r15", 0x68)];
    let held: Vec<String> = regs.iter().filter_map(|&(n, o)| held_cs(q(o) as usize).map(|h| format!("{n} → {h}"))).collect();
    let detail = format!(
        "{what} at {} (rsp {rsp:#x}; rdx {:#x}; {}){}; stack: {}",
        place(rip).unwrap_or_else(|| format!("{rip:#x}")),
        q(0x18),
        regs.iter().map(|&(n, o)| format!("{n} {:#x}", q(o))).collect::<Vec<_>>().join(" "),
        if held.is_empty() { String::new() } else { format!("; {}", held.join("; ")) },
        stack.iter().map(|s| s.1.as_str()).collect::<Vec<_>>().join(" < ")
    );
    let key = rsp as u64 ^ (rip as u64).rotate_left(17) ^ (number as u64) << 40 ^ (flags as u64) << 20;
    Some(UnixSide { detail, key })
}

/// Whether `[p, p + len)` is committed and readable (VirtualQuery only: nothing is touched).
fn committed(p: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
    let mut at = p;
    let end = p.saturating_add(len);
    while at < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        if mbi.State != MEM_COMMIT || mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 || mbi.Protect == 0 {
            return false;
        }
        at = mbi.BaseAddress as usize + mbi.RegionSize;
    }
    true
}

// --- the fault probe: does the process still take page faults and exceptions? -----------------
//
// A thread of its own, every 100 ms: the first touch of a fresh page of private memory (a
// zero-fill fault the kernel resolves alone), of a page of a section (shared memory, as the
// title's), an access violation that is handled (the signal, Wine, the PE handlers, NtContinue),
// a VirtualQuery and a VirtualAlloc + VirtualFree. Each stage notes when it began: the watcher
// logs a stage that has not come back for 2 s, and when the last full round ended – the moment
// the process stopped taking that kind of fault. A stage slower than 250 ms is logged by the
// probe itself.

const PROBE_STAGES: [&str; 6] = [
    "idle",
    "first touch of private memory (zero-fill fault)",
    "first touch of a section's page (shared memory)",
    "an access violation, handled (exception and NtContinue)",
    "VirtualQuery",
    "VirtualAlloc + VirtualFree",
];
static PROBE_STAGE: AtomicU32 = AtomicU32::new(0);
static PROBE_SINCE: AtomicU64 = AtomicU64::new(0);
static PROBE_LAST_OK: AtomicU64 = AtomicU64::new(0);
static PROBE_ROUNDS: AtomicU64 = AtomicU64::new(0);
static PROBE_REPORTED: AtomicU64 = AtomicU64::new(0);

fn start_probe() {
    use windows_sys::Win32::System::Memory::{CreateFileMappingW, IsBadReadPtr, MapViewOfFile, VirtualAlloc, VirtualFree, VirtualQuery, FILE_MAP_READ, FILE_MAP_WRITE, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    let _ = std::thread::Builder::new().name("xcl-faultprobe".into()).spawn(|| unsafe {
        const SPAN: usize = 256 << 20;
        let private = VirtualAlloc(std::ptr::null(), SPAN, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
        let map = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, SPAN as u32, std::ptr::null());
        let shared = if map.is_null() { 0 } else { MapViewOfFile(map, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, SPAN).Value as usize };
        let hole = VirtualAlloc(std::ptr::null(), 0x10000, MEM_RESERVE, PAGE_NOACCESS) as usize;
        crate::xlog_info!("[waits] fault probe: every 100 ms (private {private:#x}, section view {shared:#x}, hole {hole:#x})");
        let mut slow = 0;
        let mut next = 0usize;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
            let at = next % SPAN;
            next += 0x4000;
            for k in 1..=5u32 {
                let t0 = now_ms();
                PROBE_SINCE.store(t0, Ordering::Relaxed);
                PROBE_STAGE.store(k, Ordering::Release);
                match k {
                    1 if private != 0 => std::ptr::write_volatile((private + at) as *mut u8, 1),
                    2 if shared != 0 => std::ptr::write_volatile((shared + at) as *mut u8, 1),
                    3 if hole != 0 => {
                        IsBadReadPtr(hole as *const c_void, 1);
                    }
                    4 => {
                        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                        VirtualQuery(&next as *const usize as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>());
                    }
                    5 => {
                        let p = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                        if !p.is_null() {
                            std::ptr::write_volatile(p as *mut u8, 1);
                            VirtualFree(p, 0, MEM_RELEASE);
                        }
                    }
                    _ => {}
                }
                let took = now_ms().saturating_sub(t0);
                if took >= 250 && slow < 40 {
                    slow += 1;
                    crate::xlog_warn!("[waits] fault probe: \"{}\" took {took} ms (from {:.3} s)", PROBE_STAGES[k as usize], t0 as f64 / 1000.0);
                }
            }
            PROBE_STAGE.store(0, Ordering::Release);
            PROBE_LAST_OK.store(now_ms(), Ordering::Relaxed);
            PROBE_ROUNDS.fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// (watcher) A probe stage that has not come back for 2 s: logged, then at most every 30 s.
fn probe_check(now: u64) {
    let k = PROBE_STAGE.load(Ordering::Acquire) as usize;
    if k == 0 {
        return;
    }
    let since = PROBE_SINCE.load(Ordering::Relaxed);
    let stuck = now.saturating_sub(since);
    if stuck < 2000 || now.saturating_sub(PROBE_REPORTED.load(Ordering::Relaxed)) < 30_000 {
        return;
    }
    PROBE_REPORTED.store(now, Ordering::Relaxed);
    dump_exception_ring();
    crate::xlog_warn!(
        "[waits] fault probe: \"{}\" has not come back for {:.1} s (began at {:.3} s; the last full round ended at {:.3} s, round {})",
        PROBE_STAGES[k.min(5)],
        stuck as f64 / 1000.0,
        since as f64 / 1000.0,
        PROBE_LAST_OK.load(Ordering::Relaxed) as f64 / 1000.0,
        PROBE_ROUNDS.load(Ordering::Relaxed)
    );
}

// --- exceptions: the last ones raised (a ring), and a test of each kind -------------------------
//
// Rosetta delivers every exception of the process through one thread of its own (its "exception
// server"); when that thread stops, every exception after – an access violation XCL handles, an
// instruction it emulates, the title's own – waits for ever, and the threads that raised them
// with it. The ring keeps the last exceptions the vectored handlers saw (time, thread, code,
// address, fault address, stack, the title's instruction bytes there); the watcher logs it when
// the fault probe stops coming back. `XCL_EXCEPTION_TEST_AT=<seconds>`: a thread of XCL's raises
// one exception of each kind then, one after another, each handled here – which kind never
// comes back.

const RING: usize = 256;
static RING_AT: AtomicUsize = AtomicUsize::new(0);
static RING_E: [[AtomicU64; 6]; RING] = [const { [const { AtomicU64::new(0) }; 6] }; RING];
static RING_DUMPED: AtomicU32 = AtomicU32::new(0);

const TESTS: [&str; 6] = [
    "ud2 (illegal instruction)",
    "int3 (breakpoint)",
    "hlt (privileged instruction)",
    "a load from a non-canonical address",
    "divss by zero, the exception unmasked in MXCSR (SIMD floating point)",
    "div by zero (integer)",
];
static TEST_TID: AtomicU32 = AtomicU32::new(0);
static TEST_ON: AtomicU32 = AtomicU32::new(0);
static TEST_SKIP: AtomicU32 = AtomicU32::new(0);
static TEST_SEEN: AtomicU32 = AtomicU32::new(0);
static TEST_STAGE: AtomicU32 = AtomicU32::new(0);
static TEST_SINCE: AtomicU64 = AtomicU64::new(0);

unsafe extern "system" fn exception_ring(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    let rec = &*(*info).ExceptionRecord;
    let ctx = &mut *(*info).ContextRecord;
    let code = rec.ExceptionCode as u32;
    // the exception test's own: past the instruction, MXCSR masked again
    if TEST_ON.load(Ordering::Acquire) != 0 && TEST_TID.load(Ordering::Relaxed) == GetCurrentThreadId() {
        if code == 0x8000_0003 {
            if *(ctx.Rip as *const u8) == 0xCC {
                ctx.Rip += 1;
            }
        } else {
            ctx.Rip += TEST_SKIP.load(Ordering::Relaxed) as u64;
        }
        ctx.MxCsr = 0x1F80;
        ctx.Anonymous.FltSave.MxCsr = 0x1F80;
        TEST_SEEN.store(code, Ordering::Release);
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    let i = RING_AT.fetch_add(1, Ordering::Relaxed) % RING;
    let e = &RING_E[i];
    let a = rec.ExceptionAddress as usize;
    e[0].store(now_ms(), Ordering::Relaxed);
    e[1].store((GetCurrentThreadId() as u64) << 32 | code as u64, Ordering::Relaxed);
    e[2].store(a as u64, Ordering::Relaxed);
    e[3].store(if rec.NumberParameters >= 2 { rec.ExceptionInformation[1] as u64 } else { 0 }, Ordering::Relaxed);
    e[4].store(ctx.Rsp, Ordering::Relaxed);
    let bytes = if crate::modules::image_base_for_addr(a).is_some() && crate::modules::image_base_for_addr(a + 7).is_some() { (a as *const u64).read_unaligned() } else { 0 };
    e[5].store(bytes, Ordering::Relaxed);
    0 // EXCEPTION_CONTINUE_SEARCH
}

fn install_exception_ring() {
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(exception_ring));
    }
    let Some(at) = std::env::var("XCL_EXCEPTION_TEST_AT").ok().and_then(|v| v.trim().parse::<f64>().ok()) else { return };
    let _ = std::thread::Builder::new().name("xcl-exception-test".into()).spawn(move || unsafe {
        let wait = at - now_ms() as f64 / 1000.0;
        if wait > 0.0 {
            std::thread::sleep(std::time::Duration::from_secs_f64(wait));
        }
        TEST_TID.store(GetCurrentThreadId(), Ordering::Relaxed);
        let one = 1.0f32;
        for (k, name) in TESTS.iter().enumerate() {
            let t0 = now_ms();
            TEST_SINCE.store(t0, Ordering::Relaxed);
            TEST_SEEN.store(0, Ordering::Relaxed);
            TEST_STAGE.store(k as u32 + 1, Ordering::Release);
            crate::xlog_info!("[waits] exception test: {name} now");
            crate::log::flush();
            TEST_ON.store(1, Ordering::Release);
            match k {
                0 => {
                    TEST_SKIP.store(2, Ordering::Relaxed);
                    core::arch::asm!("ud2");
                }
                1 => {
                    TEST_SKIP.store(1, Ordering::Relaxed);
                    core::arch::asm!("int3");
                }
                2 => {
                    TEST_SKIP.store(1, Ordering::Relaxed);
                    core::arch::asm!("hlt");
                }
                3 => {
                    // mov rax, [rax] (48 8B 00)
                    TEST_SKIP.store(3, Ordering::Relaxed);
                    core::arch::asm!("mov rax, 0x00f0000000001000", ".byte 0x48, 0x8b, 0x00", out("rax") _);
                }
                4 => {
                    // divss xmm0, xmm1 (F3 0F 5E C1) with ZM clear
                    TEST_SKIP.store(4, Ordering::Relaxed);
                    core::arch::asm!(
                        "sub rsp, 8", "mov dword ptr [rsp], 0x1d80", "ldmxcsr [rsp]",
                        "movss xmm0, [{one}]", "xorps xmm1, xmm1",
                        ".byte 0xf3, 0x0f, 0x5e, 0xc1",
                        "mov dword ptr [rsp], 0x1f80", "ldmxcsr [rsp]", "add rsp, 8",
                        one = in(reg) &one, out("xmm0") _, out("xmm1") _,
                    );
                }
                _ => {
                    // div ecx (F7 F1)
                    TEST_SKIP.store(2, Ordering::Relaxed);
                    core::arch::asm!("xor edx, edx", "xor eax, eax", "xor ecx, ecx", ".byte 0xf7, 0xf1", out("eax") _, out("edx") _, out("ecx") _);
                }
            }
            TEST_ON.store(0, Ordering::Release);
            crate::xlog_info!("[waits] exception test: {name}: came back in {} ms (exception {:#x})", now_ms().saturating_sub(t0), TEST_SEEN.load(Ordering::Acquire));
            TEST_STAGE.store(0, Ordering::Release);
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

/// (watcher) An exception test that has not come back for 2 s.
fn exception_test_check(now: u64) {
    let k = TEST_STAGE.load(Ordering::Acquire) as usize;
    if k == 0 {
        return;
    }
    let since = TEST_SINCE.load(Ordering::Relaxed);
    if now.saturating_sub(since) >= 2000 && now.saturating_sub(PROBE_REPORTED.load(Ordering::Relaxed)) >= 30_000 {
        crate::xlog_warn!("[waits] exception test: {} has not come back for {:.1} s", TESTS[(k - 1).min(TESTS.len() - 1)], now.saturating_sub(since) as f64 / 1000.0);
    }
}

/// (watcher) The exceptions in the ring, oldest first (the last 64).
fn dump_exception_ring() {
    if RING_DUMPED.swap(1, Ordering::AcqRel) != 0 {
        return;
    }
    let at = RING_AT.load(Ordering::Relaxed);
    let n = at.min(64);
    crate::xlog_warn!("[waits] the last {n} exceptions before (of {at}):");
    for i in at - n..at {
        let e = &RING_E[i % RING];
        let (t, tc, a, f, rsp, bytes) = (e[0].load(Ordering::Relaxed), e[1].load(Ordering::Relaxed), e[2].load(Ordering::Relaxed) as usize, e[3].load(Ordering::Relaxed), e[4].load(Ordering::Relaxed), e[5].load(Ordering::Relaxed));
        let place = if crate::modules::image_base_for_addr(a).is_some() { crate::modules::describe_address(a) } else { format!("{a:#x}") };
        crate::xlog_warn!("[waits]   {:.3} s: thread {}, exception {:#010x} at {place} (fault address {f:#x}, rsp {rsp:#x}, code there {:02x?})", t as f64 / 1000.0, tc >> 32, tc as u32, bytes.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the state number of XCL's own `x` (`X_*`)
    fn kind(x: usize) -> u32 {
        (KINDS.len() + x + 1) as u32
    }

    /// A pipeline state names its program by hash, stage and DXIL size; any other state, and a
    /// pipeline state without a program (a stand-in's pointer), prints its argument as before.
    #[test]
    fn a_pipeline_state_names_its_program() {
        let build = kind(X_BUILD_HERE);
        assert_eq!(describe_arg(build, 0x56c0cd3b82a00c6e, program_info(b'C', 29059, false)), "56c0cd3b82a00c6e, CS, 29059 KB DXIL");
        assert_eq!(describe_arg(kind(X_PIPELINE_WAIT), 0x56c0cd3b82a00c6e, program_info(b'C', 272, true)), "56c0cd3b82a00c6e, CS, ~272 KB DXIL");
        assert_eq!(describe_arg(kind(X_BUILD_BIG), 0x1a2b, program_info(b'G', 0, false)), "0000000000001a2b, VS, DXIL size not known");
        assert_eq!(describe_arg(kind(X_GPU_FENCE), 0x1234, 0), "0x1234");
        assert_eq!(describe_arg(kind(X_GPU_FENCE), 0x1234, program_info(b'C', 7, false)), "0x1234", "not a pipeline state");
        assert_eq!(describe_arg(build, 0x7fa7_17d4_b010, 0), "0x7fa717d4b010", "a stand-in without a program");
        assert_eq!(kind_name(kind(X_BUILD_BIG)), "XCL: building a pipeline (big lane)");
        assert_eq!(kind_name(kind(X_DXC_MUTEX)), "XCL: waiting for the DXIL cache mutex");
    }

    /// A build of another program from the same place is a new state; binds waiting for one
    /// pipeline after another stay one state, as other waits do within 500 ms.
    #[test]
    fn a_build_of_another_program_is_a_new_state_and_waits_stay_one() {
        let s = Slot::new();
        let at = |i: usize| [0x10usize, 0x20].get(i).copied().unwrap_or(0);
        let since = |s: &Slot| s.since.load(Ordering::Relaxed);
        let (build, wait, fence) = (kind(X_BUILD_WORKER), kind(X_PIPELINE_WAIT), kind(X_GPU_FENCE));
        note_state(&s, build, 0xA, 0, at, 1000);
        s.last_exit.store(1100, Ordering::Relaxed);
        note_state(&s, build, 0xB, 0, at, 1200);
        assert_eq!((since(&s), s.arg.load(Ordering::Relaxed)), (1200, 0xB), "another program's build: a state of its own");
        s.last_exit.store(1300, Ordering::Relaxed);
        note_state(&s, wait, 0xC, program_info(b'C', 1, false), at, 1400);
        assert_eq!(since(&s), 1400);
        s.last_exit.store(1500, Ordering::Relaxed);
        let d = program_info(b'C', 2, true);
        note_state(&s, wait, 0xD, d, at, 1600);
        assert_eq!(since(&s), 1400, "binds waiting for one pipeline after another: one state");
        assert_eq!((s.calls.load(Ordering::Relaxed), s.arg.load(Ordering::Relaxed), s.arg2.load(Ordering::Relaxed)), (2, 0xD, d), "the latest call's program");
        s.last_exit.store(1700, Ordering::Relaxed);
        note_state(&s, fence, 0x1, 0, at, 1800);
        assert_eq!(since(&s), 1800, "another kind");
        s.last_exit.store(1900, Ordering::Relaxed);
        note_state(&s, fence, 0x2, 0, at, 2000);
        assert_eq!(since(&s), 1800, "the same wait 100 ms after: one state");
        s.last_exit.store(2100, Ordering::Relaxed);
        note_state(&s, fence, 0x3, 0, at, 2700);
        assert_eq!(since(&s), 2700, "600 ms after: a new state");
    }

    /// A state in a call that merged several calls – binds waiting for one pipeline after another
    /// – ends its text with how many and how long the current one has gone on (in the "no Present"
    /// line's threads in XCL, the snapshot and the 10-s lines, each through the function that makes
    /// its text: `in_xcl_entry`, `snapshot_state`, `scan_tail` – their one-line uses in in_xcl,
    /// snapshot and scan are checked by reading, as the watcher runs only with XCL_WATCH_WAITS=1):
    /// a merged 19.4 s of waits of at most 1.3 s no longer reads as one; a state of one call reads
    /// as before.
    #[test]
    fn a_merged_waits_state_says_its_calls_and_how_long_the_current_one_is() {
        let s = Slot::new();
        let at = |i: usize| [0x10usize, 0x20].get(i).copied().unwrap_or(0);
        let wait = kind(X_PIPELINE_WAIT);
        let info = program_info(b'C', 222, false);
        note_state(&s, wait, 0x3b9a_a67a_004b_9371, info, at, 1_000);
        assert_eq!(calls_tail(&s, 2_500), "", "one call: nothing more");
        assert_eq!(held_text(&s, wait, 2_500), "XCL: waiting for a pipeline still being built for 1.5 s (3b9aa67a004b9371, CS, 222 KB DXIL)");
        assert_eq!(in_text(&s, wait, 2_500, ""), "in XCL: waiting for a pipeline still being built for 1.5 s");
        // thirteen more waits, each begun 100 ms after the one before returned: one state
        for k in 1..14u64 {
            s.last_exit.store(900 + 1_400 * k, Ordering::Relaxed);
            note_state(&s, wait, 0x3b9a_a67a_004b_9371, info, at, 1_000 + 1_400 * k);
        }
        assert_eq!((s.since.load(Ordering::Relaxed), s.calls.load(Ordering::Relaxed)), (1_000, 14), "merged");
        // 1.2 s into the latest (begun at 19.2 s)
        let now = 20_400;
        assert_eq!(calls_tail(&s, now), " (14 calls, this one 1.2 s)");
        assert_eq!(held_text(&s, wait, now), "XCL: waiting for a pipeline still being built for 19.4 s (3b9aa67a004b9371, CS, 222 KB DXIL) (14 calls, this one 1.2 s)");
        assert_eq!(in_text(&s, wait, now, ", held by thread 8"), "in XCL: waiting for a pipeline still being built for 19.4 s, held by thread 8 (14 calls, this one 1.2 s)");
        // … as each line says it, in a call on this (alive) thread: the "no Present" line's threads
        // in XCL, the snapshot, the 10-s line (its polling state says its calls as before)
        let tid = unsafe { GetCurrentThreadId() };
        s.tid.store(tid, Ordering::Relaxed);
        s.in_call.store(1, Ordering::Relaxed);
        assert_eq!(in_xcl_entry(&s, now), Some(format!("thread {tid}: XCL: waiting for a pipeline still being built for 19.4 s (3b9aa67a004b9371, CS, 222 KB DXIL) (14 calls, this one 1.2 s)")));
        assert_eq!(unsafe { snapshot_state(&s, wait, true, now - 1_300, now) }, "in XCL: waiting for a pipeline still being built for 19.4 s (14 calls, this one 1.2 s)");
        assert_eq!(scan_tail(&s, false, now), " (14 calls, this one 1.2 s)");
        assert_eq!(scan_tail(&s, true, now), " (14 calls)");
        assert_eq!(unsafe { snapshot_state(&s, wait, false, now - 100, now) }, "polling XCL: waiting for a pipeline still being built for 19.4 s (14 calls)");
        assert_eq!(unsafe { snapshot_state(&s, wait, false, now - 2_000, now) }, "RUNNING for 2.0 s since its last wait, XCL: waiting for a pipeline still being built returned");
        // (in_xcl: only a thread in a call, in one of XCL's own states)
        s.in_call.store(0, Ordering::Relaxed);
        assert_eq!(in_xcl_entry(&s, now), None, "not in a call");
        s.in_call.store(1, Ordering::Relaxed);
        s.kind.store(1, Ordering::Relaxed);
        assert_eq!(in_xcl_entry(&s, now), None, "in a title's wait (WaitForSingleObject)");
        s.kind.store(wait, Ordering::Relaxed);
        s.in_call.store(0, Ordering::Relaxed);
        // a new state: one call again
        s.last_exit.store(now, Ordering::Relaxed);
        note_state(&s, kind(X_GPU_FENCE), 0x1, 0, at, now + 100);
        assert_eq!(calls_tail(&s, now + 600), "", "a new state: one call");
    }
}
