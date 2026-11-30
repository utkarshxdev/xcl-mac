//! Exception-handling support for manually mapped images.
//!
//! * `.pdata` is registered with `RtlAddFunctionTable` so the unwinder finds our frames.
//! * `RtlPcToFileHeader` is hooked: x64 C++ `throw` (`_CxxThrowException`) and the
//!   catch matching code use it to find the image base of the thrower's `ThrowInfo`;
//!   the real function only knows modules on the Windows loader list.
//! * An unhandled-exception filter logs crashes with module+RVA and writes the report.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

use windows_sys::Win32::System::Diagnostics::Debug::{
    RtlAddFunctionTable, SetUnhandledExceptionFilter, EXCEPTION_POINTERS, IMAGE_RUNTIME_FUNCTION_ENTRY,
};

use crate::hooks;
use crate::isa;
use crate::modules;

pub fn register_function_table(base: usize, rva: u32, size: u32) -> bool {
    let count = size / std::mem::size_of::<IMAGE_RUNTIME_FUNCTION_ENTRY>() as u32;
    let ok = unsafe {
        RtlAddFunctionTable((base + rva as usize) as *const IMAGE_RUNTIME_FUNCTION_ENTRY, count, base as u64)
    };
    if !ok {
        crate::xlog_warn!("RtlAddFunctionTable({base:#x}) failed");
    }
    ok
}

static ORIG_PC_TO_FILE_HEADER: AtomicUsize = AtomicUsize::new(0);
type PcToFileHeader = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;

unsafe extern "system" fn hk_rtl_pc_to_file_header(pc: *mut c_void, base_out: *mut *mut c_void) -> *mut c_void {
    if let Some(b) = modules::image_base_for_addr(pc as usize) {
        if !base_out.is_null() {
            *base_out = b as *mut c_void;
        }
        return b as *mut c_void;
    }
    let orig: PcToFileHeader = std::mem::transmute(ORIG_PC_TO_FILE_HEADER.load(Ordering::Acquire));
    orig(pc, base_out)
}

pub fn install_pc_hook() -> Result<(), String> {
    unsafe {
        hooks::hook(
            "ntdll.dll",
            "RtlPcToFileHeader",
            hk_rtl_pc_to_file_header as usize,
            &ORIG_PC_TO_FILE_HEADER,
        )
    }
}

/// The title's unhandled-exception filter (0: none), called after XCL's report.
static TITLE_FILTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The title sets its filter: kept behind XCL's; returns the title's previous one.
pub fn set_title_filter(f: usize) -> usize {
    TITLE_FILTER.swap(f, Ordering::AcqRel)
}

unsafe extern "system" fn unhandled_filter(info: *const EXCEPTION_POINTERS) -> i32 {
    crate::hle::d3d12x::real::log_device_removed();
    if !info.is_null() && !(*info).ExceptionRecord.is_null() {
        let rec = &*(*info).ExceptionRecord;
        let addr = rec.ExceptionAddress as usize;
        let mut extra = String::new();
        if rec.ExceptionCode as u32 == 0xC000_0005 && rec.NumberParameters >= 2 {
            let op = match rec.ExceptionInformation[0] {
                0 => "read",
                1 => "write",
                8 => "execute",
                _ => "?",
            };
            extra = format!(" ({op} at address {:#x})", rec.ExceptionInformation[1]);
        }
        if rec.ExceptionCode as u32 == ILLEGAL_INSTRUCTION {
            extra = format!(" (code bytes: {})", code_at(addr));
        }
        let ctx = (*info).ContextRecord;
        let regs = if ctx.is_null() {
            String::new()
        } else {
            let c = &*ctx;
            // registers that point at objects: the module of their vtable (which object it is)
            let obj = |v: u64| -> String {
                // (copied: memory unmapped meanwhile must not fault in the filter, `qwords_at`)
                let Some(vt) = qwords_at(v as usize, 1).map(|q| q[0] as usize) else {
                    return String::new();
                };
                let d = modules::describe_address(vt);
                if d.contains('+') { format!(" (vtable {d})") } else { String::new() }
            };
            let regs = [
                ("rax", c.Rax), ("rbx", c.Rbx), ("rcx", c.Rcx), ("rdx", c.Rdx),
                ("rsi", c.Rsi), ("rdi", c.Rdi), ("rbp", c.Rbp), ("r8", c.R8),
                ("r9", c.R9), ("r10", c.R10), ("r11", c.R11), ("r12", c.R12),
                ("r13", c.R13), ("r14", c.R14), ("r15", c.R15), ("rsp", c.Rsp),
            ];
            let callers = stack_callers(c.Rsp as usize);
            regs.iter().map(|(n, v)| format!(" {n}={v:#x}{}", obj(*v))).collect::<String>() + &if callers.is_empty() { String::new() } else { format!("; on the stack: {callers}") }
        };
        let msg = format!(
            "unhandled exception {:#010x} in {}{extra}{regs}",
            rec.ExceptionCode as u32,
            modules::describe_address(addr)
        );
        crate::xlog_error!("{msg}");
        crate::report::write_final(Some(msg));
        crate::log::flush();
        if !ctx.is_null() {
            crash_memory(&*ctx, &mut |line| crate::xlog_error!("{line}"));
            crate::log::flush();
        }
    }
    match TITLE_FILTER.load(Ordering::Acquire) {
        0 => 0, // EXCEPTION_CONTINUE_SEARCH
        f => std::mem::transmute::<usize, unsafe extern "system" fn(*const EXCEPTION_POINTERS) -> i32>(f)(info),
    }
}

/// `n` qwords at `at`, if all of them could be read. A copy by ReadProcessMemory: memory another
/// thread unmaps or decommits meanwhile fails the copy, not the exception filter that asks (a
/// fault there is a nested exception, and the title's own filter never runs); `readable` only
/// spares the call where nothing is.
unsafe fn qwords_at(at: usize, n: usize) -> Option<Vec<u64>> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if at < 0x10000 || n == 0 || !crate::gpu::shader::readable(at, n * 8) {
        return None;
    }
    let mut q = vec![0u64; n];
    let mut done = 0usize;
    (ReadProcessMemory(GetCurrentProcess(), at as *const std::ffi::c_void, q.as_mut_ptr().cast(), n * 8, &mut done) != 0 && done == n * 8).then_some(q)
}

/// What is left of a crash report's wait for XCL's locks, in ms: 100 in all, once – a thread
/// stopped while it held one would hold it for good, and the faulting thread may hold one itself.
/// Once it is spent, each lock is looked at once.
static CRASH_WAIT_MS: AtomicU32 = AtomicU32::new(100);

/// The wait a crash's report has left (`try_lock_within`), shared by every lock it tries.
pub(crate) fn crash_wait() -> &'static AtomicU32 {
    &CRASH_WAIT_MS
}

/// `m` tried every ms while `left_ms` lasts – each wait takes the time it took from it (a
/// Sleep(1) may take more here); a poisoned lock is taken as it is. None: still busy.
pub(crate) fn try_lock_within<'a, T>(m: &'a Mutex<T>, left_ms: &AtomicU32) -> Option<std::sync::MutexGuard<'a, T>> {
    loop {
        match m.try_lock() {
            Ok(g) => return Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {
                if left_ms.load(Ordering::Relaxed) == 0 {
                    return None;
                }
                let t = std::time::Instant::now();
                std::thread::sleep(std::time::Duration::from_millis(1));
                let spent = (t.elapsed().as_millis() as u32).max(1);
                let _ = left_ms.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(spent)));
            }
        }
    }
}

/// (tests) Thread `tid`'s description (Rust's thread names reach it), empty if none
#[cfg(test)]
pub(crate) fn thread_name_of(tid: u32) -> String {
    use windows_sys::Win32::System::Threading::{OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    unsafe {
        let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
        if h.is_null() {
            return String::new();
        }
        let s = thread_name(h);
        windows_sys::Win32::Foundation::CloseHandle(h);
        s
    }
}

/// One line of a crash's memory: `what` (`p`), the qwords around it – 8 before and 8 from the
/// one holding `p` on (that one in brackets); near the start or the end of what is readable, as
/// many from that one on as are –, where they are, and the DirectStorage request that last wrote
/// their 64 KiB page. With the qwords from the one holding `p` on.
unsafe fn crash_memory_line(what: &str, p: usize) -> Option<(String, Vec<u64>)> {
    let at = p & !0x7;
    let (base, q) = match qwords_at(at.saturating_sub(0x40), 16) {
        Some(q) => (at - 0x40, q),
        None => (at, (1..=8).rev().find_map(|n| qwords_at(at, n))?),
    };
    let words: Vec<String> = q
        .iter()
        .enumerate()
        .map(|(k, v)| if base + 8 * k == at { format!("[{v:#018x}]") } else { format!("{v:#018x}") })
        .collect();
    let line = format!(
        "crash memory: {what} {p:#x} ({}; last DirectStorage write to its 64 KiB page: {}): from {base:#x}: {}",
        modules::describe_address(p),
        crate::hle::dstorage::last_write_at_for_crash(p),
        words.join(" ")
    );
    Some((line, q[(at - base) / 8..].to_vec()))
}

/// The label of a step further: the qword `k` from the one `p` points into, as `[reg±offset]`
/// from `p` (`p` need not be 8-aligned: a tagged pointer).
fn step_label(reg: &str, p: usize, k: usize) -> String {
    let off = (8 * k) as isize - (p & 0x7) as isize;
    if off < 0 { format!("[{reg}-{:#x}] ->", off.unsigned_abs()) } else { format!("[{reg}+{off:#x}] ->") }
}

/// The memory an unhandled exception's registers point at, and one step further – what the
/// first qwords there point at: whether a table the title read held pointers or something
/// streamed over it (run 63: a garbage tagged pointer read from [[rsi+0x10] + 8 * index]). Each
/// window once; one line at a time to `out`.
unsafe fn crash_memory(c: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, out: &mut dyn FnMut(String)) {
    let regs = [
        ("rax", c.Rax), ("rbx", c.Rbx), ("rcx", c.Rcx), ("rdx", c.Rdx),
        ("rsi", c.Rsi), ("rdi", c.Rdi), ("rbp", c.Rbp), ("r8", c.R8),
        ("r9", c.R9), ("r10", c.R10), ("r11", c.R11), ("r12", c.R12),
        ("r13", c.R13), ("r14", c.R14), ("r15", c.R15), ("rsp", c.Rsp),
    ];
    let mut seen = std::collections::HashSet::new();
    for (n, v) in regs {
        let p = v as usize;
        if p < 0x10000 || !seen.insert(p & !0x7) {
            continue;
        }
        let Some((line, after)) = crash_memory_line(n, p) else { continue };
        out(line);
        // one step further: the first 8 qwords from the register's that point at readable memory
        for (k, &q) in after.iter().take(8).enumerate() {
            let q = q as usize;
            if q >= 0x10000 && seen.insert(q & !0x7) {
                if let Some((line, _)) = crash_memory_line(&step_label(n, p, k), q) {
                    out(line);
                }
            }
        }
    }
}

static ORIG_NT_TERMINATE: AtomicUsize = AtomicUsize::new(0);
static ENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// ntdll!NtTerminateProcess: the process ending (ExitProcess, abort()'s _exit(3),
/// TerminateProcess of itself) is logged once – status, the calls that led there and, when the
/// status is not 0, every other thread – and the log written out. abort() leaves no other
/// trace: the buffered log lines went with the process.
unsafe extern "system" fn hk_nt_terminate_process(h: isize, status: i32) -> i32 {
    if (h == 0 || h == -1) && !ENDING.swap(true, Ordering::AcqRel) {
        let probe = 0usize;
        let (tid, stack) = (windows_sys::Win32::System::Threading::GetCurrentThreadId(), stack_callers_n(&probe as *const usize as usize, 16));
        if status != 0 {
            crate::xlog_error!("process ends with status {status:#x} (thread {tid}); on the stack: {stack}");
            dump_threads();
        } else {
            crate::xlog_info!("process ends (thread {tid}); on the stack: {stack}");
        }
        crate::log::flush();
    }
    let orig: unsafe extern "system" fn(isize, i32) -> i32 = std::mem::transmute(ORIG_NT_TERMINATE.load(Ordering::Acquire));
    orig(h, status)
}

pub fn install_crash_handler() {
    unsafe {
        if let Err(e) = hooks::hook("ntdll.dll", "NtTerminateProcess", hk_nt_terminate_process as usize, &ORIG_NT_TERMINATE) {
            crate::xlog_warn!("{e}");
        }
        SetUnhandledExceptionFilter(Some(unhandled_filter));
        install_invalid_parameter_handler();
        windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(0, Some(cpp_exception_logger));
        if !crate::util::mac_host() {
            return;
        }
        WATCHDOG.store(
            std::env::var_os("XCL_WATCHDOG_BYPASS").is_some_and(|v| v == "1")
                && std::env::var_os("XCL_TITLE_WATCHDOG").is_none_or(|v| v != "1"),
            Ordering::Release,
        );
        REDIRECT.store(std::env::var_os("XCL_ISA_REDIRECT").is_none_or(|v| v != "0"), Ordering::Relaxed);
        windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(null_call_logger));
        windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(unsupported_insn_handler));
        // `XCL_DUMP_THREADS_AT=40,90`: every thread's call stack that many seconds into the
        // run – what a title that neither crashes nor moves on is waiting for
        if let Ok(at) = std::env::var("XCL_DUMP_THREADS_AT") {
            let mut times: Vec<u64> = at.split(',').filter_map(|t| t.trim().parse().ok()).collect();
            times.sort_unstable();
            let _ = std::thread::Builder::new().name("xcl-thread-dump".into()).spawn(move || {
                let start = std::time::Instant::now();
                for t in times {
                    let due = std::time::Duration::from_secs(t);
                    if let Some(wait) = due.checked_sub(start.elapsed()) {
                        std::thread::sleep(wait);
                    }
                    crate::xlog_info!("thread stacks {t} s into the run (XCL_DUMP_THREADS_AT):");
                    dump_threads();
                    // `XCL_PEEK=140a210d81:1,14a210d60:8`: title globals by their address in the
                    // image as linked (hex) and size in bytes, read at the same moment
                    if let (Ok(list), Some(m)) = (std::env::var("XCL_PEEK"), modules::main_module()) {
                        for item in list.split(',') {
                            let mut it = item.trim().split(':');
                            let (Some(a), n) = (it.next().and_then(|a| u64::from_str_radix(a, 16).ok()), it.next().and_then(|n| n.parse::<usize>().ok()).unwrap_or(8)) else { continue };
                            let n = n.min(8);
                            let Some(at) = usize::try_from(a).ok()
                                .and_then(|a| a.checked_sub(0x1_4000_0000))
                                .and_then(|offset| m.base.checked_add(offset)) else { continue };
                            let Some(last) = n.checked_sub(1).and_then(|n| at.checked_add(n)) else { continue };
                            if !m.contains(at) || !m.contains(last) || !crate::gpu::shader::readable(at, n) {
                                continue;
                            }
                            let mut v = 0u64;
                            std::ptr::copy_nonoverlapping(at as *const u8, &mut v as *mut u64 as *mut u8, n);
                            crate::xlog_info!("peek {a:#x} ({n} B) = {v:#x}");
                        }
                    }
                    crate::log::flush();
                }
            });
        }
        // `XCL_PROBE_MOV=<image offset, hex>[,…]`: see `probe_mov`
        if let Ok(list) = std::env::var("XCL_PROBE_MOV") {
            let offsets: Vec<usize> = list.split(',').filter_map(|o| usize::from_str_radix(o.trim().trim_start_matches("0x"), 16).ok()).collect();
            if !offsets.is_empty() {
                windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(probe_mov));
                let _ = std::thread::Builder::new().name("xcl-probe".into()).spawn(move || arm_probes(&offsets));
            }
        }
        // local diagnostic `XCL_WATCHDOG_PROBE=<file>` (GTA VI 1.0.2.1 only): every 2 s, the
        // state of the title's stall watchdog (`title_watchdog_resume`) – its active-scope
        // counter (active: while it is not 0 the countdown starts again every second), flags (the
        // pause, reset and stop flags), the age of the heartbeat it counts down on (last_age:
        // with no scope open it fires 30 checks after the last write, about 30 s; a resume does
        // not write the heartbeat, so the next fires come about 30 s apart, at ages of about 61,
        // 91 s …), the report hook armed (cb: none, or the bare `ret` at title+0x4380 when
        // func_81b200 armed it), the QPC scale it uses, and the age of every open scope in its
        // 64-group table (in its first loop a scope of 300 s or more fires when the title's
        // tunable 0x89aee1d6 is on), measured with the same QueryPerformanceCounter – appended
        // to <file> (not the log).
        if let Ok(path) = std::env::var("XCL_WATCHDOG_PROBE") {
            let _ = std::thread::Builder::new().name("xcl-watchdog-probe".into()).spawn(move || {
                use std::io::Write;
                #[link(name = "kernel32")]
                extern "system" {
                    fn QueryPerformanceCounter(c: *mut i64) -> i32;
                }
                let Ok(mut out) = std::fs::OpenOptions::new().create(true).append(true).open(&path) else { return };
                let m = loop {
                    match modules::main_module() {
                        Some(m) => break m,
                        None => std::thread::sleep(std::time::Duration::from_millis(200)),
                    }
                };
                let at = |va: usize| m.base + (va - 0x1_4000_0000);
                let _ = writeln!(out, "=== watchdog probe: title at {:#x} ===", m.base);
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(2));
                    let mut now = 0i64;
                    QueryPerformanceCounter(&mut now);
                    let scale = (at(0x1_49e4_f5c0) as *const f32).read_volatile();
                    let active = (at(0x1_471b_6334) as *const i32).read_volatile();
                    let (f30, f31, f40) = (
                        (at(0x1_471b_6330) as *const u8).read_volatile(),
                        (at(0x1_471b_6331) as *const u8).read_volatile(),
                        (at(0x1_471b_6340) as *const u8).read_volatile(),
                    );
                    let last = (at(0x1_471b_6338) as *const i64).read_volatile();
                    let cb = (at(0x1_471b_6348) as *const usize).read_volatile();
                    let mut ages = Vec::new();
                    for g in 0..64usize {
                        let count = (at(0x1_4684_4a20 + 72 * g + 4) as *const u32).read_volatile();
                        if count == 0 {
                            continue;
                        }
                        let mut e = Vec::new();
                        for i in 0..(count as usize).min(8) {
                            let ts = (at(0x1_4684_4a28 + 72 * g + 8 * i) as *const i64).read_volatile();
                            e.push(if ts == 0 { "0".to_string() } else { format!("{:.1}s", (now - ts) as f32 * scale) });
                        }
                        ages.push(format!("g{g} n={count}{} [{}]", if count > 8 { " OVERFLOW" } else { "" }, e.join(" ")));
                    }
                    let _ = writeln!(out, "t={:.1} {}", crate::log::uptime(), crate::hle::d3d12x::cpu_writes_probe());
                    let _ = writeln!(out, "t={:.1} {}", crate::log::uptime(), crate::hle::dstorage::probe_line());
                    let _ = writeln!(
                        out,
                        "t={:.1} qpc={now} scale={scale:e} active={active} flags={f30}/{f31}/{f40} last_age={:.1}s cb={} | {}",
                        crate::log::uptime(),
                        if last == 0 { -1.0 } else { (now - last) as f32 * scale },
                        if cb == 0 { "none".to_string() } else { modules::image_base_for_addr(cb).map_or(format!("{cb:#x}"), |b| format!("title+{:#x}", cb - b)) },
                        ages.join("; ")
                    );
                    let _ = out.flush();
                }
            });
        }
        // `XCL_DUMP_THREADS_ON=<file>`: the same each time that file is written (its time
        // changes) – for a stall whose time is not known beforehand; what is in the file is
        // logged with the dump
        if let Ok(path) = std::env::var("XCL_DUMP_THREADS_ON") {
            let _ = std::thread::Builder::new().name("xcl-thread-dump".into()).spawn(move || {
                let modified = |p: &str| std::fs::metadata(p).and_then(|m| m.modified()).ok();
                let mut seen = modified(&path);
                // local diagnostic: opened now, while nothing is stuck
                let mut raw = std::fs::OpenOptions::new().create(true).append(true).open(format!("{path}.raw.txt")).ok();
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let now = modified(&path);
                    if now.is_some() && now != seen {
                        seen = now;
                        if let Some(f) = raw.as_mut() {
                            dump_threads_raw(f);
                        }
                        crate::xlog_info!("thread stacks {:.1} s into the run (XCL_DUMP_THREADS_ON: {}):", crate::log::uptime(), std::fs::read_to_string(&path).unwrap_or_default().trim());
                        dump_threads();
                        crate::log::flush();
                    }
                }
            });
        }
        // `XCL_CRASH_AT=<seconds>`: a deliberate access violation on a thread of XCL's at that
        // time – to see what the title's crash handling does with it (its reporter's upload
        // has to fail in `hle::netoff`, not at a name server)
        if let Some(t) = std::env::var("XCL_CRASH_AT").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            let _ = std::thread::Builder::new().name("xcl-crash-test".into()).spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(t));
                crate::xlog_warn!("XCL_CRASH_AT={t}: a deliberate access violation now (network {})", if crate::hle::netoff::enabled() { "off" } else { "ON" });
                crate::log::flush();
                std::ptr::write_volatile(8 as *mut u32, 0xDEAD);
            });
        }
        if std::env::var_os("XCL_TRACE_EXCEPTIONS").is_some() {
            windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(first_chance_logger));
        }
    }
}

/// `XCL_TRACE_EXCEPTIONS=1`: the first 24 exceptions raised anywhere, as they are raised (code,
/// address, thread, parameters, the return addresses on the stack) – for a thread that ends
/// in nested exceptions, where the unhandled-exception report never comes.
unsafe extern "system" fn first_chance_logger(info: *mut EXCEPTION_POINTERS) -> i32 {
    static N: AtomicUsize = AtomicUsize::new(0);
    let rec = &*(*info).ExceptionRecord;
    let ctx = &*(*info).ContextRecord;
    let code = rec.ExceptionCode as u32;
    // thread names, debug output, XCL's own write-watch arming, single steps
    // … and illegal instructions: the ones XCL emulates would use up the budget, the others
    // end in the unhandled-exception report
    if matches!(code, 0x406D_1388 | 0x4001_0006 | 0x4001_000A | 0xE0C1_A7E1 | 0x8000_0004 | 0xC000_001D) {
        return 0;
    }
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 24 {
        let params: Vec<String> = (0..(rec.NumberParameters as usize).min(4)).map(|k| format!("{:#x}", rec.ExceptionInformation[k])).collect();
        crate::xlog_warn!(
            "exception #{n} {code:#010x} at {} on thread {}, parameters [{}], rsp {:#x}; on the stack: {}",
            modules::describe_address(rec.ExceptionAddress as usize),
            windows_sys::Win32::System::Threading::GetCurrentThreadId(),
            params.join(", "),
            ctx.Rsp,
            stack_callers(ctx.Rsp as usize)
        );
        crate::log::flush();
    }
    0
}

/// `CONTEXT` as the register file of `isa::exec`.
struct Regs(*mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT);

impl Regs {
    /// Rax..R15 lie in the record in the hardware's register order.
    unsafe fn gpr_at(&self, i: u8) -> *mut u64 {
        std::ptr::addr_of_mut!((*self.0).Rax).add(i as usize & 15)
    }
}

impl isa::Cpu for Regs {
    fn gpr(&self, i: u8) -> u64 {
        unsafe { *self.gpr_at(i) }
    }
    fn set_gpr(&mut self, i: u8, v: u64) {
        unsafe { *self.gpr_at(i) = v }
    }
    fn rip(&self) -> u64 {
        unsafe { (*self.0).Rip }
    }
    fn set_rip(&mut self, v: u64) {
        unsafe { (*self.0).Rip = v }
    }
    fn flags(&self) -> u32 {
        unsafe { (*self.0).EFlags }
    }
    fn set_flags(&mut self, v: u32) {
        unsafe { (*self.0).EFlags = v }
    }
    fn xmm(&self, i: u8) -> (u64, u64) {
        let x = unsafe { (*self.0).Anonymous.FltSave.XmmRegisters[i as usize & 15] };
        (x.Low, x.High as u64)
    }
    fn set_xmm(&mut self, i: u8, v: (u64, u64)) {
        let x = unsafe { &mut (*self.0).Anonymous.FltSave.XmmRegisters[i as usize & 15] };
        (x.Low, x.High) = (v.0, v.1 as i64);
    }
    fn random(&mut self) -> Option<u64> {
        #[link(name = "advapi32")]
        extern "system" {
            /// RtlGenRandom
            fn SystemFunction036(buffer: *mut c_void, len: u32) -> u8;
        }
        let mut v = 0u64;
        (unsafe { SystemFunction036(&mut v as *mut u64 as *mut c_void, 8) } != 0).then_some(v)
    }
}

/// Up to 16 code bytes at `ip`, not reading into a following page that is not mapped.
unsafe fn insn_bytes(ip: usize, buf: &mut [u8; 16]) -> &[u8] {
    let in_page = 0x1000 - (ip & 0xFFF);
    let n = if in_page >= 16 || crate::gpu::shader::readable(ip + in_page, 1) { 16 } else { in_page };
    std::ptr::copy_nonoverlapping(ip as *const u8, buf.as_mut_ptr(), n);
    &buf[..n]
}

/// Helpers that faulting sites are redirected to (`isa::thunk`): 64 KiB within reach of a
/// `call rel32`, allocated at the first use. The first half holds the ADX helpers, one slot
/// per operand combination, the second half one helper per INSERTQ/CLZERO site.
/// 0: not allocated yet, 1: no room near the code – every use is then emulated.
static HELPERS: AtomicUsize = AtomicUsize::new(0);
static HELPERS_USED: AtomicUsize = AtomicUsize::new(isa::ADX_SLOT * isa::ADX_SLOTS);
const HELPERS_SIZE: usize = 0x1_0000;
/// Serialises site patching; `XCL_ISA_REDIRECT=0` turns it off (every use then traps).
static PATCHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static REDIRECT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// A thread was once stepped into a CLZERO loop's body (`emulate_console_only`'s fallback): a
/// loop redirected after that could have that thread return into the call's bytes, so none is.
static CLZERO_LOOP_STEPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WATCHDOG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `XCL_PATCH_MWAITX=1`: a MONITORX site becomes a 3-byte NOP and an MWAITX site PAUSE; NOP after
/// their first use (`patch_in_place`), instead of trapping at every use. Off by default: a trap
/// under Rosetta costs tens of microseconds, which a title's MONITORX / MWAITX wait loop then
/// spends waiting (GTA VI's, about 20 a second); patched, the loop spins a whole core.
fn patch_mwaitx() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_PATCH_MWAITX").is_ok_and(|v| v.trim() == "1"))
}

/// Free address space for helpers within reach of a `call rel32` from `near`: the nearest
/// `size` bytes (a multiple of 64 KiB) above it, else below; committed, readable, writable and
/// executable. 0: none.
pub(crate) unsafe fn alloc_near(near: usize, size: usize) -> usize {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_FREE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
    const REACH: usize = 0x7000_0000;
    let query = |at: usize| -> Option<(usize, usize, bool)> {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        (VirtualQuery(at as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) != 0)
            .then(|| (mbi.BaseAddress as usize, (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize), mbi.State == MEM_FREE))
    };
    let take = |p: usize| VirtualAlloc(p as *const _, size, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize;
    let mut at = near & !0xFFFF;
    for _ in 0..4096 {
        let Some((_, end, free)) = query(at) else { break };
        if at - (near & !0xFFFF) > REACH {
            break;
        }
        if free && at + size <= end {
            let p = take(at);
            if p != 0 {
                return p;
            }
        }
        let next = end.saturating_add(0xFFFF) & !0xFFFF;
        if next <= at {
            break;
        }
        at = next;
    }
    let mut at = near & !0xFFFF;
    for _ in 0..4096 {
        if at <= 0x2_0000 || (near & !0xFFFF) - at > REACH {
            break;
        }
        let Some((base, _, free)) = query(at - 1) else { break };
        let p = at.saturating_sub(size);
        if free && p >= base {
            let p = take(p);
            if p != 0 {
                return p;
            }
        }
        let next = base & !0xFFFF;
        if next >= at {
            break;
        }
        at = next;
    }
    0
}

/// Writes `call helper` over the site at `site` (whose bytes were `code` when it trapped).
/// `true`: the site is to be run again – redirected now, or changed by another thread.
unsafe fn redirect(site: usize, code: &[u8], t: &isa::Thunk, helper: &[u8; isa::THUNK_MAX]) -> bool {
    use std::sync::atomic::AtomicU64;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let n = t.site_len as usize;
    let Some(code) = code.get(..n) else { return false };
    let block = site & !7;
    let offset = site - block;
    // A single aligned store avoids publishing a partial call, including at page
    // boundaries. CLZERO's thunk also consumes the following instruction, which a
    // contending thread could already be about to execute.
    if !REDIRECT.load(Ordering::Relaxed) || t.op == isa::Op::Clzero
        || !(5..=8).contains(&n) || offset + n > 8
    {
        return false;
    }
    if PATCHING.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        return false;
    }
    let done = (|| {
        if std::slice::from_raw_parts(site as *const u8, n) != code {
            return true;
        }
        if t.op == isa::Op::ClzeroLoop && CLZERO_LOOP_STEPPED.load(Ordering::Acquire) {
            return false;
        }
        let mut pool = HELPERS.load(Ordering::Relaxed);
        if pool == 0 {
            pool = alloc_near(site, HELPERS_SIZE).max(1);
            HELPERS.store(pool, Ordering::Release);
        }
        let used = HELPERS_USED.load(Ordering::Relaxed);
        let at = match t.slot {
            _ if pool == 1 => return false,
            Some(s) if (s as usize) < isa::ADX_SLOTS && (t.len as usize) <= isa::ADX_SLOT =>
                pool + s as usize * isa::ADX_SLOT,
            Some(_) => return false,
            None if used + isa::THUNK_MAX <= HELPERS_SIZE => pool + used,
            None => return false,
        };
        let Some(call) = isa::call_site(site as u64, t.site_len, at as u64) else { return false };
        let mut old = 0u32;
        if VirtualProtect(block as *const _, 8, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        // fresh memory is zero and no helper starts with a zero byte: an ADX slot is written once
        if *(at as *const u8) == 0 {
            std::ptr::copy_nonoverlapping(helper.as_ptr(), at as *mut u8, (t.len as usize).min(isa::THUNK_MAX));
            if FlushInstructionCache(GetCurrentProcess(), at as *const _, t.len as usize) == 0 {
                std::ptr::write_bytes(at as *mut u8, 0, t.len as usize);
                VirtualProtect(block as *const _, 8, old, &mut old);
                return false;
            }
            if t.slot.is_none() {
                HELPERS_USED.store(used + isa::THUNK_MAX, Ordering::Relaxed);
            }
        }
        {
            let word = AtomicU64::from_ptr(block as *mut u64);
            let mut bytes = word.load(Ordering::Relaxed).to_le_bytes();
            bytes[offset..offset + n].copy_from_slice(&call[..n]);
            word.store(u64::from_le_bytes(bytes), Ordering::Release);
        }
        VirtualProtect(block as *const _, 8, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), site as *const _, n);
        true
    })();
    PATCHING.store(false, Ordering::Release);
    done
}

/// Replaces the instruction `old` at `site` by `new` of the same length (instruction boundaries
/// stay where they are), in one locked 16-byte compare-exchange of the aligned block holding it –
/// a thread sees the old instruction or the new one, never a mix. `true`: replaced.
unsafe fn patch_in_place(site: usize, old: &[u8], new: &[u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let n = old.len();
    let block = site & !15;
    let off = site - block;
    if n != new.len() || n == 0 || off + n > 16 || !REDIRECT.load(Ordering::Relaxed) {
        return false;
    }
    if PATCHING.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        return false;
    }
    let mut prot = 0u32;
    let mut done = false;
    if VirtualProtect(block as *const _, 16, PAGE_EXECUTE_READWRITE, &mut prot) != 0 {
        let cur = std::ptr::read_volatile(block as *const [u8; 16]);
        if &cur[off..off + n] == old {
            let mut want = cur;
            want[off..off + n].copy_from_slice(new);
            done = cas16(block as *mut u8, cur, want);
        }
        VirtualProtect(block as *const _, 16, prot, &mut prot);
        FlushInstructionCache(GetCurrentProcess(), site as *const _, n);
    }
    PATCHING.store(false, Ordering::Release);
    done
}

/// `lock cmpxchg16b` on the 16-byte aligned `p`.
unsafe fn cas16(p: *mut u8, old: [u8; 16], new: [u8; 16]) -> bool {
    let q = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    let (old_lo, old_hi, new_lo, new_hi) = (q(&old[..8]), q(&old[8..]), q(&new[..8]), q(&new[8..]));
    let ok: u64;
    // RBX cannot be named: the new low quadword comes in RSI and is swapped into RBX around the
    // instruction. Every operand is in a register named here – one LLVM chose could be RBX.
    core::arch::asm!(
        "xchg rbx, rsi",
        "lock cmpxchg16b xmmword ptr [rdi]",
        "sete r9b",
        "movzx r9d, r9b",
        "xchg rbx, rsi",
        in("rdi") p,
        inout("rsi") new_lo => _,
        inout("rax") old_lo => _,
        inout("rdx") old_hi => _,
        in("rcx") new_hi,
        out("r9") ok,
    );
    ok != 0
}

/// One log line per instruction kind, and one when emulation by exception turns out to be
/// frequent: each such trap costs tens of microseconds.
unsafe fn note_insn(kind: usize, what: &str, redirected: bool, ip: usize) {
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    static EMULATED: AtomicUsize = AtomicUsize::new(0);
    if SEEN.fetch_or(1 << kind, Ordering::Relaxed) & (1 << kind) == 0 {
        let how = if redirected { "each site calls a helper after its first use" } else { "emulated at each use" };
        crate::log::try_write(crate::log::Level::Warn,
            format_args!("CPU: {what} is not available on this host – {how} (first at {ip:#x})"));
    }
    if !redirected {
        let n = EMULATED.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 10_000 || n == 1_000_000 {
            crate::log::try_write(crate::log::Level::Warn,
                format_args!("CPU: {n} instructions emulated by exception so far (now {what} at {ip:#x})"));
        }
    }
}

/// Instructions a translator does not run although every PC CPU of the console's generation
/// has them (Rosetta 2: ADX, RDSEED; SSE4a's MOVNTSS / MOVNTSD, which `insn` does not know),
/// raised as illegal instructions: emulated on the context (`isa`). And a faster path for sites
/// that run in loops, since a trap under a translator costs tens of microseconds: an ADCX,
/// ADOX or immediate INSERTQ that fits a single aligned write can call a helper and trap once.
/// Everything else – a lone CLZERO, CLWB, MONITORX / MWAITX, RDPRU, RDPID, EXTRQ, INSERTQ by
/// register – is left to `emulate_console_only`, which runs after this handler.
unsafe extern "system" fn unsupported_insn_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() || (*info).ExceptionRecord.is_null() || (*info).ContextRecord.is_null() {
        return 0;
    }
    let rec = &*(*info).ExceptionRecord;
    let ctx = &mut *(*info).ContextRecord;
    if rec.ExceptionCode as u32 != ILLEGAL_INSTRUCTION || modules::image_base_for_addr(ctx.Rip as usize).is_none() {
        return 0;
    }
    let ip = ctx.Rip as *const u8;
    let mut buf = [0u8; 16];
    let code = insn_bytes(ip as usize, &mut buf);
    // already a call to a helper: another thread redirected the site while this one was on
    // its way here with the old instruction. Run it again.
    if let (Some(0xE8), Some(rel)) = (code.first(), code.get(1..5)) {
        let to = (ip as usize + 5).wrapping_add(i32::from_le_bytes([rel[0], rel[1], rel[2], rel[3]]) as usize);
        let pool = HELPERS.load(Ordering::Acquire);
        if pool > 1 && (pool..pool + HELPERS_SIZE).contains(&to) {
            return -1;
        }
    }
    // likewise a CLWB site that became NOPs, or a MONITORX / MWAITX site that became a NOP /
    // PAUSE (`patch_in_place`): those do not raise this exception
    if code.first() == Some(&0x90) || code.starts_with(&[0x0F, 0x1F, 0x00]) || code.starts_with(&[0xF3, 0x90, 0x90]) {
        return -1;
    }
    let mut helper = [0u8; isa::THUNK_MAX];
    if let Some(t) = isa::thunk(code, &mut helper) {
        if redirect(ip as usize, code, &t, &helper) {
            note_insn(t.op as usize, t.op.name(), true, ip as usize);
            return -1;
        }
    }
    if let Some(insn) = isa::decode(code) {
        if isa::exec(&insn, &mut Regs(ctx), isa_memory_accessible) {
            note_insn(8 + insn.op as usize, insn.op.name(), false, ip as usize);
            return -1;
        }
    }
    0
}

/// Do not raise a second fault while emulating an instruction in VEH.
fn isa_memory_accessible(addr: usize, bytes: usize, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READONLY,
        PAGE_READWRITE, PAGE_WRITECOPY,
    };
    let Some(end) = addr.checked_add(bytes) else { return false };
    let writable = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    let required = if write { writable } else { writable | PAGE_READONLY | PAGE_EXECUTE_READ };
    let mut at = addr;
    while at < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of_val(&info)) };
        if size == 0 || info.State != MEM_COMMIT || info.Protect & PAGE_GUARD != 0 || info.Protect & required == 0 {
            return false;
        }
        let Some(next) = (info.BaseAddress as usize).checked_add(info.RegionSize).filter(|&next| next > at) else {
            return false;
        };
        at = next;
    }
    true
}

/// A retail title's stall watchdog (GTA VI 1.0.2.1: its thread runs exe+0x2215a60) ends the title
/// on purpose when its render thread has not gone through a frame for a while. What it measures
/// is a heartbeat – a QueryPerformanceCounter stamp at exe+0x71b6338 that the render thread's
/// per-frame function (func_120790) writes at its start and, through func_c9e330/func_c9e350, at
/// its end, that func_1c82b20's loading loop writes, and that the watchdog itself writes after a
/// Sleep measured over 2.0 s or when the title's pause or reset flag is set –, not any one wait.
/// It picks one of its two loops once, at its start (the second when exe+0x71b62f0 was set then:
/// no writer of it was found, so it likely never runs). Every second it sleeps 1000 ms; while no
/// scope is open (exe+0x71b6334 = 0) it counts 30 checks in a row with the stamp unchanged – an
/// open scope, the title's pause or reset flag (exe+0x71b6330, exe+0x71b6331) or a Sleep measured
/// over 2.0 s (the process stopped from outside) starts the count again – and then, or in its
/// first loop when one of its 64 groups has a scope open 300 s or more and the title's tunable
/// 0x89aee1d6 is on, it calls the report hook the title armed (exe+0x71b6348: a hook `mov dword
/// ptr [0], imm32`, the imm32 naming the report, then `ret` or `add rsp, imm8; ret`; or none, or
/// the bare `ret` at exe+0x4380) and then stores to address 0 itself – a deliberate crash that
/// sends a report. A frame the host holds that long trips it although nothing hangs (run 65: the
/// first world frame's pipelines waited for at their binds, 27.5 s on one recording thread).
/// `XCL_WATCHDOG_BYPASS=1` on a Mac resumes:
/// - a hook's store, only when the hook's return address (above its frame) is right after the
///   watchdog's `call rax` and on the watchdog's own store, in the hook's image: the hook's
///   epilogue runs and returns there;
/// - the watchdog's own store, in either of its two loops, at the loop's heartbeat check, which
///   starts the count again without writing the heartbeat: while the frame is still held it
///   fires again 30 checks (about 30 s) later, at a heartbeat about 61 s old, then about 91 s …
/// Any other store to address 0 still crashes. `XCL_TITLE_WATCHDOG=1` keeps the crash. Each
/// resume's line waits a few ms for a log file another thread is writing (`log::try_write_soon`):
/// one fire's line may be its only record.
unsafe fn title_watchdog_resume(ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> bool {
    if !cfg!(test) && (!crate::util::mac_host() || !WATCHDOG.load(Ordering::Acquire)) {
        return false;
    }
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    static HOOKS: AtomicUsize = AtomicUsize::new(0);
    let rip = ctx.Rip as usize;
    if rip < 0x1_0000 || !crate::gpu::shader::readable(rip, 16) {
        return false;
    }
    let at = |a: usize, n: usize| std::slice::from_raw_parts(a as *const u8, n);
    // mov dword ptr [0], imm32
    if at(rip, 7) != [0xC7, 0x04, 0x25, 0, 0, 0, 0] {
        return false;
    }
    // a report hook (the five GTA VI arms: 0x4d8bd421 – render sync, the only one with a frame:
    // `add rsp, 0x48; ret` –, 0x2ef1e94b, 0x4d795ee1, 0xb90ee778, 0x18283088): its epilogue next,
    // and the return address above its frame the watchdog's call
    if let Some(frame) = hook_frame(at(rip + 11, 5)) {
        let image = modules::image_base_for_addr(rip);
        let Some(slot) = (ctx.Rsp as usize).checked_add(frame) else { return false };
        if image.is_none() || !crate::gpu::shader::readable(slot, 8) {
            return false;
        }
        let ret = (slot as *const usize).read_unaligned();
        if !watchdog_call(ret) || modules::image_base_for_addr(ret) != image {
            return false;
        }
        let imm = (rip as *const u8).add(7).cast::<u32>().read_unaligned();
        let n = HOOKS.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        WATCHDOG_RESUMED.with(|r| r.set([r.get()[0] + 1, r.get()[1], r.get()[2]]));
        if n < 4 || n.is_power_of_two() {
            let said = crate::log::try_write_soon(crate::log::Level::Warn, format_args!(
                "the title's stall watchdog called its report hook (#{n}): hook {imm:#010x} at {rip:#x} (image+{:#x}); resuming at the hook's epilogue, which returns into the watchdog's own store",
                rip - image.unwrap_or(0)
            ));
            watchdog_said(0, said);
        }
        // the hook's epilogue runs with its stack as it is and returns to the watchdog's store
        ctx.Rip += 11;
        return true;
    }
    // the watchdog: `mov r14, rsi; mov ebx, ebp` 0x29 bytes before, `mov r15, [rip+..]; mov r14, rsi;
    // mov ebp, 0x1e` (the path taken when no slot is stale) 0x42 bytes before
    if crate::gpu::shader::readable(rip.wrapping_sub(0x42), 0x42)
        && at(rip + 7, 5) == [0, 0, 0, 0, 0xCC]
        && at(rip - 0x29, 5) == [0x49, 0x89, 0xF6, 0x89, 0xEB]
        && at(rip - 0x42, 3) == [0x4C, 0x8B, 0x3D]
        && at(rip - 0x3B, 8) == [0x49, 0x89, 0xF6, 0xBD, 0x1E, 0, 0, 0]
    {
        let n = SEEN.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        WATCHDOG_RESUMED.with(|r| r.set([r.get()[0], r.get()[1] + 1, r.get()[2]]));
        if n < 4 || n.is_power_of_two() {
            let said = crate::log::try_write_soon(crate::log::Level::Warn,
                format_args!("the title's stall watchdog fired (#{n}); resuming at the recognized heartbeat check"));
            watchdog_said(1, said);
        }
        ctx.Rsi = ctx.R14;
        ctx.Rip -= 0x42;
        return true;
    }
    // its second loop (picked once, at the thread's start, when exe+0x71b62f0 was set: likely never;
    // its walk of the scopes never fires, so only its countdown does): `mov r15, [rip+..]; mov ebp,
    // 0x1e; jmp` – the path to the loop's heartbeat check when no slot is stale – 0x49 bytes
    // before, its `call rax` right before, `xor eax, eax; int3` after. The loop's rsi, rdi, rbx,
    // r14 and xmm6 live through the clock's and the hook's calls: no register to fix.
    if crate::gpu::shader::readable(rip.wrapping_sub(0x49), 0x49 + 14)
        && at(rip + 7, 7) == [0, 0, 0, 0, 0x31, 0xC0, 0xCC]
        && at(rip - 2, 2) == [0xFF, 0xD0]
        && at(rip - 0x49, 3) == [0x4C, 0x8B, 0x3D]
        && at(rip - 0x42, 5) == [0xBD, 0x1E, 0, 0, 0]
        && at(rip - 0x3D, 1) == [0xE9]
    {
        let n = SEEN.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        WATCHDOG_RESUMED.with(|r| r.set([r.get()[0], r.get()[1], r.get()[2] + 1]));
        if n < 4 || n.is_power_of_two() {
            let said = crate::log::try_write_soon(crate::log::Level::Warn,
                format_args!("the title's stall watchdog fired in its second loop (#{n}); resuming at the recognized heartbeat check"));
            watchdog_said(2, said);
        }
        ctx.Rip -= 0x49;
        return true;
    }
    false
}

/// The bytes of a report hook's frame – between its stack pointer at the store and its return
/// address, which lies above them –, from the epilogue after the hook's store: `ret` (0) or `add
/// rsp, imm8; ret` (imm8, below 0x80) – None for any other.
fn hook_frame(epilogue: &[u8]) -> Option<usize> {
    match epilogue {
        [0xC3, ..] => Some(0),
        &[0x48, 0x83, 0xC4, ib, 0xC3, ..] if ib < 0x80 => Some(ib as usize),
        _ => None,
    }
}

/// `ret` is where the title's stall watchdog's `call rax` (`ff d0`) returns: on the watchdog's own
/// `mov dword ptr [0], 0`.
unsafe fn watchdog_call(ret: usize) -> bool {
    let Some(call) = ret.checked_sub(2) else { return false };
    crate::gpu::shader::readable(call, 13)
        && std::slice::from_raw_parts(call as *const u8, 2) == [0xFF, 0xD0]
        && std::slice::from_raw_parts(ret as *const u8, 11) == [0xC7, 0x04, 0x25, 0, 0, 0, 0, 0, 0, 0, 0]
}

#[cfg(test)]
thread_local! {
    /// (tests) this thread's `title_watchdog_resume`s: of a report hook, of the watchdog's store in
    /// its first loop, in its second
    static WATCHDOG_RESUMED: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
    /// (tests) the same three kinds: this thread's resumes whose line was due (`#n` below 4 or a
    /// power of two – of the counts all threads share), and of those the lines not given up for a
    /// busy log file (`log::try_write_soon`)
    static WATCHDOG_SAID: std::cell::Cell<[[usize; 2]; 3]> = const { std::cell::Cell::new([[0; 2]; 3]) };
}

/// A resume of kind `k` (`WATCHDOG_SAID`: a hook, the first loop, the second) had its line due;
/// `said`: not given up for a busy log file. Counted for the tests only.
#[cfg_attr(not(test), inline(always))]
fn watchdog_said(k: usize, said: bool) {
    #[cfg(test)]
    WATCHDOG_SAID.with(|s| {
        let mut v = s.get();
        v[k][0] += 1;
        v[k][1] += said as usize;
        s.set(v);
    });
    #[cfg(not(test))]
    let _ = (k, said);
}

/// A call or jump through a null (or near-null) pointer: logged with the return address and
/// the registers, since the faulting address itself says nothing about the caller.
/// the probes of `XCL_PROBE_MOV`: (address, the 7 bytes that were there)
static MOV_PROBES: std::sync::OnceLock<Vec<(usize, [u8; 7])>> = std::sync::OnceLock::new();

/// Waits for the title's image and puts a breakpoint on each `mov r64, [base + disp32]` named
/// by its offset in the image (REX.W 8B /r with mod 10 and no SIB; anything else is refused).
unsafe fn arm_probes(offsets: &[usize]) {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let m = loop {
        match modules::main_module() {
            Some(m) => break m,
            None => std::thread::sleep(std::time::Duration::from_millis(20)),
        }
    };
    let probes: Vec<_> = offsets.iter().filter_map(|&off| {
        let at = m.base.checked_add(off)?;
        if !m.contains(at) || !m.contains(at.checked_add(6)?) || !crate::gpu::shader::readable(at, 7) {
            return None;
        }
        let was = (at as *const [u8; 7]).read_unaligned();
        if was[0] & 0xFA != 0x48 || was[1] != 0x8B || was[2] >> 6 != 2 || was[2] & 7 == 4 {
            crate::xlog_warn!("XCL_PROBE_MOV: image +{off:#x} is not mov r64, [base + disp32] ({:02x?}) – not probed", was);
            return None;
        }
        Some((at, was))
    }).collect();
    // Publish every original byte before any thread can hit an inserted breakpoint.
    if MOV_PROBES.set(probes).is_err() {
        return;
    }
    for &(at, was) in MOV_PROBES.get().unwrap() {
        let mut old = 0u32;
        if VirtualProtect(at as *const c_void, 1, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            continue;
        }
        (at as *mut u8).write_volatile(0xCC);
        VirtualProtect(at as *const c_void, 1, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const c_void, 1);
        crate::xlog_info!("XCL_PROBE_MOV: image +{:#x} ({:02x?}) is probed", at - m.base, was);
    }
}

/// `XCL_PROBE_MOV`: the breakpoint in place of a `mov r64, [base + disp32]` of the title. XCL
/// does the load and logs what was loaded and what memory it points to (the first 48 times,
/// then every 256th) – where a loop writes that the host cannot resume after a fault (under
/// Rosetta 2 a masked store into write-protected memory ends the process with no exception
/// for anyone to look at; the pointer is loaded right before such a loop).
unsafe extern "system" fn probe_mov(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() || (*info).ExceptionRecord.is_null() || (*info).ContextRecord.is_null() {
        return 0;
    }
    let rec = &*(*info).ExceptionRecord;
    if rec.ExceptionCode as u32 != 0x8000_0003 {
        return 0;
    }
    let site = rec.ExceptionAddress as usize;
    let Some((_, was)) = MOV_PROBES.get().and_then(|probes| probes.iter().find(|p| p.0 == site)) else { return 0 };
    let ctx = &mut *(*info).ContextRecord;
    let reg = |ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, k: u8| -> *mut u64 {
        match k {
            0 => &mut ctx.Rax, 1 => &mut ctx.Rcx, 2 => &mut ctx.Rdx, 3 => &mut ctx.Rbx, 4 => &mut ctx.Rsp, 5 => &mut ctx.Rbp, 6 => &mut ctx.Rsi, 7 => &mut ctx.Rdi,
            8 => &mut ctx.R8, 9 => &mut ctx.R9, 10 => &mut ctx.R10, 11 => &mut ctx.R11, 12 => &mut ctx.R12, 13 => &mut ctx.R13, 14 => &mut ctx.R14, _ => &mut ctx.R15,
        }
    };
    let (rex, modrm) = (was[0], was[2]);
    let base = *reg(ctx, (modrm & 7) | (rex & 1) << 3);
    let ea = base.wrapping_add(i32::from_le_bytes([was[3], was[4], was[5], was[6]]) as i64 as u64) as usize;
    if !crate::gpu::shader::readable(ea, 8) {
        return 0;
    }
    let value = (ea as *const u64).read_unaligned();
    *reg(ctx, (modrm >> 3 & 7) | (rex >> 2 & 1) << 3) = value;
    ctx.Rip = (site + 7) as u64;
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 48 || n % 256 == 0 {
        use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
        let p = value as usize;
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let known = VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) != 0;
        let uma = crate::gpu::uma::get();
        let (mut buf, mut count, mut grain) = ([std::ptr::null_mut::<c_void>(); 4], 4usize, 0u32);
        extern "system" {
            fn GetWriteWatch(flags: u32, base: *const c_void, size: usize, addresses: *mut *mut c_void, count: *mut usize, granularity: *mut u32) -> u32;
        }
        let watched = GetWriteWatch(0, (p & !0xFFF) as *const c_void, 0x1000, buf.as_mut_ptr(), &mut count, &mut grain) == 0;
        crate::log::try_write(crate::log::Level::Info, format_args!(
            "probe #{n} at {site:#x}: loaded {value:#x} from {ea:#x}; rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x}; that memory: {}unified memory window {:?}{}, {}write-watched, allocation {:#x} (protection {:#x}), region {:#x}+{:#x} state {:#x} protection {:#x} type {:#x}",
            ctx.Rbx, ctx.Rcx, ctx.Rdx, ctx.Rsi, ctx.Rdi,
            if known { "" } else { "unknown to Windows, " },
            uma.and_then(|u| u.window_of(p)),
            if uma.is_some_and(|u| u.is_sparse(p)) { " (sparse)" } else { "" },
            if watched { "" } else { "not " },
            m.AllocationBase as usize, m.AllocationProtect, m.BaseAddress as usize, m.RegionSize, m.State, m.Protect, m.Type
        ));
    }
    -1 // EXCEPTION_CONTINUE_EXECUTION
}

unsafe extern "system" fn null_call_logger(info: *mut EXCEPTION_POINTERS) -> i32 {
    if (!cfg!(test) && !crate::util::mac_host()) || info.is_null()
        || (*info).ExceptionRecord.is_null() || (*info).ContextRecord.is_null()
    {
        return 0;
    }
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    let rec = &*(*info).ExceptionRecord;
    let ctx = &mut *(*info).ContextRecord;
    if rec.ExceptionCode as u32 == 0xC000_0005 && rec.NumberParameters >= 2
        && rec.ExceptionInformation[0] == 1 && rec.ExceptionInformation[1] == 0
        && rec.ExceptionAddress as u64 == ctx.Rip && modules::image_base_for_addr(ctx.Rip as usize).is_some()
        && title_watchdog_resume(ctx)
    {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    if rec.ExceptionCode as u32 == 0xC000_0005 && ctx.Rip < 0x1_0000 && SEEN.fetch_add(1, Ordering::Relaxed) < 4 {
        let ret = if crate::gpu::shader::readable(ctx.Rsp as usize, 8) { (ctx.Rsp as *const usize).read_unaligned() } else { 0 };
        crate::log::try_write(crate::log::Level::Error, format_args!(
            "call through a null pointer (rip {:#x}): return address {ret:#x}, rax={:#x} rcx={:#x} rdx={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x} rbx={:#x} rsi={:#x} rdi={:#x}",
            ctx.Rip, ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.Rbx, ctx.Rsi, ctx.Rdi,
        ));
    }
    0
}

/// MSVC's x64 `__security_check_cookie` (vcruntime): `cmp rcx, [__security_cookie]; jne fail;
/// rol rcx, 16; test cx, 0xFFFF; jne restore; ret; restore: ror rcx, 16; fail: jmp
/// __report_gsfailure` – fixed but for the cookie's address (`None`) and the jump. The
/// console's vcruntime has `bnd` prefixes (F2) on the branches and the return.
const GS_CHECKS: [&[Option<u8>]; 2] = [
    &[Some(0x48), Some(0x3B), Some(0x0D), None, None, None, None, Some(0x75), Some(0x10), Some(0x48), Some(0xC1), Some(0xC1), Some(0x10), Some(0x66), Some(0xF7), Some(0xC1), Some(0xFF), Some(0xFF), Some(0x75), Some(0x01), Some(0xC3), Some(0x48), Some(0xC1), Some(0xC9), Some(0x10), Some(0xE9)],
    &[
        Some(0x48), Some(0x3B), Some(0x0D), None, None, None, None, Some(0xF2), Some(0x75), Some(0x12), Some(0x48), Some(0xC1), Some(0xC1), Some(0x10), Some(0x66), Some(0xF7), Some(0xC1), Some(0xFF), Some(0xFF), Some(0xF2), Some(0x75), Some(0x02),
        Some(0xF2), Some(0xC3), Some(0x48), Some(0xC1), Some(0xC9), Some(0x10), Some(0xE9),
    ],
];

/// The offset of `__security_check_cookie`'s jump to `__report_gsfailure` (E9 rel32) in
/// `code` (None: not there).
pub fn find_gs_check(code: &[u8]) -> Option<usize> {
    for p in GS_CHECKS {
        if code.len() < p.len() + 4 {
            continue;
        }
        if let Some(i) = (0..code.len() - p.len() - 4).find(|&i| code[i] == 0x48 && p.iter().enumerate().all(|(k, b)| b.map_or(true, |b| code[i + k] == b))) {
            return Some(i + p.len() - 1);
        }
    }
    None
}

/// Executable memory `[at, at + len)` of a title image: its `__report_gsfailure` (the target of
/// `__security_check_cookie`'s failure jump) is redirected to a report that names the
/// function whose stack cookie did not match (the return address on the stack), then ends
/// the process with the same code (0xC0000409) – a stack-cookie failure is a `__fastfail`,
/// which no exception filter sees, and often means a function of XCL's wrote more into a
/// title's buffer than the title expects.
pub unsafe fn hook_gs_failure(at: usize, len: usize, image: &str) {
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
    let code = std::slice::from_raw_parts(at as *const u8, len);
    let Some(i) = find_gs_check(code) else { return };
    let jmp = at + i;
    let rel = (jmp as *const u8).add(1).cast::<i32>().read_unaligned();
    let target = (jmp as isize + 5 + rel as isize) as usize;
    // thunk: rdx = [rsp] (the checked function's return address), then the report
    let t = crate::stubs::alloc_code(32);
    let mut c: Vec<u8> = vec![0x48, 0x8B, 0x14, 0x24, 0x48, 0xB8];
    c.extend_from_slice(&(gs_failure as usize).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xE0]);
    std::ptr::copy_nonoverlapping(c.as_ptr(), t, c.len());
    // __report_gsfailure: mov rax, thunk; jmp rax
    let mut j: Vec<u8> = vec![0x48, 0xB8];
    j.extend_from_slice(&(t as usize).to_le_bytes());
    j.extend_from_slice(&[0xFF, 0xE0]);
    let mut old = 0u32;
    if VirtualProtect(target as *const std::ffi::c_void, j.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
        return;
    }
    std::ptr::copy_nonoverlapping(j.as_ptr(), target as *mut u8, j.len());
    VirtualProtect(target as *const std::ffi::c_void, j.len(), old, &mut old);
    crate::xlog_info!("{image}: stack-cookie failures are reported (__report_gsfailure at {target:#x})");
}

unsafe extern "system" fn gs_failure(cookie: usize, ret: usize) {
    let here = 0usize;
    crate::xlog_error!(
        "stack cookie check failed (cookie {cookie:#x}) in the function returning to {} – its stack frame was overwritten; on the stack: {}",
        modules::describe_address(ret),
        stack_callers(&here as *const usize as usize)
    );
    crate::log::flush();
    windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), 0xC000_0409);
}

/// First-chance C++ exceptions (0xE06D7363), the first 16: type, what() and where they were
/// thrown. One nobody catches ends the process through std::terminate → abort → __fastfail
/// (0xC0000409), which leaves no other trace (a static initializer in a title DLL's DllMain).
/// The C string at `p`, at most `max` bytes, read only as far as the memory is readable (a
/// vectored handler faulting on an unmapped byte after a title's string would turn the
/// exception it looks at into a fatal one).
unsafe fn bounded_cstr(p: usize, max: usize) -> String {
    let mut bytes = Vec::new();
    let mut a = p;
    while bytes.len() < max {
        // readability is checked page by page: at the start and at every page crossed
        if (a == p || a & 0xFFF == 0) && !crate::gpu::shader::readable(a, 1) {
            break;
        }
        let b = *(a as *const u8);
        if b == 0 {
            break;
        }
        bytes.push(b);
        a += 1;
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn is_writable(va: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE_READWRITE};
    // a committed window of unified memory is read-write as a whole and is not asked about, as in
    // `gpu::shader::readable`: `VirtualQuery` walks a region to its end to size it, and a title's
    // memset there asked at every emulated CLZERO loop
    if bytes > 0 && crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(va, bytes)) {
        return true;
    }
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let found = unsafe { VirtualQuery(va as *const std::ffi::c_void, &mut m, std::mem::size_of_val(&m)) } != 0;
    found
        && m.State == MEM_COMMIT
        && m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0
        && m.BaseAddress as usize + m.RegionSize >= va + bytes
}

const ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;

/// The first 16 code bytes at `rip`, as hex (as far as they are readable).
unsafe fn code_at(rip: usize) -> String {
    let n = (1..=16).rev().find(|&n| crate::gpu::shader::readable(rip, n)).unwrap_or(0);
    crate::insn::hex(std::slice::from_raw_parts(rip as *const u8, n))
}

/// Update the x86-64 arithmetic flags (CF, PF, AF, ZF, SF, OF) for `cmp lhs, rhs`, keeping all
/// other EFLAGS bits intact.
fn cmp_eflags(eflags: u32, lhs: u64, rhs: u64) -> u32 {
    const ARITH: u32 = 0x001 | 0x004 | 0x010 | 0x040 | 0x080 | 0x800;
    let (res, cf) = lhs.overflowing_sub(rhs);
    let (_, of) = (lhs as i64).overflowing_sub(rhs as i64);
    let mut f = eflags & !ARITH;
    if cf {
        f |= 0x001;
    }
    if (res as u8).count_ones() % 2 == 0 {
        f |= 0x004;
    }
    if (lhs & 0xF) < (rhs & 0xF) {
        f |= 0x010;
    }
    if res == 0 {
        f |= 0x040;
    }
    if (res as i64) < 0 {
        f |= 0x080;
    }
    if of {
        f |= 0x800;
    }
    f
}

/// How many of the `most` code bytes at `rip`, where an instruction just raised an exception,
/// are there to read. The page `rip` is on is – the instruction was fetched from it – so only
/// bytes on the next page are asked about. `readable` asks `VirtualQuery`, which walks a region
/// to its end to size it: for a title's code section at every emulated instruction, twice.
unsafe fn code_bytes_at(rip: usize, most: usize) -> usize {
    let in_page = 0x1000 - (rip & 0xFFF);
    if in_page >= most {
        return most;
    }
    (in_page + 1..=most).rev().find(|&n| crate::gpu::shader::readable(rip, n)).unwrap_or(in_page)
}

/// A title's STATUS_ILLEGAL_INSTRUCTION: an instruction the console's Zen 2 has and this CPU
/// lacks (`insn`) is emulated and stepped over (EXCEPTION_CONTINUE_EXECUTION); anything else is
/// logged with its code bytes and goes on to the title's handlers.
unsafe fn emulate_console_only(ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> i32 {
    use crate::insn::ConsoleOnly;
    let rip = ctx.Rip as usize;
    if modules::image_base_for_addr(rip).is_none() {
        return 0;
    }
    let n = code_bytes_at(rip, 16);
    let code = std::slice::from_raw_parts(rip as *const u8, n);
    let Some((what, len)) = crate::insn::decode(code) else {
        crate::xlog_error!("illegal instruction in {}: code bytes {}", modules::describe_address(rip), crate::insn::hex(code));
        return 0;
    };
    static SEEN: std::sync::Mutex<Vec<std::mem::Discriminant<ConsoleOnly>>> = std::sync::Mutex::new(Vec::new());
    if let Ok(mut seen) = SEEN.lock() {
        if !seen.contains(&std::mem::discriminant(&what)) {
            seen.push(std::mem::discriminant(&what));
            if what == ConsoleOnly::Ud2 {
                crate::xlog_error!("ud2 in {} – the title's own trap; on the stack: {}", modules::describe_address(rip), stack_callers(ctx.Rsp as usize));
            } else {
                crate::xlog_warn!("{what:?} in {} – a console CPU instruction this CPU lacks: emulated (logged once)", modules::describe_address(rip));
            }
        }
    }
    let mut step = len;
    match what {
        ConsoleOnly::Ud2 => return 0,
        ConsoleOnly::Clwb => {
            use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
            let mut old = 0u32;
            if unsafe { VirtualProtect(rip as *const std::ffi::c_void, len, PAGE_EXECUTE_READWRITE, &mut old) } != 0 {
                let code = unsafe { std::slice::from_raw_parts_mut(rip as *mut u8, len) };
                code.fill(0x90);
                unsafe { VirtualProtect(rip as *const std::ffi::c_void, len, old, &mut old) };
            }
        }
        ConsoleOnly::Monitorx => {
            crate::waitwatch::note_monitorx(ctx.Rax);
            // (`XCL_PATCH_MWAITX=1`) the bare instruction: a 3-byte NOP (`nop dword [rax]`) from now on
            if patch_mwaitx() && code.starts_with(&[0x0F, 0x01, 0xFA]) && patch_in_place(rip, &[0x0F, 0x01, 0xFA], &[0x0F, 0x1F, 0x00]) {
                note_insn(16, "MONITORX", true, rip);
            }
        }
        ConsoleOnly::Mwaitx => {
            crate::waitwatch::note_mwaitx(rip);
            std::hint::spin_loop();
            // (`XCL_PATCH_MWAITX=1`) the bare instruction: PAUSE; NOP from now on (an MWAITX may
            // return at once)
            if patch_mwaitx() && code.starts_with(&[0x0F, 0x01, 0xFB]) && patch_in_place(rip, &[0x0F, 0x01, 0xFB], &[0xF3, 0x90, 0x90]) {
                note_insn(17, "MWAITX", true, rip);
            }
        }
        ConsoleOnly::Clzero => {
            // with an address-size prefix (0x67, among the prefixes before 0F 01 FC) the line
            // is at EAX, zero-extended – as a Zen 5 runs it
            let a32 = code[..len - 3].contains(&0x67);
            let line = (if a32 { ctx.Rax & 0xFFFF_FFFF } else { ctx.Rax } as usize) & !63;
            if is_writable(line, 64) {
                std::ptr::write_bytes(line as *mut u8, 0, 64);
            } else {
                return 0; // the real instruction faults there too
            }
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            let regs: [&u64; 16] = [
                &ctx.Rax, &ctx.Rcx, &ctx.Rdx, &ctx.Rbx, &ctx.Rsp, &ctx.Rbp, &ctx.Rsi, &ctx.Rdi,
                &ctx.R8, &ctx.R9, &ctx.R10, &ctx.R11, &ctx.R12, &ctx.R13, &ctx.R14, &ctx.R15,
            ];
            let end = *regs[end_reg as usize & 15];
            let start = ctx.Rax;
            let line = (start as usize) & !63;
            let fast = (end > start)
                .then(|| (end - start).div_ceil(64).checked_mul(64))
                .flatten()
                .filter(|&b| b < 2 * 1024 * 1024 * 1024)
                .and_then(|b| {
                    let bytes = usize::try_from(b).ok()?;
                    line.checked_add(bytes)?;
                    Some((bytes, start.checked_add(b)?))
                });
            match fast {
                Some((bytes, final_rax)) if is_writable(line, bytes) => {
                    std::ptr::write_bytes(line as *mut u8, 0, bytes);
                    ctx.Rax = final_rax;
                    ctx.EFlags = cmp_eflags(ctx.EFlags, final_rax, end);
                }
                // an end not past the start: the do-while loop zeroes one line and leaves
                _ if end <= start && start <= u64::MAX - 0x40 && is_writable(line, 64) => {
                    std::ptr::write_bytes(line as *mut u8, 0, 64);
                    ctx.Rax = start + 0x40;
                    ctx.EFlags = cmp_eflags(ctx.EFlags, ctx.Rax, end);
                }
                _ if is_writable(line, 64) => {
                    // Fall back to stepping the single `clzero` (len - 9) so the title's own
                    // `add / cmp / jb` runs natively for huge/wrapping or partial ranges.
                    // Not into a loop another thread has redirected meanwhile (the call's bytes are
                    // there now: run the site again), and no loop is redirected after this.
                    while PATCHING.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
                        std::hint::spin_loop();
                    }
                    let still = std::slice::from_raw_parts((rip + len - 12) as *const u8, 3) == [0x0F, 0x01, 0xFC];
                    if still {
                        CLZERO_LOOP_STEPPED.store(true, Ordering::Release);
                    }
                    PATCHING.store(false, Ordering::Release);
                    if !still {
                        return -1;
                    }
                    std::ptr::write_bytes(line as *mut u8, 0, 64);
                    step = len - 9;
                }
                _ => return 0,
            }
        }
        ConsoleOnly::Rdpru => {
            let mut v = 0i64;
            windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut v);
            let v = if ctx.Rcx as u32 <= 1 { v as u64 } else { 0 };
            ctx.Rax = v & 0xFFFF_FFFF;
            ctx.Rdx = v >> 32;
        }
        ConsoleOnly::Rdpid(r) => {
            let cpu = windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() as u64;
            let regs: [&mut u64; 16] = [
                &mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx, &mut ctx.Rsp, &mut ctx.Rbp, &mut ctx.Rsi, &mut ctx.Rdi,
                &mut ctx.R8, &mut ctx.R9, &mut ctx.R10, &mut ctx.R11, &mut ctx.R12, &mut ctx.R13, &mut ctx.R14, &mut ctx.R15,
            ];
            *regs[r as usize & 15] = cpu;
        }
        // the low quadword changes; the high one, undefined in AMD's manual, is zeroed – what a
        // Zen 5 does in all of 32 779 cases compared (Kalmarv on #209)
        ConsoleOnly::Extrq { dst, src, len, idx } => {
            let x = &mut ctx.Anonymous.FltSave.XmmRegisters;
            let (len, idx) = match src {
                Some(s) => {
                    let c = x[s as usize & 15].Low;
                    (c as u8, (c >> 8) as u8)
                }
                None => (len, idx),
            };
            let d = &mut x[dst as usize & 15];
            d.Low = crate::insn::extrq(d.Low, len, idx);
            d.High = 0;
        }
        ConsoleOnly::Insertq { dst, src, reg, len, idx } => {
            let x = &mut ctx.Anonymous.FltSave.XmmRegisters;
            let s = x[src as usize & 15];
            let (len, idx) = if reg { (s.High as u8, (s.High >> 8) as u8) } else { (len, idx) };
            let d = &mut x[dst as usize & 15];
            d.Low = crate::insn::insertq(d.Low, s.Low, len, idx);
            d.High = 0;
        }
    }
    ctx.Rip += step as u64;
    -1 // EXCEPTION_CONTINUE_EXECUTION
}

unsafe extern "system" fn cpp_exception_logger(info: *mut EXCEPTION_POINTERS) -> i32 {
    const CPP: i32 = 0xE06D_7363_u32 as i32;
    const THREAD_NAME: i32 = 0x406D_1388;
    if info.is_null() || (*info).ExceptionRecord.is_null() || (*info).ContextRecord.is_null() {
        return 0;
    }
    let rec = &*(*info).ExceptionRecord;
    // the debugger's thread-name exception (THREADNAME_INFO: 0x1000, name, thread id, flags):
    // the name goes to SetThreadDescription, where tools – and XCL's thread dump – see it
    if rec.ExceptionCode == THREAD_NAME && rec.NumberParameters >= 3 && rec.ExceptionInformation[0] == 0x1000 {
        let (name, tid) = (rec.ExceptionInformation[1], rec.ExceptionInformation[2] as u32);
        if name != 0 {
            let n: Vec<u16> = bounded_cstr(name, 256).encode_utf16().chain([0]).collect();
            if n.len() > 1 {
                name_thread(tid, &n);
            }
        }
        return 0;
    }
    if rec.ExceptionCode as u32 == ILLEGAL_INSTRUCTION {
        return emulate_console_only(&mut *(*info).ContextRecord);
    }
    // `XCL_TRACE_FAULTS=1`: access violations as they are raised (the first 32), before the
    // title's handlers – a title whose own crash filter ends the process leaves no other trace
    if rec.ExceptionCode as u32 == 0xC000_0005 && rec.NumberParameters >= 2 {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static N: AtomicUsize = AtomicUsize::new(0);
        if *ON.get_or_init(|| std::env::var_os("XCL_TRACE_FAULTS").is_some()) && N.fetch_add(1, Ordering::Relaxed) < 32 {
            let c = &*(*info).ContextRecord;
            let op = match rec.ExceptionInformation[0] {
                0 => "read",
                1 => "write",
                8 => "execute",
                _ => "?",
            };
            crate::xlog_warn!(
                "access violation ({op} at {:#x}) in {}; rax={:#x} rcx={:#x} rdx={:#x} r8={:#x}; on the stack: {}",
                rec.ExceptionInformation[1],
                modules::describe_address(rec.ExceptionAddress as usize),
                c.Rax,
                c.Rcx,
                c.Rdx,
                c.R8,
                stack_callers(c.Rsp as usize)
            );
        }
    }
    if rec.ExceptionCode != CPP || rec.NumberParameters < 4 {
        return 0;
    }
    // thrown by the title's code (its image holds the throw info), not by XCL's libraries
    if !crate::modules::mapped_modules().iter().any(|m| m.base == rec.ExceptionInformation[3]) {
        return 0;
    }
    static N: AtomicUsize = AtomicUsize::new(0);
    if N.fetch_add(1, Ordering::Relaxed) >= 16 {
        return 0;
    }
    let (object, throw_info, base) = (rec.ExceptionInformation[1], rec.ExceptionInformation[2], rec.ExceptionInformation[3]);
    let rd32 = |a: usize| if crate::gpu::shader::readable(a, 4) { (a as *const i32).read_unaligned() } else { 0 };
    // ThrowInfo { attributes, unwind, forward compat, catchable type array } (image-relative)
    let mut name = String::from("?");
    if throw_info != 0 && base != 0 {
        let cta = rd32(throw_info + 12);
        if cta > 0 {
            let first = rd32(base + cta as usize + 4);
            if first > 0 {
                let td = rd32(base + first as usize + 4);
                if td > 0 {
                    let p = base + td as usize + 16;
                    if crate::gpu::shader::readable(p, 1) {
                        name = bounded_cstr(p, 256);
                    }
                }
            }
        }
    }
    // std::exception { vfptr, const char* what, … } – for other thrown types the second word is
    // whatever the object holds: read as a string only where it points at readable memory
    let mut what = String::new();
    if object != 0 && crate::gpu::shader::readable(object + 8, 8) {
        let s = (object as *const usize).add(1).read_unaligned();
        if s != 0 {
            what = bounded_cstr(s, 200);
        }
    }
    let ctx = &*(*info).ContextRecord;
    crate::xlog_warn!("C++ exception {name} \"{what}\" thrown; on the stack: {}", stack_callers(ctx.Rsp as usize));
    0
}

/// The UCRT's invalid-parameter handler for the whole process (titles and their DLLs share the
/// host's ucrtbase.dll): without one a CRT function given a bad argument ends the process with
/// `__fastfail` (0xC0000409), which no exception filter sees – the log then just stops. With
/// it the call is logged with the code that made it; functions that can return an error then
/// return EINVAL, the `_noreturn` ones still end the process.
unsafe fn install_invalid_parameter_handler() {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    let h = GetModuleHandleA(b"ucrtbase.dll\0".as_ptr());
    if h.is_null() {
        return;
    }
    let Some(set) = GetProcAddress(h, b"_set_invalid_parameter_handler\0".as_ptr()) else { return };
    type Handler = unsafe extern "C" fn(*const u16, *const u16, *const u16, u32, usize);
    let set: unsafe extern "C" fn(Option<Handler>) -> Option<Handler> = std::mem::transmute(set);
    set(Some(invalid_parameter));
}

unsafe extern "C" fn invalid_parameter(_expr: *const u16, _function: *const u16, _file: *const u16, _line: u32, _reserved: usize) {
    static N: AtomicUsize = AtomicUsize::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 16 {
        let here = 0usize;
        let callers = stack_callers(&here as *const usize as usize);
        crate::xlog_warn!("CRT: invalid parameter (the CRT would end the process with 0xC0000409); called from: {callers}");
    }
}

/// Return addresses into loaded modules (not the system's D3D12 / ntdll / kernel ones) among
/// the first 512 stack slots from `rsp`: the calls that led to a crash (heuristic: values on
/// the stack that point into code).
unsafe fn stack_callers(rsp: usize) -> String {
    stack_callers_n(rsp, 6)
}

/// `stack_callers` with up to `max` callers.
unsafe fn stack_callers_n(rsp: usize, max: usize) -> String {
    let mut callers = Vec::new();
    for k in 0..512usize {
        let at = rsp + 8 * k;
        if !crate::gpu::shader::readable(at, 8) {
            break;
        }
        let d = modules::describe_address((at as *const usize).read_unaligned());
        if d.contains('+') && !d.starts_with("D3D12") && !d.starts_with("ntdll") && !d.starts_with("KERNEL") && !d.ends_with("+0x0") {
            callers.push(d);
            if callers.len() == max {
                break;
            }
        }
    }
    callers.join(", ")
}

#[link(name = "kernel32")]
extern "system" {
    fn GetThreadDescription(thread: *mut std::ffi::c_void, description: *mut *mut u16) -> i32;
    fn LocalFree(mem: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
}

/// A thread's description (SetThreadDescription – engines name their threads).
unsafe fn thread_name(h: *mut std::ffi::c_void) -> String {
    let mut p: *mut u16 = std::ptr::null_mut();
    if GetThreadDescription(h, &mut p) < 0 || p.is_null() {
        return String::new();
    }
    let n = (0..256).take_while(|&i| *p.add(i) != 0).count();
    let s = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
    LocalFree(p as *mut _);
    s
}

#[link(name = "kernel32")]
extern "system" {
    fn SetThreadDescription(thread: *mut std::ffi::c_void, description: *const u16) -> i32;
}

/// Thread `tid` (u32::MAX: the current one) is called `name` (UTF-16, terminated).
unsafe fn name_thread(tid: u32, name: &[u16]) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, OpenThread, THREAD_SET_LIMITED_INFORMATION};
    if tid == u32::MAX || tid == windows_sys::Win32::System::Threading::GetCurrentThreadId() {
        SetThreadDescription(GetCurrentThread(), name.as_ptr());
        return;
    }
    let h = OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, tid);
    if !h.is_null() {
        SetThreadDescription(h, name.as_ptr());
        CloseHandle(h);
    }
}

/// The return addresses of the frames from `ctx` on (its RIP first), unwound with the
/// functions' unwind data (registered for the title's images too); up to `n`.
unsafe fn unwind(ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, n: usize) -> Vec<usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER};
    let mut out = Vec::new();
    for _ in 0..n {
        let rip = ctx.Rip;
        if rip == 0 {
            break;
        }
        out.push(rip as usize);
        let mut base = 0u64;
        let f = RtlLookupFunctionEntry(rip, &mut base, std::ptr::null_mut());
        if f.is_null() {
            // a leaf function: the return address is at RSP
            if !crate::gpu::shader::readable(ctx.Rsp as usize, 8) {
                break;
            }
            ctx.Rip = (ctx.Rsp as *const u64).read_unaligned();
            ctx.Rsp += 8;
        } else {
            let mut data = std::ptr::null_mut();
            let mut frame = 0u64;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, rip, f, ctx, &mut data, &mut frame, std::ptr::null_mut());
        }
    }
    out
}

/// (diagnostic, `waitwatch`) Thread `tid` stopped for a moment: its RIP, RSP, the frames
/// unwound from there (after it runs again – the unwinder takes locks a stopped thread may
/// hold) and the module return addresses on its stack from RSP up (up to `n` each).
pub fn context_frames(tid: u32, n: usize) -> Option<(usize, usize, Vec<usize>, Vec<usize>)> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64};
    use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
    unsafe {
        let h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, tid);
        if h.is_null() {
            return None;
        }
        #[repr(align(16))]
        struct Aligned(CONTEXT);
        let mut c: Aligned = std::mem::zeroed();
        c.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
        let got = SuspendThread(h) != u32::MAX && {
            let ok = GetThreadContext(h, &mut c.0) != 0;
            ResumeThread(h);
            ok
        };
        CloseHandle(h);
        if !got {
            return None;
        }
        let (rip, rsp) = (c.0.Rip as usize, c.0.Rsp as usize);
        let mut scanned = Vec::new();
        for k in 0..4096usize {
            let at = rsp + 8 * k;
            if !crate::gpu::shader::readable(at, 8) {
                break;
            }
            let v = (at as *const usize).read_unaligned();
            if modules::image_base_for_addr(v).is_some() || modules::describe_address(v).contains('+') {
                if scanned.last() != Some(&v) {
                    scanned.push(v);
                }
                if scanned.len() == n {
                    break;
                }
            }
        }
        let frames = unwind(&mut c.0, n);
        Some((rip, rsp, frames, scanned))
    }
}

/// (diagnostic, `waitwatch`) Where thread `tid` is inside a system call, without stopping it:
/// Wine keeps the registers a thread entered its current (or last) system call with in a
/// syscall frame, `amd64_thread_data.syscall_frame` at TEB+0x328 (rax … r15 @0, rip @0x70,
/// rsp @0x88, rbp @0x98). A thread held in a wait stays in that call: its RIP and RSP there,
/// the frames unwound from them and the module return addresses on its stack (up to `n`), and
/// the thread's CPU time (ms) – unchanged between looks: it is held, not running.
pub fn syscall_frames(tid: u32, n: usize) -> Option<(usize, usize, Vec<usize>, Vec<usize>, u64)> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME};
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64};
    use windows_sys::Win32::System::Threading::{GetThreadTimes, OpenThread, THREAD_QUERY_INFORMATION};
    #[link(name = "ntdll")]
    extern "system" {
        fn NtQueryInformationThread(h: *mut c_void, class: u32, info: *mut c_void, len: u32, ret: *mut u32) -> i32;
    }
    unsafe {
        let h = OpenThread(THREAD_QUERY_INFORMATION, 0, tid);
        if h.is_null() {
            return None;
        }
        let mut tbi = [0usize; 6];
        let teb = if NtQueryInformationThread(h, 0, tbi.as_mut_ptr() as *mut c_void, 48, std::ptr::null_mut()) >= 0 { tbi[1] } else { 0 };
        let (mut c0, mut e0, mut k0, mut u0): (FILETIME, FILETIME, FILETIME, FILETIME) = (std::mem::zeroed(), std::mem::zeroed(), std::mem::zeroed(), std::mem::zeroed());
        let cpu_ms = if GetThreadTimes(h, &mut c0, &mut e0, &mut k0, &mut u0) != 0 {
            let t = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) / 10_000;
            t(k0) + t(u0)
        } else {
            0
        };
        CloseHandle(h);
        if teb == 0 || !crate::gpu::shader::readable(teb + 0x328, 8) {
            return None;
        }
        let frame = *((teb + 0x328) as *const usize);
        if frame == 0 || !crate::gpu::shader::readable(frame, 0xa8) {
            return None;
        }
        let r = |o: usize| *((frame + o) as *const u64);
        #[repr(align(16))]
        struct Aligned(CONTEXT);
        let mut c: Aligned = std::mem::zeroed();
        c.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
        c.0.Rax = r(0);
        c.0.Rbx = r(0x8);
        c.0.Rcx = r(0x10);
        c.0.Rdx = r(0x18);
        c.0.Rsi = r(0x20);
        c.0.Rdi = r(0x28);
        c.0.R8 = r(0x30);
        c.0.R9 = r(0x38);
        c.0.R10 = r(0x40);
        c.0.R11 = r(0x48);
        c.0.R12 = r(0x50);
        c.0.R13 = r(0x58);
        c.0.R14 = r(0x60);
        c.0.R15 = r(0x68);
        c.0.Rip = r(0x70);
        c.0.Rsp = r(0x88);
        c.0.Rbp = r(0x98);
        let (rip, rsp) = (c.0.Rip as usize, c.0.Rsp as usize);
        if rip == 0 || !crate::gpu::shader::readable(rsp, 8) {
            return None;
        }
        let mut scanned = Vec::new();
        for k in 0..4096usize {
            let at = rsp + 8 * k;
            if !crate::gpu::shader::readable(at, 8) {
                break;
            }
            let v = (at as *const usize).read_unaligned();
            if modules::image_base_for_addr(v).is_some() || modules::describe_address(v).contains('+') {
                if scanned.last() != Some(&v) {
                    scanned.push(v);
                }
                if scanned.len() == n {
                    break;
                }
            }
        }
        let frames = unwind(&mut c.0, n);
        Some((rip, rsp, frames, scanned, cpu_ms))
    }
}

/// Local diagnostic (stall hunting): every thread's RIP and the module return addresses found
/// by scanning 16 KiB of its stack, logged one line per thread. Unlike `dump_threads` it takes
/// no lock a stuck thread may hold: no unwinder (RtlLookupFunctionEntry), no loader
/// (GetModuleHandleEx) – module ranges come from XCL's mapped modules and the PEB loader list,
/// read without the loader lock before any thread is suspended.
pub fn dump_threads_raw(out: &mut std::fs::File) {
    use std::io::Write;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
    #[link(name = "ntdll")]
    extern "system" {
        fn NtQueryInformationThread(h: *mut c_void, class: u32, info: *mut c_void, len: u32, ret: *mut u32) -> i32;
    }
    unsafe {
        let t0 = crate::log::uptime();
        // module ranges, all lock-free: XCL's title modules (atomic range table) and the PEB list
        let mut ranges: Vec<(usize, usize, String)> = Vec::new();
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
                let size = *((e + 0x40) as *const u32) as usize;
                let len = (*((e + 0x58) as *const u16) / 2) as usize;
                let buf = *((e + 0x60) as *const usize) as *const u16;
                let name = if !buf.is_null() && len > 0 && len < 260 { String::from_utf16_lossy(std::slice::from_raw_parts(buf, len)).to_ascii_lowercase() } else { format!("{base:#x}") };
                if base != 0 && size != 0 {
                    ranges.push((base, size, name));
                }
                e = *(e as *const usize);
            }
        }
        let classify = |a: usize| -> Option<String> {
            if let Some(b) = modules::image_base_for_addr(a) {
                return Some(format!("title@{b:#x}+{:#x}", a - b));
            }
            ranges.iter().find(|r| a >= r.0 && a < r.0 + r.1).map(|r| format!("{}+{:#x}", r.2, a - r.0))
        };
        let _ = writeln!(out, "=== raw thread dump at {t0:.1} s ({} PEB modules) ===", ranges.len());
        let (pid, me) = (GetCurrentProcessId(), GetCurrentThreadId());
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            let _ = writeln!(out, "no snapshot");
            return;
        }
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut te) != 0;
        let mut stack = vec![0usize; 4096];
        while ok {
            if te.th32OwnerProcessID == pid && te.th32ThreadID != me {
                let h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, te.th32ThreadID);
                if !h.is_null() {
                    #[repr(align(16))]
                    struct Aligned(CONTEXT);
                    let mut c: Aligned = std::mem::zeroed();
                    c.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
                    let susp = SuspendThread(h);
                    let got = susp != u32::MAX && {
                        let ok = GetThreadContext(h, &mut c.0) != 0;
                        ResumeThread(h);
                        ok
                    };
                    // ThreadBasicInformation: TebBaseAddress at +8; NT_TIB StackBase at TEB+8
                    let mut tbi = [0usize; 6];
                    let teb = if NtQueryInformationThread(h, 0, tbi.as_mut_ptr() as *mut c_void, 48, std::ptr::null_mut()) >= 0 { tbi[1] } else { 0 };
                    let stack_base = if teb != 0 { *((teb + 8) as *const usize) } else { 0 };
                    if got {
                        let rsp = c.0.Rsp as usize;
                        let n = if stack_base > rsp { ((stack_base - rsp) / 8).min(stack.len()) } else { 0 };
                        if n > 0 {
                            std::ptr::copy_nonoverlapping(rsp as *const usize, stack.as_mut_ptr(), n);
                        }
                        let rip = classify(c.0.Rip as usize).unwrap_or_else(|| format!("{:#x}", c.0.Rip));
                        let mut hits: Vec<String> = Vec::new();
                        for &v in &stack[..n] {
                            if let Some(d) = classify(v) {
                                if hits.last() != Some(&d) {
                                    hits.push(d);
                                }
                                if hits.len() == 28 {
                                    break;
                                }
                            }
                        }
                        let _ = writeln!(out, "thread {} (suspend count {}) rip {} rsp {:#x} [{} qwords] | {}", te.th32ThreadID, susp, rip, rsp, n, hits.join(" < "));
                    } else {
                        let _ = writeln!(out, "thread {}: no context (suspend returned {:#x})", te.th32ThreadID, susp);
                    }
                    let _ = out.flush();
                    CloseHandle(h);
                }
            }
            ok = Thread32Next(snap, &mut te) != 0;
        }
        CloseHandle(snap);
        let _ = writeln!(out, "=== done ===");
        let _ = out.flush();
    }
}

/// `XCL_THREAD_DUMP_AT`: every other thread of the process stopped for a moment – where it is
/// (RIP) and the calls on its stack that lead there, in the log.
pub fn dump_threads() {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
    unsafe {
        let (pid, me) = (GetCurrentProcessId(), GetCurrentThreadId());
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return;
        }
        let mut lines = Vec::new();
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut te) != 0;
        while ok {
            if te.th32OwnerProcessID == pid && te.th32ThreadID != me {
                let h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, te.th32ThreadID);
                if !h.is_null() {
                    // CONTEXT must be 16-byte aligned
                    #[repr(align(16))]
                    struct Aligned(CONTEXT);
                    let mut c: Aligned = std::mem::zeroed();
                    c.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
                    // only the context is taken while the thread is suspended: the unwinding
                    // (RtlLookupFunctionEntry), the module lookup (loader lock), the name and the
                    // formatting (heap) take locks the suspended thread may hold (#106)
                    let got = SuspendThread(h) != u32::MAX && {
                        let ok = GetThreadContext(h, &mut c.0) != 0;
                        ResumeThread(h);
                        ok
                    };
                    if got {
                        let frames: Vec<String> = unwind(&mut c.0, 14).into_iter().map(modules::describe_address).collect();
                        lines.push(format!("thread {} '{}': {}", te.th32ThreadID, thread_name(h), frames.join(" < ")));
                    }
                    CloseHandle(h);
                }
            }
            ok = Thread32Next(snap, &mut te) != 0;
        }
        CloseHandle(snap);
        crate::xlog_info!("thread dump ({} threads):
{}", lines.len(), lines.join("
"));
        crate::log::flush();
    }
}

// ---------------------------------------------------------------------------------------
// write watchpoint (diagnostics): who overwrites a given 8 bytes
// ---------------------------------------------------------------------------------------

static WATCHED: AtomicUsize = AtomicUsize::new(0);
static WATCH_HITS: AtomicUsize = AtomicUsize::new(0);

/// the exception `watch_writes` raises: the handler arms the raising thread at once
const WATCH_ARM: u32 = 0xE0C1_A7E1;

unsafe extern "system" fn watch_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    const SINGLE_STEP: u32 = 0x8000_0004;
    let rec = &*(*info).ExceptionRecord;
    let ctx = &mut *(*info).ContextRecord;
    let addr = WATCHED.load(Ordering::Acquire);
    if rec.ExceptionCode as u32 == WATCH_ARM {
        ctx.Dr0 = addr as u64;
        // L0, RW0 = 01 (writes), LEN0 = 10 (8 bytes)
        ctx.Dr7 = (ctx.Dr7 & !0xF_0003) | 1 | (0b01 << 16) | (0b10 << 18);
        ctx.ContextFlags |= windows_sys::Win32::System::Diagnostics::Debug::CONTEXT_DEBUG_REGISTERS_AMD64;
        return -1;
    }
    if rec.ExceptionCode as u32 != SINGLE_STEP || addr == 0 || ctx.Dr6 & 1 == 0 {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    ctx.Dr6 = 0;
    if WATCH_HITS.fetch_add(1, Ordering::Relaxed) < 32 {
        let callers = stack_callers(ctx.Rsp as usize);
        crate::xlog_warn!(
            "watch: {:#x} now {:#x}, written by the instruction before {} (thread {}); on the stack: {}",
            addr,
            (addr as *const u64).read_volatile(),
            modules::describe_address(ctx.Rip as usize),
            windows_sys::Win32::System::Threading::GetCurrentThreadId(),
            callers
        );
    }
    -1 // EXCEPTION_CONTINUE_EXECUTION
}

/// Arm a hardware write watchpoint on the 8 bytes at `addr` in every thread of the process
/// (threads created later are armed as they appear, for a minute); each write is logged
/// with the writing code's address. `XCL_WATCH_DEVICE=1`: on the title's D3D12 device.
pub fn watch_writes(addr: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, GetThreadContext, SetThreadContext, CONTEXT, CONTEXT_DEBUG_REGISTERS_AMD64};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME};
    if WATCHED.swap(addr, Ordering::AcqRel) != 0 {
        return;
    }
    unsafe {
        AddVectoredExceptionHandler(1, Some(watch_handler));
        // the calling thread now (the others below, as the arming loop reaches them)
        windows_sys::Win32::System::Diagnostics::Debug::RaiseException(WATCH_ARM, 0, 0, std::ptr::null());
    }
    crate::xlog_warn!("watch: write watchpoint on {addr:#x}");
    std::thread::spawn(move || {
        let me = unsafe { GetCurrentThreadId() };
        let mut armed = std::collections::HashSet::new();
        let start = std::time::Instant::now();
        while start.elapsed().as_secs() < 60 {
            unsafe {
                let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
                if snap == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    continue;
                }
                let mut e: THREADENTRY32 = std::mem::zeroed();
                e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
                let mut ok = Thread32First(snap, &mut e) != 0;
                while ok {
                    if e.th32OwnerProcessID == GetCurrentProcessId() && e.th32ThreadID != me && armed.insert(e.th32ThreadID) {
                        let h = OpenThread(THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME, 0, e.th32ThreadID);
                        if !h.is_null() {
                            // CONTEXT must be 16-byte aligned
                            #[repr(align(16))]
                            struct Aligned(CONTEXT);
                            let mut c: Aligned = std::mem::zeroed();
                            c.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                            if SuspendThread(h) != u32::MAX {
                                if GetThreadContext(h, &mut c.0) != 0 {
                                    c.0.Dr0 = addr as u64;
                                    // L0, RW0 = 01 (writes), LEN0 = 10 (8 bytes)
                                    c.0.Dr7 = (c.0.Dr7 & !0xF_0003) | 1 | (0b01 << 16) | (0b10 << 18);
                                    SetThreadContext(h, &c.0);
                                }
                                ResumeThread(h);
                            } else {
                                armed.remove(&e.th32ThreadID);
                            }
                            windows_sys::Win32::Foundation::CloseHandle(h);
                        }
                    }
                    ok = Thread32Next(snap, &mut e) != 0;
                }
                windows_sys::Win32::Foundation::CloseHandle(snap);
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    });
}

// ---------------------------------------------------------------------------------------
// call probes (diagnostics): `XCL_PROBE=rva,…` – what the title's code at those addresses
// is called with
// ---------------------------------------------------------------------------------------

/// probed addresses (DR1..DR3; DR0 stays the write watchpoint's)
static PROBES: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static PROBE_HITS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
/// the last logged values of each probe (a hit that repeats them is only counted)
static PROBE_LAST: Mutex<[u64; 3]> = Mutex::new([0; 3]);
static PROBE_LINES: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

unsafe fn probe_bytes(at: u64, n: usize) -> Option<Vec<u8>> {
    (at > 0x10000 && crate::gpu::shader::readable(at as usize, n)).then(|| std::slice::from_raw_parts(at as *const u8, n).to_vec())
}

/// the exception `arm_current_thread` raises: the handler arms the raising thread
const PROBE_ARM: u32 = 0xE0C1_A7E0;

/// The probes in the calling thread at once (XCL's own short-lived threads that run title
/// callbacks end before the arming loop sees them).
pub fn arm_current_thread() {
    if PROBES[0].load(Ordering::Acquire) != 0 {
        unsafe { windows_sys::Win32::System::Diagnostics::Debug::RaiseException(PROBE_ARM, 0, 0, std::ptr::null()) };
    }
}

unsafe fn arm_context(c: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) {
    for k in 0..3 {
        let a = PROBES[k].load(Ordering::Acquire) as u64;
        if a == 0 {
            continue;
        }
        match k {
            0 => c.Dr1 = a,
            1 => c.Dr2 = a,
            _ => c.Dr3 = a,
        }
        // L(k+1) enabled; RW = 00 (execution), LEN = 00
        let i = k as u32 + 1;
        c.Dr7 = (c.Dr7 & !(0xF_u64 << (16 + 4 * i)) & !(3_u64 << (2 * i))) | (1 << (2 * i));
    }
}

unsafe extern "system" fn probe_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    const SINGLE_STEP: u32 = 0x8000_0004;
    let rec = &*(*info).ExceptionRecord;
    let ctx = &mut *(*info).ContextRecord;
    if rec.ExceptionCode as u32 == PROBE_ARM {
        arm_context(ctx);
        ctx.ContextFlags |= windows_sys::Win32::System::Diagnostics::Debug::CONTEXT_DEBUG_REGISTERS_AMD64;
        return -1;
    }
    if rec.ExceptionCode as u32 != SINGLE_STEP {
        return 0;
    }
    let Some(k) = (0..3).find(|&k| ctx.Dr6 & (2 << k) != 0 && PROBES[k].load(Ordering::Relaxed) == ctx.Rip as usize) else { return 0 };
    ctx.Dr6 = 0;
    // resume flag: the instruction runs without breaking again
    ctx.EFlags |= 0x1_0000;
    let n = PROBE_HITS[k].fetch_add(1, Ordering::Relaxed) + 1;
    // at a function's entry: arguments 5 and 6 above the return address and the home area
    let stack = |i: u64| probe_bytes(ctx.Rsp + 8 * i, 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()));
    let (s5, s6) = (stack(5), stack(6));
    let at_r8 = probe_bytes(ctx.R8, 24);
    let at_rcx = probe_bytes(ctx.Rcx, 48);
    // values that tell calls apart (pointers left out: they differ per call)
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&(ctx.Rax as u32, ctx.Rdx as u32 & 0xFF, ctx.R9 as u32, s5 as u8, s6 as u8, &at_r8, &at_rcx), &mut h);
    let key = std::hash::Hasher::finish(&h);
    let new = {
        let mut g = PROBE_LAST.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut g[k], key) != key
    };
    if (new || n.is_power_of_two()) && PROBE_LINES[k].fetch_add(1, Ordering::Relaxed) < 200 {
        crate::xlog_info!(
            "probe {}: hit #{n} (thread {}): rcx {:#x} rdx {:#x} r8 {:#x} r9 {:#x} rax {:#x}, stack args 5/6 {s5:#x} {s6:#x}; at r8 {:x?}; at rcx {:x?}; from {}",
            modules::describe_address(ctx.Rip as usize),
            windows_sys::Win32::System::Threading::GetCurrentThreadId(),
            ctx.Rcx,
            ctx.Rdx,
            ctx.R8,
            ctx.R9,
            ctx.Rax,
            at_r8,
            at_rcx,
            modules::describe_address(stack(0) as usize)
        );
    }
    -1
}

/// `XCL_PROBE=rva,…` (hex, up to three, in the title's exe): hardware breakpoints on those
/// instructions in every thread; each hit with new argument values is logged (registers,
/// stack arguments 5 and 6, the bytes at rcx and r8) and the title goes on – which of the
/// title's code runs, with what, without changing it.
pub fn start_probes() {
    // `XCL_WATCH=rva` (hex, in the title's exe): every write to those 8 bytes is logged with
    // the writing code (`watch_writes`) – who fills a field the title later trips over
    if let Some(rva) = std::env::var("XCL_WATCH").ok().and_then(|v| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()) {
        let _ = std::thread::Builder::new().name("xcl-watch".into()).spawn(move || loop {
            if let Some(m) = modules::main_module() {
                watch_writes(m.base + rva);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        });
    }
    let rvas: Vec<usize> = std::env::var("XCL_PROBE").unwrap_or_default().split(',').filter_map(|v| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).take(3).collect();
    if rvas.is_empty() {
        return;
    }
    use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, GetThreadContext, SetThreadContext, CONTEXT, CONTEXT_DEBUG_REGISTERS_AMD64};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME};
    unsafe {
        AddVectoredExceptionHandler(1, Some(probe_handler));
    }
    let _ = std::thread::Builder::new().name("xcl-probe".into()).spawn(move || {
        let base = loop {
            if let Some(m) = modules::main_module() {
                break m.base;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        for (k, rva) in rvas.iter().enumerate() {
            PROBES[k].store(base + rva, Ordering::Release);
            crate::xlog_info!("probe: {}", modules::describe_address(base + rva));
        }
        let me = unsafe { GetCurrentThreadId() };
        let mut armed = std::collections::HashSet::new();
        loop {
            unsafe {
                let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
                if snap == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    continue;
                }
                let mut e: THREADENTRY32 = std::mem::zeroed();
                e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
                let mut ok = Thread32First(snap, &mut e) != 0;
                while ok {
                    if e.th32OwnerProcessID == GetCurrentProcessId() && e.th32ThreadID != me && armed.insert(e.th32ThreadID) {
                        let h = OpenThread(THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME, 0, e.th32ThreadID);
                        if !h.is_null() {
                            #[repr(align(16))]
                            struct Aligned(CONTEXT);
                            let mut c: Aligned = std::mem::zeroed();
                            c.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                            if SuspendThread(h) != u32::MAX {
                                if GetThreadContext(h, &mut c.0) != 0 {
                                    arm_context(&mut c.0);
                                    SetThreadContext(h, &c.0);
                                }
                                ResumeThread(h);
                            } else {
                                armed.remove(&e.th32ThreadID);
                            }
                            windows_sys::Win32::Foundation::CloseHandle(h);
                        }
                    }
                    ok = Thread32Next(snap, &mut e) != 0;
                }
                windows_sys::Win32::Foundation::CloseHandle(snap);
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MONITORX / MWAITX replaced in place: the instruction across an 8-byte boundary (GTA VI's
    /// MONITORX at +7 of its block) becomes the 3-byte NOP, its neighbours kept; a second try
    /// finds the new bytes and leaves them; one past its 16-byte block is not touched.
    /// A crash's memory: the qwords around what a register points at, and one step further,
    /// labelled from the register (one not 8-aligned too); near the end of what is readable as
    /// many qwords as are; nothing for what is not readable; a context with registers of every
    /// kind gone through without a fault.
    #[test]
    fn crash_memory_reads_what_registers_point_at_and_one_step_further() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        unsafe {
            let inner: Box<[u64; 16]> = Box::new(std::array::from_fn(|k| 0x1111_0000 + k as u64));
            let inner_at = inner.as_ptr() as u64;
            let mut outer: Box<[u64; 16]> = Box::new([0; 16]);
            // the qword a register 3 bytes into outer[8] points into, and two further on
            outer[8] = inner_at;
            outer[10] = inner_at + 0x40;
            let p = outer.as_ptr() as usize + 8 * 8 + 3;
            let (line, after) = crash_memory_line("test", p).expect("readable");
            assert!(line.contains(&format!("[{inner_at:#018x}]")), "{line}");
            assert_eq!((after[0], after[2]), (inner_at, inner_at + 0x40));
            assert!(crash_memory_line("test", 0x10).is_none());
            assert!(crash_memory_line("test", 0xDEAD_0000_0000).is_none());
            assert_eq!(step_label("rsi", p, 0), "[rsi-0x3] ->");
            assert_eq!(step_label("rsi", p, 2), "[rsi+0xd] ->");
            assert_eq!(step_label("rbx", 0x1000, 1), "[rbx+0x8] ->");
            // the last 16 bytes of a region whose next page is reserved only: 2 qwords
            let r = VirtualAlloc(std::ptr::null(), 0x2_0000, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert!(r != 0 && !VirtualAlloc(r as *const _, 0x1_0000, MEM_COMMIT, PAGE_READWRITE).is_null());
            *((r + 0x1_0000 - 16) as *mut u64) = 0x5151;
            let (line, after) = crash_memory_line("end", r + 0x1_0000 - 16).expect("the last qwords are readable");
            assert_eq!(after, [0x5151, 0], "{line}");
            let mut c: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
            c.Rsi = p as u64;
            c.Rax = 0xDEAD_0000_0000;
            c.Rbx = 1;
            c.Rcx = u64::MAX;
            c.Rdx = (r + 0x1_0000 - 8) as u64;
            c.Rsp = &c as *const _ as u64;
            let mut lines = Vec::new();
            crash_memory(&c, &mut |l| lines.push(l));
            VirtualFree(r as *mut _, 0, MEM_RELEASE);
            let has = |s: &str| lines.iter().any(|l| l.contains(s));
            assert!(has(&format!("crash memory: rsi {p:#x}")), "{lines:#?}");
            assert!(has(&format!("crash memory: [rsi-0x3] -> {inner_at:#x}")), "{lines:#?}");
            assert!(has(&format!("crash memory: [rsi+0xd] -> {:#x}", inner_at + 0x40)), "{lines:#?}");
            assert!(has(&format!("crash memory: rdx {:#x}", r + 0x1_0000 - 8)), "{lines:#?}");
            assert!(!has("crash memory: rax") && !has("crash memory: rbx") && !has("crash memory: rcx"), "{lines:#?}");
        }
    }

    /// A crash report's wait for a lock (`try_lock_within`), on mutexes of the test's own (the
    /// report's own wait is spent once a process): a free lock is taken with the wait spent – each
    /// is looked at once; one another thread holds is given up when all of the wait is spent; one
    /// this thread holds itself (a fault inside the kernel's page map) is given up too, no deadlock.
    #[test]
    fn a_lock_is_tried_within_the_wait_left() {
        let free = Mutex::new(1u32);
        assert!(try_lock_within(&free, &AtomicU32::new(0)).is_some(), "a spent wait still looks once");
        let held = std::sync::Arc::new(Mutex::new(2u32));
        let (taken, is_taken) = std::sync::mpsc::channel();
        let (go, gone) = std::sync::mpsc::channel::<()>();
        let helper = {
            let held = std::sync::Arc::clone(&held);
            std::thread::spawn(move || {
                let _g = held.lock().unwrap_or_else(|e| e.into_inner());
                let _ = taken.send(());
                let _ = gone.recv_timeout(std::time::Duration::from_secs(2));
            })
        };
        let _ = is_taken.recv();
        let left = AtomicU32::new(20);
        let busy = try_lock_within(&held, &left).is_none();
        // (the helper lets go before anything is asserted)
        drop(go);
        let _ = helper.join();
        assert!(busy, "a lock another thread holds is given up");
        assert_eq!(left.load(Ordering::Relaxed), 0, "once all of the wait is spent");
        assert!(try_lock_within(&held, &AtomicU32::new(0)).is_some(), "let go: taken at its one look");
        let _mine = free.lock().unwrap();
        assert!(try_lock_within(&free, &AtomicU32::new(5)).is_none(), "held by this thread: given up, no deadlock");
    }

    #[test]
    fn monitorx_and_mwaitx_are_replaced_in_place() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ};
        unsafe {
            let code = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(code, 0);
            std::ptr::write_bytes(code as *mut u8, 0xCC, 0x40);
            std::ptr::copy_nonoverlapping([0x0F, 0x01, 0xFA].as_ptr(), (code + 7) as *mut u8, 3);
            std::ptr::copy_nonoverlapping([0x0F, 0x01, 0xFB].as_ptr(), (code + 0x10) as *mut u8, 3);
            std::ptr::copy_nonoverlapping([0x0F, 0x01, 0xFB].as_ptr(), (code + 0x2E) as *mut u8, 3);
            let mut old = 0u32;
            windows_sys::Win32::System::Memory::VirtualProtect(code as *const _, 0x1000, PAGE_EXECUTE_READ, &mut old);
            assert!(patch_in_place(code + 7, &[0x0F, 0x01, 0xFA], &[0x0F, 0x1F, 0x00]));
            assert!(patch_in_place(code + 0x10, &[0x0F, 0x01, 0xFB], &[0xF3, 0x90, 0x90]));
            assert!(!patch_in_place(code + 7, &[0x0F, 0x01, 0xFA], &[0x0F, 0x1F, 0x00]), "already replaced");
            assert!(!patch_in_place(code + 0x2E, &[0x0F, 0x01, 0xFB], &[0xF3, 0x90, 0x90]), "across its 16-byte block");
            let b = std::slice::from_raw_parts(code as *const u8, 0x40);
            assert_eq!(b[..7], [0xCC; 7]);
            assert_eq!(b[7..10], [0x0F, 0x1F, 0x00]);
            assert_eq!(b[10..16], [0xCC; 6]);
            assert_eq!(b[0x10..0x13], [0xF3, 0x90, 0x90]);
            assert_eq!(b[0x2E..0x31], [0x0F, 0x01, 0xFB]);
            VirtualFree(code as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn bounded_cstr_stops_at_nul_limit_and_unreadable_memory() {
        unsafe {
            let s = b"hello\0tail";
            assert_eq!(bounded_cstr(s.as_ptr() as usize, 64), "hello");
            assert_eq!(bounded_cstr(s.as_ptr() as usize, 3), "hel");
            assert_eq!(bounded_cstr(0, 64), "");
            // a string running to the end of a page followed by an unmapped one
            use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
            let p = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            assert_ne!(VirtualAlloc(p as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
            std::ptr::write_bytes(p as *mut u8, b'x', 0x1000);
            assert_eq!(bounded_cstr(p + 0x1000 - 4, 64), "xxxx");
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn finds_both_cookie_checks() {
        let pc = [0x48, 0x3B, 0x0D, 1, 2, 3, 4, 0x75, 0x10, 0x48, 0xC1, 0xC1, 0x10, 0x66, 0xF7, 0xC1, 0xFF, 0xFF, 0x75, 0x01, 0xC3, 0x48, 0xC1, 0xC9, 0x10, 0xE9, 0, 0, 0, 0, 0xCC];
        assert_eq!(find_gs_check(&pc), Some(25));
        let console: Vec<u8> = [0xCC, 0x48, 0x3B, 0x0D, 0x99, 0x7E, 0x54, 0x00, 0xF2, 0x75, 0x12, 0x48, 0xC1, 0xC1, 0x10, 0x66, 0xF7, 0xC1, 0xFF, 0xFF, 0xF2, 0x75, 0x02, 0xF2, 0xC3, 0x48, 0xC1, 0xC9, 0x10, 0xE9, 0x4F, 0x06, 0, 0, 0xCC].to_vec();
        assert_eq!(find_gs_check(&console), Some(29));
        assert_eq!(find_gs_check(&[0x48; 64]), None);
    }

    /// `67 0F 01 FC`: CLZERO at EAX. rax's upper half set, and memory mapped at both the 64- and
    /// the 32-bit address: only the 32-bit one's line is zeroed.
    #[test]
    fn clzero_with_an_address_size_prefix_zeroes_at_eax() {
        use std::sync::{atomic::AtomicBool, Arc};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
        let alloc = |at: usize| unsafe { VirtualAlloc(at as *const _, 0x1_0000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize };
        let low = (1..64).map(|n| alloc(n << 26)).find(|&p| p != 0).expect("a buffer below 4 GiB");
        let high = (1..256).map(|n| alloc(low + (n << 32))).find(|&p| p != 0).expect("a buffer at low + n << 32");
        let code = alloc(0);
        modules::register_mapped(Arc::new(modules::MappedModule {
            name: "clzero_a32.exe".into(), path: "clzero_a32.exe".into(), base: code, size: 0x1_0000, entry_rva: 0, is_dll: false,
            exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
            initialized: AtomicBool::new(true), stack_reserve: 0,
        }));
        // alone, and as the first of a loop to rdx (add rax, 0x40; cmp rax, rdx; jb back to the 0F)
        for bytes in [&[0x67u8, 0x0F, 0x01, 0xFC][..], &[0x67, 0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4]] {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), code as *mut u8, bytes.len());
                std::ptr::write_bytes(low as *mut u8, 0xA5, 0x100);
                std::ptr::write_bytes(high as *mut u8, 0xA5, 0x100);
                let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
                (ctx.Rip, ctx.Rax, ctx.Rdx) = (code as u64, (high + 0x47) as u64, (high + 0x100) as u64);
                assert_eq!(emulate_console_only(&mut ctx), -1);
                assert_eq!(ctx.Rip, code as u64 + 4);
                let (l, h) = (std::slice::from_raw_parts(low as *const u8, 0x100), std::slice::from_raw_parts(high as *const u8, 0x100));
                assert!(l[0x40..0x80].iter().all(|&b| b == 0) && l[..0x40].iter().chain(&l[0x80..]).all(|&b| b == 0xA5), "the line at EAX");
                assert!(h.iter().all(|&b| b == 0xA5), "nothing at RAX");
            }
        }
        modules::unregister_mapped(code);
    }

    #[test]
    fn cmp_eflags_matches_x86_64_sub_flags() {
        // equal: ZF=1, PF=1 (0 has even parity), CF=AF=SF=OF=0; IF (0x200) preserved
        assert_eq!(cmp_eflags(0x202 | 0x891, 0x100, 0x100), 0x202 | 0x040 | 0x004);
        // 0xD0 - 0xC0 = 0x10 (1 one-bit -> PF=0): all arithmetic flags 0
        assert_eq!(cmp_eflags(0x202 | 0x8D5, 0xD0, 0xC0), 0x202);
        // unsigned borrow + AF + SF: 0x00 - 0x01 = -1 (0xFF has 8 one-bits -> PF=1)
        assert_eq!(cmp_eflags(0x202, 0, 1), 0x202 | 0x001 | 0x004 | 0x010 | 0x080);
        // signed overflow: i64::MIN - 1 = i64::MAX (0xFF -> PF=1, AF=1, OF=1, CF=0, SF=0)
        assert_eq!(cmp_eflags(0x202, 0x8000_0000_0000_0000, 1), 0x202 | 0x004 | 0x010 | 0x800);
    }

    #[test]
    fn clzero_loop_aligns_updates_flags_and_falls_back_when_end_le_start() {
        use std::sync::{atomic::AtomicBool, Arc};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize };
        let (buf, code) = (alloc(), alloc());
        assert_ne!(buf, 0);
        assert_ne!(code, 0);
        modules::register_mapped(Arc::new(modules::MappedModule {
            name: "clzero_loop_test.exe".into(), path: "clzero_loop_test.exe".into(), base: code, size: 0x1000, entry_rva: 0, is_dll: false,
            exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
            initialized: AtomicBool::new(true), stack_reserve: 0,
        }));
        // clzero; add rax, 0x40; cmp rax, rdx; jb -12
        let loop_bytes: [u8; 12] = [0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4];
        unsafe {
            std::ptr::copy_nonoverlapping(loop_bytes.as_ptr(), code as *mut u8, loop_bytes.len());

            // 1) Aligned exact multiple: [0x40..0x100), Rax -> 0x100, ZF=1, CF=0
            std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x140);
            let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
            (ctx.Rip, ctx.Rax, ctx.Rdx, ctx.EFlags) = (code as u64, (buf + 0x40) as u64, (buf + 0x100) as u64, 0x202 | 0x001);
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip, code as u64 + 12);
            assert_eq!(ctx.Rax, (buf + 0x100) as u64);
            assert_eq!(ctx.EFlags, 0x202 | 0x040 | 0x004);
            let s = std::slice::from_raw_parts(buf as *const u8, 0x140);
            assert!(s[..0x40].iter().all(|&b| b == 0xA5));
            assert!(s[0x40..0x100].iter().all(|&b| b == 0));
            assert!(s[0x100..0x140].iter().all(|&b| b == 0xA5));

            // 2) Unaligned start + non-64B-multiple length: start = +0x50, end = +0xC0 -> 2 cache lines [0x40..0xC0), Rax -> +0xD0, ZF=0, CF=0
            std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x140);
            ctx = std::mem::zeroed();
            (ctx.Rip, ctx.Rax, ctx.Rdx, ctx.EFlags) = (code as u64, (buf + 0x50) as u64, (buf + 0xC0) as u64, 0x202 | 0x041);
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip, code as u64 + 12);
            assert_eq!(ctx.Rax, (buf + 0xD0) as u64);
            assert_eq!(ctx.EFlags, 0x202);
            let s = std::slice::from_raw_parts(buf as *const u8, 0x140);
            assert!(s[..0x40].iter().all(|&b| b == 0xA5));
            assert!(s[0x40..0xC0].iter().all(|&b| b == 0));
            assert!(s[0xC0..0x140].iter().all(|&b| b == 0xA5));

            // 3) end <= start: the do-while loop zeroes the single first line [0x40..0x80) and
            // leaves – the whole loop is stepped, RAX one line on, the flags of its compare
            for end in [buf + 0x40, buf] {
                std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x140);
                ctx = std::mem::zeroed();
                (ctx.Rip, ctx.Rax, ctx.Rdx, ctx.EFlags) = (code as u64, (buf + 0x53) as u64, end as u64, 0x202);
                assert_eq!(emulate_console_only(&mut ctx), -1);
                assert_eq!(ctx.Rip, code as u64 + 12);
                assert_eq!(ctx.Rax, (buf + 0x93) as u64);
                assert_eq!(ctx.EFlags, cmp_eflags(0x202, (buf + 0x93) as u64, end as u64));
                let s = std::slice::from_raw_parts(buf as *const u8, 0x140);
                assert!(s[..0x40].iter().all(|&b| b == 0xA5));
                assert!(s[0x40..0x80].iter().all(|&b| b == 0));
                assert!(s[0x80..0x140].iter().all(|&b| b == 0xA5));
            }
        }
        modules::unregister_mapped(code);
        unsafe {
            VirtualFree(buf as *mut _, 0, MEM_RELEASE);
            VirtualFree(code as *mut _, 0, MEM_RELEASE);
        }
    }

    /// The code bytes of an instruction that raised an exception: its own page without asking,
    /// the next page only as far as it is there – and an instruction that ends its page, with
    /// nothing mapped after it, is still emulated.
    #[test]
    fn code_bytes_on_the_instructions_page_are_not_asked_about() {
        use std::sync::{atomic::AtomicBool, Arc};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        unsafe {
            let code = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            let buf = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert!(code != 0 && buf != 0);
            // 16 bytes or more left on the page; fewer, with the next page there
            assert_eq!(code_bytes_at(code + 0x100, 16), 16);
            assert_eq!(code_bytes_at(code + 0xFF0, 16), 16);
            assert_eq!(code_bytes_at(code + 0xFFD, 16), 16);
            // … and with the next page not there: what is left of this one
            assert_ne!(VirtualFree((code + 0x1000) as *mut _, 0x1000, MEM_DECOMMIT), 0);
            assert_eq!(code_bytes_at(code + 0xFFD, 16), 3);
            assert_eq!(code_bytes_at(code + 0xFFF, 16), 1);
            assert_eq!(code_bytes_at(code + 0x800, 16), 16);

            // clzero in the last three bytes of the page
            modules::register_mapped(Arc::new(modules::MappedModule {
                name: "page_end.exe".into(), path: "page_end.exe".into(), base: code, size: 0x2000, entry_rva: 0, is_dll: false,
                exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
                initialized: AtomicBool::new(true), stack_reserve: 0,
            }));
            std::ptr::copy_nonoverlapping([0x0Fu8, 0x01, 0xFC].as_ptr(), (code + 0xFFD) as *mut u8, 3);
            std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x100);
            let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
            (ctx.Rip, ctx.Rax) = ((code + 0xFFD) as u64, (buf + 0x47) as u64);
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip as usize, code + 0x1000);
            let b = std::slice::from_raw_parts(buf as *const u8, 0x100);
            assert!(b[0x40..0x80].iter().all(|&x| x == 0) && b[..0x40].iter().chain(&b[0x80..]).all(|&x| x == 0xA5));
            modules::unregister_mapped(code);
            VirtualFree(code as *mut _, 0, MEM_RELEASE);
            VirtualFree(buf as *mut _, 0, MEM_RELEASE);
        }
    }

    /// The shapes of GTA VI 1.0.2.1's report hooks and stall watchdog where the resume rule looks
    /// (a scan of the title's code finds seven `mov dword ptr [0], imm32`: these five hooks' and the
    /// watchdog's two). Synthetic: each sequence holds, at its place, every byte
    /// `title_watchdog_resume` reads and every instruction the real-fault test runs
    /// (`title_watchdog_resumes_real_faults_through_the_exception_handler`) as the title has them,
    /// and `int3` everywhere else. `n` bytes: `parts` at their offsets, `int3` elsewhere.
    const fn shape<const N: usize>(parts: &[(usize, &[u8])]) -> [u8; N] {
        let mut out = [0xCC; N];
        let mut i = 0;
        while i < parts.len() {
            let (at, bytes) = parts[i];
            let mut k = 0;
            while k < bytes.len() {
                out[at + k] = bytes[k];
                k += 1;
            }
            i += 1;
        }
        out
    }
    /// The report hook 0x4d8bd421 (render sync), the only one with a frame: `sub rsp, 0x48` … its
    /// store at +0x63, `add rsp, 0x48; ret`.
    const HOOK_4D8BD421: [u8; 0x74] = shape(&[
        (0x00, &[0x48, 0x83, 0xEC, 0x48]),                                  // sub rsp, 0x48
        (0x63, &[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D]),     // mov dword ptr [0], 0x4d8bd421
        (0x6E, &[0x48, 0x83, 0xC4, 0x48, 0xC3]),                            // add rsp, 0x48; ret
    ]);
    /// … the four leaf hooks: the store, `ret`, the padding after it
    const LEAF_HOOKS: [[u8; 16]; 4] = [
        [0xC7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x4B, 0xE9, 0xF1, 0x2E, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC],
        [0xC7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0xE1, 0x5E, 0x79, 0x4D, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC],
        [0xC7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x78, 0xE7, 0x0E, 0xB9, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC],
        [0xC7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x88, 0x30, 0x28, 0x18, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC],
    ];
    /// … the watchdog's first loop from its heartbeat check (`mov r15, [heartbeat]`) past its own
    /// store (+0x42, right after the hook's `call rax`) and the `int3` after it
    const WATCHDOG_1: [u8; 0x4E] = shape(&[
        (0x00, &[0x4C, 0x8B, 0x3D, 0, 0, 0, 0]),                            // mov r15, [rip+disp32]: the heartbeat
        (0x07, &[0x49, 0x89, 0xF6, 0xBD, 0x1E, 0, 0, 0]),                    // mov r14, rsi; mov ebp, 0x1e
        (0x0F, &[0x48, 0x8D, 0x74, 0x24, 0x28]),                            // lea rsi, [rsp+0x28]
        (0x14, &[0xE9, 0, 0, 0, 0]),                                        // jmp rel32: the loop's top
        (0x19, &[0x49, 0x89, 0xF6, 0x89, 0xEB]),                            // mov r14, rsi; mov ebx, ebp
        (0x40, &[0xFF, 0xD0]),                                              // call rax: the hook
        (0x42, &[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0, 0, 0, 0]),                // mov dword ptr [0], 0
    ]);
    /// … its second loop from its heartbeat check past its own store (+0x49, right after the
    /// hook's `call rax`) and the `xor eax, eax; int3` after it
    const WATCHDOG_2: [u8; 0x57] = shape(&[
        (0x00, &[0x4C, 0x8B, 0x3D, 0, 0, 0, 0]),                            // mov r15, [rip+disp32]: the heartbeat
        (0x07, &[0xBD, 0x1E, 0, 0, 0]),                                     // mov ebp, 0x1e
        (0x0C, &[0xE9, 0, 0, 0, 0]),                                        // jmp rel32: the loop's top
        (0x47, &[0xFF, 0xD0]),                                              // call rax: the hook
        (0x49, &[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0, 0, 0, 0]),                // mov dword ptr [0], 0
        (0x54, &[0x31, 0xC0]),                                              // xor eax, eax
    ]);

    /// Two pages registered as an image (`modules`) while the value lives – what
    /// `title_watchdog_resume` takes the title's image to be.
    struct TestImage {
        base: usize,
    }

    impl TestImage {
        unsafe fn new(name: &str) -> TestImage {
            use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
            let base = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(base, 0);
            modules::register_mapped(std::sync::Arc::new(modules::MappedModule {
                name: name.into(), path: name.into(), base, size: 0x2000, entry_rva: 0, is_dll: false,
                exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: Default::default(),
                initialized: std::sync::atomic::AtomicBool::new(true), stack_reserve: 0,
            }));
            TestImage { base }
        }

        /// `bytes` at `offset` into the image: their address
        unsafe fn put(&self, offset: usize, bytes: &[u8]) -> usize {
            assert!(offset + bytes.len() <= 0x2000);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.base + offset) as *mut u8, bytes.len());
            self.base + offset
        }
    }

    impl Drop for TestImage {
        fn drop(&mut self) {
            modules::unregister_mapped(self.base);
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(self.base as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
        }
    }

    /// a context at `rip` with its stack at `rsp`, rsi and r14 told apart, rbx and rdi set – and
    /// every other byte of it told apart too, so that a resume writing any field shows
    /// (`ctx_differs`)
    fn watchdog_ctx(rip: usize, rsp: usize) -> windows_sys::Win32::System::Diagnostics::Debug::CONTEXT {
        let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = unsafe { std::mem::zeroed() };
        let bytes = unsafe { std::slice::from_raw_parts_mut(&mut ctx as *mut _ as *mut u8, std::mem::size_of_val(&ctx)) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        (ctx.Rip, ctx.Rsp, ctx.Rsi, ctx.R14, ctx.Rbx, ctx.Rdi) = (rip as u64, rsp as u64, 0x5151, 0x1414, 0xB0B0, 0xD1D1);
        ctx
    }

    /// Where `a` differs from `b`: the offsets in CONTEXT of the 8-byte words not the same (none:
    /// every byte is) – Rip is at 0xf8, Rsi at 0xa8, Rsp at 0x98.
    fn ctx_differs(a: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, b: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> Vec<usize> {
        let bytes = |c: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT| unsafe { std::slice::from_raw_parts(c as *const _ as *const u8, std::mem::size_of_val(c)).to_vec() };
        let (a, b) = (bytes(a), bytes(b));
        a.chunks(8).zip(b.chunks(8)).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| 8 * i).collect()
    }

    /// GTA VI's stall watchdog on the shapes its binary has: each of its five report hooks – four
    /// ending `ret`, 0x4d8bd421 `add rsp, 0x48; ret`, its return address 0x48 bytes up – called by
    /// either loop's `call rax` is resumed at its epilogue: of its whole context (every byte) only
    /// Rip changes, to the store + 11, and the resume is counted on this thread
    /// (`WATCHDOG_RESUMED`). The watchdog's own store that epilogue returns to is resumed at that
    /// loop's heartbeat check: in the first loop only Rip and Rsi change (rsi = r14, its countdown's
    /// QPC pointer), in the second only Rip; counted too. (The lines the resumes write:
    /// `title_watchdog_lines_wait_a_few_ms_for_a_busy_log` – their numbers are shared with the
    /// other tests' threads.)
    #[test]
    fn title_watchdog_resumes_each_report_hook_and_then_the_watchdog_on_the_binarys_shapes() {
        unsafe {
            let image = TestImage::new("watchdog_hooks.exe");
            // the shapes: the stores at their places
            assert_eq!(HOOK_4D8BD421[0x63..0x74], [0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D, 0x48, 0x83, 0xC4, 0x48, 0xC3, 0xCC]);
            assert_eq!(WATCHDOG_1[0x40..0x4E], [0xFF, 0xD0, 0xC7, 0x04, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0xCC]);
            assert_eq!(WATCHDOG_2[0x47..0x57], [0xFF, 0xD0, 0xC7, 0x04, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0x31, 0xC0, 0xCC]);
            // (the loop's heartbeat check, its store's offset from there, the first loop)
            let loops = [(image.put(0x100, &WATCHDOG_1), 0x42usize, true), (image.put(0x200, &WATCHDOG_2), 0x49usize, false)];
            // (the hook's store, its frame, its imm32)
            let mut hooks = vec![(image.put(0x400, &HOOK_4D8BD421) + 0x63, 0x48usize, 0x4d8b_d421u32)];
            for (k, bytes) in LEAF_HOOKS.iter().enumerate() {
                hooks.push((image.put(0x500 + 0x20 * k, bytes), 0, u32::from_le_bytes(bytes[7..11].try_into().unwrap())));
            }
            assert_eq!(hooks.iter().map(|h| h.2).collect::<Vec<_>>(), [0x4d8b_d421, 0x2ef1_e94b, 0x4d79_5ee1, 0xb90e_e778, 0x1828_3088]);
            for &(store, frame, imm) in &hooks {
                for &(check, store_at, first) in &loops {
                    let ret = check + store_at;
                    // the return address above the hook's frame; below it, a pointer into the hook
                    // (a resume that read it would not find the watchdog's call there)
                    let mut stack = Box::new([store - 0x20; 32]);
                    stack[frame / 8] = ret;
                    let rsp = stack.as_ptr() as usize;
                    let mut ctx = watchdog_ctx(store, rsp);
                    let mut want = ctx;
                    want.Rip = (store + 11) as u64;
                    let before = WATCHDOG_RESUMED.with(|r| r.get());
                    let loop_k = if first { 1 } else { 2 };
                    assert!(title_watchdog_resume(&mut ctx), "hook {imm:#x} called from loop {loop_k}");
                    assert_eq!(ctx_differs(&ctx, &want), Vec::<usize>::new(), "hook {imm:#x}: at its epilogue, nothing else changed");
                    assert_eq!(WATCHDOG_RESUMED.with(|r| r.get())[0], before[0] + 1, "hook {imm:#x}: counted");
                    // its epilogue (`add rsp, frame` and `ret`): into the watchdog's store
                    (ctx.Rip, ctx.Rsp) = (ret as u64, (rsp + frame + 8) as u64);
                    let mut want = ctx;
                    want.Rip = check as u64;
                    if first {
                        want.Rsi = want.R14;
                    }
                    assert!(title_watchdog_resume(&mut ctx), "loop {loop_k}'s store after hook {imm:#x}");
                    assert_eq!(ctx_differs(&ctx, &want), Vec::<usize>::new(), "loop {loop_k}: at its heartbeat check{}, nothing else changed", if first { " with rsi = r14" } else { "" });
                    let after = WATCHDOG_RESUMED.with(|r| r.get());
                    assert_eq!((after[0], after[loop_k]), (before[0] + 1, before[loop_k] + 1), "loop {loop_k}'s store counted");
                }
            }
        }
    }

    /// A store to address 0 the watchdog bypass does not know stays fatal: not resumed, its whole
    /// context (every byte) as it was, not counted – an epilogue neither `ret` nor `add rsp, imm8;
    /// ret`; a hook whose return address is not right after a `call rax`, not on the watchdog's own
    /// store, in another image or none, not readable or null; a hook in no image (its return
    /// address in none either); a stack slot not readable or past the address space; either loop's
    /// store with another byte at one of the places the rule looks at, before or after it (the
    /// first loop's on a stack that holds no watchdog return, so that its store followed by `ret`
    /// is no hook either). Each differs from a copy that is resumed in that one point.
    #[test]
    fn title_watchdog_keeps_stores_to_address_0_it_does_not_know_fatal() {
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        unsafe {
            let image = TestImage::new("watchdog_unknown.exe");
            let other = TestImage::new("watchdog_other.exe");
            // not resumed, and nothing changed
            let refused = |ctx: &mut CONTEXT| {
                let was = *ctx;
                let before = WATCHDOG_RESUMED.with(|r| r.get());
                !title_watchdog_resume(ctx) && ctx_differs(ctx, &was).is_empty() && WATCHDOG_RESUMED.with(|r| r.get()) == before
            };
            let ret = image.put(0x100, &WATCHDOG_1) + 0x42;
            // every slot the watchdog's return address: frames of 0, 0x48 and 0x80 alike
            let stack = Box::new([ret; 32]);
            let rsp = stack.as_ptr() as usize;
            // the 0x4d8bd421 hook's store with another epilogue
            let store = &HOOK_4D8BD421[0x63..0x6E];
            let with_epilogue = |at: usize, epilogue: &[u8]| {
                let s = image.put(at, store);
                image.put(at + 11, epilogue);
                s
            };
            let real = with_epilogue(0x180, &[0x48, 0x83, 0xC4, 0x48, 0xC3]);
            assert!(title_watchdog_resume(&mut watchdog_ctx(real, rsp)), "its own epilogue");
            let others: [[u8; 5]; 6] = [
                [0x48, 0x83, 0xC4, 0x48, 0xCC], // add rsp, 0x48 – no ret
                [0x48, 0x83, 0xC4, 0x80, 0xC3], // add rsp, -0x80
                [0x48, 0x83, 0xC5, 0x48, 0xC3], // add rbp, 0x48
                [0x48, 0x83, 0xEC, 0x48, 0xC3], // sub rsp, 0x48
                [0xCC, 0xC3, 0x00, 0x00, 0x00], // int3
                [0x5B, 0xC3, 0x00, 0x00, 0x00], // pop rbx; ret
            ];
            for (k, e) in others.iter().enumerate() {
                let s = with_epilogue(0x200 + 0x20 * k, e);
                assert!(refused(&mut watchdog_ctx(s, rsp)), "epilogue {e:02x?}");
            }
            // the 0x4d8bd421 hook with its frame past the address space
            assert!(refused(&mut watchdog_ctx(real, usize::MAX - 0x20)), "its frame past the address space");
            // a leaf hook whose return address is …
            let leaf = image.put(0x300, &LEAF_HOOKS[2]);
            let at_ret = |r: usize| {
                let st = Box::new([r; 4]);
                refused(&mut watchdog_ctx(leaf, st.as_ptr() as usize))
            };
            assert!(!at_ret(ret), "the watchdog's: resumed");
            // … right after `call rcx`, not `call rax`
            let mut call_rcx = WATCHDOG_1.to_vec();
            call_rcx[0x41] = 0xD1;
            assert!(at_ret(image.put(0x400, &call_rcx) + 0x42), "after call rcx");
            // … right after `call rax`, not on the watchdog's store: `mov dword ptr [0], 1`, `ret`
            let mut store_1 = WATCHDOG_1.to_vec();
            store_1[0x42 + 7] = 1;
            assert!(at_ret(image.put(0x480, &store_1) + 0x42), "on mov dword ptr [0], 1");
            let mut ret_after = WATCHDOG_1.to_vec();
            ret_after[0x42] = 0xC3;
            assert!(at_ret(image.put(0x500, &ret_after) + 0x42), "on ret");
            // … in another image, in none
            assert!(at_ret(other.put(0x100, &WATCHDOG_1) + 0x42), "in another image");
            let free = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            let reserved = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert!(free != 0 && reserved != 0);
            std::ptr::copy_nonoverlapping(WATCHDOG_1.as_ptr(), free as *mut u8, WATCHDOG_1.len());
            assert!(at_ret(free + 0x42), "in no image");
            // … and a hook in no image either, its return address the watchdog's call there
            std::ptr::copy_nonoverlapping(LEAF_HOOKS[2].as_ptr(), (free + 0x200) as *mut u8, 16);
            let st = Box::new([free + 0x42; 4]);
            assert!(refused(&mut watchdog_ctx(free + 0x200, st.as_ptr() as usize)), "a hook in no image");
            // … not readable, null
            assert!(at_ret(reserved + 0x42), "not readable");
            assert!(at_ret(0) && at_ret(1), "null");
            // the stack slot not readable
            assert!(refused(&mut watchdog_ctx(leaf, reserved + 0x100)), "a stack not readable");
            // the second loop's store with another byte before or after it (offsets from the copy's
            // start; the store at +0x49)
            let v2 = image.put(0x600, &WATCHDOG_2) + 0x49;
            let mut ctx = watchdog_ctx(v2, rsp);
            let mut want = ctx;
            want.Rip = (v2 - 0x49) as u64;
            assert!(title_watchdog_resume(&mut ctx) && ctx_differs(&ctx, &want).is_empty(), "the second loop's own bytes: resumed at its heartbeat check, nothing else changed");
            for (k, (i, b)) in [(0x0C, 0xEB), (0x08, 0x1F), (0x00, 0x48), (0x48, 0xD1), (0x54, 0x33), (0x56, 0xC3)].into_iter().enumerate() {
                let mut w = WATCHDOG_2.to_vec();
                assert_ne!(w[i], b);
                w[i] = b;
                let s = image.put(0x680 + 0x60 * k, &w) + 0x49;
                assert!(refused(&mut watchdog_ctx(s, rsp)), "the second loop with {b:#04x} at +{i:#x}");
            }
            // the first loop's store with another byte at each place its rule looks at (offsets from
            // the copy's start = its heartbeat check; the store at +0x42): `mov r15, [rip+..]` (+0x00),
            // `mov r14, rsi; mov ebp, 0x1e` (+0x07, 8 bytes), `mov r14, rsi; mov ebx, ebp` (+0x19, 5),
            // the store's imm32 and the `int3` after it (+0x49, 5) – a `nop` there (+0x4d) refused by
            // the loop rules themselves; a `ret` there makes the store a leaf hook's bytes, refused by
            // the hook branch before the loop rules are reached: on a stack with no watchdog return
            // in it
            let plain = Box::new([0usize; 32]);
            let prsp = plain.as_ptr() as usize;
            let v1 = image.put(0x900, &WATCHDOG_1) + 0x42;
            let mut ctx = watchdog_ctx(v1, prsp);
            let mut want = ctx;
            (want.Rip, want.Rsi) = ((v1 - 0x42) as u64, want.R14);
            assert!(title_watchdog_resume(&mut ctx) && ctx_differs(&ctx, &want).is_empty(), "the first loop's own bytes: resumed at its heartbeat check with rsi = r14, nothing else changed");
            for (k, (i, b)) in [(0x00, 0x48), (0x0A, 0xB8), (0x0B, 0x1F), (0x1C, 0x8B), (0x49, 0x01), (0x4D, 0x90), (0x4D, 0xC3)].into_iter().enumerate() {
                let mut w = WATCHDOG_1.to_vec();
                assert_ne!(w[i], b);
                w[i] = b;
                let s = image.put(0x980 + 0x60 * k, &w) + 0x42;
                assert!(refused(&mut watchdog_ctx(s, prsp)), "the first loop with {b:#04x} at +{i:#x}");
            }
            VirtualFree(free as *mut _, 0, MEM_RELEASE);
            VirtualFree(reserved as *mut _, 0, MEM_RELEASE);
        }
    }

    /// The line each of the three resumes writes (a report hook's, the first loop's, the second's)
    /// waits for a log file another thread is writing, a few ms at most (`log::try_write_soon`):
    /// with the file held until this thread tries again, the line is written once it is let go –
    /// whole, with its number (`#n`, below 4 or a power of two: shared with the other tests'
    /// threads, so resumes are made until one's line is due); held past those few ms, the line is
    /// given up – within 100 ms – and the resume is the same. (The test process has no log file:
    /// what is looked at is the line given to the write itself, `put`, its text, and how often it
    /// tried.)
    #[test]
    fn title_watchdog_lines_wait_a_few_ms_for_a_busy_log() {
        use std::time::{Duration, Instant};
        unsafe {
            let image = TestImage::new("watchdog_log.exe");
            let first = image.put(0x100, &WATCHDOG_1);
            let second = image.put(0x200, &WATCHDOG_2);
            let leaf = image.put(0x400, &LEAF_HOOKS[0]);
            // the leaf hook's return address: the first loop's call
            let stack = Box::new([first + 0x42; 4]);
            let rsp = stack.as_ptr() as usize;
            let tid = windows_sys::Win32::System::Threading::GetCurrentThreadId();
            // (the first `readable` of the process sets up the unified-memory windows and logs that,
            // waiting for the file: done before it is held – in the title long before any fire)
            let _ = crate::gpu::uma::get();
            // (kind, where its store is, what it resumes at, its line before and after its number)
            let cases = [
                (0, leaf, leaf + 11, "the title's stall watchdog called its report hook (#", format!("): hook 0x2ef1e94b at {leaf:#x} (image+0x400); resuming at the hook's epilogue, which returns into the watchdog's own store")),
                (1, first + 0x42, first, "the title's stall watchdog fired (#", "); resuming at the recognized heartbeat check".to_string()),
                (2, second + 0x49, second, "the title's stall watchdog fired in its second loop (#", "); resuming at the recognized heartbeat check".to_string()),
            ];
            for (k, store, resumed, head, tail) in &cases {
                for past in [false, true] {
                    // (a moment: up to 5 tries – a thread put off by the system for 5 ms between
                    // seeing this one try and letting go makes one fail)
                    let mut tried = Vec::new();
                    for _attempt in 0..5 {
                        let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
                        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
                        let holder = std::thread::spawn(move || {
                            let file = crate::log::soon_test::hold_file();
                            held_tx.send(()).unwrap();
                            let t = Instant::now();
                            let saw = if past {
                                // held until the resume came back
                                done_rx.recv_timeout(Duration::from_secs(5)).is_ok()
                            } else {
                                // let go as soon as this test's thread tries again
                                loop {
                                    if crate::log::soon_test::waiting(tid) {
                                        break true;
                                    }
                                    if t.elapsed() > Duration::from_secs(5) {
                                        break false;
                                    }
                                    std::hint::spin_loop();
                                }
                            };
                            drop(file);
                            saw
                        });
                        held_rx.recv().unwrap();
                        let _ = crate::log::soon_test::take_seen();
                        // resumes of this kind – each with its context as the rule leaves it – until
                        // one's line is due: (not given up, how long that resume took)
                        let mut due = None;
                        for _ in 0..4096 {
                            let mut ctx = watchdog_ctx(*store, rsp);
                            let mut want = ctx;
                            want.Rip = *resumed as u64;
                            if *k == 1 {
                                want.Rsi = want.R14;
                            }
                            let said = WATCHDOG_SAID.with(|s| s.get())[*k];
                            let t = Instant::now();
                            assert!(title_watchdog_resume(&mut ctx), "kind {k}");
                            let took = t.elapsed();
                            assert_eq!(ctx_differs(&ctx, &want), Vec::<usize>::new(), "kind {k}: resumed as ever");
                            let now = WATCHDOG_SAID.with(|s| s.get())[*k];
                            if now[0] > said[0] {
                                due = Some((now[1] - said[1], took));
                                break;
                            }
                        }
                        let _ = done_tx.send(());
                        let saw = holder.join().unwrap();
                        let (said, took) = due.expect("a line due within 4096 resumes");
                        let seen = crate::log::soon_test::take_seen();
                        if past {
                            assert!(saw, "kind {k}: the file held until the resume came back");
                            assert_eq!((said, seen.as_ref().map(|s| &s.0)), (0, None), "kind {k}: held past the few ms, the line is given up");
                            // (about 5 ms and a yield: 100 ms leaves room for a loaded machine)
                            assert!(took >= Duration::from_millis(4) && took < Duration::from_millis(100), "kind {k}: given up after a few ms ({took:?})");
                            tried.push(true);
                            break;
                        }
                        let ok = saw && said == 1 && seen.as_ref().is_some_and(|(line, tries)| {
                            let n = line.strip_prefix(head).and_then(|l| l.strip_suffix(tail.as_str())).and_then(|n| n.parse::<usize>().ok());
                            assert!(n.is_some_and(|n| n < 4 || n.is_power_of_two()), "kind {k}: the line whole, a number due: {line}");
                            *tries > 0
                        });
                        tried.push(ok);
                        if ok {
                            break;
                        }
                        eprintln!("kind {k}: the line not written after the file was let go (holder saw the try: {saw}, written: {said}, seen: {seen:?}, {took:?}) – again");
                    }
                    assert!(tried.last() == Some(&true), "kind {k} (held past the few ms: {past}): {tried:?}");
                }
            }
        }
    }

    /// What `xcl_watchdog_e2e_run` is given and what the stubs record (its offsets: the assembly's).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    struct Drive {
        /// the copy's `call rax` the driver jumps to, and the hook (rax there)
        call: u64,
        hook: u64,
        /// rbx, rbp, rsi, rdi, r12, r13, r14, r15 at that call (r14: the QPC pointer's stand-in)
        set: [u64; 8],
        /// xmm6 at that call
        xmm6: [u64; 2],
        /// the driver's rsp at its jump: the record's address at [rsp] and [rsp + 8] there
        rsp: u64,
        /// 1 or 2: the first or the second loop's stub ran; 0xdead: `e2e_safety_net` ended the run
        reached: u64,
        /// at the stub: rbx, rbp, rsi, rdi, r12, r13, r14, r15, rsp
        got: [u64; 9],
        got_xmm6: [u64; 2],
        /// (`e2e_safety_net`) the exception's code, address, first two parameters, rip and rsp
        fault: [u64; 6],
    }
    const _: () = assert!(
        std::mem::offset_of!(Drive, set) == 0x10
            && std::mem::offset_of!(Drive, xmm6) == 0x50
            && std::mem::offset_of!(Drive, rsp) == 0x60
            && std::mem::offset_of!(Drive, reached) == 0x68
            && std::mem::offset_of!(Drive, got) == 0x70
            && std::mem::offset_of!(Drive, got_xmm6) == 0xB8
    );

    // The driver: saves the registers the Windows x64 ABI has a callee keep (rbx, rbp, rsi, rdi,
    // r12-r15, xmm6 – the resumed loops write rbp, rsi, r14 and r15), leaves the record's address
    // twice on its stack with rsp 16-byte aligned as a `call` wants it, sets the registers from
    // the record and jumps to the copy's `call rax`. The stubs the copies' loops jump to after the
    // resumes record the registers (rax: the record, from the stack) and – also where
    // `e2e_safety_net` ends a run – restore the saved ones and return to the test.
    std::arch::global_asm!(
        r#"
        .globl xcl_watchdog_e2e_run
    xcl_watchdog_e2e_run:
        push rbx
        push rbp
        push rsi
        push rdi
        push r12
        push r13
        push r14
        push r15
        sub rsp, 0x18
        movdqu xmmword ptr [rsp], xmm6
        push rcx
        push rcx
        mov qword ptr [rcx + 0x60], rsp
        movdqu xmm6, xmmword ptr [rcx + 0x50]
        mov rbx, qword ptr [rcx + 0x10]
        mov rbp, qword ptr [rcx + 0x18]
        mov rsi, qword ptr [rcx + 0x20]
        mov rdi, qword ptr [rcx + 0x28]
        mov r12, qword ptr [rcx + 0x30]
        mov r13, qword ptr [rcx + 0x38]
        mov r14, qword ptr [rcx + 0x40]
        mov r15, qword ptr [rcx + 0x48]
        mov rax, qword ptr [rcx + 0x08]
        jmp qword ptr [rcx]

        .globl xcl_watchdog_e2e_stub1
    xcl_watchdog_e2e_stub1:
        xchg rax, qword ptr [rsp]
        mov qword ptr [rax + 0x68], 1
        jmp 2f

        .globl xcl_watchdog_e2e_stub2
    xcl_watchdog_e2e_stub2:
        xchg rax, qword ptr [rsp]
        mov qword ptr [rax + 0x68], 2
    2:
        mov qword ptr [rax + 0x70], rbx
        mov qword ptr [rax + 0x78], rbp
        mov qword ptr [rax + 0x80], rsi
        mov qword ptr [rax + 0x88], rdi
        mov qword ptr [rax + 0x90], r12
        mov qword ptr [rax + 0x98], r13
        mov qword ptr [rax + 0xA0], r14
        mov qword ptr [rax + 0xA8], r15
        mov qword ptr [rax + 0xB0], rsp
        movdqu xmmword ptr [rax + 0xB8], xmm6

        .globl xcl_watchdog_e2e_restore
    xcl_watchdog_e2e_restore:
        add rsp, 0x10
        movdqu xmm6, xmmword ptr [rsp]
        add rsp, 0x18
        pop r15
        pop r14
        pop r13
        pop r12
        pop rdi
        pop rsi
        pop rbp
        pop rbx
        ret
    "#
    );

    extern "win64" {
        /// Runs `drive`: back here from one of the stubs (or `e2e_safety_net`).
        fn xcl_watchdog_e2e_run(drive: *mut Drive);
        fn xcl_watchdog_e2e_stub1();
        fn xcl_watchdog_e2e_stub2();
        fn xcl_watchdog_e2e_restore();
    }

    /// The run in progress (`title_watchdog_resumes_real_faults_through_the_exception_handler`): its
    /// record (0: none), its thread, the image its code is in.
    static DRIVE: AtomicUsize = AtomicUsize::new(0);
    static DRIVE_TID: AtomicU32 = AtomicU32::new(0);
    static DRIVE_IMAGE: AtomicUsize = AtomicUsize::new(0);

    /// The last vectored handler while the real faults run: an exception of the run's thread in the
    /// run's image that no handler before it resumed (`null_call_logger` should have) ends that run
    /// – the exception noted in its record, the driver's caller returned to with its stack and
    /// registers – instead of the whole test process.
    unsafe extern "system" fn e2e_safety_net(info: *mut EXCEPTION_POINTERS) -> i32 {
        let d = DRIVE.load(Ordering::Acquire) as *mut Drive;
        if d.is_null()
            || info.is_null()
            || (*info).ExceptionRecord.is_null()
            || (*info).ContextRecord.is_null()
            || windows_sys::Win32::System::Threading::GetCurrentThreadId() != DRIVE_TID.load(Ordering::Acquire)
        {
            return 0;
        }
        let (rec, ctx) = (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord);
        let base = DRIVE_IMAGE.load(Ordering::Acquire);
        if !(base..base + 0x2000).contains(&(ctx.Rip as usize)) {
            return 0;
        }
        (*d).fault = [rec.ExceptionCode as u32 as u64, rec.ExceptionAddress as u64, rec.ExceptionInformation[0] as u64, rec.ExceptionInformation[1] as u64, ctx.Rip, ctx.Rsp];
        (*d).reached = 0xDEAD;
        ctx.Rsp = (*d).rsp;
        ctx.Rip = xcl_watchdog_e2e_restore as usize as u64;
        -1 // EXCEPTION_CONTINUE_EXECUTION
    }

    /// A vectored handler, removed when the guard drops (also when an assertion unwinds).
    struct Veh(*mut c_void);

    impl Drop for Veh {
        fn drop(&mut self) {
            unsafe { windows_sys::Win32::System::Diagnostics::Debug::RemoveVectoredExceptionHandler(self.0) };
        }
    }

    /// The resumes on real access violations, through the handler the title's process has
    /// (`null_call_logger`, registered first for the test's length as `install_crash_handler`
    /// registers it): in one image, a leaf hook (`mov dword ptr [0], 0x2ef1e94b; ret`) and a hook
    /// with a frame (`sub rsp, 0x48; mov dword ptr [0], 0x4d8bd421; add rsp, 0x48; ret`), each
    /// entered through either loop's shape and its `call rax` – each with the disp32 of its `mov
    /// r15, [rip+..]` (a qword in the image: the heartbeat's stand-in) and the rel32 of its `jmp`
    /// (a stub's: the loop's top) filled in – with r14 the QPC pointer's
    /// stand-in and rsi apart from it. The hook's store faults and is resumed at its epilogue,
    /// which returns into the watchdog's store; that faults and is resumed at the loop's heartbeat
    /// check, which runs on to the stub: the first loop with r14 = the QPC pointer (the rsi = r14 a
    /// resume there gives it), rsi = rsp + 0x28 (its `lea`), the second with r14 and rsi as they
    /// were; both with ebp = 30 and r15 = the heartbeat as their loops set them, rbx, rdi, r12,
    /// r13, xmm6 and rsp as at the call, and both resumes counted on this thread (the handler runs
    /// on the faulting one). Under Wine and Rosetta 2 as the title would. No fault is raised that
    /// the rule would not resume (each context is put to it first), and one the handler does not
    /// resume ends its run through `e2e_safety_net`, not the process.
    #[test]
    fn title_watchdog_resumes_real_faults_through_the_exception_handler() {
        use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, FlushInstructionCache};
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};
        unsafe {
            let image = TestImage::new("watchdog_faults.exe");
            // (int3 where nothing is put: a wrong jump traps in the image, where the safety net is)
            std::ptr::write_bytes(image.base as *mut u8, 0xCC, 0x2000);
            let leaf = image.put(0x000, &LEAF_HOOKS[0]);
            let mut framed = vec![0x48, 0x83, 0xEC, 0x48];
            framed.extend_from_slice(&HOOK_4D8BD421[0x63..0x74]);
            let framed = image.put(0x040, &framed);
            const HEARTBEAT: u64 = 0x7A1E_E2E0_0000_00B7;
            let heartbeat = image.put(0x400, &HEARTBEAT.to_le_bytes());
            let trampoline = |at: usize, to: usize| {
                let mut t = vec![0xFF, 0x25, 0, 0, 0, 0]; // jmp [rip + 0]
                t.extend_from_slice(&(to as u64).to_le_bytes());
                image.put(at, &t)
            };
            let stubs = [trampoline(0x300, xcl_watchdog_e2e_stub1 as usize), trampoline(0x320, xcl_watchdog_e2e_stub2 as usize)];
            let rel32 = |end: usize, to: usize| i32::try_from(to as i64 - end as i64).unwrap().to_le_bytes();
            // the shapes with the two fields the rule does not look at filled in (it checks the
            // opcodes before them: `4c 8b 3d`, the first loop nothing of its `jmp`, the second its
            // `e9`)
            let (one, two) = (image.base + 0x100, image.base + 0x200);
            let mut w1 = WATCHDOG_1.to_vec();
            assert_eq!((&w1[..3], w1[0x14]), (&[0x4C, 0x8B, 0x3D][..], 0xE9), "the first loop: mov r15, [rip+disp32] at +0, jmp rel32 at +0x14");
            w1[3..7].copy_from_slice(&rel32(one + 7, heartbeat));
            w1[0x15..0x19].copy_from_slice(&rel32(one + 0x19, stubs[0]));
            image.put(0x100, &w1);
            let mut w2 = WATCHDOG_2.to_vec();
            assert_eq!((&w2[..3], w2[0x0C]), (&[0x4C, 0x8B, 0x3D][..], 0xE9), "the second loop: mov r15, [rip+disp32] at +0, jmp rel32 at +0xc");
            w2[3..7].copy_from_slice(&rel32(two + 7, heartbeat));
            w2[0x0D..0x11].copy_from_slice(&rel32(two + 0x11, stubs[1]));
            image.put(0x200, &w2);
            assert!(FlushInstructionCache(GetCurrentProcess(), image.base as *const c_void, 0x2000) != 0);
            // (what, the hook's entry, its store, its frame)
            let hooks = [("the leaf hook 0x2ef1e94b", leaf, leaf, 0usize), ("the hook 0x4d8bd421 with a frame of 0x48", framed, framed + 4, 0x48usize)];
            // (the loop, its copy, its `call rax`, its store)
            let loops = [(1usize, one, one + 0x40, one + 0x42), (2, two, two + 0x47, two + 0x49)];
            // the rule on the contexts the faults will have first: no fault it would not resume
            for &(k, copy, _, store) in &loops {
                for &(what, _, hook_store, frame) in &hooks {
                    let mut st = Box::new([0usize; 32]);
                    st[frame / 8] = store;
                    let mut ctx = watchdog_ctx(hook_store, st.as_ptr() as usize);
                    assert!(title_watchdog_resume(&mut ctx) && ctx.Rip as usize == hook_store + 11, "{what} via loop {k}: the rule resumes its store");
                    let mut ctx = watchdog_ctx(store, st.as_ptr() as usize);
                    assert!(title_watchdog_resume(&mut ctx) && ctx.Rip as usize == copy, "{what} via loop {k}: the rule resumes the loop's store");
                }
            }
            let resume = AddVectoredExceptionHandler(1, Some(null_call_logger));
            if resume.is_null() {
                eprintln!("SKIPPED: AddVectoredExceptionHandler(1, null_call_logger) failed (error {})", windows_sys::Win32::Foundation::GetLastError());
                return;
            }
            let resume = Veh(resume);
            let net = AddVectoredExceptionHandler(0, Some(e2e_safety_net));
            if net.is_null() {
                eprintln!("SKIPPED: AddVectoredExceptionHandler(0, the safety net) failed (error {})", windows_sys::Win32::Foundation::GetLastError());
                return;
            }
            let net = Veh(net);
            DRIVE_IMAGE.store(image.base, Ordering::Release);
            DRIVE_TID.store(GetCurrentThreadId(), Ordering::Release);
            let runs = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                const QPC: u64 = 0x7A1E_E2E0_0000_0014;
                // rbx, rbp, rsi, rdi, r12, r13, r14 (the QPC pointer), r15
                let set = [0xB0B0_B0B0_B0B0_B0B0, 0xBBBB_0000_BBBB_0000, 0x5151_5151_5151_5151, 0xD1D1_D1D1_D1D1_D1D1, 0x1212_1212_1212_1212, 0x1313_1313_1313_1313, QPC, 0xF15F_15F1_5F15_F15F];
                for &(k, _, call, _) in &loops {
                    for &(what, entry, _, _) in &hooks {
                        let mut d = Drive { call: call as u64, hook: entry as u64, set, xmm6: [0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210], ..Default::default() };
                        let before = WATCHDOG_RESUMED.with(|r| r.get());
                        eprintln!("E2E: {what} via loop {k}: its store and the loop's fault now");
                        DRIVE.store(&mut d as *mut Drive as usize, Ordering::Release);
                        xcl_watchdog_e2e_run(&mut d);
                        DRIVE.store(0, Ordering::Release);
                        let after = WATCHDOG_RESUMED.with(|r| r.get());
                        let [rbx, rbp, rsi, rdi, r12, r13, r14, r15, rsp] = d.got;
                        eprintln!(
                            "E2E: {what} via loop {k}: back through stub {:#x} – rsp {rsp:#x} (at the call {:#x}), rbp {rbp}, r15 {r15:#x}, r14 {r14:#x}, rsi {rsi:#x}, rbx {rbx:#x}, rdi {rdi:#x}, r12 {r12:#x}, r13 {r13:#x}, xmm6 {:x?}; resumed here: hooks +{}, loop 1 +{}, loop 2 +{}; safety net: {:x?}",
                            d.reached, d.rsp, d.got_xmm6, after[0] - before[0], after[1] - before[1], after[2] - before[2], d.fault
                        );
                        assert_eq!(d.reached, k as u64, "{what} via loop {k}: back through the loop's stub, not the safety net (exception code, address, parameters, rip, rsp: {:x?})", d.fault);
                        assert_eq!(rsp, d.rsp, "{what} via loop {k}: the stack as at the call");
                        assert_eq!((rbx, rdi, r12, r13), (set[0], set[3], set[4], set[5]), "{what} via loop {k}: rbx, rdi, r12, r13 as at the call");
                        assert_eq!((rbp, r15), (30, HEARTBEAT), "{what} via loop {k}: ebp = 30 and r15 = the heartbeat, as the loop sets them");
                        if k == 1 {
                            assert_eq!((r14, rsi), (QPC, rsp + 0x28), "{what} via loop 1: r14 the QPC pointer (rsi = r14 at the resume), rsi its lea");
                        } else {
                            assert_eq!((r14, rsi), (QPC, set[2]), "{what} via loop 2: r14 and rsi as at the call");
                        }
                        assert_eq!(d.got_xmm6, d.xmm6, "{what} via loop {k}: xmm6 as at the call");
                        assert_eq!((after[0], after[k], after[3 - k]), (before[0] + 1, before[k] + 1, before[3 - k]), "{what} via loop {k}: the two resumes, on this thread");
                    }
                }
            }));
            DRIVE.store(0, Ordering::Release);
            drop(net);
            drop(resume);
            DRIVE_TID.store(0, Ordering::Release);
            if let Err(e) = runs {
                std::panic::resume_unwind(e);
            }
        }
    }

    #[test]
    fn isa_refuses_uncommitted_and_readonly_parts_of_cross_page_operands() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE,
            MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE,
        };
        unsafe {
            let pages = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(pages, 0);
            assert_eq!(VirtualAlloc(pages as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) as usize, pages);
            let crossing = pages + 0xFFC;
            assert!(!isa_memory_accessible(crossing, 8, false));
            let second = pages + 0x1000;
            assert_eq!(VirtualAlloc(second as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) as usize, second);
            assert!(isa_memory_accessible(crossing, 8, true));
            let mut old = 0;
            assert_ne!(VirtualProtect(second as *const _, 0x1000, PAGE_READONLY, &mut old), 0);
            assert!(isa_memory_accessible(crossing, 8, false));
            assert!(!isa_memory_accessible(crossing, 8, true));
            VirtualFree(pages as *mut _, 0, MEM_RELEASE);
        }
    }
}
