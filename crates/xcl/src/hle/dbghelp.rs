//! dbghelp for the title's crash handler on a Mac host.
//!
//! GTA VI's crash handler loads dbghelp.dll and calls its MiniDumpWriteDump from a thread of its
//! own (game+0x1455e88dd, +0x1455e9714), with a dump type it was given at start. Under Wine,
//! dbghelp reads every module's debug information to describe the modules in the dump – XCL's own
//! DWARF too –, and Wine's DWARF expression evaluator divides by zero in it
//! (dbghelp.dll+0x157b1): the process ended with 0xc0000094 instead of the title's crash, its
//! handler unfinished (run 63). On a Mac host the title's MiniDumpWriteDump is Wine's, with
//! dbghelp kept to the modules' public symbols for the call (SYMOPT_PUBLICS_ONLY: no DWARF is
//! read), and without the kinds of dump that copy the process's memory wholesale (full memory,
//! private read-write and write-copy memory: tens of GB for a title here).
//! `XCL_TITLE_MINIDUMP=0`: none is written (the call fails with ERROR_NOT_SUPPORTED);
//! `XCL_TITLE_MINIDUMP=full`: the kind the title asked for.

use std::ffi::c_void;
use std::sync::Mutex;

use windows_sys::Win32::Foundation::{GetLastError, SetLastError, HANDLE};

use crate::pe::ImportName;

/// The module the title's dbghelp.dll is routed to (`hle::build`): its MiniDumpWriteDump is
/// this one, every other name the system's dbghelp.
pub const DBGHELP: &str = "xcl-dbghelp.dll";

/// MINIDUMP_TYPE: MiniDumpWithFullMemory
const FULL_MEMORY: u32 = 0x2;
/// MINIDUMP_TYPE: MiniDumpWithPrivateReadWriteMemory
const PRIVATE_READ_WRITE_MEMORY: u32 = 0x200;
/// MINIDUMP_TYPE: MiniDumpWithPrivateWriteCopyMemory
const PRIVATE_WRITE_COPY_MEMORY: u32 = 0x1_0000;
/// The kinds of dump that copy the process's memory wholesale.
const WHOLESALE: u32 = FULL_MEMORY | PRIVATE_READ_WRITE_MEMORY | PRIVATE_WRITE_COPY_MEMORY;
const SYMOPT_PUBLICS_ONLY: u32 = 0x4000;
const ERROR_NOT_SUPPORTED: u32 = 50;

/// Whether the title's dbghelp gets this MiniDumpWriteDump: on a Mac host (Wine's dbghelp).
pub fn enabled() -> bool {
    crate::util::mac_host()
}

pub fn exports() -> Vec<(&'static str, usize)> {
    vec![("MiniDumpWriteDump", minidump_write_dump as *const () as usize)]
}

/// What XCL_TITLE_MINIDUMP asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// `0`: no dump
    Nothing,
    /// unset: the kind asked for, without the memory copied wholesale
    Bounded,
    /// `full`: the kind asked for
    AsAsked,
}

fn kind_from(v: Option<&str>) -> Kind {
    match v.map(str::trim) {
        Some("0") => Kind::Nothing,
        Some(v) if v.eq_ignore_ascii_case("full") => Kind::AsAsked,
        _ => Kind::Bounded,
    }
}

/// The MINIDUMP_TYPE written for one the title asked for (None: no dump).
fn written(asked: u32, kind: Kind) -> Option<u32> {
    match kind {
        Kind::Nothing => None,
        Kind::Bounded => Some(asked & !WHOLESALE),
        Kind::AsAsked => Some(asked),
    }
}

fn system(name: &str) -> Option<usize> {
    crate::resolver::system_proc("dbghelp.dll", &ImportName::Name { hint: 0, name: name.into() })
}

/// Where a file handle leads, for the log.
unsafe fn file_path(file: HANDLE) -> String {
    use windows_sys::Win32::Storage::FileSystem::GetFinalPathNameByHandleW;
    let mut buf = [0u16; 520];
    let n = GetFinalPathNameByHandleW(file, buf.as_mut_ptr(), buf.len() as u32, 0) as usize;
    if n == 0 || n > buf.len() {
        return format!("file handle {:#x}", file as usize);
    }
    String::from_utf16_lossy(&buf[..n])
}

type MiniDumpWriteDump = unsafe extern "system" fn(HANDLE, u32, HANDLE, u32, *const c_void, *const c_void, *const c_void) -> i32;

/// MiniDumpWriteDump as the title sees it on a Mac host (see the module's doc).
unsafe extern "system" fn minidump_write_dump(
    process: HANDLE,
    pid: u32,
    file: HANDLE,
    asked: u32,
    exception: *const c_void,
    user_streams: *const c_void,
    callback: *const c_void,
) -> i32 {
    let kind = kind_from(std::env::var("XCL_TITLE_MINIDUMP").ok().as_deref());
    write_minidump(kind, process, pid, file, asked, exception, user_streams, callback)
}

/// `minidump_write_dump` with the kind of dump given.
#[allow(clippy::too_many_arguments)]
unsafe fn write_minidump(
    kind: Kind,
    process: HANDLE,
    pid: u32,
    file: HANDLE,
    asked: u32,
    exception: *const c_void,
    user_streams: *const c_void,
    callback: *const c_void,
) -> i32 {
    // (dbghelp is not thread safe, and its options are the process's)
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let path = file_path(file);
    let write = system("MiniDumpWriteDump");
    let (Some(t), Some(write)) = (written(asked, kind), write) else {
        crate::xlog_warn!(
            "dbghelp: the title asks for a minidump (type {asked:#x}) into {path} – not written ({})",
            if write.is_none() { "the system's dbghelp has no MiniDumpWriteDump" } else { "XCL_TITLE_MINIDUMP=0" }
        );
        SetLastError(ERROR_NOT_SUPPORTED);
        return 0;
    };
    let write: MiniDumpWriteDump = std::mem::transmute(write);
    // public symbols only for the call: the DWARF stays unread
    let options = system("SymGetOptions").zip(system("SymSetOptions")).map(|(get, set)| {
        let get: unsafe extern "system" fn() -> u32 = std::mem::transmute(get);
        let set: unsafe extern "system" fn(u32) -> u32 = std::mem::transmute(set);
        let was = get();
        set(was | SYMOPT_PUBLICS_ONLY);
        (was, set)
    });
    crate::xlog_warn!(
        "dbghelp: the title writes a minidump (type {asked:#x}{}) into {path}",
        if t != asked { format!(", written as {t:#x}: without the process's memory copied wholesale") } else { String::new() }
    );
    let t0 = std::time::Instant::now();
    let ok = write(process, pid, file, t, exception, user_streams, callback);
    let err = GetLastError();
    if let Some((was, set)) = options {
        set(was);
    }
    let mut size = 0i64;
    windows_sys::Win32::Storage::FileSystem::GetFileSizeEx(file, &mut size);
    crate::xlog_warn!(
        "dbghelp: the minidump {} ({size} bytes, {:.1} s){}",
        if ok != 0 { "is written" } else { "failed" },
        t0.elapsed().as_secs_f64(),
        if ok == 0 { format!(": error {err:#x}") } else { String::new() }
    );
    SetLastError(err);
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_xcl_title_minidump_asks_for() {
        assert_eq!(kind_from(None), Kind::Bounded);
        assert_eq!(kind_from(Some("1")), Kind::Bounded);
        assert_eq!(kind_from(Some(" 0 ")), Kind::Nothing);
        assert_eq!(kind_from(Some("FULL")), Kind::AsAsked);
        // MiniDumpWithDataSegs | MiniDumpWithFullMemory | MiniDumpWithHandleData
        assert_eq!(written(0x7, Kind::Bounded), Some(0x5));
        // … | MiniDumpWithPrivateReadWriteMemory | MiniDumpWithFullMemoryInfo | MiniDumpWithThreadInfo
        assert_eq!(written(0x1A01, Kind::Bounded), Some(0x1801));
        // MiniDumpWithPrivateWriteCopyMemory out; MiniDumpIgnoreInaccessibleMemory kept
        assert_eq!(written(0x1_0841, Kind::Bounded), Some(0x841));
        assert_eq!(written(0x2_0002, Kind::Bounded), Some(0x2_0000));
        assert_eq!(WHOLESALE, (windows_sys::Win32::System::Diagnostics::Debug::MiniDumpWithFullMemory
            | windows_sys::Win32::System::Diagnostics::Debug::MiniDumpWithPrivateReadWriteMemory
            | windows_sys::Win32::System::Diagnostics::Debug::MiniDumpWithPrivateWriteCopyMemory) as u32);
        assert_eq!(written(0x1_0843, Kind::AsAsked), Some(0x1_0843));
        assert_eq!(written(0x2, Kind::Nothing), None);
    }

    /// The title's LoadLibrary("dbghelp.dll") is the system's dbghelp and GetProcAddress on it
    /// finds the system's functions – but for MiniDumpWriteDump, which is XCL's.
    #[test]
    fn the_titles_dbghelp_is_the_systems_but_for_its_minidump() {
        if !enabled() {
            return;
        }
        let name = |s: &str| ImportName::Name { hint: 0, name: s.into() };
        let h = crate::resolver::load_library("dbghelp.dll").expect("LoadLibrary(dbghelp.dll)");
        assert_eq!(Some(h), crate::resolver::system_module("dbghelp.dll"));
        assert_eq!(crate::resolver::get_proc_address(h, &name("MiniDumpWriteDump")), Some(minidump_write_dump as *const () as usize));
        let sym = crate::resolver::get_proc_address(h, &name("SymInitialize"));
        assert!(sym.is_some() && sym == system("SymInitialize"));
        // GetModuleHandle answers as the system does – the module, loaded now; NULL while it is
        // not (kernelx's get_module_handle_of_a_real_dll_not_loaded_is_null) –, never XCL's
        // pseudo handle, which knows only MiniDumpWriteDump
        let wide = crate::util::wide("dbghelp.dll");
        let got = unsafe { crate::hle::kernelx::GetModuleHandleW(wide.as_ptr()) };
        assert_eq!(got, h);
        assert_ne!(got, crate::modules::hle_handle(DBGHELP));
    }

    /// A minidump of this process – whose executable carries DWARF, as XCL's does – through the
    /// title's MiniDumpWriteDump: written (Wine's dbghelp divided by zero reading that DWARF and
    /// ended the process), without the process's memory, and dbghelp's options as they were.
    #[test]
    fn a_minidump_of_a_process_with_dwarf_is_written_without_its_memory() {
        use windows_sys::Win32::Storage::FileSystem::{CreateFileW, DeleteFileW, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL};
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId};
        if !enabled() {
            return;
        }
        let path = std::env::temp_dir().join(format!("xcl-minidump-test-{}.dmp", std::process::id()));
        let wide = crate::util::wide(&path.to_string_lossy());
        unsafe {
            let file = CreateFileW(wide.as_ptr(), 0xC000_0000, 0, std::ptr::null(), CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, std::ptr::null_mut());
            assert!(file != windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE);
            let get: unsafe extern "system" fn() -> u32 = std::mem::transmute(system("SymGetOptions").unwrap());
            let before = get();
            // XCL_TITLE_MINIDUMP=0: nothing written, the call fails
            let none = write_minidump(Kind::Nothing, GetCurrentProcess(), GetCurrentProcessId(), file, 0x3, std::ptr::null(), std::ptr::null(), std::ptr::null());
            let refused = windows_sys::Win32::Foundation::GetLastError();
            let mut empty = -1i64;
            windows_sys::Win32::Storage::FileSystem::GetFileSizeEx(file, &mut empty);
            // unset: MiniDumpWithDataSegs | MiniDumpWithFullMemory asked
            let ok = write_minidump(Kind::Bounded, GetCurrentProcess(), GetCurrentProcessId(), file, 0x3, std::ptr::null(), std::ptr::null(), std::ptr::null());
            let mut size = 0i64;
            windows_sys::Win32::Storage::FileSystem::GetFileSizeEx(file, &mut size);
            windows_sys::Win32::Foundation::CloseHandle(file);
            DeleteFileW(wide.as_ptr());
            assert_eq!((none, refused, empty), (0, ERROR_NOT_SUPPORTED, 0), "XCL_TITLE_MINIDUMP=0 writes nothing");
            assert_eq!(ok, 1, "the minidump is written");
            assert!(size > 0 && size < 64 << 20, "{size} bytes: the process's memory left out");
            assert_eq!(get(), before, "dbghelp's options as they were");
        }
    }
}
