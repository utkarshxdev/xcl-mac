//! The host process: started by the launcher with the game's command line. Sets up
//! logging, the VFS, hooks and HLE, maps the title and jumps to its entry point.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::config::Boot;

pub static HOST_MODE: AtomicBool = AtomicBool::new(false);

pub fn host_main(boot_path: &Path) -> i32 {
    let boot: Boot = match std::fs::read_to_string(boot_path).map_err(|e| e.to_string()).and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string())) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("xcl host: cannot read {}: {e}", boot_path.display());
            return 0x7C1_0001;
        }
    };
    crate::log::init(
        Some(&boot.logs_dir().join("xcl.log")),
        crate::log::Level::parse(&boot.config.log_level),
        boot.config.log_to_stderr,
    );
    crate::xlog_info!("XCL {} – host for '{}'", env!("CARGO_PKG_VERSION"), boot.title);
    crate::xlog_info!("game: {} (read-only folder: {})", boot.exe_path.display(), boot.game_root.display());
    crate::xlog_info!("XCL data: {}", boot.data_dir.display());

    if std::env::var_os("XCL_UMA_MB").is_none() && boot.config.uma_mb != 0 {
        std::env::set_var("XCL_UMA_MB", boot.config.uma_mb.to_string());
    }
    crate::state::set_boot(boot.clone());
    // (read before the title runs: kernelx asks it inside the title's VirtualAlloc – `outside`)
    let _ = crate::hle::d3d12x::outside::on();
    // (and so are XCL_SKIP_CS and XCL_SKIP_CS_ROOTS: XCL's views are recorded from the first one
    // without the environment read inside the title's calls – `skip_roots`)
    let _ = crate::hle::d3d12x::skip_roots::on();
    // (and so is XCL_VIEW_CENSUS: the view census's map is made with the shared heap, inside the
    // title's device calls – `view_census`)
    let _ = crate::hle::d3d12x::view_census::on();
    // (and so is XCL_PSO_TIERS: a pipeline's tier in the workers' queue is set at its first bind,
    // inside the title's calls – `pso_async::tier_of` –, and so are the translation cache's folder
    // and debug switches that tier looks up – `pso::translation_lookup`)
    let _ = crate::hle::d3d12x::pso_async::tiers_on();
    let _ = crate::gpu::recomp::pso::translation_lookup();
    // (and so are XCL_FRAME_DUMP_WORLD – the world's first frame is marked inside the title's
    // dispatches, `present::note_world_mark` –, XCL_UPLOAD_STAGING_MB – the title textures' uploads
    // run inside its submits – and XCL_COHERENT_OWN_MB – the coherent window is made inside its first
    // call that asks for unified memory)
    let _ = crate::hle::d3d12x::present::world_dumps();
    let _ = crate::gpu::texture::staging_cap();
    let _ = crate::gpu::uma::own_part();
    // `XCL_ACTIVITY=1`: every 2 s what the title did since (a timeline of where it stops)
    if std::env::var_os("XCL_ACTIVITY").is_some() {
        // what the PC view descriptors name – the textures made for views by address that none
        // names any more – and where the textures' memory is, every 10 s on a thread of its own: its
        // pass (V1 says its ms) takes HEAPS, GLOBAL, MADE and ARENA_OF, which the title's threads
        // hold, so the activity lines' 2-s spacing (tools/cadence.py's "late") and the no-Present
        // line never wait for it
        let _ = std::thread::Builder::new().name("xcl-view-census".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(10));
            for l in crate::hle::d3d12x::view_census_lines() {
                crate::xlog_info!("{l}");
            }
        });
        let _ = std::thread::Builder::new().name("xcl-activity".into()).spawn(|| {
            let snap = || {
                let (p, e) = crate::hle::d3d12x::present::activity();
                let (d, x) = crate::hle::d3d12x::bind::activity();
                let f = crate::hle::d3d12x::frame::activity();
                let (r, b, fail) = crate::hle::dstorage::counters();
                [p, e, d, x, f[0], f[1], f[2], f[3], r, b >> 20, fail]
            };
            let mut last = snap();
            // D3DMetal's count of its video memory is its Metal device's allocated size modulo
            // 4 GiB: unwrapped by its jumps between looks a quarter of a second apart (it moves
            // in blocks of 256 MiB; a world load moved it by 1.8 GiB in one 2 s look)
            let mut unwrap = VideoMemory::default();
            let mut quiet = NoPresent::default();
            // what the coherent window's line said last (it is said when its numbers moved)
            let mut coherent = crate::gpu::uma::CoherentWatch::default();
            // what the host's figures are, once (under Wine the process's commit is not reported)
            if let Some(n) = host_note(crate::util::mac_host(), crate::util::under_wine()) {
                crate::xlog_info!("{n}");
            }
            // activity lines so far: the outside census every 15th (30 s)
            let mut tick = 0u64;
            loop {
                for _ in 0..8 {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    unwrap.look();
                }
                let now = snap();
                let d: Vec<u64> = now.iter().zip(last).map(|(a, b)| a - b).collect();
                crate::xlog_info!(
                    "activity (2 s): {} presents, {} submits, {} draws, {} dispatches, {} frame-event waits ({} timed out), {} frame statistics ({} not flipped); DirectStorage {} requests, {} MB, {} failed",
                    d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10]
                );
                if let Some(l) = crate::hle::d3d12x::pso_async::activity_line() {
                    crate::xlog_info!("{l}");
                    // the workers' queue by tier and kind, DXC, commit waits, first uses, the
                    // programs skipped most – with the pipelines line only
                    crate::xlog_info!("{}", crate::hle::d3d12x::pso_async::queue_line());
                }
                // each pipeline built in this run, the first time a bind got it (1024 a process)
                for l in crate::hle::d3d12x::pso_async::first_use_lines() {
                    crate::xlog_info!("{l}");
                }
                let ms = (crate::log::uptime() * 1000.0) as u64;
                if let Some((secs, since, frozen)) = quiet.look(ms, now[0], crate::hle::d3d12x::pso_async::frozen_ms()) {
                    let held = if crate::waitwatch::on() { crate::waitwatch::in_xcl() } else { crate::hle::d3d12x::pso_async::building() };
                    let line = no_present_line(
                        (secs, since, now[0], frozen),
                        &held,
                        &crate::hle::d3d12x::pso_async::most_skipped(4),
                        &crate::hle::d3d12x::pso_async::waits_since_present(),
                    );
                    crate::xlog_warn!("{line}");
                }
                // where the memory is: the process's commit (under Wine: none), video memory,
                // XCL's parts of it, what the host says
                let counters = process_counters();
                let (local, non_local) = crate::hle::d3d12x::real::video_memory().unwrap_or((0, 0));
                let (arenas, arenas_made) = crate::hle::d3d12x::vram::arena_bytes();
                let (pools, pools_mapped) = crate::hle::d3d12x::sparse::pool_bytes();
                let (pages, page_pools) = crate::hle::d3d12x::vram::page_bytes();
                let (held, let_go, waiting) = crate::hle::d3d12x::deferred_releases();
                let f = MemoryFigures {
                    committed: counters.map_or(0, |c| c.PrivateUsage as u64),
                    local,
                    non_local,
                    pages: pages as u64,
                    page_pools: page_pools as u64,
                    arenas: arenas as u64,
                    arenas_made: arenas_made as u64,
                    pools: pools as u64,
                    pools_mapped: pools_mapped as u64,
                    held,
                    let_go,
                    waiting,
                };
                crate::xlog_info!("{}", memory_line(&f, HostMemory::now(counters.as_ref()).as_ref()));
                // the title's textures in its memory: how they were made, what is kept now, the
                // lazy ones' tiles
                crate::xlog_info!("{}; {}", crate::hle::d3d12x::device_x::creation_stats(), crate::hle::d3d12x::title_textures::census());
                if let Some(l) = crate::hle::d3d12x::lazy_stats() {
                    crate::xlog_info!("{l}");
                }
                crate::xlog_info!("{}", crate::hle::d3d12x::gpu_work_line());
                if let Some(l) = crate::hle::d3d12x::bind::indirect_line() {
                    crate::xlog_info!("{l}");
                }
                if let Some(v) = unwrap.now() {
                    crate::xlog_info!("video memory: {} MB local{} (upload staging {} MB)", v >> 20, if unwrap.wraps { " – unwrapped" } else { "" }, crate::gpu::texture::staging_bytes() >> 20);
                }
                // the coherent window's use, high-water and refused per-draw blocks, when they moved
                // (never makes the window: `uma::made`)
                if let Some(l) = crate::gpu::uma::made().and_then(|u| coherent.look(u, crate::gpu::uma::own_part())) {
                    crate::xlog_info!("{l}");
                }
                tick += 1;
                // the buffers the title placed outside unified memory, every 30 s (when that changed)
                if tick % 15 == 0 {
                    if let Some(l) = crate::hle::d3d12x::outside_census() {
                        crate::xlog_info!("{l}");
                    }
                }
                last = now;
            }
        });
    }
    // `XCL_THREAD_DUMP_AT=s1,s2…`: where every thread is at those seconds (a stalled title)
    if let Ok(v) = std::env::var("XCL_THREAD_DUMP_AT") {
        let at: Vec<f64> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        let _ = std::thread::Builder::new().name("xcl-thread-dump".into()).spawn(move || {
            let t0 = std::time::Instant::now();
            for s in at {
                let left = s - t0.elapsed().as_secs_f64();
                if left > 0.0 {
                    std::thread::sleep(std::time::Duration::from_secs_f64(left));
                }
                crate::eh::dump_threads();
            }
        });
    }
    // `XCL_RUN_SECONDS=n`: the title ends itself after n seconds – the GPU drained, the log and
    // report written (a process killed from outside with GPU work in flight can hang in the driver)
    if let Some(secs) = std::env::var("XCL_RUN_SECONDS").ok().and_then(|v| v.parse::<u64>().ok()) {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            let (shown, presented) = crate::hle::d3d12x::present::counters();
            crate::xlog_info!("XCL_RUN_SECONDS: {secs} s – ending the title ({shown} frames shown, {presented} PresentX calls)");
            crate::report::write_final(None);
            crate::log::flush();
            crate::hle::d3d12x::real::end_title(0);
        });
    }
    crate::stubs::init_db(&boot.config.stub_returns);
    crate::hle::init(&boot.config);
    crate::hle::kernelx::fine_timer();
    crate::loader::set_cache_dir(boot.cache_dir());
    let mut dirs = vec![boot.game_root.clone()];
    if let Some(p) = boot.exe_path.parent() {
        if p != boot.game_root {
            dirs.insert(0, p.to_path_buf());
        }
    }
    crate::resolver::set_search_dirs(dirs);

    let mounts: Vec<(String, String)> = boot.config.mounts.iter().map(|(k, v)| (k.clone(), boot.expand(v))).collect();
    // (the shader cache is XCL's too: on a drive a console mount names it must stay where it is)
    crate::vfs::init(crate::vfs::Vfs::new(&boot.game_root, &boot.data_dir, mounts).own_folder(&crate::gpu::recomp::dxc::cache_dir()));
    let _ = std::fs::create_dir_all(boot.data_dir.join("temp"));

    if let Err(e) = crate::vfs_hooks::install() {
        crate::xlog_error!("VFS: not all hooks installed: {e}");
    }
    if let Err(e) = crate::eh::install_pc_hook() {
        crate::xlog_error!("hook RtlPcToFileHeader: {e} – C++ exceptions in the game may not work");
    }
    crate::eh::install_crash_handler();
    crate::eh::start_probes();
    HOST_MODE.store(true, Ordering::Release);

    let main = match crate::loader::load_main(&boot.exe_path) {
        Ok(m) => m,
        Err(e) => {
            crate::xlog_error!("loading the game failed: {e}");
            crate::report::write_final(Some(format!("loader: {e}")));
            return 0x7C1_0002;
        }
    };
    unsafe { crate::hle::kernelx::adopt_title_hooks(&main) };
    crate::report::write_final(None);
    let code = crate::loader::run_main(&main);
    crate::xlog_info!("game entry point returned code {code}");
    crate::xlog_info!("{}", crate::hle::d3d12x::pso_async::end_line());
    crate::report::write_final(None);
    crate::log::flush();
    code as i32
}

/// A stretch without a Present is said once, after `NO_PRESENT_MS` (`look`).
const NO_PRESENT_MS: u64 = 30_000;

/// The "no Present" line: (its length in s, when it began in s, presents so far, s the process
/// stood still in it), the threads in XCL (`held`), the programs skipped most, and – last, so that
/// what parses the fields before it still finds them – the threads whose binds waited for
/// pipelines since the last Present (`pso_async::waits_since_present`: run 65's thread 472 waited
/// 27.5 s for ~45 in a row, which the merged waits watch showed as one wait of 19.3 s).
fn no_present_line((secs, since, presents, frozen): (u64, f64, u64, u64), held: &[String], most_skipped: &str, waits: &str) -> String {
    format!(
        "activity: no Present for {secs} s (the last by {since:.1} s, {presents} so far; the process stood still {frozen} s of it); threads in XCL: {}; most skipped: {most_skipped}; pipeline waits since the last Present: {waits}",
        if held.is_empty() { "none".to_string() } else { held.join("; ") },
    )
}

#[derive(Default)]
struct NoPresent {
    presents: u64,
    /// when the count last moved (ms), and the process's frozen ms then
    at: u64,
    frozen_at: u64,
    said: bool,
}

impl NoPresent {
    /// At `now` (ms) with `presents` so far and the process frozen `frozen` ms so far: once a
    /// stretch, after `NO_PRESENT_MS`, its length (s), when it began (s) and the s it stood
    /// still in it. Nothing before the title's first Present.
    fn look(&mut self, now: u64, presents: u64, frozen: u64) -> Option<(u64, f64, u64)> {
        if presents != self.presents {
            *self = NoPresent { presents, at: now, frozen_at: frozen, said: false };
            return None;
        }
        if presents == 0 || self.said || now.saturating_sub(self.at) < NO_PRESENT_MS {
            return None;
        }
        self.said = true;
        Some((now.saturating_sub(self.at) / 1000, self.at as f64 / 1000.0, frozen.saturating_sub(self.frozen_at) / 1000))
    }
}

/// The local video memory D3DMetal reports, unwrapped: it gives its Metal device's allocated size
/// truncated to 32 bits (`DXGIAdapter::QueryVideoMemoryInfo`, a MOV EAX, EAX), so a fall of more
/// than 2 GiB between two looks is a wrap upward, a rise of more than 2 GiB after a wrap one
/// downward. Elsewhere the figure is as given.
#[derive(Default)]
struct VideoMemory {
    last: Option<u64>,
    wrapped: u64,
    /// unwrapping (a Mac host)
    wraps: bool,
}

impl VideoMemory {
    fn look(&mut self) {
        let Some((local, _)) = crate::hle::d3d12x::real::video_memory() else { return };
        self.wraps = crate::util::mac_host();
        if self.wraps {
            if let Some(last) = self.last {
                if local + (2 << 30) < last {
                    self.wrapped += 1;
                } else if local > last + (2 << 30) && self.wrapped > 0 {
                    self.wrapped -= 1;
                }
            }
        }
        self.last = Some(local);
    }

    fn now(&self) -> Option<u64> {
        self.last.map(|l| if self.wraps { l + (self.wrapped << 32) } else { l })
    }
}

/// What the host says of its memory (the memory line's end): GlobalMemoryStatusEx's load,
/// physical memory and commit (available, total), GetProcessMemoryInfo's working set and its
/// peak (bytes). Under Wine on a Mac (CrossOver 26.3's kernelbase and ntdll): physical available
/// is free + inactive pages, commit is physical memory + swap (available: physical available +
/// free swap), the load is 100 − physical available in %, the working set is the task's resident
/// memory (not macOS's footprint: compressed memory is not in it); figures at most a second old
/// (Wine keeps them that long). ullAvailVirtual is left out: Wine gives the address space less the
/// working set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HostMemory {
    load: u32,
    /// (available, total)
    phys: (u64, u64),
    commit: (u64, u64),
    /// (working set, its peak); None: GetProcessMemoryInfo failed
    working_set: Option<(u64, u64)>,
}

impl HostMemory {
    /// Now (None: GlobalMemoryStatusEx failed); `c`: the process's counters.
    fn now(c: Option<&windows_sys::Win32::System::ProcessStatus::PROCESS_MEMORY_COUNTERS_EX>) -> Option<HostMemory> {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
            return None;
        }
        Some(HostMemory {
            load: m.dwMemoryLoad,
            phys: (m.ullAvailPhys, m.ullTotalPhys),
            commit: (m.ullAvailPageFile, m.ullTotalPageFile),
            working_set: c.map(|c| (c.WorkingSetSize as u64, c.PeakWorkingSetSize as u64)),
        })
    }

    /// "host: load 72%, physical 6787 of 24576 MB available, commit 7490 of 27648 MB available,
    /// working set 3612 MB (peak 9876 MB)"
    fn clause(&self) -> String {
        let mb = |b: u64| b >> 20;
        let mut s = format!(
            "host: load {}%, physical {} of {} MB available, commit {} of {} MB available",
            self.load, mb(self.phys.0), mb(self.phys.1), mb(self.commit.0), mb(self.commit.1)
        );
        if let Some((ws, peak)) = self.working_set {
            s.push_str(&format!(", working set {} MB (peak {} MB)", mb(ws), mb(peak)));
        }
        s
    }
}

/// The process's memory counters (None: the call failed). Wine fills the fields before
/// PrivateUsage only (its GetProcessMemoryInfo asks ntdll for VM_COUNTERS): 0 there.
fn process_counters() -> Option<windows_sys::Win32::System::ProcessStatus::PROCESS_MEMORY_COUNTERS_EX> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = std::mem::size_of_val(&c) as u32;
        (K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c as *mut _ as *mut _, c.cb) != 0).then_some(c)
    }
}

/// The one-time line saying what the host's figures are (None: not under Wine).
fn host_note(mac: bool, wine: bool) -> Option<&'static str> {
    if mac {
        Some("host memory (Wine on a Mac): physical available = free + inactive pages, commit = physical memory + swap (available: physical available + free swap), load = 100 − physical available in %, working set = resident memory (not the footprint: compressed memory is not in it); the process's commit is not reported (the 0 MB committed by the process of the memory lines), nor available virtual memory (Wine gives the address space less the working set)")
    } else if wine {
        Some("host memory (Wine): the host's figures as Wine gives them; the process's commit is not reported (the 0 MB committed by the process of the memory lines)")
    } else {
        None
    }
}

/// The memory line's figures (bytes).
#[derive(Default)]
struct MemoryFigures {
    committed: u64,
    local: u64,
    non_local: u64,
    pages: u64,
    page_pools: u64,
    arenas: u64,
    arenas_made: u64,
    pools: u64,
    pools_mapped: u64,
    held: u64,
    let_go: u64,
    waiting: usize,
}

/// "memory: …": the fields the analyses read, as before (`memlines.py`: up to "waiting"), the
/// host's at the end.
fn memory_line(f: &MemoryFigures, host: Option<&HostMemory>) -> String {
    let mb = |b: u64| b >> 20;
    let mut s = format!(
        "memory: {} MB committed by the process; video memory {} MB local, {} MB non-local; target pages {} MB (pools {} MB); arenas {} MB in use, {} MB made; sparse pools {} MB ({} MB mapped); deferred releases: {} held so far, {} let go, {} waiting",
        mb(f.committed), mb(f.local), mb(f.non_local), mb(f.pages), mb(f.page_pools), mb(f.arenas), mb(f.arenas_made), mb(f.pools), mb(f.pools_mapped), f.held, f.let_go, f.waiting
    );
    if let Some(h) = host {
        s.push_str("; ");
        s.push_str(&h.clause());
    }
    s
}

#[cfg(test)]
mod no_present_tests {
    use super::*;

    /// A stretch without a Present is said once, 30 s after the last one, with the time the
    /// process stood still in it – never before the first Present.
    #[test]
    fn a_stretch_without_a_present_is_said_once_after_30_s() {
        let mut q = NoPresent::default();
        for t in (0..=60_000u64).step_by(2000) {
            assert_eq!(q.look(t, 0, 0), None, "no Present yet at {t} ms");
        }
        let mut presents = 0;
        for t in (62_000..=100_000u64).step_by(2000) {
            presents += 60;
            assert_eq!(q.look(t, presents, 0), None, "presents at {t} ms");
        }
        // none from 100 s on; the process frozen 7 s of it
        let mut said = Vec::new();
        for t in (102_000..=200_000u64).step_by(2000) {
            let frozen = if t >= 120_000 { 7_000 } else { 0 };
            if let Some(l) = q.look(t, presents, frozen) {
                said.push((t, l));
            }
        }
        assert_eq!(said, vec![(130_000, (30, 100.0, 7))], "once, 30 s after the last Present");
        // presents again, then none from 202 s on
        presents += 1;
        let mut said = Vec::new();
        for t in (202_000..=300_000u64).step_by(2000) {
            if let Some(l) = q.look(t, presents, 7_000) {
                said.push((t, l));
            }
        }
        assert_eq!(said, vec![(232_000, (30, 202.0, 0))], "once more for the next stretch");
    }

    /// The "no Present" line keeps its text up to "most skipped: …" as before 0023.1 (the run
    /// scripts' events find it by "activity: no Present for") and names the pipeline waits since
    /// the last Present after it.
    #[test]
    fn the_no_present_line_names_the_pipeline_waits_last() {
        let held = ["thread 472 in XCL: waiting for a pipeline still being built for 9.4 s".to_string()];
        let waits = "thread 472 waited 27.5 s for 45 pipelines";
        assert_eq!(
            no_present_line((30, 160.8, 2430, 0), &held, "56c0cd3b82a00c6e ×2", waits),
            "activity: no Present for 30 s (the last by 160.8 s, 2430 so far; the process stood still 0 s of it); threads in XCL: thread 472 in XCL: waiting for a pipeline still being built for 9.4 s; most skipped: 56c0cd3b82a00c6e ×2; pipeline waits since the last Present: thread 472 waited 27.5 s for 45 pipelines"
        );
        assert!(no_present_line((31, 1.0, 5, 2), &[], "none", "none").ends_with("threads in XCL: none; most skipped: none; pipeline waits since the last Present: none"));
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;

    /// The memory line keeps the fields the analyses read up to "waiting" (`memlines.py`), as
    /// 0022 wrote them, and ends with what the host says; the one-time note says what Wine's
    /// figures are on a Mac, a sentence of its own on another Wine host, nothing natively.
    #[test]
    fn the_memory_line_keeps_its_fields_and_ends_with_the_hosts() {
        let m = |n: u64| n << 20;
        let f = MemoryFigures {
            committed: 0,
            local: m(3651),
            non_local: 0,
            pages: 0,
            page_pools: 0,
            arenas: m(1823),
            arenas_made: m(1890),
            pools: m(1088),
            pools_mapped: m(1058),
            held: 125,
            let_go: 125,
            waiting: 0,
        };
        let h = HostMemory { load: 72, phys: (m(6787), m(24576)), commit: (m(7490), m(27648)), working_set: Some((m(3612), m(9876))) };
        assert_eq!(
            memory_line(&f, Some(&h)),
            "memory: 0 MB committed by the process; video memory 3651 MB local, 0 MB non-local; target pages 0 MB (pools 0 MB); arenas 1823 MB in use, 1890 MB made; sparse pools 1088 MB (1058 MB mapped); deferred releases: 125 held so far, 125 let go, 0 waiting; host: load 72%, physical 6787 of 24576 MB available, commit 7490 of 27648 MB available, working set 3612 MB (peak 9876 MB)"
        );
        // 0022's line, word for word
        let old = format!(
            "memory: {} MB committed by the process; video memory {} MB local, {} MB non-local; target pages {} MB (pools {} MB); arenas {} MB in use, {} MB made; sparse pools {} MB ({} MB mapped); deferred releases: {} held so far, {} let go, {} waiting",
            0, 3651, 0, 0, 0, 1823, 1890, 1088, 1058, 125, 125, 0
        );
        assert_eq!(memory_line(&f, None), old, "no host figures: 0022's line");
        let c = HostMemory { working_set: None, ..h }.clause();
        assert_eq!(c, "host: load 72%, physical 6787 of 24576 MB available, commit 7490 of 27648 MB available");
        assert!(host_note(true, true).is_some_and(|n| n.starts_with("host memory (Wine on a Mac): ") && n.contains("free + inactive pages")));
        assert_eq!(
            host_note(false, true),
            Some("host memory (Wine): the host's figures as Wine gives them; the process's commit is not reported (the 0 MB committed by the process of the memory lines)")
        );
        assert_eq!(host_note(false, false), None, "natively: nothing to say");
    }

    /// What the host gives here lies within its totals: physical memory of a GiB or more, the
    /// figures available no more than their totals, a load in %, a working set no more than its
    /// peak (under Wine on a Mac: the task's resident memory and its peak).
    #[test]
    fn the_host_reports_its_memory_within_its_totals() {
        let h = HostMemory::now(process_counters().as_ref()).expect("GlobalMemoryStatusEx");
        assert!(h.phys.1 >= 1 << 30, "{h:?}");
        assert!(h.phys.0 <= h.phys.1 && h.commit.0 <= h.commit.1, "{h:?}");
        assert!(h.load <= 100, "{h:?}");
        let (ws, peak) = h.working_set.expect("GetProcessMemoryInfo");
        assert!(0 < ws && ws <= peak, "{h:?}");
    }
}
