//! d3d12_xs.dll – D3D12.X.
//!
//! Backends:
//! * `real` (default): genuine PC D3D12 objects from the GPU driver with extended
//!   vtables (PC methods go straight to the driver, console-only slots are guarded and
//!   logged), shader capture, fallback pipeline states, presentation window.
//! * `null`: stand-in objects that render nothing (`graphics = "null"` in xcl.toml or
//!   when no D3D12 device can be created).

#![allow(non_snake_case)]

mod alloc_pool;
pub mod bind;
pub mod compose;
pub mod console_heap;
pub mod console_list;
pub mod device_x;
pub mod dxgi_device;
mod cpu_writes;
/// local diagnostic (see `cpu_writes::probe_line`)
pub fn cpu_writes_probe() -> String {
    cpu_writes::probe_line()
}
mod fence_x;
pub mod frame;
pub mod gpu_views;
pub mod guard;
pub mod indirect;
mod late_release;
mod lazy_tex;
pub(crate) mod outside;
pub(crate) mod skip_roots;
mod stall;

/// The deferred releases' counters (references held so far, let go so far, held now).
pub(crate) fn deferred_releases() -> (u64, u64, usize) {
    late_release::stats()
}

/// The lazy title textures' line for the activity log (None: off, none made).
pub(crate) fn lazy_stats() -> Option<String> {
    lazy_tex::stats()
}
pub(crate) mod view_census;

/// The views' census lines for the activity log (`view_census::lines`: every 10 s).
pub(crate) fn view_census_lines() -> Vec<String> {
    view_census::lines()
}
pub mod layout;
pub mod list_x;
pub mod null;
pub mod present;
pub mod pso_async;
pub mod real;
pub mod sparse;
pub mod title_list;
pub mod title_textures;
pub mod vram;

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::util::{HRESULT, S_OK};

/// data export: titles pass `&IID_ID3D12Device` to D3D12XboxCreateDevice / QueryInterface
static IID_ID3D12_DEVICE: windows::core::GUID = windows::core::GUID::from_u128(0x189819f1_1db6_4b57_be54_1821339b85f7);

pub fn exports() -> Vec<(&'static str, usize)> {
    let mut v = exports_fns();
    v.push(("IID_ID3D12Device", &IID_ID3D12_DEVICE as *const _ as usize));
    v
}

fn exports_fns() -> Vec<(&'static str, usize)> {
    crate::hle_exports![
        D3D12CreateDevice,
        D3D12XboxCreateDevice,
        D3D12GetDebugInterface,
        D3D12SerializeRootSignature,
        D3D12SerializeVersionedRootSignature,
        D3D12CreateRootSignatureDeserializer,
        D3D12CreateVersionedRootSignatureDeserializer,
        D3D12EnableExperimentalFeatures,
        D3D12GetInterface,
        D3D10CreateBlob,
        D3D12XboxSetProcessDebugFlags,
        D3D12ConfigureVirtualMemoryX,
    ]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Real,
    Null,
}

/// Decided once: the real backend unless disabled or the driver refuses.
pub fn backend() -> Backend {
    static B: OnceLock<Backend> = OnceLock::new();
    *B.get_or_init(|| {
        let cfg = crate::state::config();
        if cfg.graphics.eq_ignore_ascii_case("null") {
            crate::xlog_info!("D3D12.X: backend 'null' (from the config)");
            return Backend::Null;
        }
        match real::init() {
            Ok(desc) => {
                crate::xlog_info!("D3D12.X: backend 'real' – {desc}");
                Backend::Real
            }
            Err(e) => {
                crate::xlog_warn!("D3D12.X: could not create a D3D12 device ({e}) – switching to the fallback device");
                Backend::Null
            }
        }
    })
}

/// Call a function of the system d3d12.dll by name.
unsafe fn sys(name: &str) -> Option<usize> {
    crate::resolver::system_proc("d3d12.dll", &crate::pe::ImportName::Name { hint: 0, name: name.into() })
}

macro_rules! forward {
    ($name:literal, $ty:ty, $null:expr, ($($a:ident),*)) => {{
        if backend() == Backend::Real {
            if let Some(f) = sys($name) {
                let f: $ty = std::mem::transmute(f);
                return f($($a),*);
            }
        }
        $null($($a),*)
    }};
}

pub unsafe extern "system" fn D3D12CreateDevice(adapter: *mut c_void, fl: u32, riid: *const c_void, ppv: *mut *mut c_void) -> HRESULT {
    if backend() == Backend::Real {
        return real::create_device(riid, ppv);
    }
    null::D3D12CreateDevice(adapter, fl, riid, ppv)
}

pub unsafe extern "system" fn D3D12XboxCreateDevice(adapter: *mut c_void, params: *const c_void, riid: *const c_void, ppv: *mut *mut c_void) -> HRESULT {
    // D3D12XBOX_CREATE_DEVICE_PARAMETERS: the first word is the SDK version the title was
    // built with (the console's vtable layouts follow it)
    if !params.is_null() && crate::gpu::shader::readable(params as usize, 32) {
        let w: Vec<u32> = (0..8).map(|k| (params as *const u32).add(k).read_unaligned()).collect();
        crate::xlog_info!("D3D12XboxCreateDevice: parameters {w:x?} (SDK version {})", w[0]);
    }
    if backend() == Backend::Real {
        return real::create_device(riid, ppv);
    }
    null::D3D12XboxCreateDevice(adapter, params, riid, ppv)
}

pub unsafe extern "system" fn D3D12GetDebugInterface(riid: *const c_void, ppv: *mut *mut c_void) -> HRESULT {
    forward!("D3D12GetDebugInterface", unsafe extern "system" fn(*const c_void, *mut *mut c_void) -> HRESULT, null::D3D12GetDebugInterface, (riid, ppv))
}

pub unsafe extern "system" fn D3D12SerializeRootSignature(d: *const c_void, v: u32, blob: *mut *mut c_void, err: *mut *mut c_void) -> HRESULT {
    forward!(
        "D3D12SerializeRootSignature",
        unsafe extern "system" fn(*const c_void, u32, *mut *mut c_void, *mut *mut c_void) -> HRESULT,
        null::D3D12SerializeRootSignature,
        (d, v, blob, err)
    )
}

pub unsafe extern "system" fn D3D12SerializeVersionedRootSignature(d: *const c_void, blob: *mut *mut c_void, err: *mut *mut c_void) -> HRESULT {
    let mut own_err: *mut c_void = std::ptr::null_mut();
    let e = if err.is_null() { &mut own_err as *mut _ } else { err };
    // console-only root signature flags (seen: 0x3000000 from XboxBvhBuilder.dll) – Windows
    // rejects unknown bits; the flags sit at +40 in every version of the desc (48 bytes)
    const PC_FLAGS: u32 = 0xFFF;
    let mut copy = [0u8; 48];
    let mut d = d;
    if !d.is_null() && *(d as *const u8).add(40).cast::<u32>() & !PC_FLAGS != 0 {
        std::ptr::copy_nonoverlapping(d as *const u8, copy.as_mut_ptr(), 48);
        let f = copy.as_mut_ptr().add(40).cast::<u32>();
        crate::xlog_info!("D3D12SerializeVersionedRootSignature: console flags {:#x} dropped", *f & !PC_FLAGS);
        *f &= PC_FLAGS;
        d = copy.as_ptr() as *const c_void;
    }
    type Serialize = unsafe extern "system" fn(*const c_void, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
    let hr = match sys("D3D12SerializeVersionedRootSignature").filter(|_| backend() == Backend::Real) {
        Some(f) => std::mem::transmute::<_, Serialize>(f)(d, blob, e),
        None => null::D3D12SerializeVersionedRootSignature(d, blob, e),
    };
    if hr < 0 && !d.is_null() {
        // D3D12_VERSIONED_ROOT_SIGNATURE_DESC: version, then (1.1 / 1.2) parameters, samplers, flags
        let w = |o: usize| *(d as *const u8).add(o).cast::<u32>();
        let text = blob_text(*e);
        crate::xlog_warn!(
            "D3D12SerializeVersionedRootSignature: {hr:#x} (version {}, parameters {}, samplers {}, flags {:#x}): {text}",
            w(0),
            w(8),
            w(24),
            w(40)
        );
    }
    if err.is_null() && !own_err.is_null() {
        blob_release(own_err);
    }
    hr
}

/// text of an ID3DBlob (error messages)
unsafe fn blob_text(b: *mut c_void) -> String {
    if b.is_null() {
        return String::new();
    }
    let vt = *(b as *const *const usize);
    let ptr: unsafe extern "system" fn(*mut c_void) -> *const u8 = std::mem::transmute(*vt.add(3));
    let len: unsafe extern "system" fn(*mut c_void) -> usize = std::mem::transmute(*vt.add(4));
    String::from_utf8_lossy(std::slice::from_raw_parts(ptr(b), len(b))).trim_end_matches('\0').trim().to_string()
}

unsafe fn blob_release(b: *mut c_void) {
    let vt = *(b as *const *const usize);
    let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(2));
    release(b);
}

pub unsafe extern "system" fn D3D12CreateRootSignatureDeserializer(d: *const c_void, l: usize, r: *const c_void, ppv: *mut *mut c_void) -> HRESULT {
    forward!(
        "D3D12CreateRootSignatureDeserializer",
        unsafe extern "system" fn(*const c_void, usize, *const c_void, *mut *mut c_void) -> HRESULT,
        null::D3D12CreateRootSignatureDeserializer,
        (d, l, r, ppv)
    )
}

pub unsafe extern "system" fn D3D12CreateVersionedRootSignatureDeserializer(d: *const c_void, l: usize, r: *const c_void, ppv: *mut *mut c_void) -> HRESULT {
    forward!(
        "D3D12CreateVersionedRootSignatureDeserializer",
        unsafe extern "system" fn(*const c_void, usize, *const c_void, *mut *mut c_void) -> HRESULT,
        null::D3D12CreateVersionedRootSignatureDeserializer,
        (d, l, r, ppv)
    )
}

pub unsafe extern "system" fn D3D12EnableExperimentalFeatures(n: u32, i: *const c_void, c: *mut c_void, s: *mut u32) -> HRESULT {
    forward!(
        "D3D12EnableExperimentalFeatures",
        unsafe extern "system" fn(u32, *const c_void, *mut c_void, *mut u32) -> HRESULT,
        null::D3D12EnableExperimentalFeatures,
        (n, i, c, s)
    )
}

pub unsafe extern "system" fn D3D12GetInterface(clsid: *const c_void, riid: *const c_void, ppv: *mut *mut c_void) -> HRESULT {
    forward!(
        "D3D12GetInterface",
        unsafe extern "system" fn(*const c_void, *const c_void, *mut *mut c_void) -> HRESULT,
        null::D3D12GetInterface,
        (clsid, riid, ppv)
    )
}

pub unsafe extern "system" fn D3D10CreateBlob(size: usize, out: *mut *mut c_void) -> HRESULT {
    null::D3D10CreateBlob(size, out)
}

pub unsafe extern "system" fn D3D12XboxSetProcessDebugFlags(_flags: u32) -> HRESULT {
    S_OK
}

/// How the console splits the title's GPU virtual address space (a 32-byte configuration;
/// the retail game's second dword is a count of 16 GiB units + 2). The PC's GPU addresses come from its
/// own device, so there is nothing to configure – but a title asserts (`int3`) on a failure.
pub unsafe extern "system" fn D3D12ConfigureVirtualMemoryX(config: *const c_void) -> HRESULT {
    if !config.is_null() && crate::gpu::shader::readable(config as usize, 32) {
        let w: Vec<u32> = (0..8).map(|k| (config as *const u32).add(k).read_unaligned()).collect();
        crate::xlog_info!("D3D12ConfigureVirtualMemoryX: {w:x?} – accepted (nothing to configure on the PC)");
    }
    S_OK
}

/// (diagnostic `XCL_WATCH_WAITS`) title fences whose completed value lags what a queue was told.
pub fn fences_pending() -> String {
    fence_x::pending_summary()
}

/// (`XCL_ACTIVITY`, every 30 s) the buffers the title placed outside unified memory, when that
/// changed (`outside`).
pub(crate) fn outside_census() -> Option<String> {
    outside::census_line()
}

/// (`XCL_ACTIVITY`) translated compute ExecuteIndirect so far and how many had their group
/// counts checked (`indirect::Sanitize`), dispatches not recorded (`XCL_SKIP_CS`),
/// ExecuteIndirect recorded and in lists submitted by kind and with arguments outside unified
/// memory (`indirect_lists`), views given an empty descriptor by kind (`outside`), acceleration
/// structures outside unified memory, views by address, buffer V#s new in the heaps outside
/// unified memory.
pub fn gpu_work_line() -> String {
    let (_, rtas) = real::outside_uma_views();
    let census = indirect::census_on().then(indirect::census_snapshot);
    work_line(stall::counts(), indirect_lists(census.as_ref(), stall::indirect_counts()), &outside::views(), rtas)
}

/// ExecuteIndirect of translated pipelines (compute, draws) by place of their arguments
/// (`stall::Args::index`): recorded into lists, and in lists submitted. Recorded is the census's
/// (`indirect::census`: every one of a translated pipeline, counted with its fate) of those checked
/// first or sent as they were – the ones that entered a list, the same event the lists count for
/// their submissions (`stall::indirect_counts`); one that failed or that `XCL_INDIRECT_OWN=skip`
/// kept back never did. Err: either half is not counted (`census`: None – `XCL_INDIRECT_CENSUS=0`;
/// the other's switch).
fn indirect_lists(census: Option<&indirect::CensusSnapshot>, submitted: Result<[[u64; 4]; 2], &'static str>) -> Result<([[u64; 4]; 2], [[u64; 4]; 2]), &'static str> {
    use indirect::Fate;
    let c = census.ok_or("XCL_INDIRECT_CENSUS=0")?;
    let recorded = std::array::from_fn(|k| std::array::from_fn(|p| c.n[k][p][Fate::Checked as usize] + c.n[k][p][Fate::AsIs as usize]));
    Ok((recorded, submitted?))
}

/// The line itself. Its start is what the run scripts read, and it must not change:
/// "GPU work so far: N translated compute ExecuteIndirect (N with".
fn work_line(c: [u64; 3], indirect: Result<([[u64; 4]; 2], [[u64; 4]; 2]), &'static str>, v: &outside::Views, rtas: u64) -> String {
    let own = stall::Args::Own.index();
    let sum = |m: &[[u64; 4]; 2], g: usize| m[g].iter().sum::<u64>();
    let lists = match indirect {
        Ok((r, s)) => format!(
            "ExecuteIndirect recorded / in lists submitted: compute {} / {} ({} / {} with arguments outside unified memory), draws {} / {} ({} / {} outside)",
            sum(&r, 0), sum(&s, 0), r[0][own], s[0][own], sum(&r, 1), sum(&s, 1), r[1][own], s[1][own]
        ),
        Err(why) => format!("ExecuteIndirect recorded / in lists submitted: not counted ({why})"),
    };
    let mut line = format!(
        "GPU work so far: {} translated compute ExecuteIndirect ({} with their group counts checked), {} dispatches not recorded (XCL_SKIP_CS); {lists}; views given an empty descriptor: {}, {rtas} acceleration structures outside unified memory (an empty BVH descriptor each); {}",
        c[0], c[1], c[2], v.empty_clause(), v.by_address_clause()
    );
    if let Some(h) = v.heap_clause() {
        line.push_str("; ");
        line.push_str(&h);
    }
    line
}

/// (diagnostic `XCL_WATCH_WAITS`) pipelines built and failed.
pub fn pso_probe() -> String {
    pso_async::probe_line()
}

/// Local experiment (`XCL_SERIALIZE_TILES=1`, off by default; a Mac only): XCL's tile mappings
/// (`vram`, `sparse`) and its submissions to D3DMetal (sparse uploads and readbacks, title
/// texture uploads, the title's ExecuteCommandLists) one at a time. GTA VI 1.0.2.1 stopped at
/// its first loading screen with its render thread inside D3DMetal on the sparse readback
/// queue and its streaming thread inside D3DMetal unmapping tiles, both held for good in a
/// wait of D3DMetal's own. Serializing these did not keep it from stopping (it stopped with
/// both threads outside them): kept as a switch. Reentrant on a thread; CPU waits for the GPU
/// stay outside.
pub(crate) struct D3dOps(Option<std::sync::MutexGuard<'static, ()>>, bool);

impl Drop for D3dOps {
    fn drop(&mut self) {
        if self.1 {
            D3D_OPS_DEPTH.with(|d| d.set(d.get() - 1));
        }
    }
}

thread_local! {
    static D3D_OPS_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(crate) fn d3d_ops() -> D3dOps {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if !*ON.get_or_init(|| crate::util::mac_host() && std::env::var("XCL_SERIALIZE_TILES").is_ok_and(|v| v.trim() == "1")) {
        return D3dOps(None, false);
    }
    let outer = D3D_OPS_DEPTH.with(|d| {
        let v = d.get();
        d.set(v + 1);
        v == 0
    });
    D3dOps(outer.then(|| LOCK.lock().unwrap_or_else(|e| e.into_inner())), true)
}

#[cfg(test)]
mod work_line_tests {
    use super::*;

    /// The figures of `outside`'s test of its clauses.
    fn views() -> outside::Views {
        outside::Views { all: 3713, kinds: [3500, 100, 0, 113, 0], no_address: 12, shapeless_buffers: [110, 104], pages: Some((412, false)), by_address: [7, 2, 0], heap: Some((52, 3, 31, false)) }
    }

    /// The `GPU work so far` line as run 65's tools read it: every field in its place, and 0022's
    /// start – what run64_events.sh and E's status match, and the `XCL_SKIP_CS` that keeps the
    /// line out of the events – unchanged before the new clauses.
    #[test]
    fn the_gpu_work_line_keeps_the_prefix_the_run_scripts_read() {
        let lists = Ok(([[16, 0, 300, 13], [6, 0, 26, 0]], [[3, 0, 38, 0], [1, 0, 9, 0]]));
        let line = work_line([329, 329, 4], lists, &views(), 5);
        assert_eq!(
            line,
            "GPU work so far: 329 translated compute ExecuteIndirect (329 with their group counts checked), 4 dispatches not recorded (XCL_SKIP_CS); ExecuteIndirect recorded / in lists submitted: compute 329 / 41 (300 / 38 with arguments outside unified memory), draws 32 / 10 (26 / 9 outside); views given an empty descriptor: 3713 (outside unified memory: 3500 buffer SRVs, 100 buffer UAVs, 0 CBVs, 12 of them of no title address – they name 412 pages of 64 KiB; shapes XCL cannot describe: 113 SRVs, 0 UAVs, 110 of them of buffers, 104 of those in unified memory), 5 acceleration structures outside unified memory (an empty BVH descriptor each); views by address: 7 buffers outside unified memory (2 below 4 GiB: read from window 0, written nowhere), 0 textures XCL could not make; buffer V#s new in the heaps at submits: 52 outside unified memory (3 below 4 GiB), their bases on 31 pages of 64 KiB"
        );
        // 0022's line with the same figures
        let old = format!(
            "GPU work so far: {} translated compute ExecuteIndirect ({} with their group counts checked), {} dispatches not recorded (XCL_SKIP_CS); views given an empty descriptor: {} (buffers outside unified memory, shapes XCL cannot describe), {} acceleration structures outside unified memory (an empty BVH descriptor each)",
            329, 329, 4, 3713, 5
        );
        let to = |s: &str, end: &str| s[..s.find(end).unwrap() + end.len()].to_string();
        assert_eq!(to(&line, "(329 with"), to(&old, "(329 with"), "the start the run scripts read");
        assert_eq!(to(&line, "(XCL_SKIP_CS); "), to(&old, "(XCL_SKIP_CS); "), "0022's fields before the new ones");
        let off = work_line([329, 329, 4], Err("XCL_INDIRECT_SUBMITTED=0"), &views(), 5);
        assert!(off.contains("; ExecuteIndirect recorded / in lists submitted: not counted (XCL_INDIRECT_SUBMITTED=0); views given"), "{off}");
        let none = work_line([329, 329, 4], lists, &outside::Views { heap: None, ..views() }, 5);
        assert!(none.ends_with("textures XCL could not make"), "{none}");
    }

    /// "Recorded" is what entered a list – the census's ExecuteIndirect checked first or sent as
    /// they were, not those that failed or that XCL_INDIRECT_OWN=skip kept back – the same event the
    /// lists count for their submissions; either half not counted says which switch, on the line
    /// too.
    #[test]
    fn recorded_is_what_entered_a_list() {
        use indirect::Fate;
        let mut c = indirect::CensusSnapshot::default();
        for k in 0..2 {
            for p in 0..4 {
                let unit = (1 + p + 4 * k) as u64;
                c.n[k][p][Fate::AsIs as usize] = unit;
                c.n[k][p][Fate::Checked as usize] = 10 * unit;
                c.n[k][p][Fate::SkippedOwn as usize] = 100 * unit;
                c.n[k][p][Fate::Failed as usize] = 1000 * unit;
            }
        }
        let submitted = [[1, 2, 3, 4], [5, 6, 7, 8]];
        let recorded: [[u64; 4]; 2] = std::array::from_fn(|k| std::array::from_fn(|p| 11 * (1 + p + 4 * k) as u64));
        assert_eq!(indirect_lists(Some(&c), Ok(submitted)), Ok((recorded, submitted)), "checked and as they were, by kind and place");
        assert_eq!(indirect_lists(None, Ok(submitted)), Err("XCL_INDIRECT_CENSUS=0"));
        assert_eq!(indirect_lists(Some(&c), Err("XCL_INDIRECT_SUBMITTED=0")), Err("XCL_INDIRECT_SUBMITTED=0"));
        // the line of this process: the switch that keeps a half from being counted
        let line = gpu_work_line();
        let why = if !indirect::census_on() {
            Some("XCL_INDIRECT_CENSUS=0")
        } else if !stall::on() {
            Some("XCL_GPU_STALL_WATCH=0")
        } else if !stall::indirect_on() {
            Some("XCL_INDIRECT_SUBMITTED=0")
        } else {
            None
        };
        match why {
            Some(w) => assert!(line.contains(&format!("; ExecuteIndirect recorded / in lists submitted: not counted ({w}); ")), "{line}"),
            None => assert!(line.contains("; ExecuteIndirect recorded / in lists submitted: compute "), "{line}"),
        }
    }
}
