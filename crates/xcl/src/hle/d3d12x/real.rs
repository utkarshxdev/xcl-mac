//! Real D3D12.X backend: the title gets genuine D3D12 objects from the PC driver.
//!
//! Every object handed to the title is "adopted": its vtable pointer is replaced with
//! an extended copy:
//!
//! ```text
//! ext[-1]                 original vtable (for calling originals)
//! ext[0 .. public)        original PC methods (a few overridden, see below)
//! ext[public .. internal) guard thunks: runtime/DXGI calls → original internal virtual,
//!                         calls from the game image → logged as console-only method
//! ext[internal .. +64)    logging stubs (console-only methods past the end)
//! ```
//!
//! Overrides: QueryInterface (logs unknown IIDs), every Create* on the device (adopts
//! the new object, retries with the PC IID when the console one is unknown, captures
//! shaders, builds fallback pipeline states when console shaders are rejected),
//! CreateRenderTargetView / OMSetRenderTargets / ExecuteCommandLists (presentation).

#![allow(non_snake_case)]

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use serde::Serialize;
use windows::core::{Interface, PCSTR};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows_sys::core::GUID;

use super::layout::{self, Iface};
use crate::stubs;
use crate::util::{HRESULT, E_FAIL, E_INVALIDARG, E_NOINTERFACE, S_FALSE, S_OK};

const DLL: &str = "d3d12_xs.dll";
const EXTRA_SLOTS: usize = 64;
const MAX_SCAN: usize = 512;
/// Words of the host's own table mirrored in front of an extended vtable. A C++ object's
/// table pointer is also the way to the words in front of the table: type information and
/// offset-to-top (Itanium ABI) or the RTTI locator (MSVC), and before those the virtual-base
/// and virtual-call offsets of a class with virtual inheritance. A host that runs
/// `dynamic_cast` on an object it is handed, or adjusts `this` through those offsets (Apple's
/// D3DMetal does both), reads them through the object's table pointer.
const PREFIX: usize = 16;
/// Words in front of an extended vtable: the original table's address, then the mirror.
const HDR: usize = PREFIX + 1;
/// words of a native host's method table kept after the public methods (see `class_for`)
const NATIVE_HOST_TAIL: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    Device,
    CommandQueue,
    CommandAllocator,
    CommandList,
    /// the console's DMA (copy) list, ID3D12XboxDmaCommandList: a PC list with the console's
    /// shorter vtable (`console_remap`)
    DmaList,
    Fence,
    DescriptorHeap,
    Resource,
    Heap,
    PipelineState,
    RootSignature,
    QueryHeap,
    CommandSignature,
    PipelineLibrary,
    StateObject,
    ShaderCacheSession,
}

impl Kind {
    pub fn base(self) -> &'static str {
        match self {
            Kind::Device => "ID3D12Device",
            Kind::CommandQueue => "ID3D12CommandQueue",
            Kind::CommandAllocator => "ID3D12CommandAllocator",
            Kind::CommandList | Kind::DmaList => "ID3D12GraphicsCommandList",
            Kind::Fence => "ID3D12Fence",
            Kind::DescriptorHeap => "ID3D12DescriptorHeap",
            Kind::Resource => "ID3D12Resource",
            Kind::Heap => "ID3D12Heap",
            Kind::PipelineState => "ID3D12PipelineState",
            Kind::RootSignature => "ID3D12RootSignature",
            Kind::QueryHeap => "ID3D12QueryHeap",
            Kind::CommandSignature => "ID3D12CommandSignature",
            Kind::PipelineLibrary => "ID3D12PipelineLibrary",
            Kind::StateObject => "ID3D12StateObject",
            Kind::ShaderCacheSession => "ID3D12ShaderCacheSession",
        }
    }
}

// ---------------------------------------------------------------------------------------
// statistics for the report
// ---------------------------------------------------------------------------------------

#[derive(Debug, Default, Clone, Serialize, serde::Deserialize)]
pub struct ClassStat {
    pub interface: String,
    pub public_methods: usize,
    pub internal_slots: usize,
}

#[derive(Debug, Default, Clone, Serialize, serde::Deserialize)]
pub struct D3d12Stats {
    pub backend: String,
    pub adapter: String,
    pub classes: Vec<ClassStat>,
    pub unknown_iids: Vec<String>,
    pub fallback_pipelines: u64,
    pub failed_pipelines: u64,
    pub fallback_root_signatures: u64,
    pub presents: u64,
    pub frame_boundaries: u64,
    /// Optional content evidence from the existing frame-dump readback; no new GPU readback.
    #[serde(default)]
    pub last_frame_dump: Option<super::present::FrameDumpSample>,
    /// unified memory region opened as a GPU heap (`gpu::uma`): size, bytes in use, buffer VA
    #[serde(default)]
    pub uma_mb: u64,
    #[serde(default)]
    pub uma_used_kb: u64,
    #[serde(default)]
    pub uma_gpu_va: String,
    #[serde(default)]
    pub uma_error: String,
    /// whether the GPU sees CPU writes to the coherent windows (`check_uma_import`)
    #[serde(default)]
    pub uma_import_check: String,
    /// graphics pipelines built from recompiled console shaders (XCL shader ABI root signature)
    #[serde(default)]
    pub translated_pipelines: u64,
    /// why console shaders could not be used (first messages)
    #[serde(default)]
    pub translation_errors: Vec<String>,
    /// pipelines built in the background behind a stand-in: built, failed, still building
    #[serde(default)]
    pub background_pipelines: (usize, usize, usize),
    /// DXIL cache and compiler statistics.
    #[serde(default)]
    pub dxil_cache: crate::gpu::recomp::dxc::CacheStats,
}

static ADAPTER: Mutex<String> = Mutex::new(String::new());
static UNKNOWN_IIDS: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
static FALLBACK_PSO: AtomicU64 = AtomicU64::new(0);
static FAILED_PSO: AtomicU64 = AtomicU64::new(0);
static FALLBACK_RS: AtomicU64 = AtomicU64::new(0);
static TRANSLATED_PSO: AtomicU64 = AtomicU64::new(0);
static TRANSLATE_ERRORS: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// XCL shader ABI root signature on the backend device (raw, kept for the process lifetime)
static ABI_RS: AtomicUsize = AtomicUsize::new(0);

/// XCL's shader ABI root signature, once a translated pipeline created it.
pub fn abi_rs_cached() -> Option<*mut c_void> {
    match ABI_RS.load(Ordering::Acquire) {
        0 => None,
        p => Some(p as *mut c_void),
    }
}

thread_local! {
    /// the last compute pipeline created on this thread runs a translated console shader
    static LAST_COMPUTE_TRANSLATED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// … with this root signature (static samplers; 0 = the plain ABI one)
    static LAST_COMPUTE_RS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Root signature of the pipelines built from translated console shaders (bind it, then the
/// XCL ABI root UAVs io / res / mem, to draw with them).
pub fn abi_root_signature() -> Option<ID3D12RootSignature> {
    let raw = ABI_RS.load(Ordering::Acquire) as *mut c_void;
    if raw.is_null() {
        return None;
    }
    unsafe { ID3D12RootSignature::from_raw_borrowed(&raw).cloned() }
}
/// Each UMA window as one D3D12 buffer (placed in a heap opened over the process memory):
/// `mem`, `mem1`.. of recompiled shaders. (buffer, GPU VA) per window, kept for the process
/// lifetime.
static UMA_BUFFER: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
/// the committed UMA windows opened as D3D12 heaps (indexed by window `k`; `None` for sparse windows)
static UMA_HEAPS: Mutex<Vec<Option<usize>>> = Mutex::new(Vec::new());
/// console buffers placed in unified memory: resource → (address, bytes)
/// address, bytes, whether XCL allocated the memory (not: the title's own, CreatePlacedResourceX)
type UmaBuffer = (usize, usize, bool);
static UMA_BUFFERS: Mutex<Option<HashMap<usize, UmaBuffer>>> = Mutex::new(None);

/// Where a console-created buffer lives in unified memory (its console GPU address).
pub fn console_buffer(res: usize) -> Option<(usize, usize)> {
    UMA_BUFFERS.lock().unwrap().as_ref()?.get(&res).map(|&(p, n, _)| (p, n))
}

/// Number of live console buffers in unified memory.
pub fn console_buffers() -> usize {
    UMA_BUFFERS.lock().unwrap().as_ref().map_or(0, |m| m.len())
}
static UMA_ERROR: Mutex<String> = Mutex::new(String::new());

/// GPU virtual address of the unified memory buffer of window 0 (0: not available).
pub fn uma_gpu_va() -> u64 {
    uma_window_vas().first().copied().unwrap_or(0)
}

/// GPU virtual addresses of the UMA window buffers (`u2`, `u3`.. of the shader ABI).
pub fn uma_window_vas() -> Vec<u64> {
    #[cfg(test)]
    if let Some(v) = TEST_WINDOW_VAS.with(|t| t.borrow().clone()) {
        return v;
    }
    UMA_BUFFER.lock().map(|g| g.iter().map(|b| b.1).collect()).unwrap_or_default()
}

/// The window buffer holding `len` bytes at UMA address `p`, and their offset in it.
pub(super) fn uma_window_buffer(p: usize, len: usize) -> Option<(usize, u64)> {
    let u = crate::gpu::uma::get()?;
    let k = u.window_of(p)?;
    let (base, size) = u.window(k);
    if p - base + len > size {
        return None;
    }
    Some((UMA_BUFFER.lock().ok()?.get(k)?.0, (p - base) as u64))
}

/// GPU virtual address of a UMA address (None: not in UMA or not open on the GPU).
pub fn uma_va_of(p: usize) -> Option<u64> {
    let u = crate::gpu::uma::get()?;
    let k = u.window_of(p)?;
    Some(*uma_window_vas().get(k)? + (p - u.window(k).0) as u64)
}

/// What the start-up check of the coherent UMA windows found (`check_uma_import`): empty – not
/// run, "ok …", "off (XCL_UMA_CHECK=0)", or why the GPU does not see the CPU's writes.
static UMA_IMPORT_CHECK: Mutex<String> = Mutex::new(String::new());

/// A word the CPU writes into each coherent window, read back by a GPU copy. The windows are
/// imported as heaps (`OpenExistingHeapFromAddress`), and a runtime that cannot import them may
/// still succeed with memory of its own: vkd3d-proton under a Wine without `userfaultfd` write
/// watches (#175). The GPU then reads zeros where the title wrote, and nothing else says so.
/// Off with `XCL_UMA_CHECK=0`.
unsafe fn check_uma_import(device: &ID3D12Device, u: &crate::gpu::uma::Uma, bufs: &[(usize, u64)]) -> Result<String, String> {
    let t0 = std::time::Instant::now();
    let wins: Vec<usize> = (0..bufs.len()).filter(|&k| u.is_committed_window(k) && bufs[k].0 != 0).collect();
    if wins.is_empty() {
        return Ok("no coherent window".into());
    }
    let queue: ID3D12CommandQueue =
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(|e| format!("check not run: queue: {e}"))?;
    let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| format!("check not run: allocator: {e}"))?;
    let list: ID3D12GraphicsCommandList =
        device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| format!("check not run: list: {e}"))?;
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("check not run: fence: {e}"))?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    device
        .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback)
        .map_err(|e| format!("check not run: readback buffer: {e}"))?;
    let readback = readback.ok_or("check not run: readback buffer")?;
    // a block of the window's own (title data is not touched), one word per window
    let mut probes = Vec::new();
    for (i, &k) in wins.iter().take(64).enumerate() {
        let Some(p) = u.alloc_in(k, 4, 0) else { continue };
        let canary = 0x5843_4C00 | k as u32; // "XCL" + the window
        std::ptr::write_volatile(p as *mut u32, canary);
        if let Some(src) = ID3D12Resource::from_raw_borrowed(&(bufs[k].0 as *mut c_void)) {
            list.CopyBufferRegion(&readback, 4 * i as u64, src, (p as usize - u.window(k).0) as u64, 4);
        }
        probes.push((k, i, p as usize, canary));
    }
    let run = || -> Result<Vec<u32>, String> {
        list.Close().map_err(|e| format!("check not run: Close: {e}"))?;
        queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().map_err(|e| e.to_string())?)]);
        queue.Signal(&fence, 1).map_err(|e| format!("check not run: Signal: {e}"))?;
        crate::gpu::fence::wait(&fence, 1, device, None, 2000).map_err(|e| format!("check not run: {e}"))?;
        let mut m = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut m)).map_err(|e| format!("check not run: Map: {e}"))?;
        let got = std::slice::from_raw_parts(m as *const u32, 64).to_vec();
        readback.Unmap(0, None);
        Ok(got)
    };
    let got = run();
    for &(_, _, p, _) in &probes {
        u.free(p);
    }
    let got = got?;
    let wrong: Vec<String> =
        probes.iter().filter(|&&(_, i, _, c)| got[i] != c).map(|&(k, i, _, c)| format!("window {k}: wrote {c:#x}, the GPU read {:#x}", got[i])).collect();
    if !wrong.is_empty() {
        return Err(format!(
            "the GPU does not see what the CPU writes to unified memory ({}): the host-memory import fell back to memory of its own (Wine without userfaultfd write watches?); shaders will read zeros or stale data where the title wrote",
            wrong.join("; ")
        ));
    }
    Ok(format!("ok, {} window(s), {} µs", probes.len(), t0.elapsed().as_micros()))
}

/// `XCL_UMA_SHADOW`: 1 = the committed windows get GPU copies without asking for a heap over
/// them (to try the path on a GPU that has `OpenExistingHeapFromAddress`), 0 = never.
fn shadow_choice() -> Option<bool> {
    if !crate::util::mac_host() {
        return Some(false);
    }
    std::env::var("XCL_UMA_SHADOW").ok().map(|v| v != "0")
}

unsafe fn open_uma(device: &ID3D12Device) {
    let Some(u) = crate::gpu::uma::get() else {
        *UMA_ERROR.lock().unwrap() = "no UMA region".into();
        return;
    };
    let buffer = |size: usize, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    // the window's memory itself as a heap; Ok(None): this D3D12 has no such heaps (D3DMetal
    // answers E_NOTIMPL) and the window gets a copy in video memory instead
    let open = |k: usize| -> Result<Option<ID3D12Heap>, String> {
        if shadow_choice() == Some(true) {
            return Ok(None);
        }
        let dev3: ID3D12Device3 = device.cast().map_err(|e| format!("ID3D12Device3: {e}"))?;
        match dev3.OpenExistingHeapFromAddress::<ID3D12Heap>(u.window(k).0 as *const c_void) {
            Ok(heap) => Ok(Some(heap)),
            Err(e) if e.code() == windows::Win32::Foundation::E_NOTIMPL && shadow_choice() != Some(false) => {
                *UMA_ERROR.lock().unwrap() = format!("OpenExistingHeapFromAddress (window {k}): {e}");
                Ok(None)
            }
            Err(e) => Err(format!("OpenExistingHeapFromAddress (window {k}): {e}")),
        }
    };
    // video memory as large as the window: a buffers-only heap, so the console buffers XCL
    // places in the window (`place_console_buffer`, `place_at_title_address`) alias its buffer
    // as they do in the heap over the window's memory
    let shadow = |k: usize| -> Result<ID3D12Heap, String> {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: u.window(k).1 as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        super::title_textures::own_work(|| device.CreateHeap(&desc, &mut heap)).map_err(|e| format!("CreateHeap (window {k}, {} MB of video memory): {e}", u.window(k).1 >> 20))?;
        heap.ok_or_else(|| "CreateHeap".to_string())
    };
    let n = u.shader_windows();
    let mut bufs: Vec<(usize, u64)> = vec![(0, 0); n];
    let mut heaps: Vec<Option<usize>> = vec![None; n];
    let mut shadows: Vec<(usize, ID3D12Resource)> = Vec::new();
    for k in 0..n {
        if !u.is_committed_window(k) {
            continue;
        }
        let made = open(k).and_then(|heap| {
            let shadowed = heap.is_none();
            let heap = match heap {
                Some(h) => h,
                None => shadow(k)?,
            };
            // the heap over process memory is a cross-adapter one; video memory is not
            let flags = if shadowed { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER };
            let mut buf: Option<ID3D12Resource> = None;
            device.CreatePlacedResource(&heap, 0, &buffer(u.window(k).1, flags), D3D12_RESOURCE_STATE_COMMON, None, &mut buf).map_err(|e| format!("CreatePlacedResource: {e}"))?;
            let buf = buf.ok_or("CreatePlacedResource")?;
            if shadowed {
                shadows.push((k, buf.clone()));
            }
            let va = buf.GetGPUVirtualAddress();
            Ok((buf.into_raw() as usize, va, heap.into_raw() as usize))
        });
        match made {
            Ok((buf_raw, va, heap_raw)) => {
                bufs[k] = (buf_raw, va);
                heaps[k] = Some(heap_raw);
            }
            Err(e) => {
                crate::xlog_warn!("D3D12.X: UMA not available to the GPU: {e}");
                *UMA_ERROR.lock().unwrap() = e;
                return;
            }
        }
    }
    // (a shadowed window is not the GPU's memory by design: nothing to check, its copy is
    // brought up to date before each submit)
    let check = if !shadows.is_empty() {
        Ok("not run: the coherent window has a copy in video memory (no host-memory heaps on this D3D12)".into())
    } else if std::env::var("XCL_UMA_CHECK").is_ok_and(|v| v == "0") {
        Ok("off (XCL_UMA_CHECK=0)".into())
    } else {
        check_uma_import(device, u, &bufs)
    };
    match &check {
        Ok(s) => crate::xlog_info!("D3D12.X: UMA import check: {s}"),
        Err(e) => crate::xlog_error!("D3D12.X: UMA import check: {e}"),
    }
    *UMA_IMPORT_CHECK.lock().unwrap() = check.unwrap_or_else(|e| e);
    let sparse = super::sparse::init(device);
    for (k, buf_raw, va) in &sparse {
        if let Some(slot) = bufs.get_mut(*k) {
            *slot = (*buf_raw, *va);
        }
    }
    for (k, buf) in &shadows {
        let (base, size) = u.window(*k);
        u.set_shadowed();
        if super::sparse::shadow_window(device, base, size, buf) {
            crate::xlog_warn!(
                "D3D12.X: UMA window {k} is not shared with the GPU ({}) – {} MB of video memory at VA {:#x} stand for it: CPU writes are uploaded before each submit, GPU writes read back on Map and after the lists' memory writes",
                match shadow_choice() {
                    Some(true) => "XCL_UMA_SHADOW=1",
                    _ => "OpenExistingHeapFromAddress is not implemented",
                },
                size >> 20,
                bufs[*k].1
            );
        } else {
            crate::xlog_warn!("D3D12.X: UMA window {k} is not shared with the GPU and its copy in video memory is not kept in step");
        }
    }
    let w0_va = bufs.first().map_or(0, |b| b.1);
    crate::xlog_info!(
        "D3D12.X: UMA opened ({} sparse VRAM window(s), {} MB coherent window), window 0 buffer at VA {:#x}",
        sparse.len(),
        u.size() >> 20,
        w0_va
    );
    *UMA_HEAPS.lock().unwrap() = heaps;
    *UMA_BUFFER.lock().unwrap() = bufs;
}

pub fn stats() -> D3d12Stats {
    let classes = CLASSES
        .lock()
        .map(|g| {
            g.iter()
                .map(|c| ClassStat { interface: c.iface.name.to_string(), public_methods: c.public, internal_slots: c.scanned - c.public })
                .collect()
        })
        .unwrap_or_default();
    let (presents, boundaries) = super::present::counters();
    D3d12Stats {
        backend: format!("{:?}", super::backend()).to_lowercase(),
        adapter: ADAPTER.lock().map(|a| a.clone()).unwrap_or_default(),
        classes,
        unknown_iids: UNKNOWN_IIDS.lock().map(|s| s.iter().cloned().collect()).unwrap_or_default(),
        fallback_pipelines: FALLBACK_PSO.load(Ordering::Relaxed),
        failed_pipelines: FAILED_PSO.load(Ordering::Relaxed),
        fallback_root_signatures: FALLBACK_RS.load(Ordering::Relaxed),
        presents,
        frame_boundaries: boundaries,
        last_frame_dump: super::present::last_frame_dump(),
        uma_mb: crate::gpu::uma::get().map(|u| (u.size() >> 20) as u64).unwrap_or(0),
        uma_used_kb: crate::gpu::uma::get().map(|u| (u.used() >> 10) as u64).unwrap_or(0),
        uma_gpu_va: match uma_gpu_va() {
            0 => String::new(),
            v => format!("{v:#x}"),
        },
        uma_error: UMA_ERROR.lock().map(|e| e.clone()).unwrap_or_default(),
        uma_import_check: UMA_IMPORT_CHECK.lock().map(|e| e.clone()).unwrap_or_default(),
        translated_pipelines: TRANSLATED_PSO.load(Ordering::Relaxed),
        translation_errors: TRANSLATE_ERRORS.lock().map(|e| e.clone()).unwrap_or_default(),
        background_pipelines: super::pso_async::counts(),
        dxil_cache: crate::gpu::recomp::dxc::cache_stats(),
    }
}

// ---------------------------------------------------------------------------------------
// device creation
// ---------------------------------------------------------------------------------------

static DEVICE: AtomicUsize = AtomicUsize::new(0);

pub fn device_raw() -> *mut c_void {
    DEVICE.load(Ordering::Acquire) as *mut c_void
}

/// The process's video memory on the device's adapter: (local, non-local) bytes in use.
pub fn video_memory() -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Dxgi::*;
    let raw = device_raw();
    let dev = unsafe { ID3D12Device::from_raw_borrowed(&raw) }?;
    unsafe {
        let luid = dev.GetAdapterLuid();
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(luid).ok()?;
        let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local).ok()?;
        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut non_local).ok()?;
        Some((local.CurrentUsage, non_local.CurrentUsage))
    }
}

/// The device runs only 32-lane waves: wave64 compute, mesh and geometry programs need the
/// split form (`Options::split_wave64`). Unknown device: assume so.
fn wave32_only(device: *mut c_void) -> bool {
    if device.is_null() {
        return true;
    }
    unsafe {
        let Some(dev) = ID3D12Device::from_raw_borrowed(&device) else { return true };
        crate::gpu::recomp::pso::wave32_only_for_device(dev)
    }
}

/// A wave64 VS / PS may run in 32-lane waves here (`pso::graphics_wave32`: the driver picks
/// the wave size of graphics shaders): the split flag for VS / PS translation. Unknown
/// device: assume so.
fn graphics_wave32(device: *mut c_void) -> bool {
    if device.is_null() {
        return true;
    }
    unsafe {
        let Some(dev) = ID3D12Device::from_raw_borrowed(&device) else { return true };
        crate::gpu::recomp::pso::graphics_wave32_for_device(dev)
    }
}

/// Create the process-wide D3D12 device (the adapter `d3d12_adapter` / `XCL_ADAPTER` chooses,
/// by default the high-performance GPU → WARP); once – later calls
/// return the existing device's adapter.
pub fn init() -> Result<String, String> {
    if !device_raw().is_null() {
        return Ok(ADAPTER.lock().map(|a| a.clone()).unwrap_or_default());
    }
    unsafe {
        let cfg = crate::state::config();
        match crate::gpu::agility::state() {
            crate::gpu::agility::State::Loaded { version, dir, .. } => {
                crate::xlog_info!("D3D12: Agility SDK v{version} ({})", dir.display());
            }
            crate::gpu::agility::State::Unavailable(reason) => {
                crate::xlog_warn!("D3D12: Agility SDK unavailable ({reason}) – using inbox D3D12");
            }
            crate::gpu::agility::State::NotFound => {}
        }
        let debug = cfg.d3d12_debug || std::env::var_os("XCL_D3D12_DEBUG").is_some();
        if debug {
            match crate::gpu::agility::configuration_interface::<ID3D12Debug>(&CLSID_D3D12Debug) {
                Ok(d) => {
                    d.EnableDebugLayer();
                    crate::xlog_info!("D3D12: debug layer enabled");
                }
                Err(e) => {
                    crate::xlog_warn!("D3D12: debug layer requested but unavailable: {e}");
                }
            }
        }
        // `XCL_DRED=1`: on a device removal the faulting address and the last GPU operations
        // (logged by `log_device_removed`); no debug layer needed. Opt-in: with it XDefiant
        // stalled in its first seconds twice.
        if std::env::var_os("XCL_DRED").is_some() {
            match crate::gpu::agility::configuration_interface::<ID3D12DeviceRemovedExtendedDataSettings>(
                &CLSID_D3D12DeviceRemovedExtendedData,
            ) {
                Ok(d) => {
                    d.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    d.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                Err(e) => {
                    crate::xlog_warn!("D3D12: DRED requested but unavailable: {e}");
                }
            }
        }
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| format!("DXGI: {e}"))?;
        let mut device: Option<ID3D12Device> = None;
        let mut name = String::new();
        let sel = crate::gpu::adapter::Selector::from_env_or(&cfg.d3d12_adapter);
        if sel != crate::gpu::adapter::Selector::Warp {
            let mut list = crate::gpu::adapter::candidates(&factory, &sel);
            if list.is_empty() {
                crate::xlog_warn!("D3D12: {} – using auto", crate::gpu::adapter::no_match(&factory, &sel));
                list = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
            }
            for (adapter, desc) in list {
                if let Ok(dev) = crate::gpu::agility::create_device(&adapter, D3D_FEATURE_LEVEL_12_0) {
                    device = Some(dev);
                    name = format!("{} ({} MiB VRAM)", crate::gpu::adapter::name(&desc), desc.DedicatedVideoMemory >> 20);
                    break;
                }
            }
        }
        let device = match device {
            Some(d) => d,
            None => {
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().map_err(|e| format!("WARP: {e}"))?;
                let d = crate::gpu::agility::create_device(&warp, D3D_FEATURE_LEVEL_11_0)
                    .map_err(|e| format!("D3D12 device (WARP): {e}"))?;
                name = "WARP (software renderer)".into();
                d
            }
        };
        if debug {
            // the debug layer's messages into XCL's log (they otherwise go to a debugger only)
            if let Ok(q) = device.cast::<ID3D12InfoQueue1>() {
                let mut cookie = 0u32;
                let _ = q.RegisterMessageCallback(Some(debug_message), D3D12_MESSAGE_CALLBACK_FLAG_NONE, std::ptr::null_mut(), &mut cookie);
            }
        }
        open_uma(&device);
        super::device_x::probe_dynamic_depth_bias(&device);
        let raw = device.into_raw(); // one reference kept for the process lifetime
        adopt(raw, Kind::Device);
        // The inlined D3D12.X of a retail game tests a byte of the console's device at +0x18
        // (11 places, e.g. exe+0x6ddf5): 0 – it writes a CBV's V# and descriptor copies into
        // the heap's memory itself; else it calls #17 / #24. Here the byte is the host
        // object's, so which way a run goes is the host's doing: said once, for the log.
        if crate::util::mac_host() && crate::gpu::shader::readable(raw as usize + 0x18, 1) {
            let b = *(raw as *const u8).add(0x18);
            let way = if b == 0 { "writes CBVs and descriptor copies itself (no #17 / #24 calls)" } else { "calls CreateConstantBufferView / CopyDescriptorsSimple" };
            crate::xlog_info!("D3D12.X: device byte +0x18 = {b:#04x} – console code with inlined descriptor writes {way}");
        }
        DEVICE.store(raw as usize, Ordering::Release);
        *ADAPTER.lock().unwrap() = name.clone();
        Ok(name)
    }
}

/// A debug layer message: errors and warnings into the log – the first 8 of each message id
/// (3 000 in all). One cap for all of them (200) was used up in seconds by two per-frame state
/// errors of a retail game, long before the message that came with its device removal.
unsafe extern "system" fn debug_message(_category: D3D12_MESSAGE_CATEGORY, severity: D3D12_MESSAGE_SEVERITY, id: D3D12_MESSAGE_ID, text: windows::core::PCSTR, _context: *mut c_void) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static PER_ID: Mutex<Option<HashMap<i32, u32>>> = Mutex::new(None);
    if severity.0 > D3D12_MESSAGE_SEVERITY_WARNING.0 {
        return;
    }
    {
        let mut g = PER_ID.lock().unwrap();
        let n = g.get_or_insert_with(HashMap::new).entry(id.0).or_insert(0);
        *n += 1;
        if *n > 8 {
            return;
        }
    }
    if N.fetch_add(1, Ordering::Relaxed) >= 3000 {
        return;
    }
    let t = if text.is_null() { String::new() } else { String::from_utf8_lossy(text.as_bytes()).into_owned() };
    crate::xlog_warn!("D3D12 debug layer ({}, id {}): {t}", if severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 { "error" } else { "warning" }, id.0);
}

type QiFn = unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;
type RefFn = unsafe extern "system" fn(*mut c_void) -> u32;

pub unsafe fn create_device(riid: *const c_void, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return S_FALSE;
    }
    let dev = device_raw();
    if dev.is_null() {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        let qi: QiFn = std::mem::transmute(*vt(dev));
        let hr = qi(dev, riid as *const GUID, ppv);
        if hr >= 0 {
            crate::xlog_info!("D3D12.X: device {:p} for the title", *ppv);
            if std::env::var_os("XCL_WATCH_DEVICE").is_some() {
                crate::eh::watch_writes(*ppv as usize);
            }
            return hr;
        }
    }
    let add: RefFn = std::mem::transmute(*vt(dev).add(1));
    add(dev);
    *ppv = dev;
    S_OK
}

// ---------------------------------------------------------------------------------------
// vtable adoption
// ---------------------------------------------------------------------------------------

struct Class {
    orig: usize,
    kind: Kind,
    ext: usize,
    iface: &'static Iface,
    public: usize,
    scanned: usize,
}

static CLASSES: Mutex<Vec<Class>> = Mutex::new(Vec::new());
static EXTS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

unsafe fn vt(obj: *mut c_void) -> *const usize {
    *(obj as *const *const usize)
}

/// Original function of `slot` for an adopted object.
pub unsafe fn orig_fn(this: *mut c_void, slot: usize) -> usize {
    let ext = vt(this);
    let orig = *ext.sub(HDR) as *const usize;
    *orig.add(slot)
}

/// A test's extended table laid out as `orig_fn` reads it: `orig`'s address `HDR` words in front
/// of the table, then `orig`'s slots. Returns the storage (keep it alive) and the table pointer.
#[cfg(test)]
pub(super) fn test_ext_table(orig: &[usize]) -> (Vec<usize>, *const usize) {
    let mut v = vec![0usize; HDR + orig.len()];
    v[0] = orig.as_ptr() as usize;
    v[HDR..].copy_from_slice(orig);
    let table = unsafe { v.as_ptr().add(HDR) };
    (v, table)
}

fn module_of(addr: usize) -> usize {
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    };
    let mut h = std::ptr::null_mut();
    unsafe {
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, addr as *const u16, &mut h);
    }
    h as usize
}

/// Whether `obj` is an object XCL adopted (its vtable is one of XCL's).
pub(super) unsafe fn is_adopted(obj: *mut c_void) -> bool {
    adopted_if_readable(obj, |p| crate::gpu::shader::readable(p as usize, size_of::<usize>()))
}

/// The caller holds the texture release gate. Under Wine on Mac, the PC resource can
/// live in native memory even if its vtable came from a PE module. Check the object
/// itself through Wine's guarded read, then require an XCL vtable.
pub(super) unsafe fn is_adopted_mac_texture(obj: *mut c_void) -> bool {
    use windows_sys::Win32::System::Memory::IsBadReadPtr;
    adopted_if_readable(obj, |p| IsBadReadPtr(p, size_of::<usize>()) == 0)
}

unsafe fn adopted_if_readable(obj: *mut c_void, readable: impl FnOnce(*mut c_void) -> bool) -> bool {
    !obj.is_null() && (obj as usize) & (std::mem::align_of::<usize>() - 1) == 0 && readable(obj) && is_ext(*obj.cast::<usize>())
}

/// A struct-returning method's first two arguments: true when `a` is the object (the C++ way:
/// this, return buffer, …), false when `b` is (the C way: return buffer, this, …). A return
/// buffer on the stack can hold a stale copy of an object's vtable pointer and look adopted
/// itself: a retail game's call of GetResourceAllocationInfo the C way then had its result
/// written over the device's vtable pointer (the next call read slot 25 of "vtable" 0x1000). So
/// when both look adopted, the one on this thread's stack – or the one that is not the device –
/// is the buffer.
pub(super) unsafe fn this_first(a: *mut c_void, b: *mut c_void) -> bool {
    match (is_adopted(a), is_adopted(b)) {
        (true, false) => true,
        (false, true) => false,
        (true, true) => {
            let (mut lo, mut hi) = (0usize, 0usize);
            windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi);
            let on_stack = |p: *mut c_void| (lo..hi).contains(&(p as usize));
            let dev = device_raw();
            if on_stack(a) != on_stack(b) {
                on_stack(b)
            } else if a == dev || b == dev {
                a == dev
            } else {
                true
            }
        }
        (false, false) => false,
    }
}

fn is_ext(v: usize) -> bool {
    EXTS.lock().map(|g| g.as_ref().map(|s| s.contains(&v)).unwrap_or(false)).unwrap_or(false)
}

fn kind_of(ext: usize) -> Option<Kind> {
    CLASSES.lock().unwrap().iter().find(|c| c.ext == ext).map(|c| c.kind)
}

/// If a native D3D12 method (such as `Close` or `Reset` on Agility SDK 1.620+, or copy-list
/// `Reset`) replaced `this`'s vtable pointer with another native runtime table, adopt the
/// new table under the same `Kind` so XCL's hooks stay installed while forwarding to the
/// runtime's current state table.
pub(super) unsafe fn preserve_vtable(this: *mut c_void, prev_ext: usize) {
    let cur = *(this as *const usize);
    if cur == prev_ext || is_ext(cur) {
        return;
    }
    if let Some(kind) = kind_of(prev_ext) {
        adopt(this, kind);
    } else {
        *(this as *mut usize) = prev_ext;
    }
}

/// An adopted object gets the extended vtable of another kind (a DMA list: created as a PC
/// list, it needs the console's DMA layout).
pub(super) unsafe fn readopt(obj: *mut c_void, kind: Kind) {
    if obj.is_null() || !is_ext(vt(obj) as usize) {
        return adopt(obj, kind);
    }
    let orig = *vt(obj).sub(HDR);
    *(obj as *mut usize) = class_for(obj, orig, kind);
}

/// Give a genuine D3D12 object the extended vtable for `kind`.
pub unsafe fn adopt(obj: *mut c_void, kind: Kind) {
    if obj.is_null() {
        return;
    }
    // (the deferred releases' switches are settled on this thread, before any hook of the
    // object's can ask for them on one of the host's)
    super::late_release::init();
    let v = vt(obj) as usize;
    if is_ext(v) {
        return;
    }
    let ext = class_for(obj, v, kind);
    *(obj as *mut usize) = ext;
}

unsafe fn class_for(obj: *mut c_void, orig: usize, kind: Kind) -> usize {
    if let Some(c) = CLASSES.lock().unwrap().iter().find(|c| c.orig == orig && c.kind == kind) {
        return c.ext;
    }
    let ot = orig as *const usize;
    // most derived PC interface this object implements
    let chain = layout::chain(kind.base());
    let qi: QiFn = std::mem::transmute(*ot);
    let mut iface = *chain.last().expect("layout chain");
    for i in &chain {
        let iid = layout::parse_guid(i.iid);
        let mut out = std::ptr::null_mut();
        if qi(obj, &iid, &mut out) >= 0 && !out.is_null() {
            // A debug-layer, Wine, or DRED wrapper can return a different interface pointer.
            // For the original object, keep using its native vtable during readoption.
            let out_vtable = if out == obj { ot } else { vt(out) };
            let release: RefFn = std::mem::transmute(*out_vtable.add(2));
            release(out);
            iface = i;
            break;
        }
    }
    let public = iface.methods.len();
    let m0 = module_of(*ot);
    let mut scanned = 0;
    while scanned < public + MAX_SCAN && module_of(*ot.add(scanned)) == m0 {
        scanned += 1;
    }
    let scanned = scanned.max(public);
    let max_console = console_slots(kind)
        .iter()
        .map(|e| e.0 + 1)
        .chain(console_remap(kind).iter().map(|e| e.0 + 1))
        .max()
        .unwrap_or(0);
    let total = (scanned + EXTRA_SLOTS).max(max_console);
    // A host D3D12 whose code is in no PE module (Apple's D3DMetal under Wine): its memory is
    // not known to VirtualQuery (`gpu::shader::readable` probes it), the scan above cannot tell
    // where its table ends (it stops at the first word that is in a module), and the host calls
    // virtual methods of its own well past the public ones. Every slot up to `total` is taken
    // as the host's and gets the guard – the host's own calls reach the host's word, a title's
    // XCL's stub or method – and the host's words after them follow XCL's slots, so a call of
    // its own never runs off the end.
    let native_host = crate::util::mac_host() && m0 == 0;
    if native_host {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            crate::gpu::shader::NATIVE_HOST_MEMORY.store(true, Ordering::Relaxed);
            crate::xlog_warn!("D3D12.X: the host's D3D12 is not a PE module (a native host: D3DMetal) – its memory is probed by reading, its tables keep their prefix and tail");
        }
    }
    let scanned = if native_host { total } else { scanned };
    let mut v: Vec<usize> = Vec::with_capacity(total + HDR + if native_host { NATIVE_HOST_TAIL } else { 0 });
    v.push(orig);
    // (a table at the very start of its mapping has no words in front of it)
    let prefix = native_host;
    for k in (1..=PREFIX).rev() {
        v.push(if prefix { *ot.sub(k) } else { 0 });
    }
    for i in 0..scanned {
        v.push(*ot.add(i));
    }
    let hook = if kind == Kind::CommandQueue { super::present::on_queue_console_method as usize } else { 0 };
    for i in public..scanned {
        let info = stubs::new_info(DLL, &format!("{}::#{i} (not on PC)", iface.name), 0);
        info.hook.store(hook, Ordering::Release);
        v[HDR + i] = super::guard::make_guard(v[HDR + i], info);
    }
    for i in scanned..total {
        let (addr, info) = stubs::make_stub_info(DLL, &format!("{}::#{i} (not on PC)", iface.name), 0);
        info.hook.store(hook, Ordering::Release);
        v.push(addr);
    }
    if native_host {
        for i in total..public + NATIVE_HOST_TAIL {
            v.push(*ot.add(i));
        }
    }
    for (method, f) in overrides(kind) {
        if let Some(s) = layout::slot(iface, method) {
            if s < public {
                v[HDR + s] = f;
            }
        }
    }
    // the console's layout of the same PC methods (title calls only; the runtime keeps PC's)
    let pc = v.clone();
    for (x, p) in console_remap(kind) {
        if x < public {
            v[HDR + x] = super::guard::make_split(pc[HDR + p], pc[HDR + x]);
        } else if x < scanned {
            v[HDR + x] = super::guard::make_split(pc[HDR + p], *ot.add(x));
        } else if x < total {
            v[HDR + x] = pc[HDR + p];
        }
    }
    // slots where the console's method differs from the PC one at the same index
    for (slot, f) in console_slots(kind) {
        if slot < public {
            v[HDR + slot] = super::guard::make_split(f, v[HDR + slot]);
        } else if slot < scanned {
            // an internal method of the runtime there (e.g. queue #30 = PresentX): the title
            // gets the console method, the runtime keeps its own
            v[HDR + slot] = super::guard::make_split(f, *ot.add(slot));
        } else if slot < total {
            v[HDR + slot] = f;
        }
    }
    // the other console extensions (device, command list): a title call is logged and answered
    // S_OK, not run as the PC method at that index
    if let Some(first) = console_extensions(kind) {
        let own: HashSet<usize> = console_slots(kind).iter().map(|e| e.0).chain(console_remap(kind).iter().map(|e| e.0)).collect();
        for i in (first..public).filter(|i| !own.contains(i)) {
            let (stub, _) = stubs::make_stub_info(DLL, &format!("{}::#{i} (console extension)", iface.name), 0);
            v[HDR + i] = super::guard::make_split(stub, v[HDR + i]);
        }
    }
    // methods the newer console layout keeps at other slots: picked at each call
    if kind == Kind::CommandList {
        let older_handlers = console_slots(kind);
        for (newer, older) in NEWER_LIST_SLOTS {
            let Some(&(_, f)) = older_handlers.iter().find(|e| e.0 == older) else { continue };
            if newer >= total {
                continue;
            }
            let pc = if newer < scanned { *ot.add(newer) } else { v[HDR + newer] };
            v[HDR + newer] = super::guard::make_layout_split(super::guard::LayoutTargets { older: v[HDR + newer], newer: f, pc, newer_layout: &QUEUE_SHIFTED });
        }
    }
    // XCL_D3D12_TRACE: every public method called from console code is logged
    if std::env::var_os("XCL_D3D12_TRACE").is_some() {
        for i in 0..public {
            let name = format!("{}::{} (#{i})", iface.name, iface.methods.get(i).copied().unwrap_or("?"));
            v[HDR + i] = super::guard::make_tracer(v[HDR + i], name);
        }
        // `XCL_D3D12_TRACE=all`: the console-only slots after the public methods too (a title
        // renders through them)
        if std::env::var("XCL_D3D12_TRACE").is_ok_and(|t| t == "all") {
            for i in public..total {
                let name = format!("{}::#{i} (console slot)", iface.name);
                v[HDR + i] = super::guard::make_tracer(v[HDR + i], name);
            }
        }
    }
    let leaked: &'static [usize] = Box::leak(v.into_boxed_slice());
    let ext = leaked.as_ptr() as usize + 8 * HDR;
    EXTS.lock().unwrap().get_or_insert_with(HashSet::new).insert(ext);
    crate::xlog_info!(
        "D3D12.X: {} – {public} PC methods, {} internal slots under the guard, +{EXTRA_SLOTS} stubs ({kind:?}, PC vtable {})",
        iface.name,
        scanned - public,
        crate::modules::describe_address(orig)
    );
    CLASSES.lock().unwrap().push(Class { orig, kind, ext, iface, public, scanned });
    ext
}

/// (console slot, PC slot) of PC methods that sit elsewhere in the console's vtable.
/// ID3D12GraphicsCommandList (from the Fortnite RHI call sites, matching XCL's own evidence
/// – FSR4 calls ClearUnorderedAccessViewUint at #53): 0–27 and 56–59 as on PC; the query
/// methods come right after ExecuteBundle (28–31 = PC 52–55: BeginQuery, EndQuery,
/// ResolveQueryData, SetPredication), so SetDescriptorHeaps … DiscardResource move up by 4
/// (32–55 = PC 28–51); ID3D12GraphicsCommandList1 is at 104–109 (PC 60–65), the shading-rate
/// methods at 124 / 125 (PC 77 / 78). The console-only methods in between: `list_x`.
fn console_remap(kind: Kind) -> Vec<(usize, usize)> {
    match kind {
        Kind::CommandList => (28..=31).map(|x| (x, x + 24)).chain((32..=55).map(|x| (x, x - 4))).chain((104..=109).map(|x| (x, x - 44))).chain([(124, 77), (125, 78)]).collect(),
        // the DMA list: Close / Reset, then the copy methods (XDefiant calls #12 with
        // CopyTextureRegion's arguments): 11–14 = PC 15–18 (CopyBufferRegion, CopyTextureRegion,
        // CopyResource, CopyTiles); what follows is not known yet (`console_extensions`)
        Kind::DmaList => (11..=14).map(|x| (x, x + 4)).collect(),
        _ => Vec::new(),
    }
}

/// console D3D12_DESCRIPTOR_HEAP_TYPE also used for CBV / SRV / UAV heaps
const XBOX_EXTRA_CBV_SRV_UAV: u32 = 4;

/// Map a console `D3D12_DESCRIPTOR_HEAP_TYPE` to its PC equivalent.
#[inline]
fn pc_heap_type(ty: u32) -> u32 {
    if ty == XBOX_EXTRA_CBV_SRV_UAV {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32
    } else {
        ty
    }
}

/// Where a class's console extensions start: the device's from #44 (`device_x`), the command
/// list's from #60 (`list_x`).
fn console_extensions(kind: Kind) -> Option<usize> {
    match kind {
        Kind::Device => Some(44),
        Kind::CommandList => Some(60),
        Kind::DmaList => Some(15),
        _ => None,
    }
}

/// Console vtable slots that differ from the PC layout (found on console code calling them):
/// * device #62: `CreateComputePipelineState` with two extra arguments (XboxBvhBuilder.dll
///   passes a D3D12_COMPUTE_PIPELINE_STATE_DESC, NULL, NULL, riid, ppv); PC #62 = CreateStateObject.
/// * device #76: `CreateCommittedResource` (heap properties, flags, desc, state, clear value,
///   riid, ppv) as on PC #27 (PC #76 = CreateCommittedResource3); the console resource desc
///   carries more after the 52 PC bytes (amd_fidelityfx_upscaler_xbox.dll writes 3 at +52).
/// * descriptor heap #9 / #10: the heap start handles come back in rax on the console.
/// * resource #11 GetGPUVirtualAddress: console buffers live in unified memory; their console
///   address (= CPU address, low 32 bits = offset in `mem`) is what console code gets.
/// * device #14 / #15 / #17 / #18 / #19 / #22 / #23 / #24 (CreateDescriptorHeap,
///   GetDescriptorHandleIncrementSize, CreateConstantBufferView, CreateShaderResourceView,
///   CreateUnorderedAccessView, CreateSampler, CopyDescriptors, CopyDescriptorsSimple):
///   CBV/SRV/UAV and sampler heaps of console code get 32 / 16-byte slots in unified memory
///   (`console_heap`). #14–#19 seen from console code with the PC layout; #17 and #22–#24
///   assumed to follow it (each checks its arguments and otherwise goes to the PC method).
/// * device #12 `CreateCommandList`: console list types; with console lists on, console code
///   gets a console-shaped list (D3D12.X inline code writes into it), XCL's own code a PC one.
/// * the device's own methods (`device_x`, `frame`), the command list's (`list_x`), queue #30
///   PresentX (`present`).
fn console_slots(kind: Kind) -> Vec<(usize, usize)> {
    use super::device_x as x;
    match kind {
        Kind::Device => {
            vec![
                (0, dev_qi_x as usize),
                (8, x::create_command_queue_x as usize),
                (25, x::get_resource_allocation_info_x as usize),
                (26, x::get_custom_heap_properties_x as usize),
                // MakeResident / Evict: a lazy title texture stays resident (`lazy_tex::residency`)
                (34, dev_make_resident_x as usize),
                (35, dev_evict_x as usize),
                (29, dev_create_placed_resource_x as usize),
                // CreateCommittedResource at its PC index too (XDefiant): console code uses the
                // buffer's GPU address as a CPU pointer – it goes into unified memory
                (27, dev_create_committed_resource_x as usize),
                (9, x::create_command_allocator_x as usize),
                (10, x::create_graphics_pso_pc as usize),
                (12, x::create_command_list_pc as usize),
                (14, dev_create_descriptor_heap_x as usize),
                (15, dev_increment_size_x as usize),
                (17, dev_create_cbv_x as usize),
                (18, dev_create_srv_x as usize),
                (21, dev_create_dsv_x as usize),
                (19, dev_create_uav_x as usize),
                (22, dev_create_sampler_x as usize),
                (23, dev_copy_descriptors_x as usize),
                (24, dev_copy_descriptors_simple_x as usize),
                (38, x::get_copyable_footprints_x as usize),
                (41, x::create_command_signature_x as usize),
                (44, x::create_placed_resource_x as usize),
                (48, x::create_command_queue_x as usize),
                (52, x::set_debug_flags_x as usize),
                (55, x::create_derived_pso_x as usize),
                (56, x::serialize_pso_x as usize),
                (57, x::deserialize_pso_x as usize),
                (60, x::create_graphics_pso_x as usize),
                (61, x::create_sampler_x as usize),
                (62, dev_create_compute_pso_x as usize),
                (66, x::serialize_pso_x as usize),
                (67, x::deserialize_pso_x as usize),
                (70, dev_create_srv_at_x as usize),
                (71, dev_create_uav_at_x as usize),
                (73, x::create_command_list_x as usize),
                (74, x::register_page_pool_x as usize),
                (75, x::unregister_page_pool_x as usize),
                (76, dev_create_committed_resource_x as usize),
                // frame pacing (SetFrameIntervalX, ScheduleFrameEventX, WaitFrameEventX,
                // GetFrameStatisticsX)
                (78, super::frame::set_frame_interval_x as usize),
                (79, super::frame::schedule_frame_event_x as usize),
                (80, super::frame::wait_frame_event_x as usize),
                (81, super::frame::frame_statistics_x as usize),
                (86, x::create_pipeline_state_x as usize),
                (108, x::get_resource_allocation_info2_x as usize),
                (127, dev_create_committed_resource_layout_x as usize),
                (133, x::create_placed_resource_layout_x as usize),
            ].into_iter().chain(crate::util::mac_host().then_some((101, x::create_state_object_x as usize))).collect()
        }
        Kind::DescriptorHeap => vec![(9, heap_cpu_start_x as usize), (10, heap_gpu_start_x as usize)],
        Kind::Resource => vec![(11, res_gpu_va_x as usize)],
        Kind::Fence => vec![(12, super::fence_x::completed_value_address as usize)],
        // the title's calls from #14 on: Signal / Wait / … / SignalX / PresentX at the slots of
        // its runtime's layout (`queue_dispatch`)
        Kind::CommandQueue => QUEUE_SLOTS.iter().enumerate().map(|(k, &f)| (QUEUE_FIRST + k, f as usize)).collect(),
        Kind::DmaList => {
            use super::list_x as l;
            vec![(9, l::dma_close_x as usize), (10, l::reset_x as usize), (11, l::copy_buffer_region_x as usize), (12, l::copy_texture_region_x as usize), (13, l::copy_resource_x as usize)]
        }
        Kind::CommandList => {
            use super::bind as b;
            use super::list_x as l;
            vec![
                // compute root arguments of console code: kept for translated dispatches
                (12, b::draw_instanced as usize),
                (15, l::copy_buffer_region_x as usize),
                (16, l::copy_texture_region_x as usize),
                (17, l::copy_resource_x as usize),
                (19, l::resolve_subresource_x as usize),
                (51, l::clear_depth_stencil_x as usize),
                (108, l::resolve_subresource_region_x as usize),
                (13, b::draw_indexed_instanced as usize),
                (14, b::dispatch as usize),
                (48, l::ia_set_vertex_buffers_x as usize),
                // state a PC Reset clears, kept for KickoffX
                (20, l::ia_set_topology_x as usize),
                (21, l::rs_set_viewports_x as usize),
                (22, l::rs_set_scissors_x as usize),
                (23, l::om_set_blend_factor_x as usize),
                (24, l::om_set_stencil_ref_x as usize),
                (32, l::set_descriptor_heaps_x as usize),
                (59, b::execute_indirect as usize),
                (83, l::copy_texture_region_flags_x as usize),
                (34, b::set_graphics_root_signature as usize),
                (36, b::set_graphics_root_table as usize),
                (38, b::set_graphics_root_constant as usize),
                (40, b::set_graphics_root_constants as usize),
                (42, b::set_graphics_root_descriptor as usize),
                (44, b::set_graphics_root_descriptor as usize),
                (46, b::set_graphics_root_descriptor as usize),
                (26, l::resource_barrier_x as usize),
                (25, b::set_pipeline_state as usize),
                (33, b::set_compute_root_signature as usize),
                (35, b::set_compute_root_table as usize),
                (37, b::set_compute_root_constant as usize),
                (39, b::set_compute_root_constants as usize),
                (41, b::set_compute_root_descriptor as usize),
                (43, b::set_compute_root_descriptor as usize),
                (45, b::set_compute_root_descriptor as usize),
                (10, l::reset_x as usize),
                (28, l::begin_query_x as usize),
                (29, l::end_query_x as usize),
                (30, l::resolve_query_data_x as usize),
                (47, l::ia_set_index_buffer_x as usize),
                (60, l::copy_memory_x as usize),
                (61, l::fill32_x as usize),
                (62, l::fill64_x as usize),
                (63, l::fill128_x as usize),
                (68, l::set_depth_bounds_x as usize),
                (69, l::write32_bottom_x as usize),
                (70, l::write64_bottom_x as usize),
                (71, l::wait32_x as usize),
                (72, l::wait64_x as usize),
                (78, l::dispatch_x as usize),
                (81, l::draw_indexed_x as usize),
                (84, l::copy_resource_flags_x as usize),
                (85, l::set_predication_buffer_x as usize),
                (88, l::write32_top_x as usize),
                (89, l::write64_top_x as usize),
                (90, l::write32_bottom_of_shader_x as usize),
                (93, l::kickoff_x as usize),
                (94, l::set_depth_bias_x as usize),
                // console compute/BVH builder extensions (`XboxBvhBuilder.dll`)
                (146, l::uav_barrier_x as usize),
                (148, b::allocate_upload_memory as usize),
            ].into_iter().chain(crate::util::mac_host().then_some([
                (127, b::dispatch_mesh as usize), (129, b::dispatch_mesh as usize),
            ]).into_iter().flatten()).collect()
        }
        _ => vec![],
    }
}

/// descriptor heap #9 / #10 GetCPU / GetGPUDescriptorHandleForHeapStart: console code
/// takes the handle in rax (only `this` passed); the PC methods return it through a hidden
/// pointer
unsafe extern "system" fn heap_cpu_start_x(this: *mut c_void) -> u64 {
    if let Some(p) = super::console_heap::start(this as usize) {
        return p;
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut u64) -> *mut u64 = std::mem::transmute(orig_fn(this, 9));
    let mut h = 0u64;
    f(this, &mut h);
    h
}

unsafe extern "system" fn heap_gpu_start_x(this: *mut c_void) -> u64 {
    if let Some(p) = super::console_heap::start(this as usize) {
        return p;
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut u64) -> *mut u64 = std::mem::transmute(orig_fn(this, 10));
    let mut h = 0u64;
    f(this, &mut h);
    h
}

unsafe extern "system" fn dev_create_descriptor_heap_x(this: *mut c_void, desc: *const [u32; 4], riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let mut d = if desc.is_null() { [u32::MAX; 4] } else { *desc };
    d[0] = pc_heap_type(d[0]);
    let desc = if desc.is_null() { desc } else { &d as *const [u32; 4] };
    let sampler = d[0] == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32;
    if d[0] != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32 && !sampler {
        return dev_create_descriptor_heap(this, desc as usize, riid, ppv);
    }
    // views: an SRV / UAV pair per console slot (in the shared shader-visible heap, the
    // title's own a CPU-only mirror – `console_heap`); samplers: one per slot
    let pc_n = if sampler { d[1] } else { d[1].saturating_mul(2) };
    let visible = d[2] & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32 != 0;
    let shared = match ID3D12Device::from_raw_borrowed(&this) {
        Some(dev) if !sampler && !desc.is_null() => super::console_heap::shared_heap(dev),
        _ => false,
    };
    let flags = if shared { d[2] & !(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32) } else { d[2] };
    let pc = [d[0], pc_n, flags, d[3]];
    let hr = dev_create_descriptor_heap(this, pc.as_ptr() as usize, riid, ppv);
    if hr >= 0 {
        let raw = *ppv;
        let heap = ID3D12DescriptorHeap::from_raw_borrowed(&raw).unwrap();
        let dev = ID3D12Device::from_raw_borrowed(&this).unwrap();
        let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        let gpu = if flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32 != 0 { heap.GetGPUDescriptorHandleForHeapStart().ptr } else { 0 };
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE(d[0] as i32));
        if sampler {
            // an S# of zeros – a slot nothing was written to – is a sampler on the console: point
            // filtering, wrap, mip 0 only. Every PC slot starts as that one, so a table entry the
            // title left empty samples as there (an unwritten PC descriptor is undefined).
            let zero = D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                MipLODBias: 0.0,
                MaxAnisotropy: 1,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                BorderColor: [0.0; 4],
                MinLOD: 0.0,
                MaxLOD: 0.0,
            };
            for k in 0..d[1] as u64 {
                dev.CreateSampler(&zero, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + k * inc as u64) as usize });
            }
        }
        if !super::console_heap::register(raw as usize, d[1], cpu, gpu, inc, sampler, shared, visible) {
            crate::xlog_warn!("console descriptor heap: no room in UMA for {} slots", d[1]);
        }
    }
    hr
}

unsafe extern "system" fn dev_increment_size_x(this: *mut c_void, ty: u32) -> u32 {
    let ty = pc_heap_type(ty);
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32 {
        return super::console_heap::SLOT;
    }
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32 {
        return super::console_heap::SAMPLER_SLOT;
    }
    let f: unsafe extern "system" fn(*mut c_void, u32) -> u32 = std::mem::transmute(orig_fn(this, 15));
    f(this, ty)
}

/// What a console view slot describes: (GFX10 format, image type, width, height, depth, mips)
/// from the view (or the resource when the view is NULL); None for buffers.
unsafe fn view_shape(res: &ID3D12Resource, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, dim: i32, array: u32, mips: u32) -> Option<(u32, crate::gpu::desc::ImageType, u32, u32, u32, u32)> {
    use crate::gpu::desc::ImageType as T;
    let r = res.GetDesc();
    let f = if format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN { r.Format } else { format };
    let fmt = crate::gpu::desc::gfx10_format(f).unwrap_or(0);
    let mips = if mips == 0 || mips == u32::MAX { r.MipLevels as u32 } else { mips };
    let (w, h, d) = (r.Width as u32, r.Height, r.DepthOrArraySize as u32);
    let ty = match dim {
        2 => T::D1,
        3 => T::D1Array,
        4 => T::D2,
        5 => T::D2Array,
        6 => T::D2Msaa,
        7 => T::D2MsaaArray,
        8 => T::D3,
        9 | 10 => T::Cube,
        _ => return None,
    };
    let depth = match ty {
        T::D3 => d,
        T::D1Array | T::D2Array | T::D2MsaaArray => array.max(1),
        // a cube view: its faces (6 per cube)
        T::Cube => array.max(6),
        _ => 1,
    };
    Some((fmt, ty, w, h, depth, mips))
}

/// `view_shape`, with a view of a shape XCL cannot describe counted (`outside`; `uav`: a UAV) –
/// and for a buffer's (a NULL desc: a view XCL could have made raw) whether the buffer is in
/// unified memory.
unsafe fn shape_or_count(r: &ID3D12Resource, uav: bool, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, dim: i32, array: u32, mips: u32) -> Option<(u32, crate::gpu::desc::ImageType, u32, u32, u32, u32)> {
    let s = view_shape(r, format, dim, array, mips);
    if s.is_none() {
        let buffer = (r.GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER).then(|| console_buffer(r.as_raw() as usize).is_some());
        super::outside::note_empty_view(if uav { super::outside::EmptyView::UavShape } else { super::outside::EmptyView::SrvShape }, None, buffer);
    }
    s
}

fn resource_dim_to_view(r: &D3D12_RESOURCE_DESC) -> i32 {
    match r.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if r.DepthOrArraySize > 1 {
                3
            } else {
                2
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            if r.DepthOrArraySize > 1 {
                5
            } else {
                4
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 8,
        _ => 1,
    }
}

/// acceleration structure SRVs outside unified memory (an empty BVH descriptor each)
static RTAS_OUTSIDE_UMA: AtomicU64 = AtomicU64::new(0);

/// Views made of title memory outside unified memory so far: (views given an empty descriptor –
/// all kinds, `outside` –, acceleration structures – an empty BVH descriptor each).
pub fn outside_uma_views() -> (u64, u64) {
    (super::outside::empty_views(), RTAS_OUTSIDE_UMA.load(Ordering::Relaxed))
}

/// V# of a buffer view (raw: 4-byte elements, num_records in bytes; structured / typed:
/// stride = element size, num_records in elements); empty when the buffer is not in UMA.
fn buffer_view(res: usize, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, first: u64, n: u32, stride: u32, raw: bool, uav: bool) -> [u32; 4] {
    // local fix: a read-only view of the title's buffer outside unified memory reads a mirror
    let mirrored = (!uav).then(|| title_address(res)).flatten().and_then(|ta| {
        let p = res as *mut c_void;
        let r = unsafe { ID3D12Resource::from_raw_borrowed(&p) }?;
        let width = (unsafe { r.GetDesc() }.Width as usize).saturating_sub(buffer_delta(res) as usize);
        unsafe { super::list_x::view_mirror(ta as u64, width, "buffer view") }.map(|m| (m, width))
    });
    let Some((at, bytes)) = console_buffer(res).or(mirrored) else {
        let ta = title_address(res);
        // the title memory it views, its elements as its V# would have them (`outside`: the
        // count by kind, the pages)
        let elem = u64::from(if raw {
            4
        } else if stride > 0 {
            stride
        } else {
            crate::gpu::desc::format_bytes(crate::gpu::desc::gfx10_format(format).unwrap_or(22))
        });
        super::outside::note_empty_view(
            if uav { super::outside::EmptyView::BufferUav } else { super::outside::EmptyView::BufferSrv },
            ta.map(|t| (t.saturating_add(first.saturating_mul(elem) as usize), u64::from(n).saturating_mul(elem))),
            None,
        );
        // ([diag] as before: its addresses compare with runs 62-64's)
        note_empty_view_at(if raw { "raw buffer view" } else { "buffer view" }, ta.unwrap_or(0).saturating_add((first as usize).saturating_mul(stride.max(if raw { 4 } else { 1 }) as usize)), n as u64 * stride.max(4) as u64);
        return [0; 4];
    };
    let fmt = crate::gpu::desc::gfx10_format(format).unwrap_or(22);
    let (stride, elem) = if raw {
        (0, 4)
    } else if stride > 0 {
        (stride, stride)
    } else {
        let e = crate::gpu::desc::format_bytes(fmt);
        (e, e)
    };
    let base = at as u64 + first * elem as u64;
    let room = (bytes as u64).saturating_sub(first * elem as u64);
    let records = if stride == 0 { (n as u64 * 4).min(room) } else { (n as u64).min(room / stride as u64) };
    crate::gpu::desc::buffer_words(base, stride, records as u32, fmt)
}

/// The title memory a buffer view of `res` names – its first element's address and the bytes of
/// its elements, as `buffer_view` counts an empty one (`outside`) – for XCL's record of the views
/// it writes (`console_heap::write_view`; None: no title address).
fn view_memory(res: usize, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, first: u64, n: u32, stride: u32, raw: bool) -> Option<(usize, u64)> {
    let elem = u64::from(if raw {
        4
    } else if stride > 0 {
        stride
    } else {
        crate::gpu::desc::format_bytes(crate::gpu::desc::gfx10_format(format).unwrap_or(22))
    });
    title_address(res).map(|t| (t.saturating_add(first.saturating_mul(elem) as usize), u64::from(n).saturating_mul(elem)))
}

/// The title address of a texture of a view (`title_textures`, a placed one), for XCL's record of
/// the views it writes (its bytes not counted: 0) – looked up when a line names the view's slot
/// (`console_heap::write_texture_view`): key lookups, `res` is never touched.
pub(super) fn texture_address(res: usize) -> Option<(usize, u64)> {
    super::title_textures::address(res).or_else(|| title_address(res)).map(|a| (a, 0))
}

/// Console buffer → a placed resource in the unified memory heap, so its console address is
/// what the recompiled shaders read through `mem`. None: not placed (fall back to committed).
/// A committed texture of console code: on the console its memory is unified memory too –
/// titles write it through its GPU address (XDefiant clears one with memset). It gets memory
/// of the console's size (XG; the PC's where XG has no model) and is created as a texture at
/// that address (`device_x::create_placed_resource_x`: kept in step with the memory where XG
/// lays it out); GetGPUVirtualAddress returns the address. The memory is the coherent
/// window's, as long as it keeps `COHERENT_KEPT` free; beyond that the texture is a plain PC
/// one (None). Unicorn Overlord's 2.2 GB of committed textures filled the 512 MB window in its
/// first second, leaving no room for readback heaps. (In the sparse windows instead, XDefiant
/// rendered black – not understood yet.)
/// bytes of the coherent window committed textures leave free: readback / write-back heaps
/// and buffers, XCL's blocks outside its arena pool
const COHERENT_KEPT: usize = 128 << 20;

unsafe fn place_console_texture(this: *mut c_void, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    let u = crate::gpu::uma::get()?;
    if ppv.is_null() || !crate::gpu::shader::readable(desc, 0x38) {
        return None;
    }
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    if !(2..=4).contains(&u32::from_le_bytes(x[0..4].try_into().unwrap())) {
        return None;
    }
    let (size, align) = match crate::hle::xg::Texture::new(&x) {
        Ok(t) if t.size() > 0 => (t.size(), t.alignment()),
        _ => {
            type F = unsafe extern "system" fn(*mut c_void, *mut [u64; 2], u32, u32, *const [u8; 0x38]) -> *mut [u64; 2];
            let pc: F = std::mem::transmute(orig_fn(this, 25));
            let mut r = [0u64; 2];
            pc(this, &mut r, 0, 1, &super::device_x::pc_resource_desc(&x));
            (r[0], r[1])
        }
    };
    if size == 0 || size == u64::MAX {
        return None;
    }
    let align = (align as usize).max(0x1_0000);
    let bytes = (size as usize).div_ceil(align) * align;
    if u.size().saturating_sub(u.used()) < bytes + COHERENT_KEPT {
        // (refused for the window's headroom: the caller makes a PC texture of its own, whose texels
        // the title's CPU writes do not reach – with 0023.2's 256-MiB window a refusal from 128 MiB
        // in use less the texture's size; the first 8 said, then at 16, 32, …)
        static REFUSED: AtomicU64 = AtomicU64::new(0);
        let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            crate::xlog_warn!(
                "D3D12.X: a committed texture of {} KB not placed in the coherent window ({} of {} MB in use, {} MB kept for readback heaps): a PC texture of its own, which the title's CPU writes do not reach (#{n})",
                bytes >> 10,
                u.used() >> 20,
                u.size() >> 20,
                COHERENT_KEPT >> 20
            );
        }
        return None;
    }
    let p = u.alloc(bytes, align)? as usize;
    let hr = super::device_x::with_source(super::device_x::Source::Committed, || super::device_x::create_placed_resource_x(this, p as u64, desc as *const u8, state as u32, clear as *const c_void, riid, ppv));
    if hr < 0 || (*ppv).is_null() {
        u.free(p);
        return None;
    }
    UMA_BUFFERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (p, size as usize, true));
    Some(hr)
}

/// Largest single `D3D12_HEAP_TYPE_READBACK` allocation kept on the coherent window; larger
/// ones spill to sparse VRAM so one big readback heap/buffer cannot exhaust coherent headroom.
const COHERENT_READBACK_MAX: usize = 64 << 20;
/// Largest single `D3D12_HEAP_TYPE_CUSTOM` + `WRITE_BACK` `COPY_DEST` buffer kept on coherent RAM.
const COHERENT_CUSTOM_WB_MAX: usize = 16 << 20;

/// bytes of the coherent window readback heaps and buffers leave free (XCL's blocks outside its
/// arena pool)
const COHERENT_FLOOR: usize = 16 << 20;

/// Whether a readback heap / buffer of `rounded` bytes may take coherent memory. The room
/// committed textures leave (`COHERENT_KEPT`) is kept for these: with the textures at that
/// limit (Unicorn Overlord's), a second 128 MB of headroom sent every readback buffer to the
/// sparse windows.
fn has_coherent_headroom(u: &crate::gpu::uma::Uma, rounded: usize) -> bool {
    u.size().saturating_sub(u.used()) >= COHERENT_FLOOR.min(u.size() / 8).saturating_add(rounded)
}

/// Sparse-backed buffers whose `Map(0, NULL, ...)` should read back their full range from VRAM
/// (readback buffers that spilled to sparse VRAM or `COPY_DEST` buffers in `CUSTOM + WRITE_BACK`).
static SPARSE_READBACK: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

fn note_sparse_readback(res: usize) {
    SPARSE_READBACK.lock().unwrap().get_or_insert_with(HashSet::new).insert(res);
}

/// Whether `props` asks for CPU-cached readback memory. On Xbox UMA, `D3D12_HEAP_TYPE_CUSTOM`
/// with `D3D12_CPU_PAGE_PROPERTY_WRITE_BACK` is the general CPU-cached graphics pool (used for
/// hundreds of MB of VBs/IBs/CBs/UAVs), so only explicit `D3D12_HEAP_TYPE_READBACK` heaps — or
/// small non-UAV `COPY_DEST` buffers — stay in the 512 MB coherent window.
fn is_coherent_readback_buffer(props: &D3D12_HEAP_PROPERTIES, state: u32, flags: D3D12_RESOURCE_FLAGS, bytes: usize) -> bool {
    if props.Type == D3D12_HEAP_TYPE_READBACK {
        return bytes <= COHERENT_READBACK_MAX;
    }
    props.Type == D3D12_HEAP_TYPE_CUSTOM
        && props.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
        && state == D3D12_RESOURCE_STATE_COPY_DEST.0 as u32
        && (flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0
        && bytes <= COHERENT_CUSTOM_WB_MAX
}

fn is_cpu_readback_buffer(props: &D3D12_HEAP_PROPERTIES, state: u32, flags: D3D12_RESOURCE_FLAGS) -> bool {
    props.Type == D3D12_HEAP_TYPE_READBACK
        || (props.Type == D3D12_HEAP_TYPE_CUSTOM
            && props.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
            && state == D3D12_RESOURCE_STATE_COPY_DEST.0 as u32
            && (flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0)
}

unsafe fn place_console_buffer_sparse(this: *mut c_void, d: &D3D12_RESOURCE_DESC, bytes: usize, state: u32, readback_on_null_map: bool, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    let (p, _) = super::sparse::alloc(bytes, 0x1_0000)?;
    if let Some((hr, delta)) = super::sparse::place_buffer(this, p, d, state, riid, ppv) {
        UMA_BUFFERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (p, bytes, true));
        if delta != 0 {
            BUFFER_DELTA.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, delta as u64);
        }
        if readback_on_null_map {
            note_sparse_readback(*ppv as usize);
        }
        return Some(hr);
    }
    super::sparse::free(p);
    None
}

fn uma_shadowed() -> bool {
    crate::gpu::uma::get().is_some_and(|u| u.shadowed())
}

/// Sanitize a console buffer description and initial state for placement in a coherent
/// cross-adapter UMA heap (`OpenExistingHeapFromAddress`).
fn sanitize_coherent_buffer(desc: &D3D12_RESOURCE_DESC, state: usize) -> (D3D12_RESOURCE_DESC, u32) {
    let mut d = *desc;
    d.Flags = D3D12_RESOURCE_FLAGS(d.Flags.0 & 0xFF);
    // a shadowed window's heap is video memory, not a cross-adapter heap over process memory
    if !uma_shadowed() {
        d.Flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
    }
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Alignment = 0;
    (d, state as u32 & PC_RESOURCE_STATES)
}

unsafe fn place_console_buffer(this: *mut c_void, props: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    let u = crate::gpu::uma::get()?;
    if UMA_BUFFER.lock().unwrap().is_empty() || ppv.is_null() {
        return None;
    }
    let d: D3D12_RESOURCE_DESC = std::ptr::read(desc as *const D3D12_RESOURCE_DESC);
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || d.Width == 0 {
        return None;
    }
    let bytes = d.Width as usize;
    let st = state as u32 & PC_RESOURCE_STATES;
    let heap_props = (props != 0 && crate::gpu::shader::readable(props, std::mem::size_of::<D3D12_HEAP_PROPERTIES>()))
        .then(|| std::ptr::read_unaligned(props as *const D3D12_HEAP_PROPERTIES));
    let rounded = (bytes + 0xFFFF) & !0xFFFF;
    let prefer_coherent = heap_props.as_ref().is_some_and(|hp| is_coherent_readback_buffer(hp, st, d.Flags, bytes))
        && has_coherent_headroom(u, rounded);
    let readback_on_null_map = heap_props.as_ref().is_some_and(|hp| is_cpu_readback_buffer(hp, st, d.Flags));
    // Non-readback (and general CUSTOM+WRITE_BACK) committed console buffers live in sparse VRAM
    // windows; small genuine readback buffers prefer coherent committed RAM (spilling to sparse if full).
    if !prefer_coherent && u.has_sparse() {
        if let Some(hr) = place_console_buffer_sparse(this, &d, bytes, st, readback_on_null_map, riid, ppv) {
            return Some(hr);
        }
    }
    let Some(p) = u.alloc(rounded, 0x1_0000).map(|a| a as usize) else {
        if prefer_coherent && u.has_sparse() {
            return place_console_buffer_sparse(this, &d, bytes, st, readback_on_null_map, riid, ppv);
        }
        return None;
    };
    // the heap from OpenExistingHeapFromAddress is cross-adapter: row-major + sanitized flags & state
    let (d, st) = sanitize_coherent_buffer(&d, state);
    let k = u.window_of(p)?;
    let heap = (*UMA_HEAPS.lock().unwrap().get(k)?)?;
    let hr = dev_create_placed_resource(this, heap, p - u.window(k).0, &d as *const _ as usize, st as usize, clear, riid, ppv);
    if hr < 0 || (*ppv).is_null() {
        u.free(p);
        static ONCE: AtomicU64 = AtomicU64::new(0);
        if ONCE.fetch_add(1, Ordering::Relaxed) == 0 {
            crate::xlog_warn!("console buffer in UMA: CreatePlacedResource {hr:#x} – keeping a separate resource (the shader will not see it)");
        }
        return None;
    }
    UMA_BUFFERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (p, bytes, true));
    // Map must hand out the same memory the shaders read (checked once)
    static CHECKED: AtomicU64 = AtomicU64::new(0);
    if CHECKED.fetch_add(1, Ordering::Relaxed) == 0 {
        let raw = *ppv;
        if let Some(r) = ID3D12Resource::from_raw_borrowed(&raw) {
            let mut m: *mut c_void = std::ptr::null_mut();
            if r.Map(0, None, Some(&mut m)).is_ok() {
                r.Unmap(0, None);
                if m as usize != p {
                    crate::xlog_warn!("console buffer in UMA: Map returns {m:?}, not {p:#x} – CPU writes will not reach the console address");
                } else {
                    crate::xlog_info!("console buffers in UMA: Map = console address ({p:#x})");
                }
            }
        }
    }
    // a readback buffer in a shadowed window: what the GPU copied into it is in video memory
    if readback_on_null_map && u.shadowed() {
        note_sparse_readback(*ppv as usize);
    }
    Some(hr)
}

/// A buffer the title places at its own address (CreatePlacedResourceX): at a placement
/// boundary (64 KiB) in unified memory it is that memory, placed in the window's heap; the
/// title's allocation stays the title's.
pub(super) unsafe fn place_at_title_address(this: *mut c_void, va: usize, desc: &[u8; 0x38], state: u32, clear: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    let u = crate::gpu::uma::get()?;
    let k = u.window_of(va)?;
    let (base, size) = u.window(k);
    let mut d: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(desc.as_ptr() as *const D3D12_RESOURCE_DESC);
    let bytes = d.Width as usize;
    // a placed PC buffer starts at 64 KiB: one at another address starts below it and XCL adds
    // the difference where PC methods take an offset into it (`buffer_delta`)
    let start = va & !0xFFFF;
    let delta = va - start;
    if bytes == 0 || va - base + bytes > size {
        return None;
    }
    // the title's own memory (a sparse window): a resource over its video-memory tiles
    if u.is_sparse(va) {
        let (hr, delta) = super::sparse::place_buffer(this, va, &d, state, riid, ppv)?;
        UMA_BUFFERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (va, bytes, false));
        if delta != 0 {
            BUFFER_DELTA.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, delta as u64);
        }
        return Some(hr);
    }
    let heap = (*UMA_HEAPS.lock().unwrap().get(k)?)?;
    if !u.shadowed() {
        d.Flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
    }
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Alignment = 0;
    d.Width = (delta + bytes) as u64;
    let hr = dev_create_placed_resource(this, heap, start - base, &d as *const _ as usize, state as usize, clear as usize, riid, ppv);
    if hr < 0 || (*ppv).is_null() {
        return None;
    }
    UMA_BUFFERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (va, bytes, false));
    if delta != 0 {
        BUFFER_DELTA.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, delta as u64);
    }
    Some(hr)
}

/// buffers placed below their console address: resource → bytes before it
static BUFFER_DELTA: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// Where offset 0 of a console buffer is in its PC resource (0 for most).
pub fn buffer_delta(res: usize) -> u64 {
    BUFFER_DELTA.lock().unwrap().as_ref().and_then(|m| m.get(&res).copied()).unwrap_or(0)
}

#[cfg(test)]
pub(super) fn set_test_buffer_delta(res: usize, delta: Option<u64>) {
    let mut g = BUFFER_DELTA.lock().unwrap();
    match delta {
        Some(d) => {
            g.get_or_insert_with(HashMap::new).insert(res, d);
        }
        None => {
            if let Some(m) = g.as_mut() {
                m.remove(&res);
            }
        }
    }
}

#[cfg(test)]
pub(super) fn set_test_title_address(res: usize, va: Option<usize>) {
    let mut g = TITLE_ADDRESS.lock().unwrap();
    match va {
        Some(v) => {
            g.get_or_insert_with(HashMap::new).insert(res, v);
        }
        None => {
            if let Some(m) = g.as_mut() {
                m.remove(&res);
            }
        }
    }
}

/// `res` as a console buffer in unified memory at `at` (not XCL's memory: nothing is freed with it)
#[cfg(test)]
pub(super) fn set_test_console_buffer(res: usize, at: Option<(usize, usize)>) {
    let mut g = UMA_BUFFERS.lock().unwrap();
    match at {
        Some((p, n)) => {
            g.get_or_insert_with(HashMap::new).insert(res, (p, n, false));
        }
        None => {
            if let Some(m) = g.as_mut() {
                m.remove(&res);
            }
        }
    }
}

/// resource Release (every caller): a console buffer's unified memory goes with it
/// Map: on the console every resource is CPU-visible memory. One in unified memory that the
/// PC cannot map (a texture XCL keeps in step with it) gives its unified-memory address – what
/// the console gives; the CPU's writes there reach the texture (`title_textures`).
unsafe extern "system" fn res_map(this: *mut c_void, sub: u32, range: *const c_void, data: *mut *mut c_void) -> HRESULT {
    if let Some(a) = traced_res(this as usize) {
        crate::xlog_info!("[trace] Map of the resource at {a:#x} ({this:p}), subresource {sub}; from {}", crate::hle::kernelx::callers(1));
    }
    // a resource in unified memory: its console address (no PC mapping – the PC's would be
    // the start of the PC resource, before the address for a buffer placed below it)
    if let Some((p, bytes)) = console_buffer(this as usize) {
        if crate::gpu::uma::get().is_some_and(|u| u.is_gpu_copy(p)) {
            if !range.is_null() {
                let r = *(range as *const D3D12_RANGE);
                if r.End > r.Begin {
                    let begin = r.Begin.min(bytes);
                    let end = r.End.min(bytes);
                    if end > begin {
                        super::sparse::readback_now(p + begin, end - begin);
                    }
                }
            } else if SPARSE_READBACK.lock().unwrap().as_ref().is_some_and(|s| s.contains(&(this as usize))) {
                super::sparse::readback_now(p, bytes);
            }
        }
        if !data.is_null() {
            *data = p as *mut c_void;
        }
        UNMAPPABLE.lock().unwrap().get_or_insert_with(HashSet::new).insert(this as usize);
        return S_OK;
    }
    let f: unsafe extern "system" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> HRESULT = std::mem::transmute(orig_fn(this, slot_of(this, "Map")));
    let hr = f(this, sub, range, data);
    if hr >= 0 {
        return hr;
    }
    match super::title_textures::address(this as usize).or_else(|| TITLE_ADDRESS.lock().unwrap().as_ref().and_then(|m| m.get(&(this as usize)).copied())) {
        Some(p) => {
            if !data.is_null() {
                *data = p as *mut c_void;
            }
            UNMAPPABLE.lock().unwrap().get_or_insert_with(HashSet::new).insert(this as usize);
            S_OK
        }
        None => {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                let d = ID3D12Resource::from_raw_borrowed(&this).map(|r| r.GetDesc());
                crate::xlog_warn!("D3D12.X: Map of a resource not in unified memory → {:#x} ({:?})", hr as u32, d.map(|d| (d.Dimension.0, d.Width, d.Height, d.Format.0, d.Flags.0)));
            }
            hr
        }
    }
}

/// WriteToSubresource(subresource, box, data, row pitch, depth pitch): the CPU writing texels.
/// Every console resource is CPU-visible memory, a PC texture only in a CPU-visible heap.
unsafe extern "system" fn res_write_to_subresource(this: *mut c_void, sub: u32, dst_box: *const D3D12_BOX, data: *const c_void, row_pitch: u32, depth_pitch: u32) -> HRESULT {
    let _xcl_api = crate::waitwatch::api("real::res_write_to_subresource");
    if let Some(a) = traced_res(this as usize) {
        crate::xlog_info!("[trace] WriteToSubresource into the resource at {a:#x} ({this:p}), subresource {sub}, row pitch {row_pitch}; from {}", crate::hle::kernelx::callers(1));
    }
    type F = unsafe extern "system" fn(*mut c_void, u32, *const D3D12_BOX, *const c_void, u32, u32) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "WriteToSubresource")));
    let hr = f(this, sub, dst_box, data, row_pitch, depth_pitch);
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static FAILED: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    if hr < 0 && FAILED.fetch_add(1, Ordering::Relaxed) < 8 {
        let d = ID3D12Resource::from_raw_borrowed(&this).map(|r| r.GetDesc());
        let b = dst_box.as_ref().map(|b| (b.left, b.top, b.right, b.bottom));
        crate::xlog_warn!(
            "D3D12.X: WriteToSubresource({sub}, box {b:?}, row pitch {row_pitch}) of {:?} → {:#x} (call #{n})",
            d.map(|d| (d.Dimension.0, d.Width, d.Height, d.Format.0, d.Layout.0, d.Flags.0)),
            hr as u32
        );
    }
    hr
}

/// resources the title placed at its own address that got a PC resource of their own: on the
/// console Map gives that address (the CPU's view of the resource)
static TITLE_ADDRESS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// The title address a resource stands for (buffers in unified memory, placed resources).
pub(super) fn title_address(res: usize) -> Option<usize> {
    console_buffer(res).map(|b| b.0).or_else(|| TITLE_ADDRESS.lock().unwrap().as_ref().and_then(|m| m.get(&res).copied()))
}

/// Local fix: the PC buffer resource that stands for title memory `[va, va + len)` – a buffer
/// the title placed at its own address that got a PC resource of its own (`TITLE_ADDRESS`) –
/// and the PC offset of `va` in it. GPU work on that buffer (ResolveQueryData, copies, UAV
/// writes) lands in the PC resource, not in the title's memory.
/// The resource comes with a reference of the caller's (taken while it is still registered),
/// so a copy recorded from it keeps it until the copy ran.
pub(super) unsafe fn title_buffer_at(va: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
    let end = va.checked_add(len)?;
    let g = TITLE_ADDRESS.lock().unwrap();
    let m = g.as_ref()?;
    for (&res, &at) in m.iter() {
        if va < at || res == 0 {
            continue;
        }
        let p = res as *mut c_void;
        let Some(r) = ID3D12Resource::from_raw_borrowed(&p) else { continue };
        let d = r.GetDesc();
        if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            continue;
        }
        let delta = buffer_delta(res);
        let size = (d.Width as usize).saturating_sub(delta as usize);
        if end <= at.saturating_add(size) {
            return Some((r.clone(), (va - at) as u64 + delta));
        }
    }
    None
}

/// Local diagnostic: the placed title resources nearest to `va` (res, address, PC width, delta).
pub(super) unsafe fn describe_near(va: usize) -> String {
    let g = TITLE_ADDRESS.lock().unwrap();
    let Some(m) = g.as_ref() else { return "no placed resources".into() };
    let mut v: Vec<(usize, usize, usize)> = m.iter().map(|(&r, &a)| (a.abs_diff(va), r, a)).collect();
    v.sort_unstable();
    let total = v.len();
    let near: Vec<String> = v.iter().take(4).map(|&(dist, r, a)| {
        let p = r as *mut c_void;
        let (dim, w) = ID3D12Resource::from_raw_borrowed(&p).map_or((0, 0), |x| { let d = x.GetDesc(); (d.Dimension.0, d.Width) });
        format!("{a:#x} (dist {dist:#x}, dim {dim}, width {w:#x}, delta {:#x})", buffer_delta(r))
    }).collect();
    format!("{total} placed resources; nearest: {}", near.join("; "))
}

pub(super) fn note_title_address(res: usize, va: usize) {
    TITLE_ADDRESS.lock().unwrap().get_or_insert_with(HashMap::new).insert(res, va);
}

/// resources whose Map gave their unified-memory address (no PC mapping to undo)
static UNMAPPABLE: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

unsafe extern "system" fn res_unmap(this: *mut c_void, sub: u32, range: *const c_void) {
    if UNMAPPABLE.lock().unwrap().as_ref().is_some_and(|s| s.contains(&(this as usize))) {
        // (a texture kept in step with title memory: what was written while it was mapped)
        super::title_textures::note_unmap(this as usize);
        return;
    }
    let f: unsafe extern "system" fn(*mut c_void, u32, *const c_void) = std::mem::transmute(orig_fn(this, slot_of(this, "Unmap")));
    f(this, sub, range)
}

unsafe extern "system" fn res_release(this: *mut c_void) -> u32 {
    hooked_release(this, Kind::Resource)
}

/// The Release of an adopted object of `kind` (every caller: the title, XCL, the host's own
/// calls through the object's table – D3DMetal's on threads of its own too, which have no TEB:
/// what runs here before the object is held touches atomics only, `late_release` says how). With `late_release::defers(kind)` its last reference is
/// held until every queue is past the work submitted so far, and what XCL keeps by the
/// object's address goes with its real end (`release_held`); on the Mac the object's memory
/// (its backing, its pins) stays as long as the object.
///
/// The test for the last reference (AddRef, compare with 2, Release) runs under the object's
/// stripe: two last-but-one releases at once otherwise both missed it, and the object went at
/// once, inside the hook – possibly from inside D3DMetal's ExecuteCommandLists, while the
/// command buffer that had just used it was being committed. The hook takes no lock but the
/// stripe and the ledger's leaf lock, and ends nothing itself (D3DMetal calls it re-entrantly).
pub(super) unsafe fn hooked_release(this: *mut c_void, kind: Kind) -> u32 {
    let release: RefFn = std::mem::transmute(orig_fn(this, 2));
    if !super::late_release::defers(kind) {
        let n = release(this);
        if n == 0 {
            gone(this as usize, kind);
        }
        return n;
    }
    let add_ref: RefFn = std::mem::transmute(orig_fn(this, 1));
    let left = {
        let _one = super::late_release::stripe(this as usize);
        // (held only when AddRef and Release both say so: a count that does not add up – not
        // a COM count, or a release not through this table meanwhile – goes as it is)
        let a = add_ref(this);
        let r = release(this);
        if a == 2 && r == 1 {
            // the caller's reference, the last, is the ledger's now
            None
        } else {
            Some(release(this))
        }
    };
    match left {
        None => {
            // elsewhere than on the Mac what XCL keeps by its address goes now, as it did
            if !super::late_release::mac() {
                gone(this as usize, kind);
            }
            super::late_release::hold(this as usize, kind);
            0
        }
        Some(0) => {
            // a release that is not through this table ended it meanwhile
            gone(this as usize, kind);
            0
        }
        Some(n) => {
            // one reference left: maybe the ledger's, after work of XCL's own on the object
            // (an upload into a texture the title let go of) – that work is waited for too
            if n == 1 {
                super::late_release::touched(this as usize, kind);
            }
            n
        }
    }
}

/// The ledger lets a held reference go (`late_release`, outside every lock of XCL's). When it is
/// the object's last, what XCL keeps by the object's address goes first (on the Mac: lookups,
/// backing memory, pins), the object being still alive, and its end comes outside the stripe
/// (its destructor can release other objects, whose hooks take locks of their own). When XCL
/// took another reference meanwhile, only the ledger's goes: the other one's Release is the
/// last then, and is held in turn. Objects that are not adopted (a sparse pool made before the
/// device was) go through their own table.
pub(super) unsafe fn release_held(ptr: usize, kind: Kind) {
    let this = ptr as *mut c_void;
    let (add_ref, release): (RefFn, RefFn) = if is_adopted(this) {
        (std::mem::transmute(orig_fn(this, 1)), std::mem::transmute(orig_fn(this, 2)))
    } else {
        (std::mem::transmute(*vt(this).add(1)), std::mem::transmute(*vt(this).add(2)))
    };
    let left = {
        let _one = super::late_release::stripe(ptr);
        let a = add_ref(this);
        let r = release(this);
        if a == 2 && r == 1 {
            None
        } else {
            Some(release(this))
        }
    };
    let mac = crate::util::mac_host();
    match left {
        None => {
            // local fix (kept): what XCL keeps of it goes BEFORE the final Release. Forgetting
            // a resource after it left a window in which `title_textures::poll_unwatched`
            // (present thread, under the TEXTURES lock) found the entry and AddRef'd a
            // destroyed object (access violation reading 0x8 in IUnknown::clone). (The
            // ledger's reference keeps it alive meanwhile: one taken through a lookup before
            // it went is the last then, and is held in turn.)
            if mac {
                gone(ptr, kind);
            }
            release(this);
        }
        // (a count that did not add up and the object ended: what XCL keeps goes after all)
        Some(0) if mac => gone(ptr, kind),
        Some(_) => {}
    }
}

/// An object of `kind` goes for good: what XCL keeps by its address goes with it (a later
/// object may get the same address).
unsafe fn gone(ptr: usize, kind: Kind) {
    match kind {
        Kind::Resource => forget_resource(ptr),
        Kind::PipelineState => {
            // a stand-in pipeline takes its background-built real pipeline with it
            forget_pso(ptr);
            super::pso_async::release(super::pso_async::released(ptr));
        }
        // a console heap's slots go with it
        Kind::DescriptorHeap => super::console_heap::unregister(ptr),
        Kind::Heap => heap_gone(ptr),
        Kind::CommandList | Kind::DmaList => {
            super::list_x::on_release(ptr);
            super::bind::forget(ptr as *mut c_void);
        }
        Kind::CommandAllocator => {
            super::alloc_pool::forget(ptr);
            super::list_x::on_allocator_release(ptr);
            // (its recordings are done: what `indirect` held for them is let go)
            if crate::util::mac_host() {
                super::indirect::allocator_reset(ptr);
            }
        }
        Kind::CommandSignature => super::bind::forget_mac_signatures(ptr),
        _ => {}
    }
}

unsafe fn forget_resource(res: usize) {
    if let Some(s) = UNMAPPABLE.lock().unwrap().as_mut() {
        s.remove(&res);
    }
    if let Some(s) = SPARSE_READBACK.lock().unwrap().as_mut() {
        s.remove(&res);
    }
    if let Some(m) = BUFFER_DELTA.lock().unwrap().as_mut() {
        m.remove(&res);
    }
    // (a resource the title placed at its address: its census entry goes too, when it has one –
    // `outside`; the other releases never look at the census's lock)
    let placed = TITLE_ADDRESS.lock().unwrap().as_mut().is_some_and(|m| m.remove(&res).is_some());
    if placed {
        super::outside::forget(res);
    }
    super::sparse::forget_buffer(res);
    super::present::forget(res);
    super::vram::forget(res);
    super::lazy_tex::forget(res);
    super::title_textures::forget(res);
    let gone = UMA_BUFFERS.lock().unwrap().as_mut().and_then(|m| m.remove(&res));
    if let (Some((p, _, true)), Some(u)) = (gone, crate::gpu::uma::get()) {
        if u.is_sparse(p) {
            super::sparse::free_from_resource_release(p);
        } else {
            u.free(p);
        }
    }
}

/// A stand-in pipeline released for good takes its background-built real pipeline with it
/// (`gone`).
unsafe extern "system" fn pso_release(this: *mut c_void) -> u32 {
    hooked_release(this, Kind::PipelineState)
}

/// A pipeline state is gone: drop what XCL keeps by its address (a later pipeline may get the
/// same address and must not inherit its root signature or compute pass).
/// compute pipelines that run a translated console shader
static TRANSLATED_COMPUTE: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// graphics pipelines built from translated console shaders
static TRANSLATED_GRAPHICS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Whether `pso` is a graphics pipeline of translated console shaders.
/// `XCL_TRACE_FRAME`: the console VS and PS (their dump names' hashes) of a translated PSO.
static PSO_SHADERS: Mutex<Option<HashMap<usize, (u64, u64)>>> = Mutex::new(None);

/// translated pipeline → its input layout as text (`XCL_TRACE_FRAME`)
static PSO_LAYOUTS: Mutex<Option<HashMap<usize, String>>> = Mutex::new(None);

pub fn pso_layout(pso: usize) -> Option<String> {
    PSO_LAYOUTS.lock().unwrap().as_ref()?.get(&pso).cloned()
}

pub fn pso_shaders(pso: usize) -> Option<(u64, u64)> {
    PSO_SHADERS.lock().unwrap().as_ref()?.get(&pso).copied()
}

pub fn is_translated_graphics(pso: usize) -> bool {
    pso != 0 && TRANSLATED_GRAPHICS.lock().unwrap().as_ref().is_some_and(|s| s.contains(&pso))
}

/// graphics pipelines given the generated rect list GS (`rect_list_gs`)
static RECT_LIST_GS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Whether `pso` (as `is_translated_graphics` takes it: a stand-in resolved) draws rect lists
/// whole with the generated GS. Its draws must not be expanded to two triangles a rect as well:
/// each half is three corners of the rect and the GS would complete both.
pub fn has_rect_list_gs(pso: usize) -> bool {
    pso != 0 && RECT_LIST_GS.lock().unwrap().as_ref().is_some_and(|s| s.contains(&pso))
}

/// Note `pso`, made from `copy`, if it kept the generated rect list GS (`rect_gs`; a pipeline
/// made again without it, `retry_without_rect_gs`, did not).
fn note_rect_list_gs(pso: usize, copy: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, rect_gs: bool) {
    if pso != 0 && rect_gs && !copy.GS.pShaderBytecode.is_null() {
        RECT_LIST_GS.lock().unwrap().get_or_insert_with(HashSet::new).insert(pso);
    }
}

/// Whether `pso` runs a translated console compute shader.
pub fn is_translated_compute(pso: usize) -> bool {
    pso != 0 && TRANSLATED_COMPUTE.lock().unwrap().as_ref().is_some_and(|s| s.contains(&pso))
}

/// pipelines the title got with XCL's fallback shaders – its own console shaders have no
/// translation, or the driver refused its shaders – → whether they compute: they draw and compute
/// nothing, and no bind gives them to the PC (`bind::unbuilt`)
static FALLBACK_PSOS: Mutex<Option<HashMap<usize, bool>>> = Mutex::new(None);

unsafe fn note_fallback_pso(ppv: *mut *mut c_void, compute: bool) {
    if !ppv.is_null() && !(*ppv).is_null() {
        FALLBACK_PSOS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, compute);
    }
}

/// Whether `pso` is a pipeline of XCL's fallback shaders: Some(it computes).
pub fn fallback_kind(pso: usize) -> Option<bool> {
    if pso == 0 {
        return None;
    }
    FALLBACK_PSOS.lock().unwrap().as_ref()?.get(&pso).copied()
}

#[cfg(test)]
pub(super) fn register_fallback_for_test(pso: usize, compute: bool) {
    if pso != 0 {
        FALLBACK_PSOS.lock().unwrap().get_or_insert_with(HashMap::new).insert(pso, compute);
    }
}

#[cfg(test)]
pub(super) fn register_translated_compute_for_test(pso: usize) {
    if pso != 0 {
        TRANSLATED_COMPUTE.lock().unwrap().get_or_insert_with(HashSet::new).insert(pso);
    }
}

/// (tests) `pso` runs the console compute program `hash` (`threads` in a group), as a translated
/// pipeline does (`pso_console_cs`).
#[cfg(test)]
pub(super) fn register_console_cs_for_test(pso: usize, hash: u64, threads: u32) {
    PSO_CS.lock().unwrap().get_or_insert_with(HashMap::new).insert(pso, (hash, threads));
}

#[cfg(test)]
pub(super) fn register_rect_list_gs_for_test(pso: usize) {
    if pso != 0 {
        RECT_LIST_GS.lock().unwrap().get_or_insert_with(HashSet::new).insert(pso);
    }
}

#[cfg(test)]
pub(super) fn register_translated_graphics_for_test(pso: usize) {
    if pso != 0 {
        TRANSLATED_GRAPHICS.lock().unwrap().get_or_insert_with(HashSet::new).insert(pso);
    }
}

#[cfg(test)]
pub(super) fn forget_pso_for_test(pso: usize) {
    forget_pso(pso);
}

fn forget_pso(pso: usize) {
    if let Some(s) = TRANSLATED_COMPUTE.lock().unwrap().as_mut() {
        s.remove(&pso);
    }
    if let Some(s) = TRANSLATED_GRAPHICS.lock().unwrap().as_mut() {
        s.remove(&pso);
    }
    if let Some(s) = RECT_LIST_GS.lock().unwrap().as_mut() {
        s.remove(&pso);
    }
    if let Some(m) = PSO_RS.lock().unwrap().as_mut() {
        m.remove(&pso);
    }
    if let Some(m) = PSO_USER_SGPRS.lock().unwrap().as_mut() {
        m.remove(&pso);
    }
    if let Some(m) = PSO_CS.lock().unwrap().as_mut() {
        m.remove(&pso);
    }
    if let Some(m) = FALLBACK_PSOS.lock().unwrap().as_mut() {
        m.remove(&pso);
    }
    super::device_x::forget_base(pso);
    // the compute pass goes with the last user of its entry (`Drop for TwoPassPso`)
    let gone = TWO_PASS.lock().unwrap().as_mut().and_then(|m| m.remove(&pso));
    drop(gone);
}

/// resource #11 GetGPUVirtualAddress for console code
unsafe extern "system" fn res_gpu_va_x(this: *mut c_void) -> u64 {
    if let Some((p, _)) = console_buffer(this as usize) {
        return p as u64;
    }
    // (a native host's answer for a texture is not known to be 0: the title's address first)
    if crate::gpu::shader::NATIVE_HOST_MEMORY.load(Ordering::Relaxed) {
        let placed = super::title_textures::address(this as usize).or_else(|| TITLE_ADDRESS.lock().unwrap().as_ref().and_then(|m| m.get(&(this as usize)).copied()));
        if let Some(p) = placed {
            return p as u64;
        }
    }
    let f: unsafe extern "system" fn(*mut c_void) -> u64 = std::mem::transmute(orig_fn(this, 11));
    // a texture has no GPU address on the PC (0) – on the console every resource has one, and
    // titles use a texture's as the CPU's pointer to it (a retail game clears a 256x256 R32F one
    // through it: with 0 it wrote 256 KB at address 0): the title's address it was placed at
    match f(this) {
        0 => {
            let placed = TITLE_ADDRESS.lock().unwrap().as_ref().and_then(|m| m.get(&(this as usize)).copied());
            placed.or_else(|| texture_memory(this)).unwrap_or(0) as u64
        }
        va => va,
    }
}

/// Memory for a texture the title did not place itself (a committed one) asking for its
/// address – on the console every texture has one (see `res_gpu_va_x`). Address space for the
/// texels of the PC description (+ a third for mips and 64 KiB of padding), its pages committed
/// as the title writes them (`kernelx::lazy`): the clears of GPU-written targets seen so far
/// cost nothing until done. What the title writes there is not uploaded to the texture, and the
/// memory stays with the address (not freed with the resource).
unsafe fn texture_memory(res: *mut c_void) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_READWRITE};
    static LOCK: Mutex<()> = Mutex::new(());
    let _g = LOCK.lock().unwrap();
    if let Some(p) = TITLE_ADDRESS.lock().unwrap().as_ref().and_then(|m| m.get(&(res as usize)).copied()) {
        return Some(p);
    }
    let d = ID3D12Resource::from_raw_borrowed(&res)?.GetDesc();
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return None;
    }
    let bits = crate::gpu::desc::gfx10_format(d.Format).map_or(128, |f| crate::gpu::desc::format_bytes(f).max(1) as u64 * 8);
    let texels = d.Width.checked_mul(d.Height as u64)?.checked_mul(d.DepthOrArraySize.max(1) as u64)?;
    let bytes = (texels.checked_mul(bits)? / 8 * 4 / 3 + 0x1_0000).next_multiple_of(0x1_0000);
    if bytes > 1 << 30 {
        return None;
    }
    let p = VirtualAlloc(std::ptr::null(), bytes as usize, MEM_RESERVE, PAGE_READWRITE) as usize;
    if p == 0 {
        return None;
    }
    for page in (p..p + bytes as usize).step_by(0x1_0000) {
        crate::hle::kernelx::lazy::mark(page);
    }
    note_title_address(res as usize, p);
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "D3D12.X: GetGPUVirtualAddress of a committed {}x{} texture (format {}, flags {:#x}): {bytes:#x} bytes at {p:#x} for the title to write through (not uploaded)",
            d.Width,
            d.Height,
            d.Format.0,
            d.Flags.0
        );
    }
    Some(p)
}

/// local diagnostic: an empty V# for a view of title memory at `va` (`kind`), logged once per
/// address for the first 64 addresses (which memory shaders lose their access to)
fn note_empty_view_at(kind: &str, va: usize, bytes: u64) {
    static SEEN: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap();
    let s = g.get_or_insert_with(HashSet::new);
    if s.len() < 64 && s.insert(va) {
        crate::xlog_info!("[diag] empty V# #{}: {kind} at {va:#x} ({bytes:#x} bytes) – outside unified memory", s.len());
    }
}

/// (diagnostic `XCL_TRACE_PAGES`) The title address of `res` if it lies over a traced page.
pub(super) fn traced_res(res: usize) -> Option<usize> {
    if res == 0 || !crate::hle::kernelx::tracing() {
        return None;
    }
    let a = title_address(res).or_else(|| super::title_textures::address(res))?;
    crate::hle::kernelx::traced_range(a, 1).then_some(a)
}

/// local diagnostic (`XCL_TRACE_PAGES`): a view of a resource over a traced page – what it is
/// and who made it.
unsafe fn note_traced_view(kind: &str, res: *mut c_void, extra: &str) {
    if !crate::hle::kernelx::tracing() {
        return;
    }
    let Some(ta) = title_address(res as usize) else { return };
    let Some(r) = ID3D12Resource::from_raw_borrowed(&res) else { return };
    let d = r.GetDesc();
    let len = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER { (d.Width as usize).saturating_sub(buffer_delta(res as usize) as usize) } else { 0x1_0000 };
    let textures = super::title_textures::overlapping(ta, len.max(1));
    if !crate::hle::kernelx::traced_range(ta, len) && !textures.iter().any(|&(_, va)| crate::hle::kernelx::traced_range(va, 1)) {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 48 {
        crate::xlog_info!(
            "[trace] {kind} of a resource at {ta:#x} over a traced page: dimension {}, {}x{}x{}, format {}, flags {:#x}{extra}; from {}",
            d.Dimension.0,
            d.Width,
            d.Height,
            d.DepthOrArraySize,
            d.Format.0,
            d.Flags.0,
            crate::hle::kernelx::callers(2)
        );
    }
}

/// local diagnostic: a view of a small title texture (data-sized: at most 256x16) – where
/// console code writes results it reads back
unsafe fn note_small_view(kind: &str, res: *mut c_void) {
    let Some(r) = ID3D12Resource::from_raw_borrowed(&res) else { return };
    let d = r.GetDesc();
    if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Width <= 256 && d.Height <= 16 {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 32 {
            crate::xlog_info!("[diag] {kind} of a small texture {}x{} format {} at title address {:x?} (res {:#x})", d.Width, d.Height, d.Format.0, title_address(res as usize), res as usize);
        }
    }
}

/// #17 CreateConstantBufferView: a V# of float4 rows at the buffer's console address
/// (`desc::cbv_words`; unified memory, anything else gets an empty V#). No PC CBV: translated
/// shaders read buffers through `mem`.
unsafe extern "system" fn dev_create_cbv_x(this: *mut c_void, desc: *const D3D12_CONSTANT_BUFFER_VIEW_DESC, cpu: u64) {
    let _xcl_api = crate::waitwatch::api("real::dev_create_cbv_x");
    let Some(slot) = super::console_heap::slot(cpu).filter(|s| !s.sampler) else {
        let f: unsafe extern "system" fn(*mut c_void, *const D3D12_CONSTANT_BUFFER_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 17));
        return f(this, desc, cpu);
    };
    let (va, size) = desc.as_ref().map_or((0, 0), |d| (d.BufferLocation, d.SizeInBytes));
    if crate::hle::kernelx::traced_range(va as usize, size as usize) {
        crate::xlog_info!("[trace] CBV at {va:#x} ({size} bytes) over a traced page; from {}", crate::hle::kernelx::callers(1));
    }
    super::console_heap::write_view(&slot, &cbv_view(va, size), "CBV", || (va != 0).then_some((va as usize, u64::from(size))));
}

/// The V# of a CBV of `size` bytes at `va` (`desc::cbv_words`): of unified memory, of a view
/// mirror, else empty – counted (`outside`) and its first 64 addresses logged (`note_empty_view_at`).
unsafe fn cbv_view(va: u64, size: u32) -> [u32; 4] {
    let in_uma = crate::gpu::uma::get().is_some_and(|u| u.contains(va as usize));
    let mirror = if in_uma { None } else { super::list_x::view_mirror(va, size as usize, "constant buffer view") };
    if !in_uma && mirror.is_none() {
        super::outside::note_empty_view(super::outside::EmptyView::Cbv, (va != 0).then_some((va as usize, u64::from(size))), None);
        note_empty_view_at("CBV", va as usize, size as u64);
    }
    let (va, size) = if in_uma { (va, size) } else if let Some(m) = mirror { (m as u64, size) } else { (0, 0) };
    crate::gpu::desc::cbv_words(va, size)
}

/// #22 CreateSampler: the PC sampler at the slot's index, the S# in XCL ABI form (word 3
/// [11:0] = sampler heap index; the state lives in the PC sampler).
pub(super) unsafe extern "system" fn dev_create_sampler_x(this: *mut c_void, desc: *const D3D12_SAMPLER_DESC, cpu: u64) {
    let f: unsafe extern "system" fn(*mut c_void, *const D3D12_SAMPLER_DESC, u64) = std::mem::transmute(orig_fn(this, 22));
    let Some(slot) = super::console_heap::slot(cpu).filter(|s| s.sampler) else { return f(this, desc, cpu) };
    f(this, desc, slot.pc_srv);
    super::console_heap::write_view(&slot, &[0, 0, 0, slot.index & 0xFFF], "sampler", || None);
}

/// Copy `n` console slots from `src` to `dst` (both in console heaps of one kind): the PC
/// descriptors (2 per view slot) and the slots. False: not two console ranges.
unsafe fn copy_console_slots(this: *mut c_void, n: u32, dst: u64, src: u64, ty: u32) -> bool {
    use super::console_heap::{copy_words, slot, SAMPLER_SLOT, SLOT};
    let (Some(d0), Some(s0)) = (slot(dst), slot(src)) else { return false };
    if d0.sampler != s0.sampler {
        return false;
    }
    let ty = pc_heap_type(ty);
    let f: unsafe extern "system" fn(*mut c_void, u32, u64, u64, u32) = std::mem::transmute(orig_fn(this, 24));
    f(this, if d0.sampler { n } else { 2 * n }, d0.pc_srv, s0.pc_srv, ty);
    if !d0.sampler {
        super::console_heap::publish_range(&d0, n);
    }
    let step = if d0.sampler { SAMPLER_SLOT } else { SLOT } as u64;
    for k in 0..n as u64 {
        let (d, s) = (slot(dst + k * step), slot(src + k * step));
        if let (Some(d), Some(s)) = (d, s) {
            copy_words(&s, &d);
        }
        // (the view census: both PC descriptors of the slot were copied above, in the title's heap
        // and then in the shared heap)
        if let Some(d) = d {
            super::console_heap::note_copied_view(&d, s.as_ref());
        }
    }
    true
}

/// Descriptors of `n` ranges of `sizes` (null: one each) – the view census's count of copies
/// outside the console heaps.
unsafe fn descriptors_in(n: u32, sizes: *const u32) -> u64 {
    if sizes.is_null() {
        return u64::from(n);
    }
    (0..n as usize).map(|r| u64::from(*sizes.add(r))).sum()
}

/// `XCL_TRACE_FRAME`: the device's descriptor copies (first few, and a count)
fn note_copy_call(what: &str, n: u32, dst: u64, src: u64) {
    static N: AtomicU64 = AtomicU64::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    if super::present::trace_frame() && (k < 4 || k.is_power_of_two()) {
        crate::xlog_info!("frame trace: {what} #{k}: {n} from {src:#x} to {dst:#x}");
    }
}

static MIXED_COPIES: AtomicU64 = AtomicU64::new(0);

fn note_mixed_copy() {
    if MIXED_COPIES.fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_warn!("CopyDescriptors (console): range outside the XCL console heaps – copying on the PC only");
    }
}

/// #24 CopyDescriptorsSimple(n, dst, src, type)
unsafe extern "system" fn dev_copy_descriptors_simple_x(this: *mut c_void, n: u32, dst: u64, src: u64, ty: u32) {
    let _xcl_api = crate::waitwatch::api("real::dev_copy_descriptors_simple_x");
    let ty = pc_heap_type(ty);
    note_copy_call("CopyDescriptorsSimple", n, dst, src);
    if copy_console_slots(this, n, dst, src, ty) {
        return;
    }
    if super::console_heap::slot(dst).is_some() || super::console_heap::slot(src).is_some() {
        note_mixed_copy();
        return;
    }
    let f: unsafe extern "system" fn(*mut c_void, u32, u64, u64, u32) = std::mem::transmute(orig_fn(this, 24));
    f(this, n, dst, src, ty);
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32 {
        super::view_census::note_outside(u64::from(n));
    }
}

/// #23 CopyDescriptors(dst ranges, src ranges, type): range by range over console slots.
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn dev_copy_descriptors_x(this: *mut c_void, nd: u32, dsts: *const u64, dsizes: *const u32, ns: u32, srcs: *const u64, ssizes: *const u32, ty: u32) {
    let _xcl_api = crate::waitwatch::api("real::dev_copy_descriptors_x");
    let ty = pc_heap_type(ty);
    note_copy_call("CopyDescriptors", nd, if dsts.is_null() { 0 } else { *dsts }, if srcs.is_null() { 0 } else { *srcs });
    use super::console_heap::{slot, SAMPLER_SLOT, SLOT};
    let console = !dsts.is_null() && !srcs.is_null() && nd > 0 && slot(*dsts).is_some();
    if !console {
        if !srcs.is_null() && ns > 0 && slot(*srcs).is_some() {
            note_mixed_copy();
            return;
        }
        type F = unsafe extern "system" fn(*mut c_void, u32, *const u64, *const u32, u32, *const u64, *const u32, u32);
        let f: F = std::mem::transmute(orig_fn(this, 23));
        f(this, nd, dsts, dsizes, ns, srcs, ssizes, ty);
        // (a copy between PC heaps that are not console heaps: outside the view census's map)
        if ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32 && super::view_census::names().is_some() {
            super::view_census::note_outside(descriptors_in(nd, dsizes));
        }
        return;
    }
    // every descriptor as (dst, src) handle, ranges walked in step
    let step = if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32 { SAMPLER_SLOT } else { SLOT } as u64;
    let expand = |starts: *const u64, sizes: *const u32, n: u32| -> Vec<u64> {
        (0..n as usize).flat_map(|r| {
            let (h, len) = (*starts.add(r), if sizes.is_null() { 1 } else { *sizes.add(r) });
            (0..len as u64).map(move |k| h + k * step)
        })
        .collect()
    };
    let (d, s) = (expand(dsts, dsizes, nd), expand(srcs, ssizes, ns));
    for (a, b) in d.iter().zip(s.iter()) {
        if !copy_console_slots(this, 1, *a, *b, ty) {
            note_mixed_copy();
        }
    }
}

/// descriptor heap Release (every caller): a console heap's slots go with it (`gone`)
unsafe extern "system" fn heap_release(this: *mut c_void) -> u32 {
    hooked_release(this, Kind::DescriptorHeap)
}

/// #21 CreateDepthStencilView: the console's view formats as the PC's (`pc_view_format`).
unsafe extern "system" fn dev_create_dsv_x(this: *mut c_void, res: *mut c_void, desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC, cpu: u64) {
    let _xcl_api = crate::waitwatch::api("real::dev_create_dsv_x");
    note_traced_view("DSV", res, "");
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_DEPTH_STENCIL_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 21));
    let mut copy = desc.as_ref().copied();
    if let Some(c) = copy.as_mut() {
        c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::device_x::pc_target_format(c.Format.0 as u32) as i32);
    }
    // no description: the resource's format – which a depth buffer made typeless
    // (`device_x::pc_resource_desc`) is not one a view can have
    if copy.is_none() {
        copy = ID3D12Resource::from_raw_borrowed(&res).and_then(|r| default_dsv(&r.GetDesc()));
    }
    // a native host: the resource's own depth family whatever the view names (Metal ends the
    // process on a view of another family, `device_x::depth_only`)
    if crate::util::mac_host() {
        if let (Some(c), Some(r)) = (copy.as_mut(), ID3D12Resource::from_raw_borrowed(&res)) {
            let rd = r.GetDesc();
            let made = super::device_x::pc_depth_view_format(rd.Format.0 as u32, c.Format.0 as u32);
            trace_depth_view("depth", res, &rd, desc.as_ref().map_or(0, |d| d.Format.0), made as i32);
            c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(made as i32);
        }
    }
    f(this, res, copy.as_ref().map_or(desc, |c| c as *const _), cpu)
}

/// `XCL_TRACE_DEPTH_VIEWS=1`: every view made of a resource in a depth format family (the
/// format asked for, the one made, the resource) – flushed line by line, since a view the host
/// cannot make ends the process there (D3DMetal: Metal's texture assertion).
unsafe fn trace_depth_view(kind: &str, res: *mut c_void, rd: &D3D12_RESOURCE_DESC, asked: i32, made: i32) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !crate::util::mac_host() || !matches!(rd.Format.0, 19..=22 | 39..=41 | 44..=47 | 53..=56) || !*ON.get_or_init(|| std::env::var_os("XCL_TRACE_DEPTH_VIEWS").is_some()) {
        return;
    }
    crate::xlog_info!(
        "depth views: {kind} view format {asked} → {made} of {res:p} (format {}, {}x{}x{}, {} mips, {} samples, flags {:#x})",
        rd.Format.0,
        rd.Width,
        rd.Height,
        rd.DepthOrArraySize,
        rd.MipLevels,
        rd.SampleDesc.Count,
        rd.Flags.0
    );
    crate::log::flush();
}

/// The view a DSV without a description has, for a depth buffer `pc_resource_desc` made
/// typeless (None: the resource's own format is a depth one).
fn default_dsv(d: &D3D12_RESOURCE_DESC) -> Option<D3D12_DEPTH_STENCIL_VIEW_DESC> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let format = match d.Format.0 {
        19 => 20,
        39 => 40,
        44 => 45,
        53 => 55,
        _ => return None,
    };
    let mut v = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT(format), ..Default::default() };
    if d.DepthOrArraySize > 1 {
        v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: d.DepthOrArraySize as u32 };
    } else {
        v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    }
    Some(v)
}

/// A shader view `v` (None: the resource's default one) of `rd` with the PC's format names
/// (`device_x::pc_shader_view_format`) – None: as it is.
fn pc_srv(rd: &D3D12_RESOURCE_DESC, v: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    if rd.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return None;
    }
    let rf = rd.Format.0 as u32;
    let mut out = match v {
        Some(v) => *v,
        None => {
            // only a typeless depth buffer needs a description of its own
            if !matches!(rf, 19 | 39 | 44 | 53) {
                return None;
            }
            let mut v = D3D12_SHADER_RESOURCE_VIEW_DESC { Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
            if rd.DepthOrArraySize > 1 {
                v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: u32::MAX, ArraySize: rd.DepthOrArraySize as u32, ..Default::default() };
            } else {
                v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                v.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: u32::MAX, ..Default::default() };
            }
            v
        }
    };
    if out.ViewDimension == D3D12_SRV_DIMENSION_BUFFER || out.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE {
        return None;
    }
    let f = super::device_x::pc_shader_view_format(rf, out.Format.0 as u32);
    let stencil = super::device_x::stencil_view(rf, f);
    if v.is_some() && f == out.Format.0 as u32 && !stencil {
        return None;
    }
    out.Format = DXGI_FORMAT(f as i32);
    // the PC reads stencil from plane 1; the console's view of it is plane 0 in a stencil format
    if stencil {
        if out.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D {
            out.Anonymous.Texture2D.PlaneSlice = 1;
        } else if out.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY {
            out.Anonymous.Texture2DArray.PlaneSlice = 1;
        }
    }
    Some(out)
}

unsafe extern "system" fn dev_create_srv_x(this: *mut c_void, res: *mut c_void, desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC, cpu: u64) {
    let _xcl_api = crate::waitwatch::api("real::dev_create_srv_x");
    note_small_view("SRV", res);
    note_traced_view("SRV", res, "");
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 18));
    let mut copy = desc.as_ref().copied();
    if let Some(c) = copy.as_mut() {
        c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::device_x::pc_view_format(c.Format.0 as u32) as i32);
    }
    // a depth buffer's view in the formats the PC has for it (a D24S8 format itself, R16_UNORM of
    // a D16S8 buffer …: an invalid call, the device removed)
    if let Some(v) = ID3D12Resource::from_raw_borrowed(&res).and_then(|r| pc_srv(&r.GetDesc(), copy.as_ref())) {
        copy = Some(v);
    }
    if crate::util::mac_host() {
        if let Some(r) = ID3D12Resource::from_raw_borrowed(&res) {
            trace_depth_view("shader", res, &r.GetDesc(), desc.as_ref().map_or(0, |d| d.Format.0), copy.as_ref().map_or(0, |c| c.Format.0));
        }
    }
    let desc = copy.as_ref().map_or(desc, |c| c as *const _);
    let Some(slot) = super::console_heap::slot(cpu) else {
        f(this, res, desc, cpu);
        // (a PC heap that is not a console heap: outside the view census's map)
        return super::view_census::note_outside(1);
    };
    // Raytracing acceleration structure SRV (pResource == NULL, Location == console GPU VA):
    // translated shaders read BVH nodes from UMA (`bvh_intersect`), never from a PC DXR SRV,
    // so write the RDNA2 BVH descriptor directly and skip forwarding the console VA to PC.
    if let Some(v) = desc.as_ref().filter(|v| v.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE) {
        let va = v.Anonymous.RaytracingAccelerationStructure.Location;
        let in_uma = va != 0 && crate::gpu::uma::get().is_some_and(|u| u.contains(va as usize));
        if in_uma {
            let w = crate::gpu::desc::bvh_words(va, true);
            return super::console_heap::write_view(&slot, &[w[0], w[1], w[2], w[3], 0, 0, 0, 0], "acceleration structure SRV", || Some((va as usize, 0)));
        }
        if RTAS_OUTSIDE_UMA.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: CreateShaderResourceView(RAYTRACING_ACCELERATION_STRUCTURE) at {va:#x} is not in unified memory – writing empty BVH descriptor");
        }
        return super::console_heap::write_view(&slot, &[0; 8], "acceleration structure SRV", || (va != 0).then_some((va as usize, 0)));
    }
    // translated shaders declare every cube T# as a TextureCubeArray: a title's TEXTURECUBE
    // view becomes the cube array of that one cube (a dimension mismatch is undefined in D3D12)
    let cube = desc.as_ref().and_then(cube_as_cube_array);
    let desc = cube.as_ref().map_or(desc, |v| v as *const _);
    {
        let _xcl_api = crate::waitwatch::api("real::dev_create_srv_x: the PC's CreateShaderResourceView");
        f(this, res, desc, slot.pc_srv);
        // (the view census: what the SRV just made names – a buffer, or none for a null view)
        super::console_heap::note_pc_view(&slot, false, res as usize);
    }
    {
        let _xcl_api = crate::waitwatch::api("real::dev_create_srv_x: console_heap::publish");
        super::console_heap::publish(&slot, false);
    }
    super::console_heap::note_resource(&slot, res as usize);
    if super::present::trace_frame() && super::title_textures::address(res as usize).is_some() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 24 {
            let rd = ID3D12Resource::from_raw_borrowed(&res).map(|r| r.GetDesc());
            let v = desc.as_ref().map(|v| (v.Format.0, v.ViewDimension.0, v.Shader4ComponentMapping, v.Anonymous.Texture2D.MostDetailedMip, v.Anonymous.Texture2D.MipLevels, v.Anonymous.Texture2D.ResourceMinLODClamp));
            crate::xlog_info!(
                "frame trace: SRV of title texture {res:p} {:?}: view (format, dimension, mapping, mip, mips, clamp) {v:x?}",
                rd.map(|d| (d.Width, d.Height, d.Format.0, d.MipLevels, d.Flags.0))
            );
        }
    }
    let Some(r) = ID3D12Resource::from_raw_borrowed(&res) else {
        return super::console_heap::write_view(&slot, &[0; 8], "SRV of no resource", || None);
    };
    if let Some(v) = desc.as_ref().filter(|v| v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
        let b = &v.Anonymous.Buffer;
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        let named = || view_memory(res as usize, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw);
        return super::console_heap::write_view(&slot, &buffer_view(res as usize, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw, false), "buffer SRV", named);
    }
    let (format, dim, array, mips) = match desc.as_ref() {
        Some(v) => {
            let a = &v.Anonymous;
            let (array, mips) = match v.ViewDimension.0 {
                2 => (1, a.Texture1D.MipLevels),
                3 => (a.Texture1DArray.ArraySize, a.Texture1DArray.MipLevels),
                4 => (1, a.Texture2D.MipLevels),
                5 => (a.Texture2DArray.ArraySize, a.Texture2DArray.MipLevels),
                7 => (a.Texture2DMSArray.ArraySize, 1),
                8 => (1, a.Texture3D.MipLevels),
                9 => (6, a.TextureCube.MipLevels),
                10 => (a.TextureCubeArray.NumCubes.max(1) * 6, a.TextureCubeArray.MipLevels),
                _ => (1, 1),
            };
            (v.Format, v.ViewDimension.0, array, mips)
        }
        None => {
            let d = r.GetDesc();
            (d.Format, resource_dim_to_view(&d), d.DepthOrArraySize as u32, d.MipLevels as u32)
        }
    };
    match shape_or_count(r, false, format, dim, array, mips) {
        Some((fmt, ty, w, h, d, m)) => super::console_heap::write_texture_view(&slot, &crate::gpu::desc::xcl_image_for_view(slot.index, fmt, ty, w, h, d, m), "texture SRV", res as usize),
        None => super::console_heap::write_texture_view(&slot, &[0; 8], "SRV of a shape XCL cannot describe", res as usize),
    }
}

/// A TEXTURECUBE view as the TEXTURECUBEARRAY of its one cube (None: any other view).
fn cube_as_cube_array(v: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    if v.ViewDimension != D3D12_SRV_DIMENSION_TEXTURECUBE {
        return None;
    }
    // SAFETY: the union member the view dimension names
    let c = unsafe { v.Anonymous.TextureCube };
    Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
                MostDetailedMip: c.MostDetailedMip,
                MipLevels: c.MipLevels,
                First2DArrayFace: 0,
                NumCubes: 1,
                ResourceMinLODClamp: c.ResourceMinLODClamp,
            },
        },
        ..*v
    })
}

/// A views-by-address texture (`resource_at`): the resource (0: it could not be made) and how
/// `device_x::create_placed_resource_x` made it (None: not known – the view census is off, or the
/// creation said nothing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ViewTexture {
    pub res: usize,
    pub made: Option<super::device_x::MadeAs>,
}

/// (address, the PC part of a resource desc) of a view by address
type MadeKey = (u64, [u8; 0x38]);
/// the textures views by address named (`resource_at`): MADE holds the only reference to each
static MADE: Mutex<Option<HashMap<MadeKey, ViewTexture>>> = Mutex::new(None);
/// inserts into MADE that replaced a texture another thread made for the same view at the same
/// time (`resource_at`'s look-up and insert are two lock sections): that one lives on outside MADE
static MADE_REPLACED: AtomicU64 = AtomicU64::new(0);

/// The texture a view by address describes: `desc` (a resource desc) placed at `va`, made once
/// per address and desc – titles make views of the same memory again and again.
unsafe fn resource_at(this: *mut c_void, desc: *const u8, va: u64) -> *mut c_void {
    if desc.is_null() || va == 0 || !crate::gpu::shader::readable(desc as usize, 0x38) {
        return std::ptr::null_mut();
    }
    // the PC part of the desc; the flags (@0x30) are its last dword, padding follows
    let mut x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    x[0x34..].fill(0);
    if let Some(v) = MADE.lock().unwrap().get_or_insert_with(HashMap::new).get(&(va, x)) {
        return v.res as *mut c_void;
    }
    let mut r = std::ptr::null_mut();
    // (the view census: how the creation made it – none left from an earlier one on this thread)
    let census = super::view_census::on();
    if census {
        let _ = super::device_x::take_last_made();
    }
    let hr = super::device_x::with_source(super::device_x::Source::ViewAt, || super::device_x::create_placed_resource_x(this, va, x.as_ptr(), 0, std::ptr::null(), &ID3D12Resource::IID as *const _ as *const GUID, &mut r));
    let made = if census { super::device_x::take_last_made() } else { None };
    if hr < 0 || r.is_null() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!("D3D12.X: view at {va:#x}: the resource cannot be made ({hr:#x}); desc {x:02x?}");
        }
        r = std::ptr::null_mut();
    }
    if insert_made(MADE.lock().unwrap().get_or_insert_with(HashMap::new), (va, x), ViewTexture { res: r as usize, made }) {
        MADE_REPLACED.fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// A views-by-address texture `v` put in MADE (`m`) at `key` (`resource_at`): whether it replaced one
/// that another thread made for the same view at the same time – one that could be made (`res` not
/// 0), alive outside MADE from then on (`MADE_REPLACED`).
fn insert_made(m: &mut HashMap<MadeKey, ViewTexture>, key: MadeKey, v: ViewTexture) -> bool {
    m.insert(key, v).is_some_and(|w| w.res != 0)
}

/// (tests) `resource_at`: the texture a view by address of `desc` at `va` describes, made once
#[cfg(test)]
pub(super) unsafe fn resource_at_for_test(this: *mut c_void, desc: *const u8, va: u64) -> *mut c_void {
    resource_at(this, desc, va)
}

/// (tests) MADE's entry for a view by address at `va` of `desc` (its PC part: bytes 0x34.. zero)
#[cfg(test)]
pub(super) fn made_for_test(va: u64, desc: &[u8; 0x38]) -> Option<ViewTexture> {
    MADE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&(va, *desc)).copied())
}

/// The views-by-address textures (MADE's values) into `out`, copied under MADE's lock (the view
/// census, off the title's threads).
pub(super) fn view_textures(out: &mut Vec<ViewTexture>) {
    if let Some(m) = MADE.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        out.extend(m.values().copied());
    }
}

/// Textures made for views by address that a second thread's insert for the same view replaced in
/// MADE (alive, outside it) so far.
pub(super) fn made_replaced() -> u64 {
    MADE_REPLACED.load(Ordering::Relaxed)
}

/// (tests) MADE's entry for a view by address at `va` of `desc` (its PC part: bytes 0x34.. zero)
/// set – None: taken out.
#[cfg(test)]
pub(super) fn set_made_for_test(va: u64, desc: &[u8; 0x38], v: Option<ViewTexture>) {
    let mut g = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    match v {
        Some(v) => m.insert((va, *desc), v),
        None => m.remove(&(va, *desc)),
    };
}

/// device #34 MakeResident(count, objects) as the PC's (counted; lazy title textures left out).
unsafe extern "system" fn dev_make_resident_x(this: *mut c_void, n: u32, objects: *const *mut c_void) -> HRESULT {
    residency_x(this, false, n, objects)
}

/// device #35 Evict(count, objects) as the PC's: a lazy title texture is a reserved resource of
/// its own in Metal's residency set on D3DMetal – evicted, the next use of it would be of a
/// texture that is not resident (`lazy_tex::residency`).
unsafe extern "system" fn dev_evict_x(this: *mut c_void, n: u32, objects: *const *mut c_void) -> HRESULT {
    residency_x(this, true, n, objects)
}

unsafe fn residency_x(this: *mut c_void, evict: bool, n: u32, objects: *const *mut c_void) -> HRESULT {
    let _xcl_api = crate::waitwatch::api(if evict { "real::dev_evict_x" } else { "real::dev_make_resident_x" });
    type F = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, if evict { 35 } else { 34 }));
    if n == 0 || objects.is_null() || n > 1 << 20 || !crate::gpu::shader::readable(objects as usize, n as usize * 8) {
        return f(this, n, objects);
    }
    let all = std::slice::from_raw_parts(objects, n as usize);
    let kept = super::lazy_tex::residency(evict, all);
    if kept.len() == all.len() {
        return f(this, n, objects);
    }
    if kept.is_empty() {
        return S_OK;
    }
    f(this, kept.len() as u32, kept.as_ptr())
}

/// device #70 (a retail game): a shader resource view of memory, without a resource object:
/// (resource desc, { the PC's SRV desc; GPU address @0x28; … }, destination).
unsafe extern "system" fn dev_create_srv_at_x(this: *mut c_void, rdesc: *const u8, view: *const u8, cpu: u64) {
    let _xcl_api = crate::waitwatch::api("real::dev_create_srv_at_x");
    if view.is_null() || !crate::gpu::shader::readable(view as usize, 0x40) {
        return;
    }
    let va = (view.add(0x28) as *const u64).read_unaligned();
    let v = (view as *const D3D12_SHADER_RESOURCE_VIEW_DESC).read_unaligned();
    if v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER {
        let Some(slot) = super::console_heap::slot(cpu) else { return };
        let b = &v.Anonymous.Buffer;
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        let words = buffer_words_at(va, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw);
        // (its V# names the memory itself)
        return super::console_heap::write_view(&slot, &words, "buffer SRV by address", || None);
    }
    let r = resource_at(this, rdesc, va);
    // (no texture XCL could make for it: the slot gets an empty descriptor – counted, `outside`)
    if r.is_null() && va != 0 {
        super::outside::note_no_texture();
    }
    dev_create_srv_x(this, r, &v, cpu);
}

/// device #71: the same for an unordered access view ({ the PC's UAV desc; GPU address @0x28;
/// the counter's address @0x30; … }).
unsafe extern "system" fn dev_create_uav_at_x(this: *mut c_void, rdesc: *const u8, view: *const u8, cpu: u64) {
    let _xcl_api = crate::waitwatch::api("real::dev_create_uav_at_x");
    if view.is_null() || !crate::gpu::shader::readable(view as usize, 0x40) {
        return;
    }
    let va = (view.add(0x28) as *const u64).read_unaligned();
    let v = (view as *const D3D12_UNORDERED_ACCESS_VIEW_DESC).read_unaligned();
    if v.ViewDimension == D3D12_UAV_DIMENSION_BUFFER {
        let Some(slot) = super::console_heap::slot(cpu) else { return };
        let b = &v.Anonymous.Buffer;
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        let words = buffer_words_at(va, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw);
        // (its V# names the memory itself)
        return super::console_heap::write_view(&slot, &words, "buffer UAV by address", || None);
    }
    let r = resource_at(this, rdesc, va);
    // (no texture XCL could make for it: the slot gets an empty descriptor – counted, `outside`)
    if r.is_null() && va != 0 {
        super::outside::note_no_texture();
    }
    dev_create_uav_x(this, r, std::ptr::null_mut(), &v, cpu);
}

/// V# of `n` elements from element `first` of the buffer at `va`.
fn buffer_words_at(va: u64, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, first: u64, n: u32, stride: u32, raw: bool) -> [u32; 4] {
    let fmt = crate::gpu::desc::gfx10_format(format).unwrap_or(22);
    let (stride, elem) = match (raw, stride) {
        (true, _) => (0, 4),
        (false, 0) => {
            let e = crate::gpu::desc::format_bytes(fmt);
            (e, e)
        }
        (false, s) => (s, s),
    };
    let records = if stride == 0 { n.saturating_mul(4) } else { n };
    let base = va + first * elem as u64;
    // (outside unified memory: counted – translated programs read 0 there, below 4 GiB window 0's
    // bytes, and write nowhere)
    super::outside::note_view_by_address(va, base);
    crate::gpu::desc::buffer_words(base, stride, records, fmt)
}

unsafe extern "system" fn dev_create_uav_x(this: *mut c_void, res: *mut c_void, counter: *mut c_void, desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC, cpu: u64) {
    let _xcl_api = crate::waitwatch::api("real::dev_create_uav_x");
    note_small_view("UAV", res);
    note_traced_view("UAV", res, "");
    // the view's format as the PC's for the resource (B5G5R5A1 of a target made R8G8B8A8,
    // `device_x::pc_resource_desc`: an invalid call, the device removed)
    let mut copy = desc.as_ref().copied();
    if let (Some(c), Some(r)) = (copy.as_mut(), ID3D12Resource::from_raw_borrowed(&res)) {
        let rd = r.GetDesc();
        let asked = c.Format.0;
        c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::device_x::pc_shader_view_format(rd.Format.0 as u32, c.Format.0 as u32) as i32);
        trace_depth_view("unordered access", res, &rd, asked, c.Format.0);
    }
    let desc = copy.as_ref().map_or(desc, |c| c as *const _);
    super::present::note_use(res as usize, super::present::USE_UAV);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 19));
    if super::present::trace_frame() {
        let d = ID3D12Resource::from_raw_borrowed(&res).map(|r| r.GetDesc());
        if d.is_some_and(|d| d.Width >= 1920 && d.Flags.0 & 1 != 0) {
            let s = super::console_heap::slot(cpu);
            crate::xlog_info!("frame trace: UAV of render target {res:p} {:?} at {cpu:#x}: console slot {:?}, view {:?}", d.map(|d| (d.Width, d.Height, d.Format.0)), s.as_ref().map(|s| (s.index, s.pc_uav, s.at)), desc.as_ref().map(|v| (v.Format.0, v.ViewDimension.0)));
        }
    }
    // a resource without ALLOW_UNORDERED_ACCESS (a console depth buffer that also had it: the PC
    // refuses the pair, `device_x::pc_resource_desc`): a null view – a UAV of it is an invalid
    // call, and the device is removed (0x887A0001)
    let no_uav = ID3D12Resource::from_raw_borrowed(&res).is_some_and(|r| r.GetDesc().Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0);
    let null_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, ..Default::default() };
    let pc_uav = |at: u64| {
        if no_uav {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: a UAV of a resource that cannot have one on the PC (a depth buffer) – a null view");
            }
            f(this, std::ptr::null_mut(), std::ptr::null_mut(), &null_desc, at)
        } else {
            f(this, res, counter, desc, at)
        }
    };
    let Some(slot) = super::console_heap::slot(cpu) else {
        pc_uav(cpu);
        // (a PC heap that is not a console heap: outside the view census's map)
        return super::view_census::note_outside(1);
    };
    pc_uav(slot.pc_uav);
    // (the view census: what the UAV just made names – none for the null view)
    super::console_heap::note_pc_view(&slot, true, if no_uav { 0 } else { res as usize });
    super::console_heap::publish(&slot, true);
    super::console_heap::note_resource(&slot, res as usize);
    let Some(r) = ID3D12Resource::from_raw_borrowed(&res) else {
        return super::console_heap::write_view(&slot, &[0; 8], "UAV of no resource", || None);
    };
    let rd = r.GetDesc();
    if let Some(v) = desc.as_ref().filter(|v| v.ViewDimension == D3D12_UAV_DIMENSION_BUFFER) {
        let b = &v.Anonymous.Buffer;
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        let named = || view_memory(res as usize, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw);
        return super::console_heap::write_view(&slot, &buffer_view(res as usize, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw, true), "buffer UAV", named);
    }
    // UAV dimensions: 1 buffer, 2 tex1d, 3 tex1d array, 4 tex2d, 5 tex2d array, 8 tex3d
    let (format, dim, array, mip) = match desc.as_ref() {
        Some(v) => {
            let a = &v.Anonymous;
            let (array, mip) = match v.ViewDimension.0 {
                2 => (1, a.Texture1D.MipSlice),
                3 => (a.Texture1DArray.ArraySize, a.Texture1DArray.MipSlice),
                4 => (1, a.Texture2D.MipSlice),
                5 => (a.Texture2DArray.ArraySize, a.Texture2DArray.MipSlice),
                8 => (a.Texture3D.WSize, a.Texture3D.MipSlice),
                _ => (1, 0),
            };
            (v.Format, v.ViewDimension.0, array, mip)
        }
        None => (rd.Format, resource_dim_to_view(&rd), rd.DepthOrArraySize as u32, 0),
    };
    let Some((fmt, ty, w, h, d, _)) = shape_or_count(r, true, format, dim, array, 1) else {
        return super::console_heap::write_texture_view(&slot, &[0; 8], "UAV of a shape XCL cannot describe", res as usize);
    };
    // RDNA images have no SRV / UAV distinction: console shaders may read this slot too
    if dim == 4 {
        let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: if format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN { rd.Format } else { format },
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: mip, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 } },
        };
        if let Some(v) = pc_srv(&rd, Some(&srv)) {
            srv = v;
        }
        let g: unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 18));
        g(this, res, &srv, slot.pc_srv);
        super::console_heap::note_pc_view(&slot, false, res as usize);
        super::console_heap::publish(&slot, false);
    }
    let (w, h) = ((w >> mip).max(1), (h >> mip).max(1));
    super::console_heap::write_texture_view(&slot, &crate::gpu::desc::xcl_image_for_view(slot.index, fmt, ty, w, h, d, 1), "texture UAV", res as usize);
}

/// device #127 (a retail game): CreateCommittedResource with a barrier layout in the initial state's place
/// – the arguments of the PC's CreateCommittedResource3 (heap properties, flags, desc, layout,
/// clear value, protected session, castable formats, riid, resource).
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn dev_create_committed_resource_layout_x(
    this: *mut c_void,
    props: usize,
    flags: u32,
    desc: usize,
    layout: u32,
    clear: usize,
    _protected: usize,
    _castable: u32,
    _formats: usize,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    note_newer_device_method(127);
    let state = super::device_x::layout_state(layout) as usize;
    if flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY.0 as u32 != 0 && desc != 0 && crate::gpu::shader::readable(desc, 0x38) {
        return create_display_target(this, props, desc, state, clear, riid, ppv);
    }
    dev_create_committed_resource_x(this, props, flags as usize, desc, state, clear, riid, ppv)
}

/// A display target: its console memory comes from the title's allocation hook, as the console
/// runtime's does (a retail game gives its back buffers one block and asserts that it is used up); on the
/// PC it is a resource of its own.
unsafe fn create_display_target(this: *mut c_void, props: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    let d = super::device_x::pc_resource_desc(&x);
    let hr = dev_create_committed_resource(this, props, 0, d.as_ptr() as usize, state, clear, riid, ppv);
    if hr < 0 || ppv.is_null() || (*ppv).is_null() {
        crate::xlog_warn!("D3D12.X: display target: {hr:#x}; desc {x:02x?}");
        return hr;
    }
    let size = crate::hle::xg::Texture::new(&x).map_or(0, |t| t.size()) as usize;
    let at = if size > 0 { crate::hle::kernelx::runtime_alloc(size, crate::hle::kernelx::D3D_DISPLAY_TARGET) } else { None };
    if let Some(p) = at {
        note_title_address(*ppv as usize, p);
    }
    crate::xlog_info!(
        "D3D12.X: display target {}x{} format {}: {size:#x} bytes of the title's memory at {:#x}",
        u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()),
        u32::from_le_bytes(x[0x18..0x1C].try_into().unwrap()),
        u32::from_le_bytes(x[0x20..0x24].try_into().unwrap()),
        at.unwrap_or(0)
    );
    hr
}

unsafe extern "system" fn dev_create_committed_resource_x(this: *mut c_void, props: usize, flags: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if desc != 0 && std::env::var_os("XCL_D3D12_TRACE").is_some() && SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
        let w = |o: usize| *((desc + o) as *const u32);
        crate::xlog_info!(
            "CreateCommittedResource (console, slot 76): dimension {} {}x{} format {} flags {:#x}; console fields after the PC desc: +52 {:#x} +56 {:#x}",
            w(0),
            *((desc + 16) as *const u64),
            w(24),
            w(32),
            w(48),
            w(52),
            w(56)
        );
        crate::xlog_info!("  desc (dwords): {:x?}", (0..16).map(|k| w(4 * k)).collect::<Vec<_>>());
    }
    // console texture layouts (seen: 0x101, with 3 at +52) are not PC ones: the driver picks
    // its own (UNKNOWN); the console layout matters only where console code reads the memory
    let mut pc_desc = [0u8; 56];
    let console_desc = desc;
    let mut desc = desc;
    if desc != 0 {
        std::ptr::copy_nonoverlapping(desc as *const u8, pc_desc.as_mut_ptr(), 56);
        let layout = u32::from_le_bytes(pc_desc[44..48].try_into().unwrap());
        if layout > 3 {
            pc_desc[44..48].copy_from_slice(&0u32.to_le_bytes());
            pc_desc[52..56].copy_from_slice(&0u32.to_le_bytes());
            desc = pc_desc.as_ptr() as usize;
        }
    }
    if desc != 0 {
        if let Some(hr) = place_console_buffer(this, props, desc, state, clear, riid, ppv) {
            return hr;
        }
        if let Some(hr) = place_console_texture(this, console_desc, state, clear, riid, ppv) {
            return hr;
        }
    }
    // not placed in unified memory (e.g. its coherent window kept for readback heaps): a PC
    // resource of the PC's description – the console's flag bits (0x1000000, 0x300000 …) and
    // alignments made the PC refuse Fortnite's 3264x1836 scene targets (E_INVALIDARG, a crash)
    let pc_full = (console_desc != 0 && crate::gpu::shader::readable(console_desc, 0x38)).then(|| super::device_x::pc_resource_desc(&(console_desc as *const [u8; 0x38]).read_unaligned()));
    let desc = pc_full.as_ref().map_or(desc, |d| d.as_ptr() as usize);
    let mut clear_buf = [0u8; 24];
    let clear = super::device_x::pc_clear(clear as *const c_void, &mut clear_buf) as usize;
    // console-only state bits (e.g. 0x100000 on a display target) are not the PC's
    let hr = dev_create_committed_resource(this, props, flags, desc, state & PC_RESOURCE_STATES as usize, clear, riid, ppv);
    if hr < 0 {
        let pw = |o: usize| if props == 0 { 0 } else { *((props + o) as *const u32) };
        crate::xlog_warn!(
            "CreateCommittedResource (console): {hr:#x}; heap type {} cpu {} pool {}, heap flags {flags:#x}, state {state:#x}",
            pw(0),
            pw(4),
            pw(8)
        );
    }
    hr
}

pub(super) unsafe extern "system" fn dev_create_command_list_x(this: *mut c_void, mask: usize, ty: usize, alloc: usize, pso: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let pc_pso = super::console_list::pc_pso(pso as *mut c_void) as usize;
    let hr = dev_create_command_list(this, mask, ty, alloc, pc_pso, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        *ppv = super::console_list::create_with_allocator(*ppv, alloc as *mut c_void);
    }
    hr
}

unsafe extern "system" fn dev_create_compute_pso_x(this: *mut c_void, desc: *const c_void, a: usize, b: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let _xcl_api = crate::waitwatch::api("real::dev_create_compute_pso_x");
    if a != 0 || b != 0 {
        crate::xlog_warn!("CreateComputePipelineState (console, slot 62): unknown parameters {a:#x} {b:#x} ignored");
    }
    let hr = dev_create_compute_pso(this, desc, riid, ppv);
    // console code writes into pipeline objects (D3D12.X inline code): give it a console-shaped one
    if hr >= 0 && super::console_list::enabled() && !ppv.is_null() && !(*ppv).is_null() {
        *ppv = super::console_list::wrap_pso(*ppv, LAST_COMPUTE_TRANSLATED.with(|c| c.get()), LAST_COMPUTE_RS.with(|c| c.replace(0)));
    }
    hr
}

fn overrides(kind: Kind) -> Vec<(&'static str, usize)> {
    let mut v: Vec<(&'static str, usize)> = vec![("QueryInterface", qi_override as usize)];
    match kind {
        Kind::Device => v.extend_from_slice(&[
            ("CreateCommandQueue", dev_create_command_queue as usize),
            ("CheckFeatureSupport", dev_check_feature_support as usize),
            ("CreateCommandAllocator", dev_create_command_allocator as usize),
            ("CreateGraphicsPipelineState", dev_create_graphics_pso as usize),
            ("CreateComputePipelineState", dev_create_compute_pso as usize),
            ("CreateCommandList", dev_create_command_list as usize),
            ("CreateDescriptorHeap", dev_create_descriptor_heap as usize),
            ("CreateRootSignature", dev_create_root_signature as usize),
            ("CreateRenderTargetView", dev_create_rtv as usize),
            ("CreateCommittedResource", dev_create_committed_resource as usize),
            ("CreateHeap", dev_create_heap as usize),
            ("CreatePlacedResource", dev_create_placed_resource as usize),
            ("CreateReservedResource", dev_create_reserved_resource as usize),
            ("CreateFence", dev_create_fence as usize),
            ("CreateQueryHeap", dev_create_query_heap as usize),
            ("CreateCommandSignature", dev_create_command_signature as usize),
            ("CreatePipelineLibrary", dev_create_pipeline_library as usize),
            ("CreatePipelineState", dev_create_pipeline_state as usize),
            ("CreateCommandList1", dev_create_command_list1 as usize),
            ("CreateCommittedResource1", dev_create_committed_resource1 as usize),
            ("CreateHeap1", dev_create_heap1 as usize),
            ("CreateReservedResource1", dev_create_reserved_resource1 as usize),
            ("CreateStateObject", dev_create_state_object as usize),
            ("CreateCommittedResource2", dev_create_committed_resource2 as usize),
            ("CreatePlacedResource1", dev_create_placed_resource1 as usize),
            ("CreateCommandQueue1", dev_create_command_queue1 as usize),
            ("CreateShaderCacheSession", dev_create_shader_cache_session as usize),
            ("ShaderCacheControl", dev_shader_cache_control as usize),
        ]),
        Kind::CommandList => v.extend_from_slice(&[
            ("Release", cl_release as usize),
            ("Close", cl_close as usize),
            ("Reset", cl_reset as usize),
            ("ClearState", cl_clear_state as usize),
            ("DrawInstanced", cl_draw_instanced as usize),
            ("DrawIndexedInstanced", cl_draw_indexed_instanced as usize),
            ("SetPipelineState", cl_set_pipeline_state as usize),
            ("OMSetRenderTargets", cl_om_set_render_targets as usize),
            ("ClearRenderTargetView", cl_clear_rtv as usize),
            ("ExecuteIndirect", cl_execute_indirect as usize),
        ]),
        Kind::DmaList => v.extend_from_slice(&[
            ("Release", cl_release as usize),
            ("Close", cl_close as usize),
            ("Reset", cl_reset as usize),
        ]),
        Kind::CommandQueue => v.extend_from_slice(&[("Release", q_release as usize), ("ExecuteCommandLists", q_execute_command_lists as usize)]),
        Kind::CommandAllocator => v.extend_from_slice(&[("Release", alloc_release as usize), ("Reset", alloc_reset as usize)]),
        Kind::Resource => v.extend_from_slice(&[
            ("Release", res_release as usize),
            ("Map", res_map as usize),
            ("Unmap", res_unmap as usize),
            ("WriteToSubresource", res_write_to_subresource as usize),
        ]),
        Kind::PipelineState => v.push(("Release", pso_release as usize)),
        Kind::DescriptorHeap => v.push(("Release", heap_release as usize)),
        Kind::Heap => v.push(("Release", mem_heap_release as usize)),
        Kind::Fence => v.push(("Signal", fence_signal as usize)),
        Kind::CommandSignature if crate::util::mac_host() => v.push(("Release", signature_release as usize)),
        Kind::QueryHeap if super::late_release::defers(Kind::QueryHeap) => v.push(("Release", query_heap_release as usize)),
        Kind::RootSignature if super::late_release::defers(Kind::RootSignature) => v.push(("Release", root_signature_release as usize)),
        _ => {}
    }
    v
}

/// Slot of `method` in the class of an adopted object.
unsafe fn slot_of(this: *mut c_void, method: &str) -> usize {
    let ext = vt(this) as usize;
    let g = CLASSES.lock().unwrap();
    let c = g.iter().find(|c| c.ext == ext).expect("adopted class");
    layout::slot(c.iface, method).expect("method in layout")
}

/// Try to look up slot of `method` in the class of an adopted object without panicking.
unsafe fn try_slot_of(this: *mut c_void, method: &str) -> Option<usize> {
    if !is_adopted(this) {
        return None;
    }
    let ext = vt(this) as usize;
    let g = CLASSES.lock().unwrap();
    let c = g.iter().find(|c| c.ext == ext)?;
    layout::slot(c.iface, method)
}

unsafe extern "system" fn qi_override(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let f: QiFn = std::mem::transmute(orig_fn(this, 0));
    let hr = f(this, riid, ppv);
    if hr == E_NOINTERFACE && !riid.is_null() {
        let s = layout::guid_string(&*riid);
        if UNKNOWN_IIDS.lock().unwrap().insert(s.clone()) {
            crate::xlog_warn!("D3D12.X: QueryInterface({s}) – interface unknown on the PC (console-only?)");
        }
    }
    hr
}

/// device #0 QueryInterface for console code: the console device is also an IDXGIDevice
/// (`dxgi_device`). Only the title gets it – DXGI asks a D3D12 device the same while creating
/// a swap chain and must keep getting the PC answer.
unsafe extern "system" fn dev_qi_x(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if !riid.is_null() && !ppv.is_null() && super::dxgi_device::answers(&std::mem::transmute::<GUID, windows::core::GUID>(*riid)) {
        *ppv = super::dxgi_device::create(this);
        return S_OK;
    }
    qi_override(this, riid, ppv)
}

fn pc_iid(kind: Kind) -> GUID {
    layout::parse_guid(layout::find(kind.base()).map(|i| i.iid).unwrap_or(""))
}

macro_rules! as_usize {
    ($x:ident) => {
        usize
    };
}

/// Close: a failure is logged with what was recorded (titles stop on it; the PC runtime
/// refuses some calls only here). Newer D3D12 runtimes (e.g. Agility SDK 1.620+) swap the
/// command list's vtable pointer on Close; adopt the runtime's new state vtable so
/// subsequent Reset and console calls dispatch through the current native table.
unsafe extern "system" fn cl_close(this: *mut c_void) -> HRESULT {
    let _xcl_api = crate::waitwatch::api("real::cl_close");
    super::list_x::before_close(this);
    let ext = *(this as *const usize);
    let f: RefFn = std::mem::transmute(orig_fn(this, slot_of(this, "Close")));
    let hr = f(this) as HRESULT;
    preserve_vtable(this, ext);
    if hr < 0 {
        let ty: RefFn = std::mem::transmute(orig_fn(this, slot_of(this, "GetType")));
        crate::xlog_warn!("D3D12.X: command list {this:p} (type {}) Close → {:#x}", ty(this), hr as u32);
    }
    hr
}

/// Reset (PC path): re-adopt the runtime's new open-state vtable if Reset replaced it.
unsafe extern "system" fn cl_reset(this: *mut c_void, allocator: *mut c_void, initial_state: *mut c_void) -> HRESULT {
    let ext = *(this as *const usize);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT =
        std::mem::transmute(orig_fn(this, slot_of(this, "Reset")));
    let resolved = super::pso_async::resolve_for_bind(initial_state as usize) as *mut c_void;
    let hr = f(this, allocator, resolved);
    preserve_vtable(this, ext);
    if hr >= 0 {
        super::list_x::on_pc_reset(this);
    }
    hr
}

/// The PC size of a CheckFeatureSupport structure.
fn pc_feature_size(feature: i32) -> Option<usize> {
    use std::mem::size_of;
    Some(match D3D12_FEATURE(feature) {
        D3D12_FEATURE_D3D12_OPTIONS => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>(),
        D3D12_FEATURE_ARCHITECTURE => size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>(),
        D3D12_FEATURE_FEATURE_LEVELS => size_of::<D3D12_FEATURE_DATA_FEATURE_LEVELS>(),
        D3D12_FEATURE_FORMAT_SUPPORT => size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>(),
        D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS => size_of::<D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS>(),
        D3D12_FEATURE_FORMAT_INFO => size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>(),
        D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT => size_of::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>(),
        D3D12_FEATURE_SHADER_MODEL => size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>(),
        D3D12_FEATURE_D3D12_OPTIONS1 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>(),
        D3D12_FEATURE_ROOT_SIGNATURE => size_of::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>(),
        D3D12_FEATURE_ARCHITECTURE1 => size_of::<D3D12_FEATURE_DATA_ARCHITECTURE1>(),
        D3D12_FEATURE_D3D12_OPTIONS2 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS2>(),
        D3D12_FEATURE_SHADER_CACHE => size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>(),
        D3D12_FEATURE_D3D12_OPTIONS3 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>(),
        D3D12_FEATURE_EXISTING_HEAPS => size_of::<D3D12_FEATURE_DATA_EXISTING_HEAPS>(),
        D3D12_FEATURE_D3D12_OPTIONS4 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS4>(),
        D3D12_FEATURE_D3D12_OPTIONS5 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>(),
        D3D12_FEATURE_D3D12_OPTIONS6 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS6>(),
        D3D12_FEATURE_D3D12_OPTIONS7 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>(),
        D3D12_FEATURE_D3D12_OPTIONS8 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS8>(),
        D3D12_FEATURE_D3D12_OPTIONS9 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS9>(),
        D3D12_FEATURE_D3D12_OPTIONS10 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS10>(),
        D3D12_FEATURE_D3D12_OPTIONS11 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS11>(),
        D3D12_FEATURE_D3D12_OPTIONS12 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>(),
        D3D12_FEATURE_D3D12_OPTIONS13 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS13>(),
        _ => return None,
    })
}

/// Apply `config.raytracing` / `XCL_RAYTRACING` override (if any) to a successful
/// `CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5)` result and log the reported tier once.
unsafe fn adjust_raytracing_options5(feature: i32, data: *mut u8, size: u32) {
    if D3D12_FEATURE(feature) != D3D12_FEATURE_D3D12_OPTIONS5 || data.is_null() || (size as usize) < std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() {
        return;
    }
    let opts = &mut *(data as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS5);
    let host = opts.RaytracingTier.0;
    if let Some(tier) = crate::state::config().raytracing_tier_override() {
        opts.RaytracingTier = D3D12_RAYTRACING_TIER(tier as i32);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_info!("D3D12.X: CheckFeatureSupport(D3D12_OPTIONS5) → RaytracingTier {} (host {})", opts.RaytracingTier.0, host);
    }
}

/// CheckFeatureSupport(feature, data, size): console structures can be larger than the PC's
/// (XDefiant: D3D12_OPTIONS with 0x40 bytes, 0x3C on the PC – and the title stops on the
/// error). A size the PC refuses is retried with the PC's, the console's extra bytes zero.
///
/// A query about one of the console's own formats (116 – 120, `device_x::pc_view_format`) asks
/// the PC about the format the resource gets there, and the caller's format field is put back.
/// A retail title asked FORMAT_SUPPORT of D16_UNORM_S8_UINT (118), the PC called it unsupported,
/// and the title stopped on its assertion.
unsafe extern "system" fn dev_check_feature_support(this: *mut c_void, feature: i32, data: *mut u8, size: u32) -> HRESULT {
    let f: CheckFeatureSupportFn = std::mem::transmute(orig_fn(this, slot_of(this, "CheckFeatureSupport")));
    check_feature_support_x(f, this, feature, data, size)
}

type CheckFeatureSupportFn = unsafe extern "system" fn(*mut c_void, i32, *mut u8, u32) -> HRESULT;

/// `dev_check_feature_support` with the PC device's own CheckFeatureSupport `f`.
pub(super) unsafe fn check_feature_support_x(f: CheckFeatureSupportFn, this: *mut c_void, feature: i32, data: *mut u8, size: u32) -> HRESULT {
    let console = console_format_query(feature, data, size);
    let hr = check_feature_support_pc(f, this, feature, data, size);
    if let Some(format) = console {
        (data as *mut u32).write_unaligned(format);
    }
    hr
}

/// The features whose data starts with a DXGI_FORMAT the caller asks about.
fn feature_takes_format(feature: i32) -> bool {
    matches!(
        D3D12_FEATURE(feature),
        D3D12_FEATURE_FORMAT_SUPPORT | D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS | D3D12_FEATURE_FORMAT_INFO | D3D12_FEATURE_PLACED_RESOURCE_SUPPORT_INFO
    )
}

/// For a format query (`feature_takes_format`) about a console-only format: its PC format written
/// into `data` in its place, and the console's returned (to be put back after the call).
unsafe fn console_format_query(feature: i32, data: *mut u8, size: u32) -> Option<u32> {
    if !feature_takes_format(feature) || data.is_null() || size < 4 {
        return None;
    }
    let format = (data as *const u32).read_unaligned();
    let pc = super::device_x::pc_view_format(format);
    (pc != format).then(|| {
        (data as *mut u32).write_unaligned(pc);
        format
    })
}

unsafe fn check_feature_support_pc(f: CheckFeatureSupportFn, this: *mut c_void, feature: i32, data: *mut u8, size: u32) -> HRESULT {
    let hr = f(this, feature, data, size);
    if hr >= 0 {
        adjust_raytracing_options5(feature, data, size);
        return hr;
    }
    let Some(pc) = pc_feature_size(feature).filter(|&pc| !data.is_null() && pc != size as usize) else { return hr };
    let n = pc.min(size as usize);
    let mut tmp = vec![0u8; pc];
    std::ptr::copy_nonoverlapping(data, tmp.as_mut_ptr(), n); // input fields (format, sample count …)
    let hr2 = f(this, feature, tmp.as_mut_ptr(), pc as u32);
    if hr2 >= 0 {
        std::ptr::write_bytes(data, 0, size as usize);
        std::ptr::copy_nonoverlapping(tmp.as_ptr(), data, n);
        adjust_raytracing_options5(feature, data, size);
    }
    static SEEN: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap();
    if !seen.contains(&feature) {
        seen.push(feature);
        crate::xlog_info!("D3D12.X: CheckFeatureSupport({feature}) with the console's {size} bytes, the PC's {pc} → {:#x}", hr2 as u32);
    }
    hr2
}

/// Device creation methods ending in (REFIID riid, void** ppv).
macro_rules! creator {
    ($name:ident, $method:literal, $kind:expr, [$($a:ident),*]) => {
        pub(super) unsafe extern "system" fn $name(this: *mut c_void, $($a: usize,)* riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
            type F = unsafe extern "system" fn(*mut c_void, $(as_usize!($a),)* *const GUID, *mut *mut c_void) -> HRESULT;
            let f: F = std::mem::transmute(orig_fn(this, slot_of(this, $method)));
            let mut hr = f(this, $($a,)* riid, ppv);
            if hr == E_NOINTERFACE {
                let iid = pc_iid($kind);
                hr = f(this, $($a,)* &iid, ppv);
                // an interface the PC does not have (a console one): which, once per method
                static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
                let asked = riid.as_ref().map(super::layout::guid_string).unwrap_or_default();
                let new = { let mut g = SEEN.lock().unwrap(); let n = !g.contains(&asked); if n { g.push(asked.clone()); } n };
                if new {
                    crate::xlog_info!("D3D12.X: {} for interface {asked} (not on the PC) – made as {}", $method, super::layout::guid_string(&iid));
                }
            }
            if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
                adopt(*ppv, $kind);
            }
            hr
        }
    };
}

creator!(dev_create_command_queue_made, "CreateCommandQueue", Kind::CommandQueue, [a1]);
creator!(dev_create_command_queue1_made, "CreateCommandQueue1", Kind::CommandQueue, [a1, a2]);

/// CreateCommandQueue: the queue gets its clock for deferred releases (`late_release`) before
/// anything is submitted to it (a queue only `KickoffX` submits to included).
pub(super) unsafe extern "system" fn dev_create_command_queue(this: *mut c_void, a1: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = dev_create_command_queue_made(this, a1, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        super::late_release::register_queue(*ppv);
    }
    hr
}

pub(super) unsafe extern "system" fn dev_create_command_queue1(this: *mut c_void, a1: usize, a2: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = dev_create_command_queue1_made(this, a1, a2, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        super::late_release::register_queue(*ppv);
    }
    hr
}
creator!(dev_create_command_allocator, "CreateCommandAllocator", Kind::CommandAllocator, [a1]);
creator!(dev_create_command_list, "CreateCommandList", Kind::CommandList, [a1, a2, a3, a4]);
creator!(dev_create_command_list1, "CreateCommandList1", Kind::CommandList, [a1, a2, a3]);

/// Create a raw adopted PC `ID3D12GraphicsCommandList` without wrapping it in `title_list`
/// (used for deferred mid-list split segments on the same allocator).
pub(super) unsafe fn create_raw_pc_command_list(
    dev: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
    alloc: usize,
    init_pso: usize,
) -> Option<*mut c_void> {
    if dev.is_null() || alloc == 0 {
        return None;
    }
    let iid = layout::parse_guid(layout::find("ID3D12GraphicsCommandList")?.iid);
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = if is_ext(vt(dev) as usize) {
        dev_create_command_list(dev, 0, ty.0 as usize, alloc, init_pso, &iid, &mut out)
    } else {
        type F = unsafe extern "system" fn(*mut c_void, u32, D3D12_COMMAND_LIST_TYPE, usize, usize, *const GUID, *mut *mut c_void) -> HRESULT;
        let slot = layout::slot(layout::find("ID3D12Device")?, "CreateCommandList")?;
        let f: F = std::mem::transmute(*vt(dev).add(slot));
        let hr = f(dev, 0, ty, alloc, init_pso, &iid, &mut out);
        if hr >= 0 && !out.is_null() {
            adopt(out, Kind::CommandList);
        }
        hr
    };
    if hr < 0 || out.is_null() {
        return None;
    }
    if crate::util::mac_host() {
        super::alloc_pool::created_on(out as usize, alloc, ty.0);
    }
    Some(out)
}
creator!(dev_create_descriptor_heap, "CreateDescriptorHeap", Kind::DescriptorHeap, [a1]);
creator!(dev_create_committed_resource, "CreateCommittedResource", Kind::Resource, [a1, a2, a3, a4, a5]);
creator!(dev_create_committed_resource1, "CreateCommittedResource1", Kind::Resource, [a1, a2, a3, a4, a5, a6]);
creator!(dev_create_committed_resource2, "CreateCommittedResource2", Kind::Resource, [a1, a2, a3, a4, a5, a6]);
creator!(dev_create_placed_resource, "CreatePlacedResource", Kind::Resource, [a1, a2, a3, a4, a5]);

/// D3D12_RESOURCE_STATES the PC knows (as `list_x::PC_STATES`)
pub(super) const PC_RESOURCE_STATES: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0xF_0000 | 0x20_0000 | 0x40_0000 | 0x80_0000 | 0x100_0000;

/// device #29 CreatePlacedResource(heap, offset, desc, state, clear, riid, resource) for console
/// code: a description the PC refuses (console layouts and flags – Fortnite's buffer in a
/// buffers-only heap) is made the PC's way (`device_x::pc_resource_desc`, the console's state
/// bits dropped). Logged with the console's values.
pub(super) unsafe extern "system" fn dev_create_placed_resource_x(this: *mut c_void, heap: usize, offset: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    // a buffer in a heap that has unified memory (`note_heap_uma`): that memory at its offset
    if desc != 0 && crate::gpu::shader::readable(desc, 0x38) {
        let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
        let is_buffer = u32::from_le_bytes(x[0..4].try_into().unwrap()) == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32;
        if let Some((block, cpu_readback)) = is_buffer.then(|| heap_block(heap)).flatten() {
            let d = super::device_x::pc_resource_desc(&x);
            let st = state as u32 & PC_RESOURCE_STATES;
            if let Some(hr) = place_at_title_address(this, block + offset, &d, st, clear as *const c_void, riid, ppv) {
                if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && cpu_readback && crate::gpu::uma::get().is_some_and(|u| u.is_gpu_copy(block + offset)) {
                    let flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
                    if st == D3D12_RESOURCE_STATE_COPY_DEST.0 as u32 && (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32) == 0 {
                        note_sparse_readback(*ppv as usize);
                    }
                }
                return hr;
            }
        }
    }
    if let Some(hr) = own_memory_if_larger_on_the_pc(this, heap, offset, desc, state, clear, riid, ppv) {
        return hr;
    }
    let hr = dev_create_placed_resource(this, heap, offset, desc, state, clear, riid, ppv);
    if hr >= 0 || desc == 0 || !crate::gpu::shader::readable(desc, 0x38) {
        return hr;
    }
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    let d = super::device_x::pc_resource_desc(&x);
    let st = state as u32 & PC_RESOURCE_STATES;
    let hr2 = dev_create_placed_resource(this, heap, offset, d.as_ptr() as usize, st as usize, clear, riid, ppv);
    let heap_desc = pc_heap_desc(heap);
    let pc_size = pc_allocation_size(this, &d);
    // A texture the title placed by the console's size (`get_resource_allocation_info_x`
    // answers with XG's) can be larger on the PC and run past the end of its heap, which the
    // PC refuses – Minecraft then ended (0xC0000409). It gets memory of its own, of the
    // heap's kind; the console's aliasing of that one placement is lost.
    let is_texture = u32::from_le_bytes(x[0..4].try_into().unwrap()) != D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32;
    let hr3 = match heap_desc {
        Some(h) if hr2 < 0 && is_texture => Some(dev_create_committed_resource(this, &h.Properties as *const _ as usize, 0, d.as_ptr() as usize, st as usize, clear, riid, ppv)),
        _ => None,
    };
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        let u = |o: usize| u32::from_le_bytes(x[o..o + 4].try_into().unwrap());
        let sizes = format!(
            "heap {:#x} bytes, PC size {:#x}{}",
            heap_desc.map_or(0, |h| h.SizeInBytes),
            pc_size,
            if heap_desc.is_some_and(|h| offset as u64 + pc_size > h.SizeInBytes) { " – past the heap's end" } else { "" }
        );
        let own = hr3.map_or(String::new(), |h| format!("; memory of its own: {h:#x}"));
        crate::xlog_info!(
            "D3D12.X: CreatePlacedResource(dimension {}, {}x{}, format {}, layout {:#x}, flags {:#x}, state {state:#x}) at {offset:#x} refused ({hr:#x}); the PC's way: {hr2:#x} ({sizes}){own}",
            u(0), u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()), u(0x18), u(0x20), u(0x2C), u(0x30)
        );
    }
    hr3.unwrap_or(hr2)
}

/// A texture the title placed in a heap by the console's size (`get_resource_allocation_info_x`
/// answers with XG's), when the PC's is larger: placed at the console's offset it would cover
/// the start of whatever the title placed after it, and each would write over the other.
/// Minecraft's logo (1937x333, 0x2A0000 bytes on the console, 0x2E0000 on the PC) ran into the
/// text and 16x16 textures packed after it – magenta / black squares and a white speck along
/// its bottom edge. Such a texture gets memory of its own, of the heap's kind; the console's
/// aliasing of that one placement is lost. None: placed as the title asked.
#[allow(clippy::too_many_arguments)]
unsafe fn own_memory_if_larger_on_the_pc(this: *mut c_void, heap: usize, offset: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    if desc == 0 || !crate::gpu::shader::readable(desc, 0x38) {
        return None;
    }
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    if u32::from_le_bytes(x[0..4].try_into().unwrap()) == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32 {
        return None;
    }
    let console = crate::hle::xg::Texture::new(&x).ok()?.size();
    let d = super::device_x::pc_resource_desc(&x);
    let pc = pc_allocation_size(this, &d);
    if console == u64::MAX || pc == u64::MAX || pc <= console {
        return None;
    }
    let h = pc_heap_desc(heap)?;
    let st = state as u32 & PC_RESOURCE_STATES;
    let mut hr = dev_create_committed_resource(this, &h.Properties as *const _ as usize, 0, d.as_ptr() as usize, st as usize, clear, riid, ppv);
    if hr < 0 && st != 0 {
        // as in the past-the-end fallback: a state the PC refuses for this desc (e.g. UAV
        // without the UAV flag) – COMMON rather than falling back to the overlapping placement
        hr = dev_create_committed_resource(this, &h.Properties as *const _ as usize, 0, d.as_ptr() as usize, 0, clear, riid, ppv);
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        let u = |o: usize| u32::from_le_bytes(x[o..o + 4].try_into().unwrap());
        crate::xlog_info!(
            "D3D12.X: CreatePlacedResource({}x{}, format {}, flags {:#x}) at {offset:#x}: {pc:#x} bytes on the PC, {console:#x} on the console – memory of its own ({hr:#x})",
            u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()), u(0x18), u(0x20), u(0x30)
        );
    }
    (hr >= 0).then_some(hr)
}

/// `XCL_DEBUG_NO_STENCIL` / `XCL_DEBUG_NO_CULL` `=hash,…` (pixel shader dump hashes, hex):
/// pipelines with those pixel shaders draw without their stencil test / culling – diagnostics
/// for draws the fixed-function stages reject.
fn debug_pso_switch(var: &str, ps: u64) -> bool {
    ps != 0 && std::env::var(var).is_ok_and(|v| v.split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).any(|h| h == ps))
}

/// The PC description of a heap XCL adopted (ID3D12Heap::GetDesc, slot 8).
unsafe fn pc_heap_desc(heap: usize) -> Option<D3D12_HEAP_DESC> {
    if !is_adopted(heap as *mut c_void) {
        return None;
    }
    type F = unsafe extern "system" fn(*mut c_void, *mut D3D12_HEAP_DESC) -> *mut D3D12_HEAP_DESC;
    let f: F = std::mem::transmute(orig_fn(heap as *mut c_void, 8));
    let mut h = D3D12_HEAP_DESC::default();
    f(heap as *mut c_void, &mut h);
    Some(h)
}

/// `pc_allocation_size`, asked once per device and description (textures the title streams
/// come in a few hundred shapes).
pub(super) unsafe fn pc_size(device: *mut c_void, d: &[u8; 0x38]) -> u64 {
    static SIZES: Mutex<Option<HashMap<(usize, [u8; 0x38]), u64>>> = Mutex::new(None);
    let key = (device as usize, *d);
    if let Some(&n) = SIZES.lock().unwrap().as_ref().and_then(|m| m.get(&key)) {
        return n;
    }
    let n = pc_allocation_size(device, d);
    let n = if n == u64::MAX { 0 } else { n };
    let mut g = SIZES.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if m.len() < 1 << 16 {
        m.insert(key, n);
    }
    n
}

/// The PC driver's size for a (PC) resource description (GetResourceAllocationInfo, slot 25).
unsafe fn pc_allocation_size(device: *mut c_void, d: &[u8; 0x38]) -> u64 {
    type F = unsafe extern "system" fn(*mut c_void, *mut [u64; 2], u32, u32, *const [u8; 0x38]) -> *mut [u64; 2];
    let f: F = std::mem::transmute(orig_fn(device, 25));
    let mut r = [0u64; 2];
    f(device, &mut r, 0, 1, d);
    r[0]
}
creator!(dev_create_placed_resource1, "CreatePlacedResource1", Kind::Resource, [a1, a2, a3, a4, a5]);
creator!(dev_create_reserved_resource, "CreateReservedResource", Kind::Resource, [a1, a2, a3]);
creator!(dev_create_reserved_resource1, "CreateReservedResource1", Kind::Resource, [a1, a2, a3, a4]);
creator!(dev_create_heap_pc, "CreateHeap", Kind::Heap, [a1]);

/// D3D12_HEAP_FLAGS the PC knows: SHARED 0x1, DENY_BUFFERS 0x4, ALLOW_DISPLAY 0x8,
/// SHARED_CROSS_ADAPTER 0x20, DENY_RT_DS_TEXTURES 0x40, DENY_NON_RT_DS_TEXTURES 0x80, then
/// 0x100 … 0x2000 (HARDWARE_PROTECTED … TOOLS_USE_MANUAL_WRITE_TRACKING); 0x2 and 0x10 are
/// the console's (Fortnite: 0xC2)
const PC_HEAP_FLAGS: u32 = 0x3FED;

/// CreateHeap(desc, riid, heap): a console description the PC refuses (console flags in the
/// high bits, alignments other than 64 KiB / 4 MiB, console heap types – Fortnite's distance
/// field atlas heap) is made the PC's way: known flags only, the alignment the PC has that
/// covers it, an unknown type as DEFAULT. Logged with the console's values.
pub(super) unsafe extern "system" fn dev_create_heap(this: *mut c_void, desc: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = dev_create_heap_pc(this, desc, riid, ppv);
    if hr >= 0 {
        note_heap_uma(desc, ppv);
    }
    if hr >= 0 || desc == 0 || !crate::gpu::shader::readable(desc, std::mem::size_of::<D3D12_HEAP_DESC>()) {
        return hr;
    }
    let mut d: D3D12_HEAP_DESC = std::ptr::read_unaligned(desc as *const D3D12_HEAP_DESC);
    let orig = (d.SizeInBytes, d.Properties.Type.0, d.Alignment, d.Flags.0);
    d.Flags = D3D12_HEAP_FLAGS(d.Flags.0 & PC_HEAP_FLAGS as i32);
    d.Alignment = if d.Alignment <= 0x1_0000 { 0 } else { D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT as u64 };
    if !(1..=5).contains(&d.Properties.Type.0) {
        d.Properties = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    }
    d.SizeInBytes = d.SizeInBytes.div_ceil(0x1_0000) * 0x1_0000;
    let hr2 = dev_create_heap_pc(this, &d as *const _ as usize, riid, ppv);
    if hr2 >= 0 {
        note_heap_uma(desc, ppv);
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "D3D12.X: CreateHeap({:#x} bytes, type {}, alignment {:#x}, flags {:#x}) refused ({hr:#x}); as type {}, alignment {:#x}, flags {:#x}: {hr2:#x}",
            orig.0, orig.1, orig.2, orig.3, d.Properties.Type.0, d.Alignment, d.Flags.0
        );
    }
    hr2
}
creator!(dev_create_heap1_pc, "CreateHeap1", Kind::Heap, [a1, a2]);

pub(super) unsafe extern "system" fn dev_create_heap1(this: *mut c_void, desc: usize, session: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = dev_create_heap1_pc(this, desc, session, riid, ppv);
    if hr >= 0 {
        note_heap_uma(desc, ppv);
    }
    hr
}

struct HeapUma {
    size: usize,
    align: usize,
    /// Small explicit `D3D12_HEAP_TYPE_READBACK` heap: prefers coherent Window 3 RAM.
    prefer_coherent: bool,
    /// `READBACK` or `CUSTOM + WRITE_BACK`: if backed by sparse VRAM, `COPY_DEST` buffers placed
    /// in it read back on `Map(0, NULL, ...)`.
    cpu_readback: bool,
    block: Option<usize>,
}

/// heap → its backing block (allocated lazily on the first placed buffer; sparse VRAM for
/// DEFAULT/UPLOAD/CUSTOM heaps, coherent committed window for small explicit READBACK heaps)
static HEAP_UMA: Mutex<Option<HashMap<usize, HeapUma>>> = Mutex::new(None);

/// A heap the title made that may hold buffers: a block of unified memory as large stands for
/// it. On the console every heap is memory the CPU and the GPU address alike, and console code
/// reads buffers (root descriptors, V#s) from that memory – a PC heap's buffer has a GPU
/// address only (Minecraft's constant and vertex buffers: a heap of its own; its UI drew
/// nothing – the constants read as zero). Buffers placed in the heap are placed in the block
/// (`dev_create_placed_resource_x`); textures stay in the PC heap. The block is taken when the
/// first buffer is placed (most heaps hold textures only: a block for each filled the 2 GiB of
/// unified memory, and draws then found no room for their arguments – the image flickered);
/// none when unified memory is full (the PC heap as before).
unsafe fn note_heap_uma(desc: usize, ppv: *mut *mut c_void) {
    const DENY_BUFFERS: i32 = 0x4;
    if super::title_textures::is_own_work() || desc == 0 || ppv.is_null() || (*ppv).is_null() || !crate::gpu::shader::readable(desc, std::mem::size_of::<D3D12_HEAP_DESC>()) {
        return;
    }
    let d: D3D12_HEAP_DESC = std::ptr::read_unaligned(desc as *const D3D12_HEAP_DESC);
    if d.Flags.0 & DENY_BUFFERS != 0 || d.SizeInBytes == 0 || UMA_BUFFER.lock().unwrap().is_empty() {
        return;
    }
    let size = d.SizeInBytes as usize;
    let is_rb = d.Properties.Type == D3D12_HEAP_TYPE_READBACK;
    let is_custom_wb = d.Properties.Type == D3D12_HEAP_TYPE_CUSTOM && d.Properties.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    HEAP_UMA.lock().unwrap().get_or_insert_with(HashMap::new).insert(
        *ppv as usize,
        HeapUma {
            size,
            align: (d.Alignment as usize).max(0x1_0000),
            prefer_coherent: is_rb && size <= COHERENT_READBACK_MAX,
            cpu_readback: is_rb || is_custom_wb,
            block: None,
        },
    );
}

/// The block of unified memory standing for `heap` and whether it may hold CPU-readback buffers
/// (taken now if it has none yet; None: not a heap that takes one, or unified memory is full).
fn heap_block(heap: usize) -> Option<(usize, bool)> {
    let (size, align, prefer_coherent, cpu_readback) = {
        let g = HEAP_UMA.lock().unwrap();
        let e = g.as_ref()?.get(&heap)?;
        if let Some(p) = e.block {
            return Some((p, e.cpu_readback));
        }
        (e.size, e.align, e.prefer_coherent, e.cpu_readback)
    };
    let u = crate::gpu::uma::get()?;
    let rounded = size.div_ceil(0x1_0000) * 0x1_0000;
    let use_coherent = prefer_coherent && has_coherent_headroom(u, rounded);
    let p = if !use_coherent && u.has_sparse() {
        unsafe { super::sparse::alloc(size, align) }
            .map(|(a, _)| a)
            .or_else(|| u.alloc(rounded, align).map(|a| a as usize))
    } else {
        u.alloc(rounded, align)
            .map(|a| a as usize)
            .or_else(|| u.has_sparse().then(|| unsafe { super::sparse::alloc(size, align) }.map(|(a, _)| a)).flatten())
    };
    let Some(p) = p else {
        static FULL: AtomicU64 = AtomicU64::new(0);
        if FULL.fetch_add(1, Ordering::Relaxed) == 0 {
            crate::xlog_warn!(
                "D3D12.X: heap of {size:#x} bytes: unified memory is full ({} MB sparse, {} MB coherent used) – its buffers stay PC-only",
                u.sparse_used() >> 20,
                u.used() >> 20
            );
        }
        return None;
    };
    let mut g = HEAP_UMA.lock().unwrap();
    let Some(e) = g.as_mut().and_then(|m| m.get_mut(&heap)) else {
        drop(g);
        if u.is_sparse(p) {
            unsafe { super::sparse::free(p) };
        } else {
            u.free(p);
        }
        return None;
    };
    if let Some(existing) = e.block {
        let cr = e.cpu_readback;
        drop(g);
        if u.is_sparse(p) {
            unsafe { super::sparse::free(p) };
        } else {
            u.free(p);
        }
        return Some((existing, cr));
    }
    e.block = Some(p);
    drop(g);
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 4 {
        let kind = if u.is_sparse(p) { "sparse VRAM" } else { "coherent RAM" };
        crate::xlog_info!("D3D12.X: heap {heap:#x} ({size:#x} bytes) holds buffers: in {kind} at {p:#x}");
    }
    Some((p, cpu_readback))
}

/// ID3D12Heap::Release: its block of unified memory goes with it (`heap_gone`).
unsafe extern "system" fn mem_heap_release(this: *mut c_void) -> u32 {
    hooked_release(this, Kind::Heap)
}

/// A heap went for good: its block of unified memory goes too.
unsafe fn heap_gone(heap: usize) {
    let gone = HEAP_UMA.lock().unwrap().as_mut().and_then(|m| m.remove(&heap)).and_then(|e| e.block);
    if let (Some(p), Some(u)) = (gone, crate::gpu::uma::get()) {
        if u.is_sparse(p) {
            super::sparse::free(p);
        } else {
            u.free(p);
        }
    }
}
creator!(dev_create_fence_pc, "CreateFence", Kind::Fence, [a1, a2]);

/// fences created through the device (AddRef'd: they are released at the end only)
/// (a read-write lock: `is_fence` reads it on every queue call, and `end_title` reads it with
/// the title's threads suspended – a reader that holds it then blocks no other reader)
static FENCES: std::sync::RwLock<Vec<usize>> = std::sync::RwLock::new(Vec::new());

/// CreateFence: as on the PC; the fence is remembered for `end_title`
unsafe extern "system" fn dev_create_fence(this: *mut c_void, value: usize, flags: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = dev_create_fence_pc(this, value, flags, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        let add: RefFn = std::mem::transmute(*vt(*ppv).add(1));
        add(*ppv);
        let n = {
            let mut g = FENCES.write().unwrap();
            g.push(*ppv as usize);
            g.len()
        };
        // `XCL_WATCH_FENCE=n`: writes over the n-th fence's first 8 bytes (its vtable) are logged
        if std::env::var("XCL_WATCH_FENCE").ok().and_then(|v| v.parse::<usize>().ok()) == Some(n) {
            crate::xlog_info!("D3D12.X: fence #{n} {:p} (initial value {value:#x}, flags {flags:#x}) watched", *ppv);
            crate::eh::watch_writes(*ppv as usize);
        }
    }
    hr
}

/// End the title on purpose without leaving the process stuck in the driver: every fence it
/// created is signalled to the largest value (GPU waits on values the title would have signalled
/// later complete), the queues drain, and the process ends without running DLL detach code.
pub fn end_title(code: u32) -> ! {
    unsafe {
        // a last resort: the process ends within 15 s whatever happens below (a suspended
        // thread may hold a lock the drain needs)
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new().name("xcl-end-watchdog".into()).spawn(move || {
            let _ = tx.send(windows_sys::Win32::System::Threading::GetCurrentThreadId());
            std::thread::sleep(std::time::Duration::from_secs(15));
            windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code);
        });
        let watchdog = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap_or(0);
        // what the pipelines came to, and the programs whose work was skipped most (the counts and
        // a sorted copy of the skips' table, on the heap: said once the watchdog is armed, so a log
        // write that blocks is covered too)
        crate::xlog_info!("{}", super::pso_async::end_line());
        crate::log::flush();
        // the title's threads stop first: with its fences at the maximum a running title thinks
        // the GPU is done and resets command allocators the GPU still runs (Fortnite: a device
        // hang at the end of a run)
        suspend_other_threads(watchdog);
        for &f in FENCES.read().unwrap_or_else(|e| e.into_inner()).iter() {
            let fr = f as *mut c_void;
            if let Some(f) = ID3D12Fence::from_raw_borrowed(&fr) {
                let _ = f.Signal(u64::MAX);
            }
        }
        drain_gpu();
        crate::log::flush();
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code);
    }
    std::process::abort()
}

/// Every thread of the process but this one and `keep` (XCL's end watchdog), suspended – twice
/// over: the title may start threads meanwhile.
unsafe fn suspend_other_threads(keep: u32) {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId, OpenThread, SuspendThread, THREAD_SUSPEND_RESUME};
    let (pid, me) = (GetCurrentProcessId(), GetCurrentThreadId());
    let mut done: Vec<u32> = Vec::with_capacity(1024);
    for _ in 0..2 {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return;
        }
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut te) != 0;
        while ok {
            let tid = te.th32ThreadID;
            if te.th32OwnerProcessID == pid && tid != me && tid != keep && !done.contains(&tid) {
                let h = OpenThread(THREAD_SUSPEND_RESUME, 0, tid);
                if !h.is_null() {
                    SuspendThread(h);
                    CloseHandle(h);
                }
                if done.len() < done.capacity() {
                    done.push(tid);
                }
            }
            ok = Thread32Next(snap, &mut te) != 0;
        }
        CloseHandle(snap);
    }
}
creator!(dev_create_query_heap, "CreateQueryHeap", Kind::QueryHeap, [a1]);
creator!(dev_create_command_signature, "CreateCommandSignature", Kind::CommandSignature, [a1, a2]);
creator!(dev_create_pipeline_library, "CreatePipelineLibrary", Kind::PipelineLibrary, [a1, a2]);
creator!(dev_create_state_object, "CreateStateObject", Kind::StateObject, [a1]);

// ---------------------------------------------------------------------------------------
// shader cache sessions (ID3D12Device9::CreateShaderCacheSession)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct DummyShaderCacheSession {
    vtbl: *const usize,
    refs: AtomicU32,
    device: Option<ID3D12Device>,
    desc: D3D12_SHADER_CACHE_SESSION_DESC,
}

static DUMMY_SESSIONS: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
const CACHE_MISS: HRESULT = DXGI_ERROR_NOT_FOUND.0;

unsafe extern "system" fn session_qi(this: *mut DummyShaderCacheSession, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_INVALIDARG;
    }
    *ppv = std::ptr::null_mut();
    if riid.is_null() {
        return E_INVALIDARG;
    }
    let iid = riid.read_unaligned();
    let iid_value = windows::core::GUID::from_values(iid.data1, iid.data2, iid.data3, iid.data4);
    if !super::device_x::is_shader_cache_session_guid(&iid) && iid_value != ID3D12Object::IID {
        return E_NOINTERFACE;
    }
    session_add_ref(this);
    *ppv = this as *mut c_void;
    S_OK
}

unsafe extern "system" fn session_add_ref(this: *mut DummyShaderCacheSession) -> u32 {
    (*this).refs.fetch_add(1, Ordering::AcqRel) + 1
}

unsafe extern "system" fn session_release(this: *mut DummyShaderCacheSession) -> u32 {
    let remaining = (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if remaining == 0 {
        DUMMY_SESSIONS.lock().unwrap().remove(&(this as usize));
        drop(Box::from_raw(this));
    }
    remaining
}

unsafe extern "system" fn session_get_private_data(_this: *mut DummyShaderCacheSession, _guid: *const GUID, size: *mut u32, _data: *mut c_void) -> HRESULT {
    if !size.is_null() {
        *size = 0;
    }
    0x887A_0002u32 as i32 // DXGI_ERROR_NOT_FOUND
}

unsafe extern "system" fn session_set_private_data(_this: *mut DummyShaderCacheSession, _guid: *const GUID, _size: u32, _data: *const c_void) -> HRESULT {
    S_OK
}

unsafe extern "system" fn session_set_private_data_interface(_this: *mut DummyShaderCacheSession, _guid: *const GUID, _data: *const c_void) -> HRESULT {
    S_OK
}

unsafe extern "system" fn session_set_name(_this: *mut DummyShaderCacheSession, _name: *const u16) -> HRESULT {
    S_OK
}

unsafe extern "system" fn session_get_device(this: *mut DummyShaderCacheSession, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_INVALIDARG;
    }
    *ppv = std::ptr::null_mut();
    if riid.is_null() {
        return E_INVALIDARG;
    }
    let Some(dev) = (*this).device.as_ref() else { return E_FAIL };
    let raw = dev.as_raw();
    let qi: QiFn = std::mem::transmute(*vt(raw));
    qi(raw, riid, ppv)
}

unsafe extern "system" fn session_find_value(_this: *mut DummyShaderCacheSession, _key: *const c_void, _key_size: u32, _val: *mut c_void, val_size: *mut u32) -> HRESULT {
    if !val_size.is_null() {
        *val_size = 0;
    }
    CACHE_MISS
}

unsafe extern "system" fn session_store_value(_this: *mut DummyShaderCacheSession, _key: *const c_void, _key_size: u32, _val: *const c_void, _val_size: u32) -> HRESULT {
    S_OK
}

unsafe extern "system" fn session_set_delete_on_destroy(_this: *mut DummyShaderCacheSession) {}

unsafe extern "system" fn session_get_desc(
    a: *mut c_void,
    b: *mut c_void,
) -> *mut D3D12_SHADER_CACHE_SESSION_DESC {
    // Some title calls put the return buffer first. Identify the live session without
    // reading the result buffer, which the caller may have left uninitialized.
    let (this, out) = {
        let sessions = DUMMY_SESSIONS.lock().unwrap();
        match (sessions.contains(&(a as usize)), sessions.contains(&(b as usize))) {
            (true, false) => (a, b),
            (false, true) => (b, a),
            _ => return std::ptr::null_mut(),
        }
    };
    let out = out.cast::<D3D12_SHADER_CACHE_SESSION_DESC>();
    if !out.is_null() {
        out.write_unaligned((*this.cast::<DummyShaderCacheSession>()).desc);
    }
    out
}

unsafe extern "system" fn session_find_value1(_this: *mut DummyShaderCacheSession, _a1: usize, _a2: usize, _a3: usize, _a4: usize, _a5: usize) -> HRESULT {
    CACHE_MISS
}

unsafe extern "system" fn session_store_value1(_this: *mut DummyShaderCacheSession, _key: *const c_void, _values: *const c_void, _count: u32, _flags: u32) -> HRESULT {
    S_OK
}

#[repr(C)]
struct ShaderCacheSessionInfo {
    current_size_bytes: u64,
    maximum_size_bytes: u64,
    reserved_size_bytes: u64,
    entry_count: u32,
    lifetime_evicted_entry_count: u64,
}

unsafe extern "system" fn session_get_session_info(_this: *mut DummyShaderCacheSession, info: *mut ShaderCacheSessionInfo) -> HRESULT {
    if info.is_null() {
        return E_INVALIDARG;
    }
    info.write_bytes(0, 1);
    S_OK
}

unsafe extern "system" fn session_trim_to(_this: *mut DummyShaderCacheSession, _size: u64, _flags: u32) -> HRESULT {
    S_OK
}

unsafe extern "system" fn session_noop_ok(_this: *mut DummyShaderCacheSession) -> HRESULT {
    S_OK
}

fn dummy_session_vtable() -> *const usize {
    static VTBL: OnceLock<Box<[usize; 16 + 64]>> = OnceLock::new();
    let table = VTBL.get_or_init(|| {
        let mut v = [0usize; 16 + 64];
        for slot in 16..80 {
            v[slot] = session_noop_ok as usize;
        }
        v[16 + 0] = session_qi as usize;
        v[16 + 1] = session_add_ref as usize;
        v[16 + 2] = session_release as usize;
        v[16 + 3] = session_get_private_data as usize;
        v[16 + 4] = session_set_private_data as usize;
        v[16 + 5] = session_set_private_data_interface as usize;
        v[16 + 6] = session_set_name as usize;
        v[16 + 7] = session_get_device as usize;
        v[16 + 8] = session_find_value as usize;
        v[16 + 9] = session_store_value as usize;
        v[16 + 10] = session_set_delete_on_destroy as usize;
        v[16 + 11] = session_get_desc as usize;
        v[16 + 12] = session_find_value1 as usize;
        v[16 + 13] = session_store_value1 as usize;
        v[16 + 14] = session_get_session_info as usize;
        v[16 + 15] = session_trim_to as usize;
        Box::new(v)
    });
    unsafe { table.as_ptr().add(16) }
}

pub(super) unsafe fn create_dummy_shader_cache_session(device: *mut c_void, desc: *const c_void) -> *mut c_void {
    let desc = if !desc.is_null() && crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_SHADER_CACHE_SESSION_DESC>()) {
        desc.cast::<D3D12_SHADER_CACHE_SESSION_DESC>().read_unaligned()
    } else {
        D3D12_SHADER_CACHE_SESSION_DESC::default()
    };
    let session = Box::new(DummyShaderCacheSession {
        vtbl: dummy_session_vtable(),
        refs: AtomicU32::new(1),
        device: ID3D12Device::from_raw_borrowed(&device).cloned(),
        desc,
    });
    let raw = Box::into_raw(session);
    DUMMY_SESSIONS.lock().unwrap().insert(raw as usize);
    raw.cast()
}

pub(super) unsafe extern "system" fn dev_create_shader_cache_session(
    this: *mut c_void,
    desc: *const c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_INVALIDARG;
    }
    *ppv = std::ptr::null_mut();

    let mut hr = E_FAIL;
    if !this.is_null() {
        if let Some(slot) = try_slot_of(this, "CreateShaderCacheSession") {
            type F = unsafe extern "system" fn(*mut c_void, *const c_void, *const GUID, *mut *mut c_void) -> HRESULT;
            let f: F = std::mem::transmute(orig_fn(this, slot));
            hr = f(this, desc, riid, ppv);
        }
    }

    if crate::util::mac_host() && (hr < 0 || (*ppv).is_null()) && !riid.is_null()
        && super::device_x::is_shader_cache_session_guid(&riid.read_unaligned())
    {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::Relaxed) {
            crate::xlog_info!(
                "D3D12.X: ID3D12Device9::CreateShaderCacheSession host returned {:#x} - providing dummy shader cache session",
                hr as u32
            );
        }
        *ppv = create_dummy_shader_cache_session(this, desc);
        return S_OK;
    }

    if hr >= 0 && !(*ppv).is_null() {
        adopt(*ppv, Kind::ShaderCacheSession);
    }

    hr
}

pub(super) unsafe extern "system" fn dev_shader_cache_control(this: *mut c_void, kinds: u32, control: u32) -> HRESULT {
    type F = unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT;
    let hr = if let Some(slot) = try_slot_of(this, "ShaderCacheControl") {
        let f: F = std::mem::transmute(orig_fn(this, slot));
        f(this, kinds, control)
    } else {
        E_FAIL
    };
    if hr < 0 && crate::util::mac_host() { S_OK } else { hr }
}

// ---------------------------------------------------------------------------------------
// pipeline states: capture + fallback
// ---------------------------------------------------------------------------------------

struct Dummy {
    vs: Vec<u8>,
    ps: Vec<u8>,
    cs: Vec<u8>,
}

/// The stand-in pixel shader. Nothing is drawn with it (its vertex / mesh shader makes no
/// pixels), but its pipeline keeps the title's blend state, and that can be dual-source
/// blending (SRC1 factors on target 0: a retail game's forward transparency passes). A host that
/// builds the pixel stage for the blend state needs both colours then: Apple's Metal shader
/// converter (D3DMetal) refuses a pixel shader that writes SV_Target0 alone ("Failed to compile
/// fragment function", the pipeline a no-op). Hence SV_Target1 too; with the usual blending a
/// second output changes nothing.
const STANDIN_PS: &str = "struct O { float4 c0 : SV_Target0; float4 c1 : SV_Target1; };\nO main() { O o; o.c0 = float4(1, 0, 1, 1); o.c1 = float4(0, 0, 0, 0); return o; }\n";

fn standin_ps(mac: bool) -> &'static str {
    if mac { STANDIN_PS } else { "float4 main() : SV_Target { return float4(1, 0, 1, 1); }\n" }
}

/// Stand-in mesh shader and pixel shader (DXIL, as mesh pipelines need): one degenerate
/// triangle (DXC wants every output written), nothing drawn.
fn dummy_mesh() -> Option<&'static (Vec<u8>, Vec<u8>)> {
    static D: OnceLock<Option<(Vec<u8>, Vec<u8>)>> = OnceLock::new();
    D.get_or_init(|| {
        use crate::gpu::recomp::dxc::compile;
        let ms = "struct V { float4 p : SV_Position; };\n[outputtopology(\"triangle\")]\n[numthreads(1, 1, 1)]\nvoid main(out vertices V v[1], out indices uint3 t[1]) { SetMeshOutputCounts(1, 1); v[0].p = float4(0, 0, 0, 1); t[0] = uint3(0, 0, 0); }\n";
        match (compile(ms, "main", "ms_6_5", &[]), compile(standin_ps(crate::util::mac_host()), "main", "ps_6_0", &[])) {
            (Ok(m), Ok(p)) => Some((m, p)),
            (m, p) => {
                crate::xlog_warn!("D3D12.X: stand-in mesh shaders: {:?} {:?}", m.err(), p.err());
                None
            }
        }
    })
    .as_ref()
}

fn compile(src: &str, target: &str) -> Vec<u8> {
    unsafe {
        let mut blob = None;
        let t = format!("{target}\0");
        let r = D3DCompile(
            src.as_ptr() as *const c_void,
            src.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(b"main\0".as_ptr()),
            PCSTR(t.as_ptr()),
            0,
            0,
            &mut blob,
            None,
        );
        match (r, blob) {
            (Ok(()), Some(b)) => std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()).to_vec(),
            _ => Vec::new(),
        }
    }
}

/// Stand-in shaders used when the PC driver rejects a console shader.
fn dummy() -> &'static Dummy {
    static D: OnceLock<Dummy> = OnceLock::new();
    D.get_or_init(|| {
        // On a native host DXIL from DXC first: a host that turns DXIL into its own shaders
        // (Apple's D3DMetal) has nothing for a DXBC stand-in; the old compiler is the fallback.
        let native = crate::util::mac_host() && crate::gpu::shader::NATIVE_HOST_MEMORY.load(Ordering::Relaxed);
        let both = |src: &str, new: &str, old: &str| match native.then(|| crate::gpu::recomp::dxc::compile(src, "main", new, &[])) {
            Some(Ok(b)) if !b.is_empty() => b,
            Some(r) => {
                crate::xlog_warn!("D3D12.X: stand-in {new} shader not compiled by DXC ({:?}) – using {old}", r.err());
                compile(src, old)
            }
            None => compile(src, old),
        };
        Dummy {
            vs: both("float4 main(uint id : SV_VertexID) : SV_Position { return float4(0, 0, 0, 1); }", "vs_6_0", "vs_5_0"),
            ps: both(standin_ps(crate::util::mac_host()), "ps_6_0", "ps_5_0"),
            cs: both("[numthreads(1, 1, 1)] void main() {}", "cs_6_0", "cs_5_0"),
        }
    })
}

#[cfg(test)]
pub(super) fn dummy_cs_bytecode() -> &'static [u8] {
    &dummy().cs
}

fn bytecode(b: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr() as *const c_void, BytecodeLength: b.len() }
}

fn note_fallback(what: &str, hr: HRESULT, ok: bool) {
    let n = if ok { FALLBACK_PSO.fetch_add(1, Ordering::Relaxed) } else { FAILED_PSO.fetch_add(1, Ordering::Relaxed) };
    if n < 5 || n % 1000 == 0 {
        if ok {
            crate::xlog_warn!("D3D12.X: {what} rejected by the driver ({hr:#x}) – fallback shaders used (#{})", n + 1);
        } else {
            crate::xlog_error!("D3D12.X: {what} rejected ({hr:#x}), the fallback version too (#{})", n + 1);
        }
    }
}

type PsoFn = unsafe extern "system" fn(*mut c_void, *const c_void, *const GUID, *mut *mut c_void) -> HRESULT;

#[cfg(test)]
thread_local! {
    /// (tests) the next `finish_pso` on this thread fails as a driver refusing the shaders would
    static REJECT_NEXT_PSO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// (tests) this thread's windows' GPU addresses (`uma_window_vas`): a test of a bind needs open
    /// windows, which only XCL's device creation opens
    static TEST_WINDOW_VAS: std::cell::RefCell<Option<Vec<u64>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn reject_next_pso_for_test() {
    REJECT_NEXT_PSO.with(|r| r.set(true));
}

/// (tests) `uma_window_vas` gives `vas` on this thread until the guard goes.
#[cfg(test)]
pub(super) fn window_vas_for_test(vas: Vec<u64>) -> impl Drop {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_WINDOW_VAS.with(|t| *t.borrow_mut() = None);
        }
    }
    TEST_WINDOW_VAS.with(|t| *t.borrow_mut() = Some(vas));
    Restore
}

/// (tests) `pso` was made with root signature `rs`, as a translated pipeline is (`note_pso_rs`).
#[cfg(test)]
pub(super) fn set_pso_root_signature_for_test(pso: usize, rs: usize) {
    PSO_RS.lock().unwrap().get_or_insert_with(HashMap::new).insert(pso, rs);
}

unsafe fn finish_pso(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    #[cfg(test)]
    if REJECT_NEXT_PSO.with(|r| r.replace(false)) {
        return E_INVALIDARG;
    }
    let mut hr = f(this, desc, riid, ppv);
    if hr == E_NOINTERFACE {
        let iid = pc_iid(Kind::PipelineState);
        hr = f(this, desc, &iid, ppv);
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        adopt(*ppv, Kind::PipelineState);
    }
    hr
}

thread_local! {
    /// translation errors noted during a cached-only attempt (`attempt`)
    static ATTEMPT_NOTES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run a translated-pipeline path without compiling (`dxc::cached_only`): (its result, whether
/// a shader was not compiled yet). Errors it noted count only when nothing was missing.
fn attempt<R>(f: impl FnOnce() -> R) -> (R, bool) {
    let (r, missed) = crate::gpu::recomp::dxc::cached_only(f);
    let notes = ATTEMPT_NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if !missed {
        notes.into_iter().for_each(note_translation_error);
    }
    (r, missed)
}

fn note_translation_error(e: String) {
    if crate::gpu::recomp::dxc::in_cached_only() {
        ATTEMPT_NOTES.with(|n| n.borrow_mut().push(e));
        return;
    }
    // each different reason once (the first five only hid a retail game's "mesh pipeline with
    // AS" behind five earlier ones)
    let mut g = TRANSLATE_ERRORS.lock().unwrap();
    if g.len() < 40 && !g.contains(&e) {
        crate::xlog_warn!("D3D12.X: console shaders in the PSO without a translation: {e}");
        g.push(e);
    }
}

unsafe fn shader_bytes<'a>(b: &D3D12_SHADER_BYTECODE) -> Option<&'a [u8]> {
    let (p, n) = (b.pShaderBytecode as usize, b.BytecodeLength);
    (p != 0 && n > 0 && crate::gpu::shader::readable(p, n)).then(|| std::slice::from_raw_parts(p as *const u8, n))
}

/// A shader a PC driver can compile: a DXBC container with a DXBC (`SHDR` / `SHEX`) or DXIL
/// program, not a console one.
fn host_shader(blob: &[u8]) -> bool {
    !crate::gpu::recomp::pso::is_console(blob)
        && crate::gpu::shader::container_parts(blob).is_some_and(|parts| parts.iter().any(|p| matches!(p.fourcc.as_str(), "SHDR" | "SHEX" | "DXIL")))
}

/// On a Mac host, a graphics pipeline with a shader no PC driver can compile is refused
/// before Apple's D3DMetal sees it: D3DMetal does not reject such a shader with
/// E_INVALIDARG as Windows' D3D12 does, its process ends inside the unwinder instead
/// (CrossOver 26.3; XCL's test title's console-container PS). The stand-in fallback follows.
unsafe fn refused_on_mac_host(g: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> bool {
    crate::util::mac_host() && [&g.VS, &g.PS, &g.DS, &g.HS, &g.GS].into_iter().any(|b| {
        (!b.pShaderBytecode.is_null() || b.BytecodeLength != 0) && shader_bytes(b).is_none_or(|s| !host_shader(s))
    })
}

/// Root signature of every pipeline built from translated console shaders (static samplers
/// make it per pipeline): the draw binds it instead of the title's.
static PSO_RS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

fn note_pso_rs(pso: *mut c_void, rs: *mut c_void) {
    if !pso.is_null() {
        PSO_RS.lock().unwrap().get_or_insert_with(HashMap::new).insert(pso as usize, rs as usize);
    }
}

/// user SGPRs of the console CS of a translated compute pipeline
static PSO_USER_SGPRS: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);
/// the console CS of a translated compute pipeline: fnv64 of its blob (the translation cache's
/// name for it), threads in a group
static PSO_CS: Mutex<Option<HashMap<usize, (u64, u32)>>> = Mutex::new(None);

/// The console compute program of a translated pipeline: (fnv64 of its blob, threads in a
/// group); None: not known.
pub fn pso_console_cs(pso: usize) -> Option<(u64, u32)> {
    let pso = super::pso_async::resolve(pso);
    PSO_CS.lock().unwrap().as_ref()?.get(&pso).copied()
}

/// How many user SGPRs the console compute shader of a translated pipeline has (None: not
/// known). What is above the driver's four holds root arguments (`console_list::inline_for`).
pub fn pso_user_sgprs(pso: usize) -> Option<u32> {
    let pso = super::pso_async::resolve(pso);
    PSO_USER_SGPRS.lock().unwrap().as_ref()?.get(&pso).copied()
}

/// The root signature a translated pipeline state was created with.
pub fn pso_root_signature(pso: usize) -> Option<usize> {
    let pso = super::pso_async::resolve(pso);
    PSO_RS.lock().unwrap().as_ref()?.get(&pso).copied()
}

/// ABI root signatures with static samplers, by sampler set (owned here, never released).
static ABI_RS_SAMPLERS: Mutex<Option<HashMap<Vec<u32>, usize>>> = Mutex::new(None);

/// The XCL ABI root signature with a pipeline's static samplers (the plain one without).
unsafe fn abi_rs_for(this: *mut c_void, samplers: &[crate::gpu::recomp::pso::StaticSampler]) -> Option<*mut c_void> {
    if samplers.is_empty() {
        return abi_rs_raw(this);
    }
    let key: Vec<u32> = samplers.iter().flat_map(|(w, c)| w.iter().copied().chain([*c as u32])).collect();
    let mut g = ABI_RS_SAMPLERS.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(&rs) = map.get(&key) {
        return Some(rs as *mut c_void);
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    match crate::gpu::recomp::pso::abi_root_signature_with(dev, true, samplers) {
        Ok(rs) => {
            let raw = rs.into_raw();
            map.insert(key, raw as usize);
            Some(raw)
        }
        Err(e) => {
            note_translation_error(format!("XCL ABI root signature with static samplers: {e}"));
            None
        }
    }
}

/// XCL ABI root signature, created once on the backend device.
unsafe fn abi_rs_raw(this: *mut c_void) -> Option<*mut c_void> {
    let cur = ABI_RS.load(Ordering::Acquire);
    if cur != 0 {
        return Some(cur as *mut c_void);
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    match crate::gpu::recomp::pso::abi_root_signature(dev, true) {
        Ok(rs) => {
            let raw = rs.into_raw();
            match ABI_RS.compare_exchange(0, raw as usize, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => Some(raw),
                Err(other) => {
                    drop(ID3D12RootSignature::from_raw(raw));
                    Some(other as *mut c_void)
                }
            }
        }
        Err(e) => {
            note_translation_error(format!("XCL ABI root signature: {e}"));
            None
        }
    }
}

/// A graphics pipeline whose VS (and PS) are console shaders: recompiled VS/PS + the XCL
/// shader ABI root signature. None: not console shaders, or not translatable (the caller
/// goes on with the title's description and the stand-in fallback).
/// A compute pipeline with a console CS: `None` = not a console shader, `Some(Err)` = console
/// shader the recompiler could not take, `Some(Ok(hr))` = translated pipeline created (or the
/// driver's verdict on it).
/// DXIL size from which a compute pipeline's driver compile goes to the background
const BIG_DRIVER_COMPILE: usize = super::pso_async::BIG_DXIL;

/// A counting semaphore: background driver compiles of big programs at once.
struct Slots {
    n: Mutex<usize>,
    cv: std::sync::Condvar,
    most: usize,
}

struct SlotGuard(&'static Slots);

impl Slots {
    fn acquire(&'static self) -> SlotGuard {
        let mut n = self.n.lock().unwrap();
        while *n >= self.most {
            n = self.cv.wait(n).unwrap();
        }
        *n += 1;
        SlotGuard(self)
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        *self.0.n.lock().unwrap() -= 1;
        self.0.cv.notify_one();
    }
}

static BIG_COMPILES: Slots = Slots { n: Mutex::new(0), cv: std::sync::Condvar::new(), most: 1 };

/// Before a big driver compile in the background: until 3 GB of commit are free (each takes
/// ~1.5 GB; the title loading next to it must not run out – no minute's grace as for DXC).
/// (Wine's commit figures on a Mac: 7.5 GB available at GTA VI's world load, run 64.) Its waits
/// are counted by lane (`COMMIT_WAITS`): the big lane's threads or the other pipeline threads –
/// workers and those building ahead, whose big compiles (ones the ledger knew) wait here too.
fn wait_for_commit() {
    let big_lane = std::thread::current().name().is_some_and(|n| n.starts_with("xcl-pso-big-"));
    wait_for_commit_in(&COMMIT_WAITS[usize::from(!big_lane)], available_commit, std::time::Duration::from_millis(200));
}

/// Big compiles' waits for commit (`wait_for_commit`), [the big lane's, the other pipeline
/// threads'] – each: waits begun, ms waited (nap by nap: a wait under way counts what it slept
/// so far), waiting now. Run 66 had no line of them (PP3: the queue line, `commit_waits`).
static COMMIT_WAITS: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];

/// (`pso_async`'s queue line) `COMMIT_WAITS`: [big lane, other pipeline threads] × (waits begun,
/// ms waited, waiting now)
pub(super) fn commit_waits() -> [[u64; 3]; 2] {
    COMMIT_WAITS.each_ref().map(|w| w.each_ref().map(|n| n.load(Ordering::Relaxed)))
}

/// Wine's commit available now (None: not told).
fn available_commit() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPageFile)
}

/// `wait_for_commit` with the commit available from `available` (None: not told – no wait) and
/// naps of `nap`, counted in `counts` (`COMMIT_WAITS`' layout): back at once with 3 GiB or more,
/// else a wait begun, nap after nap until there is.
pub(super) fn wait_for_commit_in(counts: &[AtomicU64; 3], mut available: impl FnMut() -> Option<u64>, nap: std::time::Duration) {
    let enough = |n: Option<u64>| n.is_none_or(|n| n >= 3 << 30);
    if enough(available()) {
        return;
    }
    counts[0].fetch_add(1, Ordering::Relaxed);
    counts[2].fetch_add(1, Ordering::Relaxed);
    loop {
        let t = std::time::Instant::now();
        std::thread::sleep(nap);
        counts[1].fetch_add(t.elapsed().as_millis() as u64, Ordering::Relaxed);
        if enough(available()) {
            break;
        }
    }
    counts[2].fetch_sub(1, Ordering::Relaxed);
}

/// Whether a driver compile of a big program (`big`, no blob of an earlier build: `uncached`) on
/// this thread (`pool`: a pipeline worker's, `xcl-pso*`) takes a `BIG_COMPILES` slot, and whether
/// it waits for commit first. Without a big lane every worker's takes the one slot, one at a time
/// as before 0023; with one none does – the big lane's threads are the bound, and no worker waits
/// behind a compile that does not end (run 64: 56c0cd3b82a00c6e's held the one slot for good) –
/// and every worker's still waits for commit.
fn big_compile_gate(big: bool, uncached: bool, pool: bool, big_lane: bool) -> (bool, bool) {
    let gated = big && uncached && pool;
    (gated && !big_lane, gated)
}

/// Why a translated program is never handed to the driver (`refusal`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Refusal {
    /// `XCL_NO_BUILD_CS` names it
    Listed,
    /// its DXIL is over `XCL_PSO_MAX_DXIL_KB`
    TooBig,
}

/// `XCL_PSO_MAX_DXIL_KB` (default 4096; 0: no limit). GTA VI's only programs over it are the six
/// whose HLSL went over 8 MiB (DXC -O0: 5.4 – 29.8 MB of DXIL; the next is 2.1 MB): the driver's
/// compile of the biggest had not ended after 7 min (run 64).
fn max_dxil_kb() -> u64 {
    static C: OnceLock<u64> = OnceLock::new();
    *C.get_or_init(|| std::env::var("XCL_PSO_MAX_DXIL_KB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4096))
}

/// `XCL_NO_BUILD_CS=<hash>,…` (`stall::parse_hashes`): console compute programs never built –
/// their stand-ins stay and their work is skipped (`bind`). Logged once when not empty.
fn no_build_list() -> &'static [u64] {
    static L: OnceLock<Vec<u64>> = OnceLock::new();
    L.get_or_init(|| {
        let v = super::stall::parse_hashes(&std::env::var("XCL_NO_BUILD_CS").unwrap_or_default());
        if !v.is_empty() {
            let names: Vec<String> = v.iter().map(|h| format!("{h:016x}")).collect();
            crate::xlog_warn!("XCL_NO_BUILD_CS: {} are never built (their stand-ins stay; their work is skipped)", names.join(", "));
        }
        v
    })
}

#[cfg(test)]
thread_local! {
    /// (tests) the refusal switches of this thread's calls: (XCL_PSO_MAX_DXIL_KB, XCL_NO_BUILD_CS)
    static TEST_REFUSAL: std::cell::RefCell<Option<(u64, Vec<u64>)>> = const { std::cell::RefCell::new(None) };
    /// (tests) what the translation cache says of a compute program's DXIL (`translated_size`):
    /// Some(None) nothing, Some(Some(n)) n bytes
    static TEST_DXIL: std::cell::Cell<Option<Option<usize>>> = const { std::cell::Cell::new(None) };
}

fn refusal_switches() -> (u64, std::borrow::Cow<'static, [u64]>) {
    #[cfg(test)]
    if let Some((cap, list)) = TEST_REFUSAL.with(|t| t.borrow().clone()) {
        return (cap, std::borrow::Cow::Owned(list));
    }
    (max_dxil_kb(), std::borrow::Cow::Borrowed(no_build_list()))
}

/// More DXIL than `cap_kb` KB (0: no limit).
fn over_cap(dxil: usize, cap_kb: u64) -> bool {
    cap_kb != 0 && dxil as u64 > cap_kb << 10
}

/// (pure) Why program `hash` of stage `what` with `dxil` bytes of DXIL (None: not known – an
/// estimate is never given) is refused, with these switches.
fn refusal_by(what: &str, hash: u64, dxil: Option<usize>, cap_kb: u64, no_build: &[u64]) -> Option<Refusal> {
    if what == "CS" && hash != 0 && no_build.contains(&hash) {
        return Some(Refusal::Listed);
    }
    dxil.filter(|&n| over_cap(n, cap_kb)).map(|_| Refusal::TooBig)
}

/// `refusal_by` with this run's switches. A refused program is logged once
/// (`pso_async::note_refused`: "[pso] refused …") and noted as a translation error (one reason per
/// stage and cause; run 64's list was full by 49 s, so the `[pso]` line is the evidence).
fn refusal(what: &'static str, hash: u64, dxil: Option<usize>) -> Option<Refusal> {
    let (cap, list) = refusal_switches();
    let why = refusal_by(what, hash, dxil, cap, &list)?;
    let text = match why {
        Refusal::Listed => "XCL_NO_BUILD_CS".to_string(),
        Refusal::TooBig => format!("{} KB of DXIL over XCL_PSO_MAX_DXIL_KB={cap}", dxil.unwrap_or(0) >> 10),
    };
    super::pso_async::note_refused(hash, what, &text);
    note_translation_error(match why {
        Refusal::Listed => format!("a {what} refused (XCL_NO_BUILD_CS)"),
        Refusal::TooBig => format!("a {what} refused (its DXIL over XCL_PSO_MAX_DXIL_KB={cap})"),
    });
    Some(why)
}

/// A graphics or mesh path's result for a refused program: never given to the title – its two
/// callers (`graphics_pso`, `dev_create_pipeline_state`) give the title XCL's dummy shaders
/// instead, never its console bytecode nor a failed call. HRESULT_FROM_WIN32(ERROR_CANCELLED):
/// no driver's answer to a pipeline creation.
const E_REFUSED: HRESULT = 0x8007_04C7u32 as i32;

/// What a call does with a pipeline it did not translate: the title's description to the driver
/// – unless its program was refused (`refused`) or no PC driver compiles one of its shaders on a
/// Mac host (`mac_refused`): XCL's dummy shaders then.
fn untranslated_to_driver(refused: bool, mac_refused: bool) -> bool {
    !refused && !mac_refused
}

/// How a compute pipeline's CS is translated – stage, sampler base, split flag: what
/// `console_to_dxil_for` gets in `translated_compute_pso`, and the file `program_of` sizes it by.
fn compute_translation(this: *mut c_void) -> (crate::gpu::recomp::pso::Stage, u32, bool) {
    (crate::gpu::recomp::pso::Stage::Compute, 0, wave32_only(this))
}

/// The bytes of DXIL the translation cache holds for console CS `cs` (None: not translated yet,
/// or the cache off).
fn translated_size(this: *mut c_void, cs: &[u8]) -> Option<usize> {
    #[cfg(test)]
    if let Some(t) = TEST_DXIL.with(|t| t.get()) {
        return t;
    }
    let (stage, sampler_base, split) = compute_translation(this);
    crate::gpu::recomp::pso::translated_dxil_len(cs, stage, sampler_base, split)
}

unsafe fn translated_compute_pso(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<Result<HRESULT, ()>> {
    use crate::gpu::recomp::pso::{console_to_dxil_for, is_console};
    if !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_COMPUTE_PIPELINE_STATE_DESC>()) {
        return None;
    }
    let d = &*(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC);
    let cs = shader_bytes(&d.CS)?;
    if !is_console(cs) {
        return None;
    }
    // made when first bound (`pso_async::lazy`): not even translated now
    if super::pso_async::lazy() && crate::gpu::recomp::dxc::defer() {
        return Some(Err(()));
    }
    // (the program's name from here on)
    let cs_hash = crate::gpu::shader::fnv64(cs);
    // never handed to the driver: listed, or its translation over the cap – known from the
    // translation cache's header before anything is loaded (29 MB for the biggest)
    if refusal("CS", cs_hash, translated_size(this, cs)).is_some() {
        let _ = crate::gpu::recomp::dxc::defer();
        return Some(Err(()));
    }
    let (stage, sampler_base, split) = compute_translation(this);
    let compiled = match console_to_dxil_for(cs, stage, sampler_base, split) {
        Ok(b) => b,
        Err(e) => {
            note_translation_error(format!("CS: {e}"));
            return Some(Err(()));
        }
    };
    let dxil = compiled.dxil;
    super::pso_async::note_dxil(dxil.len());
    // … and one not in the translation cache before, once translated (DXC's -O0 output of HLSL
    // over 8 MiB: 5 – 30 MB; 56c0cd3b82a00c6e's compile had not ended after 7 min, run 64)
    if refusal("CS", cs_hash, Some(dxil.len())).is_some() {
        let _ = crate::gpu::recomp::dxc::defer();
        return Some(Err(()));
    }
    // a big program: the driver's compile takes it seconds to a minute (a retail game's 1 MB
    // ray-tracing resolve programs ~30 s each, ~600 of them): built in the background like one
    // whose DXIL is missing – the title's loading does not wait for it, its first bind does
    let big = dxil.len() >= BIG_DRIVER_COMPILE;
    if big && crate::gpu::recomp::dxc::defer() {
        return Some(Err(()));
    }
    let Some(rs) = abi_rs_for(this, &compiled.samplers) else { return Some(Err(())) };
    LAST_COMPUTE_RS.with(|c| c.set(rs as usize));
    let mut copy: D3D12_COMPUTE_PIPELINE_STATE_DESC = std::ptr::read(d);
    copy.pRootSignature = std::mem::transmute::<*mut c_void, std::mem::ManuallyDrop<Option<ID3D12RootSignature>>>(rs);
    copy.CS = bytecode(&dxil);
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    // A program built again gets the driver's own result of its first build: a retail title
    // made 14 big compute pipelines twice while loading, 13 - 30 s each the second time.
    let key = compute_blob_key(&dxil, rs as usize, copy.Flags.0);
    let mut cached = compute_blob(key);
    // … and one built in an earlier run gets the blob kept on disk then (`driver_cache`)
    let disk = driver_cache::path(&dxil, copy.Flags.0);
    let from_disk = cached.is_none();
    if from_disk {
        cached = disk.as_deref().and_then(driver_cache::load).map(std::sync::Arc::new);
    }
    if let Some(b) = &cached {
        copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE { pCachedBlob: b.as_ptr() as *const c_void, CachedBlobSizeInBytes: b.len() };
    }
    let started = std::time::Instant::now();
    // a big compile in the background: within the commit left (each ~1.5 GB in the driver), and
    // one at a time when there is no big lane (`big_compile_gate`)
    let pool = std::thread::current().name().is_some_and(|n| n.starts_with("xcl-pso"));
    let (slot, commit) = big_compile_gate(big, cached.is_none(), pool, super::pso_async::big_threads() > 0);
    let _slot = slot.then(|| BIG_COMPILES.acquire());
    if commit {
        wait_for_commit();
    }
    // (a worker's turn at a big compute pipeline of the queue's first tier ends past the wait: one
    // worker at a time waits for commit, `pso_async::Workers`)
    super::pso_async::commit_wait_over();
    let clock = super::pso_async::driver_clock();
    let mut hr = finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv);
    if hr < 0 && cached.is_some() {
        // a blob the driver does not take (another root signature at the same address…): compiled
        forget_compute_blob(key);
        if from_disk {
            driver_cache::note(false, disk.as_deref());
        }
        copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
        hr = finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv);
    }
    super::pso_async::note_driver_time(&clock);
    drop(clock);
    let reused = hr >= 0 && cached.is_some() && copy.CachedPSO.CachedBlobSizeInBytes != 0;
    if hr >= 0 && !reused {
        keep_compute_blob(key, *ppv, dxil.len());
        if let (Some(p), Some(b)) = (disk.as_deref(), compute_blob(key)) {
            driver_cache::keep(p, &b, started.elapsed());
        }
    } else if reused && from_disk {
        driver_cache::note(true, None);
    }
    if hr < 0 {
        note_translation_error(format!("the driver rejected the compute PSO with the translated CS ({hr:#x})"));
        return Some(Err(()));
    }
    TRANSLATED_PSO.fetch_add(1, Ordering::Relaxed);
    note_pso_rs(*ppv, rs);
    if let Some(n) = crate::gpu::recomp::pso::compute_user_sgprs(cs) {
        PSO_USER_SGPRS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, n);
    }
    let threads = crate::gpu::recomp::pso::compute_threads(cs).map_or(0, |t| t.iter().product());
    PSO_CS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (cs_hash, threads));
    note_translated_compute(hr, ppv);
    if super::list_x::trace_gpu_stall() {
        crate::xlog_info!("D3D12.X: stall capture PSO {:p}: compute shader {:016x}", *ppv, crate::gpu::shader::fnv64(cs));
    }
    crate::xlog_info!(
        "D3D12.X: compute PSO with the translated console CS {cs_hash:016x} ({threads} threads, {} B DXIL, {} ms{})",
        dxil.len(),
        started.elapsed().as_millis(),
        if reused { ", the driver's blob of an earlier build" } else { "" }
    );
    Some(Ok(hr))
}

/// The blobs of `COMPUTE_BLOBS`, kept on disk between runs.
///
/// `COMPUTE_BLOBS` saves the second build of a program in one run; the first build of every
/// run still goes through the driver's compiler. On an NVIDIA GPU that is 5 – 27 s for each of
/// a retail title's larger compute programs when its world loads: the title dispatches without
/// them meanwhile and is ended before all are built, so the next run starts the same compiles
/// again. A blob whose build took `KEEP` or longer is written under the hash of its DXIL and
/// its flags (`<DXIL cache>\driver\`) and read when a later run has none in memory; the
/// driver refuses the blob of another driver, adapter or root signature (the file is dropped
/// and the program compiled as before). `XCL_PSO_DISK_CACHE=0`: off.
mod driver_cache {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// builds shorter than this are not worth a file
    const KEEP: std::time::Duration = std::time::Duration::from_millis(250);
    static HITS: AtomicU64 = AtomicU64::new(0);
    static STALE: AtomicU64 = AtomicU64::new(0);
    static STORED: AtomicU64 = AtomicU64::new(0);

    /// The file of the pipeline made from `dxil` with `flags`.
    pub fn name(dxil: &[u8], flags: i32) -> String {
        format!("{:016x}-{:x}-{:x}.pso", crate::gpu::shader::fnv64(dxil), dxil.len(), flags)
    }

    pub fn path(dxil: &[u8], flags: i32) -> Option<PathBuf> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        ON.get_or_init(|| std::env::var("XCL_PSO_DISK_CACHE").map_or(true, |v| v.trim() != "0")).then(|| crate::gpu::recomp::dxc::cache_dir().join("driver").join(name(dxil, flags)))
    }

    pub fn load(p: &Path) -> Option<Vec<u8>> {
        std::fs::read(p).ok().filter(|b| !b.is_empty())
    }

    /// A pipeline was made from a kept blob (`ok`), or the driver refused the blob: dropped.
    pub fn note(ok: bool, p: Option<&Path>) {
        if ok {
            let n = HITS.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                crate::xlog_info!("D3D12.X: {n} compute pipelines made from the driver's blob of an earlier run (kept on disk)");
            }
        } else {
            if let Some(p) = p {
                let _ = std::fs::remove_file(p);
            }
            if STALE.fetch_add(1, Ordering::Relaxed) == 0 {
                crate::xlog_info!("D3D12.X: a driver blob kept on disk was refused (another driver or adapter?) – such pipelines are compiled again");
            }
        }
    }

    /// `bytes` to `p`, under another name first: a run that is cut short leaves no half file.
    pub fn write(p: &Path, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let tmp = p.with_extension(format!("tmp{}", std::process::id()));
        let ok = std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, p).is_ok();
        if !ok {
            let _ = std::fs::remove_file(&tmp);
        }
        ok
    }

    /// Keep `blob`, of a build that took `took`, for the next run.
    pub fn keep(p: &Path, blob: &[u8], took: std::time::Duration) {
        if took >= KEEP && write(p, blob) {
            let n = STORED.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                crate::xlog_info!("D3D12.X: {n} driver blobs kept on disk for the next run (this one: {} ms, {} KB)", took.as_millis(), blob.len() >> 10);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_file_is_named_after_its_dxil_and_flags() {
            assert_eq!(name(b"abc", 0), name(b"abc", 0));
            assert_ne!(name(b"abc", 0), name(b"abd", 0));
            assert_ne!(name(b"abc", 0), name(b"abc", 1));
            // (the length is in the name: two programs of one hash and different lengths differ)
            assert!(name(&[0u8; 0x1234], 2).ends_with("-1234-2.pso"));
        }

        #[test]
        fn a_kept_blob_is_read_back_and_a_refused_one_is_dropped() {
            let dir = std::env::temp_dir().join(format!("xcl-driver-cache-test-{}", std::process::id()));
            let p = dir.join("driver").join(name(b"program", 0));
            assert_eq!(load(&p), None, "nothing kept yet");
            assert!(!write(&p, &[]), "an empty blob is not kept");
            keep(&p, &[1, 2, 3], std::time::Duration::from_millis(10));
            assert_eq!(load(&p), None, "a build of milliseconds is not kept");
            keep(&p, &[1, 2, 3], std::time::Duration::from_secs(1));
            assert_eq!(load(&p).as_deref(), Some(&[1u8, 2, 3][..]));
            // no half file under the temporary name
            assert_eq!(std::fs::read_dir(p.parent().unwrap()).unwrap().count(), 1);
            // the driver took the blob: it stays; it refused it: gone, the program is compiled again
            note(true, Some(&p));
            assert!(p.exists());
            note(false, Some(&p));
            assert_eq!(load(&p), None);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// The driver's compiled form of translated compute programs (`GetCachedBlob`),
/// by (DXIL hash, root signature, flags), up to `COMPUTE_BLOBS_MAX` bytes in all.
static COMPUTE_BLOBS: Mutex<Option<(HashMap<(u64, usize, i32), std::sync::Arc<Vec<u8>>>, usize)>> = Mutex::new(None);
const COMPUTE_BLOBS_MAX: usize = 512 << 20;
/// smaller programs compile in milliseconds: not kept
const COMPUTE_BLOB_MIN_DXIL: usize = 16 << 10;

fn compute_blob_key(dxil: &[u8], rs: usize, flags: i32) -> (u64, usize, i32) {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    dxil.hash(&mut h);
    (h.finish(), rs, flags)
}

fn compute_blob(key: (u64, usize, i32)) -> Option<std::sync::Arc<Vec<u8>>> {
    COMPUTE_BLOBS.lock().unwrap().as_ref().and_then(|(m, _)| m.get(&key).cloned())
}

fn forget_compute_blob(key: (u64, usize, i32)) {
    if let Some((m, total)) = COMPUTE_BLOBS.lock().unwrap().as_mut() {
        if let Some(b) = m.remove(&key) {
            *total -= b.len();
        }
    }
}

#[cfg(test)]
mod compute_blob_tests {
    #[test]
    fn two_results_for_one_key_charge_the_budget_once() {
        let mut entries = super::HashMap::new();
        let mut used = 0;
        let key = (7, 1, 0);
        super::insert_compute_blob(&mut entries, &mut used, key, vec![1, 2]);
        super::insert_compute_blob(&mut entries, &mut used, key, vec![3, 4, 5]);
        assert_eq!(used, 2, "the second result for the same key must not charge again");
        assert_eq!(entries[&key].as_slice(), &[1, 2]);
    }

    #[test]
    fn a_blob_is_found_only_for_the_same_program_root_signature_and_flags_and_is_forgotten() {
        let dxil = vec![7u8; 1000];
        let key = super::compute_blob_key(&dxil, 0x1000, 0);
        assert_eq!(key, super::compute_blob_key(&dxil.clone(), 0x1000, 0));
        assert_ne!(key, super::compute_blob_key(&dxil, 0x2000, 0));
        assert_ne!(key, super::compute_blob_key(&dxil, 0x1000, 1));
        let mut other = dxil.clone();
        other[999] = 8;
        assert_ne!(key, super::compute_blob_key(&other, 0x1000, 0));
        {
            let mut g = super::COMPUTE_BLOBS.lock().unwrap();
            let (m, total) = g.get_or_insert_with(|| (super::HashMap::new(), 0));
            m.insert(key, std::sync::Arc::new(vec![1, 2, 3]));
            *total += 3;
        }
        assert_eq!(super::compute_blob(key).as_deref().map(|v| v.len()), Some(3));
        let before = super::COMPUTE_BLOBS.lock().unwrap().as_ref().unwrap().1;
        super::forget_compute_blob(key);
        assert!(super::compute_blob(key).is_none());
        assert_eq!(super::COMPUTE_BLOBS.lock().unwrap().as_ref().unwrap().1, before - 3);
    }
}

/// The driver's blob of the PSO just built (adopted: its PC `GetCachedBlob` through `orig_fn`).
unsafe fn keep_compute_blob(key: (u64, usize, i32), pso: *mut c_void, dxil_len: usize) {
    if dxil_len < COMPUTE_BLOB_MIN_DXIL || pso.is_null() || !is_adopted(pso) || compute_blob(key).is_some() {
        return;
    }
    type GetBlob = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT;
    let get: GetBlob = std::mem::transmute(orig_fn(pso, slot_of(pso, "GetCachedBlob")));
    let mut raw = std::ptr::null_mut();
    if get(pso, &mut raw) < 0 || raw.is_null() {
        return;
    }
    let blob = ID3DBlob::from_raw(raw);
    let len = blob.GetBufferSize();
    if len == 0 || len > COMPUTE_BLOBS_MAX {
        return;
    }
    let bytes = std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, len).to_vec();
    let mut g = COMPUTE_BLOBS.lock().unwrap();
    let (m, total) = g.get_or_insert_with(|| (HashMap::new(), 0));
    insert_compute_blob(m, total, key, bytes);
}

/// Keep a driver blob for `key`, charging `total` for it once. Two workers can pass the
/// `compute_blob(key).is_some()` check above for the same pipeline before either has stored
/// its result, and a program built again after its blob was forgotten reaches this call a
/// second time: inserting in both cases charges the budget for bytes the map does not hold,
/// so `COMPUTE_BLOBS_MAX` fills up with entries that were never kept and later blobs of real
/// programs are refused.
fn insert_compute_blob(
    m: &mut HashMap<(u64, usize, i32), std::sync::Arc<Vec<u8>>>,
    total: &mut usize,
    key: (u64, usize, i32),
    bytes: Vec<u8>,
) {
    if bytes.is_empty() || *total + bytes.len() > COMPUTE_BLOBS_MAX {
        return;
    }
    if let std::collections::hash_map::Entry::Vacant(entry) = m.entry(key) {
        *total += bytes.len();
        entry.insert(std::sync::Arc::new(bytes));
    }
}

unsafe fn translated_graphics_pso(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    use crate::gpu::recomp::pso::{console_to_dxil_for, is_console, Stage};
    if !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>()) {
        return None;
    }
    let d = &*(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    let vs = shader_bytes(&d.VS)?;
    if !is_console(vs) {
        return None;
    }
    if shader_bytes(&d.HS).is_some() || shader_bytes(&d.DS).is_some() {
        note_translation_error("PSO with HS/DS – not supported yet".into());
        return None;
    }
    if let Some(gs) = shader_bytes(&d.GS).filter(|g| is_console(g)) {
        let _ = f;
        return Some(translated_gs_pso(this, d, vs, gs, riid, ppv));
    }
    // made when first used (`pso_async::lazy`): not even translated now
    if super::pso_async::lazy() && crate::gpu::recomp::dxc::defer() {
        return None;
    }
    // (the build's times, `note_pipeline_build`)
    let started = std::time::Instant::now();
    // a GPU that can run 32-lane waves may run a wave64 VS / PS in waves of 32 (the driver
    // picks; RDNA2 does for pixel shaders): the lanes 32..63 it reads come from `upper_lanes`
    // (split_wave64)
    let split = graphics_wave32(this);
    let vs_c = match console_to_dxil_for(vs, Stage::Vertex, 0, split) {
        Ok(b) => b,
        Err(e) => {
            note_translation_error(format!("VS: {e}"));
            return None;
        }
    };
    let mut samplers = vs_c.samplers;
    let vs_dxil = vs_c.dxil;
    let ps_dxil = match shader_bytes(&d.PS) {
        Some(p) if is_console(p) => match console_to_dxil_for(p, Stage::Pixel, samplers.len() as u32, split) {
            Ok(b) => {
                samplers.extend(b.samplers);
                Some(b.dxil)
            }
            Err(e) => {
                note_translation_error(format!("PS: {e}"));
                return None;
            }
        },
        Some(p) => Some(p.to_vec()),
        None => None,
    };
    let translating = started.elapsed();
    super::pso_async::note_dxil(vs_dxil.len() + ps_dxil.as_ref().map_or(0, Vec::len));
    // a program the driver does not get through is never handed to it (`refusal`)
    let ps_console = shader_bytes(&d.PS).filter(|p| is_console(p));
    if refusal("VS", crate::gpu::shader::fnv64(vs), Some(vs_dxil.len())).is_some()
        || ps_console.zip(ps_dxil.as_ref()).is_some_and(|(p, x)| refusal("PS", crate::gpu::shader::fnv64(p), Some(x.len())).is_some())
    {
        let _ = crate::gpu::recomp::dxc::defer();
        return Some(E_REFUSED);
    }
    let rs = abi_rs_for(this, &samplers)?;
    let mut copy: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::ptr::read(d);
    copy.pRootSignature = std::mem::transmute::<*mut c_void, std::mem::ManuallyDrop<Option<ID3D12RootSignature>>>(rs);
    copy.VS = bytecode(&vs_dxil);
    copy.PS = ps_dxil.as_deref().map(bytecode).unwrap_or_default();
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    // a rect list pipeline: the fourth corner of each rect comes from a generated GS; without
    // it each rect is drawn as the triangle of its three vertices
    let rect_gs = if d.PrimitiveTopologyType.0 == RECT_LIST_TYPE && copy.GS.pShaderBytecode.is_null() && rect_list_gs_allowed() {
        rect_list_gs(vs, shader_bytes(&d.PS)).map_err(|e| note_translation_error(format!("rect list drawn as triangles: {e}"))).ok()
    } else {
        None
    };
    if let Some(gs) = &rect_gs {
        copy.GS = bytecode(gs);
    }
    pc_topology_type(&mut copy);
    let ps_hash = shader_bytes(&d.PS).map_or(0, crate::gpu::shader::fnv64);
    if debug_pso_switch("XCL_DEBUG_NO_STENCIL", ps_hash) {
        copy.DepthStencilState.StencilEnable = false.into();
    }
    if debug_pso_switch("XCL_DEBUG_NO_CULL", ps_hash) {
        copy.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    }
    let clock = super::pso_async::driver_clock();
    let driving = std::time::Instant::now();
    let hr = retry_without_rect_gs(&mut copy, rect_gs.is_some(), |c| finish_pso(this, f, c as *const _ as *const c_void, riid, ppv));
    let driver = driving.elapsed();
    super::pso_async::note_driver_time(&clock);
    drop(clock);
    if hr < 0 {
        note_translation_error(format!(
            "the driver rejected the PSO with the translated shaders ({hr:#x}; topology type {}, {} render targets, DSV format {}, HS {}, GS {})",
            copy.PrimitiveTopologyType.0,
            copy.NumRenderTargets,
            copy.DSVFormat.0,
            !copy.HS.pShaderBytecode.is_null(),
            !copy.GS.pShaderBytecode.is_null()
        ));
        return None;
    }
    let n = TRANSLATED_PSO.fetch_add(1, Ordering::Relaxed);
    note_pso_rs(*ppv, rs);
    TRANSLATED_GRAPHICS.lock().unwrap().get_or_insert_with(HashSet::new).insert(*ppv as usize);
    note_rect_list_gs(*ppv as usize, &copy, rect_gs.is_some());
    if super::present::trace_frame() {
        let ps = shader_bytes(&d.PS).map_or(0, crate::gpu::shader::fnv64);
        PSO_SHADERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (crate::gpu::shader::fnv64(vs), ps));
        // the input layout (semantic index, format, slot, offset) – what the vertices are read as
        let il = &d.InputLayout;
        let elems: Vec<String> = if il.NumElements > 0 && !il.pInputElementDescs.is_null() {
            std::slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize)
                .iter()
                .map(|e| format!("{}{} fmt {} slot {} @{}", e.SemanticName.to_string().unwrap_or_default(), e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset as i32))
                .collect()
        } else {
            Vec::new()
        };
        PSO_LAYOUTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, elems.join(", "));
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 400 {
            let b = &d.BlendState.RenderTarget[0];
            let z = &d.DepthStencilState;
            crate::xlog_info!(
                "frame trace: PSO vs {:016x} ps {ps:016x}: RTs {} {:?} DSV {} samples {}, depth (enable {}, write {}, func {}), stencil {}, blend0 (enable {}, src {} dst {} op {}, alpha src {} dst {}, mask {:#x}), cull {} fill {} depth clip {}, sample mask {:#x}",
                crate::gpu::shader::fnv64(vs),
                d.NumRenderTargets,
                &d.RTVFormats[..d.NumRenderTargets.min(8) as usize].iter().map(|f| f.0).collect::<Vec<_>>(),
                d.DSVFormat.0,
                d.SampleDesc.Count,
                z.DepthEnable.as_bool(),
                z.DepthWriteMask.0,
                z.DepthFunc.0,
                z.StencilEnable.as_bool(),
                b.BlendEnable.as_bool(),
                b.SrcBlend.0,
                b.DestBlend.0,
                b.BlendOp.0,
                b.SrcBlendAlpha.0,
                b.DestBlendAlpha.0,
                b.RenderTargetWriteMask,
                d.RasterizerState.CullMode.0,
                d.RasterizerState.FillMode.0,
                d.RasterizerState.DepthClipEnable.as_bool(),
                d.SampleMask
            );
            if z.StencilEnable.as_bool() {
                let f = |o: &D3D12_DEPTH_STENCILOP_DESC| (o.StencilFunc.0, o.StencilPassOp.0, o.StencilFailOp.0, o.StencilDepthFailOp.0);
                crate::xlog_info!(
                    "frame trace: … its stencil: read mask {:#x} write mask {:#x}, front (func, pass, fail, depth fail) {:?}, back {:?}",
                    z.StencilReadMask,
                    z.StencilWriteMask,
                    f(&z.FrontFace),
                    f(&z.BackFace)
                );
            }
        }
    }
    if n < 5 || n % 1000 == 0 {
        crate::xlog_info!("D3D12.X: graphics PSO from translated console shaders (#{})", n + 1);
    }
    let dxil = vs_dxil.len() + ps_dxil.as_ref().map_or(0, Vec::len);
    // (where its times are taken here is checked only by compiling: no suite test builds a
    // translated graphics pipeline)
    note_pipeline_build("graphics", [("vs", crate::gpu::shader::fnv64(vs)), ("ps", ps_hash)], dxil, started, translating, driver);
    Some(hr)
}

/// "D3D12.X: graphics pipeline vs 0e2ef8da75753f92 ps c1cffdc3f13a4f2f built in 14612 ms on
/// xcl-pso-2: 5523 ms translating its shaders, 9078 ms in the driver (634136 B DXIL, #577)" – a
/// shader of hash 0 (none) left out.
#[allow(clippy::too_many_arguments)]
fn pipeline_build_line(kind: &str, shaders: [(&str, u64); 2], dxil: usize, took: std::time::Duration, translating: std::time::Duration, driver: std::time::Duration, on: &str, n: u64) -> String {
    let named: String = shaders.iter().filter(|s| s.1 != 0).map(|(what, hash)| format!(" {what} {hash:016x}")).collect();
    format!(
        "D3D12.X: {kind} pipeline{named} built in {} ms on {on}: {} ms translating its shaders, {} ms in the driver ({dxil} B DXIL, #{n})",
        took.as_millis(),
        translating.as_millis(),
        driver.as_millis()
    )
}

/// The build of a `kind` pipeline of `shaders` (`dxil` bytes of DXIL) begun at `started` ended:
/// `translating` went to its shaders' translation (the translation cache, DXC, a compile of the
/// same shader another worker runs waited for), `driver` to the driver's compile. Every graphics,
/// VS+GS and mesh build is named with its times, as every compute one is (run 65 made ~135 of
/// them, ~30 KB of log: its first world frame had three graphics builds of 11 – 15 s sharing a new
/// 608 KB pixel shader – translating it took ~5.5 s, the driver ~9.1 s – that no line named, and
/// the build chains of a frame are read from these lines). (Its three callers – the success paths
/// of `translated_graphics_pso`, `translated_gs_pso` and `translated_mesh_stream` – are checked
/// only by compiling: no test of the suite builds a translated graphics pipeline.)
fn note_pipeline_build(kind: &str, shaders: [(&str, u64); 2], dxil: usize, started: std::time::Instant, translating: std::time::Duration, driver: std::time::Duration) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    let took = started.elapsed();
    let on = std::thread::current().name().map_or_else(|| format!("thread {}", unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }), str::to_string);
    crate::xlog_info!("{}", pipeline_build_line(kind, shaders, dxil, took, translating, driver, &on, n));
}

#[cfg(test)]
mod pipeline_build_tests {
    use std::time::Duration;

    /// A graphics or mesh build's line: its shaders (one of hash 0 left out), the thread, the
    /// times – whatever its number and however short it was (every build has one: past the first 16
    /// builds a build of 0 ms still writes its line – with the log file held, its note waits for it).
    #[test]
    fn graphics_and_mesh_builds_are_named_with_their_times() {
        let ms = Duration::from_millis;
        assert_eq!(
            super::pipeline_build_line("VS+GS", [("vs", 0xab), ("gs", 0xcd)], 1_000, ms(0), ms(0), ms(0), "thread 9", 5000),
            "D3D12.X: VS+GS pipeline vs 00000000000000ab gs 00000000000000cd built in 0 ms on thread 9: 0 ms translating its shaders, 0 ms in the driver (1000 B DXIL, #5000)"
        );
        assert_eq!(
            super::pipeline_build_line("graphics", [("vs", 0x0e2e_f8da_7575_3f92), ("ps", 0xc1cf_fdc3_f13a_4f2f)], 634_136, ms(14_612), ms(5_523), ms(9_078), "xcl-pso-2", 577),
            "D3D12.X: graphics pipeline vs 0e2ef8da75753f92 ps c1cffdc3f13a4f2f built in 14612 ms on xcl-pso-2: 5523 ms translating its shaders, 9078 ms in the driver (634136 B DXIL, #577)"
        );
        assert_eq!(
            super::pipeline_build_line("mesh", [("ms", 0x1234), ("ps", 0)], 70_000, ms(612), ms(12), ms(600), "thread 472", 3),
            "D3D12.X: mesh pipeline ms 0000000000001234 built in 612 ms on thread 472: 12 ms translating its shaders, 600 ms in the driver (70000 B DXIL, #3)"
        );
        // every build's note writes its line: 16 builds first (no other test notes one), then a 17th
        // of 0 ms with the log file held by this thread – its note waits for the file until it is let
        // go (~10 ms), where one that wrote nothing would be back at once
        let note = move |kind: &'static str| super::note_pipeline_build(kind, [("vs", 0x7A1E_0E01), ("ps", 0)], 0, std::time::Instant::now(), ms(0), ms(0));
        for _ in 0..16 {
            note("graphics");
        }
        let (go, went) = std::sync::mpsc::channel::<()>();
        let (back, came) = std::sync::mpsc::channel::<()>();
        let noter = std::thread::spawn(move || {
            went.recv().unwrap();
            note("VS+GS");
            back.send(()).unwrap();
        });
        let file = crate::log::soon_test::hold_file();
        go.send(()).unwrap();
        let waited = came.recv_timeout(ms(10)).is_err();
        drop(file);
        noter.join().unwrap();
        assert!(waited, "a 17th build of 0 ms writes its line: its note waited for the log file");
    }
}

// ---------------------------------------------------------------------------------------
// non-blocking pipeline creation (see `pso_async`)
// ---------------------------------------------------------------------------------------

/// A pipeline description that owns what it points to (shader blobs, input layout and its
/// semantic names), so a worker can build the pipeline after the title's memory is gone.
/// The root signature pointer is kept as is (the translated paths replace it).
#[allow(dead_code)] // the vectors only keep the copies alive
enum OwnedDesc {
    Compute(Box<D3D12_COMPUTE_PIPELINE_STATE_DESC>, Vec<Vec<u8>>),
    Graphics(Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>, Vec<Vec<u8>>, Vec<D3D12_INPUT_ELEMENT_DESC>, Vec<std::ffi::CString>),
    /// (the stream, its bytes, the shaders' copies, which of them is its MS)
    Stream(Box<[usize; 2]>, Vec<u8>, Vec<Vec<u8>>, Option<usize>),
}

unsafe impl Send for OwnedDesc {}

/// `fnv64` of each of a pipeline's shaders, in their order: the parts of its key (`key_of`), and
/// what `program_of` names its VS and PS by (each shader hashed once: a title makes tens of
/// thousands of pipelines while it loads, a pixel shader of 16 – 24 KB each).
fn shader_hashes(blobs: &[Vec<u8>]) -> Vec<u64> {
    blobs.iter().map(|b| crate::gpu::shader::fnv64(b)).collect()
}

/// A hash of a pipeline's shaders in their order (never 0), from their `shader_hashes`: what
/// `pso_async` knows a used pipeline by in the next run.
fn key_of(hashes: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in hashes {
        h = (h ^ x).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h | 1
}

/// (tests) `key_of` the shaders `blobs`
#[cfg(test)]
fn shaders_key(blobs: &[Vec<u8>]) -> u64 {
    key_of(&shader_hashes(blobs))
}

#[cfg(test)]
mod shaders_key_tests {
    #[test]
    fn a_key_follows_the_shaders_and_their_order_and_is_never_zero() {
        let (a, b) = (vec![1u8, 2, 3], vec![4u8, 5]);
        let key = super::shaders_key(&[a.clone(), b.clone()]);
        assert_eq!(key, super::shaders_key(&[a.clone(), b.clone()]));
        assert_ne!(key, super::shaders_key(&[b.clone(), a.clone()]));
        assert_ne!(key, super::shaders_key(&[a.clone()]));
        assert_ne!(key, super::shaders_key(&[a, vec![4u8, 6]]));
        assert_ne!(super::shaders_key(&[]), 0);
    }

    /// The key of a pipeline's shaders is what it was before 0023.2 (the files `used-pipelines.txt`
    /// and `built-pipelines-*.txt` of earlier runs hold such keys): the fold over the shaders'
    /// `fnv64`s as it was written then.
    #[test]
    fn the_key_of_a_pipelines_shaders_is_the_one_earlier_runs_wrote() {
        let before = |blobs: &[Vec<u8>]| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in blobs {
                h = (h ^ crate::gpu::shader::fnv64(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            h | 1
        };
        let sets: [Vec<Vec<u8>>; 4] = [vec![], vec![vec![7u8; 3020]], vec![vec![1u8, 2, 3], vec![9u8; 20_000]], vec![vec![0u8], vec![1u8], vec![2u8; 5]]];
        for blobs in &sets {
            assert_eq!(super::key_of(&super::shader_hashes(blobs)), before(blobs));
            assert_eq!(super::shaders_key(blobs), before(blobs));
        }
    }
}

impl OwnedDesc {
    /// its shaders' copies, in their order
    fn blobs(&self) -> &[Vec<u8>] {
        match self {
            OwnedDesc::Compute(_, b) => b,
            OwnedDesc::Graphics(_, b, ..) => b,
            OwnedDesc::Stream(_, _, b, _) => b,
        }
    }

    fn ptr(&self) -> *const c_void {
        match self {
            OwnedDesc::Compute(d, _) => &**d as *const _ as *const c_void,
            OwnedDesc::Graphics(d, ..) => &**d as *const _ as *const c_void,
            OwnedDesc::Stream(d, ..) => &**d as *const _ as *const c_void,
        }
    }
}

/// Copy a shader blob into `blobs` and point `b` at the copy.
unsafe fn own_shader(b: &mut D3D12_SHADER_BYTECODE, blobs: &mut Vec<Vec<u8>>) {
    if let Some(bytes) = shader_bytes(b) {
        blobs.push(bytes.to_vec());
        let v = blobs.last().unwrap();
        *b = bytecode(v);
    } else {
        *b = D3D12_SHADER_BYTECODE::default();
    }
}

unsafe fn own_compute(desc: *const c_void) -> Option<OwnedDesc> {
    let mut d: Box<D3D12_COMPUTE_PIPELINE_STATE_DESC> = Box::new(std::ptr::read(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC));
    let mut blobs = Vec::new();
    own_shader(&mut d.CS, &mut blobs);
    d.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    Some(OwnedDesc::Compute(d, blobs))
}

/// None with stream output (not copied; such pipelines are built in the call).
unsafe fn own_graphics(desc: *const c_void) -> Option<OwnedDesc> {
    let mut d: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC> = Box::new(std::ptr::read(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC));
    if d.StreamOutput.NumEntries > 0 {
        return None;
    }
    let mut blobs = Vec::new();
    for b in [&mut d.VS, &mut d.PS, &mut d.DS, &mut d.HS, &mut d.GS] {
        own_shader(b, &mut blobs);
    }
    let n = d.InputLayout.NumElements as usize;
    let mut elems = Vec::new();
    let mut names = Vec::new();
    if n > 0 && !d.InputLayout.pInputElementDescs.is_null() {
        elems = std::slice::from_raw_parts(d.InputLayout.pInputElementDescs, n).to_vec();
        for e in &mut elems {
            names.push(std::ffi::CStr::from_ptr(e.SemanticName.0 as *const std::ffi::c_char).to_owned());
            e.SemanticName = PCSTR(names.last().unwrap().as_ptr() as *const u8);
        }
    }
    d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: if elems.is_empty() { std::ptr::null() } else { elems.as_ptr() }, NumElements: elems.len() as u32 };
    d.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    Some(OwnedDesc::Graphics(d, blobs, elems, names))
}

/// A pipeline state stream with its shaders copied. None when another subobject points at
/// title memory (input layout, stream output, view instancing).
unsafe fn own_stream(desc: *const c_void) -> Option<OwnedDesc> {
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return None;
    }
    let mut buf = std::slice::from_raw_parts(base as *const u8, size).to_vec();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut ms = None;
    let mut off = 0usize;
    while off + 8 <= size {
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
        let (psize, palign) = super::null::subobject_payload(ty)?;
        let at = off + if palign == 8 { 8 } else { 4 };
        let word = |buf: &[u8], k: usize| u64::from_le_bytes(buf[at + 8 * k..at + 8 * k + 8].try_into().unwrap());
        match ty {
            1..=6 | 24 | 25 => {
                let (p, n) = (word(&buf, 0) as usize, word(&buf, 1) as usize);
                if p != 0 && n != 0 && crate::gpu::shader::readable(p, n) {
                    blobs.push(std::slice::from_raw_parts(p as *const u8, n).to_vec());
                    buf[at..at + 8].copy_from_slice(&(blobs.last().unwrap().as_ptr() as u64).to_le_bytes());
                    if ty == 25 {
                        ms = Some(blobs.len() - 1);
                    }
                }
            }
            7 | 12 | 22 if buf[at..at + psize].iter().any(|&b| b != 0) => return None,
            19 => buf[at..at + 16].fill(0),
            _ => {}
        }
        off += ((at - off) + psize + 7) & !7;
    }
    let d = Box::new([buf.len(), buf.as_ptr() as usize]);
    Some(OwnedDesc::Stream(d, buf, blobs, ms))
}

/// Raw pointers a worker needs (the device lives for the process).
#[derive(Clone, Copy)]
struct Dev(usize, usize);
unsafe impl Send for Dev {}

/// The stand-in for a pipeline with dummy shaders (draws / computes nothing).
unsafe fn standin_graphics(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let d = dummy();
    let mut copy: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::ptr::read(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    copy.VS = bytecode(&d.vs);
    copy.PS = bytecode(&d.ps);
    copy.DS = D3D12_SHADER_BYTECODE::default();
    copy.HS = D3D12_SHADER_BYTECODE::default();
    copy.GS = D3D12_SHADER_BYTECODE::default();
    copy.StreamOutput = std::mem::zeroed();
    copy.InputLayout = D3D12_INPUT_LAYOUT_DESC::default();
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    pc_topology_type(&mut copy);
    finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv)
}

unsafe fn standin_compute(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let mut copy: D3D12_COMPUTE_PIPELINE_STATE_DESC = std::ptr::read(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC);
    copy.CS = bytecode(&dummy().cs);
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv)
}

unsafe fn standin_stream(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let Some((buf, _)) = fallback_stream(desc as *const u8) else { return E_INVALIDARG };
    let new_desc: [usize; 2] = [buf.len(), buf.as_ptr() as usize];
    finish_pso(this, f, new_desc.as_ptr() as *const c_void, riid, ppv)
}

/// The split flags of the translations of `this`'s pipelines – (compute: `wave32_only`, graphics:
/// `graphics_wave32`) – asked of the driver once a device: `program_of` names every pipeline's
/// translations by them, and a title makes tens of thousands of pipelines on one device. Unknown
/// device: assume so (both, as the two do).
fn wave_splits(this: *mut c_void) -> (bool, bool) {
    if this.is_null() {
        return (true, true);
    }
    // the device's address with bit 0 (asked), bit 1 (compute) and bit 2 (graphics): a device is
    // at least 8-byte aligned (one that were not would be asked every time)
    static LAST: AtomicU64 = AtomicU64::new(0);
    let v = LAST.load(Ordering::Acquire);
    if v & !7 == this as u64 && v & 1 != 0 {
        return (v & 2 != 0, v & 4 != 0);
    }
    let (compute, graphics) = (wave32_only(this), graphics_wave32(this));
    LAST.store((this as u64 & !7) | 1 | (compute as u64) << 1 | (graphics as u64) << 2, Ordering::Release);
    (compute, graphics)
}

/// The index of the blob of `blobs` that `b` points at (None: none, no shader).
fn blob_at(blobs: &[Vec<u8>], b: &D3D12_SHADER_BYTECODE) -> Option<usize> {
    blobs.iter().position(|x| !b.pShaderBytecode.is_null() && x.as_ptr() as *const c_void == b.pShaderBytecode && x.len() == b.BytecodeLength)
}

/// What `owned` is built from (`pso_async::Program`): its console program's hash; a compute one's
/// DXIL from the translation cache's header – the file `translated_compute_pso` loads
/// (`compute_translation`) – when the cap or the big lane needs it, else `DXIL_PER_CONSOLE_BYTE`
/// times the program's bytes (names only); and what the workers' queue looks its translations up
/// by (`pso_async::tier_of`): its CS, or its VS and – a console one only – PS, by their hashes
/// (`hashes`: `shader_hashes` of its blobs, in their order), the split flag they are translated
/// with (`wave_splits`), and whether they are on disk (a CS: as its size was looked up – None when
/// it was not, and one not found is looked up again when sent: a clone's build may store it
/// meanwhile; a graphics one: not looked up here – a title makes tens of thousands while it loads –
/// but with a console HS, DS or GS, or a mesh stream: never, their shaders are translated otherwise).
unsafe fn program_of(this: *mut c_void, owned: &OwnedDesc, key: u64, hashes: &[u64]) -> super::pso_async::Program {
    use super::pso_async::{Program, DXIL_PER_CONSOLE_BYTE};
    use crate::gpu::recomp::pso::is_console;
    let hash_of = |blobs: &[Vec<u8>], i: usize| hashes.get(i).copied().filter(|_| hashes.len() == blobs.len()).unwrap_or_else(|| crate::gpu::shader::fnv64(&blobs[i]));
    match owned {
        OwnedDesc::Compute(_, blobs) => {
            let Some(cs) = blobs.first() else { return Program { kind: b'C', key, ..Default::default() } };
            let hash = hash_of(blobs, 0);
            let asked = max_dxil_kb() != 0 || super::pso_async::big_threads() > 0;
            let sized = asked.then(|| translated_size(this, cs)).flatten();
            super::pso_async::note_sizing(sized.is_some());
            let (dxil, estimated) = match sized {
                Some(n) => (n, false),
                None => (cs.len().saturating_mul(DXIL_PER_CONSOLE_BYTE), true),
            };
            Program {
                hash,
                kind: b'C',
                dxil: dxil.min(u32::MAX as usize) as u32,
                estimated,
                key,
                shaders: [hash, 0],
                split: wave_splits(this).0,
                translated: asked.then_some(sized.is_some()),
            }
        }
        OwnedDesc::Graphics(d, blobs, ..) => {
            // (the copies `own_graphics` pointed the description at: no look at the title's memory)
            let shader = |b: &D3D12_SHADER_BYTECODE| blob_at(blobs, b).map(|i| (i, &blobs[i][..]));
            let vs = shader(&d.VS).map_or(0, |(i, _)| hash_of(blobs, i));
            let ps = shader(&d.PS).filter(|(_, x)| is_console(x)).map_or(0, |(i, _)| hash_of(blobs, i));
            let never = shader(&d.HS).is_some() || shader(&d.DS).is_some() || shader(&d.GS).is_some_and(|(_, x)| is_console(x));
            Program {
                hash: if blobs.is_empty() { 0 } else { hash_of(blobs, 0) },
                kind: b'G',
                key,
                shaders: [vs, ps],
                split: wave_splits(this).1,
                translated: never.then_some(false),
                ..Default::default()
            }
        }
        OwnedDesc::Stream(_, _, blobs, ms) => {
            Program { hash: (*ms).filter(|&i| i < blobs.len()).map_or(0, |i| hash_of(blobs, i)), kind: b'M', key, translated: Some(false), ..Default::default() }
        }
    }
}

/// Hand the title `standin`'s result now and build the real pipeline with `build` on a worker –
/// or never, for a refused program (`refusal`).
unsafe fn go_background(
    this: *mut c_void,
    f: PsoFn,
    desc: *const c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
    compute: bool,
    owned: OwnedDesc,
    standin: unsafe fn(*mut c_void, PsoFn, *const c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    build: unsafe fn(Dev, &OwnedDesc, *mut *mut c_void) -> bool,
) -> Option<HRESULT> {
    let hr = standin(this, f, desc, riid, ppv);
    if hr < 0 || ppv.is_null() || (*ppv).is_null() {
        static ONCE: AtomicU64 = AtomicU64::new(0);
        if ONCE.fetch_add(1, Ordering::Relaxed) < 3 {
            crate::xlog_warn!("D3D12.X: no stand-in pipeline ({hr:#x}) – building this one in the call");
        }
        return None;
    }
    let dev = Dev(this as usize, f as usize);
    let hashes = shader_hashes(owned.blobs());
    let key = key_of(&hashes);
    let prog = program_of(this, &owned, key, &hashes);
    let lazy = super::pso_async::lazy();
    // `used` knows lazy pipelines only, as before
    let used_key = if lazy { key } else { 0 };
    // a refused program (XCL_NO_BUILD_CS; XCL_PSO_MAX_DXIL_KB by the translation cache's header –
    // an estimate never refuses): the stand-in stays, nothing is queued, no bind waits for it
    if compute && refusal("CS", prog.hash, (!prog.estimated).then_some(prog.dxil as usize)).is_some() {
        super::pso_async::submit_refused(*ppv as usize, compute, used_key, prog);
        return Some(hr);
    }
    let job: super::pso_async::Job = Box::new(move || {
        let mut out: *mut c_void = std::ptr::null_mut();
        if unsafe { build(dev, &owned, &mut out) } && !out.is_null() {
            out as usize
        } else {
            0
        }
    });
    super::pso_async::submit_program(*ppv as usize, compute, job, lazy, used_key, prog);
    Some(hr)
}

unsafe fn build_graphics(dev: Dev, d: &OwnedDesc, out: *mut *mut c_void) -> bool {
    let iid = pc_iid(Kind::PipelineState);
    matches!(translated_graphics_pso(dev.0 as *mut c_void, std::mem::transmute::<usize, PsoFn>(dev.1), d.ptr(), &iid, out), Some(hr) if hr >= 0)
}

unsafe fn build_compute(dev: Dev, d: &OwnedDesc, out: *mut *mut c_void) -> bool {
    let iid = pc_iid(Kind::PipelineState);
    matches!(translated_compute_pso(dev.0 as *mut c_void, std::mem::transmute::<usize, PsoFn>(dev.1), d.ptr(), &iid, out), Some(Ok(hr)) if hr >= 0)
}

unsafe fn build_stream(dev: Dev, d: &OwnedDesc, out: *mut *mut c_void) -> bool {
    let iid = pc_iid(Kind::PipelineState);
    matches!(translated_mesh_stream(dev.0 as *mut c_void, d.ptr(), &iid, out), Some(hr) if hr >= 0)
}

pub(super) unsafe extern "system" fn dev_create_graphics_pso(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    graphics_pso(this, desc, riid, ppv, false)
}

/// `dev_create_graphics_pso`; `stream`: the desc is a pipeline stream's (`stream_pipeline`).
unsafe fn graphics_pso(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void, stream: bool) -> HRESULT {
    super::null::capture_graphics_desc(desc as *const u8);
    let f: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreateGraphicsPipelineState")));
    let (translated, missed) = if super::pso_async::enabled() { attempt(|| translated_graphics_pso(this, f, desc, riid, ppv)) } else { (translated_graphics_pso(this, f, desc, riid, ppv), false) };
    let translated = if missed {
        if let Some(hr) = own_graphics(desc).and_then(|o| go_background(this, f, desc, riid, ppv, false, o, standin_graphics, build_graphics)) {
            return hr;
        }
        translated_graphics_pso(this, f, desc, riid, ppv)
    } else {
        translated
    };
    // a refused program (`refusal`): XCL's dummy shaders below – never the title's console bytecode
    let mut refused = false;
    match translated {
        Some(E_REFUSED) => refused = true,
        Some(hr) => return hr,
        None => {}
    }
    let pc = untranslated_stream_desc(desc, stream);
    let readable = crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>());
    let mac_refused = readable && refused_on_mac_host(pc.as_ref().unwrap_or(&*(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC)));
    let hr = if readable && !untranslated_to_driver(refused, mac_refused) {
        E_INVALIDARG
    } else {
        finish_pso(this, f, pc.as_ref().map_or(desc, |g| g as *const _ as *const c_void), riid, ppv)
    };
    if hr >= 0 || !readable {
        return hr;
    }
    let d = dummy();
    let mut copy: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::ptr::read(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    copy.VS = bytecode(&d.vs);
    copy.PS = bytecode(&d.ps);
    copy.DS = D3D12_SHADER_BYTECODE::default();
    copy.HS = D3D12_SHADER_BYTECODE::default();
    copy.GS = D3D12_SHADER_BYTECODE::default();
    copy.StreamOutput = std::mem::zeroed();
    copy.InputLayout = D3D12_INPUT_LAYOUT_DESC::default();
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    pc_topology_type(&mut copy);
    let hr2 = finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv);
    if hr2 >= 0 {
        note_fallback_pso(ppv, false);
    }
    note_fallback("graphics PSO", hr, hr2 >= 0);
    if hr2 >= 0 {
        hr2
    } else {
        hr
    }
}

unsafe fn note_translated_compute(hr: HRESULT, ppv: *mut *mut c_void) {
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        TRANSLATED_COMPUTE.lock().unwrap().get_or_insert_with(HashSet::new).insert(*ppv as usize);
    }
}

unsafe extern "system" fn dev_create_compute_pso(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    super::null::capture_compute_desc(desc as *const u8);
    let f: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreateComputePipelineState")));
    let (mut console, missed) = if super::pso_async::enabled() { attempt(|| translated_compute_pso(this, f, desc, riid, ppv)) } else { (translated_compute_pso(this, f, desc, riid, ppv), false) };
    if missed {
        if let Some(hr) = own_compute(desc).and_then(|o| go_background(this, f, desc, riid, ppv, true, o, standin_compute, build_compute)) {
            // a console program the worker is translating (its root signature comes with it);
            // the real PSO registers itself in TRANSLATED_COMPUTE once build_compute succeeds
            // (if build_compute fails, the stand-in stays unregistered so Dispatch /
            // ExecuteIndirect never bind XCL's ABI root signature onto it)
            LAST_COMPUTE_TRANSLATED.with(|c| c.set(true));
            LAST_COMPUTE_RS.with(|c| c.set(0));
            return hr;
        }
        console = translated_compute_pso(this, f, desc, riid, ppv);
    }
    LAST_COMPUTE_TRANSLATED.with(|c| c.set(matches!(console, Some(Ok(hr)) if hr >= 0)));
    if let Some(Ok(hr)) = console {
        return hr;
    }
    // a console shader the recompiler could not take must not reach the driver: AMD's shader
    // compiler crashes on the stripped DXIL (NOBC bitcode) instead of rejecting it
    let hr = if console.is_some() { E_INVALIDARG } else { finish_pso(this, f, desc, riid, ppv) };
    if hr >= 0 || !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_COMPUTE_PIPELINE_STATE_DESC>()) {
        return hr;
    }
    let mut copy: D3D12_COMPUTE_PIPELINE_STATE_DESC = std::ptr::read(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC);
    copy.CS = bytecode(&dummy().cs);
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    let hr2 = finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv);
    if hr2 >= 0 {
        note_fallback_pso(ppv, true);
    }
    note_fallback("compute PSO", hr, hr2 >= 0);
    if hr2 >= 0 {
        hr2
    } else {
        hr
    }
}

// ---------------------------------------------------------------------------------------
// console geometry stages in two passes (MS / NGG, legacy GS): see `pso::TwoPass`
// ---------------------------------------------------------------------------------------

/// What XCL keeps for a mesh pipeline built from console MS / GS code: the title holds the
/// mesh pipeline state (pass-through MS + PS); the draw first runs `compute` (the console
/// program, one record per thread group into `res`), then the mesh pipeline over the records.
pub struct TwoPassPso {
    /// compute pipeline state, owned here, and its root signature (static samplers)
    pub compute: usize,
    pub compute_rs: usize,
    /// root signature of the mesh pipeline (the title's PSO; its PS's static samplers)
    pub mesh_rs: usize,
    pub record: crate::gpu::recomp::MsInterface,
    /// DispatchMesh groups per record (see `pso::TwoPass`)
    pub mesh_groups_per_record: u32,
    /// "MS" or "GS"
    pub kind: &'static str,
}

impl Drop for TwoPassPso {
    fn drop(&mut self) {
        // the compute pipeline state is XCL's (the root signatures are cached or the title's)
        super::pso_async::release(self.compute);
    }
}

static TWO_PASS: Mutex<Option<HashMap<usize, std::sync::Arc<TwoPassPso>>>> = Mutex::new(None);

/// The compute pass of a pipeline state XCL built from console MS / GS code.
pub fn two_pass_of(pso: usize) -> Option<std::sync::Arc<TwoPassPso>> {
    let pso = super::pso_async::resolve(pso);
    TWO_PASS.lock().unwrap().as_ref()?.get(&pso).cloned()
}

pub fn two_pass_count() -> usize {
    TWO_PASS.lock().unwrap().as_ref().map_or(0, |m| m.len())
}

/// A pipeline state stream being written: subobjects aligned as D3D12 expects
/// (type, payload at 4 or 8, size rounded to 8).
#[derive(Default)]
struct StreamOut(Vec<u8>);

impl StreamOut {
    fn raw(&mut self, ty: u32, payload: &[u8], align8: bool) {
        let at = self.0.len();
        self.0.extend_from_slice(&ty.to_le_bytes());
        self.0.resize(at + if align8 { 8 } else { 4 }, 0);
        self.0.extend_from_slice(payload);
        let end = (self.0.len() + 7) & !7;
        self.0.resize(end, 0);
    }
    fn put<T>(&mut self, ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, v: &T) {
        let b = unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) };
        self.raw(ty.0 as u32, b, std::mem::align_of::<T>() == 8);
    }
    fn shader(&mut self, ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, code: &[u8]) {
        self.put(ty, &D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr() as *const c_void, BytecodeLength: code.len() });
    }
}

/// The subobjects of a stream: (type, payload).
fn stream_subobjects(buf: &[u8]) -> Option<Vec<(u32, &[u8])>> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 8 <= buf.len() {
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
        let (psize, palign) = super::null::subobject_payload(ty)?;
        let poff = if palign == 8 { 8 } else { 4 };
        out.push((ty, buf.get(off + poff..off + poff + psize)?));
        off += (poff + psize + 7) & !7;
    }
    Some(out)
}

/// The stream's subobjects up to the first of a type XCL does not know (logged): a console
/// shader in front of it must still be found.
fn known_subobjects(buf: &[u8]) -> Vec<(u32, &[u8])> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 8 <= buf.len() {
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let Some((psize, palign)) = super::null::subobject_payload(ty) else {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: pipeline stream: unknown subobject type {ty} at {off:#x} of {:#x} - the rest is not read", buf.len());
            }
            break;
        };
        let poff = if palign == 8 { 8 } else { 4 };
        let Some(p) = buf.get(off + poff..off + poff + psize) else { break };
        out.push((ty, p));
        off += (poff + psize + 7) & !7;
    }
    out
}

unsafe fn payload_shader<'a>(p: &[u8]) -> Option<&'a [u8]> {
    let b = D3D12_SHADER_BYTECODE { pShaderBytecode: u64::from_le_bytes(p[0..8].try_into().ok()?) as usize as *const c_void, BytecodeLength: u64::from_le_bytes(p[8..16].try_into().ok()?) as usize };
    shader_bytes(&b)
}

/// The console PS of a two-pass pipeline (a PC PS passes as it is).
/// The PS of a two-pass pipeline (DXIL, static samplers – a PC PS passes as it is).
fn two_pass_ps(ps: Option<&[u8]>, split_wave64: bool) -> Result<(Option<Vec<u8>>, Vec<crate::gpu::recomp::pso::StaticSampler>), String> {
    use crate::gpu::recomp::pso::{console_to_dxil_for, is_console, Stage};
    match ps {
        Some(p) if is_console(p) => console_to_dxil_for(p, Stage::Pixel, 0, split_wave64).map(|c| (Some(c.dxil), c.samplers)).map_err(|e| format!("PS: {e}")),
        Some(p) => Ok((Some(p.to_vec()), Vec::new())),
        None => Ok((None, Vec::new())),
    }
}

/// Create the mesh pipeline (`stream`, RS and shaders already in it) and the compute pass;
/// the title gets the mesh pipeline state.
#[allow(clippy::too_many_arguments)]
unsafe fn finish_two_pass(this: *mut c_void, stream: &StreamOut, tp: crate::gpu::recomp::pso::TwoPass, mesh_rs: *mut c_void, kind: &'static str, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let Some(rs) = abi_rs_for(this, &tp.samplers) else { return E_INVALIDARG };
    let fs: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreatePipelineState")));
    let desc: [usize; 2] = [stream.0.len(), stream.0.as_ptr() as usize];
    let hr = finish_pso(this, fs, desc.as_ptr() as *const c_void, riid, ppv);
    if hr < 0 {
        note_translation_error(format!("the driver rejected the mesh pipeline from the console {kind} ({hr:#x})"));
        return E_INVALIDARG;
    }
    let fc: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreateComputePipelineState")));
    let mut cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC::default();
    cdesc.pRootSignature = std::mem::transmute::<*mut c_void, std::mem::ManuallyDrop<Option<ID3D12RootSignature>>>(rs);
    cdesc.CS = bytecode(&tp.cs);
    let iid = pc_iid(Kind::PipelineState);
    let mut compute: *mut c_void = std::ptr::null_mut();
    let hc = fc(this, &cdesc as *const _ as *const c_void, &iid, &mut compute);
    if hc < 0 || compute.is_null() {
        note_translation_error(format!("the driver rejected the compute pass of the console {kind} ({hc:#x})"));
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(*ppv as *const *const usize)).add(2));
        release(*ppv);
        *ppv = std::ptr::null_mut();
        return E_INVALIDARG;
    }
    note_pso_rs(*ppv, mesh_rs);
    if super::list_x::trace_gpu_stall() {
        crate::xlog_info!("D3D12.X: stall capture PSO {:p}: {kind} shader DXIL {:016x}", *ppv, crate::gpu::shader::fnv64(&tp.cs));
    }
    TWO_PASS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, std::sync::Arc::new(TwoPassPso { compute: compute as usize, compute_rs: rs as usize, mesh_rs: mesh_rs as usize, record: tp.record, mesh_groups_per_record: tp.mesh_groups_per_record, kind }));
    let n = TRANSLATED_PSO.fetch_add(1, Ordering::Relaxed);
    if n < 5 || n % 1000 == 0 {
        crate::xlog_info!("D3D12.X: pipeline from the console {kind} in two passes (compute {} B + mesh {} B DXIL)", tp.cs.len(), tp.ms.len());
    }
    hr
}

/// The mesh and amplification shaders of a stream, as XCL translates them: a console MS
/// container in the AS slot with no MS subobject (a retail game's minimap pipelines) is the
/// mesh shader it says it is. It used to be refused – translated, the title rendered nothing
/// from then on, which was the translated mesh shaders failing their output budget (ms_6_6),
/// not the slot. With the chunk budget fixed they translate and the title keeps rendering.
/// Returns (MS to translate, AS left): the moved shader is not an AS any more.
fn mesh_shader_slots<'a>(ms_slot: Option<&'a [u8]>, as_slot: Option<&'a [u8]>) -> (Option<&'a [u8]>, Option<&'a [u8]>) {
    use crate::gpu::recomp::pso::is_console;
    match (ms_slot, as_slot) {
        (None, Some(a)) if is_console(a) && crate::gpu::xbox::parse(a).is_some_and(|sh| sh.stage == "MS") => {
            crate::xlog_info!("D3D12.X: mesh pipeline with its MS {:016x} in the AS slot – translated as MS", crate::gpu::shader::fnv64(a));
            (Some(a), None)
        }
        (ms, a) => (ms, a),
    }
}

/// `XCL_MS_IN_AS_SLOT=0`: a console MS container alone in the AS slot is refused (E_INVALIDARG,
/// `translated_mesh_stream`), as before upstream 5bff7bd, for a run that compares the two;
/// otherwise (unset, or anything but "0") it is translated as the mesh shader it is
/// (`mesh_shader_slots`). Read once.
fn ms_in_as_slot_translated() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| ms_in_as_slot_switch(std::env::var("XCL_MS_IN_AS_SLOT").ok().as_deref()))
}

/// `XCL_MS_IN_AS_SLOT`'s value → whether such a shader is translated: on unless "0".
fn ms_in_as_slot_switch(v: Option<&str>) -> bool {
    v.map_or(true, |v| v.trim() != "0")
}

#[cfg(test)]
mod mesh_slot_tests {
    use super::{console_ms_in_as_slot, fallback_stream, mesh_shader_slots};
    use crate::gpu::xbox::tests::{sample, fssm, CODE};

    /// A stream subobject: its type, then the payload at 4 (align 4) or 8 (align 8).
    fn sub(ty: u32, payload: &[u8]) -> Vec<u8> {
        let (_, palign) = super::super::null::subobject_payload(ty).unwrap();
        let poff = if palign == 8 { 8 } else { 4 };
        let mut b = vec![0u8; (poff + payload.len() + 7) & !7];
        b[..4].copy_from_slice(&ty.to_le_bytes());
        b[poff..poff + payload.len()].copy_from_slice(payload);
        b
    }

    fn bytecode(s: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(s.as_ptr() as u64).to_le_bytes());
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b
    }

    /// The stream the retail title's AS-slot MS pipelines have: a console MS container in the
    /// AS subobject, no MS subobject, a PS and the graphics state (`mesh_shader_slots` moves it).
    fn as_slot_ms_stream(ms: &[u8], ps: &[u8]) -> Vec<u8> {
        let mut s = sub(0, &0u64.to_le_bytes()); // ROOT_SIGNATURE: null
        s.extend_from_slice(&sub(24, &bytecode(ms)));
        s.extend_from_slice(&sub(2, &bytecode(ps)));
        s.extend_from_slice(&sub(8, &vec![0u8; 328])); // BLEND
        s.extend_from_slice(&sub(9, &u32::MAX.to_le_bytes())); // SAMPLE_MASK
        s.extend_from_slice(&sub(10, &vec![0u8; 44])); // RASTERIZER
        s.extend_from_slice(&sub(11, &vec![0u8; 52])); // DEPTH_STENCIL
        s.extend_from_slice(&sub(15, &vec![0u8; 36])); // RENDER_TARGET_FORMATS
        s.extend_from_slice(&sub(17, &[1, 0, 0, 0, 0, 0, 0, 0])); // SAMPLE_DESC
        s
    }

    /// The stand-in for a console MS alone in the AS slot is a mesh pipeline: the subobject is
    /// retyped to MS with the dummy MS (as `translated_mesh_stream` reads the title's stream),
    /// the PS is the dummy PS. Left an empty AS and a PS, the stream had neither an MS nor a VS
    /// and the driver refused it (E_INVALIDARG, NishantParajuli's and Chrysana's runs).
    #[test]
    fn the_stand_in_of_a_moved_ms_is_a_mesh_pipeline() {
        let ms = sample(13, &[fssm(&CODE, &[(8, 13)])]);
        let ps = b"DXBC-a-pixel-shader".to_vec();
        let stream = as_slot_ms_stream(&ms, &ps);
        let desc = [stream.len(), stream.as_ptr() as usize];
        let subs = super::stream_subobjects(&stream).unwrap();
        assert!(unsafe { console_ms_in_as_slot(&subs) });
        let (buf, _) = unsafe { fallback_stream(desc.as_ptr() as *const u8) }.expect("a stand-in stream");
        let out = super::stream_subobjects(&buf).unwrap();
        assert!(!out.iter().any(|s| s.0 == 24), "no AS subobject left");
        let m = out.iter().find(|s| s.0 == 25).expect("an MS subobject");
        let dm = super::dummy_mesh().expect("DXC for the stand-in shaders");
        let got = unsafe { super::payload_shader(m.1) }.unwrap();
        assert_eq!(got, dm.0.as_slice(), "the dummy MS");
        let p = out.iter().find(|s| s.0 == 2).unwrap();
        assert_eq!(unsafe { super::payload_shader(p.1) }.unwrap(), dm.1.as_slice(), "the dummy PS");
        // a real AS with no MS is not moved, and its stand-in keeps the AS slot empty
        let as_ = sample(14, &[fssm(&CODE, &[(8, 14)])]);
        let stream = as_slot_ms_stream(&as_, &ps);
        let desc = [stream.len(), stream.as_ptr() as usize];
        assert!(!unsafe { console_ms_in_as_slot(&super::stream_subobjects(&stream).unwrap()) });
        let (buf, _) = unsafe { fallback_stream(desc.as_ptr() as *const u8) }.unwrap();
        let out = super::stream_subobjects(&buf).unwrap();
        assert!(out.iter().any(|s| s.0 == 24) && !out.iter().any(|s| s.0 == 25));
    }

    /// A console MS container alone in the AS slot becomes the MS; a real AS (console or PC),
    /// an MS already present, or a PC shader in the AS slot are left as they are.
    #[test]
    fn a_console_ms_in_the_as_slot_is_the_mesh_shader() {
        let ms = sample(13, &[fssm(&CODE, &[(8, 13)])]);
        let as_ = sample(14, &[fssm(&CODE, &[(8, 14)])]);
        let pc = b"DXBC-not-a-console-container".to_vec();
        // MS in the AS slot, no MS: moved, and not an AS any more
        let (m, a) = mesh_shader_slots(None, Some(&ms));
        assert!(m.is_some_and(|m| std::ptr::eq(m, ms.as_slice())) && a.is_none());
        // an MS present: both slots untouched, whatever the AS holds
        let (m, a) = mesh_shader_slots(Some(&ms), Some(&as_));
        assert!(m.is_some_and(|m| std::ptr::eq(m, ms.as_slice())) && a.is_some_and(|a| std::ptr::eq(a, as_.as_slice())));
        // a console AS (not an MS) stays in the AS slot
        let (m, a) = mesh_shader_slots(None, Some(&as_));
        assert!(m.is_none() && a.is_some_and(|a| std::ptr::eq(a, as_.as_slice())));
        // a PC shader in the AS slot stays too
        let (m, a) = mesh_shader_slots(None, Some(&pc));
        assert!(m.is_none() && a.is_some());
        // nothing: nothing
        assert!(mesh_shader_slots(None, None) == (None, None));
    }

    /// `XCL_MS_IN_AS_SLOT`: such a shader is translated unless the switch is "0", which refuses
    /// its pipeline as before upstream 5bff7bd (for a run that compares the two).
    #[test]
    fn the_ms_in_as_slot_switch_is_on_unless_0() {
        assert!(super::ms_in_as_slot_switch(None) && super::ms_in_as_slot_switch(Some("1")) && super::ms_in_as_slot_switch(Some("")));
        assert!(!super::ms_in_as_slot_switch(Some("0")) && !super::ms_in_as_slot_switch(Some(" 0\n")));
    }
}

/// CreatePipelineState with a console MS: Some(hr) when it was a console mesh pipeline
/// (translated, or E_INVALIDARG – console bytecode must not reach the driver).
unsafe fn translated_mesh_stream(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    use crate::gpu::recomp::pso::{console_mesh, is_console};
    if !crate::gpu::shader::readable(desc as usize, 16) {
        return None;
    }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return None;
    }
    let subs = stream_subobjects(std::slice::from_raw_parts(base as *const u8, size))?;
    let as_slot = subs.iter().find(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0 as u32).and_then(|s| payload_shader(s.1));
    let ms_slot = subs.iter().find(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32).and_then(|s| payload_shader(s.1));
    // `XCL_MS_IN_AS_SLOT=0`: refused, as before upstream 5bff7bd (`ms_in_as_slot_translated`)
    if !ms_in_as_slot_translated() && console_ms_in_as_slot(&subs) {
        if let Some(a) = as_slot {
            note_translation_error(format!("mesh pipeline with its MS {:016x} in the AS slot – refused (XCL_MS_IN_AS_SLOT=0)", crate::gpu::shader::fnv64(a)));
            return Some(E_INVALIDARG);
        }
    }
    let (ms, as_slot) = mesh_shader_slots(ms_slot, as_slot);
    let Some(ms) = ms else { return None };
    if !is_console(ms) {
        return None;
    }
    if let Some(a) = as_slot {
        let types: Vec<u32> = subs.iter().map(|s| s.0).collect();
        note_translation_error(format!(
            "mesh pipeline with AS {:016x} (MS {:016x}) – not supported yet; subobjects {types:?}",
            crate::gpu::shader::fnv64(a),
            crate::gpu::shader::fnv64(ms)
        ));
        return Some(E_INVALIDARG);
    }
    let ps = subs.iter().find(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32).and_then(|s| payload_shader(s.1));
    // (the build's times, `note_pipeline_build`)
    let (started, ps_hash) = (std::time::Instant::now(), ps.map_or(0, crate::gpu::shader::fnv64));
    let (tp, (ps, ps_samplers)) = match (console_mesh(ms, ps, wave32_only(this)), two_pass_ps(ps, graphics_wave32(this))) {
        (Ok(tp), Ok(ps)) => (tp, ps),
        (Err(e), _) => {
            note_translation_error(format!("MS: {e}"));
            return Some(E_INVALIDARG);
        }
        (_, Err(e)) => {
            note_translation_error(e);
            return Some(E_INVALIDARG);
        }
    };
    let translating = started.elapsed();
    if refusal("MS", crate::gpu::shader::fnv64(ms), Some(tp.cs.len().max(tp.ms.len()))).is_some() {
        let _ = crate::gpu::recomp::dxc::defer();
        return Some(E_REFUSED);
    }
    let Some(rs) = abi_rs_for(this, &ps_samplers) else { return Some(E_INVALIDARG) };
    // the title's state (blend, rasteriser, depth, formats …) with XCL's RS and shaders
    let mut out = StreamOut::default();
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &rs);
    out.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &tp.ms);
    if let Some(p) = &ps {
        out.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, p);
    }
    for (ty, payload) in &subs {
        let skip = [0, 2, 19, 24, 25].contains(ty); // RS, PS, cached PSO, AS, MS
        if !skip {
            let (_, palign) = super::null::subobject_payload(*ty).unwrap_or((0, 4));
            // RENDER_TARGET_FORMATS, DEPTH_STENCIL_FORMAT: the console's formats as the PC's
            if (*ty == 15 && payload.len() >= 32) || (*ty == 16 && payload.len() >= 4) {
                let mut p = payload.to_vec();
                for k in 0..if *ty == 15 { 8 } else { 1 } {
                    let f = super::device_x::pc_target_format(u32::from_le_bytes(p[4 * k..4 * k + 4].try_into().unwrap()));
                    p[4 * k..4 * k + 4].copy_from_slice(&f.to_le_bytes());
                }
                out.raw(*ty, &p, palign == 8);
                continue;
            }
            out.raw(*ty, payload, palign == 8);
        }
    }
    let dxil = tp.cs.len() + tp.ms.len() + ps.as_ref().map_or(0, Vec::len);
    let driving = std::time::Instant::now();
    let hr = finish_two_pass(this, &out, tp, rs, "MS", riid, ppv);
    if hr >= 0 {
        // (checked only by compiling, as the graphics build's: no suite test builds one)
        note_pipeline_build("mesh", [("ms", crate::gpu::shader::fnv64(ms)), ("ps", ps_hash)], dxil, started, translating, driving.elapsed());
    }
    Some(hr)
}

/// A graphics PSO with a console VS + GS: the GS pipeline in two passes, as a mesh pipeline
/// with the description's state.
unsafe fn translated_gs_pso(this: *mut c_void, d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, vs: &[u8], gs: &[u8], riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    // (the build's times, `note_pipeline_build`)
    let started = std::time::Instant::now();
    let (tp, (ps, ps_samplers)) = match (
        crate::gpu::recomp::pso::console_geometry(vs, gs, shader_bytes(&d.PS), wave32_only(this)),
        two_pass_ps(shader_bytes(&d.PS), graphics_wave32(this)),
    ) {
        (Ok(tp), Ok(ps)) => (tp, ps),
        (Err(e), _) => {
            // what the containers hold: each FSSM's hardware stages and its programs
            let describe = |blob: &[u8]| -> String {
                crate::gpu::xbox::parse(blob).map_or("not a console container".into(), |sh| {
                    sh.fssm
                        .iter()
                        .map(|f| {
                            format!(
                                "[{} | {} programs {:?}, version {:#x}, {} B, code {:?} (from header {}), error {:?}]",
                                f.stages.iter().map(|x| x.label()).collect::<Vec<_>>().join(", "),
                                f.programs.len(),
                                f.programs.iter().map(|p| p.len).collect::<Vec<_>>(),
                                f.version,
                                f.data.len(),
                                f.code,
                                f.code_from_header,
                                f.error
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                })
            };
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: VS+GS pipeline not translated ({e}); VS {}; GS {}", describe(vs), describe(gs));
                if let Ok(dir) = std::env::var("XCL_DUMP_GS") {
                    let k = N.load(Ordering::Relaxed);
                    let _ = std::fs::write(format!("{dir}/vs{k}.bin"), vs);
                    let _ = std::fs::write(format!("{dir}/gs{k}.bin"), gs);
                }
            }
            note_translation_error(format!("VS+GS: {e}"));
            return E_INVALIDARG;
        }
        (_, Err(e)) => {
            note_translation_error(e);
            return E_INVALIDARG;
        }
    };
    let translating = started.elapsed();
    if refusal("GS", crate::gpu::shader::fnv64(gs), Some(tp.cs.len().max(tp.ms.len()))).is_some() {
        let _ = crate::gpu::recomp::dxc::defer();
        return E_REFUSED;
    }
    let Some(rs) = abi_rs_for(this, &ps_samplers) else { return E_INVALIDARG };
    let mut out = StreamOut::default();
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &rs);
    out.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &tp.ms);
    if let Some(p) = &ps {
        out.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, p);
    }
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, &d.BlendState);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &d.SampleMask);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, &d.RasterizerState);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, &d.DepthStencilState);
    let mut rt = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: d.NumRenderTargets, ..Default::default() };
    rt.RTFormats = d.RTVFormats;
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &d.DSVFormat);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, &d.SampleDesc);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK, &d.NodeMask);
    if d.Flags.0 != 0 {
        out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, &d.Flags);
    }
    let dxil = tp.cs.len() + tp.ms.len() + ps.as_ref().map_or(0, Vec::len);
    let driving = std::time::Instant::now();
    let hr = finish_two_pass(this, &out, tp, rs, "GS", riid, ppv);
    if hr >= 0 {
        // (checked only by compiling, as the graphics build's: no suite test builds one)
        note_pipeline_build("VS+GS", [("vs", crate::gpu::shader::fnv64(vs)), ("gs", crate::gpu::shader::fnv64(gs))], dxil, started, translating, driving.elapsed());
    }
    hr
}

/// A console MS container in the stream's AS subobject and no MS subobject (`mesh_shader_slots`).
unsafe fn console_ms_in_as_slot(subs: &[(u32, &[u8])]) -> bool {
    let shader = |ty: i32| subs.iter().find(|s| s.0 == ty as u32).and_then(|s| payload_shader(s.1));
    shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0).is_none()
        && shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0).is_some_and(|a| crate::gpu::recomp::pso::is_console(a) && crate::gpu::xbox::parse(a).is_some_and(|sh| sh.stage == "MS"))
}

/// Rewrite a pipeline state stream with stand-in shaders. None if not possible.
unsafe fn fallback_stream(desc: *const u8) -> Option<(Vec<u8>, [usize; 2])> {
    let size = *(desc as *const usize);
    let base = *(desc.add(8) as *const usize);
    if !crate::gpu::shader::readable(base, size) {
        return None;
    }
    let mut buf = std::slice::from_raw_parts(base as *const u8, size).to_vec();
    let d = dummy();
    // A console MS alone in the AS slot is the stream's mesh shader (`mesh_shader_slots`), so its
    // stand-in is a mesh pipeline too, with the dummy MS in that subobject as an MS. Left an AS
    // without a shader, the stream had a PS and neither an MS nor a VS: the driver refused it
    // (E_INVALIDARG) and every such pipeline was built in the title's call (NishantParajuli).
    let ms_in_as = stream_subobjects(&buf).is_some_and(|subs| console_ms_in_as_slot(&subs));
    let mesh = ms_in_as || stream_subobjects(&buf).is_some_and(|subs| subs.iter().any(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32));
    let dm = if mesh { Some(dummy_mesh()?) } else { None };
    let mut off = 0usize;
    while off + 8 <= size {
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
        let (psize, palign) = super::null::subobject_payload(ty)?;
        let poff = if palign == 8 { 8 } else { 4 };
        let at = off + poff;
        let put = |buf: &mut Vec<u8>, b: &[u8]| {
            // no shader: a null pointer – an empty slice's is dangling (0x1), which the driver
            // refused (a retail game's mesh stand-ins, E_INVALIDARG)
            let ptr = if b.is_empty() { 0 } else { b.as_ptr() as u64 };
            buf[at..at + 8].copy_from_slice(&ptr.to_le_bytes());
            buf[at + 8..at + 16].copy_from_slice(&(b.len() as u64).to_le_bytes());
        };
        match ty {
            1 => put(&mut buf, &d.vs),
            2 => put(&mut buf, dm.map_or(&d.ps[..], |m| &m.1[..])),
            6 => put(&mut buf, &d.cs),
            24 if ms_in_as => {
                buf[off..off + 4].copy_from_slice(&(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32).to_le_bytes());
                put(&mut buf, &dm?.0)
            }
            3 | 4 | 5 | 24 => put(&mut buf, &[]),
            25 => put(&mut buf, &dm?.0),
            12 | 19 => buf[at..at + 16].fill(0), // input layout, cached PSO
            7 => buf[at..at + 32].fill(0),        // stream output
            _ => {}
        }
        off += (poff + psize + 7) & !7;
    }
    Some((buf, [size, 0]))
}

/// The console's pipeline topology type of rect lists (draws of topology 17, `list_x::RECT_LIST`).
const RECT_LIST_TYPE: i32 = 19;

/// `create(copy)`, and once more without the generated rect list GS (`rect_gs`) when the driver
/// refuses the pipeline with it: each rect is then drawn as the triangle of its three vertices,
/// as without the GS, rather than not at all (the untranslated fallback's dummy shaders).
fn retry_without_rect_gs(copy: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC, rect_gs: bool, mut create: impl FnMut(&D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> HRESULT) -> HRESULT {
    let hr = create(copy);
    if hr >= 0 || !rect_gs {
        return hr;
    }
    note_translation_error(format!("the driver rejected the PSO with the rect list GS ({hr:#x}): rect list drawn as triangles"));
    copy.GS = D3D12_SHADER_BYTECODE::default();
    create(copy)
}

/// What an untranslated pipeline from a stream is made from: a rect list's (type 19, which
/// `stream_pipeline` keeps for `translated_graphics_pso`) with the PC's topology type, as the
/// stream path made it before; None: `desc` as it is.
unsafe fn untranslated_stream_desc(desc: *const c_void, stream: bool) -> Option<D3D12_GRAPHICS_PIPELINE_STATE_DESC> {
    if !stream || !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>()) {
        return None;
    }
    let mut g = std::ptr::read(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    if g.PrimitiveTopologyType.0 != RECT_LIST_TYPE {
        return None;
    }
    pc_topology_type(&mut g);
    Some(g)
}

/// Whether rect list pipelines get the generated geometry shader: `XCL_RECT_LIST_GS=1` / `0`,
/// else everywhere but on a native host (Apple's D3DMetal). Metal has no geometry stage – the
/// host emulates one – and a pipeline it cannot make is not always an error code there. Without
/// the GS a rect's fourth corner is made on the CPU (`bind::draw_rects`), which is what ran there.
fn rect_list_gs_allowed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !crate::util::mac_host() || *ON.get_or_init(|| match std::env::var("XCL_RECT_LIST_GS") {
        Ok(v) => v.trim() != "0",
        Err(_) => !crate::gpu::shader::NATIVE_HOST_MEMORY.load(Ordering::Relaxed),
    })
}

/// The GS that completes a rect list's rects behind the console VS `vs` and the PS `ps`; refused
/// for a PS that is not a console one (its inputs' modes are not known).
fn rect_list_gs(vs: &[u8], ps: Option<&[u8]>) -> Result<Vec<u8>, String> {
    use crate::gpu::recomp::pso;
    if ps.is_some_and(|p| !pso::is_console(p)) {
        return Err("a PC pixel shader".into());
    }
    pso::rect_list_gs(vs)
}

/// A topology type the PC has: the console's for rect lists (19, with draws of topology 17 –
/// `list_x::RECT_LIST`) is TRIANGLE, as those draws become triangle lists (the rects' fourth
/// corners come from `pso::rect_list_gs`, added by `translated_graphics_pso`); UNDEFINED (a stream
/// without one) is TRIANGLE, or PATCH with a hull shader – the PC refuses both with a VS.
fn pc_topology_type(g: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC) {
    // (and the console's D16S8 depth format the PC's: `device_x::pc_view_format`)
    g.DSVFormat = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::device_x::pc_view_format(g.DSVFormat.0 as u32) as i32);
    for f in g.RTVFormats.iter_mut() {
        *f = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::device_x::pc_target_format(f.0 as u32) as i32);
    }
    if !(1..=4).contains(&g.PrimitiveTopologyType.0) {
        g.PrimitiveTopologyType = if g.HS.pShaderBytecode.is_null() { D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE } else { D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH };
    }
}

enum StreamPipeline {
    Graphics(Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>),
    Compute(Box<D3D12_COMPUTE_PIPELINE_STATE_DESC>),
    /// neither with console shaders (or not readable)
    Unknown,
}

/// A pipeline stream with a console VS (+ PS / GS) or CS as the plain pipeline desc, which is
/// translated like any other (`dev_create_graphics_pso`). The stream itself must not reach the
/// driver: AMD's shader compiler fails on the console's stripped DXIL and takes the device with
/// it (0x887A0020 at the retail game's first graphics pipeline). Depth bounds, view instancing and the
/// float depth bias' fraction have no place in the plain desc.
unsafe fn stream_pipeline(desc: *const c_void) -> StreamPipeline {
    use crate::gpu::recomp::pso::is_console;
    if !crate::gpu::shader::readable(desc as usize, 16) {
        return StreamPipeline::Unknown;
    }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return StreamPipeline::Unknown;
    }
    let subs = known_subobjects(std::slice::from_raw_parts(base as *const u8, size));
    let console = |ty: u32| subs.iter().find(|s| s.0 == ty).and_then(|s| payload_shader(s.1)).is_some_and(is_console);
    if console(6) {
        let mut c: D3D12_COMPUTE_PIPELINE_STATE_DESC = std::mem::zeroed();
        for (ty, p) in &subs {
            match ty {
                0 => put(&mut c.pRootSignature, p),
                6 => put(&mut c.CS, p),
                18 => put(&mut c.NodeMask, p),
                _ => {}
            }
        }
        return StreamPipeline::Compute(Box::new(c));
    }
    if !console(1) {
        return StreamPipeline::Unknown;
    }
    let mut g: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::mem::zeroed();
    // what a stream leaves out has the PC's defaults
    g.SampleMask = u32::MAX;
    g.SampleDesc.Count = 1;
    g.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    g.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
    g.RasterizerState.DepthClipEnable = true.into();
    for rt in &mut g.BlendState.RenderTarget {
        rt.SrcBlend = D3D12_BLEND_ONE;
        rt.DestBlend = D3D12_BLEND_ZERO;
        rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ONE;
        rt.DestBlendAlpha = D3D12_BLEND_ZERO;
        rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.RenderTargetWriteMask = 15;
    }
    let keep = D3D12_DEPTH_STENCILOP_DESC { StencilFailOp: D3D12_STENCIL_OP_KEEP, StencilDepthFailOp: D3D12_STENCIL_OP_KEEP, StencilPassOp: D3D12_STENCIL_OP_KEEP, StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS };
    g.DepthStencilState = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: true.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
        DepthFunc: D3D12_COMPARISON_FUNC_LESS,
        StencilEnable: false.into(),
        StencilReadMask: 0xFF,
        StencilWriteMask: 0xFF,
        FrontFace: keep,
        BackFace: keep,
    };
    for (ty, p) in &subs {
        match ty {
            0 => put(&mut g.pRootSignature, p),
            1 => put(&mut g.VS, p),
            2 => put(&mut g.PS, p),
            3 => put(&mut g.DS, p),
            4 => put(&mut g.HS, p),
            5 => put(&mut g.GS, p),
            7 => put(&mut g.StreamOutput, p),
            8 => put(&mut g.BlendState, p),
            9 => put(&mut g.SampleMask, p),
            10 => put(&mut g.RasterizerState, p),
            // DEPTH_STENCIL; DEPTH_STENCIL1 is that and the depth bounds test
            11 | 21 => put(&mut g.DepthStencilState, p),
            12 => put(&mut g.InputLayout, p),
            13 => put(&mut g.IBStripCutValue, p),
            14 => put(&mut g.PrimitiveTopologyType, p),
            15 => {
                let mut rt: D3D12_RT_FORMAT_ARRAY = std::mem::zeroed();
                put(&mut rt, p);
                g.RTVFormats = rt.RTFormats;
                g.NumRenderTargets = rt.NumRenderTargets;
            }
            16 => put(&mut g.DSVFormat, p),
            17 => put(&mut g.SampleDesc, p),
            18 => put(&mut g.NodeMask, p),
            20 => put(&mut g.Flags, p),
            26 => {
                let mut d: D3D12_DEPTH_STENCIL_DESC2 = std::mem::zeroed();
                put(&mut d, p);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC1| D3D12_DEPTH_STENCILOP_DESC { StencilFailOp: f.StencilFailOp, StencilDepthFailOp: f.StencilDepthFailOp, StencilPassOp: f.StencilPassOp, StencilFunc: f.StencilFunc };
                g.DepthStencilState = D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: d.DepthEnable,
                    DepthWriteMask: d.DepthWriteMask,
                    DepthFunc: d.DepthFunc,
                    StencilEnable: d.StencilEnable,
                    StencilReadMask: d.FrontFace.StencilReadMask,
                    StencilWriteMask: d.FrontFace.StencilWriteMask,
                    FrontFace: face(&d.FrontFace),
                    BackFace: face(&d.BackFace),
                };
            }
            27 | 28 => {
                // RASTERIZER1 / 2: fill, cull, winding, depth bias (float), clamp, slope, depth clip
                let mut d: D3D12_RASTERIZER_DESC1 = std::mem::zeroed();
                put(&mut d, p);
                g.RasterizerState = D3D12_RASTERIZER_DESC {
                    FillMode: d.FillMode,
                    CullMode: d.CullMode,
                    FrontCounterClockwise: d.FrontCounterClockwise,
                    DepthBias: d.DepthBias as i32,
                    DepthBiasClamp: d.DepthBiasClamp,
                    SlopeScaledDepthBias: d.SlopeScaledDepthBias,
                    DepthClipEnable: d.DepthClipEnable,
                    ..Default::default()
                };
            }
            _ => {}
        }
    }
    // a rect list stays one for translated_graphics_pso, which gives it its GS (untranslated, it
    // becomes the PC's in graphics_pso)
    if g.PrimitiveTopologyType.0 != RECT_LIST_TYPE {
        pc_topology_type(&mut g);
    }
    StreamPipeline::Graphics(Box::new(g))
}

/// The bytes of a stream payload as a desc field (no references counted: the desc only borrows).
unsafe fn put<T>(to: &mut T, from: &[u8]) {
    let n = std::mem::size_of::<T>().min(from.len());
    std::ptr::copy_nonoverlapping(from.as_ptr(), to as *mut T as *mut u8, n);
}

pub(super) unsafe extern "system" fn dev_create_pipeline_state(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    super::null::capture_stream_desc(desc as *const u8);
    let f: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreatePipelineState")));
    let (translated, missed) = if super::pso_async::enabled() { attempt(|| translated_mesh_stream(this, desc, riid, ppv)) } else { (translated_mesh_stream(this, desc, riid, ppv), false) };
    let translated = if missed {
        if let Some(hr) = own_stream(desc).and_then(|o| go_background(this, f, desc, riid, ppv, false, o, standin_stream, build_stream)) {
            return hr;
        }
        translated_mesh_stream(this, desc, riid, ppv)
    } else {
        translated
    };
    match translated {
        // a refused program: XCL's dummy stream, never the console MS nor a failed call
        Some(E_REFUSED) => return fallback_stream_pso(this, f, desc, riid, ppv, E_INVALIDARG),
        Some(hr) => return hr,
        None => {}
    }
    match stream_pipeline(desc) {
        StreamPipeline::Graphics(d) => return graphics_pso(this, &*d as *const _ as *const c_void, riid, ppv, true),
        StreamPipeline::Compute(d) => return dev_create_compute_pso(this, &*d as *const _ as *const c_void, riid, ppv),
        StreamPipeline::Unknown => {}
    }
    let hr = finish_pso(this, f, desc, riid, ppv);
    if hr >= 0 || !crate::gpu::shader::readable(desc as usize, 16) {
        return hr;
    }
    fallback_stream_pso(this, f, desc, riid, ppv, hr)
}

/// XCL's dummy shaders in the title's stream (`fallback_stream`), known as a fallback
/// (`note_fallback_pso`); `failed` when there is none.
unsafe fn fallback_stream_pso(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void, failed: HRESULT) -> HRESULT {
    let Some((buf, _)) = fallback_stream(desc as *const u8) else {
        note_fallback("PSO stream", failed, false);
        return failed;
    };
    let new_desc: [usize; 2] = [buf.len(), buf.as_ptr() as usize];
    let hr2 = finish_pso(this, f, new_desc.as_ptr() as *const c_void, riid, ppv);
    if hr2 >= 0 {
        note_fallback_pso(ppv, false);
    }
    note_fallback("PSO stream", failed, hr2 >= 0);
    if hr2 >= 0 {
        hr2
    } else {
        failed
    }
}

unsafe extern "system" fn dev_create_root_signature(this: *mut c_void, mask: u32, blob: *const c_void, len: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    crate::gpu::shader::capture("rootsig", blob as usize, len);
    type F = unsafe extern "system" fn(*mut c_void, u32, *const c_void, usize, *const GUID, *mut *mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "CreateRootSignature")));
    let mut hr = f(this, mask, blob, len, riid, ppv);
    if hr == E_NOINTERFACE {
        let iid = pc_iid(Kind::RootSignature);
        hr = f(this, mask, blob, len, &iid, ppv);
    }
    if hr < 0 {
        // console root signature rejected → empty one so the title keeps going
        let desc = D3D12_ROOT_SIGNATURE_DESC { Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, ..Default::default() };
        let mut ser = None;
        if D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None).is_ok() {
            if let Some(b) = ser {
                let iid = pc_iid(Kind::RootSignature);
                let hr2 = f(this, mask, b.GetBufferPointer(), b.GetBufferSize(), &iid, ppv);
                if hr2 >= 0 {
                    let n = FALLBACK_RS.fetch_add(1, Ordering::Relaxed);
                    if n < 5 {
                        crate::xlog_warn!("D3D12.X: root signature rejected ({hr:#x}) – empty fallback (#{})", n + 1);
                    }
                    hr = hr2;
                }
            }
        }
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        adopt(*ppv, Kind::RootSignature);
        if !blob.is_null() {
            super::console_list::note_root_signature(*ppv as usize, std::slice::from_raw_parts(blob as *const u8, len));
        }
    }
    hr
}

// ---------------------------------------------------------------------------------------
// presentation tracking
// ---------------------------------------------------------------------------------------

unsafe extern "system" fn dev_create_rtv(this: *mut c_void, res: *mut c_void, desc: *const c_void, handle: usize) {
    let _xcl_api = crate::waitwatch::api("real::dev_create_rtv");
    note_small_view("RTV", res);
    note_traced_view("RTV", res, "");
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, usize);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "CreateRenderTargetView")));
    // a view in a console-only format, or of a target made R8G8B8A8 (`device_x::pc_resource_desc`)
    let mut copy = (!desc.is_null()).then(|| (desc as *const D3D12_RENDER_TARGET_VIEW_DESC).read_unaligned());
    if let Some(c) = copy.as_mut() {
        let rf = ID3D12Resource::from_raw_borrowed(&res).map_or(0, |r| r.GetDesc().Format.0 as u32);
        c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::device_x::pc_shader_view_format(rf, c.Format.0 as u32) as i32);
    }
    let desc = copy.as_ref().map_or(desc, |c| c as *const _ as *const c_void);
    f(this, res, desc, handle);
    super::present::note_rtv(handle, res);
    if super::present::trace_frame() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 12 {
            let d = ID3D12Resource::from_raw_borrowed(&res).map(|r| r.GetDesc()).map(|d| (d.Width, d.Height, d.Format.0));
            crate::xlog_info!("frame trace: CreateRenderTargetView {handle:#x} → {res:p} {d:?}");
        }
    }
}

/// ClearRenderTargetView: as on the PC (`XCL_TRACE_FRAME`: the colours logged)
unsafe extern "system" fn cl_clear_rtv(this: *mut c_void, rtv: usize, color: *const [f32; 4], n: u32, rects: *const c_void) {
    type F = unsafe extern "system" fn(*mut c_void, usize, *const [f32; 4], u32, *const c_void);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "ClearRenderTargetView")));
    if super::present::trace_frame() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::xlog_info!("frame trace: ClearRenderTargetView {rtv:#x} → {:?} colour {:?}, {n} rects", super::present::rtv_resource(rtv), color.as_ref());
        }
        if let Some(r) = super::present::rtv_resource(rtv) {
            super::present::note_use(r, super::present::USE_CLEAR);
        }
    }
    f(this, rtv, color, n, rects)
}

unsafe extern "system" fn cl_om_set_render_targets(this: *mut c_void, n: u32, rtvs: *const usize, single: i32, dsv: *const usize) {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const usize, i32, *const usize);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "OMSetRenderTargets")));
    f(this, n, rtvs, single, dsv);
    super::list_x::note_render_targets(this, n, rtvs, single, dsv);
    if super::present::trace_frame() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 12 {
            let first = if n > 0 && !rtvs.is_null() { *rtvs } else { 0 };
            crate::xlog_info!("frame trace: OMSetRenderTargets({n}, first {first:#x} → {:?}, single {single}, dsv {:?})", super::present::rtv_resource(first), dsv.as_ref().copied());
        }
    }
    if n > 0 && !rtvs.is_null() {
        super::present::note_rt0(this as usize, *rtvs);
        if super::present::trace_frame() {
            for k in 0..n as usize {
                let h = if single != 0 { *rtvs + k * 32 } else { *rtvs.add(k) };
                if let Some(r) = super::present::rtv_resource(h) {
                    super::present::note_use(r, super::present::USE_RT);
                }
            }
        }
    }
}

/// A stand-in pipeline is bound as its real pipeline once that is built (compute: waited for).
/// SetPipelineState on the PC list (a pipeline still building in the background: its stand-in)
pub(super) unsafe fn bind_pipeline(this: *mut c_void, pso: *mut c_void) {
    cl_set_pipeline_state(this, pso)
}

unsafe extern "system" fn cl_set_pipeline_state(this: *mut c_void, pso: *mut c_void) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "SetPipelineState")));
    f(this, super::pso_async::resolve_for_bind(pso as usize) as *mut c_void);
    super::list_x::on_set_pipeline_state(this, pso as usize);
}

unsafe extern "system" fn cl_clear_state(this: *mut c_void, pso: *mut c_void) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "ClearState")));
    f(this, super::pso_async::resolve_for_bind(pso as usize) as *mut c_void);
    super::list_x::on_clear_state(this, pso as usize);
    super::bind::clear_state(this, pso as usize);
}

unsafe extern "system" fn cl_draw_instanced(this: *mut c_void, vcount: u32, icount: u32, sv: u32, si: u32) {
    super::list_x::prepare_draw(this);
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "DrawInstanced")));
    f(this, vcount, icount, sv, si);
}

unsafe extern "system" fn cl_draw_indexed_instanced(this: *mut c_void, icount: u32, inst: u32, si: u32, bv: i32, sinst: u32) {
    super::list_x::prepare_draw(this);
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "DrawIndexedInstanced")));
    f(this, icount, inst, si, bv, sinst);
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn cl_execute_indirect(
    this: *mut c_void,
    sig: *mut c_void,
    max_count: u32,
    arg_buf: *mut c_void,
    arg_off: u64,
    cnt_buf: *mut c_void,
    cnt_off: u64,
) {
    super::list_x::prepare_draw(this);
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "ExecuteIndirect")));
    f(this, sig, max_count, arg_buf, arg_off, cnt_buf, cnt_off);
}

unsafe extern "system" fn cl_release(this: *mut c_void) -> u32 {
    hooked_release(this, Kind::CommandList)
}

unsafe extern "system" fn q_release(this: *mut c_void) -> u32 {
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 2));
    let n = f(this);
    if n == 0 {
        super::list_x::on_queue_release(this as usize);
    }
    n
}

unsafe extern "system" fn alloc_release(this: *mut c_void) -> u32 {
    hooked_release(this, Kind::CommandAllocator)
}

/// Reset the (adopted) PC allocator `raw` itself.
pub(super) unsafe fn reset_pc_allocator(raw: *mut c_void) -> HRESULT {
    type F = unsafe extern "system" fn(*mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(raw, slot_of(raw, "Reset")));
    f(raw)
}

unsafe extern "system" fn alloc_reset(this: *mut c_void) -> HRESULT {
    // (lists may still hold recordings on it that the title submits again: `alloc_pool`)
    let (hr, backing) = match super::alloc_pool::title_reset(this) {
        Some(result) => result,
        None => (reset_pc_allocator(this), Some(this as usize)),
    };
    if hr >= 0 {
        if crate::util::mac_host() {
            // A successful title Reset may have kept the previous recordings alive.
            if let Some(backing) = backing {
                super::console_list::allocator_reset(backing as *mut c_void);
                super::indirect::allocator_reset(backing);
            }
        } else {
            super::console_list::allocator_reset(this);
        }
    }
    hr
}

unsafe extern "system" fn signature_release(this: *mut c_void) -> u32 {
    hooked_release(this, Kind::CommandSignature)
}

/// Query heaps and root signatures: only their last Release is held (nothing of theirs is kept).
unsafe extern "system" fn query_heap_release(this: *mut c_void) -> u32 {
    hooked_release(this, Kind::QueryHeap)
}

unsafe extern "system" fn root_signature_release(this: *mut c_void) -> u32 {
    hooked_release(this, Kind::RootSignature)
}

// ---------------------------------------------------------------------------------------
// command queue layouts
// ---------------------------------------------------------------------------------------
//
// Each console title runs on the game OS it ships with, and the D3D12 runtime there sets the
// queue's vtable. Two layouts are known, with the same D3D12 SDK version (0x20004) and the
// same slots up to ExecuteCommandLists (#10):
// * the older (XDefiant, Minecraft, Fortnite): the PC's #11–#18 (SetMarker … Signal #14, Wait
//   #15, GetTimestampFrequency #16, GetClockCalibration #17, GetDesc #18), SignalX #23,
//   PresentX #30;
// * a newer one (Unicorn Overlord): two more methods before Signal – Signal #16, Wait #17,
//   GetTimestampFrequency #18, GetClockCalibration #19, GetDesc #20, SignalX #25, PresentX #32.
// Nothing the title passes at device creation tells them apart, but its calls do: Signal and
// Wait take a fence, the older layout's #16 / #17 (GetTimestampFrequency / GetClockCalibration)
// never do. A title calling #16 / #17 with one of its fences uses the newer layout, and the
// slots that differ follow that from then on.
//
// The same runtime moves the command list's console methods too: Unicorn Overlord records its
// texture uploads with CopyTextureRegionX at #85 (the older layout's #83; its #85 is
// SetPredicationBufferX, which dropped them – every texture stayed zero). From #85 on the
// list's console methods sit two slots later (`NEWER_LIST_SLOTS`), and from #72 on as well: a retail game
// calls Write64BitValueBottomOfPipeX at #72 and Wait64BitValueX at #74, Write32BitValueBottomOfPipeX
// at #71 (address, value, 0, 0) and ExecuteIndirect at #61 (signature, 1, argument buffer, offset,
// NULL, 0) – sent to FillMemoryWith32BitValueX, the title's indirect draws and dispatches never ran.
// So the shift starts at #59 or below; where is not known. The newer layout's #139 is a Reset with one argument more (the same
// title: (allocator, NULL, 0) on each list it takes from its pool before recording – as a stub
// the list stayed closed, the debug layer saw every call on it refused, and Close failed).

/// the title's runtime has the newer layouts (queue: two methods before Signal; command list:
/// console methods from CopyTextureRegionX on two slots later)
pub(super) static QUEUE_SHIFTED: AtomicBool = AtomicBool::new(false);

/// the title's runtime has the older queue layout: it signalled / waited on a fence at #14 / #15
/// (on the newer layout those slots are other methods)
static QUEUE_OLDER: AtomicBool = AtomicBool::new(false);

/// command list slots of the newer layout → the older layout's slot of the same method
const NEWER_LIST_SLOTS: [(usize, usize); 22] = [(61, 59), (62, 60), (63, 61), (64, 62), (65, 63), (70, 68), (71, 69), (72, 70), (73, 71), (74, 72), (80, 78), (83, 81), (85, 83), (86, 84), (87, 85), (90, 88), (91, 89), (92, 90), (95, 93), (96, 94), (129, 127), (139, 10)];

pub(super) unsafe fn list_device(list: *mut c_void) -> Option<ID3D12Device> {
    type F = unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(list, 7));
    let iid = pc_iid(Kind::Device);
    let mut raw: *mut c_void = std::ptr::null_mut();
    if f(list, &iid, &mut raw) >= 0 && !raw.is_null() {
        Some(ID3D12Device::from_raw(raw))
    } else {
        None
    }
}

/// The title called device method `slot`, which only runtimes with the newer layouts have (a retail game
/// records its first lists before any queue call could tell).
pub(super) fn note_newer_device_method(slot: usize) {
    if !QUEUE_OLDER.load(Ordering::Acquire) && !QUEUE_SHIFTED.swap(true, Ordering::AcqRel) {
        crate::xlog_info!("D3D12.X: the title's runtime has the newer console layouts (device method #{slot} called)");
    }
}

/// Whether `p` is a fence the title created.
fn is_fence(p: usize) -> bool {
    p != 0 && FENCES.read().unwrap_or_else(|e| e.into_inner()).contains(&p)
}

/// Whether `p` is a fence the title created through the device – one XCL holds a reference to
/// for good (`dev_create_fence`).
pub(super) fn is_title_fence(p: usize) -> bool {
    is_fence(p)
}

/// first queue slot `queue_dispatch` handles
const QUEUE_FIRST: usize = 14;

/// A title's call of queue slot `slot` (arguments as integers; Signal / Wait / SignalX /
/// PresentX / GetTimestampFrequency / GetClockCalibration / GetDesc all fit).
unsafe fn queue_dispatch(slot: usize, this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize) -> usize {
    const PC_SIGNAL: usize = 14;
    const PC_WAIT: usize = 15;
    const PC_TIMESTAMP_FREQUENCY: usize = 16;
    const PC_CLOCK_CALIBRATION: usize = 17;
    const PC_GET_DESC: usize = 18;
    if (slot == 16 || slot == 17) && is_fence(a1) && !QUEUE_SHIFTED.swap(true, Ordering::AcqRel) {
        crate::xlog_info!("D3D12.X: the title's runtime has the newer console layouts (queue: Signal #16, PresentX #32; command list: CopyTextureRegionX #85 – a fence passed to queue #{slot})");
    }
    let shifted = QUEUE_SHIFTED.load(Ordering::Acquire);
    if (slot == 14 || slot == 15) && !shifted && is_fence(a1) {
        QUEUE_OLDER.store(true, Ordering::Release);
    }
    // the method in the older layout's numbering
    let older = if shifted && slot >= 16 { slot - 2 } else if shifted { usize::MAX } else { slot };
    let pc = |s: usize| orig_fn(this, s);
    match older {
        // Signal / Wait take a fence: anything else is not one of them
        14 | 15 if is_fence(a1) => {
            if older == 14 {
                super::list_x::break_cycles_before_title_signal(this as usize, a1, a2 as u64);
            }
            let f: unsafe extern "system" fn(*mut c_void, usize, usize) -> i32 = std::mem::transmute(pc(if older == 14 { PC_SIGNAL } else { PC_WAIT }));
            let hr = f(this, a1, a2);
            if hr >= 0 {
                if older == 14 {
                    super::fence_x::note_queue_signal(a1, a2 as u64);
                    super::stall::note_signal(this, a1, a2 as u64);
                    super::list_x::note_title_queue_signal(this as usize, a1, a2 as u64);
                } else {
                    super::fence_x::note_queue_wait(a1, a2 as u64);
                    super::list_x::note_title_queue_wait(this as usize, a1, a2 as u64);
                    crate::waitwatch::note_gpu_wait_raw("title queue Wait", this as usize, a1, a2 as u64);
                }
            }
            hr as u32 as usize
        }
        16 => {
            let f: unsafe extern "system" fn(*mut c_void, usize) -> i32 = std::mem::transmute(pc(PC_TIMESTAMP_FREQUENCY));
            f(this, a1) as u32 as usize
        }
        17 => {
            let f: unsafe extern "system" fn(*mut c_void, usize, usize) -> i32 = std::mem::transmute(pc(PC_CLOCK_CALIBRATION));
            f(this, a1, a2) as u32 as usize
        }
        // #18 before either layout is known: the older layout's GetDesc (a 16-byte structure) or
        // the newer one's GetTimestampFrequency (a UINT64). Only the first 8 bytes of the
        // description are written (type and priority), so an 8-byte out-param is not overrun.
        18 if !shifted && !QUEUE_OLDER.load(Ordering::Acquire) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::xlog_warn!("D3D12.X: queue #18 before the title's first Signal / Wait: the queue layout is not known yet, GetDesc writes only its first 8 bytes"));
            let f: unsafe extern "system" fn(*mut c_void, usize) -> usize = std::mem::transmute(pc(PC_GET_DESC));
            let mut desc = [0u8; 16];
            f(this, desc.as_mut_ptr() as usize);
            if a1 != 0 {
                std::ptr::copy_nonoverlapping(desc.as_ptr(), a1 as *mut u8, 8);
            }
            a1
        }
        // GetDesc returns its structure through the hidden pointer, and that pointer
        18 => {
            let f: unsafe extern "system" fn(*mut c_void, usize) -> usize = std::mem::transmute(pc(PC_GET_DESC));
            f(this, a1)
        }
        23 => q_signal_x(this, a1 as *mut c_void, a2 as u64, a3 as u32) as u32 as usize,
        // the newer layout's #31: UpdatePageMappings(batch count, batches, page pool address, a
        // count, 0) – which pool pages the GPU sees at the addresses a title places its pool's
        // resources at (`gpu_views`; as a stub the textures there that the pairing of the two
        // reservations does not reach read as zeros: a retail game's menu images)
        29 if shifted && crate::util::mac_host() => {
            super::gpu_views::update(a1 as u32, a2 as *const u8, a3, a4 as u32);
            0
        }
        30 => super::present::present_x(this, a1 as u32, a2 as *const u8, a3 as *const u8) as u32 as usize,
        // the newer layout's #35: ExecuteCommandListsX(count, lists, a value, flags) – a retail
        // game submits all its command lists this way (flags 3; 0 for the one it recorded at
        // start); as a stub nothing the title recorded ran on the GPU but its first two frames
        33 if shifted => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::xlog_info!("D3D12.X: queue #35 ExecuteCommandListsX ({} lists, value {a3:#x}, flags {a4:#x})", a1));
            q_execute_command_lists(this, a1 as u32, a2 as *const *mut c_void);
            0
        }
        _ => {
            // a console method not modelled: logged once, S_OK (as the stubs it replaces; frame
            // pacing on queue methods keeps working for titles without PresentX)
            static INFOS: Mutex<Vec<(usize, &'static stubs::StubInfo)>> = Mutex::new(Vec::new());
            let info = {
                let mut g = INFOS.lock().unwrap();
                match g.iter().find(|e| e.0 == slot) {
                    Some(e) => e.1,
                    None => {
                        let i = stubs::new_info(DLL, &format!("ID3D12CommandQueue::#{slot} ({} layout)", if shifted { "newer" } else { "older" }), 0);
                        i.hook.store(super::present::on_queue_console_method as usize, Ordering::Release);
                        g.push((slot, i));
                        i
                    }
                }
            };
            let _ = a4;
            stubs::record_call(info, 0);
            0
        }
    }
}

macro_rules! queue_slots {
    ($($slot:literal),*) => {
        /// the title's entry for each queue slot from `QUEUE_FIRST`
        static QUEUE_SLOTS: &[unsafe extern "system" fn(*mut c_void, usize, usize, usize, usize) -> usize] = &[$({
            unsafe extern "system" fn f(this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize) -> usize {
                queue_dispatch($slot, this, a1, a2, a3, a4)
            }
            f
        }),*];
    };
}
queue_slots!(14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35);

/// command queue #23 SignalX(fence, value, flush flags): Signal with the console's cache flush
/// options – the PC's Signal makes the queue's writes visible itself. (A stub that signalled
/// nothing left Fortnite's render fences pending: its render thread waited, textures were
/// never released, and the garbage collector ended the game after 10 s.)
unsafe extern "system" fn q_signal_x(this: *mut c_void, fence: *mut c_void, value: u64, _flags: u32) -> HRESULT {
    const PC_SIGNAL: usize = 14;
    super::list_x::break_cycles_before_title_signal(this as usize, fence as usize, value);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HRESULT = std::mem::transmute(orig_fn(this, PC_SIGNAL));
    let hr = f(this, fence, value);
    if hr >= 0 {
        super::fence_x::note_queue_signal(fence as usize, value);
        super::stall::note_signal(this, fence as usize, value);
        super::list_x::note_title_queue_signal(this as usize, fence as usize, value);
    }
    hr
}

/// Fence::Signal (CPU)
unsafe extern "system" fn fence_signal(this: *mut c_void, value: u64) -> HRESULT {
    let f: unsafe extern "system" fn(*mut c_void, u64) -> HRESULT = std::mem::transmute(orig_fn(this, slot_of(this, "Signal")));
    // (the value before: a Signal below it is a rewind – `fence_x::note_cpu_signal`)
    let before = ID3D12Fence::from_raw_borrowed(&this).map_or(0, |f| f.GetCompletedValue());
    let hr = f(this, value);
    if hr >= 0 {
        super::fence_x::note_cpu_signal(this as usize, value, before);
    }
    hr
}

unsafe extern "system" fn q_execute_command_lists(this: *mut c_void, n: u32, lists: *const *mut c_void) {
    let _xcl_api = crate::waitwatch::api("real::q_execute_command_lists");
    type F = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "ExecuteCommandLists")));
    if n == 0 || lists.is_null() {
        f(this, n, lists);
        stop_if_device_removed();
        return;
    }
    // console-shaped lists run as the PC lists they were translated into (split title lists expand
    // into all of their recorded PC segments in exact chronological order)
    let mut mapped: Vec<*mut c_void> = Vec::with_capacity(n as usize);
    for &l in std::slice::from_raw_parts(lists, n as usize) {
        if let Some(pc) = super::console_list::pc_list(l) {
            mapped.push(pc);
        } else if !super::title_list::push_segments(l, &mut mapped) {
            mapped.push(l);
        }
    }
    // recordings run again: their dispatch blocks start afresh (before the CPU's writes go up)
    if !super::title_textures::is_own_work() {
        super::bind::before_submit(&mapped);
    }
    // (local fix) mirrors of buffer views outside unified memory: what the CPU wrote since
    super::list_x::sync_view_mirrors();
    // textures in title memory the CPU wrote since: uploaded again first
    super::title_textures::refresh(this);
    if crate::util::mac_host() {
        super::console_heap::resync_title_writes();
    }
    super::list_x::note_queue_for_lists(this as usize, &mapped);
    super::list_x::execute_with_waits_on(this, &mapped, |chunk| {
        {
            let _ops = super::d3d_ops();
            // (XCL's own uploads and readbacks on its queues are not the title's work)
            if !super::title_textures::is_own_work() {
                super::stall::submitted(this, chunk);
            }
            // (a value reserved before, signalled right after: what D3DMetal releases from
            // inside waits for this chunk – `late_release`)
            super::late_release::submit(this, || f(this, chunk.len() as u32, chunk.as_ptr()));
        }
        super::alloc_pool::executed(this, chunk);
        super::list_x::signal_write64_fences(this, chunk);
        super::list_x::readback_sparse_writes(this, chunk);
        super::list_x::cpu_writes_after(this, chunk);
    });
    // the next uploads into textures kept in step start from the states these lists leave
    super::title_textures::submitted(&mapped);
    super::present::note_execute(this, &mapped);
    stop_if_device_removed();
}

/// Wait (up to 10 s) until the GPU has finished the work submitted to the queues console code
/// used (before the process ends on purpose).
pub fn drain_gpu() {
    use crate::gpu::fence::{self, FenceError};

    let raw = device_raw();
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return };
    unsafe {
        // a fence per queue (they finish in any order)
        let mut fences = Vec::new();
        for q in super::present::known_queues() {
            let qr = q as *mut c_void;
            let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&qr) else { continue };
            let submit = || {
                let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)
                    .map_err(|e| fence::api_error(dev, "CreateFence", e))?;
                q.Signal(&f, 1).map_err(|e| fence::api_error(dev, "Signal", e))?;
                Ok(f)
            };
            match submit() {
                Ok(f) => fences.push(f),
                Err(e) => {
                    crate::xlog_error!("D3D12 queue drain: {e}");
                    if matches!(e, FenceError::Removed(_)) {
                        return;
                    }
                }
            }
        }
        let start = std::time::Instant::now();
        loop {
            let mut pending = false;
            for f in &fences {
                match fence::completed_value(f, dev) {
                    Ok(value) => pending |= value < 1,
                    Err(e) => {
                        crate::xlog_error!("D3D12 queue drain: {e}");
                        return;
                    }
                }
            }
            if !pending {
                return;
            }
            if start.elapsed().as_secs() >= 10 {
                crate::xlog_warn!("D3D12 queue drain: GPU fences still pending after 10 s");
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
}

/// If the device was removed: the reason, DRED's page fault (address, the allocations around
/// it) and the operations each command list got to – into the log, once.
pub fn log_device_removed() {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let raw = device_raw();
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return };
    let Err(e) = (unsafe { dev.GetDeviceRemovedReason() }) else { return };
    if DONE.swap(true, Ordering::AcqRel) {
        return;
    }
    crate::xlog_error!("D3D12 device removed: {:#x} {}", e.code().0 as u32, e.message());
    unsafe {
        let Ok(dred) = dev.cast::<ID3D12DeviceRemovedExtendedData>() else { return };
        if let Ok(pf) = dred.GetPageFaultAllocationOutput() {
            let names = |mut n: *const D3D12_DRED_ALLOCATION_NODE| {
                let mut v = Vec::new();
                while !n.is_null() && v.len() < 8 {
                    let a = &*n;
                    let name = if a.ObjectNameA.is_null() { String::new() } else { std::ffi::CStr::from_ptr(a.ObjectNameA as *const std::ffi::c_char).to_string_lossy().into_owned() };
                    v.push(format!("type {} {}", a.AllocationType.0, name));
                    n = a.pNext;
                }
                v.join(", ")
            };
            let va = pf.PageFaultVA;
            let window = uma_window_vas().iter().position(|&w| va >= w && va < w + 0x1_0000_0000).map(|k| format!(" = window {k} + {:#x}", va - uma_window_vas()[k])).unwrap_or_default();
            crate::xlog_error!("DRED page fault at GPU VA {va:#x}{window}; allocations there: [{}]; recently freed: [{}]", names(pf.pHeadExistingAllocationNode), names(pf.pHeadRecentFreedAllocationNode));
        }
        if let Ok(bc) = dred.GetAutoBreadcrumbsOutput() {
            let mut n = bc.pHeadAutoBreadcrumbNode;
            let mut k = 0;
            while !n.is_null() && k < 64 {
                let node = &*n;
                let count = node.BreadcrumbCount as usize;
                let done = if node.pLastBreadcrumbValue.is_null() { 0 } else { *node.pLastBreadcrumbValue as usize };
                if done < count {
                    let ops: Vec<String> = (done.saturating_sub(3)..(done + 3).min(count)).map(|i| format!("{}{}", if i == done { ">" } else { "" }, (*node.pCommandHistory.add(i)).0)).collect();
                    crate::xlog_error!("DRED: list {:p} on queue {:p}: {done} of {count} operations done, around: {}", node.pCommandList.as_ref().map_or(std::ptr::null_mut(), |l| l.as_raw()), node.pCommandQueue.as_ref().map_or(std::ptr::null_mut(), |q| q.as_raw()), ops.join(" "));
                }
                n = node.pNext;
                k += 1;
            }
        }
    }
}

/// The GPU hung or the device was removed: the title is stopped at once (a title that goes on
/// submitting work to a hung device can keep the driver from recovering), with the reason in
/// the log and the report.
pub fn stop_if_device_removed() {
    let raw = device_raw();
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return };
    if let Err(e) = unsafe { dev.GetDeviceRemovedReason() } {
        log_device_removed();
        let msg = format!("the D3D12 device was removed ({:#x}: {}) – the title is stopped", e.code().0 as u32, e.message());
        crate::xlog_error!("{msg}");
        crate::report::write_final(Some(msg));
        crate::log::flush();
        unsafe {
            windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), e.code().0 as u32);
        }
    }
}

#[cfg(test)]
mod rect_list_pso_tests {
    use super::*;

    const REFUSED: HRESULT = 0x8007_0057u32 as i32;

    fn with_gs(gs: &[u8]) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC { GS: D3D12_SHADER_BYTECODE { pShaderBytecode: gs.as_ptr() as _, BytecodeLength: gs.len() }, ..Default::default() }
    }

    /// A pipeline the driver refuses with the rect list GS is made again without it, once; one
    /// it accepts keeps the GS, and a refused pipeline without a rect list GS is not retried.
    #[test]
    fn a_refused_rect_list_gs_is_retried_without_it() {
        let gs = [0u8; 4];
        let mut copy = with_gs(&gs);
        let mut calls = Vec::new();
        let hr = retry_without_rect_gs(&mut copy, true, |c| {
            calls.push(c.GS.pShaderBytecode.is_null());
            if c.GS.pShaderBytecode.is_null() {
                0
            } else {
                REFUSED
            }
        });
        assert_eq!((hr, calls), (0, vec![false, true]));
        let mut copy = with_gs(&gs);
        let mut n = 0;
        assert_eq!(
            retry_without_rect_gs(&mut copy, true, |_| {
                n += 1;
                0
            }),
            0
        );
        assert!(n == 1 && !copy.GS.pShaderBytecode.is_null());
        let mut n = 0;
        assert_eq!(
            retry_without_rect_gs(&mut copy, false, |_| {
                n += 1;
                REFUSED
            }),
            REFUSED
        );
        assert!(n == 1 && !copy.GS.pShaderBytecode.is_null());
    }

    /// `has_rect_list_gs`: a pipeline made with the rect list GS, not one made again without it
    /// (or never given it), and not once its address is forgotten.
    #[test]
    fn pipelines_with_the_rect_list_gs_are_known_until_forgotten() {
        let gs = [0u8; 4];
        let (kept, dropped, none) = (0x7E57_1000usize, 0x7E57_2000usize, 0x7E57_3000usize);
        let mut copy = with_gs(&gs);
        note_rect_list_gs(kept, &copy, true);
        assert!(retry_without_rect_gs(&mut copy, true, |c| if c.GS.pShaderBytecode.is_null() { 0 } else { REFUSED }) == 0);
        note_rect_list_gs(dropped, &copy, true);
        note_rect_list_gs(none, &with_gs(&gs), false);
        assert!(has_rect_list_gs(kept) && !has_rect_list_gs(dropped) && !has_rect_list_gs(none) && !has_rect_list_gs(0));
        forget_pso(kept);
        assert!(!has_rect_list_gs(kept));
    }

    /// An untranslated rect list pipeline from a stream gets the PC's topology type (TRIANGLE),
    /// as at 956a476; other types, and a direct CreateGraphicsPipelineState, are left as they are.
    #[test]
    fn untranslated_stream_rect_lists_get_the_pcs_topology_type() {
        let at = |t: i32| D3D12_GRAPHICS_PIPELINE_STATE_DESC { PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE(t), ..Default::default() };
        let desc = |g: &D3D12_GRAPHICS_PIPELINE_STATE_DESC| g as *const _ as *const c_void;
        let (rect, tri) = (at(RECT_LIST_TYPE), at(3));
        unsafe {
            let g = untranslated_stream_desc(desc(&rect), true).expect("a stream's rect list");
            assert_eq!(g.PrimitiveTopologyType, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
            assert!(untranslated_stream_desc(desc(&tri), true).is_none());
            assert!(untranslated_stream_desc(desc(&rect), false).is_none());
        }
    }
}

#[cfg(test)]
mod this_first_tests {
    use super::*;

    /// `this_first`: either argument order, and a return buffer whose first word is a stale copy
    /// of the object's vtable pointer (7a033c8: the retail game's C-way call wrote its result
    /// over the device). Synthetic objects; no GPU and no title.
    #[test]
    fn a_return_buffer_with_a_stale_vtable_copy_is_not_the_object() {
        let pc = [0usize; 32];
        let ext = [pc.as_ptr() as usize, 0];
        let vtbl = ext.as_ptr() as usize + 8;
        EXTS.lock().unwrap().get_or_insert_with(HashSet::new).insert(vtbl);
        let plain = 0x1234_5678usize;
        let p = &plain as *const usize as *mut c_void;
        // an object off the stack (as a real device is), and a stack buffer holding a stale copy
        // of its vtable pointer - the retail game's case
        let obj = Box::into_raw(Box::new([vtbl])) as *mut c_void;
        let buf = [vtbl];
        let b = buf.as_ptr() as *mut c_void;
        unsafe {
            assert!(is_adopted(obj) && is_adopted(b), "both look adopted");
            assert!(is_adopted_mac_texture(obj));
            assert!(!is_adopted_mac_texture(p), "readable bytes alone do not establish an XCL vtable");
            assert!(!is_adopted_mac_texture(std::ptr::null_mut()));
            // one adopted: that one is the object, either position
            assert!(this_first(obj, p));
            assert!(!this_first(p, obj));
            // neither adopted: unchanged (the C way is assumed)
            assert!(!this_first(p, p) && !this_first(std::ptr::null_mut(), std::ptr::null_mut()));
            // one null argument: the other is taken as `this`, either position
            assert!(this_first(obj, std::ptr::null_mut()));
            assert!(!this_first(std::ptr::null_mut(), obj));
            // both adopted, one on this thread's stack: the stack one is the buffer, so the heap
            // one is `this` in either order - what 7a033c8 fixed
            assert!(this_first(obj, b));
            assert!(!this_first(b, obj));
            // both on the stack, neither the device: `a` (the C++ way)
            let stale = [vtbl];
            let s = stale.as_ptr() as *mut c_void;
            assert!(this_first(b, s) && this_first(s, b));
            drop(Box::from_raw(obj as *mut [usize; 1]));
        }
        if let Some(g) = EXTS.lock().unwrap().as_mut() {
            g.remove(&vtbl);
        }
    }

    /// `is_adopted` and `this_first` with a 4-byte-aligned return buffer (e.g.
    /// `D3D12_HEAP_PROPERTIES`, `[u32; 5]`): must not perform a misaligned `*const usize`
    /// dereference and must never treat a misaligned buffer as an adopted COM object (#1130).
    #[test]
    fn misaligned_return_buffer_is_not_adopted_and_does_not_panic() {
        #[repr(align(8))]
        struct Aligned([u32; 6]);
        let pc = [0usize; 32];
        let ext = [pc.as_ptr() as usize, 0];
        let vtbl = ext.as_ptr() as usize + 8;
        EXTS.lock().unwrap().get_or_insert_with(HashSet::new).insert(vtbl);
        let obj = Box::into_raw(Box::new([vtbl])) as *mut c_void;
        let mut buf = Aligned([0u32; 6]);
        let unaligned = unsafe { buf.0.as_mut_ptr().add(1) } as *mut c_void;
        assert_eq!((unaligned as usize) & 7, 4, "buffer must be 4-byte-aligned only");
        unsafe {
            // even with a stale vtable copy at the 4-byte-aligned address, it cannot be a COM object
            (unaligned as *mut usize).write_unaligned(vtbl);
            assert!(!is_adopted(unaligned));
            assert!(!is_adopted_mac_texture(unaligned));
            assert!(this_first(obj, unaligned));
            assert!(!this_first(unaligned, obj));
            drop(Box::from_raw(obj as *mut [usize; 1]));
        }
        if let Some(g) = EXTS.lock().unwrap().as_mut() {
            g.remove(&vtbl);
        }
    }
}

#[cfg(test)]
mod standin_tests {
    use super::*;

    /// The stand-in pixel shaders write SV_Target0 and SV_Target1: the pair a pipeline with a
    /// title's dual-source blend state needs (Metal's shader converter refuses SV_Target0 alone).
    #[test]
    fn standin_pixel_shaders_write_both_dual_source_colours() {
        let targets = |b: &[u8]| -> Vec<u32> {
            crate::gpu::dxbc::signatures(b).1.iter().filter(|e| e.name.eq_ignore_ascii_case("SV_Target")).map(|e| e.index).collect()
        };
        assert_eq!(targets(&compile(standin_ps(true), "ps_5_0")), [0, 1], "the Mac stand-in");
        assert_eq!(targets(&compile(standin_ps(false), "ps_5_0")), [0], "the upstream stand-in");
        let expected = if crate::util::mac_host() { vec![0, 1] } else { vec![0] };
        assert_eq!(targets(&dummy().ps), expected);
        match dummy_mesh() {
            Some((_, ps)) => assert_eq!(targets(ps), expected, "the DXIL stand-in of mesh pipelines"),
            None => crate::gpu::recomp::runner::skip_test("no DXC"),
        }
    }

    /// A DXBC container holding one `fourcc` part.
    fn container(fourcc: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut v = vec![0u8; 36];
        v[0..4].copy_from_slice(b"DXBC");
        v[28..32].copy_from_slice(&1u32.to_le_bytes());
        v[32..36].copy_from_slice(&36u32.to_le_bytes());
        v.extend_from_slice(fourcc);
        v.extend_from_slice(&(data.len() as u32).to_le_bytes());
        v.extend_from_slice(data);
        let total = v.len() as u32;
        v[24..28].copy_from_slice(&total.to_le_bytes());
        v
    }

    /// What a Mac host is not handed: a container without a PC program (the test title's
    /// console PS: one `XBOX` part of RDNA2 code) or no container at all. The DXBC stand-in is
    /// a PC program.
    #[test]
    fn host_shader_takes_pc_programs_only() {
        assert!(host_shader(&dummy().ps), "the DXBC stand-in");
        assert!(host_shader(&dummy().vs), "the DXBC stand-in VS");
        let rdna2 = [0x01, 0x03, 0x80, 0xbe, 0x01, 0x05, 0x0a, 0x06, 0x00, 0x00, 0x81, 0xbf];
        assert!(!host_shader(&container(b"XBOX", &rdna2)), "a console container");
        assert!(!host_shader(&rdna2), "raw RDNA2 code");
        assert!(!host_shader(&[]), "nothing");
    }
}

#[cfg(test)]
mod fallback_tests {
    use super::*;

    /// A compute pipeline whose shader the driver refused is made with XCL's fallback shader and
    /// is known as a fallback (`fallback_kind`: binds skip its work) until it is forgotten, as
    /// `gone` forgets it when it is released – a later pipeline at its address is none.
    #[test]
    fn a_compute_fallback_is_known_until_forgotten() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            let dev = dev.unwrap();
            // (XCL's device: `dev_create_compute_pso` calls the driver through its table)
            adopt(dev.as_raw(), Kind::Device);
            let mut ser = None;
            D3D12SerializeRootSignature(&D3D12_ROOT_SIGNATURE_DESC::default(), D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None).expect("serialize RS");
            let ser = ser.unwrap();
            let rs: ID3D12RootSignature = dev
                .CreateRootSignature(0, std::slice::from_raw_parts(ser.GetBufferPointer() as *const u8, ser.GetBufferSize()))
                .expect("CreateRootSignature");
            // a PC program, not a console one: no translation is tried, the driver gets it
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                CS: bytecode(dummy_cs_bytecode()),
                ..Default::default()
            };
            let iid = pc_iid(Kind::PipelineState);
            let mut out: *mut c_void = std::ptr::null_mut();
            // refused as a driver refusing its shader would; the fallback with XCL's shader is
            // then made by the driver
            reject_next_pso_for_test();
            let hr = dev_create_compute_pso(dev.as_raw(), &desc as *const _ as *const c_void, &iid, &mut out);
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
            assert!(hr >= 0 && !out.is_null(), "the fallback is made: {hr:#x}");
            assert_eq!(fallback_kind(out as usize), Some(true), "a compute fallback");
            forget_pso_for_test(out as usize);
            assert_eq!(fallback_kind(out as usize), None, "forgotten with its pipeline");
            drop(ID3D12PipelineState::from_raw(out));
        }
    }
}

#[cfg(test)]
mod big_compile_tests {
    use super::*;

    /// With a big lane no thread takes the one `BIG_COMPILES` slot (no worker waits behind a
    /// compile that does not end), and every pipeline worker still waits for commit before a big
    /// compile; without one the slot is taken as before 0023.
    #[test]
    fn the_slot_is_taken_only_without_a_big_lane() {
        // (big, uncached, on a pipeline worker, big lane) → (slot, commit)
        assert_eq!(big_compile_gate(true, true, true, true), (false, true));
        assert_eq!(big_compile_gate(true, true, true, false), (true, true));
        assert_eq!(big_compile_gate(true, true, false, true), (false, false));
        assert_eq!(big_compile_gate(true, false, true, false), (false, false));
        assert_eq!(big_compile_gate(false, true, true, false), (false, false));
    }

    /// A big compile's wait for commit is counted (PP3's queue line): with 1 GiB, 1 GiB, then 4 GiB
    /// available – three looks – one wait begun, two naps of 200 ms counted (400 ms or more), and
    /// none waiting once it is over; one waiting while it naps; with 3 GiB or more, or nothing told,
    /// no wait at all. (Counts of the test's own: other tests' big compiles move the process's.)
    #[test]
    fn a_commit_wait_is_counted_with_its_time() {
        let ms = std::time::Duration::from_millis;
        let counts: [AtomicU64; 3] = Default::default();
        let now = |c: &[AtomicU64; 3]| c.each_ref().map(|n| n.load(Ordering::Acquire));
        let mut looks = [1u64 << 30, 1 << 30, 4 << 30].into_iter();
        let mut asked = 0;
        let t = std::time::Instant::now();
        wait_for_commit_in(
            &counts,
            || {
                asked += 1;
                looks.next()
            },
            ms(200),
        );
        let took = t.elapsed();
        assert_eq!(asked, 3, "three looks");
        assert!(took >= ms(400), "two naps: {took:?}");
        let [begun, waited, waiting] = now(&counts);
        assert_eq!((begun, waiting), (1, 0), "one wait begun, over");
        assert!((400..took.as_millis() as u64 + 1).contains(&waited), "its naps counted: {waited} ms of {took:?}");
        wait_for_commit_in(&counts, || Some(3 << 30), ms(200));
        wait_for_commit_in(&counts, || None, ms(200));
        assert_eq!(now(&counts), [1, waited, 0], "enough, or not told: no wait");
        // one waiting while it naps
        let (counts, go) = (std::sync::Arc::new(counts), std::sync::Arc::new(AtomicBool::new(false)));
        let (c2, g2) = (counts.clone(), go.clone());
        let waiter = std::thread::spawn(move || wait_for_commit_in(&c2, || Some(if g2.load(Ordering::Acquire) { 8 << 30 } else { 0 }), ms(10)));
        let t = std::time::Instant::now();
        while now(&counts)[2] == 0 && t.elapsed() < ms(5000) {
            std::thread::sleep(ms(5));
        }
        assert_eq!(now(&counts)[0], 2, "a second wait begun");
        assert_eq!(now(&counts)[2], 1, "waiting now");
        go.store(true, Ordering::Release);
        waiter.join().unwrap();
        assert_eq!(now(&counts)[2], 0, "over");
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::*;

    /// The refusal switches and what the translation cache says of a CS, for this thread's calls
    /// until dropped.
    struct Switches;

    impl Switches {
        fn set(cap_kb: u64, list: Vec<u64>, dxil: Option<Option<usize>>) -> Switches {
            TEST_REFUSAL.with(|t| *t.borrow_mut() = Some((cap_kb, list)));
            TEST_DXIL.with(|t| t.set(dxil));
            Switches
        }
    }

    impl Drop for Switches {
        fn drop(&mut self) {
            TEST_REFUSAL.with(|t| *t.borrow_mut() = None);
            TEST_DXIL.with(|t| t.set(None));
        }
    }

    thread_local! {
        /// the stand-in the fake stand-in function gives next
        static NEXT_STANDIN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// the fake driver's creations on this thread
        static PSO_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    static BUILT_FAKE: AtomicBool = AtomicBool::new(false);

    unsafe fn fake_standin(_: *mut c_void, _: PsoFn, _: *const c_void, _: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
        *ppv = NEXT_STANDIN.with(|n| n.get()) as *mut c_void;
        S_OK
    }

    unsafe fn fake_build(_: Dev, _: &OwnedDesc, _: *mut *mut c_void) -> bool {
        BUILT_FAKE.store(true, Ordering::Release);
        false
    }

    unsafe extern "system" fn fake_driver(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT {
        PSO_CALLS.with(|n| n.set(n.get() + 1));
        E_FAIL
    }

    /// `go_background` of a compute pipeline of `blob` on `this`, the stand-in `standin`.
    unsafe fn background(this: *mut c_void, blob: &[u8], standin: usize) -> (Option<HRESULT>, usize) {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { CS: bytecode(blob), ..Default::default() };
        let owned = own_compute(&desc as *const _ as *const c_void).unwrap();
        NEXT_STANDIN.with(|n| n.set(standin));
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = go_background(this, fake_driver, &desc as *const _ as *const c_void, std::ptr::null(), &mut out, true, owned, fake_standin, fake_build);
        (hr, out as usize)
    }

    #[test]
    fn dxil_over_the_cap_only_and_none_with_the_cap_off() {
        assert!(!over_cap(4 << 20, 4096));
        assert!(over_cap((4 << 20) + 1, 4096));
        assert!(over_cap(29_756_576, 4096), "GTA VI's biggest (run 64)");
        assert!(!over_cap(2_097_444, 4096), "the next one, 2.1 MB");
        assert!(!over_cap(usize::MAX, 0), "0: no cap");
    }

    #[test]
    fn a_listed_or_too_big_program_is_refused_and_an_estimate_never() {
        let (h, h2) = (0x56c0cd3b82a00c6e, 0x958400d2caf07244);
        assert_eq!(refusal_by("CS", h, None, 4096, &[h]), Some(Refusal::Listed));
        assert_eq!(refusal_by("VS", h, None, 4096, &[h]), None, "XCL_NO_BUILD_CS lists compute programs");
        assert_eq!(refusal_by("CS", h2, Some(30 << 20), 4096, &[]), Some(Refusal::TooBig));
        assert_eq!(refusal_by("CS", h2, Some(2 << 20), 4096, &[]), None);
        assert_eq!(refusal_by("CS", h2, None, 1, &[]), None, "a size not known is never refused");
    }

    /// A compute pipeline whose program is refused – listed, or over the cap by the translation
    /// cache's header – gets its stand-in and an entry that is over with no pipeline: never queued,
    /// never waited for, never built. A program sized by an estimate is never refused.
    #[test]
    fn a_refused_compute_pipeline_gets_its_stand_in_and_is_never_queued() {
        use super::super::pso_async::{self, StandinState};
        if !pso_async::lazy() || (max_dxil_kb() == 0 && pso_async::big_threads() == 0) {
            return crate::gpu::recomp::runner::skip_config("pipelines are not lazy, or not sized (XCL_LAZY_PSO, XCL_ASYNC_PSO, XCL_PSO_MAX_DXIL_KB=0 with XCL_PSO_BIG_THREADS=0)");
        }
        let refused = Some(StandinState { compute: true, built: false, done: true, late: false });
        unsafe {
            // (1) listed
            let blob = vec![0x5Au8; 64];
            let switches = Switches::set(4096, vec![crate::gpu::shader::fnv64(&blob)], Some(None));
            let (hr, out) = background(std::ptr::null_mut(), &blob, 0x7E57_A001);
            assert_eq!((hr, out), (Some(S_OK), 0x7E57_A001), "the title gets its stand-in");
            assert!(!pso_async::is_pending(out));
            assert_eq!(pso_async::standin_state(out), refused, "over, not built");
            assert_eq!(pso_async::state_for_test(out).map(|s| s.3), Some(true), "refused");
            assert_eq!(pso_async::resolve_wait(out), out, "not waited for");
            drop(switches);
            // (2) over the cap by the translation cache's header
            let blob = vec![0x5Bu8; 64];
            let switches = Switches::set(4096, Vec::new(), Some(Some(30 << 20)));
            let (hr, out2) = background(std::ptr::null_mut(), &blob, 0x7E57_A002);
            assert_eq!((hr, out2), (Some(S_OK), 0x7E57_A002));
            assert_eq!(pso_async::standin_state(out2), refused);
            assert_eq!(pso_async::state_for_test(out2).map(|s| s.3), Some(true), "refused");
            drop(switches);
            // (3) under it: built when first bound
            let blob = vec![0x5Cu8; 64];
            let switches = Switches::set(4096, Vec::new(), Some(Some(2 << 20)));
            let (_, out3) = background(std::ptr::null_mut(), &blob, 0x7E57_A003);
            assert!(pso_async::is_pending(out3), "a lazy entry");
            assert_eq!(pso_async::state_for_test(out3).map(|s| s.3), Some(false));
            drop(switches);
            // (4) not translated yet: 300 KB of console code, ~4.8 MB of DXIL by the estimate
            let blob = vec![0x5Du8; 300 << 10];
            let switches = Switches::set(4096, Vec::new(), Some(None));
            let (_, out4) = background(std::ptr::null_mut(), &blob, 0x7E57_A004);
            assert!(pso_async::is_pending(out4), "an estimate never refuses");
            drop(switches);
            assert!(!BUILT_FAKE.load(Ordering::Acquire), "nothing was built");
            for s in [out, out2, out3, out4] {
                assert_eq!(pso_async::released(s), 0);
            }
        }
    }

    /// (GPU and DXC) A translated compute program over the cap never reaches the driver: refused
    /// once translated, and from the translation cache's header when made – sized by the file its
    /// translation is (`compute_translation` on both sides). Its own fresh `XCL_DXIL_CACHE`: the
    /// user's caches stay untouched, and a warm folder would let a mutation pass.
    #[test]
    #[ignore]
    fn gpu_translated_compute_over_the_cap_never_reaches_the_driver() {
        use crate::gpu::recomp::pso::{console_to_dxil_for, Stage};
        use crate::gpu::xbox::tests::{fssm, sample, CODE};
        use super::super::pso_async;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        if std::env::var_os("XCL_DXIL_CACHE").is_none() || std::env::var("XCL_TRANSLATED_CACHE").is_ok_and(|v| v == "0") {
            return crate::gpu::recomp::runner::skip_config("XCL_DXIL_CACHE (a fresh folder of its own) not set, or the translation cache off");
        }
        // pso.rs's bench program: 256 times two instructions, then its end
        let mut code = Vec::new();
        for _ in 0..256 {
            code.extend_from_slice(&CODE[..8]);
        }
        code.extend_from_slice(&CODE[8..]);
        let mut f = fssm(&code, &[(6, 0)]);
        for offset in [0x13C, 0x140, 0x144] {
            f[offset..offset + 4].copy_from_slice(&1u32.to_le_bytes());
        }
        let blob = sample(5, &[f]);
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            let dev = dev.unwrap();
            // (XCL's device: its root signatures are made through its table)
            adopt(dev.as_raw(), Kind::Device);
            let this = dev.as_raw();
            let (stage, sampler_base, split) = compute_translation(this);
            assert!(crate::gpu::recomp::pso::translated_dxil_len(&blob, stage, sampler_base, split).is_none(), "XCL_DXIL_CACHE must be a fresh folder: this program is translated there already");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { CS: bytecode(&blob), ..Default::default() };
            let iid = pc_iid(Kind::PipelineState);
            let mut out: *mut c_void = std::ptr::null_mut();
            // (1) refused once translated: the driver never sees it
            let switches = Switches::set(1, Vec::new(), None);
            PSO_CALLS.with(|n| n.set(0));
            let r = translated_compute_pso(this, fake_driver, &desc as *const _ as *const c_void, &iid, &mut out);
            assert!(matches!(r, Some(Err(()))), "refused");
            assert_eq!(PSO_CALLS.with(|n| n.get()), 0, "the driver never got it");
            // (2) sized by its translation's file
            let dxil = console_to_dxil_for(&blob, Stage::Compute, 0, wave32_only(this)).expect("translated").dxil;
            assert!(dxil.len() > 1 << 10, "more DXIL than the cap of (1): {} B", dxil.len());
            let owned = own_compute(&desc as *const _ as *const c_void).unwrap();
            let prog = program_of(this, &owned, 1, &shader_hashes(owned.blobs()));
            assert!(!prog.estimated && prog.dxil as usize == dxil.len(), "sized from the translation cache: {prog:?}, {} B", dxil.len());
            // (3) refused from the header when made
            let (hr, standin) = background(this, &blob, 0x7E57_A011);
            assert_eq!(hr, Some(S_OK));
            assert!(!pso_async::is_pending(standin) && pso_async::state_for_test(standin).is_some_and(|s| s.3), "a refused entry");
            assert_eq!(PSO_CALLS.with(|n| n.get()), 0);
            drop(switches);
            // (4) no cap: the driver gets it (and the fake one refuses it)
            let switches = Switches::set(0, Vec::new(), None);
            let r = translated_compute_pso(this, fake_driver, &desc as *const _ as *const c_void, &iid, &mut out);
            assert!(matches!(r, Some(Err(()))));
            assert_eq!(PSO_CALLS.with(|n| n.get()), 1, "one driver call");
            drop(switches);
            assert_eq!(pso_async::released(standin), 0);
        }
    }

    /// A refused graphics or mesh program gets XCL's dummy shaders: never its console bytecode
    /// in the driver, never a failed call.
    #[test]
    fn a_refused_graphics_or_mesh_program_never_gives_the_driver_its_console_shaders() {
        assert!(!untranslated_to_driver(true, false));
        assert!(!untranslated_to_driver(false, true));
        assert!(untranslated_to_driver(false, false));
        assert!(![S_OK, E_FAIL, E_INVALIDARG, E_NOINTERFACE].contains(&E_REFUSED));
        assert!(E_REFUSED < 0, "a failure code: no caller takes it for a pipeline");
    }

    /// What the workers' queue looks a pipeline's translations up by (`program_of`, PP2): a compute
    /// one's CS by its hash, on disk as its size was found (not found: Some(false), asked again when
    /// sent – A2); a graphics one's VS and console PS by their hashes – a PS that is not console
    /// code by none – with nothing looked up when made, and never with a console HS, DS or GS; a mesh
    /// stream never; the split flags as the device gives them (none: assumed, both); the key and the
    /// program's hash as before.
    #[test]
    fn a_pipelines_program_names_its_shaders_for_the_workers_queue() {
        use crate::gpu::xbox::tests::{fssm, sample, CODE};
        let console = |kind: u32, n: u8| {
            let mut code = CODE.to_vec();
            code[0] = n;
            sample(kind, &[fssm(&code, &[(0, 0)])])
        };
        let fnv = crate::gpu::shader::fnv64;
        unsafe {
            // compute
            let cs = console(5, 1);
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { CS: bytecode(&cs), ..Default::default() };
            let owned = own_compute(&desc as *const _ as *const c_void).unwrap();
            let hashes = shader_hashes(owned.blobs());
            assert_eq!(hashes, [fnv(&cs)]);
            let sized = max_dxil_kb() != 0 || super::super::pso_async::big_threads() > 0;
            for (found, translated) in [(Some(300 << 10), Some(true)), (None, Some(false))] {
                let _s = Switches::set(4096, Vec::new(), Some(found));
                let p = program_of(std::ptr::null_mut(), &owned, key_of(&hashes), &hashes);
                assert_eq!((p.hash, p.kind, p.key, p.shaders, p.split), (fnv(&cs), b'C', key_of(&hashes), [fnv(&cs), 0], true));
                assert_eq!(p.translated, sized.then_some(translated.unwrap()), "{found:?}");
            }
            // graphics: a console VS and PS
            let (vs, ps) = (console(1, 2), console(0, 3));
            let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC { VS: bytecode(&vs), PS: bytecode(&ps), ..Default::default() };
            let owned = own_graphics(&d as *const _ as *const c_void).unwrap();
            let hashes = shader_hashes(owned.blobs());
            let p = program_of(std::ptr::null_mut(), &owned, key_of(&hashes), &hashes);
            assert_eq!((p.hash, p.kind, p.shaders, p.split, p.translated), (fnv(&vs), b'G', [fnv(&vs), fnv(&ps)], true, None), "nothing looked up when made");
            assert_eq!(key_of(&hashes), shaders_key(&[vs.clone(), ps.clone()]), "its key as before");
            // a PS that is not console code: not looked up
            let pc_ps = vec![0x44u8; 64];
            d.PS = bytecode(&pc_ps);
            let owned = own_graphics(&d as *const _ as *const c_void).unwrap();
            let p = program_of(std::ptr::null_mut(), &owned, 7, &shader_hashes(owned.blobs()));
            assert_eq!((p.shaders, p.translated), ([fnv(&vs), 0], None));
            // a console GS (or an HS, a DS): never
            let gs = console(2, 4);
            d.PS = bytecode(&ps);
            d.GS = bytecode(&gs);
            let owned = own_graphics(&d as *const _ as *const c_void).unwrap();
            let p = program_of(std::ptr::null_mut(), &owned, 7, &shader_hashes(owned.blobs()));
            assert_eq!((p.shaders, p.translated), ([fnv(&vs), fnv(&ps)], Some(false)), "the GS's");
            d.GS = D3D12_SHADER_BYTECODE::default();
            d.HS = bytecode(&gs);
            let owned = own_graphics(&d as *const _ as *const c_void).unwrap();
            assert_eq!(program_of(std::ptr::null_mut(), &owned, 7, &shader_hashes(owned.blobs())).translated, Some(false), "the HS's");
            // a mesh stream: never
            let ms = console(1, 5);
            let owned = OwnedDesc::Stream(Box::new([0, 0]), Vec::new(), vec![ms.clone()], Some(0));
            let p = program_of(std::ptr::null_mut(), &owned, 7, &shader_hashes(owned.blobs()));
            assert_eq!((p.hash, p.kind, p.translated), (fnv(&ms), b'M', Some(false)));
            // hashes not given (or not the blobs'): the program's hashed as before
            let p = program_of(std::ptr::null_mut(), &owned, 7, &[]);
            assert_eq!(p.hash, fnv(&ms));
        }
    }
}

#[cfg(test)]
mod cache_report_tests {
    use super::*;

    #[test]
    fn reports_without_dxil_cache_statistics_still_deserialize() {
        let mut old = serde_json::to_value(D3d12Stats::default()).unwrap();
        old.as_object_mut().unwrap().remove("dxil_cache");
        let decoded: D3d12Stats = serde_json::from_value(old).unwrap();
        assert_eq!(
            decoded.dxil_cache,
            crate::gpu::recomp::dxc::CacheStats::default()
        );
    }
}

#[cfg(test)]
mod readback_routing_tests {
    use super::*;

    #[test]
    fn custom_write_back_only_stays_coherent_for_small_copy_dest_buffers() {
        let rb = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let custom_wb = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
        let gen_read = D3D12_RESOURCE_STATE_GENERIC_READ.0 as u32;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let none = D3D12_RESOURCE_FLAG_NONE;

        assert!(is_coherent_readback_buffer(&rb, copy_dest, none, 4 << 20));
        assert!(!is_coherent_readback_buffer(&rb, copy_dest, none, COHERENT_READBACK_MAX + 0x1_0000));
        assert!(is_cpu_readback_buffer(&rb, copy_dest, none));

        // General CUSTOM+WRITE_BACK buffers route to sparse VRAM, not coherent Window 3.
        assert!(!is_coherent_readback_buffer(&custom_wb, gen_read, none, 4 << 20));
        assert!(!is_cpu_readback_buffer(&custom_wb, gen_read, none));
        assert!(!is_coherent_readback_buffer(&custom_wb, copy_dest, uav, 4 << 20));
        assert!(!is_cpu_readback_buffer(&custom_wb, copy_dest, uav));

        // Small non-UAV COPY_DEST CUSTOM+WRITE_BACK buffers may use coherent Window 3; larger ones spill.
        assert!(is_coherent_readback_buffer(&custom_wb, copy_dest, none, 4 << 20));
        assert!(!is_coherent_readback_buffer(&custom_wb, copy_dest, none, COHERENT_CUSTOM_WB_MAX + 0x1_0000));
        assert!(is_cpu_readback_buffer(&custom_wb, copy_dest, none));
    }

    /// Bug #4: `place_console_buffer` coherent fallback must strip console-only resource flags
    /// and state bits before creating the cross-adapter placed resource.
    #[test]
    fn coherent_buffer_sanitizes_console_flags_and_state() {
        let raw_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0x10_0000,
            Width: 0x1_0000,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x101), // console layout
            Flags: D3D12_RESOURCE_FLAGS(0x0130_0000 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0),
            ..Default::default()
        };
        let console_state = 0x0010_0000usize | (D3D12_RESOURCE_STATE_COPY_DEST.0 as usize);

        let (clean, st) = sanitize_coherent_buffer(&raw_desc, console_state);
        assert_eq!(clean.Alignment, 0);
        assert_eq!(clean.Layout, D3D12_TEXTURE_LAYOUT_ROW_MAJOR);
        assert_eq!(
            clean.Flags,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
        );
        assert_eq!(st, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);

        // Verify against a real D3D12 device: raw console flags/state are rejected, sanitized succeeds.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.expect("D3D12 device");
            if let Ok(dev3) = dev.cast::<ID3D12Device3>() {
                use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
                let mem = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                assert!(!mem.is_null());
                if let Ok(heap) = dev3.OpenExistingHeapFromAddress::<ID3D12Heap>(mem) {
                    let mut unsanitized = raw_desc;
                    unsanitized.Flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
                    unsanitized.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                    unsanitized.Alignment = 0;
                    let mut r_bad: Option<ID3D12Resource> = None;
                    assert!(
                        dev.CreatePlacedResource(&heap, 0, &unsanitized, D3D12_RESOURCE_STATES(console_state as i32), None, &mut r_bad).is_err(),
                        "PC D3D12 must reject unsanitized console flags/state"
                    );
                    let mut r_ok: Option<ID3D12Resource> = None;
                    dev.CreatePlacedResource(&heap, 0, &clean, D3D12_RESOURCE_STATES(st as i32), None, &mut r_ok)
                        .expect("sanitized coherent buffer must succeed on PC D3D12");
                    assert!(r_ok.is_some());
                    drop(r_ok);
                    drop(heap);
                }
                assert_ne!(VirtualFree(mem, 0, MEM_RELEASE), 0);
            }
        }
    }

    /// Bug #5: `CopyDescriptors` and `CopyDescriptorsSimple` must remap `XBOX_EXTRA_CBV_SRV_UAV`
    /// (`4`) to `D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV` (`0`) on both console and PC paths.
    #[test]
    fn copy_descriptors_remaps_xbox_extra_cbv_srv_uav_to_pc_enum() {
        use std::cell::RefCell;

        assert_eq!(pc_heap_type(XBOX_EXTRA_CBV_SRV_UAV), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32);
        assert_eq!(pc_heap_type(0), 0);
        assert_eq!(pc_heap_type(1), 1);
        assert_eq!(pc_heap_type(2), 2);
        assert_eq!(pc_heap_type(3), 3);

        thread_local! {
            static SIMPLE_TYPES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
            static RANGE_TYPES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
        }

        unsafe extern "system" fn fake_copy_simple(_this: *mut c_void, _n: u32, _dst: u64, _src: u64, ty: u32) {
            SIMPLE_TYPES.with(|v| v.borrow_mut().push(ty));
        }
        #[allow(clippy::too_many_arguments)]
        unsafe extern "system" fn fake_copy_ranges(
            _this: *mut c_void,
            _nd: u32,
            _dsts: *const u64,
            _dsizes: *const u32,
            _ns: u32,
            _srcs: *const u64,
            _ssizes: *const u32,
            ty: u32,
        ) {
            RANGE_TYPES.with(|v| v.borrow_mut().push(ty));
        }

        #[repr(C)]
        struct FakeDev {
            vt: *const usize,
        }

        let mut orig_vt = [0usize; 32];
        orig_vt[23] = fake_copy_ranges as usize;
        orig_vt[24] = fake_copy_simple as usize;
        let (_ext_vt, ext) = test_ext_table(&orig_vt);
        let mut dev = FakeDev { vt: ext };
        let dev_ptr = &mut dev as *mut FakeDev as *mut c_void;

        SIMPLE_TYPES.with(|v| v.borrow_mut().clear());
        RANGE_TYPES.with(|v| v.borrow_mut().clear());

        unsafe {
            // Non-console PC fallback paths
            dev_copy_descriptors_simple_x(dev_ptr, 1, 0x1000, 0x2000, XBOX_EXTRA_CBV_SRV_UAV);
            dev_copy_descriptors_simple_x(dev_ptr, 1, 0x1000, 0x2000, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32);
            let (d, s, sz) = ([0x1000u64], [0x2000u64], [1u32]);
            dev_copy_descriptors_x(dev_ptr, 1, d.as_ptr(), sz.as_ptr(), 1, s.as_ptr(), sz.as_ptr(), XBOX_EXTRA_CBV_SRV_UAV);
            dev_copy_descriptors_x(dev_ptr, 1, d.as_ptr(), sz.as_ptr(), 1, s.as_ptr(), sz.as_ptr(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV.0 as u32);

            // Console-slot paths (`copy_console_slots` invoked from both Simple and Ranges)
            let heap_obj = 0x5555_DEADusize;
            if crate::gpu::uma::get().is_some()
                && super::super::console_heap::register(heap_obj, 4, 0x10_0000, 0, 32, false, false, false)
            {
                let start = super::super::console_heap::start(heap_obj).unwrap();
                let dst_h = start + super::super::console_heap::SLOT as u64;
                dev_copy_descriptors_simple_x(dev_ptr, 1, dst_h, start, XBOX_EXTRA_CBV_SRV_UAV);
                let (cd, cs, csz) = ([dst_h], [start], [1u32]);
                dev_copy_descriptors_x(dev_ptr, 1, cd.as_ptr(), csz.as_ptr(), 1, cs.as_ptr(), csz.as_ptr(), XBOX_EXTRA_CBV_SRV_UAV);
                super::super::console_heap::unregister(heap_obj);

                SIMPLE_TYPES.with(|v| assert_eq!(*v.borrow(), vec![0, 1, 0, 0]));
            } else {
                SIMPLE_TYPES.with(|v| assert_eq!(*v.borrow(), vec![0, 1]));
            }
            RANGE_TYPES.with(|v| assert_eq!(*v.borrow(), vec![0, 2]));
        }
    }

    /// Bug #6: `Kind::DmaList` must install `cl_release` so releasing a DMA command list removes
    /// its entry from `list_x::LISTS`.
    #[test]
    fn dma_list_release_cleans_up_list_state() {
        assert!(
            overrides(Kind::DmaList).iter().any(|&(name, f)| name == "Release" && f == cl_release as usize),
            "Kind::DmaList must override Release with cl_release"
        );

        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.expect("D3D12 device");
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).expect("copy alloc");
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None).expect("copy list");
            let raw = list.into_raw();
            let key = raw as usize;

            // Mirror `device_x::create_list`: adopt as CommandList, track via `list_x::on_create`,
            // then re-adopt as `Kind::DmaList`.
            adopt(raw, Kind::CommandList);
            super::super::list_x::on_create(raw, alloc.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COPY);
            readopt(raw, Kind::DmaList);
            assert!(super::super::list_x::has_list_state(key), "DMA list must be tracked in list_x::LISTS");

            // Invoke Release through the adopted vtable slot 2.
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt(raw).add(2));
            assert_eq!(release(raw), 0);
            // (where the last Release of a list is held until the queues are past its work, its
            // state goes when the list really does – `late_release`)
            let t = std::time::Instant::now();
            while super::super::list_x::has_list_state(key) && t.elapsed().as_secs() < 10 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(!super::super::list_x::has_list_state(key), "releasing DMA list must remove its list_x::LISTS entry");
        }
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    // a fake adopted queue: the extension vtable's word before slot 0 points at the PC table
    unsafe extern "system" fn get_desc(_: *mut c_void, out: usize) -> usize {
        let d = [1u32, 2, 3, 4];
        std::ptr::copy_nonoverlapping(d.as_ptr() as *const u8, out as *mut u8, 16);
        out
    }
    unsafe extern "system" fn signal(_: *mut c_void, _: usize, _: usize) -> i32 {
        0
    }

    /// Queue #18 before the layout is known writes 8 bytes; after a Signal at #14 (the older
    /// layout) it is GetDesc with all 16.
    #[test]
    fn queue_slot_18_before_the_layout_is_known_writes_8_bytes() {
        let mut pc = [0usize; 32];
        pc[14] = signal as usize;
        pc[18] = get_desc as usize;
        let mut ext = [0usize; HDR + 1];
        ext[0] = pc.as_ptr() as usize;
        let vtbl = ext.as_ptr() as usize + 8 * HDR;
        let mut obj = [vtbl];
        let this = obj.as_mut_ptr() as *mut c_void;
        let fence = 0x5EED_0000usize;
        QUEUE_SHIFTED.store(false, Ordering::Release);
        QUEUE_OLDER.store(false, Ordering::Release);
        unsafe {
            let mut out = [0xAAAA_AAAAu32; 4];
            let r = queue_dispatch(18, this, out.as_mut_ptr() as usize, 0, 0, 0);
            assert_eq!(r, out.as_ptr() as usize);
            assert_eq!(out, [1, 2, 0xAAAA_AAAA, 0xAAAA_AAAA], "only the first 8 bytes");
            FENCES.write().unwrap().push(fence);
            queue_dispatch(14, this, fence, 1, 0, 0);
            FENCES.write().unwrap().retain(|&f| f != fence);
            // (a stand-in: no other thread may ask its value)
            super::super::fence_x::forget_for_test(fence);
            assert!(QUEUE_OLDER.load(Ordering::Acquire) && !QUEUE_SHIFTED.load(Ordering::Acquire));
            let mut out = [0xAAAA_AAAAu32; 4];
            queue_dispatch(18, this, out.as_mut_ptr() as usize, 0, 0, 0);
            assert_eq!(out, [1, 2, 3, 4], "older layout: the whole description");
        }
        QUEUE_OLDER.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod srv_tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM_SRGB;

    #[test]
    fn a_cube_view_becomes_the_cube_array_of_one_cube() {
        let cube = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_BC1_UNORM_SRGB,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            Shader4ComponentMapping: 0x1688,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV { MostDetailedMip: 2, MipLevels: 3, ResourceMinLODClamp: 1.5 },
            },
        };
        let v = cube_as_cube_array(&cube).expect("a cube view is rewritten");
        assert_eq!(v.ViewDimension, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY);
        assert_eq!((v.Format, v.Shader4ComponentMapping), (DXGI_FORMAT_BC1_UNORM_SRGB, 0x1688), "format and mapping kept");
        let a = unsafe { v.Anonymous.TextureCubeArray };
        assert_eq!((a.MostDetailedMip, a.MipLevels, a.First2DArrayFace, a.NumCubes), (2, 3, 0, 1));
        assert_eq!(a.ResourceMinLODClamp, 1.5);

        // a cube array and every other view are forwarded as the title made them
        let mut array = cube;
        array.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
        array.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV { NumCubes: 2, ..Default::default() };
        assert!(cube_as_cube_array(&array).is_none());
        let mut d2 = cube;
        d2.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        assert!(cube_as_cube_array(&d2).is_none());
    }
}

#[cfg(test)]
mod console_format_query_tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    #[test]
    fn console_formats_are_asked_as_the_pcs() {
        for (console, pc) in [(116u32, 10u32), (117, 10), (118, 45), (119, 46), (120, 47)] {
            let mut d = [0u32; 3];
            d[0] = console;
            let back = unsafe { console_format_query(D3D12_FEATURE_FORMAT_SUPPORT.0, d.as_mut_ptr() as *mut u8, 12) };
            assert_eq!((back, d[0]), (Some(console), pc));
        }
        // a PC format, or a feature without one: untouched
        let mut d = [45u32, 0, 0];
        assert_eq!(unsafe { console_format_query(D3D12_FEATURE_FORMAT_SUPPORT.0, d.as_mut_ptr() as *mut u8, 12) }, None);
        let mut d = [118u32; 16];
        assert_eq!(unsafe { console_format_query(D3D12_FEATURE_D3D12_OPTIONS.0, d.as_mut_ptr() as *mut u8, 64) }, None);
        assert_eq!(d[0], 118);
        assert_eq!(unsafe { console_format_query(D3D12_FEATURE_FORMAT_INFO.0, std::ptr::null_mut(), 8) }, None);
    }

    /// A hardware device (None: no D3D12 GPU here – skipped).
    fn device() -> Option<ID3D12Device> {
        let mut dev: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.ok()?;
        dev
    }

    /// CheckFeatureSupport of the PC device as `dev_check_feature_support` reaches it (vtable #13).
    fn pc_check(dev: &ID3D12Device) -> CheckFeatureSupportFn {
        unsafe { std::mem::transmute(*(*(dev.as_raw() as *const *const usize)).add(13)) }
    }

    /// GPU: the queries a title makes of D16_UNORM_S8_UINT (118) and its family succeed with the
    /// PC format's answers, and the caller's format field is the console's again. Asked as is, the
    /// PC has no such format.
    #[test]
    fn gpu_console_depth_formats_are_supported() {
        let Some(dev) = device() else { return };
        let (this, f) = (dev.as_raw(), pc_check(&dev));
        // the gap: the PC's own answer (unless another test adopted a device, and the vtable it
        // shares with this one already holds `dev_check_feature_support`)
        if f as usize != dev_check_feature_support as usize {
            let mut raw = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: DXGI_FORMAT(118), ..Default::default() };
            let hr = unsafe { f(this, D3D12_FEATURE_FORMAT_SUPPORT.0, &mut raw as *mut _ as *mut u8, size_of_val(&raw) as u32) };
            assert!(hr < 0 || raw.Support1.0 == 0, "the PC knows format 118 ({hr:#x}, {:#x})", raw.Support1.0);
        }

        for (format, need) in [
            (118, D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL),
            (119, D3D12_FORMAT_SUPPORT1_SHADER_LOAD),
            (120, D3D12_FORMAT_SUPPORT1_SHADER_LOAD),
            (116, D3D12_FORMAT_SUPPORT1_RENDER_TARGET),
            (117, D3D12_FORMAT_SUPPORT1_RENDER_TARGET),
        ] {
            let mut s = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: DXGI_FORMAT(format), ..Default::default() };
            let hr = unsafe { check_feature_support_x(f, this, D3D12_FEATURE_FORMAT_SUPPORT.0, &mut s as *mut _ as *mut u8, size_of_val(&s) as u32) };
            assert!(hr >= 0, "FORMAT_SUPPORT {format}: {hr:#x}");
            assert_eq!(s.Format.0, format as i32, "the caller's format");
            assert!(s.Support1.0 & need.0 != 0, "FORMAT_SUPPORT {format}: {:#x}", s.Support1.0);
        }

        let mut ms = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS { Format: DXGI_FORMAT(118), SampleCount: 4, ..Default::default() };
        let hr = unsafe { check_feature_support_x(f, this, D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS.0, &mut ms as *mut _ as *mut u8, size_of_val(&ms) as u32) };
        assert!(hr >= 0 && ms.NumQualityLevels >= 1, "MULTISAMPLE_QUALITY_LEVELS 118 ×4: {hr:#x} {}", ms.NumQualityLevels);
        assert_eq!((ms.Format.0, ms.SampleCount), (118, 4));

        let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: DXGI_FORMAT(118), PlaneCount: 0 };
        let hr = unsafe { check_feature_support_x(f, this, D3D12_FEATURE_FORMAT_INFO.0, &mut info as *mut _ as *mut u8, size_of_val(&info) as u32) };
        assert!(hr >= 0, "FORMAT_INFO 118: {hr:#x}");
        assert_eq!((info.Format.0, info.PlaneCount), (118, 2));

        // a PC format is asked as it is
        let mut s = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..Default::default() };
        assert!(unsafe { check_feature_support_x(f, this, D3D12_FEATURE_FORMAT_SUPPORT.0, &mut s as *mut _ as *mut u8, size_of_val(&s) as u32) } >= 0);
        assert_eq!(s.Format, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    /// GPU: allocation info of the console's 116 – 120 textures is a real size – the console's
    /// (XG), and the PC's for the resource made of the desc (`pc_resource_desc`), both sane.
    #[test]
    fn gpu_console_format_allocation_info_is_sane() {
        let Some(dev) = device() else { return };
        // (bytes a pixel at least, as XG lays them out: 119 alone is a plain 2-byte format, 120 alone
        // the stencil plane)
        for (format, flags, bytes) in [(118u32, 2u32, 3u64), (118, 0, 3), (119, 0, 2), (120, 0, 1), (116, 1, 4), (117, 1, 4)] {
            let mut x = [0u8; 0x38];
            x[0..4].copy_from_slice(&3u32.to_le_bytes());
            x[0x10..0x18].copy_from_slice(&1920u64.to_le_bytes());
            x[0x18..0x1C].copy_from_slice(&1080u32.to_le_bytes());
            x[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
            x[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
            x[0x20..0x24].copy_from_slice(&format.to_le_bytes());
            x[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
            x[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
            let t = crate::hle::xg::Texture::new(&x).unwrap_or_else(|hr| panic!("XG {format}: {hr:#x}"));
            let (size, align) = (t.size(), t.alignment());
            assert!(size >= 1920 * 1080 * bytes && size < 1 << 30 && align.is_power_of_two(), "XG {format}: {size:#x} {align:#x}");
            let d: D3D12_RESOURCE_DESC = unsafe { std::ptr::read_unaligned(super::super::device_x::pc_resource_desc(&x).as_ptr() as *const _) };
            let pc = unsafe { dev.GetResourceAllocationInfo(0, &[d]) };
            assert!(pc.SizeInBytes != u64::MAX && pc.SizeInBytes >= 1920 * 1080 * 4 && pc.Alignment > 0, "PC {format} as {}: {:#x}", d.Format.0, pc.SizeInBytes);
        }
    }

    #[test]
    fn shader_cache_session_device_override_and_dummy() {
        assert!(
            overrides(Kind::Device).iter().any(|&(name, f)| name == "CreateShaderCacheSession" && f == dev_create_shader_cache_session as usize),
            "Kind::Device must override CreateShaderCacheSession with dev_create_shader_cache_session"
        );

        let slots = console_slots(Kind::Device);
        assert!(slots.contains(&(73, super::super::device_x::create_command_list_x as usize)));
        assert!(slots.contains(&(74, super::super::device_x::register_page_pool_x as usize)));

        unsafe {
            let desc = D3D12_SHADER_CACHE_SESSION_DESC {
                MaximumInMemoryCacheEntries: 23,
                Version: 42,
                ..Default::default()
            };
            let desc_ptr = (&desc as *const D3D12_SHADER_CACHE_SESSION_DESC).cast();
            let dummy = create_dummy_shader_cache_session(std::ptr::null_mut(), desc_ptr);
            assert!(!dummy.is_null());

            // 1. QueryInterface (full COM inheritance hierarchy: IUnknown, ID3D12Object, ID3D12DeviceChild, ID3D12ShaderCacheSession)
            let mut out = std::ptr::null_mut();
            let qi: QiFn = std::mem::transmute(*(vt(dummy)));
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt(dummy).add(2));
            assert_eq!(qi(dummy, &std::mem::zeroed(), &mut out), E_NOINTERFACE);
            assert!(out.is_null());
            let to_crate_guid = |g: windows::core::GUID| GUID {
                data1: g.data1,
                data2: g.data2,
                data3: g.data3,
                data4: g.data4,
            };
            for base_iid in [
                to_crate_guid(windows::core::IUnknown::IID),
                to_crate_guid(ID3D12Object::IID),
                to_crate_guid(ID3D12DeviceChild::IID),
            ] {
                out = std::ptr::null_mut();
                assert_eq!(qi(dummy, &base_iid, &mut out), S_OK);
                assert_eq!(out, dummy);
                assert_eq!(release(dummy), 1);
            }
            let iid = super::super::device_x::IID_SHADER_CACHE_SESSION;
            assert_eq!(qi(dummy, &iid, &mut out), S_OK);
            assert_eq!(out, dummy);

            // 2. AddRef / Release
            let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt(dummy).add(1));
            assert_eq!(add_ref(dummy), 3);
            assert_eq!(release(dummy), 2);

            // 3. FindValue reports a cache miss and zeroes *val_size when provided.
            let find_value: unsafe extern "system" fn(*mut c_void, *const c_void, u32, *mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*vt(dummy).add(8));
            assert_eq!(find_value(dummy, std::ptr::null(), 0, std::ptr::null_mut(), std::ptr::null_mut()), CACHE_MISS);
            let mut probed_size = 0xDEAD_BEEFu32;
            assert_eq!(find_value(dummy, std::ptr::null(), 0, std::ptr::null_mut(), &mut probed_size), CACHE_MISS);
            assert_eq!(probed_size, 0);

            // 4. StoreValue (S_OK)
            let store_value: unsafe extern "system" fn(*mut c_void, *const c_void, u32, *const c_void, u32) -> HRESULT =
                std::mem::transmute(*vt(dummy).add(9));
            assert_eq!(store_value(dummy, std::ptr::null(), 0, std::ptr::null(), 0), S_OK);

            // 5. GetDesc uses the public D3D12 interface ABI.
            let session = ID3D12ShaderCacheSession::from_raw_borrowed(&dummy).unwrap();
            assert_eq!(session.GetDesc(), desc);
            let mut result = std::mem::MaybeUninit::<D3D12_SHADER_CACHE_SESSION_DESC>::uninit();
            let result_ptr = result.as_mut_ptr();
            assert_eq!(session_get_desc(result_ptr.cast(), dummy), result_ptr);
            assert_eq!(result.assume_init(), desc);
            assert_eq!(release(dummy), 1);
            assert_eq!(release(dummy), 0);

            // 6. dev_create_shader_cache_session under mac_host fallback
            let mut session_out = std::ptr::null_mut();
            if crate::util::mac_host() {
                let iid = super::super::device_x::IID_SHADER_CACHE_SESSION;
                let hr = dev_create_shader_cache_session(std::ptr::null_mut(), desc_ptr, &iid, &mut session_out);
                assert_eq!(hr, S_OK);
                assert!(!session_out.is_null());
                assert_eq!(release(session_out), 0);
            }
        }
    }
}

#[cfg(test)]
mod release_tests {
    use super::*;

    /// A fake adopted COM object: its own AddRef / Release count in `refs` (AddRef spins a
    /// little, which widens the window between the steps of the last-reference test); its end
    /// is counted in `ended`.
    #[repr(C)]
    struct Fake {
        vt: *const usize,
        refs: AtomicU32,
        ended: AtomicU32,
    }

    // SAFETY: `vt` points at a table leaked for the process and never written
    unsafe impl Sync for Fake {}

    unsafe extern "system" fn fake_qi(_this: *mut c_void, _iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        *out = std::ptr::null_mut();
        E_NOINTERFACE
    }

    unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
        let f = &*(this as *const Fake);
        for _ in 0..64 {
            std::hint::spin_loop();
        }
        f.refs.fetch_add(1, Ordering::SeqCst) + 1
    }

    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        let f = &*(this as *const Fake);
        let n = f.refs.fetch_sub(1, Ordering::SeqCst) - 1;
        if n == 0 {
            f.ended.fetch_add(1, Ordering::SeqCst);
        }
        n
    }

    /// The extended table of the fakes (kept for the process: the ledger may let them go late).
    fn table() -> *const usize {
        static T: OnceLock<usize> = OnceLock::new();
        *T.get_or_init(|| {
            let orig: &'static [usize] = Box::leak(vec![fake_qi as usize, fake_add_ref as usize, fake_release as usize].into_boxed_slice());
            let (storage, table) = test_ext_table(orig);
            std::mem::forget(storage);
            table as usize
        }) as *const usize
    }

    /// A fake with `refs` references, for the rest of the process.
    fn fake(refs: u32) -> &'static Fake {
        Box::leak(Box::new(Fake { vt: table(), refs: AtomicU32::new(refs), ended: AtomicU32::new(0) }))
    }

    /// Two last-but-one releases of one object at once: exactly one of them finds the last
    /// reference and the ledger holds it – never both missing it and the object ending inside
    /// the hook (which they did, without the stripe).
    #[test]
    fn concurrent_last_but_one_releases_always_hold() {
        super::super::late_release::init();
        if !super::super::late_release::defers(Kind::Resource) {
            return;
        }
        let _one = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        const N: usize = 10_000;
        let objs: &'static [&'static Fake] = Box::leak((0..N).map(|_| fake(2)).collect::<Vec<_>>().into_boxed_slice());
        let ready: &'static [AtomicUsize] = Box::leak((0..N).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>().into_boxed_slice());
        let returns: &'static [[AtomicU32; 2]] = Box::leak((0..N).map(|_| [AtomicU32::new(9), AtomicU32::new(9)]).collect::<Vec<_>>().into_boxed_slice());
        let threads: Vec<_> = (0..2)
            .map(|k| {
                std::thread::spawn(move || {
                    for i in 0..N {
                        // both threads at the same object at once
                        ready[i].fetch_add(1, Ordering::SeqCst);
                        while ready[i].load(Ordering::SeqCst) < 2 {
                            std::hint::spin_loop();
                        }
                        let p = objs[i] as *const Fake as *mut c_void;
                        let n = unsafe { hooked_release(p, Kind::Resource) };
                        returns[i][k].store(n, Ordering::SeqCst);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        for (i, r) in returns.iter().enumerate() {
            let mut got = [r[0].load(Ordering::SeqCst), r[1].load(Ordering::SeqCst)];
            got.sort_unstable();
            assert_eq!(got, [0, 1], "object {i}: one release sees another reference, the other is the last and is held");
        }
        if crate::util::mac_host() {
            // (they end on the ledger's thread, after the grace)
            let t = std::time::Instant::now();
            while objs.iter().any(|o| o.ended.load(Ordering::SeqCst) == 0) {
                assert!(t.elapsed().as_secs() < 20, "the ledger lets them all go");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
        assert!(objs.iter().all(|o| o.ended.load(Ordering::SeqCst) == 1 && o.refs.load(Ordering::SeqCst) == 0), "each ends once");
    }

    /// On the host's D3D12 (GPU-gated): AddRef and Release of every kind whose last Release is
    /// held give COM counts – what the last-reference test reads (an object whose counts did
    /// not add up would just go as it is, never held).
    #[test]
    fn every_held_kind_counts_its_references() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let counts = |raw: *mut c_void, what: &str| {
                let add: RefFn = std::mem::transmute(*vt(raw).add(1));
                let rel: RefFn = std::mem::transmute(*vt(raw).add(2));
                let a = add(raw);
                let b = add(raw);
                let r = rel(raw);
                let r2 = rel(raw);
                assert_eq!(b, a + 1, "{what}: AddRef counts");
                assert_eq!(r, a, "{what}: Release counts");
                assert_eq!(r2 + 1, a, "{what}: back where it was");
            };
            let mut res: Option<ID3D12Resource> = None;
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 65536,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut res).unwrap();
            counts(res.as_ref().unwrap().as_raw(), "resource");
            let mut heap: Option<ID3D12Heap> = None;
            let hd = D3D12_HEAP_DESC { SizeInBytes: 1 << 20, Properties: hp, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS };
            dev.CreateHeap(&hd, &mut heap).unwrap();
            counts(heap.as_ref().unwrap().as_raw(), "heap");
            let dh: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 16, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 })
                .unwrap();
            counts(dh.as_raw(), "descriptor heap");
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            counts(alloc.as_raw(), "command allocator");
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            counts(list.as_raw(), "command list");
            let mut qh: Option<ID3D12QueryHeap> = None;
            dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION, Count: 4, NodeMask: 0 }, &mut qh).unwrap();
            counts(qh.as_ref().unwrap().as_raw(), "query heap");
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC { Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE, ..Default::default() };
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
            let rs: ID3D12RootSignature = dev.CreateRootSignature(0, bytes).unwrap();
            counts(rs.as_raw(), "root signature");
            let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, ..Default::default() };
            let cs_desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 16, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 };
            let mut sig: Option<ID3D12CommandSignature> = None;
            dev.CreateCommandSignature(&cs_desc, None, &mut sig).unwrap();
            counts(sig.as_ref().unwrap().as_raw(), "command signature");
            match crate::gpu::recomp::dxc::compile("[numthreads(1,1,1)] void main() {}", "main", "cs_6_0", &[]) {
                Ok(cs) => {
                    let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&rs),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() },
                        ..Default::default()
                    };
                    let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&pd).unwrap();
                    counts(pso.as_raw(), "pipeline state");
                }
                Err(e) => crate::xlog_warn!("(no compute pipeline to count: {e})"),
            }
        }
    }

    /// A held object XCL keeps looking at (a texture kept in step: a clone, then its Release,
    /// every frame while it is registered) still goes, soon after its grace: with the touch on,
    /// each look moved it back before its grace was up, and GTA VI's world load piled up 8 GB.
    #[test]
    fn a_held_reference_xcl_keeps_looking_at_still_goes() {
        super::super::late_release::init();
        if !super::super::late_release::defers(Kind::Resource) || !crate::util::mac_host() {
            return;
        }
        let _one = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        let f = fake(1);
        let p = f as *const Fake as usize;
        TITLE_ADDRESS.lock().unwrap().get_or_insert_with(HashMap::new).insert(p, 0x7_5678_0000);
        assert_eq!(unsafe { hooked_release(p as *mut c_void, Kind::Resource) }, 0, "the title's last Release is held");
        // XCL looks at it every 10 ms while it is registered (as title_textures does under its
        // lock: once forgotten, it is not looked at again)
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let looker = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut looks = 0u32;
                while !stop.load(Ordering::SeqCst) {
                    let cloned = {
                        let g = TITLE_ADDRESS.lock().unwrap();
                        let registered = g.as_ref().is_some_and(|m| m.contains_key(&p));
                        if registered {
                            unsafe { fake_add_ref(p as *mut c_void) };
                        }
                        registered
                    };
                    if cloned {
                        looks += 1;
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        unsafe { hooked_release(p as *mut c_void, Kind::Resource) };
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                looks
            })
        };
        let t = std::time::Instant::now();
        while f.ended.load(Ordering::SeqCst) == 0 && t.elapsed().as_secs() < 5 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        stop.store(true, Ordering::SeqCst);
        let looks = looker.join().unwrap();
        assert!(looks > 0, "it was looked at while held");
        assert_eq!(f.ended.load(Ordering::SeqCst), 1, "let go once, while still being looked at, within 5 s (took {:?})", t.elapsed());
        assert_eq!(f.refs.load(Ordering::SeqCst), 0);
    }

    /// The ledger's reference goes as the last one only when no other is left: with one more
    /// (an XCL clone), only the ledger's goes and what XCL keeps by the object's address stays;
    /// the clone's Release is then the last, held in turn, and the object ends once.
    #[test]
    fn a_held_reference_is_the_last_only_when_no_other_is_left() {
        super::super::late_release::init();
        if !super::super::late_release::defers(Kind::Resource) || !crate::util::mac_host() {
            return;
        }
        let _one = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        let f = fake(2);
        let p = f as *const Fake as usize;
        TITLE_ADDRESS.lock().unwrap().get_or_insert_with(HashMap::new).insert(p, 0x7_1234_0000);
        let kept = || TITLE_ADDRESS.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&p));
        unsafe { release_held(p, Kind::Resource) };
        assert_eq!(f.refs.load(Ordering::SeqCst), 1, "only the ledger's reference went");
        assert_eq!(f.ended.load(Ordering::SeqCst), 0);
        assert!(kept(), "what XCL keeps of it stays while it lives");
        assert_eq!(unsafe { hooked_release(p as *mut c_void, Kind::Resource) }, 0, "the clone's Release is the last");
        assert_eq!(f.ended.load(Ordering::SeqCst), 0, "held, not ended in the hook");
        assert!(kept());
        let t = std::time::Instant::now();
        while f.ended.load(Ordering::SeqCst) == 0 {
            assert!(t.elapsed().as_secs() < 10, "let go");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(f.ended.load(Ordering::SeqCst), 1, "ended once");
        assert!(!kept(), "forgotten before its end");
    }

    /// A buffer the title placed that got a PC resource of its own leaves the census of such
    /// buffers with its last Release: on the Mac when the ledger lets it go (on its worker, where
    /// a test's `outside::on` is not), elsewhere inside the hook.
    #[test]
    fn a_placed_buffer_leaves_the_census_with_its_release() {
        use super::super::outside;
        super::super::late_release::init();
        let _census = outside::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _one = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        let f = fake(1);
        let p = f as *const Fake as usize;
        set_test_title_address(p, Some(0x7_6543_0000));
        outside::note_for_test(p, 0x7_6543_0000, 4096);
        assert!(outside::in_census_for_test(p));
        assert_eq!(unsafe { hooked_release(p as *mut c_void, Kind::Resource) }, 0, "the title's last Release");
        let t = std::time::Instant::now();
        while outside::in_census_for_test(p) || f.ended.load(Ordering::SeqCst) == 0 {
            assert!(t.elapsed().as_secs() < 10, "its census entry went with its release (in the census: {})", outside::in_census_for_test(p));
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(f.ended.load(Ordering::SeqCst), 1, "ended once");
        assert!(!outside::in_census_for_test(p));
    }
}

#[cfg(test)]
mod outside_view_tests {
    use super::super::outside::{self, EmptyView, Noted};
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};

    unsafe extern "system" fn no_srv(_this: *mut c_void, _res: *mut c_void, _desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC, _cpu: u64) {}

    unsafe extern "system" fn no_uav(_this: *mut c_void, _res: *mut c_void, _counter: *mut c_void, _desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC, _cpu: u64) {}

    /// A view by address as devices #70 and #71 take it: the PC's view desc, the GPU address at 0x28.
    fn view_at<T: Copy>(desc: &T, va: u64) -> [u8; 0x40] {
        let mut b = [0u8; 0x40];
        let n = std::mem::size_of::<T>().min(0x28);
        unsafe { std::ptr::copy_nonoverlapping(desc as *const T as *const u8, b.as_mut_ptr(), n) };
        b[0x28..0x30].copy_from_slice(&va.to_le_bytes());
        b
    }

    /// Each view given an empty descriptor is noted with its kind – buffer SRV or UAV, CBV – and
    /// the title memory its V# would have named (its elements as the V# has them, none without a
    /// title address); views by address of buffers outside unified memory with their V#'s base,
    /// and texture views by address XCL could make no texture for. Views of unified memory, null
    /// views and views at address 0 are not.
    #[test]
    fn empty_views_are_noted_by_kind_with_their_title_memory() {
        let _g = outside::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(u) = crate::gpu::uma::get() else { return };
        let Some(inside) = (0..u.windows()).map(|k| u.window(k)).find(|w| w.1 > 0x20_0000).map(|w| w.0 + 0x10_0000) else { return };
        if u.contains(0x8470_0000) {
            return crate::gpu::recomp::runner::skip_config("a window over 0x84700000");
        }
        unsafe {
            let out = VirtualAlloc(std::ptr::null(), 1 << 20, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert_ne!(out, 0, "a reservation outside the windows");
            // (a stand-in resource with a title address – a UAV view never looks at its resource –
            // and one without – an SRV view looks at it only when it has one)
            let (with_ta, without) = (0x7D0D_1000usize, 0x7D0D_2000usize);
            struct Undo(usize, usize);
            impl Drop for Undo {
                fn drop(&mut self) {
                    set_test_title_address(self.0, None);
                    unsafe { VirtualFree(self.1 as *mut c_void, 0, MEM_RELEASE) };
                }
            }
            let _undo = Undo(with_ta, out);
            set_test_title_address(with_ta, Some(out));
            // a device whose CreateShaderResourceView and CreateUnorderedAccessView do nothing
            let mut orig = vec![0usize; 20];
            orig[18] = no_srv as usize;
            orig[19] = no_uav as usize;
            let (_table, vt) = test_ext_table(&orig);
            let mut object = vt as usize;
            let dev = &mut object as *mut usize as *mut c_void;
            let _ = outside::take_noted_for_test();
            let before = outside::views().by_address;
            assert_eq!(buffer_view(with_ta, DXGI_FORMAT_R32_TYPELESS, 4, 16, 0, true, true), [0; 4]);
            assert_eq!(buffer_view(with_ta, DXGI_FORMAT_R16G16B16A16_FLOAT, 4, 3, 0, false, true), [0; 4], "a typed view: 8-byte elements");
            assert_eq!(buffer_view(without, DXGI_FORMAT_UNKNOWN, 0, 8, 16, false, false), [0; 4]);
            assert_eq!(cbv_view(out as u64 + 0x100, 256), crate::gpu::desc::cbv_words(0, 0));
            assert_eq!(cbv_view(inside as u64, 256), crate::gpu::desc::cbv_words(inside as u64, 256), "a CBV of unified memory");
            let _ = buffer_words_at(0x8470_0000, DXGI_FORMAT_R32_TYPELESS, 0, 16, 0, true);
            let _ = buffer_words_at(out as u64 + 0x4000, DXGI_FORMAT_R32_TYPELESS, 2, 16, 0, true);
            let _ = buffer_words_at(inside as u64, DXGI_FORMAT_R32_TYPELESS, 0, 16, 0, true);
            let _ = buffer_words_at(0, DXGI_FORMAT_R32_TYPELESS, 5, 16, 0, true);
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 } },
            };
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, ..Default::default() };
            // (no resource desc: no texture can be made at the address)
            for va in [out as u64 + 0x2_0000, 0] {
                dev_create_srv_at_x(dev, std::ptr::null(), view_at(&srv, va).as_ptr(), 0);
                dev_create_uav_at_x(dev, std::ptr::null(), view_at(&uav, va).as_ptr(), 0);
            }
            let after = outside::views().by_address;
            assert_eq!(
                outside::take_noted_for_test(),
                vec![
                    Noted::Empty(EmptyView::BufferUav, Some((out + 0x10, 64)), None),
                    Noted::Empty(EmptyView::BufferUav, Some((out + 0x20, 24)), None),
                    Noted::Empty(EmptyView::BufferSrv, None, None),
                    Noted::Empty(EmptyView::Cbv, Some((out + 0x100, 256)), None),
                    Noted::ByAddress(0x8470_0000),
                    Noted::ByAddress(out as u64 + 0x4008),
                    Noted::NoTexture,
                    Noted::NoTexture,
                ]
            );
            let low = u64::from(out as u64 + 0x4008 < 1 << 32);
            assert_eq!(std::array::from_fn::<u64, 3, _>(|k| after[k] - before[k]), [2, 1 + low, 2], "views by address counted (no other test makes them)");
        }
    }

    /// XCL's record of the views it writes names a buffer view's memory as an empty one of it is
    /// counted (`view_memory`, `buffer_view`'s element sizes: raw, typed, structured); none without
    /// a title address.
    #[test]
    fn a_buffer_view_s_recorded_memory_is_what_its_empty_view_names() {
        let _g = outside::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // (a stand-in resource: a UAV view never looks at it; an address no window holds)
        let res = 0x7F0F_7000usize;
        if crate::gpu::uma::get().is_some_and(|u| u.contains(0x5F_0000_0000)) {
            return crate::gpu::recomp::runner::skip_config("a window over 0x5f00000000");
        }
        set_test_title_address(res, Some(0x5F_0000_0000));
        let _ = outside::take_noted_for_test();
        for (format, first, n, stride, raw) in [(DXGI_FORMAT_R32_TYPELESS, 4, 16, 0, true), (DXGI_FORMAT_R16G16B16A16_FLOAT, 4, 3, 0, false), (DXGI_FORMAT_UNKNOWN, 2, 8, 24, false)] {
            assert_eq!(buffer_view(res, format, first, n, stride, raw, true), [0; 4]);
            let named = view_memory(res, format, first, n, stride, raw);
            assert!(named.is_some());
            assert_eq!(outside::take_noted_for_test(), vec![Noted::Empty(EmptyView::BufferUav, named, None)], "{format:?}");
        }
        assert_eq!(view_memory(res, DXGI_FORMAT_UNKNOWN, 2, 8, 24, false), Some((0x5F_0000_0030, 192)));
        set_test_title_address(res, None);
        assert_eq!(view_memory(res, DXGI_FORMAT_R32_TYPELESS, 0, 16, 0, true), None, "no title address");
    }

    /// A view of a shape XCL cannot describe is noted with whether its resource is a buffer – a
    /// NULL desc of one – and whether that buffer is in unified memory; a view with a shape is not.
    #[test]
    fn views_of_shapes_xcl_cannot_describe_are_noted_with_their_resource() {
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let make = |d: &D3D12_RESOURCE_DESC| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).expect("a committed resource");
                r.unwrap()
            };
            let sample = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
            let buffer = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 65536, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: sample,
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
            };
            let texture = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 4, Height: 4, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: sample, ..Default::default()
            };
            let (buf, buf2, tex) = (make(&buffer), make(&buffer), make(&texture));
            // (`buf2` a console buffer in unified memory until the test ends – before the buffers go)
            struct Undo(usize);
            impl Drop for Undo {
                fn drop(&mut self) {
                    set_test_console_buffer(self.0, None);
                }
            }
            set_test_console_buffer(buf2.as_raw() as usize, Some((0x1000, 65536)));
            let _undo = Undo(buf2.as_raw() as usize);
            let _ = outside::take_noted_for_test();
            assert!(shape_or_count(&buf, false, DXGI_FORMAT_UNKNOWN, resource_dim_to_view(&buf.GetDesc()), 1, 1).is_none(), "a NULL desc of a buffer");
            assert!(shape_or_count(&buf2, true, DXGI_FORMAT_UNKNOWN, 1, 1, 1).is_none());
            assert!(shape_or_count(&tex, true, DXGI_FORMAT_UNKNOWN, 4, 1, 1).is_some(), "a 2D texture's view has a shape");
            assert!(shape_or_count(&tex, false, DXGI_FORMAT_UNKNOWN, 0, 1, 1).is_none(), "a dimension XCL does not know");
            assert_eq!(
                outside::take_noted_for_test(),
                vec![
                    Noted::Empty(EmptyView::SrvShape, None, Some(false)),
                    Noted::Empty(EmptyView::UavShape, None, Some(true)),
                    Noted::Empty(EmptyView::SrvShape, None, None),
                ]
            );
        }
    }
}

#[cfg(test)]
mod view_census_tests {
    use super::super::{console_heap, outside, view_census};
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    unsafe extern "system" fn no_srv(_this: *mut c_void, _res: *mut c_void, _desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC, _cpu: u64) {}

    unsafe extern "system" fn no_uav(_this: *mut c_void, _res: *mut c_void, _counter: *mut c_void, _desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC, _cpu: u64) {}

    unsafe extern "system" fn no_copy(_this: *mut c_void, _n: u32, _dst: u64, _src: u64, _ty: u32) {}

    #[allow(clippy::too_many_arguments)]
    unsafe extern "system" fn no_copies(_this: *mut c_void, _nd: u32, _dsts: *const u64, _dsizes: *const u32, _ns: u32, _srcs: *const u64, _ssizes: *const u32, _ty: u32) {}

    /// A view by address as devices #70 and #71 take it: the PC's view desc, the GPU address at 0x28.
    fn view_at<T: Copy>(desc: &T, va: u64) -> [u8; 0x40] {
        let mut b = [0u8; 0x40];
        let n = std::mem::size_of::<T>().min(0x28);
        unsafe { std::ptr::copy_nonoverlapping(desc as *const T as *const u8, b.as_mut_ptr(), n) };
        b[0x28..0x30].copy_from_slice(&va.to_le_bytes());
        b
    }

    /// Views made through the device's hooks name their texture in the view census's map: an SRV
    /// and a UAV of views-by-address textures (MADE's) counted named; a CopyDescriptorsSimple of a
    /// slot (the PC's copy, the shared heap's and the slot's words) names it in the copy; a slot
    /// overwritten with another texture, a null view or a buffer's: the old texture named no more;
    /// a 2D UAV of a texture that cannot have one: the null view, and the SRV beside it; views and
    /// copies into a heap that is not a console heap: counted; the heap unregistered: its slots name
    /// nothing in the title's heaps, the shared heap's only in a released range (M3, M13-M16). A
    /// device whose PC view and copy calls do nothing; the shared heap's real copies from a CPU-only
    /// heap of null SRVs; this thread's map (`names_for_test`).
    #[test]
    fn views_made_through_the_device_name_their_texture_in_the_map() {
        let _one = console_heap::SHARED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        // (views by address and empty views: `outside`'s exact counts are its own tests')
        let _views = outside::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if crate::gpu::uma::get().is_none() {
            return;
        }
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            if !console_heap::shared_heap(dev.as_ref().expect("D3D12 device")) {
                return crate::gpu::recomp::runner::skip_config("no shared shader-visible heap");
            }
            let dev = console_heap::shared_device_for_test().expect("the shared heap's device");
            let sample = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
            let texture = |flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: sample,
                Flags: flags,
                ..Default::default()
            };
            let buffer = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 65536,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: sample,
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let make = |d: &D3D12_RESOURCE_DESC| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).expect("a committed resource");
                r.unwrap()
            };
            // V and U: views-by-address textures (U can have a UAV); W: one that cannot; a buffer
            let (tv, tu, tw, tb) = (make(&texture(D3D12_RESOURCE_FLAG_NONE)), make(&texture(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)), make(&texture(D3D12_RESOURCE_FLAG_NONE)), make(&buffer));
            let (v, u, w, b) = (tv.as_raw() as usize, tu.as_raw() as usize, tw.as_raw() as usize, tb.as_raw() as usize);
            // the title's PC heap: CPU-only, 2 descriptors a slot, null SRVs in all (what the shared
            // heap's copies read)
            let pc: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 16, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 }).expect("a CPU-only heap");
            let cpu = pc.GetCPUDescriptorHandleForHeapStart().ptr as u64;
            let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let null = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 0, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
            };
            for k in 0..16u64 {
                dev.CreateShaderResourceView(None, Some(&null), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + k * inc as u64) as usize });
            }
            let obj = 0x7A1E_2900usize;
            assert!(console_heap::register(obj, 8, cpu, 0, inc, false, true, false));
            let start = console_heap::start(obj).unwrap();
            let at = |k: u64| start + k * console_heap::SLOT as u64;
            let s: Vec<console_heap::Slot> = (0..4).map(|k| console_heap::slot(at(k)).unwrap()).collect();
            if s.iter().any(|x| x.shared_srv == 0) {
                console_heap::unregister(obj);
                return crate::gpu::recomp::runner::skip_config("the heap's slots have no place in the shared heap");
            }
            let first = s[0].index;
            let (m, window) = view_census::names_for_test(first, 16);
            // a device whose PC views and copies do nothing (the console heap's slots are what count)
            let mut orig = vec![0usize; 32];
            orig[18] = no_srv as usize;
            orig[19] = no_uav as usize;
            orig[23] = no_copies as usize;
            orig[24] = no_copy as usize;
            let (_table, vt) = test_ext_table(&orig);
            let mut object = vt as usize;
            let fake = &mut object as *mut usize as *mut c_void;
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 } },
            };
            let uav_array = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: 1, PlaneSlice: 0 } },
            };
            let uav_2d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, ..Default::default() };
            let buffer_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 16, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW } },
            };
            // MADE's textures for two views by address (an address and a resource desc each)
            let rdesc = {
                let mut x = [0u8; 0x38];
                x[0] = 3;
                x[0x10] = 4;
                x
            };
            let (va_v, va_u) = (0x7A1E_2000_0000u64, 0x7A1E_2001_0000u64);
            let made = |res: usize| ViewTexture { res, made: Some(super::super::device_x::MadeAs { how: super::super::device_x::Made::Committed, pc: 0x1_0000, kept: false }) };
            set_made_for_test(va_v, &rdesc, Some(made(v)));
            set_made_for_test(va_u, &rdesc, Some(made(u)));
            let views = [made(v), made(u), made(w)];
            let unnamed = |free: &[(u32, u32)]| view_census::unnamed_for_test(m, first + 16, free, &views);
            let sorted = |mut x: Vec<usize>| {
                x.sort_unstable();
                x
            };

            // an SRV by address in slot 0, a UAV (2D array) by address in slot 1
            let (view_v, view_u) = (view_at(&srv, va_v), view_at(&uav_array, va_u));
            dev_create_srv_at_x(fake, rdesc.as_ptr(), view_v.as_ptr(), at(0));
            dev_create_uav_at_x(fake, rdesc.as_ptr(), view_u.as_ptr(), at(1));
            assert_eq!(m.at(s[0].index), (v, v), "the SRV by address names MADE's texture in both heaps");
            assert_eq!((m.at(s[1].index), m.at(s[1].index + 1)), ((0, 0), (u, u)), "the UAV at the place after the slot's SRV");
            assert_eq!(unnamed(&[]), (sorted(vec![w]), 0), "both views by address named: only W (not viewed yet) unnamed");

            // slot 1 copied to slot 3 (CopyDescriptorsSimple: the PC's copy, the shared heap's, the words)
            dev_copy_descriptors_simple_x(fake, 1, at(3), at(1), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32);
            assert_eq!((m.at(s[3].index), m.at(s[3].index + 1)), ((0, 0), (u, u)), "the copy names U");
            let words = std::ptr::read(s[3].at as *const [u32; 8]);
            assert_eq!(words[0], s[3].index, "the slot's T# copied, renumbered for the copy");

            // slot 0 overwritten with W, slot 1's UAV with a null view, slot 3's with a buffer's
            dev_create_srv_x(fake, w as *mut c_void, &srv, at(0));
            dev_create_uav_x(fake, std::ptr::null_mut(), std::ptr::null_mut(), &uav_array, at(1));
            dev_create_uav_x(fake, b as *mut c_void, std::ptr::null_mut(), &buffer_uav, at(3));
            assert_eq!((m.at(s[0].index), m.at(s[1].index + 1), m.at(s[3].index + 1)), ((w, w), (0, 0), (b, b)));
            assert_eq!(unnamed(&[]), (sorted(vec![v, u]), 0), "V and U named no more, W named");

            // a 2D UAV of W (no UAV flag): a null UAV, and the SRV beside it names W; slot 0's SRV null
            dev_create_uav_x(fake, w as *mut c_void, std::ptr::null_mut(), &uav_2d, at(2));
            assert_eq!((m.at(s[2].index), m.at(s[2].index + 1)), ((w, w), (0, 0)));
            dev_create_srv_x(fake, std::ptr::null_mut(), std::ptr::null(), at(0));
            assert_eq!(m.at(s[0].index), (0, 0), "a null SRV");

            // views and a copy into a heap that is not a console heap: counted, not mapped
            dev_create_srv_x(fake, v as *mut c_void, &srv, cpu);
            dev_create_uav_x(fake, u as *mut c_void, std::ptr::null_mut(), &uav_array, cpu + inc as u64);
            dev_copy_descriptors_simple_x(fake, 2, cpu + 2 * inc as u64, cpu, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32);
            // CopyDescriptors (#23) there: a range of 2, then 3 ranges of one each (no sizes)
            let (dsts, srcs, two) = ([cpu + 4 * inc as u64], [cpu], [2u32]);
            dev_copy_descriptors_x(fake, 1, dsts.as_ptr(), two.as_ptr(), 1, srcs.as_ptr(), two.as_ptr(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32);
            let (dsts, srcs) = ([cpu + 6 * inc as u64, cpu + 7 * inc as u64, cpu + 8 * inc as u64], [cpu; 3]);
            dev_copy_descriptors_x(fake, 3, dsts.as_ptr(), std::ptr::null(), 3, srcs.as_ptr(), std::ptr::null(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32);
            assert_eq!(m.counts(), (0, 9), "2 views and copies of 2, 2 and 3 outside the console heaps");
            assert_eq!(unnamed(&[]), (sorted(vec![v, u]), 0));

            // the heap unregistered: its title heap's descriptors go, the shared heap's stay in a
            // released range
            console_heap::unregister(obj);
            assert!((first..first + 16).all(|i| m.at(i).0 == 0), "the heap's slots name nothing in the title's heaps");
            assert_eq!(m.at(s[2].index).1, w);
            assert_eq!(unnamed(&[(first, 16)]), (sorted(vec![v, u]), 1), "W only in a released range");
            drop(window);
            set_made_for_test(va_v, &rdesc, None);
            set_made_for_test(va_u, &rdesc, None);
        }
    }

    /// A view by address finds the texture MADE holds for its (address, desc) – its resource, as
    /// before MADE kept how each was made –, the desc's bytes past its flags left out; no texture
    /// for no desc or address 0.
    #[test]
    fn a_view_by_address_finds_made_s_texture() {
        let mut x = [0u8; 0x38];
        x[0] = 3;
        x[0x10] = 8;
        let va = 0x7A1E_2002_0000u64;
        set_made_for_test(va, &x, Some(ViewTexture { res: 0x7A1E_2E01, made: None }));
        let mut padded = x;
        padded[0x34..].fill(0xAB);
        // (an entry under the bytes as given: a key that kept them finds it instead of making a
        // texture on no device)
        set_made_for_test(va, &padded, Some(ViewTexture { res: 0x7A1E_2E02, made: None }));
        unsafe {
            let fake = std::ptr::null_mut();
            assert_eq!(resource_at(fake, x.as_ptr(), va) as usize, 0x7A1E_2E01);
            assert_eq!(resource_at(fake, padded.as_ptr(), va) as usize, 0x7A1E_2E01, "the bytes past the flags are not the key's");
            assert!(resource_at(fake, std::ptr::null(), va).is_null());
            assert!(resource_at(fake, x.as_ptr(), 0).is_null());
        }
        set_made_for_test(va, &padded, None);
        set_made_for_test(va, &x, None);
        let mut all = Vec::new();
        view_textures(&mut all);
        assert!(!all.iter().any(|t| t.res == 0x7A1E_2E01), "taken out");
    }

    /// E14 (A8's counting rule): `resource_at`'s insert into MADE says it replaced an entry only when
    /// that one held a texture (another thread's of the same view) – not for a new key, nor over a
    /// creation that failed (res 0); the record it is given is what MADE keeps. On a map of its own.
    #[test]
    fn made_s_insert_counts_only_a_texture_it_replaced() {
        use super::super::device_x::{Made, MadeAs};
        let mut m = HashMap::new();
        let mut desc = [0u8; 0x38];
        desc[0] = 3;
        let (k1, k2) = ((0x7A1E_E101_0000u64, desc), (0x7A1E_E102_0000u64, desc));
        let made = Some(MadeAs { how: Made::Committed, pc: 0x1_0000, kept: true });
        assert!(!insert_made(&mut m, k1, ViewTexture { res: 0, made: None }), "a new key");
        assert!(!insert_made(&mut m, k1, ViewTexture { res: 0x7A1E_E1A1, made }), "over a failed creation: nothing replaced");
        assert_eq!(m.get(&k1), Some(&ViewTexture { res: 0x7A1E_E1A1, made }), "the creation's record kept");
        assert!(insert_made(&mut m, k1, ViewTexture { res: 0x7A1E_E1A2, made: None }), "over a texture: replaced");
        assert!(!insert_made(&mut m, k2, ViewTexture { res: 0x7A1E_E1A3, made }), "another key");
        assert_eq!(m.len(), 2);
    }
}
