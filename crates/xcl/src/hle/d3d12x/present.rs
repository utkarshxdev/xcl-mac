//! Presentation for the real backend.
//!
//! Console titles do not use DXGI swap chains: they render into their own back buffers
//! and call `PresentX` – command queue slot 30, `PresentX(planeCount, planes, parameters)`
//! with plane 0 `{ u64 frame token; u32 resource count @8; ID3D12Resource** @0x10 }` (as
//! observed on Fortnite). XCL presents that resource in its own window at once and tells the
//! frame clock (`frame`) the token flipped.
//!
//! Until a title's first `PresentX`, a fallback guesses the frame: XCL remembers which
//! resource every RTV descriptor points to and the first render target of each command list,
//! and after ExecuteCommandLists presents the latest back-buffer-like render target – on a
//! call of another console-only queue method, or rate-limited after submissions.
//!
//! The back buffer is copied on the title's own queue (implicit promotion from
//! COMMON/PRESENT state, which consoles require before PresentX).

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

use windows::core::{Interface, HSTRING, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MonitorFromPoint, MONITORINFO, MONITOR_DEFAULTTONEAREST, MONITOR_DEFAULTTOPRIMARY, MONITOR_FROM_FLAGS};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::CreateEventW;
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::gpu::fence::{self, FenceError};
use crate::stubs::StubInfo;

static RTVS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
static LISTS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
static CANDIDATE: Mutex<Option<(usize, usize)>> = Mutex::new(None); // (queue, resource) – resource AddRef'd
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME_DUMP: Mutex<Option<FrameDumpSample>> = Mutex::new(None);
static BOUNDARIES: AtomicU64 = AtomicU64::new(0);
static LAST_BOUNDARY_MS: AtomicU64 = AtomicU64::new(0);
static HWND_RAW: AtomicIsize = AtomicIsize::new(0);
/// the title called PresentX: the fallback guessing is off
static PRESENTX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PRESENTX_LOCK: Mutex<()> = Mutex::new(());

pub const RETAIL_PLANE_STRIDE: usize = 72;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PlaneConfigState {
    plane_count: u32,
    stride: usize,
    requested_plane: usize,
    active_plane: usize,
    /// planes composed (0: one plane shown)
    composed: usize,
    width: u32,
    height: u32,
    format: i32,
}

static LAST_PLANE_CONFIG: Mutex<Option<PlaneConfigState>> = Mutex::new(None);

/// `XCL_PRESENT_PLANE=n`: the plane to show alone; unset or not a number: none (two planes or
/// more are composed – `present_x_frame`).
fn requested_plane_index() -> Option<usize> {
    std::env::var("XCL_PRESENT_PLANE").ok().and_then(|v| v.trim().parse::<usize>().ok())
}

/// The plane shown: the one asked for when the title presents that many, else plane 0.
fn selected_plane_index(requested: usize, plane_count: u32) -> usize {
    if requested < plane_count as usize { requested } else { 0 }
}

pub unsafe fn parse_plane(planes: *const u8, plane_index: usize, stride: usize) -> Option<(u64, usize)> {
    if planes.is_null() {
        return None;
    }
    let p = planes.add(plane_index * stride);
    if !crate::gpu::shader::readable(p as usize, 0x18) {
        return None;
    }
    let token = (p as *const u64).read_unaligned();
    let count = (p.add(8) as *const u32).read_unaligned();
    let list = (p.add(0x10) as *const usize).read_unaligned();
    let res = if count > 0 && crate::gpu::shader::readable(list, 8) {
        (list as *const usize).read_unaligned()
    } else {
        0
    };
    Some((token, res))
}

unsafe fn check_resource_desc_slot(res: usize) -> Result<(), &'static str> {
    use crate::gpu::shader::readable;

    if res == 0 {
        return Err("no resource");
    }
    if res % std::mem::align_of::<usize>() != 0 {
        return Err("resource pointer is misaligned");
    }
    // D3DMetal may put the object on a native heap even when its original vtable is in a PE
    // module. Use the same guarded read and XCL vtable check as the texture refresh path.
    let readable_object = readable(res, 8)
        || (crate::util::mac_host() && super::real::is_adopted_mac_texture(res as *mut c_void));
    if !readable_object {
        return Err("resource pointer is unreadable");
    }
    let vtable = *(res as *const usize);
    const GET_DESC_SLOT: usize = 10;
    const VTABLE_MIN_READABLE: usize = (GET_DESC_SLOT + 1) * std::mem::size_of::<usize>();
    if vtable % std::mem::align_of::<usize>() != 0 || !readable(vtable, VTABLE_MIN_READABLE) {
        return Err("resource vtable is misaligned or unreadable");
    }
    let get_desc = *((vtable as *const usize).add(GET_DESC_SLOT));
    // x64 code entry points need no pointer-size alignment.
    if !readable(get_desc, 1) {
        return Err("GetDesc entry is null or unreadable");
    }
    Ok(())
}

unsafe fn get_resource_desc(res: usize) -> Result<D3D12_RESOURCE_DESC, &'static str> {
    check_resource_desc_slot(res)?;
    let raw = res as *mut c_void;
    let r = ID3D12Resource::from_raw_borrowed(&raw).ok_or("no resource")?;
    Ok(r.GetDesc())
}

/// Command queue #30 PresentX(planeCount, planes, parameters). The planes composed, or the
/// selected plane's first resource, are the frame; every plane's token is flipped. Always
/// returns S_OK.
pub unsafe extern "system" fn present_x(queue: *mut c_void, plane_count: u32, planes: *const u8, _params: *const u8) -> i32 {
    let _xcl_api = crate::waitwatch::api("present::present_x");
    if plane_count == 0 || planes.is_null() || !crate::gpu::shader::readable(planes as usize, 0x18) {
        return 0;
    }
    let _present = PRESENTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tokens = present_x_frame(queue, plane_count, planes);
    for token in tokens {
        super::frame::mark_flipped(token);
    }
    0
}

unsafe fn present_x_frame(queue: *mut c_void, plane_count: u32, planes: *const u8) -> Vec<u64> {
    let frames = BOUNDARIES.fetch_add(1, Ordering::Relaxed) + 1;
    if frames % 300 == 0 {
        // the title's frame rate, for comparing runs (every 300 frames)
        static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let now = std::time::Instant::now();
        if let Some(t) = LAST.lock().unwrap().replace(now) {
            crate::xlog_info!("D3D12.X: {frames} frames presented, {:.1} fps over the last 300", 300.0 / (now - t).as_secs_f64());
            // what keeping title textures in step with the title's memory took in those frames
            crate::xlog_info!("D3D12.X: title textures over the last 300 frames: {}", super::title_textures::cost_since_last());
            // where the pages of title textures in GPU views came from so far
            if let Some(v) = super::title_textures::view_sources() {
                crate::xlog_info!("D3D12.X: title textures in GPU views, pages by source: {v}; {} page(s) mapped by the queue now", super::gpu_views::counts().0);
            }
        }
    }
    super::real::stop_if_device_removed();
    if !PRESENTX.swap(true, Ordering::Relaxed) {
        crate::xlog_info!("D3D12.X: PresentX – the title presents its own frames ({plane_count} plane(s))");
    }
    {
        // a change in the number of planes (the console's display composes them – a UI
        // plane over the game's): logged with the planes' raw words
        static LAST: AtomicU64 = AtomicU64::new(1);
        if LAST.swap(plane_count as u64, Ordering::Relaxed) != plane_count as u64 {
            let n = 9 * plane_count as usize;
            let words: Vec<u64> = if crate::gpu::shader::readable(planes as usize, 8 * n) { (0..n).map(|k| (planes as *const u64).add(k).read_unaligned()).collect() } else { Vec::new() };
            crate::xlog_info!("D3D12.X: PresentX now with {plane_count} plane(s): {words:x?}");
            for i in 0..plane_count.min(4) as usize {
                crate::xlog_info!("D3D12.X: PresentX plane {i}: {}", describe_plane(planes.add(i * PLANE_STRIDE)));
            }
        }
    }

    // `XCL_PRESENT_PLANE=n`: show plane n alone (what each plane holds); otherwise two planes or
    // more are composed as the console's display does. A plane asked for that has no resource or
    // one a swap chain cannot show falls back to plane 0.
    let pick = requested_plane_index();
    let requested_plane = pick.unwrap_or(0);
    let chosen_plane = selected_plane_index(requested_plane, plane_count);
    let stride = RETAIL_PLANE_STRIDE;
    let composed = if pick.is_none() && plane_count > 1 && enabled() { compose_planes(planes, plane_count) } else { Vec::new() };

    let mut tokens = Vec::with_capacity(plane_count as usize);
    for i in 0..plane_count as usize {
        let p = planes.add(i * stride);
        if crate::gpu::shader::readable(p as usize, 8) {
            let token = (p as *const u64).read_unaligned();
            if token != 0 && !tokens.contains(&token) {
                tokens.push(token);
            }
        }
    }
    if tokens.is_empty() && crate::gpu::shader::readable(planes as usize, 8) {
        let token = (planes as *const u64).read_unaligned();
        if token != 0 {
            tokens.push(token);
        }
    }

    let mut chosen_res = 0;
    let mut active_plane = chosen_plane;
    if let Some((_, r)) = parse_plane(planes, chosen_plane, stride) {
        if r != 0 {
            chosen_res = r;
        }
    }
    if (chosen_res == 0 || (chosen_plane != 0 && backbuffer_like(chosen_res).is_none())) && chosen_plane != 0 {
        if let Some((_, r)) = parse_plane(planes, 0, stride) {
            if r != 0 {
                chosen_res = r;
                active_plane = 0;
            }
        }
    }

    let active_desc = get_resource_desc(chosen_res);
    let (width, height, format) = active_desc
        .as_ref()
        .map(|d| (d.Width as u32, d.Height, d.Format.0))
        .unwrap_or_default();

    let config = PlaneConfigState {
        plane_count,
        stride,
        requested_plane,
        active_plane,
        composed: composed.len(),
        width,
        height,
        format,
    };
    let config_changed = {
        let mut last = LAST_PLANE_CONFIG.lock().unwrap_or_else(|e| e.into_inner());
        if *last != Some(config) {
            *last = Some(config);
            true
        } else {
            false
        }
    };
    if config_changed {
        crate::xlog_info!(
            "D3D12.X: PresentX plane configuration change: count={plane_count}, stride={stride}, requested_plane={requested_plane}, active_plane={active_plane}, composed={}, width={width}, height={height}, format={format}, presentation_enabled={}",
            composed.len(),
            enabled()
        );
        for i in 0..plane_count as usize {
            let p = planes.add(i * stride);
            if crate::gpu::shader::readable(p as usize, 0x18) {
                let tok = (p as *const u64).read_unaligned();
                let cnt = (p.add(8) as *const u32).read_unaligned();
                let lst = (p.add(0x10) as *const usize).read_unaligned();
                let r_i = if cnt > 0 && crate::gpu::shader::readable(lst, 8) {
                    (lst as *const usize).read_unaligned()
                } else {
                    0
                };
                match get_resource_desc(r_i) {
                    Ok(d) => crate::xlog_info!(
                        "D3D12.X: Plane {i}: token={tok:#x}, count={cnt}, resource={r_i:#x}, {}x{}, dimension={}, layers={}, format={}, samples={}, presentable={}",
                        d.Width, d.Height, d.Dimension.0, d.DepthOrArraySize, d.Format.0, d.SampleDesc.Count, is_backbuffer_desc(&d)
                    ),
                    Err(reason) => crate::xlog_info!(
                        "D3D12.X: Plane {i}: token={tok:#x}, count={cnt}, resource={r_i:#x}, descriptor unavailable ({reason})"
                    ),
                }
            }
        }
        // A single-plane caller only needs to supply the fields through the resource list.
        let n = if plane_count == 1 { 3 } else { (stride / 8) * plane_count as usize };
        let words: Vec<u64> = (0..n)
            .take_while(|&k| crate::gpu::shader::readable((planes as usize) + 8 * k, 8))
            .map(|k| (planes as *const u64).add(k).read_unaligned())
            .collect();
        crate::xlog_info!("D3D12.X: PresentX raw plane words: {words:x?}");
    }

    if active_desc.is_err() || !enabled() {
        return tokens;
    }
    let res = chosen_res;
    {
        let mut p = PRESENTED.lock().unwrap_or_else(|e| e.into_inner());
        for r in std::iter::once(res).chain(composed.iter().map(|c| c.res.as_raw() as usize)) {
            if !p.contains(&r) {
                p.push(r);
            }
        }
    }
    if trace_frame() {
        super::list_x::dump_pending_geometry();
    }
    if trace_frame() {
        static K: AtomicU64 = AtomicU64::new(0);
        let k = K.fetch_add(1, Ordering::Relaxed);
        if k == 2 || k == 300 {
            super::console_heap::census();
        }
    }
    if trace_frame() {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        if n < 3 || n % 50 == 0 {
            let u = USES.lock().unwrap().as_ref().and_then(|m| m.get(&res).copied()).unwrap_or_default();
            let d = ID3D12Resource::from_raw_borrowed(&(res as *mut c_void)).map(|r| r.GetDesc()).map(|d| (d.Width, d.Height, d.Format.0, d.Flags.0));
            let busiest: Vec<String> = {
                let g = USES.lock().unwrap();
                let mut v: Vec<(usize, [u64; 4])> = g.as_ref().map(|m| m.iter().map(|(&k, &u)| (k, u)).collect()).unwrap_or_default();
                v.sort_by_key(|(_, u)| std::cmp::Reverse(u[0] + u[1] + u[2]));
                v.iter().take(6).map(|(k, u)| format!("{k:#x}: rt {} uav {} copy {} clear {}", u[0], u[1], u[2], u[3])).collect()
            };
            crate::xlog_info!("frame trace: PresentX #{n} plane {active_plane} of {res:#x} {:?} – rt binds {}, UAV views {}, copy destination {}, clears {}; most used: {}", d, u[0], u[1], u[2], u[3], busiest.join("; "));
        }
    }
    present_now(Duration::ZERO, Some((queue as usize, res)), composed);
    tokens
}

/// The planes of a PresentX to compose (`compose`): each plane's first resource with its source
/// rect and place on the screen, bottom first – none unless two or more can be shown.
unsafe fn compose_planes(planes: *const u8, plane_count: u32) -> Vec<super::compose::Plane> {
    use super::compose::{destination, source_rect, Plane, MAX_PLANES};
    let readable = |p: usize, n: usize| crate::gpu::shader::readable(p, n);
    let mut out = Vec::new();
    for i in 0..(plane_count as usize).min(MAX_PLANES) {
        let plane = planes.add(i * PLANE_STRIDE);
        if !readable(plane as usize, 0x30) {
            continue;
        }
        let count = (plane.add(8) as *const u32).read_unaligned();
        let list = (plane.add(0x10) as *const usize).read_unaligned();
        if count == 0 || !readable(list, 8) {
            continue;
        }
        let raw = (list as *const usize).read_unaligned() as *mut c_void;
        // (upstream's guarded GetDesc: a plane whose object, vtable or GetDesc cannot be read is
        // left out – the configuration line says why)
        let Ok(d) = get_resource_desc(raw as usize) else { continue };
        let Some(res) = ID3D12Resource::from_raw_borrowed(&raw) else { continue };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1 || d.DepthOrArraySize != 1 || swap_format(d.Format).is_none() {
            continue;
        }
        let src = (plane.add(0x18) as *const usize).read_unaligned();
        let dst = (plane.add(0x20) as *const usize).read_unaligned();
        let src = (src != 0 && readable(src, 16)).then(|| (src as *const [i32; 4]).read_unaligned());
        let dst = (dst != 0 && readable(dst, 16)).then(|| (dst as *const [f32; 4]).read_unaligned());
        out.push(Plane { res: res.clone(), src: source_rect(src, d.Width, d.Height as u64), dst: destination(dst) });
    }
    if out.len() < 2 {
        out.clear();
    }
    out
}

/// Bytes of one PresentX plane as GTA VI lays them out (token, resource count, resources, source
/// rects, destination placement, color space, flags, …) – its two planes sit 0x48 apart.
const PLANE_STRIDE: usize = RETAIL_PLANE_STRIDE;

/// One plane, for the log: its resources (size, format), source rect, destination placement,
/// color space and flags.
unsafe fn describe_plane(plane: *const u8) -> String {
    let read = |p: usize, n: usize| crate::gpu::shader::readable(p, n);
    if !read(plane as usize, PLANE_STRIDE) {
        return "unreadable".into();
    }
    let count = (plane.add(8) as *const u32).read_unaligned();
    let list = (plane.add(0x10) as *const usize).read_unaligned();
    let src = (plane.add(0x18) as *const usize).read_unaligned();
    let dst = (plane.add(0x20) as *const usize).read_unaligned();
    let (space, flags) = ((plane.add(0x28) as *const u32).read_unaligned(), (plane.add(0x2C) as *const u32).read_unaligned());
    let mut out = format!("{count} resource(s)");
    if count > 0 && count <= 8 && read(list, 8 * count as usize) {
        for k in 0..count as usize {
            let r = (list as *const usize).add(k).read_unaligned();
            if r == 0 {
                out += " [none]";
                continue;
            }
            // (through upstream's guarded GetDesc, as the plane shown alone is read)
            match get_resource_desc(r) {
                Ok(d) => out += &format!(" [{r:#x} {}x{} format {}]", d.Width, d.Height, d.Format.0),
                Err(why) => out += &format!(" [{r:#x}: {why}]"),
            }
        }
    }
    if src != 0 && read(src, 16) {
        let s = std::slice::from_raw_parts(src as *const i32, 4);
        out += &format!("; source rect {s:?}");
    }
    if dst != 0 && read(dst, 16) {
        let f = std::slice::from_raw_parts(dst as *const f32, 4);
        let i = std::slice::from_raw_parts(dst as *const i32, 4);
        out += &format!("; destination {f:?} (as integers {i:?})");
    }
    out + &format!("; color space {space}, flags {flags:#x}")
}

thread_local! {
    static IN_PRESENT: Cell<bool> = const { Cell::new(false) };
}

fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64
}

pub fn counters() -> (u64, u64) {
    (PRESENTS.load(Ordering::Relaxed), BOUNDARIES.load(Ordering::Relaxed))
}

/// (tests) A frame boundary as the title's PresentX makes one (`present_x_frame`'s first step):
/// nothing presented.
#[cfg(test)]
pub(crate) fn boundary_for_test() {
    BOUNDARIES.fetch_add(1, Ordering::Relaxed);
}

fn enabled() -> bool {
    !crate::state::config().present.eq_ignore_ascii_case("off")
}

unsafe fn add_ref(p: usize) {
    let f: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(*(*(p as *const *const usize)).add(1));
    f(p);
}

unsafe fn release(p: usize) {
    let f: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(*(*(p as *const *const usize)).add(2));
    f(p);
}

pub unsafe fn note_rtv(handle: usize, res: *mut c_void) {
    if !enabled() {
        return;
    }
    let mut g = RTVS.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if !res.is_null() {
        add_ref(res as usize);
    }
    let old = if res.is_null() { m.remove(&handle) } else { m.insert(handle, res as usize) };
    if let Some(o) = old {
        release(o);
    }
}

/// `XCL_TRACE_FRAME=1`: what console code does with each resource it later presents –
/// render-target binds, UAV views, copy destinations, clears (logged at the first presents)
static USES: Mutex<Option<HashMap<usize, [u64; 4]>>> = Mutex::new(None);
pub const USE_RT: usize = 0;
pub const USE_UAV: usize = 1;
pub const USE_COPY: usize = 2;
pub const USE_CLEAR: usize = 3;

pub fn trace_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XCL_TRACE_FRAME").is_some())
}

/// `res` was used as `what` (USE_*)
pub fn note_use(res: usize, what: usize) {
    if trace_frame() && res != 0 {
        USES.lock().unwrap().get_or_insert_with(HashMap::new).entry(res).or_default()[what] += 1;
    }
}

/// A resource is gone: the frame trace's counts and the presented list no longer name it (the
/// busiest target's GetDesc at a frame dump went through a freed object – GTA VI replaces its
/// UI target when its front end starts).
pub fn forget(res: usize) {
    if let Some(m) = USES.lock().unwrap().as_mut() {
        m.remove(&res);
    }
    PRESENTED.lock().unwrap().retain(|&r| r != res);
}

/// resources the title presented
static PRESENTED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

pub fn is_presented(res: usize) -> bool {
    PRESENTED.lock().unwrap().contains(&res)
}

/// the resource an RTV handle names (render-target binds)
pub fn rtv_resource(handle: usize) -> Option<usize> {
    RTVS.lock().unwrap().as_ref()?.get(&handle).copied()
}

/// The resource bound as render target 0 on `list` (`XCL_TRACE_FRAME`).
pub fn rt0_resource(list: usize) -> Option<usize> {
    let h = *LISTS.lock().unwrap().as_ref()?.get(&list)?;
    rtv_resource(h)
}

pub fn note_rt0(list: usize, handle: usize) {
    if !enabled() {
        return;
    }
    LISTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(list, handle);
}

/// Format the swap chain uses for a back buffer of `f` (None = not presentable).
pub fn swap_format(f: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match f {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

unsafe fn backbuffer_like(res: usize) -> Option<D3D12_RESOURCE_DESC> {
    get_resource_desc(res).ok().filter(is_backbuffer_desc)
}

fn is_backbuffer_desc(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.Width >= 640
        && d.Height >= 360
        && d.DepthOrArraySize == 1
        && d.SampleDesc.Count == 1
        && swap_format(d.Format).is_some()
}

/// queues the title submitted work to (AddRef'd: they stay valid for `drain`)
static QUEUES: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The queues the title submitted work to.
pub fn known_queues() -> Vec<usize> {
    QUEUES.lock().unwrap().clone()
}

static EXECUTES: AtomicU64 = AtomicU64::new(0);

/// (PresentX calls, ExecuteCommandLists calls) so far
pub fn activity() -> (u64, u64) {
    (PRESENTS.load(Ordering::Relaxed), EXECUTES.load(Ordering::Relaxed))
}

pub unsafe fn note_execute(queue: *mut c_void, lists: &[*mut c_void]) {
    EXECUTES.fetch_add(1, Ordering::Relaxed);
    {
        let mut q = QUEUES.lock().unwrap();
        if !q.contains(&(queue as usize)) {
            add_ref(queue as usize);
            q.push(queue as usize);
        }
    }
    super::late_release::drain_known(false);
    if !enabled() || IN_PRESENT.with(|c| c.get()) || PRESENTX.load(Ordering::Relaxed) {
        return;
    }
    let handle = {
        let g = LISTS.lock().unwrap();
        let Some(m) = g.as_ref() else { return };
        lists.iter().rev().find_map(|l| m.get(&(*l as usize)).copied())
    };
    let Some(h) = handle else { return };
    let res = RTVS.lock().unwrap().as_ref().and_then(|m| m.get(&h).copied());
    let Some(res) = res else { return };
    if backbuffer_like(res).is_none() {
        return;
    }
    {
        let mut c = CANDIDATE.lock().unwrap();
        if c.map(|(_, r)| r) != Some(res) {
            add_ref(res);
            if let Some((_, old)) = c.replace((queue as usize, res)) {
                release(old);
            }
        }
    }
    // no console present call seen recently → present on submissions (rate limited)
    if now_ms().saturating_sub(LAST_BOUNDARY_MS.load(Ordering::Relaxed)) > 500 {
        present_now(Duration::from_millis(15), None, Vec::new());
    }
}

/// StubHook for console-only queue methods (PresentX, frame events, …).
pub fn on_queue_console_method(_info: &StubInfo, _caller: usize) {
    if !enabled() || PRESENTX.load(Ordering::Relaxed) {
        return;
    }
    BOUNDARIES.fetch_add(1, Ordering::Relaxed);
    LAST_BOUNDARY_MS.store(now_ms(), Ordering::Relaxed);
    unsafe { present_now(Duration::from_millis(4), None, Vec::new()) };
}

// ---------------------------------------------------------------------------------------
// window
// ---------------------------------------------------------------------------------------

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    // keyboard and mouse as the gamepad: raw mouse input, the cursor held in the window
    if crate::hle::kbm::on_message(hwnd.0, msg, wp.0, lp.0) {
        return LRESULT(0);
    }
    match msg {
        WM_CLOSE => {
            crate::xlog_info!("XCL window closed – ending the game process");
            crate::report::write_final(None);
            crate::log::flush();
            windows::Win32::System::Threading::ExitProcess(0);
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        WM_TIMER if wp.0 == COMPILE_TIMER => {
            show_compiling(hwnd);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

/// The game's name in the XCL window's title: its display name from MicrosoftGame.config,
/// else its package identity.
fn window_name() -> String {
    static NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NAME.get_or_init(|| {
        let Some(b) = crate::state::boot() else { return "XCL".into() };
        crate::launcher::display_name(&b.game_root).unwrap_or_else(|| b.title.clone())
    })
    .clone()
}

/// the XCL window's timer for `show_compiling`
const COMPILE_TIMER: usize = 0x5C0;

struct FrameRate {
    sampled_at: Instant,
    presented: u64,
    fps: f64,
}

impl FrameRate {
    fn new(now: Instant, presented: u64) -> Self {
        Self {
            sampled_at: now,
            presented,
            fps: 0.0,
        }
    }

    fn sample(&mut self, now: Instant, presented: u64) -> f64 {
        let elapsed = now.duration_since(self.sampled_at);
        if elapsed >= Duration::from_secs(1) {
            self.fps = presented.saturating_sub(self.presented) as f64 / elapsed.as_secs_f64();
            self.sampled_at = now;
            self.presented = presented;
        }
        self.fps
    }
}

/// While XCL compiles shaders (DXC, programs the disk cache did not have – the title draws
/// nothing with those pipelines meanwhile: after an XCL update the screen stays black while
/// thousands recompile), the window's title says so:
/// "XCL – <game> | N FPS | compiling shaders: N running, M done[, Q pipelines queued][, F failed]".
/// It stays 2 s after the last compile (compiles in the title's own calls come one by one),
/// then only the game name and presented frame rate remain.
unsafe fn show_compiling(hwnd: HWND) {
    static SHOWN: Mutex<Option<String>> = Mutex::new(None);
    static LAST_ACTIVE: Mutex<Option<Instant>> = Mutex::new(None);
    static FRAME_RATE: Mutex<Option<FrameRate>> = Mutex::new(None);
    let now = Instant::now();
    let presented = PRESENTS.load(Ordering::Relaxed);
    let fps = FRAME_RATE
        .lock()
        .unwrap()
        .get_or_insert_with(|| FrameRate::new(now, presented))
        .sample(now, presented);
    let (_, failed, queued) = super::pso_async::counts();
    let (running, done) = crate::gpu::recomp::dxc::compile_counts();
    let active = running > 0 || queued > 0;
    let recent = {
        let mut last = LAST_ACTIVE.lock().unwrap();
        if active {
            *last = Some(Instant::now());
        }
        last.is_some_and(|t| t.elapsed() < Duration::from_secs(2))
    };
    let title = format!("XCL – {} | {fps:.1} FPS", window_name());
    let text = if recent {
        let queued = if queued > 0 { format!(", {queued} pipelines queued") } else { String::new() };
        let failed = if failed > 0 { format!(", {failed} failed") } else { String::new() };
        format!("{title} | compiling shaders: {running} running, {done} done{queued}{failed}")
    } else {
        title
    };
    let mut shown = SHOWN.lock().unwrap();
    if shown.as_deref() != Some(text.as_str()) {
        let _ = SetWindowTextW(hwnd, &HSTRING::from(text.as_str()));
        *shown = Some(text);
    }
}

fn window_thread() {
    unsafe {
        let inst = match GetModuleHandleW(PCWSTR::null()) {
            Ok(inst) => inst,
            Err(err) => {
                crate::xlog_error!("present: GetModuleHandleW for XCL window: {err}");
                return;
            }
        };
        let class = windows::core::w!("XCLGameWindow");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wndproc),
            hInstance: inst.into(),
            lpszClassName: class,
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            ..Default::default()
        };
        RegisterClassW(&wc);
        let cfg = crate::state::config();
        let title = window_name();
        let mut rc = RECT { left: 0, top: 0, right: cfg.window_width as i32, bottom: cfg.window_height as i32 };
        let _ = AdjustWindowRect(&mut rc, WS_OVERLAPPEDWINDOW, false);
        let (w, h) = (rc.right - rc.left, rc.bottom - rc.top);
        let (x, y) = window_position(&cfg.window_pos, w, h);
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class,
            &HSTRING::from(format!("XCL – {title}")),
            if crate::hle::kbm::background() { WS_OVERLAPPEDWINDOW } else { WS_OVERLAPPEDWINDOW | WS_VISIBLE },
            x,
            y,
            w,
            h,
            None,
            None,
            Some(inst.into()),
            None,
        );
        let hwnd = match hwnd {
            Ok(hwnd) => hwnd,
            Err(err) => {
                crate::xlog_error!("present: CreateWindowExW for XCL window: {err}");
                return;
            }
        };
        if crate::hle::kbm::background() {
            // shown behind the program in front, without becoming the active window
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            let _ = SetWindowPos(hwnd, Some(HWND_BOTTOM), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
        }
        HWND_RAW.store(hwnd.0 as isize, Ordering::Release);
        crate::xlog_info!("XCL window created ({}x{})", cfg.window_width, cfg.window_height);
        crate::hle::kbm::attach(hwnd.0);
        SetTimer(Some(hwnd), COMPILE_TIMER, 500, None);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

/// The XCL window's top-left from `window_pos` (`XCL_WINDOW_POS` overrides): "auto" keeps
/// CW_USEDEFAULT (Windows may pick any monitor), "center" centers on the primary monitor's
/// work area, "x,y" is clamped into the nearest monitor's work area — a multi-monitor desktop
/// otherwise gets the window on whichever monitor Windows' cascade picks.
unsafe fn window_position(setting: &str, w: i32, h: i32) -> (i32, i32) {
    let env = std::env::var("XCL_WINDOW_POS").ok();
    let mode = env.as_deref().unwrap_or(setting).trim();
    if mode.is_empty() || mode.eq_ignore_ascii_case("auto") {
        return (CW_USEDEFAULT, CW_USEDEFAULT);
    }
    let work = |pt: POINT, flags: u32| -> Option<RECT> {
        let mon = MonitorFromPoint(pt, MONITOR_FROM_FLAGS(flags));
        if mon.is_invalid() {
            return None;
        }
        let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
        GetMonitorInfoW(mon, &mut mi).as_bool().then_some(mi.rcWork)
    };
    if mode.eq_ignore_ascii_case("center") {
        let Some(r) = work(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY.0) else {
            return (CW_USEDEFAULT, CW_USEDEFAULT);
        };
        return (r.left + ((r.right - r.left) - w).max(0) / 2, r.top + ((r.bottom - r.top) - h).max(0) / 2);
    }
    let Some((xs, ys)) = mode.split_once(',') else {
        crate::xlog_warn!("window_pos: expected \"auto\", \"center\" or \"x,y\", got {mode:?} – using auto");
        return (CW_USEDEFAULT, CW_USEDEFAULT);
    };
    let (Ok(x), Ok(y)) = (xs.trim().parse::<i32>(), ys.trim().parse::<i32>()) else {
        crate::xlog_warn!("window_pos: expected \"auto\", \"center\" or \"x,y\", got {mode:?} – using auto");
        return (CW_USEDEFAULT, CW_USEDEFAULT);
    };
    // clamp into the work area of the monitor nearest the requested top-left
    let Some(r) = work(POINT { x, y }, MONITOR_DEFAULTTONEAREST.0) else {
        return (x, y);
    };
    (x.clamp(r.left, (r.right - w).max(r.left)), y.clamp(r.top, (r.bottom - h).max(r.top)))
}

fn ensure_window() -> Option<HWND> {
    static START: Once = Once::new();
    START.call_once(|| {
        if let Err(err) = std::thread::Builder::new().name("xcl-window".into()).spawn(window_thread) {
            crate::xlog_error!("present: could not start the XCL window thread: {err}");
        }
    });
    let t0 = Instant::now();
    while HWND_RAW.load(Ordering::Acquire) == 0 {
        if t0.elapsed() > Duration::from_secs(3) {
            static LOG_TIMEOUT: Once = Once::new();
            LOG_TIMEOUT.call_once(|| crate::xlog_warn!("present: XCL window was not ready after 3 seconds"));
            return None;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    Some(HWND(HWND_RAW.load(Ordering::Acquire) as *mut c_void))
}

// ---------------------------------------------------------------------------------------
// presenter
// ---------------------------------------------------------------------------------------

struct Presenter {
    queue: usize,
    dev: ID3D12Device,
    sc: Option<IDXGISwapChain3>,
    w: u32,
    h: u32,
    fmt: DXGI_FORMAT,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    copy_source: Option<ID3D12Resource>,
    /// the planes of the last composed frame, kept until its fence is reached
    composed: Vec<ID3D12Resource>,
    composer: Option<super::compose::Composer>,
    /// the composer could not be made: plane 0 alone is shown
    compose_failed: bool,
    dumps: Vec<FrameDump>,
    disabled: bool,
    value: u64,
    event: HANDLE,
    last: Instant,
}

struct FrameDump {
    _source: ID3D12Resource,
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    format: DXGI_FORMAT,
    tag: String,
    /// the presents so far when it was taken: its file's and its sample's number, also when it is
    /// written at a later present (`write_late_dumps`)
    frame: u64,
}

unsafe impl Send for Presenter {}

static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

unsafe fn transition(res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::transmute_copy(res),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

unsafe fn new_presenter(queue: usize) -> Result<Presenter, String> {
    let dev_raw = super::real::device_raw();
    let dev = ID3D12Device::from_raw_borrowed(&dev_raw).ok_or("D3D12 device is unavailable")?;
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        .map_err(|err| format!("CreateCommandAllocator: {err}"))?;
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
        .map_err(|err| format!("CreateCommandList: {err}"))?;
    list.Close().map_err(|err| format!("Close command list: {err}"))?;
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)
        .map_err(|err| format!("CreateFence: {err}"))?;
    let event = CreateEventW(None, false, false, None).map_err(|err| format!("CreateEventW: {err}"))?;
    Ok(Presenter {
        queue, dev: dev.clone(), sc: None, w: 0, h: 0, fmt: DXGI_FORMAT_UNKNOWN, alloc, list, fence,
        copy_source: None, composed: Vec::new(), composer: None, compose_failed: false, dumps: Vec::new(), disabled: false, value: 0, event,
        last: Instant::now() - Duration::from_secs(1),
    })
}

unsafe fn ensure_swapchain(p: &mut Presenter, hwnd: HWND, w: u32, h: u32, fmt: DXGI_FORMAT) -> bool {
    if let Some(sc) = &p.sc {
        if p.w == w && p.h == h && p.fmt == fmt {
            return true;
        }
        if sc.ResizeBuffers(2, w, h, fmt, DXGI_SWAP_CHAIN_FLAG(0)).is_ok() {
            p.w = w;
            p.h = h;
            p.fmt = fmt;
            crate::xlog_info!("present: swap chain {w}x{h} {:?}", fmt);
            return true;
        }
        return false;
    }
    let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory2>(DXGI_CREATE_FACTORY_FLAGS(0)) else { return false };
    let qraw = p.queue as *mut c_void;
    let Some(queue) = ID3D12CommandQueue::from_raw_borrowed(&qraw) else { return false };
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: w,
        Height: h,
        Format: fmt,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: 2,
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        AlphaMode: DXGI_ALPHA_MODE_IGNORE,
        ..Default::default()
    };
    match factory.CreateSwapChainForHwnd(queue, hwnd, &desc, None, None) {
        Ok(sc1) => {
            let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
            p.sc = sc1.cast::<IDXGISwapChain3>().ok();
            p.w = w;
            p.h = h;
            p.fmt = fmt;
            crate::xlog_info!("present: swap chain {w}x{h} {:?} – the game image will appear in the XCL window", fmt);
            p.sc.is_some()
        }
        Err(e) => {
            crate::xlog_error!("present: CreateSwapChainForHwnd: {e}");
            false
        }
    }
}

unsafe fn present_now(min_interval: Duration, frame: Option<(usize, usize)>, planes: Vec<super::compose::Plane>) {
    if IN_PRESENT.with(|c| c.replace(true)) {
        return;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            IN_PRESENT.with(|c| c.set(false));
        }
    }
    let _reset = Reset;
    let (queue, src, mut guard) = if let Some((queue, res)) = frame {
        let raw = res as *mut c_void;
        let Some(src) = ID3D12Resource::from_raw_borrowed(&raw) else { return };
        (queue, src.clone(), PRESENTER.lock().unwrap())
    } else {
        let Ok(guard) = PRESENTER.try_lock() else { return };
        if PRESENTX.load(Ordering::Relaxed) {
            return;
        }
        let candidate = CANDIDATE.lock().unwrap();
        let Some((queue, res)) = *candidate else { return };
        let raw = res as *mut c_void;
        let Some(src) = ID3D12Resource::from_raw_borrowed(&raw) else { return };
        (queue, src.clone(), guard)
    };
    // PresentX on another queue than the presenter was made for (the fallback presented once from
    // a queue before the title's first PresentX, issue #103): the swap chain belongs to a queue –
    // a new presenter for the title's present queue, after the old one's copy is done
    if frame.is_some() && guard.as_ref().is_some_and(|p| p.queue != queue) {
        if let Some(old) = guard.as_ref() {
            let _ = fence::wait(&old.fence, old.value, &old.dev, Some(old.event), 1000);
        }
        crate::xlog_info!("D3D12.X: PresentX from another queue ({queue:#x}) – the XCL window's swap chain moves to it");
        *guard = None;
    }
    if guard.is_none() {
        match new_presenter(queue) {
            Ok(presenter) => *guard = Some(presenter),
            Err(err) => {
                static LOG_SETUP_ERROR: Once = Once::new();
                LOG_SETUP_ERROR.call_once(|| crate::xlog_error!("present: could not initialize presenter: {err}"));
                return;
            }
        }
    }
    let Some(p) = guard.as_mut() else { return };
    if p.disabled || p.last.elapsed() < min_interval {
        return;
    }
    let Some(desc) = backbuffer_like(src.as_raw() as usize) else { return };
    let Some(fmt) = swap_format(desc.Format) else { return };
    let Some(hwnd) = ensure_window() else { return };
    if p.queue != queue {
        return; // swap chain is bound to the first queue we presented from
    }
    // wait for the previous copy so the allocator can be reused
    if let Err(e) = fence::wait(&p.fence, p.value, &p.dev, Some(p.event), 100) {
        p.disabled = matches!(&e, FenceError::Removed(_));
        if !matches!(&e, FenceError::Timeout(_)) {
            crate::xlog_error!("present: previous copy: {e}");
        }
        return;
    }
    p.copy_source = None;
    p.composed.clear();
    // (dumps whose copy outlasted the last present's 2-s wait: done now)
    write_late_dumps(&mut p.dumps);
    // two planes or more: composed at the size of the largest, in its format
    let compose_into = (planes.len() > 1)
        .then(|| {
            let big = planes.iter().max_by_key(|c| c.res.GetDesc().Width * c.res.GetDesc().Height as u64)?;
            let bd = big.res.GetDesc();
            let fmt = swap_format(bd.Format)?;
            let w = planes.iter().map(|c| c.res.GetDesc().Width).max()? as u32;
            let h = planes.iter().map(|c| c.res.GetDesc().Height).max()?;
            if p.composer.as_ref().is_none_or(|c| !c.fits(&p.dev, fmt)) && !p.compose_failed {
                match super::compose::Composer::new(&p.dev, fmt) {
                    Ok(c) => {
                        crate::xlog_info!("present: the title's {} planes are composed into the XCL window ({w}x{h}, plane 0 at the bottom, premultiplied alpha)", planes.len());
                        p.composer = Some(c);
                    }
                    Err(e) => {
                        p.compose_failed = true;
                        crate::xlog_warn!("present: the title's planes cannot be composed ({e}) – plane 0 alone is shown");
                    }
                }
            }
            p.composer.as_ref().is_some_and(|c| c.fits(&p.dev, fmt)).then_some((w, h, fmt))
        })
        .flatten();
    let (sw, sh, sfmt) = compose_into.unwrap_or((desc.Width as u32, desc.Height, fmt));
    if !ensure_swapchain(p, hwnd, sw, sh, sfmt) {
        return;
    }
    let Some(sc) = p.sc.clone() else { return };
    let Ok(bb) = sc.GetBuffer::<ID3D12Resource>(sc.GetCurrentBackBufferIndex()) else { return };
    if p.alloc.Reset().is_err() || p.list.Reset(&p.alloc, None).is_err() {
        return;
    }
    let (due_every, due_world) = frame_dump_due();
    let due = due_every || due_world;
    let mut dumps = Vec::new();
    let frame = PRESENTS.load(Ordering::Relaxed);
    let after_copy = if compose_into.is_some() {
        let b1 = [transition(&bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET)];
        p.list.ResourceBarrier(&b1);
        if let Some(c) = p.composer.as_ref() {
            c.record(&p.dev, &p.list, &bb, sw, sh, &planes);
        }
        if due {
            let b = [transition(&bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)];
            p.list.ResourceBarrier(&b);
            let bd = bb.GetDesc();
            if let Some((buffer, footprint)) = readback_copy(&p.list, &bb, &bd) {
                dumps.push(FrameDump { _source: bb.clone(), buffer, footprint, format: bd.Format, tag: "frame".into(), frame });
            }
            D3D12_RESOURCE_STATE_COPY_SOURCE
        } else {
            D3D12_RESOURCE_STATE_RENDER_TARGET
        }
    } else {
        let b1 = [transition(&bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)];
        p.list.ResourceBarrier(&b1);
        p.list.CopyResource(&bb, &src);
        if due {
            if let Some((buffer, footprint)) = readback_copy(&p.list, &src, &desc) {
                dumps.push(FrameDump { _source: src.clone(), buffer, footprint, format: desc.Format, tag: "frame".into(), frame });
            }
        }
        D3D12_RESOURCE_STATE_COPY_DEST
    };
    // (a world dump counts toward XCL_FRAME_DUMP_WORLD's bound once its readback copy is recorded)
    if due_world && !dumps.is_empty() {
        WORLD.recorded();
    }
    // with `XCL_TRACE_FRAME`: also the render target the title binds most (its scene / UI)
    // (and the targets the watched one's contents went on to: rt_<n>_<k>)
    if due && trace_frame() {
        let busiest = busiest_rt();
        let followed = FOLLOWED.lock().unwrap();
        let targets = busiest
            .into_iter()
            .chain(followed.iter().copied())
            .filter_map(|r| {
                let rr = r as *mut c_void;
                let res = ID3D12Resource::from_raw_borrowed(&rr)?.clone();
                let d = res.GetDesc();
                if d.SampleDesc.Count > 1 {
                    return None;
                }
                let (buffer, footprint) = readback_copy(&p.list, &res, &d)?;
                Some((res, buffer, footprint, d.Format))
            });
        for (k, (res, buffer, footprint, format)) in targets.enumerate() {
            let tag = if k == 0 { "rt".into() } else { format!("rt{k}") };
            dumps.push(FrameDump { _source: res, buffer, footprint, format, tag, frame });
        }
    }
    let b2 = [transition(&bb, after_copy, D3D12_RESOURCE_STATE_PRESENT)];
    p.list.ResourceBarrier(&b2);
    if p.list.Close().is_err() {
        return;
    }
    let qraw = queue as *mut c_void;
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&qraw) else { return };
    let Ok(cl) = p.list.cast::<ID3D12CommandList>() else { return };
    q.ExecuteCommandLists(&[Some(cl)]);
    p.copy_source = Some(src);
    p.composed = planes.into_iter().map(|c| c.res).collect();
    p.dumps = dumps;
    p.value += 1;
    if let Err(e) = q.Signal(&p.fence, p.value) {
        // The copy is already submitted. Without its signal, keep its resources and allocator.
        p.disabled = true;
        let e = fence::api_error(&p.dev, "Signal", e);
        crate::xlog_error!("present: submit copy: {e}");
        return;
    }
    if let Err(e) = sc.Present(0, DXGI_PRESENT(0)).ok() {
        let e = fence::api_error(&p.dev, "Present", e);
        p.disabled = matches!(&e, FenceError::Removed(_));
        crate::xlog_error!("present: {e}");
        return;
    }
    p.last = Instant::now();
    if !p.dumps.is_empty() {
        match fence::wait(&p.fence, p.value, &p.dev, Some(p.event), 2000) {
            Ok(()) => {
                for dump in p.dumps.drain(..) {
                    write_frame(&dump.buffer, &dump.footprint, dump.format, &dump.tag, dump.frame);
                }
            }
            Err(e) => {
                // (the dumps stay: written at the next present, once its wait for this copy is
                // over – `write_late_dumps`)
                p.disabled = matches!(&e, FenceError::Removed(_));
                crate::xlog_error!("present: frame dump copy: {e}");
                if p.disabled {
                    return;
                }
            }
        }
    }
    let n = PRESENTS.fetch_add(1, Ordering::Relaxed);
    if n == 0 {
        crate::xlog_info!("present: first game frame shown ({sw}x{sh})");
    }
}

/// `XCL_FRAME_DUMP=1`: every 120th shown frame is written to the logs folder (`XCL_FRAME_DUMP=n`,
/// n > 1: every n-th; a title loading at a few frames a second shows few)
/// (`frame_<n>.bmp`, a quarter of each side; `XCL_FRAME_DUMP_FULL=1`: full size) – what the title presented, before the window.
/// `XCL_FRAME_DUMP_FROM=<frame>`: none before that frame (a retail game's presents have stopped
/// at a dump in its first 500 frames on a Mac; where no window can be captured, the dumps of
/// the frames after are the only picture).
/// (XCL_FRAME_DUMP's, the world's – `XCL_FRAME_DUMP_WORLD`): whether this present is dumped; the
/// two sets add up.
fn frame_dump_due() -> (bool, bool) {
    static EVERY: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    let (every, from) = *EVERY.get_or_init(|| {
        let every = frame_dump_every_for(std::env::var("XCL_FRAME_DUMP").ok().as_deref());
        let from = if crate::util::mac_host() {
            std::env::var("XCL_FRAME_DUMP_FROM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
        } else {
            0
        };
        (every, from)
    });
    let n = PRESENTS.load(Ordering::Relaxed);
    (every_due(n, every, from), world_due(n))
}

/// `XCL_FRAME_DUMP`'s value → every how many presents a frame is dumped (0: none): a number over 1
/// that; `1` or anything else 120; unset none.
fn frame_dump_every_for(v: Option<&str>) -> u64 {
    match v {
        Some(v) => v.parse().ok().filter(|&n| n > 1).unwrap_or(120),
        None => 0,
    }
}

/// Whether XCL_FRAME_DUMP's dumps take present `n` (presents so far): from `from` on, the first 4
/// (a title under bring-up may never reach its 20th), then each `every`-th at 20 (or `every` − 1).
fn every_due(n: u64, every: u64, from: u64) -> bool {
    every > 0 && n >= from && (n < 4 || n % every == 20.min(every - 1))
}

/// `XCL_FRAME_DUMP_WORLD=<every>[,<max>]`, read once (`host_main`, before the title runs): frames
/// dumped every `<every>` presents from the world's first frame on, `<max>` at most (1 – 1000;
/// default 20), as XCL_FRAME_DUMP's – `frame_<n>.bmp` and its lines. The world's first frame is known
/// by the first skipped dispatch of a program XCL_SKIP_CS lists, built or not (`bind::skip_cs`,
/// `skipped_unbuilt_roots`): GTA VI's VFX defrag trio, skipped first inside its first world frame
/// (run 66: 148.919 s, about 2,318 presents – a count that differs from run to run, ~2,489 in run
/// 65). Without an XCL_SKIP_CS list there is no mark and no world dump. The title's
/// DeserializePipelineStateX is no mark: GTA VI calls it first ~4.6 s into its loading (runs 64-66),
/// long before its world, and the first source is the one kept. Each dump waits for its copy up to
/// 2 s on the present thread (one whose copy outlasts that is written at a later present, under its
/// own number: `write_late_dumps`), and run 66's world showed a frame every ~2.9 s: every 5 or more and
/// 20 at most keep that small. Unset, `0` or not a number: off. XCL_FRAME_DUMP and
/// XCL_FRAME_DUMP_FROM are unchanged – their dumps come as well; FROM does not hold these back.
pub fn world_dumps() -> Option<(u64, u64)> {
    static WORLD_DUMPS: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *WORLD_DUMPS.get_or_init(|| {
        let w = world_dumps_for(std::env::var("XCL_FRAME_DUMP_WORLD").ok().as_deref());
        if let Some((every, max)) = w {
            let listed = super::stall::skip_list().len();
            if listed == 0 {
                crate::xlog_warn!("present: XCL_FRAME_DUMP_WORLD={every},{max} without programs listed to be skipped: the world's first frame is never marked and no world frame is dumped");
            } else {
                crate::xlog_info!("present: XCL_FRAME_DUMP_WORLD={every},{max}: from the first skipped dispatch of the {listed} programs listed (the world's first frame), a frame dumped every {every} presents, {max} at most");
            }
        }
        w
    })
}

/// XCL_FRAME_DUMP_WORLD's dumps at most with no `<max>` given.
const WORLD_DUMPS_MAX: u64 = 20;

/// `XCL_FRAME_DUMP_WORLD`'s value → (every, max) – `world_dumps`.
fn world_dumps_for(v: Option<&str>) -> Option<(u64, u64)> {
    let mut parts = v?.split(',');
    let every = parts.next()?.trim().parse::<u64>().ok().filter(|&n| n > 0)?;
    let max = parts.next().and_then(|m| m.trim().parse::<u64>().ok()).map_or(WORLD_DUMPS_MAX, |m| m.clamp(1, 1000));
    Some((every, max))
}

/// The world's first frame (`note_world_mark`): the program whose skipped dispatch marked it (0: not
/// marked yet), the presents so far then, the dumps recorded since, whether its line was said.
pub(super) struct WorldMark {
    hash: AtomicU64,
    at: AtomicU64,
    dumps: AtomicU64,
    said: std::sync::atomic::AtomicBool,
}

impl WorldMark {
    pub(super) const fn new() -> WorldMark {
        WorldMark { hash: AtomicU64::new(0), at: AtomicU64::new(u64::MAX), dumps: AtomicU64::new(0), said: std::sync::atomic::AtomicBool::new(false) }
    }

    /// Marked at `presents` by a skipped dispatch of `hash`: the first one is kept. True: this one
    /// marked it.
    fn note(&self, hash: u64, presents: u64) -> bool {
        // (the program first: whoever sees `at` sees its program too)
        if hash == 0 || self.hash.load(Ordering::Relaxed) != 0 || self.hash.compare_exchange(0, hash, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return false;
        }
        self.at.store(presents, Ordering::Release);
        true
    }

    /// Not marked yet.
    fn open(&self) -> bool {
        self.hash.load(Ordering::Relaxed) == 0
    }

    /// (presents so far when it was marked, its program), once marked.
    fn at(&self) -> Option<(u64, u64)> {
        let at = self.at.load(Ordering::Acquire);
        (at != u64::MAX).then(|| (at, self.hash.load(Ordering::Relaxed)))
    }

    /// Whether present `n` (presents so far) is dumped for the world: from the mark on, every
    /// `every`-th, while fewer than `max` were recorded.
    fn due(&self, n: u64, (every, max): (u64, u64)) -> bool {
        self.at().is_some_and(|(at, _)| n >= at && (n - at) % every.max(1) == 0 && self.dumps.load(Ordering::Relaxed) < max)
    }

    /// A world dump's readback copy was recorded – counted only then: a readback that could not be
    /// made is no dump.
    fn recorded(&self) {
        self.dumps.fetch_add(1, Ordering::Relaxed);
    }

    /// True once, after the mark: its line is to be said.
    fn first_say(&self) -> bool {
        self.at().is_some() && !self.said.swap(true, Ordering::Relaxed)
    }
}

/// The process's world mark (`note_world_mark`, `world_due`).
static WORLD: WorldMark = WorldMark::new();

#[cfg(test)]
thread_local! {
    /// (tests) a world mark of this thread's own, which `note_world_mark` and `world_mark_open` use
    /// instead of the process's
    static TEST_WORLD: std::cell::RefCell<Option<WorldMark>> = const { std::cell::RefCell::new(None) };
}

/// (tests) This thread's skipped dispatches mark a world of its own until the guard is dropped.
#[cfg(test)]
pub(super) fn world_mark_for_test() -> impl Drop {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_WORLD.with(|w| *w.borrow_mut() = None);
        }
    }
    TEST_WORLD.with(|w| *w.borrow_mut() = Some(WorldMark::new()));
    Restore
}

/// (tests) This thread's own world mark: (presents so far then, its program), once marked.
#[cfg(test)]
pub(super) fn test_world_mark() -> Option<(u64, u64)> {
    TEST_WORLD.with(|w| w.borrow().as_ref().and_then(WorldMark::at))
}

/// Whether the world's first frame is marked at all: XCL_FRAME_DUMP_WORLD set and programs listed
/// in XCL_SKIP_CS (both read before the title runs).
fn world_marks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| world_dumps().is_some() && !super::stall::skip_list().is_empty())
}

/// A dispatch of program `hash`, which XCL_SKIP_CS lists, was skipped (`bind::skip_cs`, or one not
/// built yet: `skipped_unbuilt_roots`): the world's first frame is near – the first one is kept
/// (`world_dumps`). On the title's threads: atomics only.
pub(super) fn note_world_mark(hash: u64) {
    #[cfg(test)]
    if TEST_WORLD.with(|w| w.borrow().as_ref().map(|m| m.note(hash, PRESENTS.load(Ordering::Relaxed))).is_some()) {
        return;
    }
    if world_marks() {
        WORLD.note(hash, PRESENTS.load(Ordering::Relaxed));
    }
}

/// Whether the world's first frame is still to be marked: `skipped_unbuilt_roots` looks up a
/// stand-in's program only while it is (then one load per skip).
pub(super) fn world_mark_open() -> bool {
    #[cfg(test)]
    if let Some(open) = TEST_WORLD.with(|w| w.borrow().as_ref().map(WorldMark::open)) {
        return open;
    }
    world_marks() && WORLD.open()
}

/// Whether present `n` is dumped for the world (the present thread); the mark's line once, at the
/// first present after it.
fn world_due(n: u64) -> bool {
    let Some(w) = world_dumps() else { return false };
    if WORLD.first_say() {
        if let Some((at, hash)) = WORLD.at() {
            crate::xlog_info!("{}", world_line(at, hash, w));
        }
    }
    WORLD.due(n, w)
}

fn world_line(at: u64, hash: u64, (every, max): (u64, u64)) -> String {
    format!("present: the world's first frame is near at present {at} (a dispatch of {hash:016x} skipped (XCL_SKIP_CS)): frames dumped every {every} presents from there, {max} at most (XCL_FRAME_DUMP_WORLD)")
}

/// Frames shown so far.
pub fn presents() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

/// Content sampled by an existing `XCL_FRAME_DUMP` readback, not proof of gameplay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FrameDumpSample {
    /// Zero-based presentation index, as in `frame_<n>.bmp`.
    pub frame: u64,
    pub width: u32,
    pub height: u32,
    pub format: i32,
    /// One texel every `sample_step` pixels in each direction (normally 4).
    pub sample_step: u32,
    pub sampled_pixels: u64,
    /// Samples whose decoded 8-bit R+G+B exceeds 30; None for an undecoded format.
    pub non_dark_samples: Option<u64>,
}

pub fn last_frame_dump() -> Option<FrameDumpSample> {
    LAST_FRAME_DUMP.lock().ok().and_then(|s| *s)
}

/// a copy of subresource 0 of `src` into a new readback buffer, recorded on `list`
unsafe fn readback_copy(list: &ID3D12GraphicsCommandList, src: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let dev: ID3D12Device = {
        let mut d: Option<ID3D12Device> = None;
        src.GetDevice(&mut d).ok()?;
        d?
    };
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    dev.GetCopyableFootprints(desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total));
    let mut rb: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
        &mut rb,
    )
    .ok()?;
    let rb = rb?;
    let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
    let s = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(src), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
    list.CopyTextureRegion(&dst, 0, 0, 0, &s, None);
    Some((rb, fp))
}

/// texel → 8-bit RGB for the formats titles present in (None: not decoded)
fn rgb(format: DXGI_FORMAT, t: u32) -> Option<[u8; 3]> {
    Some(match format {
        DXGI_FORMAT_R10G10B10A2_UNORM => [(t >> 2 & 0xFF) as u8, (t >> 12 & 0xFF) as u8, (t >> 22 & 0xFF) as u8],
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => [t as u8, (t >> 8) as u8, (t >> 16) as u8],
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => [(t >> 16) as u8, (t >> 8) as u8, t as u8],
        // HDR: tone-mapped for viewing
        DXGI_FORMAT_R11G11B10_FLOAT => {
            let tm = |v: f32| ((v / (1.0 + v)).sqrt() * 255.0) as u8;
            [tm(small_float(t & 0x7FF, 6)), tm(small_float(t >> 11 & 0x7FF, 6)), tm(small_float(t >> 22, 5))]
        }
        _ => return None,
    })
}

/// the largest render target the draws `XCL_TRACE_SHADERS` picked drew into (AddRef'd): the
/// one the `XCL_TRACE_FRAME` dumps show instead of the busiest
static WATCHED_RT: Mutex<Option<usize>> = Mutex::new(None);
/// targets that what the watched one holds went on to (drawn or copied from it; AddRef'd)
static FOLLOWED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

pub fn watched_rt() -> Option<usize> {
    *WATCHED_RT.lock().unwrap()
}

/// The watched target or one its contents went on to.
pub fn is_watched(r: usize) -> bool {
    watched_rt() == Some(r) || FOLLOWED.lock().unwrap().contains(&r)
}

/// `r` now holds (some of) what the watched target held: its readers are traced too.
pub unsafe fn follow(r: usize) {
    let mut g = FOLLOWED.lock().unwrap();
    if r == 0 || g.contains(&r) || g.len() >= 6 || watched_rt() == Some(r) {
        return;
    }
    add_ref(r);
    g.push(r);
}

pub unsafe fn watch_rt(rt: usize) {
    let area = |r: usize| ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map_or(0, |x| {
        let d = x.GetDesc();
        if d.SampleDesc.Count > 1 { 0 } else { d.Width * d.Height as u64 }
    });
    let mut g = WATCHED_RT.lock().unwrap();
    if *g == Some(rt) || area(rt) <= g.map_or(0, area) {
        return;
    }
    add_ref(rt);
    if let Some(old) = g.replace(rt) {
        release(old);
    }
}

/// the single-sampled resource bound as a render target most often (`XCL_TRACE_FRAME`; a
/// multisampled one cannot be copied to a buffer – the present list would not close)
fn busiest_rt() -> Option<usize> {
    if let Some(r) = *WATCHED_RT.lock().unwrap() {
        return Some(r);
    }
    let single = |r: usize| unsafe { ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).is_some_and(|x| x.GetDesc().SampleDesc.Count <= 1) };
    USES.lock().unwrap().as_ref()?.iter().filter(|(&r, u)| u[USE_RT] > 0 && single(r)).max_by_key(|(_, u)| u[USE_RT]).map(|(&r, _)| r)
}

/// an 11- / 10-bit unsigned float (5-bit exponent) -> f32
fn small_float(v: u32, mantissa_bits: u32) -> f32 {
    let (e, m) = (v >> mantissa_bits, v & ((1 << mantissa_bits) - 1));
    let m = m as f32 / (1u32 << mantissa_bits) as f32;
    match e {
        0 => m * 2f32.powi(-14),
        31 => 65504.0,
        _ => (1.0 + m) * 2f32.powi(e as i32 - 15),
    }
}

/// The dumps a present kept because its 2-s wait for their copy ran out (`present_now`): their copy is
/// done – the caller waited for it – and each is written under the presents count it was taken at
/// (the file `frame_<n>.bmp` of its own frame, not the next one's), with a line that says so. A world
/// dump counted toward XCL_FRAME_DUMP_WORLD's bound when it was recorded is written after all. The
/// number written.
unsafe fn write_late_dumps(dumps: &mut Vec<FrameDump>) -> usize {
    let n = dumps.len();
    for dump in dumps.drain(..) {
        crate::xlog_info!("present: {} {}'s copy ended after its present's 2-s wait – written at a later present", dump.tag, dump.frame);
        write_frame(&dump.buffer, &dump.footprint, dump.format, &dump.tag, dump.frame);
    }
    n
}

#[cfg(test)]
thread_local! {
    /// (tests) the sample of this thread's last frame dump written (any tag)
    static LAST_WRITTEN: std::cell::Cell<Option<FrameDumpSample>> = const { std::cell::Cell::new(None) };
}

/// A frame dump of present `n` (presents so far when it was taken) written.
unsafe fn write_frame(rb: &ID3D12Resource, fp: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, format: DXGI_FORMAT, tag: &str, n: u64) {
    let mut p: *mut c_void = std::ptr::null_mut();
    if rb.Map(0, None, Some(&mut p)).is_err() || p.is_null() {
        return;
    }
    let (w, h, pitch) = (fp.Footprint.Width as usize, fp.Footprint.Height as usize, fp.Footprint.RowPitch as usize);
    // every 4th texel of every 4th row; `XCL_FRAME_DUMP_FULL=1`: every texel (1-pixel detail)
    let step = if std::env::var_os("XCL_FRAME_DUMP_FULL").is_some() { 1 } else { 4 };
    let (ow, oh) = ((w / step).max(1), (h / step).max(1));
    let row = (ow * 3).div_ceil(4) * 4;
    let mut bmp = Vec::with_capacity(54 + row * oh);
    let size = (54 + row * oh) as u32;
    bmp.extend_from_slice(b"BM");
    for v in [size, 0, 54, 40, ow as u32, oh as u32] {
        bmp.extend_from_slice(&v.to_le_bytes());
    }
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    for _ in 0..6 {
        bmp.extend_from_slice(&0u32.to_le_bytes());
    }
    let (mut lit, mut decoded) = (0usize, true);
    let mut raw: HashMap<u32, usize> = HashMap::new();
    for y in (0..oh).rev() {
        let start = bmp.len();
        for x in 0..ow {
            let t = ((p as *const u8).add(fp.Offset as usize + step * y * pitch + 4 * step * x) as *const u32).read_unaligned();
            *raw.entry(t).or_default() += 1;
            let c = rgb(format, t).unwrap_or_else(|| {
                decoded = false;
                [0; 3]
            });
            if c.iter().map(|&v| v as u32).sum::<u32>() > 30 {
                lit += 1;
            }
            bmp.extend_from_slice(&[c[2], c[1], c[0]]);
        }
        bmp.resize(start + row, 0);
    }
    rb.Unmap(0, None);
    let sample = FrameDumpSample {
        frame: n,
        width: w as u32,
        height: h as u32,
        format: format.0,
        sample_step: step as u32,
        sampled_pixels: (ow * oh) as u64,
        non_dark_samples: decoded.then_some(lit as u64),
    };
    #[cfg(test)]
    LAST_WRITTEN.with(|c| c.set(Some(sample)));
    // `XCL_TRACE_FRAME` also dumps intermediate targets; only the presented image belongs here.
    if tag == "frame" {
        if let Ok(mut last) = LAST_FRAME_DUMP.lock() {
            *last = Some(sample);
        }
    }
    let Some(boot) = crate::state::boot() else { return };
    let path = boot.logs_dir().join(format!("{tag}_{n}.bmp"));
    let _ = std::fs::write(&path, &bmp);
    crate::xlog_info!(
        "present: {tag} {n} ({w}x{h}, format {}) written to {} – {lit} of {} samples not black{}",
        format.0,
        path.display(),
        ow * oh,
        if decoded { "" } else { " (format not decoded)" }
    );
    let mut top: Vec<(u32, usize)> = raw.into_iter().collect();
    top.sort_by_key(|x| std::cmp::Reverse(x.1));
    crate::xlog_info!("present: {tag} {n} raw texels (most common): {}", top.iter().take(6).map(|(v, c)| format!("{v:#010x}×{c}")).collect::<Vec<_>>().join(" "));
}

impl Drop for Presenter {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_rate_uses_frame_and_time_deltas() {
        let start = Instant::now();
        let mut rate = FrameRate::new(start, 1_000);
        assert_eq!(
            rate.sample(start + Duration::from_millis(1_500), 1_030),
            20.0
        );
        assert_eq!(
            rate.sample(start + Duration::from_millis(2_750), 1_080),
            40.0
        );
    }

    #[test]
    fn frame_rate_waits_for_a_full_sample() {
        let start = Instant::now();
        let mut rate = FrameRate::new(start, 0);
        assert_eq!(rate.sample(start, 0), 0.0);
        assert_eq!(rate.sample(start + Duration::from_millis(500), 15), 0.0);
        assert_eq!(rate.sample(start + Duration::from_secs(1), 30), 30.0);
        assert_eq!(rate.sample(start + Duration::from_millis(1_500), 35), 30.0);
        assert_eq!(rate.sample(start + Duration::from_secs(2), 40), 10.0);
    }

    #[test]
    fn frame_rate_reports_stalls_and_recovery() {
        let start = Instant::now();
        let mut rate = FrameRate::new(start, 0);
        assert_eq!(rate.sample(start + Duration::from_secs(1), 60), 60.0);
        assert_eq!(rate.sample(start + Duration::from_secs(2), 60), 0.0);
        assert_eq!(rate.sample(start + Duration::from_secs(4), 70), 5.0);
    }

    // XCL_WINDOW_POS is process-global; one test covers all modes in sequence.
    #[test]
    fn window_position_modes() {
        unsafe {
            std::env::remove_var("XCL_WINDOW_POS");
            assert_eq!(window_position("auto", 1280, 720), (CW_USEDEFAULT, CW_USEDEFAULT));
            assert_eq!(window_position("", 1280, 720), (CW_USEDEFAULT, CW_USEDEFAULT));
            assert_eq!(window_position("nonsense", 1280, 720), (CW_USEDEFAULT, CW_USEDEFAULT));
            assert_eq!(window_position("12,abc", 1280, 720), (CW_USEDEFAULT, CW_USEDEFAULT));

            let (cx, cy) = window_position("center", 1280, 720);
            if cx != CW_USEDEFAULT {
                // centered on the primary work area: inside it, and not off its left/top
                let mi = {
                    let mon = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
                    let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
                    assert!(GetMonitorInfoW(mon, &mut mi).as_bool());
                    mi
                };
                assert!(cx >= mi.rcWork.left && cy >= mi.rcWork.top);
                assert!(cx + 1280 <= mi.rcWork.right || mi.rcWork.right - mi.rcWork.left < 1280);
            }

            // a position far outside every monitor clamps into the nearest work area
            let (x, y) = window_position("100000,100000", 1280, 720);
            let mon = MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTONEAREST);
            assert!(!mon.is_invalid());

            // the env override wins over the setting
            std::env::set_var("XCL_WINDOW_POS", "center");
            assert_eq!(window_position("auto", 1280, 720), window_position("center", 1280, 720));
            std::env::remove_var("XCL_WINDOW_POS");
        }
    }

    #[test]
    fn backbuffer_like_guards_against_invalid_pointers_and_vtables() {
        unsafe {
            // Null pointer
            assert!(backbuffer_like(0).is_none());
            // Misaligned pointer
            assert!(backbuffer_like(0x1001).is_none());
            assert!(backbuffer_like(0x1003).is_none());
            // Unmapped address
            assert!(backbuffer_like(0xDEAD_BEEF_0000).is_none());

            // Readable memory with null vtable
            let dummy_vtable: usize = 0;
            let dummy_obj: *const usize = &dummy_vtable;
            assert!(backbuffer_like(dummy_obj as usize).is_none());

            // Readable memory with misaligned vtable
            let misaligned_vtable: usize = 0x7FFF_0001;
            let dummy_obj_misaligned: *const usize = &misaligned_vtable;
            assert!(backbuffer_like(dummy_obj_misaligned as usize).is_none());

            // Readable memory with unmapped vtable
            let unmapped_vtable: usize = 0xDEAD_CAFE_0000;
            let dummy_obj_unmapped: *const usize = &unmapped_vtable;
            assert!(backbuffer_like(dummy_obj_unmapped as usize).is_none());

            // Readable vtable but truncated (less than 88 bytes, e.g. 64 bytes): the last 64 bytes of
            // a page with no page after it – on the stack, the bytes past such an array are readable,
            // and slot 10 was whatever the stack held there (a pointer into the stack, called)
            {
                use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
                let pages = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE) as usize;
                assert_ne!(pages, 0);
                assert_ne!(VirtualAlloc(pages as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
                let vtable_ptr: usize = pages + 0x1000 - 64;
                let dummy_obj_truncated: *const usize = &vtable_ptr;
                assert_eq!(check_resource_desc_slot(dummy_obj_truncated as usize), Err("resource vtable is misaligned or unreadable"));
                assert!(backbuffer_like(dummy_obj_truncated as usize).is_none());
                VirtualFree(pages as *mut _, 0, MEM_RELEASE);
            }

            // Readable vtable (>= 88 bytes) but null GetDesc function pointer at slot 10
            let mut vtable_with_null_fn = [0usize; 15];
            vtable_with_null_fn[10] = 0;
            let vtable_ptr2: usize = vtable_with_null_fn.as_ptr() as usize;
            let dummy_obj_null_fn: *const usize = &vtable_ptr2;
            assert!(backbuffer_like(dummy_obj_null_fn as usize).is_none());
        }
    }

    /// The composed planes and the planes' log line read their resources through the guarded
    /// GetDesc too: planes whose first resource is an object with a null vtable, an unmapped one,
    /// or a null GetDesc entry are left out of the composition (none to compose) and named with the
    /// reason in the log line – nothing is called through them.
    #[test]
    fn composed_and_described_planes_guard_their_resources() {
        unsafe {
            let null_vtable: usize = 0;
            let unmapped_vtable: usize = 0xDEAD_CAFE_0000;
            let vtable_null_get_desc = [0usize; 15];
            let null_get_desc: usize = vtable_null_get_desc.as_ptr() as usize;
            let objects = [&null_vtable as *const usize as usize, &unmapped_vtable as *const usize as usize, &null_get_desc as *const usize as usize];
            let lists: Vec<Box<usize>> = objects.iter().map(|&o| Box::new(o)).collect();
            let mut planes = vec![0u8; RETAIL_PLANE_STRIDE * objects.len()];
            for (i, list) in lists.iter().enumerate() {
                let p = planes.as_mut_ptr().add(i * RETAIL_PLANE_STRIDE);
                *(p as *mut u64) = 1 + i as u64;
                *(p.add(8) as *mut u32) = 1;
                *(p.add(0x10) as *mut usize) = &**list as *const usize as usize;
            }
            assert!(compose_planes(planes.as_ptr(), objects.len() as u32).is_empty(), "no plane to compose");
            let reasons = ["resource vtable is misaligned or unreadable", "resource vtable is misaligned or unreadable", "GetDesc entry is null or unreadable"];
            for (i, (&o, why)) in objects.iter().zip(reasons).enumerate() {
                let line = describe_plane(planes.as_ptr().add(i * RETAIL_PLANE_STRIDE));
                assert!(line.starts_with(&format!("1 resource(s) [{o:#x}: {why}]")), "plane {i}: {line}");
            }
            // a plane without a resource says so
            *(planes.as_mut_ptr().add(0x10) as *mut usize) = &0usize as *const usize as usize;
            assert!(describe_plane(planes.as_ptr()).starts_with("1 resource(s) [none]"));
        }
    }

    #[test]
    fn resource_desc_slot_accepts_unaligned_code_address() {
        // Exercise the slot check without calling through the test address.
        let code = [0usize; 2];
        let mut vtable = [0usize; 11];
        vtable[10] = code.as_ptr() as usize + 1;
        let object = vtable.as_ptr() as usize;
        assert_eq!(unsafe { check_resource_desc_slot(&object as *const usize as usize) }, Ok(()));
    }

    #[test]
    fn opt_in_plane_selection_extracts_plane1_via_72_byte_stride() {
        unsafe {
            const RETAIL_PLANE_STRIDE: usize = 72;
            let mut plane_data = vec![0u8; RETAIL_PLANE_STRIDE * 2];
            let res0 = 0x1111_0000usize;
            let res1 = 0x2222_0000usize;
            let list0 = &res0 as *const usize as usize;
            let list1 = &res1 as *const usize as usize;

            // Plane 0: token = 0x10, count = 1, list = list0
            *(plane_data.as_mut_ptr() as *mut u64) = 0x10;
            *(plane_data.as_mut_ptr().add(8) as *mut u32) = 1;
            *(plane_data.as_mut_ptr().add(0x10) as *mut usize) = list0;

            // Plane 1: token = 0x20, count = 1, list = list1 at offset 72
            *(plane_data.as_mut_ptr().add(RETAIL_PLANE_STRIDE) as *mut u64) = 0x20;
            *(plane_data.as_mut_ptr().add(RETAIL_PLANE_STRIDE + 8) as *mut u32) = 1;
            *(plane_data.as_mut_ptr().add(RETAIL_PLANE_STRIDE + 0x10) as *mut usize) = list1;

            let idx0 = selected_plane_index(0, 2);
            assert_eq!(idx0, 0);
            assert_eq!(parse_plane(plane_data.as_ptr(), idx0, RETAIL_PLANE_STRIDE), Some((0x10, res0)));

            let idx1 = selected_plane_index(1, 2);
            assert_eq!(idx1, 1);
            assert_eq!(parse_plane(plane_data.as_ptr(), idx1, RETAIL_PLANE_STRIDE), Some((0x20, res1)));
            assert_eq!(selected_plane_index(1, 1), 0);

            // Plane 1 with count = 0 returns (token, 0)
            *(plane_data.as_mut_ptr().add(RETAIL_PLANE_STRIDE + 8) as *mut u32) = 0;
            let parsed1_empty = parse_plane(plane_data.as_ptr(), 1, 72).unwrap();
            assert_eq!(parsed1_empty, (0x20, 0));

            // When Plane 1 has res=0, fallback logic extracts Plane 0 resource
            let mut chosen = if parsed1_empty.1 != 0 { parsed1_empty.1 } else { 0 };
            if chosen == 0 {
                let parsed0_fallback = parse_plane(plane_data.as_ptr(), 0, 72).unwrap();
                chosen = parsed0_fallback.1;
            }
            assert_eq!(chosen, res0);
        }
    }

    #[test]
    fn present_x_deduplicates_tokens_and_handles_retail_plane_stride() {
        unsafe {
            // Null or unreadable planes
            assert_eq!(present_x(std::ptr::null_mut(), 0, std::ptr::null(), std::ptr::null()), 0);
            assert_eq!(present_x(std::ptr::null_mut(), 2, std::ptr::null(), std::ptr::null()), 0);

            const RETAIL_PLANE_STRIDE: usize = 72;
            let mut plane_data = vec![0u8; RETAIL_PLANE_STRIDE * 2];
            *(plane_data.as_mut_ptr() as *mut u64) = 0x100;
            *(plane_data.as_mut_ptr().add(RETAIL_PLANE_STRIDE) as *mut u64) = 0x100;

            let tokens = present_x_frame(std::ptr::null_mut(), 2, plane_data.as_ptr());
            assert_eq!(tokens, vec![0x100]);

            *(plane_data.as_mut_ptr().add(RETAIL_PLANE_STRIDE) as *mut u64) = 0x200;
            let tokens2 = present_x_frame(std::ptr::null_mut(), 2, plane_data.as_ptr());
            assert_eq!(tokens2, vec![0x100, 0x200]);
        }
    }
}

#[cfg(test)]
mod frame_dump_tests {
    use super::*;
    use super::super::real::D3d12Stats;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

    #[test]
    fn reports_without_frame_dumps_remain_readable() {
        let stats = D3d12Stats { presents: 100, ..Default::default() };
        let mut json = serde_json::to_value(&stats).unwrap();
        assert!(json["last_frame_dump"].is_null(), "presents alone do not establish content");
        json.as_object_mut().unwrap().remove("last_frame_dump");
        let old: D3d12Stats = serde_json::from_value(json).unwrap();
        assert_eq!(old.presents, 100);
        assert_eq!(old.last_frame_dump, None);
    }

    #[test]
    fn mapped_frame_dump_distinguishes_dark_bright_and_undecoded_content() {
        unsafe {
            // WARP needs no physical GPU. Fill a CPU-visible buffer with the same padded
            // footprint used by a readback, so this exercises write_frame's actual decoder.
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
            let dev = dev.unwrap();
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 512 + 256 * 8,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buffer,
            ).unwrap();
            let buffer = buffer.unwrap();
            let fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 512,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 8, Height: 8, Depth: 1, RowPitch: 256,
                },
            };
            let fill = |red: u8| {
                let mut p: *mut c_void = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut p)).unwrap();
                let bytes = std::slice::from_raw_parts_mut(p as *mut u8, desc.Width as usize);
                bytes.fill(255); // padding must not be counted as bright pixels
                for y in 0..8 {
                    for x in 0..8 {
                        let start = 512 + y * 256 + x * 4;
                        bytes[start..start + 4].copy_from_slice(&[red, 0, 0, 255]);
                    }
                }
                buffer.Unmap(0, None);
            };
            fill(30);
            write_frame(&buffer, &fp, fp.Footprint.Format, "frame", 0);
            let dark = last_frame_dump().unwrap();
            assert_eq!((dark.width, dark.height, dark.format), (8, 8, 28));
            assert_eq!(dark.sampled_pixels, (8 / dark.sample_step).pow(2) as u64);
            assert_eq!(dark.non_dark_samples, Some(0));

            fill(31);
            write_frame(&buffer, &fp, fp.Footprint.Format, "rt", 0);
            assert_eq!(last_frame_dump(), Some(dark), "intermediate targets must not replace frame content");
            write_frame(&buffer, &fp, fp.Footprint.Format, "frame", 0);
            let bright = last_frame_dump().unwrap();
            assert_eq!(bright.non_dark_samples, Some(bright.sampled_pixels));
            write_frame(&buffer, &fp, DXGI_FORMAT_R32_FLOAT, "frame", 0);
            let json = serde_json::to_value(last_frame_dump().unwrap()).unwrap();
            assert!(json["non_dark_samples"].is_null(), "undecoded is different from dark");
        }
    }

    /// C-F1: a dump a present kept because its 2-s wait for the copy ran out is written at a later
    /// present (`write_late_dumps`) – not dropped – under the presents count it was taken at, not the
    /// later present's; nothing is kept again. On this process's device (an upload buffer laid out as
    /// a readback's footprint); tag "late", so the frame sample the report shows is not touched.
    #[test]
    fn a_dump_whose_copy_outlasted_its_wait_is_written_later_under_its_own_frame() {
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            let dev = dev.unwrap();
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 512 + 256 * 8,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buffer)
                .expect("an upload buffer");
            let buffer = buffer.unwrap();
            let mut p: *mut c_void = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::write_bytes(p as *mut u8, 0x80, desc.Width as usize);
            buffer.Unmap(0, None);
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 512,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 8, Height: 8, Depth: 1, RowPitch: 256 },
            };
            let frame = 0x7A1E_F101u64;
            let mut kept = vec![FrameDump { _source: buffer.clone(), buffer: buffer.clone(), footprint, format: DXGI_FORMAT_R8G8B8A8_UNORM, tag: "late".into(), frame }];
            let _ = LAST_WRITTEN.with(|c| c.take());
            assert_eq!(write_late_dumps(&mut kept), 1, "the kept dump is written");
            assert!(kept.is_empty(), "and not kept again");
            let s = LAST_WRITTEN.with(|c| c.take()).expect("written");
            assert_eq!((s.frame, s.width, s.height, s.non_dark_samples), (frame, 8, 8, Some(s.sampled_pixels)), "under the count it was taken at");
            assert_eq!(write_late_dumps(&mut kept), 0, "none left");
            assert_eq!(LAST_WRITTEN.with(|c| c.take()), None);
        }
    }
}

#[cfg(test)]
mod world_dump_tests {
    use super::*;

    /// `XCL_FRAME_DUMP_WORLD=<every>[,<max>]`: a number from 1, then dumps at most from 1 to 1000
    /// (20 with none given or not a number); unset, `0`, not a number or empty: off. This process's
    /// switch as it was read.
    #[test]
    fn the_world_dump_switch_is_read_as_every_and_max() {
        assert_eq!(world_dumps_for(Some("3")), Some((3, 20)));
        assert_eq!(world_dumps_for(Some("3,40")), Some((3, 40)));
        assert_eq!(world_dumps_for(Some(" 5 , 12 ")), Some((5, 12)));
        assert_eq!(world_dumps_for(Some("5,5000")), Some((5, 1000)));
        assert_eq!(world_dumps_for(Some("5,0")), Some((5, 1)));
        assert_eq!(world_dumps_for(Some("5,x")), Some((5, 20)));
        for off in [None, Some("0"), Some("x"), Some(""), Some(",40"), Some("0,40"), Some("-3")] {
            assert_eq!(world_dumps_for(off), None, "{off:?}: off");
        }
        let env = std::env::var("XCL_FRAME_DUMP_WORLD").ok();
        assert_eq!(world_dumps(), world_dumps_for(env.as_deref()), "this process's switch");
    }

    /// The world's dumps (`WorldMark::due`): none before the world's first frame is marked, then
    /// every n-th present from the mark, the mark's present first, until `max` were recorded – one
    /// whose readback copy was not recorded is not counted; the mark's line once, after the mark,
    /// with its text.
    #[test]
    fn world_dumps_come_every_n_from_the_mark_up_to_max() {
        let m = WorldMark::new();
        let w = (3, 4);
        assert!((0..2318).all(|n| !m.due(n, w)), "no dump before the world's first frame");
        assert!(!m.first_say(), "no line before it");
        assert!(m.note(0x7A1E_0000_0000_7001, 2318));
        // (before any dump is recorded: the bound does not hide a due before the mark)
        assert!(!m.due(2317, w), "nothing before the mark");
        assert!(m.first_say() && !m.first_say(), "its line once");
        let mut dumped = Vec::new();
        for n in 2318..2360 {
            if m.due(n, w) {
                dumped.push(n);
                // (2324's readback could not be made: not counted)
                if n != 2324 {
                    m.recorded();
                }
            }
        }
        assert_eq!(dumped, [2318, 2321, 2324, 2327, 2330], "every 3rd from the mark, 4 recorded at most");
        assert!(!m.due(2333, w) && !m.due(2400, w), "the bound reached");
        // every 1: each present from the mark
        let m = WorldMark::new();
        assert!(m.note(0x7A1E_0000_0000_7002, 10));
        assert_eq!((0..20).filter(|&n| m.due(n, (1, 20))).collect::<Vec<_>>(), (10..20).collect::<Vec<_>>());
        assert_eq!(
            world_line(2318, 0x71f4_ac8a_d5eb_a33c, (5, 20)),
            "present: the world's first frame is near at present 2318 (a dispatch of 71f4ac8ad5eba33c skipped (XCL_SKIP_CS)): frames dumped every 5 presents from there, 20 at most (XCL_FRAME_DUMP_WORLD)"
        );
    }

    /// The mark keeps its first source (the design check's A1): the title's DeserializePipelineStateX
    /// – GTA VI's first comes ~4.6 s into its loading, long before its world – is no mark; the first
    /// skipped dispatch of a listed program is, and a later one of another program leaves it; no
    /// program, no mark. Through the hook (`device_x::deserialize_pso_x`) and `note_world_mark` on a
    /// world mark of this thread's own, and on a `WorldMark`.
    #[test]
    fn the_world_mark_keeps_its_first_source() {
        let _world = world_mark_for_test();
        let mut out = 0x7A1E_7EEEusize as *mut c_void;
        let hr = unsafe { super::super::device_x::deserialize_pso_x(std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), &mut out) };
        assert!(hr < 0 && out.is_null(), "the hook as before: a failure, no pipeline");
        assert!(world_mark_open() && test_world_mark().is_none(), "a DeserializePipelineStateX call is no mark");
        let before = presents();
        note_world_mark(0x7A1E_0000_0000_7101);
        let after = presents();
        note_world_mark(0x7A1E_0000_0000_7102);
        let (at, hash) = test_world_mark().expect("the skip marks the world");
        assert!(at >= before && at <= after, "marked at the presents so far");
        assert_eq!(hash, 0x7A1E_0000_0000_7101, "the first source kept");
        assert!(!world_mark_open());
        // a mark of its own
        let m = WorldMark::new();
        assert!(!m.note(0, 5) && m.open(), "no program: no mark");
        assert!(m.note(0x7A1E_0000_0000_7103, 2318));
        assert!(!m.note(0x7A1E_0000_0000_7104, 2400) && !m.note(0x7A1E_0000_0000_7103, 2500), "a later skip leaves it");
        assert_eq!(m.at(), Some((2318, 0x7A1E_0000_0000_7103)));
        assert!(!m.open());
    }

    /// XCL_FRAME_DUMP and XCL_FRAME_DUMP_FROM as before 0023.2 (`frame_dump_every_for`, `every_due`):
    /// unset none; `1` or not a number every 120th; a number over 1 every n-th, at 20 (or n − 1), the
    /// first 4 too; none before FROM.
    #[test]
    fn xcl_frame_dump_and_its_from_are_as_before() {
        assert_eq!(frame_dump_every_for(None), 0);
        assert_eq!(frame_dump_every_for(Some("1")), 120);
        assert_eq!(frame_dump_every_for(Some("x")), 120);
        assert_eq!(frame_dump_every_for(Some("300")), 300);
        assert_eq!(frame_dump_every_for(Some("3")), 3);
        assert!((0..1000).all(|n| !every_due(n, 0, 0)), "unset: none");
        assert_eq!((0..300).filter(|&n| every_due(n, 120, 0)).collect::<Vec<_>>(), [0, 1, 2, 3, 20, 140, 260]);
        assert_eq!((0..12).filter(|&n| every_due(n, 3, 0)).collect::<Vec<_>>(), [0, 1, 2, 3, 5, 8, 11]);
        assert_eq!((2190..2215).filter(|&n| every_due(n, 3, 2200)).collect::<Vec<_>>(), [2201, 2204, 2207, 2210, 2213], "none before FROM");
        // PP4's XCL_FRAME_DUMP=10 from 2250: 2259, 2269 … (its verdict)
        assert_eq!((2250..2290).filter(|&n| every_due(n, 10, 2250)).collect::<Vec<_>>(), [2259, 2269, 2279, 2289]);
    }
}
