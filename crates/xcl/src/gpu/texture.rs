//! Console textures from console memory → PC textures. On the console a texture is the
//! memory a T# points at: the title writes it already tiled (GFX10 swizzle, mip chain and
//! slices as addrlib lays them out – its archives store textures that way) and samples it
//! directly. A PC texture has an opaque layout, so every mip level of every slice is detiled
//! (`tiling::Chain`) into a D3D12 subresource and copied in. SW_LINEAR resources use
//! the GFX10 256-byte row, level and slice alignment directly.
//!
//! 2D textures, arrays and cubes, 3D textures (thick and thin modes) and linear ones, the _X
//! modes with the console's pipe configuration (`console_pipes`). What is not here yet: MSAA,
//! and the binding to the console API that creates textures in title memory (and tells when
//! the title rewrote one) – that comes with the game executable.

use super::desc::{self, Image, ImageType};
use super::fence;
use super::tiling::{self, Chain, PipeConfig};
use windows::Win32::Graphics::Direct3D12::*;

/// Pipes / packers of the console's GB_ADDR_CONFIG – only the XOR (_X) modes depend on it.
/// From the console's own layout library: every texel of every mode matches with 32 pipes /
/// 8 packers by default (Series X), 8 pipes / 4 packers with its hardware version 4 (taken
/// to be Series S).
pub const CONSOLE_PIPES: PipeConfig = PipeConfig { pipes_log2: 5, pkrs_log2: 3 };
pub const SERIES_S_PIPES: PipeConfig = PipeConfig { pipes_log2: 3, pkrs_log2: 2 };

/// The pipe configuration of the console XCL reports to the title (`XSystemGetDeviceType`).
pub fn console_pipes() -> PipeConfig {
    if crate::state::config().is_series_s() {
        SERIES_S_PIPES
    } else {
        CONSOLE_PIPES
    }
}

/// Linear data of one subresource: `depth` slices (3D, else 1) of `rows` rows of `row_bytes`
/// (elements: pixels or 4×4 blocks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subresource {
    pub rows: usize,
    pub row_bytes: usize,
    pub depth: usize,
    pub data: Vec<u8>,
}

/// Where and how a T#'s texture lies in console memory.
pub struct Placement {
    /// first byte (the T# address rounded down to a block; the rest is the base swizzle)
    pub start: u64,
    pub bytes: usize,
    pub chain: Chain,
    /// array slices (cube faces), or the storage layers of a 3D texture.
    pub slices: usize,
}

pub fn placement(t: &Image, cfg: PipeConfig) -> Result<Placement, String> {
    if !desc::valid_image_shape(t) {
        return Err(format!("invalid {:?} texture dimensions, mip range or array view", t.ty));
    }
    if !desc::valid_cube_view(t) {
        return Err(format!("cube view {}..{} is not a nonempty whole number of faces", t.base_array, t.depth));
    }
    if matches!(t.ty, ImageType::D2Msaa | ImageType::D2MsaaArray) {
        return Err(format!("texture {:?} – not yet (MSAA)", t.ty));
    }
    let mut surface = *t;
    if matches!(surface.ty, ImageType::D1 | ImageType::D1Array) {
        // The T# height field is ignored for 1D resources, just as image_d3d12 ignores it.
        surface.height = 1;
    }
    // linear (SW_MODE 0) included: addrlib's 256-byte rows, levels from the smallest
    let chain = tiling::image_chain(&surface, cfg).ok_or_else(|| format!("SW_MODE {} / format {} without a tiling pattern", t.swizzle_mode, t.format))?;
    let slices = match t.ty {
        ImageType::D1Array | ImageType::D2Array | ImageType::Cube => t.depth.max(1) as usize,
        ImageType::D3 => chain.layers(),
        _ => 1,
    };
    let start = t.address & !(chain.layout.block_bytes as u64 - 1);
    let bytes = chain.slice_bytes.checked_mul(slices).ok_or("tiled texture size overflow")?;
    Ok(Placement { start, bytes, chain, slices })
}

/// The subresources of `t` in D3D12 order (mip + slice × mips) from `mem`, its bytes from
/// `Placement::start` on.
pub fn subresources(t: &Image, mem: &[u8], cfg: PipeConfig) -> Result<Vec<Subresource>, String> {
    let p = placement(t, cfg)?;
    if mem.len() < p.bytes {
        return Err(format!("{} B of memory, but the texture takes {} B", mem.len(), p.bytes));
    }
    let chain = &p.chain;
    let e = 1usize << chain.layout.elem_log2;
    if matches!(t.ty, ImageType::D3) {
        return Ok(chain
            .levels
            .iter()
            .enumerate()
            .map(|(i, l)| Subresource {
                rows: l.height,
                row_bytes: l.width * e,
                depth: l.depth,
                data: chain.detile_volume(mem, i),
            })
            .collect());
    }
    let mut out = Vec::with_capacity(p.slices * chain.levels.len());
    for s in 0..p.slices {
        let slice = &mem[s * chain.slice_bytes..(s + 1) * chain.slice_bytes];
        for (i, l) in chain.levels.iter().enumerate() {
            out.push(Subresource { depth: 1, rows: l.height, row_bytes: l.width * e, data: chain.detile_level(slice, i, s) });
        }
    }
    Ok(out)
}

/// The console memory a T#'s texture occupies, when it lies in the unified memory (UMA).
fn checked_span(start: u64, bytes: usize) -> Result<(usize, usize), String> {
    if bytes == 0 {
        return Err("empty texture memory span".into());
    }
    let start = usize::try_from(start).map_err(|_| "texture address does not fit the host address space")?;
    let end = start.checked_add(bytes).ok_or("texture memory span overflows the host address space")?;
    Ok((start, end))
}

pub fn uma_bytes(t: &Image, cfg: PipeConfig) -> Result<&'static [u8], String> {
    let p = placement(t, cfg)?;
    let u = super::uma::get().ok_or("no UMA")?;
    let (a, end) = checked_span(p.start, p.bytes)?;
    if !u.contains(a) || !u.contains(end - 1) {
        return Err(format!("texture {a:#x}+{:#x} outside UMA", p.bytes));
    }
    // SAFETY: inside the UMA reservation, which lives for the whole process
    Ok(unsafe { std::slice::from_raw_parts(a as *const u8, p.bytes) })
}

fn err(x: windows::core::Error) -> String {
    format!("{x}")
}

/// A PC texture (default heap, left in the shader-resource states) with the console
/// texture's contents: `mem` from `Placement::start` on.
pub unsafe fn create(dev: &ID3D12Device, queue: &ID3D12CommandQueue, t: &Image, mem: &[u8], cfg: PipeConfig) -> Result<ID3D12Resource, String> {
    let subs = subresources(t, mem, cfg)?;
    let (rd, _) = desc::image_d3d12(t).ok_or_else(|| format!("format {} without a DXGI equivalent", t.format))?;
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r)
        .map_err(|x| format!("CreateCommittedResource: {x}"))?;
    let r = r.ok_or("CreateCommittedResource without a resource")?;
    upload(dev, queue, &r, &subs, D3D12_RESOURCE_STATE_COPY_DEST, SHADER_READ)?;
    Ok(r)
}

/// The states `create` leaves a texture in.
pub const SHADER_READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

fn validate_subresources(subs: &[Subresource]) -> Result<(), String> {
    validate_subresources_masked(subs, None)
}

/// `validate_subresources`; one `mask` leaves out (not copied) may have no texels.
fn validate_subresources_masked(subs: &[Subresource], mask: Option<&[bool]>) -> Result<(), String> {
    if subs.is_empty() {
        return Err("texture upload without subresources".into());
    }
    for (i, s) in subs.iter().enumerate() {
        if s.depth == 0 || s.rows == 0 || s.row_bytes == 0 {
            return Err(format!("texture subresource {i} has a zero dimension"));
        }
        let bytes = s
            .depth
            .checked_mul(s.rows)
            .and_then(|n| n.checked_mul(s.row_bytes))
            .ok_or_else(|| format!("texture subresource {i} size overflow"))?;
        let copied = mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
        if copied && s.data.len() < bytes {
            return Err(format!("texture subresource {i} has {} B, needs {bytes} B", s.data.len()));
        }
    }
    Ok(())
}

fn validate_subresource_count(rd: &D3D12_RESOURCE_DESC, count: usize) -> Result<(), String> {
    let arrays = match rd.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D | D3D12_RESOURCE_DIMENSION_TEXTURE2D => rd.DepthOrArraySize as usize,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 1,
        _ => return Err("texture upload requires a texture resource".into()),
    };
    // Every format accepted by desc::image_d3d12 is single-plane. Add the plane count here if
    // planar formats are introduced later.
    let expected = (rd.MipLevels as usize)
        .checked_mul(arrays)
        .ok_or("texture resource subresource count overflow")?;
    if count != expected {
        return Err(format!("texture upload has {count} subresources, resource requires {expected}"));
    }
    Ok(())
}

/// Copy `subs` (all subresources, D3D12 order) into `res` on `queue` and wait; `res` is in
/// `before` and ends in `after` (e.g. again after the title rewrote the memory).
pub unsafe fn upload(dev: &ID3D12Device, queue: &ID3D12CommandQueue, res: &ID3D12Resource, subs: &[Subresource], before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> Result<(), String> {
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(err)?;
    let staging = record_upload(dev, &list, res, subs, before, after)?;
    list.Close().map_err(err)?;
    {
        let _ops = crate::hle::d3d12x::d3d_ops();
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).map_err(err)?)]);
    }
    let r = wait(dev, queue);
    drop(staging);
    r
}

/// What `upload_batch` keeps for a queue between batches: its allocator and list, a fence, and
/// one persistently mapped upload buffer the batches' texels go through. Making them for every
/// batch – an upload buffer per texture, an allocator, a list and a fence per batch – cost a
/// retail game most of its frame once it streamed textures: each of those D3D12 calls waits for
/// the video memory manager, 200 – 650 ms apiece then.
struct Uploader {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
    /// (buffer, its mapped bytes, capacity)
    staging: Option<(ID3D12Resource, *mut u8, u64)>,
}

// D3D12 objects are free-threaded; the mapped pointer is only used by the holder of the uploader
unsafe impl Send for Uploader {}

/// queue (raw pointer) → its uploader, while no batch uses it
static UPLOADERS: std::sync::Mutex<Option<std::collections::HashMap<usize, Uploader>>> = std::sync::Mutex::new(None);

/// bytes of the upload buffers kept (`Uploader::staging`) and of one made for a texture over the
/// cap while its upload runs (`OwnStaging`); one left behind by a timed-out upload stays counted –
/// it is never dropped
static STAGING_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The upload buffers' bytes (`XCL_ACTIVITY`).
pub fn staging_bytes() -> u64 {
    STAGING_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// the smallest upload buffer made, and the placement alignment of texture data in it
const STAGING_MIN: u64 = 4 << 20;
const PLACEMENT: u64 = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64;

/// `XCL_UPLOAD_STAGING_MB`'s default: the kept upload buffer's bytes and one run's at most.
pub const STAGING_CAP: u64 = 128 << 20;

/// The cap on the kept upload buffer (`Uploader::staging`) and on one run of an upload
/// (`plan_runs`), and the title textures' batch (`batch_bytes`): `XCL_UPLOAD_STAGING_MB`, read once
/// (`host_main`, before the title runs). Before 0023.2 the kept buffer only grew, to the next power
/// of two of the largest batch: 4 → 32 → 128 → 256 MiB in run 66, the last at 92.1 s a block of its
/// own in D3DMetal's count (+256 MB for the rest of the run, wired while the GPU works). Unset or
/// not a number: 128 MiB. A number of MiB: that, raised to 16 (with 1 – 15 a texture of a few MiB
/// would go through a buffer of its own) and 4096 at most. `0`: no cap, as before 0023.2 – one run
/// a batch, the kept buffer grown to the next power of two, the title textures' batches 256 MiB.
pub fn staging_cap() -> Option<u64> {
    #[cfg(test)]
    if let Some(c) = TEST_CAP.with(|c| c.get()) {
        return c;
    }
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| staging_cap_for(std::env::var("XCL_UPLOAD_STAGING_MB").ok().as_deref()))
}

/// `XCL_UPLOAD_STAGING_MB`'s value → the cap (None: none) – `staging_cap`.
fn staging_cap_for(v: Option<&str>) -> Option<u64> {
    match v.and_then(|v| v.trim().parse::<u64>().ok()) {
        None => Some(STAGING_CAP),
        Some(0) => None,
        Some(mb) => Some(mb.clamp(16, 4096) << 20),
    }
}

/// The console bytes of one batch of title-texture uploads at most (`title_textures`): the cap – a
/// batch's PC staging bytes can be more, and `upload_batch_masked_run` cuts it in runs of at most
/// the cap; 256 MiB with none, as before 0023.2.
pub fn batch_bytes() -> usize {
    batch_bytes_for(staging_cap())
}

fn batch_bytes_for(cap: Option<u64>) -> usize {
    cap.map_or(256 << 20, |c| c as usize)
}

#[cfg(test)]
thread_local! {
    /// (tests) this thread's uploads' cap instead of `XCL_UPLOAD_STAGING_MB`'s (`Some(None)`: none)
    static TEST_CAP: std::cell::Cell<Option<Option<u64>>> = const { std::cell::Cell::new(None) };
    /// (tests) the runs of this thread's last upload: (items, staging bytes, a buffer of its own)
    static TEST_RUNS: std::cell::RefCell<Vec<(usize, u64, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// (tests) bytes of this thread's buffers of their own alive (`OwnStaging`): made, and not let
    /// go yet – `STAGING_BYTES` is the process's, which other tests move
    static TEST_OWN_LIVE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// (tests) what this thread added to and took from `STAGING_BYTES` for kept buffers
    /// (`Uploader::staging`, its Drop), and the most that sum reached: (now, peak)
    static TEST_KEPT_LIVE: std::cell::Cell<(i64, i64)> = const { std::cell::Cell::new((0, 0)) };
}

/// (tests) `TEST_KEPT_LIVE` moved by `bytes`, its peak kept
#[cfg(test)]
fn test_kept_moved(bytes: i64) {
    TEST_KEPT_LIVE.with(|l| {
        let now = l.get().0 + bytes;
        l.set((now, l.get().1.max(now)));
    });
}

impl Drop for Uploader {
    fn drop(&mut self) {
        if let Some((_, _, cap)) = &self.staging {
            STAGING_BYTES.fetch_sub(*cap, std::sync::atomic::Ordering::Relaxed);
            #[cfg(test)]
            test_kept_moved(-(*cap as i64));
        }
    }
}

impl Uploader {
    unsafe fn new(dev: &ID3D12Device) -> Result<Uploader, String> {
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(err)?;
        list.Close().map_err(err)?;
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
        Ok(Uploader { alloc, list, fence, value: 0, staging: None })
    }

    /// An upload buffer of at least `bytes` (one run's: not over the cap), mapped: the one kept, or
    /// a bigger one that replaces it – never made above the cap (`kept_capacity`).
    unsafe fn staging(&mut self, dev: &ID3D12Device, bytes: u64, cap: Option<u64>) -> Result<(ID3D12Resource, *mut u8), String> {
        if let Some((b, p, c)) = &self.staging {
            if *c >= bytes {
                return Ok((b.clone(), *p));
            }
        }
        let cap = kept_capacity(bytes, cap).ok_or("texture upload buffer size overflow")?;
        // The kept buffer has passed its last copy's fence (each run waits for its own, and an
        // uploader whose wait failed is forgotten, never kept): let it go before the bigger one is
        // made, so that growing never holds both (upstream 9db0989).
        if let Some((_, _, old)) = self.staging.take() {
            STAGING_BYTES.fetch_sub(old, std::sync::atomic::Ordering::Relaxed);
            #[cfg(test)]
            test_kept_moved(-(old as i64));
        }
        let b = buffer(dev, cap)?;
        let mut p = std::ptr::null_mut();
        b.Map(0, None, Some(&mut p)).map_err(err)?;
        STAGING_BYTES.fetch_add(cap, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        test_kept_moved(cap as i64);
        self.staging = Some((b.clone(), p as *mut u8, cap));
        Ok((b, p as *mut u8))
    }
}

/// The kept upload buffer's capacity for a run of `bytes` when the one kept is smaller (or there is
/// none): 4 MiB or the next power of two of `bytes`, as before 0023.2 – but never above the cap,
/// which a run on the kept buffer is never over (`plan_runs`; with a cap under 4 MiB, the cap).
/// None when that power of two is past u64 (upstream 9db0989's overflow check).
fn kept_capacity(bytes: u64, cap: Option<u64>) -> Option<u64> {
    let grown = bytes.max(STAGING_MIN).checked_next_power_of_two()?;
    Some(cap.map_or(grown, |c| grown.min(c.max(bytes))))
}

/// An upload buffer of its own for one texture whose staging is over the cap (`Run::own`), the
/// size of its layout: mapped, counted in `STAGING_BYTES` while it lives, dropped once its run's
/// copies were waited for – never kept (a texture of more than the cap on the PC would otherwise
/// grow the kept buffer past it for the rest of the run). Forgotten when that wait fails, as the
/// uploader is: the GPU may still read it.
struct OwnStaging {
    buffer: ID3D12Resource,
    mapped: *mut u8,
    bytes: u64,
}

impl OwnStaging {
    unsafe fn new(dev: &ID3D12Device, bytes: u64) -> Result<OwnStaging, String> {
        let buffer = buffer(dev, bytes)?;
        let mut p = std::ptr::null_mut();
        buffer.Map(0, None, Some(&mut p)).map_err(err)?;
        STAGING_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        TEST_OWN_LIVE.with(|l| l.set(l.get() + bytes));
        Ok(OwnStaging { buffer, mapped: p as *mut u8, bytes })
    }
}

impl Drop for OwnStaging {
    fn drop(&mut self) {
        STAGING_BYTES.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        TEST_OWN_LIVE.with(|l| l.set(l.get() - self.bytes));
    }
}

/// A texture over the cap went through an upload buffer of its own (`OwnStaging`): said the first
/// 4 times, then at powers of two.
fn note_own_staging(bytes: u64, cap: Option<u64>) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        crate::xlog_info!("{}", own_staging_line(bytes, cap, n));
    }
}

fn own_staging_line(bytes: u64, cap: Option<u64>, n: u64) -> String {
    format!(
        "title textures: an upload of one texture's {} MB went through an upload buffer of its own, past XCL_UPLOAD_STAGING_MB={}: made for it and let go once its copy ran ({n} so far)",
        bytes >> 20,
        cap.unwrap_or(0) >> 20
    )
}

/// One submit of an upload: planned items `items` (indices into the upload's planned items, in
/// order), each from its base (multiples of D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, from 0), the
/// staging bytes they take, and whether it goes through a buffer of its own (one texture over the
/// cap) rather than the kept one.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Run {
    items: std::ops::Range<usize>,
    bases: Vec<u64>,
    bytes: u64,
    own: bool,
}

/// The runs an upload whose planned items take `totals` staging bytes goes in: whole items in
/// order, at most `cap` bytes a run (bases from 0 in each), a texture over the cap alone in a run
/// of its own buffer; with no cap one run of everything (`XCL_UPLOAD_STAGING_MB=0`, as before
/// 0023.2). The cut is by the PC's staging bytes, not the console's: they are what the buffer
/// holds, and a texture's PC layout can be larger than its console bytes. (One texture is not cut
/// by subresource: its copy transitions the whole resource either way, and a second part would need
/// footprints of its own – for a case not seen.)
fn plan_runs(totals: &[u64], cap: Option<u64>) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for (i, &t) in totals.iter().enumerate() {
        if cap.is_some_and(|c| t > c) {
            runs.push(Run { items: i..i + 1, bases: vec![0], bytes: t, own: true });
            continue;
        }
        if let Some(r) = runs.last_mut().filter(|r| !r.own) {
            let base = r.bytes.div_ceil(PLACEMENT) * PLACEMENT;
            if cap.is_none_or(|c| base + t <= c) {
                r.items.end = i + 1;
                r.bases.push(base);
                r.bytes = base + t;
                continue;
            }
        }
        runs.push(Run { items: i..i + 1, bases: vec![0], bytes: t, own: false });
    }
    runs
}

/// What `run_all` appends to the error of an item of a run that was never submitted.
const NOT_SUBMITTED: &str = " – this part of the batch was not submitted";

/// Whether a failed item's error (`upload_batch_masked_run`'s Ok list) says its run was never
/// submitted – none of its copies reached the queue, so an upload at a later submit lands what this
/// one did not; a layout failure would fail again.
pub fn never_submitted(e: &str) -> bool {
    e.ends_with(NOT_SUBMITTED)
}

/// How one run of an upload failed: before its list was submitted (none of its copies reach the
/// GPU), or after (a Signal or a wait that failed: its copies land on the queue in its order).
#[derive(Debug)]
enum RunError {
    Before(String),
    After(String),
}

/// The runs `runs` of an upload one after the other, each through `run` (recorded, submitted and
/// waited for, as one batch was before 0023.2), and what the caller is told – `planned` is each
/// planned item's index in the caller's items, `failed` the items whose layout failed:
/// - every run ran: Ok(failed);
/// - run r failed before its submit: the first – Err, nothing was submitted (as before 0023.2); a
///   later one – Ok(failed ∪ the items of r and of every run after it, with the error): the caller
///   warns of them and tries lazy ones again, as for an item that failed;
/// - run r failed after its submit (a Signal or a wait): the last – Err with `executed`, as before
///   0023.2 (its copies land on the queue in its order, and the caller takes them as done); one with
///   runs after it – Ok(failed ∪ the items of every run after r, with the error) and `executed`:
///   runs up to r land in the queue's order, and the textures of the runs never submitted are not
///   reported uploaded (a lazy one would be taken to hold texels its tiles do not hold).
///
/// `executed`: whether any run was submitted.
fn run_all(runs: &[Run], planned: &[usize], mut failed: Vec<(usize, String)>, executed: &mut bool, mut run: impl FnMut(&Run) -> Result<(), RunError>) -> Result<Vec<(usize, String)>, String> {
    let not_submitted = |from: &[Run], e: &str| -> Vec<(usize, String)> {
        from.iter().flat_map(|r| r.items.clone()).filter_map(|i| planned.get(i)).map(|&k| (k, format!("{e}{NOT_SUBMITTED}"))).collect()
    };
    for (k, r) in runs.iter().enumerate() {
        match run(r) {
            Ok(()) => *executed = true,
            Err(RunError::Before(e)) if k == 0 => return Err(e),
            Err(RunError::Before(e)) => {
                failed.extend(not_submitted(&runs[k..], &e));
                return Ok(failed);
            }
            Err(RunError::After(e)) => {
                *executed = true;
                if k + 1 == runs.len() {
                    return Err(e);
                }
                failed.extend(not_submitted(&runs[k + 1..], &e));
                return Ok(failed);
            }
        }
    }
    Ok(failed)
}

/// Several uploads on one list, one wait: (resource, subresources, states) each – the states
/// the texture is in and is left in: one for every subresource, or one per subresource (D3D12
/// order). A failure of one is returned with its index; the others still run. The texels go
/// through the queue's kept upload buffer (`Uploader`).
pub unsafe fn upload_batch(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: &[(ID3D12Resource, Vec<Subresource>, Vec<D3D12_RESOURCE_STATES>)]) -> Result<Vec<(usize, String)>, String> {
    upload_batch_masked(dev, queue, items, &[])
}

/// `upload_batch` copying only the subresources `masks[i]` says of item i (None, or no mask for
/// it: all of them) – a reserved texture with tiles for some of its subresources
/// (`lazy_tex`). The barriers are the same.
pub unsafe fn upload_batch_masked(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    items: &[(ID3D12Resource, Vec<Subresource>, Vec<D3D12_RESOURCE_STATES>)],
    masks: &[Option<Vec<bool>>],
) -> Result<Vec<(usize, String)>, String> {
    upload_batch_masked_run(dev, queue, items, masks, &mut false)
}

/// `upload_batch_masked`; `executed` says, on an error too, whether copies were submitted (then
/// they land on `queue` in its order – a wait that timed out, a Signal that failed). The texels go
/// in runs of at most the cap (`staging_cap`, `plan_runs`), each recorded, submitted and waited for
/// on its own: the kept buffer is never made above the cap, and a texture over it goes through a
/// buffer of its own (`OwnStaging`). What a run that failed leaves the caller: `run_all`.
pub unsafe fn upload_batch_masked_run(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    items: &[(ID3D12Resource, Vec<Subresource>, Vec<D3D12_RESOURCE_STATES>)],
    masks: &[Option<Vec<bool>>],
    executed: &mut bool,
) -> Result<Vec<(usize, String)>, String> {
    *executed = false;
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let key = windows::core::Interface::as_raw(queue) as usize;
    let taken = UPLOADERS.lock().unwrap().as_mut().and_then(|m| m.remove(&key));
    let up = match taken {
        Some(u) => u,
        None => Uploader::new(dev)?,
    };
    // where each texture's texels go in the upload buffer: its layout (the runs place it)
    let mut failed = Vec::new();
    let mut planned = Vec::with_capacity(items.len());
    for (k, (res, subs, states)) in items.iter().enumerate() {
        let mask = masks.get(k).and_then(|m| m.as_deref());
        match layout_masked(dev, res, subs, states, states, mask) {
            Ok(l) => planned.push((k, l)),
            Err(e) => failed.push((k, e)),
        }
    }
    if planned.is_empty() {
        put_back(key, up);
        return Ok(failed);
    }
    let cap = staging_cap();
    let runs = plan_runs(&planned.iter().map(|(_, l)| l.total).collect::<Vec<_>>(), cap);
    #[cfg(test)]
    TEST_RUNS.with(|t| *t.borrow_mut() = runs.iter().map(|r| (r.items.len(), r.bytes, r.own)).collect());
    let index: Vec<usize> = planned.iter().map(|(k, _)| *k).collect();
    let mut up = Some(up);
    let done = run_all(&runs, &index, failed, executed, |run| {
        let Some(u) = up.as_mut() else { return Err(RunError::Before("texture copy: no uploader".into())) };
        let r = one_run(dev, queue, u, items, masks, &planned, run, cap);
        match &r {
            Ok(()) => {}
            // (a fresh uploader next time, as after a batch that failed before 0023.2)
            Err(RunError::Before(_)) => up = None,
            // the GPU may still read the upload buffer and run the list: they stay alive (a fresh
            // uploader next time) – freeing them under the GPU removed the device
            Err(RunError::After(_)) => std::mem::forget(up.take()),
        }
        r
    });
    if let Some(u) = up {
        put_back(key, u);
    }
    done
}

/// One run of `upload_batch_masked_run` on `up`: its texels into the kept buffer (or one of its
/// own), its copies recorded on the uploader's list, submitted, signalled and waited for (10 s).
#[allow(clippy::too_many_arguments)]
unsafe fn one_run(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    up: &mut Uploader,
    items: &[(ID3D12Resource, Vec<Subresource>, Vec<D3D12_RESOURCE_STATES>)],
    masks: &[Option<Vec<bool>>],
    planned: &[(usize, Layout)],
    run: &Run,
    cap: Option<u64>,
) -> Result<(), RunError> {
    use RunError::{After, Before};
    let own = if run.own {
        let o = OwnStaging::new(dev, run.bytes).map_err(Before)?;
        note_own_staging(run.bytes, cap);
        Some(o)
    } else {
        None
    };
    let (staging, mapped) = match &own {
        Some(o) => (o.buffer.clone(), o.mapped),
        None => up.staging(dev, run.bytes, cap).map_err(Before)?,
    };
    up.alloc.Reset().map_err(|e| Before(err(e)))?;
    up.list.Reset(&up.alloc, None).map_err(|e| Before(err(e)))?;
    for (i, &base) in run.items.clone().zip(&run.bases) {
        let Some((k, l)) = planned.get(i) else { continue };
        let Some((res, subs, states)) = items.get(*k) else { continue };
        let mask = masks.get(*k).and_then(|m| m.as_deref());
        record_into(&up.list, res, subs, l, states, states, &staging, mapped, base, mask);
    }
    up.list.Close().map_err(|e| Before(err(e)))?;
    {
        let _ops = crate::hle::d3d12x::d3d_ops();
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&up.list).map_err(|e| Before(err(e)))?)]);
    }
    up.value += 1;
    let copy_error = |e| format!("texture copy: {e}");
    let waited = match queue.Signal(&up.fence, up.value) {
        Err(e) => Err(copy_error(fence::api_error(dev, "Signal", e))),
        Ok(()) => fence::wait(&up.fence, up.value, dev, None, 10_000).map_err(copy_error),
    };
    if let Err(e) = waited {
        // (the list was submitted: a buffer of its own it reads stays alive, as the uploader does)
        std::mem::forget(own);
        return Err(After(e));
    }
    drop(own);
    Ok(())
}

fn put_back(key: usize, up: Uploader) {
    UPLOADERS.lock().unwrap().get_or_insert_with(Default::default).insert(key, up);
}

/// Record the copy of `subs` into `res` on `list` (barriers from `before` and back to `after`);
/// the staging buffer returned must live until the list has run.
pub unsafe fn record_upload(dev: &ID3D12Device, list: &ID3D12GraphicsCommandList, res: &ID3D12Resource, subs: &[Subresource], before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource, String> {
    record_upload_states(dev, list, res, subs, &[before], &[after])
}

/// `record_upload` with the states per subresource: `before` / `after` hold one state for every
/// subresource or one per subresource (D3D12 order; a title can leave its mips in different
/// states).
pub unsafe fn record_upload_states(
    dev: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    subs: &[Subresource],
    before: &[D3D12_RESOURCE_STATES],
    after: &[D3D12_RESOURCE_STATES],
) -> Result<ID3D12Resource, String> {
    let l = layout(dev, res, subs, before, after)?;
    let up = buffer(dev, l.total)?;
    let mut p = std::ptr::null_mut();
    up.Map(0, None, Some(&mut p)).map_err(err)?;
    record_into(list, res, subs, &l, before, after, &up, p as *mut u8, 0, None);
    up.Unmap(0, None);
    Ok(up)
}

/// Where the texels of an upload go in an upload buffer: each subresource's footprint (offsets
/// from 0) and rows, and the bytes of all of them.
struct Layout {
    fps: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    total: u64,
}

/// The `Layout` of uploading `subs` into `res`, checked against the resource.
unsafe fn layout(dev: &ID3D12Device, res: &ID3D12Resource, subs: &[Subresource], before: &[D3D12_RESOURCE_STATES], after: &[D3D12_RESOURCE_STATES]) -> Result<Layout, String> {
    layout_masked(dev, res, subs, before, after, None)
}

/// `layout`, the subresources `mask` leaves out (not copied) allowed to have no texels.
unsafe fn layout_masked(dev: &ID3D12Device, res: &ID3D12Resource, subs: &[Subresource], before: &[D3D12_RESOURCE_STATES], after: &[D3D12_RESOURCE_STATES], mask: Option<&[bool]>) -> Result<Layout, String> {
    validate_subresources_masked(subs, mask)?;
    let rd = copyable_desc(res);
    let n = subs.len();
    validate_subresource_count(&rd, n)?;
    for s in [before, after] {
        if s.len() != 1 && s.len() != n {
            return Err(format!("{} subresource states for {n} subresources", s.len()));
        }
    }
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut row_bytes = vec![0u64; n];
    let mut total = 0u64;
    dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), Some(&mut total));
    for (i, ((s, fp), (&nrows, &nbytes))) in subs.iter().zip(&fps).zip(rows.iter().zip(&row_bytes)).enumerate() {
        if s.rows != nrows as usize || s.depth != fp.Footprint.Depth as usize || s.row_bytes != nbytes as usize {
            return Err(format!(
                "texture subresource {i} is {}x{}x{} B, resource expects {}x{}x{} B",
                s.row_bytes, s.rows, s.depth, nbytes, nrows, fp.Footprint.Depth
            ));
        }
    }
    Ok(Layout { fps, rows, total })
}

/// The description of `res` for GetCopyableFootprints: a reserved texture's 64 KiB tiled
/// layout as the default one (the footprints of the texels are the same; `lazy_tex`).
pub unsafe fn copyable_desc(res: &ID3D12Resource) -> D3D12_RESOURCE_DESC {
    let mut d = res.GetDesc();
    if d.Layout == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE || d.Layout == D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE {
        d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    }
    d
}

/// Write `subs` into the mapped upload buffer `up` (`mapped`) from `base` (a multiple of
/// D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT) as `l` places them, and record their copies into
/// `res` on `list` (barriers from `before` and back to `after`) – those `mask` has (None: all).
#[allow(clippy::too_many_arguments)]
unsafe fn record_into(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    subs: &[Subresource],
    l: &Layout,
    before: &[D3D12_RESOURCE_STATES],
    after: &[D3D12_RESOURCE_STATES],
    up: &ID3D12Resource,
    mapped: *mut u8,
    base: u64,
    mask: Option<&[bool]>,
) {
    let n = subs.len();
    let wanted = |k: usize| mask.is_none_or(|m| m.get(k).copied().unwrap_or(false));
    for (k, ((s, fp), &nrows)) in subs.iter().zip(&l.fps).zip(&l.rows).enumerate() {
        if !wanted(k) {
            continue;
        }
        let pitch = fp.Footprint.RowPitch as usize;
        let row = s.row_bytes.min(pitch);
        // depth slices are NumRows rows apart (rows of 4×4 blocks for BCn)
        let slice_pitch = pitch * nrows as usize;
        for z in 0..(fp.Footprint.Depth as usize).min(s.depth) {
            for y in 0..(nrows as usize).min(s.rows) {
                let at = base as usize + fp.Offset as usize + z * slice_pitch + y * pitch;
                std::ptr::copy_nonoverlapping(s.data[(z * s.rows + y) * s.row_bytes..].as_ptr(), mapped.add(at), row);
            }
        }
    }
    let to_copy = transitions(res, before, &[D3D12_RESOURCE_STATE_COPY_DEST], n);
    if !to_copy.is_empty() {
        list.ResourceBarrier(&to_copy);
    }
    for (k, fp) in l.fps.iter().enumerate() {
        if !wanted(k) {
            continue;
        }
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(res),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k as u32 },
        };
        let placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: base + fp.Offset, Footprint: fp.Footprint };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(up), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: placed } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
    }
    let back = transitions(res, &[D3D12_RESOURCE_STATE_COPY_DEST], after, n);
    if !back.is_empty() {
        list.ResourceBarrier(&back);
    }
}

/// The transitions of `r`'s `n` subresources from `from` to `to` (each one state for all, or one
/// per subresource): one for all subresources when both are uniform, else one per subresource
/// that changes.
fn transitions(r: &ID3D12Resource, from: &[D3D12_RESOURCE_STATES], to: &[D3D12_RESOURCE_STATES], n: usize) -> Vec<D3D12_RESOURCE_BARRIER> {
    if from.len() == 1 && to.len() == 1 {
        return if from[0] == to[0] { Vec::new() } else { vec![transition(r, from[0], to[0])] };
    }
    let at = |s: &[D3D12_RESOURCE_STATES], k: usize| if s.len() == 1 { s[0] } else { s[k] };
    (0..n).filter(|&k| at(from, k) != at(to, k)).map(|k| transition_sub(r, k as u32, at(from, k), at(to, k))).collect()
}

/// Wait until `queue` has run everything submitted so far.
pub unsafe fn wait(dev: &ID3D12Device, queue: &ID3D12CommandQueue) -> Result<(), String> {
    let copy_error = |e| format!("texture copy: {e}");
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)
        .map_err(|e| copy_error(fence::api_error(dev, "CreateFence", e)))?;
    queue.Signal(&fence, 1).map_err(|e| copy_error(fence::api_error(dev, "Signal", e)))?;
    fence::wait(&fence, 1, dev, None, 10_000).map_err(copy_error)
}

unsafe fn buffer(dev: &ID3D12Device, size: u64) -> Result<ID3D12Resource, String> {
    let rd = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut r)
        .map_err(|x| format!("texture upload buffer: {x}"))?;
    r.ok_or_else(|| "texture upload buffer".into())
}

fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    transition_sub(r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after)
}

fn transition_sub(r: &ID3D12Resource, sub: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: sub,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn image(format: u32, ty: ImageType, w: u32, h: u32, slices: u32, mips: u32, mode: u32, address: u64) -> Image {
        Image {
            address,
            format,
            width: w,
            height: h,
            depth: slices,
            ty,
            base_level: 0,
            last_level: mips - 1,
            max_mip: mips - 1,
            base_array: 0,
            dst_sel: [4, 5, 6, 7],
            swizzle_mode: mode,
            min_lod: 0.0,
        }
    }

    #[test]
    fn texture_memory_spans_reject_empty_truncated_and_wrapping_addresses() {
        assert_eq!(checked_span(0x1000, 0x200).unwrap(), (0x1000, 0x1200));
        assert!(checked_span(0x1000, 0).unwrap_err().contains("empty"));
        assert!(checked_span(u64::MAX, 2).unwrap_err().contains("address"));
        assert!(checked_span((usize::MAX - 1) as u64, 2).unwrap_err().contains("overflows"));
        assert_eq!(checked_span((usize::MAX - 1) as u64, 1).unwrap(), (usize::MAX - 1, usize::MAX));
    }

    #[test]
    fn upload_subresources_are_validated_before_unsafe_copying() {
        assert!(validate_subresources(&[]).is_err());
        let zero = Subresource { depth: 1, rows: 0, row_bytes: 4, data: vec![] };
        assert!(validate_subresources(&[zero]).unwrap_err().contains("zero dimension"));
        let short = Subresource { depth: 2, rows: 3, row_bytes: 4, data: vec![0; 23] };
        assert_eq!(validate_subresources(&[short]).unwrap_err(), "texture subresource 0 has 23 B, needs 24 B");
        let overflow = Subresource { depth: usize::MAX, rows: 2, row_bytes: 1, data: vec![] };
        assert!(validate_subresources(&[overflow]).unwrap_err().contains("size overflow"));
        let complete = Subresource { depth: 2, rows: 3, row_bytes: 4, data: vec![0; 25] };
        assert!(validate_subresources(&[complete]).is_ok());
    }

    #[test]
    fn upload_requires_every_resource_subresource_exactly_once() {
        let mut rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DepthOrArraySize: 3,
            MipLevels: 4,
            ..Default::default()
        };
        assert!(validate_subresource_count(&rd, 12).is_ok());
        assert_eq!(validate_subresource_count(&rd, 11).unwrap_err(), "texture upload has 11 subresources, resource requires 12");
        assert_eq!(validate_subresource_count(&rd, 13).unwrap_err(), "texture upload has 13 subresources, resource requires 12");
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        rd.DepthOrArraySize = 9;
        assert!(validate_subresource_count(&rd, 4).is_ok());
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        assert!(validate_subresource_count(&rd, 4).unwrap_err().contains("requires a texture"));
    }

    /// Random linear subresources for `t`, and the console memory they are, tiled.
    fn console_texture(t: &Image) -> (Vec<Subresource>, Vec<u8>) {
        let p = placement(t, CONSOLE_PIPES).unwrap();
        let mut mem = vec![0u8; p.bytes];
        let mut subs = Vec::new();
        let mut n = 0x1234_5678u32;
        let mut random = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|_| {
                    n ^= n << 13;
                    n ^= n >> 17;
                    n ^= n << 5;
                    n as u8
                })
                .collect()
        };
        let chain = &p.chain;
        let e = 1usize << chain.layout.elem_log2;
        if matches!(t.ty, ImageType::D3) {
            for (i, l) in chain.levels.iter().enumerate() {
                let data = random(l.width * l.height * l.depth * e);
                chain.tile_volume(&mut mem, i, &data);
                subs.push(Subresource { rows: l.height, row_bytes: l.width * e, depth: l.depth, data });
            }
            return (subs, mem);
        }
        for s in 0..p.slices {
            let slice = &mut mem[s * chain.slice_bytes..(s + 1) * chain.slice_bytes];
            for (i, l) in chain.levels.iter().enumerate() {
                let data = random(l.width * l.height * e);
                chain.tile_level(slice, i, s, &data);
                subs.push(Subresource { depth: 1, rows: l.height, row_bytes: l.width * e, data });
            }
        }
        (subs, mem)
    }

    #[test]
    fn subresources_of_a_mipped_array_from_console_memory() {
        let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let t = image(rgba8, ImageType::D2Array, 96, 40, 3, 6, 5, 0x10_0000 | 0x300);
        let (want, mem) = console_texture(&t);
        let p = placement(&t, CONSOLE_PIPES).unwrap();
        assert_eq!((p.start, p.slices, want.len()), (0x10_0000, 3, 18));
        assert_eq!(subresources(&t, &mem, CONSOLE_PIPES).unwrap(), want);
        assert!(subresources(&t, &mem[..mem.len() - 1], CONSOLE_PIPES).is_err());
    }

    #[test]
    fn one_dimensional_arrays_ignore_tsharp_height_for_linear_and_tiled_layouts() {
        let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let gpu = device();
        for mode in [0, 1] {
            let t = image(rgba8, ImageType::D1Array, 33, 37, 2, 3, mode, 0x36_0000);
            let mut normalized = t;
            normalized.height = 1;
            assert_eq!(placement(&t, CONSOLE_PIPES).unwrap().bytes, placement(&normalized, CONSOLE_PIPES).unwrap().bytes);
            let (want, mem) = console_texture(&t);
            assert!(want.iter().all(|s| s.rows == 1));
            assert_eq!(subresources(&t, &mem, CONSOLE_PIPES).unwrap(), want);
            if let Some((dev, queue)) = &gpu {
                unsafe {
                    let res = create(dev, queue, &t, &mem, CONSOLE_PIPES).unwrap();
                    assert_eq!(read_back(dev, queue, &res, &want), want);
                }
            }
        }
    }

    #[test]
    fn non_array_2d_ignores_tsharp_depth_for_linear_and_tiled_uploads() {
        let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let gpu = device();
        for mode in [0, 1] {
            let t = image(rgba8, ImageType::D2, 17, 3, 9, 2, mode, 0x37_0000);
            assert_eq!(desc::image_d3d12(&t).unwrap().0.DepthOrArraySize, 1);
            assert_eq!(placement(&t, CONSOLE_PIPES).unwrap().slices, 1);
            let (want, mem) = console_texture(&t);
            assert_eq!(subresources(&t, &mem, CONSOLE_PIPES).unwrap(), want);
            if let Some((dev, queue)) = &gpu {
                unsafe {
                    let res = create(dev, queue, &t, &mem, CONSOLE_PIPES).unwrap();
                    assert_eq!(read_back(dev, queue, &res, &want), want);
                }
            }
        }
    }

    #[test]
    fn invalid_cube_face_ranges_are_rejected_before_placement() {
        let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let mut t = image(rgba8, ImageType::Cube, 16, 16, 5, 1, 1, 0x37_8000);
        assert!(placement(&t, CONSOLE_PIPES).err().unwrap().contains("whole number of faces"));
        t.depth = 12;
        t.base_array = 12;
        assert!(placement(&t, CONSOLE_PIPES).err().unwrap().contains("whole number of faces"));
        t.base_array = 6;
        assert!(placement(&t, CONSOLE_PIPES).is_ok());
    }

    #[test]
    fn invalid_mip_counts_are_rejected_before_layout_shifts() {
        let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let mut t = image(rgba8, ImageType::D2, 8, 4, 1, 4, 0, 0x37_c000);
        assert!(placement(&t, CONSOLE_PIPES).is_ok());
        t.max_mip = 32;
        t.last_level = 32;
        assert!(placement(&t, CONSOLE_PIPES).err().unwrap().contains("invalid"));
        t.max_mip = 4;
        t.last_level = 4;
        assert!(placement(&t, CONSOLE_PIPES).is_err());
        t.max_mip = 3;
        t.last_level = 2;
        t.base_level = 3;
        assert!(placement(&t, CONSOLE_PIPES).is_err());
    }

    #[test]
    fn oversized_array_depth_is_rejected_before_placement_allocation() {
        let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let t = image(rgba8, ImageType::D2Array, 1, 1, u16::MAX as u32 + 1, 1, 1, 0x37_d000);
        assert!(placement(&t, CONSOLE_PIPES).err().unwrap().contains("invalid"));
        assert!(desc::image_d3d12(&t).is_none());
    }

    fn device() -> Option<(ID3D12Device, ID3D12CommandQueue)> {
        unsafe {
            let dev = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0).ok()?;
            let queue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).ok()?;
            Some((dev, queue))
        }
    }

    /// Every subresource of a PC texture, read back (rows of `row_bytes`).
    unsafe fn read_back(dev: &ID3D12Device, queue: &ID3D12CommandQueue, res: &ID3D12Resource, subs: &[Subresource]) -> Vec<Subresource> {
        let rd = res.GetDesc();
        let n = subs.len();
        let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
        let mut nrows = vec![0u32; n];
        let mut total = 0u64;
        dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(nrows.as_mut_ptr()), None, Some(&mut total));
        let mut rb: Option<ID3D12Resource> = None;
        let bd = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
        let rb = rb.unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        list.ResourceBarrier(&[transition(res, SHADER_READ, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        for (k, fp) in fps.iter().enumerate() {
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(res), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k as u32 } };
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        list.ResourceBarrier(&[transition(res, D3D12_RESOURCE_STATE_COPY_SOURCE, SHADER_READ)]);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).unwrap())]);
        wait(dev, queue).unwrap();
        let mut p = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).unwrap();
        let out = subs
            .iter()
            .zip(fps.iter().zip(&nrows))
            .map(|(s, (fp, &nr))| {
                let pitch = fp.Footprint.RowPitch as usize;
                let mut data = Vec::with_capacity(s.depth * s.rows * s.row_bytes);
                for z in 0..s.depth {
                    for y in 0..s.rows {
                        data.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(fp.Offset as usize + (z * nr as usize + y) * pitch), s.row_bytes));
                    }
                }
                Subresource { rows: s.rows, row_bytes: s.row_bytes, depth: s.depth, data }
            })
            .collect();
        rb.Unmap(0, None);
        out
    }

    /// Tiled console memory → PC texture → read back = the linear data it was tiled from, for
    /// every mip and slice: an RGBA8 array with 4 KB tiles, a BC7 cube with 64 KB tiles, 3D
    /// textures (thick 4 KB / 64 KB, BC1 thick, linear) and a linear 2D texture.
    #[test]
    fn gpu_console_textures_upload_every_mip_and_slice() {
        let Some((dev, queue)) = device() else {
            println!("no D3D12 device – skipping");
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let bc7 = desc::gfx10_format(DXGI_FORMAT_BC7_UNORM).unwrap();
        let bc1 = desc::gfx10_format(DXGI_FORMAT_BC1_UNORM).unwrap();
        let rgba16f = desc::gfx10_format(DXGI_FORMAT_R16G16B16A16_FLOAT).unwrap();
        for t in [
            image(rgba8, ImageType::D2Array, 200, 72, 3, 8, 5, 0x40_0000),
            image(bc7, ImageType::Cube, 256, 256, 6, 9, 10, 0x80_0000),
            image(rgba8, ImageType::D3, 40, 24, 20, 6, 5, 0x100_0000),
            image(rgba16f, ImageType::D3, 64, 64, 64, 7, 9, 0x200_0000),
            image(bc1, ImageType::D3, 64, 32, 8, 4, 5, 0x300_0000),
            image(rgba8, ImageType::D3, 33, 17, 5, 3, 0, 0x400_0000),
            image(rgba8, ImageType::D2, 100, 30, 1, 7, 0, 0x500_0000),
        ] {
            let (want, mem) = console_texture(&t);
            unsafe {
                let res = create(&dev, &queue, &t, &mem, CONSOLE_PIPES).unwrap();
                let got = read_back(&dev, &queue, &res, &want);
                for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(g == w, "format {} {:?} mode {} subresource {k} ({} × {} rows × {} B) differs", t.format, t.ty, t.swizzle_mode, w.depth, w.rows, w.row_bytes);
                }
            }
        }
    }

    /// Batches through one queue share its upload buffer (`Uploader`): two batches of three
    /// textures (mips, an odd size, BC7) each read back what was uploaded, and the second batch
    /// made no new upload buffer.
    #[test]
    fn gpu_upload_batches_reuse_the_queues_upload_buffer() {
        let Some((dev, queue)) = device() else {
            println!("no D3D12 device – skipping");
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        unsafe {
            let make = |w: u64, h: u32, mips: u16, format| -> ID3D12Resource {
                let rd = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: w,
                    Height: h,
                    DepthOrArraySize: 1,
                    MipLevels: mips,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, SHADER_READ, None, &mut r).unwrap();
                r.unwrap()
            };
            // every subresource of `r`, filled with a pattern of `seed`
            let subs = |r: &ID3D12Resource, seed: u8| -> Vec<Subresource> {
                let rd = r.GetDesc();
                let n = rd.MipLevels as usize;
                let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
                let (mut rows, mut row_bytes) = (vec![0u32; n], vec![0u64; n]);
                dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), None);
                (0..n)
                    .map(|k| {
                        let (r, b, d) = (rows[k] as usize, row_bytes[k] as usize, fps[k].Footprint.Depth as usize);
                        Subresource { rows: r, row_bytes: b, depth: d, data: (0..r * b * d).map(|i| (i as u8).wrapping_mul(31) ^ seed ^ k as u8).collect() }
                    })
                    .collect()
            };
            let textures = [make(64, 64, 7, DXGI_FORMAT_R8G8B8A8_UNORM), make(100, 30, 1, DXGI_FORMAT_R8G8B8A8_UNORM), make(256, 256, 9, DXGI_FORMAT_BC7_UNORM)];
            let key = windows::core::Interface::as_raw(&queue) as usize;
            let kept = || UPLOADERS.lock().unwrap().as_ref().and_then(|m| m.get(&key)).and_then(|u| u.staging.as_ref()).map(|s| (windows::core::Interface::as_raw(&s.0) as usize, s.2));
            let mut buffers = Vec::new();
            for round in 0..2u8 {
                let items: Vec<_> = textures.iter().enumerate().map(|(i, r)| (r.clone(), subs(r, round * 16 + i as u8), vec![SHADER_READ])).collect();
                assert!(upload_batch(&dev, &queue, &items).unwrap().is_empty(), "round {round}: an upload failed");
                for (i, (r, want, _)) in items.iter().enumerate() {
                    let got = read_back(&dev, &queue, r, want);
                    for (k, (g, w)) in got.iter().zip(want).enumerate() {
                        assert!(g == w, "round {round}, texture {i}, subresource {k} differs");
                    }
                }
                buffers.push(kept().expect("the queue's upload buffer is kept"));
            }
            assert_eq!(buffers[0], buffers[1], "the second batch made a new upload buffer");
        }
    }

    /// (tests) This thread's uploads go with cap `cap` until the guard is dropped.
    fn cap_for_test(cap: Option<u64>) -> impl Drop {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                TEST_CAP.with(|c| c.set(None));
            }
        }
        TEST_CAP.with(|c| c.set(Some(cap)));
        Restore
    }

    /// (tests) The runs of this thread's last upload: (textures, staging bytes, a buffer of its own).
    fn last_runs() -> Vec<(usize, u64, bool)> {
        TEST_RUNS.with(|t| t.borrow().clone())
    }

    /// (tests) The upload buffer `queue`'s uploader keeps: (buffer, capacity).
    fn kept(queue: &ID3D12CommandQueue) -> Option<(usize, u64)> {
        let key = windows::core::Interface::as_raw(queue) as usize;
        UPLOADERS.lock().unwrap().as_ref().and_then(|m| m.get(&key)).and_then(|u| u.staging.as_ref()).map(|s| (windows::core::Interface::as_raw(&s.0) as usize, s.2))
    }

    /// (tests) No uploader kept for `queue`: one an earlier queue left at its address (idle – an
    /// uploader is kept only after its last wait) is let go.
    fn forget_uploader(queue: &ID3D12CommandQueue) {
        let key = windows::core::Interface::as_raw(queue) as usize;
        let gone = UPLOADERS.lock().unwrap().as_mut().and_then(|m| m.remove(&key));
        drop(gone);
    }

    /// (tests) A 2D texture of `w` × `h` with `mips` levels in the shader-read states.
    unsafe fn texture_2d(dev: &ID3D12Device, w: u64, h: u32, mips: u16, format: DXGI_FORMAT) -> ID3D12Resource {
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, SHADER_READ, None, &mut r).unwrap();
        r.unwrap()
    }

    /// (tests) Every subresource of `r`, filled with a pattern of `seed`.
    unsafe fn pattern(dev: &ID3D12Device, r: &ID3D12Resource, seed: u8) -> Vec<Subresource> {
        let rd = r.GetDesc();
        let n = rd.MipLevels as usize;
        let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
        let (mut rows, mut row_bytes) = (vec![0u32; n], vec![0u64; n]);
        dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), None);
        (0..n)
            .map(|k| {
                let (r, b, d) = (rows[k] as usize, row_bytes[k] as usize, fps[k].Footprint.Depth as usize);
                Subresource { rows: r, row_bytes: b, depth: d, data: (0..r * b * d).map(|i| (i as u8).wrapping_mul(31) ^ (i >> 9) as u8 ^ seed ^ k as u8).collect() }
            })
            .collect()
    }

    /// (tests) Every texture of `items` reads back what was uploaded into it.
    unsafe fn assert_read_back(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: &[(ID3D12Resource, Vec<Subresource>, Vec<D3D12_RESOURCE_STATES>)], what: &str) {
        for (i, (r, want, _)) in items.iter().enumerate() {
            let got = read_back(dev, queue, r, want);
            for (k, (g, w)) in got.iter().zip(want).enumerate() {
                assert!(g == w, "{what}: texture {i}, subresource {k} differs");
            }
        }
    }

    /// GP3 at 1/128 of its scale – this thread's cap 1 MiB for XCL_UPLOAD_STAGING_MB's 128: a batch
    /// of seven textures of 320 KiB on the PC (2.2 MiB, as a batch of 300 MB is 2.3 caps) goes in 3
    /// runs of whole textures through the queue's kept buffer, made at the cap and never above it;
    /// then one texture of 1.6 MiB (as one of 200 MB is 1.6 caps) goes through a buffer of its own
    /// and leaves the kept one as it was. Every texel reads back as uploaded.
    #[test]
    fn gpu_an_upload_over_the_staging_cap_goes_in_runs_and_never_grows_the_kept_buffer_past_it() {
        let Some((dev, queue)) = device() else {
            println!("no D3D12 device – skipping");
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        let cap = 1u64 << 20;
        let _cap = cap_for_test(Some(cap));
        unsafe {
            forget_uploader(&queue);
            let textures: Vec<_> = (0..7).map(|_| texture_2d(&dev, 256, 320, 1, DXGI_FORMAT_R8G8B8A8_UNORM)).collect();
            let items: Vec<_> = textures.iter().enumerate().map(|(i, r)| (r.clone(), pattern(&dev, r, i as u8 * 16), vec![SHADER_READ])).collect();
            assert!(upload_batch(&dev, &queue, &items).unwrap().is_empty(), "an upload failed");
            let runs = last_runs();
            assert_eq!(runs.iter().map(|r| (r.0, r.2)).collect::<Vec<_>>(), [(3, false), (3, false), (1, false)], "runs: {runs:?}");
            assert!(runs.iter().all(|r| r.1 <= cap), "a run over the cap: {runs:?}");
            assert_read_back(&dev, &queue, &items, "in runs");
            let before = kept(&queue).expect("the queue's upload buffer is kept");
            assert_eq!(before.1, cap, "the kept buffer is made at the cap (4 MiB before 0023.2)");
            // one texture over the cap: a buffer of its own, the kept one untouched
            let big = texture_2d(&dev, 512, 800, 1, DXGI_FORMAT_R8G8B8A8_UNORM);
            let one = vec![(big.clone(), pattern(&dev, &big, 0x5A), vec![SHADER_READ])];
            assert_eq!(TEST_OWN_LIVE.with(|l| l.get()), 0);
            assert!(upload_batch(&dev, &queue, &one).unwrap().is_empty(), "the upload over the cap failed");
            let runs = last_runs();
            assert!(runs.len() == 1 && runs[0].0 == 1 && runs[0].1 > cap && runs[0].2, "runs: {runs:?}");
            assert_eq!(TEST_OWN_LIVE.with(|l| l.get()), 0, "the buffer of its own is let go once its copy ran");
            assert_read_back(&dev, &queue, &one, "through a buffer of its own");
            assert_eq!(kept(&queue), Some(before), "the kept buffer is the one it was, at the cap");
            // and a batch under the cap after it: the kept buffer again
            assert!(upload_batch(&dev, &queue, &items[..2]).unwrap().is_empty());
            assert_eq!(last_runs().iter().map(|r| (r.0, r.2)).collect::<Vec<_>>(), [(2, false)]);
            assert_read_back(&dev, &queue, &items[..2], "after it");
            assert_eq!(kept(&queue), Some(before));
            forget_uploader(&queue);
        }
    }

    /// A small batch with the default cap (or XCL_UPLOAD_STAGING_MB=0, or any cap of 16 MiB or
    /// more) is one run through the queue's kept buffer, made as before 0023.2: 4 MiB, the next
    /// power of two of 4 MiB or more.
    #[test]
    fn gpu_a_small_upload_batch_is_one_run_through_the_kept_buffer_as_before() {
        let Some((dev, queue)) = device() else {
            println!("no D3D12 device – skipping");
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        unsafe {
            forget_uploader(&queue);
            let textures = [
                texture_2d(&dev, 64, 64, 7, DXGI_FORMAT_R8G8B8A8_UNORM),
                texture_2d(&dev, 100, 30, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
                texture_2d(&dev, 256, 256, 9, DXGI_FORMAT_BC7_UNORM),
            ];
            let items: Vec<_> = textures.iter().enumerate().map(|(i, r)| (r.clone(), pattern(&dev, r, 0x40 + i as u8), vec![SHADER_READ])).collect();
            assert!(upload_batch(&dev, &queue, &items).unwrap().is_empty(), "an upload failed");
            let runs = last_runs();
            assert!(runs.len() == 1 && runs[0].0 == 3 && !runs[0].2, "one run: {runs:?}");
            assert_eq!(kept(&queue).map(|k| k.1), Some(STAGING_MIN), "the kept buffer as before 0023.2");
            assert_read_back(&dev, &queue, &items, "one run");
            forget_uploader(&queue);
        }
    }

    /// The runs of an upload (`plan_runs`): 300 MiB of 1-MiB textures at the cap of 128 MiB go in 3
    /// runs of whole textures (128, 128 and 44), each from base 0; a texture of 200 MiB alone in a
    /// run through a buffer of its own, the ones around it in runs of their own; bases at the
    /// placement alignment; exactly the cap fits a run; with no cap (`XCL_UPLOAD_STAGING_MB=0`) one
    /// run of everything, as before 0023.2. The kept buffer for capped runs is never above the cap.
    #[test]
    fn an_upload_plan_goes_in_runs_of_at_most_the_cap() {
        let mib = 1u64 << 20;
        let cap = Some(STAGING_CAP);
        let runs = plan_runs(&[mib; 300], cap);
        assert_eq!(runs.iter().map(|r| r.items.len()).collect::<Vec<_>>(), [128, 128, 44]);
        assert!(runs.iter().all(|r| !r.own && r.bytes <= STAGING_CAP && r.bases[0] == 0), "{runs:?}");
        assert_eq!((runs[1].items.clone(), runs[2].items.clone()), (128..256, 256..300));
        assert_eq!(runs[2].bases, (0..44).map(|k| k * mib).collect::<Vec<_>>());
        assert!(runs.iter().all(|r| kept_capacity(r.bytes, cap).is_some_and(|c| c <= STAGING_CAP)));
        // a texture of 200 MiB between smaller ones: alone, through a buffer of its own
        assert_eq!(
            plan_runs(&[3 * mib, 5 * mib, 200 * mib, 7 * mib], cap),
            [
                Run { items: 0..2, bases: vec![0, 3 * mib], bytes: 8 * mib, own: false },
                Run { items: 2..3, bases: vec![0], bytes: 200 * mib, own: true },
                Run { items: 3..4, bases: vec![0], bytes: 7 * mib, own: false },
            ]
        );
        // bases at the placement alignment (512 B)
        assert_eq!(plan_runs(&[1000, 1000, 1000], cap), [Run { items: 0..3, bases: vec![0, 1024, 2048], bytes: 3048, own: false }]);
        // exactly the cap fits; a byte more starts a run
        assert_eq!(plan_runs(&[64 * mib, 64 * mib], cap).len(), 1);
        assert_eq!(plan_runs(&[64 * mib, 64 * mib + 1], cap).len(), 2);
        assert_eq!(plan_runs(&[STAGING_CAP], cap), [Run { items: 0..1, bases: vec![0], bytes: STAGING_CAP, own: false }]);
        // no cap: one run of everything, its buffer grown as before 0023.2
        let runs = plan_runs(&[mib; 300], None);
        assert_eq!((runs.len(), runs[0].items.clone(), runs[0].bytes, runs[0].own), (1, 0..300, 300 * mib, false));
        assert_eq!(kept_capacity(runs[0].bytes, None), Some(512 * mib));
        assert_eq!(plan_runs(&[200 * mib, mib], None).len(), 1);
        assert!(plan_runs(&[], cap).is_empty());
    }

    /// `XCL_UPLOAD_STAGING_MB`: unset or not a number 128 MiB; a number of MiB raised to 16 and at
    /// most 4096; `0` no cap. The title textures' batch follows it (256 MiB with none, as before
    /// 0023.2). The kept buffer is grown as before 0023.2 – the next power of two of 4 MiB or more –
    /// but never above the cap (one under 4 MiB: the cap). This process's switch as it was read; the
    /// line of an upload over the cap.
    #[test]
    fn the_upload_staging_cap_is_read_in_mib_and_zero_is_as_before() {
        let mib = 1u64 << 20;
        assert_eq!(staging_cap_for(None), Some(128 * mib));
        assert_eq!(staging_cap_for(Some("x")), Some(128 * mib));
        assert_eq!(staging_cap_for(Some("")), Some(128 * mib));
        assert_eq!(staging_cap_for(Some(" 64 ")), Some(64 * mib));
        assert_eq!(staging_cap_for(Some("5")), Some(16 * mib));
        assert_eq!(staging_cap_for(Some("99999")), Some(4096 * mib));
        assert_eq!(staging_cap_for(Some("0")), None);
        assert_eq!(batch_bytes_for(Some(128 * mib)), 128 << 20);
        assert_eq!(batch_bytes_for(Some(16 * mib)), 16 << 20);
        assert_eq!(batch_bytes_for(None), 256 << 20);
        assert_eq!(kept_capacity(mib, Some(128 * mib)), Some(4 * mib));
        assert_eq!(kept_capacity(33 * mib, Some(128 * mib)), Some(64 * mib));
        assert_eq!(kept_capacity(100 * mib, Some(128 * mib)), Some(128 * mib));
        assert_eq!(kept_capacity(128 * mib, Some(128 * mib)), Some(128 * mib));
        assert_eq!(kept_capacity(129 * mib, None), Some(256 * mib), "no cap: as before 0023.2");
        assert_eq!(kept_capacity(u64::MAX, None), None, "past u64: an error, not a buffer of 0 bytes");
        assert_eq!(kept_capacity(700 << 10, Some(mib)), Some(mib), "a cap under 4 MiB: the cap");
        let env = std::env::var("XCL_UPLOAD_STAGING_MB").ok();
        assert_eq!(staging_cap(), staging_cap_for(env.as_deref()), "this process's switch");
        assert_eq!(batch_bytes(), batch_bytes_for(staging_cap()));
        assert_eq!(
            own_staging_line(200 << 20, Some(128 << 20), 3),
            "title textures: an upload of one texture's 200 MB went through an upload buffer of its own, past XCL_UPLOAD_STAGING_MB=128: made for it and let go once its copy ran (3 so far)"
        );
    }

    /// What a run that failed leaves the caller (`run_all`; the design check's A4): a failure after
    /// its submit (a Signal or a wait) in run 1 of 3 gives runs 2-3's textures as failed – never
    /// submitted – and the copies before as submitted (Ok, `executed`); in the last run Err with
    /// `executed`, as one batch's failure before 0023.2; one before its submit in run 1 is Err with
    /// nothing submitted, in run 2 gives runs 2-3's textures as failed. A texture whose layout failed
    /// stays failed; the texts name the failure.
    #[test]
    fn a_failed_run_gives_the_textures_of_the_runs_not_submitted_as_failed() {
        // ten textures: #4's layout failed; the others in 3 runs of 3 textures of 40 MiB at 128
        let planned = [0usize, 1, 2, 3, 5, 6, 7, 8, 9];
        let runs = plan_runs(&[40 << 20; 9], Some(STAGING_CAP));
        assert_eq!(runs.iter().map(|r| r.items.clone()).collect::<Vec<_>>(), [0..3, 3..6, 6..9]);
        let layout = vec![(4usize, "layout".to_string())];
        let go = |fail: Option<(usize, bool)>| {
            let (mut executed, mut called) = (false, 0usize);
            let r = run_all(&runs, &planned, layout.clone(), &mut executed, |_| {
                called += 1;
                match fail {
                    Some((at, true)) if at + 1 == called => Err(RunError::After("texture copy: timed out".into())),
                    Some((at, false)) if at + 1 == called => Err(RunError::Before("Reset".into())),
                    _ => Ok(()),
                }
            });
            (r, executed, called)
        };
        let failed = |r: &Result<Vec<(usize, String)>, String>| r.as_ref().map(|f| f.iter().map(|x| x.0).collect::<Vec<_>>()).map_err(Clone::clone);
        let (r, executed, called) = go(None);
        assert_eq!((failed(&r), executed, called), (Ok(vec![4]), true, 3), "all ran");
        let (r, executed, called) = go(Some((0, true)));
        assert_eq!((failed(&r), executed, called), (Ok(vec![4, 3, 5, 6, 7, 8, 9]), true, 1), "a wait in run 1 of 3: runs 2-3 not submitted");
        assert_eq!(r.as_ref().unwrap()[1].1, "texture copy: timed out – this part of the batch was not submitted");
        // (what the caller tells them by – C-F3: the textures never submitted, not the layout failure)
        let unsent: Vec<usize> = r.unwrap().into_iter().filter(|(_, e)| never_submitted(e)).map(|(k, _)| k).collect();
        assert_eq!(unsent, [3, 5, 6, 7, 8, 9], "every texture of the runs not submitted, not #4");
        let (before, _, _) = go(Some((1, false)));
        assert!(before.unwrap().iter().filter(|(k, _)| *k != 4).all(|(_, e)| never_submitted(e)), "before run 2's submit: runs 2-3 never submitted");
        assert!(!never_submitted("layout") && !never_submitted("texture copy: timed out"));
        let (r, executed, called) = go(Some((1, true)));
        assert_eq!((failed(&r), executed, called), (Ok(vec![4, 7, 8, 9]), true, 2), "a wait in run 2: run 3 not submitted");
        let (r, executed, called) = go(Some((2, true)));
        assert_eq!((failed(&r), executed, called), (Err("texture copy: timed out".to_string()), true, 3), "a wait in the last run: as before 0023.2");
        let (r, executed, called) = go(Some((0, false)));
        assert_eq!((failed(&r), executed, called), (Err("Reset".to_string()), false, 1), "before run 1's submit: nothing submitted");
        let (r, executed, called) = go(Some((1, false)));
        assert_eq!((failed(&r), executed, called), (Ok(vec![4, 3, 5, 6, 7, 8, 9]), true, 2), "before run 2's submit: runs 2-3 not submitted");
        // one run (a batch under the cap): as before 0023.2
        let one = plan_runs(&[1 << 20; 3], Some(STAGING_CAP));
        let mut executed = false;
        assert_eq!(run_all(&one, &[0, 1, 2], Vec::new(), &mut executed, |_| Err(RunError::After("lost".into()))), Err("lost".to_string()));
        assert!(executed);
    }

    /// (upstream 9db0989) A large mixed batch – a 128 MiB RGBA texture, then it with a 4 MiB BC7
    /// one – reads back byte for byte and keeps its staging tight: under the cap (`staging_cap`,
    /// 128 MiB by default) the 132 MiB batch goes in two runs on the kept buffer of 128 MiB, which
    /// the repeated batch reuses; no D3D12 debug errors with XCL_D3D12_DEBUG. Before that the kept
    /// buffer grows: the BC7 texture alone keeps one of 4 MiB, and the RGBA one alone then a new
    /// one of 128 MiB – the 4 MiB one let go, and taken off `STAGING_BYTES`, before the bigger one
    /// is made, so this thread's kept bytes peak at 128 MiB, never 132 (`TEST_KEPT_LIVE`); both
    /// read back byte for byte, and the uploader's Drop takes its buffer off again.
    #[test]
    fn gpu_large_mixed_upload_keeps_tight_staging_and_exact_pixels() {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory6};

        unsafe {
            if std::env::var_os("XCL_D3D12_DEBUG").is_some() {
                match crate::gpu::agility::configuration_interface::<ID3D12Debug>(&CLSID_D3D12Debug) {
                    Ok(debug) => debug.EnableDebugLayer(),
                    Err(error) => println!("D3D12 debug layer unavailable: {error}"),
                }
            }
            let factory: IDXGIFactory6 = CreateDXGIFactory1().expect("DXGI factory");
            let selector = crate::gpu::adapter::Selector::from_env_or("auto");
            let selected = crate::gpu::adapter::candidates(&factory, &selector).into_iter().find_map(|(a, desc)| {
                crate::gpu::agility::create_device(&a, D3D_FEATURE_LEVEL_11_0).ok().map(|dev| (dev, desc))
            });
            let Some((dev, desc)) = selected else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            };
            println!("large upload adapter: {}", String::from_utf16_lossy(&desc.Description).trim_end_matches('\0'));
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            // the default cap on this thread whatever XCL_UPLOAD_STAGING_MB says, and no uploader an
            // earlier queue left at this queue's address
            let _cap = cap_for_test(Some(STAGING_CAP));
            forget_uploader(&queue);
            let make = |width, height, format| {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: width, Height: height,
                    DepthOrArraySize: 1, MipLevels: 1, Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
                };
                let mut out = None::<ID3D12Resource>;
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, SHADER_READ, None, &mut out).unwrap();
                out.unwrap()
            };
            let pixels = |rows: usize, row_bytes: usize, seed: u8| {
                let data = (0..rows * row_bytes).map(|i| (i as u8).wrapping_mul(31) ^ (i >> 13) as u8 ^ seed).collect();
                vec![Subresource { depth: 1, rows, row_bytes, data }]
            };
            let rgba = (make(8192, 4096, DXGI_FORMAT_R8G8B8A8_UNORM), pixels(4096, 32768, 27), vec![SHADER_READ]);
            let bc7 = (make(2048, 2048, DXGI_FORMAT_BC7_UNORM), pixels(512, 8192, 91), vec![SHADER_READ]);
            let key = queue.as_raw() as usize;
            let kept = || {
                let guard = UPLOADERS.lock().unwrap();
                let stage = guard.as_ref().unwrap()[&key].staging.as_ref().unwrap();
                (stage.0.as_raw() as usize, stage.2)
            };
            let batch = [rgba, bc7];
            // the growth: this thread's kept bytes from here, the peak reset
            let base = TEST_KEPT_LIVE.with(|l| {
                let now = l.get().0;
                l.set((now, now));
                now
            });
            assert!(upload_batch(&dev, &queue, &batch[1..]).unwrap().is_empty());
            let small = kept();
            assert_eq!(small.1, 4 << 20, "the BC7 texture alone: a kept buffer of 4 MiB");
            assert!(read_back(&dev, &queue, &batch[1].0, &batch[1].1) == batch[1].1, "BC7 alone pixel mismatch");
            assert!(upload_batch(&dev, &queue, &batch[..1]).unwrap().is_empty());
            let first = kept();
            let (now, peak) = TEST_KEPT_LIVE.with(|l| l.get());
            assert_eq!((now - base, peak - base), (128 << 20, 128 << 20), "grown to 128 MiB, the 4 MiB buffer let go before");
            assert!(read_back(&dev, &queue, &batch[0].0, &batch[0].1) == batch[0].1, "RGBA alone pixel mismatch");
            let before = std::time::Instant::now();
            assert!(upload_batch(&dev, &queue, &batch).unwrap().is_empty());
            let growth = before.elapsed();
            let grown = kept();
            for (resource, bytes, _) in &batch {
                assert!(read_back(&dev, &queue, resource, bytes) == *bytes, "mixed batch pixel mismatch");
            }
            let before = std::time::Instant::now();
            assert!(upload_batch(&dev, &queue, &batch).unwrap().is_empty());
            let repeat = before.elapsed();
            let reused = kept();
            for (resource, bytes, _) in &batch {
                assert!(read_back(&dev, &queue, resource, bytes) == *bytes, "repeat pixel mismatch");
            }
            // Drop the test's large uploader after its last copy fence and readbacks have passed.
            let uploader = UPLOADERS.lock().unwrap().as_mut().unwrap().remove(&key);
            drop(uploader);
            assert_eq!(TEST_KEPT_LIVE.with(|l| l.get().0) - base, 0, "the kept buffer taken off STAGING_BYTES with its uploader");
            if let Ok(info) = dev.cast::<ID3D12InfoQueue>() {
                let mut errors = 0;
                for index in 0..info.GetNumStoredMessagesAllowedByRetrievalFilter() {
                    let mut size = 0;
                    info.GetMessage(index, None, &mut size).unwrap();
                    let mut buffer = vec![0usize; size.div_ceil(std::mem::size_of::<usize>())];
                    let msg = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    info.GetMessage(index, Some(msg), &mut size).unwrap();
                    if matches!((*msg).Severity, D3D12_MESSAGE_SEVERITY_ERROR | D3D12_MESSAGE_SEVERITY_CORRUPTION) {
                        errors += 1;
                    }
                }
                println!("D3D12 debug errors or corruption messages: {errors}");
                assert_eq!(errors, 0);
            }
            println!("large upload: request={} B first_capacity={} B grown_capacity={} B growth={growth:?} repeat={repeat:?} byte_exact=true",
                (128 + 4) << 20, first.1, grown.1);
            assert_eq!(first.1, 128 << 20);
            assert_eq!(grown, first, "132 MiB at the cap of 128 MiB: two runs on the kept buffer, never a bigger one");
            assert_eq!(grown, reused, "the repeated batch must reuse the staging buffer");
        }
    }

    /// Mean |level `k` - level `k - 1` scaled down 2×| per channel (0..255 scale) of a texture
    /// with `ch` channels of `cb` bytes (unorm); None when the sizes do not halve.
    fn mip_error(big: &Subresource, small: &Subresource, ch: usize, cb: usize) -> Option<f64> {
        let e = ch * cb;
        let (bw, bh, sw, sh) = (big.row_bytes / e, big.rows, small.row_bytes / e, small.rows);
        if sw * 2 != bw || sh * 2 != bh {
            return None;
        }
        let get = |d: &[u8], w: usize, x: usize, y: usize, c: usize| -> u32 {
            let o = (y * w + x) * e + c * cb;
            if cb == 1 {
                d[o] as u32
            } else {
                u16::from_le_bytes([d[o], d[o + 1]]) as u32 >> 8
            }
        };
        let mut sum = 0u64;
        for y in 0..sh {
            for x in 0..sw {
                for c in 0..ch {
                    let avg = (get(&big.data, bw, 2 * x, 2 * y, c) + get(&big.data, bw, 2 * x + 1, 2 * y, c) + get(&big.data, bw, 2 * x, 2 * y + 1, c) + get(&big.data, bw, 2 * x + 1, 2 * y + 1, c) + 2) / 4;
                    sum += (avg as i32 - get(&small.data, sw, x, y, c) as i32).unsigned_abs() as u64;
                }
            }
        }
        Some(sum as f64 / (sw * sh * ch) as f64)
    }

    /// The retail TTPF archive (`XCL_SAMPLE_TTPF`): (1) the mip chain model gives the space
    /// every texture takes; (2) on its uncompressed unorm textures each detiled mip level is
    /// close to the level above it scaled down 2× (mip tail levels included), while the same
    /// tail levels read from a wrong place in the tail block (origin 0, 0) are not.
    #[test]
    fn retail_ttpf_textures_detile_with_their_mip_chains() {
        let Ok(path) = std::env::var("XCL_SAMPLE_TTPF") else {
            println!("XCL_SAMPLE_TTPF not set – skipping");
            return;
        };
        let a = Ttpf::open(&path);
        let (mut fit, mut sized, mut unreadable) = (0, 0, 0);
        let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let (mut checked, mut close, mut worst) = (0, 0, Vec::new());
        let (mut tail_levels, mut tail_err, mut wrong_err) = (0, 0.0f64, 0.0f64);
        let mut volumes = Vec::new();
        for t in &a.textures {
            let Some((e, side, _)) = ttpf_element(t.dxgi) else { continue };
            let gfx10 = match (e, side) {
                (0, 1) => 1,
                (1, 1) => 7,
                (2, 1) => rgba8,
                (3, 1) => 62,
                (3, 4) => 169,
                _ => 171,
            };
            let ty = match t.dim {
                3 => ImageType::D3,
                2 => ImageType::Cube,
                _ if t.slices > 1 => ImageType::D2Array,
                _ => ImageType::D2,
            };
            let img = image(gfx10, ty, t.w, t.h, t.slices, t.mips, t.mode, 0);
            let p = placement(&img, CONSOLE_PIPES).unwrap();
            sized += 1;
            if p.bytes == t.end - t.start || p.bytes.div_ceil(4096) * 4096 == t.end - t.start {
                fit += 1;
            }
            // volumes of 16-bit float texels (colour-grading LUTs): neighbours along x and z
            // differ little read as thick blocks, a lot read as 2D slices
            if t.dim == 3 && matches!(t.dxgi, 10 | 54) {
                if let Some(mem) = a.read(t.start, t.end) {
                    let thick = subresources(&img, &mem, CONSOLE_PIPES).unwrap().remove(0);
                    let flat = image(gfx10, ImageType::D2Array, t.w, t.h, t.slices, t.mips, t.mode, 0);
                    let as_2d: Vec<u8> = subresources(&flat, &mem, CONSOLE_PIPES).unwrap().into_iter().flat_map(|s| s.data).collect();
                    let (w, h, d, e) = (t.w as usize, t.h as usize, t.slices as usize, 1usize << e);
                    volumes.push((t.index, roughness(&thick.data, w, h, d, e), roughness(&as_2d, w, h, d, e)));
                }
            }
            // unorm channels: R8 / A8, RGBA8 / BGRA8, RGBA16
            let (ch, cb) = match t.dxgi {
                61 | 65 => (1, 1),
                27..=29 | 87 | 90 | 91 => (4, 1),
                11 => (4, 2),
                _ => continue,
            };
            if t.mips < 2 || t.slices != 1 {
                continue;
            }
            let Some(mem) = a.read(t.start, t.start + p.bytes) else {
                unreadable += 1;
                continue;
            };
            let subs = subresources(&img, &mem, CONSOLE_PIPES).unwrap();
            let mut bad = 0.0f64;
            for k in 1..subs.len() {
                let Some(err) = mip_error(&subs[k - 1], &subs[k], ch, cb) else { continue };
                bad = bad.max(err);
                // control: a tail level read from the tail block's corner
                let chain = &p.chain;
                let l = chain.levels[k];
                if l.origin != (0, 0) && l.width >= 2 && l.height >= 2 {
                    let mut wrong = chain.clone();
                    wrong.levels[k].origin = (0, 0);
                    let ws = Subresource { depth: 1, rows: l.height, row_bytes: subs[k].row_bytes, data: wrong.detile_level(&mem, k, 0) };
                    tail_levels += 1;
                    tail_err += err;
                    wrong_err += mip_error(&subs[k - 1], &ws, ch, cb).unwrap();
                }
            }
            checked += 1;
            if bad < 8.0 {
                close += 1;
            } else if worst.len() < 8 {
                worst.push((t.index, t.w, t.h, t.mips, t.mode, bad));
            }
        }
        let n = tail_levels.max(1) as f64;
        println!("TTPF: the mip chain model size matches for {fit} of {sized} textures");
        println!("TTPF: textures with mips (R8/RGBA8/RGBA16): {close} of {checked} – every mip close to the previous one downscaled (< 8/255), {unreadable} in unreadable blocks; outliers: {worst:?}");
        println!("TTPF: {tail_levels} levels in the mip tail – error {:.2}/255, at the wrong place in the block {:.2}/255", tail_err / n, wrong_err / n);
        println!("TTPF: volumes (index, neighbour difference as thick blocks, as 2D slices): {volumes:?}");
        assert!(fit * 100 >= sized * 99, "mip chain model: {fit} / {sized}");
        assert!(checked >= 5 && close * 100 >= checked * 90, "mips: {close} / {checked}");
        assert!(tail_levels >= 5 && wrong_err > 3.0 * tail_err, "mip tail: {tail_err} vs {wrong_err}");
        assert!(!volumes.is_empty() && volumes.iter().all(|v| v.2 > 3.0 * v.1), "volumes: {volumes:?}");
    }

    /// Mean |difference| between x and z neighbours of the first channel (half floats, `e`-byte
    /// texels) of a `w` × `h` × `d` volume, relative to the mean |value|.
    fn roughness(v: &[u8], w: usize, h: usize, d: usize, e: usize) -> f64 {
        let half = |b: u16| -> f64 {
            let (s, x, m) = ((b >> 15) as i32, ((b >> 10) & 31) as i32, (b & 1023) as f64);
            let v = if x == 0 { m / 1024.0 * 2f64.powi(-14) } else { (1.0 + m / 1024.0) * 2f64.powi(x - 15) };
            if s == 1 { -v } else { v }
        };
        let at = |x: usize, y: usize, z: usize| half(u16::from_le_bytes([v[((z * h + y) * w + x) * e], v[((z * h + y) * w + x) * e + 1]]));
        let (mut diff, mut mag) = (0.0, 0.0);
        for z in 0..d - 1 {
            for y in 0..h {
                for x in 0..w - 1 {
                    let c = at(x, y, z);
                    diff += (at(x + 1, y, z) - c).abs() + (at(x, y, z + 1) - c).abs();
                    mag += c.abs();
                }
            }
        }
        diff / mag.max(1e-9)
    }

    /// (element log2, pixels per side, uncompressed) of the DXGI formats the archive uses
    fn ttpf_element(dxgi: u32) -> Option<(u32, u32, bool)> {
        Some(match dxgi {
            70..=72 | 79..=81 => (3, 4, false),
            73..=78 | 82..=84 | 94..=99 => (4, 4, false),
            10 | 11 => (3, 1, true),
            27..=29 | 87 | 90 | 91 => (2, 1, true),
            54 => (1, 1, true),
            61 | 65 => (0, 1, true),
            _ => return None,
        })
    }

    struct TtpfTexture {
        index: usize,
        w: u32,
        h: u32,
        dxgi: u32,
        mode: u32,
        mips: u32,
        slices: u32,
        /// dword 1 bits 21-23: 1 2D, 2 cube, 3 volume (slices = depth), 5 2D array
        dim: u32,
        start: usize,
        end: usize,
    }

    /// Just enough of a .ttpf archive: its zlib blocks of one unpacked stream and the texture
    /// table.
    struct Ttpf {
        d: Vec<u8>,
        /// (file offset, position in the stream), by position
        blocks: Vec<(usize, usize)>,
        textures: Vec<TtpfTexture>,
        cache: std::cell::RefCell<HashMap<usize, Option<std::rc::Rc<Vec<u8>>>>>,
    }

    impl Ttpf {
        fn open(path: &str) -> Ttpf {
            let d = std::fs::read(path).unwrap();
            let u32_at = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
            assert_eq!(&d[..4], b"RDS5");
            let total = u32_at(8) as usize | (u32_at(0xc) as usize & 0xff) << 32;
            let at = (u32_at(0x10) as usize) << 8;
            let n = (u32_at(4) as usize).min((at - 0x18) / 8);
            let mut blocks: Vec<(usize, usize)> = (0..n)
                .filter_map(|i| {
                    let v = u64::from_le_bytes(d[0x18 + 8 * i..0x20 + 8 * i].try_into().unwrap());
                    let pos = ((v >> 24) & 0xff_ffff) | ((v >> 48) & 0xf) << 24;
                    (v != 0).then_some((((v & 0xff_ffff) << 8) as usize, (pos << 6) as usize))
                })
                .collect();
            blocks.sort_by_key(|b| b.1);
            let count = u32_at(at + 8) as usize;
            let mut textures: Vec<TtpfTexture> = (0..count)
                .map(|i| {
                    let o = at + 16 + 16 * i;
                    let (a, b, c) = (u32_at(o), u32_at(o + 4), u32_at(o + 8));
                    TtpfTexture {
                        index: i,
                        w: (a & 0x3fff) + 1,
                        h: ((a >> 14) & 0x3fff) + 1,
                        dxgi: (b & 0x3ff) >> 3,
                        // tile mode bits: 0 = 64 KB tiles (SW_64KB_D), else 4 KB (SW_4KB_S)
                        mode: if (b >> 24) & 3 == 0 { 10 } else { 5 },
                        mips: (a >> 28).max(1),
                        slices: ((b >> 10) & 0x7ff) + 1,
                        dim: (b >> 21) & 7,
                        start: (c & 0x1f_ffff) as usize * 4096 + 0x800,
                        end: total,
                    }
                })
                .collect();
            let mut by_start: Vec<usize> = (0..count).collect();
            by_start.sort_by_key(|&i| textures[i].start);
            for k in 0..count.saturating_sub(1) {
                textures[by_start[k]].end = textures[by_start[k + 1]].start;
            }
            Ttpf { d, blocks, textures, cache: Default::default() }
        }

        /// bytes [a, b) of the unpacked stream (None: in a block that is not zlib)
        fn read(&self, a: usize, b: usize) -> Option<Vec<u8>> {
            let mut out = Vec::with_capacity(b - a);
            let mut pos = a;
            while pos < b {
                let i = self.blocks.partition_point(|bl| bl.1 <= pos).checked_sub(1)?;
                let data = self.block(i)?;
                let from = pos - self.blocks[i].1;
                let to = (b - self.blocks[i].1).min(data.len());
                if to <= from {
                    return None;
                }
                out.extend_from_slice(&data[from..to]);
                pos += to - from;
            }
            Some(out)
        }

        fn block(&self, i: usize) -> Option<std::rc::Rc<Vec<u8>>> {
            self.cache
                .borrow_mut()
                .entry(i)
                .or_insert_with(|| {
                    let off = self.blocks[i].0;
                    let next = self.blocks.iter().map(|b| b.0).filter(|&o| o > off).min().unwrap_or(self.d.len());
                    let src = self.d.get(off..next)?;
                    (src.first() == Some(&0x78)).then(|| miniz_oxide::inflate::decompress_to_vec_zlib(src).ok().map(std::rc::Rc::new)).flatten()
                })
                .clone()
        }
    }
}
