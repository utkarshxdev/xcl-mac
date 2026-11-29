//! Root arguments of console code, bound when it dispatches with a translated pipeline.
//!
//! A translated console shader reads its root arguments the console's way (user SGPRs s4…,
//! the rest from a table at s[0:1]: `console_list::user_data`) and memory through XCL's
//! shader ABI (u0 io, u1 res, u2… unified memory). So on a command list of console code the
//! compute root signature and root arguments are kept here – packed by the root signature's
//! layout – instead of going to the PC list, and each Dispatch with a translated pipeline
//! binds the ABI root signature, writes the user SGPRs (`io`) and the argument table to
//! unified memory and dispatches. That memory stays until the list's allocator is reset.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::console_list::{self, Layout, Param};
use super::indirect;

#[derive(Default)]
struct State {
    layout: Option<Arc<Layout>>,
    args: Vec<u8>,
    /// the graphics root signature's layout and arguments
    layout_gfx: Option<Arc<Layout>>,
    args_gfx: Vec<u8>,
    /// the title's graphics root signature (a PC object), bound before a draw with an
    /// untranslated pipeline – created with it – since SetGraphicsRootSignature binds nothing
    rs_gfx: usize,
    pso: usize,
    allocator: usize,
    /// unified memory of this recording (io, argument tables)
    uma: Vec<usize>,
    /// where the next draw's io and argument table go (blocks in `uma`)
    arena: crate::gpu::uma::Arena,
    res_buf: Option<(ID3D12Resource, u64, usize)>,
    res_retired: Vec<(ID3D12Resource, u64, usize)>,
    /// the `res` blocks (unified memory) of this recording's translated compute dispatches
    /// (`res_block`): given a new serial and a count of 0 when the recording runs again
    res_blocks: Vec<usize>,
    /// this recording was submitted (`before_submit`)
    submitted: bool,
}

static ALLOC_RES: Mutex<Option<HashMap<usize, Vec<(ID3D12Resource, u64, usize)>>>> = Mutex::new(None);
static FREE_RES: Mutex<Vec<(ID3D12Resource, u64, usize)>> = Mutex::new(Vec::new());

fn hold_res_until_reset(allocator: usize, mut bufs: Vec<(ID3D12Resource, u64, usize)>) {
    if bufs.is_empty() || allocator == 0 {
        return;
    }
    ALLOC_RES.lock().unwrap().get_or_insert_with(HashMap::new).entry(allocator).or_default().append(&mut bufs);
}

pub(super) fn release_allocator_res(allocator: usize) {
    let Some(bufs) = ALLOC_RES.lock().unwrap().as_mut().and_then(|m| m.remove(&allocator)) else { return };
    let mut free = FREE_RES.lock().unwrap();
    let mut bufs = bufs.into_iter();
    let slots = 16usize.saturating_sub(free.len());
    free.extend(bufs.by_ref().take(slots));
    // Dropping the excess resources may call back into D3D12.
    drop(free);
    drop(bufs);
}

static STATES: Mutex<Option<HashMap<usize, State>>> = Mutex::new(None);

/// draws / dispatches of console code: with a translated pipeline, skipped, with a PC one
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// draws and dispatches of console code so far (`XCL_ACTIVITY`)
pub fn activity() -> (u64, u64) {
    (COUNTS[DRAWS].load(Ordering::Relaxed), COUNTS[DISPATCHES].load(Ordering::Relaxed))
}
const DRAWS: usize = 0;
const DRAWS_SKIPPED: usize = 1;
const DRAWS_PC: usize = 2;
const DISPATCHES: usize = 3;
const DISPATCHES_SKIPPED: usize = 4;

fn count(k: usize) {
    #[cfg(test)]
    MY_COUNTS.with(|c| {
        let mut v = c.get();
        v[k] += 1;
        c.set(v);
    });
    let n = COUNTS[k].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 64 {
        let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        let (allocators, blocks) = console_list::pending_blocks();
        let (coherent_used, coherent_total, sparse_used) = crate::gpu::uma::get()
            .map_or((0, 0, 0), |u| (u.used() >> 20, u.size() >> 20, u.sparse_used() >> 20));
        crate::xlog_info!(
            "D3D12.X: console code so far: {} draws with translated pipelines ({} skipped, {} with PC pipelines), {} dispatches ({} skipped); coherent {coherent_used}/{coherent_total} MB, sparse {sparse_used} MB, {blocks} blocks held for {allocators} allocators",
            c[DRAWS], c[DRAWS_SKIPPED], c[DRAWS_PC], c[DISPATCHES], c[DISPATCHES_SKIPPED],
        );
    }
}

/// Why a pipeline must not reach the PC (`unbuilt`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Unbuilt {
    /// a stand-in whose real pipeline was not there when the bind resolved it (a build that ended
    /// just after, or one no bind waited for)
    Building,
    /// … still being built while binds go on without it (`pso_async`: past its wait, the big lane)
    Late,
    /// a stand-in whose build failed or was refused (`XCL_PSO_MAX_DXIL_KB`, `XCL_NO_BUILD_CS`)
    Failed,
    /// a pipeline of XCL's fallback shaders (`real::fallback_kind`)
    Fallback,
}

impl Unbuilt {
    fn describe(self) -> &'static str {
        match self {
            Unbuilt::Building => "its pipeline was still being built when this was recorded",
            Unbuilt::Late => "its pipeline is late: still being built while binds go on without it",
            Unbuilt::Failed => "its pipeline's build failed or was refused",
            Unbuilt::Fallback => "XCL's fallback shaders stand in for shaders without a translation",
        }
    }
}

/// work skipped because its pipeline was not built or is a fallback (`skip_unbuilt`), by where
/// (`pso_async::note_skip` is told of the same skips less those of fallbacks)
static UNBUILT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const U_DISPATCH: usize = 0;
const U_INDIRECT_COMPUTE: usize = 1;
const U_INDIRECT_DRAW: usize = 2;
const U_DISPATCH_MESH: usize = 3;
const U_DRAW: usize = 4;
const U_WHERE: [&str; 5] = ["Dispatch", "ExecuteIndirect (compute)", "ExecuteIndirect (draws)", "DispatchMesh", "draw"];

/// `XCL_STANDIN_SKIP=0`: ExecuteIndirect and DispatchMesh hold back only a stand-in whose build is
/// not over, as before 0023 – a failed or refused one, and a pipeline of XCL's fallback shaders, go
/// to the PC with the title's arguments and whatever root signature the list holds (the invalid
/// pair of `execute_indirect`'s note). For bisecting only: with group A's refusals it is that call.
fn standin_skip_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_STANDIN_SKIP").map_or(true, |v| v.trim() != "0");
        if !on {
            crate::xlog_warn!("XCL_STANDIN_SKIP=0: ExecuteIndirect and DispatchMesh of a stand-in whose build failed or was refused, or of XCL's fallback shaders, go to the PC as before 0023 – a root signature that does not match the pipeline");
        }
        on
    })
}

/// `XCL_STANDIN_SKIP_DRAWS=0`: a draw with a stand-in whose pipeline is not built, or with XCL's
/// fallback shaders, is drawn with them and counted with the PC pipelines, as before 0023 (they
/// draw nothing; a point list one magenta pixel at the centre).
fn standin_skip_draws_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_STANDIN_SKIP_DRAWS").map_or(true, |v| v.trim() != "0"))
}

/// Why `raw`, resolved to `resolved` (`pso_async::resolve_wait`), must not go to the PC, and whether
/// it computes. A stand-in the bind still holds – `resolved == raw`: its real pipeline was not there
/// when it was resolved; a build that ends between the two looks must not send the stand-in – or a
/// pipeline of XCL's fallback shaders. None: a real pipeline, or the title's own PC pipeline.
fn unbuilt(raw: usize, resolved: usize) -> Option<(Unbuilt, bool)> {
    if resolved == raw {
        if let Some(s) = super::pso_async::standin_state(raw) {
            let why = if s.late && !s.done {
                Unbuilt::Late
            } else if s.done && !s.built {
                Unbuilt::Failed
            } else {
                Unbuilt::Building
            };
            return Some((why, s.compute));
        }
    }
    super::real::fallback_kind(resolved).map(|compute| (Unbuilt::Fallback, compute))
}

/// The gate of ExecuteIndirect and DispatchMesh (`XCL_STANDIN_SKIP=0`: only a stand-in whose
/// build is not over, as `is_pending` did).
fn held_back(raw: usize, resolved: usize) -> Option<(Unbuilt, bool)> {
    if standin_skip_on() {
        return unbuilt(raw, resolved);
    }
    super::pso_async::standin_state(raw).filter(|s| !s.done).map(|s| (if s.late { Unbuilt::Late } else { Unbuilt::Building }, s.compute))
}

#[cfg(test)]
thread_local! {
    /// (tests) this thread's last skip: (pipeline, where, why)
    static LAST_UNBUILT: std::cell::Cell<Option<(usize, usize, Unbuilt)>> = const { std::cell::Cell::new(None) };
    /// (tests) `COUNTS` of this thread's binds: the suite runs on 6 threads, and exact deltas of the
    /// process's counts race
    static MY_COUNTS: std::cell::Cell<[u64; 5]> = const { std::cell::Cell::new([0; 5]) };
}

#[cfg(test)]
fn take_last_unbuilt() -> Option<(usize, usize, Unbuilt)> {
    LAST_UNBUILT.with(|c| c.take())
}

/// Work with `raw` (`why`) skipped at `at`: counted (`UNBUILT`, and the dispatches or draws
/// skipped), a stand-in's skip told to `pso_async` (its program's tally – at every place, never
/// for a fallback), the first 8 of each place and then every 2^k-th logged.
fn skip_unbuilt(at: usize, raw: usize, why: Unbuilt) {
    UNBUILT[at].fetch_add(1, Ordering::Relaxed);
    count(if matches!(at, U_DISPATCH | U_INDIRECT_COMPUTE) { DISPATCHES_SKIPPED } else { DRAWS_SKIPPED });
    if why != Unbuilt::Fallback {
        super::pso_async::note_skip(raw);
    }
    #[cfg(test)]
    LAST_UNBUILT.with(|c| c.set(Some((raw, at, why))));
    static LOGGED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    let n = LOGGED[at].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        let u: [u64; 5] = std::array::from_fn(|k| UNBUILT[k].load(Ordering::Relaxed));
        crate::xlog_warn!(
            "D3D12.X: {} with the pipeline {raw:#x} skipped – {} (#{n} there; so far {} Dispatch, {} compute and {} draw ExecuteIndirect, {} DispatchMesh, {} draws)",
            U_WHERE[at], why.describe(), u[0], u[1], u[2], u[3], u[4]
        );
    }
}

/// (`XCL_ACTIVITY`) ExecuteIndirect of translated pipelines recorded so far, by where their
/// arguments were and what became of them (`indirect::census`), and the work skipped for a
/// pipeline not built (`skip_unbuilt`). None: nothing counted, or nothing new since the last line.
pub fn indirect_line() -> Option<String> {
    // (the counts at the last call, the draws checked then: the activity thread calls this every 2 s)
    static LAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let c = indirect::census_snapshot();
    let u: [u64; 5] = std::array::from_fn(|k| UNBUILT[k].load(Ordering::Relaxed));
    let sum = c.sum() + u.iter().sum::<u64>();
    let checked = c.checked_draws();
    let (last_sum, last_checked) = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), (sum, checked));
    if sum == 0 || sum == last_sum {
        return None;
    }
    let census = if indirect::census_on() { c.text(checked.saturating_sub(last_checked)) } else { "not counted (XCL_INDIRECT_CENSUS=0)".to_string() };
    Some(indirect_line_text(&census, &u))
}

/// The line itself (what run 65's tools read).
fn indirect_line_text(census: &str, u: &[u64; 5]) -> String {
    format!(
        "ExecuteIndirect recorded so far: {census}; work skipped for a pipeline not built: {} Dispatch, {} compute and {} draw ExecuteIndirect, {} DispatchMesh, {} draws",
        u[0], u[1], u[2], u[3], u[4]
    )
}

fn with<R>(list: *mut c_void, f: impl FnOnce(&mut State) -> R) -> R {
    f(STATES.lock().unwrap().get_or_insert_with(HashMap::new).entry(list as usize).or_default())
}

/// The list was created or reset onto `allocator` with `initial_pso`: the previous
/// recording's memory is the previous allocator's until that one is reset, and pipeline
/// and root signature state reset per D3D12 `CreateCommandList` / `Reset` semantics.
pub(super) fn reset(list: *mut c_void, allocator: usize, initial_pso: usize) {
    let allocator = if crate::util::mac_host() && allocator != 0 {
        super::alloc_pool::recording_backing(list as usize).unwrap_or(allocator)
    } else {
        allocator
    };
    let (old, blocks, res_bufs) = with(list, |s| {
        let old = std::mem::replace(&mut s.allocator, allocator);
        s.arena = Default::default();
        s.pso = initial_pso;
        s.layout = None;
        s.args.clear();
        s.layout_gfx = None;
        s.args_gfx.clear();
        s.rs_gfx = 0;
        s.res_blocks.clear();
        s.submitted = false;
        let mut res_bufs = std::mem::take(&mut s.res_retired);
        if let Some(b) = s.res_buf.take() {
            res_bufs.push(b);
        }
        (old, std::mem::take(&mut s.uma), res_bufs)
    });
    console_list::hold_until_reset(old, blocks);
    hold_res_until_reset(old, res_bufs);
    super::stall::list_reset(list);
}

/// `ClearState(pso)`: resets pipeline and root-argument state back to creation defaults
/// with `pso` bound, keeping the current recording's allocator and UMA arena intact.
pub(super) fn clear_state(list: *mut c_void, pso: usize) {
    with(list, |s| {
        s.pso = pso;
        s.layout = None;
        s.args.clear();
        s.layout_gfx = None;
        s.args_gfx.clear();
        s.rs_gfx = 0;
    });
}

/// Carry bound pipeline and root-signature / root-argument state from `from` to `to` across a
/// deferred mid-list split (`to` records into `allocator` with its own fresh UMA arena while
/// `from` retains its previously allocated blocks until `allocator` resets).
pub(super) fn inherit_for_split(from: *mut c_void, to: *mut c_void, allocator: usize) {
    let (layout, args, layout_gfx, args_gfx, rs_gfx, pso) = with(from, |s| {
        (s.layout.clone(), s.args.clone(), s.layout_gfx.clone(), s.args_gfx.clone(), s.rs_gfx, s.pso)
    });
    let allocator = if crate::util::mac_host() && allocator != 0 {
        super::alloc_pool::recording_backing(to as usize).unwrap_or(allocator)
    } else {
        allocator
    };
    let (old, blocks, res_bufs) = with(to, |s| {
        let old = std::mem::replace(&mut s.allocator, allocator);
        s.arena = Default::default();
        s.layout = layout;
        s.args = args;
        s.layout_gfx = layout_gfx;
        s.args_gfx = args_gfx;
        s.rs_gfx = rs_gfx;
        s.pso = pso;
        s.res_blocks.clear();
        s.submitted = false;
        let mut res_bufs = std::mem::take(&mut s.res_retired);
        if let Some(b) = s.res_buf.take() {
            res_bufs.push(b);
        }
        (old, std::mem::take(&mut s.uma), res_bufs)
    });
    console_list::hold_until_reset(old, blocks);
    hold_res_until_reset(old, res_bufs);
    super::stall::list_reset(to);
}

/// Kickoff can move a list to another backing without going through the bind Reset hook.
fn sync_recording_backing(list: *mut c_void) {
    let Some(backing) = super::alloc_pool::recording_backing(list as usize) else { return };
    let retired = with(list, |s| {
        if s.allocator == backing {
            return None;
        }
        let old = std::mem::replace(&mut s.allocator, backing);
        s.arena = Default::default();
        s.res_blocks.clear();
        s.submitted = false;
        let mut res = std::mem::take(&mut s.res_retired);
        res.extend(s.res_buf.take());
        Some((old, std::mem::take(&mut s.uma), res))
    });
    if let Some((old, blocks, res)) = retired {
        console_list::hold_until_reset(old, blocks);
        hold_res_until_reset(old, res);
    }
}

/// The list is gone.
pub(super) fn forget(list: *mut c_void) {
    let gone = STATES.lock().unwrap().as_mut().and_then(|m| m.remove(&(list as usize)));
    if let Some(mut s) = gone {
        console_list::hold_until_reset(s.allocator, s.uma);
        if let Some(b) = s.res_buf.take() {
            s.res_retired.push(b);
        }
        hold_res_until_reset(s.allocator, s.res_retired);
    }
    super::stall::list_reset(list);
}

/// `lists` are about to be submitted – before XCL sends the CPU's writes to video memory
/// (`title_textures::refresh`). A recording submitted before runs again: its compute `res`
/// blocks get a count of 0 and a new serial on the CPU, so the upload clears what the GPU
/// counted in its last run (`res_block`).
pub(super) fn before_submit(lists: &[*mut c_void]) {
    let mut g = STATES.lock().unwrap();
    let Some(m) = g.as_mut() else { return };
    for &l in lists {
        let Some(s) = m.get_mut(&(l as usize)) else { continue };
        if !s.submitted {
            s.submitted = true;
            continue;
        }
        for &p in &s.res_blocks {
            // (XCL's own block in unified memory, held until the recording's allocator is reset)
            unsafe { std::ptr::write_volatile(p as *mut [u32; 2], [0, next_res_serial()]) };
        }
    }
}

/// KickoffX submitted `list` and reset it on the PC: it records anew.
pub(super) fn kicked_off(list: *mut c_void) {
    with(list, |s| {
        s.res_blocks.clear();
        s.submitted = false;
    });
    super::stall::list_reset(list);
}

#[cfg(test)]
pub(crate) fn seed_reset_state_for_test(list: *mut c_void, allocator: usize, pso: usize, uma: Vec<usize>) {
    with(list, |s| {
        s.allocator = allocator;
        s.pso = pso;
        s.layout = Some(Arc::new(Layout::default()));
        s.args = vec![1, 2, 3, 4];
        s.layout_gfx = Some(Arc::new(Layout::default()));
        s.args_gfx = vec![5, 6, 7, 8];
        s.uma = uma;
    });
}

#[cfg(test)]
pub(crate) fn reset_state_for_test(list: *mut c_void) -> (usize, usize, Vec<u8>, Vec<u8>, Vec<usize>) {
    with(list, |s| (s.allocator, s.pso, s.args.clone(), s.args_gfx.clone(), s.uma.clone()))
}

#[cfg(test)]
pub(crate) fn remove_state_for_test(list: *mut c_void) {
    STATES.lock().unwrap().as_mut().and_then(|m| m.remove(&(list as usize)));
}

/// bytes of parameter `i` at constant `offset` (of the compute or the graphics arguments)
fn put_in(list: *mut c_void, gfx: bool, i: u32, offset: u32, bytes: &[u8]) {
    with(list, |s| {
        let (layout, args) = if gfx { (&s.layout_gfx, &mut s.args_gfx) } else { (&s.layout, &mut s.args) };
        let Some(at) = layout.as_ref().and_then(|l| l.params.get(i as usize)).map(|p| match *p {
            Param::Constants { at, .. } => at as usize + 4 * offset as usize,
            Param::Descriptor { at } | Param::Table { at } => at as usize,
        }) else {
            return;
        };
        if let Some(t) = args.get_mut(at..at + bytes.len()) {
            t.copy_from_slice(bytes);
        }
    })
}

fn put(list: *mut c_void, i: u32, offset: u32, bytes: &[u8]) {
    put_in(list, false, i, offset, bytes)
}

/// #34 SetGraphicsRootSignature (PC #30)
pub(super) unsafe extern "system" fn set_graphics_root_signature(this: *mut c_void, rs: *mut c_void) {
    let layout = console_list::layout_of(rs as usize);
    with(this, |s| {
        s.args_gfx = vec![0u8; layout.as_ref().map_or(0, |l| l.size as usize)];
        s.layout_gfx = layout;
        s.rs_gfx = rs as usize;
    });
}

/// #36 SetGraphicsRootDescriptorTable (PC #32)
pub(super) unsafe extern "system" fn set_graphics_root_table(this: *mut c_void, i: u32, handle: u64) {
    put_in(this, true, i, 0, &(handle as u32).to_le_bytes());
}

/// #38 SetGraphicsRoot32BitConstant (PC #34)
pub(super) unsafe extern "system" fn set_graphics_root_constant(this: *mut c_void, i: u32, value: u32, offset: u32) {
    put_in(this, true, i, offset, &value.to_le_bytes());
}

/// #40 SetGraphicsRoot32BitConstants (PC #36)
pub(super) unsafe extern "system" fn set_graphics_root_constants(this: *mut c_void, i: u32, n: u32, data: *const u32, offset: u32) {
    if !data.is_null() {
        let bytes: Vec<u8> = std::slice::from_raw_parts(data, n as usize).iter().flat_map(|w| w.to_le_bytes()).collect();
        put_in(this, true, i, offset, &bytes);
    }
}

/// #42 / #44 / #46 SetGraphicsRoot{ConstantBuffer,ShaderResource,UnorderedAccess}View (PC #38 /
/// #40 / #42)
pub(super) unsafe extern "system" fn set_graphics_root_descriptor(this: *mut c_void, i: u32, va: u64) {
    note_address(va);
    put_in(this, true, i, 0, &va.to_le_bytes());
}

/// `XCL_TRACE_ADDRESSES=1`: root descriptor addresses of console code – in unified memory
/// (translated shaders see them) or not – counted and logged
fn note_address(va: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static IN: AtomicU64 = AtomicU64::new(0);
    static OUT: AtomicU64 = AtomicU64::new(0);
    if !*ON.get_or_init(|| std::env::var_os("XCL_TRACE_ADDRESSES").is_some()) {
        return;
    }
    let inside = crate::gpu::uma::get().is_some_and(|u| u.contains(va as usize));
    let (i, o) = if inside { (IN.fetch_add(1, Ordering::Relaxed) + 1, OUT.load(Ordering::Relaxed)) } else { (IN.load(Ordering::Relaxed), OUT.fetch_add(1, Ordering::Relaxed) + 1) };
    if (i + o).is_power_of_two() {
        crate::xlog_info!("D3D12.X: root descriptor addresses: {i} in unified memory, {o} outside (latest {va:#x})");
    }
}

/// command signatures that change root arguments (they need the title's root signature)
static ROOT_SIGNATURES: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

static DISPATCH_MESH_SIGS: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

pub(super) fn note_root_changing_signature(sig: usize) {
    ROOT_SIGNATURES.lock().unwrap().get_or_insert_with(Default::default).insert(sig);
}

pub(super) fn note_dispatch_mesh_signature(sig: usize, byte_stride: u32) {
    DISPATCH_MESH_SIGS.lock().unwrap().get_or_insert_with(HashMap::new).insert(sig, byte_stride);
}

fn dispatch_mesh_stride(sig: usize) -> Option<u32> {
    DISPATCH_MESH_SIGS.lock().unwrap().as_ref()?.get(&sig).copied()
}

pub(super) fn forget_mac_signatures(sig: usize) {
    if let Some(sigs) = DISPATCH_MESH_SIGS.lock().unwrap().as_mut() {
        sigs.remove(&sig);
    }
    indirect::forget(sig);
}

unsafe fn emit_uav_barrier(list: &ID3D12GraphicsCommandList, res: Option<&ID3D12Resource>) {
    let mut b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(res.cloned()),
            }),
        },
    };
    list.ResourceBarrier(&[std::ptr::read(&b)]);
    std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.UAV).pResource);
}

unsafe fn emit_transition(list: &ID3D12GraphicsCommandList, res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    let mut b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    list.ResourceBarrier(&[std::ptr::read(&b)]);
    std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.Transition).pResource);
}

unsafe fn default_uav_buffer(dev: &ID3D12Device, bytes: u64, state: D3D12_RESOURCE_STATES, what: &str) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut res: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &desc,
        state,
        None,
        &mut res,
    )
    .map_err(|e| format!("{what} ({bytes:#x} B): {e}"))?;
    res.ok_or_else(|| format!("null {what}"))
}

const MESH_RECORD_CAP: u64 = 128 << 20;
const MESH_GROUP_LIMIT: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;

fn mesh_group_budget(bytes: u64, record_dwords: usize, split: u32) -> Option<u32> {
    let record_bytes = u64::try_from(record_dwords).ok()?.checked_mul(4)?;
    let storage_groups = bytes.checked_div(record_bytes)?;
    let dispatch_groups = MESH_GROUP_LIMIT.checked_div(split)?;
    Some(storage_groups.min(u64::from(dispatch_groups)) as u32)
}

fn checked_mesh_groups(x: u32, y: u32, z: u32, cap: u32) -> Option<u32> {
    let groups = x.checked_mul(y)?.checked_mul(z)?;
    (groups <= cap).then_some(groups)
}

unsafe fn ensure_res_buffer(this: *mut c_void, need_bytes: u64) -> Result<(ID3D12Resource, u64), String> {
    if need_bytes > MESH_RECORD_CAP {
        return Err("two-pass records exceed the buffer budget".into());
    }
    let need = need_bytes.max(4 << 20).next_multiple_of(1 << 20);
    if with(this, |s| s.allocator) == 0 {
        return Err("no allocator for two-pass records".into());
    }
    if let Some((buf, _cap, _dev)) = with(this, |s| s.res_buf.as_ref().filter(|(_, cap, _)| *cap >= need).cloned()) {
        let va = buf.GetGPUVirtualAddress();
        return Ok((buf, va));
    }
    let dev = super::real::list_device(this).ok_or("no device for two-pass buffer")?;
    let dev_key = dev.as_raw() as usize;
    let picked = {
        let mut free = FREE_RES.lock().unwrap();
        free.iter().position(|(_, cap, d)| *d == dev_key && *cap >= need).map(|i| free.swap_remove(i))
    };
    let entry = match picked {
        Some(e) => e,
        None => (default_uav_buffer(&dev, need, D3D12_RESOURCE_STATE_COMMON, "two-pass res buffer")?, need, dev_key),
    };
    let buf = entry.0.clone();
    let va = buf.GetGPUVirtualAddress();
    with(this, |s| {
        if let Some(old) = s.res_buf.replace(entry) {
            s.res_retired.push(old);
        }
    });
    Ok((buf, va))
}

unsafe fn bind_two_pass_stage(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    real_mesh_pso: usize,
    tp: &super::real::TwoPassPso,
    res_va: u64,
    compute_pass: bool,
) -> Result<(), String> {
    let u = crate::gpu::uma::get().ok_or("no unified memory")?;
    let windows = super::real::uma_window_vas();
    let first = windows.first().copied().filter(|&va| va != 0).ok_or("unified memory is not open on the GPU")?;
    let (layout, args) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone()));
    let copy = |bytes: &[u8]| -> Result<usize, String> {
        let p = with(this, |s| s.arena.take(u, bytes.len().max(16), 256, &mut s.uma)).ok_or("unified memory is full")?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        Ok(p as usize)
    };
    let inline = layout
        .as_ref()
        .map_or(0, |l| if compute_pass { l.inline_ms } else { l.inline_gfx } as usize)
        .min(args.len());
    let table_at = copy(&args[inline..])?;
    let mut io = match layout.as_ref() {
        Some(l) if compute_pass => console_list::user_data_ms(l, &args, table_at as u64),
        Some(l) => console_list::user_data_gfx(l, &args, table_at as u64),
        None if compute_pass => {
            let mut v = vec![0u32; 16];
            v[8] = table_at as u32;
            v[9] = (table_at >> 32) as u32;
            v
        }
        None => vec![table_at as u32, (table_at >> 32) as u32],
    };
    io.resize(crate::gpu::recomp::KERNEL_SGPRS, 0);
    io[crate::gpu::recomp::IO_UMA_BASE_HI] = (u.base() >> 32) as u32;
    let io_at = copy(&io.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
    let va = |p: usize| super::real::uma_va_of(p).unwrap_or(first);
    let rs_raw = if compute_pass { tp.compute_rs } else { tp.mesh_rs } as *mut c_void;
    let rs = ID3D12RootSignature::from_raw_borrowed(&rs_raw).ok_or("two-pass root signature")?;
    let views = [va(io_at), res_va].into_iter().chain((0..4).map(|k| windows.get(k).copied().filter(|&va| va != 0).unwrap_or(first)));
    if compute_pass {
        list.SetComputeRootSignature(rs);
        for (k, v) in views.enumerate() {
            list.SetComputeRootUnorderedAccessView(k as u32, v);
        }
        let pso_raw = tp.compute as *mut c_void;
        let pc = ID3D12PipelineState::from_raw_borrowed(&pso_raw).ok_or("two-pass compute pipeline")?;
        list.SetPipelineState(pc);
    } else {
        list.SetGraphicsRootSignature(rs);
        for (k, v) in views.enumerate() {
            list.SetGraphicsRootUnorderedAccessView(k as u32, v);
        }
        let pso_raw = real_mesh_pso as *mut c_void;
        let pc = ID3D12PipelineState::from_raw_borrowed(&pso_raw).ok_or("two-pass mesh pipeline")?;
        list.SetPipelineState(pc);
    }
    Ok(())
}

#[derive(Clone)]
struct MeshArgsPipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    dispatch: ID3D12CommandSignature,
}

unsafe fn scale_indirect_pipeline(dev: &ID3D12Device, upload: bool) -> Result<MeshArgsPipeline, String> {
    static CACHE: Mutex<Option<HashMap<(usize, bool), MeshArgsPipeline>>> = Mutex::new(None);
    let key = (dev.as_raw() as usize, upload);
    if let Some(found) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(&key).cloned()) {
        return Ok(found);
    }
    let source = if upload { "ByteAddressBuffer src : register(t0);" } else { "RWByteAddressBuffer src : register(u1);" };
    let hlsl = format!(r#"
cbuffer Config : register(b0) {{ uint offset; uint split; uint cap; }}
{source}
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() {{
    uint3 g = src.Load3(offset);
    // Both translated passes index records by gid.x. Invalid or out-of-budget work
    // gets zero groups in both passes, never a truncated draw or a buffer overrun.
    uint yz_cap = cap / max(g.y, 1u) / max(g.z, 1u);
    uint n = all(g != 0u) && g.x <= yz_cap ? g.x * g.y * g.z : 0u;
    dst.Store3(0u, uint3(n, 1u, 1u));
    dst.Store3(16u, uint3(n * split, 1u, 1u));
}}
"#);
    let dxil = crate::gpu::recomp::dxc::compile_cached(&hlsl, "main", "cs_6_6")?.0;
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 3 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: if upload { D3D12_ROOT_PARAMETER_TYPE_SRV } else { D3D12_ROOT_PARAMETER_TYPE_UAV },
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: u32::from(!upload), RegisterSpace: 0 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut blob = None;
    D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("scale rs serialize: {e}"))?;
    let blob = blob.ok_or("scale rs blob")?;
    let rs: ID3D12RootSignature = dev
        .CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()))
        .map_err(|e| format!("scale rs create: {e}"))?;
    let mut cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const c_void, BytecodeLength: dxil.len() },
        ..Default::default()
    };
    let res_pso: Result<ID3D12PipelineState, _> = dev.CreateComputePipelineState(&cdesc);
    std::mem::ManuallyDrop::drop(&mut cdesc.pRootSignature);
    let pso = res_pso.map_err(|e| format!("scale pso create: {e}"))?;
    let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
    let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 };
    let mut dispatch = None;
    dev.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut dispatch).map_err(|e| format!("mesh compute signature: {e}"))?;
    let pipeline = MeshArgsPipeline { root: rs, pso, dispatch: dispatch.ok_or("no mesh compute signature")? };
    let mut g = CACHE.lock().unwrap();
    Ok(g.get_or_insert_with(HashMap::new).entry(key).or_insert(pipeline).clone())
}

unsafe fn make_scaled_args_buffer(
    this: *mut c_void, list: &ID3D12GraphicsCommandList, source: (bool, u64, u32),
    stride: u32, split: u32, cap: u32,
) -> Result<(ID3D12Resource, ID3D12CommandSignature), String> {
    let dev = super::real::list_device(this).ok_or("no device")?;
    let (upload, input, input_offset) = source;
    let pipeline = scale_indirect_pipeline(&dev, upload)?;
    // The second action uses the title's signature, including its original stride.
    let bytes = u64::from(stride) + 16;
    let dst = default_uav_buffer(&dev, bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "scaled args buffer")?;
    emit_uav_barrier(list, None);
    list.SetComputeRootSignature(&pipeline.root);
    list.SetPipelineState(&pipeline.pso);
    let consts = [input_offset, split, cap];
    list.SetComputeRoot32BitConstants(0, consts.len() as u32, consts.as_ptr().cast(), 0);
    if upload {
        list.SetComputeRootShaderResourceView(1, input);
    } else {
        list.SetComputeRootUnorderedAccessView(1, input);
    }
    list.SetComputeRootUnorderedAccessView(2, dst.GetGPUVirtualAddress());
    list.Dispatch(1, 1, 1);
    emit_transition(list, &dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    let allocator = with(this, |s| s.allocator);
    indirect::retain_resource(allocator, dst.clone());
    Ok((dst, pipeline.dispatch))
}

pub(super) unsafe extern "system" fn dispatch_mesh(this: *mut c_void, x: u32, y: u32, z: u32) {
    let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return };
    let Ok(mesh) = list.cast::<ID3D12GraphicsCommandList6>() else {
        count(DRAWS_SKIPPED);
        return;
    };
    let raw_pso = with(this, |s| s.pso);
    let pso = super::pso_async::resolve_wait(raw_pso);
    if let Some(tp) = super::real::two_pass_of(pso) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        sync_recording_backing(this);
        let run = (|| -> Result<u32, String> {
            let dwords = tp.record.record_dwords();
            let cap = mesh_group_budget(MESH_RECORD_CAP, dwords, tp.mesh_groups_per_record).ok_or("invalid mesh record size")?;
            let groups = checked_mesh_groups(x, y, z, cap).ok_or("mesh dispatch exceeds the two-pass record budget")?;
            let need = u64::from(groups) * dwords as u64 * 4;
            let (res_buf, res_va) = ensure_res_buffer(this, need)?;
            bind_two_pass_stage(this, list, pso, &tp, res_va, true)?;
            list.Dispatch(groups, 1, 1);
            emit_uav_barrier(list, Some(&res_buf));
            bind_two_pass_stage(this, list, pso, &tp, res_va, false)?;
            mesh.DispatchMesh(groups * tp.mesh_groups_per_record, 1, 1);
            emit_uav_barrier(list, Some(&res_buf));
            Ok(groups)
        })();
        match run {
            Ok(groups) => {
                super::list_x::note_stall_work(this, "mesh", pso, [x.into(), y.into(), z.into()]);
                count(DRAWS);
                static LOGGED: AtomicU64 = AtomicU64::new(0);
                let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    crate::xlog_info!("D3D12.X: two-pass DispatchMesh #{n} ({groups} groups, split {}, kind {})", tp.mesh_groups_per_record, tp.kind);
                }
            }
            Err(e) => {
                count(DRAWS_SKIPPED);
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!("D3D12.X: two-pass DispatchMesh skipped: {e}");
                }
            }
        }
        return;
    }
    // a stand-in whose pipeline is not built, or XCL's fallback: its dummy mesh shader draws
    // nothing, with a root signature the list may not hold (`unbuilt`)
    if let Some((why, _)) = held_back(raw_pso, pso) {
        skip_unbuilt(U_DISPATCH_MESH, raw_pso, why);
        return;
    }
    let rs = with(this, |s| s.rs_gfx) as *mut c_void;
    if let (Some(list), Some(r)) = (ID3D12GraphicsCommandList::from_raw_borrowed(&this), ID3D12RootSignature::from_raw_borrowed(&rs)) {
        list.SetGraphicsRootSignature(r);
    }
    count(DRAWS_PC);
    mesh.DispatchMesh(x, y, z);
}

/// #59 ExecuteIndirect(signature, max count, arguments, offset, count buffer, offset): with a
/// translated pipeline, on XCL's ABI with the kept root arguments and any per-command updates.
pub(super) unsafe extern "system" fn execute_indirect(this: *mut c_void, sig: usize, max: u32, args: usize, args_off: u64, count_buf: usize, count_off: u64) {
    let _xcl_api = crate::waitwatch::api("bind::execute_indirect");
    type F = unsafe extern "system" fn(*mut c_void, usize, u32, usize, u64, usize, u64);
    let pc: F = std::mem::transmute(super::real::orig_fn(this, 59));
    let raw_pso = with(this, |s| s.pso);
    let pso = super::pso_async::resolve_wait(raw_pso);
    let args_pc_off = args_off + super::real::buffer_delta(args);
    // the count's offset as the title gave it, and as the PC's ExecuteIndirect takes it (`count_off`:
    // from offset 0 of the buffer's PC resource, `buffer_delta`)
    let count_title_off = count_off;
    let count_off = count_title_off + super::real::buffer_delta(count_buf);

    let mac = crate::util::mac_host();
    if let Some(tp) = mac.then(|| super::real::two_pass_of(pso)).flatten() {
        if let Some(stride) = dispatch_mesh_stride(sig) {
            let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return };
            if max == 0 {
                return;
            }
            sync_recording_backing(this);
            let run = (|| -> Result<(), String> {
                // Every mesh command starts writing records at zero. Running all compute
                // commands before all mesh commands would render the last command's data.
                if max != 1 {
                    return Err("two-pass mesh indirect supports a single command".into());
                }
                let allocator = with(this, |s| s.allocator);
                if allocator == 0 {
                    return Err("no allocator for mesh indirect scratch".into());
                }
                let source = indirect::source(args, args_off, u64::from(stride)).ok_or("mesh indirect arguments are outside GPU-readable UMA or upload memory")?;
                let bytes = 32 << 20;
                let cap = mesh_group_budget(bytes, tp.record.record_dwords(), tp.mesh_groups_per_record).ok_or("invalid mesh record size")?;
                let (res_buf, res_va) = ensure_res_buffer(this, bytes)?;
                let (packed, dispatch) = make_scaled_args_buffer(this, list, source, stride, tp.mesh_groups_per_record, cap)?;
                // Restore scratch state even if an ABI allocation fails. The same list can be
                // executed again on a later submit.
                let dispatch_result = (|| {
                    bind_two_pass_stage(this, list, pso, &tp, res_va, true)?;
                    fresh_indirect_arguments(this, || {
                        pc(this, dispatch.as_raw() as usize, 1, packed.as_raw() as usize, 0, count_buf, count_off);
                    });
                    emit_uav_barrier(list, Some(&res_buf));
                    bind_two_pass_stage(this, list, pso, &tp, res_va, false)?;
                    fresh_indirect_arguments(this, || {
                        pc(this, sig, 1, packed.as_raw() as usize, 16, count_buf, count_off);
                    });
                    emit_uav_barrier(list, Some(&res_buf));
                    Ok(())
                })();
                emit_transition(list, &packed, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dispatch_result
            })();
            match run {
                Ok(()) => {
                    super::list_x::note_stall_work(this, "indirect mesh", pso, [args as u64, count_buf as u64, max.into()]);
                    count(DRAWS);
                    static LOGGED: AtomicU64 = AtomicU64::new(0);
                    let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 8 || n.is_power_of_two() {
                        crate::xlog_info!("D3D12.X: two-pass ExecuteIndirect(DispatchMesh) #{n} (max {max}, split {}, kind {})", tp.mesh_groups_per_record, tp.kind);
                    }
                }
                Err(e) => {
                    count(DRAWS_SKIPPED);
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::xlog_warn!("D3D12.X: two-pass ExecuteIndirect skipped: {e}");
                    }
                }
            }
            return;
        }
    }

    let (gfx, compute) = (super::real::is_translated_graphics(pso), super::real::is_translated_compute(pso));
    if !gfx && !compute {
        // A stand-in whose pipeline is not built – still being built, late, failed or refused
        // (`pso_async`) – or a pipeline of XCL's fallback shaders. It draws and computes nothing,
        // and the list may hold XCL's ABI root signature from a translated draw or dispatch before
        // it: the PC call with that pair is invalid (debug layer 953, "the currently set Root
        // Signature doesn't match the currently set Pipeline State Object"; a retail title's world
        // then hung the GPU, 0x887a0006), with the title's arguments unchecked. A compute one never
        // has the title's compute root signature on the PC list at all (it stays here:
        // `set_compute_root_signature`). Skipped, like a draw or dispatch of such a pipeline.
        if let Some((why, computes)) = held_back(raw_pso, pso) {
            let at = if dispatch_mesh_stride(sig).is_some() {
                U_DISPATCH_MESH
            } else if computes {
                U_INDIRECT_COMPUTE
            } else {
                U_INDIRECT_DRAW
            };
            if at == U_INDIRECT_COMPUTE {
                let call = super::skip_roots::Call::Indirect { sig, max, args: (args, args_off), count: (count_buf, count_title_off) };
                skipped_unbuilt_roots(this, raw_pso, why, call);
            }
            skip_unbuilt(at, raw_pso, why);
            return;
        }
        // a PC pipeline (the title's own shaders): the title's root signature, as for a draw (`graphics_bound`)
        let rs = with(this, |s| s.rs_gfx) as *mut c_void;
        if let (Some(list), Some(r)) = (ID3D12GraphicsCommandList::from_raw_borrowed(&this), ID3D12RootSignature::from_raw_borrowed(&rs)) {
            list.SetGraphicsRootSignature(r);
        }
        super::list_x::note_stall_work(this, "indirect PC", pso, [args as u64, count_buf as u64, max.into()]);
        return fresh_indirect_arguments(this, || pc(this, sig, max, args, args_pc_off, count_buf, count_off));
    }
    if !mac && ROOT_SIGNATURES.lock().unwrap().as_ref().is_some_and(|s| s.contains(&sig)) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: ExecuteIndirect that changes root arguments with a translated pipeline skipped");
        }
        return;
    }
    let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return };
    let (hash, threads) = if compute { super::real::pso_console_cs(pso).unwrap_or((0, 0)) } else { (0, 0) };
    // (the title's arguments and count as it gave them: `[indirect]` and XCL_SKIP_CS's root views
    // name their addresses)
    let at = ArgsAt { args: (args, args_off), count: (count_buf, count_title_off) };
    if compute && skip_cs(this, hash, threads, super::skip_roots::Call::Indirect { sig, max, args: at.args, count: at.count }) {
        return;
    }
    // where the arguments are – for every translated ExecuteIndirect while anything counts or checks
    // them (the census, the draw check, XCL_INDIRECT_OWN, the lists' counts by place –
    // `stall::indirect_on`); else compute and the draws `[indirect]` still logs, as before 0023
    let place = if compute || indirect::census_on() || indirect::draw_check_on() || indirect::own_skip() || super::stall::indirect_on() || note_indirect_draws() {
        indirect::classify(args, args_off)
    } else {
        super::stall::Args::Unknown
    };
    if count_buf != 0 && indirect::census_on() {
        indirect::census_count_buffer(gfx, indirect::classify(count_buf, count_title_off));
    }
    let key = if compute { hash } else { pso as u64 };
    // `XCL_INDIRECT_OWN=skip`: arguments in a PC resource of their own – which no translated
    // program and no CPU write of the title reaches – are not recorded (nor counted for the list)
    if place == super::stall::Args::Own && indirect::own_skip() {
        indirect::census(gfx, place, indirect::Fate::SkippedOwn);
        note_indirect_args(gfx, key, place, at, max, false, Some(&"XCL_INDIRECT_OWN=skip".to_string()));
        count(if gfx { DRAWS_SKIPPED } else { DISPATCHES_SKIPPED });
        return;
    }
    let mut checked = false;
    let result = match mac.then(|| indirect::lookup(sig)).flatten() {
        Some(Some(signature)) => {
            sync_recording_backing(this);
            let allocator = with(this, |s| s.allocator);
            if allocator == 0 {
                // (nothing is recorded either way: counted and named like the other refusals)
                Err("no allocator for the repacked arguments".to_string())
            } else {
                let repack = indirect::Repack { signature: &signature, resource: args, offset: args_off, max, gfx };
                // (the repacker drops a dispatch command with absurd group counts – `groups_ok`)
                checked = compute && indirect::sanitize_on();
                bind_abi_before(this, list, pso, gfx, |layout, inline, shadow, io, root| {
                    let u = crate::gpu::uma::get().ok_or("no unified memory")?;
                    repack.record(list, root, layout.ok_or("no bound console root layout")?, inline, shadow, io, |size| {
                        with(this, |s| s.arena.take(u, size, 16, &mut s.uma)).map(|p| p as usize)
                    })
                }).map(|packed| {
                    let offset = packed.bind_arguments(list);
                    fresh_indirect_arguments(this, || {
                        pc(this, packed.signature.as_raw() as usize, max, packed.arguments.as_raw() as usize, offset, count_buf, count_off);
                    });
                    packed.finish_gpu(list);
                    with(this, |s| {
                        let shadow = if gfx { &mut s.args_gfx } else { &mut s.args };
                        packed.retain_and_clear(s.allocator, shadow);
                    });
                    if offset == 0 { "indirect repacked" } else { "indirect repacked single dispatch" }
                })
            }
        }
        Some(None) => Err("unsupported root-changing command signature".into()),
        None => {
            let check = if !mac || max == 0 {
                None
            } else if compute {
                // a dispatch signature: the group counts checked on the GPU first (`indirect::Sanitize`)
                indirect::sanitize_on().then(|| indirect::plain_dispatch(sig)).flatten().map(|stride| (stride, indirect::Command::Dispatch))
            } else {
                // a draw signature with its arguments outside unified memory or in a resource XCL does
                // not know (once work was skipped, or `all`: anywhere): its commands checked on the GPU first
                indirect::draw_check(place, sig, || bound_indices(this))
            };
            // the title's arguments as they are, after the writes before them (`fresh_indirect_arguments`)
            let direct = || {
                bind_abi(this, list, pso, gfx).map(|()| {
                    fresh_indirect_arguments(this, || {
                        pc(this, sig, max, args, args_pc_off, count_buf, count_off);
                    });
                    "indirect direct arguments"
                })
            };
            // (not in a bundle: barriers are not allowed there)
            match check.filter(|_| list.GetType() != D3D12_COMMAND_LIST_TYPE_BUNDLE) {
                // (XCL's checked copy is a buffer of its own, in INDIRECT_ARGUMENT after the check)
                Some((stride, cmd)) => match checked_execute_indirect(this, list, pso, gfx, cmd, stride, max, args, args_off, count_buf, count_off, pc) {
                    Ok(()) => {
                        checked = true;
                        if gfx {
                            // (the check's SetPipelineState moved list_x's key off the title's
                            // pipeline: depth bias and splits look it up by that key)
                            super::list_x::on_set_pipeline_state(this, raw_pso);
                        }
                        Ok("indirect checked arguments")
                    }
                    Err(e) => {
                        unchecked_warning(gfx, hash, pso, &e);
                        direct()
                    }
                },
                None => direct(),
            }
        }
    };
    let checked = checked && result.is_ok();
    indirect::census(gfx, place, match (&result, checked) {
        (Err(_), _) => indirect::Fate::Failed,
        (Ok(_), true) => indirect::Fate::Checked,
        (Ok(_), false) => indirect::Fate::AsIs,
    });
    note_indirect_args(gfx, key, place, at, max, checked, result.as_ref().err());
    // a draw's: counted for its list as recorded, and as run with each submission of the list
    // (compute's are counted with their record – `stall::note`)
    if gfx && result.is_ok() {
        super::stall::note_indirect_draw(this, place);
    }
    if compute && result.is_ok() {
        super::stall::count_indirect(checked);
        super::stall::note(this, super::stall::Rec { hash, threads, what: super::stall::What::Indirect { max, args: place, checked, count: count_buf != 0 } });
    }
    match result {
        Ok(kind) => {
            super::list_x::note_stall_work(this, kind, pso, [args as u64, count_buf as u64, max.into()]);
            count(if gfx { DRAWS } else { DISPATCHES });
        }
        Err(e) => {
            count(if gfx { DRAWS_SKIPPED } else { DISPATCHES_SKIPPED });
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: ExecuteIndirect with a translated pipeline skipped: {e}");
            }
        }
    }
}

/// The PC's ExecuteIndirect (#59).
type ExecuteIndirectFn = unsafe extern "system" fn(*mut c_void, usize, u32, usize, u64, usize, u64);

/// A translated pipeline's per-dispatch block `res` (u1). Compute: word 0 counts the waves whose
/// loop budget ran out (`xcl_budget_spent` – 0 here), word 1 is a serial of the dispatch (the
/// windows upload a chunk only when its bytes changed: without it a count the GPU left at this
/// address would carry over to the next dispatch there; a recording run again gets new ones –
/// `before_submit`), word 2 how many such waves a dispatch has before its later ones skip their
/// loops (`emit::budget_trip_waves`). One block serves all the commands of an ExecuteIndirect,
/// and a bundle's dispatch in all its runs (bundles and lists of console code –
/// `XCL_CONSOLE_LISTS=1` – get no fresh blocks when they run again). Graphics: zeros, as before.
pub(super) fn res_block(gfx: bool) -> [u8; 256] {
    let mut b = [0u8; 256];
    if !gfx {
        b[4..8].copy_from_slice(&next_res_serial().to_le_bytes());
        b[8..12].copy_from_slice(&crate::gpu::recomp::emit::budget_trip_waves().to_le_bytes());
    }
    b
}

/// A serial for a compute `res` block (never 0).
fn next_res_serial() -> u32 {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    ((SERIAL.fetch_add(1, Ordering::Relaxed) + 1) as u32).max(1)
}

/// ExecuteIndirect of a translated pipeline with a plain signature of `stride` bytes and one
/// DISPATCH, DRAW or DRAW_INDEXED argument (`cmd`): XCL's pass copies the commands to a buffer of its
/// own, the absurd ones made 0 (`indirect::Sanitize`), and the ExecuteIndirect reads them there.
/// Err: nothing was recorded (the caller passes the title's arguments as they are).
#[allow(clippy::too_many_arguments)]
unsafe fn checked_execute_indirect(
    this: *mut c_void, list: &ID3D12GraphicsCommandList, pso: usize, gfx: bool, cmd: indirect::Command, stride: u32, max: u32,
    args: usize, args_off: u64, count_buf: usize, count_off: u64, pc: ExecuteIndirectFn,
) -> Result<(), String> {
    sync_recording_backing(this);
    let allocator = with(this, |s| s.allocator);
    if allocator == 0 {
        return Err("no allocator for the checked arguments".into());
    }
    // (made before anything is recorded: a failure leaves the list as it was)
    let prepared = indirect::Sanitize::prepare_command(list, allocator, args, args_off, stride, max, cmd)?;
    // (a draw's check is a compute pass: the draw's own root signature, root UAVs and pipeline are
    // bound after it, the pipeline last)
    let checked = bind_abi_before(this, list, pso, gfx, |_, _, _, _, _| Ok(prepared.record(list)))?;
    pc(this, checked.signature.as_raw() as usize, max, checked.buffer.as_raw() as usize, checked.offset, count_buf, count_off);
    checked.finish(list);
    Ok(())
}

/// A compute or draw ExecuteIndirect whose check could not be made (the first 8 of each).
fn unchecked_warning(gfx: bool, hash: u64, pso: usize, e: &str) {
    static N: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];
    if N[gfx as usize].fetch_add(1, Ordering::Relaxed) < 8 {
        if gfx {
            crate::xlog_warn!("D3D12.X: ExecuteIndirect of a draw (pipeline {pso:#x}): its arguments are not checked ({e}) – the title's arguments go to the GPU as they are");
        } else {
            crate::xlog_warn!("D3D12.X: ExecuteIndirect of {hash:016x}: its group counts are not checked ({e}) – the title's arguments go to the GPU as they are");
        }
    }
}

/// Indices the index buffer bound on `list` holds (u32::MAX: none XCL knows – the check does not
/// look at the index range then).
unsafe fn bound_indices(list: *mut c_void) -> u32 {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT};
    match super::list_x::bound_index_buffer(list) {
        Some(v) if v.Format == DXGI_FORMAT_R32_UINT => v.SizeInBytes / 4,
        Some(v) if v.Format == DXGI_FORMAT_R16_UINT => v.SizeInBytes / 2,
        _ => u32::MAX,
    }
}

/// The title's arguments of an ExecuteIndirect and its count: (resource, the title's offset) –
/// as the title gave them (never XCL's checked copy).
#[derive(Clone, Copy)]
struct ArgsAt {
    args: (usize, u64),
    count: (usize, u64),
}

/// `[indirect]`: the first ExecuteIndirect of each console program (compute – `key` its hash)
/// or pipeline (draws – `key` its address) with its arguments in each kind of place, the first
/// 128 of compute and 32 of draws, with where they are in title memory (`outside::args_at`) –
/// translated programs reach title memory through unified memory only, and what a GPU producer
/// writes outside it never reaches the arguments a PC ExecuteIndirect reads.
#[allow(clippy::too_many_arguments)]
fn note_indirect_args(gfx: bool, key: u64, place: super::stall::Args, at: ArgsAt, max: u32, checked: bool, skipped: Option<&String>) {
    static SEEN: Mutex<Option<std::collections::HashSet<(bool, u64, super::stall::Args)>>> = Mutex::new(None);
    {
        let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.get_or_insert_with(Default::default);
        let budget = if gfx { &INDIRECT_DRAWS_LOGGED } else { &INDIRECT_COMPUTE_LOGGED };
        if budget.load(Ordering::Relaxed) >= if gfx { 32 } else { 128 } || !s.insert((gfx, key, place)) {
            return;
        }
        budget.fetch_add(1, Ordering::Relaxed);
    }
    let what = if gfx { format!("a draw (pipeline {key:#x})") } else { format!("{key:016x}") };
    crate::xlog_info!(
        "[indirect] {what} ExecuteIndirect (up to {max} command(s){}): arguments {}{}{}",
        if at.count.0 != 0 { ", a count buffer" } else { "" },
        place.describe(),
        // (a live resource of the title's: the call it came with is going on)
        unsafe { super::outside::args_at(at.args.0, at.args.1, at.count) },
        match (checked, skipped) {
            (_, Some(e)) => format!("; skipped: {e}"),
            (true, None) if gfx => "; its arguments checked on the GPU first".to_string(),
            (true, None) => "; group counts checked on the GPU first".to_string(),
            (false, None) => String::new(),
        }
    );
}

static INDIRECT_COMPUTE_LOGGED: AtomicU64 = AtomicU64::new(0);
static INDIRECT_DRAWS_LOGGED: AtomicU64 = AtomicU64::new(0);

/// Whether draws' ExecuteIndirect are still logged (`note_indirect_args`; past its 32 the
/// arguments of draws are not looked at).
fn note_indirect_draws() -> bool {
    INDIRECT_DRAWS_LOGGED.load(Ordering::Relaxed) < 32
}

/// XCL's own buffers for `fresh_indirect_arguments` cached per device (device -> buffer): COMMON between its uses
static ARGUMENT_ORDER: Mutex<Option<std::collections::HashMap<usize, ID3D12Resource>>> = Mutex::new(None);

/// `op` (an ExecuteIndirect on `list`) reading the arguments and count the list wrote before it.
///
/// The console orders a dispatch that writes indirect arguments before the ExecuteIndirect that
/// reads them with a barrier that reaches the PC as a UAV barrier (`list_x::resource_barrier_x`).
/// NVIDIA's driver (RTX 5090) fetches an ExecuteIndirect's arguments without waiting for that
/// barrier: it ran the count that was there before the list in all but a few of 100 tries, also
/// when the dispatch wrote them through another resource over the same memory, as translated
/// shaders do through the memory window buffers (`execute_indirect_reads_the_arguments_written_before_it`).
/// A retail title's ExecuteIndirect after the dispatch that writes its group count then runs
/// whatever count the memory held before. A transition to INDIRECT_ARGUMENT makes the driver
/// wait for the writes – of any buffer, as measured there. The title's buffer is in the title's
/// state (its transitions reach the PC list), so a buffer of XCL's own takes it, COMMON ->
/// INDIRECT_ARGUMENT before and back after. Only on a list XCL made (`list_x::on_create`) and
/// not a bundle, which cannot hold barriers; its type comes from XCL's state, not a call to it.
unsafe fn fresh_indirect_arguments(list: *mut c_void, op: impl FnOnce()) {
    let tracked = super::list_x::tracked_list_type(list).is_some_and(|t| t != D3D12_COMMAND_LIST_TYPE_BUNDLE);
    let buffer = if tracked { ID3D12GraphicsCommandList::from_raw_borrowed(&list).and_then(|l| argument_order_buffer(l)) } else { None };
    let Some(buffer) = buffer else { return op() };
    let b = buffer.as_raw() as usize;
    super::list_x::transition(list, b, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    op();
    super::list_x::transition(list, b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON);
}

/// The device's buffer for `fresh_indirect_arguments` (made on first use)
unsafe fn argument_order_buffer(list: &ID3D12GraphicsCommandList) -> Option<ID3D12Resource> {
    let mut dev: Option<ID3D12Device> = None;
    list.GetDevice(&mut dev).ok()?;
    let dev = dev?;
    let mut g = ARGUMENT_ORDER.lock().unwrap();
    let map = g.get_or_insert_with(std::collections::HashMap::new);
    let dev_key = dev.cast::<windows::core::IUnknown>().map_or(dev.as_raw() as usize, |u| u.as_raw() as usize);
    if let Some(b) = map.get(&dev_key) {
        return Some(b.clone());
    }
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
    let mut b: Option<ID3D12Resource> = None;
    if let Err(e) = dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: ExecuteIndirect: no buffer to order its arguments after the writes before it ({e}) – it may read old ones");
        }
        return None;
    }
    let b = b?;
    map.insert(dev_key, b.clone());
    Some(b)
}

/// A DrawInstanced of the console's rect list (three corners of each rectangle, the fourth
/// implied) as two triangles a rectangle; false: not a rect list, or one this cannot expand
/// (the caller draws the three vertices as a triangle – half of each rectangle).
///
/// The PC has no rect lists. The fourth corner is made here, on the CPU, from the title's
/// vertex data: v3 = v0 + v2 − v1 (seen in a retail title's full-screen passes: (−1,1) (−1,−1)
/// (1,−1) with texture coordinates (0,0) (0,1) (1,1) – the missing corner is (1,1), (1,0)).
/// The vertex layout is not looked at: each 4-byte word that is the same in all three vertices
/// is kept (a packed colour), any other is taken as a float. Vertices a shader makes from the
/// vertex index alone (no vertex buffer) are not expanded.
unsafe fn draw_rects(this: *mut c_void, list: &ID3D12GraphicsCommandList, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) -> bool {
    if !cpu_rect_expansion(with(this, |s| s.pso)) {
        return false;
    }
    let Some(vbs) = super::list_x::rect_list_state(this) else { return false };
    let rects = (vertices / 3) as usize;
    if vbs.is_empty() || rects == 0 || rects > 4096 {
        return false;
    }
    let mut views = Vec::new();
    for &(slot, (va, bytes, stride), _) in &vbs {
        let (s, at) = (stride as usize, va as usize + first_vertex as usize * stride as usize);
        let len = rects * 3 * s;
        if va == 0 || s == 0 || s % 4 != 0 || first_vertex as usize * s + len > bytes as usize || !crate::gpu::shader::readable(at, len) {
            return false;
        }
        let p = allocate_upload_memory(this, rects * 6 * s, 16);
        if p.is_null() {
            return false;
        }
        let word = |v: usize, w: usize| (at as *const u8).add(v * s + w * 4).cast::<u32>().read_unaligned();
        for r in 0..rects {
            let out = p.add(r * 6 * s);
            let src = (at as *const u8).add(r * 3 * s);
            // v0 v1 v2, then v0 v2 v3
            std::ptr::copy_nonoverlapping(src, out, 3 * s);
            std::ptr::copy_nonoverlapping(src, out.add(3 * s), s);
            std::ptr::copy_nonoverlapping(src.add(2 * s), out.add(4 * s), s);
            for w in 0..s / 4 {
                let (a, b, c) = (word(r * 3, w), word(r * 3 + 1, w), word(r * 3 + 2, w));
                let d = if a == b && b == c { a } else { (f32::from_bits(a) + f32::from_bits(c) - f32::from_bits(b)).to_bits() };
                out.add(5 * s + w * 4).cast::<u32>().write_unaligned(d);
            }
        }
        views.push((slot, D3D12_VERTEX_BUFFER_VIEW { BufferLocation: super::list_x::pc_va_of(p as u64), SizeInBytes: (rects * 6 * s) as u32, StrideInBytes: stride }));
    }
    for (slot, v) in &views {
        list.IASetVertexBuffers(*slot, Some(&[*v]));
    }
    list.DrawInstanced(rects as u32 * 6, instances, 0, first_instance);
    for &(slot, _, pc) in &vbs {
        if let Some(v) = pc {
            list.IASetVertexBuffers(slot, Some(&[v]));
        }
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_info!("D3D12.X: rect lists are drawn as two triangles a rectangle, the fourth corner made on the CPU");
    }
    true
}

/// Whether a rect list drawn with the bound pipeline `pso` is expanded on the CPU (`draw_rects`):
/// not with the rect list GS (`real::has_rect_list_gs`), which completes each rect itself – both
/// would draw every rect twice (each CPU half is three corners of the rect).
fn cpu_rect_expansion(pso: usize) -> bool {
    !super::real::has_rect_list_gs(super::pso_async::resolve(pso))
}

/// #12 DrawInstanced
pub(super) unsafe extern "system" fn draw_instanced(this: *mut c_void, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
    DRAW_ARGS.with(|d| d.set((false, vertices, instances, first_vertex, 0)));
    if let Some(list) = graphics_bound(this) {
        if draw_rects(this, &list, vertices, instances, first_vertex, first_instance) {
            return;
        }
        super::list_x::sync_title_buffers(this, None, first_vertex, vertices, if first_instance != 0 { instances.max(2) } else { instances });
        list.DrawInstanced(vertices, instances, first_vertex, first_instance);
    }
}

thread_local! {
    /// the draw being bound: (indexed, count, instances, first index / vertex, base vertex) – for the frame trace
    static DRAW_ARGS: std::cell::Cell<(bool, u32, u32, u32, i32)> = const { std::cell::Cell::new((false, 0, 0, 0, 0)) };
}

/// #13 DrawIndexedInstanced
pub(super) unsafe extern "system" fn draw_indexed_instanced(this: *mut c_void, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
    if let Some(list) = prepare_indexed_draw(this, indices, instances, first_index, base_vertex) {
        super::list_x::sync_title_buffers(this, Some((first_index, indices, base_vertex)), 0, 0, if first_instance != 0 { instances.max(2) } else { instances });
        emit_prepared_indexed_draw(&list, indices, instances, first_index, base_vertex, first_instance);
    }
}

/// Prepare an indexed draw once, before callers make temporary native state changes.
pub(super) unsafe fn prepare_indexed_draw(
    this: *mut c_void,
    indices: u32,
    instances: u32,
    first_index: u32,
    base_vertex: i32,
) -> Option<ID3D12GraphicsCommandList> {
    DRAW_ARGS.with(|d| d.set((true, indices, instances, first_index, base_vertex)));
    graphics_bound(this)
}

/// Submit an indexed draw whose translated graphics state has already been prepared.
pub(super) unsafe fn emit_prepared_indexed_draw(
    list: &ID3D12GraphicsCommandList,
    indices: u32,
    instances: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    list.DrawIndexedInstanced(indices, instances, first_index, base_vertex, first_instance);
}

/// Before a draw: with a translated pipeline its ABI root signature and the kept graphics
/// arguments are bound (None: the draw is skipped – a console pipeline without a
/// translation, or no unified memory).
unsafe fn graphics_bound(this: *mut c_void) -> Option<ID3D12GraphicsCommandList> {
    let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this)?.clone();
    let pso = with(this, |s| s.pso);
    // a pipeline still being built in the background is waited for (its stand-in draws nothing)
    let real = super::pso_async::resolve_wait(pso);
    if !super::real::is_translated_graphics(real) {
        if super::present::trace_frame() {
            // which pipelines draw without a translation (first 12 distinct)
            static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let mut g = SEEN.lock().unwrap();
            if !g.contains(&pso) && g.len() < 12 {
                g.push(pso);
                crate::xlog_info!(
                    "frame trace: draw with an untranslated pipeline {pso:#x} (resolves to {real:#x}; pending {}, two-pass {}, RT0 {:?})",
                    super::pso_async::is_pending(pso),
                    super::real::two_pass_of(real).is_some(),
                    super::present::rt0_resource(this as usize).map(|r| ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| { let d = x.GetDesc(); (d.Width, d.Height, d.Format.0) }))
                );
            }
        }
        // a stand-in whose pipeline is not built, or XCL's fallback: its dummy shaders would draw
        // nothing (a point list one magenta pixel) – skipped (`unbuilt`; XCL_STANDIN_SKIP_DRAWS=0: drawn)
        if standin_skip_draws_on() {
            if let Some((why, _)) = unbuilt(pso, real) {
                skip_unbuilt(U_DRAW, pso, why);
                return None;
            }
        }
        count(DRAWS_PC);
        // a PC pipeline (the title's own shaders – with XCL_STANDIN_SKIP_DRAWS=0 also a stand-in or
        // a fallback, made with the title's root signature): the title's root signature, which
        // nothing else binds on the PC list – a draw without one is invalid (the debug layer reports
        // it on every GPU; WARP faults on it)
        let rs = with(this, |s| s.rs_gfx) as *mut c_void;
        if let Some(r) = ID3D12RootSignature::from_raw_borrowed(&rs) {
            list.SetGraphicsRootSignature(r);
        }
        return Some(list);
    }
    if super::present::trace_frame() {
        trace_ui_draw(this, pso);
    }
    match bind_abi(this, &list, pso, true) {
        Ok(()) => {
            count(DRAWS);
            Some(list)
        }
        Err(e) => {
            count(DRAWS_SKIPPED);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: draw with a translated pipeline skipped: {e}");
            }
            None
        }
    }
}

/// `XCL_TRACE_FRAME`: draws into a presented buffer (the UI) once the title has presented for a
/// while – their pipeline, root arguments and the resources their descriptor tables start with
/// (format, size, kept in step with title memory or not). The first 24.
/// `XCL_TRACE_FRAME`, after 300 presents: one line per distinct (VS, PS, render target) drawn –
/// the shaders' dump hashes, the target and the textures of the first descriptor table.
unsafe fn trace_draw_kinds(this: *mut c_void, pso: usize) {
    // keyed by the target's shape, not the object: a UI library's transient targets (Renoir's
    // layers) are new objects every frame and would fill the list at once
    static SEEN: Mutex<Vec<(u64, u64, Option<(u64, u32, i32, u32)>)>> = Mutex::new(Vec::new());
    if super::present::activity().0 < 300 {
        return;
    }
    let Some((vs, ps)) = super::real::pso_shaders(super::pso_async::resolve(pso)) else { return };
    let rt = super::present::rt0_resource(this as usize).unwrap_or(0);
    let desc = |r: usize| ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| { let d = x.GetDesc(); (d.Width, d.Height, d.Format.0, d.SampleDesc.Count) });
    {
        let mut g = SEEN.lock().unwrap();
        let key = (vs, ps, desc(rt));
        if g.len() >= 160 || g.contains(&key) {
            return;
        }
        g.push(key);
    }
    let (layout, args) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone()));
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    let mut tex = Vec::new();
    if let (Some(layout), Some(u)) = (layout, crate::gpu::uma::get()) {
        for p in layout.params.iter() {
            if let Param::Table { at } = *p {
                let t = word(at as usize) as usize;
                for k in 0..4usize {
                    if let Some(r) = super::console_heap::resource_at(u.base() + t + 32 * k) {
                        tex.push(format!("{:?}{}", desc(r), super::title_textures::address(r).map_or(String::new(), |a| format!(" at {a:#x}"))));
                    }
                }
            }
            if tex.len() >= 4 {
                break;
            }
        }
    }
    crate::xlog_info!(
        "frame trace: draws vs {vs:016x} ps {ps:016x} into {:?}{} – textures {}; {}",
        desc(rt),
        if super::present::is_presented(rt) { " (presented)" } else { "" },
        tex.join(", "),
        super::list_x::state_summary(this)
    );
}

/// `XCL_TRACE_SHADERS=hash,…` (dump hashes, hex): the draws traced with their root arguments
/// are those whose vertex or pixel shader is listed – into any target, at any time (the first
/// 24); without it, draws into a presented target (or any – `XCL_TRACE_UI_ANY`) after 300
/// presents.
fn traced_shaders() -> &'static [u64] {
    static S: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    S.get_or_init(|| std::env::var("XCL_TRACE_SHADERS").unwrap_or_default().split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect())
}

/// `XCL_TRACE_FRAME` with a watched target (`present::watch_rt`): draws whose descriptor
/// tables name it – that object, or another at its title address (the first 16).
unsafe fn trace_reads_of_watched(this: *mut c_void, pso: usize) {
    let Some(w) = super::present::watched_rt() else { return };
    let w_addr = super::real::title_address(w).or_else(|| super::title_textures::address(w));
    let Some(u) = crate::gpu::uma::get() else { return };
    let (layout, args) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone()));
    let Some(layout) = layout else { return };
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    for p in layout.params.iter() {
        let Param::Table { at } = *p else { continue };
        let t = word(at as usize) as usize;
        for k in 0..16usize {
            let Some(r) = super::console_heap::resource_at(u.base() + t + 32 * k) else { continue };
            let addr = super::real::title_address(r).or_else(|| super::title_textures::address(r));
            if super::present::is_watched(r) || (addr.is_some() && addr == w_addr) {
                let rt = super::present::rt0_resource(this as usize).unwrap_or(0);
                // each (source, target, shaders) once
                static SEEN: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
                {
                    let mut g = SEEN.lock().unwrap();
                    if g.len() >= 32 || g.contains(&(r, rt, pso)) {
                        return;
                    }
                    g.push((r, rt, pso));
                }
                if !super::present::is_presented(rt) {
                    super::present::follow(rt);
                }
                if let Some(dsv) = super::list_x::bound_dsv(this) {
                    super::list_x::watch_dsv(dsv);
                }
                let d = |r: usize| ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| { let d = x.GetDesc(); (d.Width, d.Height, d.Format.0, d.Flags.0) });
                crate::xlog_info!(
                    "frame trace: a draw (shaders {:x?}, {}) reads a watched target {r:#x} {:?} at {addr:x?} (slot {k}), drawing into {rt:#x} {:?}{} – {}",
                    super::real::pso_shaders(super::pso_async::resolve(pso)),
                    super::list_x::state_summary(this),
                    d(r),
                    d(rt),
                    if super::present::is_presented(rt) { " (presented)" } else { "" },
                    root_args_summary(this, 32)
                );
                let args = DRAW_ARGS.with(|d| d.get());
                crate::xlog_info!(
                    "frame trace: … that draw: {args:?} (indexed, count, instances, first, base vertex); input layout [{}]; {}",
                    super::real::pso_layout(super::pso_async::resolve(pso)).unwrap_or_default(),
                    super::list_x::geometry_summary(this, args)
                );
                return;
            }
        }
    }
}

/// `XCL_TRACE_FRAME`: render targets a draw into the watched target samples (a UI library's
/// layers) are dumped with it (`present::follow`).
unsafe fn follow_layer_sources(this: *mut c_void) {
    let (Some(w), Some(rt)) = (super::present::watched_rt(), super::present::rt0_resource(this as usize)) else { return };
    if rt != w {
        return;
    }
    let Some(u) = crate::gpu::uma::get() else { return };
    let (layout, args) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone()));
    let Some(layout) = layout else { return };
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    for p in layout.params.iter() {
        let Param::Table { at } = *p else { continue };
        let t = word(at as usize) as usize;
        for k in 0..4usize {
            let Some(r) = super::console_heap::resource_at(u.base() + t + 32 * k) else { continue };
            let layer = ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).is_some_and(|x| {
                let d = x.GetDesc();
                d.Flags.0 & 1 != 0 && d.Width >= 64 && d.Height >= 32 && d.SampleDesc.Count == 1
            });
            if layer && r != w {
                super::present::follow(r);
            }
        }
    }
}

unsafe fn trace_ui_draw(this: *mut c_void, pso: usize) {
    trace_draw_kinds(this, pso);
    trace_reads_of_watched(this, pso);
    follow_layer_sources(this);
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    // `XCL_TRACE_MANY=n`: n draws instead of 24 (a whole frame of a UI)
    static CAP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| std::env::var("XCL_TRACE_MANY").ok().and_then(|v| v.parse().ok()).unwrap_or(24));
    if N.load(std::sync::atomic::Ordering::Relaxed) >= cap {
        return;
    }
    let Some(rt) = super::present::rt0_resource(this as usize) else { return };
    let wanted = traced_shaders();
    if wanted.is_empty() {
        // draws into a presented target, or – `XCL_TRACE_UI_ANY` – into any target
        if super::present::activity().0 < 300 || (!super::present::is_presented(rt) && std::env::var_os("XCL_TRACE_UI_ANY").is_none()) {
            return;
        }
    } else if !super::real::pso_shaders(super::pso_async::resolve(pso)).is_some_and(|(v, p)| wanted.contains(&v) || wanted.contains(&p)) {
        return;
    } else {
        super::present::watch_rt(rt);
    }
    N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let sh = super::real::pso_shaders(super::pso_async::resolve(pso)).map(|(v, p)| format!("vs {v:016x} ps {p:016x}"));
    crate::xlog_info!("frame trace: UI draw (pipeline {pso:#x}, {}): {}", sh.unwrap_or_default(), root_args_summary(this, 16));
    if !wanted.is_empty() {
        // the picked shaders' geometry too (vertices dumped at the next present)
        let args = DRAW_ARGS.with(|d| d.get());
        crate::xlog_info!(
            "frame trace: … that draw: {args:?} (indexed, count, instances, first, base vertex); input layout [{}]; {}",
            super::real::pso_layout(super::pso_async::resolve(pso)).unwrap_or_default(),
            super::list_x::geometry_summary(this, args)
        );
    }
}

/// A draw's root arguments for the frame trace: constants, root buffers (their first words, as
/// the CPU sees them), the first slots of descriptor tables (the PC resources they name).
unsafe fn root_args_summary(this: *mut c_void, buffer_words: usize) -> String {
    let Some(u) = crate::gpu::uma::get() else { return String::new() };
    let (layout, args) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone()));
    let Some(layout) = layout else { return String::new() };
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    let mut what = Vec::new();
    for (i, p) in layout.params.iter().enumerate() {
        match *p {
            Param::Constants { at, count } => what.push(format!("p{i} constants {:x?}", (0..count.min(8) as usize).map(|k| word(at as usize + 4 * k)).collect::<Vec<_>>())),
            Param::Descriptor { at } => {
                let va = (word(at as usize) as u64 | (word(at as usize + 4) as u64) << 32) as usize;
                let w: Vec<u32> = if va != 0 && crate::gpu::shader::readable(va, 4 * buffer_words) { (0..buffer_words).map(|k| ((va + 4 * k) as *const u32).read_unaligned()).collect() } else { Vec::new() };
                what.push(format!("p{i} buffer {va:#x} {w:x?}"));
            }
            Param::Table { at } => {
                let t = word(at as usize) as usize;
                let slots: Vec<String> = (0..4usize)
                    .map(|k| {
                        let at = u.base() + t + 32 * k;
                        let w = super::console_heap::words_at((t + 32 * k) as u32);
                        match super::console_heap::resource_at(at) {
                            Some(r) => {
                                if super::title_textures::address(r).is_some() {
                                    super::title_textures::probe_gpu_content(r);
                                }
                                let d = ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| x.GetDesc());
                                format!("[{k}] {r:#x} {:?} title {:?} T# {:x?}", d.map(|d| (d.Dimension.0, d.Width, d.Height, d.Format.0)), super::title_textures::address(r).map(|a| format!("{a:#x}")), w.map(|w| w[..4].to_vec()))
                            }
                            None => format!("[{k}] - T# {:x?}", w.map(|w| w[..4].to_vec())),
                        }
                    })
                    .collect();
                what.push(format!("p{i} table {t:#x}: {}", slots.join(", ")));
            }
        }
    }
    what.join("; ")
}

/// #33 SetComputeRootSignature (PC #29)
pub(super) unsafe extern "system" fn set_compute_root_signature(this: *mut c_void, rs: *mut c_void) {
    let layout = console_list::layout_of(rs as usize);
    with(this, |s| {
        s.args = vec![0u8; layout.as_ref().map_or(0, |l| l.size as usize)];
        s.layout = layout;
    });
}

/// #35 SetComputeRootDescriptorTable (PC #31): the table's console address, 32 bits
pub(super) unsafe extern "system" fn set_compute_root_table(this: *mut c_void, i: u32, handle: u64) {
    put(this, i, 0, &(handle as u32).to_le_bytes());
}

/// #37 SetComputeRoot32BitConstant (PC #33)
pub(super) unsafe extern "system" fn set_compute_root_constant(this: *mut c_void, i: u32, value: u32, offset: u32) {
    put(this, i, offset, &value.to_le_bytes());
}

/// #39 SetComputeRoot32BitConstants (PC #35)
pub(super) unsafe extern "system" fn set_compute_root_constants(this: *mut c_void, i: u32, n: u32, data: *const u32, offset: u32) {
    if !data.is_null() {
        let bytes: Vec<u8> = std::slice::from_raw_parts(data, n as usize).iter().flat_map(|w| w.to_le_bytes()).collect();
        put(this, i, offset, &bytes);
    }
}

/// #41 / #43 / #45 SetComputeRoot{ConstantBuffer,ShaderResource,UnorderedAccess}View (PC #37 /
/// #39 / #41): the 64-bit GPU address
pub(super) unsafe extern "system" fn set_compute_root_descriptor(this: *mut c_void, i: u32, va: u64) {
    note_address(va);
    put(this, i, 0, &va.to_le_bytes());
}

/// #25 SetPipelineState: noted, then bound as on the PC
pub(super) unsafe extern "system" fn set_pipeline_state(this: *mut c_void, pso: *mut c_void) {
    with(this, |s| s.pso = pso as usize);
    super::real::bind_pipeline(this, pso);
}

/// #14 Dispatch: with a translated pipeline, on XCL's ABI with the kept root arguments
pub(super) unsafe extern "system" fn dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    dispatch_call(this, [x, y, z], None)
}

/// DispatchX (`list_x::dispatch_x`): a Dispatch – its flags are not applied, only named
/// (`note_dispatch_x_flags`).
pub(super) unsafe fn dispatch_x(this: *mut c_void, x: u32, y: u32, z: u32, flags: u32) {
    dispatch_call(this, [x, y, z], Some(flags))
}

/// A Dispatch of `[x, y, z]` groups – DispatchX's `flags`, None for a Dispatch.
unsafe fn dispatch_call(this: *mut c_void, [x, y, z]: [u32; 3], flags: Option<u32>) {
    let _xcl_api = crate::waitwatch::api("bind::dispatch");
    let raw = with(this, |s| s.pso);
    let pso = super::pso_async::resolve_wait(raw);
    if let Some(f) = flags {
        note_dispatch_x_flags(&DISPATCH_X_FLAGS, f, [x, y, z], || program_of(raw, pso));
    }
    let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return };
    if !super::real::is_translated_compute(pso) {
        // a stand-in not built or XCL's fallback: counted and logged as such (`skip_unbuilt`)
        if let Some((why, _)) = unbuilt(raw, pso) {
            skipped_unbuilt_roots(this, raw, why, super::skip_roots::Call::Dispatch { groups: [x, y, z], flags });
            skip_unbuilt(U_DISPATCH, raw, why);
            return;
        }
        // any other pipeline without a translated console shader: nothing to run (its root
        // arguments were not given to the PC list either)
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: Dispatch with a pipeline that has no translated console shader ({pso:#x}) skipped");
        }
        count(DISPATCHES_SKIPPED);
        return;
    }
    let (hash, threads) = super::real::pso_console_cs(pso).unwrap_or((0, 0));
    if skip_cs(this, hash, threads, super::skip_roots::Call::Dispatch { groups: [x, y, z], flags }) {
        return;
    }
    match translated_dispatch(this, list, pso, x, y, z) {
        Ok(()) => {
            count(DISPATCHES);
            super::stall::note(this, super::stall::Rec { hash, threads, what: super::stall::What::Groups([x, y, z]) });
        }
        Err(e) => {
            count(DISPATCHES_SKIPPED);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: Dispatch with a translated pipeline skipped: {e}");
            }
        }
    }
}

/// `XCL_SKIP_CS`: a dispatch of a listed console program is not recorded (counted, noted, the
/// first 8 logged; at the program's first skips its root views – `skip_roots`). True: skipped.
/// `call`: the Dispatch, DispatchX or ExecuteIndirect it came with (the title's resources, alive
/// for the call).
fn skip_cs(list: *mut c_void, hash: u64, threads: u32, call: super::skip_roots::Call) -> bool {
    if !super::stall::skipped(hash) {
        return false;
    }
    // (the world's first frame is near: `XCL_FRAME_DUMP_WORLD` – the first one kept)
    super::present::note_world_mark(hash);
    count(DISPATCHES_SKIPPED);
    super::stall::count_skipped();
    super::stall::note(list, super::stall::Rec { hash, threads, what: super::stall::What::Skipped });
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_warn!("D3D12.X: XCL_SKIP_CS: a dispatch of {hash:016x} not recorded");
    }
    // (past a program's first skips: one look)
    unsafe { super::skip_roots::note_skip(list, hash, super::skip_roots::Pipeline::Built { threads }, call, || compute_roots(list)) };
    true
}

/// A dispatch of stand-in `raw`, not built (`why`), skipped: a program XCL_SKIP_CS lists has its
/// root views logged at it all the same – log only, its work stays skipped as unbuilt, within the
/// same budget as `skip_cs`'s. B-1 skips such a dispatch before `skip_cs` sees it: a listed program
/// late at its first world frame's bind would have left no root view line, its key data lost if
/// the title crashed then (run 63) or stalled (run 64). Such a skip marks the world's first frame
/// too (`XCL_FRAME_DUMP_WORLD`), as `skip_cs`'s does.
fn skipped_unbuilt_roots(list: *mut c_void, raw: usize, why: Unbuilt, call: super::skip_roots::Call) {
    // (no root view left to log – none listed, XCL_SKIP_CS_ROOTS=0, the budget spent – and the
    // world marked or not to be: one look each)
    let recording = super::skip_roots::recording();
    let marking = super::present::world_mark_open();
    if !recording && !marking {
        return;
    }
    let Some(hash) = super::pso_async::program_hash(raw).filter(|&h| super::stall::skipped(h)) else { return };
    if marking {
        super::present::note_world_mark(hash);
    }
    if recording {
        unsafe { super::skip_roots::note_skip(list, hash, super::skip_roots::Pipeline::Unbuilt(why.describe()), call, || compute_roots(list)) };
    }
}

/// The compute root signature's layout and the arguments `list` keeps (none for a list bind does
/// not know: nothing is made for it).
fn compute_roots(list: *mut c_void) -> (Option<Arc<Layout>>, Vec<u8>) {
    let g = STATES.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().and_then(|m| m.get(&(list as usize))).map_or((None, Vec::new()), |s| (s.layout.clone(), s.args.clone()))
}

/// The console program a Dispatch of `raw`, resolved to `pso`, runs – a look only: a translated
/// pipeline's (`real::pso_console_cs` of a pipeline already resolved), else its stand-in's
/// (`pso_async::program_hash`); 0: none known.
fn program_of(raw: usize, pso: usize) -> u64 {
    if super::real::is_translated_compute(pso) {
        super::real::pso_console_cs(pso).map_or(0, |c| c.0)
    } else {
        super::pso_async::program_hash(raw).unwrap_or(0)
    }
}

/// DispatchX's flags (`dispatch_x`) are not applied: XCL takes its counts as groups. cool_fox's
/// notes say flag 0x20 makes them threads – taken as groups, such a stage of the title's
/// structure builder ran up to 64 times its threads. Each distinct value but 0 is named once,
/// with the program and the counts as given, the first 16 values in the process; after that one
/// look at the values named, no lock.
fn note_dispatch_x_flags(seen: &FirstValues, flags: u32, groups: [u32; 3], program: impl FnOnce() -> u64) {
    if !seen.first(flags) {
        return;
    }
    let line = dispatch_x_flags_line(flags, program(), groups);
    crate::xlog_info!("{line}");
    #[cfg(test)]
    FLAGS_LINES.with(|l| l.borrow_mut().push(line));
}

fn dispatch_x_flags_line(flags: u32, hash: u64, groups: [u32; 3]) -> String {
    format!("D3D12.X: DispatchX flags {flags:#x} ({hash:016x}, counts {}×{}×{}): not applied", groups[0], groups[1], groups[2])
}

/// the DispatchX flags named so far
static DISPATCH_X_FLAGS: FirstValues = FirstValues::new();

/// Values seen for the first time (`first`): each distinct one but 0 once, the first 16.
struct FirstValues {
    seen: [AtomicU32; 16],
    n: std::sync::atomic::AtomicUsize,
    lock: Mutex<()>,
}

impl FirstValues {
    const fn new() -> FirstValues {
        FirstValues { seen: [const { AtomicU32::new(0) }; 16], n: std::sync::atomic::AtomicUsize::new(0), lock: Mutex::new(()) }
    }

    /// `v` is new (not 0, and fewer than 16 kept): kept. A value kept before is found without the
    /// lock; a new one is taken under it.
    fn first(&self, v: u32) -> bool {
        let known = |n: usize| self.seen.iter().take(n).any(|s| s.load(Ordering::Relaxed) == v);
        if v == 0 || self.n.load(Ordering::Acquire) >= self.seen.len() || known(self.n.load(Ordering::Acquire)) {
            return false;
        }
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let n = self.n.load(Ordering::Acquire);
        let Some(slot) = self.seen.get(n) else { return false };
        if known(n) {
            return false;
        }
        slot.store(v, Ordering::Relaxed);
        self.n.store(n + 1, Ordering::Release);
        true
    }
}

#[cfg(test)]
thread_local! {
    /// (tests) the DispatchX flags lines this thread logged
    static FLAGS_LINES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `XCL_TRACE_FRAME`: a full-screen dispatch (enough groups to cover a 4K target in tiles of up
/// to 128 pixels) – what its root arguments say. A bindless title passes the indices of its
/// descriptors in root constants and constant buffers: every small value there is looked up
/// in the dispatch's descriptor tables, and the resources found (the pass's inputs and
/// outputs) are logged.
unsafe fn trace_fullscreen(this: *mut c_void, pso: usize, groups: [u32; 3]) {
    if groups[0] < 30 || groups[1] < 17 {
        return;
    }
    let Some(u) = crate::gpu::uma::get() else { return };
    let (layout, args) = with(this, |s| (s.layout.clone(), s.args.clone()));
    let Some(layout) = layout else { return };
    static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    {
        let mut g = SEEN.lock().unwrap();
        if g.contains(&pso) || g.len() >= 12 {
            return;
        }
        g.push(pso);
    }
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut tables: Vec<u32> = Vec::new();
    let mut values: Vec<u32> = Vec::new();
    let mut what: Vec<String> = Vec::new();
    for (i, p) in layout.params.iter().enumerate() {
        match *p {
            Param::Constants { at, count } => {
                let w: Vec<u32> = (0..count as usize).filter_map(|k| word(at as usize + 4 * k)).collect();
                what.push(format!("p{i} constants {w:x?}"));
                values.extend(&w);
            }
            Param::Descriptor { at } => {
                let lo = word(at as usize).unwrap_or(0) as u64;
                let hi = word(at as usize + 4).unwrap_or(0) as u64;
                let va = (lo | hi << 32) as usize;
                let n = 64usize;
                if va != 0 && crate::gpu::shader::readable(va, 4 * n) {
                    let w: Vec<u32> = (0..n).map(|k| ((va + 4 * k) as *const u32).read_unaligned()).collect();
                    what.push(format!("p{i} buffer {va:#x}: {w:x?}"));
                    values.extend(&w);
                } else {
                    what.push(format!("p{i} buffer {va:#x} (not readable)"));
                }
            }
            Param::Table { at } => {
                let v = word(at as usize).unwrap_or(0);
                what.push(format!("p{i} table {v:#x}"));
                tables.push(v);
            }
        }
    }
    let mut found: Vec<(u32, usize)> = Vec::new();
    for &v in &values {
        if v >= 1 << 20 {
            continue;
        }
        for &t in &tables {
            let slot = u.base() + t as usize + 32 * v as usize;
            if let Some(r) = super::console_heap::resource_at(slot) {
                if !found.iter().any(|x| x.1 == r) {
                    found.push((v, r));
                }
            }
        }
    }
    let res: Vec<String> = found
        .iter()
        .map(|&(v, r)| {
            let d = ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| x.GetDesc());
            format!("[{v}] {r:#x} {:?}{}", d.map(|d| (d.Dimension.0, d.Width, d.Height, d.Format.0)), if super::present::is_presented(r) { " PRESENTED" } else { "" })
        })
        .collect();
    crate::xlog_info!("frame trace: full-screen dispatch {groups:?}, pipeline {pso:#x}: {}", what.join("; "));
    crate::xlog_info!("frame trace: … its indices name: {}", if res.is_empty() { "nothing".to_string() } else { res.join("; ") });
}

/// #148 AllocateUploadMemory(size, alignment) → CPU/GPU pointer in unified memory (used by
/// `XboxBvhBuilder.dll` and other console middleware on default title command lists).
/// Freed automatically when the list's command allocator is reset.
pub(super) unsafe extern "system" fn allocate_upload_memory(this: *mut c_void, size: usize, align: usize) -> *mut u8 {
    let Some(u) = crate::gpu::uma::get() else {
        return std::ptr::null_mut();
    };
    let size = size.max(16);
    let align = align.max(16);
    if size <= crate::gpu::uma::ARENA_BLOCK / 2 {
        if let Some(p) = with(this, |s| s.arena.take(u, size, align, &mut s.uma)) {
            return p;
        }
    }
    if u.has_sparse() {
        if let Some((p, _)) = super::sparse::alloc(size, align) {
            with(this, |s| s.uma.push(p));
            return p as *mut u8;
        }
    }
    match u.alloc(size, align) {
        Some(p) => {
            with(this, |s| s.uma.push(p as usize));
            p
        }
        None => std::ptr::null_mut(),
    }
}

unsafe fn translated_dispatch(this: *mut c_void, list: &ID3D12GraphicsCommandList, pso: usize, x: u32, y: u32, z: u32) -> Result<(), String> {
    if super::present::trace_frame() {
        trace_fullscreen(this, pso, [x, y, z]);
    }
    {
        let _xcl_api = crate::waitwatch::api("bind::translated_dispatch: bind_abi");
        bind_abi(this, list, pso, false)?;
    }
    super::list_x::note_stall_work(this, "dispatch", pso, [x.into(), y.into(), z.into()]);
    let _xcl_api = crate::waitwatch::api("bind::translated_dispatch: the PC's Dispatch");
    list.Dispatch(x, y, z);
    Ok(())
}

/// XCL's ABI for a translated pipeline: its root signature, the user SGPRs (`io`, the kept
/// arguments the console's way – compute or graphics) and the argument table in unified
/// memory, u1 res, u2… the memory windows; then the pipeline.
unsafe fn bind_abi(this: *mut c_void, list: &ID3D12GraphicsCommandList, pso: usize, gfx: bool) -> Result<(), String> {
    bind_abi_before(this, list, pso, gfx, |_, _, _, _, _| Ok(()))
}

unsafe fn bind_abi_before<T>(
    this: *mut c_void, list: &ID3D12GraphicsCommandList, pso: usize, gfx: bool,
    before: impl FnOnce(Option<&Layout>, usize, &[u8], &[u32], &ID3D12RootSignature) -> Result<T, String>,
) -> Result<T, String> {
    if crate::util::mac_host() {
        let _xcl_api = crate::waitwatch::api("bind::bind_abi: sync_recording_backing");
        sync_recording_backing(this);
    }
    let u = crate::gpu::uma::get().ok_or("no unified memory")?;
    let windows = super::real::uma_window_vas();
    let first = *windows.first().ok_or("unified memory is not open on the GPU")?;
    // shadowed unified memory whose sparse windows could not be made (no reserved resources
    // either): descriptor tables are read from window 0, and a null root descriptor is not bound
    if first == 0 && u.shadowed() {
        return Err("window 0 of unified memory has no buffer on the GPU".into());
    }
    let (layout, args) = {
        let _xcl_api = crate::waitwatch::api("bind::bind_abi: the list's state (args)");
        with(this, |s| if gfx { (s.layout_gfx.clone(), s.args_gfx.clone()) } else { (s.layout.clone(), s.args.clone()) })
    };
    // 32-bit console addresses: window 0; pieces of the list's arena (not a 64 KiB grain each)
    let copy = |bytes: &[u8]| -> Result<usize, String> {
        let _xcl_api = crate::waitwatch::api("bind::bind_abi: arena.take");
        let p = with(this, |s| s.arena.take(u, bytes.len().max(16), 256, &mut s.uma)).ok_or("unified memory is full")?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        Ok(p as usize)
    };
    // a pipeline still being built in the background is waited for
    let real = super::pso_async::resolve_wait(pso);
    // a compute shader takes no more arguments from registers than it has (`inline_for`)
    let user_sgprs = {
        let _xcl_api = crate::waitwatch::api("bind::bind_abi: pso_user_sgprs");
        if gfx { None } else { super::real::pso_user_sgprs(real) }
    };
    let inline = layout.as_ref().map_or(0, |l| if gfx { l.inline_gfx } else { console_list::inline_for(l, user_sgprs) } as usize).min(args.len());
    let table_at = copy(&args[inline..])?;
    let mut io = match layout.as_ref() {
        Some(l) if gfx => console_list::user_data_gfx(l, &args, table_at as u64),
        Some(l) => console_list::user_data_for(l, user_sgprs, &args, table_at as u64),
        None => vec![table_at as u32, (table_at >> 32) as u32],
    };
    io.resize(crate::gpu::recomp::KERNEL_SGPRS, 0);
    io[crate::gpu::recomp::IO_UMA_BASE_HI] = (u.base() >> 32) as u32;
    let io_at = copy(&io.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
    let res_at = copy(&res_block(gfx))?;
    if !gfx {
        with(this, |s| s.res_blocks.push(res_at));
    }
    let va = |p: usize| super::real::uma_va_of(p).unwrap_or(first);
    let rs = {
        let _xcl_api = crate::waitwatch::api("bind::bind_abi: root signature lookup");
        super::real::pso_root_signature(real).or_else(|| super::real::abi_rs_cached().map(|p| p as usize)).ok_or("no XCL ABI root signature")?
    };
    let rs = rs as *mut c_void;
    let rs = ID3D12RootSignature::from_raw_borrowed(&rs).ok_or("root signature")?;
    let pc = real as *mut c_void;
    let pc = ID3D12PipelineState::from_raw_borrowed(&pc).ok_or("pipeline")?;
    let value = {
        let _xcl_api = crate::waitwatch::api("bind::bind_abi: before()");
        before(layout.as_deref(), inline, &args, &io, rs)?
    };
    let views = [va(io_at), va(res_at)].into_iter().chain((0..4).map(|k| windows.get(k).copied().unwrap_or(first)));
    if gfx {
        list.SetGraphicsRootSignature(rs);
        for (k, v) in views.enumerate() {
            list.SetGraphicsRootUnorderedAccessView(k as u32, v);
        }
    } else {
        let _xcl_api = crate::waitwatch::api("bind::bind_abi: the PC's SetComputeRootSignature / root UAVs");
        list.SetComputeRootSignature(rs);
        for (k, v) in views.enumerate() {
            list.SetComputeRootUnorderedAccessView(k as u32, v);
        }
    }
    let _xcl_api = crate::waitwatch::api("bind::bind_abi: the PC's SetPipelineState");
    list.SetPipelineState(pc);
    Ok(value)
}

#[cfg(test)]
pub(super) fn last_draw_args() -> (bool, u32, u32, u32, i32) {
    DRAW_ARGS.with(|d| d.get())
}

#[cfg(test)]
pub(super) fn counts_snapshot() -> [u64; 5] {
    // (this thread's binds: exact deltas of the process's counts race under 6 test threads)
    MY_COUNTS.with(|c| c.get())
}

#[cfg(test)]
pub(super) fn tracked_pso(list: *mut c_void) -> usize {
    STATES
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&(list as usize)))
        .map_or(0, |s| s.pso)
}

#[cfg(test)]
mod tests {
    use super::super::{device_x, list_x, pso_async, real, title_list};
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A recording submitted again gets its compute `res` blocks back to a count of 0 with a new
    /// serial (the upload then clears what the GPU counted in its last run); its first submission
    /// and a new recording (KickoffX) leave them as recorded.
    #[test]
    fn a_recording_run_again_gets_fresh_dispatch_blocks() {
        let list = 0x7a_1000usize as *mut c_void;
        // (a serial the counter will not reach in a test run)
        let mut block = [7u32, 0xDEAD_BEEF, 64, 0];
        let at = block.as_mut_ptr() as usize;
        with(list, |s| {
            s.res_blocks = vec![at];
            s.submitted = false;
        });
        let read = |p: usize| unsafe { std::ptr::read_volatile(p as *const [u32; 4]) };
        before_submit(&[list]);
        assert_eq!(read(at), [7, 0xDEAD_BEEF, 64, 0], "the first run is as recorded");
        before_submit(&[list]);
        let again = read(at);
        assert_eq!((again[0], again[2], again[3]), (0, 64, 0));
        assert!(again[1] != 0xDEAD_BEEF && again[1] != 0, "a new serial: {again:?}");
        before_submit(&[list]);
        assert_ne!(read(at)[1], again[1], "each run again a new one");
        // KickoffX: the list records anew – its blocks are not this recording's any more
        unsafe { std::ptr::write_volatile(at as *mut u32, 5) };
        kicked_off(list);
        before_submit(&[list]);
        before_submit(&[list]);
        assert_eq!(read(at)[0], 5);
        remove_state_for_test(list);
        let _ = &mut block;
    }

    /// A pipeline with the rect list GS draws its rect lists whole: draw_rects leaves them alone.
    #[test]
    fn rect_lists_with_the_rect_list_gs_are_not_expanded_on_the_cpu() {
        let (with_gs, without) = (0x7E57_4000usize, 0x7E57_5000usize);
        real::register_rect_list_gs_for_test(with_gs);
        assert!(!cpu_rect_expansion(with_gs));
        assert!(cpu_rect_expansion(without) && cpu_rect_expansion(0));
        real::forget_pso_for_test(with_gs);
        assert!(cpu_rect_expansion(with_gs));
    }

    /// The predicate every bind site skips by (`unbuilt`): a stand-in the bind still holds – its
    /// build not over, failed, or over only after the bind resolved it – and a pipeline of XCL's
    /// fallback shaders are held back (its stand-in or fallback with XCL's ABI root signature on
    /// the list is the debug layer's 953 and a hung GPU); a stand-in resolved to its built
    /// pipeline, a pipeline with no stand-in (the title's own) and none go on.
    #[test]
    fn unbuilt_holds_back_stand_ins_not_built_and_fallbacks_only() {
        let (building, built, failed) = (0x7B00_1001usize, 0x7B00_1002usize, 0x7B00_1003usize);
        let (pc, fallback) = (0x7B00_1004usize, 0x7B00_1005usize);
        // lazy submits: no worker starts them, so the states stay under the test's control
        pso_async::submit_lazy(building, false, Box::new(|| 0x7B00_1234), 0);
        pso_async::submit_lazy(built, false, Box::new(|| 0x7B00_1235), 0);
        pso_async::submit_lazy(failed, false, Box::new(|| 0), 0);
        real::register_fallback_for_test(fallback, true);
        assert_eq!(pso_async::resolve_wait(built), 0x7B00_1235);
        assert_eq!(pso_async::resolve_wait(failed), failed);
        assert_eq!(unbuilt(building, building), Some((Unbuilt::Building, false)), "still being built");
        assert_eq!(unbuilt(failed, failed), Some((Unbuilt::Failed, false)), "its build failed");
        assert_eq!(unbuilt(built, 0x7B00_1235), None, "built: its real pipeline goes on");
        assert_eq!(unbuilt(built, built), Some((Unbuilt::Building, false)), "resolved before it was built: still held back");
        assert_eq!(unbuilt(pc, pc), None, "the title's own pipeline");
        assert_eq!(unbuilt(0, 0), None, "no pipeline");
        assert_eq!(unbuilt(fallback, fallback), Some((Unbuilt::Fallback, true)), "XCL's fallback shaders");
        real::forget_pso_for_test(fallback);
        assert_eq!(unbuilt(fallback, fallback), None, "a fallback is forgotten with its pipeline");
        pso_async::released(building);
        pso_async::released(built);
        pso_async::released(failed);
        assert_eq!(unbuilt(building, building), None, "a released stand-in is none any more");
    }

    /// A dispatch writes an ExecuteIndirect's group count through another buffer over the same
    /// memory (as translated shaders write through the memory windows), a UAV barrier (what a
    /// console barrier becomes), then the ExecuteIndirect: it runs the count just written, not
    /// the one the memory held before the list (`fresh_indirect_arguments`; without it an RTX
    /// 5090 ran the old count in nearly every try).
    #[test]
    fn execute_indirect_reads_the_arguments_written_before_it() {
        use crate::gpu::{fence, recomp::runner::skip_test};
        use std::mem::{transmute_copy, ManuallyDrop};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

        const TRIES: u32 = 40;
        // mode 0: write (x, 1, 1) at a[0..12]; mode 1: count the groups
        let src = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint mode; uint x; };
RWByteAddressBuffer a : register(u0);
RWByteAddressBuffer c : register(u1);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint t : SV_GroupIndex) {
    if (t != 0u) return;
    if (mode == 0u) a.Store3(0, uint3(x, 1u, 1u)); else c.InterlockedAdd(0, 1u);
}
"#;
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                skip_test("no GPU");
                return;
            }
            let dev = dev.unwrap();
            let dxil = crate::gpu::recomp::dxc::compile(src, "main", "cs_6_6", &[]).unwrap();
            let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).unwrap();
            let cs = D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() };
            let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: transmute_copy(&rs), CS: cs, ..Default::default() }).unwrap();
            let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
            let mut sig: Option<ID3D12CommandSignature> = None;
            dev.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 }, None, &mut sig).unwrap();
            let sig = sig.unwrap();
            let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
            let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let desc = |width| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            // the arguments and the buffer the dispatch writes them through: one memory
            let mut heap: Option<ID3D12Heap> = None;
            let heap_desc = D3D12_HEAP_DESC { SizeInBytes: 1 << 16, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS };
            dev.CreateHeap(&heap_desc, &mut heap).unwrap();
            let heap = heap.unwrap();
            let placed = || {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreatePlacedResource(&heap, 0, &desc(1 << 16), D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
                r.unwrap()
            };
            let (args, written) = (placed(), placed());
            // the group count, read on the CPU
            let cpu_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
            let mut groups: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&cpu_heap, D3D12_HEAP_FLAG_NONE, &desc(256), D3D12_RESOURCE_STATE_COMMON, None, &mut groups).unwrap();
            let groups = groups.unwrap();
            let mut count = std::ptr::null_mut();
            groups.Map(0, None, Some(&mut count)).unwrap();
            let count = count as *mut u32;
            let uav_barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: ManuallyDrop::new(None) }) },
            };
            let run = |list: &ID3D12GraphicsCommandList, close: &dyn Fn()| {
                close();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                let v = done.GetCompletedValue() + 1;
                queue.Signal(&done, v).unwrap();
                fence::wait(&done, v, &dev, None, 10_000).unwrap();
            };
            let (mut old, mut wrong) = (0u32, Vec::new());
            for k in 0..TRIES {
                // each try writes a count the memory does not hold yet
                let new = if k % 2 == 0 { 4096 } else { 0 };
                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
                let record = |x: u32| -> ID3D12GraphicsCommandList {
                    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, &pso).unwrap();
                    list.SetComputeRootSignature(&rs);
                    list.SetComputeRootUnorderedAccessView(1, written.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(2, groups.GetGPUVirtualAddress());
                    list.SetComputeRoot32BitConstants(0, 2, [0u32, x].as_ptr() as _, 0);
                    list.Dispatch(1, 1, 1);
                    list
                };
                let before = record(old);
                run(&before, &|| before.Close().unwrap());
                alloc.Reset().unwrap();
                *count = 0;
                let list = record(new);
                list.ResourceBarrier(&[uav_barrier.clone()]);
                list.SetComputeRoot32BitConstants(0, 2, [1u32, 0].as_ptr() as _, 0);
                // from here as XCL records a title's ExecuteIndirect: on the adopted list
                let raw = list.as_raw();
                real::adopt(raw, real::Kind::CommandList);
                list_x::on_create(raw, alloc.as_raw() as usize, 0, ty);
                type Ei = unsafe extern "system" fn(*mut c_void, usize, u32, usize, u64, usize, u64);
                type Close = unsafe extern "system" fn(*mut c_void) -> windows::core::HRESULT;
                let ei: Ei = std::mem::transmute(real::orig_fn(raw, 59));
                fresh_indirect_arguments(raw, || ei(raw, sig.as_raw() as usize, 1, args.as_raw() as usize, 0, 0, 0));
                let close: Close = std::mem::transmute(real::orig_fn(raw, 9));
                run(&list, &|| close(raw).unwrap());
                let ran = std::ptr::read_volatile(count);
                if ran != new {
                    wrong.push((k, ran));
                }
                old = new;
            }
            groups.Unmap(0, None);
            assert!(wrong.is_empty(), "{} of {TRIES} ExecuteIndirects ran another group count than the one written before them (try, groups): {wrong:?}", wrong.len());
        }
    }

    /// Minimal RTS0 v2 root signature blob with one 4-constant parameter.
    fn test_rts0_blob() -> Vec<u8> {
        let words: [u32; 12] = [
            2, 1, 24, 0, 0, 0, // version=2, num_params=1, params_offset=24
            1, 0, 36,          // param 0: type=Constants(1), visibility=0, payload_offset=36
            0, 0, 4,           // shader_reg=0, reg_space=0, num_32bit_values=4
        ];
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn reset_and_clear_state_track_initial_pso_and_clear_root_args() {
        let list = 0x7100_0001usize as *mut c_void;
        let rs_compute = 0x7100_0010usize;
        let rs_gfx = 0x7100_0020usize;
        let alloc1 = 0x7100_0100usize;
        let alloc2 = 0x7100_0200usize;
        let pso_init = 0x7100_1000usize;
        let pso_mid = 0x7100_2000usize;
        let pso_cleared = 0x7100_3000usize;
        let pso_reset = 0x7100_4000usize;

        let blob = test_rts0_blob();
        console_list::note_root_signature(rs_compute, &blob);
        console_list::note_root_signature(rs_gfx, &blob);

        // Initial CreateCommandList / reset seeds PSO and allocator with clean root state.
        reset(list, alloc1, pso_init);
        with(list, |s| {
            assert_eq!(s.pso, pso_init);
            assert_eq!(s.allocator, alloc1);
            assert!(s.layout.is_none() && s.args.is_empty());
            assert!(s.layout_gfx.is_none() && s.args_gfx.is_empty());
        });

        // Populate compute + graphics root signatures, constants, and a different PSO.
        unsafe {
            set_compute_root_signature(list, rs_compute as *mut c_void);
            set_compute_root_constant(list, 0, 0xDEAD_BEEF, 0);
            set_graphics_root_signature(list, rs_gfx as *mut c_void);
            set_graphics_root_constant(list, 0, 0xCAFE_BABE, 0);
        }
        with(list, |s| {
            s.pso = pso_mid;
            assert!(s.layout.is_some() && !s.args.is_empty());
            assert!(s.layout_gfx.is_some() && !s.args_gfx.is_empty());
        });

        // ClearState(pso_cleared) updates PSO and clears root signatures/args while keeping allocator.
        clear_state(list, pso_cleared);
        with(list, |s| {
            assert_eq!(s.pso, pso_cleared);
            assert_eq!(s.allocator, alloc1);
            assert!(s.layout.is_none() && s.args.is_empty());
            assert!(s.layout_gfx.is_none() && s.args_gfx.is_empty());
        });

        // ClearState(null) clears PSO to 0.
        clear_state(list, 0);
        assert_eq!(tracked_pso(list), 0);

        // Re-populate root args, then Reset(alloc2, pso_reset) switches allocator/PSO and clears root args.
        unsafe {
            set_compute_root_signature(list, rs_compute as *mut c_void);
            set_compute_root_constant(list, 0, 0x1234_5678, 0);
            set_graphics_root_signature(list, rs_gfx as *mut c_void);
            set_graphics_root_constant(list, 0, 0x8765_4321, 0);
        }
        reset(list, alloc2, pso_reset);
        with(list, |s| {
            assert_eq!(s.pso, pso_reset);
            assert_eq!(s.allocator, alloc2);
            assert!(s.layout.is_none() && s.args.is_empty());
            assert!(s.layout_gfx.is_none() && s.args_gfx.is_empty());
        });

        // Reset with null initial PSO clears stale PSO back to 0.
        reset(list, alloc2, 0);
        assert_eq!(tracked_pso(list), 0);

        forget(list);
    }

    /// A command list of console code as bind's hooks see it, recording what reaches the PC: its
    /// table (`real::test_ext_table`) is laid out as an adopted object's, so `real::orig_fn` and
    /// the PC methods `ID3D12GraphicsCommandList` calls find the slots below. The one fake of the
    /// tests of the bind paths.
    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        refs: AtomicUsize,
        /// GetType's answer (DIRECT, or BUNDLE)
        ty: std::sync::atomic::AtomicI32,
        /// the device GetDevice answers with (0: E_NOINTERFACE)
        device: usize,
        /// (slot, a, b) of every call but IUnknown's, in order
        calls: Mutex<Vec<(usize, u64, u64)>>,
        /// each SetComputeRoot32BitConstants' words
        constants: Mutex<Vec<Vec<u32>>>,
        /// each ExecuteIndirect: (signature, max, arguments, offset, count, count offset)
        indirect: Mutex<Vec<(usize, u32, usize, u64, usize, u64)>>,
    }

    /// A `FakeList` with its 96-slot table: both live until the test ends, and nothing outside
    /// the test's thread calls into them.
    struct Fake {
        list: Box<FakeList>,
        _tables: (Box<[usize; 96]>, Vec<usize>),
    }

    impl Fake {
        /// A list whose GetDevice answers with `device` (0: none).
        fn new(device: usize) -> Fake {
            let mut orig = Box::new([0usize; 96]);
            orig[0] = fake_query_interface as usize;
            orig[1] = fake_add_ref as usize;
            orig[2] = fake_release as usize;
            orig[7] = fake_get_device as usize;
            orig[8] = fake_get_type as usize;
            orig[12] = fake_draw_instanced as usize;
            orig[14] = fake_dispatch as usize;
            orig[25] = fake_set_pipeline_state as usize;
            orig[26] = fake_resource_barrier as usize;
            orig[29] = fake_set_compute_root_signature as usize;
            orig[30] = fake_set_graphics_root_signature as usize;
            orig[35] = fake_set_compute_root_constants as usize;
            orig[39] = fake_set_compute_root_srv as usize;
            orig[41] = fake_set_compute_root_uav as usize;
            orig[42] = fake_set_graphics_root_uav as usize;
            orig[43] = fake_ia_set_index_buffer as usize;
            orig[59] = fake_execute_indirect as usize;
            orig[79] = fake_dispatch_mesh as usize;
            let (ext, vt) = real::test_ext_table(&orig[..]);
            let list = Box::new(FakeList {
                vt,
                refs: AtomicUsize::new(1),
                ty: std::sync::atomic::AtomicI32::new(D3D12_COMMAND_LIST_TYPE_DIRECT.0),
                device,
                calls: Mutex::new(Vec::new()),
                constants: Mutex::new(Vec::new()),
                indirect: Mutex::new(Vec::new()),
            });
            Fake { list, _tables: (orig, ext) }
        }

        /// The list as the title hands it to bind's hooks.
        fn ptr(&self) -> *mut c_void {
            &*self.list as *const FakeList as *mut c_void
        }

        /// How many calls of PC slot `slot` reached the list so far.
        fn count(&self, slot: usize) -> usize {
            self.list.calls.lock().unwrap().iter().filter(|c| c.0 == slot).count()
        }

        /// (a, b) of the last call of PC slot `slot`.
        fn last(&self, slot: usize) -> Option<(u64, u64)> {
            self.list.calls.lock().unwrap().iter().rev().find(|c| c.0 == slot).map(|c| (c.1, c.2))
        }
    }

    unsafe fn fake_of<'a>(this: *mut c_void) -> &'a FakeList {
        &*(this as *const FakeList)
    }

    unsafe fn fake_call(this: *mut c_void, slot: usize, a: u64, b: u64) {
        fake_of(this).calls.lock().unwrap().push((slot, a, b));
    }

    unsafe extern "system" fn fake_query_interface(this: *mut c_void, _riid: *const windows::core::GUID, ppv: *mut *mut c_void) -> windows::core::HRESULT {
        fake_add_ref(this);
        *ppv = this;
        windows::core::HRESULT(0)
    }

    unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
        fake_of(this).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
    }

    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        fake_of(this).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
    }

    unsafe extern "system" fn fake_get_device(this: *mut c_void, riid: *const windows::core::GUID, ppv: *mut *mut c_void) -> windows::core::HRESULT {
        fake_call(this, 7, 0, 0);
        let device = fake_of(this).device as *mut c_void;
        match ID3D12Device::from_raw_borrowed(&device) {
            Some(d) => d.query(riid, ppv),
            None => {
                *ppv = std::ptr::null_mut();
                windows::Win32::Foundation::E_NOINTERFACE
            }
        }
    }

    unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        fake_call(this, 8, 0, 0);
        D3D12_COMMAND_LIST_TYPE(fake_of(this).ty.load(Ordering::Relaxed))
    }

    unsafe extern "system" fn fake_draw_instanced(this: *mut c_void, vertices: u32, instances: u32, _first_vertex: u32, _first_instance: u32) {
        fake_call(this, 12, vertices.into(), instances.into());
    }

    unsafe extern "system" fn fake_dispatch(this: *mut c_void, x: u32, y: u32, _z: u32) {
        fake_call(this, 14, x.into(), y.into());
    }

    unsafe extern "system" fn fake_set_pipeline_state(this: *mut c_void, pso: *mut c_void) {
        fake_call(this, 25, pso as u64, 0);
    }

    unsafe extern "system" fn fake_resource_barrier(this: *mut c_void, n: u32, _barriers: *const c_void) {
        fake_call(this, 26, n.into(), 0);
    }

    unsafe extern "system" fn fake_set_compute_root_signature(this: *mut c_void, rs: *mut c_void) {
        fake_call(this, 29, rs as u64, 0);
    }

    unsafe extern "system" fn fake_set_graphics_root_signature(this: *mut c_void, rs: *mut c_void) {
        fake_call(this, 30, rs as u64, 0);
    }

    unsafe extern "system" fn fake_set_compute_root_constants(this: *mut c_void, i: u32, n: u32, data: *const u32, offset: u32) {
        fake_call(this, 35, i.into(), offset.into());
        let words = if data.is_null() { Vec::new() } else { std::slice::from_raw_parts(data, n as usize).to_vec() };
        fake_of(this).constants.lock().unwrap().push(words);
    }

    unsafe extern "system" fn fake_set_compute_root_srv(this: *mut c_void, i: u32, va: u64) {
        fake_call(this, 39, i.into(), va);
    }

    unsafe extern "system" fn fake_set_compute_root_uav(this: *mut c_void, i: u32, va: u64) {
        fake_call(this, 41, i.into(), va);
    }

    unsafe extern "system" fn fake_set_graphics_root_uav(this: *mut c_void, i: u32, va: u64) {
        fake_call(this, 42, i.into(), va);
    }

    unsafe extern "system" fn fake_ia_set_index_buffer(this: *mut c_void, view: *const D3D12_INDEX_BUFFER_VIEW) {
        let (va, bytes) = view.as_ref().map_or((0, 0), |v| (v.BufferLocation, v.SizeInBytes.into()));
        fake_call(this, 43, va, bytes);
    }

    unsafe extern "system" fn fake_execute_indirect(this: *mut c_void, sig: usize, max: u32, args: usize, args_off: u64, count: usize, count_off: u64) {
        fake_call(this, 59, sig as u64, args as u64);
        fake_of(this).indirect.lock().unwrap().push((sig, max, args, args_off, count, count_off));
    }

    unsafe extern "system" fn fake_dispatch_mesh(this: *mut c_void, x: u32, y: u32, _z: u32) {
        fake_call(this, 79, x.into(), y.into());
    }

    /// A compute pipeline built in the background takes the translated path once resolved; one
    /// whose build failed has its Dispatch and its ExecuteIndirect skipped, named and counted at
    /// their places (XCL_STANDIN_SKIP=0: its ExecuteIndirect goes to the PC, as before 0023); a
    /// genuine PC pipeline's ExecuteIndirect goes to the PC with the title's root signature.
    #[test]
    fn async_compute_pso_success_and_failure_in_dispatch_and_execute_indirect() {
        let fake = Fake::new(0);
        let list_ptr = fake.ptr();
        // the title's graphics root signature (no layout noted: only `rs_gfx` is set), which the
        // PC path binds
        let rs_title = 0x7B00_02F5usize;
        let reset_with_rs = |pso: usize| {
            reset(list_ptr, 0x7200_0100, pso);
            unsafe { set_graphics_root_signature(list_ptr, rs_title as *mut c_void) };
        };

        // 1. Background compute build SUCCEEDS: real PSO R is registered in TRANSLATED_COMPUTE,
        // stand-in S is NOT. ExecuteIndirect resolves S -> R and treats it as translated.
        let standin_ok = 0x7200_0001usize;
        let real_ok = 0x7200_0002usize;
        let sig_root_changing = 0x7200_00F0usize;
        indirect::register(sig_root_changing, 0, &[]);
        note_root_changing_signature(sig_root_changing);

        pso_async::submit(
            standin_ok,
            true,
            Box::new(move || {
                real::register_translated_compute_for_test(real_ok);
                real_ok
            }),
        );
        assert_eq!(pso_async::resolve_wait(standin_ok), real_ok);
        assert!(!real::is_translated_compute(standin_ok));
        assert!(real::is_translated_compute(real_ok));

        reset_with_rs(standin_ok);
        unsafe {
            // With `sig_root_changing`, a translated compute PSO rejects this unsupported signature
            // instead of falling through to `pc` (which happened when `R` wasn't registered).
            execute_indirect(list_ptr, sig_root_changing, 1, 0, 0, 0, 0);
        }
        assert_eq!(fake.count(59), 0, "ExecuteIndirect must recognize resolved async compute PSO R as translated");
        assert_eq!(take_last_unbuilt(), None, "a built pipeline is not held back");
        assert_eq!(super::super::stall::ledger_indirect_for_test(list_ptr), [[0; 4]; 2], "a compute ExecuteIndirect not recorded is not counted");

        // 2. Background compute build FAILS (returns 0): stand-in S_fail is NOT in
        // TRANSLATED_COMPUTE. Dispatch must skip cleanly without binding XCL's ABI RS/UAVs
        // onto S_fail, and its ExecuteIndirect must not reach the PC either.
        let standin_fail = 0x7200_0003usize;
        pso_async::submit(standin_fail, true, Box::new(|| 0));
        assert_eq!(pso_async::resolve_wait(standin_fail), standin_fail);
        assert!(!real::is_translated_compute(standin_fail));

        reset_with_rs(standin_fail);
        let before = counts_snapshot();
        unsafe {
            dispatch(list_ptr, 1, 1, 1);
        }
        let after = counts_snapshot();
        assert_eq!(after[DISPATCHES], before[DISPATCHES]);
        assert_eq!(after[DISPATCHES_SKIPPED], before[DISPATCHES_SKIPPED] + 1);
        // no compute root signature, UAV, pipeline or Dispatch of XCL's ABI on the PC list
        for slot in [29, 41, 25, 14] {
            assert_eq!(fake.count(slot), 0, "PC slot {slot}");
        }
        assert_eq!(take_last_unbuilt(), Some((standin_fail, U_DISPATCH, Unbuilt::Failed)));
        assert_eq!(pso_async::take_last_skip(), Some(standin_fail), "a stand-in's skip is told to pso_async");

        let (calls, rs_calls, before) = (fake.count(59), fake.count(30), counts_snapshot());
        unsafe {
            execute_indirect(list_ptr, sig_root_changing, 1, 0, 0, 0, 0);
        }
        let after = counts_snapshot();
        for slot in [29, 41, 25] {
            assert_eq!(fake.count(slot), 0, "failed async compute stand-in must not enter translated ExecuteIndirect path (PC slot {slot})");
        }
        if standin_skip_on() {
            assert_eq!(
                (fake.count(59) - calls, fake.count(30) - rs_calls),
                (0, 0),
                "a failed async compute stand-in's ExecuteIndirect must not reach the PC"
            );
            assert_eq!(take_last_unbuilt(), Some((standin_fail, U_INDIRECT_COMPUTE, Unbuilt::Failed)));
            assert_eq!(pso_async::take_last_skip(), Some(standin_fail));
            assert_eq!(after[DISPATCHES_SKIPPED], before[DISPATCHES_SKIPPED] + 1);
        } else {
            // XCL_STANDIN_SKIP=0: only a stand-in whose build is not over is held back, as before 0023
            assert_eq!((fake.count(59) - calls, fake.count(30) - rs_calls), (1, 1), "XCL_STANDIN_SKIP=0: 0022's PC call");
            assert_eq!(take_last_unbuilt(), None);
            assert_eq!(pso_async::take_last_skip(), None);
        }

        // 3. A genuine PC pipeline (no stand-in, no fallback): the PC call, after the title's
        // root signature
        reset_with_rs(0x7B00_0205);
        let (calls, rs_calls) = (fake.count(59), fake.count(30));
        unsafe {
            execute_indirect(list_ptr, sig_root_changing, 1, 0, 0, 0, 0);
        }
        assert_eq!((fake.count(59) - calls, fake.count(30) - rs_calls), (1, 1), "the title's own pipeline goes to the PC");
        assert_eq!(fake.last(30), Some((rs_title as u64, 0)));
        assert_eq!(take_last_unbuilt(), None);
        assert_eq!(pso_async::take_last_skip(), None);

        forget(list_ptr);
        indirect::forget(sig_root_changing);
        let _ = pso_async::released(standin_ok);
        let _ = pso_async::released(standin_fail);
        real::forget_pso_for_test(real_ok);
    }

    /// DispatchMesh with a stand-in whose build failed, or with a pipeline of XCL's fallback
    /// shaders, is skipped – named and counted at its place, a stand-in's skip told to pso_async
    /// (XCL_STANDIN_SKIP=0: both go to the PC, as before 0023); a genuine PC mesh pipeline's goes
    /// to the PC after the title's root signature.
    #[test]
    fn dispatch_mesh_with_a_stand_in_not_built_or_a_fallback_is_skipped() {
        let fake = Fake::new(0);
        let list = fake.ptr();
        let rs_title = 0x7B00_20F5usize;
        let (failed, fallback, pc) = (0x7B00_2001usize, 0x7B00_2002usize, 0x7B00_20F1usize);
        pso_async::submit(failed, false, Box::new(|| 0));
        assert_eq!(pso_async::resolve_wait(failed), failed);
        real::register_fallback_for_test(fallback, false);
        // one DispatchMesh with `pso` bound: the DispatchMesh and SetGraphicsRootSignature calls
        // that reached the PC list, and what it added to this thread's counts
        let mesh = |pso: usize| -> (usize, usize, [u64; 5]) {
            reset(list, 0x7B00_2100, pso);
            unsafe { set_graphics_root_signature(list, rs_title as *mut c_void) };
            let (calls, rs_calls, before) = (fake.count(79), fake.count(30), counts_snapshot());
            unsafe { dispatch_mesh(list, 2, 1, 1) };
            let after = counts_snapshot();
            (fake.count(79) - calls, fake.count(30) - rs_calls, std::array::from_fn(|k| after[k] - before[k]))
        };
        let skip = standin_skip_on();
        for (pso, why) in [(failed, Unbuilt::Failed), (fallback, Unbuilt::Fallback)] {
            let (calls, rs_calls, d) = mesh(pso);
            if skip {
                assert_eq!((calls, rs_calls), (0, 0), "{why:?}: skipped");
                assert_eq!(take_last_unbuilt(), Some((pso, U_DISPATCH_MESH, why)));
                assert_eq!((d[DRAWS_SKIPPED], d[DRAWS_PC]), (1, 0), "{why:?}");
            } else {
                assert_eq!((calls, rs_calls), (1, 1), "{why:?}: XCL_STANDIN_SKIP=0: 0022's PC call");
                assert_eq!(take_last_unbuilt(), None);
                assert_eq!((d[DRAWS_SKIPPED], d[DRAWS_PC]), (0, 1), "{why:?}");
            }
            assert_eq!(
                pso_async::take_last_skip(),
                (skip && why != Unbuilt::Fallback).then_some(pso),
                "{why:?}: a stand-in's skip is told to pso_async, a fallback's is not"
            );
        }
        let (calls, rs_calls, d) = mesh(pc);
        assert_eq!((calls, rs_calls), (1, 1), "the title's own mesh pipeline goes to the PC");
        assert_eq!(fake.last(30), Some((rs_title as u64, 0)));
        assert_eq!(fake.last(79), Some((2, 1)));
        assert_eq!((d[DRAWS_SKIPPED], d[DRAWS_PC]), (0, 1));
        assert_eq!(take_last_unbuilt(), None);
        assert_eq!(pso_async::take_last_skip(), None);

        forget(list);
        let _ = pso_async::released(failed);
        real::forget_pso_for_test(fallback);
    }

    /// A draw with a stand-in whose build failed, or with a pipeline of XCL's fallback shaders, is
    /// skipped – named and counted at its place, not with the PC pipelines, a stand-in's skip told
    /// to pso_async (XCL_STANDIN_SKIP_DRAWS=0: drawn, as before 0023); a genuine PC pipeline's draw
    /// goes to the PC after the title's root signature.
    #[test]
    fn draws_with_a_stand_in_not_built_or_a_fallback_are_skipped() {
        let fake = Fake::new(0);
        let list = fake.ptr();
        let rs_title = 0x7B00_60F5usize;
        let (failed, fallback, pc) = (0x7B00_6001usize, 0x7B00_6002usize, 0x7B00_60F1usize);
        pso_async::submit(failed, false, Box::new(|| 0));
        assert_eq!(pso_async::resolve_wait(failed), failed);
        real::register_fallback_for_test(fallback, false);
        // one DrawInstanced with `pso` bound: the DrawInstanced and SetGraphicsRootSignature calls
        // that reached the PC list, and what it added to this thread's counts (`draw_rects` and
        // `sync_title_buffers` pass over a list list_x does not know)
        let draw = |pso: usize| -> (usize, usize, [u64; 5]) {
            reset(list, 0x7B00_6100, pso);
            unsafe { set_graphics_root_signature(list, rs_title as *mut c_void) };
            let (calls, rs_calls, before) = (fake.count(12), fake.count(30), counts_snapshot());
            unsafe { draw_instanced(list, 3, 1, 0, 0) };
            let after = counts_snapshot();
            (fake.count(12) - calls, fake.count(30) - rs_calls, std::array::from_fn(|k| after[k] - before[k]))
        };
        let skip = standin_skip_draws_on();
        for (pso, why) in [(failed, Unbuilt::Failed), (fallback, Unbuilt::Fallback)] {
            let (calls, rs_calls, d) = draw(pso);
            if skip {
                assert_eq!((calls, rs_calls), (0, 0), "{why:?}: skipped");
                assert_eq!(take_last_unbuilt(), Some((pso, U_DRAW, why)));
                assert_eq!((d[DRAWS_SKIPPED], d[DRAWS_PC]), (1, 0), "{why:?}: counted as skipped, not with the PC pipelines");
            } else {
                assert_eq!((calls, rs_calls), (1, 1), "{why:?}: XCL_STANDIN_SKIP_DRAWS=0: drawn, as before 0023");
                assert_eq!(take_last_unbuilt(), None);
                assert_eq!((d[DRAWS_SKIPPED], d[DRAWS_PC]), (0, 1), "{why:?}");
            }
            assert_eq!(
                pso_async::take_last_skip(),
                (skip && why != Unbuilt::Fallback).then_some(pso),
                "{why:?}: a stand-in's skip is told to pso_async, a fallback's is not"
            );
        }
        let (calls, rs_calls, d) = draw(pc);
        assert_eq!((calls, rs_calls), (1, 1), "the title's own pipeline draws");
        assert_eq!(fake.last(30), Some((rs_title as u64, 0)));
        assert_eq!(fake.last(12), Some((3, 1)));
        assert_eq!((d[DRAWS_SKIPPED], d[DRAWS_PC]), (0, 1));
        assert_eq!(take_last_unbuilt(), None);
        assert_eq!(pso_async::take_last_skip(), None);

        forget(list);
        let _ = pso_async::released(failed);
        real::forget_pso_for_test(fallback);
    }

    /// A big compute pipeline no run built is late at its first bind (group A's big lane builds it,
    /// binds do not wait): its ExecuteIndirect is skipped at once – named late, nothing on the PC
    /// list – until it is built; then its real pipeline's goes on.
    #[test]
    fn execute_indirect_with_a_late_stand_in_is_skipped_until_it_is_built() {
        let Some(_lanes) = pso_async::lane_tests::lanes() else { return };
        let fake = Fake::new(0);
        let list = fake.ptr();
        let (s, built, key) = (0x7B00_3001usize, 0x7B00_3011usize, 0x7B00_3AAAu64);
        // the build waits at a gate, 3 s at most: dropping `open` opens it (also when an assertion
        // unwinds – the entry is then left: its job's result is no pipeline to release)
        let (open, gate) = std::sync::mpsc::channel::<()>();
        let job: pso_async::Job = Box::new(move || {
            let _ = gate.recv_timeout(std::time::Duration::from_secs(3));
            built
        });
        pso_async::submit_program(s, true, job, true, key, pso_async::Program { hash: 0x7B00_3BBB, kind: b'C', dxil: 1 << 20, key, ..Default::default() });
        reset(list, 0x7B00_3100, s);
        let t = std::time::Instant::now();
        unsafe { execute_indirect(list, 0x7B00_30F0, 1, 0, 0, 0, 0) };
        let waited = t.elapsed();
        assert!(waited < std::time::Duration::from_millis(500), "a late pipeline was waited for: {waited:?}");
        assert_eq!(fake.count(59), 0, "a late stand-in's ExecuteIndirect must not reach the PC");
        assert_eq!(take_last_unbuilt(), Some((s, U_INDIRECT_COMPUTE, Unbuilt::Late)));
        assert_eq!(pso_async::take_last_skip(), Some(s), "a stand-in's skip is told to pso_async");
        assert!(pso_async::is_pending(s), "still being built");
        drop(open);
        let t = std::time::Instant::now();
        while pso_async::is_pending(s) {
            assert!(t.elapsed() < std::time::Duration::from_secs(10), "its build did not end");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        unsafe { execute_indirect(list, 0x7B00_30F0, 1, 0, 0, 0, 0) };
        assert_eq!(fake.count(59), 1, "built: its real pipeline (here not a translated one) goes to the PC");
        assert_eq!(take_last_unbuilt(), None);
        forget(list);
        let _ = pso_async::released(s);
    }

    /// The adapter's device (None: the test says SKIPPED) and a DEFAULT buffer of `bytes` on it:
    /// title memory outside unified memory as `indirect::classify` sees it (`Own`).
    unsafe fn device_and_own_buffer(bytes: u64) -> Option<(ID3D12Device, ID3D12Resource)> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return None;
        }
        let dev = dev.unwrap();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut own: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut own)
            .expect("a DEFAULT buffer");
        Some((dev, own.unwrap()))
    }

    /// `XCL_INDIRECT_OWN=skip`: an ExecuteIndirect of a translated pipeline – draws or compute – with
    /// its arguments outside unified memory is not recorded (nothing on the PC list, counted as
    /// skipped for the lever); without the lever never so.
    #[test]
    fn xcl_indirect_own_skip_keeps_arguments_outside_unified_memory_off_the_gpu() {
        use super::super::stall::Args;
        unsafe {
            let Some((_dev, own)) = device_and_own_buffer(256) else { return };
            let fake = Fake::new(0);
            let list = fake.ptr();
            let (draws, computes) = (0x7B00_4001usize, 0x7B00_4002usize);
            real::register_translated_graphics_for_test(draws);
            real::register_translated_compute_for_test(computes);
            for (pso, gfx) in [(draws, true), (computes, false)] {
                reset(list, 0x7B00_4100, pso);
                let (calls, rs_calls, before) = (fake.count(59), fake.count(30), counts_snapshot());
                // (an unregistered signature: no repacker, no check)
                execute_indirect(list, 0x7B00_40F0, 1, own.as_raw() as usize, 0, 0, 0);
                let after = counts_snapshot();
                let census = indirect::take_last_census();
                if indirect::own_skip() {
                    assert_eq!(census, indirect::census_on().then_some((gfx, Args::Own, indirect::Fate::SkippedOwn)), "gfx {gfx}");
                    assert_eq!((fake.count(59) - calls, fake.count(30) - rs_calls), (0, 0), "gfx {gfx}: not recorded");
                    let skipped = if gfx { DRAWS_SKIPPED } else { DISPATCHES_SKIPPED };
                    assert_eq!(after[skipped] - before[skipped], 1, "gfx {gfx}: counted as skipped");
                } else if let Some(c) = census {
                    // (`bind_abi` fails in a test process: unified memory is not open on the GPU)
                    assert!(matches!(c, (g, Args::Own, indirect::Fate::AsIs | indirect::Fate::Failed) if g == gfx), "gfx {gfx}: {c:?}");
                }
            }
            forget(list);
            real::forget_pso_for_test(draws);
            real::forget_pso_for_test(computes);
        }
    }

    /// Indirect draws are counted by where their arguments are past the 32 `[indirect]` lines (the
    /// census classifies every one), and those whose signature the check does not read are counted
    /// as such; with XCL_INDIRECT_CENSUS=0 neither count moves.
    #[test]
    fn indirect_draws_are_counted_by_place_past_the_log_cap() {
        use super::super::stall::Args;
        unsafe {
            let Some((_dev, own)) = device_and_own_buffer(256) else { return };
            let fake = Fake::new(0);
            let list = fake.ptr();
            let psos: Vec<usize> = (0..40).map(|k| 0x7B00_5000 + 0x10 * k).collect();
            for &p in &psos {
                real::register_translated_graphics_for_test(p);
            }
            let counted = || (indirect::census_of(true, Args::Own), indirect::census_snapshot().unread);
            let (own_before, unread_before) = counted();
            for &p in &psos {
                reset(list, 0x7B00_5F00, p);
                // (an unregistered signature: one the check does not read)
                execute_indirect(list, 0x7B00_5FF0, 1, own.as_raw() as usize, 0, 0, 0);
            }
            let (own_after, unread_after) = counted();
            if indirect::census_on() {
                assert!(own_after - own_before >= 40, "40 draws outside unified memory counted: {}", own_after - own_before);
                if indirect::draw_check_on() && !indirect::own_skip() {
                    assert!(unread_after - unread_before >= 40, "40 draws with a signature the check does not read: {}", unread_after - unread_before);
                }
            } else {
                assert_eq!((own_after, unread_after), (own_before, unread_before), "XCL_INDIRECT_CENSUS=0: nothing counted");
            }
            forget(list);
            for p in psos {
                real::forget_pso_for_test(p);
            }
        }
    }

    /// The sequence run 65 records for a translated draw's ExecuteIndirect with its arguments
    /// outside unified memory: XCL's check (a compute pass) first, then the draw's own root
    /// signature, root UAVs and pipeline, then the ExecuteIndirect of XCL's checked commands with
    /// XCL's signature, and list_x's key back on the title's pipeline; an indexed draw's check knows
    /// the indices bound; a bundle's is not checked (barriers are not allowed there).
    #[test]
    fn a_checked_indirect_draw_records_the_check_then_the_draws_own_state() {
        use super::super::stall::Args;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT;
        if !crate::util::mac_host() {
            return;
        }
        unsafe {
            let Some((dev, own)) = device_and_own_buffer(256) else { return };
            if crate::gpu::recomp::dxc::create_instance().is_none() {
                return crate::gpu::recomp::runner::skip_test("no DXC");
            }
            let fake = Fake::new(dev.as_raw() as usize);
            let list = fake.ptr();
            let (pso, rs, allocator) = (0x7B00_7001usize, 0x7B00_70F5usize, 0x7B00_7100usize);
            let (sig, sig_indexed) = (0x7B00_70A0usize, 0x7B00_70A1usize);
            let own_raw = own.as_raw() as usize;
            real::register_translated_graphics_for_test(pso);
            real::set_pso_root_signature_for_test(pso, rs);
            // (open windows, which only XCL's device creation opens)
            let _windows = real::window_vas_for_test(vec![0x7B00_7000_0000; 4]);
            reset(list, allocator, pso);
            indirect::note_plain_draw(sig, 16, false);
            indirect::note_plain_draw(sig_indexed, 20, true);
            // list_x's key moved off the title's pipeline, as XCL's own SetPipelineState calls move it
            list_x::on_set_pipeline_state(list, 0x7B00_70EE);
            let checks = indirect::draw_check_on();
            let census = |fate: indirect::Fate| indirect::census_on().then_some((true, Args::Own, fate));

            // 1. a DRAW
            execute_indirect(list, sig, 1, own_raw, 0, 0, 0);
            let calls = std::mem::take(&mut *fake.list.calls.lock().unwrap());
            let ei = calls.iter().position(|c| c.0 == 59).expect("an ExecuteIndirect");
            let (got_sig, max, got_args, _, count, _) = *fake.list.indirect.lock().unwrap().last().unwrap();
            if checks {
                let dispatch = calls.iter().position(|c| c.0 == 14).expect("the check's Dispatch");
                assert!(calls[dispatch..ei].iter().any(|c| c.0 == 30 && c.1 == rs as u64), "the draw's root signature after the check: {calls:x?}");
                let last_pso = calls[..ei].iter().rev().find(|c| c.0 == 25).map(|c| c.1 as usize);
                assert_eq!(last_pso, Some(pso), "the draw's pipeline the last one set before its ExecuteIndirect");
                assert!(got_sig != sig && got_args != own_raw, "XCL's signature and checked commands, not the title's");
                assert_eq!((max, count), (1, 0), "max 1, no count buffer");
                assert_eq!(indirect::take_last_census(), census(indirect::Fate::Checked));
                assert_eq!(list_x::bound_pso_for_test(list), pso, "list_x's key back on the title's pipeline");
            } else {
                assert!(!calls.iter().any(|c| c.0 == 14), "XCL_INDIRECT_SANITIZE_DRAWS=0: no check");
                assert_eq!((got_sig, got_args), (sig, own_raw), "the title's signature and arguments");
                assert_eq!(indirect::take_last_census(), census(indirect::Fate::AsIs));
            }
            // counted for its list as recorded: it runs with each submission of the list
            if super::super::stall::indirect_on() {
                assert_eq!(super::super::stall::ledger_indirect_for_test(list)[1][Args::Own.index()], 1, "the draw counted for its list, by where its arguments are");
            }

            // 2. a DRAW_INDEXED with 32 indices bound (an address reserved, never committed: not
            // readable, so never mirrored into unified memory)
            let reserved = windows_sys::Win32::System::Memory::VirtualAlloc(std::ptr::null(), 0x1_0000, windows_sys::Win32::System::Memory::MEM_RESERVE, windows_sys::Win32::System::Memory::PAGE_NOACCESS);
            assert!(!reserved.is_null(), "reserve the index buffer's address");
            let view = D3D12_INDEX_BUFFER_VIEW { BufferLocation: reserved as u64, SizeInBytes: 64, Format: DXGI_FORMAT_R16_UINT };
            list_x::ia_set_index_buffer_x(list, &view);
            fake.list.constants.lock().unwrap().clear();
            execute_indirect(list, sig_indexed, 1, own_raw, 0, 0, 0);
            if checks {
                let words = fake.list.constants.lock().unwrap().last().cloned().expect("the check's root constants");
                assert_eq!(words.len(), 8);
                assert_eq!(words[6], if indirect::draw_indices_on() { 32 } else { u32::MAX }, "the indices the check bounds the range by");
                assert_eq!(indirect::take_last_census(), census(indirect::Fate::Checked));
            }

            // 3. a bundle: no check, the title's signature and arguments
            fake.list.ty.store(D3D12_COMMAND_LIST_TYPE_BUNDLE.0, Ordering::Relaxed);
            fake.list.calls.lock().unwrap().clear();
            execute_indirect(list, sig, 1, own_raw, 0, 0, 0);
            assert_eq!(fake.count(14), 0, "no check in a bundle");
            let (got_sig, _, got_args, ..) = *fake.list.indirect.lock().unwrap().last().unwrap();
            assert_eq!((got_sig, got_args), (sig, own_raw), "a bundle's: the title's signature and arguments");
            assert_eq!(indirect::take_last_census(), census(indirect::Fate::AsIs));

            real::forget_pso_for_test(pso);
            indirect::forget(sig);
            indirect::forget(sig_indexed);
            // (XCL's checked commands were never run: the chunk is still in its UAV state)
            indirect::allocator_reset(allocator);
            forget(list);
            console_list::allocator_reset(allocator as *mut c_void);
            list_x::on_release(list as usize);
            windows_sys::Win32::System::Memory::VirtualFree(reserved, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
        }
    }

    /// A draw ExecuteIndirect that records nothing (here: an unsupported root-changing signature)
    /// is not counted for its list – only what entered a list runs with its submissions.
    #[test]
    fn a_failed_draw_execute_indirect_is_not_counted_for_its_list() {
        let fake = Fake::new(0);
        let list = fake.ptr();
        let (pso, sig) = (0x7D0D_5000usize, 0x7D0D_50F0usize);
        real::register_translated_graphics_for_test(pso);
        indirect::register(sig, 0, &[]);
        note_root_changing_signature(sig);
        reset(list, 0x7D0D_5100, pso);
        // (a Mac: an Err in the tail; elsewhere the root-changing skip)
        unsafe { execute_indirect(list, sig, 1, 0, 0, 0, 0) };
        assert_eq!(fake.count(59), 0, "nothing reached the PC");
        assert_eq!(super::super::stall::ledger_indirect_for_test(list), [[0; 4]; 2], "a draw ExecuteIndirect not recorded is not counted for its list");
        forget(list);
        indirect::forget(sig);
        real::forget_pso_for_test(pso);
    }

    /// A root signature of 3 parameters: 4 constants, a root UAV and a descriptor table (RTS0 v2).
    fn three_param_blob() -> Vec<u8> {
        let words: [u32; 18] = [
            2, 3, 24, 0, 0, 0, // version 2, 3 parameters at 24, no static samplers
            1, 0, 60, // constants, their payload at 60
            4, 0, 0, // a root UAV
            0, 0, 0, // a descriptor table
            0, 0, 4, // register 0, space 0, 4 values
        ];
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// A program XCL_SKIP_CS skips has its root views logged at its first 2 skips, as run 65 reads
    /// them (`skip_roots`): the call (Dispatch, DispatchX with its flags, ExecuteIndirect), the list,
    /// its threads and root parameters; its constants; its root descriptor and its table's slots,
    /// each with where its memory is and who wrote it – an empty V# of XCL's with the memory it
    /// would have named –, the CPU's bytes outside unified memory; every line under 480 bytes
    /// starting with the program's hash. Nothing reaches the PC. XCL_SKIP_CS_ROOTS=0: no line.
    #[test]
    fn a_skipped_program_logs_the_root_views_it_names() {
        use super::super::{console_heap, skip_roots, stall};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        let _census = super::super::outside::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(u) = crate::gpu::uma::get() else { return };
        let fake = Fake::new(0);
        let list = fake.ptr();
        let (pso, pso2, rs) = (0x7F0F_1001usize, 0x7F0F_1002usize, 0x7F0F_10F5usize);
        let (hash, hash2) = (0x7F0F_0000_0000_1001u64, 0x7F0F_0000_0000_1002u64);
        let _skip = stall::skip_for_test(&[hash, hash2]);
        let _roots = skip_roots::budget_for_test(&[hash, hash2], 2, 16);
        for (p, h) in [(pso, hash), (pso2, hash2)] {
            real::register_translated_compute_for_test(p);
            real::register_console_cs_for_test(p, h, 64);
        }
        console_list::note_root_signature(rs, &three_param_blob());
        // GPU-visible title memory outside unified memory, committed: 0x2a 1 1 0 at +0x100
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(mem, 0);
        crate::hle::kernelx::note_plain_gpu_for_test(mem, 0x1_0000);
        for (k, v) in [0x2au32, 1, 1, 0].into_iter().enumerate() {
            unsafe { ((mem + 0x100) as *mut u32).add(k).write(v) };
        }
        // a heap of XCL's: slot 0 XCL's empty V# of that memory, slot 1 the title's own V# of it,
        // the rest zeros
        let obj = 0x7F0F_1E00usize;
        assert!(console_heap::register(obj, 8, 0x7F0F_2000, 0, 32, false, false, true));
        let v = console_heap::start(obj).unwrap() as usize;
        unsafe { std::ptr::write_bytes(v as *mut u8, 0, 8 * 32) };
        console_heap::write_view(&console_heap::slot(v as u64).unwrap(), &[0; 4], "buffer SRV", || Some((mem + 0x100, 4096)));
        let title_v = crate::gpu::desc::buffer_words((mem + 0x200) as u64, 0, 64, 22);
        unsafe { std::ptr::copy_nonoverlapping(title_v.as_ptr(), (v + 32) as *mut u32, 4) };
        let bind_roots = |pso: usize| unsafe {
            reset(list, 0x7F0F_1100, pso);
            set_compute_root_signature(list, rs as *mut c_void);
            let consts = [1u32, 2, 3, 4];
            set_compute_root_constants(list, 0, 4, consts.as_ptr(), 0);
            set_compute_root_descriptor(list, 1, (mem + 0x100) as u64);
            set_compute_root_table(list, 2, v as u64);
        };
        bind_roots(pso);
        let before = counts_snapshot();
        unsafe { dispatch(list, 3, 2, 1) };
        let first = skip_roots::take_lines_for_test();
        unsafe { dispatch_x(list, 4, 1, 1, 0x20) };
        let second = skip_roots::take_lines_for_test();
        unsafe { dispatch(list, 1, 1, 1) };
        let third = skip_roots::take_lines_for_test();
        bind_roots(pso2);
        unsafe { execute_indirect(list, 0x7F0F_10A0, 1, 0, 0, 0, 0) };
        let indirect = skip_roots::take_lines_for_test();
        let after = counts_snapshot();
        for slot in [14, 25, 29, 41, 59] {
            assert_eq!(fake.count(slot), 0, "PC slot {slot}: a skipped program records nothing");
        }
        assert_eq!(after[DISPATCHES_SKIPPED] - before[DISPATCHES_SKIPPED], 4);
        forget(list);
        console_heap::unregister(obj);
        crate::hle::kernelx::forget_plain_gpu_for_test(mem);
        unsafe { VirtualFree(mem as *mut c_void, 0, MEM_RELEASE) };
        real::forget_pso_for_test(pso);
        real::forget_pso_for_test(pso2);
        // (XCL_SKIP_CS_ROOTS as this process was started with: 0 turns the root views off)
        let roots_off = std::env::var("XCL_SKIP_CS_ROOTS").is_ok_and(|v| v.trim() == "0");
        assert_eq!(skip_roots::switch_for_test(), !roots_off, "XCL_SKIP_CS_ROOTS=0: off, else on");
        if !skip_roots::switch_for_test() {
            assert_eq!((first, second, third, indirect), (vec![], vec![], vec![], vec![]), "XCL_SKIP_CS_ROOTS=0: no line");
            return;
        }
        let prefix = format!("D3D12.X: XCL_SKIP_CS: {hash:016x} ");
        for l in first.iter().chain(&second).chain(&third) {
            assert!(l.starts_with(&prefix) && l.len() < 480, "{} bytes: {l}", l.len());
        }
        let all = first.join("\n");
        let plain = format!("outside unified memory: in GPU-visible title memory at {mem:#x} of 64 KB (a test, flags 0x0, protection 0x0)");
        // (memory below 4 GiB: what translated programs read there – `skip_roots::low_note`)
        let low = if mem < 1 << 32 { "below 4 GiB: translated programs read window 0's bytes there and write nowhere; " } else { "" };
        let t = v - u.base();
        for want in [
            format!("{prefix}root views at its skip #1 (#1 logged in the process): Dispatch 3×2×1 on list {:#x}, 64 threads; 3 root parameters (1 constants, 1 root descriptors, 1 tables)", list as usize),
            format!("{prefix}p0: 4 constants [0x1, 0x2, 0x3, 0x4]"),
            format!("{prefix}p1: root descriptor {:#x}: {plain}; the title's (its root argument); {low}on the CPU: 0000002a 00000001 00000001 00000000 (dwords)", mem + 0x100),
            format!("{prefix}p2: table {t:#x}: slots of heap {obj:#x} from #0 (XCL's memory, shader visible); empty, no view of XCL's made there (zeros of the title's, or its copy of an empty V#): [2, 3, 4, 5, 6, 7]"),
            format!(
                "{prefix}p2[0]: empty V# (XCL's buffer SRV named {:#x}, 4096 bytes, or a copy of an empty V# over it: the same bytes); {plain}; XCL's buffer SRV or a copy of an empty V# over it (the same bytes); {low}on the CPU: 0000002a 00000001 00000001 00000000 (dwords)",
                mem + 0x100
            ),
            format!("{prefix}p2[1]: V# {:#x}, 64 bytes (stride 0, 64 records, format 22); {plain}; the title's bytes (no view of XCL's made in this slot: its own descriptor or a copy); {low}on the CPU: 00000000 00000000 00000000 00000000 (dwords)", mem + 0x200),
        ] {
            assert!(first.contains(&want), "missing:\n{want}\nin:\n{all}");
        }
        assert_eq!(first.len(), 6, "{all}");
        assert!(second[0].starts_with(&format!("{prefix}root views at its skip #2 (#2 logged in the process): DispatchX 4×1×1 (flags 0x20) on list ")), "{second:?}");
        assert_eq!(&second[1..], &first[1..], "the same views at its second skip");
        assert_eq!(third, Vec::<String>::new(), "a program's third skip: no line");
        assert!(
            indirect[0].starts_with(&format!("D3D12.X: XCL_SKIP_CS: {hash2:016x} root views at its skip #1 (#3 logged in the process): ExecuteIndirect of up to 1 command(s) with signature 0x7f0f10a0: arguments unknown on list ")),
            "{indirect:?}"
        );
        assert_eq!(indirect.len(), 6, "{indirect:?}");
    }

    /// A program XCL_SKIP_CS lists whose stand-in is not built – late at its bind (a Dispatch), or
    /// failed (an ExecuteIndirect) – has its root views logged at its skip all the same, the head
    /// saying its work is skipped as unbuilt; the work stays skipped, nothing reaches the PC (F-6).
    /// Pipelines and hashes 0x7A0C_90xx.
    #[test]
    fn a_listed_program_not_built_yet_logs_its_root_views_at_its_skip() {
        use super::super::{skip_roots, stall};
        let fake = Fake::new(0);
        let list = fake.ptr();
        let (late, failed) = (0x7A0C_9001usize, 0x7A0C_9002usize);
        let (h_late, h_failed) = (0x7A0C_0000_0000_9001u64, 0x7A0C_0000_0000_9002u64);
        let _skip = stall::skip_for_test(&[h_late, h_failed]);
        let _roots = skip_roots::budget_for_test(&[h_late, h_failed], 2, 16);
        let prog = |h: u64| pso_async::Program { hash: h, kind: b'C', dxil: 16 << 10, ..Default::default() };
        // late: a lazy one past its wait, never sent (its job never runs); failed: refused when made
        pso_async::submit_program(late, true, Box::new(|| 0), true, 0, prog(h_late));
        pso_async::make_late_for_test(late);
        pso_async::submit_refused(failed, true, 0, prog(h_failed));
        reset(list, 0x7A0C_9100, late);
        unsafe { dispatch(list, 3, 2, 1) };
        let dispatched = skip_roots::take_lines_for_test();
        let skipped_late = take_last_unbuilt();
        reset(list, 0x7A0C_9100, failed);
        unsafe { execute_indirect(list, 0x7A0C_90A0, 1, 0, 0, 0, 0) };
        let indirect = skip_roots::take_lines_for_test();
        let skipped_failed = take_last_unbuilt();
        let pc = (fake.count(14), fake.count(59));
        forget(list);
        let _ = pso_async::released(late);
        let _ = pso_async::released(failed);
        assert_eq!(pc, (0, 0), "work of a pipeline not built never reaches the PC");
        assert_eq!(skipped_late, Some((late, U_DISPATCH, Unbuilt::Late)), "the Dispatch skipped as unbuilt");
        assert_eq!(skipped_failed, Some((failed, U_INDIRECT_COMPUTE, Unbuilt::Failed)), "the ExecuteIndirect skipped as unbuilt");
        if !skip_roots::switch_for_test() {
            assert_eq!((dispatched, indirect), (vec![], vec![]), "XCL_SKIP_CS_ROOTS=0: no line");
            return;
        }
        let head = format!(
            "D3D12.X: XCL_SKIP_CS: {h_late:016x} root views at its skip #1 (#1 logged in the process): Dispatch 3×2×1 on list {:#x}, its pipeline not built yet – its work skipped as unbuilt ({})",
            list as usize,
            Unbuilt::Late.describe()
        );
        assert!(dispatched.first().is_some_and(|l| l.starts_with(&head)), "missing:\n{head}\nin:\n{dispatched:?}");
        let head = format!("D3D12.X: XCL_SKIP_CS: {h_failed:016x} root views at its skip #1 (#2 logged in the process): ExecuteIndirect of up to 1 command(s) with signature 0x7a0c90a0: arguments unknown on list {:#x}, its pipeline not built yet", list as usize);
        assert!(indirect.first().is_some_and(|l| l.starts_with(&head) && l.contains(Unbuilt::Failed.describe())), "missing:\n{head}\nin:\n{indirect:?}");
    }

    /// The world's first frame (`XCL_FRAME_DUMP_WORLD`) is marked by the first skipped dispatch of a
    /// program XCL_SKIP_CS lists – one not built yet (`skipped_unbuilt_roots`, with no root views to
    /// log) or a built one (`skip_cs`) –, the first kept; the title's DeserializePipelineStateX before
    /// it (GTA VI's first: ~4.6 s into its loading) and the skip of a program not listed are no
    /// mark. Nothing reaches the PC. On a world mark of this thread's own. Pipelines and hashes
    /// 0x7A1E_70xx.
    #[test]
    fn the_first_skip_of_a_listed_program_marks_the_worlds_first_frame() {
        use super::super::{device_x, present, stall};
        let fake = Fake::new(0);
        let list = fake.ptr();
        let (late, other, built) = (0x7A1E_7001usize, 0x7A1E_7003usize, 0x7A1E_7002usize);
        let (h_late, h_other, h_built) = (0x7A1E_0000_0000_7001u64, 0x7A1E_0000_0000_7003u64, 0x7A1E_0000_0000_7002u64);
        let _skip = stall::skip_for_test(&[h_late, h_built]);
        let prog = |h: u64| pso_async::Program { hash: h, kind: b'C', dxil: 16 << 10, ..Default::default() };
        // not built yet: lazy ones past their wait, never sent (their jobs never run)
        for (p, h) in [(late, h_late), (other, h_other)] {
            pso_async::submit_program(p, true, Box::new(|| 0), true, 0, prog(h));
            pso_async::make_late_for_test(p);
        }
        real::register_translated_compute_for_test(built);
        real::register_console_cs_for_test(built, h_built, 64);
        let dispatch_of = |pso: usize| unsafe {
            reset(list, 0x7A1E_7100, pso);
            dispatch(list, 2, 1, 1);
        };
        // a Deserialize call and the skip of a program not listed first: no mark; then the one not
        // built yet, then a built one
        let world = present::world_mark_for_test();
        let mut out = std::ptr::null_mut();
        let _ = unsafe { device_x::deserialize_pso_x(std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), &mut out) };
        dispatch_of(other);
        let before_any = (present::test_world_mark(), present::world_mark_open());
        let p0 = present::presents();
        dispatch_of(late);
        let p1 = present::presents();
        let by_late = present::test_world_mark();
        dispatch_of(built);
        let kept = (present::test_world_mark(), present::world_mark_open());
        drop(world);
        // a built one's skip first
        let world = present::world_mark_for_test();
        dispatch_of(built);
        dispatch_of(late);
        let by_built = present::test_world_mark();
        drop(world);
        let skipped_late = take_last_unbuilt();
        let pc = (fake.count(14), fake.count(25));
        forget(list);
        let _ = pso_async::released(late);
        let _ = pso_async::released(other);
        real::forget_pso_for_test(built);
        assert_eq!(before_any, (None, true), "a DeserializePipelineStateX call and the skip of a program not listed are no mark");
        let (at, hash) = by_late.expect("the skip of a listed program not built yet marks the world");
        assert!(hash == h_late && at >= p0 && at <= p1, "{by_late:?} ({p0}-{p1})");
        assert_eq!(kept, (by_late, false), "a later skip leaves the first mark");
        assert_eq!(by_built.map(|m| m.1), Some(h_built), "a built one's skip (skip_cs) marks it");
        assert_eq!(skipped_late, Some((late, U_DISPATCH, Unbuilt::Late)), "the one not built yet skipped as unbuilt, as before");
        assert_eq!(pc, (0, 0), "nothing reaches the PC");
    }

    /// DispatchX's flags are named once per value – never 0, 16 values at most – with the program
    /// and the counts as given (`D3D12.X: DispatchX flags …: not applied`); the DispatchX goes on as
    /// a Dispatch of those counts.
    #[test]
    fn dispatch_x_flags_are_named_once_per_value_and_never_for_zero() {
        let seen = FirstValues::new();
        assert!(!seen.first(0), "0: no flags");
        assert!(seen.first(0x20));
        assert!(!seen.first(0x20), "once per value");
        assert!(seen.first(0x40));
        for v in 1..=14u32 {
            assert!(seen.first(0x1000 + v), "{v}");
        }
        assert!(!seen.first(0x2000), "16 values at most");
        assert!(!seen.first(0x40));
        assert_eq!(dispatch_x_flags_line(0x20, 0x71f4_ac8a_d5eb_a33c, [64, 1, 1]), "D3D12.X: DispatchX flags 0x20 (71f4ac8ad5eba33c, counts 64×1×1): not applied");
        // through DispatchX (#78): once per value, the counts as given; each DispatchX a Dispatch
        let fake = Fake::new(0);
        let list = fake.ptr();
        let (pso, hash) = (0x7F0F_6001usize, 0x7F0F_0000_0000_6001u64);
        // (skipped: a test process has no unified memory open on the GPU to bind)
        let _skip = super::super::stall::skip_for_test(&[hash]);
        real::register_translated_compute_for_test(pso);
        real::register_console_cs_for_test(pso, hash, 64);
        reset(list, 0x7F0F_6100, pso);
        // (a value no other test gives)
        let flags = 0x7F0F_0020;
        let before = counts_snapshot();
        unsafe {
            list_x::dispatch_x(list, 5, 6, 7, flags);
            list_x::dispatch_x(list, 8, 9, 10, flags);
            list_x::dispatch_x(list, 1, 1, 1, 0);
        }
        let lines = FLAGS_LINES.with(|l| std::mem::take(&mut *l.borrow_mut()));
        let after = counts_snapshot();
        forget(list);
        real::forget_pso_for_test(pso);
        assert_eq!(lines, vec![dispatch_x_flags_line(flags, hash, [5, 6, 7])]);
        assert_eq!(after[DISPATCHES_SKIPPED] - before[DISPATCHES_SKIPPED], 3, "each DispatchX went on as a Dispatch");
        assert_eq!(fake.count(14), 0);
    }

    /// The `ExecuteIndirect recorded so far` line, as run 65's tools read it: each kind, place and
    /// fate in its place, the draws checked in the last 2 s, the work skipped for pipelines not built.
    #[test]
    fn the_indirect_line_names_each_kind_place_and_fate() {
        use super::super::stall::Args;
        use indirect::Fate;
        let (window, own, unknown) = (Args::Window(0).index(), Args::Own.index(), Args::Unknown.index());
        let mut c = indirect::CensusSnapshot::default();
        c.n[0][window][Fate::Checked as usize] = 8;
        c.n[0][own][Fate::Checked as usize] = 113;
        c.counted[0] = [2, 1];
        c.n[1][window][Fate::AsIs as usize] = 6;
        c.n[1][own][Fate::Checked as usize] = 20;
        c.n[1][own][Fate::AsIs as usize] = 3;
        c.n[1][own][Fate::Failed as usize] = 3;
        c.n[1][unknown][Fate::Failed as usize] = 1;
        c.unread = 4;
        assert_eq!(
            indirect_line_text(&c.text(7), &[5, 3, 0, 0, 40]),
            "ExecuteIndirect recorded so far: compute 121 (unified memory 8, upload 0, outside unified memory 113, unknown 0; checked 121, as they were 0, skipped for XCL_INDIRECT_OWN 0, not recorded 0; 2 with a count buffer, 1 of those outside unified memory), draws 33 (unified memory 6, upload 0, outside unified memory 26, unknown 1; checked 20, as they were 9, skipped for XCL_INDIRECT_OWN 0, not recorded 4; 0 with a count buffer, 0 of those outside unified memory; 4 with a signature the check does not read), 7 draws checked in the last 2 s; work skipped for a pipeline not built: 5 Dispatch, 3 compute and 0 draw ExecuteIndirect, 0 DispatchMesh, 40 draws"
        );
    }

    #[test]
    fn create_list_reset_and_clear_state_track_initial_pso_on_d3d12() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;

        if console_list::enabled() {
            return;
        }
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.expect("D3D12 device");
            real::adopt(dev.as_raw(), real::Kind::Device);

            // Build two real PC compute PSOs from the inbox dummy CS bytecode.
            let mut ser = None;
            D3D12SerializeRootSignature(&D3D12_ROOT_SIGNATURE_DESC::default(), D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None).expect("serialize RS");
            let ser = ser.unwrap();
            let rs: ID3D12RootSignature = dev
                .CreateRootSignature(0, std::slice::from_raw_parts(ser.GetBufferPointer() as *const u8, ser.GetBufferSize()))
                .expect("CreateRootSignature");
            let cs = real::dummy_cs_bytecode();
            let make_pso = || -> ID3D12PipelineState {
                let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() },
                    ..Default::default()
                };
                let pso = dev.CreateComputePipelineState(&desc).expect("CreateComputePipelineState");
                std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
                pso
            };
            let pso1 = make_pso();
            let pso2 = make_pso();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");

            // Stand-in synthetic key backed by real `pso1` in pso_async: CreateCommandList must
            // resolve it via resolve_for_bind for PC D3D12 while tracking `standin` in `bind`.
            let standin = 0x7300_0001usize;
            let pso1_raw = pso1.as_raw() as usize;
            pso_async::submit(standin, true, Box::new(move || pso1_raw));
            assert_eq!(pso_async::resolve_wait(standin), pso1_raw);

            let mut raw_list: *mut c_void = std::ptr::null_mut();
            let iid = windows_sys::core::GUID::from_u128(0x5b160d0f_ac1b_4185_8ba8_b3ae42a5a455);
            let hr = device_x::create_command_list_pc(
                dev.as_raw(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT.0 as u32,
                alloc.as_raw() as usize,
                standin,
                &iid,
                &mut raw_list,
            );
            assert!(hr >= 0 && !raw_list.is_null(), "create_command_list_pc failed: {hr:#x}");
            let backing = title_list::backing(raw_list).expect("wrapped in title_list");
            assert_eq!(tracked_pso(backing), standin, "CreateCommandList must seed bind::State.pso");

            // ClearState(pso2) updates bind::State.pso to pso2 and clears root args.
            let rs_key = 0x7300_0010usize;
            console_list::note_root_signature(rs_key, &test_rts0_blob());
            set_compute_root_signature(backing, rs_key as *mut c_void);
            set_compute_root_constant(backing, 0, 0xABCD, 0);
            let cl = ID3D12GraphicsCommandList::from_raw_borrowed(&backing).unwrap();
            cl.ClearState(&pso2);
            assert_eq!(tracked_pso(backing), pso2.as_raw() as usize, "ClearState must update bind::State.pso");
            with(backing, |s| assert!(s.layout.is_none() && s.args.is_empty()));

            // ClearState(None) clears bind::State.pso to 0.
            cl.ClearState(None);
            assert_eq!(tracked_pso(backing), 0, "ClearState(None) must clear bind::State.pso");

            // Close + reset_x(alloc, pso2) updates bind::State.pso to pso2 and clears root args.
            set_graphics_root_signature(backing, rs_key as *mut c_void);
            set_graphics_root_constant(backing, 0, 0x1111, 0);
            cl.Close().expect("Close");
            let hr = list_x::reset_x(backing, alloc.as_raw() as usize, pso2.as_raw() as usize);
            assert!(hr >= 0, "reset_x failed: {hr:#x}");
            assert_eq!(tracked_pso(backing), pso2.as_raw() as usize, "Reset must update bind::State.pso");
            with(backing, |s| assert!(s.layout_gfx.is_none() && s.args_gfx.is_empty()));

            // Release the wrapped title list cleanly (calls bind::forget + list_x::on_release).
            let release_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(raw_list as *const *const usize)).add(2));
            assert_eq!(release_fn(raw_list), 0);
            let _ = pso_async::released(standin);
        }
    }

    #[test]
    fn dispatch_mesh_tracking_clears_on_release() {
        let sig = 0xbeef_cafe;
        note_dispatch_mesh_signature(sig, 32);
        assert_eq!(dispatch_mesh_stride(sig), Some(32));
        forget_mac_signatures(sig);
        assert_eq!(dispatch_mesh_stride(sig), None);
    }

    #[test]
    fn mesh_group_budget_rejects_overflow_and_oversized_records() {
        assert_eq!(mesh_group_budget(256, 8, 1), Some(8));
        assert_eq!(mesh_group_budget(256, 0, 1), None);
        assert_eq!(mesh_group_budget(256, 8, 0), None);
        assert_eq!(mesh_group_budget(MESH_RECORD_CAP, 1, 2), Some(MESH_GROUP_LIMIT / 2));
        assert_eq!(checked_mesh_groups(2, 2, 2, 8), Some(8));
        assert_eq!(checked_mesh_groups(3, 3, 1, 8), None);
        assert_eq!(checked_mesh_groups(u32::MAX, 2, 1, u32::MAX), None);
    }

    /// Exercise the barrier helper on real lists and confirm that lists without
    /// usable recording state still execute the indirect call.
    #[test]
    fn translated_indirect_calls_wrap_execution_with_argument_barriers() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

        // 1. Untracked command list executes operation directly without emitting barriers
        let untracked = 0x7300_0001usize as *mut c_void;
        let mut executed = false;
        unsafe {
            fresh_indirect_arguments(untracked, || {
                executed = true;
            });
        }
        assert!(executed, "fresh_indirect_arguments must execute op for untracked list");

        // 2. Tracked bundle list type bypasses barriers
        let bundle = 0x7300_0002usize as *mut c_void;
        unsafe { list_x::on_create(bundle, 0x1000, 0, D3D12_COMMAND_LIST_TYPE_BUNDLE); }
        executed = false;
        unsafe {
            fresh_indirect_arguments(bundle, || {
                executed = true;
            });
        }
        assert!(executed, "fresh_indirect_arguments must execute op for bundle");
        list_x::on_release(bundle as usize);

        // A tracked list calls GetDevice through its COM vtable. Use a real list.
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                use windows::Win32::Graphics::Dxgi::*;
                if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() {
                    if let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() {
                        let _ = D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev);
                    }
                }
            }
            let Some(dev) = dev else {
                crate::gpu::recomp::runner::skip_test("no D3D12 device");
                return;
            };
            let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
            let raw = list.as_raw();
            real::adopt(raw, real::Kind::CommandList);
            list_x::on_create(raw, alloc.as_raw() as usize, 0, ty);

            let mut op_ran = false;
            fresh_indirect_arguments(raw, || {
                op_ran = true;
            });
            assert!(op_ran, "wrapped indirect operation must execute");

            // Verify order buffer is created and cached for the device with width 256
            let order_buf = argument_order_buffer(&list);
            assert!(order_buf.is_some(), "argument order buffer must be created for device");
            let b = order_buf.unwrap();
            assert_eq!(b.GetDesc().Width, 256, "argument order buffer width must be 256 bytes");

            // Verify repeated call retrieves the same cached buffer
            let order_buf2 = argument_order_buffer(&list);
            assert_eq!(order_buf2.unwrap().as_raw(), b.as_raw(), "cached order buffer must be reused");

            let close: unsafe extern "system" fn(*mut c_void) -> windows::core::HRESULT =
                std::mem::transmute(real::orig_fn(raw, 9));
            close(raw).ok().unwrap();
        }
    }
}
