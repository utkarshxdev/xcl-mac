//! Repack root-changing indirect draws and dispatches on the GPU. The native signature
//! consumes an ABI io UAV address followed by the draw or dispatch arguments for each item.
//!
//! On a Mac the group counts of a translated compute ExecuteIndirect are checked on the GPU
//! before it runs (`Sanitize`). GPU-driven work computes them on the GPU (GTA VI's VFX heap
//! defragmentation: one program writes (count, 1, 1) for the next, which indexes its records by
//! group), and a producer whose writes do not reach the PC arguments – title memory outside
//! unified memory – leaves whatever that memory held. The likely cause of GTA VI's first world
//! frame keeping a Mac's GPU busy for minutes with no Metal error (run 61): such a count, which
//! D3DMetal ran as it was.
//!
//! A translated draw's ExecuteIndirect with its arguments outside unified memory or in a resource
//! XCL does not know (once work of a pipeline not built was skipped, or with
//! `XCL_INDIRECT_SANITIZE_DRAWS=all`: anywhere) is checked as well (`draw_check`; plain DRAW and
//! DRAW_INDEXED signatures): a vertex or index count, an instance count, a first vertex, index or
//! instance, or an index range that could hang or fault the GPU makes the command draw nothing. Every
//! ExecuteIndirect of a translated pipeline is counted when recorded, by where its arguments are
//! and what became of it (`census`).
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::{console_list::{Layout, Param}, real, stall::Args};
use crate::gpu::recomp::{self, KERNEL_SGPRS};

const IO_BYTES: u32 = 4 * KERNEL_SGPRS as u32;
const THREADS: u32 = 64;
const CONFIG_WORDS: u32 = 14;

/// `XCL_INDIRECT_SANITIZE=0`: a translated compute ExecuteIndirect on a Mac gets the title's
/// arguments as they are (no check of its group counts).
pub(super) fn sanitize_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_INDIRECT_SANITIZE").map_or(true, |v| v.trim() != "0"))
}

/// Groups a checked dispatch command may have (`XCL_INDIRECT_MAX_GROUPS`, default 2^22 – some
/// 30 times a full-screen pass of 8 x 8 tiles at 4K); more, or Y or Z above D3D12's 65 535,
/// and the command runs no group.
pub(super) fn max_groups() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_INDIRECT_MAX_GROUPS").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(1 << 22))
}

/// What the check lets through – `SANITIZE_HLSL` and the repacker test the same on the GPU
/// (this copy is the tests' reference: keep them equal).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn groups_ok(g: [u32; 3], cap: u32) -> bool {
    if g[0] > cap || g[1] > 65_535 || g[2] > 65_535 {
        return false;
    }
    g.contains(&0) || (g[1] <= cap / g[0] && g[2] <= cap / (g[0] * g[1]))
}

/// How translated draws' ExecuteIndirect arguments are checked (`XCL_INDIRECT_SANITIZE_DRAWS`).
/// The check reads plain signatures only – one DRAW or DRAW_INDEXED argument –, never in a bundle
/// (barriers are not allowed there); a root-changing signature (the repacker copies its draws as
/// they are) and one with vertex or index buffer views go as the title gave them in every mode
/// (the census: "as they were", "with a signature the check does not read").
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum DrawCheck {
    /// `0`, or `XCL_INDIRECT_SANITIZE=0`: as the title gave them (0022)
    Off,
    /// unset (the default) or `own`: those outside unified memory or in a resource XCL does not
    /// know – unset, those in unified memory and upload buffers too once work of a pipeline not
    /// built was skipped (`effective_mode`); `own` keeps to the first
    Own,
    /// `all`: wherever they are – unified memory and upload buffers too
    All,
}

/// The mode `XCL_INDIRECT_SANITIZE_DRAWS` says (`value`; None: unset), and whether it becomes `All`
/// once a pipeline's work was skipped (`effective_mode`): the default does, an explicit `own`
/// never – the mode before work could be skipped (0023's first runs) – nor `0` or `all`. Any other
/// value is the default, as before.
fn draw_check_of(value: Option<&str>) -> (DrawCheck, bool) {
    match value.map(str::trim) {
        Some("0") => (DrawCheck::Off, false),
        Some(v) if v.eq_ignore_ascii_case("all") => (DrawCheck::All, false),
        Some(v) if v.eq_ignore_ascii_case("own") => (DrawCheck::Own, false),
        _ => (DrawCheck::Own, true),
    }
}

/// (`XCL_INDIRECT_SANITIZE_DRAWS`, read once) the mode, and whether the default's upgrade applies
fn draw_check_setting() -> (DrawCheck, bool) {
    static M: OnceLock<(DrawCheck, bool)> = OnceLock::new();
    *M.get_or_init(|| {
        if !sanitize_on() {
            return (DrawCheck::Off, false);
        }
        let v = std::env::var("XCL_INDIRECT_SANITIZE_DRAWS").ok();
        let setting = draw_check_of(v.as_deref());
        match setting {
            (DrawCheck::All, _) => crate::xlog_info!(
                "XCL_INDIRECT_SANITIZE_DRAWS=all: translated draws' ExecuteIndirect whose signature is one DRAW or DRAW_INDEXED argument (not in bundles) are checked on the GPU first, in unified memory and upload buffers too; root-changing (repacked) signatures and ones with vertex or index buffer views go as they are (the census: as they were / with a signature the check does not read)"
            ),
            (DrawCheck::Own, false) => crate::xlog_info!(
                "XCL_INDIRECT_SANITIZE_DRAWS=own: translated draws' ExecuteIndirect of one DRAW or DRAW_INDEXED argument (not in bundles) are checked on the GPU only with their arguments outside unified memory or in a resource XCL does not know – also once work of a pipeline not built was skipped"
            ),
            _ => {}
        }
        setting
    })
}

/// The mode `XCL_INDIRECT_SANITIZE_DRAWS` sets (before `effective_mode`).
pub(super) fn draw_check_mode() -> DrawCheck {
    draw_check_setting().0
}

pub(super) fn draw_check_on() -> bool {
    draw_check_mode() != DrawCheck::Off
}

/// The mode a draw is checked in: `Own` – the default – becomes `All` once work of a pipeline not
/// built was skipped (`skipped`: `pso_async::work_skipped`). 0023 skips the work of late, refused,
/// failed and big-lane pipelines as a matter of course, GPU producers among them; a draw whose
/// arguments such a producer writes into unified memory reads what was there before – in a first
/// world frame stale or aliased bytes, an unbounded draw (the hang class before this Mac's kernel
/// panics). `Off` and `All` stay.
pub(super) fn effective_mode(mode: DrawCheck, skipped: bool) -> DrawCheck {
    match (mode, skipped) {
        (DrawCheck::Own, true) => DrawCheck::All,
        (m, _) => m,
    }
}

/// `XCL_INDIRECT_DRAW_INDICES=0`: the check of a DRAW_INDEXED does not compare its index range with
/// the bound index buffer (D3D12 reads an index past it as 0; Metal need not). The caps and the
/// wrap rules stay.
pub(super) fn draw_indices_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_INDIRECT_DRAW_INDICES").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_INDIRECT_MAX_DRAW_COUNT` (default 2^23 − 1, `MAX_DRAW_COUNT`): vertices or indices a checked
/// draw command may draw per instance – a command of 2^23 or more an instance draws nothing.
pub(super) fn max_draw_count() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_INDIRECT_MAX_DRAW_COUNT").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(MAX_DRAW_COUNT))
}

/// The default of `max_draw_count`: 2^23 − 1, cool_fox's empirical cut (a command of 2^23 vertices
/// or indices an instance or more draws nothing) after a window checker found 90 records of 2^24
/// vertices in one list of GTA VI's GPU-written ones – kept by a cap of 2^24, they ask D3DMetal for
/// 1.5 G vertex invocations a list (that checker may have reported larger counts clamped to 2^24;
/// the cut drops both).
pub(super) const MAX_DRAW_COUNT: u32 = (1 << 23) - 1;

/// `XCL_INDIRECT_MAX_DRAW_WORK` (default 2^26, a 4K screen's pixels eight times over): those times
/// its instances. (The check divides, so products of 2^32 or more are dropped whatever this is.)
pub(super) fn max_draw_work() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_INDIRECT_MAX_DRAW_WORK").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(1 << 26))
}

/// What the draw check lets through – `SANITIZE_DRAW_HLSL` tests the same on the GPU (this copy is
/// the tests' reference: keep them equal). `n` vertices or indices an instance, `instances`, `first`
/// the first vertex or index, `first_instance`; `bound` the indices the bound index buffer holds
/// (u32::MAX: not looked at – a DRAW, no index buffer XCL knows, or `XCL_INDIRECT_DRAW_INDICES=0`).
/// A DRAW_INDEXED's base vertex is not looked at.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn draw_ok(n: u32, instances: u32, first: u32, first_instance: u32, cap: u32, work: u32, bound: u32) -> bool {
    n <= cap && instances <= work / n.max(1) && first <= u32::MAX - n && first_instance <= u32::MAX - instances && first + n <= bound
}

/// `XCL_INDIRECT_OWN=skip` (a lever for a test run; default off): an ExecuteIndirect of a translated
/// pipeline whose arguments are in a PC resource of their own – title memory outside unified memory,
/// which neither translated programs nor the title's CPU writes reach – is not recorded. Counted
/// (`census`), and `[indirect]` names the first of each program.
pub(super) fn own_skip() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_INDIRECT_OWN").is_ok_and(|v| v.trim().eq_ignore_ascii_case("skip"));
        if on {
            crate::xlog_warn!("XCL_INDIRECT_OWN=skip: ExecuteIndirect of translated pipelines with their arguments outside unified memory (a PC resource of their own) are not recorded");
        }
        on
    })
}

/// `XCL_INDIRECT_CENSUS=0`: no census (its counts, the `ExecuteIndirect recorded so far` line); a
/// draw's arguments are then looked at only when the draw check or `XCL_INDIRECT_OWN` needs them,
/// or while `[indirect]` still logs draws (0022).
pub(super) fn census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_INDIRECT_CENSUS").map_or(true, |v| v.trim() != "0"))
}

/// Plain dispatch signatures (one DISPATCH argument, no root arguments): signature → stride.
static PLAIN: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

pub(super) fn note_plain_dispatch(sig: usize, stride: u32) {
    if stride >= 12 && stride % 4 == 0 {
        PLAIN.lock().unwrap().get_or_insert_with(HashMap::new).insert(sig, stride);
    }
}

/// The stride of a plain dispatch signature.
pub(super) fn plain_dispatch(sig: usize) -> Option<u32> {
    PLAIN.lock().unwrap().as_ref()?.get(&sig).copied()
}

/// Plain draw signatures (one DRAW or DRAW_INDEXED argument, no root arguments): signature →
/// (stride, indexed).
static PLAIN_DRAW: Mutex<Option<HashMap<usize, (u32, bool)>>> = Mutex::new(None);

pub(super) fn note_plain_draw(sig: usize, stride: u32, indexed: bool) {
    if stride >= if indexed { 20 } else { 16 } && stride % 4 == 0 {
        PLAIN_DRAW.lock().unwrap().get_or_insert_with(HashMap::new).insert(sig, (stride, indexed));
    }
}

/// The stride of a plain draw signature, and whether it draws indexed.
pub(super) fn plain_draw(sig: usize) -> Option<(u32, bool)> {
    PLAIN_DRAW.lock().unwrap().as_ref()?.get(&sig).copied()
}

/// The check of a translated draw's ExecuteIndirect: (stride, command), or None – the check is off,
/// the arguments are where the mode does not look (`Own` before any work was skipped: unified
/// memory, an upload buffer – what the title's GPU work or CPU wrote), or the signature is not one
/// DRAW or DRAW_INDEXED (counted; a root-changing one does not come here: the repacker's). The
/// caller leaves a bundle's unchecked. `indices`: what the bound index buffer holds (asked only for
/// an indexed draw). The mode is the effective one (`effective_mode`); the first draw its upgrade
/// checks is logged.
pub(super) fn draw_check(place: Args, sig: usize, indices: impl FnOnce() -> u32) -> Option<(u32, Command)> {
    let (mode, upgrades) = draw_check_setting();
    let now = if upgrades { effective_mode(mode, super::pso_async::work_skipped()) } else { mode };
    let check = draw_check_in(now, place, sig, indices);
    // (`Own` would have let it go as it was)
    if now != mode && check.is_some() && !matches!(place, Args::Own | Args::Unknown) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            crate::xlog_info!(
                "D3D12.X: work of a pipeline not built was skipped – from now on translated draws' ExecuteIndirect of one DRAW or DRAW_INDEXED argument (not in bundles) are checked on the GPU in unified memory and upload buffers too, as with XCL_INDIRECT_SANITIZE_DRAWS=all (this first one's arguments: {}); XCL_INDIRECT_SANITIZE_DRAWS=own keeps to those outside unified memory or in a resource XCL does not know",
                place.short()
            )
        });
    }
    check
}

fn draw_check_in(mode: DrawCheck, place: Args, sig: usize, indices: impl FnOnce() -> u32) -> Option<(u32, Command)> {
    match mode {
        DrawCheck::Off => return None,
        DrawCheck::Own if !matches!(place, Args::Own | Args::Unknown) => return None,
        _ => {}
    }
    let Some((stride, indexed)) = plain_draw(sig) else {
        note_unread_draw();
        return None;
    };
    Some((stride, if indexed { Command::DrawIndexed { indices: if draw_indices_on() { indices() } else { u32::MAX } } } else { Command::Draw }))
}

/// Where ExecuteIndirect's arguments at console offset `offset` of `resource` are.
pub(super) unsafe fn classify(resource: usize, offset: u64) -> Args {
    if resource == 0 {
        return Args::Unknown;
    }
    if let Some((p, _)) = real::console_buffer(resource) {
        let k = crate::gpu::uma::get().and_then(|u| u.window_of(p.saturating_add(offset as usize)));
        return k.map_or(Args::Unknown, |k| Args::Window(k as u8));
    }
    let raw = resource as *mut c_void;
    let Some(r) = ID3D12Resource::from_raw_borrowed(&raw) else { return Args::Unknown };
    if r.GetDesc().Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        return Args::Unknown;
    }
    let mut props = D3D12_HEAP_PROPERTIES::default();
    if r.GetHeapProperties(Some(&mut props), None).is_ok() && matches!(props.Type, D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_GPU_UPLOAD) {
        return Args::Upload;
    }
    Args::Own
}

#[derive(Clone, Copy)]
enum RootArg {
    Constants { index: usize, offset: u32, words: u32 },
    Descriptor { index: usize },
}

pub(super) struct Signature {
    stride: u32,
    root: Vec<(u32, RootArg)>,
    action: D3D12_INDIRECT_ARGUMENT_TYPE,
    action_offset: u32,
    action_bytes: u32,
}

// An entry without a layout still identifies a root-changing signature. Its original
// signature can only be run with the title's root signature.
static SIGNATURES: Mutex<Option<HashMap<usize, Option<Arc<Signature>>>>> = Mutex::new(None);

pub(super) fn register(sig: usize, stride: u32, args: &[[u32; 4]]) {
    SIGNATURES.lock().unwrap().get_or_insert_with(HashMap::new)
        .insert(sig, Signature::parse(stride, args).map(Arc::new));
}

pub(super) fn lookup(sig: usize) -> Option<Option<Arc<Signature>>> {
    SIGNATURES.lock().unwrap().as_ref()?.get(&sig).cloned()
}

pub(super) fn forget(sig: usize) {
    if let Some(sigs) = SIGNATURES.lock().unwrap().as_mut() {
        sigs.remove(&sig);
    }
    if let Some(sigs) = PLAIN.lock().unwrap().as_mut() {
        sigs.remove(&sig);
    }
    if let Some(sigs) = PLAIN_DRAW.lock().unwrap().as_mut() {
        sigs.remove(&sig);
    }
}

impl Signature {
    fn parse(stride: u32, args: &[[u32; 4]]) -> Option<Self> {
        let ([action, ..], root_args) = args.split_last()?;
        let action = D3D12_INDIRECT_ARGUMENT_TYPE(*action as i32);
        let action_bytes = match action {
            D3D12_INDIRECT_ARGUMENT_TYPE_DRAW => 16,
            D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED => 20,
            D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH => 12,
            _ => return None,
        };
        let mut root = Vec::with_capacity(root_args.len());
        let mut at = 0u32;
        for &[kind, index, offset, words] in root_args {
            let index = index as usize;
            let (arg, bytes) = match D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32) {
                D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT if words != 0 => (RootArg::Constants { index, offset, words }, words.checked_mul(4)?),
                D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW
                | D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW
                | D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW => (RootArg::Descriptor { index }, 8),
                _ => return None,
            };
            root.push((at, arg));
            at = at.checked_add(bytes)?;
        }
        if root.is_empty() || stride % 4 != 0 || at.checked_add(action_bytes)? > stride {
            return None;
        }
        Some(Self { stride, root, action, action_offset: at, action_bytes })
    }

    fn patches(&self, layout: &Layout, inline: u32, gfx: bool) -> Option<Vec<Patch>> {
        let mut result = Vec::new();
        for &(source, arg) in &self.root {
            let (at, bytes) = match arg {
                RootArg::Constants { index, offset, words } => {
                    let Param::Constants { at, count } = *layout.params.get(index)? else { return None };
                    if offset.checked_add(words)? > count {
                        return None;
                    }
                    (at.checked_add(offset.checked_mul(4)?)?, words.checked_mul(4)?)
                }
                RootArg::Descriptor { index } => {
                    let Param::Descriptor { at } = *layout.params.get(index)? else { return None };
                    (at, 8)
                }
            };
            let end = at.checked_add(bytes)?;
            if end > layout.size || (at < inline && end > inline) {
                return None;
            }
            let dest = if at < inline { at + if gfx { 32 } else { 16 } } else { IO_BYTES + (at - inline) };
            for off in (0..bytes).step_by(4) {
                result.push(Patch { source: source + off, dest: dest + off, shadow: (at + off) as usize });
            }
        }
        Some(result)
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Patch {
    source: u32,
    dest: u32,
    shadow: usize,
}

struct Repacker {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

type SignatureKey = (usize, Option<usize>, i32);
type RepackerKey = (usize, bool);
static REPACKERS: Mutex<Option<HashMap<RepackerKey, Arc<Repacker>>>> = Mutex::new(None);
static PACKED_SIGNATURES: Mutex<Option<HashMap<SignatureKey, ID3D12CommandSignature>>> = Mutex::new(None);
static PENDING: Mutex<Option<HashMap<usize, Vec<ID3D12Resource>>>> = Mutex::new(None);

pub(super) fn retain_resource(allocator: usize, resource: ID3D12Resource) {
    PENDING.lock().unwrap().get_or_insert_with(HashMap::new).entry(allocator).or_default().push(resource);
}

pub(super) fn allocator_reset(allocator: usize) {
    let buffers = PENDING.lock().unwrap().as_mut().and_then(|m| m.remove(&allocator));
    drop(buffers);
    // the checked arguments' buffers serve the next recordings (dropped outside the locks:
    // a Release may call back into D3D12)
    let chunks = CHUNKS.lock().unwrap().as_mut().and_then(|m| m.remove(&allocator)).unwrap_or_default();
    let mut extra = Vec::new();
    {
        let mut free = FREE_CHUNKS.lock().unwrap();
        for mut c in chunks {
            c.used = 0;
            if free.len() < 16 && c.cap == CHUNK_BYTES {
                free.push(c);
            } else {
                extra.push(c);
            }
        }
    }
    drop(extra);
}

// --- the check of a translated compute ExecuteIndirect's group counts (a Mac) ---

/// A buffer the checked arguments of one recording go into, piece by piece (`take_chunk`).
struct Chunk {
    buf: ID3D12Resource,
    cap: u64,
    used: u64,
    dev: usize,
}

/// allocator → its chunks (the last one is filled); released when the allocator is reset
static CHUNKS: Mutex<Option<HashMap<usize, Vec<Chunk>>>> = Mutex::new(None);
/// chunks of reset allocators, for the next recordings
static FREE_CHUNKS: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());
const CHUNK_BYTES: u64 = 64 << 10;

/// `bytes` of a buffer (UNORDERED_ACCESS, the state it is left in) for the recording on
/// `allocator`: (the buffer, the offset).
unsafe fn take_chunk(dev: &ID3D12Device, allocator: usize, bytes: u64) -> Result<(ID3D12Resource, u64), String> {
    let bytes = bytes.max(1).next_multiple_of(256);
    let key = dev.as_raw() as usize;
    {
        let mut g = CHUNKS.lock().unwrap();
        let v = g.get_or_insert_with(HashMap::new).entry(allocator).or_default();
        if let Some(c) = v.last_mut().filter(|c| c.dev == key && c.cap - c.used >= bytes) {
            let at = c.used;
            c.used += bytes;
            return Ok((c.buf.clone(), at));
        }
    }
    let cap = bytes.max(CHUNK_BYTES);
    let picked = {
        let mut free = FREE_CHUNKS.lock().unwrap();
        free.iter().position(|c| c.dev == key && c.cap >= cap).map(|i| free.swap_remove(i))
    };
    let mut c = match picked {
        Some(c) => c,
        None => {
            let mut buf = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: cap, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
                },
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut buf,
            )
            .map_err(|e| format!("a buffer for checked indirect arguments ({cap} B): {e}"))?;
            Chunk { buf: buf.ok_or("no buffer for checked indirect arguments")?, cap, used: 0, dev: key }
        }
    };
    c.used = bytes;
    let buf = c.buf.clone();
    CHUNKS.lock().unwrap().get_or_insert_with(HashMap::new).entry(allocator).or_default().push(c);
    Ok((buf, 0))
}

/// The check (one thread a command): a command's group counts are copied to XCL's buffer as
/// they are when `groups_ok`, else as 0 x 0 x 0 – the command runs nothing.
const SANITIZE_HLSL: &str = r#"
cbuffer Config : register(b0) { uint count; uint src_at; uint stride; uint cap; uint dst_at; }
#ifdef SRC_UAV
RWByteAddressBuffer src : register(u1);
#else
ByteAddressBuffer src : register(t0);
#endif
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count)
        return;
    uint3 g = src.Load3(src_at + id.x * stride);
    bool ok = g.x <= cap && g.y <= 65535u && g.z <= 65535u
        && (g.x == 0u || g.y == 0u || g.z == 0u || (g.y <= cap / g.x && g.z <= cap / (g.x * g.y)));
    dst.Store3(dst_at + id.x * 12u, ok ? g : uint3(0u, 0u, 0u));
}
"#;

#[derive(Clone)]
struct SanitizePipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// The check's root signature: `constants` root constants (b0), XCL's buffer (u0), the source as a
/// UAV (u1, unified memory) or an SRV (t0).
unsafe fn check_root(dev: &ID3D12Device, src_uav: bool, constants: u32) -> Result<ID3D12RootSignature, String> {
    let descriptor = |kind, reg| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 } },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: constants } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        if src_uav { descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1) } else { descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0) },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default() };
    let mut blob = None;
    D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).map_err(|e| format!("serialize the indirect check's root signature: {e}"))?;
    let blob = blob.ok_or("no indirect check root signature blob")?;
    dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()))
        .map_err(|e| format!("create the indirect check's root signature: {e}"))
}

/// The check's pipeline for `dev`, reading its source as a UAV (unified memory) or an SRV.
unsafe fn sanitize_pipeline(dev: &ID3D12Device, src_uav: bool) -> Result<SanitizePipeline, String> {
    static CACHE: Mutex<Option<HashMap<(usize, bool), SanitizePipeline>>> = Mutex::new(None);
    let key = (dev.as_raw() as usize, src_uav);
    if let Some(p) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(&key).cloned()) {
        return Ok(p);
    }
    let hlsl = if src_uav { format!("#define SRC_UAV 1\n{SANITIZE_HLSL}") } else { SANITIZE_HLSL.to_string() };
    let dxil = recomp::dxc::compile_cached(&hlsl, "main", "cs_6_6")?.0;
    let root = check_root(dev, src_uav, 5)?;
    let pso = compute_pso(dev, &root, &dxil).map_err(|e| format!("create the indirect check's pipeline: {e}"))?;
    let made = SanitizePipeline { root, pso };
    // (another thread may have made one meanwhile: the first stays – lists may have recorded it –
    // and this one, never used, goes after the lock: its Release comes back into XCL, `gone`)
    let (p, spare) = {
        let mut g = CACHE.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        match m.get(&key) {
            Some(p) => (p.clone(), Some(made)),
            None => {
                m.insert(key, made.clone());
                (made, None)
            }
        }
    };
    drop(spare);
    Ok(p)
}

/// A plain dispatch signature of 12 bytes for `dev` (what the checked arguments are read with).
unsafe fn dispatch_signature(dev: &ID3D12Device) -> Result<ID3D12CommandSignature, String> {
    static CACHE: Mutex<Option<HashMap<usize, ID3D12CommandSignature>>> = Mutex::new(None);
    let key = dev.as_raw() as usize;
    if let Some(s) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(&key).cloned()) {
        return Ok(s);
    }
    let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
    let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 };
    let mut out = None;
    dev.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut out).map_err(|e| format!("create the checked dispatch signature: {e}"))?;
    let made: ID3D12CommandSignature = out.ok_or("no checked dispatch signature")?;
    // (the first one made stays: lists may have recorded it; a second goes after the lock)
    let (s, spare) = {
        let mut g = CACHE.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        match m.get(&key) {
            Some(s) => (s.clone(), Some(made)),
            None => {
                m.insert(key, made.clone());
                (made, None)
            }
        }
    };
    drop(spare);
    Ok(s)
}

/// The check of a translated draw's ExecuteIndirect (one thread a command). It reads a DRAW (16
/// bytes: vertices, instances, first vertex, first instance) or, with `INDEXED`, a DRAW_INDEXED (20
/// bytes: indices, instances, first index, base vertex, first instance), and copies it to XCL's
/// buffer as it is when it is sane (`draw_ok`), else as zeros: it draws nothing.
const SANITIZE_DRAW_HLSL: &str = r#"
cbuffer Config : register(b0) { uint count; uint src_at; uint stride; uint cap; uint work; uint dst_at; uint indices; uint pad; }
#ifdef SRC_UAV
RWByteAddressBuffer src : register(u1);
#else
ByteAddressBuffer src : register(t0);
#endif
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count)
        return;
    uint at = src_at + id.x * stride;
    uint4 a = src.Load4(at);
#ifdef INDEXED
    uint e = src.Load(at + 16u);
    uint first_instance = e;
    uint bound = indices;
#else
    uint first_instance = a.w;
    uint bound = 0xffffffffu;
#endif
    // a.x vertices or indices an instance, a.y instances, a.z the first vertex or index
    bool ok = a.x <= cap && a.y <= work / max(a.x, 1u)
        && a.z <= 0xffffffffu - a.x && first_instance <= 0xffffffffu - a.y
        && a.z + a.x <= bound;
#ifdef INDEXED
    uint o = dst_at + id.x * 20u;
    dst.Store4(o, ok ? a : uint4(0u, 0u, 0u, 0u));
    dst.Store(o + 16u, ok ? e : 0u);
#else
    dst.Store4(dst_at + id.x * 16u, ok ? a : uint4(0u, 0u, 0u, 0u));
#endif
}
"#;

fn draw_check_hlsl(src_uav: bool, indexed: bool) -> String {
    format!("{}{}{SANITIZE_DRAW_HLSL}", if src_uav { "#define SRC_UAV 1\n" } else { "" }, if indexed { "#define INDEXED 1\n" } else { "" })
}

/// The draw check's pipeline for `dev`: its source read as a UAV (unified memory) or an SRV; a
/// DRAW or (`indexed`) a DRAW_INDEXED.
unsafe fn sanitize_draw_pipeline(dev: &ID3D12Device, src_uav: bool, indexed: bool) -> Result<SanitizePipeline, String> {
    static CACHE: Mutex<Option<HashMap<(usize, bool, bool), SanitizePipeline>>> = Mutex::new(None);
    let key = (dev.as_raw() as usize, src_uav, indexed);
    if let Some(p) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(&key).cloned()) {
        return Ok(p);
    }
    let dxil = recomp::dxc::compile_cached(&draw_check_hlsl(src_uav, indexed), "main", "cs_6_6")?.0;
    let root = check_root(dev, src_uav, 8)?;
    let pso = compute_pso(dev, &root, &dxil).map_err(|e| format!("create the indirect draw check's pipeline: {e}"))?;
    let made = SanitizePipeline { root, pso };
    // (as `sanitize_pipeline`: the first one made stays, a second goes after the lock)
    let (p, spare) = {
        let mut g = CACHE.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        match m.get(&key) {
            Some(p) => (p.clone(), Some(made)),
            None => {
                m.insert(key, made.clone());
                (made, None)
            }
        }
    };
    drop(spare);
    Ok(p)
}

/// A plain draw signature for `dev` – one DRAW of 16 bytes or (`indexed`) one DRAW_INDEXED of 20 –
/// which checked draw arguments are read with. No root signature: it changes no root argument.
unsafe fn draw_signature(dev: &ID3D12Device, indexed: bool) -> Result<ID3D12CommandSignature, String> {
    static CACHE: Mutex<Option<HashMap<(usize, bool), ID3D12CommandSignature>>> = Mutex::new(None);
    let key = (dev.as_raw() as usize, indexed);
    if let Some(s) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(&key).cloned()) {
        return Ok(s);
    }
    let arg = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: if indexed { D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED } else { D3D12_INDIRECT_ARGUMENT_TYPE_DRAW },
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: if indexed { 20 } else { 16 }, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 };
    let mut out = None;
    dev.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut out).map_err(|e| format!("create the checked draw signature: {e}"))?;
    let made: ID3D12CommandSignature = out.ok_or("no checked draw signature")?;
    // (the first one made stays: lists may have recorded it; a second goes after the lock)
    let (s, spare) = {
        let mut g = CACHE.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        match m.get(&key) {
            Some(s) => (s.clone(), Some(made)),
            None => {
                m.insert(key, made.clone());
                (made, None)
            }
        }
    };
    drop(spare);
    Ok(s)
}

/// The checks' pipelines and signatures made in the background when the title makes its first plain
/// dispatch or draw signature (it is still loading then), for `dev` (the device the title made it
/// on: it lives for the process). Their DXC compile and the driver's compile are then not done in a
/// frame, on a title thread, at the first checked ExecuteIndirect – where DXC's pool and its memory
/// gate are busy with the title's shaders (run 64: compiles held back at 245.9 s, LOG:21677-21680).
/// Only the checks that are on – the draw check's window (UAV) ones in the default mode too: once
/// work was skipped it checks arguments in unified memory (`effective_mode`). Not in unit tests.
pub(super) fn warm_up(dev: usize) {
    if cfg!(test) || dev == 0 || !sanitize_on() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let spawned = std::thread::Builder::new().name("xcl-indirect-warm".into()).spawn(move || {
            let t = std::time::Instant::now();
            let raw = dev as *mut c_void;
            let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return };
            let (mut made, mut failed) = (0u32, Vec::new());
            let mut note = |r: Result<(), String>| match r {
                Ok(()) => made += 1,
                Err(e) => failed.push(e),
            };
            unsafe {
                for uav in [false, true] {
                    note(sanitize_pipeline(dev, uav).map(|_| ()));
                    if draw_check_on() {
                        note(sanitize_draw_pipeline(dev, uav, false).map(|_| ()));
                        note(sanitize_draw_pipeline(dev, uav, true).map(|_| ()));
                    }
                }
                note(dispatch_signature(dev).map(|_| ()));
                if draw_check_on() {
                    note(draw_signature(dev, false).map(|_| ()));
                    note(draw_signature(dev, true).map(|_| ()));
                }
            }
            if failed.is_empty() {
                crate::xlog_info!("D3D12.X: the indirect argument checks are ready ({made} pipelines and signatures, {} ms)", t.elapsed().as_millis());
            } else {
                crate::xlog_warn!("D3D12.X: the indirect argument checks were not all made ahead ({}) – the rest are made at their first use", failed.join("; "));
            }
        });
        if let Err(e) = spawned {
            crate::xlog_warn!("D3D12.X: no thread to make the indirect argument checks ahead: {e}");
        }
    });
}

/// What a checked ExecuteIndirect runs (`Sanitize`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Command {
    /// a DISPATCH (12 bytes: groups x, y, z)
    Dispatch,
    /// a DRAW (16 bytes: vertices, instances, first vertex, first instance)
    Draw,
    /// a DRAW_INDEXED (20 bytes: indices, instances, first index, base vertex, first instance);
    /// `indices`: what the bound index buffer holds (u32::MAX: not looked at)
    DrawIndexed { indices: u32 },
}

impl Command {
    /// the bytes of one command (what the check reads and writes)
    fn bytes(self) -> u32 {
        match self {
            Command::Dispatch => 12,
            Command::Draw => 16,
            Command::DrawIndexed { .. } => 20,
        }
    }
}

/// Where the check reads the title's arguments.
enum Source {
    /// a UMA window as a UAV (what translated programs wrote through it): window VA, offset
    Window(u64, u32),
    /// an SRV at a 16-byte aligned address, the offset from it; with the title's resource of
    /// its own when it must be read in a shader-readable state for the pass
    Srv(u64, u32, Option<ID3D12Resource>),
}

/// The check of one ExecuteIndirect, made (`prepare_command`: everything that can fail) before
/// anything is recorded.
pub(super) struct Sanitize {
    pipe: SanitizePipeline,
    signature: ID3D12CommandSignature,
    source: Source,
    buffer: ID3D12Resource,
    at: u64,
    max: u32,
    stride: u32,
    cmd: Command,
}

/// Checked arguments: ExecuteIndirect them with `signature` from `buffer` at `offset`, then
/// `finish`.
pub(super) struct Checked {
    pub(super) signature: ID3D12CommandSignature,
    pub(super) buffer: ID3D12Resource,
    pub(super) offset: u64,
}

impl Sanitize {
    /// The check of `max` dispatch commands of `stride` bytes at console offset `offset` of
    /// `resource`, into a buffer of the recording on `allocator` (`prepare_command`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) unsafe fn prepare(list: &ID3D12GraphicsCommandList, allocator: usize, resource: usize, offset: u64, stride: u32, max: u32) -> Result<Self, String> {
        Self::prepare_command(list, allocator, resource, offset, stride, max, Command::Dispatch)
    }

    /// The check of `max` commands `cmd` of `stride` bytes at console offset `offset` of
    /// `resource`, into a buffer of the recording on `allocator`.
    pub(super) unsafe fn prepare_command(
        list: &ID3D12GraphicsCommandList, allocator: usize, resource: usize, offset: u64, stride: u32, max: u32, cmd: Command,
    ) -> Result<Self, String> {
        if max == 0 || stride < cmd.bytes() || stride % 4 != 0 || offset % 4 != 0 {
            return Err("no commands, or a stride or offset the check does not read".into());
        }
        if max.div_ceil(THREADS) > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION {
            return Err("too many commands for the check's dispatch".into());
        }
        // the last command reads only its own 12, 16 or 20 bytes
        let bytes = u64::from(max - 1).checked_mul(u64::from(stride)).and_then(|b| b.checked_add(u64::from(cmd.bytes()))).ok_or("too many commands")?;
        let source = match source(resource, offset, bytes) {
            Some((false, va, at)) => Source::Window(va, at),
            Some((true, va, at)) => Source::Srv(va, at, None),
            None => own_source(resource, offset + real::buffer_delta(resource), bytes).ok_or("the arguments are in no buffer the check can read")?,
        };
        let mut dev = None;
        list.GetDevice(&mut dev).map_err(|e| format!("the list's device: {e}"))?;
        let dev: ID3D12Device = dev.ok_or("no device")?;
        let uav = matches!(source, Source::Window(..));
        let pipe = match cmd {
            Command::Dispatch => sanitize_pipeline(&dev, uav)?,
            Command::Draw => sanitize_draw_pipeline(&dev, uav, false)?,
            Command::DrawIndexed { .. } => sanitize_draw_pipeline(&dev, uav, true)?,
        };
        let signature = match cmd {
            Command::Dispatch => dispatch_signature(&dev)?,
            Command::Draw => draw_signature(&dev, false)?,
            Command::DrawIndexed { .. } => draw_signature(&dev, true)?,
        };
        let (buffer, at) = take_chunk(&dev, allocator, u64::from(max) * u64::from(cmd.bytes()))?;
        u32::try_from(at + u64::from(max) * u64::from(cmd.bytes())).map_err(|_| "checked arguments past 4 GB")?;
        Ok(Self { pipe, signature, source, buffer, at, max, stride, cmd })
    }

    /// The check's pass on `list` (the list's compute root signature and pipeline are XCL's
    /// after it: the caller binds its own – `bind::bind_abi_before`).
    pub(super) unsafe fn record(self, list: &ID3D12GraphicsCommandList) -> Checked {
        // what translated programs (or a copy) wrote before is what the pass reads
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
        let readable = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);
        if let Source::Srv(_, _, Some(r)) = &self.source {
            transition(list, r, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, readable);
        }
        list.SetComputeRootSignature(&self.pipe.root);
        list.SetPipelineState(&self.pipe.pso);
        let src_at = match &self.source {
            Source::Window(_, at) | Source::Srv(_, at, _) => *at,
        };
        match self.cmd {
            Command::Dispatch => {
                let config = [self.max, src_at, self.stride, max_groups(), self.at as u32];
                list.SetComputeRoot32BitConstants(0, config.len() as u32, config.as_ptr().cast(), 0);
            }
            Command::Draw | Command::DrawIndexed { .. } => {
                let indices = match self.cmd {
                    Command::DrawIndexed { indices } => indices,
                    _ => u32::MAX,
                };
                let config = [self.max, src_at, self.stride, max_draw_count(), max_draw_work(), self.at as u32, indices, 0];
                list.SetComputeRoot32BitConstants(0, config.len() as u32, config.as_ptr().cast(), 0);
            }
        }
        list.SetComputeRootUnorderedAccessView(1, self.buffer.GetGPUVirtualAddress());
        match &self.source {
            Source::Window(va, _) => list.SetComputeRootUnorderedAccessView(2, *va),
            Source::Srv(va, _, _) => list.SetComputeRootShaderResourceView(2, *va),
        }
        list.Dispatch(self.max.div_ceil(THREADS), 1, 1);
        if let Source::Srv(_, _, Some(r)) = &self.source {
            transition(list, r, readable, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        }
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
        transition(list, &self.buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        Checked { signature: self.signature, buffer: self.buffer, offset: self.at }
    }
}

impl Checked {
    /// After the ExecuteIndirect: the buffer back in its state (a list can run more than once).
    pub(super) unsafe fn finish(&self, list: &ID3D12GraphicsCommandList) {
        transition(list, &self.buffer, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
}

/// The title's own PC buffer (title memory outside unified memory), `bytes` at PC offset
/// `offset`, read as an SRV.
unsafe fn own_source(resource: usize, offset: u64, bytes: u64) -> Option<Source> {
    let raw = resource as *mut c_void;
    let r = ID3D12Resource::from_raw_borrowed(&raw)?;
    let d = r.GetDesc();
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) || offset.checked_add(bytes)? > d.Width {
        return None;
    }
    let mut props = D3D12_HEAP_PROPERTIES::default();
    if r.GetHeapProperties(Some(&mut props), None).is_ok() && matches!(props.Type, D3D12_HEAP_TYPE_READBACK) {
        return None;
    }
    let va = r.GetGPUVirtualAddress().checked_add(offset)?;
    if va == 0 {
        return None;
    }
    u32::try_from((va & 15).checked_add(bytes - 1)?).ok()?;
    Some(Source::Srv(va & !15, (va & 15) as u32, Some(r.clone())))
}

unsafe fn repacker(dev: &ID3D12Device, upload: bool) -> Result<Arc<Repacker>, String> {
    let mut g = REPACKERS.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    let key = (dev.as_raw() as usize, upload);
    if let Some(p) = map.get(&key) {
        return Ok(p.clone());
    }
    let src = include_str!("indirect_repack.hlsl");
    let extra: &[&str] = if upload { &["-DINPUT_UPLOAD=1"] } else { &[] };
    let dxil = recomp::dxc::compile(src, "main", "cs_6_0", extra)?;
    let descriptor = |kind, reg| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 } },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        if upload { descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0) } else { descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0) },
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: CONFIG_WORDS } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default() };
    let mut blob = None;
    D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).map_err(|e| format!("serialize the indirect repacker root signature: {e}"))?;
    let blob = blob.ok_or("no indirect repacker root signature blob")?;
    let root: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()))
        .map_err(|e| format!("create the indirect repacker root signature: {e}"))?;
    let pso = compute_pso(dev, &root, &dxil).map_err(|e| format!("create the indirect repacker PSO: {e}"))?;
    let p = Arc::new(Repacker { root, pso });
    map.insert(key, p.clone());
    Ok(p)
}

unsafe fn compute_pso(dev: &ID3D12Device, root: &ID3D12RootSignature, dxil: &[u8]) -> windows::core::Result<ID3D12PipelineState> {
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
        ..Default::default()
    };
    let pso = dev.CreateComputePipelineState(&desc);
    ManuallyDrop::drop(&mut desc.pRootSignature);
    pso
}

unsafe fn packed_signature(dev: &ID3D12Device, root: Option<&ID3D12RootSignature>, sig: &Signature) -> Result<ID3D12CommandSignature, String> {
    let mut g = PACKED_SIGNATURES.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    let key = (dev.as_raw() as usize, root.map(|r| r.as_raw() as usize), sig.action.0);
    if let Some(signature) = map.get(&key) {
        return Ok(signature.clone());
    }
    let params = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 { UnorderedAccessView: D3D12_INDIRECT_ARGUMENT_DESC_0_4 { RootParameterIndex: 0 } },
        },
        D3D12_INDIRECT_ARGUMENT_DESC { Type: sig.action, ..Default::default() },
    ];
    let (params, stride) = if root.is_some() {
        (&params[..], 8 + sig.action_bytes)
    } else {
        (&params[1..], sig.action_bytes)
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: stride, NumArgumentDescs: params.len() as u32, pArgumentDescs: params.as_ptr(), NodeMask: 0 };
    let mut out = None;
    dev.CreateCommandSignature(&desc, root, &mut out).map_err(|e| format!("create the packed indirect signature: {e}"))?;
    let out: ID3D12CommandSignature = out.ok_or("no packed indirect signature")?;
    map.insert(key, out.clone());
    Ok(out)
}

/// Read a title's GPU-produced buffer through its UMA window, or read a native upload
/// buffer as an SRV (already in GENERIC_READ). The console offset excludes placement delta.
pub(super) unsafe fn source(resource: usize, offset: u64, bytes: u64) -> Option<(bool, u64, u32)> {
    let end = offset.checked_add(bytes)?;
    if bytes == 0 || offset % 4 != 0 {
        return None;
    }
    if let Some((p, len)) = real::console_buffer(resource) {
        if end > len as u64 {
            return None;
        }
        let (window, at) = real::uma_window_buffer(p.checked_add(usize::try_from(offset).ok()?)?, usize::try_from(bytes).ok()?)?;
        u32::try_from(at.checked_add(bytes - 1)?).ok()?;
        let window = window as *mut c_void;
        let window = ID3D12Resource::from_raw_borrowed(&window)?;
        let va = window.GetGPUVirtualAddress();
        return (va != 0).then_some((false, va, at as u32));
    }
    let raw = resource as *mut c_void;
    let r = ID3D12Resource::from_raw_borrowed(&raw)?;
    let mut props = D3D12_HEAP_PROPERTIES::default();
    r.GetHeapProperties(Some(&mut props), None).ok()?;
    let d = r.GetDesc();
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        || d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        || !matches!(props.Type, D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_GPU_UPLOAD)
        || end > d.Width
    {
        return None;
    }
    // Root SRV addresses must be 16-byte aligned. Rebase to keep byte offsets in 32 bits.
    u32::try_from((offset & 15).checked_add(bytes - 1)?).ok()?;
    let va = r.GetGPUVirtualAddress();
    (va != 0).then_some((true, va.checked_add(offset & !15)?, (offset & 15) as u32))
}

unsafe fn transition(list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
            pResource: ManuallyDrop::new(Some(resource.clone())),
            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            StateBefore: before,
            StateAfter: after,
        }) },
        ..Default::default()
    };
    list.ResourceBarrier(std::slice::from_ref(&barrier));
    let mut t = ManuallyDrop::into_inner(barrier.Anonymous.Transition);
    ManuallyDrop::drop(&mut t.pResource);
}

pub(super) struct Recorded {
    pub(super) signature: ID3D12CommandSignature,
    pub(super) arguments: ID3D12Resource,
    bound_io: Option<u64>,
    patches: Vec<Patch>,
}

impl Recorded {
    pub(super) unsafe fn bind_arguments(&self, list: &ID3D12GraphicsCommandList) -> u64 {
        if let Some(io) = self.bound_io {
            list.SetComputeRootUnorderedAccessView(0, io);
            return 8; // The packed record starts with the unused 64-bit IO address.
        }
        0
    }

    pub(super) unsafe fn finish_gpu(&self, list: &ID3D12GraphicsCommandList) {
        // A list can execute more than once. Leave the scratch resource in its creation state.
        transition(list, &self.arguments, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    pub(super) fn retain_and_clear(self, allocator: usize, shadow: &mut [u8]) {
        retain_resource(allocator, self.arguments);
        for p in self.patches {
            shadow[p.shadow..p.shadow + 4].fill(0);
        }
    }
}

pub(super) struct Repack<'a> {
    pub(super) signature: &'a Signature,
    pub(super) resource: usize,
    pub(super) offset: u64,
    pub(super) max: u32,
    pub(super) gfx: bool,
}

impl Repack<'_> {
    pub(super) unsafe fn record(
        &self, list: &ID3D12GraphicsCommandList, root: &ID3D12RootSignature, layout: &Layout,
        inline: usize, args: &[u8], io: &[u32], alloc: impl FnOnce(usize) -> Option<usize>,
    ) -> Result<Recorded, String> {
        let sig = self.signature;
        if self.gfx == (sig.action == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH) {
            return Err("indirect action does not match the translated pipeline".into());
        }
        let groups = self.max.div_ceil(THREADS);
        if groups == 0 || groups > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION {
            return Err("indirect command count is outside the repacker's dispatch range".into());
        }
        let patches = sig.patches(layout, inline as u32, self.gfx).ok_or("indirect root arguments do not match the bound layout")?;
        let (upload, input, input_offset) = source(self.resource, self.offset, u64::from(self.max) * u64::from(sig.stride))
            .ok_or("indirect arguments are outside a GPU-readable UMA or upload buffer")?;
        let spill = &args[inline..];
        let template_bytes = IO_BYTES + spill.len() as u32;
        let scratch_stride = (template_bytes + 15) & !15;
        let template_at = scratch_stride.checked_mul(self.max).ok_or("indirect root data is too large")?;
        let patch_at = template_at.checked_add(template_bytes).ok_or("indirect root data is too large")?;
        let size = patch_at.checked_add(8 * patches.len() as u32).ok_or("indirect root data is too large")?;
        let scratch = alloc(size as usize).ok_or("unified memory is full")?;
        let scratch_va = real::uma_va_of(scratch).ok_or("indirect scratch is outside GPU-visible UMA")?;
        let raw = scratch as *mut u8;
        std::ptr::copy_nonoverlapping(io.as_ptr().cast(), raw.add(template_at as usize), IO_BYTES as usize);
        std::ptr::copy_nonoverlapping(spill.as_ptr(), raw.add(template_at as usize + IO_BYTES as usize), spill.len());
        for (i, patch) in patches.iter().enumerate() {
            raw.add(patch_at as usize + 8 * i).cast::<[u32; 2]>().write([patch.source, patch.dest]);
        }
        let mut dev = None;
        list.GetDevice(&mut dev).map_err(|e| format!("get the indirect list device: {e}"))?;
        let dev = dev.ok_or("no indirect list device")?;
        let repack = repacker(&dev, upload)?;
        // D3DMetal may reject command signatures that set a root UAV. For a
        // single dispatch the first scratch record's IO address is known now.
        // Bind it directly and leave the dispatch dimensions and count on the GPU.
        let bound_io = (!self.gfx && self.max == 1).then_some(scratch_va);
        let signature = packed_signature(&dev, bound_io.is_none().then_some(root), sig)?;
        let mut arguments = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: u64::from(self.max) * u64::from(8 + sig.action_bytes),
                Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
            },
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut arguments,
        ).map_err(|e| format!("allocate packed indirect arguments: {e}"))?;
        let arguments: ID3D12Resource = arguments.ok_or("no packed indirect argument buffer")?;
        let config: [u32; CONFIG_WORDS as usize] = [
            self.max, input_offset, sig.stride, sig.action_offset, sig.action_bytes, scratch_stride,
            template_bytes, patches.len() as u32, scratch as u32, (scratch >> 32) as u32,
            scratch_va as u32, (scratch_va >> 32) as u32, IO_BYTES,
            // a dispatch command with absurd group counts runs none (`groups_ok`)
            if self.gfx || !sanitize_on() { 0 } else { max_groups() },
        ];
        repack.dispatch(list, upload, input, scratch_va, &arguments, &config, groups);
        Ok(Recorded { signature, arguments, bound_io, patches })
    }
}

impl Repacker {
    unsafe fn dispatch(
        &self, list: &ID3D12GraphicsCommandList, upload: bool, input: u64, scratch_va: u64,
        arguments: &ID3D12Resource, config: &[u32; CONFIG_WORDS as usize], groups: u32,
    ) {
        let uav = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
        list.ResourceBarrier(&[uav.clone()]);
        list.SetPipelineState(&self.pso);
        list.SetComputeRootSignature(&self.root);
        if upload {
            list.SetComputeRootShaderResourceView(0, input);
        } else {
            list.SetComputeRootUnorderedAccessView(0, input);
        }
        list.SetComputeRootUnorderedAccessView(1, scratch_va);
        list.SetComputeRootUnorderedAccessView(2, arguments.GetGPUVirtualAddress());
        list.SetComputeRoot32BitConstants(3, config.len() as u32, config.as_ptr().cast(), 0);
        list.Dispatch(groups, 1, 1);
        list.ResourceBarrier(&[uav]);
        transition(list, arguments, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    }
}

// --- the census: every ExecuteIndirect of a translated pipeline, counted when recorded ---

/// What became of an ExecuteIndirect of a translated pipeline (`census`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Fate {
    /// its arguments went to the GPU as the title gave them
    AsIs = 0,
    /// … through XCL's check first (`Sanitize`; compute: also the repacker's group cap)
    Checked = 1,
    /// not recorded: `XCL_INDIRECT_OWN=skip`
    SkippedOwn = 2,
    /// not recorded: an error (`[indirect]` names it)
    Failed = 3,
}

/// ExecuteIndirect of translated pipelines so far, counted when recorded:
/// [compute, draws][unified memory, upload, outside unified memory, unknown (`Args::index`)][`Fate`]
static CENSUS: [[[AtomicU64; 4]; 4]; 2] = [const { [const { [const { AtomicU64::new(0) }; 4] }; 4] }; 2];
/// … with a count buffer: [compute, draws][all, the count outside unified memory]
static COUNTED: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
/// draws the check would have read but whose signature it does not (`draw_check`)
static UNREAD_DRAWS: AtomicU64 = AtomicU64::new(0);

pub(super) fn census(gfx: bool, place: Args, fate: Fate) {
    if !census_on() {
        return;
    }
    CENSUS[gfx as usize][place.index()][fate as usize].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    LAST_CENSUS.with(|c| c.set(Some((gfx, place, fate))));
}

pub(super) fn census_count_buffer(gfx: bool, place: Args) {
    COUNTED[gfx as usize][0].fetch_add(1, Ordering::Relaxed);
    if place == Args::Own {
        COUNTED[gfx as usize][1].fetch_add(1, Ordering::Relaxed);
    }
}

fn note_unread_draw() {
    if census_on() {
        UNREAD_DRAWS.fetch_add(1, Ordering::Relaxed);
    }
}

/// The census at one moment (`bind::indirect_line`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct CensusSnapshot {
    pub(super) n: [[[u64; 4]; 4]; 2],
    pub(super) counted: [[u64; 2]; 2],
    pub(super) unread: u64,
}

pub(super) fn census_snapshot() -> CensusSnapshot {
    CensusSnapshot {
        n: std::array::from_fn(|k| std::array::from_fn(|p| std::array::from_fn(|f| CENSUS[k][p][f].load(Ordering::Relaxed)))),
        counted: std::array::from_fn(|k| std::array::from_fn(|i| COUNTED[k][i].load(Ordering::Relaxed))),
        unread: UNREAD_DRAWS.load(Ordering::Relaxed),
    }
}

impl CensusSnapshot {
    /// everything counted (a line is printed when it moved)
    pub(super) fn sum(&self) -> u64 {
        self.n.iter().flatten().flatten().sum::<u64>() + self.counted.iter().flatten().sum::<u64>() + self.unread
    }

    pub(super) fn checked_draws(&self) -> u64 {
        (0..4).map(|p| self.n[1][p][Fate::Checked as usize]).sum()
    }

    /// The line's census part; `checked_2s`: draws checked since the last line.
    pub(super) fn text(&self, checked_2s: u64) -> String {
        let part = |k: usize| {
            let place = |p: usize| self.n[k][p].iter().sum::<u64>();
            let fate = |f: usize| (0..4).map(|p| self.n[k][p][f]).sum::<u64>();
            let total: u64 = (0..4).map(place).sum();
            format!(
                "{total} (unified memory {}, upload {}, outside unified memory {}, unknown {}; checked {}, as they were {}, skipped for XCL_INDIRECT_OWN {}, not recorded {}; {} with a count buffer, {} of those outside unified memory{})",
                place(0), place(1), place(2), place(3), fate(1), fate(0), fate(2), fate(3), self.counted[k][0], self.counted[k][1],
                if k == 1 { format!("; {} with a signature the check does not read", self.unread) } else { String::new() }
            )
        };
        format!("compute {}, draws {}, {checked_2s} draws checked in the last 2 s", part(0), part(1))
    }
}

#[cfg(test)]
thread_local! {
    /// (tests) the last ExecuteIndirect this thread counted: (draws, place, fate)
    static LAST_CENSUS: std::cell::Cell<Option<(bool, Args, Fate)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn take_last_census() -> Option<(bool, Args, Fate)> {
    LAST_CENSUS.with(|c| c.take())
}

#[cfg(test)]
pub(super) fn census_of(gfx: bool, place: Args) -> u64 {
    (0..4).map(|f| CENSUS[gfx as usize][place.index()][f].load(Ordering::Relaxed)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_offsets_follow_inline_registers_and_the_spilled_table() {
        let key = 0x217_1A00;
        let desc = [[5, 0, 1, 2], [8, 1, 0, 0], [1, 0, 0, 0]];
        register(key, 40, &desc);
        let sig = lookup(key).unwrap().unwrap();
        assert_eq!((sig.stride, sig.action_offset, sig.action_bytes), (40, 16, 20));
        let layout = Layout { params: vec![Param::Constants { at: 0, count: 3 }, Param::Descriptor { at: 12 }], size: 20, inline: 12, inline_gfx: 12, inline_ms: 12 };
        let patches = sig.patches(&layout, 12, true).unwrap();
        assert_eq!(
            patches.iter().map(|p| (p.source, p.dest, p.shadow)).collect::<Vec<_>>(),
            vec![(0, 36, 4), (4, 40, 8), (8, IO_BYTES, 12), (12, IO_BYTES + 4, 16)],
        );
        assert_eq!(sig.patches(&layout, 12, false).unwrap()[0].dest, 20);
        assert!(sig.patches(&layout, 8, true).is_none());
        assert!(Signature::parse(32, &desc).is_none());
        assert!(Signature::parse(40, &[[5, 0, 0, 1], [3, 0, 0, 0], [1, 0, 0, 0]]).is_none());
        forget(key);
        assert!(lookup(key).is_none());
    }

    #[test]
    fn gpu_repack_preserves_per_dispatch_values_and_the_count_buffer() {
        gpu_repack(false);
    }

    #[test]
    fn gpu_repack_single_dispatch_uses_plain_signature_and_honors_count() {
        gpu_repack(true);
    }

    fn gpu_repack(single_dispatch: bool) {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
            if recomp::dxc::create_instance().is_none() {
                crate::gpu::recomp::runner::skip_test("no DXC");
                return;
            }
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            let buffer = |bytes, heap, state, flags| -> ID3D12Resource {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
                };
                let mut out = None;
                dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out).unwrap();
                out.unwrap()
            };
            let gpu_buffer = |size, state| buffer(size, D3D12_HEAP_TYPE_DEFAULT, state, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let (count, max) = if single_dispatch { (1u32, 1u32) } else { (2, 3) };
            let (stride, record_bytes) = (20u32, 20u32);
            let template_at = max * IO_BYTES;
            let scratch_bytes = template_at + IO_BYTES + 16;
            let src = gpu_buffer(u64::from(max * stride), D3D12_RESOURCE_STATE_COPY_DEST);
            let scratch = gpu_buffer(u64::from(scratch_bytes), D3D12_RESOURCE_STATE_COPY_DEST);
            let packed = gpu_buffer(u64::from(max * record_bytes), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let results = gpu_buffer(16, D3D12_RESOURCE_STATE_COPY_DEST);
            let readback = buffer(32, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            let upload = buffer(u64::from(scratch_bytes) + 128, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
            let mut data = vec![0u32; (scratch_bytes as usize + 128) / 4];
            data[..15].copy_from_slice(&[0, 4, 1, 1, 1, 1, 9, 1, 1, 1, 2, 50, 1, 1, 1]);
            data[16] = count;
            let t = (128 + template_at as usize) / 4;
            data[t + 4] = 7;
            data[t + KERNEL_SGPRS..t + KERNEL_SGPRS + 4].copy_from_slice(&[0, 20, 4, 24]);

            list.CopyBufferRegion(&src, 0, &upload, 0, u64::from(max * stride));
            list.CopyBufferRegion(&scratch, 0, &upload, 128, u64::from(scratch_bytes));
            list.CopyBufferRegion(&results, 0, &upload, 80, 16);
            for resource in [&src, &scratch, &results] {
                transition(&list, resource, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }

            let prep = repacker(&dev, false).unwrap();
            let sig = Signature::parse(stride, &[[5, 0, 1, 2], [2, 0, 0, 0]]).unwrap();
            let native_sig = packed_signature(&dev, (!single_dispatch).then_some(&prep.root), &sig).unwrap();
            let work = recomp::dxc::compile(
                "RWByteAddressBuffer io : register(u0); RWByteAddressBuffer result : register(u1);
                 [numthreads(1,1,1)] void main() { result.Store(io.Load(20) * 4, io.Load(24) + io.Load(16)); }",
                "main", "cs_6_0", &[],
            ).unwrap();
            let work = compute_pso(&dev, &prep.root, &work).unwrap();
            let va = scratch.GetGPUVirtualAddress();
            let config = [max, 0, stride, 8, 12, IO_BYTES, IO_BYTES, 2, 0, 0, va as u32, (va >> 32) as u32, IO_BYTES, 1 << 22];
            prep.dispatch(&list, false, src.GetGPUVirtualAddress(), va, &packed, &config, 1);
            list.SetPipelineState(&work);
            list.SetComputeRootSignature(&prep.root);
            list.SetComputeRootUnorderedAccessView(1, results.GetGPUVirtualAddress());
            let mut shadow = [0x5a; 16];
            let recorded = Recorded {
                signature: native_sig,
                arguments: packed,
                bound_io: single_dispatch.then_some(va),
                patches: sig.patches(
                    &Layout { params: vec![Param::Constants { at: 0, count: 4 }], size: 16, inline: 16, inline_gfx: 16, inline_ms: 16 },
                    16,
                    false,
                ).unwrap(),
            };
            let offset = recorded.bind_arguments(&list);
            if single_dispatch {
                // The zero count suppresses execution even though the argument record is live.
                list.ExecuteIndirect(&recorded.signature, max, &recorded.arguments, offset, &upload, 68);
                transition(&list, &results, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                list.CopyBufferRegion(&readback, 16, &results, 0, 16);
                transition(&list, &results, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            list.ExecuteIndirect(&recorded.signature, max, &recorded.arguments, offset, &upload, 64);
            transition(&list, &results, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(&readback, 0, &results, 0, 16);
            list.Close().unwrap();
            // Contents written after recording. The repacker can only see them at GPU execution.
            let mut mapped: *mut c_void = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut mapped)).unwrap();
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast(), data.len());
            upload.Unmap(0, None);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            let waited = WaitForSingleObject(event, 10_000);
            CloseHandle(event).unwrap();
            assert_eq!(waited, WAIT_OBJECT_0);
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let actual = mapped.cast::<[u32; 4]>().read();
            if single_dispatch {
                assert_eq!(mapped.cast::<[u32; 4]>().add(1).read(), [0; 4]);
            }
            readback.Unmap(0, None);
            assert_eq!(actual, if single_dispatch { [11, 0, 0, 0] } else { [11, 16, 0, 0] });
            let allocator_key = allocator.as_raw() as usize;
            recorded.retain_and_clear(allocator_key, &mut shadow);
            assert_eq!(shadow, [0x5a, 0x5a, 0x5a, 0x5a, 0, 0, 0, 0, 0, 0, 0, 0, 0x5a, 0x5a, 0x5a, 0x5a]);
            allocator_reset(allocator_key);
        }
    }

    #[test]
    fn the_check_keeps_sane_group_counts_and_drops_absurd_ones() {
        let cap = 1 << 22;
        for g in [[0, 0, 0], [480, 270, 1], [65_535, 1, 1], [4_194_304, 1, 1], [2048, 2048, 1], [1, 65_535, 64], [7, 0, 9], [0, 65_535, 65_535]] {
            assert!(groups_ok(g, cap), "{g:?}");
        }
        for g in [[4_194_305, 1, 1], [2048, 2049, 1], [65_535, 65_535, 1], [0x3f80_0000, 1, 1], [u32::MAX, u32::MAX, u32::MAX], [1, 65_536, 1], [1, 1, 65_536], [0, 65_536, 1], [2, 2048, 1025]] {
            assert!(!groups_ok(g, cap), "{g:?}");
        }
        assert!(groups_ok([5, 1, 1], 5) && !groups_ok([6, 1, 1], 5));
    }

    #[test]
    fn plain_dispatch_signatures_are_known_until_forgotten() {
        let sig = 0x6a_1000;
        note_plain_dispatch(sig, 16);
        assert_eq!(plain_dispatch(sig), Some(16));
        // not a stride the check reads
        note_plain_dispatch(sig + 1, 10);
        assert_eq!(plain_dispatch(sig + 1), None);
        forget(sig);
        assert_eq!(plain_dispatch(sig), None);
    }

    /// The check on D3DMetal (or any D3D12), its three sources: an upload buffer (SRV), the
    /// title's own buffer in INDIRECT_ARGUMENT state (SRV, transitioned for the pass and back)
    /// and a window-like UAV. Six commands – two sane, one of zero groups, three absurd: the
    /// counting program must run 2 + 65 535 groups. (Were nothing dropped: about 8.5 million
    /// one-thread groups – well under a second, nothing that could hang the GPU.)
    #[test]
    fn gpu_sanitize_runs_only_sane_group_counts() {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
            if recomp::dxc::create_instance().is_none() {
                crate::gpu::recomp::runner::skip_test("no DXC");
                return;
            }
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            let buffer = |bytes: u64, heap, state, flags| -> ID3D12Resource {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
                };
                let mut out = None;
                dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out).unwrap();
                out.unwrap()
            };
            let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            // six commands of 16 bytes (a stride with a word the check does not read)
            let commands: [[u32; 4]; 6] = [[2, 1, 1, 7], [4_194_305, 1, 1, 7], [2048, 2049, 1, 7], [1, 65_536, 1, 7], [3, 1, 0, 7], [65_535, 1, 1, 7]];
            let upload = buffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
            let mut mapped: *mut c_void = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut mapped)).unwrap();
            std::ptr::write_bytes(mapped.cast::<u8>(), 0, 256);
            std::ptr::copy_nonoverlapping(commands.as_ptr().cast::<u8>(), mapped.cast::<u8>(), 96);
            upload.Unmap(0, None);
            let own = buffer(96, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            let window = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, uav);
            let results: Vec<ID3D12Resource> = (0..3).map(|_| buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, uav)).collect();
            let readback = buffer(3 * 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            list.CopyBufferRegion(&own, 0, &upload, 0, 96);
            // the window-like source: the commands 32 bytes in
            list.CopyBufferRegion(&window, 32, &upload, 0, 96);
            for r in &results {
                list.CopyBufferRegion(r, 0, &upload, 128, 16);
            }
            transition(&list, &own, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            transition(&list, &window, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            for r in &results {
                transition(&list, r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            // the program the commands run: it counts its groups
            let params = [D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            }];
            let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 1, pParameters: params.as_ptr(), ..Default::default() };
            let mut blob = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let root: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize())).unwrap();
            let work = recomp::dxc::compile(
                "RWByteAddressBuffer result : register(u0); [numthreads(1,1,1)] void main() { uint o; result.InterlockedAdd(0, 1, o); }",
                "main", "cs_6_0", &[],
            ).unwrap();
            let work = compute_pso(&dev, &root, &work).unwrap();
            let key = allocator.as_raw() as usize;
            let mut checked = Vec::new();
            for (k, result) in results.iter().enumerate() {
                let s = match k {
                    0 => Sanitize::prepare(&list, key, upload.as_raw() as usize, 0, 16, 6).unwrap(),
                    1 => Sanitize::prepare(&list, key, own.as_raw() as usize, 0, 16, 6).unwrap(),
                    _ => {
                        let mut s = Sanitize::prepare(&list, key, upload.as_raw() as usize, 0, 16, 6).unwrap();
                        s.pipe = sanitize_pipeline(&dev, true).unwrap();
                        s.source = Source::Window(window.GetGPUVirtualAddress(), 32);
                        s
                    }
                };
                match (k, &s.source) {
                    (0, Source::Srv(_, _, None)) | (1, Source::Srv(_, _, Some(_))) | (2, Source::Window(..)) => {}
                    _ => panic!("source {k} is not the one meant"),
                }
                let c = s.record(&list);
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&work);
                list.SetComputeRootUnorderedAccessView(0, result.GetGPUVirtualAddress());
                list.ExecuteIndirect(&c.signature, 6, &c.buffer, c.offset, None, 0);
                c.finish(&list);
                checked.push(c);
            }
            for (k, r) in results.iter().enumerate() {
                transition(&list, r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                list.CopyBufferRegion(&readback, 256 * k as u64, r, 0, 16);
            }
            list.Close().unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            let waited = WaitForSingleObject(event, 30_000);
            CloseHandle(event).unwrap();
            assert_eq!(waited, WAIT_OBJECT_0);
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let got: Vec<u32> = (0..3).map(|k| mapped.cast::<u8>().add(256 * k).cast::<u32>().read()).collect();
            readback.Unmap(0, None);
            assert_eq!(got, vec![2 + 65_535; 3], "groups run from the upload / own / window sources");
            drop(checked);
            allocator_reset(key);
        }
    }

    /// What the draw check lets through (`draw_ok`, the GPU check's reference): sane draws – big
    /// ones within the caps, ranges up to the last vertex or instance 32 bits reach, an index range
    /// inside the bound index buffer – are kept and absurd ones dropped; over an edge grid it is
    /// the rule in 64 bits (a release build wraps silently: a wrap term missing, or one that wraps
    /// itself like `first + n <= u32::MAX`, shows here; the terms' order cannot – none of them
    /// panics or has an effect).
    #[test]
    fn the_draw_check_keeps_sane_draws_and_drops_absurd_ones() {
        // (the default caps: up to 2^23 - 1 vertices an instance, 2^26 vertex instances)
        let (cap, work, any) = (MAX_DRAW_COUNT, 1u32 << 26, u32::MAX);
        let ok = |d: [u32; 4], bound: u32| draw_ok(d[0], d[1], d[2], d[3], cap, work, bound);
        for d in [[3, 1, 0, 0], [36, 1000, 0, 0], [6, 1_000_000, 0, 0], [(1 << 23) - 1, 1, 0, 0], [8192, 8192, 0, 0], [0, 1 << 26, 0, 0], [0, 0, 0, 0], [3, 1, 0xFFFF_FFFC, 0], [3, 2, 0, 0xFFFF_FFFD]] {
            assert!(ok(d, any), "kept: {d:?}");
        }
        for d in [[100, 1, 0, 0], [10, 2, 90, 0]] {
            assert!(ok(d, 100), "kept with 100 indices bound: {d:?}");
        }
        // (2^24 vertices: GTA VI's GPU-written records cool_fox found by the list – `MAX_DRAW_COUNT`)
        for d in [[1 << 23, 1, 0, 0], [1 << 24, 1, 0, 0], [(1 << 24) + 1, 1, 0, 0], [8192, 8193, 0, 0], [0, (1 << 26) + 1, 0, 0], [3, 1, 0xFFFF_FFFD, 0], [3, 2, 0, 0xFFFF_FFFE], [0x3f80_0000, 0x3f80_0000, 0, 0], [u32::MAX; 4]] {
            assert!(!ok(d, any), "dropped: {d:?}");
        }
        for d in [[100, 1, 1, 0], [101, 1, 0, 0]] {
            assert!(!ok(d, 100), "dropped with 100 indices bound: {d:?}");
        }
        assert!(draw_ok(5, 1, 0, 0, 5, work, any) && !draw_ok(6, 1, 0, 0, 5, work, any), "the count cap is the given one");
        // the rule in 64 bits, where nothing wraps
        let wide = |n: u32, instances: u32, first: u32, first_instance: u32, bound: u32| {
            let (n, instances, first, first_instance) = (u64::from(n), u64::from(instances), u64::from(first), u64::from(first_instance));
            n <= u64::from(cap)
                && n.max(1) * instances <= u64::from(work)
                && first + n <= u64::from(u32::MAX)
                && first_instance + instances <= u64::from(u32::MAX)
                && first + n <= u64::from(bound)
        };
        let grid: Vec<u32> = [0, 1, 2, 3, 100, 8191, 8192, 8193, 1 << 16, (1 << 23) - 1, 1 << 23, (1 << 23) + 1, (1 << 24) - 1, 1 << 24, (1 << 24) + 1, 1 << 26, 1 << 31]
            .into_iter()
            .chain(u32::MAX - 3..=u32::MAX)
            .collect();
        for bound in [100, u32::MAX] {
            for &n in &grid {
                for &instances in &grid {
                    for &first in &grid {
                        for &first_instance in &grid {
                            assert_eq!(
                                draw_ok(n, instances, first, first_instance, cap, work, bound),
                                wide(n, instances, first, first_instance, bound),
                                "({n}, {instances}, {first}, {first_instance}) with {bound} indices bound"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The draw check's default count cap is 2^23 - 1 (B2-1): a command of 2^24 vertices – GTA VI's
    /// records cool_fox found 90 of in one list – or of 2^23 is dropped, one of 2^23 - 1 kept. With
    /// the caps' switches as the process was started (set: what they say).
    #[test]
    fn the_draw_count_cap_is_2_23_less_1_by_default() {
        let set = |v: &str| std::env::var(v).is_ok_and(|s| s.trim().parse::<u32>().is_ok_and(|n| n > 0));
        if set("XCL_INDIRECT_MAX_DRAW_COUNT") || set("XCL_INDIRECT_MAX_DRAW_WORK") {
            assert_ne!(max_draw_count(), 0);
            return crate::gpu::recomp::runner::skip_config("XCL_INDIRECT_MAX_DRAW_COUNT or _WORK set");
        }
        assert_eq!((max_draw_count(), max_draw_work()), ((1 << 23) - 1, 1 << 26));
        let ok = |n: u32| draw_ok(n, 1, 0, 0, max_draw_count(), max_draw_work(), u32::MAX);
        assert!(!ok(1 << 24), "2^24 vertices: dropped");
        assert!(!ok(1 << 23), "2^23: dropped");
        assert!(ok((1 << 23) - 1), "2^23 - 1: kept");
    }

    /// The mode a draw is checked in: the default (`Own`) checks arguments in unified memory and
    /// upload buffers too once work of a pipeline not built was skipped; `0` and `all` stay, and an
    /// explicit `own` keeps to arguments outside unified memory (PB-2). Any other value is the
    /// default.
    #[test]
    fn the_default_draw_check_covers_unified_memory_once_work_was_skipped() {
        assert_eq!(effective_mode(DrawCheck::Own, true), DrawCheck::All);
        assert_eq!(effective_mode(DrawCheck::Own, false), DrawCheck::Own);
        assert_eq!((effective_mode(DrawCheck::All, false), effective_mode(DrawCheck::All, true)), (DrawCheck::All, DrawCheck::All));
        assert_eq!((effective_mode(DrawCheck::Off, false), effective_mode(DrawCheck::Off, true)), (DrawCheck::Off, DrawCheck::Off));
        assert_eq!(draw_check_of(None), (DrawCheck::Own, true), "unset: the default, upgraded");
        assert_eq!(draw_check_of(Some(" own ")), (DrawCheck::Own, false), "own: never upgraded");
        assert_eq!(draw_check_of(Some("OWN")), (DrawCheck::Own, false));
        assert_eq!(draw_check_of(Some("all")), (DrawCheck::All, false));
        assert_eq!(draw_check_of(Some("0")), (DrawCheck::Off, false));
        assert_eq!(draw_check_of(Some("1")), (DrawCheck::Own, true), "another value: the default");
        // the setting is what the switch says as the process was started
        let env = std::env::var("XCL_INDIRECT_SANITIZE_DRAWS").ok();
        let set = if sanitize_on() { draw_check_of(env.as_deref()) } else { (DrawCheck::Off, false) };
        assert_eq!(draw_check_setting(), set, "XCL_INDIRECT_SANITIZE_DRAWS={env:?}");
        // what the upgrade decides for a plain draw in window 0 (`draw_check_in`, its mode given)
        let s = 0x7A0C_3000usize;
        note_plain_draw(s, 16, false);
        let never = || -> u32 { panic!("not an indexed draw") };
        assert_eq!(draw_check_in(effective_mode(DrawCheck::Own, false), Args::Window(0), s, never), None, "nothing skipped: as it was");
        assert_eq!(draw_check_in(effective_mode(DrawCheck::Own, true), Args::Window(0), s, never), Some((16, Command::Draw)), "work skipped: checked");
        assert_eq!(draw_check_in(effective_mode(DrawCheck::Own, true), Args::Upload, s, never), Some((16, Command::Draw)));
        // `draw_check` itself, with the switch as the process was started: once work was skipped –
        // this test skips some; the count never goes down – the default checks it in window 0 too
        super::super::pso_async::note_skip(0x7A0C_30FF);
        let want = match draw_check_setting() {
            (DrawCheck::Off, _) | (DrawCheck::Own, false) => None,
            _ => Some((16, Command::Draw)),
        };
        assert_eq!(draw_check(Args::Window(0), s, never), want, "{:?}", draw_check_setting());
        forget(s);
    }

    /// Plain draw signatures – one DRAW of 16 bytes or more, or one DRAW_INDEXED of 20 – are known
    /// until forgotten; the check looks at their arguments where its mode says (by default outside
    /// unified memory or in a resource XCL does not know; `all`: anywhere) and asks for the bound
    /// index buffer only for an indexed draw.
    #[test]
    fn plain_draw_signatures_are_known_until_forgotten_and_checked_where_they_live() {
        let s = 0x7B00_8000usize;
        note_plain_draw(s, 16, false);
        note_plain_draw(s + 1, 20, true);
        note_plain_draw(s + 2, 16, true);
        note_plain_draw(s + 3, 18, false);
        note_plain_draw(s + 4, 32, false);
        assert_eq!(plain_draw(s), Some((16, false)));
        assert_eq!(plain_draw(s + 1), Some((20, true)));
        assert_eq!(plain_draw(s + 2), None, "an indexed draw reads 20 bytes");
        assert_eq!(plain_draw(s + 3), None, "not a stride the check reads");
        assert_eq!(plain_draw(s + 4), Some((32, false)));
        let never = || -> u32 { panic!("the bound index buffer is asked only for an indexed draw") };
        assert_eq!(draw_check_in(DrawCheck::Off, Args::Own, s, never), None, "off");
        assert_eq!(draw_check_in(DrawCheck::Own, Args::Own, s, never), Some((16, Command::Draw)));
        assert_eq!(draw_check_in(DrawCheck::Own, Args::Window(0), s, never), None, "unified memory: what translated programs wrote");
        assert_eq!(draw_check_in(DrawCheck::Own, Args::Unknown, s, never), Some((16, Command::Draw)));
        assert_eq!(draw_check_in(DrawCheck::All, Args::Window(0), s, never), Some((16, Command::Draw)), "all: anywhere");
        let indices = if draw_indices_on() { 7 } else { u32::MAX };
        assert_eq!(draw_check_in(DrawCheck::All, Args::Upload, s + 1, || 7), Some((20, Command::DrawIndexed { indices })));
        assert_eq!(draw_check_in(DrawCheck::Own, Args::Own, s + 5, never), None, "a signature the check does not read");
        forget(s);
        assert_eq!(plain_draw(s), None);
        forget(s + 1);
        forget(s + 4);
        assert_eq!((plain_draw(s + 1), plain_draw(s + 4)), (None, None));
    }

    /// A buffer of `bytes` on `heap` for the GPU tests.
    unsafe fn test_buffer(dev: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, flags: D3D12_RESOURCE_FLAGS) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
        };
        let mut out = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out).unwrap();
        out.unwrap()
    }

    /// An upload buffer of `bytes` holding `words` from its start.
    unsafe fn test_upload(dev: &ID3D12Device, bytes: u64, words: &[u32]) -> ID3D12Resource {
        let upload = test_buffer(dev, bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        let mut mapped: *mut c_void = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut mapped)).unwrap();
        std::ptr::write_bytes(mapped.cast::<u8>(), 0, bytes as usize);
        std::ptr::copy_nonoverlapping(words.as_ptr(), mapped.cast::<u32>(), words.len());
        upload.Unmap(0, None);
        upload
    }

    /// `list` closed, run on `queue` and waited for (`limit_ms`).
    unsafe fn run_and_wait(dev: &ID3D12Device, queue: &ID3D12CommandQueue, list: &ID3D12GraphicsCommandList, limit_ms: u32) {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        list.Close().unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        let waited = WaitForSingleObject(event, limit_ms);
        CloseHandle(event).unwrap();
        assert_eq!(waited, WAIT_OBJECT_0, "the GPU did not finish within {limit_ms} ms");
    }

    /// The adapter's device; None (the test says SKIPPED) without one.
    unsafe fn gpu() -> Option<ID3D12Device> {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return None;
        }
        dev
    }

    /// The adapter's device and DXC; None (the test says SKIPPED) without them.
    unsafe fn gpu_and_dxc() -> Option<ID3D12Device> {
        let dev = gpu()?;
        if recomp::dxc::create_instance().is_none() {
            crate::gpu::recomp::runner::skip_test("no DXC");
            return None;
        }
        Some(dev)
    }

    /// The draw check on D3DMetal (or any D3D12) is its CPU reference (`draw_ok`), word for word,
    /// for its three sources – an upload buffer (SRV), the title's own buffer in INDIRECT_ARGUMENT
    /// state (SRV, transitioned for the pass and back) and a window-like UAV: DRAWs of 20 bytes a
    /// command and DRAW_INDEXEDs of 24 (a word the check does not read after each), these with an
    /// index buffer of 100 indices bound and with none known.
    #[test]
    fn gpu_draw_check_matches_its_cpu_reference() {
        unsafe {
            let Some(dev) = gpu_and_dxc() else { return };
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            // 8 DRAWs kept and 4 dropped (the default caps: 2^23 - 1 vertices an instance at most –
            // 2^24 dropped), at 0, 20 bytes apart
            let draws: [[u32; 4]; 12] = [
                [3, 1, 0, 0], [36, 1000, 0, 0], [6, 1_000_000, 0, 0], [(1 << 23) - 1, 1, 0, 0], [8192, 8192, 0, 0], [0, 1 << 26, 0, 0],
                [3, 1, 0xFFFF_FFFC, 0], [3, 2, 0, 0xFFFF_FFFD], [1 << 24, 1, 0, 0], [8192, 8193, 0, 0], [3, 1, 0xFFFF_FFFD, 0], [u32::MAX; 4],
            ];
            // DRAW_INDEXEDs (indices, instances, first index, base vertex, first instance), at 256, 24 bytes apart
            // (2^23 indices: the default cap's first dropped count)
            let indexed: [[u32; 5]; 8] = [
                [100, 1, 0, (-5i32) as u32, 0], [10, 2, 90, 0, 0], [100, 1, 1, 0, 0], [101, 1, 0, 0, 0],
                [1 << 23, 1, 0, 0, 0], [3, 2, 0, 0, 0xFFFF_FFFE], [0, 0, 0, 0, 0], [u32::MAX; 5],
            ];
            let mut words = vec![0u32; 128];
            for (k, d) in draws.iter().enumerate() {
                words[k * 5..k * 5 + 4].copy_from_slice(d);
                words[k * 5 + 4] = 0xDEAD;
            }
            for (k, d) in indexed.iter().enumerate() {
                let at = 64 + k * 6;
                words[at..at + 5].copy_from_slice(d);
                words[at + 5] = 0xDEAD;
            }
            let upload = test_upload(&dev, 512, &words);
            let own = test_buffer(&dev, 512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            let window = test_buffer(&dev, 1024, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let readback = test_buffer(&dev, 9 * 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            list.CopyBufferRegion(&own, 0, &upload, 0, 512);
            // the window-like source: the commands 32 bytes in
            list.CopyBufferRegion(&window, 32, &upload, 0, 512);
            transition(&list, &own, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            transition(&list, &window, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let key = allocator.as_raw() as usize;
            // (command, commands, stride, where they are)
            let runs = [(Command::Draw, 12u32, 20u32, 0u64), (Command::DrawIndexed { indices: 100 }, 8, 24, 256), (Command::DrawIndexed { indices: u32::MAX }, 8, 24, 256)];
            let mut checked = Vec::new();
            for src in 0..3 {
                for (r, &(cmd, max, stride, at)) in runs.iter().enumerate() {
                    let s = match src {
                        0 => Sanitize::prepare_command(&list, key, upload.as_raw() as usize, at, stride, max, cmd).unwrap(),
                        1 => Sanitize::prepare_command(&list, key, own.as_raw() as usize, at, stride, max, cmd).unwrap(),
                        _ => {
                            let mut s = Sanitize::prepare_command(&list, key, upload.as_raw() as usize, at, stride, max, cmd).unwrap();
                            s.pipe = sanitize_draw_pipeline(&dev, true, cmd != Command::Draw).unwrap();
                            s.source = Source::Window(window.GetGPUVirtualAddress(), 32 + at as u32);
                            s
                        }
                    };
                    match (src, &s.source) {
                        (0, Source::Srv(_, _, None)) | (1, Source::Srv(_, _, Some(_))) | (2, Source::Window(..)) => {}
                        _ => panic!("source {src} is not the one meant"),
                    }
                    let c = s.record(&list);
                    // XCL's checked commands to the readback buffer; the chunk back to its state for the
                    // next pass (which writes it as a UAV)
                    transition(&list, &c.buffer, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    list.CopyBufferRegion(&readback, 256 * (3 * src + r) as u64, &c.buffer, c.offset, u64::from(max * cmd.bytes()));
                    transition(&list, &c.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    checked.push(c);
                }
            }
            run_and_wait(&dev, &queue, &list, 30_000);
            let mut mapped: *mut c_void = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let read = |slot: usize, at: usize| mapped.cast::<u8>().add(256 * slot + at).cast::<u32>().read();
            let (cap, work) = (max_draw_count(), max_draw_work());
            for src in 0..3 {
                for (k, d) in draws.iter().enumerate() {
                    let want = if draw_ok(d[0], d[1], d[2], d[3], cap, work, u32::MAX) { *d } else { [0; 4] };
                    let got: [u32; 4] = std::array::from_fn(|w| read(3 * src, k * 16 + w * 4));
                    assert_eq!(got, want, "source {src}: DRAW {k} {d:?}");
                }
                for (r, bound) in [(1, 100), (2, u32::MAX)] {
                    for (k, d) in indexed.iter().enumerate() {
                        let want = if draw_ok(d[0], d[1], d[2], d[4], cap, work, bound) { *d } else { [0; 5] };
                        let got: [u32; 5] = std::array::from_fn(|w| read(3 * src + r, k * 20 + w * 4));
                        assert_eq!(got, want, "source {src}: DRAW_INDEXED {k} {d:?} with {bound} indices bound");
                    }
                }
            }
            readback.Unmap(0, None);
            drop(checked);
            allocator_reset(key);
        }
    }

    /// A 16×16 R8G8B8A8 target on the adapter's device, its own queue and recording list, an empty
    /// root signature and a pipeline whose triangle t (vertices 3t … 3t + 2) of instance i covers
    /// the centre of pixel (t mod 16, i mod 16) only. Every draw of the tests starts at vertex 0
    /// and instance 0: nothing depends on SV_VertexID's base.
    struct Pixels {
        dev: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        target: ID3D12Resource,
        rtv_heap: ID3D12DescriptorHeap,
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
    }

    const PIXELS_VS: &str = r#"
float4 main(uint vid : SV_VertexID, uint iid : SV_InstanceID) : SV_Position {
    uint t = vid / 3u;
    uint c = vid % 3u;
    float2 p = float2(float(t % 16u), float(iid % 16u)) + 0.25;
    if (c == 1u)
        p.x += 1.0;
    if (c == 2u)
        p.y += 1.0;
    return float4(p.x / 8.0 - 1.0, 1.0 - p.y / 8.0, 0.0, 1.0);
}
"#;

    const PIXELS_PS: &str = "float4 main() : SV_Target { return float4(1.0, 1.0, 1.0, 1.0); }";

    impl Pixels {
        /// None: no GPU or no DXC (the test says SKIPPED).
        unsafe fn new() -> Option<Pixels> {
            use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
            let dev = gpu_and_dxc()?;
            let vs = recomp::dxc::compile(PIXELS_VS, "main", "vs_6_0", &[]).expect("the harness's VS");
            let ps = recomp::dxc::compile(PIXELS_PS, "main", "ps_6_0", &[]).expect("the harness's PS");
            let mut blob = None;
            D3D12SerializeRootSignature(&D3D12_ROOT_SIGNATURE_DESC::default(), D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let root: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize())).unwrap();
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(root.clone())),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
                SampleMask: u32::MAX,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            desc.RasterizerState.DepthClipEnable = true.into();
            desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            let pso: windows::core::Result<ID3D12PipelineState> = dev.CreateGraphicsPipelineState(&desc);
            ManuallyDrop::drop(&mut desc.pRootSignature);
            let pso = pso.expect("the harness's pipeline");
            let tex = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 16, Height: 16, DepthOrArraySize: 1, MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
            };
            let clear = D3D12_CLEAR_VALUE { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] } };
            let mut target: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &tex,
                D3D12_RESOURCE_STATE_RENDER_TARGET, Some(&clear), &mut target,
            ).unwrap();
            let target = target.unwrap();
            let rtv_heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() }).unwrap();
            dev.CreateRenderTargetView(&target, None, rtv_heap.GetCPUDescriptorHandleForHeapStart());
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            Some(Pixels { dev, queue, allocator, list, target, rtv_heap, root, pso })
        }

        /// The target bound and cleared, its viewport and scissor, a triangle list, the root
        /// signature and the pipeline.
        unsafe fn start(&self) {
            let rtv = self.rtv_heap.GetCPUDescriptorHandleForHeapStart();
            self.list.OMSetRenderTargets(1, Some(&rtv), false, None);
            self.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
            self.list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 16.0, Height: 16.0, MinDepth: 0.0, MaxDepth: 1.0 }]);
            self.list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: 16, bottom: 16 }]);
            self.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            self.bind();
        }

        /// The root signature and the pipeline (again: XCL's check pass binds its own).
        unsafe fn bind(&self) {
            self.list.SetGraphicsRootSignature(&self.root);
            self.list.SetPipelineState(&self.pso);
        }

        /// The list run (10 s at most); the pixels that are not 0, as (x, y), row by row.
        unsafe fn lit(&self) -> Vec<(u32, u32)> {
            let tex = self.target.GetDesc();
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0u64;
            self.dev.GetCopyableFootprints(&tex, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
            let readback = test_buffer(&self.dev, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            transition(&self.list, &self.target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            self.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            run_and_wait(&self.dev, &self.queue, &self.list, 10_000);
            let mut mapped: *mut c_void = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let pitch = footprint.Footprint.RowPitch as usize;
            let mut lit = Vec::new();
            for y in 0..16u32 {
                for x in 0..16u32 {
                    if mapped.cast::<u8>().add(y as usize * pitch + x as usize * 4).cast::<u32>().read() != 0 {
                        lit.push((x, y));
                    }
                }
            }
            readback.Unmap(0, None);
            lit
        }
    }

    /// XCL's checked draws end to end on D3DMetal (or any D3D12): six DRAW commands from the title's
    /// own buffer go through the check to an ExecuteIndirect with XCL's 16-byte signature – the two
    /// absurd ones (2^24 + 3 vertices; 22 369 622 instances of 3, over 2^26) draw nothing, the two
    /// of nothing nothing, the two sane ones draw – after a direct draw: exactly 7 pixels lit, (0,2)
    /// by the direct draw only (what it drew outlived the check's compute pass between the two).
    /// (Were nothing dropped: row 0 and column 0, about 32 pixels – some 84 million vertices, well
    /// under a second.)
    #[test]
    fn gpu_checked_indirect_draws_draw_only_sane_commands() {
        unsafe {
            let Some(px) = Pixels::new() else { return };
            // the title's own buffer: six DRAW commands of 20 bytes (a word the check does not read after each)
            let commands: [[u32; 4]; 6] = [[6, 2, 0, 0], [16_777_219, 1, 0, 0], [0, 7, 0, 0], [3, 22_369_622, 0, 0], [12, 1, 0, 0], [3, 0, 0, 0]];
            let words: Vec<u32> = commands.iter().flat_map(|c| c.iter().copied().chain([0xDEAD])).collect();
            let upload = test_upload(&px.dev, 256, &words);
            let own = test_buffer(&px.dev, 128, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            px.list.CopyBufferRegion(&own, 0, &upload, 0, 120);
            transition(&px.list, &own, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            px.start();
            // the harness: (0,0) (0,1) (0,2) lit directly, before the check
            px.list.DrawInstanced(3, 3, 0, 0);
            let key = px.allocator.as_raw() as usize;
            let c = Sanitize::prepare_command(&px.list, key, own.as_raw() as usize, 0, 20, 6, Command::Draw).unwrap().record(&px.list);
            px.bind();
            px.list.ExecuteIndirect(&c.signature, 6, &c.buffer, c.offset, None, 0);
            c.finish(&px.list);
            let lit = px.lit();
            assert!(
                [(0, 0), (0, 1), (0, 2)].iter().all(|p| lit.contains(p)),
                "the harness failed on this GPU, not the check: the direct draw lit {lit:?}"
            );
            assert_eq!(lit, vec![(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (0, 2)], "only the sane commands drew");
            drop(c);
            allocator_reset(key);
        }
    }

    /// (probe) D3D12 runs min(count, max) commands of an ExecuteIndirect with a count buffer; the
    /// checks (0021's and the draw check) keep the title's count and check `max` commands, so they
    /// rely on D3DMetal doing the same: four commands, k lighting (0,0) … (k,0), a count of 3 and a
    /// max of 2 must light 2 pixels (3: the count is not clamped – the checks need a count clamp).
    #[test]
    #[ignore = "a probe of D3DMetal (min(count, max) commands of an ExecuteIndirect); run it with --ignored"]
    fn gpu_an_indirect_draw_count_above_its_max_runs_max_commands() {
        unsafe {
            let Some(px) = Pixels::new() else { return };
            let mut words = vec![0u32; 65];
            for k in 0..4u32 {
                words[k as usize * 4..k as usize * 4 + 4].copy_from_slice(&[3 * (k + 1), 1, 0, 0]);
            }
            // the count, 256 bytes in
            words[64] = 3;
            let upload = test_upload(&px.dev, 512, &words);
            px.start();
            let sig = draw_signature(&px.dev, false).unwrap();
            px.list.ExecuteIndirect(&sig, 2, &upload, 0, &upload, 256);
            let lit = px.lit();
            assert_eq!(lit, vec![(0, 0), (1, 0)], "2 commands: min(count 3, max 2); 3 pixels: the count is not clamped to max");
        }
    }

    /// (probe) A new committed DEFAULT buffer reads zeros (what a title buffer XCL makes outside the
    /// windows holds before anything writes it); 16 bytes copied into another new one first are
    /// read back as they are (the copies work).
    #[test]
    #[ignore = "a probe of D3DMetal (does a new DEFAULT buffer read zeros?); run it with --ignored"]
    fn gpu_a_new_default_buffer_reads_zero() {
        unsafe {
            let Some(dev) = gpu() else { return };
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            const MIB: u64 = 1 << 20;
            let fresh = test_buffer(&dev, MIB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            let written = test_buffer(&dev, MIB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            let upload = test_upload(&dev, 256, &[0xABAB_ABAB; 4]);
            let readback = test_buffer(&dev, 2 * MIB, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            list.CopyBufferRegion(&written, 0, &upload, 0, 16);
            for b in [&fresh, &written] {
                transition(&list, b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
            }
            list.CopyBufferRegion(&readback, 0, &fresh, 0, MIB);
            list.CopyBufferRegion(&readback, MIB, &written, 0, MIB);
            run_and_wait(&dev, &queue, &list, 10_000);
            let mut mapped: *mut c_void = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), 2 * MIB as usize);
            let copied = bytes[MIB as usize..MIB as usize + 16].to_vec();
            let not_zero = bytes[..MIB as usize].iter().filter(|&&b| b != 0).count();
            let first = bytes[..MIB as usize].iter().position(|&b| b != 0);
            readback.Unmap(0, None);
            assert_eq!(copied, vec![0xAB; 16], "a copy into a new buffer is read back (else this probe says nothing)");
            assert_eq!(not_zero, 0, "a new DEFAULT buffer reads zeros: {not_zero} bytes are not, the first at {first:?}");
        }
    }
}
