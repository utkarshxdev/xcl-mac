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
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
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

type SignatureKey = (usize, i32);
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

/// The check's pipeline for `dev`, reading its source as a UAV (unified memory) or an SRV.
unsafe fn sanitize_pipeline(dev: &ID3D12Device, src_uav: bool) -> Result<SanitizePipeline, String> {
    static CACHE: Mutex<Option<HashMap<(usize, bool), SanitizePipeline>>> = Mutex::new(None);
    let key = (dev.as_raw() as usize, src_uav);
    if let Some(p) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(&key).cloned()) {
        return Ok(p);
    }
    let hlsl = if src_uav { format!("#define SRC_UAV 1\n{SANITIZE_HLSL}") } else { SANITIZE_HLSL.to_string() };
    let dxil = recomp::dxc::compile_cached(&hlsl, "main", "cs_6_6")?.0;
    let descriptor = |kind, reg| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 } },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 5 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        if src_uav { descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1) } else { descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0) },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default() };
    let mut blob = None;
    D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).map_err(|e| format!("serialize the indirect check's root signature: {e}"))?;
    let blob = blob.ok_or("no indirect check root signature blob")?;
    let root: ID3D12RootSignature = dev
        .CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()))
        .map_err(|e| format!("create the indirect check's root signature: {e}"))?;
    let pso = compute_pso(dev, &root, &dxil).map_err(|e| format!("create the indirect check's pipeline: {e}"))?;
    // (another thread may have made one meanwhile: the first stays – lists may have recorded it –
    // and this one, never used, goes)
    let made = SanitizePipeline { root, pso };
    let p = CACHE.lock().unwrap().get_or_insert_with(HashMap::new).entry(key).or_insert(made).clone();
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
    let out: ID3D12CommandSignature = out.ok_or("no checked dispatch signature")?;
    // (the first one made stays: lists may have recorded it)
    let s = CACHE.lock().unwrap().get_or_insert_with(HashMap::new).entry(key).or_insert(out).clone();
    Ok(s)
}

/// Where the check reads the title's arguments.
enum Source {
    /// a UMA window as a UAV (what translated programs wrote through it): window VA, offset
    Window(u64, u32),
    /// an SRV at a 16-byte aligned address, the offset from it; with the title's resource of
    /// its own when it must be read in a shader-readable state for the pass
    Srv(u64, u32, Option<ID3D12Resource>),
}

/// The check of one ExecuteIndirect, made (`prepare`: everything that can fail) before
/// anything is recorded.
pub(super) struct Sanitize {
    pipe: SanitizePipeline,
    signature: ID3D12CommandSignature,
    source: Source,
    buffer: ID3D12Resource,
    at: u64,
    max: u32,
    stride: u32,
}

/// Checked arguments: ExecuteIndirect them with `signature` from `buffer` at `offset`, then
/// `finish`.
pub(super) struct Checked {
    pub(super) signature: ID3D12CommandSignature,
    pub(super) buffer: ID3D12Resource,
    pub(super) offset: u64,
}

impl Sanitize {
    /// The check of `max` commands of `stride` bytes at console offset `offset` of `resource`,
    /// into a buffer of the recording on `allocator`.
    pub(super) unsafe fn prepare(list: &ID3D12GraphicsCommandList, allocator: usize, resource: usize, offset: u64, stride: u32, max: u32) -> Result<Self, String> {
        if max == 0 || stride < 12 || stride % 4 != 0 || offset % 4 != 0 {
            return Err("no commands, or a stride or offset the check does not read".into());
        }
        if max.div_ceil(THREADS) > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION {
            return Err("too many commands for the check's dispatch".into());
        }
        // the last command reads 12 bytes
        let bytes = u64::from(max - 1).checked_mul(u64::from(stride)).and_then(|b| b.checked_add(12)).ok_or("too many commands")?;
        let source = match source(resource, offset, bytes) {
            Some((false, va, at)) => Source::Window(va, at),
            Some((true, va, at)) => Source::Srv(va, at, None),
            None => own_source(resource, offset + real::buffer_delta(resource), bytes).ok_or("the arguments are in no buffer the check can read")?,
        };
        let mut dev = None;
        list.GetDevice(&mut dev).map_err(|e| format!("the list's device: {e}"))?;
        let dev: ID3D12Device = dev.ok_or("no device")?;
        let pipe = sanitize_pipeline(&dev, matches!(source, Source::Window(..)))?;
        let signature = dispatch_signature(&dev)?;
        let (buffer, at) = take_chunk(&dev, allocator, u64::from(max) * 12)?;
        u32::try_from(at + u64::from(max) * 12).map_err(|_| "checked arguments past 4 GB")?;
        Ok(Self { pipe, signature, source, buffer, at, max, stride })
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
        let config = [self.max, src_at, self.stride, max_groups(), self.at as u32];
        list.SetComputeRoot32BitConstants(0, config.len() as u32, config.as_ptr().cast(), 0);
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

unsafe fn packed_signature(dev: &ID3D12Device, root: &ID3D12RootSignature, sig: &Signature) -> Result<ID3D12CommandSignature, String> {
    let mut g = PACKED_SIGNATURES.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    let key = (root.as_raw() as usize, sig.action.0);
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
    let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 8 + sig.action_bytes, NumArgumentDescs: 2, pArgumentDescs: params.as_ptr(), NodeMask: 0 };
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
    patches: Vec<Patch>,
}

impl Recorded {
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
        let signature = packed_signature(&dev, root, sig)?;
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
        Ok(Recorded { signature, arguments, patches })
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
            let (count, stride, record_bytes, max) = (2u32, 20u32, 20u32, 3u32);
            let template_at = max * IO_BYTES;
            let scratch_bytes = template_at + IO_BYTES + 16;
            let src = gpu_buffer(u64::from(max * stride), D3D12_RESOURCE_STATE_COPY_DEST);
            let scratch = gpu_buffer(u64::from(scratch_bytes), D3D12_RESOURCE_STATE_COPY_DEST);
            let packed = gpu_buffer(u64::from(max * record_bytes), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let results = gpu_buffer(16, D3D12_RESOURCE_STATE_COPY_DEST);
            let readback = buffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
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
            let native_sig = packed_signature(&dev, &prep.root, &sig).unwrap();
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
            list.ExecuteIndirect(&native_sig, max, &packed, 0, &upload, 64);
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
            readback.Unmap(0, None);
            assert_eq!(actual, [11, 16, 0, 0]);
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
}
