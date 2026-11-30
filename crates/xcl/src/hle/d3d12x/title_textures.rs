//! Textures a title places in its own memory (CreatePlacedResourceX): on the console the GPU
//! samples that memory, laid out as the console's layout library says (`hle::xg`, checked
//! against the console's own). Here a PC texture holds a detiled copy: uploaded when the
//! texture is created and again before the title's next ExecuteCommandLists once the CPU wrote
//! any of its pages (unified memory and the title's graphics reservations are write-watched,
//! `gpu::uma`, `kernelx::VirtualAlloc`) – textures streamed in after creation (mips loaded
//! later, physical pages mapped in, DirectStorage) included.
//!
//! The first upload is not done when the texture is made (a title makes thousands while it
//! streams – Fortnite's render thread then spent its time in CreatePlacedResourceX and its
//! render command fences ran late): it is pending until the title's next ExecuteCommandLists,
//! where all pending and rewritten textures go in batches on one list each.
//!
//! The copy waits for the GPU on an XCL queue of the device. Memory that is not readable
//! (reserved, not mapped yet) reads as zero. GPU writes into the title's memory (copies to the
//! address) are not seen; the title's own GPU work on the texture goes to the PC texture.
//!
//! A copy starts and ends in the state the title's submitted work left the texture in: its
//! transitions of these textures are noted per PC command list as they are recorded
//! (`note_transitions`) and applied, in submission order, when the list is submitted
//! (`submitted`) – per subresource once a transition names one.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::gpu::texture::{self, Subresource};
use crate::hle::xg;

/// GetWriteWatch with atomic reset of the reported writes.
const WRITE_WATCH_FLAG_RESET: u32 = 1;
#[link(name = "kernel32")]
extern "system" {
    fn GetWriteWatch(flags: u32, base: *const c_void, size: usize, addresses: *mut *mut c_void, count: *mut usize, granularity: *mut u32) -> u32;
}

/// (device, the title's address – its bytes are read through `TitleMemory` –, layout, states,
/// `Lazy`) of an upload
type Upload = (usize, usize, Arc<xg::Texture>, Vec<D3D12_RESOURCE_STATES>, Lazy);

/// What an upload of a lazy texture (`lazy_tex`) copies.
#[derive(Clone, Copy, Default)]
struct Lazy {
    /// it is one
    lazy: bool,
    /// only what has no copy in its tiles yet: its memory is as at its last upload (what its
    /// tiles have holds it), or the title's GPU work wrote it (what they have holds that)
    fresh_only: bool,
    /// the title's GPU work writes it in this submit (`Entry::writes_now`)
    written: bool,
}

struct Entry {
    device: usize,
    /// the title's address of the texture
    va: usize,
    /// where its CPU writes are watched: `va`, or – for a texture in a GPU view of the title's
    /// CPU memory with nothing mapped there – the same offset in the CPU view
    /// (`kernelx::mirrors`). Its bytes are read page by page (`TitleMemory`): the command
    /// queue's page mappings come before this pairing
    src: usize,
    /// `va` lies in a GPU view: `src` is checked again when that view's mappings change
    in_gpu_view: bool,
    tex: Arc<xg::Texture>,
    /// the state the title's submitted work leaves the texture in (uploads leave it there):
    /// the creation state, then what its transitions give – one state for every subresource,
    /// or one per subresource (D3D12 order) while they differ
    states: Vec<D3D12_RESOURCE_STATES>,
    /// not uploaded yet (made since the last submit)
    pending: bool,
    /// the title's GPU work wrote it (CopyTextureRegion into it): its CPU view is stale from
    /// then on and no longer uploaded
    gpu_written: bool,
    /// backed by shared `vram::Pages` tiles (overlapping placements share video memory)
    placed: bool,
    /// tiles were unmapped after a different-range placement superseded this texture
    unmapped: bool,
    /// monotonic registration order (newest wins when uncovering shadowed textures)
    seq: u64,
    /// its memory is not write-watched (ordinary memory of the title – its heaps, pages it maps
    /// itself; on a host where graphics memory by protection stays the system's, `kernelx`):
    /// CPU writes are found by content (`poll_unwatched`)
    unwatched: bool,
    /// `memory_hash` of the memory at the last upload (unwatched textures)
    sent: u64,
    /// the present count when the content last changed (unwatched: it is looked at before
    /// every submit for a while after)
    changed: u64,
    /// its content changed after the first upload (unwatched: a texture the CPU keeps writing
    /// – a glyph cache, a video plane – is looked at every frame from then on)
    dynamic: bool,
    /// the title unmapped it since the last look (unwatched: it is compared before the next
    /// submit – what was written while it was mapped goes up then; a texture the title only
    /// read through the pointer, a target the GPU wrote, is the same as before and stays as it
    /// is). No more than that: a retail game maps its glyph cache once, unmaps it and writes
    /// through the pointer for the rest of the run.
    cpu_unmapped: bool,
    /// the title mapped it at least once: one it means to write (unwatched: these have a turn
    /// of their own until their content first changes)
    mapped: bool,
    /// the present count when it was made (unwatched: young textures have a turn of their own)
    made: u64,
    /// a reserved texture with tiles only where the title's memory is (`lazy_tex`)
    lazy: bool,
    /// the PC's committed size of it (lazy: what it would take committed) – `census`
    pc_bytes: u64,
    /// a lazy one the title's GPU work writes in the submit it is uploaded for (a copy or a
    /// resolve recorded since the last refresh): what that work writes is its content
    writes_now: bool,
    /// its console format (the desc's 0x20) – the view census's same-range aliases by format
    format: u32,
    /// it was made pending once after an upload whose run was never submitted (`Table::later`): a
    /// second such upload leaves it as it is – a texture whose own run fails before its submit at
    /// every try (an upload buffer of its own that cannot be made) would otherwise be detiled and
    /// tried again at every submit, with those behind it in its batch, and said only for the first
    /// failures
    later: bool,
}

/// textures waiting for their first upload
static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// raw COM pointers of the title's objects; uploads hold a reference while they run
unsafe impl Send for Entry {}

struct Table {
    /// Active PC textures (newest at each range) → its place in the title's memory
    by_res: BTreeMap<usize, Entry>,
    /// Active `(va, PC texture)` → end address (`va + size`); entries with different `(va, end)` are disjoint
    by_va: BTreeMap<(usize, usize), usize>,
    /// Older overlapped textures kept dormant until released or uncovered when a newer one is released
    shadowed: BTreeMap<usize, Entry>,
    /// Shadowed `(va, PC texture)` → end address (may overlap)
    shadowed_by_va: BTreeMap<(usize, usize), usize>,
    /// Largest byte span currently in `shadowed` (bounds range queries)
    max_shadowed_size: usize,
    /// Reactivated placements whose COM reference was unavailable during Release.
    deferred_remaps: BTreeMap<usize, u64>,
    next_seq: u64,
}

impl Table {
    const fn new() -> Self {
        Table {
            by_res: BTreeMap::new(),
            by_va: BTreeMap::new(),
            shadowed: BTreeMap::new(),
            shadowed_by_va: BTreeMap::new(),
            max_shadowed_size: 0,
            deferred_remaps: BTreeMap::new(),
            next_seq: 0,
        }
    }

    fn has_active_overlap(&self, va: usize, end: usize) -> bool {
        if let Some((_, &oend)) = self.by_va.range(..(va, 0)).next_back() {
            if oend > va {
                return true;
            }
        }
        end > va && self.by_va.range((va, 0)..(end, 0)).next().is_some()
    }

    fn active_overlaps(&self, va: usize, end: usize) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        for (&(ova, ores), &oend) in self.by_va.range(..(va, 0)).rev() {
            if oend <= va {
                break;
            }
            out.push((ova, ores, oend));
        }
        if end > va {
            for (&(ova, ores), &oend) in self.by_va.range((va, 0)..(end, 0)) {
                out.push((ova, ores, oend));
            }
        }
        out
    }

    fn shadowed_overlaps(&self, va: usize, end: usize) -> Vec<(usize, usize, usize)> {
        if self.shadowed.is_empty() || end <= va {
            return Vec::new();
        }
        let lo = va.saturating_sub(self.max_shadowed_size);
        self.shadowed_by_va
            .range((lo, 0)..(end, 0))
            .filter(|&(_, &send)| send > va)
            .map(|(&(sva, sres), &send)| (sva, sres, send))
            .collect()
    }

    /// Permanently retire active and shadowed entries overlapping `[va, end)` (used when a
    /// GPU-owned render target / depth / UAV overwrites the address range). Returns
    /// `(pending_delta, retired_count, placed_res_to_unmap)`.
    fn retire_range(&mut self, va: usize, end: usize) -> (isize, usize, Vec<usize>) {
        let (mut pending_delta, mut retired, mut to_unmap) = (0isize, 0usize, Vec::new());
        for (ova, ores, _) in self.active_overlaps(va, end) {
            self.by_va.remove(&(ova, ores));
            if let Some(old) = self.by_res.remove(&ores) {
                if old.pending {
                    pending_delta -= 1;
                }
                if old.placed && !old.unmapped {
                    to_unmap.push(ores);
                }
                retired += 1;
            }
        }
        for (sva, sres, _) in self.shadowed_overlaps(va, end) {
            self.shadowed_by_va.remove(&(sva, sres));
            if let Some(old) = self.shadowed.remove(&sres) {
                if old.placed && !old.unmapped {
                    to_unmap.push(sres);
                }
                retired += 1;
            }
        }
        if self.shadowed.is_empty() {
            self.max_shadowed_size = 0;
        }
        (pending_delta, retired, to_unmap)
    }

    /// Insert `res`, shadowing older active entries whose memory `[va, va + size)` it overlaps so
    /// dead placements never re-upload over shared `vram::Pages` tiles (two committed resources
    /// with the exact same range may coexist as format aliases). Placed entries superseded by a
    /// *different* range are returned in `to_unmap` so their unshared tiles return to the pool;
    /// exact same-range entries stay mapped because they already share every tile.
    fn insert(&mut self, res: usize, mut entry: Entry) -> (isize, Vec<usize>) {
        let va = entry.va;
        let end = va.saturating_add(entry.tex.size() as usize);
        let mut pending_delta = 0isize;
        let mut to_unmap = Vec::new();
        if let Some(old) = self.by_res.remove(&res) {
            self.by_va.remove(&(old.va, res));
            if old.pending {
                pending_delta -= 1;
            }
        }
        if let Some(old) = self.shadowed.remove(&res) {
            self.shadowed_by_va.remove(&(old.va, res));
        }
        for (ova, ores, oend) in self.active_overlaps(va, end) {
            note_overlap(va, end, ova, oend);
            if !entry.placed && ova == va && oend == end && self.by_res.get(&ores).is_some_and(|e| !e.placed) {
                continue;
            }
            self.by_va.remove(&(ova, ores));
            if let Some(mut old) = self.by_res.remove(&ores) {
                if old.pending {
                    pending_delta -= 1;
                }
                if old.placed && !old.unmapped && (ova != va || oend != end) {
                    old.unmapped = true;
                    to_unmap.push(ores);
                }
                self.max_shadowed_size = self.max_shadowed_size.max(oend.saturating_sub(ova));
                self.shadowed_by_va.insert((ova, ores), oend);
                self.shadowed.insert(ores, old);
            }
        }
        // Also release tiles of any already-shadowed exact-range sibling now overwritten by a
        // different range (e.g. A and B shared an unaligned range, then C overwrites both).
        for (sva, sres, send) in self.shadowed_overlaps(va, end) {
            if sva != va || send != end {
                if let Some(old) = self.shadowed.get_mut(&sres) {
                    if old.placed && !old.unmapped {
                        old.unmapped = true;
                        to_unmap.push(sres);
                    }
                }
            }
        }
        self.next_seq += 1;
        entry.seq = self.next_seq;
        if entry.pending {
            pending_delta += 1;
        }
        self.by_va.insert((va, res), end);
        self.by_res.insert(res, entry);
        (pending_delta, to_unmap)
    }

    /// Remove `res` on COM release, reactivating any shadowed older textures it uncovered (newest
    /// first). Returns `(was_present, pending_delta, unmapped_res_to_remap)`.
    fn remove(&mut self, res: usize) -> (bool, isize, Vec<usize>) {
        if let Some(old) = self.shadowed.remove(&res) {
            self.shadowed_by_va.remove(&(old.va, res));
            if self.shadowed.is_empty() {
                self.max_shadowed_size = 0;
            }
            return (true, 0, Vec::new());
        }
        let Some(old) = self.by_res.remove(&res) else { return (false, 0, Vec::new()) };
        self.by_va.remove(&(old.va, res));
        let mut pending_delta = if old.pending { -1 } else { 0 };
        let va = old.va;
        let end = va.saturating_add(old.tex.size() as usize);
        let mut cands: Vec<(u64, usize, usize, usize)> = self
            .shadowed_overlaps(va, end)
            .into_iter()
            .filter_map(|(sva, sres, send)| self.shadowed.get(&sres).map(|e| (e.seq, sres, sva, send)))
            .collect();
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut to_remap = Vec::new();
        for (_, sres, sva, send) in cands {
            if self.has_active_overlap(sva, send) {
                continue;
            }
            self.shadowed_by_va.remove(&(sva, sres));
            if let Some(mut e) = self.shadowed.remove(&sres) {
                if e.unmapped {
                    e.unmapped = false;
                    to_remap.push(sres);
                    if !e.gpu_written {
                        e.pending = true;
                    }
                }
                if e.pending {
                    pending_delta += 1;
                }
                self.by_va.insert((sva, sres), send);
                self.by_res.insert(sres, e);
            }
        }
        if self.shadowed.is_empty() {
            self.max_shadowed_size = 0;
        }
        (true, pending_delta, to_remap)
    }

    fn get_mut(&mut self, res: usize) -> Option<&mut Entry> {
        let Self { by_res, shadowed, .. } = self;
        by_res.get_mut(&res).or_else(|| shadowed.get_mut(&res))
    }

    /// `upload_later`'s part for texture `res` (active or shadowed), whose upload's run was never
    /// submitted: pending – uploaded at the next submit, a shadowed one when it comes back (counted
    /// then, `remove`) –, unless the title's GPU work wrote it (`note_gpu_write`: its CPU view is
    /// stale, and uploaded now it would land over what that work wrote – such a texture is not
    /// uploaded again from its memory, as `remove`'s remap keeps it), it is pending already (its turn
    /// kept), or it had this turn once (`Entry::later`). The change to `PENDING`: an active one is
    /// counted.
    fn later(&mut self, res: usize) -> isize {
        let active = self.by_res.contains_key(&res);
        let Some(e) = self.get_mut(res) else { return 0 };
        if e.gpu_written || e.pending || e.later {
            return 0;
        }
        e.later = true;
        e.pending = true;
        isize::from(active)
    }

    fn overlapping(&self, va: usize, len: usize) -> Vec<(usize, usize)> {
        self.active_overlaps(va, va.saturating_add(len)).into_iter().take(4).map(|(ova, ores, _)| (ores, ova)).collect()
    }

    /// Every entry, active and shadowed, as the view census reads it.
    fn snapshot(&self, out: &mut Vec<Kept>) {
        let kept = |(&res, e): (&usize, &Entry), shadowed: bool| Kept { res, va: e.va, size: e.tex.size(), pc: e.pc_bytes, lazy: e.lazy, shadowed };
        out.extend(self.by_res.iter().map(|x| kept(x, false)));
        out.extend(self.shadowed.iter().map(|x| kept(x, true)));
    }

    /// Same-range aliases of active entries (beyond the first at a range, as `census` counts them)
    /// by (the first's console format, the alias's): (aliases, their PC bytes).
    fn alias_pairs(&self) -> Vec<((u32, u32), u64, u64)> {
        let mut pairs: std::collections::HashMap<(u32, u32), (u64, u64)> = std::collections::HashMap::new();
        let mut first: Option<((usize, usize), u32)> = None;
        for (&(va, res), &end) in self.by_va.iter() {
            let Some(e) = self.by_res.get(&res) else { continue };
            match first {
                Some((range, format)) if range == (va, end) => {
                    let p = pairs.entry((format, e.format)).or_default();
                    p.0 += 1;
                    p.1 += e.pc_bytes;
                }
                _ => first = Some(((va, end), e.format)),
            }
        }
        pairs.into_iter().map(|(k, (n, b))| (k, n, b)).collect()
    }
}

/// A texture kept in step as the view census reads it (`snapshot`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kept {
    pub res: usize,
    /// its title address and console bytes
    pub va: usize,
    pub size: u64,
    /// the PC's committed size of it (a lazy one's too)
    pub pc: u64,
    pub lazy: bool,
    /// shadowed (an older one under a newer texture at its memory), not active
    pub shadowed: bool,
}

/// The textures kept in step now, active and shadowed, into `out` – one walk under the table's
/// lock (the view census, every 10 s off the title's threads; `census` makes the same walk).
pub(super) fn snapshot(out: &mut Vec<Kept>) {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).snapshot(out);
}

/// Same-range aliases of the active textures by console format pair (`Table::alias_pairs`).
pub(super) fn alias_pairs() -> Vec<((u32, u32), u64, u64)> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).alias_pairs()
}

/// placements over an active texture kept in step, by how they overlap it: the same range,
/// the new one covers the old, the old covers the new, partly (`census`)
static OVERLAPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn note_overlap(va: usize, end: usize, ova: usize, oend: usize) {
    let k = if (ova, oend) == (va, end) {
        0
    } else if va <= ova && oend <= end {
        1
    } else if ova <= va && end <= oend {
        2
    } else {
        3
    };
    OVERLAPS[k].fetch_add(1, Ordering::Relaxed);
}

fn adjust_pending(delta: isize) {
    #[cfg(test)]
    TEST_PENDING.with(|d| d.set(d.get() + delta));
    if delta > 0 {
        PENDING.fetch_add(delta as usize, Ordering::Relaxed);
    } else if delta < 0 {
        PENDING.fetch_sub((-delta) as usize, Ordering::Relaxed);
    }
}

// Tests: this thread's changes to `PENDING` through `adjust_pending` (other tests move `PENDING`
// from their own threads).
#[cfg(test)]
thread_local! {
    static TEST_PENDING: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
}

/// An owned reference to a texture of `TEXTURES`, taken while the caller holds it. On the Mac
/// (`mac`) only one whose vtable is XCL's (an adopted resource, read under Wine's guard – upstream
/// f7bcad5): none otherwise, said with `XCL_TRACE_UNWATCHED`. (A texture there is alive: what XCL
/// keeps by address is forgotten before the resource's final Release, under the deferred
/// releases' reference – `real::hooked_release`, `late_release`.)
unsafe fn clone_resource(res: usize, mac: bool) -> Option<ID3D12Resource> {
    let p = res as *mut c_void;
    if mac && !super::real::is_adopted_mac_texture(p) {
        if trace_unwatched() {
            static REJECTS: AtomicU64 = AtomicU64::new(0);
            let n = REJECTS.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                crate::xlog_info!("title texture trace: reference #{n} rejected for {res:#x}: no readable XCL vtable");
            }
        }
        return None;
    }
    ID3D12Resource::from_raw_borrowed(&p).cloned()
}

unsafe fn clone_resources(ptrs: &[usize], mac: bool) -> Vec<ID3D12Resource> {
    ptrs.iter().filter_map(|&res| clone_resource(res, mac)).collect()
}

/// PC texture → its place in the title's memory
static TEXTURES: Mutex<Table> = Mutex::new(Table::new());
static REMAPS_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
// The dirty-page scan consumes write-watch state for every submission thread.
// Keep the scan, pending-list update and GPU uploads together.
static REFRESH: Mutex<()> = Mutex::new(());
static TEXTURES_GEN: AtomicU64 = AtomicU64::new(0);
static TEXTURES_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// cached `watch_ranges` keyed by `(sparse::mapped_gen, TEXTURES_GEN, graphics_reservations_gen)`
static WATCH_CACHE: Mutex<Option<((u64, u64, u64), Arc<Vec<(usize, usize)>>)>> = Mutex::new(None);
/// the queue uploads go to, per device
static QUEUES: Mutex<BTreeMap<usize, ID3D12CommandQueue>> = Mutex::new(BTreeMap::new());
static UPLOADS: AtomicU64 = AtomicU64::new(0);

/// Number of textures kept in title memory and uploads done so far.
pub fn counts() -> (usize, u64) {
    (TEXTURES.lock().unwrap().by_res.len(), UPLOADS.load(Ordering::Relaxed))
}

/// A texture the title placed at `va` (its console desc `desc`; `pc_bytes` the PC's committed
/// size of it, 0: not known): kept in step with the memory.
pub(super) unsafe fn register(device: *mut c_void, res: *mut c_void, va: usize, desc: &[u8; 0x38], state: D3D12_RESOURCE_STATES, pc_bytes: u64) -> Result<(), String> {
    // (a new texture object, or the address of an old one again: its first upload is not left out)
    LAST_CONTENT.lock().unwrap().remove(&(res as usize));
    let tex = xg::Texture::new(desc).map_err(|hr| format!("layout {hr:#x}"))?;
    // the console's 32-bit 116 / 117 floats are half floats on the PC (`pc_resource_desc`): the
    // title's bytes are not the resource's texels
    if matches!(u32::from_le_bytes(desc[0x20..0x24].try_into().unwrap()), 116 | 117) {
        return Err("a console float format the PC holds as R16G16B16A16_FLOAT".into());
    }
    // Render targets and depth buffers are the GPU's (their metadata planes, empty planes) –
    // except a small single-sample colour target with texels: a retail title makes its glyph
    // caches that way (256x256 R8 with ALLOW_RENDER_TARGET, two planes) and fills them from the
    // CPU. Left to the GPU they stayed as they were made and its menus' body text lost most of
    // its letters. Such a target is uploaded like any texture when the CPU wrote its pages; one
    // the title only renders to is not CPU-written and so not uploaded over.
    // `XCL_SYNC_SMALL_TARGETS=0` turns this off.
    let small_target = {
        let (w, h) = (u64::from_le_bytes(desc[0x10..0x18].try_into().unwrap()), u32::from_le_bytes(desc[0x18..0x1c].try_into().unwrap()));
        let (samples, flags) = (u32::from_le_bytes(desc[0x24..0x28].try_into().unwrap()), u32::from_le_bytes(desc[0x30..0x34].try_into().unwrap()));
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("XCL_SYNC_SMALL_TARGETS").is_ok_and(|v| v.trim() == "0"));
        // (64x64 and up: 1x1 placeholders are not worth an entry; 0x2: a depth buffer)
        !off && w <= 1024 && h <= 1024 && w * h as u64 >= 64 * 64 && samples <= 1 && flags & 0x2 == 0
    };
    if tex.texels().is_none() || (tex.planes.len() != 1 && !small_target) {
        return Err("a render target / depth buffer".into());
    }
    if tex.planes.len() != 1 {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 2 || n.is_power_of_two() {
            crate::xlog_info!("D3D12.X: a small render target at {va:#x} ({} planes) is kept in step with the title's memory – a glyph cache the CPU fills ({n} so far)", tex.planes.len());
        }
    }
    if ID3D12Resource::from_raw_borrowed(&res).is_none() {
        return Err("no resource".into());
    }
    let src = mirror_source(va);
    if src != va {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 2 || n.is_power_of_two() {
            crate::xlog_info!("D3D12.X: a texture at {va:#x} lies in a GPU view of the title's CPU memory: kept in step with {src:#x} ({n} so far)");
        }
    }
    let in_gpu_view = crate::hle::kernelx::mirrors::source(va).is_some();
    let size = tex.size() as usize;
    if in_gpu_view && census_on() {
        note_presence(va, size);
    }
    let unwatched = crate::util::mac_host() && !is_watched(src, size);
    if unwatched {
        note_unwatched(res, src, size);
    } else if trace_unwatched() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 300 {
            crate::xlog_info!("title texture trace: texture at {va:#x}, {size} bytes – write-watched, frame {}", frame_now());
        }
    }
    let e = Entry {
        device: device as usize,
        va,
        src,
        in_gpu_view,
        tex: Arc::new(tex),
        states: vec![state],
        pending: true,
        gpu_written: false,
        placed: super::vram::is_placed_texture(res as usize),
        unmapped: false,
        seq: 0,
        unwatched,
        sent: 0,
        changed: 0,
        dynamic: false,
        cpu_unmapped: false,
        mapped: false,
        made: frame_now(),
        lazy: super::lazy_tex::is_lazy(res as usize),
        pc_bytes,
        writes_now: false,
        format: u32::from_le_bytes(desc[0x20..0x24].try_into().unwrap()),
        later: false,
    };
    let to_unmap = {
        let mut t = TEXTURES.lock().unwrap();
        let (delta, unmap_ptrs) = t.insert(res as usize, e);
        adjust_pending(delta);
        TEXTURES_LEN.store(t.by_res.len(), Ordering::Relaxed);
        clone_resources(&unmap_ptrs, crate::util::mac_host())
    };
    for r in &to_unmap {
        super::vram::unmap_superseded(r);
    }
    TEXTURES_GEN.fetch_add(1, Ordering::Release);
    Ok(())
}

/// Where a texture at `va` is read from: the CPU view behind a GPU view (`kernelx::mirrors`)
/// when nothing is mapped at `va` itself, else `va`. A physical page mapped at `va` counts
/// before its first use too, while it is still reserved memory (`kernelx::physical_page_at`).
fn mirror_source(va: usize) -> usize {
    let Some(src) = crate::hle::kernelx::mirrors::source(va) else { return va };
    if crate::hle::kernelx::physical_page_at(va) {
        return va;
    }
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let mapped = unsafe { VirtualQuery(va as *const c_void, &mut m, std::mem::size_of_val(&m)) } != 0 && m.State == MEM_COMMIT;
    if mapped { va } else { src }
}

/// Physical pages were mapped or unmapped in a GPU view since the last look: textures there
/// whose source changed (a page now mapped under one, or gone from it) read from the new one,
/// uploaded again at this submit.
fn recheck_gpu_view_sources() {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let gen = crate::hle::kernelx::gpu_view_map_gen();
    if SEEN.swap(gen, Ordering::AcqRel) == gen {
        return;
    }
    let mut changed = false;
    // (the shadowed textures too: one comes back when the texture over it goes – pending then,
    // counted in `PENDING` as it comes back, `Table::remove`)
    let mut g = TEXTURES.lock().unwrap();
    let t = &mut *g;
    // (a lazy texture's tiles all get the new place's bytes: `lazy_tex::resend`)
    for (&res, e) in t.by_res.iter_mut() {
        if recheck_source(e, true) {
            changed = true;
            if e.lazy {
                super::lazy_tex::resend(res);
            }
        }
    }
    for (&res, e) in t.shadowed.iter_mut() {
        if recheck_source(e, false) {
            changed = true;
            if e.lazy {
                super::lazy_tex::resend(res);
            }
        }
    }
    drop(g);
    if changed {
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
}

/// `e`'s source again (a texture in a GPU view): when it changed, `e` reads the new one and is
/// uploaded at the next submit (`active`: it is counted in `PENDING`; a shadowed one is when it
/// comes back). Whether it changed.
fn recheck_source(e: &mut Entry, active: bool) -> bool {
    if !e.in_gpu_view {
        return false;
    }
    let src = mirror_source(e.va);
    if src == e.src {
        return false;
    }
    e.src = src;
    e.unwatched = crate::util::mac_host() && !is_watched(src, e.tex.size() as usize);
    if !e.pending {
        e.pending = true;
        if active {
            PENDING.fetch_add(1, Ordering::Relaxed);
        }
    }
    true
}

/// The title's GPU work writes texture `res` (a copy into it): on the console the memory then
/// holds what the GPU wrote; here the CPU's view of it is stale, so it is not uploaded again
/// (a CPU write elsewhere on its pages – a neighbour, an allocator's header – would upload the
/// stale view over the copy: Fortnite's font atlas is zeros in memory, its glyphs are copied in
/// by the GPU). The first upload, if still pending, stays: it runs before the title's submit
/// that copies.
pub fn note_gpu_write(res: usize) {
    let mut t = TEXTURES.lock().unwrap();
    let active = t.by_res.contains_key(&res);
    if let Some(e) = t.get_mut(res) {
        if !e.gpu_written {
            e.gpu_written = true;
            GPU_WRITTEN.fetch_add(1, Ordering::Relaxed);
        }
        if e.lazy {
            back_whole(e, res, active);
        }
    }
}

/// The title's GPU work writes texture `res` without making it GPU-written (a resolve into it):
/// a lazy one gets tiles for all of it first.
pub fn note_gpu_write_lazy(res: usize) {
    if !super::lazy_tex::any() {
        return;
    }
    let mut t = TEXTURES.lock().unwrap();
    let active = t.by_res.contains_key(&res);
    if let Some(e) = t.get_mut(res) {
        if e.lazy {
            back_whole(e, res, active);
        }
    }
}

/// Lazy texture `e` (`res`) is written by the title's GPU work: what has no tiles gets them,
/// and the title's memory goes up into it, at the next submit – the one of that work at the
/// latest (`active`: it is counted in `PENDING`; a shadowed one is not uploaded until it comes
/// back – its write goes nowhere, counted).
fn back_whole(e: &mut Entry, res: usize, active: bool) {
    if !super::lazy_tex::force_all(res) {
        return;
    }
    e.writes_now = true;
    if !active {
        SHADOWED_LAZY_WRITES.fetch_add(1, Ordering::Relaxed);
    }
    if !e.pending {
        e.pending = true;
        if active {
            PENDING.fetch_add(1, Ordering::Relaxed);
        }
    }
}

static GPU_WRITTEN: AtomicU64 = AtomicU64::new(0);
/// GPU writes into lazy textures that were shadowed (`back_whole`)
static SHADOWED_LAZY_WRITES: AtomicU64 = AtomicU64::new(0);

/// The title unmapped texture `res` (`Map` gave it the texture's place in its memory,
/// `real::res_map`): one it means to write. In memory that is not write-watched it is compared
/// before the next submit and has its turn among the mapped from now on (`pick`).
pub fn note_unmap(res: usize) {
    let mut t = TEXTURES.lock().unwrap();
    let Some(e) = t.get_mut(res) else { return };
    e.mapped = true;
    e.cpu_unmapped = true;
    static N: AtomicU64 = AtomicU64::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    if trace_unwatched() && (k < 60 || k.is_power_of_two()) {
        crate::xlog_info!("title texture trace: Unmap #{k} of the texture at {:#x} ({} bytes), frame {}", e.va, e.tex.size(), frame_now());
    }
}

/// The textures kept in step whose memory `[va, va + len)` overlaps (PC texture, its address).
pub fn overlapping(va: usize, len: usize) -> Vec<(usize, usize)> {
    TEXTURES.lock().unwrap().overlapping(va, len)
}

/// A GPU-owned placement (render target / depth / UAV) now occupies `[va, va + len)`: retire
/// superseded sampled textures there so CPU dirty scans do not upload over the shared tiles and
/// any unshared extra tiles return to the pool.
pub(super) unsafe fn retire_overlapping(va: usize, len: usize) {
    if !any() || len == 0 {
        return;
    }
    let (retired, to_unmap) = {
        let mut t = TEXTURES.lock().unwrap();
        let (delta, retired, unmap_ptrs) = t.retire_range(va, va.saturating_add(len));
        adjust_pending(delta);
        TEXTURES_LEN.store(t.by_res.len(), Ordering::Relaxed);
        (retired, clone_resources(&unmap_ptrs, crate::util::mac_host()))
    };
    for r in &to_unmap {
        super::vram::unmap_superseded(r);
    }
    if retired > 0 {
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
}

/// The PC texture was released for good.
pub fn forget(res: usize) {
    LAST_CONTENT.lock().unwrap().remove(&res);
    let (removed, to_remap) = {
        let mut t = TEXTURES.lock().unwrap();
        t.deferred_remaps.remove(&res);
        let (removed, delta, remap_ptrs) = t.remove(res);
        adjust_pending(delta);
        TEXTURES_LEN.store(t.by_res.len(), Ordering::Relaxed);
        let mac = crate::util::mac_host();
        let mut to_remap = Vec::new();
        for res in remap_ptrs {
            if let Some(r) = unsafe { clone_resource(res, mac) } {
                t.deferred_remaps.remove(&res);
                to_remap.push(r);
            } else if mac {
                // no reference to take (`clone_resource`): again before the next submit while
                // the placement is still active with the same identity
                let seq = t.by_res[&res].seq;
                t.deferred_remaps.insert(res, seq);
            }
        }
        REMAPS_PENDING.store(!t.deferred_remaps.is_empty(), Ordering::Release);
        (removed, to_remap)
    };
    for r in &to_remap {
        unsafe {
            super::vram::remap_if_unmapped(r);
        }
    }
    if removed {
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
}

unsafe fn retry_deferred_remaps() {
    if !REMAPS_PENDING.load(Ordering::Acquire) {
        return;
    }
    let to_remap = {
        let mut t = TEXTURES.lock().unwrap();
        let Table { by_res, deferred_remaps, .. } = &mut *t;
        let mut to_remap = Vec::new();
        deferred_remaps.retain(|&res, &mut seq| {
            if !by_res.get(&res).is_some_and(|entry| entry.seq == seq) {
                return false;
            }
            let Some(r) = clone_resource(res, true) else { return true };
            to_remap.push(r);
            false
        });
        REMAPS_PENDING.store(!deferred_remaps.is_empty(), Ordering::Release);
        to_remap
    };
    for r in &to_remap {
        super::vram::remap_if_unmapped(r);
    }
}

/// The title-memory address of a texture kept in step with it.
pub fn address(res: usize) -> Option<usize> {
    let t = TEXTURES.lock().unwrap();
    t.by_res.get(&res).or_else(|| t.shadowed.get(&res)).map(|e| e.va)
}

/// (texture, subresource or ALL_SUBRESOURCES, state after) of a transition the title recorded
type Transition = (usize, u32, D3D12_RESOURCE_STATES);

/// PC command list → the transitions of textures kept in step it recorded since it was made or
/// last reset, in order. They apply when the list is submitted – each time: a closed list may
/// run again.
static LIST_NOTES: Mutex<BTreeMap<usize, Vec<Transition>>> = Mutex::new(BTreeMap::new());

/// Whether any texture is kept in step (callers skip collecting transitions otherwise).
pub fn any() -> bool {
    TEXTURES_LEN.load(Ordering::Relaxed) != 0
}

/// The title recorded `transitions` on PC list `list`: those of textures kept in step are noted
/// for when the list is submitted.
pub fn note_transitions(list: usize, transitions: &[Transition]) {
    if !any() || transitions.is_empty() {
        return;
    }
    let kept: Vec<Transition> = {
        let t = TEXTURES.lock().unwrap();
        transitions.iter().filter(|(r, _, _)| t.by_res.contains_key(r) || t.shadowed.contains_key(r)).copied().collect()
    };
    if !kept.is_empty() {
        LIST_NOTES.lock().unwrap().entry(list).or_default().extend(kept);
    }
}

/// PC list `list` starts a new recording (made, reset, released): its noted transitions go.
pub fn list_reset(list: usize) {
    let mut g = LIST_NOTES.lock().unwrap();
    if !g.is_empty() {
        g.remove(&list);
    }
}

/// The PC lists `lists` were submitted, in this order: the textures kept in step are in the
/// states their transitions leave them in.
pub fn submitted(lists: &[*mut c_void]) {
    let notes: Vec<Transition> = {
        let g = LIST_NOTES.lock().unwrap();
        if g.is_empty() {
            return;
        }
        lists.iter().filter_map(|&l| g.get(&(l as usize))).flatten().copied().collect()
    };
    if notes.is_empty() {
        return;
    }
    let mut t = TEXTURES.lock().unwrap();
    for (res, sub, after) in notes {
        if let Some(e) = t.get_mut(res) {
            let n = subresource_count(&e.tex);
            apply_transition(&mut e.states, n, sub, after);
        }
    }
}

/// Subresources of a texture kept in step (as `subresources` makes them).
fn subresource_count(tex: &xg::Texture) -> usize {
    tex.texels().map_or(1, |s| s.array as usize * s.chain.levels.len())
}

/// `states` (one for all `n` subresources, or one each) after a transition of subresource `sub`
/// (or all of them) to `after`; a subresource the texture does not have is ignored.
fn apply_transition(states: &mut Vec<D3D12_RESOURCE_STATES>, n: usize, sub: u32, after: D3D12_RESOURCE_STATES) {
    if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || (n <= 1 && sub == 0) {
        *states = vec![after];
        return;
    }
    let k = sub as usize;
    if k >= n {
        return;
    }
    if states.len() != n {
        *states = vec![states[0]; n];
    }
    states[k] = after;
    if states.iter().all(|&s| s == after) {
        states.truncate(1);
    }
}

thread_local! {
    /// XCL's own submits on this thread (texture uploads): they read no title memory on the GPU,
    /// so they do not look for CPU writes first – that look is the title's submits' job
    static BUSY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Reusable `GetWriteWatch` output buffer (avoids 128 KiB alloc+zero+free per submit).
    static WATCH_BUF: std::cell::RefCell<Vec<*mut c_void>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable dirty page list for `refresh_once`.
    static DIRTY_BUF: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn cached_watch_ranges(u: &crate::gpu::uma::Uma) -> Arc<Vec<(usize, usize)>> {
    let key = (
        super::sparse::mapped_gen(),
        TEXTURES_GEN.load(Ordering::Acquire),
        crate::hle::kernelx::graphics_reservations_gen(),
    );
    {
        let g = WATCH_CACHE.lock().unwrap();
        if let Some((k, ref ranges)) = *g {
            if k == key {
                return Arc::clone(ranges);
            }
        }
    }
    // Recompute the watched ranges (textures kept in step + mapped sparse tiles clipped to
    // write-watched regions) only when the set of textures, tiles, or reservations changed.
    let mut regions = u.watch_regions();
    regions.extend(crate::hle::kernelx::graphics_reservations());
    let mut wanted: Vec<(usize, usize)> = TEXTURES.lock().unwrap().by_res.values().map(|e| (e.src & !0xFFF, (e.src + e.tex.size() as usize + 0xFFF) & !0xFFF)).collect();
    wanted.extend(super::sparse::mapped_ranges());
    let computed = Arc::new(watch_ranges(&regions, wanted));
    *WATCH_CACHE.lock().unwrap() = Some((key, Arc::clone(&computed)));
    computed
}

/// Run `f` as XCL's own GPU work: ExecuteCommandLists inside it does not refresh.
pub(super) fn own_work<R>(f: impl FnOnce() -> R) -> R {
    let was = BUSY.with(|b| b.replace(true));
    let r = f();
    BUSY.with(|b| b.set(was));
    r
}

/// Whether the current thread is inside XCL's own internal GPU setup/upload/readback work.
pub(super) fn is_own_work() -> bool {
    BUSY.with(|b| b.get())
}

/// Before the title's GPU work: textures whose memory the CPU wrote since the last look are
/// uploaded again.
pub(super) unsafe fn refresh(queue: *mut c_void) {
    // the uploads' own ExecuteCommandLists come back here
    if BUSY.with(|b| b.get()) {
        return;
    }
    let _refresh = REFRESH.lock().unwrap();
    own_work(|| refresh_once(queue));
}

/// The pages of `[base, base + size)` written since the last look, added to `dirty` and reset
/// (`page`: their size). A full `buf` goes on after the last page it reported: starting again at
/// `base` walked the pages already reset each time (4 GiB with every page written: 105 ms a
/// look, 47 ms going on).
unsafe fn take_written(base: usize, size: usize, buf: &mut [*mut c_void], dirty: &mut Vec<usize>, page: &mut u32) {
    let end = base + size;
    let mut at = base;
    while at < end {
        let mut n = buf.len();
        if GetWriteWatch(WRITE_WATCH_FLAG_RESET, at as *const c_void, end - at, buf.as_mut_ptr(), &mut n, page) != 0 {
            break;
        }
        dirty.extend(buf[..n].iter().map(|&p| p as usize));
        if n == 0 || n < buf.len() {
            break;
        }
        at = buf[n - 1] as usize + *page as usize;
    }
}

unsafe fn refresh_once(queue: *mut c_void) {
    let Some(u) = crate::gpu::uma::get() else { return };
    let sparse = u.has_sparse();
    if !sparse && TEXTURES_LEN.load(Ordering::Relaxed) == 0 {
        return;
    }
    retry_deferred_remaps();
    recheck_gpu_view_sources();
    // lazy textures some of whose groups got no tiles, that their pool can serve now (uploaded
    // first, below); one not uploaded now is not tried again for them
    let woken = super::lazy_tex::retries();
    for &res in &woken {
        if !make_pending(res) {
            super::lazy_tex::forget_short(res);
        }
    }
    let watch_t0 = std::time::Instant::now();
    let mut page = 0x1000u32;
    let ranges = cached_watch_ranges(u);
    let dirty_len = DIRTY_BUF.with(|dcell| {
        let mut dirty = dcell.borrow_mut();
        dirty.clear();
        WATCH_BUF.with(|wcell| {
            let mut buf = wcell.borrow_mut();
            if buf.len() < 16384 {
                buf.resize(16384, std::ptr::null_mut());
            }
            for &(base, size) in ranges.iter() {
                take_written(base, size, &mut buf, &mut dirty, &mut page);
            }
        });
        dirty.sort_unstable();
        dirty.len()
    });
    super::sparse::note_watch(watch_t0.elapsed(), dirty_len);
    if super::present::trace_frame() {
        // every 600th look: what the CPU's view of a few textures holds now (does the title's
        // data reach the address at all, and is the texture still kept in step?)
        static LOOKS: AtomicU64 = AtomicU64::new(0);
        if LOOKS.fetch_add(1, Ordering::Relaxed) % 600 == 599 {
            let t = TEXTURES.lock().unwrap();
            // 16 samples of 4 KiB over the whole texture (GFX10 keeps the small levels first,
            // level 0 last)
            let content = |e: &Entry| -> usize {
                let size = e.tex.size() as usize;
                (0..16usize)
                    .map(|k| e.src + (size.saturating_sub(4096)) * k / 15)
                    .filter(|&a| crate::gpu::shader::readable(a, 4096))
                    .map(|a| std::slice::from_raw_parts(a as *const u8, 4096).iter().filter(|&&b| b != 0).count())
                    .sum()
            };
            let (mut with, mut without) = (0, 0);
            let mut shown = 0;
            for e in t.by_res.values() {
                let c = content(e);
                if c > 0 { with += 1 } else { without += 1 }
                if c > 0 && shown < 4 {
                    shown += 1;
                    crate::xlog_info!("frame trace: title texture at {:#x} ({} bytes) has data in memory ({c} of 65536 sampled bytes); GPU-written {}", e.va, e.tex.size(), e.gpu_written);
                }
            }
            crate::xlog_info!("frame trace: title textures: {with} with data in memory, {without} all zero; {dirty_len} dirty pages this look");
        }
    }
    // the title's own memory: what the CPU wrote goes to its video memory first
    if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
        DIRTY_BUF.with(|dcell| {
            let dirty = dcell.borrow();
            super::sparse::before_execute(q, &dirty, page as usize);
            super::vram::before_execute(q);
        });
    }
    // textures in memory that is not write-watched: by content
    let on_mac = crate::util::mac_host();
    if trace_unwatched() {
        static LOGGED_REFRESH: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        LOGGED_REFRESH.get_or_init(|| {
            crate::xlog_info!("title texture trace: Mac content polling {on_mac}, skip unchanged uploads {}", unchanged_skip());
        });
    }
    let mut todo = if on_mac { poll_unwatched() } else { Vec::new() };
    if dirty_len == 0 && PENDING.load(Ordering::Relaxed) == 0 {
        upload_all(todo);
        return;
    }
    // textures made since the last submit and those with a written page; a reference each
    // while they are uploaded
    let first: Vec<(ID3D12Resource, Upload)> = DIRTY_BUF.with(|dcell| {
        let dirty = dcell.borrow();
        let mut t = TEXTURES.lock().unwrap();
        t.by_res
            .iter_mut()
            .filter(|(_, e)| {
                if e.pending {
                    return true;
                }
                if e.gpu_written || e.unwatched {
                    return false;
                }
                let i = dirty.partition_point(|&p| p + page as usize <= e.src);
                dirty.get(i).is_some_and(|&p| p < e.src + e.tex.size() as usize)
            })
            .filter_map(|(&res, e)| {
                // (a texture no reference can be taken of – `clone_resource` – stays pending for the
                // next submit; upstream 692d902)
                let r = clone_resource(res, on_mac && e.unwatched)?;
                // (its memory as at its last upload: a lazy texture's tiles hold it – only what has
                // none, or no copy yet, is copied)
                let mut unchanged = false;
                if e.pending {
                    e.pending = false;
                    PENDING.fetch_sub(1, Ordering::Relaxed);
                    if e.unwatched {
                        // what goes up now is what later looks compare with
                        let h = memory_hash(e.va, e.tex.size() as usize);
                        unchanged = h == e.sent;
                        e.sent = h;
                    } else {
                        let i = dirty.partition_point(|&p| p + page as usize <= e.src);
                        unchanged = !dirty.get(i).is_some_and(|&p| p < e.src + e.tex.size() as usize);
                    }
                }
                let lazy = Lazy { lazy: e.lazy, fresh_only: e.lazy && (e.gpu_written || unchanged), written: e.lazy && std::mem::take(&mut e.writes_now) };
                let source = if on_mac { e.va } else { e.src };
                Some((r, (e.device, source, Arc::clone(&e.tex), e.states.clone(), lazy)))
            })
            .collect()
    });
    // (a texture in both lists goes once)
    todo.retain(|(r, _)| !first.iter().any(|(f, _)| f.as_raw() == r.as_raw()));
    todo.extend(first);
    // the woken lazy textures first, oldest first: the free tiles were counted out for them
    if !woken.is_empty() {
        let rank: std::collections::HashMap<usize, usize> = woken.iter().enumerate().map(|(k, &r)| (r, k)).collect();
        todo.sort_by_key(|(r, _)| rank.get(&(r.as_raw() as usize)).copied().unwrap_or(usize::MAX));
    }
    upload_all(todo);
}

/// texture → `content_hash` of its memory at its last upload
static LAST_CONTENT: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());
static UNCHANGED: AtomicU64 = AtomicU64::new(0);

/// `XCL_TEXTURE_SKIP_UNCHANGED=0` uploads a texture whenever its pages were written, as before;
/// `=1` leaves unchanged ones out. Unset: left out everywhere but on a Mac (`util::mac_host`).
/// There a retail game's frame is one flat grey from its first picture on with the skip (the
/// sign-in screen, the video, every menu) and as it should be without – seen in two runs of
/// one build; which upload it is that must go up again with the same bytes is not known. Little
/// is lost there: textures in memory that is not write-watched – all of the title's own on that
/// host – go up when their content changed (`poll_unwatched`), not when a page was written.
fn unchanged_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("XCL_TEXTURE_SKIP_UNCHANGED") {
        Ok(v) => v.trim() != "0",
        Err(_) => !crate::util::mac_host(),
    })
}

/// Whether texture `res` was last uploaded from memory with hash `h`; `h` is remembered as its
/// content from here on (the caller uploads it when this is false).
fn same_as_last_upload(res: usize, h: u64) -> bool {
    LAST_CONTENT.lock().unwrap().insert(res, h) == Some(h)
}

/// A 64-bit hash of `b` for "the same bytes as before" (four lanes of multiply-rotate over
/// 8-byte words: gigabytes a second; not for anything adversarial).
fn content_hash(b: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = [K, K.rotate_left(17), K.rotate_left(31), K.rotate_left(47)];
    let mut chunks = b.chunks_exact(32);
    for c in &mut chunks {
        for (k, lane) in h.iter_mut().enumerate() {
            let v = u64::from_le_bytes(c[k * 8..k * 8 + 8].try_into().unwrap());
            *lane = (*lane ^ v).wrapping_mul(K).rotate_left(29);
        }
    }
    let mut tail = b.len() as u64;
    for (k, &x) in chunks.remainder().iter().enumerate() {
        tail = (tail ^ ((x as u64) << (8 * (k % 8)))).wrapping_mul(K).rotate_left(23);
    }
    h.iter().fold(tail, |a, &l| (a ^ l).wrapping_mul(K).rotate_left(27))
}

/// The count of presented frames (the clock of `poll_unwatched`).
fn frame_now() -> u64 {
    super::present::counters().1
}

/// Whether `[va, va + size)` lies in write-watched memory (a unified-memory window or one of the
/// title's graphics reservations): `GetWriteWatch` finds the CPU's writes there.
fn is_watched(va: usize, size: usize) -> bool {
    let Some(u) = crate::gpu::uma::get() else { return false };
    let inside = |&(b, n): &(usize, usize)| b <= va && va + size <= b + n;
    u.watch_regions().iter().any(inside) || crate::hle::kernelx::graphics_reservations().iter().any(inside)
}

/// `XCL_TRACE_TITLE_TEXTURES=1`: every texture in memory that is not write-watched and every
/// upload after a change of its content is logged (the first 2000 / 600), and every 256th
/// look's totals.
pub(super) fn trace_unwatched() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XCL_TRACE_TITLE_TEXTURES").is_some())
}

fn note_unwatched(res: *mut c_void, va: usize, size: usize) {
    static N: AtomicU64 = AtomicU64::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    if k == 0 {
        crate::xlog_info!("title texture: textures in memory that is not write-watched (first at {va:#x}, {size} bytes) are compared with what was last uploaded before the title's submits");
    }
    if trace_unwatched() && k < 2000 {
        let d = unsafe { ID3D12Resource::from_raw_borrowed(&res).map(|r| r.GetDesc()) };
        crate::xlog_info!(
            "title texture trace: #{k} at {va:#x}, {size} bytes, {:?} (dimension, width, height, depth / array, mips, format, flags) – not write-watched, frame {}",
            d.map(|d| (d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0)),
            frame_now()
        );
    }
}

/// A texture is looked at before every submit for this many presented frames after its content
/// last changed (a glyph cache while a page comes up, a streamed texture being filled).
const HOT_FRAMES: u64 = 16;
/// bytes of such textures compared before one submit at most (the rest wait their turn)
const HOT_BYTES: usize = 64 << 20;
/// bytes of the textures that never changed compared before one submit, in turn (at least one
/// texture): one is looked at again after (their bytes / this) submits – with a retail game's
/// front end, 970 MiB in 815 textures, after about 160 frames. There are three turns of this
/// size: the textures the title mapped (it means to write them: a glyph cache is found within
/// a few frames of its first glyphs), those made in the last `YOUNG_FRAMES` frames (one filled
/// after it was made shows sooner), and the rest.
const TURN_BYTES: usize = 2 << 20;
const YOUNG_FRAMES: u64 = 300;
/// A texture in a GPU view of the title's memory (a page pool's: streamed textures) whose
/// content changed is looked at once a frame for this many presented frames after its last
/// change, then in turn again: what fills these is streaming (a few writes, then none), and a
/// front end has hundreds of MiB of them.
const POOL_FRAMES: u64 = 60;

/// What `pick` needs of a texture in memory that is not write-watched.
#[derive(Clone, Copy)]
struct Seen {
    /// its key in `TEXTURES` (the turns go by it)
    key: usize,
    size: usize,
    dynamic: bool,
    mapped: bool,
    /// unmapped since the last look
    now: bool,
    changed: u64,
    made: u64,
    /// placed in a GPU view of the title's memory (streamed textures: `POOL_FRAMES`)
    pool: bool,
}

/// The textures of `all` (ascending keys) to compare before this submit, as indices: those
/// just unmapped or whose content changed in the last `HOT_FRAMES` frames (a GPU view's: in
/// this frame only – once a frame is what streaming needs); at a frame's first submit (`new_frame`) those
/// that ever changed (a GPU view's: in the last `POOL_FRAMES` frames, `poll_unwatched`); and
/// of each turn (`cursors`: the key each stopped at) the next `TURN_BYTES`, at least one texture.
fn pick(all: &[Seen], frame: u64, new_frame: bool, cursors: &mut [usize; 3]) -> Vec<usize> {
    let mut look = Vec::new();
    let mut hot_bytes = 0usize;
    // (the rest, the young, the mapped)
    let mut turns: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (i, e) in all.iter().enumerate() {
        let turn = if e.mapped {
            2
        } else if frame.saturating_sub(e.made) < YOUNG_FRAMES {
            1
        } else {
            0
        };
        // (a GPU view's: for the rest of the frame it changed in – what is written in two steps
        // within a frame is complete at its last submit –, then once a frame)
        let hot = e.dynamic && if e.pool { e.changed == frame } else { frame.saturating_sub(e.changed) < HOT_FRAMES };
        if e.now || hot || (e.dynamic && new_frame) {
            if e.now || hot_bytes + e.size <= HOT_BYTES {
                hot_bytes += e.size;
                look.push(i);
            } else {
                turns[turn].push(i);
            }
        } else if !e.dynamic {
            turns[turn].push(i);
        }
    }
    for (turn, cursor) in turns.iter().zip(cursors.iter_mut()) {
        let start = turn.partition_point(|&i| all[i].key <= *cursor);
        let mut bytes = 0usize;
        for k in 0..turn.len() {
            let i = turn[(start + k) % turn.len()];
            if k > 0 && bytes + all[i].size > TURN_BYTES {
                break;
            }
            bytes += all[i].size;
            *cursor = all[i].key;
            look.push(i);
        }
    }
    look
}

/// A hash of `len` bytes at `at` for telling a change: four chains of 64-bit words (each step a
/// bijection of its chain, so a change within one word always shows). The bytes are the ones an
/// upload reads (`TitleMemory`): in a GPU view the page the GPU's mapping or the CPU view has
/// there, else the address itself; what is nowhere (not committed, not readable, a view with no
/// page) counts by its length only – an upload reads it as zero.
unsafe fn memory_hash(at: usize, len: usize) -> u64 {
    memory_hash_in(&mut TitleMemory::new(), at, len)
}

#[cfg(test)]
pub(super) unsafe fn memory_hash_for_tests(at: usize, len: usize) -> u64 {
    memory_hash(at, len)
}

/// `memory_hash` with the places of memory found so far (`memory`): one look at many textures
/// asks Windows about a region once.
unsafe fn memory_hash_in(memory: &mut TitleMemory, at: usize, len: usize) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let Some(limit) = at.checked_add(len) else { return 0 };
    let mut l = [K, K.rotate_left(13), K.rotate_left(29), K.rotate_left(47)];
    let mut snapshot = [0u8; TitleMemory::PAGE];
    let mut p = at;
    while p < limit {
        let (src, same) = memory.locate(p);
        let n = same.min(limit - p);
        if src != 0 && copy_committed_region(src, snapshot.as_mut_ptr(), n) {
            let mut chunks = snapshot[..n].chunks_exact(32);
            for c in &mut chunks {
                for (i, lane) in l.iter_mut().enumerate() {
                    let w = u64::from_le_bytes(c[8 * i..8 * i + 8].try_into().unwrap());
                    *lane = (*lane ^ w).wrapping_mul(K).rotate_left(29);
                }
            }
            for (i, &x) in chunks.remainder().iter().enumerate() {
                l[i & 3] = (l[i & 3] ^ x as u64).wrapping_mul(K).rotate_left(29);
            }
        } else {
            l[0] = (l[0] ^ n as u64 ^ 0x5555).wrapping_mul(K).rotate_left(29);
        }
        p += n;
    }
    let mut h = l[0];
    for x in &l[1..] {
        h = (h.rotate_left(23) ^ x).wrapping_mul(K);
    }
    h ^ h >> 31
}

/// looks of `poll_unwatched` that compared something, the bytes they hashed, the time that took
/// and the uploads that followed a change
static LOOKS: AtomicU64 = AtomicU64::new(0);
static HASHED: AtomicU64 = AtomicU64::new(0);
static NANOS: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);

/// What keeping title textures in step cost since this was last asked (the frame rate's log
/// line asks every 300 frames), as text: the content comparison (looks, MiB hashed, ms, uploads
/// after a change) and all uploads (MiB, ms).
pub fn cost_since_last() -> String {
    static LAST: Mutex<[u64; 6]> = Mutex::new([0; 6]);
    let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let now = [l(&LOOKS), l(&HASHED), l(&NANOS), l(&CHANGED), l(&UPLOAD_BYTES), l(&UPLOAD_NANOS)];
    let mut last = LAST.lock().unwrap();
    let d: Vec<u64> = now.iter().zip(last.iter()).map(|(n, o)| n.saturating_sub(*o)).collect();
    *last = now;
    format!("{} looks compared {} MiB in {} ms ({} changed); uploads {} MiB in {} ms", d[0], d[1] >> 20, d[2] / 1_000_000, d[3], d[4] >> 20, d[5] / 1_000_000)
}

/// Textures in memory that is not write-watched whose content differs from what was last
/// uploaded. Those that changed in the last `HOT_FRAMES` frames are compared before every
/// submit (what a list of this submit samples is complete by now – on the console the GPU reads
/// the same memory); those that ever changed after their first upload before the first submit
/// of every frame; the others in turn (`pick`).
unsafe fn poll_unwatched() -> Vec<(ID3D12Resource, Upload)> {
    static LAST_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static UNWATCHED: AtomicU64 = AtomicU64::new(0);
    static CURSORS: Mutex<[usize; 3]> = Mutex::new([0; 3]);
    let frame = frame_now();
    let new_frame = LAST_FRAME.swap(frame, Ordering::Relaxed) != frame;
    // (texture, registration sequence, address, bytes, hash last sent)
    let (look, count, total) = {
        let mut t = TEXTURES.lock().unwrap();
        let mut all: Vec<Seen> = Vec::new();
        let mut places = Vec::new();
        for (&res, e) in t.by_res.iter_mut() {
            if !e.unwatched || e.pending || e.gpu_written {
                continue;
            }
            let now = std::mem::take(&mut e.cpu_unmapped);
            let size = e.tex.size() as usize;
            let pool = e.in_gpu_view || super::gpu_views::in_range(e.va, size);
            if pool && e.dynamic && frame.saturating_sub(e.changed) >= POOL_FRAMES {
                // streamed in and quiet since: back to its turn
                e.dynamic = false;
            }
            all.push(Seen { key: res, size, dynamic: e.dynamic, mapped: e.mapped, now, changed: e.changed, made: e.made, pool });
            places.push((e.seq, e.va, e.sent));
        }
        let picked = pick(&all, frame, new_frame, &mut CURSORS.lock().unwrap());
        if picked.is_empty() && trace_unwatched() {
            static EMPTY_LOOKS: AtomicU64 = AtomicU64::new(0);
            let n = EMPTY_LOOKS.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                let pending = t.by_res.values().filter(|e| e.pending).count();
                let gpu_written = t.by_res.values().filter(|e| e.gpu_written).count();
                let unwatched = t.by_res.values().filter(|e| e.unwatched).count();
                crate::xlog_info!(
                    "title texture trace: empty content look #{n}, frame {frame}: {} active, {unwatched} unwatched, {pending} pending, {gpu_written} GPU-written, {} eligible",
                    t.by_res.len(), all.len()
                );
            }
        }
        let look: Vec<_> = picked.into_iter().map(|i| {
            let (seq, va, sent) = places[i];
            (all[i].key, seq, va, all[i].size, sent)
        }).collect();
        (look, all.len(), all.iter().map(|e| e.size).sum::<usize>())
    };
    UNWATCHED.store(count as u64, Ordering::Relaxed);
    if look.is_empty() {
        return Vec::new();
    }
    let t0 = std::time::Instant::now();
    let mut changed = Vec::new();
    let mut hashed = 0usize;
    let mut memory = TitleMemory::new();
    for &(res, seq, va, size, sent) in &look {
        let h = memory_hash_in(&mut memory, va, size);
        hashed += size;
        if h != sent {
            changed.push((res, seq, h));
        }
    }
    HASHED.fetch_add(hashed as u64, Ordering::Relaxed);
    NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let looks = LOOKS.fetch_add(1, Ordering::Relaxed) + 1;
    if trace_unwatched() && looks % 256 == 0 {
        crate::xlog_info!(
            "title texture trace: {looks} looks at textures in unwatched memory ({count} textures, {} KiB): {} MiB compared in {} ms, {} uploads after a change; all uploads {} MiB in {} ms; frame {frame}",
            total >> 10,
            HASHED.load(Ordering::Relaxed) >> 20,
            NANOS.load(Ordering::Relaxed) / 1_000_000,
            CHANGED.load(Ordering::Relaxed),
            UPLOAD_BYTES.load(Ordering::Relaxed) >> 20,
            UPLOAD_NANOS.load(Ordering::Relaxed) / 1_000_000
        );
    }
    if changed.is_empty() {
        return Vec::new();
    }
    let mut t = TEXTURES.lock().unwrap();
    changed
        .into_iter()
        .filter_map(|(res, seq, h)| {
            let e = t.by_res.get_mut(&res)?;
            if e.seq != seq || !e.unwatched || e.pending || e.gpu_written {
                return None;
            }
            let r = clone_resource(res, true)?;
            e.sent = h;
            e.changed = frame;
            e.dynamic = true;
            let k = CHANGED.fetch_add(1, Ordering::Relaxed);
            if trace_unwatched() && (k < 600 || k.is_power_of_two()) {
                let d = r.GetDesc();
                crate::xlog_info!("title texture trace: content of the texture at {:#x} ({}x{} format {}, {} bytes) changed – upload #{k}, frame {frame}", e.va, d.Width, d.Height, d.Format.0, e.tex.size());
            }
            Some((r, (e.device, e.va, Arc::clone(&e.tex), e.states.clone(), Lazy { lazy: e.lazy, ..Lazy::default() })))
        })
        .collect()
}

/// Textures of one upload list at most (upstream: a list holds a bounded number of copies); its
/// bytes are bounded by `texture::batch_bytes()`.
const BATCH_ITEMS: usize = 256;

/// Whether a texture of `next_bytes` on `next_device` joins a batch of `count` textures and `bytes`
/// on `device`: at most `BATCH_ITEMS` textures of one device and `cap` bytes – an empty batch takes
/// its first texture even past the cap.
fn batch_fits(count: usize, bytes: usize, device: usize, next_device: usize, next_bytes: usize, cap: usize) -> bool {
    count == 0 || (count < BATCH_ITEMS && device == next_device && bytes.saturating_add(next_bytes) <= cap)
}

/// The uploads `todo`, in batches of up to `texture::batch_bytes()` of console memory – the upload
/// staging cap, 128 MiB (`XCL_UPLOAD_STAGING_MB`; 256 MiB before 0023.2) – and `BATCH_ITEMS`
/// textures, each in runs of at most the cap on the PC (one list and one wait each:
/// `texture::upload_batch_masked_run`).
unsafe fn upload_all(todo: Vec<(ID3D12Resource, Upload)>) {
    static N: AtomicU64 = AtomicU64::new(0);
    if todo.is_empty() {
        return;
    }
    for (r, u) in &todo {
        if crate::hle::kernelx::traced_range(u.1, 1) {
            let (data, all) = read_memory(u.1, (u.2.size() as usize).min(0x1_0000));
            crate::xlog_info!(
                "[trace] title texture upload into {:p} from {:#x} ({} bytes): {} non-zero in its first {} (all there {all})",
                r.as_raw(),
                u.1,
                u.2.size(),
                data.iter().filter(|&&b| b != 0).count(),
                data.len()
            );
        }
    }
    let t0 = std::time::Instant::now();
    UPLOAD_BYTES.fetch_add(todo.iter().map(|(_, u)| u.2.size()).sum::<u64>(), Ordering::Relaxed);
    upload_batches(todo, &N);
    UPLOAD_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// bytes of title memory uploaded as textures and the time that took (detiling, the copy, the
/// wait for the GPU)
static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static UPLOAD_NANOS: AtomicU64 = AtomicU64::new(0);

unsafe fn upload_batches(todo: Vec<(ID3D12Resource, Upload)>, warned: &AtomicU64) {
    let warn = |e: &str| {
        if warned.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("title texture: upload failed: {e}");
        }
    };
    // where the title's memory has pages (lazy textures: which of their groups get tiles)
    let mut presence = TitleMemory::quiet();
    // console bytes of one batch at most (the upload staging cap: a batch's PC bytes can be more,
    // and its upload goes in runs of at most the cap)
    let batch_bytes = texture::batch_bytes();
    let mut todo = todo.into_iter().peekable();
    while todo.peek().is_some() {
        let mut picked: Vec<Picked> = Vec::new();
        // a lazy texture's groups to have tiles, and what it copies
        let mut wants: Vec<(Option<Vec<bool>>, Lazy)> = Vec::new();
        let mut bytes = 0usize;
        let mut device = 0usize;
        while let Some((_, (dev, _, tex, _, _))) = todo.peek() {
            if !batch_fits(picked.len(), bytes, device, *dev, tex.size() as usize, batch_bytes) {
                break;
            }
            let (r, (dev, va, tex, states, lazy)) = todo.next().unwrap();
            // a lazy texture: which groups are to have tiles – none (nothing of its memory is
            // there), or it is no longer one (released meanwhile, `lazy_tex::forget`: its tiles
            // may be another texture's already): nothing to upload
            let want = if lazy.lazy { super::lazy_tex::wanted(r.as_raw() as usize, va, &mut |p| presence.has_memory(p)) } else { None };
            if lazy.lazy && want.as_ref().is_none_or(|w| !w.iter().any(|&b| b)) {
                super::lazy_tex::note_left_out(tex.size());
                super::lazy_tex::forget_short(r.as_raw() as usize);
                continue;
            }
            // The same bytes as at this texture's last upload: nothing to do. The write watch is
            // per page and a title writes next to its textures (and rewrites what it wrote): a
            // retail title's video planes and UI targets went up again for every submit, ~25 MB
            // a presented frame where ~3 MB had changed, and the submits waited here. (Not a
            // lazy one: its upload may be to give tiles to what has none – the title's GPU work
            // writes it, or tiles came short last time – with its memory as it was.)
            if !lazy.lazy && unchanged_skip() {
                let h = content_hash(&title_bytes(va, tex.size() as usize));
                if same_as_last_upload(r.as_raw() as usize, h) {
                    let n = UNCHANGED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || (n.is_power_of_two() && n >= 1024) {
                        crate::xlog_info!("title textures: {n} uploads left out so far – the texture's memory held what it held at its last upload");
                    }
                    continue;
                }
            }
            device = dev;
            bytes += tex.size() as usize;
            picked.push((r, va, tex, states));
            wants.push((want, lazy));
        }
        if picked.is_empty() {
            continue;
        }
        let d = device as *mut c_void;
        let Some(dev) = ID3D12Device::from_raw_borrowed(&d) else { continue };
        let queue = match upload_queue(dev, device) {
            Ok(q) => q,
            Err(e) => {
                warn(&e);
                continue;
            }
        };
        // lazy textures: tiles for what is to have them, mapped on this queue before the copies
        // (on the same queue: they see them)
        let backed = own_work(|| {
            let lazy: Vec<(&ID3D12Resource, Option<&[bool]>)> = picked.iter().zip(&wants).map(|((r, _, _, _), (w, _))| (r, w.as_deref())).collect();
            super::lazy_tex::back(dev, &queue, &lazy)
        });
        // what each copies: all of it; a lazy one what has tiles – what has no copy yet when its
        // memory is as at its last upload or the title's GPU work wrote it; nothing to copy: not
        // detiled, staged nor waited for
        let mut items: Vec<(Picked, Option<Vec<bool>>, Lazy)> = Vec::with_capacity(picked.len());
        for ((p, (_, lazy)), b) in picked.into_iter().zip(wants).zip(backed) {
            let mask = if lazy.fresh_only { b.fresh } else { b.subs };
            if mask.as_ref().is_some_and(|m| !m.iter().any(|&x| x)) {
                continue;
            }
            items.push((p, mask, lazy));
        }
        if !items.is_empty() {
            upload_items(dev, &queue, items, &warn, true);
        }
    }
}

/// A texture picked for an upload: (resource, the title's address, layout, states).
type Picked = (ID3D12Resource, usize, Arc<xg::Texture>, Vec<D3D12_RESOURCE_STATES>);

/// One batch of uploads (`items`: texture, subresources to copy – None: all –, what it is). A
/// lazy texture whose copy failed is tried once more at once (`again`): its new tiles hold what
/// textures before it left there, and the title's GPU work may write into it after this submit;
/// one that fails twice is uploaded at the next submit (twice at most) – one the title's GPU work
/// writes is not (its memory would go over what that work wrote). One that is not lazy, of a run
/// never submitted, is uploaded at the next submit, once – not one the title's GPU work wrote
/// (`upload_later`).
unsafe fn upload_items(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: Vec<(Picked, Option<Vec<bool>>, Lazy)>, warn: &dyn Fn(&str), again: bool) {
    let bytes: usize = items.iter().map(|((_, _, tex, _), _, _)| tex.size() as usize).sum();
    let masks: Vec<Option<Vec<bool>>> = items.iter().map(|(_, m, _)| m.clone()).collect();
    let picked: Vec<&Picked> = items.iter().map(|(p, _, _)| p).collect();
    let subs = subresources_of_all(&picked, &masks, bytes);
    let mut batch = Vec::with_capacity(items.len());
    for ((r, va, _, states), subs) in picked.into_iter().zip(subs) {
        if super::present::trace_frame() {
            note_content(*va, r, &subs);
        }
        batch.push((r.clone(), subs, states.clone()));
    }
    // (`executed` with an error: the copies were submitted – a wait that timed out, a Signal that
    // failed, in the batch's last run: they land in the queue's order, before any later upload;
    // nothing is tried again. Such a failure in a run before the last gives the textures of the
    // runs after it – never submitted – as failed: `texture::upload_batch_masked_run`)
    let mut executed = false;
    // (those of the failed whose run was never submitted: `after_upload`)
    let mut unsent = Vec::new();
    let failed: Vec<usize> = match own_work(|| {
        super::vram::before_execute(queue);
        texture::upload_batch_masked_run(dev, queue, &batch, &masks, &mut executed)
    }) {
        Ok(failed) => {
            for (_, e) in &failed {
                warn(e);
            }
            UPLOADS.fetch_add(batch.len() as u64, Ordering::Relaxed);
            unsent = failed.iter().filter(|(_, e)| texture::never_submitted(e)).map(|&(k, _)| k).collect();
            failed.into_iter().map(|(k, _)| k).collect()
        }
        Err(e) if executed => {
            warn(&e);
            Vec::new()
        }
        Err(e) => {
            warn(&e);
            (0..batch.len()).collect()
        }
    };
    let mut retry = Vec::new();
    let mut mapped_uncopied = false;
    for (k, item) in items.into_iter().enumerate() {
        let res = item.0 .0.as_raw() as usize;
        let lazy = item.2;
        let what = after_upload(failed.contains(&k), unsent.contains(&k), lazy, item.1.is_some(), again);
        if matches!(what, AfterUpload::Retry | AfterUpload::DropUncopied | AfterUpload::FailedUpload) {
            mapped_uncopied = true;
        }
        match what {
            AfterUpload::Copied => {
                #[cfg(test)]
                note_test_upload(res);
                if lazy.lazy {
                    super::lazy_tex::copied(res);
                }
            }
            AfterUpload::Retry => retry.push(item),
            AfterUpload::DropUncopied => super::lazy_tex::drop_uncopied(res),
            AfterUpload::FailedUpload => {
                if super::lazy_tex::failed_upload(res, !lazy.fresh_only) {
                    make_pending(res);
                }
            }
            AfterUpload::Later => upload_later(res),
            AfterUpload::Nothing => {}
        }
    }
    if !retry.is_empty() {
        upload_items(dev, queue, retry, warn, false);
    } else if mapped_uncopied && !again {
        // (tiles were mapped on this queue with no copy after them that was waited for: the
        // title's work after this submit is to see them mapped)
        let _ = own_work(|| texture::wait(dev, queue));
    }
}

/// What becomes of an item of an upload batch after it (`upload_items`): `failed` – its copy failed,
/// `never_submitted` – because its run was never submitted (`texture::never_submitted`), `masked` – it
/// had a mask of what to copy, `again` – a failed lazy one may be tried once more at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AfterUpload {
    /// copied (a lazy one's tiles hold its copy)
    Copied,
    /// a lazy one tried again at once, on a fresh uploader
    Retry,
    /// a lazy one the title's GPU work writes: its uncopied tiles let go
    DropUncopied,
    /// a lazy one: `lazy_tex::failed_upload`, and pending again if it says so
    FailedUpload,
    /// not a lazy one, of a run never submitted: uploaded at the next submit (`upload_later`) – at
    /// HEAD its copies were in the one list submitted and landed; with nothing done it would keep
    /// stale texels until the title wrote its memory again (its pending flag was cleared when it was
    /// picked, and on a Mac the unwatched look brings it back only when its bytes change). Once, and
    /// not one the title's GPU work wrote: that one keeps what the GPU wrote (`Table::later`)
    Later,
    /// nothing (a layout failure: it would fail again at every submit)
    Nothing,
}

fn after_upload(failed: bool, never_submitted: bool, lazy: Lazy, masked: bool, again: bool) -> AfterUpload {
    match () {
        _ if !failed => AfterUpload::Copied,
        _ if lazy.lazy && masked && again => AfterUpload::Retry,
        _ if lazy.lazy && masked && lazy.written => AfterUpload::DropUncopied,
        _ if lazy.lazy && masked => AfterUpload::FailedUpload,
        _ if !lazy.lazy && never_submitted => AfterUpload::Later,
        _ => AfterUpload::Nothing,
    }
}

/// Texture `res`, whose upload's run was never submitted, uploaded at the next submit: pending –
/// once, and not one the title's GPU work wrote, which keeps what that work wrote (`Table::later`)
/// –, and its last upload's content forgotten (off a Mac the unchanged-content skip would take the
/// failed attempt's hash for an upload done).
fn upload_later(res: usize) {
    LAST_CONTENT.lock().unwrap().remove(&res);
    let delta = TEXTURES.lock().unwrap().later(res);
    adjust_pending(delta);
}

/// Texture `res` (if kept in step) is uploaded at the next submit – a shadowed one when it comes
/// back (`PENDING` counts it then, `Table::remove`). Whether it is active (uploaded now).
fn make_pending(res: usize) -> bool {
    let mut t = TEXTURES.lock().unwrap();
    let active = t.by_res.contains_key(&res);
    let Some(e) = t.get_mut(res) else { return false };
    if !e.pending {
        e.pending = true;
        if active {
            PENDING.fetch_add(1, Ordering::Relaxed);
        }
    }
    active
}

/// Tests: uploads done per texture.
#[cfg(test)]
static TEST_UPLOADS: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());

#[cfg(test)]
fn note_test_upload(res: usize) {
    *TEST_UPLOADS.lock().unwrap().entry(res).or_default() += 1;
}

#[cfg(test)]
fn test_uploads(res: usize) -> u32 {
    TEST_UPLOADS.lock().unwrap().get(&res).copied().unwrap_or(0)
}
/// `XCL_TRACE_FRAME`: how much of a title texture's top level is not zero, each time it is
/// uploaded (the first 48 uploads of textures of 64x64 and more).
fn note_content(va: usize, r: &ID3D12Resource, subs: &[texture::Subresource]) {
    static N: AtomicU64 = AtomicU64::new(0);
    let Some(top) = subs.first() else { return };
    let d = unsafe { r.GetDesc() };
    if d.Width < 64 || d.Height < 64 || N.fetch_add(1, Ordering::Relaxed) >= 48 {
        return;
    }
    let nonzero = top.data.iter().filter(|&&b| b != 0).count();
    crate::xlog_info!(
        "frame trace: title texture at {va:#x} ({}x{} format {}) uploaded: {nonzero} of {} bytes of level 0 not zero",
        d.Width,
        d.Height,
        d.Format.0,
        top.data.len()
    );
}

/// `XCL_TRACE_FRAME`: what the GPU holds in level 0 of title texture `res` (read back on XCL's
/// queue; the texture is taken to be in a shader-resource state) against the CPU's view of the
/// memory now. Each texture once, four at most.
pub unsafe fn probe_gpu_content(res: usize) {
    static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    {
        let mut g = SEEN.lock().unwrap();
        if g.contains(&res) || g.len() >= 4 {
            return;
        }
        g.push(res);
    }
    let Some((device, va, tex, gpu_written)) = TEXTURES.lock().unwrap().by_res.get(&res).map(|e| (e.device, e.va, Arc::clone(&e.tex), e.gpu_written)) else { return };
    let d = device as *mut c_void;
    let r = res as *mut c_void;
    let (Some(dev), Some(r)) = (ID3D12Device::from_raw_borrowed(&d), ID3D12Resource::from_raw_borrowed(&r)) else { return };
    let rd = texture::copyable_desc(r);
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
    dev.GetCopyableFootprints(&rd, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
    let result = own_work(|| -> Result<Vec<u8>, String> {
        let queue = upload_queue(dev, device)?;
        super::vram::before_execute(&queue);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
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
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb,
        )
        .map_err(|e| e.to_string())?;
        let rb = rb.ok_or("no readback buffer")?;
        let barrier = |a: D3D12_RESOURCE_STATES, b: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(r), Subresource: 0, StateBefore: a, StateAfter: b }),
            },
        };
        let srv = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        list.ResourceBarrier(&[barrier(srv, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_SOURCE, srv)]);
        list.Close().map_err(|e| e.to_string())?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
        texture::wait(dev, &queue)?;
        let mut p: *mut c_void = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
        for y in 0..rows as usize {
            out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(y * fp.Footprint.RowPitch as usize), row_bytes as usize));
        }
        rb.Unmap(0, None);
        Ok(out)
    });
    let cpu = subresources(va, &tex).into_iter().next().map(|s| s.data).unwrap_or_default();
    match result {
        Ok(gpu) => {
            let nonzero = gpu.iter().filter(|&&b| b != 0).count();
            let same = gpu.iter().zip(cpu.iter()).filter(|(a, b)| a == b).count();
            crate::xlog_info!(
                "frame trace: GPU content of title texture {res:#x} at {va:#x} ({}x{} format {}, {} mips, GPU-written {gpu_written}): {nonzero} of {} bytes of level 0 not zero; {same} equal to the CPU view ({} of its bytes not zero); first bytes {:02x?}",
                rd.Width,
                rd.Height,
                rd.Format.0,
                rd.MipLevels,
                gpu.len(),
                cpu.iter().filter(|&&b| b != 0).count(),
                &gpu[..gpu.len().min(16)]
            );
        }
        Err(e) => crate::xlog_warn!("frame trace: GPU content of title texture {res:#x}: {e}"),
    }
}

/// XCL's queue for uploads on `dev`.
unsafe fn upload_queue(dev: &ID3D12Device, device: usize) -> Result<ID3D12CommandQueue, String> {
    let mut q = QUEUES.lock().unwrap();
    if let Some(q) = q.get(&device) {
        return Ok(q.clone());
    }
    let made: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(|e| e.to_string())?;
    q.insert(device, made.clone());
    Ok(made)
}

/// Ranges closer than this are scanned as one. A write-watch call costs ~3.5 µs however little it
/// covers, while one call over 2 GiB of committed pages takes ~1.3 ms (measured on Windows 11): a
/// retail game's intro video had its submitting thread at 42 % in GetWriteWatch with a 1 MiB gap
/// (thousands of calls before each submit over its mapped sparse tiles). The pages of a gap are
/// reported as written too; the uploads keep to what they track.
const WATCH_GAP: usize = 64 << 20;

/// The parts of `wanted` (start, end) inside `regions` (base, size), merged (gaps under
/// `WATCH_GAP` too) and sorted, as (base, size) – each within one region (a write-watch call
/// covers one allocation).
fn watch_ranges(regions: &[(usize, usize)], mut wanted: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    wanted.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in wanted {
        match merged.last_mut() {
            Some(last) if a <= last.1.saturating_add(WATCH_GAP) => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    // each region against the merged ranges it meets (sorted and disjoint: a binary search, not
    // a pass over all of them – both lists run to thousands while a game streams)
    let mut out = Vec::new();
    for &(base, size) in regions {
        let end = base + size;
        let first = merged.partition_point(|&(_, b)| b <= base);
        for &(a, b) in merged[first..].iter().take_while(|&&(a, _)| a < end) {
            let (lo, hi) = (a.max(base), b.min(end));
            if lo < hi {
                out.push((lo, hi - lo));
            }
        }
    }
    out.sort_unstable();
    out
}

/// Copy `[src, src + len)` into `dst` without faulting if another thread unmaps or
/// decommits a page concurrently: `ReadProcessMemory` catches the fault in kernel mode and returns
/// `0`. Because Windows may return `read == 0` when a fault occurs later in the span, binary-split
/// failed multi-page ranges at 4 KiB boundaries so all still-committed pages are copied in O(log N)
/// calls and only unreadable pages retain their existing values. Returns true when all bytes
/// were copied.
unsafe fn copy_committed_region(src: usize, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const PAGE: usize = 0x1000;

    unsafe fn copy_rec(proc: *mut c_void, src: usize, dst: *mut u8, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let mut read = 0usize;
        if ReadProcessMemory(proc, src as *const c_void, dst as *mut c_void, len, &mut read) != 0 && read == len {
            return true;
        }
        let read = read.min(len);
        let src = src + read;
        let dst = dst.add(read);
        let len = len - read;
        if len == 0 {
            return true;
        }
        let page_end = (src & !(PAGE - 1)).saturating_add(PAGE).min(src + len);
        if page_end == src + len {
            return false;
        }
        let mid = ((src + len / 2) & !(PAGE - 1)).max(page_end);
        let left = mid - src;
        let left_ok = copy_rec(proc, src, dst, left);
        let right_ok = copy_rec(proc, mid, dst.add(left), len - left);
        left_ok && right_ok
    }

    src.checked_add(len).is_some() && copy_rec(GetCurrentProcess(), src, dst, len)
}

/// `len` bytes at `at`: the committed, readable pages copied, the rest zero (a streaming pool
/// has only some of its pages mapped). An address in a GPU view of the title's memory, where
/// the CPU has nothing, gives what the GPU sees there (`TitleMemory`).
unsafe fn read_committed(at: usize, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let Some(limit) = at.checked_add(len) else { return out };
    // (the coherent window is committed as a whole: no `VirtualQuery`, which sizes a region by
    // walking it)
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(at, len)) {
        std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), len);
        return out;
    }
    if crate::util::mac_host() {
        TitleMemory::new().read(at, out.as_mut_ptr(), len);
    } else {
        let mut region = (0, 0, false);
        let mut p = at;
        while p < limit {
            let (end, readable) = TitleMemory::region(&mut region, p);
            let end = end.min(limit);
            if end <= p {
                break;
            }
            if readable {
                copy_committed_region(p, out.as_mut_ptr().add(p - at), end - p);
            }
            p = end;
        }
    }
    out
}

/// Batches of at least this many bytes are detiled on several threads (`subresources_of_all`)
const PARALLEL_BYTES: usize = 1 << 20;

/// `subresources` of every texture of a batch (`bytes` of them), in order: on several threads
/// when the batch is big. They were read and detiled one after another in the title's own
/// submit – most of a retail game's render thread while it streamed textures the CPU writes.
unsafe fn subresources_of_all(picked: &[&Picked], masks: &[Option<Vec<bool>>], bytes: usize) -> Vec<Vec<Subresource>> {
    let picked: Vec<(usize, &xg::Texture, Option<&[bool]>)> = picked.iter().enumerate().map(|(k, (_, va, tex, _))| (*va, &**tex, masks.get(k).and_then(|m| m.as_deref()))).collect();
    let threads = if bytes < PARALLEL_BYTES { 1 } else { std::thread::available_parallelism().map_or(1, |n| n.get() / 2).clamp(1, 8) };
    subresources_on(&picked, threads)
}

/// `subresources_masked` of each (address, texture, mask), in order, on up to `threads` threads.
unsafe fn subresources_on(picked: &[(usize, &xg::Texture, Option<&[bool]>)], threads: usize) -> Vec<Vec<Subresource>> {
    let threads = threads.min(picked.len());
    if threads <= 1 {
        return picked.iter().map(|&(va, tex, mask)| subresources_masked(va, tex, mask)).collect();
    }
    // the next texture to take; each thread hands back (index, subresources)
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<Vec<Subresource>> = (0..picked.len()).map(|_| Vec::new()).collect();
    let done: Vec<Vec<(usize, Vec<Subresource>)>> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(va, tex, mask)) = picked.get(k) else { break };
                        // SAFETY: as in the serial path – the title's memory is only read
                        mine.push((k, unsafe { subresources_masked(va, tex, mask) }));
                    }
                    mine
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap_or_default()).collect()
    });
    for (k, subs) in done.into_iter().flatten() {
        out[k] = subs;
    }
    out
}

/// The title's bytes at `at`: where they are when all of them are readable (a copy first cost
/// as much as the detile of a video frame), else read page run by page run.
unsafe fn title_bytes(at: usize, len: usize) -> std::borrow::Cow<'static, [u8]> {
    if (!crate::util::mac_host() && crate::gpu::shader::readable(at, len))
        || crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(at, len))
    {
        std::borrow::Cow::Borrowed(std::slice::from_raw_parts(at as *const u8, len))
    } else {
        std::borrow::Cow::Owned(read_committed(at, len))
    }
}

/// `len` bytes of the title's memory at `at` as the GPU would see them (`TitleMemory`: a GPU
/// view's pages where the CPU has them), zeros where there is nothing, and whether all of it
/// was there.
pub(super) unsafe fn read_memory(at: usize, len: usize) -> (Vec<u8>, bool) {
    let mut out = vec![0u8; len];
    let all = TitleMemory::new().read(at, out.as_mut_ptr(), len);
    (out, all)
}

/// Local fix: the title texture whose console memory covers all of `[va, va + len)` – its PC
/// resource, the title's address of it and its console layout – for a copy out of it that has
/// to see what the GPU drew there (render targets and UAVs are not marked `gpu_written`).
pub(super) fn covering(va: usize, len: usize) -> Option<(ID3D12Resource, usize, Arc<xg::Texture>)> {
    let end = va.checked_add(len)?;
    let t = TEXTURES.lock().unwrap();
    for (&res, e) in t.by_res.iter() {
        if e.va <= va && end <= e.va.saturating_add(e.tex.size() as usize) {
            let p = res as *mut c_void;
            let r = unsafe { ID3D12Resource::from_raw_borrowed(&p) }?.clone();
            return Some((r, e.va, Arc::clone(&e.tex)));
        }
    }
    None
}

/// Whether a title texture the GPU wrote lies over `[va, va + len)`: the memory there is stale.
pub(super) fn gpu_written_over(va: usize, len: usize) -> bool {
    TEXTURES.lock().unwrap().by_res.values().any(|e| e.gpu_written && e.va < va + len && va < e.va + e.tex.size() as usize)
}

/// Where a 64 KiB page of title memory is read.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Place {
    /// at its own address, as far as Windows has readable memory there
    Own,
    /// the whole page at another address (a GPU view's page where the CPU has it)
    At(usize),
    /// a GPU view's page with no memory anywhere: zeros
    Nowhere,
}

/// How the pages of GPU views were found (`TitleMemory::place`), as indices of `VIEW_READS`.
const BY_QUEUE_SAME: usize = 0;
const BY_QUEUE_OTHER: usize = 1;
const BY_QUEUE_EMPTY: usize = 2;
const BY_PAIR: usize = 3;
const BY_OWN: usize = 4;
const BY_NONE: usize = 5;

/// page reads of GPU views by how the page was found (a page read again counts again)
static VIEW_READS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// GPU-view page → how it was last found
static VIEW_PAGES: Mutex<BTreeMap<usize, u8>> = Mutex::new(BTreeMap::new());

/// How the 64 KiB pages of GPU views that title textures were read from were found so far, as
/// text: by the command queue's page mappings (`gpu_views`) – at the address the paired CPU
/// view has for them, at another, or with no memory yet –, by the pairing of the two
/// reservations alone (`kernelx::mirrors`), at the view's own address, or nowhere. Distinct
/// pages by how they were last found, and all page reads. None: no such page was read.
pub fn view_sources() -> Option<String> {
    let mut pages = [0u64; 6];
    for &k in VIEW_PAGES.lock().unwrap().values() {
        pages[k as usize] += 1;
    }
    if pages.iter().all(|&n| n == 0) {
        return None;
    }
    let r = |k: usize| VIEW_READS[k].load(Ordering::Relaxed);
    Some(format!(
        "queue mappings {} page(s) where the paired CPU view has them, {} elsewhere, {} with no memory; pairing alone {}; mapped at the view itself {}; nothing {} (page reads: {} / {} / {} / {} / {} / {})",
        pages[0], pages[1], pages[2], pages[3], pages[4], pages[5], r(0), r(1), r(2), r(3), r(4), r(5)
    ))
}

/// Whether the census is kept (`XCL_ACTIVITY`, which logs it): what it alone needs is not done
/// otherwise (a walk of a new texture's pages, the PC's size of it).
pub(super) fn census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XCL_ACTIVITY").is_some())
}

/// GPU-view textures by how much of their memory had pages when they were made – none, some,
/// all –: (count, console bytes) each (`census`)
static PRESENCE: [[AtomicU64; 2]; 3] = [const { [const { AtomicU64::new(0) }; 2] }; 3];

fn note_presence(va: usize, size: usize) {
    let (with, all) = pages_present(va, size);
    let k = if with == 0 {
        0
    } else if with < all {
        1
    } else {
        2
    };
    PRESENCE[k][0].fetch_add(1, Ordering::Relaxed);
    PRESENCE[k][1].fetch_add(size as u64, Ordering::Relaxed);
}

/// (64 KiB pages of `[va, va + len)` with memory – an upload reads something there –, its
/// pages)
pub(super) fn pages_present(va: usize, len: usize) -> (usize, usize) {
    let mut m = TitleMemory::quiet();
    let (mut with, mut all) = (0, 0);
    let end = va.saturating_add(len);
    let mut p = va & !(TitleMemory::PAGE - 1);
    while p < end {
        all += 1;
        if unsafe { m.has_memory(p) } {
            with += 1;
        }
        p += TitleMemory::PAGE;
    }
    (with, all)
}

/// The textures kept in step now, as text (`XCL_ACTIVITY`): active and shadowed ones (count,
/// MB on the console, MB the PC commits for them – a lazy one's committed size too), the lazy
/// among them, same-range aliases beyond the first, GPU-written, pending (and `PENDING`); how
/// much memory GPU-view textures had when they were made; how placements overlapped.
pub fn census() -> String {
    let mb = |b: u64| b >> 20;
    let mut active = [0u64; 3];
    let mut shadowed = [0u64; 3];
    let (mut lazy, mut lazy_pc, mut gpu_written, mut pending, mut extra, mut extra_pc) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    {
        let t = TEXTURES.lock().unwrap();
        for e in t.by_res.values() {
            active[0] += 1;
            active[1] += e.tex.size();
            active[2] += e.pc_bytes;
            if e.pending {
                pending += 1;
            }
            if e.lazy {
                lazy += 1;
                lazy_pc += e.pc_bytes;
            }
            if e.gpu_written {
                gpu_written += 1;
            }
        }
        for e in t.shadowed.values() {
            shadowed[0] += 1;
            shadowed[1] += e.tex.size();
            shadowed[2] += e.pc_bytes;
            if e.lazy {
                lazy += 1;
                lazy_pc += e.pc_bytes;
            }
            if e.gpu_written {
                gpu_written += 1;
            }
        }
        // (active entries at one address all end alike: active ranges are disjoint but for
        // same-range aliases)
        let mut last = None;
        for (&(va, res), &end) in t.by_va.iter() {
            if last == Some((va, end)) {
                extra += 1;
                extra_pc += t.by_res.get(&res).map_or(0, |e| e.pc_bytes);
            }
            last = Some((va, end));
        }
    }
    let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
    format!(
        "title textures: {} active ({} MB on the console, {} MB on the PC), {} shadowed ({} MB, {} MB), {lazy} lazy ({} MB committed), {extra} same-range aliases beyond the first ({} MB), {gpu_written} GPU-written, {pending} pending ({} counted); made in GPU views with memory for none of it {} ({} MB), some {} ({} MB), all {} ({} MB); placed over another: same range {}, covering it {}, inside it {}, partly {}; GPU writes into shadowed lazy ones {}",
        active[0],
        mb(active[1]),
        mb(active[2]),
        shadowed[0],
        mb(shadowed[1]),
        mb(shadowed[2]),
        mb(lazy_pc),
        mb(extra_pc),
        PENDING.load(Ordering::Relaxed),
        l(&PRESENCE[0][0]),
        mb(l(&PRESENCE[0][1])),
        l(&PRESENCE[1][0]),
        mb(l(&PRESENCE[1][1])),
        l(&PRESENCE[2][0]),
        mb(l(&PRESENCE[2][1])),
        l(&OVERLAPS[0]),
        l(&OVERLAPS[1]),
        l(&OVERLAPS[2]),
        l(&OVERLAPS[3]),
        l(&SHADOWED_LAZY_WRITES),
    )
}

/// Bytes of the title's memory for an upload or a comparison. In a GPU view of the title's
/// memory (addresses the CPU never has anything at: a retail game places its streamed textures
/// and video planes there) a 64 KiB page is read
/// 1. where the CPU has the physical page the command queue's page mappings show there
///    (`gpu_views`: what the title told the GPU, page by page),
/// 2. else at the address itself if a page is mapped there,
/// 3. else at the same offset of the CPU view the reservation is paired with
///    (`kernelx::mirrors`: the two reservations are made together and most pages are mapped
///    at the same offset in both – not all: GPU-only mappings, pages the CPU has elsewhere).
/// Any other address is read where it is, as far as it is readable. What was last found is
/// kept – a row is a fraction of a page, and asking Windows about an address in a reservation
/// of gigabytes is slow (it measures the whole region).
struct TitleMemory {
    /// the 64 KiB page last asked for and its place
    page: (usize, Place),
    /// the region Windows last described for an address itself: [start, end), readable
    direct: (usize, usize, bool),
    /// the same for the place of a view's page
    source: (usize, usize, bool),
    /// the pages' places are not counted (`view_sources`: what uploads read)
    quiet: bool,
}

impl TitleMemory {
    const PAGE: usize = crate::hle::kernelx::PHYS_PAGE_SIZE;

    fn new() -> TitleMemory {
        TitleMemory { page: (usize::MAX, Place::Own), direct: (0, 0, false), source: (0, 0, false), quiet: false }
    }

    /// One that only looks (presence of pages for `lazy_tex`, the census).
    fn quiet() -> TitleMemory {
        TitleMemory { quiet: true, ..TitleMemory::new() }
    }

    /// Whether the 64 KiB page at `page` has memory anywhere – an upload reads something there
    /// (a GPU view's page nowhere reads as zero).
    unsafe fn has_memory(&mut self, page: usize) -> bool {
        let page = page & !(Self::PAGE - 1);
        match self.place(page) {
            Place::At(_) => true,
            Place::Nowhere => false,
            Place::Own => Self::region(&mut self.direct, page).1,
        }
    }

    /// The region around `a` (kept in `cache`): its end and whether it can be read.
    unsafe fn region(cache: &mut (usize, usize, bool), a: usize) -> (usize, bool) {
        use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
        if a < cache.0 || a >= cache.1 {
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            *cache = if VirtualQuery(a as *const c_void, &mut m, std::mem::size_of_val(&m)) != 0 {
                // R / RW / WC / X-R…, no guard
                (m.BaseAddress as usize, (m.BaseAddress as usize).saturating_add(m.RegionSize), m.State == MEM_COMMIT && m.Protect & 0xEE != 0 && m.Protect & 0x100 == 0)
            } else {
                (a & !0xFFF, (a & !0xFFF).saturating_add(0x1000), false)
            };
        }
        (cache.1, cache.2)
    }

    /// The place of the 64 KiB page at `page` (see the type).
    unsafe fn place(&mut self, page: usize) -> Place {
        let mapped = super::gpu_views::lookup(page);
        let paired = crate::hle::kernelx::mirrors::source(page);
        if mapped.is_none() && paired.is_none() {
            return Place::Own;
        }
        // (a view's page is whole: 64 KiB the title mapped at once)
        let whole = |m: &mut TitleMemory, a: usize| {
            let (end, ok) = Self::region(&mut m.source, a);
            ok && a.checked_add(Self::PAGE).is_some_and(|limit| end >= limit)
        };
        let (place, how) = match mapped {
            Some(Some(at)) if whole(self, at) => (Place::At(at), if paired == Some(at) { BY_QUEUE_SAME } else { BY_QUEUE_OTHER }),
            Some(_) => (Place::Nowhere, BY_QUEUE_EMPTY),
            None if Self::region(&mut self.direct, page).1 => (Place::Own, BY_OWN),
            None => match paired {
                Some(at) if whole(self, at) => (Place::At(at), BY_PAIR),
                _ => (Place::Nowhere, BY_NONE),
            },
        };
        if !self.quiet {
            VIEW_READS[how].fetch_add(1, Ordering::Relaxed);
            VIEW_PAGES.lock().unwrap().insert(page, how as u8);
        }
        place
    }

    /// Where the byte at `at` is read (0: nowhere) and how many bytes from it are in the same
    /// place (at least 1).
    unsafe fn locate(&mut self, at: usize) -> (usize, usize) {
        let page = at & !(Self::PAGE - 1);
        let limit = page.saturating_add(Self::PAGE);
        if self.page.0 != page {
            self.page = (page, self.place(page));
        }
        match self.page.1 {
            Place::At(src) => (src + (at - page), limit - at),
            Place::Nowhere => (0, limit - at),
            Place::Own => {
                let (end, ok) = Self::region(&mut self.direct, at);
                (if ok { at } else { 0 }, end.min(limit).max(at + 1) - at)
            }
        }
    }

    /// `n` bytes at `at` to `dst`; what is nowhere stays as `dst` has it. Returns whether all
    /// of it was read.
    unsafe fn read(&mut self, mut at: usize, mut dst: *mut u8, mut n: usize) -> bool {
        if at.checked_add(n).is_none() {
            return false;
        }
        let mut all = true;
        while n > 0 {
            let (src, same) = self.locate(at);
            let chunk = n.min(same);
            match src {
                0 => all = false,
                src => all &= copy_committed_region(src, dst, chunk),
            }
            at += chunk;
            dst = dst.add(chunk);
            n -= chunk;
        }
        all
    }
}

/// Every subresource (D3D12 order) of a texture from the title's memory at `va`.
unsafe fn subresources(va: usize, tex: &xg::Texture) -> Vec<Subresource> {
    subresources_masked(va, tex, None)
}

/// `subresources`, those `mask` leaves out (a 2D texture's) with no texels – not read nor
/// detiled: the upload does not copy them (`texture::upload_batch_masked`).
unsafe fn subresources_masked(va: usize, tex: &xg::Texture, mask: Option<&[bool]>) -> Vec<Subresource> {
    let Some(tex) = tex.texels() else { return Vec::new() };
    let c = &tex.chain;
    let bpe = tex.bpe as usize;
    if tex.depth > 0 {
        let mem = title_bytes(va, tex.size() as usize);
        return c.levels.iter().enumerate().map(|(i, l)| Subresource { depth: l.depth, rows: l.height, row_bytes: l.width * bpe, data: c.detile_volume(&mem, i) }).collect();
    }
    let n = c.levels.len();
    let wanted = |k: usize| mask.is_none_or(|m| m.get(k).copied().unwrap_or(false));
    let mut out = Vec::with_capacity(tex.array as usize * n);
    for s in 0..tex.array as usize {
        let slice = (0..n).any(|i| wanted(s * n + i)).then(|| title_bytes(va + s * c.slice_bytes, c.slice_bytes));
        for (i, l) in c.levels.iter().enumerate() {
            let data = match &slice {
                Some(slice) if wanted(s * n + i) => c.detile_level(slice, i, s),
                _ => Vec::new(),
            };
            out.push(Subresource { depth: 1, rows: l.height, row_bytes: l.width * bpe, data });
        }
    }
    out
}


#[cfg(test)]
mod tests {
    use super::*;

    /// A texture is left out only when its memory hashes as at its own last upload, and a
    /// texture that was forgotten (released, or its address registered again) is uploaded again.
    #[test]
    fn a_texture_with_unchanged_memory_is_left_out_until_it_is_forgotten() {
        let (a, b) = (0x7E57_0000_1000usize, 0x7E57_0000_2000usize);
        let mut mem = vec![0u8; 3 << 20];
        mem[5] = 1;
        let h = content_hash(&mem);
        assert!(!same_as_last_upload(a, h), "the first upload is not left out");
        assert!(same_as_last_upload(a, h), "the same bytes again: left out");
        assert!(!same_as_last_upload(b, h), "another texture over the same bytes has its own first upload");
        // one byte anywhere, also in the tail that is not a whole 32-byte step
        for at in [0usize, 31, 32, (3 << 20) - 1] {
            let mut m = mem.clone();
            m[at] ^= 0x80;
            assert_ne!(content_hash(&m), h, "byte {at} changed");
        }
        mem[(3 << 20) - 1] = 9;
        let h2 = content_hash(&mem);
        assert!(!same_as_last_upload(a, h2), "changed memory is uploaded");
        assert!(same_as_last_upload(a, h2));
        // the length is part of the content: a prefix of zeros is not the whole
        assert_ne!(content_hash(&[0u8; 64]), content_hash(&[0u8; 96]));
        forget(a);
        assert!(!same_as_last_upload(a, h2), "forgotten: its next upload is a first one");
        forget(a);
        forget(b);
    }

    /// C-F3: what becomes of an upload batch's items (`after_upload`): the copied ones are; a failed
    /// lazy one with a mask is tried again at once (`again`), else let go of (written) or handed to
    /// lazy_tex, as before; a failed one that is not lazy is uploaded at the next submit when its run
    /// was never submitted – not after a layout failure, which would fail again. `upload_later`
    /// forgets its last upload's content (the unchanged-content skip off a Mac would take the failed
    /// attempt for an upload done). Texture 0x7A1E_C301 (no entry: only the content is looked at).
    #[test]
    fn items_of_runs_never_submitted_are_uploaded_at_the_next_submit() {
        use AfterUpload::*;
        let plain = Lazy::default();
        let lazy = Lazy { lazy: true, ..Default::default() };
        let written = Lazy { lazy: true, written: true, ..Default::default() };
        for unsent in [false, true] {
            for again in [false, true] {
                assert_eq!(after_upload(false, unsent, plain, false, again), Copied);
                assert_eq!(after_upload(false, unsent, lazy, true, again), Copied);
                assert_eq!(after_upload(true, unsent, lazy, true, again), if again { Retry } else { FailedUpload }, "lazy");
                assert_eq!(after_upload(true, unsent, written, true, again), if again { Retry } else { DropUncopied }, "lazy, written");
                assert_eq!(after_upload(true, unsent, plain, false, again), if unsent { Later } else { Nothing }, "not lazy");
                assert_eq!(after_upload(true, unsent, plain, true, again), if unsent { Later } else { Nothing }, "not lazy, with a mask");
                assert_eq!(after_upload(true, unsent, lazy, false, again), Nothing, "lazy without a mask: as before");
            }
        }
        let res = 0x7A1E_C301usize;
        let h = content_hash(&[7u8; 64]);
        assert!(!same_as_last_upload(res, h) && same_as_last_upload(res, h), "its upload's content remembered");
        upload_later(res);
        assert!(!same_as_last_upload(res, h), "forgotten: the next upload is not left out");
        forget(res);
    }

    /// R2-F1: `upload_later`'s part (`Table::later`). A texture of an upload run never submitted is
    /// pending for the next submit – counted when active; shadowed, counted only when it comes back
    /// (`remove`) – once: after its pick, a second such upload leaves it as it is. One pending already
    /// stays as it is and keeps its turn; one the title's GPU work wrote is never made pending (its CPU
    /// view would go up over what that work wrote) and keeps its turn too; one not kept in step is
    /// nothing. First on a table of the test's own; then through `upload_later` on the process's: a
    /// GPU-written texture and a CPU-filled one, held there under REFRESH (no refresh picks the
    /// stand-ins – never dereferenced – while one is pending) and forgotten before it is let go, the
    /// assertions after it (one failing under REFRESH would poison it for the other tests' submits);
    /// `PENDING` by this thread's changes (`TEST_PENDING`: other tests move it from theirs).
    /// Stand-ins 0x7A1E_C302 to 0x7A1E_C309 at 0x7A1E_C302_0000 and up.
    #[test]
    fn a_texture_of_a_run_never_submitted_is_pending_once_and_never_over_what_the_gpu_wrote() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
        assert_eq!(tex.size(), 0x4000);
        let entry = |va: usize, gpu_written: bool| Entry { device: 0, va, src: va, in_gpu_view: false, tex: Arc::clone(&tex), states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written, placed: false, unmapped: false, seq: 0, unwatched: false, sent: 0, changed: 0, dynamic: false, cpu_unmapped: false, mapped: false, made: 0, lazy: false, pc_bytes: 0, writes_now: false, format: 0, later: false };
        let flags = |t: &Table, r: usize| t.by_res.get(&r).or_else(|| t.shadowed.get(&r)).map(|e| (e.pending, e.later));
        let base = 0x7A1E_C302_0000usize;
        let (a, b, g, s, over, none) = (0x7A1E_C302usize, 0x7A1E_C303usize, 0x7A1E_C304usize, 0x7A1E_C305usize, 0x7A1E_C306usize, 0x7A1E_C307usize);
        let mut t = Table::new();
        // a CPU-filled active one: pending, counted, its turn taken
        assert_eq!(t.insert(a, entry(base, false)).0, 0);
        assert_eq!(t.later(a), 1, "active: counted");
        assert_eq!(flags(&t, a), Some((true, true)), "active: pending, its turn taken");
        assert_eq!(t.later(a), 0, "pending already: as it is");
        assert_eq!(flags(&t, a), Some((true, true)));
        // picked (the refresh clears pending), and its run again never submitted: left as it is
        t.by_res.get_mut(&a).unwrap().pending = false;
        assert_eq!(t.later(a), 0, "once");
        assert_eq!(flags(&t, a), Some((false, true)), "once: not pending again");
        // one pending already (made since the last submit): as it is, its turn kept for after its pick
        let mut fresh = entry(base + 0x1_0000, false);
        fresh.pending = true;
        assert_eq!(t.insert(b, fresh).0, 1);
        assert_eq!(t.later(b), 0, "pending already");
        assert_eq!(flags(&t, b), Some((true, false)), "pending already: its turn kept");
        t.by_res.get_mut(&b).unwrap().pending = false;
        assert_eq!(t.later(b), 1, "its turn after its pick");
        assert_eq!(flags(&t, b), Some((true, true)));
        // one the title's GPU work wrote: never pending, its turn not taken
        assert_eq!(t.insert(g, entry(base + 0x2_0000, true)).0, 0);
        assert_eq!(t.later(g), 0, "GPU-written: not counted");
        assert_eq!(flags(&t, g), Some((false, false)), "GPU-written: what the GPU wrote kept");
        // a shadowed one (a texture over part of it): pending, not counted – counted when it comes back
        assert_eq!(t.insert(s, entry(base + 0x3_0000, false)).0, 0);
        assert_eq!(t.insert(over, entry(base + 0x3_0800, true)).0, 0);
        assert!(t.shadowed.contains_key(&s), "shadowed");
        assert_eq!(t.later(s), 0, "shadowed: not counted");
        assert_eq!(flags(&t, s), Some((true, true)), "shadowed: pending");
        assert_eq!(t.remove(over).1, 1, "counted when it comes back");
        assert!(t.by_res.contains_key(&s), "back");
        // not kept in step: nothing
        assert_eq!(t.later(none), 0);
        assert_eq!(flags(&t, none), None, "not kept: no entry made");
        // through `upload_later`, on the process's table
        let (gw, cpu) = (0x7A1E_C308usize, 0x7A1E_C309usize);
        let mine = || TEST_PENDING.with(|d| d.get());
        let now = |r: usize| flags(&TEXTURES.lock().unwrap(), r);
        let seen = {
            let _refresh = REFRESH.lock().unwrap_or_else(|e| e.into_inner());
            {
                let mut tt = TEXTURES.lock().unwrap();
                tt.insert(gw, entry(base + 0x4_0000, true));
                tt.insert(cpu, entry(base + 0x5_0000, false));
                TEXTURES_LEN.store(tt.by_res.len(), Ordering::Relaxed);
            }
            let d0 = mine();
            upload_later(gw);
            let (d1, f_gw) = (mine(), now(gw));
            upload_later(cpu);
            let (d2, f_cpu) = (mine(), now(cpu));
            upload_later(cpu);
            let d3 = mine();
            forget(gw);
            forget(cpu);
            (d1 - d0, f_gw, d2 - d1, f_cpu, d3 - d2, now(gw), now(cpu))
        };
        assert_eq!(seen.0, 0, "GPU-written: PENDING unchanged");
        assert_eq!(seen.1, Some((false, false)), "GPU-written: not pending, its turn not taken");
        assert_eq!(seen.2, 1, "CPU-filled: counted");
        assert_eq!(seen.3, Some((true, true)), "CPU-filled: pending, its turn taken");
        assert_eq!(seen.4, 0, "pending already: not counted again");
        assert_eq!((seen.5, seen.6), (None, None), "forgotten");
    }

    /// E14 and the creation's hand-overs (part A's review): a texture made for a view by address
    /// (`real::resource_at`) is put in MADE with how `create_placed_resource_x` made it – the record
    /// is there with the view census on (`XCL_ACTIVITY=1`, a process of its own; the default suite:
    /// None) – and a second view of the same memory and desc finds it, with no new texture. (a) a
    /// sampled 2D texture in unified memory: kept in step (in every env: its entry a new one, its
    /// turn after an upload run never submitted not taken, `Entry::later`), its PC size known; (b)
    /// console format 116 (half floats on the PC): not kept; (c) a render target at a 64 KiB-aligned
    /// address: an arena (`vram::place`), not kept, no PC size (skipped where vram places none). On
    /// this process's device, adopted as the title's; MADE's entries taken out, the textures
    /// forgotten and released and the memory freed after.
    #[test]
    fn views_by_address_keep_how_their_texture_was_made() {
        use super::super::device_x::{Made, MadeAs};
        use super::super::real::{made_for_test, resource_at_for_test, set_made_for_test};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if super::super::backend() != super::super::Backend::Real {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            let Some(uma) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_config("no unified memory") };
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            let dev = dev.unwrap();
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let Some(base) = uma.alloc(3 << 16, 0x1_0000).map(|p| p as usize) else { return crate::gpu::recomp::runner::skip_config("unified memory is full") };
            let census = super::super::view_census::on();
            // (MADE's key: the desc's PC part, bytes 0x34.. zero)
            let key = |d: &[u8; 0x38]| {
                let mut k = *d;
                k[0x34..].fill(0);
                k
            };
            let sampled = console_desc(3, 64, 64, 1, 1, 28, 0x105);
            let half = console_desc(3, 64, 64, 1, 1, 116, 0x105);
            let mut target = console_desc(3, 64, 64, 1, 1, 28, 0x105);
            target[0x30..0x34].copy_from_slice(&1u32.to_le_bytes());
            let views = [(base, sampled), (base + 0x1_0000, half), (base + 0x2_0000, target)];
            let mut made = Vec::new();
            for (va, d) in &views {
                let r = resource_at_for_test(dev.as_raw(), d.as_ptr(), *va as u64);
                assert!(!r.is_null(), "a texture for the view at {va:#x}");
                let m = made_for_test(*va as u64, &key(d)).expect("in MADE");
                assert_eq!(m.res, r as usize, "MADE holds the texture made");
                assert_eq!(resource_at_for_test(dev.as_raw(), d.as_ptr(), *va as u64), r, "a second view finds it");
                assert_eq!(made_for_test(*va as u64, &key(d)), Some(m), "no new entry");
                made.push(m);
            }
            // (a) is kept in step (`register`) as a new texture: its turn after an upload run never
            // submitted is not taken yet (`Entry::later`, R2-F1)
            assert!(TEXTURES.lock().unwrap().by_res.get(&made[0].res).is_some_and(|e| !e.later), "(a) kept in step, its turn not taken");
            if census {
                let [a, b, c] = [made[0].made, made[1].made, made[2].made].map(|m| m.expect("how it was made, with the census on"));
                assert!(a.kept && a.pc > 0 && matches!(a.how, Made::Committed | Made::Lazy | Made::Pages), "(a) kept: {a:?}");
                assert!(!b.kept && matches!(b.how, Made::Committed | Made::Lazy | Made::Pages), "(b) 116 is not kept: {b:?}");
                // (an arena or not by vram's own record, not by the hand-over's)
                let mut users = Vec::new();
                super::super::vram::arena_users(&mut users);
                if users.iter().any(|&(r, _)| r == made[2].res) {
                    assert_eq!(c, MadeAs { how: Made::Arena, pc: 0, kept: false }, "(c) an arena");
                } else {
                    crate::gpu::recomp::runner::skip_config("(c) only: vram placed no arena for the render target here");
                    assert!(!c.kept, "(c) a render target is not kept: {c:?}");
                }
            } else {
                assert!(made.iter().all(|m| m.made.is_none()), "the census off: no record");
            }
            // (the render target's arena, if vram made one: let go before VRAM_TEST_LOCK is – the next
            // vram test counts arena bytes)
            let arena = super::super::vram::is_placed_texture(made[2].res).then_some(made[2].res);
            for ((va, d), m) in views.iter().zip(&made) {
                forget(m.res);
                set_made_for_test(*va as u64, &key(d), None);
                drop(ID3D12Resource::from_raw(m.res as *mut c_void));
            }
            if let Some(r) = arena {
                super::super::vram::let_go_of_arena_for_test(r);
            }
            assert!(uma.free(base));
            dev.GetDeviceRemovedReason().expect("the device is not removed");
        }
    }

    /// Real uploads, dirty-page detection and a source changing after registration:
    /// bookkeeping alone cannot show that the bytes the GPU sees follow the mirror.
    #[test]
    fn gpu_mirror_upload_follows_cpu_writes_and_later_mapping_changes() {
        use crate::hle::kernelx;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};
        use windows_sys::Win32::System::Memory as mem;

        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if super::super::backend() != super::super::Backend::Real {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        unsafe {
            if let Ok(factory) = windows::Win32::Graphics::Dxgi::CreateDXGIFactory1::<windows::Win32::Graphics::Dxgi::IDXGIFactory4>() {
                if let Ok(adapter) = factory.EnumAdapters1(0) {
                    if adapter.GetDesc1().is_ok_and(|d| {
                        d.Flags & windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
                            || String::from_utf16_lossy(&d.Description).contains("Basic Render Driver")
                    }) {
                        crate::gpu::recomp::runner::skip_test("software adapter");
                        return;
                    }
                }
            }
        }
        // Larger than all four UMA windows together. These public allocations
        // must use the watched Windows fallback, reserving space rather than RAM.
        const SIZE: usize = 24usize << 30;
        const OFFSET: usize = 0x2_0000;
        const PAGE: usize = 0x1_0000;
        struct Reservation(usize);
        impl Drop for Reservation {
            fn drop(&mut self) {
                unsafe { kernelx::VirtualFree(self.0 as *mut c_void, 0, mem::MEM_RELEASE); }
            }
        }
        struct RegisteredTexture(usize);
        impl Drop for RegisteredTexture {
            fn drop(&mut self) { forget(self.0); }
        }
        struct PhysicalPage { id: usize, at: usize }
        impl Drop for PhysicalPage {
            fn drop(&mut self) {
                unsafe {
                    if kernelx::physical_page_at(self.at) {
                        kernelx::MapTitlePhysicalPages(self.at as *mut c_void, 1, 0, 4, std::ptr::null_mut());
                    }
                    kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut self.id);
                }
            }
        }
        unsafe fn reserve(protect: u32) -> Reservation {
            let at = kernelx::VirtualAlloc(std::ptr::null(), SIZE, 0x2040_2000, protect) as usize;
            assert_ne!(at, 0, "reserve-only fallback must succeed");
            let reservation = Reservation(at);
            assert!(!crate::gpu::uma::get().unwrap().contains(at), "exercise the Windows fallback");
            // (where the fallback is write-watched at all: not on a Mac, `kernelx::watched_fallback`)
            assert!(kernelx::in_graphics_reservation(at) || !kernelx::watched_fallback(), "fallback must be write-watched");
            reservation
        }
        unsafe fn read_r8(dev: &ID3D12Device, queue: &ID3D12CommandQueue, texture: &ID3D12Resource) -> Vec<u8> {
            own_work(|| {
                let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let mut total = 0;
                dev.GetCopyableFootprints(&texture.GetDesc(), 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
                let mut readback = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() },
                    D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback,
                ).unwrap();
                let readback: ID3D12Resource = readback.unwrap();
                let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
                let barrier = |before, after| D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(texture), Subresource: 0, StateBefore: before, StateAfter: after }) },
                    ..Default::default()
                };
                list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint } };
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(texture), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                queue.Signal(&fence, 1).unwrap();
                crate::gpu::fence::wait(&fence, 1, dev, None, 5_000).unwrap();
                let mut data = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut data)).unwrap();
                let mut out = Vec::with_capacity(64 * 64);
                for y in 0..64 {
                    out.extend_from_slice(std::slice::from_raw_parts((data as *const u8).add(footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize), 64));
                }
                readback.Unmap(0, None);
                out
            })
        }
        unsafe {
            let raw_device = super::super::real::device_raw();
            let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let cpu = reserve(mem::PAGE_READWRITE);
            let gpu = reserve(0x801);
            let (src, va) = (cpu.0 + OFFSET, gpu.0 + OFFSET);
            assert_eq!(kernelx::mirrors::source(va), Some(src));
            assert_eq!(kernelx::VirtualAlloc(src as *const c_void, PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, src);
            let console = console_desc(3, 64, 64, 1, 1, DXGI_FORMAT_R8_UNORM.0 as u32, 1);
            assert!(xg::Texture::new(&console).unwrap().size() <= PAGE as u64);
            let mut texture = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
                D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
            ).unwrap();
            let texture: ID3D12Resource = texture.unwrap();
            let key = texture.as_raw() as usize;
            register(raw_device, texture.as_raw(), va, &console, D3D12_RESOURCE_STATE_COMMON, 0).unwrap();
            let _registered = RegisteredTexture(key);
            for value in [0x3D, 0x9A] {
                std::ptr::write_bytes(src as *mut u8, value, PAGE);
                refresh(queue.as_raw());
                assert!(!TEXTURES.lock().unwrap().by_res[&key].pending, "the first upload must leave the pending queue");
                assert_eq!(read_r8(dev, &queue, &texture), vec![value; 64 * 64], "GPU contents follow CPU writes");
                assert_eq!(address(key), Some(va), "the title address stays in the GPU view");
            }
            let (mut count, mut id) = (1usize, 0usize);
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, &mut id), 1);
            let mut mapped = PhysicalPage { id, at: va };
            assert_eq!(kernelx::MapTitlePhysicalPages(va as *mut c_void, 1, 0, 4, &mut mapped.id) as usize, va);
            assert!(kernelx::physical_page_at(va));
            let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(mem::VirtualQuery(va as *const c_void, &mut info, std::mem::size_of_val(&info)), 0);
            // (where pages are committed on first use: not on a Mac, `kernelx::lazy::enabled`)
            if kernelx::lazy::enabled() {
                assert_eq!(info.State, mem::MEM_RESERVE, "exercise the lazy mapping before its first touch");
            }
            assert_eq!(mirror_source(va), va, "a mapped lazy page overrides the CPU mirror");
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &texture), vec![0; 64 * 64], "the untouched physical page supplies zeros");
            std::ptr::write_bytes(va as *mut u8, 0xC7, PAGE);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &texture), vec![0xC7; 64 * 64]);
            assert_eq!(kernelx::MapTitlePhysicalPages(va as *mut c_void, 1, 0, 4, std::ptr::null_mut()) as usize, va);
            assert!(!kernelx::physical_page_at(va));
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &texture), vec![0x9A; 64 * 64], "unmapping restores the earlier CPU view");
            assert_eq!(address(key), Some(va));
            dev.GetDeviceRemovedReason().unwrap();
        }
    }

    /// A physical page mapped into a GPU view but not used yet (reserved until its first
    /// access, `kernelx::lazy`) is that address's own source, not the CPU view behind it.
    /// (Test by Kalmarv, review of PR #283.)
    #[test]
    fn a_lazily_mapped_page_in_a_gpu_view_is_its_own_source() {
        use crate::hle::kernelx;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const VIEW: usize = 16 << 20;
        // (it moves PENDING: as every test that counts on it, under TEST_LOCK)
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return };
            let cpu = VirtualAlloc(std::ptr::null(), VIEW, MEM_RESERVE, PAGE_READWRITE) as usize;
            let gpu = VirtualAlloc(std::ptr::null(), VIEW, MEM_RESERVE, PAGE_READWRITE) as usize;
            kernelx::mirrors::reserved(cpu, VIEW, 0x2040_2000, 0x04);
            kernelx::mirrors::reserved(gpu, VIEW, 0x2040_2000, 0x801);
            assert_eq!(mirror_source(gpu + 0x2_0000), cpu + 0x2_0000); // nothing mapped: the CPU view
            let (mut n, mut pages) = (1usize, [0usize; 1]);
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let at = gpu + 0x2_0000;
            // a texture placed there before the page is mapped reads the CPU view …
            let mut d = [0u8; 0x38];
            d[0..4].copy_from_slice(&3u32.to_le_bytes());
            d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
            d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
            d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
            d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
            d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
            d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
            d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
            let tex = Arc::new(xg::Texture::new(&d).unwrap());
            let mut e = Entry { device: 0, va: at, src: mirror_source(at), in_gpu_view: true, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, placed: false, unmapped: false, seq: 0, unwatched: false, sent: 0, changed: 0, dynamic: false, cpu_unmapped: false, mapped: false, made: 0, lazy: false, pc_bytes: 0, writes_now: false, format: 0, later: false };
            assert_eq!(e.src, cpu + 0x2_0000);
            assert!(!recheck_source(&mut e, true), "nothing changed yet");
            assert_eq!(kernelx::MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, at);
            // … and the page mapped under it later, uploaded again
            assert!(recheck_source(&mut e, true));
            assert_eq!(e.src, at);
            assert!(e.pending);
            PENDING.fetch_sub(1, Ordering::Relaxed);
            let before = mirror_source(at);
            (at as *mut u32).write_volatile(7); // its first use commits it
            let after = mirror_source(at);
            let mut none = [0usize; 1];
            kernelx::MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, none.as_mut_ptr());
            kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr());
            kernelx::mirrors::released(cpu);
            VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
            assert_eq!(after, at);
            assert_eq!(before, at, "a page mapped at the address but not used yet is its source too");
        }
    }

    /// More written pages than one call reports: each is found once, in order, and the look
    /// resets them – a buffer that fills in the middle of the range and one that fills exactly.
    #[test]
    fn written_pages_past_a_full_buffer_are_all_found_once() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 1000;
        const PAGE: usize = 0x1000;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert!(base != 0);
            let mut buf = vec![std::ptr::null_mut::<c_void>(); 64];
            let (mut dirty, mut page) = (Vec::new(), 0u32);
            take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page);
            for written in [(0..PAGES).filter(|i| i % 7 != 3).collect::<Vec<_>>(), (0..128).map(|i| i * 5).collect()] {
                let want: Vec<usize> = written.iter().map(|i| base + i * PAGE).collect();
                for &a in &want {
                    (a as *mut u8).write_volatile(1);
                }
                dirty.clear();
                take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page);
                assert_eq!(page as usize, PAGE);
                assert_eq!(dirty, want, "{} pages written", want.len());
                dirty.clear();
                take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page);
                assert!(dirty.is_empty(), "the look reset what it reported");
            }
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A page of a GPU view is read where the command queue's page mapping shows it; only
    /// without one at the same offset of the paired CPU view. (A retail game maps most pages
    /// at the same offset in both – and some only for the GPU, from where they are in the pool.)
    #[test]
    fn a_gpu_view_page_is_read_by_the_queues_mapping_before_the_pairing() {
        use crate::hle::kernelx::{self, AllocateTitlePhysicalPages, FreeTitlePhysicalPages, MapTitlePhysicalPages, PHYS_PAGE_SIZE as PAGE};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
        const VIEW: usize = 16 << 20;
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return };
            let mut n = 2usize;
            let mut pages = [0usize; 2];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let pool = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            let cpu = VirtualAlloc(std::ptr::null(), VIEW, MEM_RESERVE, PAGE_READWRITE) as usize;
            let gpu = VirtualAlloc(std::ptr::null(), VIEW, MEM_RESERVE, PAGE_NOACCESS) as usize;
            kernelx::mirrors::reserved(cpu, VIEW, 0x2040_2000, 0x04);
            kernelx::mirrors::reserved(gpu, VIEW, 0x2040_2000, 0x801);
            assert_eq!(MapTitlePhysicalPages(pool as *mut c_void, 2, 0, 4, pages.as_mut_ptr()) as usize, pool);
            *((pool + PAGE + 8) as *mut u32) = 0xB0B0_0001; // pool page 1, where it is in the pool
            // pool page 0 for the CPU at page 2 of its view
            let mut one = [pages[0]];
            assert_eq!(MapTitlePhysicalPages((cpu + 2 * PAGE) as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, cpu + 2 * PAGE);
            *((cpu + 2 * PAGE + 8) as *mut u32) = 0xA0A0_0000;
            let read = |at: usize| {
                let mut v = 0u32;
                let all = TitleMemory::new().read(at, &mut v as *mut u32 as *mut u8, 4);
                (v, all)
            };
            // no mapping by the queue: the pairing
            assert_eq!(read(gpu + 2 * PAGE + 8), (0xA0A0_0000, true));
            assert_eq!(read(gpu + 3 * PAGE + 8), (0, false), "nothing in either view");
            assert_eq!(read_memory(gpu + 2 * PAGE, 16).0[8..12], 0xA0A0_0000u32.to_le_bytes());
            // the queue maps pool page 1 at page 2 of the GPU view and pool page 0 at page 3
            let ranges = [[1u32, 1, 1], [1, 0, 1]];
            let batch: [usize; 3] = [gpu + 2 * PAGE, 2, ranges.as_ptr() as usize];
            super::super::gpu_views::update(1, batch.as_ptr() as *const u8, pool, 2);
            assert_eq!(read(gpu + 2 * PAGE + 8), (0xB0B0_0001, true), "the queue's mapping, not the CPU view's page");
            assert_eq!(read(gpu + 3 * PAGE + 8), (0xA0A0_0000, true), "a page the CPU has at another offset");
            let before = memory_hash(gpu + 2 * PAGE, 2 * PAGE);
            *((pool + PAGE + 0x100) as *mut u8) = 1;
            assert_ne!(before, memory_hash(gpu + 2 * PAGE, 2 * PAGE), "a write where the page is shows");
            // unmapped by the queue: the pairing again
            let ranges = [[2u32, 0, 2]];
            let batch: [usize; 3] = [gpu + 2 * PAGE, 1, ranges.as_ptr() as usize];
            super::super::gpu_views::update(1, batch.as_ptr() as *const u8, pool, 2);
            assert_eq!(read(gpu + 2 * PAGE + 8), (0xA0A0_0000, true));
            assert_eq!(read(gpu + 3 * PAGE + 8), (0, false));
            let mut none = [0usize];
            MapTitlePhysicalPages((cpu + 2 * PAGE) as *mut c_void, 1, 0, 4, none.as_mut_ptr());
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
            kernelx::mirrors::released(cpu);
            for r in [pool, cpu, gpu] {
                VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }

    const SRV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);
    const ALL: u32 = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// One state while every subresource has it, one each while they differ.
    #[test]
    fn transitions_per_subresource_and_back_to_one_state() {
        let mut s = vec![D3D12_RESOURCE_STATE_COMMON];
        apply_transition(&mut s, 4, ALL, SRV);
        assert_eq!(s, vec![SRV]);
        apply_transition(&mut s, 4, 2, D3D12_RESOURCE_STATE_COPY_SOURCE);
        assert_eq!(s, vec![SRV, SRV, D3D12_RESOURCE_STATE_COPY_SOURCE, SRV]);
        apply_transition(&mut s, 4, 9, D3D12_RESOURCE_STATE_COPY_DEST); // no subresource 9
        assert_eq!(s, vec![SRV, SRV, D3D12_RESOURCE_STATE_COPY_SOURCE, SRV]);
        apply_transition(&mut s, 4, 2, SRV);
        assert_eq!(s, vec![SRV]);
        apply_transition(&mut s, 4, 1, D3D12_RESOURCE_STATE_COPY_DEST);
        apply_transition(&mut s, 4, ALL, D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(s, vec![D3D12_RESOURCE_STATE_COMMON]);
        // a texture of one subresource: subresource 0 is all of it
        let mut one = vec![SRV];
        apply_transition(&mut one, 1, 0, D3D12_RESOURCE_STATE_COPY_SOURCE);
        assert_eq!(one, vec![D3D12_RESOURCE_STATE_COPY_SOURCE]);
    }

    /// A texture kept in step: the title's transitions count once their list is submitted, in
    /// submission order, each time it is; a Reset forgets them; other resources are not noted.
    #[test]
    fn transitions_apply_when_their_list_is_submitted() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // RGBA8 64×64, 3 mips, 2 slices (6 subresources), 4KB_S
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&2u16.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&3u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        let tex = Arc::new(xg::Texture::new(&d).unwrap());
        assert_eq!(subresource_count(&tex), 6);
        // fake resource / list keys, never dereferenced: GPU-written, so no refresh uploads it
        let (res, other, l1, l2) = (0x7E57_0000_1000usize, 0x7E57_0000_2000usize, 0x7E57_0000_3000usize, 0x7E57_0000_4000usize);
        TEXTURES.lock().unwrap().insert(res, Entry { device: 0, va: 0x7E57_0000_0000, src: 0x7E57_0000_0000, in_gpu_view: false, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: true, placed: false, unmapped: false, seq: 0, unwatched: false, sent: 0, changed: 0, dynamic: false, cpu_unmapped: false, mapped: false, made: 0, lazy: false, pc_bytes: 0, writes_now: false, format: 0, later: false });
        TEXTURES_LEN.fetch_add(1, Ordering::Relaxed);
        let states = || TEXTURES.lock().unwrap().by_res.get(&res).unwrap().states.clone();
        let (p1, p2) = (l1 as *mut c_void, l2 as *mut c_void);

        note_transitions(l1, &[(res, ALL, SRV), (other, ALL, D3D12_RESOURCE_STATE_RENDER_TARGET), (res, 4, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        assert_eq!(LIST_NOTES.lock().unwrap().get(&l1).map(|v| v.len()), Some(2), "only the texture kept in step is noted");
        assert_eq!(states(), vec![D3D12_RESOURCE_STATE_COMMON], "recorded, not run yet");
        note_transitions(l2, &[(res, 4, SRV), (res, 0, D3D12_RESOURCE_STATE_COPY_DEST)]);
        submitted(&[p1]);
        let mut want = vec![SRV; 6];
        want[4] = D3D12_RESOURCE_STATE_COPY_SOURCE;
        assert_eq!(states(), want);
        submitted(&[p2]);
        want[4] = SRV;
        want[0] = D3D12_RESOURCE_STATE_COPY_DEST;
        assert_eq!(states(), want);
        // l1 runs again (a closed list may): its transitions again, after l2's
        submitted(&[p2, p1]);
        assert_eq!(states(), {
            let mut w = vec![SRV; 6];
            w[4] = D3D12_RESOURCE_STATE_COPY_SOURCE;
            w
        });
        list_reset(l1);
        list_reset(l2);
        submitted(&[p1, p2]);
        assert_eq!(states()[4], D3D12_RESOURCE_STATE_COPY_SOURCE, "a reset list has nothing to apply");
        forget(res);
        assert!(LIST_NOTES.lock().unwrap().get(&l1).is_none());
    }

    /// The title's bytes are used where they are when all of them are readable, and read with the
    /// pages that are not committed as zeros otherwise – the same bytes either way.
    #[test]
    fn title_bytes_are_used_in_place_when_all_are_readable() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 << 12, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            for page in [0usize, 2] {
                VirtualAlloc((base + (page << 12)) as *const c_void, 1 << 12, MEM_COMMIT, PAGE_READWRITE);
                std::ptr::write_bytes((base + (page << 12)) as *mut u8, 0xA0 + page as u8, 1 << 12);
            }
            let whole = title_bytes(base, 1 << 12);
            if crate::util::mac_host() {
                // (a Mac host always reads the title's bytes, `title_bytes`)
                assert!(matches!(whole, std::borrow::Cow::Owned(_)), "a Mac host reads the bytes");
            } else {
                assert!(matches!(whole, std::borrow::Cow::Borrowed(_)), "a committed page is not copied");
                assert_eq!(whole.as_ptr() as usize, base);
            }
            assert!(whole.iter().all(|&b| b == 0xA0));
            let holed = title_bytes(base, 3 << 12);
            assert!(matches!(holed, std::borrow::Cow::Owned(_)), "a range with a reserved page is read");
            assert_eq!(&holed[..], &read_committed(base, 3 << 12)[..]);
            assert!(holed[..1 << 12].iter().all(|&b| b == 0xA0) && holed[1 << 12..2 << 12].iter().all(|&b| b == 0) && holed[2 << 12..].iter().all(|&b| b == 0xA2));
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    fn seen(key: usize, size: usize) -> Seen {
        Seen { key, size, dynamic: false, mapped: false, now: false, changed: 0, made: 0, pool: false }
    }

    /// Textures that never changed are all looked at within about (their bytes / `TURN_BYTES`)
    /// submits, a texture larger than a turn included.
    #[test]
    fn every_unchanged_texture_gets_its_turn() {
        let all: Vec<Seen> = (0..200).map(|k| seen(0x1000 + k, if k == 7 { 5 << 20 } else { 300 << 10 })).collect();
        let total: usize = all.iter().map(|e| e.size).sum();
        let mut cursors = [0usize; 3];
        let mut seen_at = vec![0usize; all.len()];
        let looks = total / TURN_BYTES + all.len();
        let mut picked = 0;
        for look in 1..=looks {
            for i in pick(&all, 1000, look % 3 == 1, &mut cursors) {
                if seen_at[i] == 0 {
                    seen_at[i] = look;
                    picked += 1;
                }
            }
            if picked == all.len() {
                break;
            }
        }
        assert_eq!(picked, all.len(), "all looked at");
        let last = *seen_at.iter().max().unwrap();
        // (a submit takes whole textures: at least a turn less one of them)
        assert!(last <= total / (TURN_BYTES - (300 << 10)) + 2, "after {last} submits for {} MiB", total >> 20);
        // one submit compares one turn's bytes (or its one large texture)
        let n: usize = pick(&all, 1000, false, &mut cursors).iter().map(|&i| all[i].size).sum();
        assert!(n <= TURN_BYTES.max(5 << 20));
    }

    /// A texture whose content changed is looked at before every submit for `HOT_FRAMES`
    /// frames, then before each frame's first submit; one the title mapped is found in its own
    /// turn however many others wait; the young have theirs.
    #[test]
    fn changed_mapped_and_young_textures_come_first() {
        let mut all: Vec<Seen> = (0..500).map(|k| seen(0x1000 + k, 2 << 20)).collect();
        all[300].dynamic = true;
        all[300].changed = 990;
        all[450].mapped = true; // a glyph cache: mapped once, never changed so far
        all[451].mapped = true;
        all[20].made = 900; // made 100 frames ago
        let mut cursors = [0usize; 3];
        let frame = 1000;
        // hot: every submit
        for new_frame in [true, false, false] {
            assert!(pick(&all, frame, new_frame, &mut cursors).contains(&300));
        }
        // the two mapped textures alternate: each within two submits
        let a = pick(&all, frame, false, &mut cursors);
        let b = pick(&all, frame, false, &mut cursors);
        assert!(a.contains(&450) != a.contains(&451));
        assert!(a.contains(&450) != b.contains(&450));
        // the young one: every submit (it is the only one in its turn)
        assert!(a.contains(&20) && b.contains(&20));
        // no longer hot: the first submit of a frame only
        let later = frame + HOT_FRAMES + 50;
        assert!(pick(&all, later, true, &mut cursors).contains(&300));
        assert!(!pick(&all, later, false, &mut cursors).contains(&300));
        // a changed texture is not in a turn as well
        assert_eq!(pick(&all, later, true, &mut cursors).iter().filter(|&&i| i == 300).count(), 1);
        // one just unmapped: before this submit, whatever else waits, and once
        all[77].now = true;
        assert_eq!(pick(&all, later, false, &mut cursors).iter().filter(|&&i| i == 77).count(), 1);
    }

    /// A GPU view's texture that changed (streamed in) is looked at once a frame, not before
    /// every submit; one that never changed has its turn like any other.
    #[test]
    fn a_gpu_views_changed_texture_is_looked_at_once_a_frame() {
        let mut all: Vec<Seen> = (0..500).map(|k| seen(0x1000 + k, 2 << 20)).collect();
        for e in all.iter_mut() {
            e.pool = true;
        }
        all[300].dynamic = true;
        all[300].changed = 999;
        let mut cursors = [0usize; 3];
        assert!(pick(&all, 1000, true, &mut cursors).contains(&300));
        assert!(!pick(&all, 1000, false, &mut cursors).contains(&300));
        assert!(!pick(&all, 1000, false, &mut cursors).contains(&300));
        assert!(pick(&all, 1001, true, &mut cursors).contains(&300));
        // changed in this frame: before its later submits too
        all[300].changed = 1001;
        assert!(pick(&all, 1001, false, &mut cursors).contains(&300));
        all[300].changed = 999;
        // the others: one turn's bytes a submit
        let n = pick(&all, 1001, false, &mut cursors).len();
        assert_eq!(n, 1);
    }

    /// More changed textures than `HOT_BYTES`: the rest are looked at in their turn.
    #[test]
    fn hot_textures_over_the_limit_wait_their_turn() {
        let mut all: Vec<Seen> = (0..40).map(|k| seen(0x1000 + k, 4 << 20)).collect();
        for e in all.iter_mut() {
            e.dynamic = true;
            e.changed = 100;
        }
        let mut cursors = [0usize; 3];
        let mut got = vec![false; all.len()];
        for _ in 0..40 {
            let p = pick(&all, 101, false, &mut cursors);
            assert!(p.iter().map(|&i| all[i].size).sum::<usize>() <= HOT_BYTES + (4 << 20));
            p.into_iter().for_each(|i| got[i] = true);
        }
        assert!(got.iter().all(|&g| g));
    }

    /// The content hash tells a change of one byte anywhere and reads what it is given.
    #[test]
    fn memory_hash_tells_a_one_byte_change() {
        let mut m = vec![0u8; 3 * 4096 + 37];
        for (i, b) in m.iter_mut().enumerate() {
            *b = (i * 31 >> 3) as u8;
        }
        let h = unsafe { memory_hash(m.as_ptr() as usize, m.len()) };
        assert_eq!(h, unsafe { memory_hash(m.as_ptr() as usize, m.len()) });
        for at in [0usize, 1, 31, 32, 4095, 4096, 8191, m.len() - 38, m.len() - 1] {
            m[at] ^= 0x10;
            assert_ne!(h, unsafe { memory_hash(m.as_ptr() as usize, m.len()) }, "byte {at}");
            m[at] ^= 0x10;
        }
        assert_ne!(h, unsafe { memory_hash(m.as_ptr() as usize, m.len() - 1) });
    }

    /// Only the wanted parts of the watched regions are scanned, merged, one region each.
    #[test]
    fn watch_ranges_clip_and_merge() {
        let regions = [(0x10000, 0x10000), (0x40000, 0x10000), (0x1000_0000, 0x1000_0000)];
        let wanted = vec![(0x12000, 0x13000), (0x11000, 0x12800), (0x1F000, 0x41000), (0x60000, 0x61000)];
        assert_eq!(watch_ranges(&regions, wanted), vec![(0x11000, 0xF000), (0x40000, 0x10000)]);
        // ranges a gap of under WATCH_GAP apart: one scan; further apart: two
        let wanted = vec![(0x1000_0000, 0x1000_1000), (0x1008_0000, 0x1008_1000), (0x1100_0000, 0x1100_1000), (0x1800_0000, 0x1800_1000)];
        assert_eq!(watch_ranges(&regions, wanted), vec![(0x1000_0000, 0x100_1000), (0x1800_0000, 0x1000)]);
        // a merged range over two regions: a piece in each, whatever order the regions come in
        let regions = [(0x40000, 0x10000), (0x10000, 0x10000)];
        assert_eq!(watch_ranges(&regions, vec![(0x18000, 0x48000)]), vec![(0x18000, 0x8000), (0x40000, 0x8000)]);
        // a region between two merged ranges, and one past them all
        let regions = [(0x2000_0000, 0x10_0000), (0x9000_0000, 0x1000)];
        assert_eq!(watch_ranges(&regions, vec![(0x1000_0000, 0x1000_1000), (0x2008_0000, 0x2009_0000)]), vec![(0x2008_0000, 0x1_0000)]);
    }

    /// The textures of a batch detiled on several threads come back as on one: complete and in
    /// order (2D with mips and slices, 3D, BC7, a tiny one; more textures than threads).
    #[test]
    fn a_batch_detiled_on_several_threads_matches_one_thread() {
        let descs = [
            console_desc(3, 64, 64, 2, 3, 28, 0x105),
            console_desc(3, 200, 72, 1, 5, 28, 0x105),
            console_desc(4, 40, 24, 6, 3, 28, 0x105),
            console_desc(3, 256, 256, 1, 9, 98, 0x10A),
            console_desc(3, 4, 4, 1, 1, 28, 0x105),
            console_desc(3, 128, 32, 3, 2, 28, 0x105),
            console_desc(3, 64, 64, 1, 1, 28, 0x105),
        ];
        let textures: Vec<xg::Texture> = descs.iter().map(|d| xg::Texture::new(d).unwrap()).collect();
        // each texture's console memory: distinct bytes per texture
        let mems: Vec<Vec<u8>> = textures.iter().enumerate().map(|(t, x)| (0..x.size() as usize).map(|i| (i * 7 + t * 61) as u8).collect()).collect();
        let picked: Vec<(usize, &xg::Texture, Option<&[bool]>)> = mems.iter().zip(&textures).map(|(m, x)| (m.as_ptr() as usize, x, None)).collect();
        unsafe {
            let one = subresources_on(&picked, 1);
            assert!(one.iter().all(|s| !s.is_empty()), "a texture gave no subresources");
            for threads in [2, 3, 8] {
                assert!(subresources_on(&picked, threads) == one, "{threads} threads differ from one");
            }
            // with masks (lazy textures, `upload_batch_masked`): what a mask has is as without;
            // what it leaves out has its shape and no texels
            let masks: Vec<Vec<bool>> = one.iter().map(|subs| (0..subs.len()).map(|k| k % 2 == 1).collect()).collect();
            let masked: Vec<(usize, &xg::Texture, Option<&[bool]>)> = picked.iter().zip(&masks).map(|(&(va, x, _), m)| (va, x, Some(m.as_slice()))).collect();
            for threads in [1, 3] {
                let got = subresources_on(&masked, threads);
                for (t, (subs, want)) in got.iter().zip(&one).enumerate() {
                    let is_3d = u32::from_le_bytes(descs[t][0..4].try_into().unwrap()) == 4;
                    for (k, (s, w)) in subs.iter().zip(want).enumerate() {
                        assert_eq!((s.rows, s.row_bytes, s.depth), (w.rows, w.row_bytes, w.depth), "texture {t} subresource {k}: shape");
                        if k % 2 == 1 || is_3d {
                            assert!(s.data == w.data, "texture {t} subresource {k}: texels");
                        } else {
                            assert!(s.data.is_empty(), "texture {t} subresource {k}: left out, no texels");
                        }
                    }
                }
            }
        }
    }

    fn console_desc(dim: u32, w: u64, h: u32, array_or_depth: u16, mips: u16, format: u32, layout: u32) -> [u8; 0x38] {
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&dim.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&w.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&h.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&array_or_depth.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&format.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&layout.to_le_bytes());
        d
    }

    /// The view census's reads of the table: every entry, active and shadowed; same-range aliases by
    /// console format pair; and a texture `retire_range` drops (a GPU-owned placement over its
    /// memory) is gone from the census while – alive in MADE – it is counted live there, as retired
    /// (`v.missed[0]`: the census's live bytes are a floor).
    #[test]
    fn the_census_reads_every_entry_and_a_retired_texture_stays_live_in_made() {
        use super::super::device_x::{Made, MadeAs};
        use super::super::real::ViewTexture;
        let tex = |format: u32| Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, format, 0x105)).unwrap());
        let entry = |va: usize, format: u32| Entry {
            device: 0,
            va,
            src: va,
            in_gpu_view: false,
            tex: tex(format),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            placed: false,
            unmapped: false,
            seq: 0,
            unwatched: false,
            sent: 0,
            changed: 0,
            dynamic: false,
            cpu_unmapped: false,
            mapped: false,
            made: 0,
            lazy: false,
            pc_bytes: 0x1_0000,
            writes_now: false,
            format,
            later: false,
        };
        assert_eq!((tex(28).size(), tex(29).size()), (0x4000, 0x4000));
        let (a, b, c, d) = (0x7A1E_2D01usize, 0x7A1E_2D02usize, 0x7A1E_2D03usize, 0x7A1E_2D04usize);
        let mut t = Table::new();
        t.insert(a, entry(0x10_0000, 28));
        // (a committed alias of the same range: both active)
        t.insert(b, entry(0x10_0000, 29));
        t.insert(c, entry(0x20_0000, 28));
        // (over part of c: c shadowed)
        t.insert(d, entry(0x20_2000, 28));
        let read = |t: &Table| {
            let mut s = Vec::new();
            t.snapshot(&mut s);
            s.sort_unstable_by_key(|k| k.res);
            s
        };
        let before = read(&t);
        assert_eq!(before.iter().map(|k| (k.res, k.va, k.size, k.pc, k.shadowed)).collect::<Vec<_>>(), vec![
            (a, 0x10_0000, 0x4000, 0x1_0000, false),
            (b, 0x10_0000, 0x4000, 0x1_0000, false),
            (c, 0x20_0000, 0x4000, 0x1_0000, true),
            (d, 0x20_2000, 0x4000, 0x1_0000, false),
        ]);
        assert_eq!(t.alias_pairs(), vec![((28, 29), 1, 0x1_0000)], "b: an alias of a's range");
        // a GPU-owned texture placed over a's and b's memory retires them from the census
        assert_eq!(t.retire_range(0x10_0000, 0x10_4000).1, 2);
        let after = read(&t);
        assert_eq!(after.iter().map(|k| k.res).collect::<Vec<_>>(), vec![c, d]);
        assert!(t.alias_pairs().is_empty());
        // three at one range: each alias with the first's format
        let mut three = Table::new();
        for (res, format) in [(a, 28), (b, 29), (c, 30)] {
            three.insert(res, entry(0x30_0000, format));
        }
        let mut p = three.alias_pairs();
        p.sort_unstable();
        assert_eq!(p, vec![((28, 29), 1, 0x1_0000), ((28, 30), 1, 0x1_0000)]);
        // MADE still holds a and b (views by address made them, kept in step then)
        let made = |res: usize| ViewTexture { res, made: Some(MadeAs { how: Made::Committed, pc: 0x1_0000, kept: true }) };
        let views = [made(a), made(b), made(c)];
        assert_eq!(super::super::view_census::classes_for_test(&views, &before), ([2, 1, 0, 0], 3));
        assert_eq!(super::super::view_census::classes_for_test(&views, &after), ([0, 1, 2, 0], 3), "retired, still counted live");
    }

    /// Overlapping textures shadow earlier ones so dead placements never re-upload over shared
    /// `vram::Pages` tiles; different-range overlaps request unmapping while exact same-range
    /// overlaps stay mapped; releasing a newer placement reactivates uncovered older ones.
    #[test]
    fn overlapping_placements_retire_superseded_entries() {
        let tex_16k = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
        let tex_64k = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
        assert_eq!((tex_16k.size(), tex_64k.size()), (0x4000, 0x1_0000));
        let entry = |va: usize, tex: &Arc<xg::Texture>, pending: bool, placed: bool| Entry {
            device: 0,
            va,
            src: va,
            in_gpu_view: false,
            tex: Arc::clone(tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending,
            gpu_written: false,
            placed,
            unmapped: false,
            seq: 0,
            unwatched: false,
            sent: 0,
            changed: 0,
            dynamic: false,
            cpu_unmapped: false,
            mapped: false,
            made: 0,
            lazy: false,
            pc_bytes: 0,
            writes_now: false,
            format: 0,
            later: false,
        };
        let mut tbl = Table::new();
        // Two adjacent placed 16 KiB textures + one placed 64 KiB texture after them.
        assert_eq!(tbl.insert(1, entry(0x10_0000, &tex_16k, true, true)), (1, vec![]));
        assert_eq!(tbl.insert(2, entry(0x10_4000, &tex_16k, true, true)), (1, vec![]));
        assert_eq!(tbl.insert(3, entry(0x11_0000, &tex_64k, false, true)), (0, vec![]));
        assert_eq!(tbl.by_res.len(), 3);
        // Exact same-range sibling over 2 shadows 2 without unmapping (tiles are shared).
        assert_eq!(tbl.insert(20, entry(0x10_4000, &tex_16k, false, true)), (-1, vec![]));
        assert!(!tbl.by_res.contains_key(&2) && tbl.shadowed.contains_key(&2));
        // A 64 KiB placed texture at 0x10_0000 supersedes 1, 20, and shadowed sibling 2 (all different range).
        let (delta, mut unmap) = tbl.insert(4, entry(0x10_0000, &tex_64k, true, true));
        unmap.sort_unstable();
        assert_eq!((delta, unmap), (0, vec![1, 2, 20]));
        assert!(tbl.by_res.contains_key(&3) && tbl.by_res.contains_key(&4));
        // Releasing 4 uncovers newest non-overlapping shadowed entries (1 and 20) and requests remap.
        let (removed, delta, mut remap) = tbl.remove(4);
        remap.sort_unstable();
        assert_eq!((removed, delta, remap), (true, 1, vec![1, 20]));
        assert!(tbl.by_res.contains_key(&1) && tbl.by_res.contains_key(&20) && tbl.shadowed.contains_key(&2));
        // Releasing 20 uncovers 2; releasing middle of a 3-chain still uncovers oldest when top goes.
        let (removed, _, remap) = tbl.remove(20);
        assert_eq!((removed, remap), (true, vec![2]));
        assert!(tbl.by_res.contains_key(&2));
        assert_eq!(tbl.insert(5, entry(0x10_8000, &tex_64k, true, true)).0, 1);
        assert_eq!(tbl.overlapping(0x10_0000, 0x1_0000), vec![(1, 0x10_0000), (2, 0x10_4000), (5, 0x10_8000)]);
        // Two committed resources with the exact same range coexist; a shifted one shadows them.
        assert_eq!(tbl.insert(10, entry(0x20_0000, &tex_16k, true, false)), (1, vec![]));
        assert_eq!(tbl.insert(11, entry(0x20_0000, &tex_16k, true, false)), (1, vec![]));
        assert!(tbl.by_res.contains_key(&10) && tbl.by_res.contains_key(&11));
        assert_eq!(tbl.insert(12, entry(0x20_0000, &tex_64k, true, false)), (-1, vec![]));
        assert!(!tbl.by_res.contains_key(&10) && !tbl.by_res.contains_key(&11) && tbl.by_res.contains_key(&12));

        // A superseded placement no reference can be taken of on the Mac (`clone_resource`: a
        // synthetic COM object, its vtable not XCL's) is not cloned there; elsewhere it is.
        #[repr(C)]
        struct FakeResource {
            vtable: *const usize,
            refs: AtomicU64,
        }
        unsafe extern "system" fn add_ref(this: *mut FakeResource) -> u32 {
            ((*this).refs.fetch_add(1, Ordering::Relaxed) + 1) as u32
        }
        unsafe extern "system" fn release(this: *mut FakeResource) -> u32 {
            ((*this).refs.fetch_sub(1, Ordering::Relaxed) - 1) as u32
        }
        let vtable = [0, add_ref as usize, release as usize];
        let mut older = FakeResource { vtable: vtable.as_ptr(), refs: AtomicU64::new(1) };
        let older_address = std::ptr::from_mut(&mut older) as usize;
        let mut overlap = Table::new();
        overlap.insert(older_address, entry(0x30_0000, &tex_16k, true, true));
        let (_, unmap) = overlap.insert(13, entry(0x30_0000, &tex_64k, true, true));
        assert_eq!(unmap, vec![older_address]);
        assert!(unsafe { clone_resources(&unmap, true) }.is_empty());
        assert_eq!(older.refs.load(Ordering::Relaxed), 1);
        let refs = unsafe { clone_resources(&unmap, false) };
        assert_eq!(older.refs.load(Ordering::Relaxed), 2);
        drop(refs);
        assert_eq!(older.refs.load(Ordering::Relaxed), 1);
    }

    /// Real GPU (#248): placed title textures share `vram::Pages` so streaming unreleased
    /// overlapping placements stays bounded in video memory, superseded textures never corrupt
    /// newer placements on shared tiles, 4 KiB-aligned neighbours never false-alias, and mip
    /// chains (including packed mips), cubemap arrays (`extra_pages`) and 3D volumes upload intact.
    #[test]
    fn placed_title_textures_share_vram_and_preserve_pixels() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::Graphics::Dxgi::*;
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let Ok(adapter) = factory.EnumAdapters1(0) else {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: no adapter");
                return;
            };
            if adapter.GetDesc1().is_ok_and(|d| {
                d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
                    || String::from_utf16_lossy(&d.Description).contains("Basic Render Driver")
            }) {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: software adapter");
                return;
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev else {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: no D3D12 device");
                return;
            };
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
                || opts.ResourceHeapTier.0 < 2
                || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
            {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: tiled tier < 2");
                return;
            }
            // An adapter that reports tier 2 but refuses a reserved cube with packed mips
            // (GitHub's runner) does not run the shared-page path this test is about.
            {
                let mut cube: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(super::super::device_x::pc_resource_desc(&console_desc(3, 256, 256, 6, 9, 28, 0x105)).as_ptr() as *const _);
                cube.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
                let mut r: Option<ID3D12Resource> = None;
                if dev.CreateReservedResource(&cube, D3D12_RESOURCE_STATE_COMMON, None, &mut r).is_err() || r.is_none() {
                    println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: this adapter makes no reserved cube with mips");
                    return;
                }
            }
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let Some(uma) = crate::gpu::uma::get() else {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: no UMA");
                return;
            };
            if !super::super::vram::on_pages() {
                crate::gpu::recomp::runner::skip_config("title textures are not on shared pages on this host (XCL_VRAM_ARENAS)");
                return;
            }
            let pool_size = 16usize << 20;
            let Some(base) = uma.alloc(pool_size, 0x1_0000).map(|p| p as usize) else {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: UMA alloc failed");
                return;
            };
            let memory: IDXGIAdapter3 = adapter.cast().unwrap();
            let local_vram = || {
                let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                let _ = memory.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut i);
                i.CurrentUsage
            };
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let place_tex = |va: usize, desc: &[u8; 0x38]| -> ID3D12Resource {
                let mut p = std::ptr::null_mut();
                let hr = super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, desc.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
                assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
                assert!(super::super::vram::is_placed_texture(p as usize), "expected shared vram::Pages texture at {va:#x}");
                ID3D12Resource::from_raw(p)
            };
            let write_tiled = |va: usize, desc: &[u8; 0x38], seed: u8| {
                let tex = xg::Texture::new(desc).unwrap();
                let s = tex.texels().unwrap();
                let bytes = std::slice::from_raw_parts_mut(va as *mut u8, tex.size() as usize);
                bytes.fill(0);
                if s.depth > 0 {
                    for (m, l) in s.chain.levels.iter().enumerate() {
                        let pat: Vec<u8> = (0..l.width * l.height * l.depth * s.bpe as usize).map(|k| seed.wrapping_add(m as u8).wrapping_add((k * 13) as u8)).collect();
                        s.chain.tile_volume(bytes, m, &pat);
                    }
                } else {
                    for slice in 0..s.array as usize {
                        let dst = &mut bytes[slice * s.chain.slice_bytes..(slice + 1) * s.chain.slice_bytes];
                        for (m, l) in s.chain.levels.iter().enumerate() {
                            let pat: Vec<u8> = (0..l.width * l.height * s.bpe as usize).map(|k| seed.wrapping_add((slice * 31 + m * 7) as u8).wrapping_add((k * 13) as u8)).collect();
                            s.chain.tile_level(dst, m, slice, &pat);
                        }
                    }
                }
            };
            let read_sub = |r: &ID3D12Resource, sub: u32| -> Vec<u8> {
                let rd = r.GetDesc();
                let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
                dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
                let mut rb: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .unwrap();
                let rb = rb.unwrap();
                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.Close().unwrap();
                own_work(|| {
                    super::super::vram::before_execute(&queue);
                    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                    texture::wait(&dev, &queue).unwrap();
                });
                let mut p = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut p)).unwrap();
                let slice_pitch = fp.Footprint.RowPitch as usize * rows as usize;
                let mut out = Vec::with_capacity(fp.Footprint.Depth as usize * rows as usize * row_bytes as usize);
                for z in 0..fp.Footprint.Depth as usize {
                    for y in 0..rows as usize {
                        out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(z * slice_pitch + y * fp.Footprint.RowPitch as usize), row_bytes as usize));
                    }
                }
                rb.Unmap(0, None);
                out
            };

            // 1. Streaming 512 unreleased 1 MiB textures (512 MiB placed) across 16 MiB stays bounded
            // with zero additional page growth after the 16 MiB working set is covered.
            let dev_key = dev.as_raw() as usize;
            let dev_pages = || super::super::vram::page_bytes_for(dev_key).0;
            let stream_desc = console_desc(3, 512, 512, 1, 1, 28, 0x109); // 64KB_S, 1 MiB
            let (pages0, vram0, kept0) = (dev_pages(), local_vram(), counts().0);
            let mut leaked_refs = Vec::with_capacity(512);
            for k in 0..16usize {
                leaked_refs.push(place_tex(base + k * (1 << 20), &stream_desc));
            }
            let (pages16, vram16) = (dev_pages(), local_vram());
            for k in 16..512usize {
                leaked_refs.push(place_tex(base + (k % 16) * (1 << 20), &stream_desc));
            }
            let (pages_delta, vram_delta, vram_after_fill, kept_delta) = (
                dev_pages() - pages0,
                local_vram().saturating_sub(vram0) as usize,
                local_vram().saturating_sub(vram16) as usize,
                counts().0 - kept0,
            );
            println!("512 unreleased 1 MiB textures over 16 MiB: +{pages_delta} B pages (after fill: +{} B), +{vram_delta} B local VRAM (after fill: +{vram_after_fill} B), +{kept_delta} active kept", dev_pages() - pages16);
            assert_eq!(pages_delta, 16 << 20, "pages must equal covered 16 MiB, not 512 MiB");
            assert_eq!(dev_pages(), pages16, "no pages added after working set is covered");
            // (the process's local video memory is not asserted: other GPU tests in the process
            // allocate at the same time - on an RX 9070 it read +672 MB under --test-threads=4 and
            // stayed within the bound alone; the page count above is what this change controls)
            let _ = vram_after_fill;
            assert_eq!(kept_delta, 16, "superseded placements must be retired from active tracking");

            // 2. Overlap integrity (rows 4, 5, 6) + unmap/remap on different-range overlap:
            // (a) Exact same range: old object sees new uploads (row 4); releasing new object
            // reactivates old object for subsequent CPU rewrites (row 6).
            let same_desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB
            let same_a = place_tex(base + 0x1000, &same_desc); // 4 KiB offset too!
            write_tiled(base + 0x1000, &same_desc, 0x1A);
            refresh(queue.as_raw());
            let same_b = place_tex(base + 0x1000, &same_desc);
            write_tiled(base + 0x1000, &same_desc, 0x2B);
            refresh(queue.as_raw());
            let want_2b = subresources(base + 0x1000, &xg::Texture::new(&same_desc).unwrap()).swap_remove(0).data;
            assert_eq!(read_sub(&same_b, 0), want_2b, "row 3: new placement readback");
            assert_eq!(read_sub(&same_a, 0), want_2b, "row 4: older exact-range alias shares tiles");
            drop(same_b);
            write_tiled(base + 0x1000, &same_desc, 0x3C);
            refresh(queue.as_raw());
            assert_eq!(read_sub(&same_a, 0), subresources(base + 0x1000, &xg::Texture::new(&same_desc).unwrap())[0].data, "row 6: releasing newer placement reactivates older one");
            drop(same_a);

            // (b) Partial / different-range overlap (row 5 + unmap dead tail + remap on release):
            let old_desc = console_desc(3, 512, 512, 1, 1, 28, 0x109); // 1 MiB
            let new_desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB
            drop(leaked_refs);
            let old_res = place_tex(base, &old_desc);
            write_tiled(base, &old_desc, 0xAA);
            refresh(queue.as_raw());
            assert_eq!(read_sub(&old_res, 0), subresources(base, &xg::Texture::new(&old_desc).unwrap())[0].data);
            // Place B at base + 256 KiB (overlaps old_res tail); writing into old_res's first
            // 256 KiB must NOT re-upload old_res over B (row 5).
            let new_res = place_tex(base + 0x4_0000, &new_desc);
            write_tiled(base + 0x4_0000, &new_desc, 0x55);
            refresh(queue.as_raw());
            let want_b = subresources(base + 0x4_0000, &xg::Texture::new(&new_desc).unwrap()).swap_remove(0).data;
            *(base as *mut u8) ^= 0xFF; // dirty page outside B, inside old_res
            refresh(queue.as_raw());
            assert_eq!(read_sub(&new_res, 0), want_b, "row 5: stale shadowed texture corrupted B");
            // Releasing B remaps previously-unmapped old_res cleanly and restores its pixels.
            drop(new_res);
            write_tiled(base, &old_desc, 0xD4);
            refresh(queue.as_raw());
            assert_eq!(read_sub(&old_res, 0), subresources(base, &xg::Texture::new(&old_desc).unwrap())[0].data, "reactivated unmapped texture remapped cleanly");
            drop(old_res);

            // 3. 4 KiB-aligned adjacent textures inside one 64 KiB page + straddling page boundary,
            // plus reclaiming dead extra_pages when overwritten by a larger placement without Release.
            let d16 = console_desc(3, 64, 64, 1, 1, 28, 0x105); // 4KB_S, 16 KiB
            let d64 = console_desc(3, 128, 128, 1, 1, 28, 0x105); // 4KB_S, 64 KiB
            let adj_specs = [(0x0000usize, d16, 0x11u8), (0x4000, d16, 0x22), (0x8000, d16, 0x33), (0xC000, d64, 0x44), (0x1_C000, d16, 0x55)];
            let adj: Vec<_> = adj_specs.iter().map(|&(off, d, _)| place_tex(base + off, &d)).collect();
            for &(off, d, seed) in &adj_specs {
                write_tiled(base + off, &d, seed);
            }
            refresh(queue.as_raw());
            for (r, &(off, d, _)) in adj.iter().zip(&adj_specs) {
                assert_eq!(read_sub(r, 0), subresources(base + off, &xg::Texture::new(&d).unwrap())[0].data, "4 KiB neighbour at +{off:#x} crosstalk");
            }
            let pages_before_reuse = dev_pages();
            let reused = place_tex(base + 0x4000, &d16);
            assert_eq!(dev_pages(), pages_before_reuse, "reusing unaligned va must share extra_pages tile");
            // Overwrite the first 64 KiB (covering +0x0000, +0x4000 (both adj[1] & reused), +0x8000, +0xC000)
            // WITHOUT releasing adj/reused: dead extra_pages (+0x4000, +0x8000) must drop immediately!
            let cover = place_tex(base, &d64);
            let pages_after_cover = dev_pages();
            assert!(pages_after_cover < pages_before_reuse, "superseded unaligned extra_pages must be reclaimed immediately ({pages_before_reuse} -> {pages_after_cover})");
            drop((cover, reused, adj));

            // 4. Full mip chain (standard + packed mips, RGBA8 & BC7), tiny all-packed mips,
            // 6-slice cubemap (exercises extra_pages reuse), and 3D volume texture (Tier 3).
            let shapes = [
                ("2D 512x512 RGBA8 10 mips", console_desc(3, 512, 512, 1, 10, 28, 0x109)),
                ("2D 1024x1024 BC7 11 mips", console_desc(3, 1024, 1024, 1, 11, 98, 0x109)),
                ("2D 64x64 RGBA8 all-packed 7 mips", console_desc(3, 64, 64, 1, 7, 28, 0x105)),
                ("2D 256x256x6 cubemap 9 mips", console_desc(3, 256, 256, 6, 9, 28, 0x105)),
                ("3D 64x64x64 4 mips", console_desc(4, 64, 64, 64, 4, 28, 0x105)),
            ];
            for (label, d) in shapes {
                let mut p = std::ptr::null_mut();
                let hr = super::super::device_x::create_placed_resource_x(dev.as_raw(), base as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
                assert!(hr >= 0 && !p.is_null(), "{label}: hr {hr:#x}");
                let res = ID3D12Resource::from_raw(p);
                let is_3d = u32::from_le_bytes(d[0..4].try_into().unwrap()) == 4;
                let array = u16::from_le_bytes(d[0x1C..0x1E].try_into().unwrap());
                let placed = super::super::vram::is_placed_texture(res.as_raw() as usize);
                if array > 1 && !is_3d {
                    // arrays and cubes with packed mips: a driver may refuse them reserved (GitHub's
                    // runner did with this cube); the texture is then committed – what the pixels
                    // below check either way
                    if !placed {
                        println!("{label}: not reserved on this adapter (committed instead)");
                    }
                } else if !is_3d || opts.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_3.0 {
                    assert!(placed, "{label} should use shared vram::Pages");
                }
                write_tiled(base, &d, 0x71);
                refresh(queue.as_raw());
                let want = subresources(base, &xg::Texture::new(&d).unwrap());
                for (sub, exp) in want.iter().enumerate() {
                    assert_eq!(read_sub(&res, sub as u32), exp.data, "{label}: subresource {sub} mismatch");
                }
                // Placing a second cubemap at the same va must reuse every tile including extra_pages.
                if label.contains("cubemap") {
                    let p0 = dev_pages();
                    let res2 = place_tex(base, &d);
                    assert_eq!(dev_pages(), p0, "cubemap extra_pages must be reused at same va");
                    drop(res2);
                }
                drop(res);
            }
            uma.free(base);
        }
    }

    /// `read_committed` copies committed pages and leaves uncommitted gaps zeroed, including
    /// unaligned start/end offsets.
    #[test]
    fn read_committed_copies_committed_pages_and_zeroes_gaps() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGE: usize = 0x10000;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            assert_ne!(VirtualAlloc(base as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
            assert_ne!(VirtualAlloc((base + 2 * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
            std::ptr::write_bytes(base as *mut u8, 0x3A, PAGE);
            std::ptr::write_bytes((base + 2 * PAGE) as *mut u8, 0x7C, PAGE);

            let start = base + 0x0B00;
            let len = 2 * PAGE + 0x0500;
            let got = read_committed(start, len);
            assert_eq!(got.len(), len);
            assert!(got[..PAGE - 0x0B00].iter().all(|&b| b == 0x3A));
            assert!(got[PAGE - 0x0B00..2 * PAGE - 0x0B00].iter().all(|&b| b == 0));
            assert!(got[2 * PAGE - 0x0B00..].iter().all(|&b| b == 0x7C));

            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// `read_committed` must not fault with 0xC0000005 when another thread concurrently
    /// decommits/recommits pages between `VirtualQuery` and the copy, and surrounding committed
    /// pages must remain intact.
    #[test]
    fn read_committed_tolerates_concurrent_decommit() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGE: usize = 0x10000;
        const PAGES: usize = 16;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            assert_ne!(VirtualAlloc(base as *const c_void, PAGES * PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
            // Keep first and last 64 KiB pages permanently committed with known sentinels; race the middle.
            std::ptr::write_bytes(base as *mut u8, 0x5A, PAGE);
            std::ptr::write_bytes((base + (PAGES - 1) * PAGE) as *mut u8, 0xA5, PAGE);

            let stop = Arc::new(AtomicBool::new(false));
            let stop_w = Arc::clone(&stop);
            let mutator = std::thread::spawn(move || {
                let mut i = 0usize;
                while !stop_w.load(Ordering::Relaxed) {
                    let slot = 1 + (i % (PAGES - 2));
                    let p = (base + slot * PAGE) as *const c_void;
                    let _ = VirtualFree(p as *mut c_void, PAGE, MEM_DECOMMIT);
                    let q = VirtualAlloc(p, PAGE, MEM_COMMIT, PAGE_READWRITE);
                    if !q.is_null() {
                        std::ptr::write_bytes(q as *mut u8, 0x3C, 4096);
                    }
                    i = i.wrapping_add(1);
                }
            });

            // Unaligned start/end across the racing region (mirrors the streaming pool layout).
            let off = 0x0B00;
            let len = (PAGES - 1) * PAGE + 0x0500;
            for _ in 0..400 {
                let out = read_committed(base + off, len);
                assert_eq!(out.len(), len);
                assert!(out[..PAGE - off].iter().all(|&b| b == 0x5A));
                assert!(out[len - (off + 0x0500)..].iter().all(|&b| b == 0xA5));
            }

            stop.store(true, Ordering::Relaxed);
            mutator.join().unwrap();
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn title_memory_rejects_a_page_decommitted_after_its_lookup() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGE: usize = 0x1000;
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(at, 0);
            let mut reader = TitleMemory::new();
            assert_eq!(reader.locate(at).0, at);
            assert_ne!(VirtualFree(at as *mut c_void, PAGE, MEM_DECOMMIT), 0);
            let mut out = [0u8; 16];
            assert!(!reader.read(at, out.as_mut_ptr(), out.len()));
            assert_eq!(out, [0u8; 16]);
            assert!(!reader.read(usize::MAX - 1, out.as_mut_ptr(), out.len()));
            VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
        }
    }

    // --- lazy title textures (`lazy_tex`) ---------------------------------------------------

    const PAGE: usize = crate::hle::kernelx::PHYS_PAGE_SIZE;

    /// What a test of lazy textures needs: a device of its own adopted as the title's is, a
    /// queue, a GPU view of title memory paired with a CPU view (`kernelx::mirrors`, a size of
    /// its own so no other test's view pairs with it), and a pool of physical pages the title's
    /// command queue #31 maps into the GPU view page by page (`gpu_views::update`) – a retail
    /// game's streamed textures. Lazy textures in `mode` while it lives.
    struct LazyWorld {
        dev: ID3D12Device,
        queue: ID3D12CommandQueue,
        cpu: usize,
        gpu: usize,
        pool: usize,
        pages: Vec<usize>,
    }

    impl LazyWorld {
        unsafe fn new(view: usize, pool_pages: usize, mode: u8) -> Option<LazyWorld> {
            use crate::hle::kernelx;
            use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
            use windows::Win32::Graphics::Dxgi::*;
            use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
            if super::super::backend() != super::super::Backend::Real || crate::gpu::uma::get().is_none() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return None;
            }
            let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
            let adapter = factory.EnumAdapters1(0).ok()?;
            if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || String::from_utf16_lossy(&d.Description).contains("Basic Render Driver")) {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return None;
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let dev = dev?;
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            // (lazy textures are where sampled title textures are not on shared pages: a host's
            // configuration, not a GPU's want)
            if super::super::vram::on_pages() {
                crate::gpu::recomp::runner::skip_config("title textures are on shared pages on this host");
                return None;
            }
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).ok()?;
            let mut n = pool_pages;
            let mut pages = vec![0usize; pool_pages];
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let pool = VirtualAlloc(std::ptr::null(), pool_pages * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_eq!(kernelx::MapTitlePhysicalPages(pool as *mut c_void, pool_pages, 0, 4, pages.as_mut_ptr()) as usize, pool);
            let cpu = VirtualAlloc(std::ptr::null(), view, MEM_RESERVE, PAGE_READWRITE) as usize;
            let gpu = VirtualAlloc(std::ptr::null(), view, MEM_RESERVE, PAGE_NOACCESS) as usize;
            kernelx::mirrors::reserved(cpu, view, 0x2040_2000, 0x04);
            kernelx::mirrors::reserved(gpu, view, 0x2040_2000, 0x801);
            assert_eq!(kernelx::mirrors::source(gpu + PAGE), Some(cpu + PAGE));
            super::super::lazy_tex::test_mode(Some(mode));
            let w = LazyWorld { dev, queue, cpu, gpu, pool, pages };
            // (D3D12 gives every test the adapter's one device: an earlier test's lazy textures
            // may still be on their way out through the deferred releases)
            w.wait_for("an earlier test's tiles given back", || w.pool().3 == 0);
            Some(w)
        }

        /// The queue maps pool pages `first..first + n` at the GPU view's pages from `at`.
        unsafe fn map(&self, at: usize, first: u32, n: u32) {
            let ranges = [[1u32, first, n]];
            let batch: [usize; 3] = [at & !(PAGE - 1), 1, ranges.as_ptr() as usize];
            super::super::gpu_views::update(1, batch.as_ptr() as *const u8, self.pool, self.pages.len() as u32);
        }

        /// The queue unmaps `n` pages of the GPU view from `at`.
        unsafe fn unmap(&self, at: usize, n: u32) {
            let ranges = [[2u32, 0, n]];
            let batch: [usize; 3] = [at & !(PAGE - 1), 1, ranges.as_ptr() as usize];
            super::super::gpu_views::update(1, batch.as_ptr() as *const u8, self.pool, self.pages.len() as u32);
        }

        /// The bytes `image` of a texture at `va` that lie in the GPU view's page `page`, written
        /// where pool page `p` is (the page the queue maps there).
        unsafe fn fill(&self, va: usize, image: &[u8], page: usize, p: u32) {
            let (a, b) = (va.max(page), (va + image.len()).min(page + PAGE));
            if a < b {
                std::ptr::copy_nonoverlapping(image[a - va..].as_ptr(), (self.pool + p as usize * PAGE + (a - page)) as *mut u8, b - a);
            }
        }

        unsafe fn place(&self, va: usize, desc: &[u8; 0x38]) -> ID3D12Resource {
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let mut p = std::ptr::null_mut();
            let hr = super::super::device_x::create_placed_resource_x(self.dev.as_raw(), va as u64, desc.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
            ID3D12Resource::from_raw(p)
        }

        /// Subresource `sub` of `r` as the GPU has it.
        unsafe fn read(&self, r: &ID3D12Resource, sub: u32) -> Vec<u8> {
            use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
            let rd = texture::copyable_desc(r);
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
            self.dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
            let mut rb: Option<ID3D12Resource> = None;
            self.dev
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .unwrap();
            let rb = rb.unwrap();
            let alloc: ID3D12CommandAllocator = self.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = self.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.Close().unwrap();
            own_work(|| {
                self.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&self.dev, &self.queue).unwrap();
            });
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
            for y in 0..rows as usize {
                out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row_bytes as usize));
            }
            rb.Unmap(0, None);
            out
        }

        /// Every subresource of `r` (placed at `va`) holds what the title's memory there holds –
        /// zeros where it has nothing.
        unsafe fn check(&self, r: &ID3D12Resource, va: usize, desc: &[u8; 0x38], what: &str) {
            let want = subresources(va, &xg::Texture::new(desc).unwrap());
            for (k, w) in want.iter().enumerate() {
                let got = self.read(r, k as u32);
                assert!(got == w.data, "{what}: subresource {k} differs ({} of {} bytes)", got.iter().zip(&w.data).filter(|(a, b)| a != b).count(), w.data.len());
            }
            self.dev.GetDeviceRemovedReason().expect("device removed");
        }

        /// Tiles each group of lazy texture `r` has.
        fn tiles(&self, r: &ID3D12Resource) -> Vec<usize> {
            super::super::lazy_tex::test_tiles(r.as_raw() as usize).expect("a lazy texture").0
        }

        /// The device's pool: (heaps, free, parked, used) tiles.
        fn pool(&self) -> (usize, usize, usize, usize) {
            super::super::lazy_tex::test_pool(self.dev.as_raw() as usize)
        }

        /// Waits up to 20 s for `f` (deferred releases on a Mac: the ledger lets go after its grace).
        fn wait_for(&self, what: &str, f: impl Fn() -> bool) {
            let t0 = std::time::Instant::now();
            while !f() {
                assert!(t0.elapsed() < std::time::Duration::from_secs(20), "{what}: not after 20 s");
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
    }

    impl Drop for LazyWorld {
        fn drop(&mut self) {
            use crate::hle::kernelx;
            use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
            super::super::lazy_tex::test_mode(None);
            unsafe {
                let mut none = vec![0usize; self.pages.len()];
                kernelx::MapTitlePhysicalPages(self.pool as *mut c_void, self.pages.len(), 0, 4, none.as_mut_ptr());
                kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                kernelx::mirrors::released(self.cpu);
                for r in [self.pool, self.cpu, self.gpu] {
                    VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
    }

    /// The tiled bytes of a texture (`desc`) whose texels are a pattern of `seed` (never zero).
    fn tiled_image(desc: &[u8; 0x38], seed: u8) -> Vec<u8> {
        let tex = xg::Texture::new(desc).unwrap();
        let s = tex.texels().unwrap();
        let mut bytes = vec![0u8; tex.size() as usize];
        for slice in 0..s.array as usize {
            let dst = &mut bytes[slice * s.chain.slice_bytes..(slice + 1) * s.chain.slice_bytes];
            for (m, l) in s.chain.levels.iter().enumerate() {
                let pat: Vec<u8> = (0..l.width * l.height * s.bpe as usize).map(|k| seed.wrapping_add((slice * 31 + m * 7) as u8).wrapping_add((k * 13) as u8) | 1).collect();
                s.chain.tile_level(dst, m, slice, &pat);
            }
        }
        bytes
    }

    /// A streamed texture placed over GPU-view pages with nothing mapped is a lazy one with no
    /// tiles and reads as zero; when the queue maps the page of its mip tail, that group alone
    /// gets tiles and holds the tail's texels; when the rest comes, all of it; released, its
    /// tiles go back to the pool and serve the next texture; streaming many stays in one heap.
    #[test]
    fn lazy_texture_gets_tiles_when_its_memory_arrives() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Some(w) = LazyWorld::new(40 << 20, 64, 2) else { return };
            // BC7 1024² with 11 mips, 64 KB swizzle: on the console the tail block (levels 3 –
            // 10) first, then levels 2, 1, 0; on the PC (Metal's tiles) 16 + 4 + 1 tiles and
            // a packed tail of 1
            let desc = console_desc(3, 1024, 1024, 1, 11, 98, 0x109);
            let tex = xg::Texture::new(&desc).unwrap();
            let size = tex.size() as usize;
            let va = w.gpu + 4 * PAGE;
            let heaps0 = w.pool().0;
            let r = w.place(va, &desc);
            let key = r.as_raw() as usize;
            assert!(super::super::lazy_tex::is_lazy(key), "a sampled BC7 texture in a GPU view is lazy");
            // (what the view census reads of it: how it was made – with the census on, in a process of
            // its own with `EXTRA_ENV=XCL_ACTIVITY=1` –, and its console format)
            assert_eq!(super::super::device_x::take_last_made().map(|m| (m.how, m.kept)), super::super::view_census::on().then_some((super::super::device_x::Made::Lazy, true)));
            assert_eq!(TEXTURES.lock().unwrap().by_res.get(&key).map(|e| e.format), Some(98));
            assert!(w.tiles(&r).iter().all(|&t| t == 0), "no tiles when made");
            refresh(w.queue.as_raw());
            assert!(w.tiles(&r).iter().all(|&t| t == 0), "nothing of its memory there: no tiles");
            w.check(&r, va, &desc, "no memory");
            // the tail's page
            let image = tiled_image(&desc, 0x40);
            w.map(va, 0, 1);
            w.fill(va, &image, va, 0);
            note_unmap(key);
            refresh(w.queue.as_raw());
            let t = w.tiles(&r);
            eprintln!("tail page mapped: tiles by group {t:?}");
            assert_eq!(t.iter().filter(|&&n| n > 0).count(), 1, "the tail's group alone ({t:?})");
            assert!(*t.last().unwrap() > 0, "the packed tail (the last group) has tiles ({t:?})");
            w.check(&r, va, &desc, "tail");
            // the rest of it
            let pages = size.div_ceil(PAGE);
            w.map(va + PAGE, 1, pages as u32 - 1);
            for k in 1..pages {
                w.fill(va, &image, va + k * PAGE, k as u32);
            }
            note_unmap(key);
            refresh(w.queue.as_raw());
            assert!(w.tiles(&r).iter().all(|&n| n > 0), "all of it ({:?})", w.tiles(&r));
            w.check(&r, va, &desc, "whole");
            let mut by = Vec::new();
            super::super::lazy_tex::tiles_by_texture(&mut by);
            assert_eq!(by.iter().find(|x| x.0 == key).map(|x| x.1 as usize), Some(w.tiles(&r).iter().sum()), "the view census's tiles of it");
            let (heaps, _, _, used) = w.pool();
            assert_eq!(used, 22, "22 tiles");
            assert!(heaps <= heaps0.max(1), "one pool heap at most ({heaps0} before, {heaps} now)");
            // released: its tiles wait for the GPU, then serve the next texture
            drop(r);
            w.wait_for("the tiles parked", || w.pool().3 == 0);
            let r2 = w.place(va, &desc);
            note_unmap(r2.as_raw() as usize);
            refresh(w.queue.as_raw());
            assert!(w.tiles(&r2).iter().all(|&n| n > 0));
            assert_eq!(w.pool().0, heaps, "no new heap");
            w.check(&r2, va, &desc, "on the released one's tiles");
            drop(r2);
            // streaming: 200 made, backed and released in turn stay within a few heaps
            for k in 0..200usize {
                let r = w.place(va, &desc);
                note_unmap(r.as_raw() as usize);
                refresh(w.queue.as_raw());
                assert!(w.tiles(&r).iter().all(|&n| n > 0), "streamed #{k}");
            }
            let heaps = w.pool().0;
            eprintln!("200 streamed: {heaps} heap(s), pool {:?}", w.pool());
            assert!(heaps <= heaps0.max(1) + 2, "{heaps} heaps ({heaps0} before) for 200 textures of 22 tiles one after another");
            w.unmap(va, pages as u32);
            w.dev.GetDeviceRemovedReason().expect("device removed");
        }
    }

    /// The title's GPU work copies into a lazy texture: it gets tiles for all of it at the
    /// submit before the copy (`note_gpu_write`, then the submit's refresh), and the copy lands;
    /// a resolve into one (`note_gpu_write_lazy`) the same.
    #[test]
    fn lazy_texture_gets_tiles_before_a_gpu_copy_into_it() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Some(w) = LazyWorld::new(44 << 20, 4, 2) else { return };
            let desc = console_desc(3, 512, 512, 1, 10, 98, 0x109);
            let va = w.gpu + 2 * PAGE;
            let r = w.place(va, &desc);
            let key = r.as_raw() as usize;
            assert!(super::super::lazy_tex::is_lazy(key));
            refresh(w.queue.as_raw());
            assert!(w.tiles(&r).iter().all(|&t| t == 0));
            // a committed texture of the same shape with texels of its own
            let rd = texture::copyable_desc(&r);
            let mut c: Option<ID3D12Resource> = None;
            w.dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut c).unwrap();
            let c = c.unwrap();
            let n = rd.MipLevels as usize;
            let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
            let mut rows = vec![0u32; n];
            let mut row_bytes = vec![0u64; n];
            w.dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), None);
            let subs: Vec<Subresource> = (0..n).map(|k| Subresource { rows: rows[k] as usize, row_bytes: row_bytes[k] as usize, depth: 1, data: (0..rows[k] as usize * row_bytes[k] as usize).map(|i| (i * 7 + k) as u8 | 0x80).collect() }).collect();
            own_work(|| texture::upload_batch(&w.dev, &w.queue, &[(c.clone(), subs.clone(), vec![D3D12_RESOURCE_STATE_COMMON])])).unwrap();
            // recorded by the title (the hook notes it), submitted (the hook refreshes first)
            note_gpu_write(key);
            refresh(w.queue.as_raw());
            assert!(w.tiles(&r).iter().all(|&t| t > 0), "all of it before the copy runs ({:?})", w.tiles(&r));
            let alloc: ID3D12CommandAllocator = w.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = w.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            list.CopyResource(&r, &c);
            list.Close().unwrap();
            own_work(|| {
                w.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&w.dev, &w.queue).unwrap();
            });
            for (k, s) in subs.iter().enumerate() {
                assert!(w.read(&r, k as u32) == s.data, "copied subresource {k}");
            }
            // a resolve's destination
            let r2 = w.place(va + 8 * PAGE, &desc);
            refresh(w.queue.as_raw());
            assert!(w.tiles(&r2).iter().all(|&t| t == 0));
            note_gpu_write_lazy(r2.as_raw() as usize);
            refresh(w.queue.as_raw());
            assert!(w.tiles(&r2).iter().all(|&t| t > 0), "a resolve's destination has all its tiles");
            w.dev.GetDeviceRemovedReason().expect("device removed");
        }
    }

    /// A full pool that cannot grow: a texture whose memory came gets the groups that fit and is
    /// short of the others; nothing is uploaded again while the pool stays as it is; tiles coming
    /// back wake the texture they are enough for, oldest first, and it gets what it lacked (only
    /// that copied); a texture the title's GPU work wrote keeps what that work wrote when its other
    /// groups get their tiles.
    #[test]
    fn lazy_texture_short_of_tiles_waits_for_the_pool() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        /// The pool as configured again, and the tiles taken out back, whatever happens.
        struct Full {
            device: usize,
            held: Vec<(u32, u32)>,
        }
        impl Full {
            fn give_back(&mut self, n: usize) {
                let n = n.min(self.held.len());
                let back: Vec<(u32, u32)> = self.held.drain(..n).collect();
                super::super::lazy_tex::test_give_back(self.device, back);
            }
        }
        impl Drop for Full {
            fn drop(&mut self) {
                super::super::lazy_tex::test_full_pool(self.device, None);
                super::super::lazy_tex::test_give_back(self.device, std::mem::take(&mut self.held));
            }
        }
        unsafe {
            let Some(w) = LazyWorld::new(56 << 20, 64, 2) else { return };
            let dev = w.dev.as_raw() as usize;
            // BC7 1024², 11 mips: groups of 16 (mip 0), 4, 1 tiles and a packed tail of 1
            let desc = console_desc(3, 1024, 1024, 1, 11, 98, 0x109);
            let size = xg::Texture::new(&desc).unwrap().size() as usize;
            let pages = size.div_ceil(PAGE) as u32;
            let image = tiled_image(&desc, 0x31);
            let place_with_memory = |va: usize, first: u32| -> ID3D12Resource {
                w.map(va, first, pages);
                for k in 0..pages as usize {
                    w.fill(va, &image, va + k * PAGE, first + k as u32);
                }
                w.place(va, &desc)
            };
            // (the device's pool has a heap; then nothing more of it is on its way back)
            let warm = place_with_memory(w.gpu + 2 * PAGE, 0);
            refresh(w.queue.as_raw());
            assert!(w.tiles(&warm).iter().all(|&n| n > 0));
            drop(warm);
            w.unmap(w.gpu + 2 * PAGE, pages);
            w.wait_for("the warm-up texture's tiles parked", || w.pool().3 == 0);
            // the pool at its limit with 6 free tiles
            let mut full = Full { device: dev, held: super::super::lazy_tex::test_full_pool(dev, Some(6)) };
            assert_eq!(w.pool().1, 6);
            let (va_a, va_b) = (w.gpu + 2 * PAGE, w.gpu + 26 * PAGE);
            let a = place_with_memory(va_a, 0);
            refresh(w.queue.as_raw());
            assert_eq!(w.tiles(&a), vec![0, 4, 1, 1], "the groups that fit 6 tiles, mip 0 short");
            {
                // mip 0 reads as zero (no tiles); the others hold the title's texels
                let memory = subresources(va_a, &xg::Texture::new(&desc).unwrap());
                for (k, m) in memory.iter().enumerate() {
                    let got = w.read(&a, k as u32);
                    if k == 0 {
                        assert!(got.iter().all(|&x| x == 0), "A's mip 0: no tiles, zeros");
                    } else {
                        assert!(got == m.data, "A's mip {k}");
                    }
                }
            }
            let b = place_with_memory(va_b, pages);
            refresh(w.queue.as_raw());
            assert_eq!(w.tiles(&b), vec![0, 0, 0, 0], "no tile left");
            let (ua, ub) = (test_uploads(a.as_raw() as usize), test_uploads(b.as_raw() as usize));
            for _ in 0..10 {
                note_unmap(a.as_raw() as usize);
                note_unmap(b.as_raw() as usize);
                refresh(w.queue.as_raw());
            }
            assert_eq!((test_uploads(a.as_raw() as usize), test_uploads(b.as_raw() as usize)), (ua, ub), "nothing uploaded again while the pool is as it was");
            // 20 tiles back: A (the older one) gets the 16 it lacked, whatever the order of the
            // two textures' addresses; B what is left that fits – its packed tail and mip 2
            full.give_back(20);
            refresh(w.queue.as_raw());
            assert_eq!(w.tiles(&a), vec![16, 4, 1, 1], "A got what it lacked");
            assert_eq!(w.tiles(&b), vec![0, 0, 1, 1], "B the small groups that fit the 4 left");
            assert_eq!(test_uploads(a.as_raw() as usize), ua + 1);
            assert_eq!(test_uploads(b.as_raw() as usize), ub + 1);
            w.check(&a, va_a, &desc, "A after its mip 0 came");
            for _ in 0..4 {
                refresh(w.queue.as_raw());
            }
            assert_eq!(test_uploads(b.as_raw() as usize), ub + 1, "B waits again with nothing more to be had");
            // the rest back: B
            full.give_back(usize::MAX);
            refresh(w.queue.as_raw());
            assert!(w.tiles(&b).iter().all(|&n| n > 0), "B ({:?})", w.tiles(&b));
            w.check(&b, va_b, &desc, "B");
            // a texture the title's GPU work writes, short of tiles: what had them keeps the
            // GPU's texels when the rest gets them
            let va_c = w.gpu + 50 * PAGE;
            w.map(va_c, 2 * pages, 1);
            w.fill(va_c, &image, va_c, 2 * pages);
            let c = w.place(va_c, &desc);
            let key_c = c.as_raw() as usize;
            refresh(w.queue.as_raw());
            assert_eq!(w.tiles(&c), vec![0, 0, 0, 1], "the tail's page: the tail");
            full.held = super::super::lazy_tex::test_full_pool(dev, Some(0));
            note_gpu_write(key_c);
            refresh(w.queue.as_raw());
            assert_eq!(w.tiles(&c), vec![0, 0, 0, 1], "short of the rest");
            let rd = texture::copyable_desc(&c);
            let mut gpu: Option<ID3D12Resource> = None;
            w.dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut gpu).unwrap();
            let gpu = gpu.unwrap();
            let n = rd.MipLevels as usize;
            let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
            let mut rows = vec![0u32; n];
            let mut row_bytes = vec![0u64; n];
            w.dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), None);
            let pattern: Vec<Subresource> = (0..n).map(|k| Subresource { rows: rows[k] as usize, row_bytes: row_bytes[k] as usize, depth: 1, data: (0..rows[k] as usize * row_bytes[k] as usize).map(|i| (i * 5 + k * 3) as u8 | 0x40).collect() }).collect();
            own_work(|| texture::upload_batch(&w.dev, &w.queue, &[(gpu.clone(), pattern.clone(), vec![D3D12_RESOURCE_STATE_COMMON])])).unwrap();
            let alloc: ID3D12CommandAllocator = w.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = w.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            list.CopyResource(&c, &gpu);
            list.Close().unwrap();
            own_work(|| {
                w.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&w.dev, &w.queue).unwrap();
            });
            full.give_back(usize::MAX);
            refresh(w.queue.as_raw());
            assert!(w.tiles(&c).iter().all(|&n| n > 0), "C backed when tiles came back ({:?})", w.tiles(&c));
            let memory = subresources(va_c, &xg::Texture::new(&desc).unwrap());
            for k in 0..n {
                let got = w.read(&c, k as u32);
                if k >= 3 {
                    assert!(got == pattern[k].data, "C's packed mip {k}: what the GPU copied there");
                } else {
                    assert!(got == memory[k].data, "C's mip {k}: the title's memory (no tile when the GPU copied)");
                }
            }
            w.unmap(va_a, pages);
            w.unmap(va_b, pages);
            w.unmap(va_c, 1);
            w.dev.GetDeviceRemovedReason().expect("device removed");
        }
    }

    /// What is not to be lazy is committed as before, with the title's texels: a format left
    /// out (RGBA8 with the default formats), a small texture, a 3D one, and (mode 1) one whose
    /// memory is all there when it is made.
    #[test]
    fn lazy_texture_fallbacks_are_committed() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Some(w) = LazyWorld::new(48 << 20, 64, 1) else { return };
            let cases = [
                ("RGBA8 512² (format)", console_desc(3, 512, 512, 1, 10, 28, 0x109)),
                ("BC1 256² (small)", console_desc(3, 256, 256, 1, 9, 71, 0x109)),
                ("BC7 64³ volume (3D)", console_desc(4, 64, 64, 64, 1, 98, 0x109)),
                ("BC7 512² (all there)", console_desc(3, 512, 512, 1, 10, 98, 0x109)),
            ];
            let mut at = w.gpu + PAGE;
            // (each case's pages from the pool's first: unmapped after it)
            let page = 0u32;
            for (what, desc) in cases {
                let Ok(tex) = xg::Texture::new(&desc) else {
                    eprintln!("{what}: no console layout here – left out");
                    continue;
                };
                let n = (tex.size() as usize).div_ceil(PAGE) as u32;
                let image = tiled_image_any(&desc, 0x21);
                w.map(at, page, n);
                for k in 0..n as usize {
                    w.fill(at, &image, at + k * PAGE, page + k as u32);
                }
                let r = w.place(at, &desc);
                assert!(!super::super::lazy_tex::is_lazy(r.as_raw() as usize), "{what}: committed");
                refresh(w.queue.as_raw());
                if u32::from_le_bytes(desc[0..4].try_into().unwrap()) == 3 {
                    w.check(&r, at, &desc, what);
                }
                drop(r);
                w.unmap(at, n);
                at += (n as usize + 1) * PAGE;
            }
        }
    }

    /// `tiled_image` for 2D textures, zeros for others.
    fn tiled_image_any(desc: &[u8; 0x38], seed: u8) -> Vec<u8> {
        if u32::from_le_bytes(desc[0..4].try_into().unwrap()) == 3 {
            tiled_image(desc, seed)
        } else {
            vec![0; xg::Texture::new(desc).map_or(0, |t| t.size() as usize)]
        }
    }

    /// A streaming load as a retail game's: thousands of BC textures placed side by side at
    /// 1 – 2 KiB-aligned GPU-view addresses, a quarter of them with the page of their mip tail
    /// mapped (the rest with nothing yet), submits in between. Their tiles are a small fraction
    /// of what committed textures would take; released and streamed again, they come from the
    /// same heaps.
    #[test]
    fn lazy_textures_of_a_streaming_load_stay_bounded() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            const VIEW: usize = (5 << 29) + (3 << 20);
            const N: usize = 2048;
            let Some(w) = LazyWorld::new(VIEW, N / 2, 2) else { return };
            let shapes = [console_desc(3, 512, 512, 1, 10, 98, 0x109), console_desc(3, 1024, 1024, 1, 11, 71, 0x109), console_desc(3, 1024, 512, 1, 11, 77, 0x109), console_desc(3, 1024, 1024, 1, 11, 98, 0x109)];
            let images: Vec<Vec<u8>> = shapes.iter().map(|d| tiled_image(d, 0x77)).collect();
            let sizes: Vec<usize> = shapes.iter().map(|d| xg::Texture::new(d).unwrap().size() as usize).collect();
            // side by side, 1 or 2 KiB past a 4 KiB boundary
            let mut places = Vec::with_capacity(N);
            let mut at = w.gpu + PAGE;
            for k in 0..N {
                let s = (k * 7) % shapes.len();
                let va = at + if k % 2 == 0 { 0x400 } else { 0x800 };
                places.push((s, va));
                at = (va + sizes[s] + 0xFFF) & !0xFFF;
            }
            assert!(at < w.gpu + VIEW);
            let pass = |round: usize| -> (u64, u64, usize, f64) {
                let mut kept = Vec::with_capacity(N);
                let (mut committed, mut mapped) = (0u64, 0u32);
                let t0 = std::time::Instant::now();
                for (k, &(s, va)) in places.iter().enumerate() {
                    let r = w.place(va, &shapes[s]);
                    committed += real_pc_size(&w.dev, &r);
                    if (k + round) % 4 == 0 {
                        // the pages of its mip tail block (64 KiB from its address: two pages)
                        let p = mapped;
                        mapped += 2;
                        w.map(va, p, 2);
                        w.fill(va, &images[s], va & !(PAGE - 1), p);
                        w.fill(va, &images[s], (va & !(PAGE - 1)) + PAGE, p + 1);
                        note_unmap(r.as_raw() as usize);
                    }
                    kept.push(r);
                    if k % 32 == 31 {
                        refresh(w.queue.as_raw());
                    }
                }
                refresh(w.queue.as_raw());
                let secs = t0.elapsed().as_secs_f64();
                let lazy = kept.iter().filter(|r| super::super::lazy_tex::is_lazy(r.as_raw() as usize)).count();
                let backed = kept.iter().filter(|r| super::super::lazy_tex::test_tiles(r.as_raw() as usize).is_some_and(|t| t.0.iter().any(|&n| n > 0))).count();
                // the tail texels of a few backed ones
                for (k, r) in kept.iter().enumerate().filter(|(k, _)| (k + round) % 4 == 0).step_by(97) {
                    let (s, va) = places[k];
                    let want = subresources(va, &xg::Texture::new(&shapes[s]).unwrap());
                    let last = want.len() - 1;
                    assert!(w.read(r, last as u32) == want[last].data, "streamed #{k}: the smallest mip");
                }
                let used = w.pool().3;
                for (k, &(_, va)) in places.iter().enumerate() {
                    if (k + round) % 4 == 0 {
                        w.unmap(va, 2);
                    }
                }
                drop(kept);
                assert_eq!(lazy, N, "every texture lazy");
                assert_eq!(backed, N / 4, "those with memory have tiles, the others none (not the texture before, whose end shares a page)");
                (committed, used as u64 * PAGE as u64, backed, secs)
            };
            let (committed, tiles, backed, secs) = pass(0);
            let heaps = w.pool().0;
            eprintln!(
                "{N} streamed textures ({backed} with their tail's page): {} MiB committed would be, {} MiB of tiles in {heaps} heap(s); {secs:.2} s ({:.0} µs a texture with its share of submits)",
                committed >> 20,
                tiles >> 20,
                secs * 1e6 / N as f64
            );
            eprintln!("{}", super::super::lazy_tex::stats().unwrap_or_default());
            assert!(tiles * 10 < committed, "tiles {} MiB against {} MiB committed", tiles >> 20, committed >> 20);
            w.wait_for("every tile parked", || w.pool().3 == 0);
            let (_, tiles2, _, secs2) = pass(1);
            let heaps2 = w.pool().0;
            eprintln!("again: {} MiB of tiles in {heaps2} heap(s); {secs2:.2} s", tiles2 >> 20);
            assert!(heaps2 <= heaps + 1, "the second pass took {heaps2} heaps after {heaps}");
            w.dev.GetDeviceRemovedReason().expect("device removed");
        }
    }

    /// The PC's committed size of texture `r` (its description as a default-layout one).
    unsafe fn real_pc_size(dev: &ID3D12Device, r: &ID3D12Resource) -> u64 {
        dev.GetResourceAllocationInfo(0, &[texture::copyable_desc(r)]).SizeInBytes
    }

    /// A shadowed texture whose source changes (`recheck_source`) is pending but not counted in
    /// `PENDING` – it is when it comes back, once; released while shadowed, nothing is taken back.
    /// (The count of shadowed ones kept the refresh's fast path, `PENDING == 0`, from ever being
    /// taken.)
    #[test]
    fn a_shadowed_source_change_is_not_counted_pending() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        let tex = Arc::new(xg::Texture::new(&d).unwrap());
        // (an address in no GPU view: its source is itself – one said to be elsewhere changes)
        let entry = |va: usize, in_gpu_view: bool, src: usize| Entry { device: 0, va, src, in_gpu_view, tex: Arc::clone(&tex), states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, placed: false, unmapped: false, seq: 0, unwatched: false, sent: 0, changed: 0, dynamic: false, cpu_unmapped: false, mapped: false, made: 0, lazy: false, pc_bytes: 0, writes_now: false, format: 0, later: false };
        let mut t = Table::new();
        let counted = |t: &Table| t.by_res.values().filter(|e| e.pending).count() as isize;
        let a_va = 0x7E57_0010_0000usize;
        let mut pending = t.insert(1, entry(a_va, true, a_va + 0x1000)).0;
        // B over part of A: A shadowed
        pending += t.insert(2, entry(a_va + 0x800, false, a_va + 0x800)).0;
        assert!(t.shadowed.contains_key(&1));
        // A's source changes while shadowed: pending, PENDING untouched
        let before = PENDING.load(Ordering::Relaxed);
        assert!(recheck_source(t.shadowed.get_mut(&1).unwrap(), false), "its source changed");
        assert!(t.shadowed[&1].pending);
        assert_eq!(PENDING.load(Ordering::Relaxed), before, "a shadowed one is not counted");
        assert_eq!(pending, counted(&t));
        // B goes: A comes back, counted once
        let (_, delta, _) = t.remove(2);
        pending += delta;
        assert_eq!(delta, 1);
        assert_eq!(pending, counted(&t));
        // shadowed again by another range, its source changing again, and released while
        // shadowed: nothing to take back
        pending += t.insert(3, entry(a_va + 0x400, false, a_va + 0x400)).0;
        assert!(t.shadowed.contains_key(&1));
        t.shadowed.get_mut(&1).unwrap().src = a_va + 0x2000;
        t.shadowed.get_mut(&1).unwrap().pending = false;
        assert!(recheck_source(t.shadowed.get_mut(&1).unwrap(), false));
        let (_, delta, _) = t.remove(1);
        assert_eq!(delta, 0, "a shadowed pending texture released: no delta");
        pending += delta;
        assert_eq!(pending, counted(&t));
    }

    /// (upstream) A batch holds at most `BATCH_ITEMS` textures of one device and `cap` bytes; an
    /// empty one takes its first texture even past the cap.
    #[test]
    fn batch_fits_caps_items_bytes_and_device() {
        let cap = 32 << 20;
        assert!(batch_fits(0, 0, 0, 1, cap + 4096, cap));
        assert!(!batch_fits(1, cap + 4096, 1, 1, 4096, cap));
        assert!(batch_fits(BATCH_ITEMS - 1, (BATCH_ITEMS - 1) * 4096, 1, 1, 4096, cap));
        assert!(!batch_fits(BATCH_ITEMS, BATCH_ITEMS * 4096, 1, 1, 4096, cap));
        assert!(batch_fits(1, cap - 4096, 1, 1, 4096, cap));
        assert!(!batch_fits(1, cap - 4096, 1, 1, 4097, cap));
        assert!(!batch_fits(1, usize::MAX - 10, 1, 1, 100, cap));
        assert!(!batch_fits(1, 4096, 1, 2, 4096, cap));
        // the cap the uploads go with (`XCL_UPLOAD_STAGING_MB`)
        assert!(batch_fits(1, 0, 1, 1, texture::batch_bytes(), texture::batch_bytes()));
        assert!(!batch_fits(1, 1, 1, 1, texture::batch_bytes(), texture::batch_bytes()));
    }
}
