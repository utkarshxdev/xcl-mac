//! Console descriptor heaps (CBV/SRV/UAV and samplers).
//!
//! On the console a descriptor is GPU-readable memory: 32 bytes per CBV/SRV/UAV slot (T# /
//! V#), 16 per sampler (S#), and a descriptor table in a root argument is a 32-bit GPU address
//! (shaders load it with the high half 0 – amd_fidelityfx_upscaler_xbox.dll, HANDOFF "FSR4").
//! XCL gives console code heaps whose slots live in unified memory (so the table addresses
//! console code computes from the heap start work as they are in the recompiler's `mem`
//! model) and keeps PC descriptors beside each: view slot k → an SRV and, next to it, a UAV;
//! sampler slot k → PC sampler k. A slot holds the descriptor in the XCL shader ABI
//! (`desc::xcl_image_words`: T# word 0 = the SRV's index in the shader-visible PC heap;
//! `desc::xcl_sampler_words`: S# word 3 [11:0] = k; V# with its unified-memory address).
//!
//! View descriptors are values on the console: titles create them in a CPU-only heap and copy
//! them into the shader-visible one as memory (the console header's inline
//! CopyDescriptorsSimple; XDefiant copies every texture that way), and a descriptor table may
//! be in any heap. So all console view heaps share one shader-visible PC heap (`Global`):
//! each gets a range there, T# word 0 is an index into it – a T# copied anywhere still names
//! its PC descriptor – and that heap is what lists bind. The title's own PC heap stays as a
//! CPU-only mirror (where views are made, copies come from and UAV clears take their CPU
//! handle). A heap gets its place in the shared heap a page of `PAGE_SLOTS` slots at a time,
//! when a slot of that page is first used: titles make large heaps and fill few slots
//! (Minecraft: eight view heaps of 73 727 slots – 147 454 PC descriptors each, more in all
//! than the 1 000 000 an NVIDIA shared heap holds – with a few hundred views in them). A heap
//! left out of the shared heap would be lost: lists bind only the shared heap for views.
//! Without the shared heap (it could not be made) a heap keeps its own PC heap: SRV at 2k,
//! UAV at 2k + 1.

use std::collections::HashMap;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;

/// bytes of a CBV/SRV/UAV slot (T# / V#) and of a sampler slot (S#)
pub const SLOT: u32 = 32;
pub const SAMPLER_SLOT: u32 = 16;

/// Whose memory a heap's slots are in.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Memory {
    /// a sparse VRAM allocation in window 0
    Sparse,
    /// committed system RAM
    Uma,
    /// the title's (its allocation hook gave it: `kernelx::runtime_alloc`)
    Title,
}

struct Heap {
    obj: usize,
    shadow: usize,
    n: u32,
    pc_cpu: u64,
    /// 0: not shader visible
    pc_gpu: u64,
    inc: u32,
    sampler: bool,
    /// views in the shared heap: the index there of each page's first SRV (`UNMAPPED`: the
    /// page has no place yet); empty: the heap's views are not in the shared heap
    pages: Vec<u32>,
    /// shader visible as the title made it
    visible: bool,
    memory: Memory,
}

impl Heap {
    fn slot_bytes(&self) -> u32 {
        if self.sampler {
            SAMPLER_SLOT
        } else {
            SLOT
        }
    }
}

static HEAPS: Mutex<Vec<Heap>> = Mutex::new(Vec::new());

/// The shader-visible PC heap of all console view heaps.
struct Global {
    dev: ID3D12Device,
    heap: ID3D12DescriptorHeap,
    cpu: u64,
    gpu: u64,
    inc: u32,
    cap: u32,
    next: u32,
    /// released ranges (first, count)
    free: Vec<(u32, u32)>,
}

// D3D12 descriptor heaps and devices are free-threaded
unsafe impl Send for Global {}

static GLOBAL: Mutex<Option<Global>> = Mutex::new(None);
static GLOBAL_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// descriptors of the shared heap at most (the GPU may take more: OPTIONS19)
const GLOBAL_MAX: u32 = 1 << 21;

/// view slots per page of a heap's place in the shared heap (2 PC descriptors each)
pub const PAGE_SLOTS: u32 = 256;
/// a page with no place in the shared heap yet
const UNMAPPED: u32 = u32::MAX;

/// PC descriptors of page `p` of a heap of `n` slots: 2 per slot, and the last page only as
/// long as the heap (a heap of a few slots takes a few descriptors, not a whole page's).
fn page_descriptors(n: u32, p: u32) -> u32 {
    2 * n.saturating_sub(p * PAGE_SLOTS).clamp(1, PAGE_SLOTS)
}

/// A first-fit range of `count` in `free` (released ranges), else at `next` below `cap`.
fn take_range(free: &mut Vec<(u32, u32)>, next: &mut u32, cap: u32, count: u32) -> Option<u32> {
    if let Some(i) = free.iter().position(|&(_, n)| n >= count) {
        let (f, n) = free[i];
        if n == count {
            free.swap_remove(i);
        } else {
            free[i] = (f + count, n - count);
        }
        return Some(f);
    }
    if cap - *next < count {
        return None;
    }
    *next += count;
    Some(*next - count)
}

/// The shared shader-visible heap, made on first use. False: there is none (it could not be
/// made) – view heaps then keep their own.
pub unsafe fn shared_heap(dev: &ID3D12Device) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let mut g = GLOBAL.lock().unwrap();
    if g.is_none() {
        if GLOBAL_FAILED.load(Relaxed) {
            return false;
        }
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        let max = if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, &mut o as *mut _ as *mut std::ffi::c_void, std::mem::size_of_val(&o) as u32).is_ok() && o.MaxViewDescriptorHeapSize > 0 {
            o.MaxViewDescriptorHeapSize
        } else {
            1_000_000
        };
        let cap = max.min(GLOBAL_MAX);
        let d = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: cap, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 };
        let heap: ID3D12DescriptorHeap = match dev.CreateDescriptorHeap(&d) {
            Ok(h) => h,
            Err(e) => {
                GLOBAL_FAILED.store(true, Relaxed);
                crate::xlog_warn!("console descriptor heaps: no shared shader-visible heap of {cap} ({e}) – each keeps its own");
                return false;
            }
        };
        crate::xlog_info!("console descriptor heaps: one shader-visible PC heap of {cap} view descriptors for all of them");
        *g = Some(Global {
            dev: dev.clone(),
            cpu: heap.GetCPUDescriptorHandleForHeapStart().ptr as u64,
            gpu: heap.GetGPUDescriptorHandleForHeapStart().ptr,
            inc: dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            heap,
            cap,
            next: 0,
            free: Vec::new(),
        });
        // (the view census's map of it, while the heap is still held: before any view goes there)
        super::view_census::make(cap);
    }
    true
}

/// `count` descriptors of the shared heap: the index of the first. None: no shared heap, or
/// no room left in it.
fn reserve_global(count: u32) -> Option<u32> {
    let mut g = GLOBAL.lock().unwrap();
    let s = g.as_mut()?;
    let (cap, mut next) = (s.cap, s.next);
    let r = take_range(&mut s.free, &mut next, cap, count);
    s.next = next;
    if r.is_none() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            crate::xlog_warn!("console descriptor heaps: the shared heap ({cap}) is full – shaders do not see the views of slots past it");
        }
    }
    r
}

/// The place in the shared heap of the page slot `k` of `h` is in – (index of the page's
/// first SRV there, the page's first slot) – given now if the page has none yet. None: the
/// heap is not in the shared heap, or that is full.
fn page_of(h: &mut Heap, k: u32) -> Option<(u32, u32)> {
    let p = (k / PAGE_SLOTS) as usize;
    let mut first = *h.pages.get(p)?;
    if first == UNMAPPED {
        first = reserve_global(page_descriptors(h.n, p as u32))?;
        h.pages[p] = first;
    }
    Some((first, p as u32 * PAGE_SLOTS))
}

/// The shared range starting at `first` (`count` descriptors) is free again.
pub fn release_global(first: u32, count: u32) {
    if let Some(s) = GLOBAL.lock().unwrap().as_mut() {
        s.free.push((first, count));
    }
}

/// The shader-visible PC heap lists bind for view descriptors (None: none shared).
pub fn global_heap() -> Option<ID3D12DescriptorHeap> {
    GLOBAL.lock().unwrap().as_ref().map(|s| s.heap.clone())
}

/// Whether `obj` (a title's view heap) has its descriptors in the shared heap.
pub fn in_global(obj: usize) -> bool {
    HEAPS.lock().unwrap().iter().any(|h| h.obj == obj && !h.pages.is_empty())
}

/// The shared heap's extent for the view census: (descriptors given out – places `[0, next)` were
/// all used once –, its size, its released ranges (first, count) sorted by first). None: no shared
/// heap.
pub(super) fn global_extent() -> Option<(u32, u32, Vec<(u32, u32)>)> {
    let (next, cap, mut free) = {
        let g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.as_ref()?;
        (s.next, s.cap, s.free.clone())
    };
    free.sort_unstable();
    Some((next, cap, free))
}

/// `f(place)` for the places in the shared heap of CPU-only heaps' view slots whose words no longer
/// hold their own image T# – the title wrote them over as memory (a CBV, a buffer V#, zeros, a copy
/// of another slot), or nothing was ever written: the resync walks shader-visible heaps only, so
/// the shared heap's descriptors there (the slot's SRV and UAV places, both given) still name what
/// XCL last put there, reachable through any T# that carries the place (the view census). The words
/// are read a page at a time under the heaps' lock – a heap's memory goes only once it is out of
/// `HEAPS` –, so a title's view call waits for one page's look at most.
pub(super) fn cpu_only_stale(mut f: impl FnMut(u32)) {
    let pages: Vec<(usize, usize)> = HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|h| !h.visible && !h.sampler && h.shadow != 0)
        .flat_map(|h| h.pages.iter().enumerate().filter(|&(_, &first)| first != UNMAPPED).map(move |(p, _)| (h.obj, p)))
        .collect();
    let mut words = vec![[0u32; 8]; PAGE_SLOTS as usize];
    for (obj, p) in pages {
        let (first, n) = {
            let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
            // (gone since, or its object's address another heap's now: that one's page, if placed)
            let Some(h) = heaps.iter().find(|h| h.obj == obj && !h.visible && !h.sampler && h.shadow != 0) else { continue };
            let Some(&first) = h.pages.get(p).filter(|&&first| first != UNMAPPED) else { continue };
            let k0 = p as u32 * PAGE_SLOTS;
            let n = (k0 + PAGE_SLOTS).min(h.n).saturating_sub(k0);
            for (j, w) in words.iter_mut().enumerate().take(n as usize) {
                unsafe { std::ptr::copy_nonoverlapping((h.shadow + ((k0 + j as u32) * SLOT) as usize) as *const u32, w.as_mut_ptr(), 8) };
            }
            (first, n)
        };
        for (j, w) in words.iter().enumerate().take(n as usize) {
            let own = first + 2 * j as u32;
            if !(w[3] >> 28 >= 8 && w[0] == own) {
                f(own);
                f(own + 1);
            }
        }
    }
}

/// Tests that take places in the shared heap and give them back: one at a time (where the next
/// place goes depends on what was given back before – `large_heaps_get_shared_pages_as_used`
/// counts on two small heaps getting places side by side; the view census's tests read what their
/// heap's places hold).
#[cfg(test)]
pub(super) static SHARED_RANGES: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// (tests) the shared heap's device – what a test's own descriptor heaps and resources are made
/// with, so `publish`'s copies stay on one device.
#[cfg(test)]
pub(super) fn shared_device_for_test() -> Option<ID3D12Device> {
    GLOBAL.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|g| g.dev.clone())
}

/// Memory for a heap of `bytes` from the title's allocation hook – where the title expects the
/// heap then. Only what descriptor tables can address (window 0) and is committed; anything else
/// goes back to the title.
unsafe fn title_memory(u: &crate::gpu::uma::Uma, bytes: usize) -> Option<usize> {
    use crate::hle::kernelx::{runtime_alloc, runtime_free, D3D_DESCRIPTOR_HEAP};
    let p = runtime_alloc(bytes, D3D_DESCRIPTOR_HEAP)?;
    let readable = crate::gpu::shader::readable(p, bytes);
    if readable && u.window_of(p) == Some(0) && u.window_of(p + bytes - 1) == Some(0) {
        return Some(p);
    }
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        crate::xlog_warn!("console descriptor heap: the title's memory {p:#x} ({bytes:#x} bytes) not used (window {:?}, committed {readable})", u.window_of(p));
    }
    runtime_free(p, D3D_DESCRIPTOR_HEAP);
    None
}

/// `obj` is a PC heap from `pc_cpu` / `pc_gpu` (increment `inc`; `pc_gpu` 0 when not shader
/// visible) with 2·`n` view descriptors or `n` samplers: give it `n` console slots in
/// unified memory. `shared`: its views go to the shared heap (`shared_heap`), a page at a
/// time as slots are used; `visible`: what the title asked for.
pub fn register(obj: usize, n: u32, pc_cpu: u64, pc_gpu: u64, inc: u32, sampler: bool, shared: bool, visible: bool) -> bool {
    let Some(u) = crate::gpu::uma::get() else { return false };
    let bytes = n.max(1) * if sampler { SAMPLER_SLOT } else { SLOT };
    // Descriptor tables are 32-bit console addresses (high dword 0): must live in window 0.
    // On the sparse-window path, `sparse::alloc_in(0, ...)` commits fresh zeroed pages so we
    // avoid touching unused pages with `write_bytes` (which would mark them dirty for write-watch).
    let (p, memory) = if let Some(p) = unsafe { title_memory(u, bytes as usize) } {
        (p as *mut u8, Memory::Title)
    } else if u.is_sparse_window(0) {
        let Some((addr, _)) = (unsafe { super::sparse::alloc_in(0, bytes as usize, 256) }) else {
            return false;
        };
        (addr as *mut u8, Memory::Sparse)
    } else {
        let Some(p) = u.alloc_in(0, bytes as usize, 256) else { return false };
        unsafe { std::ptr::write_bytes(p, 0, bytes as usize) };
        (p, Memory::Uma)
    };
    {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
            crate::xlog_info!(
                "console descriptor heap {obj:#x}: {n} {} slots at {} {:#x}, {}",
                if sampler { "sampler" } else { "view" },
                match memory {
                    Memory::Sparse => "sparse VRAM",
                    Memory::Uma => "UMA",
                    Memory::Title => "the title's memory",
                },
                p as usize - u.base(),
                if visible { "shader visible" } else { "CPU only" }
            );
        }
    }
    let pages = if shared && !sampler && GLOBAL.lock().unwrap().is_some() { vec![UNMAPPED; n.div_ceil(PAGE_SLOTS).max(1) as usize] } else { Vec::new() };
    HEAPS.lock().unwrap().push(Heap { obj, shadow: p as usize, n, pc_cpu, pc_gpu, inc, sampler, pages, visible, memory });
    true
}

/// The heap object was released for good: its slots go back to unified memory.
pub fn unregister(obj: usize) {
    unregister_with_resync(obj, crate::util::mac_host());
}

fn unregister_with_resync(obj: usize, track_resync: bool) {
    let gone = {
        let mut heaps = HEAPS.lock().unwrap();
        heaps.iter().position(|h| h.obj == obj).map(|i| {
            // Keep registration serialized with tag removal: COM addresses can be reused.
            if track_resync {
                if let Ok(mut tags) = LAST_TAGS.lock() {
                    if let Some(tags) = tags.as_mut() {
                        tags.retain(|&(heap, _), _| heap != obj);
                    }
                }
            }
            heaps.swap_remove(i)
        })
    };
    if let Some(h) = gone {
        // (the view census: the title heap's descriptors go with it before its places go back;
        // atomics only – this can run on the ledger's thread)
        let names = super::view_census::names();
        for (p, &f) in h.pages.iter().enumerate().filter(|&(_, &f)| f != UNMAPPED) {
            let count = page_descriptors(h.n, p as u32);
            if let Some(m) = names {
                m.heap_gone(f, count);
            }
            release_global(f, count);
        }
        match h.memory {
            Memory::Sparse => {
                unsafe { super::sparse::free(h.shadow) };
            }
            Memory::Uma => {
                if let Some(u) = crate::gpu::uma::get() {
                    u.free(h.shadow);
                }
            }
            Memory::Title => unsafe { crate::hle::kernelx::runtime_free(h.shadow, crate::hle::kernelx::D3D_DESCRIPTOR_HEAP) },
        }
        // (XCL's views in its slots: the memory may be another heap's next)
        let end = h.shadow.saturating_add(h.n as usize * h.slot_bytes() as usize);
        WROTE.lock().unwrap_or_else(|e| e.into_inner()).forget(h.shadow, end);
        #[cfg(test)]
        TEST_RECORD.with(|t| {
            if let Some(r) = t.borrow_mut().as_mut() {
                r.forget(h.shadow, end);
            }
        });
    }
}

/// Start of the console slots of heap `obj` (CPU handle = GPU handle on the console).
pub fn start(obj: usize) -> Option<u64> {
    HEAPS.lock().unwrap().iter().find(|h| h.obj == obj).map(|h| h.shadow as u64)
}

/// A console slot: where its descriptor goes and its PC descriptors.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub at: usize,
    /// views: PC heap index of the SRV (the UAV is at + 1); samplers: of the sampler
    pub index: u32,
    /// PC CPU handles of the SRV / UAV where views are made (the title's heap)
    pub pc_srv: u64,
    pub pc_uav: u64,
    /// PC GPU handle of the UAV (0: heap not shader visible)
    pub pc_gpu_uav: u64,
    pub sampler: bool,
    /// CPU handle of the SRV in the shared heap (0: the heap is not in it)
    pub shared_srv: u64,
    /// the slot's number in its heap
    pub k: u32,
}

/// The slot behind a console CPU handle (None: not one of XCL's console heaps). A view slot
/// of a heap in the shared heap gets its page's place there now if the page has none yet.
pub fn slot(cpu: u64) -> Option<Slot> {
    let mut heaps = HEAPS.lock().unwrap();
    let h = heaps.iter_mut().find(|h| cpu >= h.shadow as u64 && cpu < (h.shadow + (h.n * h.slot_bytes()) as usize) as u64)?;
    let k = ((cpu - h.shadow as u64) / h.slot_bytes() as u64) as u32;
    if h.sampler {
        return Some(Slot { at: h.shadow + (k * SAMPLER_SLOT) as usize, index: k, pc_srv: h.pc_cpu + (k * h.inc) as u64, pc_uav: 0, pc_gpu_uav: 0, sampler: true, shared_srv: 0, k });
    }
    let uav = ((2 * k + 1) * h.inc) as u64;
    let shared = page_of(h, k).and_then(|(first, k0)| {
        let g = GLOBAL.lock().unwrap();
        let g = g.as_ref()?;
        let i = first + 2 * (k - k0);
        Some((i, g.gpu + (i as u64 + 1) * g.inc as u64, g.cpu + i as u64 * g.inc as u64))
    });
    let (index, pc_gpu_uav, shared_srv) = shared.unwrap_or((2 * k, if h.pc_gpu == 0 { 0 } else { h.pc_gpu + uav }, 0));
    Some(Slot { at: h.shadow + (k * SLOT) as usize, index, pc_srv: h.pc_cpu + (2 * k * h.inc) as u64, pc_uav: h.pc_cpu + uav, pc_gpu_uav, sampler: false, shared_srv, k })
}

/// The PC view just made in slot `s` – its SRV, or with `uav` its UAV, in the title's heap – names
/// `res` (0: a null view): one store into the view census's map (`view_census`), after the driver's
/// call. A slot with no place in the shared heap is counted, not mapped.
#[inline]
pub fn note_pc_view(s: &Slot, uav: bool, res: usize) {
    if s.sampler {
        return;
    }
    let Some(m) = super::view_census::names() else { return };
    if s.shared_srv != 0 {
        m.title_view(s.index, uav, res);
    } else {
        m.note_untracked();
    }
}

/// A device copy (`real::copy_console_slots`) wrote both PC descriptors of view slot `d` – in the
/// title's heap and then the shared heap's – from slot `s` (None: not a console slot): the view
/// census's map follows (a source with no place in the shared heap: not known).
#[inline]
pub fn note_copied_view(d: &Slot, s: Option<&Slot>) {
    if d.sampler {
        return;
    }
    let Some(m) = super::view_census::names() else { return };
    match s {
        _ if d.shared_srv == 0 => m.note_untracked(),
        Some(s) if s.shared_srv != 0 && !s.sampler => m.copied(d.index, s.index),
        _ => m.copied_unknown(d.index),
    }
}

/// The view just made in slot `s` (its SRV, or with `uav` its UAV) goes to the shared heap.
pub unsafe fn publish(s: &Slot, uav: bool) {
    if s.shared_srv == 0 {
        return;
    }
    if let Some(g) = GLOBAL.lock().unwrap().as_ref() {
        let (dst, src) = if uav { (s.shared_srv + g.inc as u64, s.pc_uav) } else { (s.shared_srv, s.pc_srv) };
        g.dev.CopyDescriptorsSimple(1, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dst as usize }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src as usize }, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        if let Some(m) = super::view_census::names() {
            m.published(s.index + uav as u32);
        }
    }
}

/// `n` view slots from `first` were copied (in the title's heap): they go to the shared heap,
/// a run per page (a heap's pages lie apart there).
pub unsafe fn publish_range(first: &Slot, n: u32) {
    let mut done = 0;
    while done < n {
        let s = if done == 0 { Some(*first) } else { slot((first.at + (done * SLOT) as usize) as u64) };
        let Some(s) = s else { return };
        let run = (PAGE_SLOTS - s.k % PAGE_SLOTS).min(n - done);
        if s.shared_srv != 0 {
            if let Some(g) = GLOBAL.lock().unwrap().as_ref() {
                g.dev.CopyDescriptorsSimple(2 * run, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: s.shared_srv as usize }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: s.pc_srv as usize }, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }
        }
        done += run;
    }
}

/// view slot address → the resource its view names (`XCL_TRACE_FRAME` diagnostics)
static RES: Mutex<Option<std::collections::HashMap<usize, usize>>> = Mutex::new(None);

/// The view in slot `s` names `res` (0: none).
pub fn note_resource(s: &Slot, res: usize) {
    if s.sampler || !super::present::trace_frame() {
        return;
    }
    let mut g = RES.lock().unwrap();
    let m = g.get_or_insert_with(Default::default);
    if res == 0 {
        m.remove(&s.at);
    } else {
        m.insert(s.at, res);
    }
}

/// The resource of the view slot at UMA address `at`.
pub fn resource_at(at: usize) -> Option<usize> {
    RES.lock().unwrap().as_ref()?.get(&at).copied()
}

/// `words` into slot `s` (`write_view`: a view of XCL's, not named).
pub fn write(s: &Slot, words: &[u32]) {
    write_view(s, words, "view", || None)
}

/// XCL's view of `what` ("buffer SRV", "CBV" …) into slot `s`: its words; `at` gives the title
/// memory the view names – an empty V#'s, the memory it would have named –, asked only while
/// XCL's views are recorded (`Wrote`).
pub fn write_view(s: &Slot, words: &[u32], what: &'static str, at: impl FnOnce() -> Option<(usize, u64)>) {
    write_named(s, words, what, || at().map(|(a, n)| Names::Memory(a, n)))
}

/// XCL's view of `what` of texture `res` (its T#, or an empty view of a shape XCL cannot describe)
/// into slot `s`: the texture's title address is looked up only when a line names the slot
/// (`Names::Texture`), not in the title's view calls.
pub fn write_texture_view(s: &Slot, words: &[u32], what: &'static str, res: usize) {
    write_named(s, words, what, || (res != 0).then_some(Names::Texture(res)))
}

fn write_named(s: &Slot, words: &[u32], what: &'static str, names: impl FnOnce() -> Option<Names>) {
    let n = words.len().min(if s.sampler { 4 } else { 8 });
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), s.at as *mut u32, n) };
    if !s.sampler && super::skip_roots::recording() {
        // (the slot's 8 words as the write left them – a buffer V#'s 4 leave the other 4 as they
        // were: a later copy that differs in those is the title's)
        let mut now = [0u32; 8];
        unsafe { std::ptr::copy_nonoverlapping(s.at as *const u32, now.as_mut_ptr(), 8) };
        note_wrote(s.at, Wrote { what, tag: tag(&now), names: names() });
    }
}

/// The title memory a view of XCL's names (`Wrote`): an address and its bytes – or a texture, its
/// address looked up when a line names the slot (`now`): `title_textures`' lock stays off the
/// title's view calls (run 64: some 770 texture views a second while its world loaded). A key
/// lookup – a texture gone since names nothing, and is never touched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Names {
    Memory(usize, u64),
    Texture(usize),
}

impl Names {
    /// (address, bytes) now – a texture's bytes not counted: 0
    fn now(self) -> Option<(usize, u64)> {
        match self {
            Names::Memory(a, n) => Some((a, n)),
            Names::Texture(res) => super::real::texture_address(res),
        }
    }
}

/// A view XCL wrote into a slot: what it is, a tag of the slot's 8 words as XCL's write left them,
/// and the title memory it names. Kept while `XCL_SKIP_CS`'s root views are still to be logged
/// (`skip_roots::recording`: they tell XCL's descriptors from the title's own bytes – its own
/// descriptors, its copies of slots – by it), for `WROTE_MAX` slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Wrote {
    what: &'static str,
    tag: u64,
    names: Option<Names>,
}

/// XCL's record of the views it wrote: slot address → what XCL last wrote there, `max` slots at
/// most; `full`: a slot was not recorded for want of room – an unrecorded slot's writer is not
/// known from then on.
struct Record {
    wrote: std::collections::BTreeMap<usize, Wrote>,
    max: usize,
    full: bool,
}

impl Record {
    const fn new(max: usize) -> Record {
        Record { wrote: std::collections::BTreeMap::new(), max, full: false }
    }

    /// `w` is what XCL wrote at `at`; Some(max): that filled the record (its first slot not
    /// recorded – once).
    fn note(&mut self, at: usize, w: Wrote) -> Option<usize> {
        if self.wrote.len() >= self.max && !self.wrote.contains_key(&at) {
            return (!std::mem::replace(&mut self.full, true)).then_some(self.max);
        }
        self.wrote.insert(at, w);
        None
    }

    /// The records of slots in `[from, end)` dropped (a heap gone: its memory may be another's next).
    fn forget(&mut self, from: usize, end: usize) {
        let gone: Vec<usize> = self.wrote.range(from..end).map(|(&a, _)| a).collect();
        for a in gone {
            self.wrote.remove(&a);
        }
    }
}

/// slot address → what XCL last wrote there
static WROTE: Mutex<Record> = Mutex::new(Record::new(WROTE_MAX));
/// slots recorded at most (some 10 MB)
const WROTE_MAX: usize = 1 << 17;

#[cfg(test)]
thread_local! {
    /// (tests) this thread's record instead of the process's (`record_for_test`)
    static TEST_RECORD: std::cell::RefCell<Option<Record>> = const { std::cell::RefCell::new(None) };
}

/// `f` on the record: the process's – (tests) this thread's while it has one
fn with_record<R>(f: impl FnOnce(&mut Record) -> R) -> R {
    #[cfg(test)]
    if TEST_RECORD.with(|t| t.borrow().is_some()) {
        return TEST_RECORD.with(|t| f(t.borrow_mut().as_mut().expect("this thread's record")));
    }
    f(&mut WROTE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// (tests) XCL's views this thread writes recorded in a record of `max` slots of its own (the
/// process's record is shared by the suite's threads) until the guard goes.
#[cfg(test)]
pub(super) fn record_for_test(max: usize) -> impl Drop {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_RECORD.with(|t| *t.borrow_mut() = None);
        }
    }
    TEST_RECORD.with(|t| *t.borrow_mut() = Some(Record::new(max)));
    Restore
}

/// FNV-1a of `words`.
fn tag(words: &[u32]) -> u64 {
    words.iter().flat_map(|w| w.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

fn note_wrote(at: usize, w: Wrote) {
    // (the line after the record's lock)
    if let Some(max) = with_record(|r| r.note(at, w)) {
        let line = full_line(max);
        crate::xlog_warn!("{line}");
        #[cfg(test)]
        FULL_LINES.with(|l| l.borrow_mut().push(line));
    }
}

#[cfg(test)]
thread_local! {
    /// (tests) the "record … is full" lines this thread logged
    static FULL_LINES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// (tests) the "record … is full" lines this thread logged since the last call
#[cfg(test)]
pub(super) fn take_full_lines_for_test() -> Vec<String> {
    FULL_LINES.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

/// The line of a record that just filled (`Record::note`) – it holds `XCL_SKIP_CS`: run65_events.sh
/// shows it.
fn full_line(max: usize) -> String {
    format!("D3D12.X: XCL_SKIP_CS: XCL's record of the views it writes is full ({max} slots): later slots' writers are unknown")
}

fn wrote_at(at: usize) -> Option<Wrote> {
    with_record(|r| r.wrote.get(&at).copied())
}

/// Copy a console slot's descriptor to another slot of the same kind, the PC heap index
/// in it (T# word 0, S# word 3 [11:0]) renumbered for the destination. Buffer V# carry
/// their address and stay as they are. (XCL's write: of the source's view, as recorded – while the
/// source still holds XCL's bytes; the title's bytes there make it a plain copy.)
pub fn copy_words(src: &Slot, dst: &Slot) {
    let n = if src.sampler { 4 } else { 8 };
    let mut w = [0u32; 8];
    unsafe { std::ptr::copy_nonoverlapping(src.at as *const u32, w.as_mut_ptr(), n) };
    let source = w;
    if src.sampler {
        w[3] = (w[3] & !0xFFF) | (dst.index & 0xFFF);
    } else if w[3] >> 28 >= 8 {
        w[0] = dst.index;
    }
    let from = if !src.sampler && super::skip_roots::recording() { wrote_at(src.at).filter(|f| tag(&source) == f.tag) } else { None };
    write_named(dst, &w[..n], from.map_or("view copied by CopyDescriptors", |f| f.what), || from.and_then(|f| f.names));
    if !src.sampler {
        note_resource(dst, resource_at(src.at).unwrap_or(0));
    }
}

/// Who wrote what a view slot holds, as far as XCL can tell (`peek`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writer {
    /// XCL: its view of `.0` (as `write_view` names it), naming the title memory `.1`
    Xcl(&'static str, Option<(usize, u64)>),
    /// the title, over a view of XCL's (`.0`): its own descriptor or a copy of a slot
    Over(&'static str),
    /// the title: XCL wrote nothing there
    Title,
    /// not known (why)
    Unknown(&'static str),
}

/// What a console slot holds and who wrote it – a look only (`slot` would give a page of the
/// slot its place in the shared heap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peek {
    pub words: [u32; 8],
    /// the heap object, the slot's number in it, its first byte
    pub heap: usize,
    pub k: u32,
    pub at: usize,
    pub sampler: bool,
    /// the heap's slots are in the title's memory (its allocation hook), not XCL's
    pub title_memory: bool,
    pub visible: bool,
    pub writer: Writer,
}

/// The console slot at `at` (any byte of it) of XCL's heaps (None: in none of them). Its words are
/// read under the heaps' lock (a heap's memory goes only once it is out of `HEAPS`).
pub fn peek(at: usize) -> Option<Peek> {
    let (words, heap, k, slot_at, sampler, title_memory, visible) = {
        let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        let h = heaps.iter().find(|h| at >= h.shadow && at - h.shadow < h.n as usize * h.slot_bytes() as usize)?;
        let k = (at - h.shadow) / h.slot_bytes() as usize;
        let slot_at = h.shadow + k * h.slot_bytes() as usize;
        let mut w = [0u32; 8];
        unsafe { std::ptr::copy_nonoverlapping(slot_at as *const u32, w.as_mut_ptr(), if h.sampler { 4 } else { 8 }) };
        (w, h.obj, k as u32, slot_at, h.sampler, h.memory == Memory::Title, h.visible)
    };
    let writer = if sampler { Writer::Unknown("a sampler slot") } else { writer_of(slot_at, &words) };
    Some(Peek { words, heap, k, at: slot_at, sampler, title_memory, visible, writer })
}

/// (a line names the slot: a texture's address is looked up now – `Names::now`)
fn writer_of(at: usize, words: &[u32; 8]) -> Writer {
    if !super::skip_roots::recorded() {
        return Writer::Unknown("XCL's views are not recorded");
    }
    match with_record(|r| (r.wrote.get(&at).copied(), r.full)) {
        (Some(w), _) if tag(words) == w.tag => Writer::Xcl(w.what, w.names.and_then(Names::now)),
        (Some(w), _) => Writer::Over(w.what),
        (None, true) => Writer::Unknown("XCL's record of its views is full"),
        (None, false) => Writer::Title,
    }
}

/// `XCL_TRACE_FRAME`: what the slots of each shader-visible view heap hold – images whose
/// PC index is the slot's own (made or copied through the device) or another (copied by the
/// title itself, as memory), buffers, empty.
pub fn census() {
    let heaps = HEAPS.lock().unwrap();
    // samplers: S# word 3 [11:0] is the PC index in the sampler heap the slot belongs to
    for h in heaps.iter().filter(|h| h.sampler) {
        let (mut empty, mut own, mut other) = (0u32, 0u32, 0u32);
        let mut examples: Vec<(u32, u32)> = Vec::new();
        for k in 0..h.n {
            let w = unsafe { std::slice::from_raw_parts((h.shadow + (k * SAMPLER_SLOT) as usize) as *const u32, 4) };
            if w.iter().all(|&x| x == 0) {
                empty += 1;
            } else if w[3] & 0xFFF == k {
                own += 1;
            } else {
                other += 1;
                if examples.len() < 8 {
                    examples.push((k, w[3] & 0xFFF));
                }
            }
        }
        crate::xlog_info!(
            "frame trace: sampler heap {:#x} ({} slots, {}): {own} with their own index, {other} with another (slot, index: {examples:?}), {empty} empty",
            h.obj,
            h.n,
            if h.visible { "shader visible" } else { "CPU only" }
        );
    }
    for h in heaps.iter().filter(|h| !h.sampler) {
        let (mut empty, mut own, mut other, mut buffers) = (0u32, 0u32, 0u32, 0u32);
        let mut examples: Vec<(u32, u32)> = Vec::new();
        let own_index = |k: u32| match h.pages.get((k / PAGE_SLOTS) as usize) {
            Some(&f) if f != UNMAPPED => f + 2 * (k % PAGE_SLOTS),
            _ => 2 * k,
        };
        for k in 0..h.n {
            let w = unsafe { std::slice::from_raw_parts((h.shadow + (k * SLOT) as usize) as *const u32, 8) };
            if w.iter().all(|&x| x == 0) {
                empty += 1;
            } else if w[3] >> 28 >= 8 {
                if w[0] == own_index(k) {
                    own += 1;
                } else {
                    other += 1;
                    if examples.len() < 8 {
                        examples.push((k, w[0]));
                    }
                }
            } else {
                buffers += 1;
            }
        }
        crate::xlog_info!(
            "frame trace: view heap {:#x} ({} slots, {}): {own} images with their own PC index, {other} with another (slot, index: {examples:?}), {buffers} buffers, {empty} empty",
            h.obj,
            h.n,
            if h.visible { "shader visible" } else { "CPU only" }
        );
    }
}

/// The descriptor at a console GPU address (low 32 bits, as in a descriptor table), if it
/// is in one of the console heaps.
pub fn words_at(addr32: u32) -> Option<[u32; 8]> {
    let u = crate::gpu::uma::get()?;
    let s = slot((u.base() + addr32 as usize) as u64)?;
    let mut w = [0u32; 8];
    unsafe { std::ptr::copy_nonoverlapping(s.at as *const u32, w.as_mut_ptr(), if s.sampler { 4 } else { 8 }) };
    Some(w)
}

static LAST_TAGS: Mutex<Option<HashMap<(usize, u32), u64>>> = Mutex::new(None);

/// Brings the host descriptor heap (`GLOBAL`) up to date with descriptors the title wrote into
/// heap memory itself (copies of whole slots or converting image slots to buffers/CBVs/zeroes),
/// before a submission runs (`real::q_execute_command_lists`).
///
/// In titles such as Grand Theft Auto VI, the engine places descriptor heaps in its own memory
/// and copies whole slots there itself without invoking D3D12 view creation APIs. Slots a mesh
/// shader reads directly by index (not through a table) are made only from what was mirrored:
/// when a title converts an image view slot into a constant buffer or buffer view, the host slot
/// previously kept the stale texture view whose upper half the shader read as a buffer at address 0,
/// triggering a fatal GPU page fault and lost device.
///
/// Here, any mapped page of a shader-visible view heap whose slot content changed since the last
/// submission is mirrored: slots converted to buffers/CBVs or zeroed are populated with a null
/// raw buffer SRV returning zeros on out-of-bounds reads, while image views copied from other slots
/// are mirrored to their destination descriptor in `GLOBAL`.
///
/// Each slot found changed is also shown to `outside::HeapVs`: buffer V#s outside unified memory
/// are counted, their pages noted after the heaps' locks are let go.
pub unsafe fn resync_title_writes() {
    let mut found = super::outside::HeapVs::new();
    resync_slots(&mut found);
    found.flush();
}

/// What the resync puts at a changed view slot's own place in the shared heap (`resync_slot`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mirror {
    /// a null raw-buffer SRV: the slot's words are a buffer V#, a CBV or zeros
    Null,
    /// a copy of the shared heap's descriptor at this place: an image T# the title copied from
    /// another slot
    From(u32),
    /// nothing: the slot's own image T#, or one whose index is past the shared heap
    Nothing,
}

/// The resync's step for a view slot whose words `w` changed since the last submit (its own place
/// `own`, a shared heap of `cap` descriptors): what goes to the shared heap there – `put` writes
/// it – and then the view census's map of the same (`names`), so the map never runs ahead of the
/// heap.
fn resync_slot(w: &[u32], own: u32, cap: u32, names: Option<&super::view_census::Names>, put: impl FnOnce(Mirror)) -> Mirror {
    let m = if w.iter().all(|&x| x == 0) || w[3] >> 28 < 8 {
        Mirror::Null
    } else if w[0] != own && w[0] < cap {
        Mirror::From(w[0])
    } else {
        Mirror::Nothing
    };
    put(m);
    if let Some(n) = names {
        match m {
            Mirror::Null => n.shared_cleared(own),
            Mirror::From(s) => n.shared_copied(own, s),
            Mirror::Nothing => {}
        }
    }
    m
}

/// `resync_title_writes` under the heaps' locks (HEAPS, GLOBAL, LAST_TAGS – as before).
unsafe fn resync_slots(found: &mut super::outside::HeapVs) {
    let heaps = HEAPS.lock().unwrap();
    let g = GLOBAL.lock().unwrap();
    let Some(g) = g.as_ref() else { return };

    let mut tags_lock = LAST_TAGS.lock().unwrap();
    let tags = tags_lock.get_or_insert_with(HashMap::new);
    let names = super::view_census::names();

    for h in heaps.iter().filter(|h| h.visible && !h.sampler) {
        if h.shadow == 0 {
            continue;
        }
        for (p, &first) in h.pages.iter().enumerate() {
            if first == UNMAPPED {
                continue;
            }
            let k_start = p as u32 * PAGE_SLOTS;
            let k_end = (k_start + PAGE_SLOTS).min(h.n);
            for k in k_start..k_end {
                let slot_va = h.shadow + (k * SLOT) as usize;
                let w = std::slice::from_raw_parts(slot_va as *const u32, 8);
                let tag = ((w[3] as u64) << 32) | (w[0] as u64);
                let own_idx = first + 2 * (k - k_start);
                if tags.get(&(h.obj, k)) == Some(&tag) {
                    continue;
                }
                // (a slot whose words changed since the last submit: counted when it is a buffer
                // V# outside unified memory – `outside`)
                found.look(w);

                // (diagnostic `XCL_TRACE_PAGES`) a descriptor the title wrote naming a traced page
                {
                    let buffer_base = (w[0] as usize) | (((w[1] & 0xFFFF) as usize) << 32);
                    let image_base = ((w[0] as usize) | (((w[1] & 0xFF) as usize) << 32)) << 8;
                    let (kind, base) = if w[3] >> 28 >= 8 { ("image", image_base) } else { ("buffer", buffer_base) };
                    if crate::hle::kernelx::traced_range(base, 16) {
                        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                            crate::xlog_info!("[trace] the title wrote a {kind} descriptor naming {base:#x} into slot {k} of heap {:#x}: {:08x?}", h.obj, w);
                        }
                    }
                }
                let dst_cpu = g.cpu + (own_idx as u64) * (g.inc as u64);
                resync_slot(w, own_idx, g.cap, names, |m| match m {
                    Mirror::Null => {
                        // Overwritten with buffer / CBV or cleared: install null raw buffer SRV
                        // so mesh shader loads past bounds safely return 0 rather than fault at address 0.
                        let null_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV {
                                    FirstElement: 0,
                                    NumElements: 0,
                                    StructureByteStride: 0,
                                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                                },
                            },
                        };
                        g.dev.CreateShaderResourceView(None, Some(&null_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dst_cpu as usize });
                    }
                    Mirror::From(src_idx) => {
                        // Copied whole slot from another slot index in GLOBAL: mirror source descriptor
                        let src_cpu = g.cpu + (src_idx as u64) * (g.inc as u64);
                        g.dev.CopyDescriptorsSimple(
                            1,
                            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dst_cpu as usize },
                            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src_cpu as usize },
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        );
                    }
                    Mirror::Nothing => {}
                });
                tags.insert((h.obj, k), tag);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// XCL's record of its views says once that it filled – its first slot without room –, not at
    /// the later ones; a slot it holds is updated all the same (F-1). Its line holds XCL_SKIP_CS.
    #[test]
    fn the_record_of_xcl_s_views_says_once_that_it_filled() {
        let w = Wrote { what: "view", tag: 1, names: None };
        let mut r = Record::new(1);
        assert_eq!(r.note(0x100, w), None);
        assert_eq!(r.note(0x120, w), Some(1), "full: said");
        assert_eq!(r.note(0x140, w), None, "said once");
        assert_eq!(r.note(0x100, Wrote { tag: 2, ..w }), None, "a slot it holds is updated");
        assert_eq!(r.wrote.get(&0x100).map(|w| w.tag), Some(2));
        assert!(r.full && !r.wrote.contains_key(&0x120));
        r.forget(0x100, 0x120);
        assert!(r.wrote.is_empty(), "a heap's slots forgotten when it goes");
        assert_eq!(full_line(WROTE_MAX), "D3D12.X: XCL_SKIP_CS: XCL's record of the views it writes is full (131072 slots): later slots' writers are unknown");
    }

    #[test]
    fn unregister_clears_cached_resync_tags_for_that_heap() {
        let obj_a = 0xDEAD_1001usize;
        let obj_b = 0xDEAD_1002usize;
        HEAPS.lock().unwrap().push(Heap {
            obj: obj_a,
            shadow: 0,
            n: 4,
            pc_cpu: 0,
            pc_gpu: 0,
            inc: 32,
            sampler: false,
            pages: vec![UNMAPPED],
            visible: true,
            memory: Memory::Uma,
        });
        {
            let mut lock = LAST_TAGS.lock().unwrap();
            let tags = lock.get_or_insert_with(HashMap::new);
            tags.insert((obj_a, 0), 0x1111);
            tags.insert((obj_a, 3), 0x2222);
            tags.insert((obj_b, 0), 0x3333);
        }
        // Exercise the Mac cleanup path on any test host.
        unregister_with_resync(obj_a, true);
        assert!(start(obj_a).is_none());
        let mut lock = LAST_TAGS.lock().unwrap();
        let tags = lock.as_mut().unwrap();
        assert!(!tags.contains_key(&(obj_a, 0)));
        assert!(!tags.contains_key(&(obj_a, 3)));
        assert_eq!(tags.remove(&(obj_b, 0)), Some(0x3333));
    }

    /// Ranges of the shared heap: released ones first (first fit, split), then new ones, and
    /// none past its size.
    #[test]
    fn shared_heap_ranges() {
        let (mut free, mut next) = (Vec::new(), 0u32);
        assert_eq!(take_range(&mut free, &mut next, 100, 40), Some(0));
        assert_eq!(take_range(&mut free, &mut next, 100, 40), Some(40));
        assert_eq!(take_range(&mut free, &mut next, 100, 40), None, "20 left");
        free.push((0, 40));
        assert_eq!(take_range(&mut free, &mut next, 100, 30), Some(0));
        assert_eq!(free, vec![(30, 10)]);
        assert_eq!(take_range(&mut free, &mut next, 100, 20), Some(80));
        assert_eq!(take_range(&mut free, &mut next, 100, 10), Some(30));
        assert!(free.is_empty());
    }

    #[test]
    fn slots_copy_and_release() {
        let Some(u) = crate::gpu::uma::get() else { return };
        let rel = |p: u64| (p as usize - u.base()) as u32;
        // views: 4 slots over a PC heap at 0x1000 (increment 32, GPU 0x5000); samplers: 2 at 0x9000
        assert!(register(0xA1, 4, 0x1000, 0x5000, 32, false, false, true));
        assert!(register(0xA2, 2, 0x9000, 0, 16, true, false, true));
        let (v, sm) = (start(0xA1).unwrap(), start(0xA2).unwrap());
        assert_eq!(u.window_of(v as usize), Some(0), "view heap must live in window 0 (32-bit table addressing)");
        assert_eq!(u.window_of(sm as usize), Some(0), "sampler heap must live in window 0");
        assert!(u.is_sparse(v as usize) && u.is_sparse(sm as usize), "descriptor heaps backed by sparse VRAM");
        let s1 = slot(v + 32).unwrap();
        assert_eq!((s1.index, s1.pc_srv, s1.pc_uav, s1.pc_gpu_uav), (2, 0x1040, 0x1060, 0x5060));
        // a 2D T# from slot 1 to slot 3: word 0 = the destination's SRV index
        write(&s1, &[2, 0x0470_0000, 0, 9 << 28, 0, 0, 0, 0]);
        let s3 = slot(v + 96).unwrap();
        copy_words(&s1, &s3);
        assert_eq!(words_at(rel(v + 96)).unwrap()[..4], [6, 0x0470_0000, 0, 9 << 28]);
        // a buffer V# keeps its address
        write(&s1, &[0x1234, 0, 64, 0x3101_6FAC, 0, 0, 0, 0]);
        copy_words(&s1, &s3);
        assert_eq!(words_at(rel(v + 96)).unwrap()[0], 0x1234);
        // a raytracing BVH SRSRC keeps its base address and box-sort flag verbatim
        let bvh = crate::gpu::desc::bvh_words(0x12_3456_7800, true);
        write(&s1, &[bvh[0], bvh[1], bvh[2], bvh[3], 0, 0, 0, 0]);
        copy_words(&s1, &s3);
        assert_eq!(words_at(rel(v + 96)).unwrap()[..4], bvh);
        // samplers: 16-byte slots, S# word 3 [11:0] = sampler index
        let (q0, q1) = (slot(sm).unwrap(), slot(sm + 16).unwrap());
        assert!(q1.sampler && q1.index == 1 && q1.pc_srv == 0x9010);
        write(&q0, &[1, 2, 3, 0xABC0_0000]);
        copy_words(&q0, &q1);
        assert_eq!(words_at(rel(sm + 16)).unwrap()[..4], [1, 2, 3, 0xABC0_0001]);
        assert!(slot(sm + 32).is_none(), "past the last sampler slot");
        unregister(0xA1);
        unregister(0xA2);
        assert!(start(0xA1).is_none() && slot(v).is_none() && slot(sm).is_none());
    }

    /// Minecraft's view heaps: eight of 73 727 slots, 147 454 PC descriptors each – more in all
    /// than an NVIDIA shared heap holds (1 000 000). Each gets a place there for the pages it
    /// uses; before, the seventh and eighth got none and their views were lost (flicker).
    #[test]
    fn large_heaps_get_shared_pages_as_used() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        let _one = SHARED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if crate::gpu::uma::get().is_none() {
            return;
        }
        let dev = unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            dev.expect("D3D12 device")
        };
        assert!(unsafe { shared_heap(&dev) });
        const N: u32 = 73_727;
        let objs: Vec<usize> = (0..8).map(|i| 0xB000 + i).collect();
        for &o in &objs {
            assert!(register(o, N, 0x10_0000, 0, 32, false, true, true));
            assert!(in_global(o));
        }
        let mut seen = Vec::new();
        for &o in &objs {
            let v = start(o).unwrap();
            // slot 0, the last of page 0, the first of page 1 and the heap's last slot
            let s: Vec<Slot> = [0, PAGE_SLOTS - 1, PAGE_SLOTS, N - 1].iter().map(|&k| slot(v + (k * SLOT) as u64).unwrap()).collect();
            assert!(s.iter().all(|x| x.shared_srv != 0), "heap {o:#x}: a slot without a place in the shared heap");
            assert_eq!(s[1].index, s[0].index + 2 * (PAGE_SLOTS - 1), "a page is contiguous");
            assert_eq!(s[0].pc_srv, 0x10_0000, "views are still made in the title's heap");
            assert_eq!(s[3].pc_srv, 0x10_0000 + (2 * (N - 1) * 32) as u64);
            for x in &s {
                assert!(!seen.contains(&x.index), "two slots share the PC index {}", x.index);
                seen.push(x.index);
            }
            // the same slot again: the same place
            assert_eq!(slot(v).unwrap().index, s[0].index);
        }
        for &o in &objs {
            unregister(o);
        }
        // a heap smaller than a page takes 2 descriptors per slot, as it did when a heap's
        // whole range was reserved (a title with many small heaps must not fill the shared heap)
        assert_eq!((page_descriptors(4, 0), page_descriptors(N, 0), page_descriptors(N, N / PAGE_SLOTS)), (8, 2 * PAGE_SLOTS, 2 * (N % PAGE_SLOTS)));
        assert!(register(0xB100, 4, 0x10_0000, 0, 32, false, true, true) && register(0xB101, 4, 0x20_0000, 0, 32, false, true, true));
        let (a, b) = (slot(start(0xB100).unwrap()).unwrap(), slot(start(0xB101).unwrap()).unwrap());
        assert!(a.shared_srv != 0 && b.shared_srv != 0);
        assert_eq!(a.index.abs_diff(b.index), 8, "two heaps of 4 slots lie 8 descriptors apart");
        unregister(0xB100);
        unregister(0xB101);
    }

    /// A buffer V# outside unified memory found in a slot changed since the last submit is shown
    /// to `outside::HeapVs` once per change – whichever submit's resync finds it (each holds the
    /// heaps for its whole loop); an image T# and a buffer V# of unified memory are not.
    #[test]
    fn buffer_vsharps_new_outside_unified_memory_are_seen_once_per_change() {
        use super::super::outside::{forget_heap_seen_for_test, heap_seen_for_test};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};
        let _one = SHARED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(u) = crate::gpu::uma::get() else { return };
        let Some(inside) = (0..u.windows()).map(|k| u.window(k)).find(|w| w.1 > 0x20_0000).map(|w| (w.0 + 0x10_0000) as u64) else { return };
        let dev = unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            dev.expect("D3D12 device")
        };
        if !unsafe { shared_heap(&dev) } {
            return crate::gpu::recomp::runner::skip_config("no shared shader-visible heap");
        }
        // (8 slots: the place it gives back, 16 descriptors, is two small heaps' side by side)
        let obj = 0x7D0D_6000usize;
        assert!(register(obj, 8, 0x30_0000, 0, 32, false, true, true));
        let v = start(obj).unwrap();
        let s: Vec<Slot> = (0..3u64).map(|k| slot(v + k * SLOT as u64).unwrap()).collect();
        if s.iter().any(|x| x.shared_srv == 0) {
            unregister(obj);
            return crate::gpu::recomp::runner::skip_config("the heap's slots have no place in the shared heap");
        }
        let out = unsafe { VirtualAlloc(std::ptr::null(), 0x10_0000, MEM_RESERVE, PAGE_NOACCESS) } as u64;
        assert_ne!(out, 0, "a reservation outside the windows");
        let (base, base2) = (out + 0x100, out + 0x8000);
        let vsharp = |b: u64| {
            let w = crate::gpu::desc::buffer_words(b, 0, 64, 22);
            [w[0], w[1], w[2], w[3], 0, 0, 0, 0]
        };
        write(&s[0], &vsharp(base));
        // (an image T#: its words, read as a buffer V#'s, would name base2)
        write(&s[1], &[base2 as u32, (base2 >> 32) as u32, 0, 9 << 28, 0, 0, 0, 0]);
        write(&s[2], &vsharp(inside));
        unsafe {
            resync_title_writes();
            resync_title_writes();
        }
        let seen = (heap_seen_for_test(base), heap_seen_for_test(base2), heap_seen_for_test(inside));
        write(&s[0], &vsharp(base + 0x40));
        unsafe { resync_title_writes() };
        let again = heap_seen_for_test(base + 0x40);
        unregister(obj);
        // (before the reservation goes: a later test's may get its address)
        for b in [base, base + 0x40] {
            forget_heap_seen_for_test(b);
        }
        unsafe { VirtualFree(out as *mut std::ffi::c_void, 0, MEM_RELEASE) };
        assert_eq!(seen, (1, 0, 0), "the buffer V# outside unified memory once in two submits; not the image, not one of unified memory");
        assert_eq!(again, 1, "the slot written again: seen again");
    }

    /// The resync's step for a changed slot (`resync_slot`, the view census's binding amendment A5:
    /// tested on a map of its own, not through the process's resync, which any test's submit runs):
    /// a buffer V#, a CBV or zeros get a null SRV at the slot's place – the map's shared descriptor
    /// there names nothing, the title heap's keeps its texture –; an image T# copied from another
    /// slot gets that slot's shared descriptor, and the map with it; the slot's own T#, or one whose
    /// index is past the shared heap, gets nothing. The map follows the heap, never before it.
    #[test]
    fn the_resync_s_step_updates_the_view_map_after_the_shared_heap() {
        let m = super::super::view_census::window(0, 64);
        let (a, b) = (0x7A1E_2B01usize, 0x7A1E_2B02usize);
        for (i, r) in [(4, a), (8, b)] {
            m.title_view(i, false, r);
            m.published(i);
        }
        let buffer = [0x1000, 0, 64, 0x3101_6FAC, 0, 0, 0, 0];
        let mut seen = None;
        assert_eq!(resync_slot(&buffer, 4, 64, Some(m), |x| seen = Some((x, m.at(4)))), Mirror::Null);
        assert_eq!(seen, Some((Mirror::Null, (a, a))), "the heap first, then the map");
        assert_eq!(m.at(4), (a, 0), "the title heap's descriptor still names it");
        let cbv = crate::gpu::desc::cbv_words(0x1000, 256);
        assert_eq!(resync_slot(&[cbv[0], cbv[1], cbv[2], cbv[3], 0, 0, 0, 0], 8, 64, None, |_| {}), Mirror::Null, "a CBV");
        assert_eq!(resync_slot(&[0; 8], 8, 64, None, |_| {}), Mirror::Null, "zeros");
        // slot 8's T# copied (as memory) into the slot at place 10
        let t8 = [8, 0x0470_0000, 0, 9 << 28, 0, 0, 0, 0];
        assert_eq!(resync_slot(&t8, 10, 64, Some(m), |_| {}), Mirror::From(8));
        assert_eq!(m.at(10), (0, b));
        let own = [12, 0x0470_0000, 0, 9 << 28, 0, 0, 0, 0];
        assert_eq!(resync_slot(&own, 12, 64, Some(m), |_| {}), Mirror::Nothing, "its own T#");
        let past = [64, 0x0470_0000, 0, 9 << 28, 0, 0, 0, 0];
        assert_eq!(resync_slot(&past, 12, 64, Some(m), |_| {}), Mirror::Nothing, "an index past the shared heap");
        assert_eq!((m.at(8), m.at(12)), ((b, b), (0, 0)));
    }

    /// The view census's map follows the shared heap's places: a view made in a slot names its
    /// texture in the title heap's descriptor, its publication in the shared heap's (a UAV at the
    /// place after its slot's SRV); a CPU-only slot the title wrote over as memory is told (its
    /// shared descriptors still name what XCL put there); the heap's release takes its title heap's
    /// descriptors and leaves the shared ones; a view into a heap with no place in the shared heap
    /// is counted, not mapped. (The heap is CPU-only, as the title's are with a shared heap: no
    /// resync walks it; the map is this thread's – `names_for_test`.)
    #[test]
    fn publish_and_unregister_keep_the_view_map_in_step() {
        use super::super::view_census::names_for_test;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        let _one = SHARED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if crate::gpu::uma::get().is_none() {
            return;
        }
        let dev = unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            dev.expect("D3D12 device")
        };
        if !unsafe { shared_heap(&dev) } {
            return crate::gpu::recomp::runner::skip_config("no shared shader-visible heap");
        }
        let dev = shared_device_for_test().expect("the shared heap's device");
        // the title's PC heap: CPU-only, 2 descriptors a slot, null SRVs in all (what `publish` copies)
        let pc: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 16, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 }) }.expect("a CPU-only heap");
        let cpu = unsafe { pc.GetCPUDescriptorHandleForHeapStart() }.ptr as u64;
        let inc = unsafe { dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        let null = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 0, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
        };
        for k in 0..16u64 {
            unsafe { dev.CreateShaderResourceView(None, Some(&null), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + k * inc as u64) as usize }) };
        }
        let obj = 0x7A1E_2001usize;
        assert!(register(obj, 8, cpu, 0, inc, false, true, false));
        let v = start(obj).unwrap();
        let s: Vec<Slot> = (0..4u64).map(|k| slot(v + k * SLOT as u64).unwrap()).collect();
        if s.iter().any(|x| x.shared_srv == 0) {
            unregister(obj);
            return crate::gpu::recomp::runner::skip_config("the heap's slots have no place in the shared heap");
        }
        let first = s[0].index;
        assert!(s.iter().enumerate().all(|(k, x)| x.index == first + 2 * k as u32), "a page's places side by side");
        let (m, window) = names_for_test(first, 16);
        let (a, b) = (0x7A1E_2A11usize, 0x7A1E_2A12usize);
        note_pc_view(&s[0], false, a);
        assert_eq!(m.at(first), (a, 0), "the title heap's descriptor first");
        unsafe { publish(&s[0], false) };
        assert_eq!(m.at(first), (a, a), "then the shared heap's");
        note_pc_view(&s[1], true, b);
        unsafe { publish(&s[1], true) };
        assert_eq!((m.at(s[1].index), m.at(s[1].index + 1)), ((0, 0), (b, b)), "a UAV at the place after its slot's SRV");
        // the title writes a CBV over slot 0 (as memory); slot 1 holds its own image T#
        let cbv = crate::gpu::desc::cbv_words(0x1000, 256);
        unsafe {
            std::ptr::copy_nonoverlapping([cbv[0], cbv[1], cbv[2], cbv[3], 0, 0, 0, 0].as_ptr(), s[0].at as *mut u32, 8);
            std::ptr::copy_nonoverlapping([s[1].index, 0x0470_0000, 0, 9 << 28, 0, 0, 0, 0].as_ptr(), s[1].at as *mut u32, 8);
        }
        let mut stale = Vec::new();
        cpu_only_stale(|i| {
            if (first..first + 16).contains(&i) {
                stale.push(i);
            }
        });
        assert!(stale.contains(&first) && stale.contains(&(first + 1)), "slot 0's places: written over ({stale:?})");
        assert!(!stale.contains(&s[1].index) && !stale.contains(&(s[1].index + 1)), "slot 1 holds its own T#");
        assert_eq!(stale.len(), 14, "every other slot of the heap's page (never written)");
        unregister(obj);
        assert!((first..first + 16).all(|i| m.at(i).0 == 0), "the title heap's descriptors went with it");
        assert_eq!((m.at(first).1, m.at(s[1].index + 1).1), (a, b), "the shared heap's stay, in a released range now");
        drop(window);
        // a heap without places in the shared heap: its views are counted
        let other = 0x7A1E_2002usize;
        assert!(register(other, 2, 0x10_0000, 0, 32, false, false, true));
        let (m2, _w2) = names_for_test(0, 16);
        let x = slot(start(other).unwrap()).unwrap();
        note_pc_view(&x, false, a);
        note_copied_view(&x, Some(&s[0]));
        // a sampler slot's views and copies name no view: neither mapped nor counted
        let sampler = Slot { at: 0, index: 3, pc_srv: 0, pc_uav: 0, pc_gpu_uav: 0, sampler: true, shared_srv: 0, k: 3 };
        note_pc_view(&sampler, false, a);
        note_copied_view(&sampler, Some(&sampler));
        unregister(other);
        assert_eq!(m2.counts(), (2, 0), "a view and a copy into it: untracked");
        assert!((0..16).all(|i| m2.at(i) == (0, 0)));
        // the census reads the released ranges sorted by first, whatever order they went back in
        let (y, z) = (0x7A1E_2003usize, 0x7A1E_2004usize);
        assert!(register(y, 2, cpu, 0, inc, false, true, false) && register(z, 2, cpu, 0, inc, false, true, false));
        let _ = (slot(start(y).unwrap()), slot(start(z).unwrap()));
        unregister(z);
        unregister(y);
        let (_, _, free) = global_extent().expect("the shared heap");
        assert!(free.windows(2).all(|w| w[0].0 < w[1].0), "released ranges sorted ({free:?})");
    }
}
