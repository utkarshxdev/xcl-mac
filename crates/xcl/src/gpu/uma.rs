//! Console unified memory (UMA). On the console CPU and GPU share memory and shaders reach
//! it through plain addresses in SGPRs. XCL keeps the title's graphics memory in regions
//! that D3D12 can open as heaps (`ID3D12Device3::OpenExistingHeapFromAddress`), so the GPU
//! works on them directly.
//!
//! A heap is smaller than 4 GiB, so the memory is up to 4 *windows*: window k is one region
//! at `base + k · 4 GiB` with `base` 16 GiB-aligned. The window of a console GPU address is
//! then `(address >> 32) & 3` and its low 32 bits are the offset in that window's heap – the
//! recompiler's `mem` (window 0), `mem1` … buffers. Allocations never straddle windows.
//!
//! Measured on Windows 11 + RX 9070 (2026-11-20): the heap must cover a fully committed
//! `VirtualAlloc` allocation (a reservation with partial commit is rejected); up to
//! 4095 MiB works (exactly 4 GiB is rejected), opening 4 GiB takes ~0.5 s.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

/// VirtualAlloc: track CPU writes (GetWriteWatch)
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// allocation granularity (as VirtualAlloc)
pub const GRAIN: usize = 0x1_0000;
/// largest region D3D12 opens as a heap
pub const MAX_SIZE: usize = (4096 << 20) - GRAIN;
/// distance between windows
pub const WINDOW: usize = 1 << 32;
pub const MAX_WINDOWS: usize = 4;

/// bytes of sparse window 0 only 32-bit descriptor heaps get (`Uma::desc_range`)
const DESC_HEADROOM: usize = 512 << 20;

/// XCL's own part of the committed coherent window – its floor, and what it is made with beside
/// the title's need (`coherent_hint`): XCL's per-draw arguments (its pool, `POOL`, and blocks),
/// readback heaps and buffers, a title's few committed textures (`real.rs`: while 128 MiB stay
/// free). A Mac's window has a copy in video memory of its whole size (D3DMetal has no
/// OpenExistingHeapFromAddress), wired while the GPU works: 256 MB there – run 66 used 139 MB of
/// 512, still rising (120 → 139 MB from 162.7 to 186.0 s), and a full window skips draws, which the
/// `coherent window:` line counts –, 512 MB elsewhere. GTA VI's four committed textures (run 66:
/// 8, 16, 16 and 8 MB at 34 s, the use 64 → 112 MB) still fit 256 MB, the last by 16 MB; a texture
/// past that becomes a plain PC texture, as one that finds the window full. `XCL_COHERENT_OWN_MB`
/// (read once, with `XCL_COHERENT_MB` – the whole window instead, with this as its floor) sets it:
/// unset or not a number → the default; a number → that many MiB, raised to 64 (a window that small
/// gets a pool of a quarter of it, 16 MiB) and 4095 at most; `512` is a Mac's window before 0023.2.
pub fn own_part() -> usize {
    static OWN: OnceLock<usize> = OnceLock::new();
    *OWN.get_or_init(|| own_part_for(crate::util::mac_host(), std::env::var("XCL_COHERENT_OWN_MB").ok().as_deref()))
}

/// `own_part` on a Mac or not, with `XCL_COHERENT_OWN_MB`'s value.
fn own_part_for(mac: bool, var: Option<&str>) -> usize {
    match var.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(mb) => mb.clamp(64, 4095) << 20,
        None if mac => 256 << 20,
        None => 512 << 20,
    }
}

/// The committed coherent window of a layout of `size` bytes asked for with `coherent` (the title's
/// need and XCL's part, or `XCL_COHERENT_MB`): never less than XCL's part `own` unless the whole
/// layout is smaller, whole 64 KiB grains, at most a window.
fn committed_for(size: usize, coherent: usize, own: usize) -> usize {
    ((size.min(coherent.max(own)) + GRAIN - 1) & !(GRAIN - 1)).clamp(GRAIN, MAX_SIZE)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WindowKind {
    None,
    Committed(usize),
    Sparse,
}

pub struct Uma {
    base: usize,
    kinds: [WindowKind; MAX_WINDOWS],
    /// VirtualAlloc base pointers owned by this Uma (freed on Drop)
    win_allocs: Vec<usize>,
    inner: Mutex<Inner>,
    /// free ranges of the sparse windows (address → length) and the reservations in them
    sparse_free: Mutex<(BTreeMap<usize, usize>, BTreeMap<usize, usize>)>,
    /// XCL's own pool in window 0 for `Arena` blocks: (start, end, free blocks). The title
    /// cannot take it – a title that commits all of unified memory at start (Unicorn
    /// Overlord: 2046 of 2048 MB) left no room for draw arguments, and draws were skipped.
    pool: Mutex<(usize, usize, Vec<usize>)>,
    /// the committed windows are not the GPU's memory: it has copies of them (`set_shadowed`)
    shadowed: AtomicBool,
    /// `used` now and at most so far – kept with it under `inner`'s lock (`grew`, `shrank`) – and
    /// the per-draw blocks `Arena::take` found no room for so far (`usage`)
    used_now: AtomicUsize,
    used_most: AtomicUsize,
    arena_full: AtomicU64,
}

/// bytes of XCL's arena pool (`Uma::new`)
pub const POOL: usize = 64 << 20;

#[derive(Default)]
struct Inner {
    /// free ranges: offset → length (coalesced)
    free: BTreeMap<usize, usize>,
    /// live allocations: offset → length
    used: BTreeMap<usize, usize>,
}

/// Carve an `align`-aligned block of `size` bytes from `free` within `[lo_bound, hi_bound)`.
/// When `single_window` is true and `size <= WINDOW`, the returned block never straddles a
/// 4 GiB window boundary.
fn take_sparse_in(
    g: &mut (BTreeMap<usize, usize>, BTreeMap<usize, usize>),
    lo_bound: usize,
    hi_bound: usize,
    size: usize,
    align: usize,
    single_window: bool,
) -> Option<usize> {
    if lo_bound >= hi_bound {
        return None;
    }
    let found = g.0.iter().find_map(|(&o, &l)| {
        let lo = o.max(lo_bound);
        let hi = o.saturating_add(l).min(hi_bound);
        if lo >= hi {
            return None;
        }
        let mut at = (lo.checked_add(align - 1)?) & !(align - 1);
        while at.checked_add(size).is_some_and(|e| e <= hi) {
            if !single_window || size > WINDOW || at / WINDOW == (at + size - 1) / WINDOW {
                return Some((o, l, at));
            }
            let next_win = (at / WINDOW + 1).checked_mul(WINDOW)?;
            at = (next_win.checked_add(align - 1)?) & !(align - 1);
        }
        None
    });
    let (start, len, at) = found?;
    g.0.remove(&start);
    if at > start {
        g.0.insert(start, at - start);
    }
    if at + size < start + len {
        g.0.insert(at + size, start + len - (at + size));
    }
    g.1.insert(at, size);
    Some(at)
}

impl Uma {
    /// Commit `size` bytes (split into as few equal windows as fit, at most 4) at the first
    /// free 16 GiB-aligned address from 16 GiB up, with remaining windows reserved as sparse.
    pub fn new(size: usize) -> Option<Uma> {
        let size = ((size + GRAIN - 1) & !(GRAIN - 1)).max(GRAIN);
        let n = size.div_ceil(MAX_SIZE).clamp(1, MAX_WINDOWS);
        let mut u = Uma::with_windows(n, (size.div_ceil(n) + GRAIN - 1) & !(GRAIN - 1))?;
        u.reserve_sparse_windows();
        u.reserve_pool(POOL);
        Some(u)
    }

    /// XCL's arena pool: `bytes` at the end of the first committed window taken now, before
    /// the title can (a quarter of that window at most); the title's allocations still start
    /// at the window's start.
    pub fn reserve_pool(&self, bytes: usize) {
        let Some(win) = self.kinds.iter().position(|w| matches!(w, WindowKind::Committed(_))) else { return };
        let win_size = self.window(win).1;
        let bytes = (bytes.min(win_size / 4) / ARENA_BLOCK) * ARENA_BLOCK;
        if bytes == 0 {
            return;
        }
        let at = {
            let mut g = self.inner.lock().unwrap();
            // the free range of the committed window that reaches furthest, its last `bytes`
            let Some((start, len)) = g.free.iter().filter(|(&o, &l)| o / WINDOW == win && l >= bytes).max_by_key(|(&o, &l)| o + l).map(|(&o, &l)| (o, l)) else { return };
            let at = (start + len - bytes) & !(GRAIN - 1);
            if at < start {
                return;
            }
            g.free.remove(&start);
            if at > start {
                g.free.insert(start, at - start);
            }
            if at + bytes < start + len {
                g.free.insert(at + bytes, start + len - at - bytes);
            }
            g.used.insert(at, bytes);
            self.grew(bytes);
            at
        };
        let p = self.base + at;
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes) };
        *self.pool.lock().unwrap() = (p, p + bytes, (p..p + bytes).step_by(ARENA_BLOCK).rev().collect());
    }

    /// A block of `ARENA_BLOCK` bytes from XCL's pool (None: the pool is used up or absent).
    fn pool_block(&self) -> Option<usize> {
        self.pool.lock().unwrap().2.pop()
    }

    /// `used` grew by `bytes` (under `inner`'s lock): the use now and its high-water.
    fn grew(&self, bytes: usize) {
        let now = self.used_now.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.used_most.fetch_max(now, Ordering::Relaxed);
    }

    /// `used` shrank by `bytes` (under `inner`'s lock).
    fn shrank(&self, bytes: usize) {
        self.used_now.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// A per-draw block `Arena::take` found no room for: its draw or dispatch is skipped.
    fn refused(&self) {
        self.arena_full.fetch_add(1, Ordering::Relaxed);
    }

    /// The committed windows' use now and at most so far – as `used`, the blocks handed out: XCL's
    /// pool counted whole from the start, its 64 MiB of a runtime window – and the per-draw blocks
    /// refused so far for want of room (their draws and dispatches skipped).
    pub fn usage(&self) -> (usize, usize, u64) {
        (self.used_now.load(Ordering::Relaxed), self.used_most.load(Ordering::Relaxed), self.arena_full.load(Ordering::Relaxed))
    }

    /// XCL's per-draw pool: (its bytes, the bytes of its blocks free now).
    pub fn pool_usage(&self) -> (usize, usize) {
        let g = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        (g.1 - g.0, g.2.len() * ARENA_BLOCK)
    }

    /// Runtime layout: windows 0..3 (12 GiB) reserved as write-watched sparse VRAM windows
    /// (window 0 holds 32-bit-addressed descriptor heaps + buffers + XMem, windows 1..2 hold
    /// large title reservations and overflow), and window 3 as a smaller committed coherent
    /// window (`OpenExistingHeapFromAddress`) for per-draw arguments and CPU readback buffers:
    /// XCL's own part of it (`own_part`).
    pub fn for_runtime(size: usize) -> Option<Uma> {
        Self::for_runtime_with(size, own_part())
    }

    /// `for_runtime` with a coherent window of up to `coherent` bytes (`coherent_hint`), XCL's
    /// part at least (`committed_for`).
    pub fn for_runtime_with(size: usize, coherent: usize) -> Option<Uma> {
        let committed = committed_for(size, coherent, own_part());
        let sparse_len = (MAX_WINDOWS - 1) * WINDOW;
        for slot in (4usize..512).step_by(MAX_WINDOWS) {
            let base = slot << 32;
            let sp = unsafe { VirtualAlloc(base as *const std::ffi::c_void, sparse_len, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) };
            if sp as usize != base {
                if !sp.is_null() {
                    unsafe { VirtualFree(sp, 0, MEM_RELEASE) };
                }
                continue;
            }
            let c_base = base + (MAX_WINDOWS - 1) * WINDOW;
            let cp = unsafe { VirtualAlloc(c_base as *const std::ffi::c_void, committed, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
            if cp as usize != c_base {
                if !cp.is_null() {
                    unsafe { VirtualFree(cp, 0, MEM_RELEASE) };
                }
                unsafe { VirtualFree(sp, 0, MEM_RELEASE) };
                continue;
            }
            let mut inner = Inner::default();
            inner.free.insert((MAX_WINDOWS - 1) * WINDOW, committed);
            let mut sparse_free: (BTreeMap<usize, usize>, BTreeMap<usize, usize>) = Default::default();
            sparse_free.0.insert(base, sparse_len);
            let u = Uma {
                base,
                kinds: [WindowKind::Sparse, WindowKind::Sparse, WindowKind::Sparse, WindowKind::Committed(committed)],
                win_allocs: vec![base, c_base],
                inner: Mutex::new(inner),
                sparse_free: Mutex::new(sparse_free),
                pool: Mutex::new((0, 0, Vec::new())),
                shadowed: AtomicBool::new(false),
                used_now: AtomicUsize::new(0),
                used_most: AtomicUsize::new(0),
                arena_full: AtomicU64::new(0),
            };
            u.reserve_pool(POOL);
            return Some(u);
        }
        Uma::new(size)
    }

    /// The windows after the committed ones as one write-watched reservation (sparse windows).
    fn reserve_sparse_windows(&mut self) {
        let committed = self.windows();
        if committed >= MAX_WINDOWS {
            return;
        }
        let start = self.base + committed * WINDOW;
        let len = (MAX_WINDOWS - committed) * WINDOW;
        let p = unsafe { VirtualAlloc(start as *const std::ffi::c_void, len, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) };
        if p as usize == start {
            for k in committed..MAX_WINDOWS {
                self.kinds[k] = WindowKind::Sparse;
            }
            self.win_allocs.push(start);
            self.sparse_free.lock().unwrap().0.insert(start, len);
        } else if !p.is_null() {
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
        }
    }

    /// The range of sparse window 0 kept for 32-bit descriptor heaps (`sparse_alloc_in(0)`):
    /// after the window's first 64 KiB, which stay unused (a console address of 0 reads as
    /// null). The title's memory never takes it, and it sits at the start of the window so the
    /// title still gets one contiguous range of 11.5 GiB: XDefiant reserves 8 GiB + 4 MiB first
    /// thing, more than windows 1..2 hold, and with the range at the top of window 0 that
    /// reservation took all of it – no descriptor heap could be made, every frame was black.
    fn desc_range(&self) -> Option<(usize, usize)> {
        self.is_sparse_window(0).then(|| (self.base + GRAIN, self.base + GRAIN + DESC_HEADROOM))
    }

    /// The first sparse address the title's memory may use (after `desc_range`).
    fn title_sparse_start(&self) -> usize {
        self.desc_range().map_or(self.base, |(_, end)| end)
    }

    /// Whether window `k` is a sparse VRAM window.
    pub fn is_sparse_window(&self, k: usize) -> bool {
        self.kinds.get(k).is_some_and(|w| matches!(w, WindowKind::Sparse))
    }

    /// Whether window `k` is a committed coherent window.
    pub fn is_committed_window(&self, k: usize) -> bool {
        self.kinds.get(k).is_some_and(|w| matches!(w, WindowKind::Committed(_)))
    }

    /// Whether this Uma has any sparse VRAM windows.
    pub fn has_sparse(&self) -> bool {
        self.kinds.iter().any(|w| matches!(w, WindowKind::Sparse))
    }

    /// Windows translated shaders address (`mem`, `mem1` …): highest active window + 1.
    pub fn shader_windows(&self) -> usize {
        self.kinds.iter().rposition(|w| !matches!(w, WindowKind::None)).map_or(0, |i| i + 1)
    }

    /// Whether `p` is in a sparse window.
    pub fn is_sparse(&self, p: usize) -> bool {
        self.window_of(p).is_some_and(|k| self.is_sparse_window(k))
    }

    /// Whether `p` is in a committed window.
    pub fn is_committed(&self, p: usize) -> bool {
        self.window_of(p).is_some_and(|k| self.is_committed_window(k))
    }

    /// Whether `[p, p + len)` lies in a committed coherent window – memory that is committed and
    /// read-write as a whole, so it needs no `VirtualQuery` (which walks a region to its end to
    /// size it: on a 4 GiB window ~40 ms a call, a retail game's DirectStorage requests crawled).
    pub fn in_committed_window(&self, p: usize, len: usize) -> bool {
        len > 0 && self.is_committed(p) && p.checked_add(len - 1).is_some_and(|e| self.window_of(e) == self.window_of(p))
    }

    /// The GPU could not open the committed windows as heaps (`OpenExistingHeapFromAddress`
    /// not implemented: D3DMetal): each has a buffer in video memory instead, a copy that
    /// `d3d12x::sparse` keeps in step like a sparse window's tiles.
    pub fn set_shadowed(&self) {
        self.shadowed.store(true, Ordering::Release);
    }

    pub fn shadowed(&self) -> bool {
        self.shadowed.load(Ordering::Acquire)
    }

    /// Whether the GPU works on a copy of the memory at `p` (a sparse window, or a committed
    /// one that is shadowed): what the GPU writes there the CPU sees only after a readback.
    pub fn is_gpu_copy(&self, p: usize) -> bool {
        self.is_sparse(p) || (self.shadowed() && self.is_committed(p))
    }

    /// Address space for a title reservation of `size` bytes in the sparse windows (64 KiB
    /// aligned, first fit; not committed). Prefers windows 1+ so window 0 stays uncluttered for
    /// small allocations, falling back to all of the title's sparse space (never `desc_range`).
    pub fn sparse_reserve(&self, size: usize) -> Option<usize> {
        if !self.has_sparse() {
            return None;
        }
        let size = (size.max(1) + GRAIN - 1) & !(GRAIN - 1);
        let mut g = self.sparse_free.lock().unwrap();
        let end = self.base + MAX_WINDOWS * WINDOW;
        let lo = self.title_sparse_start();
        if let Some(at) = take_sparse_in(&mut g, (self.base + WINDOW).max(lo), end, size, GRAIN, false) {
            return Some(at);
        }
        take_sparse_in(&mut g, lo, end, size, GRAIN, false)
    }

    /// Reserve an aligned range strictly inside sparse window `k` (window 0: 32-bit descriptor
    /// heaps, from `desc_range` first, then whatever of the window is free). Returns
    /// `(address, rounded_size)`.
    pub fn sparse_alloc_in(&self, k: usize, size: usize, align: usize) -> Option<(usize, usize)> {
        if !self.is_sparse_window(k) {
            return None;
        }
        let size = (size.max(1) + GRAIN - 1) & !(GRAIN - 1);
        let align = align.max(GRAIN).next_power_of_two();
        let (w_start, w_len) = self.window(k);
        let mut g = self.sparse_free.lock().unwrap();
        let desc = if k == 0 { self.desc_range() } else { None };
        if let Some((lo, hi)) = desc {
            if let Some(at) = take_sparse_in(&mut g, lo, hi, size, align, true) {
                return Some((at, size));
            }
        }
        let lo = desc.map_or(w_start, |(lo, _)| lo);
        take_sparse_in(&mut g, lo, w_start + w_len, size, align, true).map(|at| (at, size))
    }

    /// Reserve an aligned range in the sparse windows that never straddles a 4 GiB window
    /// boundary (when `size <= WINDOW`): window 0 first, then windows 1+, never `desc_range`.
    /// Returns `(address, rounded_size)`.
    pub fn sparse_alloc(&self, size: usize, align: usize) -> Option<(usize, usize)> {
        if !self.has_sparse() {
            return None;
        }
        let size = size.max(1).checked_next_multiple_of(GRAIN)?;
        let align = align.max(GRAIN).checked_next_power_of_two()?;
        let mut g = self.sparse_free.lock().unwrap();
        let end = self.base + MAX_WINDOWS * WINDOW;
        let lo = self.title_sparse_start();
        let above_0 = (self.base + WINDOW).max(lo);
        if size <= WINDOW {
            if self.is_sparse_window(0) {
                if let Some(at) = take_sparse_in(&mut g, lo, self.base + WINDOW, size, align, true) {
                    return Some((at, size));
                }
            }
            take_sparse_in(&mut g, above_0, end, size, align, true).map(|at| (at, size))
        } else {
            take_sparse_in(&mut g, above_0, end, size, align, false)
                .or_else(|| take_sparse_in(&mut g, lo, end, size, align, false))
                .map(|at| (at, size))
        }
    }

    /// The bytes of the sparse reservation starting at `p` (it is gone after this).
    pub fn sparse_release(&self, p: usize) -> Option<usize> {
        let mut g = self.sparse_free.lock().unwrap();
        let size = g.1.remove(&p)?;
        let (mut start, mut len) = (p, size);
        if let Some((&o, &l)) = g.0.range(..p).next_back() {
            if o + l == p {
                g.0.remove(&o);
                start = o;
                len += l;
            }
        }
        if let Some(l) = g.0.remove(&(p + size)) {
            len += l;
        }
        g.0.insert(start, len);
        Some(size)
    }

    /// The sparse reservation holding `p`: (start, bytes).
    pub fn sparse_reservation(&self, p: usize) -> Option<(usize, usize)> {
        let g = self.sparse_free.lock().unwrap();
        g.1.range(..=p).next_back().map(|(&a, &l)| (a, l)).filter(|&(a, l)| p < a + l)
    }

    /// Bytes currently reserved/allocated in sparse windows.
    pub fn sparse_used(&self) -> usize {
        self.sparse_free.lock().unwrap().1.values().sum()
    }

    /// `windows` committed windows of `size` bytes each.
    pub fn with_windows(windows: usize, size: usize) -> Option<Uma> {
        let size = ((size + GRAIN - 1) & !(GRAIN - 1)).clamp(GRAIN, MAX_SIZE);
        let windows = windows.clamp(1, MAX_WINDOWS);
        for slot in (4usize..512).step_by(MAX_WINDOWS) {
            let base = slot << 32;
            let mut got = Vec::new();
            for k in 0..windows {
                let want = base + k * WINDOW;
                // write-watched: textures the title keeps here are uploaded again after CPU writes
                let p = unsafe { VirtualAlloc(want as *const std::ffi::c_void, size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
                if p.is_null() {
                    break;
                }
                got.push(p);
            }
            if got.len() == windows {
                let mut inner = Inner::default();
                let mut kinds = [WindowKind::None; MAX_WINDOWS];
                let mut win_allocs = Vec::with_capacity(windows + 1);
                for k in 0..windows {
                    inner.free.insert(k * WINDOW, size);
                    kinds[k] = WindowKind::Committed(size);
                    win_allocs.push(got[k] as usize);
                }
                return Some(Uma {
                    base,
                    kinds,
                    win_allocs,
                    inner: Mutex::new(inner),
                    sparse_free: Mutex::new(Default::default()),
                    pool: Mutex::new((0, 0, Vec::new())),
                    shadowed: AtomicBool::new(false),
                    used_now: AtomicUsize::new(0),
                    used_most: AtomicUsize::new(0),
                    arena_full: AtomicU64::new(0),
                });
            }
            for p in got {
                unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            }
        }
        None
    }

    pub fn base(&self) -> usize {
        self.base
    }

    /// usable bytes across all committed windows
    pub fn size(&self) -> usize {
        self.kinds
            .iter()
            .map(|w| match *w {
                WindowKind::Committed(s) => s,
                _ => 0,
            })
            .sum()
    }

    /// number of committed windows
    pub fn windows(&self) -> usize {
        self.kinds.iter().filter(|w| matches!(w, WindowKind::Committed(_))).count()
    }

    /// (address, bytes) of window `k` (a sparse window: all 4 GiB)
    pub fn window(&self, k: usize) -> (usize, usize) {
        let len = match self.kinds.get(k).copied().unwrap_or(WindowKind::None) {
            WindowKind::Committed(s) => s,
            WindowKind::Sparse => WINDOW,
            WindowKind::None => 0,
        };
        (self.base + k * WINDOW, len)
    }

    /// Underlying write-watched `VirtualAlloc` regions `(base, size)` for `GetWriteWatch`:
    /// contiguous sparse windows belong to a single reservation, while each committed window
    /// is its own allocation.
    pub fn watch_regions(&self) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(MAX_WINDOWS);
        let mut k = 0;
        while k < MAX_WINDOWS {
            match self.kinds[k] {
                WindowKind::None => k += 1,
                WindowKind::Committed(s) => {
                    out.push((self.base + k * WINDOW, s));
                    k += 1;
                }
                WindowKind::Sparse => {
                    let start = self.base + k * WINDOW;
                    let mut len = 0usize;
                    while k < MAX_WINDOWS && matches!(self.kinds[k], WindowKind::Sparse) {
                        len += WINDOW;
                        k += 1;
                    }
                    out.push((start, len));
                }
            }
        }
        out
    }

    pub fn window_of(&self, p: usize) -> Option<usize> {
        let k = p.checked_sub(self.base)? / WINDOW;
        let (start, len) = self.window(k);
        (k < MAX_WINDOWS && len > 0 && p - start < len).then_some(k)
    }

    pub fn contains(&self, p: usize) -> bool {
        self.window_of(p).is_some()
    }

    /// Whether `p` is memory the title has here: a block handed out in a committed window, or
    /// one of its reservations in a sparse window. The windows' ranges are wide (4 GiB each) and
    /// a PC resource's GPU address can fall in one by number – that address is not the
    /// window's memory (Minecraft's dynamic vertex buffer, a PC upload buffer, was read from an
    /// empty sparse window: nothing drew).
    pub fn is_title_address(&self, p: usize) -> bool {
        if self.is_sparse(p) {
            return self.sparse_reservation(p).is_some();
        }
        if !self.is_committed(p) {
            return false;
        }
        let off = p - self.base;
        let g = self.inner.lock().unwrap();
        g.used.range(..=off).next_back().is_some_and(|(&o, &l)| off < o + l)
    }

    /// Zeroed block of `size` bytes aligned to `align` (at least 64 KiB), first fit (window 0
    /// first).
    #[track_caller]
    pub fn alloc(&self, size: usize, align: usize) -> Option<*mut u8> {
        self.alloc_where(size, align, None, true)
    }

    /// `alloc` for reserved address space: not zeroed (a large reservation is not touched –
    /// what the title commits or maps there it writes; never-used memory is zero anyway).
    #[track_caller]
    pub fn reserve(&self, size: usize, align: usize) -> Option<*mut u8> {
        self.alloc_where(size, align, None, false)
    }

    /// `alloc` inside window `k` (memory the console addresses with 32 bits, e.g. descriptor
    /// heaps: window 0).
    #[track_caller]
    pub fn alloc_in(&self, k: usize, size: usize, align: usize) -> Option<*mut u8> {
        self.alloc_where(size, align, Some(k), true)
    }

    /// `XCL_TRACE_MEM`: each committed-window allocation of 1 MB or more and the failed ones that
    /// `failure_traced` takes (the failures so far appended), with the XCL code that asked for it
    /// (what fills the window).
    #[track_caller]
    fn trace(&self, size: usize, got: Option<usize>, used: usize, failures: u64) {
        let at = std::panic::Location::caller();
        match got {
            Some(p) => crate::xlog_info!("UMA: {} KB at {p:#x} for {}:{} ({} MB used)", size >> 10, at.file(), at.line(), used >> 20),
            None => crate::xlog_info!("UMA: {} KB for {}:{} – no room ({} MB used) – {failures} failures so far", size >> 10, at.file(), at.line(), used >> 20),
        }
    }

    fn tracing() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("XCL_TRACE_MEM").is_some())
    }

    #[track_caller]
    fn alloc_where(&self, size: usize, align: usize, window: Option<usize>, zero: bool) -> Option<*mut u8> {
        let size = size.max(1).checked_next_multiple_of(GRAIN)?;
        let align = align.max(GRAIN).checked_next_power_of_two()?;
        let mut g = self.inner.lock().unwrap();
        let found = g.free.iter().filter(|(&o, _)| window.is_none_or(|k| o / WINDOW == k)).find_map(|(&o, &l)| {
            let at = self.base.checked_add(o)?.checked_next_multiple_of(align)? - self.base;
            (at.checked_add(size).is_some_and(|end| end <= o + l)).then_some((o, l, at))
        });
        let Some((start, len, at)) = found else {
            // (a full window refuses every per-draw block of every list: the first 16 failures, then
            // the 32nd, 64th, … – the trace sums the used map under `inner` and writes on the title's
            // binding threads)
            if Self::tracing() {
                let k = TRACED_FAILURES.fetch_add(1, Ordering::Relaxed) + 1;
                if failure_traced(k) {
                    let used = g.used.values().sum();
                    drop(g);
                    self.trace(size, None, used, k);
                }
            }
            return None;
        };
        g.free.remove(&start);
        if at > start {
            g.free.insert(start, at - start);
        }
        if at + size < start + len {
            g.free.insert(at + size, start + len - at - size);
        }
        g.used.insert(at, size);
        self.grew(size);
        let used = if Self::tracing() && size >= 1 << 20 { Some(g.used.values().sum()) } else { None };
        drop(g);
        let p = (self.base + at) as *mut u8;
        if let Some(used) = used {
            self.trace(size, Some(p as usize), used, 0);
        }
        if zero {
            unsafe { std::ptr::write_bytes(p, 0, size) };
        }
        Some(p)
    }

    /// Release a block from `alloc` (false: not one of ours).
    pub fn free(&self, p: usize) -> bool {
        if !self.is_committed(p) {
            return false;
        }
        {
            // a block of XCL's pool goes back to the pool
            let mut g = self.pool.lock().unwrap();
            if p >= g.0 && p < g.1 {
                g.2.push(p);
                return true;
            }
        }
        let mut g = self.inner.lock().unwrap();
        let off = p - self.base;
        let Some(orig) = g.used.remove(&off) else { return false };
        self.shrank(orig);
        let (mut start, mut len) = (off, orig);
        // merge with the free neighbours
        if let Some((&o, &l)) = g.free.range(..off).next_back() {
            if o + l == off {
                g.free.remove(&o);
                start = o;
                len += l;
            }
        }
        if let Some(l) = g.free.remove(&(off + orig)) {
            len += l;
        }
        g.free.insert(start, len);
        true
    }

    /// Bytes handed out.
    pub fn used(&self) -> usize {
        self.inner.lock().unwrap().used.values().sum()
    }
}

impl Drop for Uma {
    fn drop(&mut self) {
        for &p in &self.win_allocs {
            unsafe {
                VirtualFree(p as *mut std::ffi::c_void, 0, MEM_RELEASE);
            }
        }
    }
}

/// Small pieces of committed unified memory for XCL's own per-draw data (argument tables,
/// user SGPRs): a block of `ARENA_BLOCK` bytes cut into aligned pieces, a new block when one
/// is used up. `Uma::alloc` hands out whole 64 KiB grains – three of those per draw filled
/// 2 GB within seconds in a scene of thousands of draws (Minecraft's world), and the draws
/// that found no room were skipped (the world flickered). The blocks go to `blocks`; their
/// owner frees them when the GPU is done (a command allocator's reset) and starts a fresh
/// arena.
#[derive(Default)]
pub struct Arena {
    at: usize,
    end: usize,
}

/// block size of an `Arena`
pub const ARENA_BLOCK: usize = 4 * GRAIN;

impl Arena {
    /// `n` bytes at an `align`-aligned address in committed unified memory (not zeroed), or
    /// None when committed unified memory is full.
    pub fn take(&mut self, u: &Uma, n: usize, align: usize, blocks: &mut Vec<usize>) -> Option<*mut u8> {
        let align = align.max(16).next_power_of_two();
        let n = n.max(1);
        let at = (self.at + align - 1) & !(align - 1);
        if self.at != 0 && at + n <= self.end {
            self.at = at + n;
            return Some(at as *mut u8);
        }
        if n > ARENA_BLOCK / 2 {
            // a large piece: a block of its own (the current one stays in use)
            let Some(p) = u.alloc(n, align) else {
                u.refused();
                return None;
            };
            blocks.push(p as usize);
            return Some(p);
        }
        // XCL's pool first, then any free part of committed unified memory
        let p = match u.pool_block() {
            Some(p) => p,
            None => match u.alloc(ARENA_BLOCK, GRAIN) {
                Some(p) => p as usize,
                None => {
                    u.refused();
                    return None;
                }
            },
        };
        blocks.push(p);
        self.at = p + n;
        self.end = p + ARENA_BLOCK;
        Some(p as *mut u8)
    }
}

static GLOBAL: OnceLock<Option<Uma>> = OnceLock::new();

/// `XCL_TRACE_MEM`'s failed window allocations so far (`Uma::alloc_where`)
static TRACED_FAILURES: AtomicU64 = AtomicU64::new(0);

/// Whether the `k`-th failed window allocation (from 1) is traced: the first 16, then the 32nd, 64th,
/// … – a full window would otherwise write one line per refused per-draw block (one per draw or
/// dispatch of every list), at run 66's world rates thousands a second on the title's binding threads.
fn failure_traced(k: u64) -> bool {
    k <= 16 || k.is_power_of_two()
}

/// The title's graphics memory XCL places in the coherent window (`note_coherent_need`) is
/// known only once it asks for it, and the window is committed when it is made: its size is
/// what the title asked for in its last run (`<data>/cache/uma_coherent.txt`) and XCL's own
/// part (`own_part`: 256 MB on a Mac, 512 elsewhere), at most a window. `XCL_COHERENT_MB` chooses
/// it.
fn coherent_file() -> std::path::PathBuf {
    crate::state::data_dir().join("cache").join("uma_coherent.txt")
}

/// Bytes the coherent window is made with.
pub fn coherent_hint() -> usize {
    let env = std::env::var("XCL_COHERENT_MB").ok().and_then(|v| v.parse::<usize>().ok());
    let title = if env.is_some() { 0 } else { std::fs::read_to_string(coherent_file()).ok().and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(0) };
    let free = if env.is_none() && title > 0 { free_commit() } else { usize::MAX };
    let (bytes, short) = coherent_hint_for(env, title, free, own_part());
    if short {
        crate::xlog_warn!(
            "UMA: {} MB of commit free, under {} MB: the title's GPU heaps stay outside unified memory (a larger page file gives them the coherent window)",
            free >> 20,
            NEEDS_FOR_COHERENT_HEAPS >> 20
        );
    }
    bytes
}

/// `coherent_hint` of `XCL_COHERENT_MB` (`env_mb`), the title's need in its last run, the commit
/// free and XCL's part: (bytes, whether the title's heaps stay out for want of commit).
fn coherent_hint_for(env_mb: Option<usize>, title: usize, free_commit: usize, own: usize) -> (usize, bool) {
    if let Some(mb) = env_mb {
        return ((mb << 20).clamp(GRAIN, MAX_SIZE), false);
    }
    // only with the commit for all of it: the title's ~13 GB, video memory for its render targets
    // and textures (WDDM charges commit for each video-memory allocation too) and the window
    // itself – a retail game took ~18 GB; with less free it runs without (its GPU heaps outside
    // unified memory: no image) rather than taking the system's commit
    if title > 0 && free_commit < NEEDS_FOR_COHERENT_HEAPS {
        return (own, true);
    }
    ((title + own).min(MAX_SIZE), false)
}

/// Commit free before the title starts for its GPU heaps to go to the coherent window.
const NEEDS_FOR_COHERENT_HEAPS: usize = 17 << 30;

fn free_commit() -> usize {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return usize::MAX;
    }
    m.ullAvailPageFile as usize
}

/// The title has asked for `bytes` of graphics memory XCL places in the coherent window: the
/// next run makes the window that large (this one has the size it was made with).
pub fn note_coherent_need(bytes: usize) {
    static NOTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let before = std::fs::read_to_string(coherent_file()).ok().and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(0);
    if bytes > before && NOTED.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed) < bytes {
        let f = coherent_file();
        if let Some(d) = f.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(&f, bytes.to_string());
        crate::xlog_info!("UMA: the title's graphics memory for the coherent window: {} MB (a window of up to {} MB from the next run)", bytes >> 20, (bytes + own_part()).min(MAX_SIZE) >> 20);
    }
}

impl Uma {
    /// The committed coherent window (None: none).
    pub fn committed_window(&self) -> Option<usize> {
        (0..MAX_WINDOWS).find(|&k| self.is_committed_window(k))
    }
}

/// What the `coherent window:` line said last (`CoherentWatch::look`): the high-water and the
/// refused per-draw blocks then.
#[derive(Default)]
pub struct CoherentWatch {
    said: Option<(usize, u64)>,
}

impl CoherentWatch {
    /// The coherent window's line (xcl-activity, every 2 s), when it is due: at the first look with a
    /// window, then when its high-water rose 4 MiB or more since it was said, or when a per-draw block
    /// was refused since – about 10-40 lines a run. `own`: XCL's part (`own_part`).
    pub fn look(&mut self, u: &Uma, own: usize) -> Option<String> {
        let (now, most, full) = u.usage();
        if self.said.is_some_and(|(m, f)| most < m + (4 << 20) && full == f) {
            return None;
        }
        self.said = Some((most, full));
        let (pool, pool_free) = u.pool_usage();
        Some(coherent_line(now, most, u.size(), own, pool.saturating_sub(pool_free), pool, full))
    }
}

/// The line `CoherentWatch::look` says. The use counts XCL's per-draw pool whole from the start (64
/// MiB of a runtime window), as `bind`'s "coherent N/M MB" does: run 66's 139 MB is that figure.
fn coherent_line(now: usize, most: usize, size: usize, own: usize, pool_used: usize, pool: usize, full: u64) -> String {
    format!(
        "coherent window: {} MB in use (its per-draw pool counted whole), {} MB at most so far, of {} MB (XCL's own part {} MB, XCL_COHERENT_OWN_MB); XCL's per-draw pool {} of {} MB in use; {full} per-draw blocks found no room so far (each a draw or dispatch skipped, or the title's middleware's upload memory taken from the sparse windows instead)",
        now >> 20,
        most >> 20,
        size >> 20,
        own >> 20,
        pool_used >> 20,
        pool >> 20
    )
}

/// The title's graphics memory if it was made already (`get` makes it): for what only looks at it
/// (xcl-activity), so that the window is never made off the title's own first call.
pub fn made() -> Option<&'static Uma> {
    GLOBAL.get().and_then(Option::as_ref)
}

/// The title's graphics memory (created on first use; `XCL_UMA_MB`, default 2048).
pub fn get() -> Option<&'static Uma> {
    GLOBAL
        .get_or_init(|| {
            let mb = std::env::var("XCL_UMA_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2048);
            let coherent = coherent_hint();
            let u = Uma::for_runtime_with((mb << 20).max(coherent), coherent);
            match &u {
                Some(u) => {
                    let sparse_n = (0..MAX_WINDOWS).filter(|&k| u.is_sparse_window(k)).count();
                    crate::xlog_info!(
                        "UMA: {} sparse VRAM window(s) ({} GiB VA) + {} MB coherent window at {:#x}",
                        sparse_n,
                        sparse_n * 4,
                        u.size() >> 20,
                        u.base()
                    );
                }
                None => crate::xlog_warn!("UMA: could not reserve {mb} MB at a 4 GiB-aligned address – plain allocations"),
            }
            u
        })
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Arena blocks come from XCL's pool while the title holds the rest of window 0, and go
    /// back to it when freed.
    #[test]
    fn arena_blocks_come_from_the_pool_when_the_title_took_the_rest() {
        let u = Uma::with_windows(1, 8 << 20).unwrap();
        u.reserve_pool(4 * ARENA_BLOCK);
        // the pool is the window's end: the title's first allocation is still its start
        assert_eq!(u.pool.lock().unwrap().1, u.base() + (8 << 20));
        assert_eq!(u.alloc(GRAIN, GRAIN).map(|p| p as usize), Some(u.base()));
        // the title takes everything else
        let mut title = Vec::new();
        while let Some(p) = u.alloc(GRAIN, GRAIN) {
            title.push(p as usize);
        }
        assert!(u.alloc_in(0, ARENA_BLOCK, GRAIN).is_none());
        let (mut a, mut blocks) = (Arena::default(), Vec::new());
        for _ in 0..4 * (ARENA_BLOCK / 256) {
            a.take(&u, 200, 256, &mut blocks).expect("a piece from the pool");
        }
        assert_eq!(blocks.len(), 4);
        assert!(a.take(&u, 200, 256, &mut blocks).is_none(), "pool used up, the rest is the title's");
        for b in blocks.drain(..) {
            assert!(u.free(b));
        }
        let mut a = Arena::default();
        assert!(a.take(&u, 200, 256, &mut blocks).is_some(), "freed blocks are back in the pool");
    }

    /// Many small pieces share a block (aligned, disjoint); a large one gets its own.
    #[test]
    fn arena_cuts_blocks_into_aligned_pieces() {
        let u = Uma::with_windows(1, 4 << 20).unwrap();
        let (mut a, mut blocks) = (Arena::default(), Vec::new());
        let mut got = Vec::new();
        for k in 0..1000usize {
            let n = 16 + (k % 7) * 40;
            let p = a.take(&u, n, 256, &mut blocks).unwrap() as usize;
            assert_eq!(p % 256, 0);
            assert_eq!(u.window_of(p), Some(0));
            got.push((p, n));
        }
        got.sort_unstable();
        assert!(got.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "pieces overlap");
        // 1000 pieces of at most 256 aligned bytes: 1000 · 256 B = 4 blocks, not 1000 grains
        assert_eq!(blocks.len(), (1000 * 256usize).div_ceil(ARENA_BLOCK));
        let big = a.take(&u, ARENA_BLOCK, 256, &mut blocks).unwrap() as usize;
        assert_eq!(blocks.last(), Some(&big));
        for b in blocks {
            assert!(u.free(b));
        }
        assert_eq!(u.used(), 0);
    }

    #[test]
    fn windows_are_4_gib_apart_and_allocations_stay_inside() {
        let u = Uma::with_windows(2, 4 << 20).unwrap();
        assert_eq!(u.base() % (MAX_WINDOWS * WINDOW), 0, "16 GiB alignment");
        assert_eq!((u.windows(), u.size()), (2, 8 << 20));
        let a = u.alloc(3 << 20, 0).unwrap() as usize;
        let b = u.alloc(3 << 20, 0).unwrap() as usize; // no room left in window 0
        assert_eq!(u.window_of(a), Some(0));
        assert_eq!(u.window_of(b), Some(1));
        assert_eq!(b, u.base() + WINDOW);
        assert_eq!((b >> 32) & 3, 1, "window from the high address bits");
        assert!(u.alloc_in(0, 2 << 20, 0).is_none(), "window 0 full");
        assert!(u.alloc(2 << 20, 0).is_none());
        unsafe { *(b as *mut u32) = 7 };
        assert!(u.free(a) && u.free(b));
        assert!(!u.contains(u.base() + (4 << 20)) && !u.contains(u.base() + 2 * WINDOW));
    }

    #[test]
    fn alloc_free_coalesce() {
        // without XCL's arena pool (`Uma::new` takes it at the start of window 0)
        let u = Uma::with_windows(1, 16 << 20).unwrap();
        assert_eq!(u.base() & 0xFFFF_FFFF, 0, "4 GiB alignment");
        let a = u.alloc(100, 0).unwrap() as usize;
        let b = u.alloc(0x2_0000, 0).unwrap() as usize;
        let c = u.alloc(0x1_0000, 0x10_0000).unwrap() as usize;
        assert_eq!(a, u.base());
        assert_eq!(b, u.base() + GRAIN);
        assert_eq!(c % 0x10_0000, 0, "alignment");
        assert_eq!(u.used(), 4 * GRAIN);
        unsafe { *(b as *mut u32) = 0xDEAD };
        assert!(u.free(b) && !u.free(b) && !u.free(12345));
        assert!(u.free(a));
        // a + b coalesced: a 3-grain block fits at the base again, zeroed
        let d = u.alloc(3 * GRAIN, 0).unwrap() as usize;
        assert_eq!(d, u.base());
        assert_eq!(unsafe { *((d + GRAIN) as *const u32) }, 0);
        assert!(u.free(c) && u.free(d));
        assert_eq!(u.used(), 0);
        // everything merged back into one range
        assert!(u.alloc(16 << 20, 0).is_some());
    }

    /// Only handed-out blocks are the title's memory: an address in a window's range that is
    /// not one (a PC GPU address by number) is not.
    #[test]
    fn title_addresses_are_blocks_handed_out() {
        let u = Uma::new(16 << 20).unwrap();
        let a = u.alloc(0x2_0000, 0).unwrap() as usize;
        assert!(u.is_title_address(a) && u.is_title_address(a + 0x1_FFFF));
        assert!(!u.is_title_address(a + 0x2_0000) && !u.is_title_address(u.base() + (8 << 20)));
        assert!(!u.is_title_address(u.base() - 1) && !u.is_title_address(u.base() + (32 << 20)));
        assert!(u.free(a));
        assert!(!u.is_title_address(a));
    }

    /// XDefiant's first reservation is 8 GiB + 4 MiB, more than windows 1..2 hold: it has to go
    /// across window 0 without taking the room its 32-bit descriptor heaps need there.
    #[test]
    fn a_reservation_larger_than_windows_1_and_2_leaves_window_0_room_for_descriptor_heaps() {
        let u = Uma::for_runtime(16 << 20).unwrap();
        let big = 0x2_0041_0000;
        let r = u.sparse_reserve(big).unwrap();
        let heap = 442_368 * 32;
        let (d, ld) = u.sparse_alloc_in(0, heap, 256).expect("a descriptor heap in window 0");
        assert_eq!(u.window_of(d), Some(0));
        assert!(d + ld <= r || d >= r + big, "the heap is not inside the title's reservation");
        assert_ne!(d, u.base(), "no descriptor table at console address 0");
        let (x, _) = u.sparse_alloc(0x2_0000, 0).expect("the title's graphics memory after its reservation");
        assert!(x >= r + big || x + 0x2_0000 <= r);
        assert_eq!(u.sparse_release(x), Some(0x2_0000));
        assert_eq!(u.sparse_release(d), Some(ld));
        assert_eq!(u.sparse_release(r), Some(big));
        assert_eq!(u.sparse_used(), 0);
    }

    #[test]
    fn runtime_layout_places_sparse_in_0_to_2_and_committed_in_3() {
        let u = Uma::for_runtime(16 << 20).unwrap();
        assert_eq!(u.base() % (MAX_WINDOWS * WINDOW), 0);
        assert_eq!(u.shader_windows(), 4);
        assert_eq!(u.windows(), 1);
        assert!(u.is_sparse_window(0) && u.is_sparse_window(1) && u.is_sparse_window(2));
        assert!(u.is_committed_window(3));

        // Committed allocations land in window 3
        let c = u.alloc(0x2_0000, 0).unwrap() as usize;
        assert_eq!(u.window_of(c), Some(3));
        assert!(u.is_committed(c) && !u.is_sparse(c) && u.is_title_address(c));
        assert!(u.free(c));

        // First sparse_alloc lands in window 0, after the descriptor range
        let (a, la) = u.sparse_alloc(0x2_0000, 0).unwrap();
        assert_eq!(a, u.base() + GRAIN + DESC_HEADROOM);
        assert_eq!(la, 0x2_0000);
        assert_eq!(u.window_of(a), Some(0));
        assert!(u.is_sparse(a) && u.is_title_address(a));

        // sparse_alloc_in(0, ...) stays inside window 0
        let (d, ld) = u.sparse_alloc_in(0, 4096, 256).unwrap();
        assert_eq!(u.window_of(d), Some(0));
        assert_eq!(ld, GRAIN);

        // Large sparse_reserve prefers window 1+
        let r = u.sparse_reserve(256 << 20).unwrap();
        assert_eq!(u.window_of(r), Some(1));

        // Release and coalesce
        assert_eq!(u.sparse_release(a), Some(la));
        assert_eq!(u.sparse_release(d), Some(ld));
        assert_eq!(u.sparse_release(r), Some(256 << 20));
        assert_eq!(u.sparse_used(), 0);
        assert!(!u.is_title_address(a));

        // Allocations <= 4 GiB never straddle a window boundary, and DESC_HEADROOM is preserved
        let fill_w0 = WINDOW - DESC_HEADROOM - GRAIN;
        let (x, _) = u.sparse_alloc(fill_w0, GRAIN).unwrap();
        assert_eq!(x, u.base() + GRAIN + DESC_HEADROOM);
        let (y, _) = u.sparse_alloc(GRAIN, GRAIN).unwrap();
        assert_eq!(u.window_of(y), Some(1), "overflows to window 1 before touching window 0 descriptor headroom");
        let (desc, _) = u.sparse_alloc_in(0, GRAIN, GRAIN).unwrap();
        assert_eq!(u.window_of(desc), Some(0), "descriptor headroom in window 0 remains available");
        assert_eq!(u.sparse_release(x), Some(fill_w0));
        assert_eq!(u.sparse_release(y), Some(GRAIN));
        assert_eq!(u.sparse_release(desc), Some(GRAIN));
        assert_eq!(u.sparse_used(), 0);
        // Contiguous sparse windows 0..2 are reported as one OS watch region; window 3 as another.
        assert_eq!(u.watch_regions(), vec![(u.base(), 3 * WINDOW), (u.base() + 3 * WINDOW, 16 << 20)]);
    }

    /// XCL's own part of the coherent window (`own_part_for`): 256 MiB on a Mac (its copy in video
    /// memory, wired while the GPU works), 512 elsewhere as before 0023.2; `XCL_COHERENT_OWN_MB` a
    /// number of MiB raised to 64 and at most 4095 (`512`: a Mac's window before 0023.2), not a
    /// number the default. This process's part as it was read.
    #[test]
    fn xcls_part_of_the_coherent_window_is_256_mb_on_a_mac_and_512_elsewhere() {
        let mib = 1usize << 20;
        assert_eq!(own_part_for(true, None), 256 * mib);
        assert_eq!(own_part_for(false, None), 512 * mib, "off a Mac: as before 0023.2");
        assert_eq!(own_part_for(true, Some("512")), 512 * mib, "the switch: a Mac's window before 0023.2");
        assert_eq!(own_part_for(true, Some(" 384 ")), 384 * mib);
        assert_eq!(own_part_for(true, Some("x")), 256 * mib);
        assert_eq!(own_part_for(false, Some("")), 512 * mib);
        assert_eq!(own_part_for(true, Some("16")), 64 * mib, "raised to 64");
        assert_eq!(own_part_for(true, Some("0")), 64 * mib);
        assert_eq!(own_part_for(false, Some("9000")), 4095 * mib, "at most 4095");
        let env = std::env::var("XCL_COHERENT_OWN_MB").ok();
        assert_eq!(own_part(), own_part_for(crate::util::mac_host(), env.as_deref()), "this process's part");
    }

    /// The window is the title's need and XCL's part (`coherent_hint_for`), never less than XCL's
    /// part unless the whole layout is (`committed_for`): on a Mac XCL's 256 MB and the title's need
    /// (run 66's window: 256 MB, none of the title's heaps there), 512 off a Mac; XCL_COHERENT_MB the
    /// whole window, XCL's part its floor (on a Mac 256-511 now give that size; before 0023.2 512);
    /// the title's heaps out for want of commit: XCL's part alone, with a warning.
    #[test]
    fn the_coherent_window_is_the_titles_need_plus_xcls_part_and_never_less() {
        let mib = 1usize << 20;
        let (mac, pc) = (own_part_for(true, None), own_part_for(false, None));
        let plenty = usize::MAX;
        assert_eq!(coherent_hint_for(None, 0, plenty, mac), (256 * mib, false));
        assert_eq!(coherent_hint_for(None, 0, plenty, pc), (512 * mib, false));
        assert_eq!(coherent_hint_for(None, 100 * mib, plenty, mac), (356 * mib, false), "the title's need and XCL's part");
        assert_eq!(coherent_hint_for(None, 100 * mib, NEEDS_FOR_COHERENT_HEAPS - 1, mac), (256 * mib, true), "commit short: XCL's part alone");
        assert_eq!(coherent_hint_for(None, 4 << 30, plenty, mac), (MAX_SIZE, false), "at most a window");
        assert_eq!(coherent_hint_for(Some(128), 100 * mib, 0, mac), (128 * mib, false), "XCL_COHERENT_MB: its size, the file and the commit not asked");
        assert_eq!(coherent_hint_for(Some(1024), 0, plenty, mac), (1024 * mib, false));
        // the committed window of the runtime layout (`get`: XCL_UMA_MB or more, the hint)
        let uma = 2048 * mib;
        assert_eq!(committed_for(uma, 256 * mib, mac), 256 * mib, "a Mac: 256 MB (run 66: 512)");
        assert_eq!(committed_for(uma, 512 * mib, pc), 512 * mib, "off a Mac: as before 0023.2");
        assert_eq!(committed_for(uma, 128 * mib, mac), 256 * mib, "XCL_COHERENT_MB=128: XCL's part is its floor");
        assert_eq!(committed_for(uma, 300 * mib, mac), 300 * mib, "XCL_COHERENT_MB=300 on a Mac: 300 (before 0023.2: 512)");
        assert_eq!(committed_for(uma, 128 * mib, pc), 512 * mib);
        assert_eq!(committed_for(uma, 1024 * mib, mac), 1024 * mib);
        assert_eq!(committed_for(16 * mib, 256 * mib, mac), 16 * mib, "a smaller layout: all of it");
        assert_eq!(committed_for(8 << 30, 8 << 30, mac), MAX_SIZE, "at most a window");
        assert_eq!(committed_for(uma, 100 * mib + 1, 64 * mib), 100 * mib + GRAIN, "whole grains");
        // the runtime layout as `get` makes it: XCL's part of this host (256 MiB on a Mac – this test
        // process under the bottle's Wine –, 512 elsewhere), the title's need on top of it, and an
        // XCL_COHERENT_MB below it raised to it
        let own = own_part();
        for (coherent, want, what) in [(own, own, "XCL's part alone"), (64 * mib, own, "XCL_COHERENT_MB=64: XCL's part is its floor"), (own + 32 * mib, own + 32 * mib, "a title's need of 32 MiB on top")] {
            let u = Uma::for_runtime_with(uma, coherent).unwrap();
            assert_eq!((u.size(), u.committed_window()), (want, Some(3)), "{what}");
            // (XCL's pool: 64 MiB, a quarter of a window under 256 MiB)
            let pool = POOL.min(want / 4) / ARENA_BLOCK * ARENA_BLOCK;
            assert_eq!(u.pool_usage(), (pool, pool), "{what}: XCL's pool in it, all free");
        }
    }

    /// A window's use now, its high-water and the per-draw blocks refused (`Uma::usage`): a runtime
    /// window of its own of 4 MiB (pool 1 MiB, counted from the start); allocations and frees move
    /// the use, the high-water stays; `Arena::take` until it finds no room counts each refusal, for a
    /// block and for a large piece.
    #[test]
    fn the_windows_high_water_and_refused_blocks_are_counted() {
        let mib = 1usize << 20;
        let u = Uma::for_runtime(4 * mib).unwrap();
        assert_eq!((u.size(), u.pool_usage()), (4 * mib, (mib, mib)), "4 MiB, a pool of a quarter of it, all free");
        assert_eq!(u.usage(), (mib, mib, 0), "the pool counted whole from the start");
        let a = u.alloc(mib, 0).unwrap() as usize;
        assert_eq!(u.usage(), (2 * mib, 2 * mib, 0));
        assert!(u.free(a));
        assert_eq!(u.usage(), (mib, 2 * mib, 0), "a free lowers the use, the high-water stays");
        let b = u.alloc(2 * mib, 0).unwrap() as usize;
        assert_eq!(u.usage(), (3 * mib, 3 * mib, 0));
        assert_eq!(u.usage().0, u.used(), "the use is `used`");
        // per-draw blocks: the pool's 4, the window's last 1 MiB in 4 more, then no room
        let mut blocks = Vec::new();
        let mut taken = 0;
        while Arena::default().take(&u, 64, 16, &mut blocks).is_some() {
            taken += 1;
        }
        assert_eq!((taken, u.usage().2), (8, 1), "8 blocks, then one refused");
        assert_eq!(u.pool_usage(), (mib, 0), "the pool all in use");
        assert!(Arena::default().take(&u, 64, 16, &mut blocks).is_none());
        assert!(Arena::default().take(&u, ARENA_BLOCK, 256, &mut blocks).is_none(), "a large piece with no room");
        assert_eq!(u.usage().2, 3, "each refusal counted");
        assert_eq!(u.usage().1, 4 * mib, "the high-water: the whole window");
        for p in blocks {
            assert!(u.free(p));
        }
        assert!(u.free(b));
        assert_eq!(u.usage(), (mib, 4 * mib, 3), "the pool's blocks back in it, the rest freed");
        assert_eq!(u.pool_usage(), (mib, mib));
    }

    /// The `coherent window:` line (`CoherentWatch::look`): said at the first look, then only when
    /// the high-water rose 4 MiB or more since it was said or a per-draw block was refused since; its
    /// text with the window's use, high-water, size, XCL's part and the pool.
    #[test]
    fn the_coherent_window_line_is_said_when_its_high_water_rose_or_a_block_was_refused() {
        let mib = 1usize << 20;
        let u = Uma::with_windows(1, 16 * mib).unwrap();
        u.reserve_pool(4 * ARENA_BLOCK);
        let mut w = CoherentWatch::default();
        assert_eq!(
            w.look(&u, 256 * mib).as_deref(),
            Some("coherent window: 1 MB in use (its per-draw pool counted whole), 1 MB at most so far, of 16 MB (XCL's own part 256 MB, XCL_COHERENT_OWN_MB); XCL's per-draw pool 0 of 1 MB in use; 0 per-draw blocks found no room so far (each a draw or dispatch skipped, or the title's middleware's upload memory taken from the sparse windows instead)")
        );
        assert_eq!(w.look(&u, 256 * mib), None, "nothing moved");
        assert_eq!(
            coherent_line(3 * mib, 5 * mib, 16 * mib, 256 * mib, mib, 2 * mib, 7),
            "coherent window: 3 MB in use (its per-draw pool counted whole), 5 MB at most so far, of 16 MB (XCL's own part 256 MB, XCL_COHERENT_OWN_MB); XCL's per-draw pool 1 of 2 MB in use; 7 per-draw blocks found no room so far (each a draw or dispatch skipped, or the title's middleware's upload memory taken from the sparse windows instead)",
            "each field in its place"
        );
        let a = u.alloc(3 * mib, 0).unwrap() as usize;
        assert_eq!(w.look(&u, 256 * mib), None, "3 MiB higher: not yet");
        let b = u.alloc(mib, 0).unwrap() as usize;
        assert!(w.look(&u, 256 * mib).is_some_and(|l| l.starts_with("coherent window: 5 MB in use (its per-draw pool counted whole), 5 MB at most so far, of 16 MB")), "4 MiB higher");
        assert!(u.free(a) && u.free(b));
        assert_eq!(w.look(&u, 256 * mib), None, "lower: nothing");
        // the pool used up and the rest of the window taken: a refused block
        let mut blocks = Vec::new();
        while let Some(p) = u.alloc(GRAIN, GRAIN) {
            blocks.push(p as usize);
        }
        let mut arena = Vec::new();
        while Arena::default().take(&u, 64, 16, &mut arena).is_some() {}
        let l = w.look(&u, 256 * mib).expect("a refused block, and the window full");
        assert!(l.contains("16 MB at most so far, of 16 MB") && l.contains("XCL's per-draw pool 1 of 1 MB in use; 1 per-draw blocks found no room so far"), "{l}");
        assert_eq!(w.look(&u, 256 * mib), None);
        assert!(Arena::default().take(&u, 64, 16, &mut arena).is_none());
        assert!(w.look(&u, 256 * mib).is_some_and(|l| l.contains("; 2 per-draw blocks found no room so far")), "refused again");
        for p in blocks.into_iter().chain(arena) {
            assert!(u.free(p));
        }
    }

    /// C-F4: with XCL_TRACE_MEM a failed window allocation is traced for the first 16, then the 32nd,
    /// 64th, … – not one line per refused per-draw block of a full window.
    #[test]
    fn failed_window_allocations_are_traced_at_a_bounded_rate() {
        let traced: Vec<u64> = (1..=600).filter(|&k| failure_traced(k)).collect();
        assert_eq!(traced, (1..=16).chain([32, 64, 128, 256, 512]).collect::<Vec<_>>());
        assert!(failure_traced(1 << 40) && !failure_traced((1 << 40) + 1));
        assert!(!failure_traced(17) && !failure_traced(31) && !failure_traced(33));
    }

    /// C-F4's wiring and text (step Fm's open issue: no test set XCL_TRACE_MEM): with it (a process of
    /// its own, `EXTRA_ENV=XCL_TRACE_MEM=1`) a window allocation that finds no room is traced at the
    /// failures `failure_traced` takes – the first 16, then the 32nd, 64th, … –, each line HEAD's
    /// with " – {k} failures so far" appended; without it none is said and none counted. On a unified
    /// memory of the test's own (one 16 MiB window, no arena pool): 40 refusals on this thread, its
    /// lines (`log::kept`), the count from where it stood – the exact lines when no other thread
    /// counted meanwhile (in a process of its own, always so).
    #[test]
    fn failed_window_allocations_are_traced_with_their_count_only_with_xcl_trace_mem() {
        let u = Uma::with_windows(1, 16 << 20).unwrap();
        let k0 = TRACED_FAILURES.load(Ordering::Relaxed);
        let kept = crate::log::kept::keep();
        for _ in 0..40 {
            assert!(u.alloc(32 << 20, 0).is_none(), "no room");
        }
        let lines: Vec<String> = kept.take().into_iter().filter(|l| l.starts_with("UMA: ")).collect();
        drop(kept);
        let k1 = TRACED_FAILURES.load(Ordering::Relaxed);
        if !Uma::tracing() {
            assert!(lines.is_empty(), "{lines:#?}");
            assert_eq!(k1, k0, "not counted without XCL_TRACE_MEM");
            return;
        }
        let ks: Vec<u64> = lines
            .iter()
            .map(|l| {
                assert!(l.starts_with("UMA: 32768 KB for ") && l.contains("uma.rs:") && l.contains(" – no room (0 MB used) – "), "HEAD's line, the count after it: {l}");
                l.strip_suffix(" failures so far").and_then(|s| s.rsplit(' ').next()).and_then(|k| k.parse().ok()).unwrap_or_else(|| panic!("the count at the end: {l}"))
            })
            .collect();
        assert!(ks.iter().all(|&k| k0 < k && k <= k1 && failure_traced(k)), "{ks:?} in {k0}..={k1}");
        if k1 - k0 == 40 {
            assert_eq!(ks, (k0 + 1..=k0 + 40).filter(|&k| failure_traced(k)).collect::<Vec<_>>(), "each traced failure said once, in order");
        }
    }
}
