//! Title memory outside unified memory: what XCL counts of it (diagnostics – nothing here
//! changes what the GPU is given).
//!
//! Translated programs reach title memory through unified memory only (`gpu::uma`'s windows):
//! a view of memory outside them gets an empty descriptor, an ExecuteIndirect reads its
//! arguments from a PC resource no translated program writes, a buffer the title places there
//! gets a PC resource of its own (`device_x::create_placed_resource_x`), and a buffer V# the title
//! writes into a heap itself reads 0 there – below 4 GiB, window 0's bytes – and writes nowhere.
//! Counted here, for the `GPU work so far` line: the empty views by kind (`note_empty_view`), views
//! by address of buffers outside the windows and of textures XCL could not make
//! (`note_view_by_address`, `note_no_texture`), buffer V#s found new in the heaps at a submit
//! (`HeapVs`); for the `[indirect]` lines, where an ExecuteIndirect's arguments are in title memory
//! (`args_at`); every 30 s, the buffers the title placed outside the windows (`note_placed`,
//! `census_line`). The tables – the pages views and V#s name, the census, kernelx's record of
//! GPU-visible title memory outside the windows (`kernelx::plain_gpu_at`) – and the heap V# counts
//! are kept with `XCL_ACTIVITY` only (`XCL_OUTSIDE_CENSUS=0`: not even then); the other counts
//! are atomics.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

// ---- the switch -------------------------------------------------------------------------------

/// The tables are kept: `XCL_ACTIVITY` set and `XCL_OUTSIDE_CENSUS` not `0`.
fn census_on(activity: bool, census: Option<&str>) -> bool {
    activity && census.map_or(true, |v| v.trim() != "0")
}

/// Whether the tables are kept (read once; `host_main` reads it before the title runs – kernelx
/// asks from inside the title's VirtualAlloc, where reading the environment would change the
/// title's last error).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ON.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| census_on(std::env::var_os("XCL_ACTIVITY").is_some(), std::env::var("XCL_OUTSIDE_CENSUS").ok().as_deref()))
}

// ---- views given an empty descriptor -----------------------------------------------------------

/// A view given an empty descriptor (its index in the counts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EmptyView {
    /// a buffer SRV of a buffer outside unified memory (no view mirror)
    BufferSrv = 0,
    /// a buffer UAV of one
    BufferUav = 1,
    /// a CBV of memory outside unified memory
    Cbv = 2,
    /// an SRV of a shape XCL cannot describe (`real::view_shape`: a NULL desc of a buffer, a
    /// dimension it does not know)
    SrvShape = 3,
    /// a UAV of one
    UavShape = 4,
}

/// views given an empty descriptor: all of them, by `EmptyView`
static EMPTY: AtomicU64 = AtomicU64::new(0);
static KINDS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// buffer views and CBVs of no title address (a committed PC buffer, a null CBV)
static NO_ADDRESS: AtomicU64 = AtomicU64::new(0);
/// shapeless views of buffers, those of them whose buffer is in unified memory
static SHAPELESS_BUFFERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// views by address (#70 / #71): of buffers outside unified memory, those below 4 GiB, of
/// textures XCL could not make
static BY_ADDRESS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// buffer V#s found new in the heaps at a submit outside unified memory, those below 4 GiB
/// (with `on`)
static HEAP_VS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// 64 KiB pages of title memory (with `on`).
#[derive(Default)]
struct Pages {
    set: HashSet<u64>,
    /// pages were left out: the table is full
    full: bool,
}

/// pages a table keeps (4 GiB of title memory), pages of one view (256 MiB)
const PAGES_MAX: usize = 1 << 16;
const VIEW_PAGES_MAX: u64 = 1 << 12;

/// the pages empty views name; the pages buffer V#s new in the heaps have their bases on
static PAGES: Mutex<Option<Pages>> = Mutex::new(None);
static HEAP_PAGES: Mutex<Option<Pages>> = Mutex::new(None);

impl Pages {
    /// Page `p` (false: the table is full and does not hold it).
    fn add_page(&mut self, p: u64) -> bool {
        if self.set.len() >= PAGES_MAX && !self.set.contains(&p) {
            self.full = true;
            return false;
        }
        self.set.insert(p);
        true
    }

    /// The pages of `[va, va + bytes)` – its first `VIEW_PAGES_MAX` (no bytes: the first).
    fn add(&mut self, va: usize, bytes: u64) {
        let first = va as u64 >> 16;
        let last = (va as u64).saturating_add(bytes.max(1) - 1) >> 16;
        for p in first..=last.min(first + VIEW_PAGES_MAX - 1) {
            if !self.add_page(p) {
                return;
            }
        }
    }
}

/// A view given an empty descriptor (`real::buffer_view`, `real::cbv_view`,
/// `real::shape_or_count`): its kind; a buffer view's or CBV's title memory (None: no title
/// address); a shapeless view's resource when it is a buffer: whether that buffer is in unified
/// memory (None: not a buffer).
pub(super) fn note_empty_view(kind: EmptyView, at: Option<(usize, u64)>, buffer: Option<bool>) {
    if EMPTY.fetch_add(1, Ordering::Relaxed) == 0 {
        // (`real::note_buffer_view`'s line, word for word: LOG:467)
        crate::xlog_warn!("buffer view in the console heap: the buffer is not in UMA – the shader gets an empty V# (num_records 0)");
    }
    KINDS[kind as usize].fetch_add(1, Ordering::Relaxed);
    match kind {
        EmptyView::SrvShape | EmptyView::UavShape => {
            if let Some(in_uma) = buffer {
                SHAPELESS_BUFFERS[0].fetch_add(1, Ordering::Relaxed);
                if in_uma {
                    SHAPELESS_BUFFERS[1].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        _ => match at {
            Some((va, bytes)) if va != 0 => {
                if on() {
                    PAGES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Pages::default).add(va, bytes);
                }
            }
            _ => {
                NO_ADDRESS.fetch_add(1, Ordering::Relaxed);
            }
        },
    }
    #[cfg(test)]
    NOTED.with(|n| n.borrow_mut().push(Noted::Empty(kind, at, buffer)));
}

/// A buffer view by address (`real::buffer_words_at`) of the buffer at `va`, its V# at `base`:
/// counted when that is outside unified memory (a null view – `va` 0 – is not).
pub(super) fn note_view_by_address(va: u64, base: u64) {
    if va == 0 || crate::gpu::uma::get().is_some_and(|u| u.contains(base as usize)) {
        return;
    }
    BY_ADDRESS[0].fetch_add(1, Ordering::Relaxed);
    if base < 1 << 32 {
        BY_ADDRESS[1].fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(test)]
    NOTED.with(|n| n.borrow_mut().push(Noted::ByAddress(base)));
}

/// A texture view by address (#70 / #71) whose texture XCL could not make (`real::resource_at`
/// gave none): its slot gets an empty descriptor.
pub(super) fn note_no_texture() {
    BY_ADDRESS[2].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    NOTED.with(|n| n.borrow_mut().push(Noted::NoTexture));
}

/// Views given an empty descriptor so far (`real::outside_uma_views`).
pub(super) fn empty_views() -> u64 {
    EMPTY.load(Ordering::Relaxed)
}

// ---- buffer V#s found new in the descriptor heaps ----------------------------------------------

/// pages one submit notes at most (more are counted only)
const HEAP_PAGES_PER_SUBMIT: usize = 4096;

/// Buffer V#s found new in the descriptor heaps at a submit (`console_heap::resync_title_writes`:
/// slots whose words changed since the last – the title's own writes and copies, and XCL's views
/// by address, whose slots `console_heap::write` fills without telling the resync) whose base is
/// outside unified memory: counted, and the 64 KiB pages of their bases noted once the heaps'
/// locks are let go (`flush`). With `on` only; a changed slot is counted once, whoever wrote it.
pub(super) struct HeapVs {
    on: bool,
    uma: Option<&'static crate::gpu::uma::Uma>,
    n: u64,
    low: u64,
    pages: Vec<u64>,
}

impl HeapVs {
    pub(super) fn new() -> HeapVs {
        HeapVs { on: on(), uma: crate::gpu::uma::get(), n: 0, low: 0, pages: Vec::new() }
    }

    /// A slot found changed: its 8 words.
    pub(super) fn look(&mut self, w: &[u32]) {
        // a buffer V# (images: 8 and up in word 3's top bits), not a null one, outside the windows –
        // and not XCL's BVH SRSRC (`desc::bvh_words`: word 3 is 0 on purpose, word 2 all ones, its
        // base in 256-byte units – not a buffer V#: read as one, an acceleration structure in
        // unified memory would count as a V# outside it below 4 GiB)
        if w[3] >> 28 >= 8 || (w[3] == 0 && w[2] == u32::MAX) {
            return;
        }
        let base = w[0] as u64 | ((w[1] & 0xFFFF) as u64) << 32;
        if base == 0 || self.uma.is_some_and(|u| u.contains(base as usize)) {
            return;
        }
        #[cfg(test)]
        {
            let mut g = TEST_SEEN.lock().unwrap_or_else(|e| e.into_inner());
            *g.get_or_insert_with(HashMap::new).entry(base).or_default() += 1;
        }
        if !self.on {
            return;
        }
        self.n += 1;
        if base < 1 << 32 {
            self.low += 1;
        }
        if self.pages.len() < HEAP_PAGES_PER_SUBMIT {
            self.pages.push(base >> 16);
        }
    }

    /// The counts, and the pages noted (after the heaps' locks: a leaf lock of its own).
    pub(super) fn flush(mut self) {
        if self.n == 0 {
            return;
        }
        HEAP_VS[0].fetch_add(self.n, Ordering::Relaxed);
        HEAP_VS[1].fetch_add(self.low, Ordering::Relaxed);
        self.pages.sort_unstable();
        self.pages.dedup();
        let mut g = HEAP_PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let t = g.get_or_insert_with(Pages::default);
        for &p in &self.pages {
            t.add_page(p);
        }
    }
}

// ---- the figures of the `GPU work so far` line -------------------------------------------------

/// The views counted so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Views {
    pub(super) all: u64,
    /// by `EmptyView`
    pub(super) kinds: [u64; 5],
    pub(super) no_address: u64,
    /// shapeless views of buffers, those of them in unified memory
    pub(super) shapeless_buffers: [u64; 2],
    /// distinct pages the views outside unified memory name, the table full (None: not kept)
    pub(super) pages: Option<(usize, bool)>,
    /// views by address: of buffers outside unified memory, those below 4 GiB, of textures XCL
    /// could not make
    pub(super) by_address: [u64; 3],
    /// buffer V#s new in the heaps at submits outside unified memory, those below 4 GiB, the
    /// pages of their bases, the table full (None: not counted)
    pub(super) heap: Option<(u64, u64, usize, bool)>,
}

pub(super) fn views() -> Views {
    let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let len = |t: &Mutex<Option<Pages>>| t.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or((0, false), |p| (p.set.len(), p.full));
    let kept = on();
    Views {
        all: l(&EMPTY),
        kinds: std::array::from_fn(|k| l(&KINDS[k])),
        no_address: l(&NO_ADDRESS),
        shapeless_buffers: [l(&SHAPELESS_BUFFERS[0]), l(&SHAPELESS_BUFFERS[1])],
        pages: kept.then(|| len(&PAGES)),
        by_address: std::array::from_fn(|k| l(&BY_ADDRESS[k])),
        heap: kept.then(|| {
            let (p, full) = len(&HEAP_PAGES);
            (l(&HEAP_VS[0]), l(&HEAP_VS[1]), p, full)
        }),
    }
}

impl Views {
    /// "3713 (outside unified memory: 3500 buffer SRVs, 100 buffer UAVs, 0 CBVs, 12 of them of no
    /// title address – they name 412 pages of 64 KiB; shapes XCL cannot describe: 113 SRVs, 0
    /// UAVs, 110 of them of buffers, 104 of those in unified memory)"; the pages left out when not
    /// kept, "65536+" when the table is full.
    pub(super) fn empty_clause(&self) -> String {
        let k = &self.kinds;
        let pages = match self.pages {
            Some((n, full)) => format!(" – they name {n}{} pages of 64 KiB", if full { "+" } else { "" }),
            None => String::new(),
        };
        format!(
            "{} (outside unified memory: {} buffer SRVs, {} buffer UAVs, {} CBVs, {} of them of no title address{pages}; shapes XCL cannot describe: {} SRVs, {} UAVs, {} of them of buffers, {} of those in unified memory)",
            self.all, k[0], k[1], k[2], self.no_address, k[3], k[4], self.shapeless_buffers[0], self.shapeless_buffers[1]
        )
    }

    /// "views by address: 7 buffers outside unified memory (2 below 4 GiB: read from window 0,
    /// written nowhere), 0 textures XCL could not make"
    pub(super) fn by_address_clause(&self) -> String {
        let b = &self.by_address;
        format!("views by address: {} buffers outside unified memory ({} below 4 GiB: read from window 0, written nowhere), {} textures XCL could not make", b[0], b[1], b[2])
    }

    /// "buffer V#s new in the heaps at submits: 52 outside unified memory (3 below 4 GiB), their
    /// bases on 31 pages of 64 KiB" (None: not counted)
    pub(super) fn heap_clause(&self) -> Option<String> {
        let (n, low, pages, full) = self.heap?;
        Some(format!(
            "buffer V#s new in the heaps at submits: {n} outside unified memory ({low} below 4 GiB), their bases on {pages}{} pages of 64 KiB",
            if full { "+" } else { "" }
        ))
    }
}

// ---- where an ExecuteIndirect's arguments are --------------------------------------------------

/// `[indirect]`'s address part: where the title's arguments at its offset `off` of `res` are in
/// title memory, and its count (`count`: resource, the title's offset; resource 0: none) –
/// ", at 0x… (0x… into a buffer of N bytes at 0x…[, in GPU-visible title memory at 0x… of M MB |
/// , in no GPU-visible title memory XCL knows])" or ", at no title address (0x… into …)", then
/// ", count at 0x…" / ", count at no title address". Empty for no resource. No ';' in it: readers
/// split the line's end at "; ". `res` is the title's resource – never XCL's checked copy of its
/// arguments – alive for the call it came with.
pub(super) unsafe fn args_at(res: usize, off: u64, count: (usize, u64)) -> String {
    if res == 0 {
        return String::new();
    }
    let mut s = match super::real::title_address(res) {
        Some(base) => {
            let at = base.saturating_add(off as usize);
            format!(", at {at:#x} ({off:#x} into {} at {base:#x}{})", size_text(res), alloc_text(at))
        }
        None => format!(", at no title address ({off:#x} into {})", size_text(res)),
    };
    if count.0 != 0 {
        match super::real::title_address(count.0) {
            Some(b) => s.push_str(&format!(", count at {:#x}", b.saturating_add(count.1 as usize))),
            None => s.push_str(", count at no title address"),
        }
    }
    s
}

/// "a buffer of N bytes" (its console size: a buffer placed below its address – `buffer_delta` –
/// without the bytes before it), "a resource of dimension D", "a resource".
unsafe fn size_text(res: usize) -> String {
    if let Some((_, n)) = super::real::console_buffer(res) {
        return format!("a buffer of {n} bytes");
    }
    let raw = res as *mut c_void;
    match ID3D12Resource::from_raw_borrowed(&raw).map(|r| r.GetDesc()) {
        Some(d) if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => format!("a buffer of {} bytes", d.Width.saturating_sub(super::real::buffer_delta(res))),
        Some(d) => format!("a resource of dimension {}", d.Dimension.0),
        None => "a resource".into(),
    }
}

/// ", in GPU-visible title memory at 0x… of M MB" (kernelx's record, with `on`), ", in no
/// GPU-visible title memory XCL knows", or nothing (in unified memory, or no record kept).
fn alloc_text(at: usize) -> String {
    if !on() || crate::gpu::uma::get().is_some_and(|u| u.contains(at)) {
        return String::new();
    }
    match crate::hle::kernelx::plain_gpu_at(at) {
        Some((base, bytes)) => format!(", in GPU-visible title memory at {base:#x} of {} MB", bytes >> 20),
        None => ", in no GPU-visible title memory XCL knows".into(),
    }
}

// ---- the census of placed buffers outside unified memory ---------------------------------------

/// A buffer the title placed at its own address that got a PC resource of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Placed {
    va: usize,
    bytes: u64,
    /// ALLOW_UNORDERED_ACCESS (0x4)
    uav: bool,
    /// a window it lies in nonetheless (`real::place_at_title_address` did not place it there)
    window: Option<u8>,
    /// the GPU-visible title memory outside the windows it lies in (`kernelx::plain_gpu_at`)
    alloc: Option<(usize, usize)>,
}

/// entries the census keeps (some 6 MB at most)
const CENSUS_MAX: usize = 1 << 16;

/// The live entries in one GPU-visible allocation (`Census::groups`).
#[derive(Clone, Copy, Debug, Default)]
struct Group {
    n: u64,
    bytes: u64,
    /// the allocation's size
    alloc_bytes: usize,
}

/// The entries and their running sums: a note or a release changes them in O(log n), a line is
/// made in O(allocations) – the lock is never held for long (`forget` takes it on any thread).
struct Census {
    live: HashMap<usize, Placed>,
    /// (bytes, resource) of the live entries: the largest is the last
    by_size: BTreeSet<(u64, usize)>,
    /// (address, resource) of the live entries (`placed_at`)
    by_va: BTreeSet<(usize, usize)>,
    max: usize,
    /// sums of the live entries: bytes, those for unordered access (count, bytes), those in a window
    bytes: u64,
    uav: (u64, u64),
    windowed: u64,
    /// those outside the windows by the GPU-visible allocation they lie in (None: none XCL knows)
    groups: HashMap<Option<usize>, Group>,
    made: u64,
    made_bytes: u64,
    /// made when the census was full (not kept)
    dropped: u64,
    /// changes so far, and how many there were at the last line
    gen: u64,
    logged: u64,
}

impl Census {
    fn new(max: usize) -> Census {
        Census {
            live: HashMap::new(),
            by_size: BTreeSet::new(),
            by_va: BTreeSet::new(),
            max,
            bytes: 0,
            uav: (0, 0),
            windowed: 0,
            groups: HashMap::new(),
            made: 0,
            made_bytes: 0,
            dropped: 0,
            gen: 0,
            logged: 0,
        }
    }

    fn add(&mut self, res: usize, p: Placed) {
        self.live.insert(res, p);
        self.by_size.insert((p.bytes, res));
        self.by_va.insert((p.va, res));
        self.bytes += p.bytes;
        if p.uav {
            self.uav.0 += 1;
            self.uav.1 += p.bytes;
        }
        if p.window.is_some() {
            self.windowed += 1;
        } else {
            let g = self.groups.entry(p.alloc.map(|a| a.0)).or_default();
            g.n += 1;
            g.bytes += p.bytes;
            g.alloc_bytes = p.alloc.map_or(0, |a| a.1);
        }
    }

    fn sub(&mut self, res: usize, p: &Placed) {
        self.by_size.remove(&(p.bytes, res));
        self.by_va.remove(&(p.va, res));
        self.bytes -= p.bytes;
        if p.uav {
            self.uav.0 -= 1;
            self.uav.1 -= p.bytes;
        }
        if p.window.is_some() {
            self.windowed -= 1;
        } else {
            let key = p.alloc.map(|a| a.0);
            if let Some(g) = self.groups.get_mut(&key) {
                g.n -= 1;
                g.bytes -= p.bytes;
                if g.n == 0 {
                    self.groups.remove(&key);
                }
            }
        }
    }

    fn note(&mut self, res: usize, p: Placed) {
        self.made += 1;
        self.made_bytes += p.bytes;
        self.gen += 1;
        // (a resource address used again before its end was seen: the newer one)
        if let Some(old) = self.live.remove(&res) {
            self.sub(res, &old);
        }
        if self.live.len() >= self.max {
            self.dropped += 1;
            return;
        }
        self.add(res, p);
    }

    fn forget(&mut self, res: usize) -> bool {
        let Some(p) = self.live.remove(&res) else { return false };
        self.sub(res, &p);
        self.gen += 1;
        true
    }

    /// The census as a line when it changed since the last one (None: no change, none made).
    fn line(&mut self) -> Option<String> {
        if self.made == 0 || self.gen == self.logged {
            return None;
        }
        self.logged = self.gen;
        let mb = |b: u64| b >> 20;
        let largest = self.by_size.last().and_then(|&(_, r)| self.live.get(&r));
        let mut parts = vec![format!(
            "D3D12.X: placed buffers with a PC resource of their own: {} now ({} MB summed{})",
            self.live.len(),
            mb(self.bytes),
            largest.map_or(String::new(), |l| format!(", the largest {} KB at {:#x}", l.bytes >> 10, l.va))
        )];
        parts.push(format!("{} of them for unordered access ({} MB)", self.uav.0, mb(self.uav.1)));
        parts.push(format!("{} made so far ({} MB)", self.made, mb(self.made_bytes)));
        let mut groups: Vec<(usize, Group)> = self.groups.iter().filter_map(|(k, g)| k.map(|b| (b, *g))).collect();
        groups.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes).then(a.0.cmp(&b.0)));
        for &(base, g) in groups.iter().take(4) {
            parts.push(format!("in GPU-visible title memory at {base:#x} ({} MB): {} ({} MB)", g.alloc_bytes >> 20, g.n, mb(g.bytes)));
        }
        if groups.len() > 4 {
            let (n, b) = groups[4..].iter().fold((0, 0), |s, g| (s.0 + g.1.n, s.1 + g.1.bytes));
            parts.push(format!("in {} more GPU-visible allocations: {n} ({} MB)", groups.len() - 4, mb(b)));
        }
        if let Some(g) = self.groups.get(&None) {
            parts.push(format!("outside the GPU-visible allocations XCL knows: {} ({} MB)", g.n, mb(g.bytes)));
        }
        if self.windowed > 0 {
            parts.push(format!("in a window but not placed there: {}", self.windowed));
        }
        if self.dropped > 0 {
            parts.push(format!("{} not kept (the census is full)", self.dropped));
        }
        Some(parts.join("; "))
    }
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);
/// entries in the census (a release looks at its lock only while there are some)
static LIVE: AtomicUsize = AtomicUsize::new(0);

/// The title placed a buffer (`d`: the PC's desc – width at 0x10, flags at 0x30) at `va` and it
/// got a PC resource of its own, `res` (`device_x::create_placed_resource_x`, with `on`).
pub(super) fn note_placed(res: usize, va: usize, d: &[u8; 0x38]) {
    if !on() || res == 0 {
        return;
    }
    let bytes = u64::from_le_bytes(d[0x10..0x18].try_into().unwrap());
    let flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
    let window = crate::gpu::uma::get().and_then(|u| u.window_of(va)).map(|k| k as u8);
    // (before the census's lock: kernelx's is a leaf of its own)
    let alloc = crate::hle::kernelx::plain_gpu_at(va);
    let p = Placed { va, bytes, uav: flags & 0x4 != 0, window, alloc };
    let mut g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = g.get_or_insert_with(|| Census::new(CENSUS_MAX));
    c.note(res, p);
    LIVE.store(c.live.len(), Ordering::Release);
}

/// `res`, a resource the title placed, is gone (`real::forget_resource`: any thread – a release
/// of D3DMetal's too; the lock is held for an O(log n) change).
pub(super) fn forget(res: usize) {
    if LIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = g.as_mut() {
        if c.forget(res) {
            LIVE.store(c.live.len(), Ordering::Release);
        }
    }
}

/// The buffer the title placed outside the windows with a PC resource of its own that `va` lies in
/// (the census, with `on`): (resource, its address, bytes, for unordered access). The 64 nearest
/// entries at or below `va` are looked at – buffers that hold one another are rare. For
/// `XCL_SKIP_CS`'s root views (`skip_roots`); the lock is held for the look only.
pub(super) fn placed_at(va: usize) -> Option<(usize, usize, u64, bool)> {
    if LIVE.load(Ordering::Acquire) == 0 {
        return None;
    }
    let g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = g.as_ref()?;
    c.by_va
        .range(..=(va, usize::MAX))
        .rev()
        .take(64)
        .filter_map(|&(at, res)| c.live.get(&res).map(|p| (res, at, p)))
        .find(|&(_, at, p)| u64::try_from(va - at).is_ok_and(|off| off < p.bytes))
        .map(|(res, at, p)| (res, at, p.bytes, p.uav))
}

/// (`XCL_ACTIVITY`, every 30 s) the census, when it changed since the last line.
pub(super) fn census_line() -> Option<String> {
    if !on() {
        return None;
    }
    CENSUS.lock().unwrap_or_else(|e| e.into_inner()).as_mut()?.line()
}

// ---- tests' hooks -------------------------------------------------------------------------------

#[cfg(test)]
thread_local! {
    /// `on` for this test thread (None: as the environment says)
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// what this thread noted (`take_noted_for_test`)
    static NOTED: std::cell::RefCell<Vec<Noted>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Noted {
    Empty(EmptyView, Option<(usize, u64)>, Option<bool>),
    ByAddress(u64),
    NoTexture,
}

#[cfg(test)]
pub(super) fn take_noted_for_test() -> Vec<Noted> {
    NOTED.with(|n| std::mem::take(&mut *n.borrow_mut()))
}

/// `on` for this thread until dropped
#[cfg(test)]
pub(crate) struct TestOn(Option<bool>);

#[cfg(test)]
impl Drop for TestOn {
    fn drop(&mut self) {
        TEST_ON.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(crate) fn test_on(on: bool) -> TestOn {
    TestOn(TEST_ON.with(|c| c.replace(Some(on))))
}

/// D's tests that touch the census, kernelx's record or the heap V# counts: one at a time
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

/// buffer V#s outside unified memory each changed slot showed `HeapVs::look`, whatever `on` says
/// (any thread's resync – they are one at a time under the heaps' lock)
#[cfg(test)]
static TEST_SEEN: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);

#[cfg(test)]
pub(super) fn heap_seen_for_test(base: u64) -> u32 {
    TEST_SEEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&base).copied()).unwrap_or(0)
}

/// `base` seen no more (before its test lets the memory go: a later test's reservation may get
/// the same address)
#[cfg(test)]
pub(super) fn forget_heap_seen_for_test(base: u64) {
    if let Some(m) = TEST_SEEN.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&base);
    }
}

#[cfg(test)]
impl HeapVs {
    pub(super) fn for_test(on: bool) -> HeapVs {
        HeapVs { on, uma: crate::gpu::uma::get(), n: 0, low: 0, pages: Vec::new() }
    }
}

#[cfg(test)]
pub(super) fn heap_page_kept_for_test(page: u64) -> bool {
    HEAP_PAGES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|p| p.set.contains(&page))
}

/// a census entry for `res` whatever `on` says
#[cfg(test)]
pub(super) fn note_for_test(res: usize, va: usize, bytes: u64) {
    let mut g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = g.get_or_insert_with(|| Census::new(CENSUS_MAX));
    c.note(res, Placed { va, bytes, uav: false, window: None, alloc: None });
    LIVE.store(c.live.len(), Ordering::Release);
}

#[cfg(test)]
pub(super) fn in_census_for_test(res: usize) -> bool {
    CENSUS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|c| c.live.contains_key(&res))
}

/// (va, bytes, uav, window, allocation) of `res`'s entry
#[cfg(test)]
pub(super) fn census_entry_for_test(res: usize) -> Option<(usize, u64, bool, Option<u8>, Option<(usize, usize)>)> {
    CENSUS.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.live.get(&res).map(|p| (p.va, p.bytes, p.uav, p.window, p.alloc))
}

#[cfg(test)]
mod tests {
    use super::super::real;
    use super::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};

    /// MEM_TOP_DOWN (windows-sys has no name for it)
    const MEM_TOP_DOWN: u32 = 0x10_0000;

    /// A fresh reservation of `bytes` (never in a window: plain address space Windows gives).
    unsafe fn reserve(bytes: usize, top_down: bool) -> usize {
        let p = VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | if top_down { MEM_TOP_DOWN } else { 0 }, PAGE_NOACCESS) as usize;
        assert_ne!(p, 0, "a reservation of {bytes:#x} bytes");
        p
    }

    unsafe fn release(p: usize) {
        VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
    }

    /// The first window longer than `room` bytes: (its index, its base).
    fn a_window(u: &crate::gpu::uma::Uma, room: usize) -> Option<(usize, usize)> {
        (0..u.windows()).map(|k| (k, u.window(k))).find(|&(_, (_, len))| len > room).map(|(k, (base, _))| (k, base))
    }

    /// The pages empty views name are a set, each view's first `VIEW_PAGES_MAX` of them, its end
    /// not in it; a table of `PAGES_MAX` pages says it is full and takes no new one.
    #[test]
    fn empty_views_name_their_pages_once_within_caps() {
        let mut p = Pages::default();
        p.add(0x1_9532_2600, 2 << 20);
        assert_eq!(p.set.len(), 33, "a 2 MiB view");
        p.add(0x1_9532_2600, 2 << 20);
        assert_eq!(p.set.len(), 33, "the same view again");
        p.add(0x1_9533_0000, 4);
        assert_eq!(p.set.len(), 33, "a view on one of its pages");
        p.add(0x2_0000_0000, 0x1_0000);
        assert_eq!(p.set.len(), 34, "a view ending on a page boundary names one page");
        p.add(0x1_0000_0000, 4 << 30);
        assert_eq!(p.set.len(), 34 + VIEW_PAGES_MAX as usize, "a view's first VIEW_PAGES_MAX pages");
        p.add(0x3_0000_0000, 0);
        assert_eq!(p.set.len(), 35 + VIEW_PAGES_MAX as usize, "a view of no bytes names its first page");
        assert!(!p.full);
        let mut page = 0x100_0000u64;
        while p.set.len() < PAGES_MAX {
            assert!(p.add_page(page));
            page += 1;
        }
        assert!(!p.full, "full only once a page is left out");
        assert!(!p.add_page(page), "a new page of a full table");
        assert!(p.full && p.set.len() == PAGES_MAX, "full, {} pages", p.set.len());
        assert!(p.add_page(0x19532), "a page it holds");
        p.add(0x7_0000_0000, 1 << 20);
        assert_eq!(p.set.len(), PAGES_MAX, "a view of new pages adds none");
    }

    /// The clauses of the `GPU work so far` line read as their counts (run 65's tools parse them).
    #[test]
    fn the_views_clause_reads_as_its_counts() {
        let v = Views { all: 3713, kinds: [3500, 100, 0, 113, 0], no_address: 12, shapeless_buffers: [110, 104], pages: Some((412, false)), by_address: [7, 2, 0], heap: Some((52, 3, 31, false)) };
        assert_eq!(
            v.empty_clause(),
            "3713 (outside unified memory: 3500 buffer SRVs, 100 buffer UAVs, 0 CBVs, 12 of them of no title address – they name 412 pages of 64 KiB; shapes XCL cannot describe: 113 SRVs, 0 UAVs, 110 of them of buffers, 104 of those in unified memory)"
        );
        assert_eq!(
            Views { pages: Some((65536, true)), ..v }.empty_clause(),
            "3713 (outside unified memory: 3500 buffer SRVs, 100 buffer UAVs, 0 CBVs, 12 of them of no title address – they name 65536+ pages of 64 KiB; shapes XCL cannot describe: 113 SRVs, 0 UAVs, 110 of them of buffers, 104 of those in unified memory)"
        );
        assert_eq!(
            Views { pages: None, ..v }.empty_clause(),
            "3713 (outside unified memory: 3500 buffer SRVs, 100 buffer UAVs, 0 CBVs, 12 of them of no title address; shapes XCL cannot describe: 113 SRVs, 0 UAVs, 110 of them of buffers, 104 of those in unified memory)"
        );
        assert_eq!(v.by_address_clause(), "views by address: 7 buffers outside unified memory (2 below 4 GiB: read from window 0, written nowhere), 0 textures XCL could not make");
        assert_eq!(v.heap_clause().as_deref(), Some("buffer V#s new in the heaps at submits: 52 outside unified memory (3 below 4 GiB), their bases on 31 pages of 64 KiB"));
        assert_eq!(Views { heap: None, ..v }.heap_clause(), None);
        assert_eq!(
            Views { heap: Some((52, 3, 31, true)), ..v }.heap_clause().as_deref(),
            Some("buffer V#s new in the heaps at submits: 52 outside unified memory (3 below 4 GiB), their bases on 31+ pages of 64 KiB")
        );
    }

    fn placed(va: usize, bytes: u64, uav: bool, window: Option<u8>, alloc: Option<(usize, usize)>) -> Placed {
        Placed { va, bytes, uav, window, alloc }
    }

    /// The census keeps running sums of the placed buffers alive, by the GPU-visible allocation
    /// they lie in (the four largest, the rest summed), the largest one, and says itself only when
    /// it changed; a release takes its entry out, an address used again replaces it.
    #[test]
    fn the_census_counts_placed_buffers_until_they_go() {
        let heap = Some((0x1_8009_0000usize, 4usize << 30));
        let mut c = Census::new(CENSUS_MAX);
        assert_eq!(c.line(), None, "nothing made");
        c.note(1, placed(0x1_9532_2600, 2 << 20, false, None, heap));
        c.note(2, placed(0x1_921f_e300, 115_200, true, None, heap));
        c.note(3, placed(0x8470_0000, 4096, false, None, None));
        c.note(4, placed(0x5_0000_0000, 64, false, Some(1), None));
        assert_eq!(
            c.line().as_deref(),
            Some("D3D12.X: placed buffers with a PC resource of their own: 4 now (2 MB summed, the largest 2048 KB at 0x195322600); 1 of them for unordered access (0 MB); 4 made so far (2 MB); in GPU-visible title memory at 0x180090000 (4096 MB): 2 (2 MB); outside the GPU-visible allocations XCL knows: 1 (0 MB); in a window but not placed there: 1")
        );
        assert_eq!(c.line(), None, "no change since the last line");
        assert!(c.forget(1));
        assert!(!c.forget(1), "gone already");
        let l = c.line().expect("a line after a release");
        assert!(l.contains(": 3 now (0 MB summed, the largest 112 KB at 0x1921fe300)"), "{l}");
        assert!(l.contains("; 4 made so far (2 MB)"), "{l}");
        assert!(l.contains("in GPU-visible title memory at 0x180090000 (4096 MB): 1 (0 MB)"), "{l}");

        // six allocations: the four with the most bytes, the rest summed
        let mut c = Census::new(CENSUS_MAX);
        for k in 0..6usize {
            let base = 0x3_0000_0000 + k * 0x1000_0000;
            c.note(10 + k, placed(base + 0x1000, (k as u64 + 1) << 20, false, None, Some((base, 0x1000_0000))));
        }
        let l = c.line().unwrap();
        let at = |k: usize| l.find(&format!("; in GPU-visible title memory at {:#x} (256 MB): 1 ({} MB)", 0x3_0000_0000usize + k * 0x1000_0000, k + 1));
        let shown: Vec<usize> = [5, 4, 3, 2].iter().map(|&k| at(k).unwrap_or_else(|| panic!("allocation {k}: {l}"))).collect();
        assert!(shown.windows(2).all(|w| w[0] < w[1]), "the largest first: {l}");
        assert!(at(1).is_none() && at(0).is_none(), "{l}");
        assert!(l.ends_with("; in 2 more GPU-visible allocations: 2 (3 MB)"), "{l}");

        // full: what is made past its entries is counted, not kept
        let mut c = Census::new(2);
        for r in 1..=3usize {
            c.note(r, placed(0x4_0000_0000 + r * 0x1000, 64, false, None, None));
        }
        let l = c.line().unwrap();
        assert!(l.contains(": 2 now (") && l.contains("; 3 made so far (") && l.ends_with("; 1 not kept (the census is full)"), "{l}");

        // a resource address used again before its end was seen: the newer entry
        let mut c = Census::new(CENSUS_MAX);
        c.note(7, placed(0x1_0000_1000, 1 << 20, false, None, Some((0x1_0000_0000, 1 << 30))));
        c.note(7, placed(0x2_0000_1000, 3 << 20, false, None, Some((0x2_0000_0000, 1 << 30))));
        let l = c.line().unwrap();
        assert!(l.contains(": 1 now (3 MB summed, the largest 3072 KB at 0x200001000)"), "{l}");
        assert!(l.contains("; 2 made so far (4 MB)"), "{l}");
        assert!(l.contains("; in GPU-visible title memory at 0x200000000 (1024 MB): 1 (3 MB)") && !l.contains("at 0x100000000 ("), "{l}");
    }

    /// The adapter's device and committed DEFAULT buffers of these sizes on it (None: the test
    /// says SKIPPED – no GPU).
    unsafe fn default_buffers(sizes: &[u64]) -> Option<(ID3D12Device, Vec<ID3D12Resource>)> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return None;
        }
        let dev = dev?;
        let mut bufs = Vec::new();
        for &bytes in sizes {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)
                .expect("a DEFAULT buffer");
            bufs.push(r.unwrap());
        }
        Some((dev, bufs))
    }

    /// `[indirect]`'s address part: the title's address of the arguments (its console offset and
    /// size, not the PC's), the GPU-visible title memory it lies in – or none XCL knows, or no part
    /// without the record –, and where the count is.
    #[test]
    fn indirect_lines_name_where_the_arguments_are() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _on = test_on(true);
        unsafe {
            let Some((_dev, bufs)) = default_buffers(&[65536, 256]) else { return };
            let (res, cres) = (bufs[0].as_raw() as usize, bufs[1].as_raw() as usize);
            if real::console_buffer(res).is_some() || real::console_buffer(cres).is_some() {
                return crate::gpu::recomp::runner::skip_config("a buffer of the test's is known as one in unified memory");
            }
            // GPU-visible title memory kernelx knows (1 MiB), and memory it does not
            let (heap, other) = (reserve(0x10_0000, false), reserve(0x10_0000, false));
            crate::hle::kernelx::note_plain_gpu_for_test(heap, 0x10_0000);
            // (what the test set goes, also when an assertion unwinds – before the buffers)
            struct Undo(usize, usize, usize, usize);
            impl Drop for Undo {
                fn drop(&mut self) {
                    real::set_test_title_address(self.0, None);
                    real::set_test_title_address(self.1, None);
                    real::set_test_buffer_delta(self.0, None);
                    crate::hle::kernelx::forget_plain_gpu_for_test(self.2);
                    unsafe {
                        release(self.2);
                        release(self.3);
                    }
                }
            }
            let _undo = Undo(res, cres, heap, other);
            let base = heap + 0x2_0300;
            real::set_test_title_address(res, Some(base));
            real::set_test_title_address(cres, Some(heap + 0x8_0000));
            assert_eq!(args_at(res, 0x40, (0, 0)), format!(", at {:#x} (0x40 into a buffer of 65536 bytes at {base:#x}, in GPU-visible title memory at {heap:#x} of 1 MB)", base + 0x40));
            real::set_test_buffer_delta(res, Some(0x300));
            assert_eq!(
                args_at(res, 0x40, (0, 0)),
                format!(", at {:#x} (0x40 into a buffer of 64768 bytes at {base:#x}, in GPU-visible title memory at {heap:#x} of 1 MB)", base + 0x40),
                "a buffer placed below its address: the console's offset and size"
            );
            real::set_test_buffer_delta(res, None);
            let s = args_at(res, 0x40, (cres, 8));
            assert!(s.ends_with(&format!("), count at {:#x}", heap + 0x8_0008)), "{s}");
            real::set_test_title_address(cres, None);
            let s = args_at(res, 0x40, (cres, 8));
            assert!(s.ends_with("), count at no title address"), "{s}");
            real::set_test_title_address(res, None);
            assert_eq!(args_at(res, 0x10, (0, 0)), ", at no title address (0x10 into a buffer of 65536 bytes)");
            let base = other + 0x2_0300;
            real::set_test_title_address(res, Some(base));
            assert_eq!(args_at(res, 0x40, (0, 0)), format!(", at {:#x} (0x40 into a buffer of 65536 bytes at {base:#x}, in no GPU-visible title memory XCL knows)", base + 0x40));
            {
                let _off = test_on(false);
                assert_eq!(args_at(res, 0x40, (0, 0)), format!(", at {:#x} (0x40 into a buffer of 65536 bytes at {base:#x})", base + 0x40), "no record kept: no allocation part");
            }
            assert_eq!(args_at(0, 0x40, (cres, 8)), "", "no arguments resource");
        }
    }

    /// Buffer V#s new in the heaps are counted when their base is outside unified memory (those
    /// below 4 GiB apart) and their pages noted at the flush – images, null V#s and bases in
    /// unified memory are not; without `on` nothing is.
    #[test]
    fn heap_vsharps_are_counted_by_where_their_base_is() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(u) = crate::gpu::uma::get() else { return };
        let Some((_, window)) = a_window(u, 0x20_0000) else { return };
        let inside = (window + 0x10_0000) as u64;
        unsafe {
            // (top down: an address above 4 GiB)
            let out = reserve(0x10_0000, true);
            let (a, b) = (out as u64 + 0x100, 0x8470_0100u64);
            if a < 1 << 32 || u.contains(b as usize) {
                release(out);
                return crate::gpu::recomp::runner::skip_config("no reservation above 4 GiB, or a window over 0x84700100");
            }
            let v = |base: u64| {
                let w = crate::gpu::desc::buffer_words(base, 0, 64, 22);
                [w[0], w[1], w[2], w[3], 0, 0, 0, 0]
            };
            // a T# of an image at a + 0x2_0000 (its base in 256-byte units)
            let t = a + 0x2_0000;
            let image = [(t >> 8) as u32, ((t >> 40) & 0xFF) as u32, 0, 9 << 28, 0, 0, 0, 0];
            // XCL's BVH SRSRC of an acceleration structure in unified memory (D-BVH-1): read as a
            // buffer V#, its base – the address in 256-byte units – is outside the windows
            let bvh = {
                let b = crate::gpu::desc::bvh_words(inside, true);
                [b[0], b[1], b[2], b[3], 0, 0, 0, 0]
            };
            let as_vsharp = bvh[0] as u64 | ((bvh[1] & 0xFFFF) as u64) << 32;
            if as_vsharp == 0 || u.contains(as_vsharp as usize) {
                release(out);
                return crate::gpu::recomp::runner::skip_config("a BVH's words read as a V# of no memory or in a window");
            }
            let counts = || (HEAP_VS[0].load(Ordering::Relaxed), HEAP_VS[1].load(Ordering::Relaxed));
            let before = counts();
            let mut h = HeapVs::for_test(true);
            for w in [v(a), v(a + 0x40), v(b), v(inside), [0; 8], image, bvh] {
                h.look(&w);
            }
            assert_eq!((h.n, h.low), (3, 1), "a, a + 0x40 and b; b below 4 GiB – not the image, not the BVH");
            h.flush();
            let after = counts();
            assert_eq!((after.0 - before.0, after.1 - before.1), (3, 1));
            assert!(heap_page_kept_for_test(a >> 16) && heap_page_kept_for_test(b >> 16), "the pages of their bases");
            assert!(!heap_page_kept_for_test(t >> 16), "not an image's");
            let mut off = HeapVs::for_test(false);
            off.look(&v(a));
            assert_eq!(off.n, 0, "not counted without on");
            off.flush();
            assert_eq!(counts(), after);
            for base in [a, a + 0x40, b] {
                forget_heap_seen_for_test(base);
            }
            release(out);
        }
    }

    /// The census is kept with XCL_ACTIVITY only, and XCL_OUTSIDE_CENSUS=0 turns it off.
    #[test]
    fn the_census_switch_follows_activity_and_its_own_value() {
        assert!(census_on(true, None));
        assert!(!census_on(true, Some("0")));
        assert!(!census_on(true, Some(" 0 ")));
        assert!(census_on(true, Some("1")));
        assert!(!census_on(false, None));
        assert!(!census_on(false, Some("1")), "no XCL_ACTIVITY: off whatever it says");
    }

    /// A buffer placed with a PC resource of its own is noted with its size, unordered access,
    /// the window it lies in nonetheless and the GPU-visible allocation it lies in – with `on`
    /// only.
    #[test]
    fn a_placed_buffer_is_noted_with_its_size_access_and_allocation() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let heap = reserve(1 << 20, false);
            crate::hle::kernelx::note_plain_gpu_for_test(heap, 1 << 20);
            let mut d = [0u8; 0x38];
            d[0x10..0x18].copy_from_slice(&4096u64.to_le_bytes());
            d[0x30..0x34].copy_from_slice(&4u32.to_le_bytes());
            let (r, rw, roff) = (0x7D0D_3000usize, 0x7D0D_4000usize, 0x7D0D_3800usize);
            {
                let _on = test_on(true);
                note_placed(r, heap + 0x100, &d);
                assert_eq!(census_entry_for_test(r), Some((heap + 0x100, 4096, true, None, Some((heap, 1 << 20)))));
                if let Some((k, base)) = crate::gpu::uma::get().and_then(|u| a_window(u, 0x20_0000)) {
                    note_placed(rw, base + 0x10_0000, &d);
                    assert_eq!(census_entry_for_test(rw), Some((base + 0x10_0000, 4096, true, Some(k as u8), None)), "in window {k}");
                }
            }
            {
                let _off = test_on(false);
                note_placed(roff, heap + 0x200, &d);
                assert_eq!(census_entry_for_test(roff), None, "not noted without on");
            }
            for res in [r, rw, roff] {
                forget(res);
            }
            assert!(!in_census_for_test(r) && !in_census_for_test(rw));
            crate::hle::kernelx::forget_plain_gpu_for_test(heap);
            release(heap);
        }
    }
}
