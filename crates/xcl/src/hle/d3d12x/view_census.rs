//! The views' census (with `XCL_ACTIVITY`; diagnostics only – nothing the title sees and nothing
//! XCL makes or releases changes): what each PC view descriptor XCL keeps names, and from it which
//! of the textures XCL made for views by address (`real::resource_at`, which keeps each for good:
//! the title holds no handle to one) no PC descriptor names any more – what releasing them (a later
//! patch) could free, with their PC bytes and lazy tiles. Beside it, from the census thread only:
//! the bytes lazy_tex committed instead of making lazy, by reason; the arenas' union and places;
//! same-range aliases by console format; the sparse tiles under the textures kept in step.
//!
//! The map (`Names`) holds two words per place of the shared heap (console_heap's `Global`): what
//! the shared heap's descriptor there names (`g`), and what the descriptor of the title's own heap
//! whose place it is names (`t`) – a resource's raw pointer, 0 for nothing (a null view), `UNKNOWN`
//! for one copied from descriptors the map does not see. Every path that writes, copies or clears
//! those PC descriptors stores into it right after the driver's call (`console_heap::note_pc_view`,
//! `publish`, `resync_slot`, `unregister`, `note_copied_view`): Relaxed atomics only – no lock, no
//! allocation, no thread-local outside tests (the device's hand-over of how a texture was made,
//! `device_x::take_last_made`, sits beside the thread-local `with_source` already reads) – so the
//! title's view calls pay one store a descriptor. The map has a word pair for every place the
//! shared heap can give out; what it costs is 16 bytes of resident memory per place given out (zero
//! pages until touched) – memory that also lowers the commit Wine reports as available, which the
//! DXC gate and the big lane's commit wait read.
//!
//! The census (`lines`: every 10 s on `xcl-view-census`, a thread of its own beside `xcl-activity`)
//! copies MADE, the textures kept in step, the lazy tiles and the shared heap's extent under their
//! own locks, one at a time and in that order (every texture a copy holds was made before the map is
//! read), then reads the map with no lock: a racy look, good for a level.
//!
//! "Named by no PC descriptor" is not "the GPU can no longer reach it" – what a release (a later
//! patch) has to close as well:
//! - work in flight may still read a descriptor overwritten since it was submitted: a release waits
//!   for a `late_release` mark taken after the last overwrite to pass on every queue;
//! - slots the title wrote as memory since the last submit are mirrored only at the next submit's
//!   resync, and descriptors the title builds in its own encoding name no PC resource at all;
//! - a later view by address of the same (address, desc) finds the texture in MADE and names it
//!   again: a release takes it out of MADE under MADE's lock in the same step;
//! - writes the map does not see (`untracked`, `outside`, `UNKNOWN`, V1) make the unnamed counts
//!   upper bounds while any is non-zero;
//! - XCL's own references (uploads, lazy tiles, arena users, present's planes), and releasing an
//!   active texture reactivates the shadowed ones under it (shadowed first);
//! - the resync walks shader-visible heaps only: a CPU-only heap's shared descriptors keep naming
//!   what XCL put there after the title wrote the slot over (a CBV, a buffer V#, a copy) – reachable
//!   through any T# that still carries the place (V1's and V2's "CPU-only slots not holding their
//!   own T#");
//! - a pass can miss a name that moved while it ran (a copy into a place already read, then an
//!   overwrite of its source): unnamed needs two passes in a row ("in the last census too").
//! And `resource_at`'s look-up and insert are two lock sections: two threads that miss the same view
//! at once both make a texture, and the second insert replaces the first in MADE – the first lives
//! on outside MADE (named by its view), where no release could reach it. Those inserts are counted
//! (`real::made_replaced`, V2): MADE's count is a floor of what views by address made (compare
//! `device_x::creation_stats`' "views by address").

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::device_x::Made;
use super::real::ViewTexture;
use super::title_textures::Kept;

/// What each PC view descriptor XCL keeps names, by its place in the shared heap: `g[i - lo]` the
/// shared heap's descriptor `i`, `t[i - lo]` the title heap's descriptor whose place is `i` (a
/// slot's SRV at its place, its UAV at the place + 1) – a resource's raw pointer, 0 none, `UNKNOWN`
/// not known. Places outside `[lo, lo + g.len())` are not kept (a test's window).
pub(super) struct Names {
    lo: u32,
    g: &'static [AtomicUsize],
    t: &'static [AtomicUsize],
    /// view writes into console heaps without a place in the shared heap (not shared, or it is full)
    untracked: AtomicU64,
    /// view writes and copies into PC heaps that are not console heaps
    outside: AtomicU64,
}

/// A descriptor copied from one the map does not see.
pub(super) const UNKNOWN: usize = usize::MAX;

/// bytes of a lazy texture's tile (`lazy_tex`)
const TILE: u64 = 0x1_0000;

static NAMES: OnceLock<Names> = OnceLock::new();

impl Names {
    /// The map of places from `lo` over `words`: the first half the shared heap's, the second the
    /// title heaps'.
    fn over(lo: u32, words: &'static [AtomicUsize]) -> Names {
        let (g, t) = words.split_at(words.len() / 2);
        Names { lo, g, t, untracked: AtomicU64::new(0), outside: AtomicU64::new(0) }
    }

    #[inline]
    fn cell(&self, of: &'static [AtomicUsize], i: u32) -> Option<&'static AtomicUsize> {
        of.get(i.checked_sub(self.lo)? as usize)
    }

    /// What `of` holds at place `i` (outside the window: not known).
    #[inline]
    fn load(&self, of: &'static [AtomicUsize], i: u32) -> usize {
        self.cell(of, i).map_or(UNKNOWN, |c| c.load(Relaxed))
    }

    #[inline]
    fn store(&self, of: &'static [AtomicUsize], i: u32, v: usize) {
        if let Some(c) = self.cell(of, i) {
            c.store(v, Relaxed);
        }
    }

    /// The title heap's SRV of the slot at place `i` (with `uav` its UAV, at `i + 1`) now names
    /// `res` – 0: a null view.
    #[inline]
    pub(super) fn title_view(&self, i: u32, uav: bool, res: usize) {
        if let Some(j) = i.checked_add(uav as u32) {
            self.store(self.t, j, res);
        }
    }

    /// The shared heap's descriptor `i` was copied from the title heap's (`console_heap::publish`).
    #[inline]
    pub(super) fn published(&self, i: u32) {
        if let Some(c) = self.cell(self.g, i) {
            c.store(self.load(self.t, i), Relaxed);
        }
    }

    /// A device copy of a view slot (`real::copy_console_slots`): both PC descriptors of the slot
    /// at place `s` went to the slot at place `d`, in the title's heap and then in the shared heap.
    #[inline]
    pub(super) fn copied(&self, d: u32, s: u32) {
        for j in 0..2u32 {
            let (Some(dj), Some(sj)) = (d.checked_add(j), s.checked_add(j)) else { continue };
            let v = self.load(self.t, sj);
            self.store(self.t, dj, v);
            self.store(self.g, dj, v);
        }
    }

    /// A device copy into the slot at place `d` from descriptors the map does not see (a source
    /// slot with no place in the shared heap, or no console slot at all).
    #[inline]
    pub(super) fn copied_unknown(&self, d: u32) {
        for j in 0..2u32 {
            if let Some(dj) = d.checked_add(j) {
                self.store(self.t, dj, UNKNOWN);
                self.store(self.g, dj, UNKNOWN);
            }
        }
    }

    /// The resync put a null SRV at the shared heap's descriptor `i` (the slot's words turned a
    /// buffer V#, a CBV or zeros). The UAV after it and the title heap's stay as they are, as in
    /// the PC heaps.
    #[inline]
    pub(super) fn shared_cleared(&self, i: u32) {
        self.store(self.g, i, 0);
    }

    /// The resync copied the shared heap's descriptor `s` to `d` (an image T# the title copied
    /// from another slot).
    #[inline]
    pub(super) fn shared_copied(&self, d: u32, s: u32) {
        let v = self.load(self.g, s);
        self.store(self.g, d, v);
    }

    /// A heap's places `[first, first + count)` went back (`console_heap::unregister`): its title
    /// heap's descriptors go with it. The shared heap's stay – readable through any T# that still
    /// carries their place – until a new heap's views overwrite them: the census counts them in
    /// released ranges.
    pub(super) fn heap_gone(&self, first: u32, count: u32) {
        let from = first.max(self.lo) - self.lo;
        let to = first.saturating_add(count).saturating_sub(self.lo).min(self.t.len() as u32);
        for c in self.t.get(from as usize..to as usize).unwrap_or(&[]) {
            c.store(0, Relaxed);
        }
    }

    #[inline]
    pub(super) fn note_untracked(&self) {
        self.untracked.fetch_add(1, Relaxed);
    }

    #[inline]
    pub(super) fn note_outside(&self, n: u64) {
        self.outside.fetch_add(n, Relaxed);
    }

    /// (tests) (the title heap's, the shared heap's) at place `i`
    #[cfg(test)]
    pub(super) fn at(&self, i: u32) -> (usize, usize) {
        (self.load(self.t, i), self.load(self.g, i))
    }

    /// (tests) (untracked, outside)
    #[cfg(test)]
    pub(super) fn counts(&self) -> (u64, u64) {
        (self.untracked.load(Relaxed), self.outside.load(Relaxed))
    }
}

/// Whether the views' census is kept: with `XCL_ACTIVITY` (whose thread prints it), unless
/// `XCL_VIEW_CENSUS=0`. Off – the default, as XCL_ACTIVITY is off by default –: no map (a PC view
/// write costs one look that finds none), no hand-over of how views-by-address textures were made,
/// no V1-V3 lines (V4-V7 still print with XCL_ACTIVITY). Read once, before the title runs
/// (`host_main`), so no title call reads the environment.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::title_textures::census_on() && std::env::var("XCL_VIEW_CENSUS").map_or(true, |v| v.trim() != "0"))
}

/// The map of a shared heap of `cap` descriptors: made once, with the heap
/// (`console_heap::shared_heap`, under its lock – before any view goes there), when the census is
/// on, and kept for good as the heap is. One VirtualAlloc of 2 × `cap` words (32 MiB of address
/// space for 2^21 descriptors) whose zero pages cost nothing until a place is used; the slices are
/// `'static` over it, so nothing ever hands it to an allocator. No memory: no map, and no V1-V3.
pub(super) fn make(cap: u32) {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
    if !on() || NAMES.get().is_some() || cap == 0 {
        return;
    }
    let words = 2 * cap as usize;
    let bytes = words * std::mem::size_of::<AtomicUsize>();
    let p = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    if p.is_null() {
        crate::xlog_warn!("view census: no memory for the map of the shared heap's {cap} places ({} MB): no view census", bytes >> 20);
        return;
    }
    // (zeroed pages: an AtomicUsize has usize's layout, and 0 names nothing)
    let all: &'static [AtomicUsize] = unsafe { std::slice::from_raw_parts(p as *const AtomicUsize, words) };
    if NAMES.set(Names::over(0, all)).is_ok() {
        crate::xlog_info!("view census: a map of the shared heap's {cap} places ({} MB of address space; 16 bytes of memory for each place given out)", bytes >> 20);
    }
}

#[cfg(test)]
thread_local! {
    /// (tests) this thread's window of the map instead of the process's (`names_for_test`)
    static TEST_NAMES: std::cell::Cell<Option<&'static Names>> = const { std::cell::Cell::new(None) };
}

/// The map – none while the census is off. (Tests: this thread's window while it has one.)
#[inline]
pub(super) fn names() -> Option<&'static Names> {
    #[cfg(test)]
    if let Some(n) = TEST_NAMES.with(|t| t.get()) {
        return Some(n);
    }
    NAMES.get()
}

/// View writes or copies of `n` descriptors into PC heaps that are not console heaps (counted while
/// the census is on).
#[inline]
pub(super) fn note_outside(n: u64) {
    if let Some(m) = names() {
        m.note_outside(n);
    }
}

/// (tests) a map of its own over places `[lo, lo + len)` – a small array that lives for good.
#[cfg(test)]
pub(super) fn window(lo: u32, len: u32) -> &'static Names {
    let words: Vec<AtomicUsize> = (0..2 * len as usize).map(|_| AtomicUsize::new(0)).collect();
    Box::leak(Box::new(Names::over(lo, Box::leak(words.into_boxed_slice()))))
}

/// (tests) `window(lo, len)` stands in for the process's map on this thread – what the device hooks
/// this thread calls store into – until the guard goes (the suite's threads share the process's).
#[cfg(test)]
pub(super) fn names_for_test(lo: u32, len: u32) -> (&'static Names, impl Drop) {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_NAMES.with(|t| t.set(None));
        }
    }
    let n = window(lo, len);
    TEST_NAMES.with(|t| t.set(Some(n)));
    (n, Restore)
}

// ---- the census --------------------------------------------------------------------------------

/// Where the PC descriptors that name a texture are (a pass's flags): a shared-heap descriptor of a
/// place in use, one in a released range, a title heap's, a shared-heap descriptor of a CPU-only
/// heap's slot not holding its own T# (the title wrote it over).
const SHARED: u8 = 1;
const RELEASED: u8 = 2;
const TITLE: u8 = 4;
const STALE: u8 = 8;

/// What a pass read in the map (V1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Scan {
    /// shared-heap descriptors naming a resource; of them in released ranges, at places of CPU-only
    /// slots not holding their own T#
    g: u64,
    released: u64,
    stale: u64,
    /// title heaps' descriptors naming a resource
    t: u64,
    /// descriptors naming what the map cannot tell
    unknown: u64,
}

/// One pass over the map's places below `next`: each value that names a resource is counted and
/// its texture – `interest` (resource → index of `flags`) – flagged by where it is. `free`: the
/// released ranges (first, count), sorted; `stale`: a bit per place of a CPU-only slot not holding
/// its own T# (`console_heap::cpu_only_stale`).
fn scan(names: &Names, next: u32, free: &[(u32, u32)], stale: &[u64], interest: &HashMap<usize, usize>, flags: &mut [u8]) -> Scan {
    let mut s = Scan::default();
    // (the first released range that does not end at or before the place)
    let mut r = 0usize;
    // (the last value looked up and what it gave: a slot's SRV and UAV, a title heap's and the
    // shared heap's descriptor of a place are mostly the same)
    let mut last: (usize, Option<usize>) = (0, None);
    let end = next.min(names.lo.saturating_add(names.g.len() as u32));
    for i in names.lo..end {
        let k = (i - names.lo) as usize;
        let (gv, tv) = (names.g[k].load(Relaxed), names.t[k].load(Relaxed));
        if gv == 0 && tv == 0 {
            continue;
        }
        while r < free.len() && free[r].0.saturating_add(free[r].1) <= i {
            r += 1;
        }
        let released = r < free.len() && free[r].0 <= i;
        let at_stale = stale.get(i as usize / 64).is_some_and(|&w| (w >> (i % 64)) & 1 != 0);
        for (v, title) in [(gv, false), (tv, true)] {
            if v == 0 {
                continue;
            }
            if v == UNKNOWN {
                s.unknown += 1;
                continue;
            }
            let flag = if title {
                s.t += 1;
                TITLE
            } else {
                s.g += 1;
                if released {
                    s.released += 1;
                    RELEASED
                } else if at_stale {
                    s.stale += 1;
                    STALE
                } else {
                    SHARED
                }
            };
            if v != last.0 {
                last = (v, interest.get(&v).copied());
            }
            if let Some(x) = last.1 {
                flags[x] |= flag;
            }
        }
    }
    s
}

/// A count with its PC bytes and its lazy tiles' bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    n: u64,
    pc: u64,
    tiles: u64,
}

impl Tally {
    fn add(&mut self, pc: u64, tiles: u64) {
        self.n += 1;
        self.pc += pc;
        self.tiles += tiles;
    }
}

/// How a texture is named, from its flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Naming {
    /// by no PC descriptor
    None,
    /// only by a title heap's descriptor (a device copy from it can name it again)
    TitleOnly,
    /// only by shared-heap descriptors in released ranges
    ReleasedOnly,
    /// by no shared-heap descriptor in use but those of CPU-only slots not holding their own T# (and
    /// maybe title heaps' or released ones)
    StaleOnly,
    Named,
}

fn naming(f: u8) -> Naming {
    match f {
        0 => Naming::None,
        TITLE => Naming::TitleOnly,
        RELEASED => Naming::ReleasedOnly,
        f if f & SHARED == 0 && f & STALE != 0 => Naming::StaleOnly,
        _ => Naming::Named,
    }
}

/// What a pass says about the textures (V2: MADE's; V3: the census's of every source).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Census {
    /// MADE's entries, of them no texture (it could not be made)
    made: u64,
    failed: u64,
    /// MADE's textures: their PC bytes (committed ones: a lazy one's memory is its tiles) and
    /// tiles; the lazy ones among them
    all: Tally,
    lazy: u64,
    /// MADE's textures by where the census has them: active, shadowed, retired from it (kept in
    /// step once – `retire_range`), never kept; of those in arenas
    active: u64,
    shadowed: u64,
    retired: u64,
    never: u64,
    arenas: u64,
    /// MADE's textures named by no PC descriptor, by the same four
    unnamed: [Tally; 4],
    /// MADE's textures named only by a title heap's descriptor, only in released ranges, only by
    /// CPU-only slots not holding their own T#
    title_only: Tally,
    released_only: Tally,
    stale_only: Tally,
    /// MADE's textures unnamed in this pass and in the last
    again: Tally,
    /// the census's (every source): active, shadowed; of them named by no PC descriptor; named
    /// only as above
    kept: [Tally; 2],
    kept_unnamed: [Tally; 2],
    kept_title_only: Tally,
    kept_released_only: Tally,
    kept_stale_only: Tally,
}

/// The textures' classes: `made` MADE's copy, `kept` the census's sorted by resource, `tiles`
/// (resource → its lazy tiles), `flag(res)` from the pass (0: named by no PC descriptor), `last`
/// MADE's textures unnamed in the last pass. Also this pass's unnamed MADE textures. PC bytes are
/// the census's (its entry's) if it has the texture, else how it was made; a lazy texture's are 0:
/// its memory is its tiles.
fn classify(made: &[ViewTexture], kept: &[Kept], tiles: &HashMap<usize, u64>, flag: impl Fn(usize) -> u8, last: &HashSet<usize>) -> (Census, HashSet<usize>) {
    let mut c = Census::default();
    let mut unnamed = HashSet::new();
    let tile_bytes = |res: usize| tiles.get(&res).copied().unwrap_or(0) * TILE;
    for k in kept {
        let (pc, t) = (if k.lazy { 0 } else { k.pc }, tile_bytes(k.res));
        let a = k.shadowed as usize;
        c.kept[a].add(pc, t);
        match naming(flag(k.res)) {
            Naming::None => c.kept_unnamed[a].add(pc, t),
            Naming::TitleOnly => c.kept_title_only.add(pc, t),
            Naming::ReleasedOnly => c.kept_released_only.add(pc, t),
            Naming::StaleOnly => c.kept_stale_only.add(pc, t),
            Naming::Named => {}
        }
    }
    for v in made {
        c.made += 1;
        if v.res == 0 {
            c.failed += 1;
            continue;
        }
        let k = kept.binary_search_by_key(&v.res, |k| k.res).ok().map(|i| &kept[i]);
        let lazy = k.map_or_else(|| v.made.is_some_and(|m| m.how == Made::Lazy), |k| k.lazy);
        let pc = if lazy { 0 } else { k.map_or_else(|| v.made.map_or(0, |m| m.pc), |k| k.pc) };
        let t = tile_bytes(v.res);
        c.all.add(pc, t);
        c.lazy += lazy as u64;
        let class = match k {
            Some(k) if !k.shadowed => {
                c.active += 1;
                0
            }
            Some(_) => {
                c.shadowed += 1;
                1
            }
            None if v.made.is_some_and(|m| m.kept) => {
                c.retired += 1;
                2
            }
            None => {
                c.never += 1;
                c.arenas += v.made.is_some_and(|m| m.how == Made::Arena) as u64;
                3
            }
        };
        match naming(flag(v.res)) {
            Naming::None => {
                c.unnamed[class].add(pc, t);
                if last.contains(&v.res) {
                    c.again.add(pc, t);
                }
                unnamed.insert(v.res);
            }
            Naming::TitleOnly => c.title_only.add(pc, t),
            Naming::ReleasedOnly => c.released_only.add(pc, t),
            Naming::StaleOnly => c.stale_only.add(pc, t),
            Naming::Named => {}
        }
    }
    (c, unnamed)
}

/// (tests) A pass over `names` below `next` (`free`: released ranges, sorted) with MADE's textures
/// `made` and an empty census: those named by no PC descriptor (sorted), and how many are named
/// only in released ranges.
#[cfg(test)]
pub(super) fn unnamed_for_test(names: &Names, next: u32, free: &[(u32, u32)], made: &[ViewTexture]) -> (Vec<usize>, u64) {
    let (_, c, unnamed) = pass(names, next, free, &[], made, &[], &HashMap::new(), &HashSet::new());
    let mut u: Vec<usize> = unnamed.into_iter().collect();
    u.sort_unstable();
    (u, c.released_only.n)
}

/// (tests) MADE's textures by where the census `kept` has them – (active, shadowed, retired, never
/// kept) – and how many are counted live (all that are textures).
#[cfg(test)]
pub(super) fn classes_for_test(made: &[ViewTexture], kept: &[Kept]) -> ([u64; 4], u64) {
    let mut k = kept.to_vec();
    k.sort_unstable_by_key(|k| k.res);
    let (c, _) = classify(made, &k, &HashMap::new(), |_| 0, &HashSet::new());
    ([c.active, c.shadowed, c.retired, c.never], c.all.n)
}

/// One pass over `names` (places below `next`; `free` and `stale` as `scan` has them): every
/// texture of `made` and `kept` (sorted by resource) flagged by what names it, then classified –
/// the pass's reading, its census and its unnamed MADE textures.
#[allow(clippy::too_many_arguments)]
fn pass(names: &Names, next: u32, free: &[(u32, u32)], stale: &[u64], made: &[ViewTexture], kept: &[Kept], tiles: &HashMap<usize, u64>, last: &HashSet<usize>) -> (Scan, Census, HashSet<usize>) {
    let mut interest: HashMap<usize, usize> = HashMap::with_capacity(made.len() + kept.len());
    for r in made.iter().map(|v| v.res).chain(kept.iter().map(|k| k.res)).filter(|&r| r != 0 && r != UNKNOWN) {
        let n = interest.len();
        interest.entry(r).or_insert(n);
    }
    let mut flags = vec![0u8; interest.len()];
    let s = scan(names, next, free, stale, &interest, &mut flags);
    let (c, unnamed) = classify(made, kept, tiles, |r| interest.get(&r).map_or(0, |&x| flags[x]), last);
    (s, c, unnamed)
}

// ---- ranges of title addresses (arenas, textures, sparse tiles) ---------------------------------

/// `r` (start, end) as sorted disjoint runs.
fn union(mut r: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    r.retain(|&(a, b)| a < b);
    r.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(r.len());
    for (a, b) in r {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// What two lists of sorted disjoint runs both cover.
fn intersect(a: &[(usize, usize)], b: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < a.len() && j < b.len() {
        let (lo, hi) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        if lo < hi {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// What sorted disjoint runs `a` cover and `b` do not.
fn minus(a: &[(usize, usize)], b: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut j = 0;
    for &(start, end) in a {
        while j < b.len() && b[j].1 <= start {
            j += 1;
        }
        let mut lo = start;
        let mut k = j;
        while k < b.len() && b[k].0 < end && lo < end {
            if b[k].0 > lo {
                out.push((lo, b[k].0));
            }
            lo = lo.max(b[k].1);
            k += 1;
        }
        if lo < end {
            out.push((lo, end));
        }
    }
    out
}

fn bytes(r: &[(usize, usize)]) -> u64 {
    r.iter().map(|&(a, b)| (b - a) as u64).sum()
}

/// V5's numbers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ArenaFigures {
    n: u64,
    sum: u64,
    /// their title addresses as runs
    runs: Vec<(usize, usize)>,
    /// bytes by where an arena's first address is: plain memory, windows 0-3
    by_place: [u64; 5],
    /// sparse tiles mapped under them
    under: u64,
}

/// The arenas (id, first title address, bytes, users): their count, sum, union, places
/// (`window_of`: None plain memory) and the mapped sparse tiles (sorted runs) under them.
fn arena_figures(arenas: &[(u64, usize, usize, u32)], window_of: impl Fn(usize) -> Option<usize>, mapped: &[(usize, usize)]) -> ArenaFigures {
    let mut f = ArenaFigures { n: arenas.len() as u64, ..Default::default() };
    for &(_, base, size, _) in arenas {
        f.sum += size as u64;
        f.by_place[window_of(base).map_or(0, |k| (k + 1).min(4))] += size as u64;
    }
    f.runs = union(arenas.iter().map(|&(_, base, size, _)| (base, base.saturating_add(size))).collect());
    f.under = bytes(&intersect(&f.runs, mapped));
    f
}

/// Arenas whose every user is a views-by-address texture no PC descriptor names – what releasing
/// those would free whole (an arena goes 2 s after its last user, `vram`): (count, bytes).
/// `users` (resource, its arena), `unnamed` the unnamed MADE textures.
fn arenas_of_unnamed(arenas: &[(u64, usize, usize, u32)], users: &[(usize, u64)], unnamed: &HashSet<usize>) -> (u64, u64) {
    let mut by_arena: HashMap<u64, u32> = HashMap::new();
    for &(res, id) in users {
        if unnamed.contains(&res) {
            *by_arena.entry(id).or_default() += 1;
        }
    }
    arenas
        .iter()
        .filter(|&&(id, _, _, users)| users > 0 && by_arena.get(&id).is_some_and(|&n| n >= users))
        .fold((0, 0), |(n, b), &(_, _, size, _)| (n + 1, b + size as u64))
}

/// V7's numbers: sparse tiles mapped; under the textures kept in step, under active ones, under
/// shadowed ones only; under both arenas (`arena_runs`) and textures kept in step.
fn tile_figures(kept: &[Kept], arena_runs: &[(usize, usize)], mapped: &[(usize, usize)]) -> [u64; 5] {
    let runs = |shadowed: bool| union(kept.iter().filter(|k| k.shadowed == shadowed).map(|k| (k.va, k.va.saturating_add(k.size as usize))).collect());
    let (active, shadowed) = (runs(false), runs(true));
    let all = union(active.iter().chain(shadowed.iter()).copied().collect());
    [
        bytes(mapped),
        bytes(&intersect(&all, mapped)),
        bytes(&intersect(&active, mapped)),
        bytes(&intersect(&minus(&shadowed, &active), mapped)),
        bytes(&intersect(&intersect(arena_runs, &all), mapped)),
    ]
}

/// V6's list: up to 8 format pairs, most aliases first (`(first's, alias's) → (aliases, PC bytes)`),
/// or "none"; with the number of pairs and of aliases in all.
fn alias_list(mut pairs: Vec<((u32, u32), u64, u64)>) -> (String, usize, u64) {
    pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let aliases = pairs.iter().map(|p| p.1).sum();
    let list: Vec<String> = pairs.iter().take(8).map(|&((fa, fb), n, pc)| format!("{fa}/{fb} ×{n} ({} MB)", pc >> 20)).collect();
    (if list.is_empty() { "none".to_string() } else { list.join(", ") }, pairs.len(), aliases)
}

// ---- the lines (`XCL_ACTIVITY`, every 10 s; MB = bytes >> 20) ------------------------------------

/// What V1 prints besides the pass's reading.
struct Extent {
    next: u32,
    cap: u32,
    /// descriptors in released ranges, ranges
    freed: u64,
    ranges: usize,
    untracked: u64,
    outside: u64,
    /// places of CPU-only slots not holding their own T# – the title wrote over them, zeroed them or
    /// never wrote them, or XCL put a buffer V#, a CBV, a BVH or a zero T# there (#70 / #71 buffer
    /// views, #17, a shape XCL cannot describe)
    stale: u64,
    ms: u64,
}

fn mb(b: u64) -> u64 {
    b >> 20
}

fn v1(e: &Extent, s: &Scan) -> String {
    format!(
        "view census: the shared heap gave out {} of {} descriptors ({} in {} released ranges); descriptors naming a resource: {} in the shared heap ({} of them in released ranges), {} in the title's heaps; {} naming what the map cannot tell; view writes outside the map: {} into console heaps without a place in the shared heap, {} into heaps that are not console heaps; this census took {} ms; places of CPU-only slots not holding their own T# {}, the shared heap's descriptors there naming a resource {}",
        e.next, e.cap, e.freed, e.ranges, s.g, s.released, s.t, s.unknown, e.untracked, e.outside, e.ms, e.stale, s.stale
    )
}

fn v2(c: &Census, replaced: u64) -> String {
    let u = &c.unnamed;
    format!(
        "view census: views by address: {} textures made ({} could not be), {} MB on the PC, {} lazy with {} MB of tiles; kept in step {} active + {} shadowed, {} retired from the census, {} never kept ({} of them in arenas); named by no PC descriptor: {} active ({} MB, {} MB of tiles), {} shadowed ({} MB, {} MB of tiles), {} retired ({} MB, {} MB of tiles), {} never kept ({} MB, {} MB of tiles); named only by a title heap's descriptor {} ({} MB), only in released ranges {} ({} MB); named only by the shared descriptors of CPU-only slots not holding their own T# {} ({} MB); named by none in the last census too {} ({} MB, {} MB of tiles); made twice at once for one view {} (the first of each lives on outside this count)",
        c.made,
        c.failed,
        mb(c.all.pc),
        c.lazy,
        mb(c.all.tiles),
        c.active,
        c.shadowed,
        c.retired,
        c.never,
        c.arenas,
        u[0].n,
        mb(u[0].pc),
        mb(u[0].tiles),
        u[1].n,
        mb(u[1].pc),
        mb(u[1].tiles),
        u[2].n,
        mb(u[2].pc),
        mb(u[2].tiles),
        u[3].n,
        mb(u[3].pc),
        mb(u[3].tiles),
        c.title_only.n,
        mb(c.title_only.pc),
        c.released_only.n,
        mb(c.released_only.pc),
        c.stale_only.n,
        mb(c.stale_only.pc),
        c.again.n,
        mb(c.again.pc),
        mb(c.again.tiles),
        replaced
    )
}

fn v3(c: &Census) -> String {
    let (k, u) = (&c.kept, &c.kept_unnamed);
    format!(
        "view census: textures kept in step: {} active ({} MB on the PC, {} MB of tiles), {} shadowed ({} MB, {} MB of tiles); named by no PC descriptor: {} active ({} MB, {} MB of tiles), {} shadowed ({} MB, {} MB of tiles); named only by a title heap's descriptor {} ({} MB), only in released ranges {} ({} MB); named only by the shared descriptors of CPU-only slots not holding their own T# {} ({} MB)",
        k[0].n,
        mb(k[0].pc),
        mb(k[0].tiles),
        k[1].n,
        mb(k[1].pc),
        mb(k[1].tiles),
        u[0].n,
        mb(u[0].pc),
        mb(u[0].tiles),
        u[1].n,
        mb(u[1].pc),
        mb(u[1].tiles),
        c.kept_title_only.n,
        mb(c.kept_title_only.pc),
        c.kept_released_only.n,
        mb(c.kept_released_only.pc),
        c.kept_stale_only.n,
        mb(c.kept_stale_only.pc)
    )
}

fn v4(b: &[u64; 7]) -> String {
    format!(
        "view census: lazy-eligible textures committed instead, MB on the PC: format {}, small {}, kind {}, present {}, overhead {}, failed {}, host {}",
        mb(b[0]),
        mb(b[1]),
        mb(b[2]),
        mb(b[3]),
        mb(b[4]),
        mb(b[5]),
        mb(b[6])
    )
}

/// `of_unnamed`: arenas used only by unnamed views-by-address textures (count, bytes) – with the map.
fn v5(f: &ArenaFigures, of_unnamed: Option<(u64, u64)>) -> String {
    let p = &f.by_place;
    let mut l = format!(
        "view census: arenas: {} ({} MB) over {} MB of title addresses; by place: plain memory {} MB, window 0 {} MB, window 1 {} MB, window 2 {} MB, window 3 {} MB; sparse tiles mapped under them {} MB",
        f.n,
        mb(f.sum),
        mb(bytes(&f.runs)),
        mb(p[0]),
        mb(p[1]),
        mb(p[2]),
        mb(p[3]),
        mb(p[4]),
        mb(f.under)
    );
    if let Some((n, b)) = of_unnamed {
        l += &format!("; used only by views-by-address textures no PC descriptor names {n} ({} MB)", mb(b));
    }
    l
}

fn v6(list: &str, pairs: usize, aliases: u64) -> String {
    format!("view census: same-range aliases by console format (the first's/the alias's: aliases, MB on the PC): {list} – {pairs} pairs of formats, {aliases} aliases in all")
}

fn v7(t: &[u64; 5]) -> String {
    format!(
        "view census: sparse tiles mapped {} MB; under textures kept in step {} MB ({} MB under active ones, {} MB under shadowed ones only); under both arenas and textures kept in step {} MB",
        mb(t[0]),
        mb(t[1]),
        mb(t[2]),
        mb(t[3]),
        mb(t[4])
    )
}

/// MADE's textures unnamed in the last pass (the census thread's)
static LAST: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// The census's lines (`host.rs`: every 10 s on `xcl-view-census` – 7 lines, none at any
/// other time): V1-V3 with the map (`on`, a shared heap and its map made), V4-V7 always. Every
/// table is copied under its own lock, one at a time, and worked on with none held.
pub(super) fn lines() -> Vec<String> {
    let t0 = std::time::Instant::now();
    // (in this order: every texture a copy holds was made before the map is read)
    let map = names();
    let mut made = Vec::new();
    let mut replaced = 0;
    if map.is_some() {
        super::real::view_textures(&mut made);
        replaced = super::real::made_replaced();
    }
    let mut kept = Vec::new();
    super::title_textures::snapshot(&mut kept);
    kept.sort_unstable_by_key(|k| k.res);
    let mut first = None;
    let mut unnamed = HashSet::new();
    if let Some(m) = map {
        let mut lazy = Vec::new();
        super::lazy_tex::tiles_by_texture(&mut lazy);
        let tiles: HashMap<usize, u64> = lazy.into_iter().map(|(r, n)| (r, u64::from(n))).collect();
        if let Some((next, cap, free)) = super::console_heap::global_extent() {
            let mut stale = vec![0u64; next as usize / 64 + 1];
            let mut stale_places = 0u64;
            super::console_heap::cpu_only_stale(|i| {
                if let Some(w) = stale.get_mut(i as usize / 64) {
                    if (*w >> (i % 64)) & 1 == 0 {
                        stale_places += 1;
                    }
                    *w |= 1 << (i % 64);
                }
            });
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            let none = HashSet::new();
            let (s, c, now) = pass(m, next, &free, &stale, &made, &kept, &tiles, last.as_ref().unwrap_or(&none));
            unnamed = now.clone();
            *last = Some(now);
            let (untracked, outside) = (m.untracked.load(Relaxed), m.outside.load(Relaxed));
            let freed = free.iter().map(|f| u64::from(f.1)).sum();
            first = Some((Extent { next, cap, freed, ranges: free.len(), untracked, outside, stale: stale_places, ms: 0 }, s, c));
        }
    }
    // (b)-(e)
    let skipped = super::lazy_tex::skip_bytes();
    let mut arenas = Vec::new();
    super::vram::arena_ranges(&mut arenas);
    let mapped = super::sparse::mapped_ranges();
    // (`made`: the census never makes the window – the host's start-up report did, before the title)
    let u = crate::gpu::uma::made();
    let af = arena_figures(&arenas, |a| u.and_then(|u| u.window_of(a)), &mapped);
    let of_unnamed = first.as_ref().map(|_| {
        let mut users = Vec::new();
        super::vram::arena_users(&mut users);
        arenas_of_unnamed(&arenas, &users, &unnamed)
    });
    let (list, pairs, aliases) = alias_list(super::title_textures::alias_pairs());
    let tf = tile_figures(&kept, &af.runs, &mapped);
    let ms = t0.elapsed().as_millis() as u64;
    let mut out = Vec::with_capacity(7);
    if let Some((mut e, s, c)) = first {
        e.ms = ms;
        out.push(v1(&e, &s));
        out.push(v2(&c, replaced));
        out.push(v3(&c));
    }
    out.push(v4(&skipped));
    out.push(v5(&af, of_unnamed));
    out.push(v6(&list, pairs, aliases));
    out.push(v7(&tf));
    out
}

#[cfg(test)]
mod tests {
    use super::super::device_x::MadeAs;
    use super::*;

    const A: usize = 0x7A1E_2A01;
    const B: usize = 0x7A1E_2A02;
    const C: usize = 0x7A1E_2A03;

    fn kept(res: usize, va: usize, size: u64, pc: u64, lazy: bool, shadowed: bool) -> Kept {
        Kept { res, va, size, pc, lazy, shadowed }
    }

    fn made_as(how: Made, pc: u64, kept: bool) -> Option<MadeAs> {
        Some(MadeAs { how, pc, kept })
    }

    /// The flags `pass` gives one texture of interest (`res`) over `names` below `next`.
    fn flags_of(names: &Names, next: u32, free: &[(u32, u32)], stale: &[u64], res: &[usize]) -> (Scan, Vec<u8>) {
        let interest: HashMap<usize, usize> = res.iter().enumerate().map(|(i, &r)| (r, i)).collect();
        let mut flags = vec![0u8; res.len()];
        let s = scan(names, next, free, stale, &interest, &mut flags);
        (s, flags)
    }

    /// A view made in a slot names its texture in the title heap's descriptor; its publication
    /// copies that to the shared heap's; a later view replaces it there in turn (M1, M2).
    #[test]
    fn a_view_and_its_publication_name_the_texture_in_both_heaps() {
        let m = window(0, 64);
        m.title_view(4, false, A);
        assert_eq!(m.at(4), (A, 0), "the title heap's descriptor first");
        m.published(4);
        assert_eq!(m.at(4), (A, A), "then the shared heap's");
        m.title_view(4, false, B);
        m.published(4);
        assert_eq!(m.at(4), (B, B), "a later view replaces it");
        m.title_view(4, true, C);
        assert_eq!((m.at(4), m.at(5)), ((B, B), (C, 0)), "a UAV goes at the place after the SRV's");
        let (_, f) = flags_of(m, 64, &[], &[], &[A, B, C]);
        assert_eq!(f, vec![0, SHARED | TITLE, TITLE], "A unnamed; B in both heaps; C in the title's only");
        // places outside a window are not kept
        let w = window(16, 4);
        w.title_view(15, false, A);
        w.title_view(19, true, A);
        w.published(20);
        assert_eq!((w.at(15), w.at(16), w.at(19), w.at(20)), ((UNKNOWN, UNKNOWN), (0, 0), (0, 0), (UNKNOWN, UNKNOWN)));
    }

    /// A device copy carries both descriptors of a slot – the title heap's and, published, the
    /// shared heap's; a copy from what the map does not see is not known, and counted (M3).
    #[test]
    fn a_device_copy_carries_both_descriptors_of_a_slot() {
        let m = window(0, 64);
        m.title_view(10, false, A);
        m.title_view(10, true, B);
        m.copied(20, 10);
        assert_eq!((m.at(20), m.at(21)), ((A, A), (B, B)));
        m.copied_unknown(30);
        assert_eq!((m.at(30), m.at(31)), ((UNKNOWN, UNKNOWN), (UNKNOWN, UNKNOWN)));
        let (s, f) = flags_of(m, 64, &[], &[], &[A, B]);
        assert_eq!(f, vec![SHARED | TITLE, SHARED | TITLE]);
        assert_eq!(s, Scan { g: 2, released: 0, stale: 0, t: 4, unknown: 4 });
    }

    /// A null view or a buffer's stores what it names: the texture it replaced is named no more
    /// (M4).
    #[test]
    fn a_null_or_buffer_view_unnames_the_texture_it_replaces() {
        let m = window(0, 64);
        let buffer = 0x7A1E_2B00;
        m.title_view(4, false, A);
        m.published(4);
        m.title_view(6, false, A);
        m.published(6);
        m.title_view(4, false, 0);
        m.published(4);
        m.title_view(6, false, buffer);
        m.published(6);
        assert_eq!((m.at(4), m.at(6)), ((0, 0), (buffer, buffer)));
        let (s, f) = flags_of(m, 64, &[], &[], &[A]);
        assert_eq!(f, vec![0], "A unnamed");
        assert_eq!((s.g, s.t), (1, 1), "the buffer's descriptors name a resource");
    }

    /// The resync changes the shared heap's descriptors only, as it does the PC heaps: a cleared
    /// slot leaves its texture named by the title heap's descriptor; a mirrored one names the
    /// source's (M5).
    #[test]
    fn the_resync_changes_the_shared_heap_only() {
        let m = window(0, 64);
        m.title_view(4, false, A);
        m.published(4);
        m.title_view(8, false, B);
        m.published(8);
        m.shared_cleared(4);
        assert_eq!(m.at(4), (A, 0));
        m.shared_copied(12, 8);
        assert_eq!(m.at(12), (0, B), "a T# copied as memory: the shared heap's only");
        let (_, f) = flags_of(m, 64, &[], &[], &[A, B]);
        assert_eq!(f, vec![TITLE, SHARED | TITLE]);
        assert_eq!(naming(f[0]), Naming::TitleOnly);
        // (a source outside a window: not known)
        let w = window(16, 8);
        w.shared_copied(16, 40);
        assert_eq!(w.at(16), (0, UNKNOWN));
    }

    /// A released heap's title heap's descriptors go; the shared heap's stay, counted in released
    /// ranges until a new heap's views (SRV and UAV) overwrite them (M6, M7).
    #[test]
    fn a_released_heap_takes_its_title_descriptors_and_leaves_the_shared_ones_counted_as_released() {
        let m = window(0, 64);
        m.title_view(0, false, A);
        m.published(0);
        m.title_view(0, true, A);
        m.published(1);
        m.heap_gone(0, 16);
        assert_eq!((m.at(0), m.at(1)), ((0, A), (0, A)));
        let (s, f) = flags_of(m, 64, &[(0, 16)], &[], &[A]);
        assert_eq!(f, vec![RELEASED]);
        assert_eq!(naming(f[0]), Naming::ReleasedOnly);
        assert_eq!((s.g, s.released, s.t), (2, 2, 0));
        // a new heap's views there
        m.title_view(0, false, C);
        m.published(0);
        m.title_view(0, true, C);
        m.published(1);
        let (_, f) = flags_of(m, 64, &[], &[], &[A, C]);
        assert_eq!(f, vec![0, SHARED | TITLE], "A unnamed, C named");
        // (a heap's places partly in a window)
        let w = window(8, 8);
        for i in 8..16 {
            w.title_view(i, false, B);
        }
        w.heap_gone(4, 6);
        w.heap_gone(14, 100);
        assert_eq!((8..16).map(|i| w.at(i).0).collect::<Vec<_>>(), [0, 0, B, B, B, B, 0, 0]);
    }

    /// A pass flags each texture by where it is named: the ends of a released range, a place of a
    /// CPU-only slot the title wrote over, runs of one value, values the map cannot tell; places
    /// past `next` are not read (M8, M9).
    #[test]
    fn the_scan_flags_each_texture_once_and_knows_released_ranges_ends() {
        let m = window(0, 64);
        let put = |i: u32, g: usize, t: usize| {
            m.title_view(i, false, g);
            m.published(i);
            m.title_view(i, false, t);
        };
        put(15, A, 0);
        put(16, B, 0);
        put(23, B, 0);
        put(24, C, 0);
        // a run of one value (an SRV/UAV pair, T = G), then another texture, then the first again
        for i in 30..34 {
            put(i, C, C);
        }
        put(34, A, B);
        put(35, C, 0);
        put(40, UNKNOWN, UNKNOWN);
        // places 48 and 49 of a CPU-only slot the title wrote over
        put(48, A, A);
        put(49, A, 0);
        put(60, B, 0);
        let mut stale = vec![0u64; 1];
        stale[0] |= 3 << 48;
        let free = [(16, 8), (50, 2)];
        let (s, f) = flags_of(m, 60, &free, &stale, &[A, B, C]);
        assert_eq!(f, vec![SHARED | STALE | TITLE, RELEASED | TITLE, SHARED | TITLE]);
        assert_eq!(s, Scan { g: 12, released: 2, stale: 2, t: 6, unknown: 2 });
        // only the released range's ends
        let (_, f) = flags_of(m, 64, &[(16, 8)], &[], &[B]);
        assert_eq!(f, vec![SHARED | RELEASED | TITLE], "place 60 is read with next 64");
        let w = window(0, 64);
        w.title_view(23, false, A);
        w.published(23);
        w.title_view(23, false, 0);
        w.title_view(24, false, B);
        w.published(24);
        w.title_view(15, false, C);
        w.published(15);
        w.title_view(15, false, 0);
        let (_, f) = flags_of(w, 64, &[(16, 8)], &[], &[A, B, C]);
        assert_eq!(f, vec![RELEASED, SHARED | TITLE, SHARED]);
        assert_eq!(naming(SHARED | STALE), Naming::Named);
        assert_eq!(naming(STALE | TITLE), Naming::StaleOnly);
        assert_eq!(naming(STALE | RELEASED), Naming::StaleOnly);
        assert_eq!(naming(RELEASED | TITLE), Naming::Named);
    }

    /// MADE's textures by where the census has them – active, shadowed, retired from it (dropped by
    /// `retire_range`, alive in MADE), never kept, in arenas, failed – with the PC bytes from the
    /// census's entry when it has one, else from how they were made, a lazy one's as its tiles; the
    /// unnamed ones in this pass and the last (M10, M11).
    #[test]
    fn views_by_address_are_classified_active_shadowed_retired_and_never_kept() {
        let (d, e, f, g, h) = (0x7A1E_2C01usize, 0x7A1E_2C02usize, 0x7A1E_2C03usize, 0x7A1E_2C04usize, 0x7A1E_2C05usize);
        let made = vec![
            ViewTexture { res: A, made: made_as(Made::Committed, 0x10_0000, true) },
            ViewTexture { res: B, made: made_as(Made::Lazy, 0x40_0000, true) },
            ViewTexture { res: C, made: made_as(Made::Committed, 0x20_0000, true) },
            ViewTexture { res: d, made: made_as(Made::Committed, 0x30_0000, false) },
            ViewTexture { res: e, made: made_as(Made::Arena, 0, false) },
            ViewTexture { res: 0, made: None },
            ViewTexture { res: f, made: made_as(Made::Pages, 0, true) },
            ViewTexture { res: g, made: None },
        ];
        // the census: A active (its own bytes there), B shadowed and lazy, h a texture of the title's
        let mut k = vec![kept(A, 0x1000, 0x1000, 0x50_0000, false, false), kept(B, 0x2000, 0x1000, 0x40_0000, true, true), kept(h, 0x3000, 0x1000, 0x60_0000, false, false)];
        k.sort_unstable_by_key(|k| k.res);
        let tiles: HashMap<usize, u64> = [(B, 3u64)].into_iter().collect();
        let flags: HashMap<usize, u8> = [(f, TITLE), (g, SHARED)].into_iter().collect();
        let last: HashSet<usize> = [A, d].into_iter().collect();
        let (c, unnamed) = classify(&made, &k, &tiles, |r| flags.get(&r).copied().unwrap_or(0), &last);
        assert_eq!((c.made, c.failed, c.all, c.lazy), (8, 1, Tally { n: 7, pc: 0x50_0000 + 0x20_0000 + 0x30_0000, tiles: 3 * TILE }, 1));
        assert_eq!((c.active, c.shadowed, c.retired, c.never, c.arenas), (1, 1, 2, 3, 1), "C and f retired (kept once), d, e and g never");
        assert_eq!(
            c.unnamed,
            [Tally { n: 1, pc: 0x50_0000, tiles: 0 }, Tally { n: 1, pc: 0, tiles: 3 * TILE }, Tally { n: 1, pc: 0x20_0000, tiles: 0 }, Tally { n: 2, pc: 0x30_0000, tiles: 0 }],
            "a census entry's bytes are its own; a retired texture is live and unnamed"
        );
        assert_eq!((c.title_only.n, c.released_only.n, c.stale_only.n), (1, 0, 0));
        assert_eq!(c.again, Tally { n: 2, pc: 0x50_0000 + 0x30_0000, tiles: 0 }, "A and d unnamed in the last pass too");
        assert_eq!(unnamed, [A, B, C, d, e].into_iter().collect());
        assert_eq!(c.kept, [Tally { n: 2, pc: 0x50_0000 + 0x60_0000, tiles: 0 }, Tally { n: 1, pc: 0, tiles: 3 * TILE }]);
        assert_eq!(c.kept_unnamed, c.kept, "none of the census's is named");
        // the census's named only by a title heap's descriptor, only in a released range, only at
        // CPU-only places
        let flags: HashMap<usize, u8> = [(A, TITLE), (B, RELEASED), (h, STALE | TITLE)].into_iter().collect();
        let (c, _) = classify(&made, &k, &tiles, |r| flags.get(&r).copied().unwrap_or(0), &last);
        assert_eq!((c.kept_title_only, c.kept_released_only, c.kept_stale_only), (Tally { n: 1, pc: 0x50_0000, tiles: 0 }, Tally { n: 1, pc: 0, tiles: 3 * TILE }, Tally { n: 1, pc: 0x60_0000, tiles: 0 }));
        assert_eq!(c.kept_unnamed, [Tally::default(); 2]);
    }

    /// The pass over a window: what `pass` reads, flags and classifies, end to end.
    #[test]
    fn a_pass_reads_the_map_and_classifies_what_it_names() {
        let m = window(100, 16);
        m.title_view(100, false, A);
        m.published(100);
        m.title_view(102, true, B);
        m.published(103);
        m.heap_gone(102, 2);
        let made = vec![ViewTexture { res: A, made: made_as(Made::Committed, 0x1000, false) }, ViewTexture { res: B, made: made_as(Made::Committed, 0x2000, false) }, ViewTexture { res: C, made: made_as(Made::Committed, 0x4000, false) }];
        let none = HashSet::new();
        let (s, c, unnamed) = pass(m, 116, &[(102, 2)], &[], &made, &[], &HashMap::new(), &none);
        assert_eq!(s, Scan { g: 2, released: 1, stale: 0, t: 1, unknown: 0 });
        assert_eq!((c.unnamed[3].n, c.released_only.n), (1, 1), "C unnamed, B only in a released range");
        assert_eq!(unnamed, [C].into_iter().collect());
    }

    /// Arenas: their sum, the union of their title addresses, their places, the mapped sparse tiles
    /// under them; those every user of which is an unnamed view-by-address texture.
    #[test]
    fn arena_ranges_give_their_union_their_places_and_the_tiles_under_them() {
        const M: usize = 1 << 20;
        let w = 1usize << 32;
        let arenas = [(1u64, w, 100 * M, 2u32), (2, w + 50 * M, 100 * M, 1), (3, 5 * w + 10 * M, 100 * M, 0)];
        let window_of = |a: usize| (a >= w && a < 5 * w).then(|| (a - w) >> 32);
        let mapped = [(w + 140 * M, w + 160 * M), (5 * w, 5 * w + 20 * M)];
        let f = arena_figures(&arenas, window_of, &mapped);
        assert_eq!((f.n, f.sum, bytes(&f.runs)), (3, 300 * M as u64, 250 * M as u64));
        assert_eq!(f.runs, vec![(w, w + 150 * M), (5 * w + 10 * M, 5 * w + 110 * M)]);
        assert_eq!(f.by_place, [100 * M as u64, 200 * M as u64, 0, 0, 0], "the third in plain memory");
        assert_eq!(f.under, 20 * M as u64, "10 MB under the first two, 10 under the third");
        let users = [(A, 1u64), (B, 1), (C, 2)];
        assert_eq!(arenas_of_unnamed(&arenas, &users, &[A, B, C].into_iter().collect()), (2, 200 * M as u64));
        assert_eq!(arenas_of_unnamed(&arenas, &users, &[A, C].into_iter().collect()), (1, 100 * M as u64), "the first still has B");
        assert_eq!(arenas_of_unnamed(&arenas, &[], &HashSet::new()), (0, 0), "an arena with no users is not counted");
    }

    /// Same-range aliases by console format pair: most aliases first, 8 at most, "none" without.
    #[test]
    fn same_range_aliases_are_counted_by_format_pair() {
        let pairs: Vec<((u32, u32), u64, u64)> = (0..10u32).map(|i| ((i, i + 1), u64::from(i) + 1, u64::from(i) << 20)).collect();
        let (list, n, aliases) = alias_list(pairs);
        assert_eq!(list, "9/10 ×10 (9 MB), 8/9 ×9 (8 MB), 7/8 ×8 (7 MB), 6/7 ×7 (6 MB), 5/6 ×6 (5 MB), 4/5 ×5 (4 MB), 3/4 ×4 (3 MB), 2/3 ×3 (2 MB)");
        assert_eq!((n, aliases), (10, 55));
        assert_eq!(alias_list(vec![((28, 29), 2, 0), ((28, 28), 2, 0)]).0, "28/28 ×2 (0 MB), 28/29 ×2 (0 MB)", "a tie in pair order");
        assert_eq!(alias_list(Vec::new()), ("none".to_string(), 0, 0));
    }

    /// Sparse tiles under textures kept in step: under active ones, under shadowed ones only, under
    /// both arenas and textures; the runs' arithmetic.
    #[test]
    fn tiles_under_textures_split_active_and_shadowed_only() {
        assert_eq!(union(vec![(5, 9), (0, 2), (2, 3), (8, 12), (20, 20)]), vec![(0, 3), (5, 12)]);
        assert_eq!(intersect(&[(0, 10), (20, 30)], &[(5, 25), (28, 40)]), vec![(5, 10), (20, 25), (28, 30)]);
        assert_eq!(minus(&[(0, 10), (20, 30)], &[(2, 4), (6, 22), (25, 26)]), vec![(0, 2), (4, 6), (22, 25), (26, 30)]);
        assert!(minus(&[(0, 10)], &[(0, 10)]).is_empty());
        assert_eq!(minus(&[(0, 10), (12, 14)], &[(5, 13)]), vec![(0, 5), (13, 14)]);
        const T: usize = 0x1_0000;
        let k = [kept(A, 0, 4 * T as u64, 0, false, false), kept(B, 2 * T, 4 * T as u64, 0, false, true), kept(C, 10 * T, 2 * T as u64, 0, false, true)];
        let mapped = [(T, 7 * T), (10 * T, 11 * T)];
        let arena_runs = [(3 * T, 20 * T)];
        // (textures over [0, 6) and [10, 12) tiles: 6 of the 7 mapped tiles; [1, 4) active, [4, 6)
        // and [10, 11) shadowed only; the arena over [3, 20): [3, 6) and [10, 11))
        let t = tile_figures(&k, &arena_runs, &mapped);
        assert_eq!(t, [7 * T as u64, 6 * T as u64, 3 * T as u64, 3 * T as u64, 4 * T as u64]);
    }

    /// The census's lines as they are printed (V1-V7).
    #[test]
    fn the_census_lines_say_what_they_count() {
        let e = Extent { next: 4096, cap: 1 << 21, freed: 512, ranges: 2, untracked: 3, outside: 4, stale: 6, ms: 12 };
        let s = Scan { g: 1000, released: 10, stale: 5, t: 900, unknown: 7 };
        assert_eq!(
            v1(&e, &s),
            "view census: the shared heap gave out 4096 of 2097152 descriptors (512 in 2 released ranges); descriptors naming a resource: 1000 in the shared heap (10 of them in released ranges), 900 in the title's heaps; 7 naming what the map cannot tell; view writes outside the map: 3 into console heaps without a place in the shared heap, 4 into heaps that are not console heaps; this census took 12 ms; places of CPU-only slots not holding their own T# 6, the shared heap's descriptors there naming a resource 5"
        );
        let t = |n: u64| Tally { n, pc: n << 20, tiles: n << 21 };
        let c = Census {
            made: 50,
            failed: 1,
            all: t(49),
            lazy: 9,
            active: 10,
            shadowed: 20,
            retired: 8,
            never: 11,
            arenas: 2,
            unnamed: [t(1), t(2), t(3), t(4)],
            title_only: t(5),
            released_only: t(6),
            stale_only: t(7),
            again: t(8),
            kept: [t(30), t(40)],
            kept_unnamed: [t(11), t(12)],
            kept_title_only: t(13),
            kept_released_only: t(14),
            kept_stale_only: t(15),
        };
        assert_eq!(
            v2(&c, 3),
            "view census: views by address: 50 textures made (1 could not be), 49 MB on the PC, 9 lazy with 98 MB of tiles; kept in step 10 active + 20 shadowed, 8 retired from the census, 11 never kept (2 of them in arenas); named by no PC descriptor: 1 active (1 MB, 2 MB of tiles), 2 shadowed (2 MB, 4 MB of tiles), 3 retired (3 MB, 6 MB of tiles), 4 never kept (4 MB, 8 MB of tiles); named only by a title heap's descriptor 5 (5 MB), only in released ranges 6 (6 MB); named only by the shared descriptors of CPU-only slots not holding their own T# 7 (7 MB); named by none in the last census too 8 (8 MB, 16 MB of tiles); made twice at once for one view 3 (the first of each lives on outside this count)"
        );
        assert_eq!(
            v3(&c),
            "view census: textures kept in step: 30 active (30 MB on the PC, 60 MB of tiles), 40 shadowed (40 MB, 80 MB of tiles); named by no PC descriptor: 11 active (11 MB, 22 MB of tiles), 12 shadowed (12 MB, 24 MB of tiles); named only by a title heap's descriptor 13 (13 MB), only in released ranges 14 (14 MB); named only by the shared descriptors of CPU-only slots not holding their own T# 15 (15 MB)"
        );
        assert_eq!(
            v4(&[1 << 20, 2 << 20, 3 << 20, 4 << 20, 5 << 20, 6 << 20, 7 << 20]),
            "view census: lazy-eligible textures committed instead, MB on the PC: format 1, small 2, kind 3, present 4, overhead 5, failed 6, host 7"
        );
        let f = ArenaFigures { n: 3, sum: 300 << 20, runs: vec![(0, 250 << 20)], by_place: [1 << 20, 2 << 20, 3 << 20, 4 << 20, 5 << 20], under: 20 << 20 };
        let five = "view census: arenas: 3 (300 MB) over 250 MB of title addresses; by place: plain memory 1 MB, window 0 2 MB, window 1 3 MB, window 2 4 MB, window 3 5 MB; sparse tiles mapped under them 20 MB";
        assert_eq!(v5(&f, None), five);
        assert_eq!(v5(&f, Some((2, 64 << 20))), format!("{five}; used only by views-by-address textures no PC descriptor names 2 (64 MB)"));
        assert_eq!(
            v6("28/29 ×2 (1 MB)", 1, 2),
            "view census: same-range aliases by console format (the first's/the alias's: aliases, MB on the PC): 28/29 ×2 (1 MB) – 1 pairs of formats, 2 aliases in all"
        );
        assert_eq!(
            v7(&[5 << 20, 4 << 20, 3 << 20, 1 << 20, 2 << 20]),
            "view census: sparse tiles mapped 5 MB; under textures kept in step 4 MB (3 MB under active ones, 1 MB under shadowed ones only); under both arenas and textures kept in step 2 MB"
        );
        // no prefix of the tools' lines
        for l in [v1(&e, &s), v2(&c, 0), v3(&c), v4(&[0; 7]), v5(&f, None), v6("none", 0, 0), v7(&[0; 5])] {
            assert!(l.starts_with("view census: ") && !l.contains("XCL_SKIP_CS") && !l.contains("video memory:") && !l.contains("title textures made:"), "{l}");
        }
    }

    /// The census's lines from the process's own tables: V4-V7 always, V1-V3 too with the map – the
    /// shared heap made here makes it while the census is on (`EXTRA_ENV=XCL_ACTIVITY=1` in a
    /// process of its own); each table is read under its own lock alone, and each line says what it
    /// is. The census never makes the unified-memory window (`uma::made`): made by it, the window's
    /// line would be on this thread – in a process where nothing made the window before.
    #[test]
    fn the_census_lines_come_from_the_process_s_tables() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
        let shared = unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            super::super::console_heap::shared_heap(dev.as_ref().expect("D3D12 device"))
        };
        assert_eq!(names().is_some(), on() && shared, "the map is made with the shared heap, and only while the census is on");
        let map = names().is_some() && super::super::console_heap::global_extent().is_some();
        let kept = crate::log::kept::keep();
        let l = lines();
        assert!(!kept.take().iter().any(|x| x.starts_with("UMA: ")), "the census made the window");
        drop(kept);
        assert_eq!(l.len(), if map { 7 } else { 4 }, "{l:#?}");
        assert!(l.iter().all(|x| x.starts_with("view census: ")), "{l:#?}");
        if map {
            assert!(l[0].starts_with("view census: the shared heap gave out ") && l[1].starts_with("view census: views by address: ") && l[2].starts_with("view census: textures kept in step: "), "{l:#?}");
        }
        let v4 = l.len() - 4;
        assert!(l[v4].starts_with("view census: lazy-eligible textures committed instead") && l[v4 + 1].starts_with("view census: arenas: ") && l[v4 + 2].starts_with("view census: same-range aliases") && l[v4 + 3].starts_with("view census: sparse tiles mapped"), "{l:#?}");
    }

    /// The switch: off without XCL_ACTIVITY; with it, on unless XCL_VIEW_CENSUS=0 (run in a process
    /// of its own with `EXTRA_ENV` for the other cases). Off, the hooks find no map on threads
    /// without a test window.
    #[test]
    fn the_census_switch_follows_xcl_activity_and_xcl_view_census() {
        let activity = std::env::var_os("XCL_ACTIVITY").is_some();
        let zero = std::env::var("XCL_VIEW_CENSUS").is_ok_and(|v| v.trim() == "0");
        assert_eq!(on(), activity && !zero);
        if !on() {
            assert!(names().is_none(), "no map while the census is off");
        }
        let (w, _guard) = names_for_test(0, 4);
        assert!(names().is_some_and(|n| std::ptr::eq(n, w)), "a test window stands in on its thread");
        note_outside(5);
        assert_eq!(w.counts(), (0, 5));
    }
}
