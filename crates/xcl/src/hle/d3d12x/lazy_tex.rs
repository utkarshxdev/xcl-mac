//! Sampled textures a title places in a GPU view of its memory (`kernelx::mirrors`), made as
//! reserved (tiled) resources that get video memory only for what the title's memory holds.
//!
//! Where reserved textures on the same tiles do not show each other's contents (Apple's
//! D3DMetal, `vram::on_pages`) a sampled title texture is a committed texture of its whole size
//! (`device_x::create_placed_resource_x`). A retail game streams its textures into a 16 GiB GPU
//! view of which it maps a 3.9 GiB pool, page by page: in a world load it placed 32 768 of them
//! in 70 s, 90 % over pages with nothing mapped yet, and Metal's memory grew by 6 GiB in 15 s
//! until the run was stopped.
//!
//! Here such a texture (2D, arrays and cubes, single-sample, no other use, a format of
//! `XCL_TEX_LAZY_FORMATS`, at least `XCL_TEX_LAZY_MIN_KB` on the console) is a reserved resource
//! with no tile mapped when it is made. Its tiles are in groups (`Shape`): each standard mip of
//! each slice, and each slice's packed mips (`XCL_TEX_LAZY_GRAIN=texture`: one group). Before an
//! upload (`title_textures::upload_batches`) the groups that have memory on the title's side – at
//! least half of the bytes of one of their mips in the console's layout lie in 64 KiB pages with
//! memory (`present`) – get tiles from this module's pool heaps, mapped on XCL's upload queue
//! ahead of the copy, and only their subresources are copied; a group with no tiles reads as
//! zero. A copy of the title's GPU work into the texture backs all of it first (`force_all`). A
//! released texture's tiles are parked until every queue is past the mark taken then
//! (`late_release`), and reused after. A texture whose groups got no tiles (none to be had) is
//! uploaded again only once its pool has free tiles for one of the groups it lacks, or may make
//! a heap again (`retries`).
//!
//! No tile of a live texture is ever unmapped. `XCL_TEX_LAZY`: 0 (default) off, 1 textures not
//! wholly present when they are made, 2 every eligible one. `XCL_TEX_LAZY_MAX_OVERHEAD` (1.25):
//! a shape whose tiles would take more than that times its committed size (plus a tile a slice)
//! stays committed; `XCL_TEX_LAZY_MAX_MB` (0: none) caps the pool heaps.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::late_release::Mark;
use crate::hle::xg;
use crate::util::HRESULT;

/// a tile of a reserved resource (64 KiB)
const TILE: u64 = 0x1_0000;
/// tiles of a pool heap: 64 MiB less one tile (D3DMetal adds the heap's alignment to its size:
/// four of these fill one of its 256 MiB blocks)
const HEAP_TILES: u32 = 1023;
/// the GPU-view pages presence is looked for at (`kernelx::PHYS_PAGE_SIZE`)
const PAGE: usize = 0x1_0000;

// --- switches -----------------------------------------------------------------------------

/// Which formats may be lazy.
enum Formats {
    /// the block-compressed ones (BC1 – BC5, BC6H, BC7: no compression metadata on D3DMetal)
    Bc,
    All,
    List(Vec<u32>),
}

impl Formats {
    fn allows(&self, f: u32) -> bool {
        match self {
            Formats::Bc => is_bc(f),
            Formats::All => true,
            Formats::List(l) => l.contains(&f),
        }
    }
}

fn is_bc(f: u32) -> bool {
    matches!(f, 70..=84 | 94..=99)
}

struct Config {
    /// 0 off, 1 textures not wholly present when made, 2 every eligible one
    mode: u8,
    /// tiles in groups by mip (else one group)
    by_mip: bool,
    formats: Formats,
    min_bytes: u64,
    max_overhead: f64,
    /// pool heaps at most (0: no limit)
    max_heaps: usize,
}

/// Tests force a mode (`test_mode`): 0 the environment's, else mode + 1.
static TEST_MODE: AtomicU8 = AtomicU8::new(0);

fn config() -> &'static Config {
    static C: OnceLock<Config> = OnceLock::new();
    C.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_ascii_lowercase()).filter(|v| !v.is_empty());
        let mode = var("XCL_TEX_LAZY").and_then(|v| v.parse::<u8>().ok()).unwrap_or(0).min(2);
        let by_mip = var("XCL_TEX_LAZY_GRAIN").is_none_or(|v| v != "texture");
        let formats = match var("XCL_TEX_LAZY_FORMATS").as_deref() {
            None | Some("bc") => Formats::Bc,
            Some("all") => Formats::All,
            Some(l) => Formats::List(l.split(',').filter_map(|s| s.trim().parse().ok()).collect()),
        };
        let min_bytes = var("XCL_TEX_LAZY_MIN_KB").and_then(|v| v.parse::<u64>().ok()).unwrap_or(128) << 10;
        let max_overhead = var("XCL_TEX_LAZY_MAX_OVERHEAD").and_then(|v| v.parse::<f64>().ok()).filter(|x| *x >= 1.0).unwrap_or(1.25);
        let max_mb = var("XCL_TEX_LAZY_MAX_MB").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let c = Config { mode, by_mip, formats, min_bytes, max_overhead, max_heaps: max_mb.div_ceil(64) };
        if c.mode != 0 {
            crate::xlog_info!(
                "D3D12.X: sampled title textures in GPU views as reserved resources with tiles where the title's memory is (XCL_TEX_LAZY={}; by {}, {} formats, from {} KiB, overhead up to {:.2}, pool {})",
                c.mode,
                if c.by_mip { "mip" } else { "texture" },
                match &c.formats {
                    Formats::Bc => "BC".to_string(),
                    Formats::All => "all".to_string(),
                    Formats::List(l) => format!("{l:?}"),
                },
                c.min_bytes >> 10,
                c.max_overhead,
                if c.max_heaps == 0 { "unlimited".to_string() } else { format!("{} MB at most", c.max_heaps * 64) }
            );
        }
        c
    })
}

fn mode() -> u8 {
    match TEST_MODE.load(Ordering::Relaxed) {
        0 => config().mode,
        m => m - 1,
    }
}

/// Whether lazy textures are made at all (`XCL_TEX_LAZY` not 0).
pub(super) fn enabled() -> bool {
    mode() != 0
}

/// Tests: lazy textures in mode `m` whatever the environment says (None: as it says).
#[cfg(test)]
pub(super) fn test_mode(m: Option<u8>) {
    TEST_MODE.store(m.map_or(0, |m| m + 1), Ordering::Relaxed);
}

/// Tests: the pool heaps a device may have (+1; 0: as `XCL_TEX_LAZY_MAX_MB` says).
static TEST_MAX_HEAPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Pool heaps a device may have (0: no limit).
fn max_heaps() -> usize {
    match TEST_MAX_HEAPS.load(Ordering::Relaxed) {
        0 => config().max_heaps,
        n => n - 1,
    }
}

/// Tests: `device`'s pool may have the heaps it has now and no more (None: as configured), and
/// all but `keep` of its free tiles are taken out (returned: `test_give_back` them).
#[cfg(test)]
pub(super) fn test_full_pool(device: usize, keep: Option<usize>) -> Vec<Tile> {
    let mut g = POOLS.lock().unwrap();
    let Some(p) = g.as_mut().and_then(|m| m.get_mut(&device)) else {
        TEST_MAX_HEAPS.store(0, Ordering::Relaxed);
        return Vec::new();
    };
    match keep {
        None => {
            TEST_MAX_HEAPS.store(0, Ordering::Relaxed);
            Vec::new()
        }
        Some(keep) => {
            TEST_MAX_HEAPS.store(p.heaps.len() + 1, Ordering::Relaxed);
            p.unpark(&|_| true);
            let n = p.free.len().saturating_sub(keep);
            p.take(n, &|_| true).unwrap_or_default()
        }
    }
}

/// Tests: tiles taken out by `test_full_pool` back among the free ones.
#[cfg(test)]
pub(super) fn test_give_back(device: usize, tiles: Vec<Tile>) {
    if let Some(p) = POOLS.lock().unwrap().as_mut().and_then(|m| m.get_mut(&device)) {
        p.give_back(tiles);
    }
}

// --- shapes ---------------------------------------------------------------------------

/// Tiles of a reserved texture that get memory together.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Group {
    /// its first tile in the resource's order of tiles (D3D12: subresource after subresource,
    /// a slice's packed mips after its other mips)
    start: u32,
    tiles: u32,
    /// its subresources (D3D12 order)
    subs: Vec<u32>,
}

/// The tiles of a reserved texture and their groups.
#[derive(Debug, PartialEq, Eq)]
struct Shape {
    total: u32,
    groups: Vec<Group>,
}

/// The groups of a reserved texture of `mips` levels and `array` slices from what
/// GetResourceTiling gives (`total` tiles, its packed mips, every subresource's tiling): per
/// slice a group for each standard mip and one for its packed mips – checked to cover every
/// tile and subresource once, else (and with `by_mip` false) one group of all of them.
fn shape_from_tiling(total: u32, packed: &D3D12_PACKED_MIP_INFO, tilings: &[D3D12_SUBRESOURCE_TILING], mips: u32, array: u32, by_mip: bool) -> Shape {
    let n = (mips * array) as usize;
    let whole = || Shape { total, groups: vec![Group { start: 0, tiles: total, subs: (0..n as u32).collect() }] };
    if !by_mip || total == 0 || tilings.len() != n || n == 0 {
        return whole();
    }
    let std = packed.NumStandardMips as u32;
    let npacked = packed.NumPackedMips as u32;
    if std + npacked != mips || (npacked > 0 && packed.NumTilesForPackedMips == 0) {
        return whole();
    }
    let mut groups = Vec::with_capacity(n);
    for s in 0..array {
        let mut end = None;
        for m in 0..std {
            let t = &tilings[(s * mips + m) as usize];
            let tiles = t.WidthInTiles * t.HeightInTiles as u32 * t.DepthInTiles as u32;
            if t.StartTileIndexInOverallResource == D3D12_PACKED_TILE || tiles == 0 {
                return whole();
            }
            groups.push(Group { start: t.StartTileIndexInOverallResource, tiles, subs: vec![s * mips + m] });
            end = Some(t.StartTileIndexInOverallResource + tiles);
        }
        if npacked > 0 {
            // (a slice's packed mips follow its standard ones; with none, slices of packed
            // tiles follow each other from the first one's start)
            let start = match end {
                Some(e) => e,
                None => packed.StartTileIndexInOverallResource + s * packed.NumTilesForPackedMips,
            };
            groups.push(Group { start, tiles: packed.NumTilesForPackedMips, subs: (std..mips).map(|m| s * mips + m).collect() });
        }
    }
    // every tile once, every subresource once
    let mut by_start: Vec<&Group> = groups.iter().collect();
    by_start.sort_by_key(|g| g.start);
    let mut at = 0u32;
    for g in &by_start {
        if g.start != at {
            return whole();
        }
        at = g.start + g.tiles;
    }
    let mut seen = vec![false; n];
    for s in groups.iter().flat_map(|g| g.subs.iter()) {
        if std::mem::replace(&mut seen[*s as usize], true) {
            return whole();
        }
    }
    if at != total || !seen.iter().all(|&b| b) {
        return whole();
    }
    Shape { total, groups }
}

/// The tiles of reserved texture `res` (made on `dev`) and their groups.
unsafe fn shape_of(dev: &ID3D12Device, res: &ID3D12Resource, by_mip: bool) -> Option<Shape> {
    let d = res.GetDesc();
    let (mips, array) = (d.MipLevels as u32, d.DepthOrArraySize as u32);
    let n = mips * array;
    if n == 0 {
        return None;
    }
    let mut total = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut tile_shape = D3D12_TILE_SHAPE::default();
    let mut count = n;
    let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); n as usize];
    dev.GetResourceTiling(res, Some(&mut total), Some(&mut packed), Some(&mut tile_shape), Some(&mut count), 0, tilings.as_mut_ptr());
    if total == 0 {
        return None;
    }
    tilings.truncate(count as usize);
    Some(shape_from_tiling(total, &packed, &tilings, mips, array, by_mip))
}

/// The bytes of each group of `shape` in the console's layout of `tex` (a 2D texture of `mips`
/// levels): per group the range of each of its mips (offset from the texture's address, bytes;
/// the mips of the console's tail block share it – once). None: not such a texture.
fn console_ranges(tex: &xg::Texture, shape: &Shape, mips: u32) -> Option<Vec<Vec<(usize, usize)>>> {
    let (s, at) = tex.plane_surface(tex.main as u32)?;
    let c = &s.chain;
    if s.depth != 0 || c.levels.len() != mips as usize || mips == 0 {
        return None;
    }
    let level = |slice: usize, m: usize| -> (usize, usize) {
        let base = at as usize + slice * c.slice_bytes;
        let l = &c.levels[m];
        if l.tail.is_some() {
            (base, c.layout.block_bytes)
        } else {
            // levels lie from the smallest to mip 0: a level ends where the next larger begins
            let end = if m == 0 { c.slice_bytes } else { c.levels[m - 1].offset };
            (base + l.offset, end.saturating_sub(l.offset))
        }
    };
    Some(
        shape
            .groups
            .iter()
            .map(|g| {
                let mut r: Vec<(usize, usize)> = g.subs.iter().map(|&sub| level((sub / mips) as usize, (sub % mips) as usize)).filter(|r| r.1 > 0).collect();
                r.sort_unstable();
                r.dedup();
                r
            })
            .collect(),
    )
}

/// Whether at least half of the bytes of `ranges` (offsets from `va`) lie in 64 KiB pages with
/// memory (`has`, by page). A title streams a mip by mapping all of its pages; textures lie side
/// by side, 1 – 2 KiB apart, so a page mapped for one texture's mip tail also holds the end of
/// the texture before it (its level 0): with any page counting, that whole level got tiles for a
/// sliver of it (896 textures backed where 512 had memory, in a test laid out so).
fn present(ranges: &[(usize, usize)], va: usize, has: &mut dyn FnMut(usize) -> bool) -> bool {
    let (mut with, mut all) = (0usize, 0usize);
    for &(off, len) in ranges {
        let (a, b) = (va + off, va + off + len);
        let mut p = a & !(PAGE - 1);
        while p < b {
            let n = (p + PAGE).min(b) - p.max(a);
            all += n;
            if has(p) {
                with += n;
            }
            p += PAGE;
        }
    }
    with > 0 && 2 * with >= all
}

/// Whether a group (`ranges`: its mips' bytes, `console_ranges`) has memory: one of its mips is
/// `present` – a group of several mips (packed ones, a whole texture by `XCL_TEX_LAZY_GRAIN`) is
/// when its small mips are streamed in and its large ones are not yet.
fn group_present(ranges: &[(usize, usize)], va: usize, has: &mut dyn FnMut(usize) -> bool) -> bool {
    ranges.iter().any(|r| present(std::slice::from_ref(r), va, has))
}

// --- the pool of tiles --------------------------------------------------------------------

/// A pool tile: (pool heap, tile in it).
type Tile = (u32, u32);

/// Pool heaps (`H`) and their tiles: free, given out, or parked behind a mark (`M`) until the
/// GPU is past what used them.
struct Pool<H, M> {
    heaps: Vec<H>,
    /// tiles to give out (a stack: a new heap's come in order)
    free: Vec<Tile>,
    /// tiles of released textures, each batch with the mark it waits for, oldest first
    parked: VecDeque<(Vec<Tile>, M)>,
    /// tiles given out and not given back
    used: usize,
}

impl<H, M> Pool<H, M> {
    const fn new() -> Self {
        Pool { heaps: Vec::new(), free: Vec::new(), parked: VecDeque::new(), used: 0 }
    }

    /// Parked tiles whose mark has passed (`passed`) back among the free ones, in order.
    fn unpark(&mut self, passed: &dyn Fn(&M) -> bool) {
        while self.parked.front().is_some_and(|(_, m)| passed(m)) {
            if let Some((t, _)) = self.parked.pop_front() {
                self.free.extend(t.into_iter().rev());
            }
        }
    }

    /// `n` tiles – free ones, after the parked whose mark passed –, or None (none taken).
    fn take(&mut self, n: usize, passed: &dyn Fn(&M) -> bool) -> Option<Vec<Tile>> {
        self.unpark(passed);
        if self.free.len() < n {
            return None;
        }
        let mut t = self.free.split_off(self.free.len() - n);
        t.reverse();
        self.used += n;
        Some(t)
    }

    fn add_heap(&mut self, h: H, tiles: u32) {
        let k = self.heaps.len() as u32;
        self.heaps.push(h);
        self.free.extend((0..tiles).rev().map(|t| (k, t)));
    }

    /// Tiles given out that the GPU may still use until `m` passes.
    fn park(&mut self, tiles: Vec<Tile>, m: M) {
        self.used = self.used.saturating_sub(tiles.len());
        if !tiles.is_empty() {
            self.parked.push_back((tiles, m));
        }
    }

    /// Tiles given out and never used.
    fn give_back(&mut self, tiles: Vec<Tile>) {
        self.used = self.used.saturating_sub(tiles.len());
        self.free.extend(tiles.into_iter().rev());
    }

    fn parked_tiles(&self) -> usize {
        self.parked.iter().map(|(t, _)| t.len()).sum()
    }
}

/// A texture some of whose wanted groups got no tiles: its device, and the tiles of each of
/// those groups, smallest first (the order `back` serves them in).
#[derive(Clone, Debug, PartialEq)]
struct Short {
    res: usize,
    device: usize,
    lacking: Vec<u32>,
}

/// The textures short of tiles, oldest first. One is tried again when its pool can serve it –
/// free tiles enough for one of the groups it lacks, or a heap may be made –, not at every
/// submit: a full pool that cannot grow re-uploaded them all at every submit, and any tiles
/// coming back woke every one of them for one's worth.
struct Shorts(Vec<Short>);

impl Shorts {
    /// `s` is short (again: it keeps its place, with what it lacks now).
    fn note(&mut self, s: Short) {
        match self.0.iter_mut().find(|x| x.res == s.res) {
            Some(x) => *x = s,
            None => self.0.push(s),
        }
    }

    fn forget(&mut self, res: usize) {
        self.0.retain(|x| x.res != res);
    }

    /// Those to try again, oldest first: each one whose pool's free tiles (`free`, what is left
    /// after the older ones) give it at least one of the groups it lacks – it is given them as
    /// `back` will, smallest first while they fit, and they are taken off for the ones after it
    /// –, and one more a device that may make a heap (`grow`: the first is to make it, the
    /// others follow when it has). They stay listed until their upload says what they got.
    fn wake(&mut self, free: &mut HashMap<usize, usize>, grow: &mut HashMap<usize, bool>) -> Vec<usize> {
        let mut out = Vec::new();
        for s in &self.0 {
            let f = free.entry(s.device).or_insert(0);
            let mut left = *f;
            // (smallest first: once one does not fit, the larger ones do not)
            for &t in &s.lacking {
                if t as usize > left {
                    break;
                }
                left -= t as usize;
            }
            if left < *f {
                *f = left;
                out.push(s.res);
            } else if grow.get(&s.device).copied().unwrap_or(false) {
                grow.insert(s.device, false);
                out.push(s.res);
            }
        }
        out
    }
}

/// some texture is short of tiles (`forget_short` returns at once otherwise)
static ANY_SHORT: AtomicBool = AtomicBool::new(false);

static SHORTS: Mutex<Shorts> = Mutex::new(Shorts(Vec::new()));

/// After CreateHeap failed (no video memory), no heap is asked for until then: every upload of a
/// texture short of tiles would ask again.
static NO_HEAPS_UNTIL: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// Whether a heap may be made now for a pool of `heaps` heaps (not at the limit, and not right
/// after CreateHeap failed).
fn may_make_heap(heaps: usize) -> bool {
    let cap = max_heaps();
    (cap == 0 || heaps < cap) && NO_HEAPS_UNTIL.lock().unwrap().is_none_or(|t| std::time::Instant::now() >= t)
}

/// The lazy textures to upload again – some of their groups got no tiles, and their pool can
/// serve them now (`Shorts::wake`; parked tiles whose mark passed are freed first), oldest
/// first: the caller makes them pending and uploads them before the others (what the pool has
/// was counted out for them). Before each refresh.
pub(super) fn retries() -> Vec<usize> {
    if !ANY_SHORT.load(Ordering::Relaxed) {
        return Vec::new();
    }
    if SHORTS.lock().unwrap().0.is_empty() {
        ANY_SHORT.store(false, Ordering::Relaxed);
        return Vec::new();
    }
    let (mut free, mut grow) = (HashMap::new(), HashMap::new());
    if let Some(m) = POOLS.lock().unwrap().as_mut() {
        let progress = super::late_release::progress();
        for (&device, p) in m.iter_mut() {
            p.unpark(&|mk: &Arc<Mark>| progress.passed(mk));
            free.insert(device, p.free.len());
            grow.insert(device, may_make_heap(p.heaps.len()));
        }
    }
    SHORTS.lock().unwrap().wake(&mut free, &mut grow)
}

/// Lazy texture `res` is not to be tried again for tiles it lacked (it is not uploaded now:
/// shadowed, released, nothing of it to back) – listed again if an upload of it comes short.
pub(super) fn forget_short(res: usize) {
    if ANY_SHORT.load(Ordering::Relaxed) {
        SHORTS.lock().unwrap().forget(res);
    }
}

/// The ranges of one UpdateTileMappings call for pool heap `heap` over a resource whose tile i
/// goes to `tiles[i]` (None: left as it is): (mapped, tile offset in the heap, count) – runs of
/// consecutive tiles of the heap, skipped runs for the others.
fn heap_ranges(heap: u32, tiles: &[Option<Tile>]) -> Vec<(bool, u32, u32)> {
    let mut out: Vec<(bool, u32, u32)> = Vec::new();
    for t in tiles {
        let (mine, off) = match *t {
            Some((h, o)) if h == heap => (true, o),
            _ => (false, 0),
        };
        match out.last_mut() {
            Some(r) if mine && r.0 && r.1 + r.2 == off => r.2 += 1,
            Some(r) if !mine && !r.0 => r.2 += 1,
            _ => out.push((mine, off, 1)),
        }
    }
    out
}

// --- the textures ---------------------------------------------------------------------

struct Lazy {
    device: usize,
    shape: Arc<Shape>,
    /// per group: its bytes on the title's side (offsets from the texture's address)
    ranges: Arc<Vec<Vec<(usize, usize)>>>,
    /// per group: its tiles once it has them
    tiles: Vec<Vec<Tile>>,
    /// every group is to have tiles at the next upload (the title's GPU work writes it)
    force: bool,
    /// its console size
    bytes: u64,
    /// per group: its tiles hold no copy of the title's memory yet (mapped, the upload not done)
    uncopied: Vec<bool>,
    /// uploads into new tiles that failed (`failed_upload`)
    failed: u8,
}

// raw COM pointers only; D3D12 heaps are free-threaded
unsafe impl Send for Lazy {}

/// PC texture → its tiles
static LAZY: Mutex<Option<HashMap<usize, Lazy>>> = Mutex::new(None);
/// a lazy texture was made (every other path returns early until then)
static ANY: AtomicBool = AtomicBool::new(false);
/// device → its pool
static POOLS: Mutex<Option<HashMap<usize, Pool<ID3D12Heap, Arc<Mark>>>>> = Mutex::new(None);
/// (width, height, slices, mips, format, grain) → its shape (None: too wasteful as tiles)
type ShapeKey = (u64, u32, u16, u16, i32, bool);
static SHAPES: Mutex<Option<HashMap<ShapeKey, Option<Arc<Shape>>>>> = Mutex::new(None);

/// why a texture eligible by kind was not made lazy, as indices of `SKIPS`
#[derive(Clone, Copy)]
enum Skip {
    Format,
    Small,
    Kind,
    Present,
    Overhead,
    Failed,
    Host,
}
static SKIPS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static MADE: AtomicU64 = AtomicU64::new(0);
static MADE_BYTES: AtomicU64 = AtomicU64::new(0);
/// uploads left out (nothing of the texture's memory there) and their console bytes
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT_BYTES: AtomicU64 = AtomicU64::new(0);
static MAPS: AtomicU64 = AtomicU64::new(0);
static MAP_NANOS: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
/// groups that wanted tiles and got none (no memory for more)
static SHORT: AtomicU64 = AtomicU64::new(0);
static RESIDENCY_CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static RESIDENCY_LEFT_OUT: AtomicU64 = AtomicU64::new(0);

/// the PC's committed size of the textures of each `SKIPS` reason (the view census, with
/// `XCL_ACTIVITY`)
static SKIP_BYTES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

#[cfg(test)]
thread_local! {
    /// (tests) this thread's `SKIP_BYTES`, whether the census is on or not (the suite's threads
    /// share the process's)
    static MY_SKIP_BYTES: std::cell::Cell<[u64; 7]> = const { std::cell::Cell::new([0; 7]) };
}

/// A texture of `pc_size` PC bytes not made lazy for `s`: counted – its bytes too while the census
/// is kept (`title_textures::census_on`: nothing more on the title's thread otherwise).
fn skip(s: Skip, pc_size: u64) -> Option<HRESULT> {
    SKIPS[s as usize].fetch_add(1, Ordering::Relaxed);
    if super::title_textures::census_on() {
        SKIP_BYTES[s as usize].fetch_add(pc_size, Ordering::Relaxed);
    }
    #[cfg(test)]
    MY_SKIP_BYTES.with(|c| {
        let mut v = c.get();
        v[s as usize] += pc_size;
        c.set(v);
    });
    None
}

/// The PC bytes of the textures committed instead of made lazy, by reason (format, small, kind,
/// present, overhead, failed, host) – counted with the census only (`skip`).
pub(super) fn skip_bytes() -> [u64; 7] {
    std::array::from_fn(|k| SKIP_BYTES[k].load(Ordering::Relaxed))
}

/// (resource, tiles it has) of every lazy texture into `out`, copied under the table's lock (the
/// view census, off the title's threads; `stats` makes the same walk).
pub(super) fn tiles_by_texture(out: &mut Vec<(usize, u32)>) {
    if !any() {
        return;
    }
    let g = LAZY.lock().unwrap_or_else(|e| e.into_inner());
    out.extend(g.as_ref().into_iter().flat_map(|m| m.iter()).map(|(&res, l)| (res, l.tiles.iter().map(|t| t.len() as u32).sum())));
}

/// Whether any lazy texture was made.
pub(super) fn any() -> bool {
    ANY.load(Ordering::Relaxed)
}

/// Whether `res` is a lazy texture.
pub(super) fn is_lazy(res: usize) -> bool {
    any() && LAZY.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&res))
}

/// Whether lazy textures can be made on `dev`: tiled resources and resource heaps of tier 2
/// (unmapped tiles read as zero), deferred releases on (tiles of a released texture wait for its
/// mark), console lists off (their copies are not seen). Asked once per device.
unsafe fn device_ok(dev: &ID3D12Device) -> bool {
    static DEVICES: Mutex<Option<HashMap<usize, bool>>> = Mutex::new(None);
    let key = dev.as_raw() as usize;
    if let Some(&ok) = DEVICES.lock().unwrap().as_ref().and_then(|m| m.get(&key)) {
        return ok;
    }
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    let tiers = dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).is_ok()
        && o.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0
        && o.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let ledger = super::late_release::enabled();
    let lists = super::console_list::enabled();
    let ok = tiers && ledger && !lists;
    if !ok {
        crate::xlog_info!(
            "D3D12.X: no lazy title textures on this device (tiled resources tier {}, resource heap tier {}, deferred releases {}, console lists {})",
            o.TiledResourcesTier.0,
            o.ResourceHeapTier.0,
            if ledger { "on" } else { "off" },
            if lists { "on" } else { "off" }
        );
    }
    DEVICES.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, ok);
    ok
}

/// A sampled texture the title places at `va` (`pc`: its PC description, `console` the
/// console's, `pc_size` the PC's committed size of it) as a lazy reserved resource – see the
/// module. None: it is not one (the caller makes it committed). `pages`: (pages with memory,
/// pages) of a range of the title's memory.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn create(
    this: *mut c_void,
    va: usize,
    pc: &D3D12_RESOURCE_DESC,
    console: &[u8; 0x38],
    pc_size: u64,
    state: u32,
    clear: *const c_void,
    riid: *const windows_sys::core::GUID,
    ppv: *mut *mut c_void,
    pages: &dyn Fn(usize, usize) -> (usize, usize),
) -> Option<HRESULT> {
    let mode = mode();
    if mode == 0 {
        return None;
    }
    let c = config();
    if pc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || pc.SampleDesc.Count != 1 || pc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || pc.Flags != D3D12_RESOURCE_FLAG_NONE {
        return skip(Skip::Kind, pc_size);
    }
    if crate::hle::kernelx::mirrors::source(va).is_none() {
        return skip(Skip::Kind, pc_size);
    }
    // (the console's 32-bit 116 / 117 are half floats here: not uploaded as they are)
    let console_format = u32::from_le_bytes(console[0x20..0x24].try_into().unwrap());
    let Ok(tex) = xg::Texture::new(console) else { return skip(Skip::Kind, pc_size) };
    if tex.planes.len() != 1 || tex.texels().is_none_or(|s| s.depth != 0) || matches!(console_format, 116 | 117) {
        return skip(Skip::Kind, pc_size);
    }
    if !c.formats.allows(pc.Format.0 as u32) {
        return skip(Skip::Format, pc_size);
    }
    let size = tex.size();
    if size < c.min_bytes.max(1) {
        return skip(Skip::Small, pc_size);
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    if !device_ok(dev) {
        return skip(Skip::Host, pc_size);
    }
    if mode == 1 {
        let (with, all) = pages(va, size as usize);
        if with == all {
            return skip(Skip::Present, pc_size);
        }
    }
    let key: ShapeKey = (pc.Width, pc.Height, pc.DepthOrArraySize, pc.MipLevels, pc.Format.0, c.by_mip);
    let known = SHAPES.lock().unwrap().get_or_insert_with(HashMap::new).get(&key).cloned();
    if let Some(None) = known {
        return skip(Skip::Overhead, pc_size);
    }
    // reserved textures have the PC's 64 KiB tiles
    let tiled = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..*pc };
    let hr = super::real::dev_create_reserved_resource(this, &tiled as *const _ as usize, state as usize, clear as usize, riid, ppv);
    if hr < 0 || (*ppv).is_null() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: a title texture at {va:#x} ({}x{}x{}, {} mips, format {}) cannot be reserved ({hr:#x}): committed", pc.Width, pc.Height, pc.DepthOrArraySize, pc.MipLevels, pc.Format.0);
        }
        if !(*ppv).is_null() {
            drop(windows::core::IUnknown::from_raw(*ppv));
            *ppv = std::ptr::null_mut();
        }
        return skip(Skip::Failed, pc_size);
    }
    let raw = *ppv;
    let undo = |s: Skip| -> Option<HRESULT> {
        drop(windows::core::IUnknown::from_raw(raw));
        *ppv = std::ptr::null_mut();
        skip(s, pc_size)
    };
    let Some(res) = ID3D12Resource::from_raw_borrowed(&raw) else { return undo(Skip::Failed) };
    let mips = res.GetDesc().MipLevels as u32;
    let shape = match known {
        Some(Some(s)) => s,
        _ => {
            let Some(s) = shape_of(dev, res, c.by_mip) else { return undo(Skip::Failed) };
            let slices = pc.DepthOrArraySize.max(1) as f64;
            let worth = (s.total as f64 * TILE as f64) <= c.max_overhead * pc_size as f64 + slices * TILE as f64;
            let s = worth.then(|| Arc::new(s));
            if s.is_none() {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_info!(
                        "D3D12.X: title textures of {}x{}x{}, {} mips, format {} stay committed: {} tiles of 64 KiB against {} KiB committed",
                        pc.Width, pc.Height, pc.DepthOrArraySize, pc.MipLevels, pc.Format.0, key_tiles(res, dev), pc_size >> 10
                    );
                }
            }
            SHAPES.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, s.clone());
            match s {
                Some(s) => s,
                None => return undo(Skip::Overhead),
            }
        }
    };
    let Some(ranges) = console_ranges(&tex, &shape, mips) else { return undo(Skip::Kind) };
    let lazy = Lazy { device: this as usize, tiles: vec![Vec::new(); shape.groups.len()], shape, ranges: Arc::new(ranges), force: false, bytes: size, uncopied: Vec::new(), failed: 0 };
    LAZY.lock().unwrap().get_or_insert_with(HashMap::new).insert(raw as usize, lazy);
    ANY.store(true, Ordering::Relaxed);
    let n = MADE.fetch_add(1, Ordering::Relaxed) + 1;
    MADE_BYTES.fetch_add(size, Ordering::Relaxed);
    if n == 1 {
        crate::xlog_info!("D3D12.X: first lazy title texture at {va:#x} ({}x{}x{}, {} mips, format {}, {} KiB)", pc.Width, pc.Height, pc.DepthOrArraySize, mips, pc.Format.0, size >> 10);
    }
    Some(hr)
}

/// The tiles of `res` (for a log line).
unsafe fn key_tiles(res: &ID3D12Resource, dev: &ID3D12Device) -> u32 {
    let mut total = 0u32;
    dev.GetResourceTiling(res, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
    total
}

/// Before an upload of lazy texture `res` (at `va`): per group, whether it is to have tiles –
/// it has them, every group is wanted (`force_all`), or it has memory (`group_present`; `has`:
/// whether a page has memory). None: `res` is not lazy (or no longer: released).
pub(super) fn wanted(res: usize, va: usize, has: &mut dyn FnMut(usize) -> bool) -> Option<Vec<bool>> {
    if !any() {
        return None;
    }
    let (ranges, backed, force) = {
        let g = LAZY.lock().unwrap();
        let l = g.as_ref()?.get(&res)?;
        (Arc::clone(&l.ranges), l.tiles.iter().map(|t| !t.is_empty()).collect::<Vec<_>>(), l.force)
    };
    Some(ranges.iter().zip(backed).map(|(r, b)| b || force || group_present(r, va, has)).collect())
}

/// The upload into new tiles of lazy texture `res` failed (the copy was not recorded or not
/// run: they hold what earlier textures left there, `Backed::fresh` has them until a copy
/// lands): whether to upload it again – twice at most.
/// `whole`: that upload was to copy every group with tiles (its memory had changed) – they all
/// wait for a copy again.
pub(super) fn failed_upload(res: usize, whole: bool) -> bool {
    let mut g = LAZY.lock().unwrap();
    let Some(l) = g.as_mut().and_then(|m| m.get_mut(&res)) else { return false };
    if whole {
        l.uncopied = l.tiles.iter().map(|t| !t.is_empty()).collect();
    }
    l.failed = l.failed.saturating_add(1);
    l.failed <= 2
}

/// The upload into lazy texture `res`'s new tiles failed, and the title's GPU work writes it in
/// this submit (a copy or a resolve recorded since the last refresh): what that work writes is
/// its content from now on – no copy of the title's memory goes over it later (what it does not
/// write keeps what earlier textures left).
pub(super) fn drop_uncopied(res: usize) {
    if let Some(l) = LAZY.lock().unwrap().as_mut().and_then(|m| m.get_mut(&res)) {
        l.uncopied.clear();
    }
}

/// Where lazy texture `res` is read from changed (`title_textures::recheck_source`): every group
/// with tiles is to get a copy of the new place's bytes.
pub(super) fn resend(res: usize) {
    if !any() {
        return;
    }
    if let Some(l) = LAZY.lock().unwrap().as_mut().and_then(|m| m.get_mut(&res)) {
        l.uncopied = l.tiles.iter().map(|t| !t.is_empty()).collect();
    }
}

/// The upload of lazy texture `res` with `Backed::fresh` (or more) in its mask ran: its tiles
/// hold the title's texels.
pub(super) fn copied(res: usize) {
    if !any() {
        return;
    }
    if let Some(l) = LAZY.lock().unwrap().as_mut().and_then(|m| m.get_mut(&res)) {
        l.uncopied.clear();
        l.failed = 0;
    }
}

/// An upload of lazy texture `res` (`bytes` on the console) was left out: nothing of it has
/// memory.
pub(super) fn note_left_out(bytes: u64) {
    LEFT_OUT.fetch_add(1, Ordering::Relaxed);
    LEFT_OUT_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// The title's GPU work writes lazy texture `res`: every group is to have tiles at its next
/// upload. Whether some group had none (the caller makes the texture pending).
pub(super) fn force_all(res: usize) -> bool {
    if !any() {
        return false;
    }
    let mut g = LAZY.lock().unwrap();
    let Some(l) = g.as_mut().and_then(|m| m.get_mut(&res)) else { return false };
    if l.tiles.iter().all(|t| !t.is_empty()) {
        return false;
    }
    if !l.force {
        l.force = true;
        FORCED.fetch_add(1, Ordering::Relaxed);
    }
    true
}

/// Pool heaps' tiles for `n` tiles on `dev`: free, parked whose mark passed, or of new heaps.
/// Fewer when no more can be had (`XCL_TEX_LAZY_MAX_MB`, CreateHeap failed).
unsafe fn take_tiles(dev: &ID3D12Device, n: usize) -> Vec<Tile> {
    let key = dev.as_raw() as usize;
    for _ in 0..3 {
        let make = {
            let mut g = POOLS.lock().unwrap();
            let pool = g.get_or_insert_with(HashMap::new).entry(key).or_insert_with(Pool::new);
            let progress = super::late_release::progress();
            let passed = |m: &Arc<Mark>| progress.passed(m);
            if let Some(t) = pool.take(n, &passed) {
                return t;
            }
            let missing = n - pool.free.len();
            let mut make = missing.div_ceil(HEAP_TILES as usize);
            let cap = max_heaps();
            if cap != 0 {
                make = make.min(cap.saturating_sub(pool.heaps.len()));
            }
            if !may_make_heap(pool.heaps.len()) {
                make = 0;
            }
            if make == 0 {
                let have = pool.free.len();
                return pool.take(have, &passed).unwrap_or_default();
            }
            make
        };
        let mut made = Vec::new();
        for _ in 0..make {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: HEAP_TILES as u64 * TILE,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                // (every tile is copied over before it is used)
                Flags: D3D12_HEAP_FLAG_CREATE_NOT_ZEROED | D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            };
            let mut heap: Option<ID3D12Heap> = None;
            match super::title_textures::own_work(|| dev.CreateHeap(&desc, &mut heap)) {
                Ok(()) if heap.is_some() => made.extend(heap),
                r => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 4 {
                        crate::xlog_warn!("D3D12.X: no video memory for more tiles of lazy title textures ({:?})", r.err());
                    }
                    *NO_HEAPS_UNTIL.lock().unwrap() = Some(std::time::Instant::now() + std::time::Duration::from_secs(1));
                    break;
                }
            }
        }
        let mut g = POOLS.lock().unwrap();
        let pool = g.get_or_insert_with(HashMap::new).entry(key).or_insert_with(Pool::new);
        let none = made.is_empty();
        for h in made {
            pool.add_heap(h, HEAP_TILES);
        }
        if none {
            let have = pool.free.len().min(n);
            let progress = super::late_release::progress();
            return pool.take(have, &|m: &Arc<Mark>| progress.passed(m)).unwrap_or_default();
        }
    }
    // (heaps were made but not enough: what there is)
    let mut g = POOLS.lock().unwrap();
    let Some(pool) = g.as_mut().and_then(|m| m.get_mut(&key)) else { return Vec::new() };
    let progress = super::late_release::progress();
    pool.unpark(&|m: &Arc<Mark>| progress.passed(m));
    let have = pool.free.len().min(n);
    pool.take(have, &|m: &Arc<Mark>| progress.passed(m)).unwrap_or_default()
}

/// Map `assign` (tile i of `res` → its pool tile; None: left as it is) on `queue`, one call per
/// pool heap of `heaps`.
unsafe fn map(queue: &ID3D12CommandQueue, res: &ID3D12Resource, heaps: &[(u32, ID3D12Heap)], assign: &[Option<Tile>]) {
    let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
    let region = D3D12_TILE_REGION_SIZE { NumTiles: assign.len() as u32, UseBox: false.into(), ..Default::default() };
    // (the order of every submission: d3d_ops, then the queue's clock – real::q_execute_command_lists)
    let _ops = super::d3d_ops();
    for (h, heap) in heaps {
        let ranges = heap_ranges(*h, assign);
        if !ranges.iter().any(|r| r.0) {
            continue;
        }
        let flags: Vec<D3D12_TILE_RANGE_FLAGS> = ranges.iter().map(|r| if r.0 { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_SKIP }).collect();
        let offsets: Vec<u32> = ranges.iter().map(|r| r.1).collect();
        let counts: Vec<u32> = ranges.iter().map(|r| r.2).collect();
        let t0 = std::time::Instant::now();
        super::late_release::submit(queue.as_raw(), || {
            queue.UpdateTileMappings(
                res,
                1,
                Some(&coord),
                Some(&region),
                heap,
                ranges.len() as u32,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            )
        });
        MAPS.fetch_add(1, Ordering::Relaxed);
        MAP_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// What `back` did for an upload: the subresources with tiles (None: not a lazy texture – all
/// of them; none: a lazy one released meanwhile), those whose tiles hold no copy yet (got them in
/// this call, or an upload into them failed), and whether a wanted group got none.
pub(super) struct Backed {
    pub subs: Option<Vec<bool>>,
    pub fresh: Option<Vec<bool>>,
    pub short: bool,
}

/// Before uploads on `queue` (XCL's upload queue of `dev`): the groups `want` of each lazy
/// texture of `items` that have no tiles yet get them, mapped on `queue` – the copies that
/// follow on it see them, and the title's work after the upload's wait does.
pub(super) unsafe fn back(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: &[(&ID3D12Resource, Option<&[bool]>)]) -> Vec<Backed> {
    // (a lazy texture's upload copies nothing unless it still has its tiles: one released
    // meanwhile – `forget` – parked them, and they may be another texture's already)
    let mut out: Vec<Backed> = items.iter().map(|(_, w)| Backed { subs: w.map(|_| Vec::new()), fresh: w.map(|_| Vec::new()), short: false }).collect();
    if !any() {
        return out;
    }
    // (item, group, its tiles, its first tile) of every group to back
    let mut needs: Vec<(usize, usize, u32, u32)> = Vec::new();
    let mut totals: Vec<u32> = vec![0; items.len()];
    // per item: the tiles of each group it wants and does not get, in the order served
    let mut lacking: Vec<Vec<u32>> = items.iter().map(|_| Vec::new()).collect();
    {
        let g = LAZY.lock().unwrap();
        let Some(m) = g.as_ref() else { return out };
        for (i, (r, want)) in items.iter().enumerate() {
            let (Some(want), Some(l)) = (want, m.get(&(r.as_raw() as usize))) else { continue };
            totals[i] = l.shape.total;
            let first = needs.len();
            for (k, &w) in want.iter().enumerate().take(l.tiles.len()) {
                if w && l.tiles[k].is_empty() {
                    let grp = &l.shape.groups[k];
                    needs.push((i, k, grp.tiles, grp.start));
                }
            }
            // the small groups first: the packed tail and the small mips are what a title
            // streams first; when tiles run short, a texture has its whole chain but its
            // largest mips rather than those alone (and `Shorts::wake` counts them out so)
            needs[first..].sort_by_key(|x| x.2);
        }
    }
    let n: usize = needs.iter().map(|x| x.2 as usize).sum();
    let mut got = if n > 0 { take_tiles(dev, n) } else { Vec::new() };
    // whole groups, in order, while the tiles last; one assignment per texture
    let mut given: Vec<(usize, usize, Vec<Tile>)> = Vec::with_capacity(needs.len());
    let mut by_item: Vec<Vec<Option<Tile>>> = items.iter().map(|_| Vec::new()).collect();
    for &(i, k, t, start) in &needs {
        if got.len() < t as usize {
            SHORT.fetch_add(1, Ordering::Relaxed);
            out[i].short = true;
            lacking[i].push(t);
            continue;
        }
        let rest = got.split_off(t as usize);
        let tiles = std::mem::replace(&mut got, rest);
        let a = &mut by_item[i];
        if a.is_empty() {
            a.resize(totals[i] as usize, None);
        }
        for (j, tile) in tiles.iter().enumerate() {
            if let Some(slot) = a.get_mut(start as usize + j) {
                *slot = Some(*tile);
            }
        }
        given.push((i, k, tiles));
    }
    let key = dev.as_raw() as usize;
    if !got.is_empty() {
        if let Some(p) = POOLS.lock().unwrap().as_mut().and_then(|m| m.get_mut(&key)) {
            p.give_back(got);
        }
    }
    if !given.is_empty() {
        let heaps: Vec<(u32, ID3D12Heap)> = {
            let g = POOLS.lock().unwrap();
            let Some(p) = g.as_ref().and_then(|m| m.get(&key)) else { return out };
            let mut used: Vec<u32> = given.iter().flat_map(|(_, _, t)| t.iter().map(|x| x.0)).collect();
            used.sort_unstable();
            used.dedup();
            used.into_iter().filter_map(|h| p.heaps.get(h as usize).map(|x| (h, x.clone()))).collect()
        };
        for (i, a) in by_item.iter().enumerate() {
            if a.iter().any(|t| t.is_some()) {
                map(queue, items[i].0, &heaps, a);
            }
        }
    }
    // the tiles are the textures' now; what has tiles
    let mut orphans: Vec<Tile> = Vec::new();
    {
        let mut g = LAZY.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        for (i, k, tiles) in given {
            match m.get_mut(&(items[i].0.as_raw() as usize)) {
                Some(l) => {
                    l.tiles[k] = tiles;
                    if l.uncopied.len() != l.tiles.len() {
                        l.uncopied = vec![false; l.tiles.len()];
                    }
                    l.uncopied[k] = true;
                }
                None => orphans.extend(tiles),
            }
        }
        for (i, (r, want)) in items.iter().enumerate() {
            if want.is_none() {
                continue;
            }
            let Some(l) = m.get_mut(&(r.as_raw() as usize)) else { continue };
            let nsubs = l.shape.groups.iter().map(|g| g.subs.len()).sum::<usize>();
            let mut subs = vec![false; nsubs];
            for (k, grp) in l.shape.groups.iter().enumerate() {
                if !l.tiles[k].is_empty() {
                    for &s in &grp.subs {
                        if let Some(x) = subs.get_mut(s as usize) {
                            *x = true;
                        }
                    }
                }
            }
            if l.force && l.tiles.iter().all(|t| !t.is_empty()) {
                l.force = false;
            }
            let mut new = vec![false; nsubs];
            for (k, grp) in l.shape.groups.iter().enumerate() {
                if l.uncopied.get(k).copied().unwrap_or(false) {
                    for &s in &grp.subs {
                        if let Some(x) = new.get_mut(s as usize) {
                            *x = true;
                        }
                    }
                }
            }
            out[i].subs = Some(subs);
            out[i].fresh = Some(new);
        }
    }
    // short ones are tried again when their pool can serve them (`retries`); the others are not
    if ANY_SHORT.load(Ordering::Relaxed) || lacking.iter().any(|l| !l.is_empty()) {
        let mut g = SHORTS.lock().unwrap();
        for (i, (r, want)) in items.iter().enumerate() {
            let res = r.as_raw() as usize;
            if !lacking[i].is_empty() {
                g.note(Short { res, device: key, lacking: std::mem::take(&mut lacking[i]) });
            } else if want.is_some() {
                g.forget(res);
            }
        }
        ANY_SHORT.store(!g.0.is_empty(), Ordering::Relaxed);
    }
    if !orphans.is_empty() {
        // (mapped to a texture that went meanwhile: after the GPU is past this)
        let mark = super::late_release::mark();
        if let Some(p) = POOLS.lock().unwrap().as_mut().and_then(|m| m.get_mut(&key)) {
            p.park(orphans, mark);
        }
    }
    out
}

/// A PC texture was released for good: a lazy one's tiles wait for the GPU to be past now,
/// then go to the next textures.
pub(super) fn forget(res: usize) {
    if !any() {
        return;
    }
    let Some(l) = LAZY.lock().unwrap().as_mut().and_then(|m| m.remove(&res)) else { return };
    forget_short(res);
    let tiles: Vec<Tile> = l.tiles.into_iter().flatten().collect();
    if tiles.is_empty() {
        return;
    }
    let mark = super::late_release::mark();
    if let Some(p) = POOLS.lock().unwrap().as_mut().and_then(|m| m.get_mut(&l.device)) {
        p.park(tiles, mark);
    }
}

/// The title's MakeResident (`evict` false) / Evict of `objects`: those that are not lazy
/// textures (a reserved texture out of Metal's residency set would be used while not resident
/// – a lazy texture is always resident). Counted.
pub(super) fn residency(evict: bool, objects: &[*mut c_void]) -> Vec<*mut c_void> {
    let k = RESIDENCY_CALLS[evict as usize].fetch_add(1, Ordering::Relaxed);
    if k == 0 {
        crate::xlog_info!("D3D12.X: the title calls {} ({} objects)", if evict { "Evict" } else { "MakeResident" }, objects.len());
    }
    if !any() {
        return objects.to_vec();
    }
    let g = LAZY.lock().unwrap();
    let Some(m) = g.as_ref() else { return objects.to_vec() };
    let kept: Vec<*mut c_void> = objects.iter().copied().filter(|&p| !m.contains_key(&(p as usize))).collect();
    RESIDENCY_LEFT_OUT.fetch_add((objects.len() - kept.len()) as u64, Ordering::Relaxed);
    kept
}

/// The lazy textures as text for the activity log (None: off and none made).
pub fn stats() -> Option<String> {
    if mode() == 0 && !any() {
        return None;
    }
    let mb = |b: u64| b >> 20;
    let (live, unbacked, unbacked_bytes, backed, groups) = {
        let g = LAZY.lock().unwrap();
        let mut s = (0usize, 0usize, 0u64, 0usize, 0usize);
        for l in g.as_ref().into_iter().flat_map(|m| m.values()) {
            s.0 += 1;
            let b = l.tiles.iter().filter(|t| !t.is_empty()).count();
            if b == 0 {
                s.1 += 1;
                s.2 += l.bytes;
            }
            s.3 += b;
            s.4 += l.tiles.len();
        }
        s
    };
    let (heaps, free, parked, used) = {
        let g = POOLS.lock().unwrap();
        g.as_ref().into_iter().flat_map(|m| m.values()).fold((0usize, 0usize, 0usize, 0usize), |a, p| (a.0 + p.heaps.len(), a.1 + p.free.len(), a.2 + p.parked_tiles(), a.3 + p.used))
    };
    let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let s = |k: Skip| l(&SKIPS[k as usize]);
    Some(format!(
        "lazy title textures: {} made ({} MB on the console), {live} live, {unbacked} with no tiles ({} MB); tiles {} MB in use, heaps {} MB ({} free, {} parked); groups {backed} of {groups} backed; committed instead: format {}, small {}, kind {}, present {}, overhead {}, failed {}, host {}; uploads left out {} ({} MB); {} tile mappings in {} ms; {} backed whole for GPU writes; {} groups short of tiles; MakeResident {} / Evict {} calls ({} lazy left out)",
        l(&MADE),
        mb(l(&MADE_BYTES)),
        mb(unbacked_bytes),
        mb(used as u64 * TILE),
        heaps as u64 * HEAP_TILES as u64 * TILE >> 20,
        free,
        parked,
        s(Skip::Format),
        s(Skip::Small),
        s(Skip::Kind),
        s(Skip::Present),
        s(Skip::Overhead),
        s(Skip::Failed),
        s(Skip::Host),
        l(&LEFT_OUT),
        mb(l(&LEFT_OUT_BYTES)),
        l(&MAPS),
        l(&MAP_NANOS) / 1_000_000,
        l(&FORCED),
        l(&SHORT),
        l(&RESIDENCY_CALLS[0]),
        l(&RESIDENCY_CALLS[1]),
        l(&RESIDENCY_LEFT_OUT),
    ))
}

/// Tests: (tiles with each group of `res`, its total tiles, groups) – None: not lazy.
#[cfg(test)]
pub(super) fn test_tiles(res: usize) -> Option<(Vec<usize>, u32)> {
    let g = LAZY.lock().unwrap();
    let l = g.as_ref()?.get(&res)?;
    Some((l.tiles.iter().map(|t| t.len()).collect(), l.shape.total))
}

/// Tests: (heaps, free, parked, used) of `device`'s pool.
#[cfg(test)]
pub(super) fn test_pool(device: usize) -> (usize, usize, usize, usize) {
    let g = POOLS.lock().unwrap();
    g.as_ref().and_then(|m| m.get(&device)).map_or((0, 0, 0, 0), |p| (p.heaps.len(), p.free.len(), p.parked_tiles(), p.used))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::texture::{self, Subresource};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::*;

    fn tiling(start: u32, w: u32, h: u16) -> D3D12_SUBRESOURCE_TILING {
        D3D12_SUBRESOURCE_TILING { WidthInTiles: w, HeightInTiles: h, DepthInTiles: 1, StartTileIndexInOverallResource: start }
    }

    fn packed_tile() -> D3D12_SUBRESOURCE_TILING {
        D3D12_SUBRESOURCE_TILING { StartTileIndexInOverallResource: D3D12_PACKED_TILE, ..Default::default() }
    }

    fn packed(std: u8, npacked: u8, tiles: u32, start: u32) -> D3D12_PACKED_MIP_INFO {
        D3D12_PACKED_MIP_INFO { NumStandardMips: std, NumPackedMips: npacked, NumTilesForPackedMips: tiles, StartTileIndexInOverallResource: start }
    }

    /// The bytes committed instead of made lazy go to their own reason, exactly (this thread's
    /// mirror: the process's counts only with the census on – its case in a process of its own with
    /// `EXTRA_ENV=XCL_ACTIVITY=1`, where they grow at least as much) (M18).
    #[test]
    fn committed_instead_bytes_follow_each_reason() {
        let mine = || MY_SKIP_BYTES.with(|c| c.get());
        let (before, all) = (mine(), skip_bytes());
        assert_eq!(skip(Skip::Format, 0x7A1E_2000), None);
        assert_eq!(skip(Skip::Small, 0x10), None);
        let d: Vec<u64> = mine().iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(d, [0x7A1E_2000, 0x10, 0, 0, 0, 0, 0]);
        let now = skip_bytes();
        if super::super::title_textures::census_on() {
            assert!(now[0] - all[0] >= 0x7A1E_2000 && now[1] - all[1] >= 0x10, "counted with the census on");
        } else {
            assert_eq!(now, all, "nothing counted with the census off");
        }
    }

    /// Groups follow the tiling as D3DMetal lays it out (slice after slice, each slice's packed
    /// mips after its standard ones), cover every tile and subresource once, and anything else
    /// is one group.
    #[test]
    fn shape_groups_follow_the_tiling() {
        // 2D, 3 mips: 4 + 1 tiles, 1 packed (1 tile)
        let t = [tiling(0, 2, 2), tiling(4, 1, 1), packed_tile()];
        let s = shape_from_tiling(6, &packed(2, 1, 1, 5), &t, 3, 1, true);
        assert_eq!(s.groups, vec![Group { start: 0, tiles: 4, subs: vec![0] }, Group { start: 4, tiles: 1, subs: vec![1] }, Group { start: 5, tiles: 1, subs: vec![2] }]);
        // the same by texture: one group
        let w = shape_from_tiling(6, &packed(2, 1, 1, 5), &t, 3, 1, false);
        assert_eq!(w.groups, vec![Group { start: 0, tiles: 6, subs: vec![0, 1, 2] }]);
        // 2 slices of 2 mips (2 + packed 1 each)
        let t = [tiling(0, 2, 1), packed_tile(), tiling(3, 2, 1), packed_tile()];
        let s = shape_from_tiling(6, &packed(1, 1, 1, 2), &t, 2, 2, true);
        assert_eq!(s.groups.len(), 4);
        assert_eq!(s.groups[1], Group { start: 2, tiles: 1, subs: vec![1] });
        assert_eq!(s.groups[3], Group { start: 5, tiles: 1, subs: vec![3] });
        // all packed, 6 slices (a small cube) of 2 tiles each
        let t = [packed_tile(); 12];
        let s = shape_from_tiling(12, &packed(0, 2, 2, 0), &t, 2, 6, true);
        assert_eq!(s.groups.len(), 6);
        assert!(s.groups.iter().enumerate().all(|(k, g)| g.start == 2 * k as u32 && g.tiles == 2 && g.subs == vec![2 * k as u32, 2 * k as u32 + 1]));
        // inconsistent: a gap, a total that does not match, counts that do not add up
        let t = [tiling(0, 2, 2), tiling(5, 1, 1), packed_tile()];
        assert_eq!(shape_from_tiling(7, &packed(2, 1, 1, 6), &t, 3, 1, true).groups.len(), 1);
        let t = [tiling(0, 2, 2), tiling(4, 1, 1), packed_tile()];
        assert_eq!(shape_from_tiling(9, &packed(2, 1, 1, 5), &t, 3, 1, true).groups.len(), 1);
        assert_eq!(shape_from_tiling(6, &packed(1, 1, 1, 5), &t, 3, 1, true).groups.len(), 1);
        assert_eq!(shape_from_tiling(6, &packed(2, 1, 0, 5), &t, 3, 1, true).groups.len(), 1);
        // no mips but one level, non-packed: one group per slice
        let t = [tiling(0, 4, 4), tiling(16, 4, 4)];
        let s = shape_from_tiling(32, &packed(1, 0, 0, 0), &t, 1, 2, true);
        assert_eq!(s.groups, vec![Group { start: 0, tiles: 16, subs: vec![0] }, Group { start: 16, tiles: 16, subs: vec![1] }]);
    }

    /// A group's bytes on the console: per slice the mip tail block first, then the levels from
    /// the smallest to mip 0, slices `slice_bytes` apart (`gpu::tiling::Chain`).
    #[test]
    fn console_ranges_follow_the_mip_chain() {
        // BC7 1024² with 11 mips, 64 KB swizzle, 2 slices
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&1024u64.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&1024u32.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&2u16.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&11u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&98u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&0x109u32.to_le_bytes());
        let tex = xg::Texture::new(&d).unwrap();
        let s = tex.texels().unwrap();
        let c = &s.chain;
        let mips = c.levels.len() as u32;
        assert_eq!(mips, 11);
        // one group per subresource
        let groups: Vec<Group> = (0..2 * mips).map(|k| Group { start: k, tiles: 1, subs: vec![k] }).collect();
        let shape = Shape { total: 2 * mips, groups };
        let r = console_ranges(&tex, &shape, mips).unwrap();
        let sb = c.slice_bytes;
        // level 0 is the last part of each slice
        assert_eq!(r[0], vec![(c.levels[0].offset, sb - c.levels[0].offset)]);
        assert_eq!(r[mips as usize], vec![(sb + c.levels[0].offset, sb - c.levels[0].offset)]);
        // level 1 ends where level 0 begins
        assert_eq!(r[1], vec![(c.levels[1].offset, c.levels[0].offset - c.levels[1].offset)]);
        // a level in the tail: the tail block, the slice's first
        let tail = c.levels.iter().position(|l| l.tail.is_some()).unwrap();
        assert_eq!(r[tail], vec![(0, c.layout.block_bytes)]);
        assert_eq!(r[mips as usize + tail], vec![(sb, c.layout.block_bytes)]);
        // the groups' ranges cover each slice once
        let mut all: Vec<(usize, usize)> = r.iter().flatten().copied().collect();
        all.sort_unstable();
        all.dedup();
        let covered: usize = all.iter().map(|x| x.1).sum();
        assert_eq!(covered, 2 * sb);
        // one group of everything: each mip's range (the tail block once a slice), together
        // the texture's whole range
        let whole = Shape { total: 1, groups: vec![Group { start: 0, tiles: 1, subs: (0..2 * mips).collect() }] };
        let w = console_ranges(&tex, &whole, mips).unwrap();
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].len(), 2 * (tail + 1), "{:?}", w[0]);
        assert_eq!(w[0].iter().map(|x| x.1).sum::<usize>(), 2 * sb);
        // such a group has memory when one of its mips has: the small ones streamed in alone
        let va0 = 0x2000_0000;
        let tail_page = |p: usize| p < va0 + c.levels[0].offset;
        assert!(group_present(&w[0], va0, &mut |p| tail_page(p)), "the small mips' pages: the whole texture backed");
        assert!(!present(&w[0], va0, &mut |p| tail_page(p)), "(less than half of all its bytes)");
        assert!(!group_present(&w[0], va0, &mut |_| false));
        // presence: at least half of a group's bytes in pages with memory (level 0: 1 MiB, 16
        // pages from a 1 KiB-aligned address – 17 pages, the first and last partly)
        let ranges = &r[0];
        let va = 0x1000_0400;
        let mut asked = Vec::new();
        assert!(!present(ranges, va, &mut |p| {
            asked.push(p);
            false
        }));
        assert_eq!(asked.len(), 17);
        assert_eq!(asked[0], (va + ranges[0].0) & !(PAGE - 1));
        let last = asked[16];
        assert!(!present(ranges, va, &mut |p| p == last), "a sliver of it (the page it shares with the next texture)");
        assert!(!present(ranges, va, &mut |p| p < asked[7]), "less than half");
        assert!(present(ranges, va, &mut |p| p <= asked[8]), "half");
        assert!(present(ranges, va, &mut |_| true));
        // the tail block, 64 KiB over two pages: the page with most of it is enough
        let tail = &r[c.levels.iter().position(|l| l.tail.is_some()).unwrap()];
        let first = (va + tail[0].0) & !(PAGE - 1);
        assert!(present(tail, va, &mut |p| p == first), "63 KiB of 64");
        assert!(!present(tail, va, &mut |p| p != first), "1 KiB of 64");
    }

    /// A tile is never both free and given out, parked tiles come back only after their mark,
    /// and taking never waits.
    #[test]
    fn pool_gives_each_tile_once_and_reuses_it_only_after_its_mark() {
        let mut p: Pool<u32, u64> = Pool::new();
        let done = std::cell::Cell::new(0u64);
        let passed = |m: &u64| *m <= done.get();
        assert!(p.take(1, &passed).is_none());
        p.add_heap(7, 8);
        let a = p.take(3, &passed).unwrap();
        assert_eq!(a, vec![(0, 0), (0, 1), (0, 2)], "a new heap's tiles in order");
        let b = p.take(5, &passed).unwrap();
        assert!(p.take(1, &passed).is_none(), "8 tiles given out");
        p.park(a.clone(), 3);
        assert!(p.take(1, &passed).is_none(), "parked until mark 3");
        done.set(2);
        assert!(p.take(1, &passed).is_none());
        done.set(3);
        let c = p.take(3, &passed).unwrap();
        assert_eq!(c, a, "the parked tiles again");
        p.give_back(b);
        assert_eq!(p.used, 3);
        // random: never twice, never before the mark
        let mut p: Pool<u32, u64> = Pool::new();
        let mut out: Vec<Vec<Tile>> = Vec::new();
        let mut held: std::collections::HashSet<Tile> = std::collections::HashSet::new();
        let mut parked: Vec<(u64, Vec<Tile>)> = Vec::new();
        let mut seed = 0x1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut clock = 0u64;
        for step in 0..20_000u64 {
            let r = next();
            match r % 4 {
                0 | 1 => {
                    let n = 1 + (r >> 8) as usize % 16;
                    let now = clock;
                    let got = match p.take(n, &|m: &u64| *m <= now) {
                        Some(t) => t,
                        None => {
                            let before = p.heaps.len();
                            p.add_heap(before as u32, 64);
                            p.take(n, &|m: &u64| *m <= now).unwrap()
                        }
                    };
                    for t in &got {
                        assert!(held.insert(*t), "tile {t:?} given twice (step {step})");
                        assert!(!parked.iter().any(|(_, v)| v.contains(t)), "parked tile {t:?} given before its mark");
                    }
                    out.push(got);
                }
                2 if !out.is_empty() => {
                    let k = (r >> 8) as usize % out.len();
                    let t = out.swap_remove(k);
                    for x in &t {
                        held.remove(x);
                    }
                    let mark = clock + 1 + (r >> 20) % 8;
                    parked.push((mark, t.clone()));
                    p.park(t, mark);
                }
                _ => {
                    clock += 1;
                    parked.retain(|(m, _)| *m > clock);
                }
            }
            assert_eq!(p.used, held.len());
        }
        // bounded: at most what was held and in flight at once, in heaps of 64
        assert!(p.heaps.len() * 64 <= (held.len() + p.parked_tiles() + p.free.len()).max(64), "{} heaps", p.heaps.len());
    }

    /// Textures short of tiles are tried again, oldest first, only while their pool's free
    /// tiles give each at least one group it lacks – what it will take (smallest first, while
    /// they fit) is taken off for the ones after it –, plus one a device that may make a heap;
    /// the others wait, in their place.
    #[test]
    fn short_textures_wait_until_their_pool_can_serve_them() {
        let short = |res, device, lacking: &[u32]| Short { res, device, lacking: lacking.to_vec() };
        let mut s = Shorts(Vec::new());
        s.note(short(1, 10, &[16]));
        s.note(short(2, 10, &[1, 1, 4, 16]));
        s.note(short(3, 20, &[4]));
        let (mut free, mut grow) = (HashMap::new(), HashMap::new());
        assert!(s.wake(&mut free, &mut grow).is_empty(), "no free tile, no heap: nothing");
        // 20 tiles: texture 1 takes its 16, texture 2 then its 1 + 1 of the 4 left (not its 4)
        free.insert(10, 20);
        assert_eq!(s.wake(&mut free, &mut grow), vec![1, 2]);
        assert_eq!(free[&10], 2);
        // 3 tiles: not texture 1 (16); texture 2 its two 1s
        free.insert(10, 3);
        assert_eq!(s.wake(&mut free, &mut grow), vec![2]);
        assert_eq!(free[&10], 1);
        // they stay listed, in their place, until an upload says what they got
        assert_eq!(s.0.iter().map(|x| x.res).collect::<Vec<_>>(), vec![1, 2, 3]);
        s.note(short(1, 10, &[4]));
        assert_eq!(s.0.iter().map(|x| x.res).collect::<Vec<_>>(), vec![1, 2, 3], "noted again: same place");
        s.forget(2);
        free.insert(10, 4);
        free.insert(20, 100);
        assert_eq!(s.wake(&mut free, &mut grow), vec![1, 3]);
        // a device that may make a heap: its first texture that no free tile serves goes, to
        // make it; the next ones wait for it
        let mut s = Shorts(vec![short(4, 10, &[64]), short(5, 10, &[64])]);
        let mut free = HashMap::new();
        grow.insert(10, true);
        assert_eq!(s.wake(&mut free, &mut grow), vec![4]);
        s.forget(4);
        s.forget(5);
        assert!(s.0.is_empty());
    }

    /// One call per heap: its tiles in runs, the others and those left as they are skipped.
    #[test]
    fn heap_ranges_map_runs_and_skip_the_rest() {
        let t = [Some((0, 5)), Some((0, 6)), None, Some((1, 2)), Some((0, 7)), Some((0, 9)), None, None];
        assert_eq!(heap_ranges(0, &t), vec![(true, 5, 2), (false, 0, 2), (true, 7, 1), (true, 9, 1), (false, 0, 2)]);
        assert_eq!(heap_ranges(1, &t), vec![(false, 0, 3), (true, 2, 1), (false, 0, 4)]);
        let total: u32 = heap_ranges(0, &t).iter().map(|r| r.2).sum();
        assert_eq!(total, t.len() as u32);
    }

    // --- on the GPU (each format group alone first: Metal ends the process on what it cannot
    // make) ---------------------------------------------------------------------------------

    struct Gpu {
        dev: ID3D12Device,
        queue: ID3D12CommandQueue,
        adapter: IDXGIAdapter3,
    }

    fn gpu() -> Option<Gpu> {
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
            let Ok(adapter) = factory.EnumAdapters1(0) else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return None;
            };
            if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || String::from_utf16_lossy(&d.Description).contains("Basic Render Driver")) {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return None;
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return None;
            };
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).is_err()
                || o.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
                || o.ResourceHeapTier.0 < 2
            {
                crate::gpu::recomp::runner::skip_test("tiled resources tier < 2");
                return None;
            }
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).ok()?;
            let adapter: IDXGIAdapter3 = adapter.cast().ok()?;
            Some(Gpu { dev, queue, adapter })
        }
    }

    impl Gpu {
        fn local(&self) -> u64 {
            let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            unsafe {
                let _ = self.adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut i);
            }
            i.CurrentUsage
        }

        unsafe fn reserved(&self, w: u64, h: u32, array: u16, mips: u16, format: i32) -> Option<ID3D12Resource> {
            let d = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w,
                Height: h,
                DepthOrArraySize: array,
                MipLevels: mips,
                Format: DXGI_FORMAT(format),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            self.dev.CreateReservedResource(&d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).ok()?;
            r
        }

        unsafe fn committed(&self, like: &ID3D12Resource) -> ID3D12Resource {
            let d = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..like.GetDesc() };
            let mut r: Option<ID3D12Resource> = None;
            self.dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            r.unwrap()
        }

        /// Every subresource of `r` as a pattern of `seed` (D3D12 order).
        unsafe fn pattern(&self, r: &ID3D12Resource, seed: u8) -> Vec<Subresource> {
            let d = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..r.GetDesc() };
            let n = d.MipLevels as u32 * d.DepthOrArraySize as u32;
            let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n as usize];
            let mut rows = vec![0u32; n as usize];
            let mut row_bytes = vec![0u64; n as usize];
            self.dev.GetCopyableFootprints(&d, 0, n, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), None);
            (0..n as usize)
                .map(|k| {
                    let (rows, rb) = (rows[k] as usize, row_bytes[k] as usize);
                    let data = (0..rows * rb).map(|i| seed.wrapping_add((k * 37) as u8) ^ (i * 13 + i / 251) as u8 | 1).collect();
                    Subresource { rows, row_bytes: rb, depth: 1, data }
                })
                .collect()
        }

        /// Subresource `sub` of `r` as it holds it (rows of its footprint).
        unsafe fn read(&self, r: &ID3D12Resource, sub: u32) -> Vec<u8> {
            let rd = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..r.GetDesc() };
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
            self.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            texture::wait(&self.dev, &self.queue).unwrap();
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
            for y in 0..rows as usize {
                out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row_bytes as usize));
            }
            rb.Unmap(0, None);
            out
        }

        fn removed(&self) {
            unsafe { self.dev.GetDeviceRemovedReason() }.expect("the device was removed");
        }
    }

    /// A reserved texture of each shape the title streams, in `formats` (the first a typed one;
    /// a typeless one gets views of the others): every group mapped from two pool heaps in turn,
    /// uploaded through `upload_batch`, read back exactly; every kind of view XCL makes of it;
    /// the device never removed.
    fn gate(formats: &[i32], label: &str) {
        let Some(g) = gpu() else { return };
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let shapes: [(&str, u64, u32, u16, u16); 7] = [
                ("2D 256x256, 9 mips", 256, 256, 1, 9),
                ("2D 2048x2048, 12 mips", 2048, 2048, 1, 12),
                ("2D 1024x512, 11 mips", 1024, 512, 1, 11),
                ("2D 1000x600, 10 mips", 1000, 600, 1, 10),
                ("2D 128x128, 8 mips (all packed?)", 128, 128, 1, 8),
                ("array 512x512x4, 10 mips", 512, 512, 4, 10),
                ("cube 256x256x6, 9 mips", 256, 256, 6, 9),
            ];
            let mut pool: Pool<ID3D12Heap, u64> = Pool::new();
            for _ in 0..2 {
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: HEAP_TILES as u64 * TILE,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_CREATE_NOT_ZEROED | D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                };
                let mut h: Option<ID3D12Heap> = None;
                g.dev.CreateHeap(&desc, &mut h).expect("pool heap");
                pool.add_heap(h.unwrap(), HEAP_TILES);
            }
            let heaps: Vec<(u32, ID3D12Heap)> = pool.heaps.iter().enumerate().map(|(k, h)| (k as u32, h.clone())).collect();
            let views: ID3D12DescriptorHeap = g.dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 64, ..Default::default() }).unwrap();
            let step = g.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let mut slot = 0usize;
            let mut round = 0u32;
            for &format in formats {
                for (name, w, h, array, mips) in shapes {
                    let what = format!("{label} format {format} {name}");
                    eprintln!("{what}: reserving");
                    let Some(r) = g.reserved(w, h, array, mips, format) else {
                        panic!("{what}: CreateReservedResource failed");
                    };
                    let shape = shape_of(&g.dev, &r, true).expect("tiling");
                    let mut packed = D3D12_PACKED_MIP_INFO::default();
                    let mut total = 0;
                    g.dev.GetResourceTiling(&r, Some(&mut total), Some(&mut packed), None, None, 0, std::ptr::null_mut());
                    eprintln!(
                        "{what}: {} tiles, {} groups (standard mips {}, packed {} in {} tiles from {}); committed {} KiB",
                        shape.total,
                        shape.groups.len(),
                        packed.NumStandardMips,
                        packed.NumPackedMips,
                        packed.NumTilesForPackedMips,
                        packed.StartTileIndexInOverallResource,
                        g.dev.GetResourceAllocationInfo(0, &[D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..r.GetDesc() }]).SizeInBytes >> 10
                    );
                    // tiles of both heaps in turn, scattered in each (7 and 1023 have no common
                    // factor: no tile twice): one call per heap, runs and skips in each
                    let assign: Vec<Option<Tile>> = (0..shape.total).map(|k| Some((k % 2, (k / 2 + 1 + round * 97) * 7 % HEAP_TILES))).collect();
                    round += 1;
                    map(&g.queue, &r, &heaps, &assign);
                    let subs = g.pattern(&r, format as u8);
                    let failed = texture::upload_batch(&g.dev, &g.queue, &[(r.clone(), subs.clone(), vec![D3D12_RESOURCE_STATE_COMMON])]).expect("upload");
                    assert!(failed.is_empty(), "{what}: {failed:?}");
                    for (k, s) in subs.iter().enumerate() {
                        let got = g.read(&r, k as u32);
                        assert!(got == s.data, "{what}: subresource {k} differs ({} of {} bytes)", got.iter().zip(&s.data).filter(|(x, y)| x != y).count(), s.data.len());
                    }
                    g.removed();
                    // the views XCL makes: the texture's own, its slices, a cube as a cube
                    // array, and for a typeless texture each typed format of the group
                    let typed: Vec<i32> = if formats.len() > 1 && format == formats[formats.len() - 1] { formats[..formats.len() - 1].to_vec() } else { vec![format] };
                    for f in typed {
                        let mut v = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT(f), Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
                        let kinds: Vec<D3D12_SHADER_RESOURCE_VIEW_DESC> = if array == 6 {
                            vec![
                                D3D12_SHADER_RESOURCE_VIEW_DESC { ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MostDetailedMip: 0, MipLevels: u32::MAX, First2DArrayFace: 0, NumCubes: 1, ResourceMinLODClamp: 0.0 } }, ..v },
                                D3D12_SHADER_RESOURCE_VIEW_DESC { ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MostDetailedMip: 0, MipLevels: u32::MAX, FirstArraySlice: 0, ArraySize: 6, PlaneSlice: 0, ResourceMinLODClamp: 0.0 } }, ..v },
                            ]
                        } else if array > 1 {
                            vec![D3D12_SHADER_RESOURCE_VIEW_DESC { ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MostDetailedMip: 0, MipLevels: u32::MAX, FirstArraySlice: 0, ArraySize: array as u32, PlaneSlice: 0, ResourceMinLODClamp: 0.0 } }, ..v }]
                        } else {
                            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                            v.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: u32::MAX, PlaneSlice: 0, ResourceMinLODClamp: 0.0 } };
                            vec![v, D3D12_SHADER_RESOURCE_VIEW_DESC { Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 1, MipLevels: 2, PlaneSlice: 0, ResourceMinLODClamp: 1.0 } }, ..v }]
                        };
                        for k in kinds {
                            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: views.GetCPUDescriptorHandleForHeapStart().ptr + (slot % 64) * step };
                            slot += 1;
                            g.dev.CreateShaderResourceView(&r, Some(&k), cpu);
                        }
                    }
                    g.removed();
                    eprintln!("{what}: ok");
                }
            }
        }
    }

    #[test]
    fn gate_bc1_reserved_textures_map_upload_and_read_back() {
        gate(&[71, 72, 70], "BC1");
    }

    #[test]
    fn gate_bc2_reserved_textures_map_upload_and_read_back() {
        gate(&[74, 75, 73], "BC2");
    }

    #[test]
    fn gate_bc3_reserved_textures_map_upload_and_read_back() {
        gate(&[77, 78, 76], "BC3");
    }

    #[test]
    fn gate_bc4_reserved_textures_map_upload_and_read_back() {
        gate(&[80, 81, 79], "BC4");
    }

    #[test]
    fn gate_bc5_reserved_textures_map_upload_and_read_back() {
        gate(&[83, 84, 82], "BC5");
    }

    #[test]
    fn gate_bc6h_reserved_textures_map_upload_and_read_back() {
        gate(&[95, 96, 94], "BC6H");
    }

    #[test]
    fn gate_bc7_reserved_textures_map_upload_and_read_back() {
        gate(&[98, 99, 97], "BC7");
    }

    #[test]
    fn gate_rgba8_reserved_textures_map_upload_and_read_back() {
        gate(&[28, 29, 27], "RGBA8");
    }

    /// Mip by mip: a group mapped alone holds what was copied into it and the others read as
    /// zero; a copy to a subresource with no tiles goes nowhere; tiles of a released texture
    /// serve the next one.
    #[test]
    fn gate_groups_map_one_by_one() {
        let Some(g) = gpu() else { return };
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut pool: Pool<ID3D12Heap, u64> = Pool::new();
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: HEAP_TILES as u64 * TILE,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_CREATE_NOT_ZEROED | D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            };
            let mut h: Option<ID3D12Heap> = None;
            g.dev.CreateHeap(&desc, &mut h).unwrap();
            pool.add_heap(h.unwrap(), HEAP_TILES);
            let heaps: Vec<(u32, ID3D12Heap)> = vec![(0, pool.heaps[0].clone())];
            for (w, h, array, mips, format, label) in [(1024u64, 1024u32, 1u16, 11u16, 98, "BC7 1024² 11 mips"), (512, 512, 4, 10, 71, "BC1 512² x4 10 mips"), (256, 256, 6, 9, 77, "BC3 cube 256² 9 mips")] {
                let r = g.reserved(w, h, array, mips, format).expect("reserved");
                let shape = shape_of(&g.dev, &r, true).unwrap();
                assert!(shape.groups.len() > 1, "{label}: groups by mip ({} tiles)", shape.total);
                let subs = g.pattern(&r, 0x5A);
                let nsubs = subs.len();
                // the groups in an order that is not the tiles' (the last first)
                let mut order: Vec<usize> = (0..shape.groups.len()).collect();
                order.reverse();
                let third = order.len() / 3;
                order.rotate_left(third);
                let mut backed = vec![false; nsubs];
                let mut taken: Vec<Vec<Tile>> = Vec::new();
                for (step, &k) in order.iter().enumerate() {
                    let grp = &shape.groups[k];
                    let tiles = pool.take(grp.tiles as usize, &|_| true).unwrap();
                    let mut assign = vec![None; shape.total as usize];
                    for (j, t) in tiles.iter().enumerate() {
                        assign[grp.start as usize + j] = Some(*t);
                    }
                    map(&g.queue, &r, &heaps, &assign);
                    taken.push(tiles);
                    for &s in &grp.subs {
                        backed[s as usize] = true;
                    }
                    // the whole texture uploaded, as for a texture whose memory came: copies
                    // only into what has tiles
                    let mask: Vec<bool> = backed.clone();
                    let failed = texture::upload_batch_masked(&g.dev, &g.queue, &[(r.clone(), subs.clone(), vec![D3D12_RESOURCE_STATE_COMMON])], &[Some(mask)]).unwrap();
                    assert!(failed.is_empty());
                    if step % 3 == 0 || step + 1 == order.len() {
                        for (s, sub) in subs.iter().enumerate() {
                            let got = g.read(&r, s as u32);
                            if backed[s] {
                                assert!(got == sub.data, "{label}: step {step}: subresource {s} (backed) differs");
                            } else {
                                assert!(got.iter().all(|&b| b == 0), "{label}: step {step}: subresource {s} (no tiles) is not zero");
                            }
                        }
                    }
                    g.removed();
                }
                // a copy into a texture with no tiles at all goes nowhere and harms nothing
                let bare = g.reserved(w, h, array, mips, format).unwrap();
                let failed = texture::upload_batch(&g.dev, &g.queue, &[(bare.clone(), subs.clone(), vec![D3D12_RESOURCE_STATE_COMMON])]).unwrap();
                assert!(failed.is_empty());
                assert!(g.read(&bare, 0).iter().all(|&b| b == 0), "{label}: a texture with no tiles reads as zero");
                g.removed();
                // the tiles of a released texture serve the next one
                drop(r);
                texture::wait(&g.dev, &g.queue).unwrap();
                let next = g.reserved(w, h, array, mips, format).unwrap();
                let mut assign = vec![None; shape.total as usize];
                for (k, tiles) in order.iter().zip(&taken) {
                    let grp = &shape.groups[*k];
                    for (j, t) in tiles.iter().enumerate() {
                        assign[grp.start as usize + j] = Some(*t);
                    }
                }
                map(&g.queue, &next, &heaps, &assign);
                let other = g.pattern(&next, 0xC3);
                texture::upload_batch(&g.dev, &g.queue, &[(next.clone(), other.clone(), vec![D3D12_RESOURCE_STATE_COMMON])]).unwrap();
                for (s, sub) in other.iter().enumerate() {
                    assert!(g.read(&next, s as u32) == sub.data, "{label}: reused tiles: subresource {s} differs");
                }
                for t in taken {
                    pool.give_back(t);
                }
                g.removed();
                eprintln!("{label}: ok");
            }
        }
    }

    /// Reserved textures with no tiles cost next to nothing; tiles cost their size; making one
    /// is quick.
    #[test]
    fn gate_unbacked_reserved_textures_cost_little() {
        let Some(g) = gpu() else { return };
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let before = g.local();
            let t0 = std::time::Instant::now();
            let made: Vec<ID3D12Resource> = (0..1024).map(|_| g.reserved(1024, 1024, 1, 11, 98).expect("reserved")).collect();
            let per = t0.elapsed().as_secs_f64() * 1e6 / 1024.0;
            let after = g.local();
            let grew = after.saturating_sub(before);
            eprintln!("1024 reserved BC7 1024² textures with no tiles: +{} MiB local video memory, {per:.0} µs each", grew >> 20);
            let shape = shape_of(&g.dev, &made[0], true).unwrap();
            // their tiles: 128 of them backed whole
            let mut pool: Pool<ID3D12Heap, u64> = Pool::new();
            let need = 128 * shape.total as usize;
            let heaps_n = need.div_ceil(HEAP_TILES as usize);
            let t1 = std::time::Instant::now();
            for _ in 0..heaps_n {
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: HEAP_TILES as u64 * TILE,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_CREATE_NOT_ZEROED | D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                };
                let mut h: Option<ID3D12Heap> = None;
                g.dev.CreateHeap(&desc, &mut h).unwrap();
                pool.add_heap(h.unwrap(), HEAP_TILES);
            }
            let heaps: Vec<(u32, ID3D12Heap)> = pool.heaps.iter().enumerate().map(|(k, h)| (k as u32, h.clone())).collect();
            let with_heaps = g.local();
            let t2 = std::time::Instant::now();
            for r in made.iter().take(128) {
                let tiles = pool.take(shape.total as usize, &|_| true).unwrap();
                let assign: Vec<Option<Tile>> = tiles.into_iter().map(Some).collect();
                map(&g.queue, r, &heaps, &assign);
            }
            texture::wait(&g.dev, &g.queue).unwrap();
            let per_map = t2.elapsed().as_secs_f64() * 1e3 / 128.0;
            let mapped = g.local();
            eprintln!(
                "{} pool heaps of 64 MiB: +{} MiB in {} ms; 128 textures of {} tiles mapped: +{} MiB more, {per_map:.2} ms a texture",
                heaps_n,
                with_heaps.saturating_sub(after) >> 20,
                t1.elapsed().as_millis(),
                shape.total,
                mapped.saturating_sub(with_heaps) >> 20
            );
            assert!(grew < 64 << 20, "1024 reserved textures with no tiles took {} MiB", grew >> 20);
            g.removed();
        }
    }

    /// Copies between a reserved texture and a committed one, both ways, give the same bytes;
    /// a copy out of a group with no tiles gives zeros.
    #[test]
    fn gate_copies_between_reserved_and_committed_textures() {
        let Some(g) = gpu() else { return };
        let _clocks = super::super::late_release::TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut pool: Pool<ID3D12Heap, u64> = Pool::new();
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: HEAP_TILES as u64 * TILE,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_CREATE_NOT_ZEROED | D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            };
            let mut h: Option<ID3D12Heap> = None;
            g.dev.CreateHeap(&desc, &mut h).unwrap();
            pool.add_heap(h.unwrap(), HEAP_TILES);
            let heaps: Vec<(u32, ID3D12Heap)> = vec![(0, pool.heaps[0].clone())];
            let r = g.reserved(512, 512, 1, 10, 98).unwrap();
            let shape = shape_of(&g.dev, &r, true).unwrap();
            let all = pool.take(shape.total as usize, &|_| true).unwrap();
            map(&g.queue, &r, &heaps, &all.iter().copied().map(Some).collect::<Vec<_>>());
            let c = g.committed(&r);
            let subs = g.pattern(&c, 0x33);
            texture::upload_batch(&g.dev, &g.queue, &[(c.clone(), subs.clone(), vec![D3D12_RESOURCE_STATE_COMMON])]).unwrap();
            let copy = |dst: &ID3D12Resource, src: &ID3D12Resource, whole: bool| {
                let alloc: ID3D12CommandAllocator = g.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = g.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                if whole {
                    list.CopyResource(dst, src);
                } else {
                    for k in 0..subs.len() as u32 {
                        let d = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(dst), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k } };
                        let s = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(src), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k } };
                        list.CopyTextureRegion(&d, 0, 0, 0, &s, None);
                    }
                }
                list.Close().unwrap();
                g.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&g.dev, &g.queue).unwrap();
            };
            for whole in [true, false] {
                copy(&r, &c, whole);
                for (k, s) in subs.iter().enumerate() {
                    assert!(g.read(&r, k as u32) == s.data, "committed → reserved ({}): subresource {k}", if whole { "CopyResource" } else { "CopyTextureRegion" });
                }
                let back = g.committed(&r);
                copy(&back, &r, whole);
                for (k, s) in subs.iter().enumerate() {
                    assert!(g.read(&back, k as u32) == s.data, "reserved → committed ({}): subresource {k}", if whole { "CopyResource" } else { "CopyTextureRegion" });
                }
                g.removed();
            }
            // a reserved texture with only its last group backed: out of it, zeros elsewhere
            let part = g.reserved(512, 512, 1, 10, 98).unwrap();
            let last = shape.groups.last().unwrap().clone();
            let tiles = pool.take(last.tiles as usize, &|_| true).unwrap();
            let mut assign = vec![None; shape.total as usize];
            for (j, t) in tiles.iter().enumerate() {
                assign[last.start as usize + j] = Some(*t);
            }
            map(&g.queue, &part, &heaps, &assign);
            let mut mask = vec![false; subs.len()];
            for &s in &last.subs {
                mask[s as usize] = true;
            }
            texture::upload_batch_masked(&g.dev, &g.queue, &[(part.clone(), subs.clone(), vec![D3D12_RESOURCE_STATE_COMMON])], &[Some(mask.clone())]).unwrap();
            let out = g.committed(&part);
            copy(&out, &part, true);
            for (k, s) in subs.iter().enumerate() {
                let got = g.read(&out, k as u32);
                if mask[k] {
                    assert!(got == s.data, "partly backed → committed: subresource {k} (backed)");
                } else {
                    assert!(got.iter().all(|&b| b == 0), "partly backed → committed: subresource {k} (no tiles) not zero");
                }
            }
            g.removed();
        }
    }
}
