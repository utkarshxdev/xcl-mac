//! The root views of the console programs `XCL_SKIP_CS` skips: where the memory they name lives
//! (diagnostics – nothing here changes what the GPU is given).
//!
//! Run 65 keeps the VFX heap defrag trio skipped (`bind::skip_cs`): in runs 61-62 they hung the
//! GPU. On a Mac the title's GPU heaps are plain memory, not unified memory: views of buffers there
//! get an empty V#, translated stores there are dropped, and an ExecuteIndirect reads its arguments
//! from a PC buffer nobody fills. A later patch places the title's GPU-used allocations at addresses
//! in unified memory's windows, and must know where these programs' views live.
//!
//! So at a listed program's first 2 skips – 16 in the process – its root arguments are logged as
//! `bind::trace_fullscreen` reads them: the constants, each root descriptor and the first 8 slots
//! of each descriptor table (`TABLE_SLOTS`: XCL keeps no record of the slots a translated program
//! reads). Each view: its descriptor decoded (`desc::buffer`, `desc::image`), where its memory is
//! (`Where`: a window of unified memory, a buffer the title placed with a PC resource of its own,
//! GPU-visible title memory kernelx knows, other memory as VirtualQuery sees it, no title address),
//! who wrote it (`console_heap::peek`: a view XCL made in that slot – an empty V# with the memory it
//! would have named –, or the title's own bytes: its own descriptors, its copies of slots) and, for
//! memory outside unified memory, the first 16 bytes the CPU sees there (`cpu_bytes`: a copy by
//! ReadProcessMemory – title memory is never read here). Every line starts
//! `D3D12.X: XCL_SKIP_CS: <hash>` – run65_events.sh shows each line holding `XCL_SKIP_CS` – and
//! stays under 480 bytes (`LINE_MAX`).
//!
//! On whenever `XCL_SKIP_CS` lists programs; `XCL_SKIP_CS_ROOTS=0`: off, and so is XCL's record
//! of the views it writes (`console_heap::write_view`), kept only for these lines – until the last
//! of them is logged (`recording`). A listed program whose stand-in is not built yet is logged at
//! its skips as unbuilt too (`Pipeline::Unbuilt`: B-1 skips its work before `skip_cs` sees it).
//! `skip_cs` runs inside the title's command list calls: nothing here panics on what it reads,
//! holds a lock across a D3D12 or Wine call, or costs more than a look past a program's first skips.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use super::console_heap::Writer;
use super::console_list::{Layout, Param};
use crate::hle::kernelx::PlainGpu;

/// bytes a line holds at most: run65_events.sh prints 500 bytes of each log line, 26 of which are
/// the log's own prefix (`[time][thread][LEVEL] `)
const LINE_MAX: usize = 470;
/// skips logged of one program, and of all of them in the process
const PER_PROGRAM: u32 = 2;
const IN_ALL: u32 = 16;
/// the slots of a descriptor table looked at, a slot's bytes
const TABLE_SLOTS: usize = 8;
const SLOT: usize = 32;
/// constants shown of a root parameter
const CONSTANTS_SHOWN: usize = 16;
/// lines of one skip at most
const LINES_MAX: usize = 48;
/// VirtualQuery calls of one skip and of the process (it sizes a region by walking it: 20-25 ms
/// in a title's 2 GB block – `shader::readable`)
const QUERIES_PER_SKIP: u32 = 2;
const QUERIES_IN_ALL: u32 = 16;

/// `XCL_SKIP_CS_ROOTS` (read once): not `0` – the root views are logged.
fn switch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_SKIP_CS_ROOTS").map_or(true, |v| v.trim() != "0"))
}

/// The skips logged (None: off – `XCL_SKIP_CS` lists nothing, or `XCL_SKIP_CS_ROOTS=0`).
static BUDGET: OnceLock<Option<Budget>> = OnceLock::new();

fn budget() -> Option<&'static Budget> {
    BUDGET
        .get_or_init(|| {
            let list = super::stall::skip_list();
            (!list.is_empty() && switch()).then(|| Budget::new(list, PER_PROGRAM, IN_ALL))
        })
        .as_ref()
}

/// Whether the root views of skipped programs are logged – read before the title runs
/// (`host_main`): from then on XCL records the views it writes (`recording`) without reading the
/// environment inside the title's calls.
pub(crate) fn on() -> bool {
    budget().is_some()
}

/// Whether XCL records the views it writes into console slots now (`console_heap::write_view`):
/// while root views are still to be logged – once `on` was asked (never by a look here), until the
/// skips' budget is spent (`Budget::spent`). Past it nothing reads the record: XCL's views cost
/// one look, not a lock and a map insert each, for the rest of the run.
pub(super) fn recording() -> bool {
    #[cfg(test)]
    if let Some(r) = TEST_BUDGET.with(|b| b.borrow().as_ref().map(|b| switch() && !b.spent())) {
        return r;
    }
    BUDGET.get().and_then(Option::as_ref).is_some_and(|b| !b.spent())
}

/// Whether XCL kept a record of the views it wrote (`console_heap::peek`'s writers): once `on` was
/// asked – also once the budget is spent, which its last skip's lines read the record after.
pub(super) fn recorded() -> bool {
    #[cfg(test)]
    if TEST_BUDGET.with(|b| b.borrow().is_some()) {
        return switch();
    }
    BUDGET.get().is_some_and(Option::is_some)
}

/// Which skips are logged: each listed program's first `per`, and `in_all` in the process.
pub(super) struct Budget {
    programs: Vec<(u64, AtomicU32)>,
    logged: AtomicU32,
    per: u32,
    in_all: u32,
}

impl Budget {
    pub(super) fn new(hashes: &[u64], per: u32, in_all: u32) -> Budget {
        Budget { programs: hashes.iter().map(|&h| (h, AtomicU32::new(0))).collect(), logged: AtomicU32::new(0), per, in_all }
    }

    /// A skip of `hash` is logged: (its number for the program, its number in the process). None:
    /// not a listed program, or past either bound – past the program's, after one atomic look.
    pub(super) fn admit(&self, hash: u64) -> Option<(u32, u32)> {
        let (_, seen) = self.programs.iter().find(|(h, _)| *h == hash)?;
        if seen.load(Ordering::Relaxed) >= self.per {
            return None;
        }
        let n = seen.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        if n > self.per {
            return None;
        }
        let m = self.logged.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        (m <= self.in_all).then_some((n, m))
    }

    /// No skip is logged any more: `in_all` were, or every listed program had its `per` (a list of
    /// none – a test's – never runs out that way).
    pub(super) fn spent(&self) -> bool {
        self.logged.load(Ordering::Relaxed) >= self.in_all || (!self.programs.is_empty() && self.programs.iter().all(|(_, s)| s.load(Ordering::Relaxed) >= self.per))
    }
}

fn admit(hash: u64) -> Option<(u32, u32)> {
    #[cfg(test)]
    if let Some(r) = TEST_BUDGET.with(|b| b.borrow().as_ref().map(|b| b.admit(hash))) {
        return r;
    }
    budget()?.admit(hash)
}

/// The call a skipped dispatch came with.
#[derive(Clone, Copy, Debug)]
pub(super) enum Call {
    /// Dispatch – DispatchX with its flags
    Dispatch { groups: [u32; 3], flags: Option<u32> },
    /// ExecuteIndirect: its signature, max count, the title's arguments and count buffer
    /// (resource, the title's offset; resource 0: none)
    Indirect { sig: usize, max: u32, args: (usize, u64), count: (usize, u64) },
}

/// The pipeline of a skipped dispatch: the translated one of a program XCL_SKIP_CS skips (`threads`
/// in a group), or a stand-in not built yet (`bind::unbuilt`: why, as `bind` logs it) – its work is
/// skipped as unbuilt, and B-1 drops it before XCL_SKIP_CS ever sees it.
#[derive(Clone, Copy, Debug)]
pub(super) enum Pipeline<'a> {
    Built { threads: u32 },
    Unbuilt(&'a str),
}

/// A dispatch of `hash` was not recorded on `list` (`bind::skip_cs`; one of a stand-in not built,
/// `bind::dispatch_call` and `execute_indirect` – `pipeline`): at the program's first skips its root
/// views are logged – `roots` (the list's compute root signature and arguments) asked only then.
/// The resources of an ExecuteIndirect are the title's, alive for the call this comes from.
pub(super) unsafe fn note_skip(list: *mut c_void, hash: u64, pipeline: Pipeline, call: Call, roots: impl FnOnce() -> (Option<Arc<Layout>>, Vec<u8>)) {
    if !switch() {
        return;
    }
    let Some((n, m)) = admit(hash) else { return };
    let (layout, args) = roots();
    for line in skip_lines(list as usize, hash, pipeline, (n, m), &call, layout.as_deref(), &args) {
        emit(&line);
    }
}

fn emit(line: &str) {
    crate::xlog_info!("{line}");
    #[cfg(test)]
    LINES.with(|l| l.borrow_mut().push(line.to_string()));
}

/// The lines of one skip (`(n, m)`: its number for the program and in the process): the head,
/// then each root parameter's – `LINES_MAX` at most.
unsafe fn skip_lines(list: usize, hash: u64, pipeline: Pipeline, (n, m): (u32, u32), call: &Call, layout: Option<&Layout>, args: &[u8]) -> Vec<String> {
    let prefix = format!("D3D12.X: XCL_SKIP_CS: {hash:016x}");
    let head = match pipeline {
        Pipeline::Built { threads } => format!("root views at its skip #{n} (#{m} logged in the process): {} on list {list:#x}, {threads} threads", call_text(call)),
        Pipeline::Unbuilt(why) => {
            format!("root views at its skip #{n} (#{m} logged in the process): {} on list {list:#x}, its pipeline not built yet – its work skipped as unbuilt ({why})", call_text(call))
        }
    };
    let params = layout.map_or_else(|| "no compute root signature bound".to_string(), params_text);
    let mut out = pack(&prefix, &[head, params]);
    let mut queries = QUERIES_PER_SKIP;
    for (i, p) in layout.map_or(&[][..], |l| &l.params[..]).iter().enumerate() {
        if out.len() >= LINES_MAX {
            break;
        }
        match *p {
            Param::Constants { at, count } => {
                let words: Vec<u32> = (0..count as usize).take(CONSTANTS_SHOWN).map_while(|k| word(args, (at as usize).checked_add(4 * k)?)).collect();
                out.push(constants_line(&prefix, i, count, &words));
            }
            Param::Descriptor { at } => {
                let va = qword(args, at as usize).unwrap_or(0);
                let w = where_is(va, &mut queries);
                let mut parts = vec![format!("p{i}: root descriptor {va:#x}: {}", w.text()), "the title's (its root argument)".to_string()];
                parts.extend(outside_parts(va, &w));
                out.extend(pack(&prefix, &parts));
            }
            Param::Table { at } => out.extend(table_lines(&prefix, i, word(args, at as usize).unwrap_or(0), &mut queries)),
        }
    }
    if out.len() > LINES_MAX {
        let more = out.len() - (LINES_MAX - 1);
        out.truncate(LINES_MAX - 1);
        out.push(format!("{prefix} … {more} more line(s) not logged"));
    }
    out
}

/// The call: "Dispatch 3×2×1", "DispatchX 3×2×1 (flags 0x20)", "ExecuteIndirect of up to …" with
/// where its arguments and count are (`indirect::classify`, `outside::args_at`).
unsafe fn call_text(c: &Call) -> String {
    match *c {
        Call::Dispatch { groups, flags } => dispatch_text(groups, flags),
        Call::Indirect { sig, max, args, count } => {
            let place = super::indirect::classify(args.0, args.1).short();
            let at = super::outside::args_at(args.0, args.1, count);
            let count_place = (count.0 != 0).then(|| super::indirect::classify(count.0, count.1).short());
            indirect_text(max, sig, super::indirect::lookup(sig).is_some(), &place, &at, count_place.as_deref())
        }
    }
}

fn dispatch_text(g: [u32; 3], flags: Option<u32>) -> String {
    match flags {
        Some(f) => format!("DispatchX {}×{}×{} (flags {f:#x})", g[0], g[1], g[2]),
        None => format!("Dispatch {}×{}×{}", g[0], g[1], g[2]),
    }
}

/// `at`: `outside::args_at`'s text (", at 0x… (…)…"); `count`: where its count's buffer is.
fn indirect_text(max: u32, sig: usize, root_changing: bool, place: &str, at: &str, count: Option<&str>) -> String {
    format!(
        "ExecuteIndirect of up to {max} command(s) with signature {sig:#x}{}: arguments {place}{at}{}",
        if root_changing { " (its commands change root arguments: the list's are below)" } else { "" },
        count.map_or_else(String::new, |c| format!(", its count's buffer {c}"))
    )
}

fn params_text(l: &Layout) -> String {
    let (mut c, mut d, mut t) = (0, 0, 0);
    for p in &l.params {
        match p {
            Param::Constants { .. } => c += 1,
            Param::Descriptor { .. } => d += 1,
            Param::Table { .. } => t += 1,
        }
    }
    format!("{} root parameters ({c} constants, {d} root descriptors, {t} tables)", l.params.len())
}

fn constants_line(prefix: &str, i: usize, count: u32, words: &[u32]) -> String {
    let shown: Vec<String> = words.iter().map(|w| format!("{w:#x}")).collect();
    let more = if (count as usize) > words.len() { ", …" } else { "" };
    fit(format!("{prefix} p{i}: {count} constants [{}{more}]", shown.join(", ")))
}

fn word(args: &[u8], at: usize) -> Option<u32> {
    let b = args.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes(b.try_into().ok()?))
}

fn qword(args: &[u8], at: usize) -> Option<u64> {
    Some(u64::from(word(args, at)?) | u64::from(word(args, at.checked_add(4)?)?) << 32)
}

/// A descriptor table's lines: a head (the heap its slots are in; those that are empty with no
/// view of XCL's – zeros the title wrote, or never wrote –, and those that cannot be read), then
/// one view a line (two when long).
unsafe fn table_lines(prefix: &str, i: usize, t: u32, queries: &mut u32) -> Vec<String> {
    let Some(u) = crate::gpu::uma::get() else { return vec![fit(format!("{prefix} p{i}: table {t:#x}: no unified memory"))] };
    let Some(base) = u.base().checked_add(t as usize).filter(|_| t != 0) else { return vec![fit(format!("{prefix} p{i}: table {t:#x}: not set"))] };
    let mut heap: Option<String> = None;
    let (mut empty, mut unreadable): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    // (empty slots whose writer is not known – XCL's record is full, say: XCL's view, the title's
    // zeros or its copy, by the record alone – and why)
    let mut unknown: Vec<usize> = Vec::new();
    let mut unknown_why: Option<&'static str> = None;
    let mut views: Vec<String> = Vec::new();
    for k in 0..TABLE_SLOTS {
        let Some(at) = base.checked_add(SLOT * k) else { break };
        let (words, writer) = match super::console_heap::peek(at) {
            Some(p) if p.sampler => {
                heap = Some(format!("sampler slots of heap {:#x} from #{}", p.heap, p.k));
                break;
            }
            Some(p) => {
                if heap.is_none() {
                    let mem = if p.title_memory { "the title's memory" } else { "XCL's memory" };
                    heap = Some(format!("slots of heap {:#x} from #{} ({mem}, {})", p.heap, p.k, if p.visible { "shader visible" } else { "CPU only" }));
                }
                (p.words, Some(p.writer))
            }
            None => match read_words(at) {
                Some(w) => (w, None),
                None => {
                    unreadable.push(k);
                    continue;
                }
            },
        };
        let view = view_of(&words);
        if view == View::Empty {
            match writer {
                Some(Writer::Xcl(..) | Writer::Over(..)) => {}
                Some(Writer::Unknown(why)) => {
                    unknown.push(k);
                    unknown_why.get_or_insert(why);
                    continue;
                }
                Some(Writer::Title) | None => {
                    empty.push(k);
                    continue;
                }
            }
        }
        views.extend(slot_lines(prefix, i, k, view, writer, queries));
    }
    let mut head = format!("{prefix} p{i}: table {t:#x}: {}", heap.unwrap_or_else(|| "not in a heap of XCL's".to_string()));
    if !empty.is_empty() {
        head.push_str(&format!("; empty, no view of XCL's made there (zeros of the title's, or its copy of an empty V#): {empty:?}"));
    }
    if let Some(why) = unknown_why {
        head.push_str(&format!("; empty, writer unknown ({why}): {unknown:?}"));
    }
    if !unreadable.is_empty() {
        head.push_str(&format!("; unreadable, in no heap of XCL's: {unreadable:?}"));
    }
    let mut out = vec![fit(head)];
    out.extend(views);
    out
}

/// A view's line(s): what it is, where its memory is, who wrote it (None: not a slot of XCL's
/// heaps), what the CPU sees there when that is outside unified memory.
unsafe fn slot_lines(prefix: &str, i: usize, k: usize, view: View, writer: Option<Writer>, queries: &mut u32) -> Vec<String> {
    // (a view of XCL's whose descriptor names no memory itself – an empty V#, a PC view's index,
    // XCL's CBV of memory outside unified memory, `desc::cbv_words(0, 0)` –: the memory XCL's
    // record says it named)
    let named = match writer {
        Some(Writer::Xcl(_, at)) if view.address().is_none() => at,
        _ => None,
    };
    let mut first = format!("p{i}[{k}]: {}", view.text());
    match (view, named, writer) {
        // (an empty V#'s 4 zero words are every empty V#'s: the title's copy of another over XCL's
        // reads the same – the memory is not certain)
        (View::Empty, Some((va, bytes)), Some(Writer::Xcl(what, _))) => first.push_str(&format!(" (XCL's {what} named {va:#x}, {bytes} bytes, or a copy of an empty V# over it: the same bytes)")),
        (View::Image { .. }, Some((va, _)), _) => first.push_str(&format!(" (XCL's view of the texture at {va:#x})")),
        (_, Some((va, bytes)), _) => first.push_str(&format!(" (XCL's view names {va:#x}, {bytes} bytes)")),
        _ => {}
    }
    let who = match (view, writer) {
        (View::Empty, Some(Writer::Xcl(what, _))) => format!("XCL's {what} or a copy of an empty V# over it (the same bytes)"),
        (_, Some(w)) => writer_text(&w),
        (_, None) => "the title's bytes (not a slot of XCL's heaps)".to_string(),
    };
    let mut parts = vec![first];
    match view.address().or(named.map(|n| n.0 as u64)) {
        Some(a) => {
            let w = where_is(a, queries);
            parts.push(w.text());
            parts.push(who);
            parts.extend(outside_parts(a, &w));
        }
        None => {
            // (a PC view's index: translated programs read that view – a live texture, whatever
            // title memory it is of)
            parts.push(if matches!(view, View::Image { index: true, .. }) {
                "a PC view's index (its memory is the PC view's; no title address known)".to_string()
            } else {
                "no memory (an empty descriptor: reads give 0, writes go nowhere)".to_string()
            });
            parts.push(who);
        }
    }
    pack(prefix, &parts)
}

fn writer_text(w: &Writer) -> String {
    match *w {
        Writer::Xcl(what, _) => format!("XCL's {what}"),
        Writer::Over(what) => format!("the title's bytes (over XCL's {what})"),
        Writer::Title => "the title's bytes (no view of XCL's made in this slot: its own descriptor or a copy)".to_string(),
        Writer::Unknown(why) => format!("writer unknown ({why})"),
    }
}

/// A slot's 32 bytes outside XCL's heaps, copied (`cpu_bytes`).
fn read_words(at: usize) -> Option<[u32; 8]> {
    let mut b = [0u8; SLOT];
    if !copy_out(at, &mut b) {
        return None;
    }
    let mut w = [0u32; 8];
    for (k, c) in b.chunks_exact(4).enumerate() {
        if let (Some(x), Ok(v)) = (w.get_mut(k), <[u8; 4]>::try_from(c)) {
            *x = u32::from_le_bytes(v);
        }
    }
    Some(w)
}

/// A descriptor as a slot holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum View {
    /// a buffer V# whose first 4 words are zero: XCL's for memory outside unified memory, a null view
    Empty,
    /// a buffer V#: its base, its bytes (records × stride; a raw one's records are bytes)
    Buffer { base: u64, bytes: u64, stride: u32, records: u32, format: u32 },
    /// a T#; `index`: word 0 is small enough to be the index of a PC view (XCL's T#s name their view
    /// so – `desc::xcl_image_words` –, not an address)
    Image { ty: crate::gpu::desc::ImageType, w: u32, h: u32, d: u32, format: u32, address: u64, word0: u32, index: bool },
    /// an RDNA2 BVH descriptor (`desc::bvh_words`)
    Bvh { address: u64 },
}

/// descriptors of the shared heap at most (`console_heap::GLOBAL_MAX`): a T#'s word 0 below it is
/// taken for the index of a PC view
const PC_VIEWS: u32 = 1 << 21;

pub(super) fn view_of(w: &[u32; 8]) -> View {
    if w[3] >> 28 >= 8 {
        if let Some(t) = crate::gpu::desc::image(w) {
            return View::Image { ty: t.ty, w: t.width, h: t.height, d: t.depth, format: t.format, address: t.address, word0: w[0], index: w[0] < PC_VIEWS };
        }
    }
    if w[..4] == [0; 4] {
        return View::Empty;
    }
    if w[3] == 0 && w[2] == u32::MAX {
        return View::Bvh { address: (u64::from(w[0]) | u64::from(w[1] & 0xFF) << 32) << 8 };
    }
    let b = crate::gpu::desc::buffer(&[w[0], w[1], w[2], w[3]]);
    let bytes = if b.stride == 0 { u64::from(b.num_records) } else { u64::from(b.num_records) * u64::from(b.stride) };
    View::Buffer { base: b.address, bytes, stride: b.stride, records: b.num_records, format: b.format }
}

impl View {
    fn text(&self) -> String {
        match *self {
            View::Empty => "empty V#".to_string(),
            View::Buffer { base, bytes, stride, records, format } => format!("V# {base:#x}, {bytes} bytes (stride {stride}, {records} records, format {format})"),
            View::Image { ty, w, h, d, format, address, word0, index } => {
                if index {
                    format!("T# {ty:?} {w}×{h}×{d}, format {format} (word 0 {word0:#x}: a PC view's index, no address)")
                } else {
                    format!("T# {ty:?} {w}×{h}×{d}, format {format} at {address:#x}")
                }
            }
            View::Bvh { address } => format!("BVH descriptor {address:#x}"),
        }
    }

    /// The memory the descriptor itself names (None: none – empty, a PC view's index, or a buffer of
    /// no bytes at 0: XCL's CBV of memory outside unified memory, `desc::cbv_words(0, 0)`).
    fn address(&self) -> Option<u64> {
        match *self {
            View::Buffer { base: 0, records: 0, .. } => None,
            View::Buffer { base, .. } => Some(base),
            View::Image { address, index: false, .. } | View::Bvh { address } => Some(address),
            _ => None,
        }
    }
}

/// Where title memory at an address is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Where {
    /// address 0
    Nowhere,
    /// unified memory, window `k`; `block`: a block is handed out there (`uma::is_title_address`;
    /// else the address lies in the window's range by number only – a PC GPU address?)
    Window { k: usize, block: bool },
    /// outside unified memory: in a buffer the title placed there that got a PC resource of its own
    /// (`outside`'s census: the resource, its address, bytes, unordered access), and the GPU-visible
    /// title memory it lies in
    Placed { res: usize, at: usize, bytes: u64, uav: bool, plain: Option<PlainGpu> },
    /// outside unified memory: GPU-visible title memory kernelx knows
    Plain(PlainGpu),
    /// outside unified memory, in no allocation XCL knows – what VirtualQuery says (None: not
    /// asked, its budget spent, or no answer)
    Other(Option<Region>),
}

/// VirtualQuery's answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Region {
    alloc: usize,
    alloc_protect: u32,
    base: usize,
    size: usize,
    state: u32,
    protect: u32,
    ty: u32,
}

/// Where `va` is: unified memory's windows, then the census of placed buffers and kernelx's
/// record of GPU-visible title memory (each a leaf lock, taken one after the other), then
/// VirtualQuery (`queries` left of this skip's budget; no lock held).
pub(super) fn where_is(va: u64, queries: &mut u32) -> Where {
    if va == 0 {
        return Where::Nowhere;
    }
    let Ok(p) = usize::try_from(va) else { return Where::Other(None) };
    if let Some(u) = crate::gpu::uma::get() {
        if let Some(k) = u.window_of(p) {
            return Where::Window { k, block: u.is_title_address(p) };
        }
    }
    let plain = crate::hle::kernelx::plain_gpu_info(p);
    if let Some((res, at, bytes, uav)) = super::outside::placed_at(p) {
        return Where::Placed { res, at, bytes, uav, plain };
    }
    match plain {
        Some(pl) => Where::Plain(pl),
        None => Where::Other(query(p, queries)),
    }
}

fn query(p: usize, left: &mut u32) -> Option<Region> {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    static IN_ALL: AtomicU32 = AtomicU32::new(0);
    if *left == 0 || IN_ALL.fetch_add(1, Ordering::Relaxed) >= QUERIES_IN_ALL {
        return None;
    }
    *left -= 1;
    // SAFETY: a plain struct of integers and pointers, all-zero valid; VirtualQuery reads no memory
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(p as *const c_void, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
    (n != 0).then(|| Region {
        alloc: m.AllocationBase as usize,
        alloc_protect: m.AllocationProtect,
        base: m.BaseAddress as usize,
        size: m.RegionSize,
        state: m.State,
        protect: m.Protect,
        ty: m.Type,
    })
}

impl Where {
    pub(super) fn text(&self) -> String {
        match *self {
            Where::Nowhere => "no title address".to_string(),
            Where::Window { k, block: true } => format!("unified memory, window {k}"),
            Where::Window { k, block: false } => format!("unified memory, window {k} by number only (no block handed out there: a PC GPU address?)"),
            Where::Placed { res, at, bytes, uav, plain } => format!(
                "outside unified memory: in a buffer the title placed at {at:#x} ({bytes} bytes{}) with a PC resource of its own ({res:#x}){}",
                if uav { ", unordered access" } else { "" },
                plain.map_or_else(String::new, |p| format!(", in {}", plain_text(&p)))
            ),
            Where::Plain(p) => format!("outside unified memory: in {}", plain_text(&p)),
            Where::Other(None) => "outside unified memory, in no allocation XCL knows".to_string(),
            Where::Other(Some(r)) => format!("outside unified memory, in no allocation XCL knows: {}", region_text(&r)),
        }
    }

    /// Outside unified memory: what the CPU sees there is not what translated programs see.
    pub(super) fn outside(&self) -> bool {
        matches!(self, Where::Placed { .. } | Where::Plain(_) | Where::Other(_))
    }
}

fn plain_text(p: &PlainGpu) -> String {
    format!("GPU-visible title memory at {:#x} of {} ({}, flags {:#x}, protection {:#x})", p.base, size_text(p.bytes), p.by, p.flags, p.protect)
}

/// "2048 MB", "64 KB" (under 1 MB), "512 bytes" (under 1 KB).
fn size_text(bytes: usize) -> String {
    match bytes {
        b if b >= 1 << 20 => format!("{} MB", b >> 20),
        b if b >= 1 << 10 => format!("{} KB", b >> 10),
        b => format!("{b} bytes"),
    }
}

fn region_text(r: &Region) -> String {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE};
    let state = match r.state {
        MEM_FREE => return "free address space (no memory of the process: a PC GPU address?)".to_string(),
        MEM_COMMIT => "committed",
        MEM_RESERVE => "reserved",
        _ => "?",
    };
    let ty = match r.ty {
        MEM_PRIVATE => "private",
        MEM_MAPPED => "mapped",
        MEM_IMAGE => "image",
        _ => "?",
    };
    format!("{state} {ty} memory, allocation at {:#x} (protection {:#x}), region {:#x}+{:#x} (protection {:#x})", r.alloc, r.alloc_protect, r.base, r.size, r.protect)
}

/// `out.len()` bytes at `at` – a copy by ReadProcessMemory: memory that is not there, or goes
/// meanwhile, fails the copy; nothing here faults (title memory is never read directly).
fn copy_out(at: usize, out: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if at < 0x1_0000 || out.is_empty() || at.checked_add(out.len()).is_none() {
        return false;
    }
    let mut done = 0usize;
    // SAFETY: the copy goes into `out`, of `out.len()` bytes; the source is only read by the call
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const c_void, out.as_mut_ptr().cast(), out.len(), &mut done) };
    ok != 0 && done == out.len()
}

/// The first 16 bytes the CPU sees at `va` (None: unreadable).
pub(super) fn cpu_bytes(va: u64) -> Option<[u8; 16]> {
    let at = usize::try_from(va).ok()?;
    let mut b = [0u8; 16];
    copy_out(at, &mut b).then_some(b)
}

/// What memory at `a` outside unified memory (`w`) is to translated programs and to the CPU: the
/// window 0 note of an address below 4 GiB (`low_note`), the CPU's first 16 bytes. Nothing for
/// memory in unified memory, or no address.
fn outside_parts(a: u64, w: &Where) -> Vec<String> {
    if !w.outside() {
        return Vec::new();
    }
    low_note(a, w).map(str::to_string).into_iter().chain([cpu_text(cpu_bytes(a))]).collect()
}

/// An address outside unified memory below 4 GiB: its high dword is 0, which translated programs'
/// reads take for window 0 (`emit::window_read`) – they read window 0's bytes at it – and their
/// writes for no window (`emit::window_write`).
fn low_note(a: u64, w: &Where) -> Option<&'static str> {
    (w.outside() && a < 1 << 32).then_some("below 4 GiB: translated programs read window 0's bytes there and write nowhere")
}

/// "on the CPU: 0000002a 00000001 00000001 00000000 (dwords)", "on the CPU: unreadable".
pub(super) fn cpu_text(b: Option<[u8; 16]>) -> String {
    let Some(b) = b else { return "on the CPU: unreadable".to_string() };
    let d: Vec<String> = b.chunks_exact(4).filter_map(|c| <[u8; 4]>::try_from(c).ok()).map(|c| format!("{:08x}", u32::from_le_bytes(c))).collect();
    format!("on the CPU: {} (dwords)", d.join(" "))
}

/// `parts` on lines of at most `LINE_MAX` bytes, joined by "; ", each line starting with `prefix`
/// (a line that goes on: "prefix … part"); a part too long for a line of its own is cut.
fn pack(prefix: &str, parts: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut line = String::new();
    for p in parts {
        if !line.is_empty() && line.len() + 2 + p.len() > LINE_MAX {
            out.push(fit(std::mem::take(&mut line)));
        }
        if line.is_empty() {
            line = if out.is_empty() { format!("{prefix} {p}") } else { format!("{prefix} … {p}") };
        } else {
            line.push_str("; ");
            line.push_str(p);
        }
    }
    if !line.is_empty() {
        out.push(fit(line));
    }
    out
}

/// `s` cut to `LINE_MAX` bytes (at a character's boundary, with "…").
fn fit(mut s: String) -> String {
    if s.len() <= LINE_MAX {
        return s;
    }
    let mut end = LINE_MAX - '…'.len_utf8();
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
    s.push('…');
    s
}

#[cfg(test)]
thread_local! {
    /// (tests) this thread's budget instead of the process's (`budget_for_test`)
    static TEST_BUDGET: std::cell::RefCell<Option<Budget>> = const { std::cell::RefCell::new(None) };
    /// (tests) the lines this thread logged
    static LINES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// (tests) skips of `hashes` are logged on this thread as the process's budget would log them
/// (`per` a program, `in_all` in all) – and XCL's views it writes recorded – until the guard goes.
#[cfg(test)]
pub(super) fn budget_for_test(hashes: &[u64], per: u32, in_all: u32) -> impl Drop {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_BUDGET.with(|b| *b.borrow_mut() = None);
        }
    }
    TEST_BUDGET.with(|b| *b.borrow_mut() = Some(Budget::new(hashes, per, in_all)));
    Restore
}

/// (tests) the lines this thread logged since the last call.
#[cfg(test)]
pub(super) fn take_lines_for_test() -> Vec<String> {
    LINES.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

/// (tests) whether the root views are logged in this process (`XCL_SKIP_CS_ROOTS`).
#[cfg(test)]
pub(super) fn switch_for_test() -> bool {
    switch()
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};

    /// A listed program's first 2 skips are logged, 16 in the process (the process's bounds); a
    /// program not listed never.
    #[test]
    fn a_program_s_first_two_skips_are_logged_and_sixteen_in_all() {
        let hashes: Vec<u64> = (1..=10).map(|k| 0x7F0F_0000_0000_0000 + k).collect();
        let b = Budget::new(&hashes, PER_PROGRAM, IN_ALL);
        assert_eq!(b.admit(0x7F0F_0000_0000_00FF), None, "not listed");
        assert_eq!(b.admit(hashes[0]), Some((1, 1)));
        assert_eq!(b.admit(hashes[0]), Some((2, 2)));
        assert_eq!(b.admit(hashes[0]), None, "a program's third skip");
        assert_eq!(b.admit(0x7F0F_0000_0000_00FF), None, "not listed");
        let mut logged = 2;
        for &h in &hashes[1..] {
            for _ in 0..3 {
                if b.admit(h).is_some() {
                    logged += 1;
                }
            }
        }
        assert_eq!(logged, 16, "16 in all");
        assert_eq!(b.admit(hashes[9]), None);
        // the bounds hold for skips on several threads at once: 6 threads let go together, 100
        // rounds of a fresh budget (in each, every thread spins until all 6 are up) – a skip that
        // passed the first look while the others were counted is not logged. (The same 6 threads
        // throughout: threads made and gone by the hundred move where later tests' memory lands.)
        const ROUNDS: usize = 100;
        let h0 = hashes[0];
        let budgets: std::sync::Arc<Vec<Budget>> = std::sync::Arc::new((0..ROUNDS).map(|_| Budget::new(&[h0], PER_PROGRAM, IN_ALL)).collect());
        let up: std::sync::Arc<Vec<AtomicU32>> = std::sync::Arc::new((0..ROUNDS).map(|_| AtomicU32::new(0)).collect());
        let go = std::sync::Arc::new(AtomicU32::new(0));
        let threads: Vec<_> = (0..6)
            .map(|_| {
                let (budgets, up, go) = (budgets.clone(), up.clone(), go.clone());
                std::thread::spawn(move || {
                    let mut admitted = [0u32; ROUNDS];
                    for (r, b) in budgets.iter().enumerate() {
                        up[r].fetch_add(1, Ordering::Release);
                        while go.load(Ordering::Acquire) <= r as u32 {
                            std::hint::spin_loop();
                        }
                        admitted[r] = (0..3).filter(|_| b.admit(h0).is_some()).count() as u32;
                    }
                    admitted
                })
            })
            .collect();
        for (r, n) in up.iter().enumerate() {
            while n.load(Ordering::Acquire) < 6 {
                std::hint::spin_loop();
            }
            go.store(r as u32 + 1, Ordering::Release);
        }
        let admitted: Vec<[u32; ROUNDS]> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        for r in 0..ROUNDS {
            assert_eq!(admitted.iter().map(|a| a[r]).sum::<u32>(), 2, "round {r}: a program's first 2, whichever thread skips them");
        }
    }

    /// Lines start with the program's prefix and stay under 480 bytes – a part too long is cut at a
    /// character's boundary, parts that do not fit a line go on the next.
    #[test]
    fn every_line_starts_with_the_hash_and_stays_under_480_bytes() {
        let prefix = "D3D12.X: XCL_SKIP_CS: 7f0f00000000aaaa";
        let long = "×".repeat(400) + &"a".repeat(300);
        let lines = pack(prefix, &["head".to_string(), long.clone(), "x".repeat(200), "tail".to_string()]);
        assert!(lines.len() >= 3, "{lines:?}");
        for l in &lines {
            assert!(l.starts_with(&format!("{prefix} ")), "{l}");
            assert!(l.len() < 480 && l.len() <= LINE_MAX, "{} bytes", l.len());
        }
        assert!(lines[0].ends_with(" head"), "{}", lines[0]);
        assert!(lines[1].starts_with(&format!("{prefix} … ××")) && lines[1].ends_with('…'), "{}", lines[1]);
        assert!(lines.last().unwrap().ends_with("; tail"), "{lines:?}");
        assert_eq!(pack(prefix, &["a".to_string(), "b".to_string()]), vec![format!("{prefix} a; b")]);
        // a cut inside a character goes back to the character's start
        let odd = fit(format!("{prefix} a{}", "×".repeat(300)));
        assert!(odd.len() <= LINE_MAX && odd.ends_with("××…"), "{odd}");
        // the call and the parameters
        assert_eq!(dispatch_text([3, 2, 1], None), "Dispatch 3×2×1");
        assert_eq!(dispatch_text([4, 1, 1], Some(0x20)), "DispatchX 4×1×1 (flags 0x20)");
        assert_eq!(
            indirect_text(1, 0x7F0F_00A0, false, "outside unified memory", ", at 0x195322640 (0x40 into a buffer of 64 bytes at 0x195322600)", Some("upload")),
            "ExecuteIndirect of up to 1 command(s) with signature 0x7f0f00a0: arguments outside unified memory, at 0x195322640 (0x40 into a buffer of 64 bytes at 0x195322600), its count's buffer upload"
        );
        assert!(indirect_text(1, 1, true, "unknown", "", None).contains("(its commands change root arguments: the list's are below): arguments unknown"));
        let l = Layout { params: vec![Param::Constants { at: 0, count: 20 }, Param::Descriptor { at: 80 }, Param::Table { at: 88 }], size: 92, ..Default::default() };
        assert_eq!(params_text(&l), "3 root parameters (1 constants, 1 root descriptors, 1 tables)");
        assert_eq!((size_text(4 << 30), size_text(0x1_0000), size_text(512)), ("4096 MB".to_string(), "64 KB".to_string(), "512 bytes".to_string()));
        if let Some(u) = crate::gpu::uma::get() {
            assert_eq!(unsafe { table_lines(prefix, 3, 0, &mut 0) }, vec![format!("{prefix} p3: table 0x0: not set")], "no table: one line");
            // a table in window 0's last 64 KiB, where no heap is and nothing is committed: its
            // unreadable slots on the head line
            let t = 0xFFFF_0000u32;
            let at = u.base() + t as usize;
            if u.window(0).1 >= 1 << 32 && super::super::console_heap::peek(at).is_none() && cpu_bytes(at as u64).is_none() {
                assert_eq!(
                    unsafe { table_lines(prefix, 3, t, &mut 0) },
                    vec![format!("{prefix} p3: table 0xffff0000: not in a heap of XCL's; unreadable, in no heap of XCL's: [0, 1, 2, 3, 4, 5, 6, 7]")]
                );
            }
        }
        let words: Vec<u32> = (0..16).map(|k| 0xFFFF_FF00 + k).collect();
        let c = constants_line(prefix, 0, 20, &words);
        assert!(c.starts_with(&format!("{prefix} p0: 20 constants [0xffffff00, ")) && c.ends_with(", 0xffffff0f, …]"), "{c}");
        assert!(c.len() <= LINE_MAX);
        // a skip's own lines: the hash in its 16 digits, the skip's numbers, 16 of 20 constants
        let twenty = Layout { params: vec![Param::Constants { at: 0, count: 20 }], size: 80, ..Default::default() };
        let args: Vec<u8> = (0..20u32).flat_map(|w| w.to_le_bytes()).collect();
        let shown: Vec<String> = (0..16).map(|w| format!("{w:#x}")).collect();
        assert_eq!(
            unsafe { skip_lines(0x7F0F_1100, 0x7F0F_0001, Pipeline::Built { threads: 64 }, (1, 3), &Call::Dispatch { groups: [1, 1, 1], flags: None }, Some(&twenty), &args) },
            vec![
                "D3D12.X: XCL_SKIP_CS: 000000007f0f0001 root views at its skip #1 (#3 logged in the process): Dispatch 1×1×1 on list 0x7f0f1100, 64 threads; 1 root parameters (1 constants, 0 root descriptors, 0 tables)".to_string(),
                format!("D3D12.X: XCL_SKIP_CS: 000000007f0f0001 p0: 20 constants [{}, …]", shown.join(", ")),
            ]
        );
        assert_eq!(qword(&0x5F_0000_0100u64.to_le_bytes(), 0), Some(0x5F_0000_0100), "a root descriptor's 8 bytes");
        // every Where, in its longest form, with the longest view and writer, on lines of its own
        let plain = PlainGpu { base: 0x7FFF_FFFF_0000, bytes: 1 << 40, by: "VirtualAlloc, GPU-visible", flags: u64::MAX, protect: u32::MAX };
        let r = Region { alloc: usize::MAX, alloc_protect: u32::MAX, base: usize::MAX, size: usize::MAX, state: 0x1000, protect: u32::MAX, ty: 0x2_0000 };
        for w in [Where::Placed { res: usize::MAX, at: usize::MAX, bytes: u64::MAX, uav: true, plain: Some(plain) }, Where::Other(Some(r)), Where::Plain(plain)] {
            let v = View::Buffer { base: u64::MAX, bytes: u64::MAX, stride: 0x3FFF, records: u32::MAX, format: 0x7F };
            let parts = [format!("p99[7]: {}", v.text()), w.text(), writer_text(&Writer::Over("SRV of a shape XCL cannot describe")), cpu_text(Some([0xFF; 16]))];
            for l in pack(prefix, &parts) {
                assert!(l.starts_with(&format!("{prefix} ")) && l.len() <= LINE_MAX, "{} bytes: {l}", l.len());
            }
        }
    }

    /// Descriptors as slots hold them: an empty V#, a raw and a structured buffer V#, a CBV's, a T#
    /// of XCL's (word 0 the index of a PC view) and one of the title's (word 0 an address), a BVH's.
    #[test]
    fn views_are_decoded_from_their_words() {
        let v = |w: [u32; 4]| view_of(&[w[0], w[1], w[2], w[3], 0x1234, 0, 0, 0]);
        assert_eq!(v([0; 4]), View::Empty, "an empty V# (the slot's other words do not count)");
        let raw = crate::gpu::desc::buffer_words(0x1_9532_2600, 0, 4096, 22);
        assert_eq!(v(raw), View::Buffer { base: 0x1_9532_2600, bytes: 4096, stride: 0, records: 4096, format: 22 });
        let structured = crate::gpu::desc::buffer_words(0x5F_0000_1000, 24, 10, 22);
        assert_eq!(v(structured), View::Buffer { base: 0x5F_0000_1000, bytes: 240, stride: 24, records: 10, format: 22 });
        assert_eq!(v(crate::gpu::desc::cbv_words(0x5F_0000_2000, 0x600)), View::Buffer { base: 0x5F_0000_2000, bytes: 0x600, stride: 16, records: 0x60, format: 77 });
        assert_eq!(v(crate::gpu::desc::cbv_words(0, 0)).address(), None, "XCL's CBV of no memory names none itself (F-4: the memory its record names)");
        let xcl = crate::gpu::desc::xcl_image_for_view(41, 56, crate::gpu::desc::ImageType::D2, 256, 128, 1, 1);
        let t = view_of(&xcl);
        assert!(matches!(t, View::Image { w: 256, h: 128, word0: 41, index: true, .. }), "{t:?}");
        assert_eq!(t.address(), None);
        assert!(t.text().ends_with("(word 0 0x29: a PC view's index, no address)"), "{}", t.text());
        let mut title = xcl;
        title[0] = (0x5F_0010_0000u64 >> 8) as u32;
        title[1] = (title[1] & !0xFF) | ((0x5F_0010_0000u64 >> 40) as u32 & 0xFF);
        let t = view_of(&title);
        assert_eq!(t.address(), Some(0x5F_0010_0000), "{t:?}");
        let b = crate::gpu::desc::bvh_words(0x5F_0020_0000, true);
        assert_eq!(view_of(&[b[0], b[1], b[2], b[3], 0, 0, 0, 0]), View::Bvh { address: 0x5F_0020_0000 });
        // (an address from 1 TiB on: its bits 40-47 in word 1)
        let b = crate::gpu::desc::bvh_words(0x7F0F_0020_0000, true);
        assert_eq!(view_of(&[b[0], b[1], b[2], b[3], 0, 0, 0, 0]), View::Bvh { address: 0x7F0F_0020_0000 });
        // a view of XCL's whose descriptor names no memory: the memory its view names, or none
        let prefix = "D3D12.X: XCL_SKIP_CS: 7f0f00000000bbbb";
        let tex = 0x5F_0010_0000u64;
        assert_eq!(
            unsafe { slot_lines(prefix, 2, 3, view_of(&xcl), Some(Writer::Xcl("texture SRV", Some((tex as usize, 0)))), &mut 0) },
            vec![format!(
                "{prefix} p2[3]: T# D2 256×128×1, format 56 (word 0 0x29: a PC view's index, no address) (XCL's view of the texture at {tex:#x}); outside unified memory, in no allocation XCL knows; XCL's texture SRV; {}",
                cpu_text(cpu_bytes(tex))
            )]
        );
        assert_eq!(
            unsafe { slot_lines(prefix, 2, 4, View::Empty, Some(Writer::Xcl("SRV of no resource", None)), &mut 0) },
            vec![format!("{prefix} p2[4]: empty V#; no memory (an empty descriptor: reads give 0, writes go nowhere); XCL's SRV of no resource or a copy of an empty V# over it (the same bytes)")]
        );
        // (F-4) a PC view's index with no memory known – the title's copy of XCL's T#, or one whose
        // texture has no title address –: the PC view's memory, never "an empty descriptor"
        for w in [Some(Writer::Title), Some(Writer::Xcl("texture SRV", None)), Some(Writer::Over("texture SRV")), None] {
            let l = unsafe { slot_lines(prefix, 2, 5, view_of(&xcl), w, &mut 0) }.join("\n");
            assert!(!l.contains("empty descriptor") && l.contains("a PC view's index (its memory is the PC view's; no title address known)"), "{w:?}: {l}");
        }
        // (F-4) XCL's CBV of memory outside unified memory names no memory itself: the memory XCL's
        // record names
        let va = 0x5A_0000_1000usize;
        let cbv = crate::gpu::desc::cbv_words(0, 0);
        let l = unsafe { slot_lines(prefix, 2, 6, view_of(&[cbv[0], cbv[1], cbv[2], cbv[3], 0, 0, 0, 0]), Some(Writer::Xcl("CBV", Some((va, 256)))), &mut 0) }.join("\n");
        assert!(l.contains(&format!("(XCL's view names {va:#x}, 256 bytes); outside unified memory")) && l.contains("XCL's CBV"), "{l}");
        // (F-5) an empty V# of XCL's: any empty V# copied over it reads the same – the memory hedged
        let l = unsafe { slot_lines(prefix, 2, 7, View::Empty, Some(Writer::Xcl("buffer UAV", Some((va, 64)))), &mut 0) }.join("\n");
        assert!(
            l.starts_with(&format!("{prefix} p2[7]: empty V# (XCL's buffer UAV named {va:#x}, 64 bytes, or a copy of an empty V# over it: the same bytes); "))
                && l.contains("XCL's buffer UAV or a copy of an empty V# over it (the same bytes)"),
            "{l}"
        );
    }

    /// Memory is placed where it is: a window of unified memory (a block handed out there, or the
    /// window's range by number only), a buffer the title placed with a PC resource of its own, GPU-
    /// visible title memory kernelx gave (with the call, flags and protection the title asked for),
    /// memory XCL knows nothing of (as VirtualQuery sees it, within its budget), address 0.
    #[test]
    fn addresses_are_placed_where_they_are() {
        let _g = super::super::outside::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut q = 2;
        assert_eq!(where_is(0, &mut q), Where::Nowhere);
        assert_eq!(Where::Nowhere.text(), "no title address");
        // outside unified memory below 4 GiB: window 0's bytes are what translated programs read
        let low = Some("below 4 GiB: translated programs read window 0's bytes there and write nowhere");
        assert_eq!((low_note(0x8470_0000, &Where::Other(None)), low_note(0x5F_0000_0000, &Where::Other(None))), (low, None));
        assert_eq!(low_note(0x8470_0000, &Where::Window { k: 0, block: true }), None, "not outside unified memory");
        assert_eq!(outside_parts(0x8470_0000, &Where::Other(None)), vec![low.unwrap().to_string(), cpu_text(cpu_bytes(0x8470_0000))]);
        assert_eq!(outside_parts(0, &Where::Nowhere), Vec::<String>::new());
        assert_eq!(Where::Window { k: 3, block: true }.text(), "unified memory, window 3");
        assert_eq!(Where::Window { k: 0, block: false }.text(), "unified memory, window 0 by number only (no block handed out there: a PC GPU address?)");
        if let Some(u) = crate::gpu::uma::get() {
            if let Some(p) = u.alloc(0x1_0000, 0x1_0000) {
                let k = u.window_of(p as usize).unwrap();
                assert_eq!(where_is(p as u64 + 0x40, &mut q), Where::Window { k, block: true });
                assert!(!Where::Window { k, block: true }.outside());
                u.free(p as usize);
            }
            let (w0, len) = u.window(0);
            if len > 0x8000_0000 && !u.is_title_address(w0 + len - 0x100) {
                assert_eq!(where_is((w0 + len - 0x100) as u64, &mut q), Where::Window { k: 0, block: false });
            }
        }
        unsafe {
            // GPU-visible title memory as kernelx gives it (a graphics protection), with the census on
            let _on = super::super::outside::test_on(true);
            let heap = crate::hle::kernelx::VirtualAlloc(std::ptr::null(), 0x10_0000, MEM_RESERVE, 0x2004) as usize;
            assert_ne!(heap, 0, "a GPU-visible reservation");
            let w = where_is(heap as u64 + 0x1234, &mut q);
            assert_eq!(w, Where::Plain(PlainGpu { base: heap, bytes: 0x10_0000, by: "VirtualAlloc, GPU-visible", flags: 0x2000, protect: 0x2004 }));
            assert!(w.outside());
            assert_eq!(w.text(), format!("outside unified memory: in GPU-visible title memory at {heap:#x} of 1 MB (VirtualAlloc, GPU-visible, flags 0x2000, protection 0x2004)"));
            // a buffer the title placed there with a PC resource of its own (the census)
            let res = 0x7F0F_3000usize;
            super::super::outside::note_for_test(res, heap + 0x1000, 0x800);
            let w = where_is(heap as u64 + 0x1100, &mut q);
            assert!(matches!(w, Where::Placed { res: r, at, bytes: 0x800, uav: false, plain: Some(p) } if r == res && at == heap + 0x1000 && p.base == heap), "{w:?}");
            assert!(w.text().starts_with(&format!("outside unified memory: in a buffer the title placed at {:#x} (2048 bytes) with a PC resource of its own ({res:#x}), in GPU-visible title memory at {heap:#x}", heap + 0x1000)), "{}", w.text());
            assert!(matches!(where_is(heap as u64 + 0x1800, &mut q), Where::Plain(_)), "the buffer's end is not in it");
            super::super::outside::forget(res);
            assert_eq!(crate::hle::kernelx::VirtualFree(heap as *mut c_void, 0, MEM_RELEASE), 1);
            // memory XCL knows nothing of: VirtualQuery's answer, twice a skip at most
            let other = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert_ne!(other, 0);
            let mut q = 2;
            // (the process's 16 queries: no other test asks any)
            match where_is(other as u64 + 0x10, &mut q) {
                Where::Other(Some(r)) => {
                    assert_eq!((r.alloc, r.base, r.state), (other, other, MEM_RESERVE), "{r:?}");
                    assert!(Where::Other(Some(r)).text().starts_with(&format!("outside unified memory, in no allocation XCL knows: reserved private memory, allocation at {other:#x}")));
                    assert_eq!(q, 1, "one query of the skip's two");
                }
                w => panic!("VirtualQuery's answer: {w:?}"),
            }
            let mut none_left = 0;
            assert_eq!(where_is(other as u64 + 0x10, &mut none_left), Where::Other(None), "no query left: not asked");
            VirtualFree(other as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// The CPU's bytes are read by a copy that cannot fault: memory not committed, without access,
    /// below 64 KiB, past the address space's end or crossing into a reserved page is unreadable –
    /// committed memory reads as it is.
    #[test]
    fn the_cpu_bytes_of_memory_that_is_not_there_are_unreadable() {
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), 0x2_0000, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert_ne!(p, 0);
            assert_eq!(cpu_bytes(p as u64), None, "reserved");
            assert_eq!(cpu_text(cpu_bytes(p as u64 + 0x8)), "on the CPU: unreadable");
            assert!(!VirtualAlloc(p as *const c_void, 0x1_0000, MEM_COMMIT, PAGE_READWRITE).is_null());
            let at = p as *mut u32;
            for (k, v) in [0x2a, 1, 1, 0].into_iter().enumerate() {
                at.add(k).write(v);
            }
            assert_eq!(cpu_text(cpu_bytes(p as u64)), "on the CPU: 0000002a 00000001 00000001 00000000 (dwords)");
            assert_eq!(cpu_bytes(p as u64 + 0x1_0000 - 8), None, "the last 8 bytes before a reserved page, and 8 of it");
            let mut old = 0;
            assert_ne!(windows_sys::Win32::System::Memory::VirtualProtect(p as *const c_void, 0x1_0000, PAGE_NOACCESS, &mut old), 0);
            assert_eq!(cpu_bytes(p as u64), None, "no access");
            // (not asked once released: another test's memory may be there by then)
            VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
            assert_eq!(cpu_bytes(0), None);
            assert_eq!(cpu_bytes(0x8000), None, "below 64 KiB");
            assert_eq!(cpu_bytes(u64::MAX - 4), None);
        }
    }

    /// Who wrote a slot, as XCL's record of its views tells it: XCL (the memory its view names –
    /// an empty V#'s too –, a copy XCL made of its view: that view), the title over a view of
    /// XCL's, the title where XCL wrote nothing; without the record (the root views off) not known.
    #[test]
    fn who_wrote_a_slot_is_told_by_xcl_s_record() {
        use super::super::console_heap::{self, Writer};
        if crate::gpu::uma::get().is_none() {
            return;
        }
        let obj = 0x7F0F_4E00usize;
        assert!(console_heap::register(obj, 4, 0x7F0F_5000, 0, 32, false, false, true));
        let v = console_heap::start(obj).unwrap() as usize;
        let s: Vec<console_heap::Slot> = (0..4).map(|k| console_heap::slot((v + 32 * k) as u64).unwrap()).collect();
        let recorded = {
            let _roots = budget_for_test(&[], 2, 16);
            console_heap::write_view(&s[0], &[0; 4], "buffer SRV", || Some((0x5F_0000_4000, 4096)));
            let w = crate::gpu::desc::buffer_words(0x5F_0000_5000, 0, 64, 22);
            console_heap::write_view(&s[1], &w, "buffer UAV by address", || None);
            // the title's own bytes in slot 2 (where XCL wrote nothing), then over slot 1's
            let peek1 = console_heap::peek(v + 32 + 4).unwrap();
            let mine = crate::gpu::desc::cbv_words(0x5F_0000_6000, 256);
            // (the slots' memory: the heap's, registered until the end of the test)
            unsafe { std::ptr::copy_nonoverlapping(mine.as_ptr(), (v + 64) as *mut u32, 4) };
            let peek2 = console_heap::peek(v + 64).unwrap();
            let peek0 = console_heap::peek(v).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(mine.as_ptr(), (v + 32) as *mut u32, 4) };
            let over = console_heap::peek(v + 32).unwrap();
            // slot 0 copied into slot 3 by CopyDescriptors (`copy_words`)
            console_heap::copy_words(&s[0], &s[3]);
            let copy = console_heap::peek(v + 96).unwrap();
            (recording(), peek0, peek1, peek2, over, copy)
        };
        let off = console_heap::peek(v).unwrap();
        console_heap::unregister(obj);
        let (on, peek0, peek1, peek2, over, copy) = recorded;
        assert_eq!((peek0.heap, peek0.k, peek0.at, peek1.k, peek1.at), (obj, 0, v, 1, v + 32), "a slot's number and first byte");
        assert_eq!(off.writer, Writer::Unknown("XCL's views are not recorded"), "without the root views nothing is recorded");
        if !on {
            // XCL_SKIP_CS_ROOTS=0: XCL's views are not recorded at all
            assert_eq!(peek0.writer, Writer::Unknown("XCL's views are not recorded"));
            return;
        }
        assert_eq!(peek0.writer, Writer::Xcl("buffer SRV", Some((0x5F_0000_4000, 4096))));
        assert_eq!(peek1.writer, Writer::Xcl("buffer UAV by address", None));
        assert_eq!(peek2.writer, Writer::Title);
        assert_eq!(over.writer, Writer::Over("buffer UAV by address"));
        assert_eq!(copy.writer, Writer::Xcl("buffer SRV", Some((0x5F_0000_4000, 4096))), "a copy of XCL's view: that view, its memory");
        assert_eq!(writer_text(&over.writer), "the title's bytes (over XCL's buffer UAV by address)");
        assert_eq!(writer_text(&peek0.writer), "XCL's buffer SRV");
    }

    /// XCL's record tells a slot's writer by all 8 of its words (F-5): the title's bytes that differ
    /// only in the words XCL's V# left are the title's; 32 zero bytes stay XCL's empty V# – or a copy
    /// of one, the same bytes (the line hedges: `slot_lines`). A CopyDescriptors copy gets the
    /// source's record only while the source holds XCL's bytes (F-7) – as XCL wrote them: a T#
    /// renumbered for its new slot is still XCL's view. Heaps and title memory 0x7A0C_5xxx,
    /// 0x5A_xxxx.
    #[test]
    fn a_slot_s_record_holds_only_while_its_bytes_are_xcl_s() {
        use super::super::console_heap::{self, Writer};
        if crate::gpu::uma::get().is_none() {
            return;
        }
        let obj = 0x7A0C_5E00usize;
        assert!(console_heap::register(obj, 4, 0x7A0C_5000, 0, 32, false, false, true));
        let v = console_heap::start(obj).unwrap() as usize;
        unsafe { std::ptr::write_bytes(v as *mut u8, 0, 4 * 32) };
        let s: Vec<console_heap::Slot> = (0..4).map(|k| console_heap::slot((v + 32 * k) as u64).unwrap()).collect();
        let (a, b) = (0x5A_0000_2000usize, 0x5A_0000_3000u64);
        let got = {
            let _roots = budget_for_test(&[], 2, 16);
            // an empty V# of XCL's, then the title's bytes that differ in words 4-7 only, then zeros
            console_heap::write_view(&s[0], &[0; 4], "buffer UAV", || Some((a, 64)));
            let mine = [0u32, 0, 0, 0, 1, 2, 3, 4];
            unsafe { std::ptr::copy_nonoverlapping(mine.as_ptr(), v as *mut u32, 8) };
            let differs = console_heap::peek(v).unwrap().writer;
            unsafe { std::ptr::write_bytes(v as *mut u8, 0, 32) };
            let zeros = console_heap::peek(v).unwrap().writer;
            // XCL's V# in slot 1, the title's CBV over it, then slot 1 copied to slot 2 by CopyDescriptors
            let xcl = crate::gpu::desc::buffer_words(a as u64, 0, 64, 22);
            console_heap::write_view(&s[1], &xcl, "buffer SRV", || Some((a, 64)));
            let title = crate::gpu::desc::cbv_words(b, 256);
            unsafe { std::ptr::copy_nonoverlapping(title.as_ptr(), (v + 32) as *mut u32, 4) };
            console_heap::copy_words(&s[1], &s[2]);
            let stale = console_heap::peek(v + 64).unwrap().writer;
            // XCL's V# in slot 1 again: its copy in slot 3 is that view
            console_heap::write_view(&s[1], &xcl, "buffer SRV", || Some((a, 64)));
            console_heap::copy_words(&s[1], &s[3]);
            let fresh = console_heap::peek(v + 96).unwrap().writer;
            // XCL's T# in slot 0, copied to slot 2: its word 0 renumbered for slot 2 (its PC view's
            // index) – the source still holds XCL's bytes
            let t = crate::gpu::desc::xcl_image_for_view(s[0].index, 56, crate::gpu::desc::ImageType::D2, 64, 64, 1, 1);
            console_heap::write_view(&s[0], &t, "texture SRV", || Some((a, 0)));
            console_heap::copy_words(&s[0], &s[2]);
            let image = (console_heap::peek(v + 64).unwrap().writer, s[0].index != s[2].index);
            (recording(), differs, zeros, stale, fresh, image)
        };
        console_heap::unregister(obj);
        let (on, differs, zeros, stale, fresh, image) = got;
        if !on {
            // XCL_SKIP_CS_ROOTS=0: XCL's views are not recorded at all
            assert_eq!(differs, Writer::Unknown("XCL's views are not recorded"));
            return;
        }
        assert_eq!(differs, Writer::Over("buffer UAV"), "the title's bytes in the words XCL's empty V# left as they were");
        assert_eq!(zeros, Writer::Xcl("buffer UAV", Some((a, 64))), "32 zero bytes: XCL's empty V#, or a copy of one");
        assert_eq!(stale, Writer::Xcl("view copied by CopyDescriptors", None), "a copy of the title's bytes over XCL's view names no memory of XCL's");
        assert_eq!(fresh, Writer::Xcl("buffer SRV", Some((a, 64))), "a copy of XCL's view: that view, its memory");
        assert_eq!(image, (Writer::Xcl("texture SRV", Some((a, 0))), true), "a copy of XCL's T#, renumbered: that view");
    }

    /// XCL's views are recorded only while skips are left to log (F-2): a listed program's 2, or
    /// 16 in all, spend the budget – past it XCL's views are not recorded (nothing reads the record
    /// any more). Heaps and title memory 0x7A0C_6xxx, 0x5A_xxxx.
    #[test]
    fn xcl_s_views_are_not_recorded_once_the_budget_is_spent() {
        use super::super::console_heap::{self, Writer};
        let h = 0x7A0C_0000_0000_6001u64;
        let one = Budget::new(&[h], 2, 16);
        assert!(!one.spent());
        assert!(one.admit(h).is_some() && !one.spent(), "one skip of its 2");
        assert!(one.admit(h).is_some() && one.spent(), "its 2: none left to log");
        let all = Budget::new(&[h, h + 1], 2, 3);
        for g in [h, h, h + 1] {
            assert!(all.admit(g).is_some());
        }
        assert!(all.spent(), "3 in all");
        assert!(!Budget::new(&[], 2, 16).spent(), "a list of none never runs out by its programs");
        if crate::gpu::uma::get().is_none() {
            return;
        }
        let obj = 0x7A0C_6E00usize;
        assert!(console_heap::register(obj, 2, 0x7A0C_6000, 0, 32, false, false, true));
        let v = console_heap::start(obj).unwrap() as usize;
        unsafe { std::ptr::write_bytes(v as *mut u8, 0, 2 * 32) };
        let s: Vec<console_heap::Slot> = (0..2).map(|k| console_heap::slot((v + 32 * k) as u64).unwrap()).collect();
        let got = {
            let _roots = budget_for_test(&[h], 2, 16);
            let before = recording();
            console_heap::write_view(&s[0], &[0; 4], "buffer SRV", || Some((0x5A_0000_6000, 64)));
            let (first, second) = (admit(h), admit(h));
            let after = recording();
            console_heap::write_view(&s[1], &[0; 4], "buffer SRV", || Some((0x5A_0000_6100, 64)));
            (before, (first, second), after, console_heap::peek(v).unwrap().writer, console_heap::peek(v + 32).unwrap().writer)
        };
        console_heap::unregister(obj);
        let (before, admitted, after, recorded, past) = got;
        if !switch() {
            assert!(!before && !after, "XCL_SKIP_CS_ROOTS=0: never recorded");
            return;
        }
        assert_eq!(admitted, (Some((1, 1)), Some((2, 2))));
        assert!(before && !after, "recorded until the budget is spent");
        assert_eq!(recorded, Writer::Xcl("buffer SRV", Some((0x5A_0000_6000, 64))), "recorded while skips were left to log – and still read");
        assert!(!matches!(past, Writer::Xcl(..)), "not recorded past the budget: {past:?}");
    }

    /// XCL's T# names its texture by the resource, its address looked up when a line names the
    /// slot – not in the title's view call (F-2: `title_textures`' lock stays off the view path); a
    /// texture without a title address by then names none. Heap and resource 0x7A0C_7xxx.
    #[test]
    fn a_texture_view_s_address_is_looked_up_when_its_slot_is_named() {
        use super::super::console_heap::{self, Writer};
        if crate::gpu::uma::get().is_none() {
            return;
        }
        let res = 0x7A0C_7000usize;
        let (a1, a2) = (0x5A_0001_0000usize, 0x5A_0002_0000usize);
        let obj = 0x7A0C_7E00usize;
        assert!(console_heap::register(obj, 1, 0x7A0C_7100, 0, 32, false, false, true));
        let v = console_heap::start(obj).unwrap() as usize;
        let s = console_heap::slot(v as u64).unwrap();
        let t = crate::gpu::desc::xcl_image_for_view(s.index, 56, crate::gpu::desc::ImageType::D2, 64, 64, 1, 1);
        super::super::real::set_test_title_address(res, Some(a1));
        let got = {
            let _roots = budget_for_test(&[], 2, 16);
            console_heap::write_texture_view(&s, &t, "texture SRV", res);
            // (the texture placed elsewhere since the view was made, then gone)
            super::super::real::set_test_title_address(res, Some(a2));
            let moved = console_heap::peek(v).unwrap().writer;
            super::super::real::set_test_title_address(res, None);
            let gone = console_heap::peek(v).unwrap().writer;
            let words = console_heap::peek(v).unwrap().words;
            let line = unsafe { slot_lines("D3D12.X: XCL_SKIP_CS: 000000007a0c7000", 0, 0, view_of(&words), Some(gone), &mut 0) }.join("\n");
            (recording(), moved, gone, line)
        };
        console_heap::unregister(obj);
        let (on, moved, gone, line) = got;
        if !on {
            return;
        }
        assert_eq!(moved, Writer::Xcl("texture SRV", Some((a2, 0))), "looked up when the slot is named, not when the view was made");
        assert_eq!(gone, Writer::Xcl("texture SRV", None), "a texture with no title address now names none");
        assert!(line.contains("a PC view's index (its memory is the PC view's; no title address known); XCL's texture SRV"), "{line}");
    }

    /// Once XCL's record of its views is full, an empty slot it has no record of is "writer
    /// unknown" – never "no view of XCL's made there" (F-1): XCL may have made one there after the
    /// record filled. (A record of 1 slot of this thread's own; the process's is shared.) Heap
    /// 0x7A0C_8xxx.
    #[test]
    fn an_empty_slot_is_writer_unknown_once_the_record_is_full() {
        use super::super::console_heap;
        let Some(u) = crate::gpu::uma::get() else { return };
        let obj = 0x7A0C_8E00usize;
        assert!(console_heap::register(obj, 8, 0x7A0C_8000, 0, 32, false, false, true));
        let v = console_heap::start(obj).unwrap() as usize;
        unsafe { std::ptr::write_bytes(v as *mut u8, 0, 8 * 32) };
        let prefix = "D3D12.X: XCL_SKIP_CS: 000000007a0c8e00";
        let _ = console_heap::take_full_lines_for_test();
        let (lines, full) = {
            let _roots = budget_for_test(&[], 2, 16);
            let _record = console_heap::record_for_test(1);
            // slot 0: XCL's empty V#, recorded; slots 1 and 2: XCL's empty V#s with the record full
            console_heap::write_view(&console_heap::slot(v as u64).unwrap(), &[0; 4], "buffer SRV", || Some((0x5A_0000_8000, 64)));
            console_heap::write_view(&console_heap::slot((v + 32) as u64).unwrap(), &[0; 4], "buffer UAV", || Some((0x5A_0000_8100, 64)));
            console_heap::write_view(&console_heap::slot((v + 64) as u64).unwrap(), &[0; 4], "buffer UAV", || Some((0x5A_0000_8200, 64)));
            (unsafe { table_lines(prefix, 2, (v - u.base()) as u32, &mut 0) }, console_heap::take_full_lines_for_test())
        };
        console_heap::unregister(obj);
        if !switch() {
            return;
        }
        assert_eq!(full, vec!["D3D12.X: XCL_SKIP_CS: XCL's record of the views it writes is full (1 slots): later slots' writers are unknown".to_string()], "said once, when it filled");
        let head = &lines[0];
        assert!(head.contains("; empty, writer unknown (XCL's record of its views is full): [1, 2, 3, 4, 5, 6, 7]"), "{head}");
        assert!(!head.contains("no view of XCL's made there"), "{head}");
        assert!(lines.iter().any(|l| l.starts_with(&format!("{prefix} p2[0]: empty V# (XCL's buffer SRV named 0x5a00008000, 64 bytes"))), "{lines:?}");
    }
}
