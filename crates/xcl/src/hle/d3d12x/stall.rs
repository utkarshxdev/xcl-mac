//! The GPU stopped: what it had been given, and a way out.
//!
//! Each translated dispatch is noted for its command list (`note`): the console program (the
//! hash of its blob – the name the translation cache gives it), its groups, or for an
//! ExecuteIndirect where its arguments are and whether XCL checked their group counts first
//! (`indirect::sanitize`). ExecuteCommandLists and KickoffX hand what their lists noted since
//! their last submission to the queue's history (`submitted`: the last 16 submissions of each
//! queue, with the fence values the queue was told to signal after each).
//!
//! A thread looks at the title's fences every second (`watch`). One that stays short of what a
//! queue was told to signal for 10 s, while no queue waits for a value nobody was told to signal
//! yet, is a GPU that makes no progress: the submissions still in flight on each queue are
//! logged (`[stall]`), again every 30 s while it lasts. With `XCL_GPU_STALL_EXIT=<s>` the title
//! is ended once that has lasted s seconds (`real::end_title`: its threads stopped, its fences
//! signalled, the GPU drained for up to 10 s, the process ended within 15 s).
//!
//! GTA VI 1.0.2.1 on a Mac (run 61): at its first world frame the GPU stayed 100 % busy in
//! compute for minutes – no Metal error, nothing in XCL's log, a title fence one value short –
//! until the process was killed; macOS freed the GPU about 10 s later.
//! `XCL_GPU_STALL_WATCH=0`: neither the notes nor the watch. Not covered: lists of console code
//! (`XCL_CONSOLE_LISTS=1`, `console_list`), and a fence two queues signal out of order.
//!
//! A list also counts its ExecuteIndirect of translated pipelines – compute and draws – by where
//! their arguments are, and each submission adds what it runs of them (`indirect_counts`: the
//! `GPU work so far` line sets them against those recorded; `[stall]` lines name the draws in
//! flight). `XCL_INDIRECT_SUBMITTED=0`: not counted.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Where an ExecuteIndirect's arguments are.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Args {
    /// a title buffer in unified memory (window k): what translated programs write is there
    Window(u8),
    /// an upload buffer (the CPU wrote them)
    Upload,
    /// a PC resource of its own: title memory outside unified memory – what translated
    /// programs write at the title's address does not reach it
    Own,
    /// not a buffer XCL knows
    Unknown,
}

impl Args {
    pub(super) fn describe(self) -> String {
        match self {
            Args::Window(k) => format!("in unified memory (window {k})"),
            Args::Upload => "in an upload buffer".into(),
            Args::Own => "outside unified memory (a PC resource of its own: what translated programs write at the title's address does not reach it)".into(),
            Args::Unknown => "in a resource XCL does not know".into(),
        }
    }

    pub(super) fn short(self) -> String {
        match self {
            Args::Window(k) => format!("window {k}"),
            Args::Upload => "upload".into(),
            Args::Own => "outside unified memory".into(),
            Args::Unknown => "unknown".into(),
        }
    }

    /// Its row in the counts by place: window, upload, own, unknown (B's census uses it too).
    pub(super) fn index(self) -> usize {
        match self {
            Args::Window(_) => 0,
            Args::Upload => 1,
            Args::Own => 2,
            Args::Unknown => 3,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum What {
    /// Dispatch(x, y, z)
    Groups([u32; 3]),
    /// ExecuteIndirect of up to `max` commands (`count`: with a count buffer); `checked`: their
    /// group counts went through XCL's check first (`indirect::sanitize`)
    Indirect { max: u32, args: Args, checked: bool, count: bool },
    /// not recorded (`XCL_SKIP_CS`)
    Skipped,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Rec {
    /// the console program (fnv64 of its blob); 0: not known
    pub(super) hash: u64,
    /// threads in a group of it (0: not known)
    pub(super) threads: u32,
    pub(super) what: What,
}

/// translated compute ExecuteIndirect calls, those of them whose group counts were checked,
/// dispatches not recorded for `XCL_SKIP_CS`
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(super) fn count_indirect(checked: bool) {
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    if checked {
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn count_skipped() {
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
}

/// (translated compute ExecuteIndirect, checked, skipped for `XCL_SKIP_CS`) so far
pub(super) fn counts() -> [u64; 3] {
    std::array::from_fn(|k| COUNTS[k].load(Ordering::Relaxed))
}

/// Whether dispatches are noted and the fences watched (`XCL_GPU_STALL_WATCH=0`: not).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_GPU_STALL_WATCH").map_or(true, |v| v.trim() != "0"))
}

/// records kept for a list (more are counted)
const LIST_RECS: usize = 512;
/// records kept for a submission (its last ones: the work a stopped GPU most likely was at)
const SUB_RECS: usize = 2048;
/// submissions kept for a queue
const QUEUE_SUBS: usize = 16;

#[derive(Default)]
struct Ledger {
    /// the newest records (up to LIST_RECS: the oldest go first)
    recs: VecDeque<Rec>,
    /// records noted since the list began to record (`recs` holds the last of them)
    total: u64,
    /// how many of them a submission took already (a list KickoffX submits records on)
    taken: u64,
    /// ExecuteIndirect of translated pipelines noted since the list began to record, by kind
    /// (compute, draws) and place (`Args::index`) – draws have no records
    indirect: [[u64; 4]; 2],
    /// how many of them a submission took already
    indirect_taken: [[u64; 4]; 2],
}

impl Ledger {
    /// What a submission of the list runs of its ExecuteIndirect: those noted since its last
    /// submission (`fresh`) – or, a closed list run again, all of them.
    fn take_indirect(&mut self, fresh: bool) -> [[u64; 4]; 2] {
        let run = std::array::from_fn(|g| std::array::from_fn(|p| if fresh { self.indirect[g][p] - self.indirect_taken[g][p] } else { self.indirect[g][p] }));
        self.indirect_taken = self.indirect;
        run
    }
}

static LEDGERS: Mutex<Option<HashMap<usize, Ledger>>> = Mutex::new(None);

/// ExecuteIndirect of translated pipelines by kind (compute, draws) and place of their
/// arguments (`Args::index`), counted in each submission of the list that recorded them
/// (`submitted`: a list run again runs them again; one never submitted, never). Those recorded
/// are the census's (`indirect::census`: checked first or sent as they were).
static SUBMITTED: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];

/// Whether the ExecuteIndirect of translated pipelines are counted by place for their lists, and
/// as run with each submission (`XCL_INDIRECT_SUBMITTED=0`, or `XCL_GPU_STALL_WATCH=0`: not).
pub(super) fn indirect_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on() && *ON.get_or_init(|| std::env::var("XCL_INDIRECT_SUBMITTED").map_or(true, |v| v.trim() != "0"))
}

/// ExecuteIndirect in lists submitted so far by kind and place – Err: not counted (the switch).
pub(super) fn indirect_counts() -> Result<[[u64; 4]; 2], &'static str> {
    if !on() {
        return Err("XCL_GPU_STALL_WATCH=0");
    }
    if !indirect_on() {
        return Err("XCL_INDIRECT_SUBMITTED=0");
    }
    Ok(std::array::from_fn(|g| std::array::from_fn(|p| SUBMITTED[g][p].load(Ordering::Relaxed))))
}

/// An ExecuteIndirect of a translated draw pipeline recorded on `list` with its arguments in
/// `args` (no record: the stall ledger names compute programs): counted for the list, and as run
/// in each submission of it.
pub(super) fn note_indirect_draw(list: *mut c_void, args: Args) {
    if !indirect_on() {
        return;
    }
    let mut g = LEDGERS.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(HashMap::new).entry(list as usize).or_default().indirect[1][args.index()] += 1;
}

/// A translated dispatch recorded on `list`.
pub(super) fn note(list: *mut c_void, rec: Rec) {
    if !on() {
        return;
    }
    // (a compute ExecuteIndirect: by place for the list, and as run with each submission of it)
    let place = match rec.what {
        What::Indirect { args, .. } if indirect_on() => Some(args.index()),
        _ => None,
    };
    let mut g = LEDGERS.lock().unwrap_or_else(|e| e.into_inner());
    let l = g.get_or_insert_with(HashMap::new).entry(list as usize).or_default();
    if l.recs.len() == LIST_RECS {
        l.recs.pop_front();
    }
    l.recs.push_back(rec);
    l.total += 1;
    if let Some(p) = place {
        l.indirect[0][p] += 1;
    }
}

/// `list` records anew (Reset, a split's new segment) or is gone.
pub(super) fn list_reset(list: *mut c_void) {
    if !on() {
        return;
    }
    if let Some(m) = LEDGERS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&(list as usize));
    }
}

struct Sub {
    serial: u64,
    /// seconds into the run (the log's clock)
    at: f64,
    lists: usize,
    recs: Vec<Rec>,
    /// dispatches not kept
    more: u64,
    /// lists run again with nothing noted since their last submission: what they recorded
    again: bool,
    /// the submission's ExecuteIndirect by kind and place
    indirect: [[u64; 4]; 2],
    /// fence values the queue was told to signal after it
    signals: Vec<(usize, u64)>,
}

static QUEUES: Mutex<Option<HashMap<usize, VecDeque<Sub>>>> = Mutex::new(None);
static SERIAL: AtomicU64 = AtomicU64::new(0);

/// `lists` go to `queue` now (ExecuteCommandLists, KickoffX).
pub(super) fn submitted(queue: *mut c_void, lists: &[*mut c_void]) {
    if !on() || lists.is_empty() {
        return;
    }
    watch();
    let (mut recs, mut more, mut again) = (Vec::new(), 0u64, false);
    let mut share = [[0u64; 4]; 2];
    if let Some(m) = LEDGERS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for &l in lists {
            let Some(led) = m.get_mut(&(l as usize)) else { continue };
            // what was noted since its last submission – or, a closed list run again, all of it
            let new = led.total - led.taken;
            // its ExecuteIndirect as they run: those noted since its last submission – or, a closed
            // list run again, all (a draw's note has no record: either kind of note makes it fresh)
            let fresh = new > 0 || led.indirect != led.indirect_taken;
            let run = led.take_indirect(fresh);
            for g in 0..2 {
                for p in 0..4 {
                    share[g][p] += run[g][p];
                }
            }
            let (n, all) = if new > 0 { (new, false) } else { (led.total, true) };
            let kept = (n as usize).min(led.recs.len());
            recs.extend(led.recs.iter().skip(led.recs.len() - kept).copied());
            more += n - kept as u64;
            again |= all && n > 0;
            led.taken = led.total;
        }
    }
    if recs.len() > SUB_RECS {
        let cut = recs.len() - SUB_RECS;
        more += cut as u64;
        recs.drain(..cut);
    }
    for g in 0..2 {
        for p in 0..4 {
            if share[g][p] > 0 {
                SUBMITTED[g][p].fetch_add(share[g][p], Ordering::Relaxed);
            }
        }
    }
    let sub = Sub { serial: SERIAL.fetch_add(1, Ordering::Relaxed) + 1, at: crate::log::uptime(), lists: lists.len(), recs, more, again, indirect: share, signals: Vec::new() };
    let mut g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(HashMap::new).entry(queue as usize).or_default();
    if q.len() >= QUEUE_SUBS {
        q.pop_front();
    }
    q.push_back(sub);
}

/// `queue` was told to signal `fence` with `value` (after what it was given so far).
pub(super) fn note_signal(queue: *mut c_void, fence: usize, value: u64) {
    if !on() {
        return;
    }
    let mut g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = g.as_mut().and_then(|m| m.get_mut(&(queue as usize))).and_then(|q| q.back_mut()) {
        if s.signals.len() < 8 {
            s.signals.push((fence, value));
        }
    }
}

/// no progress this long: logged
const REPORT_AFTER: u64 = 10_000;
/// and again this often while it lasts
const REPORT_EVERY: u64 = 30_000;

/// a look is due every second; a longer gap (the process stopped – a debugger, a memory
/// sampler –, the Mac asleep) is time the GPU may not have had
const LOOK: u64 = 1_000;
const GAP: u64 = 3_000;

/// What the watch keeps between its looks.
#[derive(Default)]
struct Watch {
    /// fence → (completed value, since when it is short of its signal without moving – ms)
    seen: HashMap<usize, (u64, u64)>,
    /// when this stall was last logged (None: none is going on)
    logged: Option<u64>,
    /// the last look
    last: Option<u64>,
}

/// Title fences short of what their queue was told to signal: (fence, completed, signalled,
/// for how long – ms), and the longest.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Stuck {
    fences: Vec<(usize, u64, u64, u64)>,
    longest: u64,
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Fine,
    Report(Stuck),
    Exit(Stuck),
}

impl Watch {
    /// One look at `fences` (`fence_x::snapshot`: fence, completed, signalled, waited) at `now`
    /// (ms); `exit_after` (ms): `XCL_GPU_STALL_EXIT`.
    fn look(&mut self, now: u64, fences: &[(usize, u64, u64, u64)], exit_after: Option<u64>) -> Verdict {
        // a gap between looks counts as one look: the clocks move on by what is over
        if let Some(last) = self.last {
            let gap = now.saturating_sub(last);
            if gap > GAP {
                let skip = gap - LOOK;
                for e in self.seen.values_mut() {
                    e.1 = (e.1 + skip).min(now);
                }
                if let Some(t) = self.logged.as_mut() {
                    *t = (*t + skip).min(now);
                }
            }
        }
        self.last = Some(now);
        // a fence's clock runs while it is short of its signal and does not move: one complete
        // (an idle fence) or one that moved starts again – a fence idle for minutes and then
        // signalled is not short for minutes
        for &(f, done, sig, _) in fences {
            let e = self.seen.entry(f).or_insert((done, now));
            if e.0 != done || done >= sig {
                *e = (done, now);
            }
        }
        // a queue told to wait for a value no queue was told to signal yet: it waits for the
        // title (a Signal still to come, or the CPU's), and so may every fence behind it – their
        // clocks start again when that wait can be satisfied
        let held = fences.iter().any(|&(_, done, sig, wait)| done < wait && sig < wait);
        if held {
            for e in self.seen.values_mut() {
                e.1 = now;
            }
            self.logged = None;
            return Verdict::Fine;
        }
        let fences: Vec<(usize, u64, u64, u64)> = fences
            .iter()
            .filter(|&&(_, done, sig, _)| done < sig)
            .map(|&(f, done, sig, _)| (f, done, sig, now.saturating_sub(self.seen.get(&f).map_or(now, |e| e.1))))
            .collect();
        let longest = fences.iter().map(|s| s.3).max().unwrap_or(0);
        if fences.is_empty() {
            self.logged = None;
            return Verdict::Fine;
        }
        let stuck = Stuck { fences, longest };
        if exit_after.is_some_and(|e| longest >= e) {
            return Verdict::Exit(stuck);
        }
        if longest < REPORT_AFTER {
            self.logged = None;
            return Verdict::Fine;
        }
        if self.logged.is_some_and(|t| now.saturating_sub(t) < REPORT_EVERY) {
            return Verdict::Fine;
        }
        self.logged = Some(now);
        Verdict::Report(stuck)
    }
}

/// `XCL_GPU_STALL_EXIT=<s>` in ms (None: not set, or 0)
fn exit_after() -> Option<u64> {
    static V: OnceLock<Option<u64>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XCL_GPU_STALL_EXIT").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&s| s > 0).map(|s| s.saturating_mul(1000)))
}

/// The process ends with this code when `XCL_GPU_STALL_EXIT` ends it.
pub const STALL_EXIT_CODE: u32 = 0x5741_11ED;

/// The watch's thread (started with the first submission; not in unit tests – they test
/// `Watch::look` – whose fences come and go).
fn watch() {
    if cfg!(test) {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let exit_after = exit_after();
        if let Some(ms) = exit_after {
            crate::xlog_info!("[stall] XCL_GPU_STALL_EXIT: the title is ended when the GPU makes no progress for {} s", ms / 1000);
        }
        let spawned = std::thread::Builder::new().name("xcl-stallwatch".into()).spawn(move || {
            let mut w = Watch::default();
            let t0 = std::time::Instant::now();
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let now = t0.elapsed().as_millis() as u64;
                let fences = super::fence_x::snapshot();
                match w.look(now, &fences, exit_after) {
                    Verdict::Fine => {}
                    Verdict::Report(s) => report(&s, &fences),
                    Verdict::Exit(s) => {
                        report(&s, &fences);
                        crate::xlog_error!("[stall] XCL_GPU_STALL_EXIT: no GPU progress for {:.0} s – ending the title", s.longest as f64 / 1000.0);
                        crate::report::write_final(None);
                        crate::log::flush();
                        super::real::end_title(STALL_EXIT_CODE);
                    }
                }
            }
        });
        if let Err(e) = spawned {
            crate::xlog_warn!("[stall] no thread to watch the GPU's progress: {e}");
        }
    });
}

fn report(s: &Stuck, fences: &[(usize, u64, u64, u64)]) {
    let parts: Vec<String> = s.fences.iter().map(|&(f, done, sig, ms)| format!("fence {f:#x} at {done:#x} of {sig:#x} for {:.0} s", ms as f64 / 1000.0)).collect();
    crate::xlog_warn!("[stall] the GPU has made no progress: {}; no queue waits for a value nobody was told to signal", parts.join(", "));
    for line in in_flight(fences) {
        crate::xlog_warn!("[stall] {line}");
    }
    crate::log::flush();
}

/// Each queue's submissions after the last one whose fence signals all completed (up to 6 of
/// them, the latest).
fn in_flight(fences: &[(usize, u64, u64, u64)]) -> Vec<String> {
    let done_of = |f: usize| fences.iter().find(|e| e.0 == f).map_or(u64::MAX, |e| e.1);
    let g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_ref() else { return vec!["no submission noted".into()] };
    let mut queues: Vec<(&usize, &VecDeque<Sub>)> = m.iter().collect();
    queues.sort_by_key(|(q, _)| **q);
    let mut out = Vec::new();
    for (q, subs) in queues {
        let last_done = subs.iter().rposition(|s| !s.signals.is_empty() && s.signals.iter().all(|&(f, v)| done_of(f) >= v));
        let flight: Vec<&Sub> = subs.iter().skip(last_done.map_or(0, |i| i + 1)).collect();
        if flight.is_empty() {
            continue;
        }
        out.push(format!(
            "queue {q:#x}: {} submission(s) not known to be finished{}",
            flight.len(),
            if flight.len() > 6 { " (the last 6)" } else { "" }
        ));
        for s in flight.iter().skip(flight.len().saturating_sub(6)) {
            out.push(format!("  {}", describe(s, &done_of)));
        }
    }
    out
}

/// One submission: its dispatches by program (in the order first recorded), then its signals.
fn describe(s: &Sub, done_of: &dyn Fn(usize) -> u64) -> String {
    #[derive(Default)]
    struct P {
        hash: u64,
        threads: u32,
        direct: u64,
        groups: u64,
        largest: [u32; 3],
        indirect: u64,
        max: u32,
        args: Vec<Args>,
        checked: u64,
        count: bool,
        skipped: u64,
    }
    let mut ps: Vec<P> = Vec::new();
    for r in &s.recs {
        let i = match ps.iter().position(|p| p.hash == r.hash) {
            Some(i) => i,
            None => {
                ps.push(P { hash: r.hash, threads: r.threads, ..Default::default() });
                ps.len() - 1
            }
        };
        let p = &mut ps[i];
        match r.what {
            What::Groups(g) => {
                p.direct += 1;
                let n = u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]);
                p.groups = p.groups.saturating_add(n);
                if n > u64::from(p.largest[0]) * u64::from(p.largest[1]) * u64::from(p.largest[2]) {
                    p.largest = g;
                }
            }
            What::Indirect { max, args, checked, count } => {
                p.indirect += 1;
                p.max = p.max.max(max);
                if !p.args.contains(&args) {
                    p.args.push(args);
                }
                p.checked += u64::from(checked);
                p.count |= count;
            }
            What::Skipped => p.skipped += 1,
        }
    }
    let dispatches = s.recs.len() as u64 + s.more;
    let mut line = format!(
        "#{} at {:.3} s, {} list(s){}, {dispatches} dispatch(es)",
        s.serial,
        s.at,
        s.lists,
        if s.again { " run again as recorded" } else { "" }
    );
    if s.more > 0 {
        line.push_str(&format!(" ({} not kept)", s.more));
    }
    // (draws have no records: their count, and how many have their arguments outside unified memory)
    let draws: u64 = s.indirect[1].iter().sum();
    if draws > 0 {
        line.push_str(&format!(", {draws} draw ExecuteIndirect ({} with arguments outside unified memory)", s.indirect[1][Args::Own.index()]));
    }
    let shown = ps.len().min(16);
    for p in &ps[..shown] {
        let name = if p.hash == 0 { "an unknown program".to_string() } else { format!("{:016x}", p.hash) };
        line.push_str(&format!("; {name}"));
        if p.threads != 0 {
            line.push_str(&format!(" ({} threads)", p.threads));
        }
        if p.direct > 0 {
            line.push_str(&format!(
                ": {} × Dispatch, {} groups (largest {}×{}×{})",
                p.direct, p.groups, p.largest[0], p.largest[1], p.largest[2]
            ));
        }
        if p.indirect > 0 {
            let args: Vec<String> = p.args.iter().map(|a| a.short()).collect();
            line.push_str(&format!(
                ": {} × ExecuteIndirect (up to {} command(s){}, arguments {}, {} checked)",
                p.indirect,
                p.max,
                if p.count { ", a count buffer" } else { "" },
                args.join(" / "),
                p.checked
            ));
        }
        if p.skipped > 0 {
            line.push_str(&format!(": {} skipped (XCL_SKIP_CS)", p.skipped));
        }
    }
    if ps.len() > shown {
        line.push_str(&format!("; … {} more program(s)", ps.len() - shown));
    }
    for &(f, v) in &s.signals {
        let done = done_of(f) >= v;
        line.push_str(&format!(" – then fence {f:#x} = {v:#x} ({})", if done { "done" } else { "not done" }));
    }
    line
}

/// `XCL_SKIP_CS=<hash>,…`: translated console compute programs (fnv64 of the blob, hex – the
/// translation cache's file name and the `[stall]` lines) whose dispatches are not recorded at
/// all (a lever for a test run; the title's work that depends on them is not done). The program
/// is still translated and built – its hash is known from its pipeline –, and lists of console
/// code (`XCL_CONSOLE_LISTS=1`) are not covered.
pub(super) fn skipped(hash: u64) -> bool {
    #[cfg(test)]
    if hash != 0 && TEST_SKIP.with(|s| s.borrow().contains(&hash)) {
        return true;
    }
    hash != 0 && skip_list().contains(&hash)
}

/// The programs `XCL_SKIP_CS` lists (read once; `skip_roots` builds its budget from them).
pub(super) fn skip_list() -> &'static [u64] {
    static SKIP: OnceLock<Vec<u64>> = OnceLock::new();
    SKIP.get_or_init(|| {
        let v = parse_hashes(&std::env::var("XCL_SKIP_CS").unwrap_or_default());
        if !v.is_empty() {
            let names: Vec<String> = v.iter().map(|h| format!("{h:016x}")).collect();
            crate::xlog_warn!("XCL_SKIP_CS: dispatches of {} are not recorded", names.join(", "));
        }
        v
    })
}

#[cfg(test)]
thread_local! {
    /// (tests) programs this thread's binds skip as if `XCL_SKIP_CS` listed them
    static TEST_SKIP: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// (tests) `hashes` are skipped on this thread until the guard goes (`skipped`; the process's
/// list is a OnceLock of the environment's).
#[cfg(test)]
pub(super) fn skip_for_test(hashes: &[u64]) -> impl Drop {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_SKIP.with(|s| s.borrow_mut().clear());
        }
    }
    TEST_SKIP.with(|s| *s.borrow_mut() = hashes.to_vec());
    Restore
}

pub(super) fn parse_hashes(s: &str) -> Vec<u64> {
    s.split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .filter_map(|t| u64::from_str_radix(t.trim_start_matches("0x").trim_start_matches("0X"), 16).ok())
        .collect()
}

/// `list`'s ExecuteIndirect noted since it began to record, by kind and place (none: zeros).
#[cfg(test)]
pub(super) fn ledger_indirect_for_test(list: *mut c_void) -> [[u64; 4]; 2] {
    LEDGERS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&(list as usize))).map_or([[0; 4]; 2], |l| l.indirect)
}

#[cfg(test)]
mod tests {
    use super::*;

    const F: usize = 0x7fba_f98b_6610;

    #[test]
    fn a_fence_that_keeps_moving_is_never_a_stall() {
        let mut w = Watch::default();
        for t in 0..120u64 {
            // always one value behind, but moving
            let v = (w.look(t * 1000, &[(F, t, t + 1, 0)], Some(30_000)), t);
            assert_eq!(v.0, Verdict::Fine, "at {t} s");
        }
    }

    #[test]
    fn a_fence_stuck_short_of_its_signal_is_reported_after_10_s_then_every_30_s() {
        let mut w = Watch::default();
        let mut reports = Vec::new();
        for t in 0..=75u64 {
            match w.look(t * 1000, &[(F, 0x1324, 0x1325, 0), (0x1000, 7, 7, 7)], None) {
                Verdict::Report(s) => {
                    assert_eq!(s.fences, vec![(F, 0x1324, 0x1325, t * 1000)]);
                    reports.push(t);
                }
                Verdict::Exit(_) => panic!("no XCL_GPU_STALL_EXIT"),
                Verdict::Fine => {}
            }
        }
        assert_eq!(reports, vec![10, 40, 70]);
    }

    #[test]
    fn the_exit_comes_after_its_seconds_and_not_before() {
        let mut w = Watch::default();
        let mut exit = None;
        for t in 0..=40u64 {
            if let Verdict::Exit(s) = w.look(t * 1000, &[(F, 5, 6, 0)], Some(30_000)) {
                assert_eq!(s.longest, t * 1000);
                exit = Some(t);
                break;
            }
        }
        assert_eq!(exit, Some(30));
        // an exit shorter than the report's 10 s comes first
        let mut w = Watch::default();
        let first = (0..20u64).find(|&t| matches!(w.look(t * 1000, &[(F, 5, 6, 0)], Some(5_000)), Verdict::Exit(_)));
        assert_eq!(first, Some(5));
    }

    #[test]
    fn a_queue_held_by_a_wait_nobody_signals_is_not_a_gpu_stall() {
        let mut w = Watch::default();
        let g = 0x2000;
        for t in 0..60u64 {
            // F short of its signal; another queue waits on g for 9, signalled only up to 8
            let v = w.look(t * 1000, &[(F, 5, 6, 0), (g, 8, 8, 9)], Some(30_000));
            assert_eq!(v, Verdict::Fine, "at {t} s");
        }
        // the title signals g (seen at 60 s): F's clock runs from the last look that saw the
        // wait held (59 s) – a queue let go needs a moment
        let first = (60..120u64).find(|&t| matches!(w.look(t * 1000, &[(F, 5, 6, 0), (g, 9, 9, 9)], Some(30_000)), Verdict::Report(_)));
        assert_eq!(first, Some(69));
        let exit = (70..120u64).find(|&t| matches!(w.look(t * 1000, &[(F, 5, 6, 0), (g, 9, 9, 9)], Some(30_000)), Verdict::Exit(_)));
        assert_eq!(exit, Some(89));
    }

    #[test]
    fn a_stall_that_ends_is_forgotten() {
        let mut w = Watch::default();
        for t in 0..=10u64 {
            w.look(t * 1000, &[(F, 5, 6, 0)], None);
        }
        assert!(w.logged.is_some());
        assert_eq!(w.look(11_000, &[(F, 6, 6, 0)], None), Verdict::Fine);
        assert!(w.logged.is_none());
        // a new one is reported 10 s after the fence last moved (to 6, at 11 s)
        let first = (12..40u64).find(|&t| matches!(w.look(t * 1000, &[(F, 6, 7, 0)], None), Verdict::Report(_)));
        assert_eq!(first, Some(21));
    }

    fn rec(hash: u64, what: What) -> Rec {
        Rec { hash, threads: 64, what }
    }

    #[test]
    fn a_fence_idle_for_long_then_signalled_is_not_a_stall() {
        let mut w = Watch::default();
        for t in 0..=40u64 {
            assert_eq!(w.look(t * 1000, &[(F, 7, 7, 0)], Some(30_000)), Verdict::Fine, "idle at {t} s");
        }
        // the next frame is in flight at the next look, and again at the one after
        assert_eq!(w.look(41_000, &[(F, 7, 8, 0)], Some(30_000)), Verdict::Fine);
        assert_eq!(w.look(42_000, &[(F, 7, 8, 0)], Some(30_000)), Verdict::Fine);
        // a real hang from there still ends the title 30 s after it began (at 40 s)
        let exit = (43..120u64).find(|&t| matches!(w.look(t * 1000, &[(F, 7, 8, 0)], Some(30_000)), Verdict::Exit(_)));
        assert_eq!(exit, Some(70));
    }

    #[test]
    fn a_gap_between_looks_is_not_counted() {
        // the process stopped (or the Mac slept) for 40 s with a frame in flight
        let mut w = Watch::default();
        assert_eq!(w.look(0, &[(F, 5, 6, 0)], Some(30_000)), Verdict::Fine);
        assert_eq!(w.look(40_000, &[(F, 5, 6, 0)], Some(30_000)), Verdict::Fine);
        // a real hang from there: its clock stood at 1 s after the gap
        let exit = (41..120u64).find(|&t| matches!(w.look(t * 1000, &[(F, 5, 6, 0)], Some(30_000)), Verdict::Exit(_)));
        assert_eq!(exit, Some(69));
        // a memory sampler stopping the process 5 s every 16 s: the hang still ends the title
        let mut w = Watch::default();
        let (mut t, mut looks) = (0u64, 0u32);
        let exit = loop {
            if let Verdict::Exit(s) = w.look(t, &[(F, 5, 6, 0)], Some(30_000)) {
                break (t, s.longest);
            }
            looks += 1;
            t += if looks % 12 == 0 { 5_500 } else { 1_000 };
            assert!(t < 120_000, "no exit");
        };
        assert!(exit.0 >= 30_000 && exit.0 <= 50_000 && exit.1 >= 30_000, "{exit:?}");
    }

    #[test]
    fn submissions_take_what_their_lists_noted_since_the_last_one() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !on() {
            return;
        }
        let (list, other) = (0x51_0000usize as *mut c_void, 0x51_1000usize as *mut c_void);
        let queue = 0x51_2000usize as *mut c_void;
        list_reset(list);
        list_reset(other);
        note(list, rec(1, What::Groups([2, 3, 1])));
        note(list, rec(2, What::Indirect { max: 1, args: Args::Own, checked: true, count: false }));
        note(other, rec(3, What::Skipped));
        submitted(queue, &[list, other]);
        // a list submitted and recording on
        note(list, rec(4, What::Groups([1, 1, 1])));
        submitted(queue, &[list]);
        // a closed list run again: what it recorded
        submitted(queue, &[list]);
        note_signal(queue, F, 0x1325);
        let g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let q = &g.as_ref().unwrap()[&(queue as usize)];
        let n = q.len();
        let hashes = |s: &Sub| s.recs.iter().map(|r| r.hash).collect::<Vec<_>>();
        assert_eq!(hashes(&q[n - 3]), vec![1, 2, 3]);
        assert!(!q[n - 3].again);
        assert_eq!(hashes(&q[n - 2]), vec![4]);
        assert!(!q[n - 2].again);
        assert_eq!(hashes(&q[n - 1]), vec![1, 2, 4]);
        assert!(q[n - 1].again);
        assert_eq!(q[n - 1].signals, vec![(F, 0x1325)]);
        let line = describe(&q[n - 3], &|_| 0);
        assert!(line.contains("0000000000000001 (64 threads): 1 × Dispatch, 6 groups (largest 2×3×1)"), "{line}");
        assert!(line.contains("0000000000000002 (64 threads): 1 × ExecuteIndirect (up to 1 command(s), arguments outside unified memory, 1 checked)"), "{line}");
        assert!(line.contains("0000000000000003 (64 threads): 1 skipped"), "{line}");
        drop(g);
        // in flight: everything after the last submission whose signals completed
        let lines = in_flight(&[(F, 0x1324, 0x1325, 0)]);
        assert!(lines.iter().any(|l| l.contains(&format!("queue {:#x}", queue as usize))), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("– then fence") && l.contains("(not done)")), "{lines:?}");
        list_reset(list);
        list_reset(other);
    }

    #[test]
    fn a_queue_keeps_its_last_16_submissions() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !on() {
            return;
        }
        let list = 0x52_0000usize as *mut c_void;
        let queue = 0x52_2000usize as *mut c_void;
        for k in 0..40u64 {
            list_reset(list);
            note(list, rec(k + 1, What::Groups([1, 1, 1])));
            submitted(queue, &[list]);
        }
        let g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let q = &g.as_ref().unwrap()[&(queue as usize)];
        assert_eq!(q.len(), QUEUE_SUBS);
        assert_eq!(q.back().unwrap().recs[0].hash, 40);
        assert_eq!(q.front().unwrap().recs[0].hash, 25);
        drop(g);
        list_reset(list);
    }

    #[test]
    fn a_list_keeps_its_newest_512_records_and_counts_the_rest() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !on() {
            return;
        }
        let list = 0x53_0000usize as *mut c_void;
        let queue = 0x53_2000usize as *mut c_void;
        list_reset(list);
        for k in 0..600u64 {
            note(list, rec(k, What::Groups([1, 1, 1])));
        }
        submitted(queue, &[list]);
        let g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.as_ref().unwrap()[&(queue as usize)].back().unwrap();
        assert_eq!((s.recs.len(), s.more), (LIST_RECS, 88));
        // the newest are kept: the work a stopped GPU most likely was at
        assert_eq!((s.recs[0].hash, s.recs[LIST_RECS - 1].hash), (88, 599));
        assert!(describe(s, &|_| 0).contains("600 dispatch(es) (88 not kept)"));
        drop(g);
        list_reset(list);
    }

    /// A submission of a list runs the ExecuteIndirect noted since its last one; a closed list run
    /// again runs all it recorded once more.
    #[test]
    fn a_lists_indirect_run_once_per_submission_and_all_again_when_run_again() {
        let mut l = Ledger { indirect: [[1, 0, 2, 0], [0, 0, 1, 0]], ..Default::default() };
        assert_eq!(l.take_indirect(true), [[1, 0, 2, 0], [0, 0, 1, 0]], "its first submission: all of it");
        assert_eq!(l.take_indirect(false), [[1, 0, 2, 0], [0, 0, 1, 0]], "run again: all of it again");
        l.indirect[0][2] += 3;
        assert_eq!(l.take_indirect(true), [[0, 0, 3, 0], [0; 4]], "recording on: what came since");
        assert_eq!(l.take_indirect(false), [[1, 0, 5, 0], [0, 0, 1, 0]], "run again: all of it");
    }

    /// The ExecuteIndirect counts by place follow the lists to their queue: a submission adds what
    /// its lists run (a list run again: all again; one that records on: what is new; one reset or
    /// never submitted: nothing), its `[stall]` line names the draws, and the process's counts
    /// grow by what was submitted.
    #[test]
    fn indirect_counts_follow_the_lists_that_go_to_a_queue() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !indirect_on() {
            return;
        }
        let (compute, draws, never) = (0x5D_0000usize as *mut c_void, 0x5D_1000usize as *mut c_void, 0x5D_2000usize as *mut c_void);
        let queue = 0x5D_3000usize as *mut c_void;
        for l in [compute, draws, never] {
            list_reset(l);
        }
        let s0 = indirect_counts().unwrap();
        let ei = |args: Args| rec(7, What::Indirect { max: 1, args, checked: true, count: false });
        note(compute, ei(Args::Own));
        note(compute, ei(Args::Own));
        note(compute, ei(Args::Window(1)));
        note_indirect_draw(draws, Args::Own);
        for _ in 0..5 {
            note(never, ei(Args::Own));
        }
        assert_eq!(ledger_indirect_for_test(never), [[0, 0, 5, 0], [0; 4]]);
        submitted(queue, &[compute, draws]);
        // run again: what it recorded
        submitted(queue, &[compute]);
        // recording on: what came since (no ExecuteIndirect)
        note(compute, rec(9, What::Groups([1, 1, 1])));
        submitted(queue, &[compute]);
        // reset: nothing of what it recorded before
        list_reset(compute);
        submitted(queue, &[compute]);
        let g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let q = &g.as_ref().unwrap()[&(queue as usize)];
        let n = q.len();
        assert_eq!(q[n - 4].indirect, [[1, 0, 2, 0], [0, 0, 1, 0]], "compute's and the draw's");
        assert!(describe(&q[n - 4], &|_| 0).contains(", 1 draw ExecuteIndirect (1 with arguments outside unified memory); "), "{}", describe(&q[n - 4], &|_| 0));
        assert_eq!(q[n - 3].indirect, [[1, 0, 2, 0], [0; 4]], "a closed list run again");
        assert!(!describe(&q[n - 3], &|_| 0).contains("draw ExecuteIndirect"), "no draws, no clause");
        assert_eq!(q[n - 2].indirect, [[0; 4]; 2], "recording on with no new ExecuteIndirect");
        assert_eq!(q[n - 1].indirect, [[0; 4]; 2], "a reset list");
        drop(g);
        let s = indirect_counts().unwrap();
        let own = Args::Own.index();
        assert!(s[0][own] >= s0[0][own] + 4, "compute outside unified memory: {} → {}", s0[0][own], s[0][own]);
        assert!(s[0][0] >= s0[0][0] + 2, "compute in a window: {} → {}", s0[0][0], s[0][0]);
        assert!(s[1][own] >= s0[1][own] + 1, "draws outside unified memory: {} → {}", s0[1][own], s[1][own]);
        for l in [compute, draws, never] {
            list_reset(l);
        }
    }

    #[test]
    fn skip_lists_take_commas_spaces_prefixes_and_either_case() {
        assert_eq!(
            parse_hashes("71f4ac8ad5eba33c, 0xDF231D75EE930B98;36204a134ee59578  zz,"),
            vec![0x71f4_ac8a_d5eb_a33c, 0xdf23_1d75_ee93_0b98, 0x3620_4a13_4ee5_9578]
        );
        assert!(parse_hashes("").is_empty());
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());
}
