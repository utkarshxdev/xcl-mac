//! Non-blocking pipeline creation. Translating a console shader takes milliseconds; compiling
//! the HLSL with DXC takes 0.2 s to seconds, and a title creates thousands of pipelines while
//! it loads. When a pipeline's DXIL is not in the disk cache yet, the title gets a stand-in
//! pipeline (shaders that draw nothing) at once and the real one is built on a worker; binding
//! (`SetPipelineState`, console list replay, the two-pass lookups) uses the real one as soon
//! as it is there. A pipeline is waited for at its first use – a compute one at its first bind,
//! a graphics one at its first draw (`bind::graphics_bound`) –: with `XCL_PSO_WAIT_MS` set, that
//! long at most (built on the workers), and a thread's waits with a limit between two Presents
//! `XCL_PSO_WAIT_FRAME_MS` at most in all (`frame`); with it unset or 0, until it is built (on
//! the binding thread when no worker has it), as before 0023.1 – no frame's budget asked. A compute
//! pipeline with 256 KB of DXIL or more that no run built yet (`built`) goes to a lane of its own
//! (`XCL_PSO_BIG_THREADS`) and is waited for `XCL_PSO_WAIT_BIG_MS` at most (0: not at all): its
//! work is skipped until it is built. GTA VI's first world frame (run 64) needed 415 compute
//! programs never built before; those of 256 KB or more took 687 s of the driver's 871, and one
//! of 29 MB never came back to the title thread that bound it.
//! `XCL_ASYNC_PSO=0` builds every pipeline in the call, as before.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
#[cfg(test)]
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use crate::gpu::recomp::pso::Stage;

const STATE_IDLE: u8 = 0;
const STATE_QUEUED: u8 = 1;
const STATE_DONE: u8 = 2;

/// DXIL from which a compute pipeline is big: the driver's compile takes seconds to minutes
/// (run 64's cold compiles of 256 KB or more: 1.6 s at the least, 3.4 s the median, 11 – 55 s
/// from 1 MB), one D3DMetal kept from an earlier run milliseconds (`built`).
/// (`real::BIG_DRIVER_COMPILE` is this.)
pub const BIG_DXIL: usize = 256 << 10;

/// A console program's bytes times this is its DXIL's, roughly (the median over GTA VI's 2 733
/// compute translations: 16.9): the size of one not translated yet (`Program::estimated`).
pub const DXIL_PER_CONSOLE_BYTE: usize = 16;

/// Where a pipeline is built (`Pending::lane`).
const LANE_NONE: u8 = 0; // not sent yet
const LANE_WORKERS: u8 = 1; // the `xcl-pso-k` workers
const LANE_BIG: u8 = 2; // the big lane (`BigLane`)
const LANE_HERE: u8 = 3; // a binding thread
const LANE_AHEAD: u8 = 4; // the threads that build ahead (`preload`)

/// The tiers of the workers' queue (`Workers`, `tier_of`; `Pending::tier`): tier 1 – what needs no
/// DXC: the ledger knows it, or its shaders' translations are on disk – before the cold ones.
const TIER_KNOWN: u8 = 0;
const TIER_TRANSLATED: u8 = 1;
const TIER_COLD: u8 = 2;

/// What a pipeline is built from, as the logs and the waits watch name it (`real::program_of`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Program {
    /// fnv64 of the console program it is known by – its CS, VS or MS (0: none)
    pub hash: u64,
    /// b'C' compute, b'G' graphics (named by its VS), b'M' a pipeline stream (0: not known)
    pub kind: u8,
    /// bytes of DXIL, from the translation cache's header (0: not known)
    pub dxil: u32,
    /// `dxil` is `DXIL_PER_CONSOLE_BYTE` times the console program's (not translated yet)
    pub estimated: bool,
    /// the hash of its shaders (`real::key_of`) the built-pipelines ledger knows it by (0: none)
    pub key: u64,
    /// fnv64 of its CS (`[cs, 0]`), or of its VS and its console PS (`[vs, ps]`, 0: no console PS):
    /// what `tier_of` looks their translations up by (0: none – not looked up)
    pub shaders: [u64; 2],
    /// the split flag its shaders are translated with (`real::wave_splits`): part of their
    /// translations' names
    pub split: bool,
    /// its shaders' translations are on disk: Some(true) yes, found when it was made; Some(false)
    /// a CS not found then (asked again when sent – a clone's build may have stored it since), a
    /// graphics or mesh pipeline whose shaders are translated otherwise (never); None: not looked
    /// up – `tier_of` asks the translation cache when it is sent
    pub translated: Option<bool>,
}

fn what(kind: u8) -> &'static str {
    match kind {
        b'C' => "CS",
        b'G' => "VS",
        b'M' => "MS",
        _ => "pipeline",
    }
}

/// "29059 KB of DXIL", "~272 KB of DXIL (estimated)", "DXIL size not known"
fn size_text(dxil: u32, estimated: bool) -> String {
    match (dxil, estimated) {
        (0, _) => "DXIL size not known".into(),
        (n, true) => format!("~{} KB of DXIL (estimated)", n >> 10),
        (n, false) => format!("{} KB of DXIL", n >> 10),
    }
}

/// `XCL_PSO_BIG_THREADS` (default 2; 0: no big lane – big pipelines go to the other workers,
/// binds wait for them and `real::BIG_COMPILES`' one slot is taken as before 0023): the threads
/// that build big compute pipelines no run built yet. Two such compiles at once is what run 64
/// ran for 383 s with 52 – 56 % of the Mac's memory free.
pub fn big_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_PSO_BIG_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2).min(8))
}

/// `XCL_PSO_WAIT_BIG_MS` (default 0: not at all; at most 600000): how long a bind waits for a big
/// pipeline no run built yet, whatever `XCL_PSO_WAIT_MS` is – a wait with a limit, so within the
/// thread's frame budget too (`wait_frame`: 2000 ms by default), also with no `XCL_PSO_WAIT_MS`.
fn wait_big() -> Duration {
    static B: OnceLock<Duration> = OnceLock::new();
    *B.get_or_init(|| Duration::from_millis(std::env::var("XCL_PSO_WAIT_BIG_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0u64).min(600_000)))
}

/// `XCL_PSO_BIG_LOW=0`: the big lane's threads at normal priority (else below normal: the
/// title's threads and the other workers go first).
fn big_low() -> bool {
    static L: OnceLock<bool> = OnceLock::new();
    *L.get_or_init(|| std::env::var("XCL_PSO_BIG_LOW").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_PSO_STILL_BUILDING_S` (default 30; 0: no "still building" lines).
fn still_building_every() -> Option<Duration> {
    static S: OnceLock<u64> = OnceLock::new();
    let s = *S.get_or_init(|| std::env::var("XCL_PSO_STILL_BUILDING_S").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30));
    (s > 0).then(|| Duration::from_secs(s))
}

/// `XCL_PSO_PRELOAD` (on unless `0`): read without starting the threads that build ahead.
fn preload_on() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| !std::env::var("XCL_PSO_PRELOAD").is_ok_and(|v| v.trim() == "0"))
}

struct Pending {
    /// the build, until a worker – or a bind that cannot wait for the queue – takes it (None from
    /// the start: refused, never built)
    job: Mutex<Option<Job>>,
    /// the build was sent – to the workers, the big lane (a lazy one on its first `resolve`) – or a
    /// bind took it
    sent: AtomicBool,
    queued: AtomicU8,
    /// the real pipeline state (raw pointer), 0 while building or when building failed
    real: AtomicUsize,
    done: Mutex<bool>,
    cv: Condvar,
    compute: bool,
    /// of its shaders (`used`); 0 = none
    key: u64,
    /// it was used (`used::note` is told once)
    used: AtomicBool,
    /// the stand-in was released before the real pipeline was built
    orphan: AtomicBool,
    /// a bind waited for it longer than `wait_budget`, or it is big and no run built it (`big`):
    /// binds go on without it until it is built
    late: AtomicBool,
    /// the stand-in the title holds (the name of a pipeline without a program)
    standin: usize,
    /// what it is built from (`Program`)
    prog: Program,
    /// bytes of DXIL: `prog.dxil` until its translation says (`note_dxil`), and whether estimated
    dxil: AtomicU32,
    estimated: AtomicBool,
    /// never built: refused (`real::refusal`) – when made, or by its build
    refused: AtomicBool,
    /// where it went (`LANE_*`)
    lane: AtomicU8,
    /// big, and sent where small ones go because the ledger knew it (`route`): its driver time
    /// is judged (`note_driver_time`)
    routed_known: AtomicBool,
    /// ms its driver compile took (0: none yet)
    driver_ms: AtomicU32,
    /// its tier in the workers' queue (`TIER_*`, set when it is sent there: `Workers::push`)
    tier: AtomicU8,
    /// a bind got its real pipeline (MP4: told once, `note_built_use`)
    first_use: AtomicBool,
    /// when it was built (ms of the log's clock, `complete`; 0: not built)
    built_ms: AtomicU64,
}

impl Pending {
    /// The entry of stand-in `standin`, built by `job` (None: refused) from `prog`; `sent`: it
    /// goes to be built now.
    fn new(standin: usize, compute: bool, job: Option<Job>, sent: bool, key: u64, prog: Program) -> Pending {
        let refused = job.is_none();
        Pending {
            job: Mutex::new(job),
            sent: AtomicBool::new(sent),
            queued: AtomicU8::new(STATE_IDLE),
            real: AtomicUsize::new(0),
            done: Mutex::new(false),
            cv: Condvar::new(),
            compute,
            key,
            used: Default::default(),
            orphan: Default::default(),
            late: Default::default(),
            standin,
            prog,
            dxil: AtomicU32::new(prog.dxil),
            estimated: AtomicBool::new(prog.estimated),
            refused: AtomicBool::new(refused),
            lane: AtomicU8::new(LANE_NONE),
            routed_known: Default::default(),
            driver_ms: Default::default(),
            tier: AtomicU8::new(TIER_COLD),
            first_use: Default::default(),
            built_ms: Default::default(),
        }
    }

    fn note_use(&self) {
        if self.key != 0 && !self.used.swap(true, Ordering::Relaxed) {
            used::note(self.key);
        }
    }

    /// (a resolve that gives a bind the real pipeline) The first time: MP4's record of it
    /// (`note_first_use`) – one Relaxed load each later time, on the title's binds.
    #[inline]
    fn note_built_use(&self) {
        if !self.first_use.load(Ordering::Relaxed) && !self.first_use.swap(true, Ordering::AcqRel) {
            note_first_use(self);
        }
    }

    fn note_queued(&self) {
        if self.queued.load(Ordering::Relaxed) != STATE_IDLE {
            return;
        }
        // Account for the job before a concurrent completion can see STATE_QUEUED.
        BUILDING.fetch_add(1, Ordering::Relaxed);
        if self.queued.compare_exchange(STATE_IDLE, STATE_QUEUED, Ordering::AcqRel, Ordering::Acquire).is_err() {
            BUILDING.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn finish_queued(&self) {
        if self.queued.swap(STATE_DONE, Ordering::AcqRel) == STATE_QUEUED {
            BUILDING.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// "56c0cd3b82a00c6e (CS, 29059 KB of DXIL)" – or "stand-in 0x7fa717d4b010" without a program
fn name(p: &Pending) -> String {
    name_of(p.prog.hash, p.standin, p.prog.kind, p.dxil.load(Ordering::Relaxed), p.estimated.load(Ordering::Relaxed))
}

/// `name` of a pipeline by its parts: its program's hash (0: none), its stand-in, its program's
/// kind and DXIL
fn name_of(hash: u64, standin: usize, kind: u8, dxil: u32, estimated: bool) -> String {
    if hash == 0 {
        return format!("stand-in {standin:#x}");
    }
    format!("{hash:016x} ({}, {})", what(kind), size_text(dxil, estimated))
}

fn big_by_size(p: &Pending) -> bool {
    p.compute && p.dxil.load(Ordering::Relaxed) as usize >= BIG_DXIL
}

/// stand-in handed to the title → its real pipeline
static PENDING: Mutex<Option<HashMap<usize, Arc<Pending>>>> = Mutex::new(None);

/// The build is done (`real`: its pipeline, 0 = failed or refused).
fn complete(p: &Pending, real: usize) {
    p.finish_queued();
    if real == 0 {
        FAILED.fetch_add(1, Ordering::Relaxed);
    } else {
        BUILT.fetch_add(1, Ordering::Relaxed);
        // D3DMetal has it now – also when the title released it meanwhile
        built::note(p.prog.key);
        // (before `real` is stored: a bind that gets it sees when it was built, `note_first_use`;
        // 1 at least – 0 is "not built", and the log's clock reads 0 for its first millisecond)
        p.built_ms.store(now_ms().max(1), Ordering::Relaxed);
    }
    let orphan = {
        let mut done = p.done.lock().unwrap();
        let orphan = p.orphan.load(Ordering::Acquire);
        if !orphan {
            p.real.store(real, Ordering::Release);
        }
        *done = true;
        p.cv.notify_all();
        orphan
    };
    // outside `done`: the Release override takes PENDING
    if orphan {
        release(real);
    }
}
static BUILT: AtomicUsize = AtomicUsize::new(0);
static FAILED: AtomicUsize = AtomicUsize::new(0);
static BUILDING: AtomicUsize = AtomicUsize::new(0);

/// pipelines that went late: small ones (a wait past `XCL_PSO_WAIT_MS`) and big ones no run built
static WENT_LATE: AtomicUsize = AtomicUsize::new(0);
static WENT_LATE_BIG: AtomicUsize = AtomicUsize::new(0);
/// binds that went on without their pipeline
static LATE_BINDS: AtomicUsize = AtomicUsize::new(0);
/// work skipped because its pipeline was not built (`note_skip`, from `bind`)
static SKIPPED: AtomicUsize = AtomicUsize::new(0);
/// programs refused (each once)
static REFUSED_PROGRAMS: AtomicUsize = AtomicUsize::new(0);
/// compute pipelines sized from the translation cache, and estimated (`note_sizing`)
static SIZED: AtomicUsize = AtomicUsize::new(0);
static ESTIMATED: AtomicUsize = AtomicUsize::new(0);
/// driver compiles running now, and the most at once so far (`DriverClock`)
static IN_DRIVER: AtomicUsize = AtomicUsize::new(0);
static IN_DRIVER_MOST: AtomicUsize = AtomicUsize::new(0);
/// ms the process stood still so far (`start_watch`)
static FROZEN_MS: AtomicU64 = AtomicU64::new(0);

/// (real) A compute pipeline was sized from its translation (`sized`), else estimated.
pub fn note_sizing(sized: bool) {
    (if sized { &SIZED } else { &ESTIMATED }).fetch_add(1, Ordering::Relaxed);
}

/// ms the process stood still so far (0 in tests and before the first build)
pub fn frozen_ms() -> u64 {
    FROZEN_MS.load(Ordering::Relaxed)
}

/// ms of the log's clock (`log::uptime`): what a line's time says
fn now_ms() -> u64 {
    (crate::log::uptime() * 1000.0) as u64
}

pub fn enabled() -> bool {
    std::env::var("XCL_ASYNC_PSO").map_or(true, |v| v != "0")
}

/// Builds the real pipeline: its raw pointer, 0 = failed.
pub type Job = Box<dyn FnOnce() -> usize + Send>;

/// A compute pipeline of `BIG_DXIL` or more that no run built (the ledger, `built`): the big
/// lane's. D3DMetal keeps what it compiled between runs (2e0055c25f49848a: 14 166 ms in run 63,
/// 11 ms in run 64), so one the ledger knows is sent and waited for like a small one.
fn big(p: &Pending) -> bool {
    big_threads() > 0 && big_by_size(p) && !built::known(p.prog.key)
}

/// Where `p` is built – `LANE_BIG` for a big one no run built (`big`), else `other` – noted in
/// `lane`; a big one sent to `other` because the ledger knew it is `routed_known`.
fn route(p: &Pending, other: u8) -> u8 {
    let lane = if big_threads() > 0 && big_by_size(p) {
        if built::known(p.prog.key) {
            p.routed_known.store(true, Ordering::Release);
            other
        } else {
            LANE_BIG
        }
    } else {
        other
    };
    p.lane.store(lane, Ordering::Release);
    lane
}

/// A bind treats `p` as big: sent to the big lane; or not sent yet and one `route` sends there;
/// or found big since it went elsewhere (its translation's size, `note_dxil`) while the ledger
/// did not know it then. Such a pipeline is neither built on the binding thread nor waited for
/// longer than XCL_PSO_WAIT_BIG_MS – the decision sticks to `lane`, whatever the ledger says
/// later (a clone built meanwhile).
fn bind_as_big(p: &Pending) -> bool {
    if big_threads() == 0 || !p.compute {
        return false;
    }
    match p.lane.load(Ordering::Acquire) {
        LANE_BIG => true,
        LANE_NONE => big(p),
        _ => big_by_size(p) && !p.routed_known.load(Ordering::Acquire),
    }
}

/// The workers' queue (`send`): what needs no DXC first – pipelines the ledger knows
/// (`TIER_KNOWN`: D3DMetal has them; their driver compiles took 1 ms – compute – and 3 ms –
/// graphics – at the median in run 66) and those whose shaders' translations are on disk
/// (`TIER_TRANSLATED`: the driver's compile only) –, the others (`TIER_COLD`: DXC compiles them, one
/// at a time under its memory gate while commit is short) after them; each tier in the order sent,
/// and all cold – one queue in that order, as before 0023.2 – with `XCL_PSO_TIERS=0`
/// (`tiers_on`). Run 66's one queue held three compute programs the ledger knew (36353c66,
/// bd968d88, 44ca55bf: milliseconds each) behind cold graphics builds of 3.5 – 10.2 s from 157 s to
/// its end: never built. The tiers are strict: a cold pipeline waits while tier 1 is not empty –
/// for good while tier 1's arrivals keep up with its builds; the queue line's cold count
/// (`queue_line`) shows it. `TIER_TRANSLATED` means a translation-cache file (translated/v2) for the
/// VS at sampler base 0 and for the PS at the VS's sampler count – a build's, or the compute
/// precompile's: `xcl shaders --precompile`'s VS and PS phases fill only the flat DXIL cache, so a
/// precompiled graphics pipeline whose translations are not on disk is cold though it needs no DXC
/// (its build is the translation, a DXIL cache hit and the driver). The queue line's DXC fields (cache
/// misses), not its cold count, say what DXC does. A big compute pipeline (`big_by_size`) is in tier 1 only when the
/// ledger knew it (`route`: else the big lane's), and with no driver blob – none on a Mac – its
/// build waits for 3 GiB of commit before the driver's compile, as long as that takes
/// (`real::wait_for_commit`): three of them would hold every worker there while commit is short
/// (run 66: 2.8 GB at 197.7 s). So one worker at a time builds such a one up to that wait and
/// through it (`Tiers::big_out`, given back past it: `commit_wait_over`); the others stay where
/// they are in tier 1, passed over, and the other workers build what comes after them.
struct Workers {
    q: Mutex<Tiers>,
    cv: Condvar,
    /// threads started (0: none could be – `push` gives the pipeline up, as before 0023.2)
    threads: AtomicUsize,
    /// sent and not taken by a worker yet (the pipelines lines' `queued`, as before 0023.2), and by
    /// tier and kind (`[tier][compute]`: the queue line)
    depth: AtomicUsize,
    by_tier: [[AtomicUsize; 2]; 3],
}

#[derive(Default)]
struct Tiers {
    /// tier 1 (`TIER_KNOWN`, `TIER_TRANSLATED`), and the cold ones: each in the order sent
    first: VecDeque<Arc<Pending>>,
    rest: VecDeque<Arc<Pending>>,
    /// a worker's build of a big compute pipeline of tier 1 has not passed its wait for commit yet
    /// (`BigTurn`, `commit_wait_over`)
    big_out: bool,
}

impl Tiers {
    fn push(&mut self, p: Arc<Pending>, tier: u8) {
        if tier == TIER_COLD {
            self.rest.push_back(p)
        } else {
            self.first.push_back(p)
        }
    }

    /// The next to build, and whether it is a big compute pipeline of tier 1 (its worker holds that
    /// turn until its build is past its wait for commit, `BigTurn`): tier 1's first – a big compute
    /// one only while no worker holds the turn (passed over meanwhile, where it is) –, else the
    /// first cold one; None: nothing to take now.
    fn take(&mut self) -> Option<(Arc<Pending>, bool)> {
        let out = self.big_out;
        if let Some(i) = self.first.iter().position(|p| !(out && big_by_size(p))) {
            let p = self.first.remove(i)?;
            let big = big_by_size(&p);
            self.big_out |= big;
            return Some((p, big));
        }
        self.rest.pop_front().map(|p| (p, false))
    }
}

thread_local! {
    /// (a worker) the queue whose turn at a big compute pipeline of tier 1 it holds now (`BigTurn`)
    static TURN: std::cell::Cell<Option<&'static Workers>> = const { std::cell::Cell::new(None) };
}

/// A worker's turn at a big compute pipeline of tier 1 (`Tiers::take`), held from the take: given
/// back by its build once past its wait for commit (`commit_wait_over`) – else when dropped, at the
/// end of that pipeline's turn (refused, failed before, passed over, rerouted; also on unwind).
struct BigTurn;

impl BigTurn {
    fn hold(w: &'static Workers) -> BigTurn {
        TURN.with(|t| t.set(Some(w)));
        BigTurn
    }
}

impl Drop for BigTurn {
    fn drop(&mut self) {
        commit_wait_over();
    }
}

/// (real: a compute pipeline's build past its wait for 3 GiB of commit, or where that wait would be)
/// The worker that builds it gives back its turn at a big compute pipeline of tier 1 – another may
/// wait for commit now – and the workers that wait look again. On any other thread, and once given
/// back: nothing.
pub fn commit_wait_over() {
    // (`try_with`: it runs in the title's pipeline calls too – never a panic there)
    if let Some(w) = TURN.try_with(|t| t.take()).ok().flatten() {
        w.give_back();
    }
}

impl Workers {
    /// the turn at a big compute pipeline of tier 1 given back (`commit_wait_over`)
    fn give_back(&self) {
        self.lock().big_out = false;
        self.cv.notify_all();
    }

    fn new() -> Workers {
        Workers { q: Mutex::new(Tiers::default()), cv: Condvar::new(), threads: AtomicUsize::new(0), depth: AtomicUsize::new(0), by_tier: Default::default() }
    }

    /// The queue (a leaf: nothing else is taken under it; a thread that panicked under it left
    /// whole deques)
    fn lock(&self) -> MutexGuard<'_, Tiers> {
        self.q.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `n` threads that build what is sent (`work`), named by `name`, with `stack` bytes each: the
    /// threads there are now (`threads`).
    fn start(&'static self, n: usize, name: impl Fn(usize) -> String, stack: usize) -> usize {
        for k in 0..n {
            if std::thread::Builder::new().name(name(k)).stack_size(stack).spawn(move || work(self)).is_ok() {
                self.threads.fetch_add(1, Ordering::AcqRel);
            }
        }
        self.threads.load(Ordering::Acquire)
    }

    /// `p` (in tier `tier`) counted into the queue's depths – or out of them (`!into`)
    fn count(&self, p: &Pending, tier: u8, into: bool) {
        let by = &self.by_tier[(tier as usize).min(2)][p.compute as usize];
        if into {
            self.depth.fetch_add(1, Ordering::Relaxed);
            by.fetch_add(1, Ordering::Relaxed);
        } else {
            self.depth.fetch_sub(1, Ordering::Relaxed);
            by.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// `p` to a worker, in tier `tier` (`tier_of`): counted, queued, a worker woken – or, with no
    /// worker thread, given up as before 0023.2 (false): counted out again and its queued state
    /// ended – a bind builds it, or goes on without it.
    fn push(&self, p: &Arc<Pending>, tier: u8) -> bool {
        p.tier.store(tier, Ordering::Relaxed);
        self.count(p, tier, true);
        if self.threads.load(Ordering::Acquire) == 0 {
            self.count(p, tier, false);
            p.finish_queued();
            return false;
        }
        self.lock().push(p.clone(), tier);
        // (after the push, outside the lock: a worker that found nothing waits by now – it looked
        // and waited under the lock –, and one that has not looked yet will find it)
        self.cv.notify_one();
        true
    }

    /// The next pipeline to build (`Tiers::take`), waiting for one; counted out of the queue.
    fn next(&self) -> (Arc<Pending>, bool) {
        let mut g = self.lock();
        let taken = loop {
            if let Some(t) = g.take() {
                break t;
            }
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        };
        drop(g);
        self.count(&taken.0, taken.0.tier.load(Ordering::Relaxed), false);
        taken
    }

    /// (tests) `next` without waiting: None when nothing can be taken now
    #[cfg(test)]
    fn try_next(&self) -> Option<(Arc<Pending>, bool)> {
        let taken = self.lock().take()?;
        self.count(&taken.0, taken.0.tier.load(Ordering::Relaxed), false);
        Some(taken)
    }

    /// (the queue line) waiting: `[tier][compute]`
    fn depths(&self) -> [[usize; 2]; 3] {
        self.by_tier.each_ref().map(|t| t.each_ref().map(|n| n.load(Ordering::Relaxed)))
    }
}

/// A worker: builds what the queue gives it, for good – as before 0023.2 once it has one: a big
/// one the ledger no longer trusts goes to the big lane (`rerouted`), one a bind took is passed over.
fn work(w: &'static Workers) {
    loop {
        let (p, big) = w.next();
        let _turn = big.then(|| BigTurn::hold(w));
        // a big one the ledger knew when it was sent, not trusted since: the big lane's
        if rerouted(&p) {
            continue;
        }
        // (None: a bind took it and builds it itself)
        let job = p.job.lock().unwrap().take();
        if let Some(job) = job {
            let _held = mark(crate::waitwatch::X_BUILD_WORKER, &p);
            run(&p, job, Builder::Worker);
        }
    }
}

static WORKERS: OnceLock<Workers> = OnceLock::new();

/// The workers' queue, its threads started at the first call: `compile_threads()` of them,
/// `xcl-pso-k` (translation recurses deeply on big programs: 64 MiB stacks; DXC itself runs on its
/// own pool).
fn workers() -> &'static Workers {
    let w = WORKERS.get_or_init(Workers::new);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        w.start(crate::gpu::recomp::dxc::compile_threads(), |k| format!("xcl-pso-{k}"), 64 << 20);
    });
    w
}

/// `XCL_PSO_TIERS` (on unless `0`): the workers' queue in tiers (`Workers`); `0`: one queue in the
/// order sent, as before 0023.2 – and with it A3's one-at-a-time turn for big tier-1 pipelines goes
/// too (`Tiers::big_out`): every worker may again sit in `real::wait_for_commit`, as before. Read once,
/// by `host_main` before the title runs (no title call reads the environment for it).
pub fn tiers_on() -> bool {
    static T: OnceLock<bool> = OnceLock::new();
    *T.get_or_init(|| std::env::var("XCL_PSO_TIERS").map_or(true, |v| v.trim() != "0"))
}

/// `p`'s tier in the workers' queue, when it is sent (`send`, outside every lock: a translation's
/// header may be read): `tier_with` this run's switch, ledger and translation cache. A tier set at
/// send only orders builds – it never decides whether, by whom or how long a bind waits.
fn tier_of(p: &Pending) -> u8 {
    tier_with(&p.prog, tiers_on(), built::known, crate::gpu::recomp::pso::translated_by_hash)
}

/// (pure) The tier of a pipeline of `prog`, with `on` (`tiers_on`), the ledger's `known` and the
/// translation cache's static samplers by program hash (`by_hash`, `pso::translated_by_hash`):
/// `TIER_KNOWN` when the ledger knows it (D3DMetal has it – a graphics one's key is its shaders
/// only, so one with other fixed-function state may still be a full driver compile); else
/// `TIER_TRANSLATED` when its translations are on disk – said so when it was made, or found now: a
/// CS (also one not found when made), or a VS and its console PS, the PS by the sampler base its
/// VS's static samplers give it (as `real::translated_graphics_pso` translates it) –; else
/// `TIER_COLD`, as everything with `on` false and a pipeline with no program (`submit`: no disk
/// read).
fn tier_with(prog: &Program, on: bool, known: impl Fn(u64) -> bool, by_hash: impl Fn(u64, Stage, u32, bool) -> Option<u32>) -> u8 {
    if !on {
        return TIER_COLD;
    }
    if known(prog.key) {
        return TIER_KNOWN;
    }
    let [a, b] = prog.shaders;
    let on_disk = match (prog.kind, prog.translated) {
        (_, Some(true)) => true,
        (b'C', _) => a != 0 && by_hash(a, Stage::Compute, 0, prog.split).is_some(),
        (b'G', None) => a != 0 && by_hash(a, Stage::Vertex, 0, prog.split).is_some_and(|n| b == 0 || by_hash(b, Stage::Pixel, n, prog.split).is_some()),
        _ => false,
    };
    if on_disk {
        TIER_TRANSLATED
    } else {
        TIER_COLD
    }
}

/// (a worker, at `p`'s turn) `p` is big and went where small ones go because the ledger knew it
/// (`routed_known`), and the ledger knows it no more – not trusted since it was sent
/// (`built::distrust`: D3DMetal's cache was cleared): it goes to the big lane, whose binds do not
/// wait for it, instead of compiling cold on a worker. A first world frame queues dozens of such
/// pipelines on the workers before the first three cold compiles end the trust; built there, they
/// were up to 3 cold big compiles beside the big lane's 2 and held every small pipeline back. True:
/// it went there. A job a bind took meanwhile stays that bind's; with no thread of the big lane, it
/// is built here – as a big one no run built (`bind_as_big`: not waited for).
fn rerouted(p: &Arc<Pending>) -> bool {
    if !(p.routed_known.load(Ordering::Acquire) && big_threads() > 0 && big_by_size(p) && !built::known(p.prog.key)) {
        return false;
    }
    {
        // (a bind that takes the job notes it under this lock: its LANE_HERE stays)
        let job = p.job.lock().unwrap();
        if job.is_none() {
            return false;
        }
        p.routed_known.store(false, Ordering::Release);
        p.lane.store(LANE_BIG, Ordering::Release);
    }
    if !big_lane().push(p, used::known(p.prog.key)) {
        p.lane.store(LANE_WORKERS, Ordering::Release);
        return false;
    }
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        crate::xlog_info!("[pso] {} went to a worker as one an earlier run built – the ledger is not trusted since: built on the big lane instead (#{n})", name(p));
    }
    true
}

/// `p` to be built (its `sent` just set): the big lane for a big compute pipeline no run built
/// (`big`, one an earlier run used first), the workers for any other – or for a big one when the
/// big lane has no thread –, in its tier there (`tier_of`).
fn send(p: &Arc<Pending>) {
    // (None: a bind took it and builds it itself)
    if p.job.lock().unwrap().is_none() {
        return;
    }
    p.note_queued();
    if route(p, LANE_WORKERS) == LANE_BIG {
        if big_lane().push(p, used::known(p.prog.key)) {
            return;
        }
        p.lane.store(LANE_WORKERS, Ordering::Release);
    }
    // (outside every lock: its tier may read a translation's header)
    let tier = tier_of(p);
    workers().push(p, tier);
}

/// The big lane: compute pipelines of `BIG_DXIL` or more that no run built (`big`), on
/// `big_threads()` threads `xcl-pso-big-k` of their own, below normal priority
/// (XCL_PSO_BIG_LOW=0: normal). One whose shaders an earlier run used goes first (D3DMetal may
/// have it: milliseconds). A clone of a program the lane builds now waits for that build, then
/// goes to the workers – D3DMetal has it by then (a retail title made 14 big compute pipelines
/// twice while loading).
struct BigLane {
    q: Mutex<BigQueue>,
    cv: Condvar,
    /// threads started (0: none could be – `send` uses the workers)
    threads: AtomicUsize,
}

#[derive(Default)]
struct BigQueue {
    /// waiting: those an earlier run used, then the others
    first: VecDeque<Arc<Pending>>,
    rest: VecDeque<Arc<Pending>>,
    /// the programs (`Program::key`) being built on the lane now, and clones waiting for them
    building: HashSet<u64>,
    parked: HashMap<u64, Vec<Arc<Pending>>>,
    parked_n: usize,
}

static BIG: OnceLock<BigLane> = OnceLock::new();

fn big_lane() -> &'static BigLane {
    let lane = BIG.get_or_init(|| BigLane { q: Mutex::new(BigQueue::default()), cv: Condvar::new(), threads: AtomicUsize::new(0) });
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let n = big_threads();
        for k in 0..n {
            // translation recurses deeply on big programs (as the workers')
            if std::thread::Builder::new().name(format!("xcl-pso-big-{k}")).stack_size(64 << 20).spawn(move || big_worker(lane)).is_ok() {
                lane.threads.fetch_add(1, Ordering::Relaxed);
            }
        }
        match lane.threads.load(Ordering::Relaxed) {
            0 => crate::xlog_warn!("D3D12.X: no thread of the big lane could be started: big compute pipelines go to the other workers"),
            m => crate::xlog_info!(
                "D3D12.X: compute pipelines with {} KB of DXIL or more that no run built yet are built on {m} threads of their own (xcl-pso-big-k, XCL_PSO_BIG_THREADS){}; a bind waits {} ms for one (XCL_PSO_WAIT_BIG_MS) and goes on without it until it is built",
                BIG_DXIL >> 10,
                if big_low() { " below normal priority" } else { "" },
                wait_big().as_millis()
            ),
        }
    });
    lane
}

fn big_worker(lane: &'static BigLane) {
    if big_low() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    loop {
        let p = lane.pop();
        // (None: taken meanwhile – a clone re-sent, say)
        let job = p.job.lock().unwrap().take();
        if let Some(job) = job {
            let _held = mark(crate::waitwatch::X_BUILD_BIG, &p);
            run(&p, job, Builder::Big);
        }
        lane.done_with(&p);
    }
}

impl BigLane {
    /// `p` queued (`first`: an earlier run used it); false when the lane has no thread.
    fn push(&self, p: &Arc<Pending>, first: bool) -> bool {
        if self.threads.load(Ordering::Relaxed) == 0 {
            return false;
        }
        {
            let mut g = self.q.lock().unwrap();
            if first {
                g.first.push_back(p.clone())
            } else {
                g.rest.push_back(p.clone())
            }
        }
        self.cv.notify_one();
        true
    }

    /// The next to build: an orphan (released by the title meanwhile) is not compiled for nobody
    /// (`released` took it out of the building count); a clone of a program being built waits
    /// for that build (`done_with`).
    fn pop(&self) -> Arc<Pending> {
        let mut g = self.q.lock().unwrap();
        loop {
            while let Some(p) = g.first.pop_front().or_else(|| g.rest.pop_front()) {
                if p.orphan.load(Ordering::Acquire) {
                    continue;
                }
                let key = p.prog.key;
                if key != 0 && g.building.contains(&key) {
                    g.parked.entry(key).or_default().push(p);
                    g.parked_n += 1;
                    continue;
                }
                if key != 0 {
                    g.building.insert(key);
                }
                return p;
            }
            g = self.cv.wait(g).unwrap();
        }
    }

    /// `p`'s build is over: the clones that waited for it go where `send` puts them – the
    /// workers once it is built (the ledger knows it now), the big lane (first) when it failed.
    fn done_with(&self, p: &Arc<Pending>) {
        let key = p.prog.key;
        if key == 0 {
            return;
        }
        let parked = {
            let mut g = self.q.lock().unwrap();
            g.building.remove(&key);
            let v = g.parked.remove(&key).unwrap_or_default();
            g.parked_n -= v.len();
            v
        };
        for c in parked.into_iter().filter(|c| !c.orphan.load(Ordering::Acquire)) {
            send(&c);
        }
    }

    fn depth(&self) -> usize {
        let g = self.q.lock().unwrap();
        g.first.len() + g.rest.len() + g.parked_n
    }
}

/// Release a pipeline state XCL owns (raw pointer, 0 = none).
pub fn release(p: usize) {
    if p != 0 {
        unsafe { drop(<windows::Win32::Graphics::Direct3D12::ID3D12PipelineState as windows::core::Interface>::from_raw(p as *mut std::ffi::c_void)) };
    }
}

/// `standin` went to the title; `job` builds the real pipeline on a worker.
pub fn submit(standin: usize, compute: bool, job: Job) {
    submit_as(standin, compute, Some(job), true, 0, Program::default());
}

/// Lazy pipeline creation (`XCL_LAZY_PSO=0`: off): a title's pipelines with console shaders get
/// their stand-in when made and are built when first used – the first bind of a graphics one
/// sends it to the workers, a compute one is built at its first bind. A retail game makes
/// ~51 000 pipelines in its first 30 s and uses few; each one built stays in the driver
/// (~400 KB), and the process ran out of commit.
pub fn lazy() -> bool {
    static L: OnceLock<bool> = OnceLock::new();
    *L.get_or_init(|| enabled() && std::env::var("XCL_LAZY_PSO").map_or(true, |v| v != "0"))
}

/// `submit`, sent to the workers only on its first `resolve` (`lazy`) – or now, at a low
/// priority, when an earlier run used a pipeline of these shaders (`key`, 0 = none; `used`).
pub fn submit_lazy(standin: usize, compute: bool, job: Job, key: u64) {
    submit_as(standin, compute, Some(job), false, key, Program::default());
}

/// `submit` (`lazy`: `submit_lazy` with `used_key`) of a pipeline built from `prog`
/// (`real::go_background`).
pub fn submit_program(standin: usize, compute: bool, job: Job, lazy: bool, used_key: u64, prog: Program) {
    submit_as(standin, compute, Some(job), !lazy, used_key, prog);
}

/// `standin` went to the title for a pipeline that is never built (`real::refusal`): its entry
/// is done at once with no real pipeline – never queued nor waited for, counted as failed (and
/// its program as refused) – and `bind` skips its work (its stand-in, not built).
pub fn submit_refused(standin: usize, compute: bool, used_key: u64, prog: Program) {
    let p = submit_as(standin, compute, None, false, used_key, prog);
    complete(&p, 0);
}

fn submit_as(standin: usize, compute: bool, job: Option<Job>, now: bool, key: u64, prog: Program) -> Arc<Pending> {
    let refused = job.is_none();
    let p = Arc::new(Pending::new(standin, compute, job, now, key, prog));
    PENDING.lock().unwrap().get_or_insert_with(HashMap::new).insert(standin, p.clone());
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::xlog_info!("D3D12.X: pipelines whose shaders are not compiled yet get a stand-in and are built in the background");
        // (the ledger read now, on a creating thread: its line before the world loads)
        built::touch();
    });
    if refused {
        return p;
    }
    if now {
        send(&p);
    } else if used::known(key) && !big(&p) {
        // a big one no run built is left to its first bind (the big lane): the threads that build
        // ahead run at the lowest priority outside `real::BIG_COMPILES`
        if let Some(q) = preload() {
            route(&p, LANE_AHEAD);
            p.note_queued();
            q.list.lock().unwrap().push_back(p.clone());
            q.cv.notify_one();
        }
    }
    p
}

/// The pipelines a title used, by a hash of their shaders, kept between runs
/// (`used-pipelines.txt` beside the DXIL cache, a key a line).
///
/// A lazy pipeline is built at its first use: until then a graphics one draws nothing, and a
/// compute one is waited for on the title's thread. A retail title's first frames of its world
/// use hundreds of pipelines for the first time at once. The pipelines of an earlier run are
/// built while the title loads instead (`preload`): measured on a build that skips a dispatch
/// instead of waiting for its pipeline, ~2 170 dispatches were skipped in those frames without
/// this and 94 – 150 with it.
mod used {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock, RwLock};

    struct Used {
        earlier: RwLock<HashSet<u64>>,
        now: Mutex<(HashSet<u64>, Option<std::fs::File>)>,
    }

    /// The keys in a `used-pipelines.txt` (lines that are not a hexadecimal key are passed over).
    pub fn parse(text: &str) -> HashSet<u64> {
        text.lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok()).filter(|&k| k != 0).collect()
    }

    fn get() -> &'static Used {
        static U: OnceLock<Used> = OnceLock::new();
        U.get_or_init(|| {
            // (a test neither reads nor writes the user's file)
            if cfg!(test) {
                return Used { earlier: RwLock::new(HashSet::new()), now: Mutex::new((HashSet::new(), None)) };
            }
            let path = crate::gpu::recomp::dxc::cache_dir().join("used-pipelines.txt");
            let earlier = parse(&std::fs::read_to_string(&path).unwrap_or_default());
            if !earlier.is_empty() {
                if super::preload_on() {
                    crate::xlog_info!("D3D12.X: the pipelines of {} shader sets an earlier run used are built ahead of their first use", earlier.len());
                } else {
                    crate::xlog_info!("D3D12.X: {} shader sets an earlier run used are known; none is built ahead (XCL_PSO_PRELOAD=0)", earlier.len());
                }
            }
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).ok();
            Used { now: Mutex::new((earlier.clone(), file)), earlier: RwLock::new(earlier) }
        })
    }

    /// An earlier run used a pipeline of these shaders.
    pub fn known(key: u64) -> bool {
        key != 0 && get().earlier.read().unwrap().contains(&key)
    }

    /// A pipeline of these shaders is used now: kept for the next run.
    pub fn note(key: u64) {
        if key == 0 {
            return;
        }
        let mut g = get().now.lock().unwrap();
        if g.0.insert(key) {
            if let Some(f) = g.1.as_mut() {
                super::built::append(f, key);
            }
        }
    }

    /// (tests) This run used a pipeline of these shaders.
    #[cfg(test)]
    pub fn noted(key: u64) -> bool {
        get().now.lock().unwrap().0.contains(&key)
    }

    #[cfg(test)]
    pub fn earlier_run_used(key: u64) {
        get().earlier.write().unwrap().insert(key);
    }
}

/// The pipelines built so far, by the hash of their shaders (`Program::key`), kept between runs
/// (`built-pipelines-<translator identity>.txt` beside the DXIL cache, a key a line). Not
/// `used`: a pipeline is used at its first bind and built when the driver's compile of it came
/// back – run 64 bound 56c0cd3b82a00c6e and b7a408ccdd229979 and never had them. A big compute
/// pipeline in here is sent and waited for like a small one (D3DMetal answers it from its own
/// cache, which survives the process: 2e0055c25f49848a 14 166 ms in run 63, 11 ms in run 64); one
/// not in here goes to the big lane. Another translator identity (other DXIL) has a ledger of its
/// own. `XCL_PSO_BUILT_SEED=<file>` adds keys for this run, never written. Three big ones it knew
/// that took the driver 2 s or more (not counting the process frozen) mean D3DMetal's cache was
/// cleared (a macOS or CrossOver update): from then on only this run's builds count, and the file
/// starts again from them (the old one kept as `.stale`). `XCL_PSO_BUILT_LEDGER=0`: no ledger.
mod built {
    use std::collections::HashSet;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock, RwLock};

    /// misses after which the ledger is not trusted for the run
    pub(super) const MISS_LIMIT: usize = 3;

    pub(super) struct Ledger {
        /// trusted: the file's keys and this run's builds
        keys: RwLock<HashSet<u64>>,
        /// XCL_PSO_BUILT_SEED's keys (until the ledger is not trusted)
        seed: HashSet<u64>,
        seed_on: AtomicBool,
        /// this run's builds and the file they go to
        now: Mutex<Now>,
        misses: AtomicUsize,
        trusted: AtomicBool,
    }

    struct Now {
        keys: HashSet<u64>,
        file: Option<std::fs::File>,
        path: Option<PathBuf>,
    }

    /// The keys of a ledger: whole lines of 16 hexadecimal digits (a cut line, a stray one and 0
    /// are passed over).
    pub(super) fn parse(text: &str) -> HashSet<u64> {
        text.lines()
            .map(str::trim)
            .filter(|l| l.len() == 16)
            .filter_map(|l| u64::from_str_radix(l, 16).ok())
            .filter(|&k| k != 0)
            .collect()
    }

    /// `key` as a line, in one write (a process ended meanwhile cuts no line in two)
    pub(super) fn append(f: &mut std::fs::File, key: u64) {
        let _ = f.write_all(format!("{key:016x}\n").as_bytes());
    }

    impl Ledger {
        /// The ledger at `path` (None: no file), and `seed`. A last line without its end (a run
        /// ended in a write) is ended first, so the next key is not glued to it.
        pub(super) fn open_in(path: Option<&Path>, seed: HashSet<u64>) -> Ledger {
            let text = path.and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
            let keys = parse(&text);
            let file = path.and_then(|p| {
                if let Some(dir) = p.parent() {
                    let _ = std::fs::create_dir_all(dir);
                }
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).ok()?;
                if !text.is_empty() && !text.ends_with('\n') {
                    let _ = f.write_all(b"\n");
                }
                Some(f)
            });
            Ledger {
                keys: RwLock::new(keys),
                seed,
                seed_on: AtomicBool::new(true),
                now: Mutex::new(Now { keys: HashSet::new(), file, path: path.map(Path::to_path_buf) }),
                misses: AtomicUsize::new(0),
                trusted: AtomicBool::new(true),
            }
        }

        pub(super) fn known(&self, key: u64) -> bool {
            key != 0 && (self.keys.read().unwrap().contains(&key) || (self.seed_on.load(Ordering::Relaxed) && self.seed.contains(&key)))
        }

        /// `key` built in this run: in this run's set always (a rewrite when the ledger is not
        /// trusted lists them all, `distrust`), and a line of the file only when the file's keys
        /// do not hold it already – run 66 wrote 1,284 lines for 692 keys, every rebuild of a key
        /// an earlier run built once more. (A seed key built now is written: the seed is apart.)
        pub(super) fn note(&self, key: u64) {
            if key == 0 {
                return;
            }
            let mut now = self.now.lock().unwrap();
            if now.keys.insert(key) && self.keys.write().unwrap().insert(key) {
                if let Some(f) = now.file.as_mut() {
                    append(f, key);
                }
            }
        }

        pub(super) fn missed(&self, what: &str, took: std::time::Duration) {
            let n = self.misses.fetch_add(1, Ordering::Relaxed) + 1;
            crate::xlog_warn!("[pso] {what} took {} ms in the driver though a run built it before – not a D3DMetal cache hit ({n} of {MISS_LIMIT})", took.as_millis());
            if n == MISS_LIMIT {
                self.distrust();
            }
        }

        /// Only this run's builds count from now on; the file starts again from them.
        fn distrust(&self) {
            let mut now = self.now.lock().unwrap();
            *self.keys.write().unwrap() = now.keys.clone();
            self.seed_on.store(false, Ordering::Relaxed);
            self.trusted.store(false, Ordering::Relaxed);
            let mut kept = String::new();
            if let Some(path) = now.path.clone() {
                now.file = None;
                let stale = path.with_extension("txt.stale");
                let _ = std::fs::remove_file(&stale);
                if std::fs::rename(&path, &stale).is_ok() {
                    kept = format!(" (the old one kept as {})", stale.file_name().unwrap_or_default().to_string_lossy());
                }
                now.file = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(&path).ok();
                let lines: String = now.keys.iter().map(|k| format!("{k:016x}\n")).collect();
                if let Some(f) = now.file.as_mut() {
                    let _ = f.write_all(lines.as_bytes());
                }
            }
            crate::xlog_warn!(
                "[pso] the built-pipelines ledger is not trusted for the rest of the run ({MISS_LIMIT} big pipelines it knew were not D3DMetal cache hits – its cache cleared?): only this run's {} builds count as built; the file starts again from them{kept}",
                now.keys.len()
            );
        }

        pub(super) fn len(&self) -> usize {
            self.keys.read().unwrap().len() + if self.seed_on.load(Ordering::Relaxed) { self.seed.len() } else { 0 }
        }
    }

    /// `XCL_PSO_BUILT_LEDGER` (on unless `0`)
    pub(super) fn enabled() -> bool {
        static E: OnceLock<bool> = OnceLock::new();
        *E.get_or_init(|| std::env::var("XCL_PSO_BUILT_LEDGER").map_or(true, |v| v.trim() != "0"))
    }

    fn get() -> &'static Ledger {
        static L: OnceLock<Ledger> = OnceLock::new();
        L.get_or_init(|| {
            // (a test neither reads nor writes the user's file)
            if cfg!(test) {
                return Ledger::open_in(None, HashSet::new());
            }
            if !enabled() {
                crate::xlog_info!("D3D12.X: XCL_PSO_BUILT_LEDGER=0: no compute pipeline counts as built – every big one goes to the big lane");
                return Ledger::open_in(None, HashSet::new());
            }
            let name = format!("built-pipelines-{:016x}.txt", crate::gpu::recomp::pso::translator_identity());
            let path = crate::gpu::recomp::dxc::cache_dir().join(&name);
            let seed = match std::env::var("XCL_PSO_BUILT_SEED") {
                Ok(p) if !p.trim().is_empty() => match std::fs::read_to_string(p.trim()) {
                    Ok(t) => {
                        let s = parse(&t);
                        crate::xlog_info!("D3D12.X: XCL_PSO_BUILT_SEED: {} pipelines counted as built for this run ({})", s.len(), p.trim());
                        s
                    }
                    Err(e) => {
                        crate::xlog_warn!("D3D12.X: XCL_PSO_BUILT_SEED: {} not read ({e})", p.trim());
                        HashSet::new()
                    }
                },
                _ => HashSet::new(),
            };
            let l = Ledger::open_in(Some(&path), seed);
            let n = l.keys.read().unwrap().len();
            crate::xlog_info!("{}", ledger_line(&name, n, l.seed.len()));
            l
        })
    }

    /// The ledger's line (run65_events.sh reads its head, `D3D12.X: built-pipelines-<ident>.txt: `):
    /// `n` keys in the file `name`, `seed` of XCL_PSO_BUILT_SEED – both count as built, so a big
    /// compute pipeline of either is waited for like a small one and only the others go to the big
    /// lane (a run with a seed and no file yet routes run 64's builds to the workers).
    pub(super) fn ledger_line(name: &str, n: usize, seed: usize) -> String {
        match (n, seed) {
            (0, 0) => format!("D3D12.X: {name}: no pipeline an earlier run built yet – every big compute pipeline goes to the big lane until it is built (XCL_PSO_BUILT_LEDGER=0: no ledger)"),
            (0, s) => format!("D3D12.X: {name}: no pipeline an earlier run built yet; XCL_PSO_BUILT_SEED's {s} count as built – a big compute one of them is waited for like a small one, any other goes to the big lane until it is built (XCL_PSO_BUILT_LEDGER=0: no ledger)"),
            (n, 0) => format!("D3D12.X: {name}: {n} pipelines an earlier run built – a big compute one of them is waited for like a small one (XCL_PSO_BUILT_LEDGER=0: no ledger)"),
            (n, s) => format!("D3D12.X: {name}: {n} pipelines an earlier run built, and XCL_PSO_BUILT_SEED's {s} count as built – a big compute one of them is waited for like a small one (XCL_PSO_BUILT_LEDGER=0: no ledger)"),
        }
    }

    /// (first pipeline) read now: the ledger's line early in the log
    pub(super) fn touch() {
        let _ = get();
    }

    pub(super) fn known(key: u64) -> bool {
        enabled() && get().known(key)
    }

    pub(super) fn note(key: u64) {
        if enabled() {
            get().note(key);
        }
    }

    pub(super) fn missed(what: &str, took: std::time::Duration) {
        get().missed(what, took);
    }

    /// (probe line) keys counted as built, and whether trusted
    pub(super) fn state() -> (usize, bool) {
        let l = get();
        (l.len(), l.trusted.load(Ordering::Relaxed))
    }

    #[cfg(test)]
    pub(super) fn earlier_run_built(key: u64) {
        get().keys.write().unwrap().insert(key);
    }

    #[cfg(test)]
    pub(super) fn misses() -> usize {
        get().misses.load(Ordering::Relaxed)
    }

    /// (tests) trusted again, no key, no miss
    #[cfg(test)]
    pub(super) fn reset_for_test() {
        let l = get();
        let mut now = l.now.lock().unwrap();
        now.keys.clear();
        l.keys.write().unwrap().clear();
        l.misses.store(0, Ordering::Relaxed);
        l.seed_on.store(true, Ordering::Relaxed);
        l.trusted.store(true, Ordering::Relaxed);
    }
}

/// The workers that build the pipelines of an earlier run ahead of their first use
/// (`XCL_PSO_PRELOAD=0`: off). Apart from the ones a bind sends to (`queue`) and at the lowest
/// priority: a pipeline that is bound is not held up by the ones made ahead (whoever takes
/// `job` first builds it), and the title's own threads are not either. A big one no run built is
/// not theirs (`big`): it waits for its first bind, which sends it to the big lane.
struct Preload {
    list: Mutex<VecDeque<Arc<Pending>>>,
    cv: Condvar,
}

static PRELOAD: OnceLock<Option<Preload>> = OnceLock::new();

fn preload() -> Option<&'static Preload> {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let q = PRELOAD.get_or_init(|| preload_on().then(|| Preload { list: Mutex::new(Default::default()), cv: Condvar::new() })).as_ref()?;
    STARTED.call_once(|| {
        let n = (crate::gpu::recomp::dxc::compile_threads() / 4).clamp(2, 4);
        for k in 0..n {
            let _ = std::thread::Builder::new().name(format!("xcl-pso-pre-{k}")).stack_size(64 << 20).spawn(move || {
                unsafe {
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                }
                static DONE: AtomicUsize = AtomicUsize::new(0);
                loop {
                    let p = {
                        let mut g = q.list.lock().unwrap();
                        loop {
                            if let Some(p) = g.pop_front() {
                                break p;
                            }
                            g = q.cv.wait(g).unwrap();
                        }
                    };
                    // (released by the title meanwhile)
                    if p.orphan.load(Ordering::Acquire) {
                        p.finish_queued();
                        continue;
                    }
                    // big now (its size known since, or the ledger not trusted any more): the big lane's
                    if big(&p) {
                        if !p.sent.swap(true, Ordering::AcqRel) {
                            send(&p);
                        }
                        continue;
                    }
                    // (None: a bind took it and builds it itself)
                    let job = p.job.lock().unwrap().take();
                    if let Some(job) = job {
                        let _held = mark(crate::waitwatch::X_BUILD_WORKER, &p);
                        run(&p, job, Builder::Ahead);
                        let n = DONE.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_power_of_two() {
                            crate::xlog_info!("D3D12.X: {n} pipelines built ahead of their first use");
                        }
                    }
                }
            });
        }
    });
    Some(q)
}

/// Pipelines waiting to be built ahead (0 without preload: no threads are started to tell).
fn preload_depth() -> usize {
    PRELOAD.get().and_then(|o| o.as_ref()).map_or(0, |q| q.list.lock().unwrap().len())
}

#[cfg(test)]
mod used_tests {
    use super::*;

    /// A bind waits for a pipeline still being built no longer than its budget and goes on with
    /// the stand-in; later binds do not wait for it again; once built it is the real one.
    #[test]
    fn a_bind_waits_for_a_slow_pipeline_no_longer_than_its_budget() {
        let standin = 0x7E57_B001usize;
        submit(standin, true, Box::new(|| {
            std::thread::sleep(std::time::Duration::from_millis(600));
            0x5151
        }));
        let budget = Some(std::time::Duration::from_millis(30));
        let t = std::time::Instant::now();
        assert_eq!(resolve_wait_for(standin, budget), standin, "not built within the budget: the stand-in");
        assert!(t.elapsed() < std::time::Duration::from_millis(400), "waited {:?}", t.elapsed());
        let t = std::time::Instant::now();
        assert_eq!(resolve_wait_for(standin, budget), standin);
        assert!(t.elapsed() < std::time::Duration::from_millis(20), "a late pipeline is not waited for again ({:?})", t.elapsed());
        let start = std::time::Instant::now();
        while is_pending(standin) && start.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(resolve_wait_for(standin, budget), 0x5151, "built by a worker");
        let _ = released(standin);
    }

    #[test]
    fn the_keys_of_a_file_are_read_and_other_lines_passed_over() {
        let keys = used::parse("00000000000000ff\n\nnot a key\n  1a2b \n0\n");
        assert_eq!(keys.len(), 2);
        assert!(keys.contains(&0xff) && keys.contains(&0x1a2b));
    }

    /// A lazy pipeline of shaders an earlier run used is built without a bind; another one is
    /// built only at its first use, and that use is kept for the next run.
    #[test]
    fn a_pipeline_an_earlier_run_used_is_built_ahead_of_its_first_use() {
        let (known, unknown) = (0x7E57_7001usize, 0x7E57_7002usize);
        let (known_key, unknown_key) = (0x5EED_0001u64, 0x5EED_0002u64);
        used::earlier_run_used(known_key);
        submit_lazy(known, false, Box::new(|| 0x4321), known_key);
        submit_lazy(unknown, false, Box::new(|| 0x4322), unknown_key);
        let start = std::time::Instant::now();
        while is_pending(known) && start.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!is_pending(known), "built by the workers that build ahead, with no bind");
        assert_eq!(resolve(known), 0x4321);
        assert!(is_pending(unknown), "nobody used it and no earlier run did");
        assert!(!used::noted(unknown_key));
        assert_eq!(resolve_wait(unknown), 0x4322);
        assert!(used::noted(unknown_key) && used::noted(known_key), "a first use is kept for the next run");
        released(known);
        released(unknown);
    }

    #[test]
    fn lazy_stand_ins_are_not_counted_as_still_building_until_queued() {
        let base = 0x7E57_9000usize;
        for i in 0..64 {
            submit_lazy(base + i, false, Box::new(|| 0x9999), 0);
        }
        let still_building = counts().2;
        assert!(still_building < 64, "unqueued lazy stand-ins counted as still building: {still_building}");

        // Releasing unqueued lazy stand-ins must not underflow the building count.
        for i in 0..32 {
            assert_eq!(released(base + i), 0);
        }
        assert!(counts().2 < 64, "releasing unqueued stand-ins underflowed counts()");

        // Resolving a lazy stand-in queues it (counted while building, cleared once complete).
        let active = 0x7E57_9100usize;
        let (started_tx, started_rx) = mpsc::channel();
        let (finish_tx, finish_rx) = mpsc::channel();
        submit_lazy(
            active,
            false,
            Box::new(move || {
                let _ = started_tx.send(());
                let _ = finish_rx.recv();
                0x7777
            }),
            0,
        );
        assert_eq!(resolve(active), active);
        started_rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert!(counts().2 >= 1, "queued pipeline must be counted while building");
        finish_tx.send(()).unwrap();
        assert_eq!(resolve_wait(active), 0x7777);
        let _ = released(active);

        // Releasing an in-flight queued pipeline drops it from the building count immediately,
        // and worker completion afterwards must not decrement a second time.
        let orphan_pso = 0x7E57_9101usize;
        let (o_started_tx, o_started_rx) = mpsc::channel();
        let (o_finish_tx, o_finish_rx) = mpsc::channel();
        let (o_done_tx, o_done_rx) = mpsc::channel();
        submit(
            orphan_pso,
            false,
            Box::new(move || {
                let _ = o_started_tx.send(());
                let _ = o_finish_rx.recv();
                let _ = o_done_tx.send(());
                0
            }),
        );
        o_started_rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert!(counts().2 >= 1);
        assert_eq!(released(orphan_pso), 0);
        o_finish_tx.send(()).unwrap();
        o_done_rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(counts().2 < 64, "orphan completion underflowed counts()");

        for i in 32..64 {
            assert_eq!(released(base + i), 0);
        }
        // (no exact count of zero once this test's stand-ins are gone: the other tests – on 5 more
        // threads – submit, queue and release theirs meanwhile, and `released` takes an entry out
        // of PENDING before it takes it out of the count; an underflow shows above as 64 or more)
        assert!(counts().2 < 64, "releasing every stand-in underflowed counts()");
    }
}

fn entry(pso: usize) -> Option<Arc<Pending>> {
    PENDING.lock().unwrap().as_ref()?.get(&pso).cloned()
}

/// The pipeline to use for `pso` now: the real one once built, else `pso` itself.
pub fn resolve(pso: usize) -> usize {
    let Some(p) = entry(pso) else { return pso };
    p.note_use();
    match p.real.load(Ordering::Acquire) {
        0 => {
            // a lazy one is wanted now: to the workers (or the big lane)
            if p.queued.load(Ordering::Acquire) != STATE_DONE && !p.sent.swap(true, Ordering::AcqRel) {
                send(&p);
            }
            pso
        }
        r => {
            p.note_built_use();
            r
        }
    }
}

/// `resolve`, waiting for a pipeline still being built – built here if no worker has started
/// it yet (a queue of a title's hundreds of pipelines must not hold up the one it binds now).
pub fn resolve_wait(pso: usize) -> usize {
    resolve_wait_for(pso, wait_budget())
}

/// `resolve_wait`, waiting at most `budget` and no longer than what is left of this thread's
/// frame (`resolve_within`, `frame`: `XCL_PSO_WAIT_FRAME_MS`) – or, with no budget (None:
/// `XCL_PSO_WAIT_MS` unset or 0), until the pipeline is built, built here when no worker has it,
/// as before 0023.1: the frame's budget neither cuts nor counts such a wait (a run without a limit
/// chose never to skip a draw for a pipeline). But a big one no run built `XCL_PSO_WAIT_BIG_MS` at
/// most (a wait with a limit: within the frame's budget too), and a late one not at all.
fn resolve_wait_for(pso: usize, budget: Option<Duration>) -> usize {
    let Some(p) = entry(pso) else { return pso };
    p.note_use();
    // built: no lock, no marker (every bind of a built pipeline comes here)
    let real = p.real.load(Ordering::Acquire);
    if real != 0 {
        p.note_built_use();
        return real;
    }
    // big and no run built it: neither built here nor waited for longer than
    // XCL_PSO_WAIT_BIG_MS, whatever the budget (run 64: thread 460 sat 434 s in one at its bind)
    if bind_as_big(&p) {
        return resolve_within(&p, pso, wait_big());
    }
    // late: binds go on without it until it is built, whatever the budget (`bind` relies on it)
    if p.late.load(Ordering::Acquire) && !*p.done.lock().unwrap() {
        LATE_BINDS.fetch_add(1, Ordering::Relaxed);
        return pso;
    }
    if let Some(budget) = budget {
        return resolve_within(&p, pso, budget);
    }
    // no budget: built here, unless a worker has it already (a later bind does not send it again);
    // waited for until built, whatever this thread's frame waited (`wait_frame`)
    let job = {
        let mut j = p.job.lock().unwrap();
        let job = j.take();
        if job.is_some() {
            p.sent.store(true, Ordering::Release);
            p.lane.store(LANE_HERE, Ordering::Release);
            // (not `bind_as_big`: big by size means the ledger knew it)
            if big_threads() > 0 && big_by_size(&p) {
                p.routed_known.store(true, Ordering::Release);
            }
        }
        job
    };
    if let Some(job) = job {
        p.note_queued();
        let _held = mark(crate::waitwatch::X_BUILD_HERE, &p);
        run(&p, job, Builder::Here);
    }
    if !*p.done.lock().unwrap() {
        let _held = mark(crate::waitwatch::X_PIPELINE_WAIT, &p);
        let mut done = p.done.lock().unwrap();
        while !*done {
            done = p.cv.wait(done).unwrap();
        }
    }
    match p.real.load(Ordering::Acquire) {
        0 => pso,
        r => {
            p.note_built_use();
            r
        }
    }
}

/// How long a bind waits for a pipeline still being built (`XCL_PSO_WAIT_MS`; unset or 0: no limit
/// a wait – the binding thread builds the pipeline itself, or waits until a worker has built it).
/// A retail game builds compute programs on its own threads: the driver takes up to 30 s for the
/// biggest translated ones. The title's watchdog (GTA VI's, `eh::title_watchdog_resume`) does not
/// measure one wait but the render thread's frame: it ends the title when the heartbeat that
/// thread writes as it goes through a frame has not moved for 30 one-second checks – and a frame
/// binds many pipelines no run built one after another, each waited for up to this. All of a
/// thread's waits with this limit in a frame: `XCL_PSO_WAIT_FRAME_MS` (`frame`). With no limit a
/// bind waits until its pipeline is built, as before 0023.1: the frame's budget neither cuts nor
/// counts that wait (`resolve_wait_for`).
fn wait_budget() -> Option<Duration> {
    static B: OnceLock<Option<Duration>> = OnceLock::new();
    *B.get_or_init(|| std::env::var("XCL_PSO_WAIT_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&ms| ms > 0).map(Duration::from_millis))
}

/// `XCL_PSO_WAIT_FRAME_MS` (default 2000, at most 600000; 0: off): how long a thread's binds wait in
/// all between two Presents (`frame`) for pipelines they wait for with a limit – `XCL_PSO_WAIT_MS`'s
/// (`wait_budget`), a big one's (`wait_big`), a test's. Each such wait is bounded on its own, but a
/// frame binds many pipelines no run built one after another: in run 65's first world frame thread
/// 472 bound ~45 in a row, each waited for up to XCL_PSO_WAIT_MS=1500 – 27.5 s in all – and GTA VI's
/// watchdog, which ends the title when its render thread has not gone through a frame for 30 s,
/// fired. Once a thread's waits with a limit in a frame come to this, its binds that would wait
/// with a limit go on without a pipeline not built – it is sent to be built and goes late at once,
/// and stays skipped until it is built, in later frames too – and a wait that would pass it is cut
/// short. A bind with no limit (`XCL_PSO_WAIT_MS` unset or 0) still waits until its pipeline is
/// built: this budget neither cuts nor counts it, as before 0023.1. 2 s a recording thread stays
/// well under the watchdog's 30 s with several of them in a row. A frame ends where `frame::now`
/// moves: a title that never calls PresentX, run with XCL's window off (`present = "off"`), never
/// ends one – each of its threads has these 2 s once for the whole run.
fn wait_frame() -> Option<Duration> {
    static F: OnceLock<Option<Duration>> = OnceLock::new();
    *F.get_or_init(|| {
        let ms = std::env::var("XCL_PSO_WAIT_FRAME_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(2000).min(600_000);
        (ms > 0).then(|| Duration::from_millis(ms))
    })
}

/// `resolve_wait` for at most `budget` (zero: not at all) – a wait with a limit: `XCL_PSO_WAIT_MS`'s,
/// a big one's, a test's – and no longer than what is left of this thread's frame (`frame`), whose
/// budget the wait counts toward: the build goes to the workers or the big lane (not this thread),
/// and a pipeline not built by then is `late` – it and later binds of it get the stand-in (their
/// work is skipped) until it is built.
fn resolve_within(p: &Arc<Pending>, pso: usize, budget: Duration) -> usize {
    let built = |p: &Pending| match p.real.load(Ordering::Acquire) {
        0 => pso,
        r => {
            p.note_built_use();
            r
        }
    };
    if *p.done.lock().unwrap() {
        return built(p);
    }
    if !p.sent.swap(true, Ordering::AcqRel) {
        send(p);
    }
    // (cut: the frame's budget left this wait shorter than `budget`, or none)
    let (budget, cut) = frame::cap(budget);
    if !p.late.load(Ordering::Acquire) && !budget.is_zero() {
        let held = mark(crate::waitwatch::X_PIPELINE_WAIT, p);
        let started = Instant::now();
        let (guard, _) = p.cv.wait_timeout_while(p.done.lock().unwrap(), budget, |d| !*d).unwrap();
        let done = *guard;
        drop(guard);
        drop(held);
        frame::waited(started.elapsed());
        if done {
            return built(p);
        }
    }
    if !p.late.swap(true, Ordering::AcqRel) {
        note_late(p, budget, cut);
        frame::went_without(p, cut);
    }
    LATE_BINDS.fetch_add(1, Ordering::Relaxed);
    pso
}

/// What each thread's binds waited for pipelines with a limit in the frame it is in – at most
/// `XCL_PSO_WAIT_FRAME_MS` (`wait_frame`) – and, for the "no Present" line, the threads that
/// waited lately (`waits_since_present`).
mod frame {
    use super::*;

    /// A thread's waits in one frame.
    struct Waits {
        /// the frame (`now`) the rest are of
        frame: u64,
        tid: u32,
        /// waited in it, for so many pipelines (a wait each)
        waited: Duration,
        pipelines: u32,
        /// pipelines its binds went on without in it (each when it went late), the first 4 named
        without: u32,
        named: Vec<String>,
        /// its budget spent: told (`went_without`)
        told: bool,
    }

    thread_local! {
        static WAITS: RefCell<Waits> = const {
            RefCell::new(Waits { frame: 0, tid: 0, waited: Duration::ZERO, pipelines: 0, without: 0, named: Vec::new(), told: false })
        };
    }

    /// (tests) the frame a thread is in: the title's (`now`), one a test set (no other test's
    /// Present moves it), or one a test moves from another thread
    #[cfg(test)]
    #[derive(Clone, Copy)]
    enum TestFrame {
        Title,
        Fixed(u64),
        Follow(&'static AtomicU64),
    }

    #[cfg(test)]
    thread_local! {
        static TEST_FRAME: std::cell::Cell<TestFrame> = const { std::cell::Cell::new(TestFrame::Title) };
        /// (tests) the line this thread's last spent budget was told with (logged or not)
        static TOLD: RefCell<Option<String>> = const { RefCell::new(None) };
        /// (tests) each spent budget this thread told: its number (`SPENT`) and whether its line
        /// was logged
        static SPENT_TOLD: RefCell<Vec<(usize, bool)>> = const { RefCell::new(Vec::new()) };
    }

    /// The frame a bind is in: the frame boundaries so far (`present::counters`: the title's PresentX
    /// calls – and, before its first, the console queue methods XCL presents at when its window is
    /// on) – or, while there are none, the frames XCL showed; the two kept apart (the top bit), so
    /// that the first boundary always ends a frame. With XCL's window off (`present = "off"`) only
    /// PresentX moves it. (Tests: a test's frame when it set one – `set_for_test`, `follow_for_test`
    /// –, else this.)
    pub(super) fn now() -> u64 {
        #[cfg(test)]
        match TEST_FRAME.with(|f| f.get()) {
            TestFrame::Fixed(n) => return n,
            TestFrame::Follow(epoch) => return epoch.load(Ordering::Acquire),
            TestFrame::Title => {}
        }
        let (shown, boundaries) = super::super::present::counters();
        if boundaries > 0 {
            boundaries | (1 << 63)
        } else {
            shown
        }
    }

    /// `f` on this thread's waits, those of an earlier frame let go first (None: the thread ends).
    fn with<R>(f: impl FnOnce(&mut Waits) -> R) -> Option<R> {
        let frame = now();
        WAITS
            .try_with(|w| {
                let mut w = w.try_borrow_mut().ok()?;
                if w.frame != frame {
                    let tid = w.tid;
                    *w = Waits { frame, tid, waited: Duration::ZERO, pipelines: 0, without: 0, named: Vec::new(), told: false };
                }
                if w.tid == 0 {
                    w.tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
                }
                Some(f(&mut w))
            })
            .ok()
            .flatten()
    }

    /// `budget` for a wait now: what is left of this thread's frame when that is less – and whether
    /// it is (the frame cut the wait short, or left none).
    pub(super) fn cap(budget: Duration) -> (Duration, bool) {
        let Some(all) = wait_frame() else { return (budget, false) };
        with(|w| {
            let left = all.saturating_sub(w.waited);
            if budget > left {
                (left, true)
            } else {
                (budget, false)
            }
        })
        .unwrap_or((budget, false))
    }

    /// A bind of this thread waited `d` for a pipeline (with a limit: `resolve_within`) – counted
    /// for the frame it is in now: a wait a Present ended counts for the new frame.
    pub(super) fn waited(d: Duration) {
        with(|w| {
            w.waited += d;
            w.pipelines += 1;
            publish(w);
        });
    }

    /// A bind of this thread went on without `p`, late from now on; `cut`: because the frame's
    /// budget was spent or cut its wait short. A thread's frame whose budget is spent is told once –
    /// the first of all threads' such frames, then at powers of two (`SPENT`) –, and only when the
    /// budget spent is this frame's: a cut wait a Present ended went to the new frame (`waited`),
    /// whose budget it has not spent.
    pub(super) fn went_without(p: &Pending, cut: bool) {
        let line = with(|w| {
            w.without += 1;
            if w.named.len() < 4 {
                w.named.push(name(p));
            }
            publish(w);
            if !cut || w.told || wait_frame().is_none_or(|all| w.waited < all) {
                return None;
            }
            w.told = true;
            static SPENT: AtomicUsize = AtomicUsize::new(0);
            let n = SPENT.fetch_add(1, Ordering::Relaxed) + 1;
            #[cfg(test)]
            {
                TOLD.with(|t| *t.borrow_mut() = Some(spent_line(w)));
                SPENT_TOLD.with(|t| t.borrow_mut().push((n, false)));
            }
            spent_said(n).then(|| format!("{} (#{n})", spent_line(w)))
        })
        .flatten();
        if let Some(l) = line {
            crate::xlog_warn!("{l}");
            #[cfg(test)]
            SPENT_TOLD.with(|t| {
                if let Some(last) = t.borrow_mut().last_mut() {
                    last.1 = true;
                }
            });
        }
    }

    /// The `n`th spent budget of all threads (from 1) is logged: the first, then at powers of two.
    pub(super) fn spent_said(n: usize) -> bool {
        n.is_power_of_two()
    }

    /// "[pso] thread 472 waited 2001 ms for 2 pipelines since the last Present,
    /// XCL_PSO_WAIT_FRAME_MS=2000: until the next Present its binds go on without a pipeline not
    /// built, which stays skipped until it is built; without 2 so far: 8cfa1517f0f10047 (CS, 227 KB
    /// of DXIL), …" (the run scripts read it up to "since the last Present")
    fn spent_line(w: &Waits) -> String {
        format!(
            "[pso] thread {} waited {} ms for {} pipelines since the last Present, XCL_PSO_WAIT_FRAME_MS={}: until the next Present its binds go on without a pipeline not built, which stays skipped until it is built; without {} so far: {}{}",
            w.tid,
            w.waited.as_millis(),
            w.pipelines,
            wait_frame().map_or(0, |d| d.as_millis()),
            w.without,
            w.named.join(", "),
            if w.without as usize > w.named.len() { ", …" } else { "" }
        )
    }

    /// (thread, frame, waited, pipelines waited for, went on without) of the threads whose binds
    /// waited lately, the 64 last (`publish`)
    static LATELY: Mutex<Vec<(u32, u64, Duration, u32, u32)>> = Mutex::new(Vec::new());

    fn publish(w: &Waits) {
        let e = (w.tid, w.frame, w.waited, w.pipelines, w.without);
        keep(&mut LATELY.lock().unwrap_or_else(std::sync::PoisonError::into_inner), e);
    }

    /// `e` in `lately` (`LATELY`'s rule): its thread's entry replaced, else added – 64 at most, the
    /// thread that waited in the oldest frame let go for it.
    pub(super) fn keep(lately: &mut Vec<(u32, u64, Duration, u32, u32)>, e: (u32, u64, Duration, u32, u32)) {
        if let Some(x) = lately.iter_mut().find(|x| x.0 == e.0) {
            *x = e;
            return;
        }
        if lately.len() >= 64 {
            // (the thread that waited in the oldest frame)
            if let Some(i) = lately.iter().enumerate().min_by_key(|(_, x)| x.1).map(|(i, _)| i) {
                lately.swap_remove(i);
            }
        }
        lately.push(e);
    }

    /// The threads whose binds waited for pipelines (or went on without one) in frame `frame`, the
    /// `n` longest first: "thread 472 waited 27.5 s for 45 pipelines, thread 468 waited 2.0 s for
    /// 3 pipelines and went on without 41" – "none" for none.
    pub(super) fn waits_in(frame: u64, n: usize) -> String {
        let mut v: Vec<(u32, Duration, u32, u32)> = LATELY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|x| x.1 == frame && (x.3 > 0 || x.4 > 0))
            .map(|x| (x.0, x.2, x.3, x.4))
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        waits_text(&v[..v.len().min(n)])
    }

    /// (thread, waited, pipelines waited for, went on without) as `waits_in` says them
    pub(super) fn waits_text(v: &[(u32, Duration, u32, u32)]) -> String {
        if v.is_empty() {
            return "none".into();
        }
        let one = |&(tid, waited, pipelines, without): &(u32, Duration, u32, u32)| {
            let also = if without > 0 { format!(" and went on without {without}") } else { String::new() };
            format!("thread {tid} waited {:.1} s for {pipelines} pipelines{also}", waited.as_secs_f64())
        };
        v.iter().map(one).collect::<Vec<_>>().join(", ")
    }

    /// (tests) this thread's frame is `n` from now on
    #[cfg(test)]
    pub(crate) fn set_for_test(n: u64) {
        TEST_FRAME.with(|f| f.set(TestFrame::Fixed(n)));
    }

    /// (tests) a Present: this thread's next frame
    #[cfg(test)]
    pub(crate) fn next_for_test() {
        let n = now();
        TEST_FRAME.with(|f| f.set(TestFrame::Fixed(n + 1)));
    }

    /// (tests) this thread's frame is `epoch`'s from now on: another thread moves it
    #[cfg(test)]
    pub(crate) fn follow_for_test(epoch: &'static AtomicU64) {
        TEST_FRAME.with(|f| f.set(TestFrame::Follow(epoch)));
    }

    /// (tests) each spent budget this thread told so far: its number and whether its line was logged
    #[cfg(test)]
    pub(crate) fn spent_told_for_test() -> Vec<(usize, bool)> {
        SPENT_TOLD.with(|t| t.borrow().clone())
    }

    /// (tests) this thread's waits in its frame: (waited, pipelines waited for, went on without, its
    /// budget's end told)
    #[cfg(test)]
    pub(crate) fn for_test() -> (Duration, u32, u32, bool) {
        with(|w| (w.waited, w.pipelines, w.without, w.told)).unwrap()
    }

    /// (tests) the thread id the waits are published under
    #[cfg(test)]
    pub(crate) fn tid_for_test() -> u32 {
        with(|w| w.tid).unwrap()
    }

    /// (tests) the line this thread's last spent budget was told with
    #[cfg(test)]
    pub(crate) fn told_for_test() -> Option<String> {
        TOLD.with(|t| t.borrow().clone())
    }
}

/// (`host`'s "no Present" line) the threads whose binds waited for pipelines since the last
/// Present, the 4 longest: "thread 472 waited 27.5 s for 45 pipelines, …" – "none" for none.
pub fn waits_since_present() -> String {
    frame::waits_in(frame::now(), 4)
}

/// `p` went late (once): counted and named – a big one no run built in its own line (the first
/// 32, then every power of two), any other as before (the first 16, then powers of two), that
/// line ending with why when its thread's frame budget cut its wait (`cut`: `budget` is what the
/// frame left it). (The big one's line says nothing of the frame: with `XCL_PSO_WAIT_BIG_MS` 0,
/// the default, no frame cuts its wait.)
fn note_late(p: &Pending, budget: Duration, cut: bool) {
    if bind_as_big(p) {
        let n = WENT_LATE_BIG.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            crate::xlog_info!("[pso] {} is big and no run built it ({}): its binds go on without it until it is built (#{n})", name(p), where_built(p));
        }
    } else {
        let n = WENT_LATE.fetch_add(1, Ordering::Relaxed);
        // (one name for the line and the tests' record of it)
        let named = late_name(p, cut);
        if n < 16 || n.is_power_of_two() {
            crate::xlog_warn!("D3D12.X: a pipeline still being built after {} ms: its binds go on without it until it is built ({} so far) – {}", budget.as_millis(), n + 1, named);
        }
        #[cfg(test)]
        LATE_NAMED.with(|l| *l.borrow_mut() = Some(named));
    }
}

#[cfg(test)]
thread_local! {
    /// (tests) what this thread's last `note_late` of a pipeline not big named (logged or not)
    static LATE_NAMED: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// (tests) what this thread's last `note_late` of a pipeline not big named, its why too – taken
#[cfg(test)]
pub(crate) fn late_named_for_test() -> Option<String> {
    LATE_NAMED.with(|l| l.borrow_mut().take())
}

/// The pipeline `note_late` names, and – when its thread's frame budget cut its wait – why
/// (after the name: what reads the line up to it reads it as before): "8cfa1517f0f10047 (CS, 227
/// KB of DXIL) – its thread's frame budget (XCL_PSO_WAIT_FRAME_MS) cut the wait short".
fn late_name(p: &Pending, cut: bool) -> String {
    let why = if cut { " – its thread's frame budget (XCL_PSO_WAIT_FRAME_MS) cut the wait short" } else { "" };
    format!("{}{why}", name(p))
}

fn where_built(p: &Pending) -> &'static str {
    where_of(p.lane.load(Ordering::Acquire))
}

/// `where_built` of a pipeline sent to `lane`
fn where_of(lane: u8) -> &'static str {
    match lane {
        LANE_BIG => "on the big lane",
        LANE_HERE => "on a binding thread",
        LANE_WORKERS => "on a worker",
        LANE_AHEAD => "ahead of its use",
        _ => "not sent yet",
    }
}

/// For binding: compute pipelines are waited for, graphics ones are not.
pub fn resolve_for_bind(pso: usize) -> usize {
    match entry(pso) {
        Some(p) if p.compute => resolve_wait(pso),
        Some(_) => resolve(pso),
        None => pso,
    }
}

/// The title released stand-in `pso` for good: forget it (its address may come back for
/// another object) and return its real pipeline to release (0: none, or still being built –
/// the worker's result is then released when it arrives).
pub fn released(pso: usize) -> usize {
    let Some(p) = PENDING.lock().unwrap().as_mut().and_then(|m| m.remove(&pso)) else { return 0 };
    let done = p.done.lock().unwrap();
    if *done {
        p.real.swap(0, Ordering::AcqRel)
    } else {
        // the worker stores its result into a Pending nobody will read: mark it orphaned
        p.orphan.store(true, Ordering::Release);
        p.finish_queued();
        0
    }
}

/// `pso` is a stand-in whose real pipeline is still being built.
pub fn is_pending(pso: usize) -> bool {
    entry(pso).is_some_and(|p| !*p.done.lock().unwrap())
}

/// Who builds (`RUNNING`, the activity line's "building" counts).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Builder {
    Here = 0,
    Worker = 1,
    Big = 2,
    Ahead = 3,
}

impl Builder {
    fn label(self) -> &'static str {
        match self {
            Builder::Here => "the binding thread",
            Builder::Worker => "a worker",
            Builder::Big => "the big lane",
            Builder::Ahead => "building ahead",
        }
    }
}

thread_local! {
    /// the pipeline this thread builds now (`run`): `note_dxil`, `note_driver_time`, `note_refused`
    static CURRENT: RefCell<Option<Arc<Pending>>> = const { RefCell::new(None) };
}

/// Builds `p` here with `job` (taken from it) as `who` – the caller holds the waits watch's
/// marker: in `RUNNING` while it runs, its result to `complete`. A panic in the build is a failed
/// build (a worker lives on; a binding thread does not unwind out of the title's call).
fn run(p: &Arc<Pending>, job: Job, who: Builder) {
    let started = Instant::now();
    running::add(p, who);
    let before = CURRENT.with(|c| c.replace(Some(p.clone())));
    let real = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).unwrap_or_else(|_| {
        crate::xlog_error!("[pso] the build of {} panicked: counted as failed", name(p));
        0
    });
    CURRENT.with(|c| *c.borrow_mut() = before);
    running::remove(p);
    complete(p, real);
    // (a refused one is never built: no failure – `FAILED` counts both)
    if real == 0 && !p.refused.load(Ordering::Acquire) {
        note_failed_build(p, who);
    }
    if who == Builder::Big {
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        if n < 256 || n % 16 == 0 {
            crate::xlog_info!(
                "[pso] {} {} on the big lane in {} ms ({} ms in the driver)",
                name(p),
                if real != 0 { "built" } else { "failed" },
                started.elapsed().as_millis(),
                p.driver_ms.load(Ordering::Relaxed)
            );
        }
    }
}

/// builds that ended with no pipeline though not refused (`note_failed_build`)
static FAILED_BUILDS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
static FAILED_NAMED: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

/// `p`'s build by `who` ended with no pipeline, and it was not refused: a real failure – the
/// driver rejected it, its translation failed, it panicked –, named the first 16 times, then at
/// powers of two. `FAILED` also counts every refused stand-in (when the title makes it), and the
/// translation errors' own lines are full after 40 reasons (run 64: by 49 s): without this a
/// failure later in a run was named nowhere, and its work skipped as failed for the rest of it.
fn note_failed_build(p: &Pending, who: Builder) {
    let line = failed_line(p, who);
    #[cfg(test)]
    FAILED_NAMED.lock().unwrap_or_else(|e| e.into_inner()).push((p.standin, line.clone()));
    let n = FAILED_BUILDS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        crate::xlog_warn!("{line} (#{n})");
    }
}

/// "[pso] the build of 56c0cd3b82a00c6e (CS, 29059 KB of DXIL) failed (a worker)"
fn failed_line(p: &Pending, who: Builder) -> String {
    format!("[pso] the build of {} failed ({})", name(p), who.label())
}

/// (tests) the failure line `note_failed_build` gave stand-in `standin`'s build (None: none)
#[cfg(test)]
fn failed_line_for_test(standin: usize) -> Option<String> {
    FAILED_NAMED.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|e| e.0 == standin).map(|e| e.1.clone())
}

/// The waits watch's marker for `kind`, naming `p`'s program (its stand-in when it has none).
/// (Inlined: the watch's frames start at the caller, as before 0023.)
#[inline(always)]
fn mark(kind: usize, p: &Pending) -> crate::waitwatch::Marker {
    if p.prog.hash == 0 {
        return crate::waitwatch::xcl(kind, p.standin as u64);
    }
    crate::waitwatch::xcl_program(kind, p.prog.hash, info(p))
}

fn info(p: &Pending) -> u64 {
    crate::waitwatch::program_info(p.prog.kind, p.dxil.load(Ordering::Relaxed) >> 10, p.estimated.load(Ordering::Relaxed))
}

/// (real) The translation of the pipeline this thread builds has `len` bytes of DXIL: its size
/// from now on (later binds: `bind_as_big`; the names). Outside a build: nothing.
pub fn note_dxil(len: usize) {
    CURRENT.with(|c| {
        if let Some(p) = c.borrow().as_ref() {
            p.dxil.store(len.min(u32::MAX as usize) as u32, Ordering::Relaxed);
            p.estimated.store(false, Ordering::Relaxed);
            // (a pipeline without a program is named by its stand-in there: `mark`)
            if p.prog.hash != 0 {
                crate::waitwatch::set_program_info(info(p));
            }
        }
    });
}

/// A driver compile under way, from `driver_clock` to its drop: counted (`IN_DRIVER`), timed.
pub struct DriverClock {
    at: Instant,
    frozen: u64,
}

pub fn driver_clock() -> DriverClock {
    let n = IN_DRIVER.fetch_add(1, Ordering::Relaxed) + 1;
    IN_DRIVER_MOST.fetch_max(n, Ordering::Relaxed);
    DriverClock { at: Instant::now(), frozen: frozen_ms() }
}

impl Drop for DriverClock {
    fn drop(&mut self) {
        IN_DRIVER.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
impl DriverClock {
    /// (tests) a compile that began `d` ago
    pub fn ago(d: Duration) -> DriverClock {
        let mut c = driver_clock();
        c.at = Instant::now().checked_sub(d).unwrap_or(c.at);
        c
    }
}

/// driver time from which a big compile the ledger knew was not a D3DMetal cache hit (run 64:
/// hits 11 ms; 62 of the 67 cold compiles of 256 KB or more 2 s or longer)
const MISS_SLOW: Duration = Duration::from_secs(2);

/// A routed-known compile to judge once the watch has counted any freeze meanwhile.
struct Judge {
    name: String,
    wall: Duration,
    frozen_at: u64,
}

static JUDGE: Mutex<Vec<Judge>> = Mutex::new(Vec::new());

/// (real) The driver's compile of the pipeline this thread builds ended (`clock`: its start).
/// Its time is kept (the big lane's lines); a big one sent where small ones go because the
/// ledger knew it (`routed_known`; not one built ahead, at the lowest priority) is judged –
/// by the watch, after its next look, so that a freeze of the process during the compile is
/// counted out (run 64's sampler froze it 3 – 7 s every 15 s: an 11-ms hit would look slow).
pub fn note_driver_time(clock: &DriverClock) {
    let wall = clock.at.elapsed();
    CURRENT.with(|c| {
        let Some(p) = c.borrow().clone() else { return };
        p.driver_ms.store(wall.as_millis().min(u32::MAX as u128) as u32, Ordering::Relaxed);
        if p.routed_known.load(Ordering::Acquire) && big_by_size(&p) && p.lane.load(Ordering::Acquire) != LANE_AHEAD {
            let j = Judge { name: name(&p), wall, frozen_at: clock.frozen };
            if cfg!(test) {
                judge(j, frozen_ms());
            } else {
                JUDGE.lock().unwrap().push(j);
            }
        }
    });
}

/// The driver time of `wall` with the process frozen `frozen` ms of it.
fn driver_time(wall: Duration, frozen: u64) -> Duration {
    wall.saturating_sub(Duration::from_millis(frozen))
}

fn judge(j: Judge, frozen_now: u64) {
    let took = driver_time(j.wall, frozen_now.saturating_sub(j.frozen_at));
    if took >= MISS_SLOW {
        built::missed(&j.name, took);
    }
}

/// (real) Program `hash` (`what`: its stage) is refused (`why`): the entry this thread builds is
/// never built (not a failure); the first refusal of a program is logged.
pub fn note_refused(hash: u64, what: &str, why: &str) {
    CURRENT.with(|c| {
        if let Some(p) = c.borrow().as_ref() {
            p.refused.store(true, Ordering::Release);
        }
    });
    {
        let mut g = REFUSED.lock().unwrap();
        if g.contains(&hash) {
            return;
        }
        g.push(hash);
    }
    REFUSED_PROGRAMS.fetch_add(1, Ordering::Relaxed);
    crate::xlog_warn!("[pso] refused {hash:016x} ({why}, {what}): never built – its stand-in stays, what it does is not done");
}

static REFUSED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// What a bind sees of stand-in `pso`, in one look (None: `pso` is no stand-in).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandinState {
    /// of a compute pipeline
    pub compute: bool,
    /// its real pipeline is there (`resolve` gives it from now on)
    pub built: bool,
    /// its build is over: built, failed or refused
    pub done: bool,
    /// binds go on without it until it is built (`late`)
    pub late: bool,
}

/// `StandinState` of `pso`: its entry is looked up once (PENDING is let go before `done` is
/// taken), so the fields belong together – a bind names why it holds a stand-in back by them.
pub fn standin_state(pso: usize) -> Option<StandinState> {
    let p = entry(pso)?;
    let done = *p.done.lock().unwrap();
    Some(StandinState { compute: p.compute, built: p.real.load(Ordering::Acquire) != 0, done, late: p.late.load(Ordering::Acquire) })
}

/// The console program stand-in `pso` was made for (None: not a stand-in, or one without a
/// program) – a look only: unlike `resolve`, it neither notes a use nor sends a lazy build.
pub fn program_hash(pso: usize) -> Option<u64> {
    entry(pso).map(|p| p.prog.hash).filter(|&h| h != 0)
}

/// (tests) Stand-in `standin`'s pipeline, sent to be built and never built while the test runs:
/// a bind with a budget waits for it the whole budget, then goes on without it – no worker is held
/// up for the other tests meanwhile. (A bind with no budget builds it here: no pipeline.)
#[cfg(test)]
pub(crate) fn submit_held_for_test(standin: usize, compute: bool, prog: Program) {
    let p = Arc::new(Pending::new(standin, compute, Some(Box::new(|| 0)), true, 0, prog));
    PENDING.lock().unwrap().get_or_insert_with(HashMap::new).insert(standin, p);
}

/// (tests) `pso` is late, as after a wait past its budget.
#[cfg(test)]
pub(crate) fn make_late_for_test(pso: usize) {
    if let Some(p) = entry(pso) {
        p.late.store(true, Ordering::Release);
    }
}

/// The programs `note_skip` named (the first 32), with their skips.
struct Named {
    seen: Vec<(u64, u64)>,
}

impl Named {
    /// `hash` skipped once more: its ordinal when it is one of the first 32 programs, named now.
    fn first_time(&mut self, hash: u64) -> Option<usize> {
        if let Some(e) = self.seen.iter_mut().find(|e| e.0 == hash) {
            e.1 += 1;
            return None;
        }
        (self.seen.len() < 32).then(|| {
            self.seen.push((hash, 1));
            self.seen.len()
        })
    }
}

static SKIP_NAMES: Mutex<Named> = Mutex::new(Named { seen: Vec::new() });

/// Skips of every program (`note_skip`, PP3), by its hash – not only those of the first 32 named
/// (`Named`: all named by 150.7 s in run 66): `N` places, lock-free and allocation-free (the binds
/// that skip are the title's), a program in the place its hash gives or one of the next 64; one
/// that finds none free is counted apart (`others`).
struct SkipTable<const N: usize> {
    /// (hash, skips); hash 0: free
    slots: [(AtomicU64, AtomicU64); N],
    others: AtomicU64,
}

impl<const N: usize> SkipTable<N> {
    const fn new() -> Self {
        SkipTable { slots: [const { (AtomicU64::new(0), AtomicU64::new(0)) }; N], others: AtomicU64::new(0) }
    }

    /// `hash` skipped once more (0: no program – not counted).
    fn note(&self, hash: u64) {
        if hash == 0 {
            return;
        }
        let at = (hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize;
        for k in 0..N.min(64) {
            let (h, n) = &self.slots[(at + k) % N];
            let was = match h.load(Ordering::Acquire) {
                0 => h.compare_exchange(0, hash, Ordering::AcqRel, Ordering::Acquire).map_or_else(|other| other, |_| hash),
                was => was,
            };
            if was == hash {
                n.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.others.fetch_add(1, Ordering::Relaxed);
    }

    /// The programs counted, and the `n` skipped most: (hash, skips), the most first (the same
    /// number: the smaller hash first).
    fn most(&self, n: usize) -> (usize, Vec<(u64, u64)>) {
        let mut v: Vec<(u64, u64)> = self.slots.iter().map(|(h, k)| (h.load(Ordering::Acquire), k.load(Ordering::Relaxed))).filter(|&(h, k)| h != 0 && k > 0).collect();
        let programs = v.len();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(n);
        (programs, v)
    }

    /// "8cfa1517f0f10047 ×812, 0a1b… ×20 (2 programs)" – the `n` skipped most, of how many
    /// programs (and the skips of those past the table's places when there are) – or "none".
    fn text(&self, n: usize) -> String {
        let (programs, v) = self.most(n);
        let others = self.others.load(Ordering::Relaxed);
        if v.is_empty() && others == 0 {
            return "none".into();
        }
        let list: Vec<String> = v.iter().map(|(h, k)| format!("{h:016x} ×{k}")).collect();
        let past = if others > 0 { format!(", {others} skips of programs past its {N} places") } else { String::new() };
        format!("{} ({programs} programs{past})", list.join(", "))
    }
}

/// Every program's skips (`SkipTable`): 4096 places (run 66 skipped the work of a few hundred
/// programs), 64 KiB.
static SKIPS: SkipTable<4096> = SkipTable::new();

/// The 8 programs skipped most of every program whose work was skipped (`SkipTable::text`) – the
/// `[waits]` pipelines line, the queue line and the end line say them.
fn skipped_most() -> String {
    SKIPS.text(8)
}

#[cfg(test)]
thread_local! {
    /// (tests) the stand-in of this thread's last `note_skip`
    static LAST_SKIP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// (bind) Work of stand-in `pso` was skipped because its pipeline is not built – told at every
/// place `bind` skips such work, never for XCL's fallback pipelines (no stand-ins: they have no
/// entry here), so what is counted (`SKIPPED`) is `bind`'s skips less those of fallbacks. The
/// first 32 programs are named once each, with why; bind's tests read the stand-in of this
/// thread's last call (`take_last_skip`).
pub fn note_skip(pso: usize) {
    #[cfg(test)]
    LAST_SKIP.with(|c| c.set(Some(pso)));
    SKIPPED.fetch_add(1, Ordering::Relaxed);
    let Some(p) = entry(pso) else { return };
    if p.prog.hash == 0 {
        return;
    }
    // (every program's, lock-free: PP3)
    SKIPS.note(p.prog.hash);
    let first = SKIP_NAMES.lock().unwrap().first_time(p.prog.hash);
    if let Some(k) = first {
        crate::xlog_info!("[pso] work of {} skipped: its pipeline {} (#{k} of the first 32 programs named)", name(&p), why_unbuilt(&p));
    }
}

/// Work of a stand-in was skipped in this process (`note_skip`: its pipeline still building, late,
/// on the big lane, failed or refused): from then on GPU work may read what a skipped producer
/// left – `indirect::draw_check` checks translated draws' arguments in unified memory too then.
pub fn work_skipped() -> bool {
    SKIPPED.load(Ordering::Relaxed) > 0
}

/// (tests) The stand-in this thread's `note_skip` was last told of, if told since the last call
/// (None: no skip, or a fallback's – those are not told).
#[cfg(test)]
pub(crate) fn take_last_skip() -> Option<usize> {
    LAST_SKIP.with(|c| c.take())
}

fn why_unbuilt(p: &Pending) -> &'static str {
    if p.refused.load(Ordering::Acquire) {
        "was refused"
    } else if *p.done.lock().unwrap() {
        if p.real.load(Ordering::Acquire) != 0 {
            "was built since"
        } else {
            "failed to build"
        }
    } else {
        match p.lane.load(Ordering::Acquire) {
            LANE_BIG => "is still being built on the big lane",
            LANE_HERE => "is still being built on a binding thread",
            _ if p.late.load(Ordering::Acquire) => "is still being built (late)",
            _ => "is still being built",
        }
    }
}

/// The `n` programs skipped most (of the first 32 named): "56c0cd3b82a00c6e ×812, …" (none: "none").
pub fn most_skipped(n: usize) -> String {
    let mut v = SKIP_NAMES.lock().unwrap().seen.clone();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let s: Vec<String> = v.into_iter().take(n).map(|(h, k)| format!("{h:016x} ×{k}")).collect();
    if s.is_empty() {
        "none".into()
    } else {
        s.join(", ")
    }
}

/// (tests) what the entry of `pso` is: (lane, sent, routed_known, refused)
#[cfg(test)]
pub(crate) fn state_for_test(pso: usize) -> Option<(u8, bool, bool, bool)> {
    entry(pso).map(|p| (p.lane.load(Ordering::Acquire), p.sent.load(Ordering::Acquire), p.routed_known.load(Ordering::Acquire), p.refused.load(Ordering::Acquire)))
}

struct Running {
    p: Arc<Pending>,
    tid: u32,
    since: Instant,
    who: Builder,
    /// `still_building_every()` steps logged
    logged: u64,
}

static RUNNING: Mutex<Vec<Running>> = Mutex::new(Vec::new());

mod running {
    use super::*;

    pub(super) fn add(p: &Arc<Pending>, who: Builder) {
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        RUNNING.lock().unwrap().push(Running { p: p.clone(), tid, since: Instant::now(), who, logged: 0 });
        start_watch();
    }

    pub(super) fn remove(p: &Arc<Pending>) {
        let mut g = RUNNING.lock().unwrap();
        if let Some(i) = g.iter().position(|r| Arc::ptr_eq(&r.p, p)) {
            g.swap_remove(i);
        }
    }
}

/// the watch's tick, and how much later a look may come before the process counts as frozen
const WATCH_TICK: Duration = Duration::from_millis(250);
const FROZEN_SLACK: Duration = Duration::from_millis(500);

/// ms the process stood still between two looks `gap` apart (a look 0.5 s late or more:
/// suspended from outside – run 64's sampler – or starved)
fn frozen_in(gap: Duration) -> u64 {
    if gap > WATCH_TICK + FROZEN_SLACK {
        (gap - WATCH_TICK).as_millis() as u64
    } else {
        0
    }
}

/// The step of `every` a build that has run `elapsed` reached, when it is past `logged`.
fn due(elapsed: Duration, every: Duration, logged: u64) -> Option<u64> {
    let steps = (elapsed.as_millis() / every.as_millis().max(1)) as u64;
    (steps > logged).then_some(steps)
}

fn still_building_line(p: &Pending, tid: u32, secs: u64, who: Builder) -> String {
    if p.prog.hash == 0 {
        return format!("[pso] still building {} on thread {tid} for {secs} s ({})", name(p), who.label());
    }
    format!(
        "[pso] still building {:016x} ({}, {}) on thread {tid} for {secs} s ({})",
        p.prog.hash,
        what(p.prog.kind),
        size_text(p.dxil.load(Ordering::Relaxed), p.estimated.load(Ordering::Relaxed)),
        who.label()
    )
}

/// `xcl-pso-watch` (normal priority), every 250 ms: the time the process stood still
/// (`FROZEN_MS`); the driver times to judge (`JUDGE`); every 5 s, each build past another
/// XCL_PSO_STILL_BUILDING_S. Started at the first build when it has something to do; not in tests.
fn start_watch() {
    if cfg!(test) || (still_building_every().is_none() && !(big_threads() > 0 && built::enabled())) {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("xcl-pso-watch".into()).spawn(|| {
            let mut last = Instant::now();
            for tick in 1u64.. {
                std::thread::sleep(WATCH_TICK);
                let gap = last.elapsed();
                last = Instant::now();
                FROZEN_MS.fetch_add(frozen_in(gap), Ordering::Relaxed);
                // (after the freeze is counted: what a compile it overlapped really took)
                let judge_now = std::mem::take(&mut *JUDGE.lock().unwrap());
                for j in judge_now {
                    judge(j, frozen_ms());
                }
                let Some(every) = still_building_every().filter(|_| tick % 20 == 0) else { continue };
                let lines: Vec<String> = {
                    let mut g = RUNNING.lock().unwrap();
                    g.iter_mut()
                        .filter_map(|r| {
                            let el = r.since.elapsed();
                            let steps = due(el, every, r.logged)?;
                            r.logged = steps;
                            Some(still_building_line(&r.p, r.tid, el.as_secs(), r.who))
                        })
                        .collect()
                };
                for l in lines {
                    crate::xlog_warn!("{l}");
                }
            }
        });
    });
}

/// The builds running now, the longest first: "thread 460 building 56c0cd3b82a00c6e (CS, 29059 KB
/// of DXIL) for 25.3 s (the binding thread)" – the "no Present" line without the waits watch.
pub fn building() -> Vec<String> {
    let mut v: Vec<(Duration, String)> = RUNNING
        .lock()
        .unwrap()
        .iter()
        .map(|r| (r.since.elapsed(), format!("thread {} building {} for {:.1} s ({})", r.tid, name(&r.p), r.since.elapsed().as_secs_f64(), r.who.label())))
        .collect();
    v.sort_by(|a, b| b.0.cmp(&a.0));
    v.into_iter().map(|e| e.1).take(16).collect()
}

/// (built in the background, failed, still building)
pub fn counts() -> (usize, usize, usize) {
    (BUILT.load(Ordering::Relaxed), FAILED.load(Ordering::Relaxed), BUILDING.load(Ordering::Relaxed))
}

/// (diagnostics) the pipelines so far and now
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Stats {
    pub built: usize,
    pub failed: usize,
    /// programs refused (each once)
    pub refused: usize,
    pub went_late: usize,
    pub went_late_big: usize,
    pub late_binds: usize,
    pub skipped: usize,
    /// waiting: for the workers, on the big lane (clones parked there too), to be built ahead
    pub queued: [usize; 3],
    /// being built: on binding threads, by the workers, on the big lane, ahead (`Builder`)
    pub building: [usize; 4],
    /// compiles in the driver now, and the most at once so far
    pub in_driver: usize,
    pub in_driver_most: usize,
}

pub fn stats() -> Stats {
    let mut building = [0; 4];
    for r in RUNNING.lock().unwrap().iter() {
        building[r.who as usize] += 1;
    }
    Stats {
        built: BUILT.load(Ordering::Relaxed),
        failed: FAILED.load(Ordering::Relaxed),
        refused: REFUSED_PROGRAMS.load(Ordering::Relaxed),
        went_late: WENT_LATE.load(Ordering::Relaxed),
        went_late_big: WENT_LATE_BIG.load(Ordering::Relaxed),
        late_binds: LATE_BINDS.load(Ordering::Relaxed),
        skipped: SKIPPED.load(Ordering::Relaxed),
        // (the workers' queue as it is: the activity thread never starts it)
        queued: [WORKERS.get().map_or(0, |w| w.depth.load(Ordering::Relaxed)), BIG.get().map_or(0, BigLane::depth), preload_depth()],
        building,
        in_driver: IN_DRIVER.load(Ordering::Relaxed),
        in_driver_most: IN_DRIVER_MOST.load(Ordering::Relaxed),
    }
}

/// (`host`'s activity thread, every 2 s) what the pipelines did since the last call – None when
/// nothing did and nothing waits or is being built.
pub fn activity_line() -> Option<String> {
    static LAST: Mutex<Option<Stats>> = Mutex::new(None);
    let now = stats();
    let last = LAST.lock().unwrap().replace(now).unwrap_or_default();
    activity_text(&last, &now)
}

fn activity_text(last: &Stats, now: &Stats) -> Option<String> {
    let d = |a: usize, b: usize| a.saturating_sub(b);
    let (binds, skipped, built, failed) = (d(now.late_binds, last.late_binds), d(now.skipped, last.skipped), d(now.built, last.built), d(now.failed, last.failed));
    let late = d(now.went_late, last.went_late) + d(now.went_late_big, last.went_late_big);
    if binds + skipped + built + failed + late == 0 && now.queued.iter().all(|&n| n == 0) && now.building.iter().all(|&n| n == 0) {
        return None;
    }
    let [qw, qb, qa] = now.queued;
    let [bh, bw, bb, ba] = now.building;
    Some(format!(
        "pipelines (2 s): {binds} late binds, {skipped} skipped (pipeline not built), {built} built, {failed} failed; queued {qw} + {qb} big + {qa} ahead; building {bw} + {bb} big + {bh} on binding threads + {ba} ahead, {} in the driver; so far {} built, {} failed, {} programs refused, {} + {} big late, {} skipped",
        now.in_driver, now.built, now.failed, now.refused, now.went_late, now.went_late_big, now.skipped
    ))
}

/// (diagnostic `XCL_WATCH_WAITS`, the 30-s snapshot) – the prefix "pipelines: N built, N failed"
/// as before, every field as before; then the 8 programs skipped most of every one (PP3: `(most:
/// …)` names the first 32 programs only).
pub fn probe_line() -> String {
    let sized = [SIZED.load(Ordering::Relaxed), ESTIMATED.load(Ordering::Relaxed)];
    probe_text(&stats(), built::state(), sized, frozen_ms() / 1000, &most_skipped(4), &skipped_most())
}

/// The `[waits]` pipelines line (`probe_line`) of `s`, the ledger's (keys, trusted), the pipelines
/// sized from the translation cache and estimated, the seconds the process stood still, the first 32
/// named programs skipped most (`most4`) and the 8 programs skipped most of every one (`most`).
fn probe_text(s: &Stats, (keys, trusted): (usize, bool), [sized, estimated]: [usize; 2], frozen_s: u64, most4: &str, most: &str) -> String {
    format!(
        "pipelines: {} built, {} failed; {} programs refused, {} + {} big late ({} late binds), {} skipped (most: {}); queued {} + {} big + {} ahead, building {} + {} big + {} binding + {} ahead, {} in the driver (at most {} at once); sized from the translation cache {}, estimated {}; ledger {keys} keys{}; the process stood still {} s so far; skipped most of every program: {}",
        s.built,
        s.failed,
        s.refused,
        s.went_late,
        s.went_late_big,
        s.late_binds,
        s.skipped,
        most4,
        s.queued[0],
        s.queued[1],
        s.queued[2],
        s.building[1],
        s.building[2],
        s.building[0],
        s.building[3],
        s.in_driver,
        s.in_driver_most,
        sized,
        estimated,
        if trusted { "" } else { " (not trusted)" },
        frozen_s,
        most
    )
}

/// What the queue line (`queue_line`) counts, at one look.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct QueueStats {
    /// the workers' queue: `[tier][compute]` (`Workers::depths`)
    tiers: [[usize; 2]; 3],
    /// DXC's compiles running now, and done so far (`dxc::compile_counts`: cache misses)
    dxc: (usize, usize),
    /// big compiles' waits for commit: [big lane, other pipeline threads] × (begun, ms, waiting
    /// now) (`real::commit_waits`)
    commit: [[u64; 3]; 2],
    /// first uses of pipelines built in this run so far (MP4, `FIRST`)
    first_uses: usize,
}

fn queue_stats() -> QueueStats {
    QueueStats {
        tiers: WORKERS.get().map_or([[0; 2]; 3], Workers::depths),
        dxc: crate::gpu::recomp::dxc::compile_counts(),
        commit: super::real::commit_waits(),
        first_uses: FIRST.n.load(Ordering::Relaxed),
    }
}

/// (`host`'s activity thread, right after the 2-s pipelines line and only when that is said – so
/// its deltas are since the last line said) the workers' queue by tier and kind, DXC's compiles,
/// big compiles' waits for commit, first uses, the programs skipped most (`queue_text`).
pub fn queue_line() -> String {
    static LAST: Mutex<Option<QueueStats>> = Mutex::new(None);
    let now = queue_stats();
    let last = LAST.lock().unwrap_or_else(PoisonError::into_inner).replace(now).unwrap_or_default();
    queue_text(&last, &now, &skipped_most())
}

/// "pipeline queue (2 s): workers' queue 3 known + 12 translated + 240 cold (230 graphics, 25
/// compute); DXC compiles 1 running, 2 done (310 so far); big compiles waited for commit 0 ms on
/// the big lane (0 begun, 0 waiting now) and 1800 ms on the workers (1 begun, 1 waiting now), 31
/// s so far; 4 first used with their built pipeline (688 so far); skipped most of every program:
/// …" – the queue as it is now, the rest since `last` (and so far), `most` the programs skipped
/// most.
fn queue_text(last: &QueueStats, now: &QueueStats, most: &str) -> String {
    let d = |a: u64, b: u64| a.saturating_sub(b);
    let [k, t, c] = now.tiers.map(|n| n[0] + n[1]);
    let (g, u) = (now.tiers.iter().map(|n| n[0]).sum::<usize>(), now.tiers.iter().map(|n| n[1]).sum::<usize>());
    let [big, other] = now.commit;
    let [lb, lo] = last.commit;
    let all_ms = big[1] + other[1];
    format!(
        "pipeline queue (2 s): workers' queue {k} known + {t} translated + {c} cold ({g} graphics, {u} compute); DXC compiles {} running, {} done ({} so far); big compiles waited for commit {} ms on the big lane ({} begun, {} waiting now) and {} ms on the workers ({} begun, {} waiting now), {} s so far; {} first used with their built pipeline ({} so far); skipped most of every program: {most}",
        now.dxc.0,
        now.dxc.1.saturating_sub(last.dxc.1),
        now.dxc.1,
        d(big[1], lb[1]),
        d(big[0], lb[0]),
        big[2],
        d(other[1], lo[1]),
        d(other[0], lo[0]),
        other[2],
        all_ms / 1000,
        now.first_uses.saturating_sub(last.first_uses),
        now.first_uses
    )
}

/// (`real::end_title`, and when the title's entry point returns) "pipelines at the end: 689 built,
/// 12 failed, 20307 skipped (pipeline not built); skipped most of every program: …" – the counts
/// (atomics) and the skips' table (`SkipTable::text`: a copy, sorted and formatted on the heap).
pub fn end_line() -> String {
    end_text(report_counts(), &skipped_most())
}

/// The end line (`end_line`) of `report_counts`' counts and the programs skipped most (`most`).
fn end_text(counts: [usize; 6], most: &str) -> String {
    let [built, failed, _, _, _, skipped] = counts;
    format!("pipelines at the end: {built} built, {failed} failed, {skipped} skipped (pipeline not built); skipped most of every program: {most}")
}

/// A first use of a pipeline built in this run, as `note_first_use` records it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FirstUse {
    hash: u64,
    standin: usize,
    kind: u8,
    dxil: u32,
    estimated: bool,
    /// where it was built (`LANE_*`)
    lane: u8,
    driver_ms: u32,
    /// ms of the log's clock: when it was built, when used
    built_ms: u64,
    at_ms: u64,
    /// the presents so far then (`present::counters`: the frames shown)
    presents: u64,
}

/// A place of `FirstUses`: written with atomics by the binding thread that claimed it, then `ready`.
struct Slot {
    ready: AtomicBool,
    hash: AtomicU64,
    standin: AtomicUsize,
    /// kind | lane << 8 | estimated << 16 | dxil << 32
    what: AtomicU64,
    driver_ms: AtomicU32,
    built_ms: AtomicU64,
    at_ms: AtomicU64,
    presents: AtomicU64,
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            ready: AtomicBool::new(false),
            hash: AtomicU64::new(0),
            standin: AtomicUsize::new(0),
            what: AtomicU64::new(0),
            driver_ms: AtomicU32::new(0),
            built_ms: AtomicU64::new(0),
            at_ms: AtomicU64::new(0),
            presents: AtomicU64::new(0),
        }
    }

    fn get(&self) -> FirstUse {
        let w = self.what.load(Ordering::Relaxed);
        FirstUse {
            hash: self.hash.load(Ordering::Relaxed),
            standin: self.standin.load(Ordering::Relaxed),
            kind: w as u8,
            lane: (w >> 8) as u8,
            estimated: (w >> 16) & 1 != 0,
            dxil: (w >> 32) as u32,
            driver_ms: self.driver_ms.load(Ordering::Relaxed),
            built_ms: self.built_ms.load(Ordering::Relaxed),
            at_ms: self.at_ms.load(Ordering::Relaxed),
            presents: self.presents.load(Ordering::Relaxed),
        }
    }
}

/// The first uses of pipelines built in this run (MP4): the first `N` each in a place of its own,
/// the others counted only – what a memory sampler's look is set against (does a pipeline's
/// memory come with its build, or with its first run?). A use is told when a bind is first given
/// the real pipeline (`note_built_use`): in the frame whose submit runs it – a frame of run 66's
/// world took ~2.9 s, so the use may come that much before the GPU's – with no lock on the binding
/// thread (a submit-time record would need one on every list, and every resolve to know its list).
struct FirstUses<const N: usize> {
    /// first uses so far (those past `N` counted only)
    n: AtomicUsize,
    slots: [Slot; N],
    /// (`lines`) places read so far, and whether the line of those past `N` was said
    read: Mutex<(usize, bool)>,
}

impl<const N: usize> FirstUses<N> {
    const fn new() -> Self {
        FirstUses { n: AtomicUsize::new(0), slots: [const { Slot::new() }; N], read: Mutex::new((0, false)) }
    }

    /// `u` in the next place (past `N`: counted only) – written, then made ready.
    fn note(&self, u: &FirstUse) {
        let i = self.n.fetch_add(1, Ordering::AcqRel);
        let Some(s) = self.slots.get(i) else { return };
        s.hash.store(u.hash, Ordering::Relaxed);
        s.standin.store(u.standin, Ordering::Relaxed);
        s.what.store(u.kind as u64 | (u.lane as u64) << 8 | (u.estimated as u64) << 16 | (u.dxil as u64) << 32, Ordering::Relaxed);
        s.driver_ms.store(u.driver_ms, Ordering::Relaxed);
        s.built_ms.store(u.built_ms, Ordering::Relaxed);
        s.at_ms.store(u.at_ms, Ordering::Relaxed);
        s.presents.store(u.presents, Ordering::Relaxed);
        s.ready.store(true, Ordering::Release);
    }

    /// The lines of the first uses not read yet, in their order – up to the first place claimed
    /// and not ready yet (the next call goes on from there) – and, once all `N` are read, the one
    /// that says those past them are counted only (when there are such).
    fn lines(&self) -> Vec<String> {
        let mut r = self.read.lock().unwrap_or_else(PoisonError::into_inner);
        let n = self.n.load(Ordering::Acquire);
        let mut out = Vec::new();
        while r.0 < n.min(N) {
            let s = &self.slots[r.0];
            if !s.ready.load(Ordering::Acquire) {
                break;
            }
            r.0 += 1;
            out.push(first_use_line(&s.get(), r.0));
        }
        if n > N && r.0 == N && !r.1 {
            r.1 = true;
            out.push(format!("[pso] first uses of built pipelines past the first {N} are counted only (the pipeline queue line)"));
        }
        out
    }

    /// (tests) the uses in the places so far, ready or not
    #[cfg(test)]
    fn recorded(&self) -> Vec<FirstUse> {
        self.slots[..self.n.load(Ordering::Acquire).min(N)].iter().map(Slot::get).collect()
    }
}

/// "[pso] first use of 8cfa1517f0f10047 (CS, 227 KB of DXIL) with its built pipeline at 152.371 s
/// (2321 presents so far): 2004 ms after its build (on a worker, 12 ms in the driver; #602)"
fn first_use_line(u: &FirstUse, n: usize) -> String {
    format!(
        "[pso] first use of {} with its built pipeline at {:.3} s ({} presents so far): {} ms after its build ({}, {} ms in the driver; #{n})",
        name_of(u.hash, u.standin, u.kind, u.dxil, u.estimated),
        u.at_ms as f64 / 1000.0,
        u.presents,
        u.at_ms.saturating_sub(u.built_ms),
        where_of(u.lane),
        u.driver_ms
    )
}

/// This process's first uses (`FirstUses`): 1024 places – run 66 built 689 pipelines –, 64 KiB.
static FIRST: FirstUses<1024> = FirstUses::new();

#[cfg(test)]
thread_local! {
    /// (tests) the stand-ins whose first use this thread told (`note_first_use`)
    static FIRST_MINE: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// `p` was given to a bind built, the first time (`Pending::note_built_use`): recorded in `FIRST`
/// with atomics (a binding thread of the title's).
fn note_first_use(p: &Pending) {
    FIRST.note(&FirstUse {
        hash: p.prog.hash,
        standin: p.standin,
        kind: p.prog.kind,
        dxil: p.dxil.load(Ordering::Relaxed),
        estimated: p.estimated.load(Ordering::Relaxed),
        lane: p.lane.load(Ordering::Acquire),
        driver_ms: p.driver_ms.load(Ordering::Relaxed),
        built_ms: p.built_ms.load(Ordering::Relaxed),
        at_ms: now_ms(),
        presents: super::present::counters().0,
    });
    #[cfg(test)]
    FIRST_MINE.with(|m| m.borrow_mut().push(p.standin));
}

/// (`host`'s activity thread, every 2 s, after the pipelines lines) the first uses of built
/// pipelines since the last call, a line each (1024 at most a process, then one that says the rest
/// are counted only).
pub fn first_use_lines() -> Vec<String> {
    FIRST.lines()
}

/// (report.json, D's call: atomics only – the report is also written in the crash filter)
/// built, failed, programs refused, went late (small + big), late binds, skipped
pub fn report_counts() -> [usize; 6] {
    [
        BUILT.load(Ordering::Relaxed),
        FAILED.load(Ordering::Relaxed),
        REFUSED_PROGRAMS.load(Ordering::Relaxed),
        WENT_LATE.load(Ordering::Relaxed) + WENT_LATE_BIG.load(Ordering::Relaxed),
        LATE_BINDS.load(Ordering::Relaxed),
        SKIPPED.load(Ordering::Relaxed),
    ]
}

/// The big lane, the ledger, the lines. Fake stand-ins 0x7E57_A1xx – 0x7E57_AFxx (a block of 0x100
/// a test; `real`'s refusal tests have 0x7E57_A0xx), keys 0x5EED_Axxx. A job that could outlive
/// its stand-in returns 0 (no Release of a fake pointer), and a stand-in is released only once it
/// is not pending.
#[cfg(test)]
pub(crate) mod lane_tests {
    use super::*;

    /// tests that use the big lane or the global ledger: one at a time (they read the big lane's
    /// depths and reset the ledger)
    static LANES: Mutex<()> = Mutex::new(());

    /// (lane tests, and any other test of the big lane or the ledger) `LANES`, held while the test
    /// runs – None, with a SKIPPED line, when this run's switches leave the big lane out or change it
    pub(crate) fn lanes() -> Option<std::sync::MutexGuard<'static, ()>> {
        if big_threads() == 0 || !wait_big().is_zero() || !lazy() || !built::enabled() {
            crate::gpu::recomp::runner::skip_config("the big lane is off or changed (XCL_PSO_BIG_THREADS, XCL_PSO_WAIT_BIG_MS, XCL_LAZY_PSO, XCL_PSO_BUILT_LEDGER)");
            return None;
        }
        // (a failed lane test does not fail every later one)
        Some(LANES.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    /// `built::reset_for_test` when dropped – also when an assertion unwinds
    struct Fresh;

    impl Drop for Fresh {
        fn drop(&mut self) {
            built::reset_for_test();
        }
    }

    /// A gate jobs wait at; opened when dropped – also when an assertion unwinds.
    struct Gate(Arc<(Mutex<bool>, Condvar)>);

    impl Gate {
        fn new() -> Gate {
            Gate(Arc::new((Mutex::new(false), Condvar::new())))
        }

        /// waits until the gate is open, `limit` at most
        fn waiter(&self, limit: Duration) -> impl Fn() + Send + 'static {
            let g = self.0.clone();
            move || {
                let (open, cv) = &*g;
                let o = open.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = cv.wait_timeout_while(o, limit, |o| !*o);
            }
        }

        fn open(&self) {
            let (open, cv) = &*self.0;
            *open.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = true;
            cv.notify_all();
        }
    }

    impl Drop for Gate {
        fn drop(&mut self) {
            self.open();
        }
    }

    /// `cond` within `limit`, looked at every 5 ms
    fn poll(limit: Duration, cond: impl Fn() -> bool) -> bool {
        let start = Instant::now();
        loop {
            if cond() {
                return true;
            }
            if start.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// a big compute program of 1 MiB of DXIL
    fn big_prog(hash: u64, key: u64) -> Program {
        Program { hash, kind: b'C', dxil: 1 << 20, estimated: false, key, ..Default::default() }
    }

    /// the name of the thread a job runs on
    fn this_thread() -> String {
        std::thread::current().name().unwrap_or("").to_string()
    }

    /// one of the `xcl-pso-k` workers
    fn is_worker(name: &str) -> bool {
        name.starts_with("xcl-pso-") && !name.contains("-big-") && !name.contains("-pre-")
    }

    fn state(compute: bool, built: bool, done: bool, late: bool) -> Option<StandinState> {
        Some(StandinState { compute, built, done, late })
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// A big compute pipeline no run built is sent to the big lane and not waited for: the bind
    /// goes on with its stand-in at once, a thread of the big lane builds it, and the ledger knows
    /// it once built (run 64: thread 460 sat 434 s in such a build at its bind).
    #[test]
    fn a_big_pipeline_no_run_built_is_not_waited_for_and_comes_from_the_big_lane() {
        let Some(_lanes) = lanes() else { return };
        let _fresh = Fresh;
        let (s, k) = (0x7E57_A101usize, 0x5EED_A101u64);
        let gate = Gate::new();
        let wait = gate.waiter(ms(3000));
        let (tx, rx) = mpsc::channel();
        let job: Job = Box::new(move || {
            let _ = tx.send(this_thread());
            wait();
            0x5252
        });
        submit_program(s, true, job, true, k, big_prog(0x7E57_A1A1, k));
        let t = Instant::now();
        assert_eq!(resolve_wait_for(s, None), s, "not waited for: the stand-in");
        assert!(t.elapsed() < ms(100), "waited {:?}", t.elapsed());
        assert_eq!(standin_state(s), state(true, false, false, true), "late, not built");
        assert!(!built::known(k));
        let on = rx.recv_timeout(ms(2000)).expect("its build started");
        assert!(on.starts_with("xcl-pso-big-"), "built on {on}");
        gate.open();
        assert!(poll(ms(5000), || !is_pending(s)), "built");
        assert_eq!(resolve_wait_for(s, None), 0x5252);
        assert!(standin_state(s).is_some_and(|st| st.built) && built::known(k), "the ledger knows it once built");
        let _ = released(s);
    }

    /// Big pipelines no run built hold the big lane's threads; a small one bound meanwhile is
    /// built by the workers within its budget.
    #[test]
    fn small_pipelines_are_not_held_up_behind_big_ones() {
        let Some(_lanes) = lanes() else { return };
        let n = crate::gpu::recomp::dxc::compile_threads() + 1;
        let gate = Gate::new();
        let big: Vec<usize> = (0..n).map(|i| 0x7E57_A201 + i).collect();
        for (i, &s) in big.iter().enumerate() {
            let wait = gate.waiter(ms(5000));
            let k = 0x5EED_A201 + i as u64;
            submit_program(
                s,
                true,
                Box::new(move || {
                    wait();
                    0
                }),
                false,
                k,
                big_prog(0x7E57_A2A1 + i as u64, k),
            );
        }
        assert!(poll(ms(2000), || stats().building[Builder::Big as usize] == big_threads()), "the big lane's threads all build: {:?}", stats());
        assert_eq!(stats().queued[1], n - big_threads(), "the others wait on the big lane");
        let s0 = 0x7E57_A2F0usize;
        submit(s0, true, Box::new(|| 0x6262));
        let t = Instant::now();
        // (a wait with a limit: the frame cap – XCL_PSO_WAIT_FRAME_MS, 2000 ms by default – cuts it
        // to what this thread's frame has left)
        assert_eq!(resolve_wait_for(s0, Some(ms(3000))), 0x6262, "a small one is built by the workers meanwhile");
        assert!(t.elapsed() < ms(3000));
        gate.open();
        assert!(poll(ms(10_000), || big.iter().all(|&s| !is_pending(s))), "the big ones are built once the gate opens");
        assert_eq!(stats().queued[1], 0);
        for s in big.into_iter().chain([s0]) {
            let _ = released(s);
        }
    }

    /// A big pipeline a run built (the ledger) is sent where small ones go and waited for – a
    /// D3DMetal cache hit; one an earlier run only bound (`used`) goes to the big lane.
    #[test]
    fn a_big_pipeline_a_run_built_is_waited_for_and_one_only_bound_is_not() {
        let Some(_lanes) = lanes() else { return };
        let _fresh = Fresh;
        let (s1, k1, s2, k2) = (0x7E57_A301usize, 0x5EED_A301u64, 0x7E57_A302usize, 0x5EED_A302u64);
        built::earlier_run_built(k1);
        let (tx1, rx1) = mpsc::channel();
        let job1: Job = Box::new(move || {
            std::thread::sleep(ms(50));
            let _ = tx1.send(this_thread());
            0x5353
        });
        submit_program(s1, true, job1, true, k1, big_prog(0x7E57_A3A1, k1));
        assert_eq!(resolve_wait_for(s1, Some(ms(2000))), 0x5353, "a run built it: waited for");
        let on = rx1.recv_timeout(ms(1000)).expect("built");
        assert!(is_worker(&on), "built on {on}");
        assert!(state_for_test(s1).is_some_and(|st| st.2), "sent where small ones go because the ledger knew it");
        used::earlier_run_used(k2);
        let gate = Gate::new();
        let wait = gate.waiter(ms(5000));
        let (tx2, rx2) = mpsc::channel();
        let job2: Job = Box::new(move || {
            let _ = tx2.send(this_thread());
            wait();
            0
        });
        submit_program(s2, true, job2, true, k2, big_prog(0x7E57_A3A2, k2));
        let t = Instant::now();
        assert_eq!(resolve_wait_for(s2, Some(ms(2000))), s2, "a run only bound it: not waited for");
        assert!(t.elapsed() < ms(100), "waited {:?}", t.elapsed());
        let on = rx2.recv_timeout(ms(2000)).expect("its build started");
        assert!(on.starts_with("xcl-pso-big-"), "built on {on}");
        gate.open();
        assert!(poll(ms(5000), || !is_pending(s1) && !is_pending(s2)));
        let _ = released(s1);
        let _ = released(s2);
    }

    /// What a bind sees of a stand-in (`standin_state`): not built while building or late, done
    /// and not built once failed or refused, built once built – `late` stays as it was set and
    /// `done` tells it is over; nothing for a pipeline that is no stand-in.
    #[test]
    fn unbuilt_is_true_for_building_late_failed_and_refused_stand_ins_only() {
        let Some(_lanes) = lanes() else { return };
        let _fresh = Fresh;
        // lazy, never resolved
        let idle = 0x7E57_A401usize;
        submit_lazy(idle, true, Box::new(|| 0), 0);
        assert_eq!(standin_state(idle), state(true, false, false, false));
        // failed: built here, with no pipeline
        let (failed, kf) = (0x7E57_A402usize, 0x5EED_A402u64);
        submit_program(failed, true, Box::new(|| 0), true, kf, Program { hash: 0x7E57_A4A2, kind: b'C', dxil: 4 << 10, estimated: false, key: kf, ..Default::default() });
        assert_eq!(resolve_wait_for(failed, None), failed);
        assert_eq!(standin_state(failed), state(true, false, true, false), "failed: over, not built");
        assert!(!is_pending(failed) && !built::known(kf));
        // built
        let built_s = 0x7E57_A403usize;
        submit(built_s, true, Box::new(|| 0x5454));
        assert_eq!(resolve_wait_for(built_s, None), 0x5454);
        assert_eq!(standin_state(built_s), state(true, true, true, false));
        // refused
        let refused = 0x7E57_A404usize;
        submit_refused(refused, true, 0, Program { hash: 0x7E57_A4A4, kind: b'C', dxil: 30 << 20, estimated: false, key: 0x5EED_A404, ..Default::default() });
        assert_eq!(standin_state(refused), state(true, false, true, false), "refused: over, not built");
        assert!(!is_pending(refused) && state_for_test(refused).is_some_and(|st| st.3));
        // no stand-in
        assert_eq!(standin_state(0x7E57_A4FF), None);
        // late: big and no run built it, its build held at a gate
        let (late, kl) = (0x7E57_A405usize, 0x5EED_A405u64);
        let gate = Gate::new();
        let wait = gate.waiter(ms(5000));
        let job: Job = Box::new(move || {
            wait();
            0x5455
        });
        submit_program(late, true, job, true, kl, big_prog(0x7E57_A4A5, kl));
        assert_eq!(resolve_wait_for(late, None), late);
        assert_eq!(standin_state(late), state(true, false, false, true), "late: not built");
        gate.open();
        assert!(poll(ms(5000), || !is_pending(late)));
        assert_eq!(standin_state(late), state(true, true, true, true), "built: over, `late` as it was");
        // late as after a wait past its budget
        make_late_for_test(idle);
        assert_eq!(standin_state(idle), state(true, false, false, true));
        for s in [idle, failed, built_s, refused, late] {
            let _ = released(s);
        }
    }

    /// A refused stand-in's entry is done at once: never sent, never waited for, counted as failed.
    #[test]
    fn a_refused_stand_in_is_never_queued_nor_waited_for() {
        let s = 0x7E57_A501usize;
        let before = counts().1;
        submit_refused(s, true, 0, Program { hash: 0x7E57_A5A1, kind: b'C', dxil: 30 << 20, estimated: false, key: 0x5EED_A501, ..Default::default() });
        assert!(!is_pending(s), "done at once");
        let t = Instant::now();
        assert_eq!(resolve_wait_for(s, Some(ms(200))), s);
        assert!(t.elapsed() < ms(50), "not waited for ({:?})", t.elapsed());
        assert_eq!(resolve(s), s);
        assert_eq!(state_for_test(s), Some((LANE_NONE, false, false, true)), "never sent, refused");
        assert!(counts().1 > before, "counted as failed");
        let _ = released(s);
    }

    /// The threads that build ahead take a small pipeline an earlier run used, not a big one no
    /// run built: that one waits for its first bind (the big lane).
    #[test]
    fn preload_leaves_big_pipelines_no_run_built_to_the_big_lane() {
        let Some(_lanes) = lanes() else { return };
        if !preload_on() {
            return crate::gpu::recomp::runner::skip_config("XCL_PSO_PRELOAD=0");
        }
        let _fresh = Fresh;
        let (sa, ka, sb, kb) = (0x7E57_A601usize, 0x5EED_A601u64, 0x7E57_A602usize, 0x5EED_A602u64);
        used::earlier_run_used(ka);
        used::earlier_run_used(kb);
        let (a, b) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (a2, b2) = (a.clone(), b.clone());
        let job_a: Job = Box::new(move || {
            a2.store(true, Ordering::Release);
            0x5656
        });
        submit_program(sa, true, job_a, true, ka, Program { hash: 0x7E57_A6A1, kind: b'C', dxil: 16 << 10, estimated: false, key: ka, ..Default::default() });
        let job_b: Job = Box::new(move || {
            b2.store(true, Ordering::Release);
            0
        });
        submit_program(sb, true, job_b, true, kb, big_prog(0x7E57_A6A2, kb));
        assert!(poll(ms(10_000), || a.load(Ordering::Acquire)), "the small one is built ahead");
        std::thread::sleep(ms(1000));
        assert!(!b.load(Ordering::Acquire), "a big one no run built is left to its first bind");
        assert!(is_pending(sb));
        assert_eq!(state_for_test(sb).map(|st| st.0), Some(LANE_NONE));
        assert!(poll(ms(5000), || !is_pending(sa)));
        assert_eq!(resolve(sa), 0x5656);
        let _ = released(sa);
        // (never queued: its job goes with the entry, never run)
        let _ = released(sb);
    }

    /// A big pipeline released while it waits on the big lane is passed over, not compiled.
    #[test]
    fn a_released_big_pipeline_is_not_compiled_for_nobody() {
        let Some(_lanes) = lanes() else { return };
        let n = big_threads();
        let gate = Gate::new();
        let held: Vec<usize> = (0..n).map(|i| 0x7E57_A701 + i).collect();
        for (i, &s) in held.iter().enumerate() {
            let wait = gate.waiter(ms(5000));
            let k = 0x5EED_A701 + i as u64;
            submit_program(
                s,
                true,
                Box::new(move || {
                    wait();
                    0
                }),
                false,
                k,
                big_prog(0x7E57_A7A1 + i as u64, k),
            );
        }
        assert!(poll(ms(2000), || stats().building[Builder::Big as usize] == n), "the big lane's threads all build: {:?}", stats());
        let c = Arc::new(AtomicBool::new(false));
        let c2 = c.clone();
        let s3 = 0x7E57_A7F0usize;
        let job: Job = Box::new(move || {
            c2.store(true, Ordering::Release);
            0
        });
        submit_program(s3, true, job, false, 0x5EED_A7F0, big_prog(0x7E57_A7F0, 0x5EED_A7F0));
        assert_eq!(stats().queued[1], 1, "waiting on the big lane");
        assert_eq!(released(s3), 0);
        gate.open();
        // drained: nothing built or waiting there on two looks 50 ms apart
        let drained = || {
            let s = stats();
            s.building[Builder::Big as usize] == 0 && s.queued[1] == 0
        };
        assert!(poll(ms(5000), || drained() && {
            std::thread::sleep(ms(50));
            drained()
        }));
        assert!(!c.load(Ordering::Acquire), "a released one is not built");
        for s in held {
            let _ = released(s);
        }
    }

    /// A clone of a program the big lane builds waits for that build, then goes to the workers
    /// (D3DMetal has it by then).
    #[test]
    fn clones_of_a_big_program_wait_for_its_first_build_then_go_to_the_workers() {
        let Some(_lanes) = lanes() else { return };
        if big_threads() < 2 {
            return crate::gpu::recomp::runner::skip_config("the big lane has one thread (XCL_PSO_BIG_THREADS=1)");
        }
        let _fresh = Fresh;
        let (s1, s2, k) = (0x7E57_A801usize, 0x7E57_A802usize, 0x5EED_A801u64);
        let gate = Gate::new();
        let wait = gate.waiter(ms(5000));
        let (started_tx, started_rx) = mpsc::channel();
        let job1: Job = Box::new(move || {
            let _ = started_tx.send(());
            wait();
            0x5858
        });
        submit_program(s1, true, job1, false, k, big_prog(0x7E57_A8A1, k));
        started_rx.recv_timeout(ms(2000)).expect("the first build started");
        let (tx, rx) = mpsc::channel();
        let job2: Job = Box::new(move || {
            let _ = tx.send(this_thread());
            0x5859
        });
        submit_program(s2, true, job2, false, k, big_prog(0x7E57_A8A1, k));
        assert!(rx.recv_timeout(ms(300)).is_err(), "a clone waits for the first build");
        assert_eq!(stats().queued[1], 1, "parked on the big lane");
        gate.open();
        assert!(poll(ms(5000), || !is_pending(s1) && !is_pending(s2)));
        let on = rx.recv_timeout(ms(1000)).expect("the clone was built");
        assert!(is_worker(&on), "the clone went to the workers: {on}");
        let _ = released(s1);
        let _ = released(s2);
    }

    /// A big pipeline sent where small ones go because the ledger knew it is judged by its driver
    /// time with the process's freezes counted out: three slow ones end the ledger's trust (only
    /// this run's builds count then); one sent as a small one (estimated) is never judged.
    #[test]
    fn a_big_pipeline_the_ledger_knew_is_judged_by_its_driver_time_and_three_misses_end_the_trust() {
        // a freeze is not driver time
        assert!(driver_time(ms(5000), 4_990) < MISS_SLOW);
        assert!(driver_time(ms(5000), 0) >= MISS_SLOW);
        let Some(_lanes) = lanes() else { return };
        let _fresh = Fresh;
        built::reset_for_test();
        let ks = [0x5EED_A901u64, 0x5EED_A902, 0x5EED_A903, 0x5EED_A904];
        for k in ks {
            built::earlier_run_built(k);
        }
        let mut done = Vec::new();
        for i in 0..3 {
            let s = 0x7E57_A901 + i;
            let real = 0x59a1 + i;
            let job: Job = Box::new(move || {
                note_driver_time(&DriverClock::ago(ms(3000)));
                real
            });
            submit_program(s, true, job, false, ks[i], big_prog(0x7E57_A9A1 + i as u64, ks[i]));
            assert_eq!(resolve_wait_for(s, Some(ms(2000))), real, "a run built it: waited for");
            done.push(s);
        }
        assert_eq!(built::misses(), 3, "three slow driver compiles of pipelines a run built");
        assert!(!built::known(ks[3]), "not trusted: what an earlier run built no longer counts");
        assert!(built::known(ks[0]) && built::known(ks[2]), "this run's builds still do");
        // sent as a small one (an estimate); found big by its translation, and built meanwhile as
        // a clone: not judged
        built::reset_for_test();
        let (s5, k5) = (0x7E57_A905usize, 0x5EED_A905u64);
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let job: Job = Box::new(move || {
            let _ = go_rx.recv_timeout(ms(5000));
            note_dxil(1 << 20);
            note_driver_time(&DriverClock::ago(ms(5000)));
            0x59a5
        });
        submit_program(s5, true, job, false, k5, Program { hash: 0x7E57_A9A5, kind: b'C', dxil: 16 << 10, estimated: true, key: k5, ..Default::default() });
        built::note(k5);
        go_tx.send(()).unwrap();
        // (cut by the frame cap – XCL_PSO_WAIT_FRAME_MS, 2000 ms by default – to what this thread's
        // frame has left after the three waits above)
        assert_eq!(resolve_wait_for(s5, Some(ms(5000))), 0x59a5);
        assert_eq!(built::misses(), 0, "sent as a small one: not judged");
        for s in done.into_iter().chain([s5]) {
            let _ = released(s);
        }
    }

    /// The ledger's file: whole keys a line, a cut last line ended before the next key, and a
    /// ledger not trusted starts again from this run's builds (the old file kept as `.stale`).
    #[test]
    fn the_ledger_keeps_whole_keys_a_line_and_starts_again_when_not_trusted() {
        let keys = built::parse("56c0cd3b82a00c6e\n56c0cd3b\nzz\n0000000000000000\n00000000000000ff\n56c0cd3b82a00c6e00000000000000ff\n");
        assert_eq!(keys, HashSet::from([0x56c0cd3b82a00c6e, 0xff]));
        let dir = std::env::temp_dir().join(format!("xcl-built-ledger-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = dir.join("built-pipelines-test.txt");
        let one = built::Ledger::open_in(Some(&p), HashSet::from([0xabc]));
        assert!(one.known(0xabc) && !one.known(1));
        one.note(1);
        one.note(2);
        one.note(1);
        drop(one);
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "0000000000000001\n0000000000000002\n");
        // a run ended in a write: a cut last line
        let mut f = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        std::io::Write::write_all(&mut f, b"00000000000000").unwrap();
        drop(f);
        let two = built::Ledger::open_in(Some(&p), HashSet::new());
        assert!(two.known(1) && two.known(2));
        assert_eq!(two.len(), 2);
        two.note(3);
        {
            let three = built::Ledger::open_in(Some(&p), HashSet::new());
            assert!(three.known(3), "a key after a cut line is a line of its own");
        }
        for _ in 0..built::MISS_LIMIT {
            two.missed("56c0cd3b82a00c6e (CS, 1024 KB of DXIL)", ms(3000));
        }
        let stale = std::fs::read_to_string(p.with_extension("txt.stale")).expect("the old file kept");
        assert_eq!(built::parse(&stale), HashSet::from([1, 2, 3]));
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "0000000000000003\n", "the file starts again from this run's builds");
        assert!(!two.known(1) && two.known(3));
        drop(two);
        let seeded = built::Ledger::open_in(None, HashSet::from([0xabc]));
        assert!(seeded.known(0xabc));
        for _ in 0..built::MISS_LIMIT {
            seeded.missed("a seeded one", ms(3000));
        }
        assert!(!seeded.known(0xabc), "a seed is not trusted either");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The ledger's file gets a key once (PP6): one the file holds already, built again, is not
    /// written again; a new one is written once; this run's set still gets every key – a rewrite
    /// when the ledger is not trusted lists the one the file had too –; a seed key built now is
    /// written (the seed is apart from the file). Keys 0x7A1E_40xx.
    #[test]
    fn the_ledger_file_gets_a_key_once_also_when_an_earlier_run_built_it() {
        let dir = std::env::temp_dir().join(format!("xcl-built-once-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("built-pipelines-test.txt");
        let read = |p: &std::path::Path| std::fs::read_to_string(p).unwrap();
        std::fs::write(&p, "000000007a1e4001\n000000007a1e4002\n").unwrap();
        let l = built::Ledger::open_in(Some(&p), HashSet::new());
        l.note(0x7A1E_4001);
        assert_eq!(read(&p), "000000007a1e4001\n000000007a1e4002\n", "a key the file holds: not written again");
        l.note(0x7A1E_4003);
        l.note(0x7A1E_4003);
        assert_eq!(read(&p), "000000007a1e4001\n000000007a1e4002\n000000007a1e4003\n", "a new key: written once");
        for _ in 0..built::MISS_LIMIT {
            l.missed("a test's big pipeline (CS, 1024 KB of DXIL)", ms(3000));
        }
        assert_eq!(built::parse(&read(&p)), HashSet::from([0x7A1E_4001, 0x7A1E_4003]), "the rewrite lists this run's builds, the one the file had too");
        assert!(l.known(0x7A1E_4001) && l.known(0x7A1E_4003) && !l.known(0x7A1E_4002));
        l.note(0x7A1E_4004);
        l.note(0x7A1E_4001);
        assert_eq!(built::parse(&read(&p)), HashSet::from([0x7A1E_4001, 0x7A1E_4003, 0x7A1E_4004]));
        assert_eq!(read(&p).lines().count(), 3, "each once after the rewrite too");
        drop(l);
        let q = dir.join("built-pipelines-seeded.txt");
        let s = built::Ledger::open_in(Some(&q), HashSet::from([0x7A1E_4005]));
        assert!(s.known(0x7A1E_4005));
        s.note(0x7A1E_4005);
        s.note(0x7A1E_4005);
        assert_eq!(read(&q), "000000007a1e4005\n", "a seed key built in this run is written, once");
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// PP2 (P3): with every worker held, two cold pipelines are sent and then two the ledger
    /// knows; the one worker let go builds the known ones first, then the cold ones – each tier in
    /// the order sent – and the pipelines lines count all four as queued until a worker takes them
    /// (XCL_PSO_TIERS=0, its own process: the four in the order sent). Stand-ins 0x7A1E_3Axx and
    /// 0x7A1E_3Bxx, keys 0x7A1E_4Axx and 0x7A1E_4Bxx.
    #[test]
    fn a_pipeline_the_ledger_knows_is_built_before_cold_ones_sent_earlier() {
        let Some(_lanes) = lanes() else { return };
        let _fresh = Fresh;
        let n = crate::gpu::recomp::dxc::compile_threads();
        let gates: Vec<Gate> = (0..n).map(|_| Gate::new()).collect();
        let held: Vec<usize> = (0..n).map(|i| 0x7A1E_3A80 + i).collect();
        let started = Arc::new(AtomicUsize::new(0));
        for (g, &s) in gates.iter().zip(&held) {
            let (wait, started) = (g.waiter(ms(10_000)), started.clone());
            submit(
                s,
                true,
                Box::new(move || {
                    started.fetch_add(1, Ordering::AcqRel);
                    wait();
                    0
                }),
            );
        }
        assert!(poll(ms(8000), || started.load(Ordering::Acquire) == n), "every worker holds one: {} of {n}", started.load(Ordering::Acquire));
        let order = Arc::new(Mutex::new(Vec::new()));
        let job = |name: &'static str| -> Job {
            let order = order.clone();
            Box::new(move || {
                order.lock().unwrap().push(name);
                0
            })
        };
        let prog = |hash: u64, key: u64| Program { hash, kind: b'C', dxil: 16 << 10, key, ..Default::default() };
        let (a1, a2, b1, b2) = (0x7A1E_3A01usize, 0x7A1E_3A02usize, 0x7A1E_3B01usize, 0x7A1E_3B02usize);
        built::earlier_run_built(0x7A1E_4B01);
        built::earlier_run_built(0x7A1E_4B02);
        // (A1 not translated when made, and its CS on no disk: cold)
        submit_program(a1, true, job("A1"), false, 0, Program { translated: Some(false), ..prog(0x7A1E_3AA1, 0x7A1E_4A01) });
        submit_program(a2, true, job("A2"), false, 0, prog(0x7A1E_3AA2, 0x7A1E_4A02));
        submit_program(b1, true, job("B1"), false, 0, prog(0x7A1E_3BA1, 0x7A1E_4B01));
        submit_program(b2, true, job("B2"), false, 0, prog(0x7A1E_3BA2, 0x7A1E_4B02));
        assert!(stats().queued[0] >= 4, "queued until a worker takes them: {:?}", stats());
        let depths = queue_stats().tiers;
        if tiers_on() {
            assert!(depths[TIER_KNOWN as usize][1] >= 2 && depths[TIER_COLD as usize][1] >= 2, "by tier and kind: {depths:?}");
        } else {
            assert!(depths[TIER_COLD as usize][1] >= 4 && depths[TIER_KNOWN as usize][1] == 0, "all cold: {depths:?}");
        }
        gates[0].open();
        assert!(poll(ms(5000), || order.lock().unwrap().len() == 4), "built by the one worker let go: {:?}", order.lock().unwrap());
        let want = if tiers_on() { ["B1", "B2", "A1", "A2"] } else { ["A1", "A2", "B1", "B2"] };
        assert_eq!(*order.lock().unwrap(), want, "XCL_PSO_TIERS on: {}", tiers_on());
        drop(gates);
        let all: Vec<usize> = held.iter().copied().chain([a1, a2, b1, b2]).collect();
        assert!(poll(ms(10_000), || all.iter().all(|&s| !is_pending(s))));
        for s in all {
            let _ = released(s);
        }
    }

    /// A build running is said every XCL_PSO_STILL_BUILDING_S by its program.
    #[test]
    fn a_build_is_said_still_building_every_30_s_by_its_program() {
        let s = Duration::from_secs;
        assert_eq!(due(ms(29_999), s(30), 0), None);
        assert_eq!(due(s(30), s(30), 0), Some(1));
        assert_eq!(due(s(59), s(30), 1), None);
        assert_eq!(due(s(95), s(30), 1), Some(3));
        let p = Pending::new(0x7E57_AB01, true, None, false, 0, Program { hash: 0x56c0cd3b82a00c6e, kind: b'C', dxil: 29_756_576, estimated: false, key: 0, ..Default::default() });
        assert_eq!(still_building_line(&p, 460, 30, Builder::Here), "[pso] still building 56c0cd3b82a00c6e (CS, 29059 KB of DXIL) on thread 460 for 30 s (the binding thread)");
        let q = Pending::new(0x7E57_AB02, true, None, false, 0, Program::default());
        assert_eq!(still_building_line(&q, 7, 60, Builder::Big), "[pso] still building stand-in 0x7e57ab02 on thread 7 for 60 s (the big lane)");
    }

    /// The programs whose work was skipped are named once each, the first 32 only.
    #[test]
    fn skipped_programs_are_named_once_and_only_the_first_32() {
        let mut n = Named { seen: Vec::new() };
        for i in 0..40u64 {
            assert_eq!(n.first_time(0x1000 + i), (i < 32).then_some(i as usize + 1), "program {i}");
        }
        assert_eq!(n.first_time(0x1000), None, "named once");
        assert_eq!(n.seen.iter().find(|e| e.0 == 0x1000).map(|e| e.1), Some(2), "its skips counted");
    }

    /// The 2-s pipelines line: nothing when nothing happened and nothing waits or builds; its
    /// counts first, then the queues and the builds, the run's totals last.
    #[test]
    fn the_activity_line_says_nothing_when_nothing_happens_and_its_fields_first() {
        let idle = Stats { built: 10, failed: 2, refused: 1, ..Default::default() };
        assert_eq!(activity_text(&idle, &idle), None);
        let queued = Stats { queued: [0, 3, 0], ..idle };
        let l = activity_text(&idle, &queued).expect("something waits");
        assert!(l.contains("queued 0 + 3 big + 0 ahead"), "{l}");
        let busy = Stats { late_binds: 5, skipped: 7, ..idle };
        let l = activity_text(&idle, &busy).expect("binds went on without their pipelines");
        assert!(l.starts_with("pipelines (2 s): 5 late binds, 7 skipped (pipeline not built)"), "{l}");
        let head: String = l.chars().take(200).collect();
        assert!(head.contains("queued") && head.contains("building"), "{head}");
        // (whatever the numbers: a game's totals before the queues would push them out of the
        // 200 characters E's status keeps)
        let at = |field: &str| l.find(field).unwrap_or(usize::MAX);
        assert!(at("queued") < at("building") && at("building") < at("so far"), "{l}");
    }

    /// A look 0.5 s late or more is time the process stood still; a compile caught in it is
    /// judged without it.
    #[test]
    fn the_time_the_process_stood_still_is_counted_from_late_looks() {
        assert_eq!(frozen_in(ms(250)), 0);
        assert_eq!(frozen_in(ms(700)), 0);
        assert_eq!(frozen_in(ms(800)), 550);
        assert_eq!(frozen_in(ms(5_250)), 5_000);
        // an 11-ms compile caught in that freeze is a D3DMetal hit
        assert!(driver_time(ms(5_011), 5_000) < MISS_SLOW);
    }

    /// A build that panics is a failed one; its worker builds the next.
    #[test]
    fn a_panicking_build_is_a_failed_one_and_its_worker_lives_on() {
        let (s, s2) = (0x7E57_AC01usize, 0x7E57_AC02usize);
        let before = counts().1;
        // (resume_unwind: no panic hook, no noise in the output)
        submit(s, true, Box::new(|| -> usize { std::panic::resume_unwind(Box::new(())) }));
        assert_eq!(resolve_wait_for(s, Some(ms(2000))), s);
        assert!(poll(ms(2000), || !is_pending(s)), "a failed build");
        assert!(counts().1 > before, "counted as failed");
        submit(s2, true, Box::new(|| 0x6565));
        assert_eq!(resolve_wait_for(s2, Some(ms(2000))), 0x6565, "the workers live on");
        let _ = released(s);
        let _ = released(s2);
    }

    /// A pipeline sized small that its translation finds big while a bind builds it on its own
    /// thread: the binds after that do not wait for it.
    #[test]
    fn a_pipeline_found_big_by_its_translation_is_not_waited_for_by_later_binds() {
        let Some(_lanes) = lanes() else { return };
        let _fresh = Fresh;
        let (s, k) = (0x7E57_AD01usize, 0x5EED_AD01u64);
        let gate = Gate::new();
        let wait = gate.waiter(ms(3000));
        let (tx, rx) = mpsc::channel();
        let job: Job = Box::new(move || {
            note_dxil(1 << 20);
            let _ = tx.send(());
            wait();
            0x6666
        });
        submit_program(s, true, job, true, k, Program { hash: 0x7E57_ADA1, kind: b'C', dxil: 16 << 10, estimated: true, key: k, ..Default::default() });
        let binder = std::thread::spawn(move || resolve_wait_for(s, None));
        rx.recv_timeout(ms(2000)).expect("built on the binding thread");
        let t = Instant::now();
        assert_eq!(resolve_wait_for(s, None), s, "found big: not waited for");
        assert!(t.elapsed() < ms(100), "waited {:?}", t.elapsed());
        assert!(standin_state(s).is_some_and(|st| st.late && !st.done), "late");
        assert_eq!(state_for_test(s).map(|st| st.0), Some(LANE_HERE));
        gate.open();
        assert_eq!(binder.join().unwrap(), 0x6666, "the binding thread built it");
        assert_eq!(resolve_wait_for(s, None), 0x6666);
        let _ = released(s);
    }

    /// A big pipeline sent where small ones go because the ledger knew it, still waiting for a
    /// worker when the ledger stops being trusted (three misses: D3DMetal's cache was cleared), is
    /// built on the big lane – not cold on a worker (CV-M1, PB-1). Stand-ins 0x7A0C_10xx.
    #[test]
    fn a_big_pipeline_the_ledger_knew_goes_to_the_big_lane_once_the_ledger_is_not_trusted() {
        let Some(_lanes) = lanes() else { return };
        let _fresh = Fresh;
        // every worker held at a gate: the pipeline waits in their queue
        let n = crate::gpu::recomp::dxc::compile_threads();
        let gate = Gate::new();
        let waiting = Arc::new(AtomicUsize::new(0));
        let held: Vec<usize> = (0..n).map(|i| 0x7A0C_1000 + i).collect();
        for &s in &held {
            let (wait, waiting) = (gate.waiter(ms(10_000)), waiting.clone());
            submit(
                s,
                true,
                Box::new(move || {
                    waiting.fetch_add(1, Ordering::AcqRel);
                    wait();
                    waiting.fetch_sub(1, Ordering::AcqRel);
                    0
                }),
            );
        }
        assert!(poll(ms(8000), || waiting.load(Ordering::Acquire) == n), "every worker holds one: {} of {n}", waiting.load(Ordering::Acquire));
        let (s, k) = (0x7A0C_10F0usize, 0x7A0C_5EED_10F0u64);
        built::earlier_run_built(k);
        let (tx, rx) = mpsc::channel();
        let job: Job = Box::new(move || {
            let _ = tx.send(this_thread());
            0x7A0C_10F1
        });
        submit_program(s, true, job, false, k, big_prog(0x7A0C_10FA, k));
        assert_eq!(state_for_test(s).map(|st| (st.0, st.2)), Some((LANE_WORKERS, true)), "sent where small ones go: the ledger knew it");
        for _ in 0..built::MISS_LIMIT {
            built::missed("a test's big pipeline (CS, 1024 KB of DXIL)", ms(3000));
        }
        assert!(!built::known(k), "the ledger is not trusted any more");
        gate.open();
        let on = rx.recv_timeout(ms(10_000)).expect("its build started");
        assert!(on.starts_with("xcl-pso-big-"), "built on {on}: a cold compile on a worker");
        assert_eq!(state_for_test(s).map(|st| (st.0, st.2)), Some((LANE_BIG, false)), "the big lane's now");
        assert!(poll(ms(10_000), || !is_pending(s) && held.iter().all(|&h| !is_pending(h))));
        for s in held.into_iter().chain([s]) {
            let _ = released(s);
        }
    }

    /// The ledger's line counts XCL_PSO_BUILT_SEED: with a seed and no file yet (run 65 with
    /// SEED=1), a big compute pipeline of the seed is waited for like a small one – the line must
    /// not say every big one goes to the big lane (CV-M2). Its head is what run65_events.sh reads.
    #[test]
    fn the_ledger_line_counts_the_seed() {
        let name = "built-pipelines-d5dae6d8d47683a5.txt";
        let head = format!("D3D12.X: {name}: ");
        let none = built::ledger_line(name, 0, 0);
        assert_eq!(none, format!("{head}no pipeline an earlier run built yet – every big compute pipeline goes to the big lane until it is built (XCL_PSO_BUILT_LEDGER=0: no ledger)"));
        let seeded = built::ledger_line(name, 0, 426);
        assert!(seeded.starts_with(&head) && seeded.contains("XCL_PSO_BUILT_SEED's 426 count as built") && seeded.contains("waited for like a small one"), "{seeded}");
        assert!(!seeded.contains("every big compute pipeline goes to the big lane"), "{seeded}");
        assert_eq!(built::ledger_line(name, 12, 0), format!("{head}12 pipelines an earlier run built – a big compute one of them is waited for like a small one (XCL_PSO_BUILT_LEDGER=0: no ledger)"));
        let both = built::ledger_line(name, 12, 426);
        assert!(both.starts_with(&format!("{head}12 pipelines an earlier run built")) && both.contains("XCL_PSO_BUILT_SEED's 426 count as built"), "{both}");
    }

    /// A build that ends with no pipeline is named, whoever builds it – a worker, a binding thread –
    /// unless it was refused: when the title made it, or by its build (never built: no failure)
    /// (M2); a build that gives a pipeline is not. Stand-ins 0x7A0C_20xx.
    #[test]
    fn a_failed_build_is_named_and_a_refused_one_is_not() {
        let prog = |h: u64| Program { hash: h, kind: b'C', dxil: 16 << 10, estimated: false, key: 0, ..Default::default() };
        let (worker, here, refused, by_build) = (0x7A0C_2001usize, 0x7A0C_2002usize, 0x7A0C_2003usize, 0x7A0C_2004usize);
        // on a worker: sent when made
        submit_program(worker, true, Box::new(|| 0), false, 0, prog(0x7A0C_20A1));
        assert!(poll(ms(10_000), || !is_pending(worker)), "built by a worker");
        // on the binding thread: a bind with no budget builds it there
        submit_program(here, true, Box::new(|| 0), true, 0, prog(0x7A0C_20A2));
        assert_eq!(resolve_wait_for(here, None), here);
        // refused when made, and by its build
        submit_refused(refused, true, 0, prog(0x7A0C_20A3));
        let job: Job = Box::new(|| {
            note_refused(0x7A0C_20A4, "CS", "a test's refusal");
            0
        });
        submit_program(by_build, true, job, true, 0, prog(0x7A0C_20A4));
        assert_eq!(resolve_wait_for(by_build, None), by_build);
        // built (here): no failure
        let built = 0x7A0C_2005usize;
        submit_program(built, true, Box::new(|| 0x7A0C_20F5), true, 0, prog(0x7A0C_20A5));
        assert_eq!(resolve_wait_for(built, None), 0x7A0C_20F5);
        assert_eq!(failed_line_for_test(worker).as_deref(), Some("[pso] the build of 000000007a0c20a1 (CS, 16 KB of DXIL) failed (a worker)"));
        assert_eq!(failed_line_for_test(here).as_deref(), Some("[pso] the build of 000000007a0c20a2 (CS, 16 KB of DXIL) failed (the binding thread)"));
        assert_eq!(failed_line_for_test(refused), None, "refused when made: never built");
        assert_eq!(failed_line_for_test(by_build), None, "refused by its build: never built");
        assert_eq!(failed_line_for_test(built), None, "built: no failure");
        // (built: no release of the test's fake pipeline)
        for s in [worker, here, refused, by_build, built] {
            let _ = released(s);
        }
    }
}

/// `XCL_PSO_WAIT_FRAME_MS` (`frame`): stand-ins 0x7A1E_0xxx, each test's own block of 0x100 (and
/// 0x7A1E_1xxx), sent and never built while the test runs (`submit_held_for_test`: no worker held
/// up) – but two: 0x7A1E_01B1, sent at its bind (`submit_lazy`), holds a worker on its gate (under
/// 30 ms with the cap, about 300 ms without it), and 0x7A1E_0502 is built on the binding thread –,
/// in a frame of the test's own (no other test's Present moves it) – but one test's, which is the
/// title's, moved by the frame boundaries that test makes. Cap-off runs: XCL_PSO_WAIT_FRAME_MS=0,
/// its own process.
#[cfg(test)]
mod frame_tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// a small compute program not built (`n`: its hash's last part)
    fn small(n: u64) -> Program {
        Program { hash: 0x7A1E_0000 + n, kind: b'C', dxil: 16 << 10, ..Default::default() }
    }

    fn late_not_built(pso: usize) -> bool {
        standin_state(pso) == Some(StandinState { compute: true, built: false, done: false, late: true })
    }

    /// Ten pipelines whose builds do not end, bound one after another on one thread, each with a
    /// budget of 300 ms: their waits come to XCL_PSO_WAIT_FRAME_MS (2000) at most and about that –
    /// the wait that would pass it cut short, the binds after it going on at once (late) – where
    /// without the cap (XCL_PSO_WAIT_FRAME_MS=0) each waits its 300 ms. The thread's waits are
    /// published for the "no Present" line. After them a pipeline not sent yet (lazy: sent at its
    /// first bind), its build held by a worker: its bind sends it to the workers and – the frame's
    /// budget spent – goes on at once, late (without the cap: after its 300 ms). Stand-ins
    /// 0x7A1E_01xx.
    #[test]
    fn a_threads_binds_wait_for_pipelines_no_longer_than_its_frames_budget() {
        let each = ms(300);
        let s: Vec<usize> = (0..10).map(|i| 0x7A1E_0101 + i).collect();
        for (i, &x) in s.iter().enumerate() {
            submit_held_for_test(x, true, small(0x01A1 + i as u64));
        }
        frame::set_for_test(0x7A1E_0100);
        let mut took = Vec::new();
        for &x in &s {
            let t = Instant::now();
            assert_eq!(resolve_wait_for(x, Some(each)), x, "not built: its stand-in");
            took.push(t.elapsed());
        }
        let total: Duration = took.iter().sum();
        let (waited, pipelines, without, told) = frame::for_test();
        match wait_frame() {
            Some(cap) => {
                assert!(total <= cap + ms(50), "{total:?} in all: {took:?}");
                assert!(total + ms(50) >= cap && waited >= cap, "waited about the budget: {total:?} ({waited:?}): {took:?}");
                assert!(took[..5].iter().all(|&t| t + ms(5) >= each), "the first waited their budgets: {took:?}");
                assert!(took[7..].iter().all(|&t| t < ms(30)), "the last went on at once: {took:?}");
                assert!((6..=7).contains(&pipelines) && without == 10 && told, "({waited:?}, {pipelines}, {without}, {told})");
            }
            None => {
                assert!(took.iter().all(|&t| t + ms(5) >= each), "each waited its budget: {took:?}");
                assert!(pipelines == 10 && without == 10 && !told, "({waited:?}, {pipelines}, {without}, {told})");
            }
        }
        for &x in &s {
            assert!(late_not_built(x), "{x:#x}: late, not built");
        }
        // what the "no Present" line says of this thread
        let said = frame::waits_in(0x7A1E_0100, 4);
        let head = format!("thread {} waited {:.1} s for {pipelines} pipelines and went on without 10", frame::tid_for_test(), waited.as_secs_f64());
        assert_eq!(said, head, "only this thread waited in its frame");
        for &x in &s {
            let _ = released(x);
        }
        // a pipeline not sent yet, its build held by the worker that takes it (until the gate opens)
        let lazy = 0x7A1E_01B1usize;
        let (open, gate) = mpsc::channel::<()>();
        let job: Job = Box::new(move || {
            let _ = gate.recv_timeout(Duration::from_secs(5));
            0
        });
        submit_lazy(lazy, true, job, 0);
        assert_eq!(state_for_test(lazy).map(|st| st.1), Some(false), "not sent before its bind");
        let t = Instant::now();
        assert_eq!(resolve_wait_for(lazy, Some(each)), lazy, "its stand-in");
        let after = t.elapsed();
        assert_eq!(state_for_test(lazy).map(|st| (st.0, st.1)), Some((LANE_WORKERS, true)), "sent to the workers by its bind");
        assert!(late_not_built(lazy), "late, not built");
        match wait_frame() {
            Some(_) => assert!(after < ms(30), "the frame's budget spent: at once ({after:?})"),
            None => assert!(after + ms(5) >= each, "its budget waited ({after:?})"),
        }
        drop(open);
        // (its build ends with no pipeline: no fake one to release)
        let start = Instant::now();
        while is_pending(lazy) && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(ms(5));
        }
        let _ = released(lazy);
    }

    /// A thread's frame budget spent, its next bind of a pipeline not built goes on at once; after
    /// a Present it waits again – the budget is the new frame's. Stand-ins 0x7A1E_02xx.
    #[test]
    fn a_threads_frame_budget_starts_again_after_a_present() {
        let Some(cap) = wait_frame() else {
            crate::gpu::recomp::runner::skip_config("XCL_PSO_WAIT_FRAME_MS=0: no budget a frame");
            return;
        };
        let (a, b, c) = (0x7A1E_0201usize, 0x7A1E_0202usize, 0x7A1E_0203usize);
        for (i, x) in [a, b, c].into_iter().enumerate() {
            submit_held_for_test(x, true, small(0x02A1 + i as u64));
        }
        frame::set_for_test(0x7A1E_0200);
        // the whole budget in one wait
        let t = Instant::now();
        assert_eq!(resolve_wait_for(a, Some(cap + ms(500))), a);
        let first = t.elapsed();
        assert!(first + ms(5) >= cap && first <= cap + ms(50), "cut to the frame's budget: {first:?}");
        let t = Instant::now();
        assert_eq!(resolve_wait_for(b, Some(ms(300))), b);
        assert!(t.elapsed() < ms(30), "the budget spent: at once ({:?})", t.elapsed());
        assert!(frame::for_test().3, "told");
        frame::next_for_test();
        let t = Instant::now();
        assert_eq!(resolve_wait_for(c, Some(ms(300))), c);
        let again = t.elapsed();
        assert!(again + ms(5) >= ms(300), "a new frame: waited again ({again:?})");
        let (waited, pipelines, without, told) = frame::for_test();
        assert!(waited + ms(5) >= ms(300) && waited < cap && (pipelines, without, told) == (1, 1, false), "({waited:?}, {pipelines}, {without}, {told})");
        assert!([a, b, c].into_iter().all(late_not_built));
        for x in [a, b, c] {
            let _ = released(x);
        }
    }

    /// Two threads binding pipelines not built at the same time: each waits its own frame's budget –
    /// one's waits do not use up the other's. Stand-ins 0x7A1E_03xx and 0x7A1E_04xx.
    #[test]
    fn two_threads_frame_budgets_are_their_own() {
        let Some(cap) = wait_frame() else {
            crate::gpu::recomp::runner::skip_config("XCL_PSO_WAIT_FRAME_MS=0: no budget a frame");
            return;
        };
        let both = Arc::new(std::sync::Barrier::new(2));
        let binder = |base: usize| {
            let both = both.clone();
            std::thread::spawn(move || {
                let s: Vec<usize> = (1..=10).map(|i| base + i).collect();
                for &x in &s {
                    submit_held_for_test(x, true, small((base & 0xFFFF) as u64 + 0xA0));
                }
                frame::set_for_test(base as u64);
                both.wait();
                let t = Instant::now();
                for &x in &s {
                    assert_eq!(resolve_wait_for(x, Some(ms(300))), x);
                }
                let took = t.elapsed();
                let (waited, ..) = frame::for_test();
                for &x in &s {
                    let _ = released(x);
                }
                (took, waited)
            })
        };
        let t = Instant::now();
        let (one, two) = (binder(0x7A1E_0300), binder(0x7A1E_0400));
        let (one, two) = (one.join().unwrap(), two.join().unwrap());
        for (took, waited) in [one, two] {
            assert!(took + ms(50) >= cap && took <= cap + ms(50) && waited >= cap, "each thread its own budget: {took:?} ({waited:?})");
        }
        assert!(t.elapsed() < cap + cap / 2, "at the same time: {:?}", t.elapsed());
    }

    /// With no limit a wait (XCL_PSO_WAIT_MS unset or 0) a bind waits until its pipeline is built,
    /// as before 0023.1 – also once this thread's waits with a limit spent its frame's budget: the
    /// pipeline built on the binding thread (however long that takes), not late, and neither the
    /// build nor the wait counted for the frame (without the cap too). Stand-ins 0x7A1E_05xx.
    #[test]
    fn a_bind_with_no_limit_waits_until_built_also_once_its_frame_is_spent() {
        let (held, slow) = (0x7A1E_0501usize, 0x7A1E_0502usize);
        submit_held_for_test(held, true, small(0x05A1));
        frame::set_for_test(0x7A1E_0500);
        // a wait with a limit: the frame's whole budget (without the cap its own 300 ms)
        let cap = wait_frame();
        assert_eq!(resolve_wait_for(held, Some(cap.map_or(ms(300), |c| c + ms(500)))), held);
        let spent = frame::for_test();
        if let Some(cap) = cap {
            assert!(spent.0 >= cap && spent.3, "the frame's budget spent and told: {spent:?}");
        }
        // a pipeline no worker has, bound with no limit: built here however long that takes
        let long = ms(300);
        submit_lazy(
            slow,
            true,
            Box::new(move || {
                std::thread::sleep(long);
                0x7A1E_05F1
            }),
            0,
        );
        let t = Instant::now();
        assert_eq!(resolve_wait_for(slow, None), 0x7A1E_05F1, "built here");
        assert!(t.elapsed() >= long, "however long that took ({:?})", t.elapsed());
        assert_eq!(state_for_test(slow).map(|st| st.0), Some(LANE_HERE));
        assert_eq!(standin_state(slow).map(|st| (st.built, st.late)), Some((true, false)), "built, not late");
        assert_eq!(frame::for_test(), spent, "the frame's waits as they were: the build and its wait not counted");
        let _ = released(held);
        // (built: no release of the test's fake pipeline)
        let _ = released(slow);
    }

    /// What the "no Present" line says of the threads that waited in a frame: those of that frame
    /// only, the longest first, at most `n` (4 in the line's clause, `waits_since_present`), "and went
    /// on without" only when they did; "none" for none; the line a thread's spent budget is told with
    /// names the pipelines it went on without; a pipeline's late line names it, with why when the
    /// frame's budget cut its wait.
    #[test]
    fn the_waits_of_a_frame_are_said_the_longest_first() {
        let v = [(472u32, ms(27_500), 45u32, 0u32), (468, ms(2_000), 3, 41)];
        assert_eq!(frame::waits_text(&v), "thread 472 waited 27.5 s for 45 pipelines, thread 468 waited 2.0 s for 3 pipelines and went on without 41");
        assert_eq!(frame::waits_text(&[]), "none");
        assert_eq!(frame::waits_in(0x7A1E_0600, 4), "none", "nobody waited in this frame");
        // the line of a spent budget, with five pipelines gone on without (four named)
        frame::set_for_test(0x7A1E_0600);
        let s: Vec<usize> = (1..=5).map(|i| 0x7A1E_0600 + i).collect();
        for (i, &x) in s.iter().enumerate() {
            submit_held_for_test(x, true, small(0x06A1 + i as u64));
        }
        if let Some(cap) = wait_frame() {
            // the whole budget in the first wait; the next four at once – the second the first the
            // frame's budget made go on without its pipeline (its late line says so, the first's not)
            assert_eq!(resolve_wait_for(s[0], Some(cap)), s[0]);
            assert_eq!(late_named_for_test().as_deref(), Some("000000007a1e06a1 (CS, 16 KB of DXIL)"), "its own budget waited: no why");
            for (k, &x) in s[1..].iter().enumerate() {
                assert_eq!(resolve_wait_for(x, Some(ms(300))), x);
                assert_eq!(
                    late_named_for_test(),
                    Some(format!("000000007a1e06a{} (CS, 16 KB of DXIL) – its thread's frame budget (XCL_PSO_WAIT_FRAME_MS) cut the wait short", k + 2)),
                    "the frame's budget left it no wait: why"
                );
            }
            let (waited, pipelines, without, told) = frame::for_test();
            assert!(waited >= cap && (pipelines, without, told) == (1, 5, true), "({waited:?}, {pipelines}, {without}, {told})");
            let tid = frame::tid_for_test();
            assert_eq!(
                frame::told_for_test().as_deref(),
                Some(format!(
                    "[pso] thread {tid} waited {} ms for 1 pipelines since the last Present, XCL_PSO_WAIT_FRAME_MS={}: until the next Present its binds go on without a pipeline not built, which stays skipped until it is built; without 2 so far: 000000007a1e06a1 (CS, 16 KB of DXIL), 000000007a1e06a2 (CS, 16 KB of DXIL)",
                    waited.as_millis(),
                    cap.as_millis()
                ))
                .as_deref()
            );
            let said = frame::waits_in(0x7A1E_0600, 4);
            assert_eq!(said, format!("thread {tid} waited {:.1} s for 1 pipelines and went on without 5", waited.as_secs_f64()));
        }
        // a late line itself – the log's text, kept on this thread (`log::kept`) – names what the
        // record names, the why at its end when the frame's budget cut the wait. It is logged for
        // the first 16 pipelines gone late of all threads, then at powers of two: made again until
        // one of this thread's is.
        let p = entry(s[1]).unwrap();
        for (cut, why) in [(false, ""), (true, " – its thread's frame budget (XCL_PSO_WAIT_FRAME_MS) cut the wait short")] {
            let kept = crate::log::kept::keep();
            let line = (0..4096)
                .find_map(|_| {
                    note_late(&p, ms(300), cut);
                    kept.take().into_iter().find(|l| l.starts_with("D3D12.X: a pipeline still being built after "))
                })
                .expect("a late line due within 4096");
            let head = "D3D12.X: a pipeline still being built after 300 ms: its binds go on without it until it is built (";
            let tail = format!(" so far) – 000000007a1e06a2 (CS, 16 KB of DXIL){why}");
            let n = line.strip_prefix(head).and_then(|l| l.strip_suffix(tail.as_str())).and_then(|n| n.parse::<usize>().ok());
            assert!(n.is_some_and(|n| n <= 16 || (n - 1).is_power_of_two()), "the late line, cut {cut}: {line}");
            assert_eq!(late_named_for_test(), Some(format!("000000007a1e06a2 (CS, 16 KB of DXIL){why}")), "the record names what the line names");
        }
        drop(p);
        for &x in &s {
            let _ = released(x);
        }
        // only the threads of that frame, the longest first, at most n: six threads alive at once
        // (their ids apart), five of them in frame 0x7A1E_0680 and the longest in the next
        let all = Arc::new(std::sync::Barrier::new(7));
        let (tx, rx) = mpsc::channel();
        let threads: Vec<_> = [(0x7A1E_0680u64, 300u64), (0x7A1E_0680, 500), (0x7A1E_0680, 100), (0x7A1E_0680, 400), (0x7A1E_0680, 200), (0x7A1E_0681, 900)]
            .into_iter()
            .map(|(f, w)| {
                let (all, tx) = (all.clone(), tx.clone());
                std::thread::spawn(move || {
                    frame::set_for_test(f);
                    frame::waited(ms(w));
                    tx.send((w, frame::tid_for_test())).unwrap();
                    // (published; then held until the look is done)
                    all.wait();
                    all.wait();
                })
            })
            .collect();
        all.wait();
        let tids: HashMap<u64, u32> = rx.iter().take(6).collect();
        let said = frame::waits_in(0x7A1E_0680, 4);
        // (the "no Present" line's clause in that frame: its 4 longest too)
        frame::set_for_test(0x7A1E_0680);
        let since = waits_since_present();
        all.wait();
        for t in threads {
            t.join().unwrap();
        }
        let longest: Vec<String> = [500u64, 400, 300, 200].iter().map(|w| format!("thread {} waited {:.1} s for 1 pipelines", tids[w], *w as f64 / 1000.0)).collect();
        assert_eq!(said, longest.join(", "), "that frame's threads only, the 4 longest, the longest first");
        assert_eq!(since, said, "waits_since_present in that frame: its 4 longest");
    }

    /// With no frame of the test's own a thread's frame is the title's (`frame::now`: the frame
    /// boundaries, `present::counters`): its budget spent, a frame boundary as the title's PresentX
    /// makes one starts it again. (No other test makes one; another's would only start this
    /// thread's budget again sooner.) Stand-ins 0x7A1E_07xx.
    #[test]
    fn a_threads_frame_budget_starts_again_at_the_titles_next_frame_boundary() {
        let Some(cap) = wait_frame() else {
            crate::gpu::recomp::runner::skip_config("XCL_PSO_WAIT_FRAME_MS=0: no budget a frame");
            return;
        };
        let (a, b, c) = (0x7A1E_0701usize, 0x7A1E_0702usize, 0x7A1E_0703usize);
        for (i, x) in [a, b, c].into_iter().enumerate() {
            submit_held_for_test(x, true, small(0x07A1 + i as u64));
        }
        // (a boundary first: from then on the frame is the boundaries', not the frames shown)
        super::super::present::boundary_for_test();
        let first_frame = frame::now();
        assert_eq!(first_frame >> 63, 1, "a frame of the boundaries: {first_frame:#x}");
        let t = Instant::now();
        assert_eq!(resolve_wait_for(a, Some(cap + ms(500))), a);
        let first = t.elapsed();
        assert!(first + ms(5) >= cap && first <= cap + ms(50), "cut to the frame's budget: {first:?}");
        let t = Instant::now();
        assert_eq!(resolve_wait_for(b, Some(ms(300))), b);
        assert!(t.elapsed() < ms(30), "the budget spent: at once ({:?})", t.elapsed());
        assert!(frame::for_test().3, "told");
        super::super::present::boundary_for_test();
        assert_ne!(frame::now(), first_frame, "the boundary ended the frame");
        let t = Instant::now();
        assert_eq!(resolve_wait_for(c, Some(ms(300))), c);
        let again = t.elapsed();
        assert!(again + ms(5) >= ms(300), "the next frame: waited again ({again:?})");
        let (waited, pipelines, without, told) = frame::for_test();
        assert!(waited + ms(5) >= ms(300) && waited < cap && (pipelines, without, told) == (1, 1, false), "({waited:?}, {pipelines}, {without}, {told})");
        assert!([a, b, c].into_iter().all(late_not_built));
        for x in [a, b, c] {
            let _ = released(x);
        }
    }

    /// A wait cut to what is left of the frame's budget, during which the frame ends (a Present, on
    /// another thread), counts for the new frame: there the budget is not spent – no spent line,
    /// not told, the frame's waits that one wait – and the new frame's own budget, once spent, is
    /// told with its waits. Stand-ins 0x7A1E_08xx.
    #[test]
    fn a_cut_wait_a_present_ends_counts_for_the_new_frame_and_tells_nothing() {
        let Some(cap) = wait_frame() else {
            crate::gpu::recomp::runner::skip_config("XCL_PSO_WAIT_FRAME_MS=0: no budget a frame");
            return;
        };
        static EPOCH: AtomicU64 = AtomicU64::new(0x7A1E_0800);
        frame::follow_for_test(&EPOCH);
        let (a, b, c) = (0x7A1E_0801usize, 0x7A1E_0802usize, 0x7A1E_0803usize);
        for (i, x) in [a, b, c].into_iter().enumerate() {
            submit_held_for_test(x, true, small(0x08A1 + i as u64));
        }
        // most of the budget in one wait; the next cut to the 600 ms left, 150 ms into which a
        // Present ends the frame
        let rest = ms(600);
        assert_eq!(resolve_wait_for(a, Some(cap - rest)), a);
        assert!(!frame::for_test().3, "not spent yet");
        let (go, went) = mpsc::channel::<()>();
        let presenter = std::thread::spawn(move || {
            went.recv().unwrap();
            std::thread::sleep(ms(150));
            EPOCH.fetch_add(1, Ordering::AcqRel);
            Instant::now()
        });
        go.send(()).unwrap();
        let t = Instant::now();
        assert_eq!(resolve_wait_for(b, Some(ms(1000))), b);
        let end = Instant::now();
        let took = end - t;
        let presented = presenter.join().unwrap();
        assert!(presented > t && presented < end, "the Present came during the cut wait ({:?} into it, which took {took:?})", presented.saturating_duration_since(t));
        assert!(took + ms(50) >= rest && took <= rest + ms(50), "cut to what was left: {took:?}");
        let (waited, pipelines, without, told) = frame::for_test();
        assert!(waited + ms(50) >= rest && waited < cap && (pipelines, without, told) == (1, 1, false), "the new frame: that wait only, not told ({waited:?}, {pipelines}, {without}, {told})");
        assert_eq!(frame::told_for_test(), None, "no spent line");
        // the new frame's own budget, spent, is told
        assert_eq!(resolve_wait_for(c, Some(cap + ms(500))), c);
        let (waited, pipelines, without, told) = frame::for_test();
        assert!(waited >= cap && (pipelines, without, told) == (2, 2, true), "({waited:?}, {pipelines}, {without}, {told})");
        let line = frame::told_for_test().unwrap_or_default();
        assert!(line.contains(&format!(" waited {} ms for 2 pipelines since the last Present", waited.as_millis())), "{line}");
        for x in [a, b, c] {
            let _ = released(x);
        }
    }

    /// The line a spent budget is told with is logged the first time of all and from then on at
    /// powers of two (`frame::spent_said`; the numbers are shared with the other tests' threads):
    /// this thread's budgets spent frame after frame are each told once, and each told one is logged
    /// exactly when its number is due – written, not only recorded: with the log file held, another
    /// thread whose spent budget's line is due waits for the file. Stand-ins and frames 0x7A1E_1xxx.
    #[test]
    fn a_spent_budget_is_logged_the_first_time_then_at_powers_of_two() {
        assert!(frame::spent_said(1) && frame::spent_said(2) && !frame::spent_said(3) && frame::spent_said(4), "the first, the second, the fourth");
        assert!((5..8).chain(9..16).chain(17..32).all(|n| !frame::spent_said(n)) && [8, 16, 32, 1024].into_iter().all(frame::spent_said));
        let Some(cap) = wait_frame() else {
            crate::gpu::recomp::runner::skip_config("XCL_PSO_WAIT_FRAME_MS=0: no budget a frame");
            return;
        };
        // each frame: its budget waited, then a bind that goes on at once – told – until one told
        // line was logged and one not
        let mut s = Vec::new();
        for i in 0..0x400u64 {
            let x = 0x7A1E_1000 + i as usize;
            submit_held_for_test(x, true, small(0x1000 + i));
            s.push(x);
            frame::set_for_test(0x7A1E_1000 + i);
            frame::waited(cap);
            assert_eq!(resolve_wait_for(x, Some(ms(300))), x);
            let told = frame::spent_told_for_test();
            if told.iter().any(|t| t.1) && told.iter().any(|t| !t.1) {
                break;
            }
        }
        let told = frame::spent_told_for_test();
        assert_eq!(told.len(), s.len(), "each frame's budget told once: {told:?}");
        assert!(told.windows(2).all(|w| w[0].0 < w[1].0), "numbered one after another: {told:?}");
        assert!(told.iter().any(|t| t.1) && told.iter().any(|t| !t.1), "logged and not logged both seen: {told:?}");
        for &(n, logged) in &told {
            assert_eq!(logged, frame::spent_said(n), "#{n}: logged when due, only then");
        }
        // a due line is written, not only recorded (`SPENT_TOLD` is set next to the write): with the
        // log file held by this thread, another thread's spent budget whose line is due waits for the
        // file in went_without until it is let go (~10 ms) – a budget not due goes on, and is not
        // looked at (a thread put off by the system would look the same)
        let p = entry(*s.last().unwrap()).unwrap();
        let (ask, asked) = mpsc::channel::<u64>();
        let (back, came) = mpsc::channel::<Option<(usize, bool)>>();
        let teller = std::thread::spawn(move || {
            while let Ok(i) = asked.recv() {
                frame::set_for_test(0x7A1E_1800 + i);
                frame::waited(cap);
                frame::went_without(&p, true);
                let _ = back.send(frame::spent_told_for_test().last().copied());
            }
        });
        let mut due = None;
        for i in 0..0x800u64 {
            let file = crate::log::soon_test::hold_file();
            ask.send(i).unwrap();
            let at_once = came.recv_timeout(ms(10)).ok();
            drop(file);
            let waited = at_once.is_none();
            if let Some((n, true)) = at_once.unwrap_or_else(|| came.recv().unwrap()) {
                due = Some((n, waited));
                break;
            }
        }
        drop(ask);
        teller.join().unwrap();
        let (n, waited) = due.expect("a spent budget's line due within 0x800 frames");
        assert!(waited, "#{n}: its line written – its went_without waited for the log file");
        for x in s {
            let _ = released(x);
        }
    }

    /// The "no Present" line's clause (`waits_since_present`) names the threads that waited in
    /// the frame its caller is in: none yet, then this thread after its wait – and nobody after a
    /// Present. Frame 0x7A1E_0B00.
    #[test]
    fn waits_since_present_names_who_waited_in_the_frame_now() {
        frame::set_for_test(0x7A1E_0B00);
        assert_eq!(waits_since_present(), "none", "nobody waited in this frame yet");
        frame::waited(ms(300));
        assert_eq!(waits_since_present(), format!("thread {} waited 0.3 s for 1 pipelines", frame::tid_for_test()));
        frame::next_for_test();
        assert_eq!(waits_since_present(), "none", "a Present: nobody waited since");
    }

    /// The threads the "no Present" line can name are kept 64 at most (`frame::keep`, `LATELY`'s
    /// rule), the oldest frame's let go: 65 threads waiting one after another, each in a frame after
    /// the one before's – 64 kept, among them the newest frame's, not the oldest's; a thread kept that
    /// waits again has its entry replaced. (On a table of the test's own: the 65 in `LATELY` itself
    /// let go the other frame tests' threads while those looked – their frames are older.)
    #[test]
    fn the_threads_kept_for_the_no_present_line_are_64_the_oldest_frame_let_go() {
        let mut lately = Vec::new();
        let entry = |i: u64| (0x7A1E_0D00 + i as u32, 0x7A1E_0C00 + i, ms(i), 1u32, 0u32);
        for i in 0..65 {
            frame::keep(&mut lately, entry(i));
        }
        assert_eq!(lately.len(), 64, "64 kept");
        assert!(lately.contains(&entry(64)), "the newest frame's thread kept");
        assert!(!lately.iter().any(|e| e.0 == entry(0).0), "the oldest frame's thread let go");
        assert!((1..65).all(|i| lately.contains(&entry(i))), "the others kept");
        // a thread kept waits again: its entry replaced, none let go
        let again = (entry(1).0, 0x7A1E_0C41, ms(7), 2, 1);
        frame::keep(&mut lately, again);
        assert_eq!(lately.len(), 64);
        assert!(lately.contains(&again) && !lately.contains(&entry(1)) && lately.contains(&entry(2)), "replaced in place");
        // a new one lets go the oldest frame's now (thread 2's)
        frame::keep(&mut lately, entry(65));
        assert!(lately.contains(&entry(65)) && !lately.iter().any(|e| e.0 == entry(2).0) && lately.contains(&again), "the oldest let go");
    }
}

/// PP2's tiers (`Workers`): what needs no DXC first. Stand-ins 0x7A1E_3xxx (a block of 0x100 a
/// test; the one with the process's workers is in `lane_tests`), programs 0x7A1E_3xAx. A test's
/// own workers (`own_workers`: a queue no other test sends to) count exactly what it did; their
/// pipelines are in no table – nobody binds or releases them, so a job may give a fake pipeline.
#[cfg(test)]
mod tier_tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// `cond` within `limit`, looked at every 5 ms
    fn poll(limit: Duration, cond: impl Fn() -> bool) -> bool {
        let start = Instant::now();
        while !cond() {
            if start.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(ms(5));
        }
        true
    }

    /// a pipeline of the test's own, built by `job` (None: never)
    fn pending(standin: usize, compute: bool, job: Option<Job>, prog: Program) -> Arc<Pending> {
        Arc::new(Pending::new(standin, compute, job, true, 0, prog))
    }

    fn small(hash: u64) -> Program {
        Program { hash, kind: b'C', dxil: 16 << 10, ..Default::default() }
    }

    fn big(hash: u64) -> Program {
        Program { hash, kind: b'C', dxil: 1 << 20, ..Default::default() }
    }

    fn graphics(hash: u64) -> Program {
        Program { hash, kind: b'G', ..Default::default() }
    }

    /// a workers' queue of the test's own with `n` threads of its own (0: none – `threads` is set
    /// by the test then)
    fn own_workers(n: usize) -> &'static Workers {
        let w: &'static Workers = Box::leak(Box::new(Workers::new()));
        if n > 0 {
            assert_eq!(w.start(n, |k| format!("xcl-tier-test-{k}"), 2 << 20), n, "its threads started");
        }
        w
    }

    /// Pipelines sent in four tiers' mix come out tier 1 first – the known and the translated
    /// ones in one queue, in the order sent – then the cold ones in the order sent; the depths
    /// count each from its push to its take, by tier and kind (P1; M-P1, M-P6).
    #[test]
    fn tiers_give_tier_one_first_and_each_tier_in_order() {
        let w = own_workers(0);
        // (no thread: as if one were there, so that `push` queues; the takes are the test's)
        w.threads.store(1, Ordering::Release);
        let a = pending(0x7A1E_3001, true, None, small(0x7A1E_30A1));
        let b = pending(0x7A1E_3002, true, None, small(0x7A1E_30A2));
        let c = pending(0x7A1E_3003, false, None, graphics(0x7A1E_30A3));
        let d = pending(0x7A1E_3004, false, None, graphics(0x7A1E_30A4));
        let e = pending(0x7A1E_3005, true, None, small(0x7A1E_30A5));
        for (p, t) in [(&a, TIER_COLD), (&b, TIER_KNOWN), (&c, TIER_COLD), (&d, TIER_TRANSLATED), (&e, TIER_KNOWN)] {
            assert!(w.push(p, t));
            assert_eq!(p.tier.load(Ordering::Relaxed), t);
        }
        assert_eq!(w.depth.load(Ordering::Relaxed), 5);
        assert_eq!(w.depths(), [[0, 2], [1, 0], [1, 1]], "[tier][graphics, compute]");
        let mut order = Vec::new();
        while let Some((p, big)) = w.try_next() {
            assert!(!big);
            order.push(p.standin);
        }
        assert_eq!(order, [0x7A1E_3002, 0x7A1E_3004, 0x7A1E_3005, 0x7A1E_3001, 0x7A1E_3003], "tier 1 first, each tier in the order sent");
        assert_eq!((w.depth.load(Ordering::Relaxed), w.depths()), (0, [[0; 2]; 3]), "counted out when taken");
    }

    /// A big compute pipeline of tier 1 is taken only while no worker holds the turn of such a one:
    /// the next such one is passed over where it is – the tier's others and the cold ones are taken
    /// – until the turn is given back (`commit_wait_over`, its holder's thread: also when its turn
    /// ends – `BigTurn`); a big one of the cold tier is not held (A3).
    #[test]
    fn a_big_pipeline_of_tier_one_waits_for_the_turn_of_the_one_before() {
        let w = own_workers(0);
        w.threads.store(1, Ordering::Release);
        let x1 = pending(0x7A1E_3101, true, None, big(0x7A1E_31A1));
        let x2 = pending(0x7A1E_3102, true, None, big(0x7A1E_31A2));
        let s = pending(0x7A1E_3103, true, None, small(0x7A1E_31A3));
        let cb = pending(0x7A1E_3104, true, None, big(0x7A1E_31A4));
        for (p, t) in [(&x1, TIER_KNOWN), (&x2, TIER_TRANSLATED), (&s, TIER_KNOWN), (&cb, TIER_COLD)] {
            assert!(w.push(p, t));
        }
        let take = || w.try_next().map(|(p, big)| (p.standin, big));
        assert_eq!(take(), Some((0x7A1E_3101, true)), "the first big one: its turn");
        let turn = BigTurn::hold(w);
        assert_eq!(take(), Some((0x7A1E_3103, false)), "the second passed over: the next of tier 1");
        assert_eq!(take(), Some((0x7A1E_3104, false)), "a cold big one is not held");
        assert_eq!(take(), None, "only the held one left");
        assert_eq!(w.depth.load(Ordering::Relaxed), 1);
        // (past its wait for commit; another thread's give-back gives nothing back)
        std::thread::spawn(commit_wait_over).join().unwrap();
        assert_eq!(take(), None, "the turn is its holder's");
        commit_wait_over();
        assert_eq!(take(), Some((0x7A1E_3102, true)), "the turn given back: the second big one");
        assert_eq!((take(), w.depth.load(Ordering::Relaxed)), (None, 0));
        // the end of the first's turn, given back already: nothing; the end of the second's
        // (never past a wait for commit – refused, say): given back
        drop(turn);
        assert!(w.lock().big_out, "the second's turn is held");
        let second = BigTurn::hold(w);
        drop(second);
        assert!(!w.lock().big_out, "the end of the second's turn gave it back");
    }

    /// A worker waiting for work wakes for a push (P2; M-P2).
    #[test]
    fn a_waiting_worker_wakes_for_a_push() {
        let w = own_workers(0);
        w.threads.store(1, Ordering::Release);
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let (p, _) = w.next();
            tx.send(p.standin).unwrap();
        });
        // (waiting by now)
        std::thread::sleep(ms(100));
        assert!(rx.try_recv().is_err(), "nothing to take yet");
        assert!(w.push(&pending(0x7A1E_3201, false, None, graphics(0x7A1E_32A1)), TIER_COLD));
        assert_eq!(rx.recv_timeout(ms(5000)), Ok(0x7A1E_3201), "woken by the push");
        waiter.join().unwrap();
    }

    /// Four workers, four threads sending 100 pipelines each of every tier – some big compute ones
    /// of tier 1 –: every one built within 10 s (no lost wakeup), the depths back to zero, and no
    /// two big ones of tier 1 in their waits for commit at once (A3). Stand-ins 0x7A1E_33xx –
    /// 0x7A1E_34xx.
    #[test]
    fn workers_build_everything_sent_from_many_threads() {
        let w = own_workers(4);
        let (built, big_now, big_most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let senders: Vec<_> = (0..4usize)
            .map(|s| {
                let (built, big_now, big_most) = (built.clone(), big_now.clone(), big_most.clone());
                std::thread::spawn(move || {
                    for i in 0..100usize {
                        let tier = [TIER_KNOWN, TIER_TRANSLATED, TIER_COLD][i % 3];
                        let is_big = i % 10 == 0 && tier != TIER_COLD;
                        let (built, big_now, big_most) = (built.clone(), big_now.clone(), big_most.clone());
                        let job: Job = Box::new(move || {
                            if is_big {
                                // its wait for commit (one at a time), then its driver compile
                                big_most.fetch_max(big_now.fetch_add(1, Ordering::AcqRel) + 1, Ordering::AcqRel);
                                std::thread::sleep(ms(2));
                                big_now.fetch_sub(1, Ordering::AcqRel);
                                commit_wait_over();
                                std::thread::sleep(ms(1));
                            }
                            built.fetch_add(1, Ordering::AcqRel);
                            0x7A1E_3FF1
                        });
                        let k = 0x7A1E_3300 + s * 100 + i;
                        let prog = if is_big { big(k as u64) } else { small(k as u64) };
                        assert!(w.push(&pending(k, true, Some(job), prog), tier));
                    }
                })
            })
            .collect();
        for s in senders {
            s.join().unwrap();
        }
        assert!(poll(ms(10_000), || built.load(Ordering::Acquire) == 400), "built {} of 400", built.load(Ordering::Acquire));
        assert!(poll(ms(1000), || w.depth.load(Ordering::Relaxed) == 0), "depth {}", w.depth.load(Ordering::Relaxed));
        assert_eq!(w.depths(), [[0; 2]; 3]);
        assert_eq!(big_most.load(Ordering::Acquire), 1, "one big pipeline of tier 1 in its wait at a time");
        assert!(!w.lock().big_out, "every turn given back");
    }

    /// With no worker thread a pipeline sent is given up as before 0023.2: counted out again, its
    /// queued state over, its job left for a bind, nothing queued (P6; M-P5).
    #[test]
    fn with_no_worker_a_sent_pipeline_is_given_up_as_before() {
        let w = own_workers(0);
        let p = pending(0x7A1E_3601, true, Some(Box::new(|| 0)), small(0x7A1E_36A1));
        // (as `send` does before)
        p.note_queued();
        assert!(!w.push(&p, TIER_KNOWN), "no thread: given up");
        assert_eq!((w.depth.load(Ordering::Relaxed), w.depths()), (0, [[0; 2]; 3]));
        assert_eq!(p.queued.load(Ordering::Acquire), STATE_DONE, "not counted as building");
        assert!(p.job.lock().unwrap().is_some(), "its job left for a bind");
        assert!(w.try_next().is_none(), "nothing queued");
    }

    /// A pipeline whose job a bind took while it waited in the queue is passed over by the worker
    /// that takes it – counted out of the queue then, as before 0023.2 – and the worker goes on.
    #[test]
    fn a_pipeline_whose_job_a_bind_took_is_passed_over_and_counted_out() {
        let w = own_workers(1);
        let (started_tx, started) = mpsc::channel();
        let (open, gate) = mpsc::channel::<()>();
        let held: Job = Box::new(move || {
            let _ = started_tx.send(());
            let _ = gate.recv_timeout(Duration::from_secs(5));
            0x7A1E_3FF2
        });
        assert!(w.push(&pending(0x7A1E_3701, true, Some(held), small(0x7A1E_37A1)), TIER_COLD));
        started.recv_timeout(ms(5000)).expect("its one thread holds a build");
        let ran = Arc::new(AtomicUsize::new(0));
        let r2 = ran.clone();
        let x = pending(
            0x7A1E_3702,
            true,
            Some(Box::new(move || {
                r2.fetch_add(1, Ordering::AcqRel);
                0x7A1E_3FF3
            })),
            small(0x7A1E_37A2),
        );
        assert!(w.push(&x, TIER_KNOWN));
        assert_eq!(w.depth.load(Ordering::Relaxed), 1, "queued");
        // a bind takes its job and builds it on its own thread (`resolve_wait_for` with no limit)
        let job = x.job.lock().unwrap().take().unwrap();
        run(&x, job, Builder::Here);
        assert_eq!((ran.load(Ordering::Acquire), x.real.load(Ordering::Acquire)), (1, 0x7A1E_3FF3));
        assert_eq!(w.depth.load(Ordering::Relaxed), 1, "still counted: no worker took it yet");
        drop(open);
        assert!(poll(ms(5000), || w.depth.load(Ordering::Relaxed) == 0), "taken by the worker");
        let (tx, rx) = mpsc::channel();
        let next: Job = Box::new(move || {
            let _ = tx.send(());
            0x7A1E_3FF4
        });
        assert!(w.push(&pending(0x7A1E_3703, true, Some(next), small(0x7A1E_37A3)), TIER_COLD));
        rx.recv_timeout(ms(5000)).expect("the worker went on");
        assert_eq!(ran.load(Ordering::Acquire), 1, "passed over: not built again");
    }

    /// One worker at a time waits for commit for a big compute pipeline of tier 1 (A3: three such
    /// builds would hold every worker in the wait): while the first's build waits (an injected look:
    /// 2 GiB available, then 4) the second is not taken – the tier's small one and a cold one are, by
    /// the other two workers –; once the first is past its wait, as `real::translated_compute_pso`
    /// is (`commit_wait_over`), the second is taken while the first still builds. Stand-ins
    /// 0x7A1E_38xx.
    #[test]
    fn one_worker_at_a_time_waits_for_commit_for_a_big_pipeline_of_tier_one() {
        let w = own_workers(3);
        static AVAILABLE: AtomicU64 = AtomicU64::new(2 << 30);
        let counts: &'static [AtomicU64; 3] = Box::leak(Box::default());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (open, gate) = mpsc::channel::<()>();
        let gate = Arc::new(Mutex::new(gate));
        // a big one's build: its wait for commit, the turn given back past it, then the driver's
        // compile – the first's held at a gate until the test opens it
        let big_job = |name: [&'static str; 3], held: bool| -> Job {
            let (seen, gate) = (seen.clone(), gate.clone());
            Box::new(move || {
                seen.lock().unwrap().push(name[0]);
                super::super::real::wait_for_commit_in(counts, || Some(AVAILABLE.load(Ordering::Acquire)), ms(20));
                commit_wait_over();
                seen.lock().unwrap().push(name[1]);
                if held {
                    let _ = gate.lock().unwrap().recv_timeout(Duration::from_secs(5));
                }
                seen.lock().unwrap().push(name[2]);
                0x7A1E_3FF5
            })
        };
        let small_job = |name: &'static str| -> Job {
            let seen = seen.clone();
            Box::new(move || {
                seen.lock().unwrap().push(name);
                0x7A1E_3FF6
            })
        };
        let has = |what: &str| seen.lock().unwrap().contains(&what);
        assert!(w.push(&pending(0x7A1E_3801, true, Some(big_job(["X1", "X1 past", "X1 done"], true)), big(0x7A1E_38A1)), TIER_KNOWN));
        assert!(w.push(&pending(0x7A1E_3802, true, Some(big_job(["X2", "X2 past", "X2 done"], false)), big(0x7A1E_38A2)), TIER_KNOWN));
        assert!(w.push(&pending(0x7A1E_3803, true, Some(small_job("S")), small(0x7A1E_38A3)), TIER_KNOWN));
        assert!(w.push(&pending(0x7A1E_3804, false, Some(small_job("C")), graphics(0x7A1E_38A4)), TIER_COLD));
        assert!(poll(ms(5000), || has("X1") && has("S") && has("C")), "the first big one waits for commit, the others are built: {:?}", seen.lock().unwrap());
        std::thread::sleep(ms(200));
        assert!(!has("X2"), "the second big one waits for the first's wait: {:?}", seen.lock().unwrap());
        assert_eq!(counts[2].load(Ordering::Acquire), 1, "one build waits for commit");
        assert_eq!(w.depth.load(Ordering::Relaxed), 1, "the second still queued");
        AVAILABLE.store(4 << 30, Ordering::Release);
        assert!(poll(ms(5000), || has("X2 done")), "commit there: the second built: {:?}", seen.lock().unwrap());
        assert!(has("X1 past") && !has("X1 done"), "while the first still builds: {:?}", seen.lock().unwrap());
        drop(open);
        assert!(poll(ms(5000), || has("X1 done")), "{:?}", seen.lock().unwrap());
        let seen = seen.lock().unwrap().clone();
        let at = |what: &str| seen.iter().position(|&s| s == what).unwrap();
        assert!(at("X1 past") < at("X2"), "the second taken once the first was past its wait: {seen:?}");
        assert_eq!(counts[2].load(Ordering::Acquire), 0);
        assert_eq!(w.depth.load(Ordering::Relaxed), 0);
        assert!(poll(ms(1000), || !w.lock().big_out), "every turn given back");
    }

    /// A translation lookup by its programs' hashes and translation parameters.
    struct Disk {
        /// (hash, stage, sampler base) → static samplers
        on: Vec<(u64, Stage, u32, u32)>,
        asked: RefCell<Vec<(u64, Stage, u32, bool)>>,
    }

    impl Disk {
        fn by(&self, h: u64, stage: Stage, base: u32, split: bool) -> Option<u32> {
            self.asked.borrow_mut().push((h, stage, base, split));
            self.on.iter().find(|f| (f.0, f.1, f.2) == (h, stage, base)).map(|f| f.3)
        }

        fn asked(&self) -> Vec<(u64, Stage, u32, bool)> {
            self.asked.take()
        }
    }

    /// A pipeline's tier (`tier_with`, P4): known to the ledger – first; its shaders' translations
    /// on disk – said so when made, or found by their hashes now: a CS (also one not found when
    /// made, A2), a VS and its console PS, the PS at the sampler base the VS's static samplers give
    /// it, with the program's split flag –; else, and with the switch off, cold; a pipeline with no
    /// program, or whose shaders are translated otherwise, is cold with no look at the disk.
    #[test]
    fn the_tier_comes_from_the_ledger_and_the_shaders_translations() {
        let disk = Disk { on: vec![(0xC5, Stage::Compute, 0, 0), (0x55, Stage::Vertex, 0, 3), (0xB5, Stage::Pixel, 3, 1), (0xB6, Stage::Pixel, 0, 1)], asked: RefCell::default() };
        let by = |h, st, base, split| disk.by(h, st, base, split);
        let known = |k: u64| k == 0x7A1E_4C01;
        let tier = |p: &Program| tier_with(p, true, known, by);
        let cs = |h: u64, translated: Option<bool>| Program { kind: b'C', shaders: [h, 0], split: true, translated, ..small(0x7A1E_39A1) };
        let gs = |vs: u64, ps: u64, translated: Option<bool>| Program { shaders: [vs, ps], split: true, translated, ..graphics(0x7A1E_39A2) };
        // the ledger first, whatever the disk
        assert_eq!(tier(&Program { key: 0x7A1E_4C01, ..cs(0xC6, None) }), TIER_KNOWN);
        assert!(disk.asked().is_empty());
        // compute
        assert_eq!(tier(&cs(0xC6, Some(true))), TIER_TRANSLATED, "found when made");
        assert!(disk.asked().is_empty());
        assert_eq!(tier(&cs(0xC5, None)), TIER_TRANSLATED);
        assert_eq!(disk.asked(), [(0xC5, Stage::Compute, 0, true)]);
        assert_eq!(tier(&cs(0xC5, Some(false))), TIER_TRANSLATED, "not found when made, found now (A2)");
        assert_eq!(tier(&cs(0xC6, Some(false))), TIER_COLD);
        assert_eq!(tier(&cs(0xC6, None)), TIER_COLD);
        assert_eq!(tier(&cs(0, None)), TIER_COLD, "no CS");
        disk.asked();
        // graphics
        assert_eq!(tier(&gs(0x55, 0xB5, None)), TIER_TRANSLATED);
        assert_eq!(disk.asked(), [(0x55, Stage::Vertex, 0, true), (0xB5, Stage::Pixel, 3, true)], "the PS at the VS's sampler count");
        assert_eq!(tier(&gs(0x55, 0xB6, None)), TIER_COLD, "the PS on disk at another sampler base only");
        assert_eq!(tier(&gs(0x55, 0, None)), TIER_TRANSLATED, "no console PS");
        disk.asked();
        assert_eq!(tier(&gs(0x56, 0xB5, None)), TIER_COLD);
        assert_eq!(disk.asked(), [(0x56, Stage::Vertex, 0, true)], "the PS not asked without its VS");
        assert_eq!(tier(&gs(0x55, 0xB5, Some(false))), TIER_COLD, "a console HS, DS or GS");
        assert_eq!(tier(&Program { kind: b'M', translated: Some(false), shaders: [0x55, 0], ..Default::default() }), TIER_COLD, "a mesh stream");
        assert_eq!(tier(&Program::default()), TIER_COLD, "no program (`submit`)");
        assert!(disk.asked().is_empty(), "none of those looked up");
        // the switch off: all cold
        for p in [Program { key: 0x7A1E_4C01, ..cs(0xC5, None) }, cs(0xC5, Some(true)), gs(0x55, 0xB5, None)] {
            assert_eq!(tier_with(&p, false, known, by), TIER_COLD);
        }
        // this run's switch (XCL_PSO_TIERS=0: its own process)
        let p = pending(0x7A1E_3901, true, None, cs(0xC5, Some(true)));
        assert_eq!(tier_of(&p), if tiers_on() { TIER_TRANSLATED } else { TIER_COLD }, "XCL_PSO_TIERS on: {}", tiers_on());
        let env = std::env::var("XCL_PSO_TIERS").ok();
        assert_eq!(tiers_on(), env.as_deref().map(str::trim) != Some("0"), "XCL_PSO_TIERS={env:?}: on unless 0");
    }

    /// A pipeline whose shader another pipeline's build translated after it was made is tier 1 when
    /// sent (A2): a compute one not translated when made, and a graphics one whose PS was not on disk
    /// when the first pipeline of that PS was sent – through the translation cache as a build stores
    /// it (a folder of the test's own: the user's cache is never written).
    #[test]
    fn a_pipeline_whose_shader_a_build_stored_since_is_tier_one_when_sent() {
        use crate::gpu::recomp::pso::{translate_for_test, translated_by_hash_in, Compiled};
        let dir = std::env::temp_dir().join(format!("xcl-tier-a2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let by = |h, st, base, split| translated_by_hash_in(&dir, 42, h, st, base, 4, split);
        let (cs, vs, ps) = (b"a console CS (A2)".as_slice(), b"a console VS (A2)".as_slice(), b"a console PS (A2)".as_slice());
        let fnv = crate::gpu::shader::fnv64;
        let compiled = |samplers: usize| Compiled { dxil: vec![1; 8], samplers: vec![([0; 4], false); samplers] };
        // compute: not on disk when made
        let c = Program { kind: b'C', shaders: [fnv(cs), 0], split: true, translated: Some(false), ..small(fnv(cs)) };
        assert_eq!(tier_with(&c, true, |_| false, by), TIER_COLD, "not translated yet");
        translate_for_test(&dir, 42, cs, Stage::Compute, 0, 4, true, compiled(0));
        assert_eq!(tier_with(&c, true, |_| false, by), TIER_TRANSLATED, "a clone's build stored it since");
        // graphics: G1 and G2 share their PS; its translation comes with G1's build
        translate_for_test(&dir, 42, vs, Stage::Vertex, 0, 4, true, compiled(2));
        let g = Program { shaders: [fnv(vs), fnv(ps)], split: true, ..graphics(fnv(vs)) };
        assert_eq!(tier_with(&g, true, |_| false, by), TIER_COLD, "G1: its PS not translated yet");
        translate_for_test(&dir, 42, ps, Stage::Pixel, 2, 4, true, compiled(1));
        assert_eq!(tier_with(&g, true, |_| false, by), TIER_TRANSLATED, "G2, after G1's build");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// PP3's lines: the queue line, every program's skips, the `[waits]` and end lines. Programs
/// 0x7A1E_3Cxx – 0x7A1E_3Dxx.
#[cfg(test)]
mod queue_line_tests {
    use super::*;

    /// The queue line: its prefix (no tool's: not "pipelines (2 s)"), the queue now by tier and
    /// kind, the rest since the last line said and so far, in this order (Q1).
    #[test]
    fn the_queue_line_says_its_fields_in_order() {
        let last = QueueStats { tiers: [[0; 2]; 3], dxc: (0, 300), commit: [[2, 4000, 0], [1, 1000, 1]], first_uses: 684 };
        let now = QueueStats { tiers: [[1, 2], [10, 2], [230, 10]], dxc: (1, 302), commit: [[5, 4500, 2], [3, 2800, 1]], first_uses: 688 };
        let l = queue_text(&last, &now, "8cfa1517f0f10047 ×812 (1 programs)");
        assert_eq!(
            l,
            "pipeline queue (2 s): workers' queue 3 known + 12 translated + 240 cold (241 graphics, 14 compute); DXC compiles 1 running, 2 done (302 so far); big compiles waited for commit 500 ms on the big lane (3 begun, 2 waiting now) and 1800 ms on the workers (2 begun, 1 waiting now), 7 s so far; 4 first used with their built pipeline (688 so far); skipped most of every program: 8cfa1517f0f10047 ×812 (1 programs)"
        );
        assert!(!l.contains("pipelines (2 s)") && !l.contains("XCL_SKIP_CS") && !l.contains("took "), "no tool's pattern: {l}");
        let idle = queue_text(&QueueStats::default(), &QueueStats::default(), "none");
        assert!(idle.starts_with("pipeline queue (2 s): workers' queue 0 known + 0 translated + 0 cold (0 graphics, 0 compute); DXC compiles 0 running, 0 done (0 so far)") && idle.ends_with("skipped most of every program: none"), "{idle}");
    }

    /// Every program's skips are counted, not only the first 32 named (Q2): of 40 programs the 40th,
    /// skipped most, comes first – the naming of the first 32 as before –; a full table counts the
    /// rest apart; hash 0 is not a program.
    #[test]
    fn skips_are_counted_for_every_program_not_only_the_first_32() {
        let t = SkipTable::<64>::new();
        let mut named = Named { seen: Vec::new() };
        for i in 0..40u64 {
            for _ in 0..=i {
                t.note(0x7A1E_3C00 + i);
                let _ = named.first_time(0x7A1E_3C00 + i);
            }
        }
        let (programs, most) = t.most(8);
        assert_eq!(programs, 40);
        assert_eq!(most, (0..8u64).map(|k| (0x7A1E_3C27 - k, 40 - k)).collect::<Vec<_>>(), "the most skipped first – the 40th program's");
        assert_eq!(named.seen.len(), 32, "named: the first 32, as before");
        assert!(!named.seen.iter().any(|e| e.0 == 0x7A1E_3C27));
        assert_eq!(t.text(2), "000000007a1e3c27 ×40, 000000007a1e3c26 ×39 (40 programs)");
        let full = SkipTable::<4>::new();
        for h in 1..=6u64 {
            full.note(h);
        }
        full.note(0);
        assert_eq!(full.most(8).0, 4, "4 places");
        assert_eq!(full.most(8).1.iter().map(|e| e.0).collect::<Vec<_>>(), [1, 2, 3, 4], "4's own place is 1's: it is counted in one of the next");
        assert_eq!(full.others.load(Ordering::Relaxed), 2, "2 counted apart");
        assert!(full.text(8).ends_with("(4 programs, 2 skips of programs past its 4 places)"), "{}", full.text(8));
        assert_eq!(SkipTable::<4>::new().text(8), "none");
    }

    /// A skip told to `note_skip` is counted for its program in every program's table; the
    /// `[waits]` line keeps every field before 0023.2 in their place and ends with the programs
    /// skipped most; the end line says them too (atomics only).
    #[test]
    fn the_waits_and_end_lines_name_the_programs_skipped_most() {
        let s = 0x7A1E_3D01usize;
        submit_held_for_test(s, true, Program { hash: 0x7A1E_3DA1, kind: b'C', dxil: 16 << 10, ..Default::default() });
        for _ in 0..3 {
            note_skip(s);
        }
        let (_, all) = SKIPS.most(4096);
        assert_eq!(all.iter().find(|e| e.0 == 0x7A1E_3DA1).map(|e| e.1), Some(3), "three skips of its program");
        let l = probe_line();
        assert!(l.starts_with("pipelines: ") && l.contains(" skipped (most: "), "{l}");
        let (still, most) = (l.find("; the process stood still ").expect("its last field before 0023.2"), l.find(" s so far; skipped most of every program: ").expect("the clause"));
        assert!(still < most && l[most..].contains("×"), "after every field before 0023.2: {l}");
        let e = end_line();
        assert!(e.starts_with("pipelines at the end: ") && e.contains(" skipped (pipeline not built); skipped most of every program: ") && e.contains("×"), "{e}");
        let _ = released(s);
    }

    /// B50: the end line's fields in their places – built, failed and skipped from `report_counts`'
    /// order (0, 1, 5) – and the `[waits]` line's (`probe_text`): every field before 0023.2 where it
    /// was, the ledger's note only when it is not trusted, the programs skipped most of every one last.
    #[test]
    fn the_end_and_waits_lines_say_each_field_in_its_place() {
        assert_eq!(
            end_text([689, 12, 3, 4, 5, 20307], "000000007a1e3da1 ×3"),
            "pipelines at the end: 689 built, 12 failed, 20307 skipped (pipeline not built); skipped most of every program: 000000007a1e3da1 ×3"
        );
        let s = Stats { built: 1, failed: 2, refused: 3, went_late: 4, went_late_big: 5, late_binds: 6, skipped: 7, queued: [8, 9, 10], building: [11, 12, 13, 14], in_driver: 15, in_driver_most: 16 };
        assert_eq!(
            probe_text(&s, (17, false), [18, 19], 20, "a ×1", "b ×2"),
            "pipelines: 1 built, 2 failed; 3 programs refused, 4 + 5 big late (6 late binds), 7 skipped (most: a ×1); queued 8 + 9 big + 10 ahead, building 12 + 13 big + 11 binding + 14 ahead, 15 in the driver (at most 16 at once); sized from the translation cache 18, estimated 19; ledger 17 keys (not trusted); the process stood still 20 s so far; skipped most of every program: b ×2"
        );
        assert!(probe_text(&s, (17, true), [18, 19], 20, "a", "b").contains("; ledger 17 keys; the process stood still 20 s so far; skipped most of every program: b"), "trusted: no note");
    }
}

/// MP4: the first use of each pipeline built in this run. Stand-ins 0x7A1E_5xxx.
#[cfg(test)]
mod first_use_tests {
    use super::*;

    /// A pipeline built by a worker and then bound three times – `resolve` twice, `resolve_wait`
    /// once – is told once, at its first bind, with its program, where it was built and when (F1);
    /// a first use through `resolve_wait`, and through a wait with a limit that sees its build end,
    /// is told as well (each place a resolve gives the real pipeline).
    #[test]
    fn the_first_use_of_a_built_pipeline_is_recorded_once() {
        let (s, s2, s3) = (0x7A1E_5001usize, 0x7A1E_5002usize, 0x7A1E_5003usize);
        let mine = |s: usize| FIRST_MINE.with(|m| m.borrow().iter().filter(|&&x| x == s).count());
        let prog = |hash: u64| Program { hash, kind: b'C', dxil: 16 << 10, ..Default::default() };
        submit_program(s, true, Box::new(|| 0x7A1E_5F01), false, 0, prog(0x7A1E_50A1));
        submit_program(s2, true, Box::new(|| 0x7A1E_5F02), false, 0, prog(0x7A1E_50A2));
        let built = |s: usize| {
            let t = Instant::now();
            while is_pending(s) {
                assert!(t.elapsed() < Duration::from_secs(10), "its build did not end");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        built(s);
        assert_eq!(mine(s), 0, "built, not used yet");
        assert_eq!(resolve(s), 0x7A1E_5F01);
        assert_eq!(mine(s), 1, "told at its first bind");
        assert_eq!(resolve(s), 0x7A1E_5F01);
        assert_eq!(resolve_wait(s), 0x7A1E_5F01);
        assert_eq!(mine(s), 1, "told once");
        if FIRST.n.load(Ordering::Acquire) <= 1024 {
            let found: Vec<FirstUse> = FIRST.recorded().into_iter().filter(|u| u.hash == 0x7A1E_50A1).collect();
            assert_eq!(found.len(), 1, "one place: {found:?}");
            let u = found[0];
            assert_eq!((u.standin, u.kind, u.dxil, u.lane), (s, b'C', 16 << 10, LANE_WORKERS));
            assert!(u.built_ms > 0 && u.at_ms >= u.built_ms, "{u:?}");
        } else {
            crate::gpu::recomp::runner::skip_config("the first uses' 1024 places are full: its place not looked for");
        }
        // first used through `resolve_wait`, built already
        built(s2);
        assert_eq!(resolve_wait(s2), 0x7A1E_5F02);
        assert_eq!(mine(s2), 1, "told by resolve_wait");
        // first used through a wait with a limit that sees its build end – while no lane test holds
        // the process's workers at its gates (its wait is cut at the frame's cap, 2 s)
        let _lanes = super::lane_tests::lanes();
        submit_program(
            s3,
            true,
            Box::new(|| {
                std::thread::sleep(Duration::from_millis(100));
                0x7A1E_5F03
            }),
            false,
            0,
            prog(0x7A1E_50A3),
        );
        assert_eq!(resolve_wait_for(s3, Some(Duration::from_millis(3000))), 0x7A1E_5F03, "waited for");
        assert_eq!(mine(s3), 1, "told by the wait");
        // (their fake pipelines handed back, not released)
        for s in [s, s2, s3] {
            let _ = released(s);
        }
    }

    /// The places' protocol (F2): a use is read once, when ready; a place claimed and not written
    /// yet stops the reader until it is; those past the places are counted, said once.
    #[test]
    fn a_first_use_place_is_read_only_once_it_is_ready() {
        let f = FirstUses::<2>::new();
        let u = FirstUse { hash: 0x7A1E_50A2, standin: 0x7A1E_5002, kind: b'C', dxil: 16 << 10, estimated: false, lane: LANE_WORKERS, driver_ms: 12, built_ms: 1000, at_ms: 1250, presents: 77 };
        f.note(&u);
        assert_eq!(f.lines(), ["[pso] first use of 000000007a1e50a2 (CS, 16 KB of DXIL) with its built pipeline at 1.250 s (77 presents so far): 250 ms after its build (on a worker, 12 ms in the driver; #1)"]);
        assert!(f.lines().is_empty(), "read once");
        // claimed, not written yet: the reader stops there
        assert_eq!(f.n.fetch_add(1, Ordering::AcqRel), 1);
        assert!(f.lines().is_empty(), "not ready");
        let s = &f.slots[1];
        s.hash.store(0, Ordering::Relaxed);
        s.standin.store(0x7A1E_5003, Ordering::Relaxed);
        s.what.store(b'G' as u64 | (LANE_HERE as u64) << 8, Ordering::Relaxed);
        s.built_ms.store(2000, Ordering::Relaxed);
        s.at_ms.store(2000, Ordering::Relaxed);
        s.ready.store(true, Ordering::Release);
        assert_eq!(f.lines(), ["[pso] first use of stand-in 0x7a1e5003 with its built pipeline at 2.000 s (0 presents so far): 0 ms after its build (on a binding thread, 0 ms in the driver; #2)"]);
        // past the places
        f.note(&FirstUse { hash: 0x7A1E_50A4, ..u });
        f.note(&FirstUse { hash: 0x7A1E_50A5, ..u });
        assert_eq!(f.lines(), ["[pso] first uses of built pipelines past the first 2 are counted only (the pipeline queue line)"]);
        assert!(f.lines().is_empty(), "said once");
        assert_eq!(f.n.load(Ordering::Acquire), 4, "counted");
        // (no tool's pattern: `[pso] <hash> … took N ms in the driver`, `refused`, `still building`, `work of`)
        let l = first_use_line(&u, 1);
        assert!(!l.contains("took ") && !l.starts_with("[pso] refused") && !l.starts_with("[pso] still") && !l.starts_with("[pso] work of"), "{l}");
    }
}
