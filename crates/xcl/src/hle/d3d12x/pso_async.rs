//! Non-blocking pipeline creation. Translating a console shader takes milliseconds; compiling
//! the HLSL with DXC takes 0.2 s to seconds, and a title creates thousands of pipelines while
//! it loads. When a pipeline's DXIL is not in the disk cache yet, the title gets a stand-in
//! pipeline (shaders that draw nothing) at once and the real one is built on a worker; binding
//! (`SetPipelineState`, console list replay, the two-pass lookups) uses the real one as soon
//! as it is there. A pipeline is waited for at its first use – a compute one at its first bind,
//! a graphics one at its first draw (`bind::graphics_bound`) –: for `XCL_PSO_WAIT_MS` at most
//! when that is set (built on the workers), else built on the binding thread. A compute
//! pipeline with 256 KB of DXIL or more that no run built yet (`built`) goes to a lane of its own
//! (`XCL_PSO_BIG_THREADS`) and is waited for `XCL_PSO_WAIT_BIG_MS` at most (0: not at all): its
//! work is skipped until it is built. GTA VI's first world frame (run 64) needed 415 compute
//! programs never built before; those of 256 KB or more took 687 s of the driver's 871, and one
//! of 29 MB never came back to the title thread that bound it.
//! `XCL_ASYNC_PSO=0` builds every pipeline in the call, as before.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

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
    /// the hash of its shaders (`real::shaders_key`) the built-pipelines ledger knows it by (0: none)
    pub key: u64,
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

/// `XCL_PSO_WAIT_BIG_MS` (default 0: not at all): how long a bind waits for a big pipeline no
/// run built yet, whatever `XCL_PSO_WAIT_MS` is.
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
        }
    }

    fn note_use(&self) {
        if self.key != 0 && !self.used.swap(true, Ordering::Relaxed) {
            used::note(self.key);
        }
    }

    fn note_queued(&self) {
        if self.queued.compare_exchange(STATE_IDLE, STATE_QUEUED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            BUILDING.fetch_add(1, Ordering::Relaxed);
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
    if p.prog.hash == 0 {
        return format!("stand-in {:#x}", p.standin);
    }
    format!("{:016x} ({}, {})", p.prog.hash, what(p.prog.kind), size_text(p.dxil.load(Ordering::Relaxed), p.estimated.load(Ordering::Relaxed)))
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
/// pipelines sent to the workers and not taken yet
static DEPTH_WORKERS: AtomicUsize = AtomicUsize::new(0);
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

fn queue() -> &'static Mutex<mpsc::Sender<Arc<Pending>>> {
    static Q: OnceLock<Mutex<mpsc::Sender<Arc<Pending>>>> = OnceLock::new();
    Q.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Arc<Pending>>();
        let rx = Arc::new(Mutex::new(rx));
        // translation recurses deeply on big programs; DXC itself runs on its own pool
        let n = crate::gpu::recomp::dxc::compile_threads();
        for k in 0..n {
            let rx = rx.clone();
            let _ = std::thread::Builder::new().name(format!("xcl-pso-{k}")).stack_size(64 << 20).spawn(move || loop {
                let next = rx.lock().unwrap().recv();
                let Ok(p) = next else { return };
                DEPTH_WORKERS.fetch_sub(1, Ordering::Relaxed);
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
            });
        }
        Mutex::new(tx)
    })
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
/// big lane has no thread.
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
    DEPTH_WORKERS.fetch_add(1, Ordering::Relaxed);
    if queue().lock().unwrap().send(p.clone()).is_err() {
        DEPTH_WORKERS.fetch_sub(1, Ordering::Relaxed);
        p.finish_queued();
    }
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

        pub(super) fn note(&self, key: u64) {
            if key == 0 {
                return;
            }
            let mut now = self.now.lock().unwrap();
            if now.keys.insert(key) {
                self.keys.write().unwrap().insert(key);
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
        r => r,
    }
}

/// `resolve`, waiting for a pipeline still being built – built here if no worker has started
/// it yet (a queue of a title's hundreds of pipelines must not hold up the one it binds now).
pub fn resolve_wait(pso: usize) -> usize {
    resolve_wait_for(pso, wait_budget())
}

/// `resolve_wait`, waiting at most `budget` (None: until the pipeline is built) – but a big one
/// no run built `XCL_PSO_WAIT_BIG_MS` at most, and a late one not at all.
fn resolve_wait_for(pso: usize, budget: Option<Duration>) -> usize {
    let Some(p) = entry(pso) else { return pso };
    p.note_use();
    // built: no lock, no marker (every bind of a built pipeline comes here)
    let real = p.real.load(Ordering::Acquire);
    if real != 0 {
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
    // no budget: built here, unless a worker has it already (a later bind does not send it again)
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
        r => r,
    }
}

/// How long a bind waits for a pipeline still being built (`XCL_PSO_WAIT_MS`; unset or 0: until
/// it is built). A retail game builds compute programs on its own threads: the driver takes up to
/// 30 s for the biggest translated ones, and the title's watchdog ends it when its main thread
/// has been held 30 s.
fn wait_budget() -> Option<Duration> {
    static B: OnceLock<Option<Duration>> = OnceLock::new();
    *B.get_or_init(|| std::env::var("XCL_PSO_WAIT_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&ms| ms > 0).map(Duration::from_millis))
}

/// `resolve_wait` for at most `budget` (zero: not at all): the build goes to the workers or the
/// big lane (not this thread), and a pipeline not built by then is `late` – it and later binds of
/// it get the stand-in (their work is skipped) until it is built.
fn resolve_within(p: &Arc<Pending>, pso: usize, budget: Duration) -> usize {
    let built = |p: &Pending| match p.real.load(Ordering::Acquire) {
        0 => pso,
        r => r,
    };
    if *p.done.lock().unwrap() {
        return built(p);
    }
    if !p.sent.swap(true, Ordering::AcqRel) {
        send(p);
    }
    if !p.late.load(Ordering::Acquire) && !budget.is_zero() {
        let held = mark(crate::waitwatch::X_PIPELINE_WAIT, p);
        let (done, _) = p.cv.wait_timeout_while(p.done.lock().unwrap(), budget, |d| !*d).unwrap();
        drop(held);
        if *done {
            return built(p);
        }
    }
    if !p.late.swap(true, Ordering::AcqRel) {
        note_late(p, budget);
    }
    LATE_BINDS.fetch_add(1, Ordering::Relaxed);
    pso
}

/// `p` went late (once): counted and named – a big one no run built in its own line (the first
/// 32, then every power of two), any other as before (the first 16, then powers of two).
fn note_late(p: &Pending, budget: Duration) {
    if bind_as_big(p) {
        let n = WENT_LATE_BIG.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            crate::xlog_info!("[pso] {} is big and no run built it ({}): its binds go on without it until it is built (#{n})", name(p), where_built(p));
        }
    } else {
        let n = WENT_LATE.fetch_add(1, Ordering::Relaxed);
        if n < 16 || n.is_power_of_two() {
            crate::xlog_warn!("D3D12.X: a pipeline still being built after {} ms: its binds go on without it until it is built ({} so far) – {}", budget.as_millis(), n + 1, name(p));
        }
    }
}

fn where_built(p: &Pending) -> &'static str {
    match p.lane.load(Ordering::Acquire) {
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
        queued: [DEPTH_WORKERS.load(Ordering::Relaxed), BIG.get().map_or(0, BigLane::depth), preload_depth()],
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
/// as before.
pub fn probe_line() -> String {
    let s = stats();
    let (keys, trusted) = built::state();
    format!(
        "pipelines: {} built, {} failed; {} programs refused, {} + {} big late ({} late binds), {} skipped (most: {}); queued {} + {} big + {} ahead, building {} + {} big + {} binding + {} ahead, {} in the driver (at most {} at once); sized from the translation cache {}, estimated {}; ledger {keys} keys{}; the process stood still {} s so far",
        s.built,
        s.failed,
        s.refused,
        s.went_late,
        s.went_late_big,
        s.late_binds,
        s.skipped,
        most_skipped(4),
        s.queued[0],
        s.queued[1],
        s.queued[2],
        s.building[1],
        s.building[2],
        s.building[0],
        s.building[3],
        s.in_driver,
        s.in_driver_most,
        SIZED.load(Ordering::Relaxed),
        ESTIMATED.load(Ordering::Relaxed),
        if trusted { "" } else { " (not trusted)" },
        frozen_ms() / 1000
    )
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
        Program { hash, kind: b'C', dxil: 1 << 20, estimated: false, key }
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
        submit_program(failed, true, Box::new(|| 0), true, kf, Program { hash: 0x7E57_A4A2, kind: b'C', dxil: 4 << 10, estimated: false, key: kf });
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
        submit_refused(refused, true, 0, Program { hash: 0x7E57_A4A4, kind: b'C', dxil: 30 << 20, estimated: false, key: 0x5EED_A404 });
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
        submit_refused(s, true, 0, Program { hash: 0x7E57_A5A1, kind: b'C', dxil: 30 << 20, estimated: false, key: 0x5EED_A501 });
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
        submit_program(sa, true, job_a, true, ka, Program { hash: 0x7E57_A6A1, kind: b'C', dxil: 16 << 10, estimated: false, key: ka });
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
        submit_program(s5, true, job, false, k5, Program { hash: 0x7E57_A9A5, kind: b'C', dxil: 16 << 10, estimated: true, key: k5 });
        built::note(k5);
        go_tx.send(()).unwrap();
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

    /// A build running is said every XCL_PSO_STILL_BUILDING_S by its program.
    #[test]
    fn a_build_is_said_still_building_every_30_s_by_its_program() {
        let s = Duration::from_secs;
        assert_eq!(due(ms(29_999), s(30), 0), None);
        assert_eq!(due(s(30), s(30), 0), Some(1));
        assert_eq!(due(s(59), s(30), 1), None);
        assert_eq!(due(s(95), s(30), 1), Some(3));
        let p = Pending::new(0x7E57_AB01, true, None, false, 0, Program { hash: 0x56c0cd3b82a00c6e, kind: b'C', dxil: 29_756_576, estimated: false, key: 0 });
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
        submit_program(s, true, job, true, k, Program { hash: 0x7E57_ADA1, kind: b'C', dxil: 16 << 10, estimated: true, key: k });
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
        let prog = |h: u64| Program { hash: h, kind: b'C', dxil: 16 << 10, estimated: false, key: 0 };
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
