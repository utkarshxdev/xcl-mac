//! The last `Release` of a GPU object, put off until the GPU is past the work in flight.
//!
//! D3D12 on the PC asks that an object outlives the GPU work that uses it. A console title
//! keeps to that by its own count of finished frames – but XCL's submits are not the title's:
//! texture uploads go out with a later submit, tile mappings on a queue of XCL's own. A retail
//! title's final `Release` of a resource then came while a queue still had work on it (debug
//! layer: "CORRUPTION: … is referenced by GPU operations in-flight", id 921). On a Mac that is
//! worse than corruption: Apple's D3DMetal records Metal command buffers with unretained
//! references, and an object (or a tile mapping) that goes while a committed command buffer
//! still names it is walked by the GPU driver when Metal submits that buffer – GTA VI's world
//! load kernel-panicked macOS three times out of three inside IOGPUFamily / AGX
//! (`IOGPUCommandQueueSubmitCommandBuffers`), once with a tag-check fault (a freed kernel
//! object used) in the thread that retires command buffers.
//!
//! So the last reference is held here, against a *mark*:
//! * every queue XCL knows has a clock – XCL's fence on it and the last value *reserved* for a
//!   submission. A submission (`submit`) reserves its value before it enters the driver and
//!   signals it after, so a mark taken while a submission is in progress (D3DMetal releases
//!   objects from inside `ExecuteCommandLists`) waits for that very submission;
//! * a mark is the value reserved on every clock when the object went; it has passed once every
//!   clock's fence has reached it;
//! * on the Mac an entry also waits out a grace period after it passed (Metal reports command
//!   buffers complete only after the kernel retires them, a little after their fence value is
//!   written), and at most a few go per tick, on a thread of their own, outside every lock.
//!
//! The same marks order the sparse windows' tile unmappings (`sparse`): a tile the title
//! decommitted stays mapped until the work submitted before the decommit is done.
use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::real::Kind;

/// how often the thread here looks for entries that can go
const TICK: Duration = Duration::from_millis(4);
/// entries released per tick at most (a burst of thousands is spread out)
const MAX_PER_TICK: usize = 64;
/// clocks (queues) at most (a mark keeps a value of each: `RING`)
const MAX_CLOCKS: usize = 32;

// --- the switches -----------------------------------------------------------------------
//
// A Release hook can run on a thread D3DMetal made itself – a Metal completion handler on a
// dispatch queue releases the objects it kept for a command buffer through their tables. Such a
// thread has no TEB: no environment, no thread-local, no heap, no lock that can block works
// there (one that touched any of them faulted, Wine's handler on that thread never came back,
// and the queue never signalled its fence again). So what a hook reads was settled before, on a
// thread of Wine's (`init`), and what it does with a reference it holds touches atomics only
// (`RING`).

static SETTLED: AtomicBool = AtomicBool::new(false);
static ON: AtomicBool = AtomicBool::new(false);
static MAC: AtomicBool = AtomicBool::new(false);
static SERIAL: AtomicBool = AtomicBool::new(false);
/// `XCL_LATE_RELEASE_TOUCH=1` (off by default): `touched` re-marks a held object when XCL lets
/// go of a reference of its own. Off: XCL looks at the textures it keeps in step every frame
/// (a clone, then its Release), and a texture the title had let go of was touched again before
/// its grace was up, every time – never let go: GTA VI's world load piled up 8 GB of them in 16 s.
static TOUCH: AtomicBool = AtomicBool::new(false);
/// a bit per `Kind` (`kind as u32`) whose last Release is held
static DEFERRED: AtomicU32 = AtomicU32::new(0);
static GRACE_MS: AtomicU64 = AtomicU64::new(0);

/// The switches, read once (on a thread of Wine's: any call but a Release hook's), and – on the
/// Mac – the ledger's thread started.
pub fn init() {
    if SETTLED.load(Ordering::Acquire) {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let env = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string());
        let on = env("XCL_LATE_RELEASE").as_deref() != Some("0");
        let mac = crate::util::mac_host();
        // Resources always (but with XCL_LATE_RELEASE=0); heaps, descriptor heaps, pipelines,
        // allocators, lists, command signatures, query heaps and root signatures on the Mac
        // (XCL_LATE_RELEASE_ALL=0: not; =1: elsewhere too). Queues, fences, the device: never.
        let all = match env("XCL_LATE_RELEASE_ALL").as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => mac,
        };
        let mut mask = 1u32 << (Kind::Resource as u32);
        if all {
            for k in [Kind::Heap, Kind::DescriptorHeap, Kind::PipelineState, Kind::CommandAllocator, Kind::CommandList, Kind::DmaList, Kind::CommandSignature, Kind::QueryHeap, Kind::RootSignature] {
                mask |= 1 << (k as u32);
            }
        }
        let grace = env("XCL_LATE_RELEASE_GRACE_MS").and_then(|v| v.parse::<u64>().ok()).unwrap_or(if mac { 100 } else { 0 });
        TOUCH.store(env("XCL_LATE_RELEASE_TOUCH").as_deref() == Some("1"), Ordering::Relaxed);
        let mut serial = env("XCL_LATE_RELEASE_SERIAL").as_deref() == Some("1");
        if serial && mac && env("XCL_SERIALIZE_TILES").as_deref() == Some("1") {
            // (a submitter holds d3d_ops while it waits for the gate; the worker holds the gate
            // while a release unmaps tiles, which takes d3d_ops)
            crate::xlog_warn!("D3D12.X: XCL_LATE_RELEASE_SERIAL=1 is not taken with XCL_SERIALIZE_TILES=1 (they would wait for each other)");
            serial = false;
        }
        if serial {
            crate::xlog_info!("D3D12.X: deferred releases never overlap a submission (XCL_LATE_RELEASE_SERIAL=1)");
        }
        ON.store(on, Ordering::Relaxed);
        MAC.store(mac, Ordering::Relaxed);
        SERIAL.store(serial, Ordering::Relaxed);
        DEFERRED.store(if on { mask } else { 0 }, Ordering::Relaxed);
        GRACE_MS.store(grace, Ordering::Relaxed);
        SETTLED.store(true, Ordering::Release);
        if on && mac {
            start_worker();
        }
    });
}

/// Whether last releases are held (`XCL_LATE_RELEASE=0` turns it off). (Not from a hook.)
pub fn enabled() -> bool {
    init();
    ON.load(Ordering::Relaxed)
}

/// Whether the last Release of an adopted object of `kind` is held here (atomics only: a hook
/// asks; before `init`, nothing is).
pub fn defers(kind: Kind) -> bool {
    SETTLED.load(Ordering::Acquire) && DEFERRED.load(Ordering::Relaxed) & (1 << (kind as u32)) != 0
}

/// Whether XCL runs on a Mac (atomics only; false before `init`).
pub fn mac() -> bool {
    MAC.load(Ordering::Relaxed)
}

/// How long an entry waits after its mark passed: 100 ms on the Mac, none elsewhere
/// (`XCL_LATE_RELEASE_GRACE_MS` sets it).
fn grace() -> Duration {
    Duration::from_millis(GRACE_MS.load(Ordering::Relaxed))
}

/// `XCL_LATE_RELEASE_SERIAL=1` (an experiment, off by default): the worker's final releases
/// never overlap a submission – it skips a tick while one is in progress, and a submission
/// waits for at most one batch of releases.
fn serial() -> bool {
    SERIAL.load(Ordering::Relaxed)
}

/// submissions hold it shared, the worker's releases exclusively (`serial`)
static GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// signals `v` on the queue (the pointer `submit` was given) after a submission
type SignalFn = Box<dyn Fn(*mut c_void, u64) + Send + Sync>;

/// A queue's clock.
pub struct Clock {
    key: usize,
    /// the last value reserved: by `submit` for queues of XCL's own fence, by the owner for
    /// external clocks (published before each driver call that is signalled after)
    reserved: Reserved,
    /// the value the GPU has reached
    progress: Box<dyn Fn() -> u64 + Send + Sync>,
    /// None: the owner signals
    signal: Option<SignalFn>,
    /// submissions to one queue reserve and signal in order
    submits: Mutex<()>,
}

enum Reserved {
    Own(AtomicU64),
    External(&'static AtomicU64),
}

impl Reserved {
    fn get(&self) -> &AtomicU64 {
        match self {
            Reserved::Own(a) => a,
            Reserved::External(a) => a,
        }
    }
}

/// An append-only table of clocks, read without a lock.
pub struct Clocks {
    list: [OnceLock<Clock>; MAX_CLOCKS],
    n: AtomicUsize,
    adding: Mutex<()>,
}

impl Clocks {
    pub const fn new() -> Self {
        Clocks { list: [const { OnceLock::new() }; MAX_CLOCKS], n: AtomicUsize::new(0), adding: Mutex::new(()) }
    }

    fn len(&self) -> usize {
        self.n.load(Ordering::Acquire)
    }

    fn get(&self, i: usize) -> Option<&Clock> {
        self.list.get(i)?.get()
    }

    fn find(&self, key: usize) -> Option<&Clock> {
        (0..self.len()).filter_map(|i| self.get(i)).find(|c| c.key == key)
    }

    /// Adds `c` unless a clock of its key is there (a queue at the address of one that went goes
    /// on with its clock: the values only grow). False: the table is full.
    fn add(&self, c: Clock) -> bool {
        let _g = self.adding.lock().unwrap_or_else(|e| e.into_inner());
        if self.find(c.key).is_some() {
            return true;
        }
        let i = self.len();
        if i >= MAX_CLOCKS {
            return false;
        }
        let _ = self.list[i].set(c);
        self.n.store(i + 1, Ordering::Release);
        true
    }

    /// The value reserved on every clock now (index = clock index; 0 = nothing to wait for).
    /// Lock-free and no driver call: safe inside a driver call that releases objects.
    pub fn mark(&self) -> Arc<Mark> {
        let values = (0..self.len()).map(|i| self.get(i).map_or(0, |c| c.reserved.get().load(Ordering::SeqCst))).collect();
        Arc::new(Mark { values })
    }

    /// The value each clock has reached (read once per drain).
    pub fn progress(&self) -> Progress {
        Progress((0..self.len()).map(|i| self.get(i).map_or(u64::MAX, |c| (c.progress)())).collect())
    }

    pub fn passed(&self, m: &Mark) -> bool {
        self.progress().passed(m)
    }

    /// `f` (a submission to the queue `key`) with a value reserved before and signalled after
    /// it; a submission nested on this thread in another to the same queue is covered by the
    /// outer one's value.
    pub fn submit<R>(&self, key: usize, f: impl FnOnce() -> R) -> R {
        let Some(c) = self.find(key) else {
            note_unknown(key);
            return f();
        };
        let Some(signal) = c.signal.as_ref() else { return f() };
        if IN_SUBMIT.with(|s| s.borrow().contains(&key)) {
            return f();
        }
        // (the worker never waits for this: it only tries – no submission waits behind a
        // writer that waits)
        let _gate = serial().then(|| GATE.read().unwrap_or_else(|e| e.into_inner()));
        let _order = c.submits.lock().unwrap_or_else(|e| e.into_inner());
        let v = c.reserved.get().fetch_add(1, Ordering::SeqCst) + 1;
        IN_SUBMIT.with(|s| s.borrow_mut().push(key));
        struct Out(usize);
        impl Drop for Out {
            fn drop(&mut self) {
                IN_SUBMIT.with(|s| {
                    let mut s = s.borrow_mut();
                    if let Some(i) = s.iter().rposition(|&k| k == self.0) {
                        s.remove(i);
                    }
                });
            }
        }
        let r = {
            let _out = Out(key);
            f()
        };
        signal(key as *mut c_void, v);
        r
    }
}

/// A submission to a queue without a clock: said once per queue, for the log.
fn note_unknown(key: usize) {
    static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() < 16 && !g.contains(&key) {
        g.push(key);
        crate::xlog_warn!("D3D12.X: a submission to queue {key:#x}, which XCL made no clock for – deferred releases do not wait for its work");
    }
}

thread_local! {
    /// queues this thread is submitting to (`submit`)
    static IN_SUBMIT: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// The value to reach on each clock (by clock index; clocks added later are not waited for).
#[derive(Debug)]
pub struct Mark {
    values: Box<[u64]>,
}

impl Mark {
    fn passed_at(&self, progress: &[u64]) -> bool {
        self.values.iter().enumerate().all(|(i, &v)| v == 0 || progress.get(i).is_none_or(|&p| p >= v))
    }
}

/// What every clock has reached, read once for many marks.
pub struct Progress(Vec<u64>);

impl Progress {
    pub fn passed(&self, m: &Mark) -> bool {
        m.passed_at(&self.0)
    }
}

static CLOCKS: Clocks = Clocks::new();

/// A queue made through the adopted device: XCL's fence on it, signalled after each submission
/// (`submit`). The clock keeps the fence, not the queue (a queue the title releases goes; the
/// work submitted to it, the signal last, still runs).
pub unsafe fn register_queue(queue: *mut c_void) {
    // (in the unit tests a queue made through a hook gets no clock: a test that leaves its
    // queue stalled would hold back every other test's marks; tests that want one ask for it)
    #[cfg(not(test))]
    register_queue_now(queue);
    #[cfg(test)]
    let _ = queue;
}

unsafe fn register_queue_now(queue: *mut c_void) {
    if queue.is_null() || !enabled() {
        return;
    }
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return };
    let mut dev: Option<ID3D12Device> = None;
    if q.GetDevice(&mut dev).is_err() {
        return;
    }
    let Some(fence) = dev.and_then(|d| d.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()) else { return };
    static SIGNAL: OnceLock<usize> = OnceLock::new();
    let slot = *SIGNAL.get_or_init(|| super::layout::find("ID3D12CommandQueue").and_then(|i| super::layout::slot(i, "Signal")).unwrap_or(14));
    let ff = fence.into_raw() as usize;
    let progress = move || {
        let raw = ff as *mut c_void;
        ID3D12Fence::from_raw_borrowed(&raw).map_or(u64::MAX, |f| f.GetCompletedValue())
    };
    let signal = move |qr: *mut c_void, v: u64| {
        // the queue's own Signal, not a hook of XCL's (nothing of the title's to note)
        let s: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> i32 = if super::real::is_adopted(qr) {
            std::mem::transmute(super::real::orig_fn(qr, slot))
        } else {
            std::mem::transmute(*(*(qr as *const *const usize)).add(slot))
        };
        let hr = s(qr, ff as *mut c_void, v);
        if hr < 0 {
            static FAILED: std::sync::Once = std::sync::Once::new();
            FAILED.call_once(|| crate::xlog_warn!("D3D12.X: deferred releases: Signal on queue {:#x} failed ({hr:#x})", qr as usize));
        }
    };
    let added = CLOCKS.add(Clock {
        key: queue as usize,
        reserved: Reserved::Own(AtomicU64::new(0)),
        progress: Box::new(progress),
        signal: Some(Box::new(signal)),
        submits: Mutex::new(()),
    });
    if !added {
        static FULL: std::sync::Once = std::sync::Once::new();
        FULL.call_once(|| crate::xlog_warn!("D3D12.X: more than {MAX_CLOCKS} queues – later ones are not waited for by deferred releases"));
        // (the fence stays: a few bytes)
        return;
    }
    let n = CLOCKS.len();
    if n <= 16 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: queue {:#x} has a clock for deferred releases ({n} clocks)", queue as usize);
    }
}

/// A queue whose owner signals its own fence after its driver calls and publishes the value it
/// will signal in `reserved` before each of them (the sparse windows' queue).
pub unsafe fn register_external(queue: usize, fence: &ID3D12Fence, reserved: &'static AtomicU64) {
    if !enabled() {
        return;
    }
    let ff = fence.clone().into_raw() as usize;
    let progress = move || {
        let raw = ff as *mut c_void;
        ID3D12Fence::from_raw_borrowed(&raw).map_or(u64::MAX, |f| f.GetCompletedValue())
    };
    CLOCKS.add(Clock { key: queue, reserved: Reserved::External(reserved), progress: Box::new(progress), signal: None, submits: Mutex::new(()) });
}

/// `f`, a submission to `queue`, ordered against the marks (see the module notes).
pub fn submit<R>(queue: *mut c_void, f: impl FnOnce() -> R) -> R {
    if !enabled() {
        return f();
    }
    CLOCKS.submit(queue as usize, f)
}

/// The mark of now (lock-free).
pub fn mark() -> Arc<Mark> {
    CLOCKS.mark()
}

/// What every queue has reached now.
pub fn progress() -> Progress {
    CLOCKS.progress()
}

/// Whether every queue is past `m`.
pub fn passed(m: &Mark) -> bool {
    CLOCKS.passed(m)
}

// --- the objects held -------------------------------------------------------------------

struct Entry {
    ptr: usize,
    kind: Kind,
    mark: Arc<Mark>,
    passed_at: Option<Instant>,
    /// its place in the ledger (`Ledger::live`, `Ledger::moved`)
    seq: u64,
}

impl Entry {
    fn new(ptr: usize, kind: Kind, mark: Arc<Mark>) -> Self {
        Entry { ptr, kind, mark, passed_at: None, seq: 0 }
    }
}

/// Entries in the order they were held (marks only grow along it).
#[derive(Default)]
struct Ledger {
    q: VecDeque<Entry>,
    /// object → the entry that holds its reference
    live: std::collections::HashMap<usize, u64>,
    /// entries whose reference went on to a later one (`touch`): let go of without a Release
    moved: std::collections::HashSet<u64>,
    next: u64,
}

impl Ledger {
    /// `e` holds a reference of its object.
    fn add(&mut self, mut e: Entry) {
        e.seq = self.next;
        self.next += 1;
        self.live.insert(e.ptr, e.seq);
        self.q.push_back(e);
    }

    /// XCL let go of a reference of its own to `e.ptr` after work of its own on it (an upload,
    /// a read-back): if a reference of the object is held here, it waits for `e.mark` now – its
    /// entry goes to the back with it (the earlier one is let go of without a Release).
    fn touch(&mut self, e: Entry) {
        if let Some(&old) = self.live.get(&e.ptr) {
            self.moved.insert(old);
            self.add(e);
        }
    }

    /// The entries that can go now: passed, `grace` ago at least, at most `cap`, in order.
    fn drain(&mut self, progress: &Progress, now: Instant, grace: Duration, cap: usize) -> Vec<(usize, Kind)> {
        for e in self.q.iter_mut() {
            if e.passed_at.is_some() || self.moved.contains(&e.seq) {
                continue;
            }
            if !progress.passed(&e.mark) {
                break;
            }
            e.passed_at = Some(now);
        }
        let mut out = Vec::new();
        while out.len() < cap {
            let Some(e) = self.q.front() else { break };
            if self.moved.remove(&e.seq) {
                self.q.pop_front();
                continue;
            }
            match e.passed_at {
                Some(t) if now.duration_since(t) >= grace => {
                    let e = self.q.pop_front().unwrap();
                    if self.live.get(&e.ptr) == Some(&e.seq) {
                        self.live.remove(&e.ptr);
                    }
                    out.push((e.ptr, e.kind));
                }
                _ => break,
            }
        }
        out
    }
}

static LEDGER: Mutex<Option<Ledger>> = Mutex::new(None);
/// entries held so far and let go (for the log)
static HELD: AtomicU64 = AtomicU64::new(0);
static GONE: AtomicU64 = AtomicU64::new(0);

// --- the ring a hook puts a held reference in -------------------------------------------
//
// Atomics only (see the switches): a hook takes the next slot, writes the object, its kind and
// the value reserved on each clock (its mark), and publishes it; the ledger's thread takes the
// slots in order. A slot still full (the ring went round before the thread emptied it – it does
// every tick, whatever the grace) is waited for.

const RING: usize = 4096;
const EMPTY: u8 = 0;
const WRITING: u8 = 1;
const FULL: u8 = 2;

struct Slot {
    state: AtomicU8,
    ptr: AtomicUsize,
    kind: AtomicU8,
    /// a touch (`Ledger::touch`), not a hold
    touch: AtomicBool,
    clocks: AtomicU8,
    values: [AtomicU64; MAX_CLOCKS],
}

impl Slot {
    const fn new() -> Self {
        Slot { state: AtomicU8::new(EMPTY), ptr: AtomicUsize::new(0), kind: AtomicU8::new(0), touch: AtomicBool::new(false), clocks: AtomicU8::new(0), values: [const { AtomicU64::new(0) }; MAX_CLOCKS] }
    }
}

/// The ring: slots, the next one a hook takes, the next one the ledger's thread takes.
struct Ring {
    slots: [Slot; RING],
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl Ring {
    const fn new() -> Self {
        Ring { slots: [const { Slot::new() }; RING], head: AtomicUsize::new(0), tail: AtomicUsize::new(0) }
    }

    /// `ptr` (of `kind`) with the mark of now on `clocks` (any thread): held, or touched.
    fn put(&self, clocks: &Clocks, ptr: usize, kind: Kind, touch: bool) {
        let s = &self.slots[self.head.fetch_add(1, Ordering::AcqRel) % RING];
        while s.state.compare_exchange(EMPTY, WRITING, Ordering::Acquire, Ordering::Relaxed).is_err() {
            std::hint::spin_loop();
        }
        s.ptr.store(ptr, Ordering::Relaxed);
        s.kind.store(kind as u8, Ordering::Relaxed);
        s.touch.store(touch, Ordering::Relaxed);
        let n = clocks.len().min(MAX_CLOCKS);
        for (i, v) in s.values.iter().enumerate().take(n) {
            v.store(clocks.get(i).map_or(0, |c| c.reserved.get().load(Ordering::SeqCst)), Ordering::Relaxed);
        }
        s.clocks.store(n as u8, Ordering::Relaxed);
        s.state.store(FULL, Ordering::Release);
    }

    /// The entries in order, up to the first one not written yet (one thread at a time), each
    /// with whether it is a touch.
    fn take(&self, into: &mut Vec<(Entry, bool)>) {
        loop {
            let t = self.tail.load(Ordering::Relaxed);
            let s = &self.slots[t % RING];
            if s.state.load(Ordering::Acquire) != FULL {
                return;
            }
            let n = s.clocks.load(Ordering::Relaxed) as usize;
            let values: Box<[u64]> = s.values[..n].iter().map(|v| v.load(Ordering::Relaxed)).collect();
            let kind = kind_of(s.kind.load(Ordering::Relaxed));
            into.push((Entry::new(s.ptr.load(Ordering::Relaxed), kind, Arc::new(Mark { values })), s.touch.load(Ordering::Relaxed)));
            s.state.store(EMPTY, Ordering::Release);
            self.tail.store(t + 1, Ordering::Relaxed);
        }
    }
}

static HELD_RING: Ring = Ring::new();

/// How many references of objects of each hash the ledger may hold (a few false positives:
/// shared counters) – a hook asks it before it touches (atomics only).
static MAYBE_HELD: [AtomicU16; 1 << 14] = [const { AtomicU16::new(0) }; 1 << 14];

fn held_slot(ptr: usize) -> &'static AtomicU16 {
    &MAYBE_HELD[((ptr >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 50) as usize]
}

/// XCL let go of a reference of its own to `ptr` (of `kind`), and one is left – maybe the
/// ledger's: the work XCL submitted on it so far is waited for too (`Ledger::touch`). Any thread
/// (atomics only); on the Mac.
pub fn touched(ptr: usize, kind: Kind) {
    if TOUCH.load(Ordering::Relaxed) && mac() && held_slot(ptr).load(Ordering::Relaxed) != 0 {
        TOUCHES.fetch_add(1, Ordering::Relaxed);
        HELD_RING.put(&CLOCKS, ptr, kind, true);
    }
}

static TOUCHES: AtomicU64 = AtomicU64::new(0);

/// (references held so far, let go so far, held now) – for the activity log.
pub fn stats() -> (u64, u64, usize) {
    let backlog = HELD_RING.head.load(Ordering::Relaxed).saturating_sub(HELD_RING.tail.load(Ordering::Relaxed));
    let ledger = LEDGER.try_lock().ok().and_then(|g| g.as_ref().map(|l| l.q.len().saturating_sub(l.moved.len()))).unwrap_or(0);
    (HELD.load(Ordering::Relaxed), GONE.load(Ordering::Relaxed), ledger + backlog)
}

/// The kinds that can be held, by `kind as u8`.
fn kind_of(k: u8) -> Kind {
    [Kind::Resource, Kind::Heap, Kind::DescriptorHeap, Kind::PipelineState, Kind::CommandAllocator, Kind::CommandList, Kind::DmaList, Kind::CommandSignature, Kind::QueryHeap, Kind::RootSignature]
        .into_iter()
        .find(|&x| x as u8 == k)
        .unwrap_or(Kind::Resource)
}

/// `ptr` (an adopted object of `kind`) holds one reference that is now this module's: its last
/// (`real::hooked_release`). Any thread – a hook's (atomics only on the Mac).
pub unsafe fn hold(ptr: usize, kind: Kind) {
    put(ptr, kind);
}

/// `obj` (an object of XCL's own, adopted or not, of `kind`; its last reference) goes once the
/// GPU is past the work submitted so far.
pub unsafe fn defer(obj: usize, kind: Kind) {
    if obj == 0 {
        return;
    }
    if !enabled() {
        // its Release as it is (a hook of XCL's for an adopted object)
        let raw = obj as *mut c_void;
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(raw as *const *const usize)).add(2));
        f(raw);
        return;
    }
    put(obj, kind);
}

unsafe fn put(ptr: usize, kind: Kind) {
    HELD.fetch_add(1, Ordering::Relaxed);
    if mac() {
        // (the ledger's thread runs since `init`)
        held_slot(ptr).fetch_add(1, Ordering::Relaxed);
        HELD_RING.put(&CLOCKS, ptr, kind, false);
        return;
    }
    // elsewhere (every thread is one of Windows' own): with nothing in flight it goes before
    // this returns (a title that frees the memory under a resource right after its last Release
    // finds it unpinned, as before)
    let e = Entry::new(ptr, kind, mark());
    if grace().is_zero() && passed(&e.mark) && LEDGER.lock().unwrap().as_ref().is_none_or(|l| l.q.is_empty()) {
        GONE.fetch_add(1, Ordering::Relaxed);
        super::real::release_held(ptr, kind);
        return;
    }
    LEDGER.lock().unwrap().get_or_insert_with(Ledger::default).add(e);
    start_worker();
}

fn start_worker() {
    // A thread of its own lets the held ones go: the title may release a resource and then
    // wait for its memory without another submit.
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("xcl-late-release".into()).spawn(|| loop {
            std::thread::sleep(TICK);
            unsafe { drain() };
        }) {
            crate::xlog_warn!("D3D12.X: could not start the deferred release worker: {e}");
        }
    });
}

/// Release what is past its mark (the worker; on Windows also after a present).
pub unsafe fn drain_known(_seal_now: bool) {
    if !crate::util::mac_host() {
        drain();
    }
}

unsafe fn drain() {
    // (`serial`: a submission in progress – the next tick)
    let _gate = if serial() {
        match GATE.try_write() {
            Ok(g) => Some(g),
            Err(_) => return,
        }
    } else {
        None
    };
    let gone = {
        let mut g = LEDGER.lock().unwrap();
        let l = g.get_or_insert_with(Ledger::default);
        let mut taken = Vec::new();
        HELD_RING.take(&mut taken);
        for (e, touch) in taken {
            if touch {
                l.touch(e);
            } else {
                l.add(e);
            }
        }
        if l.q.is_empty() {
            return;
        }
        let gone = l.drain(&CLOCKS.progress(), Instant::now(), grace(), MAX_PER_TICK);
        let (before, after) = {
            let n = gone.len() as u64;
            let after = GONE.fetch_add(n, Ordering::Relaxed) + n;
            (after - n, after)
        };
        // (for the log: how many went so far, and how many wait – each time the count doubles)
        if after >= 1024 && (after.ilog2() != before.max(1).ilog2()) {
            crate::xlog_info!(
                "D3D12.X: deferred releases: {after} let go of {} held so far, {} waiting (grace {} ms, {} clocks)",
                HELD.load(Ordering::Relaxed),
                l.q.len(),
                grace().as_millis(),
                CLOCKS.len()
            );
        }
        gone
    };
    // (outside the lock: a release may end other objects, whose releases come back here)
    for (ptr, kind) in gone {
        if mac() {
            let _ = held_slot(ptr).fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
        }
        super::real::release_held(ptr, kind);
    }
}

// --- one last-reference test at a time per object -----------------------------------------

const STRIPES: usize = 64;
static STRIPE: [AtomicBool; STRIPES] = [const { AtomicBool::new(false) }; STRIPES];

/// While it lives, no other thread runs the last-reference test of an object of the same stripe.
pub struct Stripe(Option<usize>);

impl Drop for Stripe {
    fn drop(&mut self) {
        if let Some(i) = self.0 {
            STRIPE[i].store(false, Ordering::Release);
        }
    }
}

/// The stripe of `ptr`: a spin lock (atomics only – any thread, see the switches). A release
/// nested in another on the same stripe (an object's end releasing another under it) cannot
/// tell itself from another thread's: after a while it goes on without the stripe.
pub fn stripe(ptr: usize) -> Stripe {
    let i = ((ptr >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize;
    for _ in 0..(1 << 20) {
        if STRIPE[i].compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            return Stripe(Some(i));
        }
        std::hint::spin_loop();
    }
    Stripe(None)
}

/// Tests that take marks of the process's clocks run one at a time (a mark in flight of one
/// test holds back the others').
#[cfg(test)]
pub static TEST_CLOCKS: Mutex<()> = Mutex::new(());

/// A mark no queue has passed, and what lets it pass – when called, or dropped (a test that
/// fails before must not leave work in flight for the next ones): a test's stand-in for work in
/// flight.
#[cfg(test)]
pub fn test_mark_in_flight() -> (Arc<Mark>, TestWork) {
    static N: AtomicUsize = AtomicUsize::new(0);
    let done: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
    let reserved: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(1)));
    let key = 0x7E57_0000 + N.fetch_add(1, Ordering::Relaxed);
    assert!(CLOCKS.add(Clock { key, reserved: Reserved::External(reserved), progress: Box::new(|| done.load(Ordering::SeqCst)), signal: None, submits: Mutex::new(()) }));
    (mark(), TestWork(done))
}

/// Work in flight of a test (`test_mark_in_flight`): done when called or dropped.
#[cfg(test)]
pub struct TestWork(&'static AtomicU64);

#[cfg(test)]
impl TestWork {
    pub fn done(&self) {
        self.0.store(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
impl Drop for TestWork {
    fn drop(&mut self) {
        self.done();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32};

    /// A clock on counters: `done` is what the "GPU" reached, `signals` what was signalled.
    fn clock(c: &Clocks, key: usize, done: &'static AtomicU64, signals: &'static Mutex<Vec<u64>>) {
        assert!(c.add(Clock {
            key,
            reserved: Reserved::Own(AtomicU64::new(0)),
            progress: Box::new(move || done.load(Ordering::SeqCst)),
            signal: Some(Box::new(move |_, v| signals.lock().unwrap().push(v))),
            submits: Mutex::new(()),
        }));
    }

    fn leak_u64() -> &'static AtomicU64 {
        Box::leak(Box::new(AtomicU64::new(0)))
    }

    fn leak_signals() -> &'static Mutex<Vec<u64>> {
        Box::leak(Box::new(Mutex::new(Vec::new())))
    }

    /// A mark taken inside a submission waits for that submission: D3DMetal's release from
    /// inside ExecuteCommandLists, without D3DMetal.
    #[test]
    fn a_mark_taken_inside_a_submit_waits_for_that_submit() {
        let c = Clocks::new();
        let (done, signals) = (leak_u64(), leak_signals());
        clock(&c, 1, done, signals);
        let inside = c.submit(1, || c.mark());
        assert_eq!(*signals.lock().unwrap(), vec![1], "signalled after the submission");
        assert!(!c.passed(&inside), "the submission's work is still in flight");
        done.store(1, Ordering::SeqCst);
        assert!(c.passed(&inside));
    }

    /// A mark waits for every queue; an idle queue and one added later hold nothing back.
    #[test]
    fn a_mark_waits_for_every_queue_and_only_for_work_before_it() {
        let c = Clocks::new();
        let (da, db, sa, sb) = (leak_u64(), leak_u64(), leak_signals(), leak_signals());
        clock(&c, 1, da, sa);
        clock(&c, 2, db, sb);
        let idle = c.mark();
        assert!(c.passed(&idle), "queues made but not submitted to hold nothing back");
        c.submit(1, || ());
        c.submit(2, || ());
        let m = c.mark();
        assert_eq!(m.values.as_ref(), &[1, 1]);
        da.store(1, Ordering::SeqCst);
        assert!(!c.passed(&m), "queue 2 is still busy");
        db.store(1, Ordering::SeqCst);
        assert!(c.passed(&m));
        // work submitted after the mark does not hold it back; a queue added later neither
        c.submit(1, || ());
        let (dc, sc) = (leak_u64(), leak_signals());
        clock(&c, 3, dc, sc);
        c.submit(3, || ());
        assert!(c.passed(&m));
        assert!(!c.passed(&c.mark()), "queue 1's second submission and queue 3's first are pending");
        // a queue at the address of one that went goes on with its clock
        let (dd, sd) = (leak_u64(), leak_signals());
        clock(&c, 1, dd, sd);
        assert_eq!(c.len(), 3);
    }

    /// A submission nested in another to the same queue on one thread reserves nothing more;
    /// two threads submitting to one queue signal strictly increasing values.
    #[test]
    fn submissions_signal_in_order() {
        let c = Clocks::new();
        let (done, signals) = (leak_u64(), leak_signals());
        clock(&c, 1, done, signals);
        c.submit(1, || c.submit(1, || ()));
        assert_eq!(*signals.lock().unwrap(), vec![1]);
        let c = Arc::new(c);
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let c = c.clone();
                std::thread::spawn(move || {
                    for _ in 0..500 {
                        c.submit(1, std::hint::spin_loop);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let s = signals.lock().unwrap();
        assert_eq!(s.len(), 2001);
        assert!(s.windows(2).all(|w| w[1] == w[0] + 1), "values go up one by one, in order");
    }

    /// Entries go in the order they were held, once passed and `grace` ago, at most `cap` at once.
    #[test]
    fn entries_go_in_order_after_grace_and_a_few_at_a_time() {
        let mut l = Ledger::default();
        let m = |v: u64| Arc::new(Mark { values: vec![v].into_boxed_slice() });
        let p = |v: u64| Progress(vec![v]);
        for k in 0..100 {
            l.add(Entry::new(k, Kind::Resource, m(1)));
        }
        l.add(Entry::new(1000, Kind::Heap, m(2)));
        let t0 = Instant::now();
        let g = Duration::from_millis(100);
        assert!(l.drain(&p(0), t0, g, 64).is_empty(), "not passed");
        assert!(l.drain(&p(1), t0, g, 64).is_empty(), "passed, but not grace ago");
        assert!(l.drain(&p(1), t0 + g - Duration::from_millis(1), g, 64).is_empty(), "1 ms short of the grace");
        let first = l.drain(&p(1), t0 + g, g, 64);
        assert_eq!(first, (0..64).map(|k| (k, Kind::Resource)).collect::<Vec<_>>());
        let rest = l.drain(&p(1), t0 + g, g, 64);
        assert_eq!(rest.len(), 36);
        assert!(l.drain(&p(1), t0 + 3 * g, g, 64).is_empty(), "the last one waits for its own mark");
        assert!(l.drain(&p(2), t0 + 3 * g, g, 64).is_empty(), "passed now: its grace starts");
        assert_eq!(l.drain(&p(2), t0 + 4 * g, g, 64), vec![(1000, Kind::Heap)]);
    }

    /// The last-reference test under the stripe: of two last-but-one releases at once, exactly
    /// one sees the count at 2 (as `real::hooked_release` does it).
    #[test]
    fn the_last_reference_test_is_not_raced() {
        for round in 0..2000 {
            let count = Arc::new(AtomicU32::new(2)); // the two holders' references
            let holds = Arc::new(AtomicU32::new(0));
            let go = Arc::new(AtomicBool::new(false));
            let threads: Vec<_> = (0..2)
                .map(|_| {
                    let (count, holds, go) = (count.clone(), holds.clone(), go.clone());
                    std::thread::spawn(move || {
                        while !go.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }
                        let _s = stripe(0x1234_5670);
                        // AddRef, compare with 2, Release (once: held; twice: not the last)
                        if count.fetch_add(1, Ordering::SeqCst) + 1 == 2 {
                            count.fetch_sub(1, Ordering::SeqCst);
                            holds.fetch_add(1, Ordering::SeqCst);
                        } else {
                            count.fetch_sub(2, Ordering::SeqCst);
                        }
                    })
                })
                .collect();
            go.store(true, Ordering::Release);
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(holds.load(Ordering::SeqCst), 1, "round {round}: exactly one hold");
            assert_eq!(count.load(Ordering::SeqCst), 1, "round {round}: the hold keeps the object");
        }
    }

    /// A stripe taken again on the same thread (a release nested in another) goes on after a
    /// while without it, and the stripe is free again once the first goes.
    #[test]
    fn a_stripe_taken_again_on_one_thread_goes_on() {
        let a = stripe(0x4000);
        let b = stripe(0x4000);
        assert!(b.0.is_none(), "no deadlock: the nested one goes on without the stripe");
        drop(b);
        drop(a);
        let c = stripe(0x4000);
        assert!(c.0.is_some());
    }

    /// The hook's path touches atomics only (see the switches). Many threads put held
    /// references in a ring at once; taken in order, each is there once, with the mark of
    /// when it was put.
    #[test]
    fn a_ring_takes_every_held_reference_with_its_mark() {
        let ring: &'static Ring = Box::leak(Box::new(Ring::new()));
        let clocks: &'static Clocks = Box::leak(Box::new(Clocks::new()));
        let (done, signals) = (leak_u64(), leak_signals());
        clock(clocks, 1, done, signals);
        clocks.submit(1, || ());
        let threads: Vec<_> = (0..4)
            .map(|t| {
                std::thread::spawn(move || {
                    for k in 0..(RING / 4 - 1) {
                        ring.put(clocks, 0x1000 * t + k, Kind::CommandList, false);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let mut q = Vec::new();
        ring.take(&mut q);
        assert_eq!(q.len(), 4 * (RING / 4 - 1));
        let mut seen: Vec<usize> = q.iter().map(|(e, _)| e.ptr).collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), q.len(), "each one once");
        assert!(q.iter().all(|(e, touch)| e.kind == Kind::CommandList && e.mark.values.as_ref() == [1] && !touch), "with the mark of when it was put");
        // round the ring again: the slots are free
        for k in 0..RING {
            ring.put(clocks, k, Kind::Heap, k % 2 == 0);
        }
        q.clear();
        ring.take(&mut q);
        assert_eq!(q.len(), RING);
        assert_eq!(q.iter().filter(|(_, touch)| *touch).count(), RING / 2);
    }

    /// XCL's own work on an object the title has released (an upload into a texture it let go
    /// of): the held reference waits for that work too – its entry goes to the back with the
    /// later mark, and the earlier one is let go of without a Release. A touch of an object not
    /// held changes nothing.
    #[test]
    fn a_touched_hold_waits_for_the_later_work() {
        let m = |v: u64| Arc::new(Mark { values: vec![v].into_boxed_slice() });
        let p = |v: u64| Progress(vec![v]);
        let mut l = Ledger::default();
        l.add(Entry::new(7, Kind::Resource, m(1)));
        l.add(Entry::new(8, Kind::Resource, m(1)));
        l.touch(Entry::new(9, Kind::Resource, m(5)));
        assert_eq!(l.q.len(), 2, "not held: no entry");
        l.touch(Entry::new(7, Kind::Resource, m(3)));
        let t0 = Instant::now();
        let g = Duration::from_millis(10);
        assert!(l.drain(&p(1), t0, g, 64).is_empty());
        assert_eq!(l.drain(&p(1), t0 + g, g, 64), vec![(8, Kind::Resource)], "the untouched one goes on its mark; 7's first entry goes without a Release");
        assert!(l.drain(&p(2), t0 + 3 * g, g, 64).is_empty(), "7 waits for its later work");
        assert!(l.drain(&p(3), t0 + 4 * g, g, 64).is_empty());
        assert_eq!(l.drain(&p(3), t0 + 5 * g, g, 64), vec![(7, Kind::Resource)], "once, on the later mark and its grace");
        assert!(l.q.is_empty() && l.live.is_empty() && l.moved.is_empty());
    }

    /// Which kinds wait: resources always (with the ledger on), the other GPU objects on the Mac.
    #[test]
    fn what_waits() {
        init();
        assert!(defers(Kind::Resource) == enabled());
        assert!(!defers(Kind::CommandQueue));
        assert!(!defers(Kind::Fence));
        assert!(!defers(Kind::Device));
        if crate::util::mac_host() && enabled() && std::env::var("XCL_LATE_RELEASE_ALL").is_err() {
            for k in [Kind::Heap, Kind::DescriptorHeap, Kind::PipelineState, Kind::CommandAllocator, Kind::CommandList, Kind::CommandSignature, Kind::QueryHeap, Kind::RootSignature] {
                assert!(defers(k), "{k:?} waits on the Mac");
            }
        }
    }

    /// On a real queue (GPU-gated): a resource held from inside a submission stays while the
    /// queue is stalled on a fence no one has signalled, and goes once the queue gets past the
    /// submission (and the grace).
    #[test]
    fn a_release_from_inside_a_stalled_submission_waits_for_it() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        if !enabled() {
            return;
        }
        let _one = TEST_CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            register_queue_now(queue.as_raw());
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            // (whatever happens below, the queue is not left stalled for the other tests)
            struct Open(ID3D12Fence);
            impl Drop for Open {
                fn drop(&mut self) {
                    unsafe {
                        let _ = self.0.Signal(1);
                    }
                }
            }
            let _open = Open(gate.clone());
            queue.Wait(&gate, 1).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 65536,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut res).unwrap();
            let res = res.unwrap();
            list.Close().unwrap();
            let lists = [Some(list.cast::<ID3D12CommandList>().unwrap())];
            let raw = res.as_raw();
            // the test's own reference stays (to look at the count); the ledger gets one
            let add: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(raw as *const *const usize)).add(1));
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(raw as *const *const usize)).add(2));
            let count = || {
                let n = add(raw);
                rel(raw);
                n - 1
            };
            add(raw);
            submit(queue.as_raw(), || {
                queue.ExecuteCommandLists(&lists);
                hold(raw as usize, Kind::Resource);
            });
            let t = Instant::now();
            while t.elapsed() < Duration::from_millis(300) {
                std::thread::sleep(Duration::from_millis(10));
                if !crate::util::mac_host() {
                    drain_known(false);
                }
                assert_eq!(count(), 2, "held while the queue is stalled before the submission");
            }
            gate.Signal(1).unwrap();
            let t = Instant::now();
            while count() != 1 {
                if !crate::util::mac_host() {
                    drain_known(false);
                }
                assert!(t.elapsed() < Duration::from_secs(10), "let go once the queue is past it");
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(t.elapsed() >= grace().saturating_sub(Duration::from_millis(5)), "not before the grace");
            drop(lists);
        }
    }
}
