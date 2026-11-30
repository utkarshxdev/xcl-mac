//! Write32/64BitValueBottomOfPipeX into memory the GPU does not see: done by the CPU once the GPU
//! has finished the work before them. CopyMemoryToMemoryX between two such places goes the same
//! way (`Write::Copy`).
//!
//! A console title marks its GPU progress with bottom-of-pipe writes into its own memory and
//! waits on them (a retail game: plain `VirtualAlloc` memory, outside XCL's unified memory).
//! The PC GPU cannot write there; dropped, the title waited for ever after its second frame.
//! Here each queue gets a fence of XCL's: after a submission whose lists carry such writes the
//! queue signals it, and a worker thread does the writes, in submission order, when the GPU is
//! there – what bottom of pipe means.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::Win32::System::Threading as th;

/// A bottom-of-pipe write into memory outside unified memory, applied by the CPU once the
/// queue's fence reaches the submission that recorded it.
#[derive(Clone)]
pub(super) enum Write {
    /// Immediate dwords to store starting at `va`.
    Immediate(usize, Vec<u32>),
    /// A 64-bit value resolved by the GPU into a persistently mapped READBACK buffer slot
    /// (`src`), copied atomically to `va` once the queue's fence completes. Holding `_buf` keeps
    /// the mapping alive until the worker finishes.
    ReadbackU64 { va: usize, src: usize, _buf: ID3D12Resource },
    /// CopyMemoryToMemoryX with neither end in unified memory: `len` bytes from `src`, read as
    /// the GPU would see them (`title_textures::read_memory`: a GPU view's pages where the CPU
    /// has them), to `dst` in the title's own memory
    Copy { dst: usize, src: usize, len: usize },
    /// Local fix: `len` bytes the GPU copied into a persistently mapped READBACK buffer (`src`:
    /// its mapped address), written to `dst` in the title's own memory once the queue is past
    /// the copy – CopyMemoryToMemoryX whose source is a PC resource standing for title memory.
    /// `_src` (that resource) stays until the copy ran: its last Release is then held against
    /// a mark taken after the list was submitted (`late_release`).
    ReadbackCopy { dst: usize, src: usize, len: usize, _buf: ID3D12Resource, _src: ID3D12Resource },
    /// Local fix: a title texture's subresources the GPU copied into a mapped READBACK buffer
    /// (`mapped`, one D3D12 footprint each, mip-major within an array slice), laid out again as
    /// the console has the texture in memory (`tex`), of which `len` bytes from `skip` go to `dst`.
    TextureReadback {
        dst: usize,
        len: usize,
        skip: usize,
        mapped: usize,
        footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
        mips: u32,
        array: u32,
        side: u32,
        tex: std::sync::Arc<crate::hle::xg::Texture>,
        _buf: ID3D12Resource,
        /// the texture copied out of (kept as `ReadbackCopy` keeps its source)
        _src: ID3D12Resource,
    },
}

/// copies done so far, and those whose source had no memory for some of its bytes (zeros)
static COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// (CopyMemoryToMemoryX copies done by the CPU, those with a source that was not all there)
pub fn copies() -> (u64, u64) {
    (COPIES[0].load(Ordering::Relaxed), COPIES[1].load(Ordering::Relaxed))
}

/// local diagnostic: where the worker is (0 waiting for a job, 1 waiting for the fence,
/// 2 immediate/readback writes, 3 copy: writable(), 4 copy: read_memory(), 5 copy: memcpy),
/// since when (ms of the log clock), and job counters – read by `probe_line`.
static PHASE: AtomicU32 = AtomicU32::new(0);
static PHASE_SINCE_MS: AtomicU64 = AtomicU64::new(0);
static JOBS_IN: AtomicU64 = AtomicU64::new(0);
static JOBS_DONE: AtomicU64 = AtomicU64::new(0);
static LAST_WANTED: AtomicU64 = AtomicU64::new(0);
static LAST_SEEN: AtomicU64 = AtomicU64::new(0);
static LAST_COPY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn phase(p: u32) {
    PHASE.store(p, Ordering::Relaxed);
    PHASE_SINCE_MS.store((crate::log::uptime() * 1000.0) as u64, Ordering::Relaxed);
}

/// One line for the local probe: the worker's phase and how long it has been in it.
pub(super) fn probe_line() -> String {
    let now = (crate::log::uptime() * 1000.0) as u64;
    let since = PHASE_SINCE_MS.load(Ordering::Relaxed);
    let names = ["idle", "fence-wait", "writes", "copy:writable", "copy:read_memory", "copy:memcpy"];
    let p = PHASE.load(Ordering::Relaxed) as usize;
    format!(
        "cpu_writes: {} for {:.1}s | jobs in {} done {} | fence wanted {} seen {} | copies {} | last copy {:#x}<-{:#x} ({:#x} B)",
        names.get(p).copied().unwrap_or("?"),
        now.saturating_sub(since) as f64 / 1000.0,
        JOBS_IN.load(Ordering::Relaxed),
        JOBS_DONE.load(Ordering::Relaxed),
        LAST_WANTED.load(Ordering::Relaxed),
        LAST_SEEN.load(Ordering::Relaxed),
        COPIES[0].load(Ordering::Relaxed),
        LAST_COPY[0].load(Ordering::Relaxed),
        LAST_COPY[1].load(Ordering::Relaxed),
        LAST_COPY[2].load(Ordering::Relaxed),
    )
}

struct Job {
    /// the queue the submission went to (its worker's key)
    queue: usize,
    fence: ID3D12Fence,
    value: u64,
    writes: Vec<Write>,
    /// signalled to `value` by the worker once the writes are done (jobs with a CPU copy, see
    /// `copy_ordered`)
    done: Option<ID3D12Fence>,
    /// the submission's lists and their last work, for a wait past `WAIT_MS` (`XCL_TRACE_GPU_STALL=1`;
    /// empty without it)
    lists: Vec<String>,
}

// SAFETY: the fence is a free-threaded COM object; the writes are plain data
unsafe impl Send for Job {}

/// queue → its fence and the last value signalled
struct QueueFence {
    fence: ID3D12Fence,
    value: u64,
    /// what the queue waits on after a submission with a CPU copy (made on first use)
    done: Option<ID3D12Fence>,
}

/// Local fix (`XCL_CPU_COPY_ORDERED`, on unless "0"): a submission whose lists carry a
/// CopyMemoryToMemoryX done by the CPU makes its queue wait – on the GPU timeline, right after
/// XCL's own signal – until the worker has done the copy. Without it the title saw its own
/// fence complete (the queue's later Signal) before the worker had written the destination, read
/// it too early and waited for ever: GTA VI 1.0.2.1 stopped submitting at its first loading
/// screen, right after "copied by the CPU once the GPU is there".
fn copy_ordered() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_CPU_COPY_ORDERED").map_or(true, |v| v.trim() != "0"))
}

unsafe impl Send for QueueFence {}

static FENCES: Mutex<Option<HashMap<usize, QueueFence>>> = Mutex::new(None);

/// how long the worker waits for one submission before it says so in the log (it goes on
/// waiting: writing early made the title see its work done and free what the GPU still used)
const WAIT_MS: u32 = 10_000;

/// Wait until `fence` reaches `value`. Every wake is checked against the fence: the event is
/// one per worker, and a completion asked for before (a wait that timed out) can set it late,
/// which let a later job write before its own submission had run. A removed device (the fence
/// reads all ones) or an event that cannot be armed ends the wait. Past the first `WAIT_MS`, with
/// `XCL_TRACE_GPU_STALL=1`, the queue's waits and the submission's lists are logged once (upstream
/// 9db0989).
unsafe fn wait_for_fence(fence: &ID3D12Fence, value: u64, event: windows_sys::Win32::Foundation::HANDLE, writes: usize, queue: usize, lists: &[String]) {
    let mut waited_ms = 0u64;
    loop {
        let now = fence.GetCompletedValue();
        if now >= value {
            return;
        }
        if fence.SetEventOnCompletion(value, HANDLE(event as *mut c_void)).is_err() {
            crate::xlog_warn!("D3D12.X: writes after the GPU: SetEventOnCompletion failed (fence at {now}, wanted {value}) – done now");
            return;
        }
        if th::WaitForSingleObject(event, WAIT_MS) == windows_sys::Win32::Foundation::WAIT_TIMEOUT && fence.GetCompletedValue() < value {
            waited_ms += WAIT_MS as u64;
            static LATE: AtomicU64 = AtomicU64::new(0);
            let k = LATE.fetch_add(1, Ordering::Relaxed) + 1;
            if k.is_power_of_two() {
                crate::xlog_warn!(
                    "D3D12.X: writes after the GPU: a queue has not got to its submission after {} s (fence at {}, wanted {value}; {writes} writes) – still waiting ({k} such waits so far)",
                    waited_ms / 1000,
                    fence.GetCompletedValue()
                );
            }
            if waited_ms == WAIT_MS as u64 && super::list_x::trace_gpu_stall() {
                super::list_x::log_gpu_stall(queue);
                for list in lists {
                    crate::xlog_warn!("D3D12.X: submission for fence {value}: {list}");
                }
            }
        }
    }
}

/// The worker of `queue`'s jobs: one per queue, so a queue that waits (on the GPU) for another
/// queue's copy is never held back by a job of its own queue's – one worker for every queue
/// made such a wait last until the 10 s timeout wrote early.
fn worker(queue: usize) -> Option<mpsc::Sender<Job>> {
    static W: Mutex<Option<HashMap<usize, mpsc::Sender<Job>>>> = Mutex::new(None);
    let mut g = W.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    if let Some(tx) = m.get(&queue) {
        return Some(tx.clone());
    }
    let (tx, rx) = mpsc::channel::<Job>();
    let spawned = std::thread::Builder::new().name(format!("xcl-cpu-writes-{queue:x}")).spawn(move || unsafe {
            let event = th::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            for job in rx {
                phase(1);
                LAST_WANTED.store(job.value, Ordering::Relaxed);
                wait_for_fence(&job.fence, job.value, event, job.writes.len(), job.queue, &job.lists);
                let seen = job.fence.GetCompletedValue();
                LAST_SEEN.store(seen, Ordering::Relaxed);
                phase(2);
                // a removed device (the fence reads all ones): its readbacks are invalid – the writes
                // are not done (upstream 9db0989) – and the title is stopped here with the report,
                // as at its next submit or present (`real::stop_if_device_removed`): a title waiting
                // on a marker of this job would not get there. (A device that still answers: the
                // writes are left out, as upstream does.)
                let writes: &[Write] = if seen == u64::MAX {
                    super::real::stop_if_device_removed();
                    static REMOVED: std::sync::Once = std::sync::Once::new();
                    REMOVED.call_once(|| crate::xlog_warn!("D3D12.X: writes after the GPU: the device was removed – the writes of its submissions are not done ({} in the first)", job.writes.len()));
                    &[]
                } else {
                    &job.writes
                };
                for w in writes {
                    match w {
                        Write::Immediate(va, words) => write_now(*va, words),
                        Write::ReadbackU64 { va, src, .. } => {
                            let value = (*(*src as *const AtomicU64)).load(Ordering::Acquire);
                            write_u64_now(*va, value);
                        }
                        Write::Copy { dst, src, len } => copy_now(*dst, *src, *len),
                        Write::TextureReadback { dst, len, skip, mapped, footprints, mips, array, side, tex, .. } => {
                            texture_readback(*dst, *len, *skip, *mapped, footprints, *mips, *array, *side, tex);
                        }
                        Write::ReadbackCopy { dst, src, len, .. } => {
                            if writable(*dst, *len) {
                                std::ptr::copy_nonoverlapping(*src as *const u8, *dst as *mut u8, *len);
                                let n = COPIES[0].fetch_add(1, Ordering::Relaxed);
                                if n < 4 {
                                    let data = std::slice::from_raw_parts(*src as *const u8, *len);
                                    let nonzero = data.iter().filter(|&&b| b != 0).count();
                                    let head: String = data.iter().take(32).map(|b| format!("{b:02x}")).collect();
                                    crate::xlog_info!("D3D12.X: GPU copy read back into {:#x} ({:#x} B, {nonzero} non-zero bytes): {head}", *dst, *len);
                                }
                            }
                        }
                    }
                }
                if let Some(done) = &job.done {
                    let _ = done.Signal(job.value);
                }
                JOBS_DONE.fetch_add(1, Ordering::Relaxed);
                phase(0);
            }
        });
    if let Err(e) = spawned {
        crate::xlog_error!("D3D12.X: no thread for the writes after the GPU: {e}");
        return None;
    }
    m.insert(queue, tx.clone());
    Some(tx)
}

/// local diagnostic: bottom-of-pipe writes dropped because their memory was not committed and
/// writable (the title then never sees its marker), logged for the first few
static DROPPED: AtomicU64 = AtomicU64::new(0);
fn note_dropped(kind: &str, va: usize, state: u32, protect: u32) {
    let k = DROPPED.fetch_add(1, Ordering::Relaxed);
    if k < 16 || k.is_power_of_two() {
        crate::xlog_warn!("D3D12.X: [diag] bottom-of-pipe {kind} to {va:#x} dropped (#{k}): state {state:#x} protect {protect:#x}");
    }
}

/// The dwords at `va`, if the memory is still there and writable.
unsafe fn write_now(va: usize, words: &[u32]) {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE_READWRITE};
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(va as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.State != MEM_COMMIT {
        note_dropped("dwords", va, m.State, m.Protect);
        return;
    }
    if m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0 || (m.BaseAddress as usize + m.RegionSize) < va + 4 * words.len() {
        note_dropped("dwords", va, m.State, m.Protect);
        return;
    }
    for (i, &w) in words.iter().enumerate() {
        (*((va + 4 * i) as *const AtomicU32)).store(w, Ordering::Release);
    }
}

/// An 8-byte aligned 64-bit value at `va`, if the memory is still there and writable.
unsafe fn write_u64_now(va: usize, value: u64) {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_READWRITE};
    let Some(end) = va.checked_add(8) else { return };
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(va as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.State != MEM_COMMIT {
        note_dropped("u64", va, m.State, m.Protect);
        return;
    }
    if m.Protect & PAGE_GUARD != 0 || m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0 || (m.BaseAddress as usize).saturating_add(m.RegionSize) < end {
        note_dropped("u64", va, m.State, m.Protect);
        return;
    }
    (*(va as *const AtomicU64)).store(value, Ordering::Release);
}

/// The texture the GPU copied out (`TextureReadback`) in the console's layout, then `len` bytes of
/// it from `skip` to `dst`.
#[allow(clippy::too_many_arguments)]
unsafe fn texture_readback(dst: usize, len: usize, skip: usize, mapped: usize, footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT], mips: u32, array: u32, side: u32, tex: &crate::hle::xg::Texture) {
    if !writable(dst, len) {
        return;
    }
    let size = tex.size() as usize;
    let Some(end) = skip.checked_add(len) else { return };
    if end > size {
        return;
    }
    let mut img = vec![0u8; size];
    let side = side.max(1) as usize;
    for slice in 0..array as usize {
        for mip in 0..mips as usize {
            let Some(fp) = footprints.get(mip + slice * mips as usize) else { continue };
            let w = (fp.Footprint.Width as usize).div_ceil(side);
            let h = (fp.Footprint.Height as usize).div_ceil(side);
            if w == 0 || h == 0 {
                continue;
            }
            let pitch = fp.Footprint.RowPitch as usize;
            // bytes per element: what a footprint row holds per element (rows are padded to 256)
            let e = pitch / w;
            let e = [16usize, 8, 4, 2, 1].into_iter().find(|&b| b <= e && w * b <= pitch).unwrap_or(1);
            let base = mapped + fp.Offset as usize;
            for y in 0..h {
                let row = (base + y * pitch) as *const u8;
                for x in 0..w {
                    let o = tex.element_offset(mip, x, y, slice) as usize;
                    if o + e <= size {
                        std::ptr::copy_nonoverlapping(row.add(x * e), img.as_mut_ptr().add(o), e);
                    }
                }
            }
        }
    }
    std::ptr::copy_nonoverlapping(img.as_ptr().add(skip), dst as *mut u8, len);
    let n = COPIES[0].fetch_add(1, Ordering::Relaxed);
    if n < 4 {
        let nonzero = img[skip..end].iter().filter(|&&b| b != 0).count();
        let head: String = img[skip..end].iter().take(32).map(|b| format!("{b:02x}")).collect();
        crate::xlog_info!("D3D12.X: texture read back into {dst:#x} ({len:#x} B from +{skip:#x} of {size:#x}; {nonzero} non-zero bytes): {head}");
    }
}

/// `len` bytes from `src` as the GPU would see them to `dst`, if `dst` is still writable.
unsafe fn copy_now(dst: usize, src: usize, len: usize) {
    LAST_COPY[0].store(dst as u64, Ordering::Relaxed);
    LAST_COPY[1].store(src as u64, Ordering::Relaxed);
    LAST_COPY[2].store(len as u64, Ordering::Relaxed);
    phase(3);
    if !writable(dst, len) {
        phase(2);
        return;
    }
    phase(4);
    let (data, all) = super::title_textures::read_memory(src, len);
    phase(5);
    {
        static SHOWN: AtomicU64 = AtomicU64::new(0);
        if SHOWN.fetch_add(1, Ordering::Relaxed) < 8 {
            let nonzero = data.iter().filter(|&&b| b != 0).count();
            let head: String = data.iter().take(64).map(|b| format!("{b:02x}")).collect();
            let before: String = std::slice::from_raw_parts(dst as *const u8, len.min(32)).iter().map(|b| format!("{b:02x}")).collect();
            crate::xlog_info!("D3D12.X: [diag] CPU copy {src:#x} → {dst:#x} ({len:#x} B): all source present {all}, {nonzero} non-zero bytes; dst before {before}; data {head}");
        }
    }
    std::ptr::copy_nonoverlapping(data.as_ptr(), dst as *mut u8, len);
    phase(2);
    let n = COPIES[0].fetch_add(1, Ordering::Relaxed);
    if !all && COPIES[1].fetch_add(1, Ordering::Relaxed) < 4 {
        crate::xlog_warn!("D3D12.X: CopyMemoryToMemoryX {src:#x} → {dst:#x} ({len:#x} bytes), copy #{n} by the CPU: part of the source has no memory (zeros there)");
    }
}

/// Whether `[va, va + bytes)` is memory the CPU can write for the GPU later.
pub(super) fn writable(va: usize, bytes: usize) -> bool {
    crate::hle::kernelx::lazy::ensure(va, bytes);
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE_READWRITE};
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let found = unsafe { VirtualQuery(va as *const c_void, &mut m, std::mem::size_of_val(&m)) } != 0;
    found
        && m.State == MEM_COMMIT
        && m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0
        && m.BaseAddress as usize + m.RegionSize >= va + bytes
}

/// `writes` of lists just submitted to `queue`: done when the GPU has finished them. `lists`: the
/// submission's lists for a wait that lasts (`XCL_TRACE_GPU_STALL=1`; empty without it).
pub(super) unsafe fn after(queue: *mut c_void, writes: Vec<Write>, lists: Vec<String>) {
    if writes.is_empty() || queue.is_null() {
        return;
    }
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return };
    let ordered = copy_ordered() && writes.iter().any(|w| matches!(w, Write::Copy { .. } | Write::ReadbackCopy { .. } | Write::TextureReadback { .. }));
    // (the job goes to its worker under FENCES, right after its value: two threads submitting to
    // one queue at once sent their jobs the other way round, and the worker waited for the later
    // value while the queue waited, on the GPU, for the earlier job's copy)
    let Some(tx) = worker(queue as usize) else { return };
    let (writes_n, sent) = {
        let mut g = FENCES.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        let entry = match m.entry(queue as usize) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                let mut dev: Option<ID3D12Device> = None;
                if q.GetDevice(&mut dev).is_err() {
                    return;
                }
                let Some(dev) = dev else { return };
                let Ok(fence) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else { return };
                v.insert(QueueFence { fence, value: 0, done: None })
            }
        };
        if ordered && entry.done.is_none() {
            let mut dev: Option<ID3D12Device> = None;
            if q.GetDevice(&mut dev).is_ok() {
                if let Some(dev) = dev {
                    entry.done = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok();
                }
            }
        }
        entry.value += 1;
        if q.Signal(&entry.fence, entry.value).is_err() {
            return;
        }
        let done = if ordered { entry.done.clone() } else { None };
        if let Some(d) = &done {
            // the queue goes on (and the title's own later signals complete) only once the
            // worker has done this submission's copy
            crate::waitwatch::note_gpu_wait("cpu copy landed", queue as usize, d, entry.value);
            if q.Wait(d, entry.value).is_err() {
                crate::xlog_warn!("D3D12.X: CPU copy: the queue cannot wait for it (Wait failed) – it may be seen late");
            } else {
                static FIRST_ORDERED: std::sync::Once = std::sync::Once::new();
                FIRST_ORDERED.call_once(|| crate::xlog_info!("D3D12.X: CPU copies are ordered on their queue: its later work waits until the copy has landed (XCL_CPU_COPY_ORDERED=0: not)"));
            }
        }
        let n = writes.len();
        JOBS_IN.fetch_add(1, Ordering::Relaxed);
        (n, tx.send(Job { queue: queue as usize, fence: entry.fence.clone(), value: entry.value, writes, done, lists }).is_ok())
    };
    static FIRST: std::sync::Once = std::sync::Once::new();
    if sent {
        FIRST.call_once(|| crate::xlog_info!("D3D12.X: bottom-of-pipe writes outside unified memory are done by the CPU after the GPU ({writes_n} in the first submission)"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    /// The value lands after the queue has done what came before it.
    #[test]
    fn writes_land_after_the_queue() {
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.unwrap();
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let cell = Box::new([0u32; 2]);
            let va = cell.as_ptr() as usize;
            assert!(writable(va, 8));
            // (and a copy between two places the GPU does not see, after the words)
            let from = Box::new([0x1111_2222u32, 0x3333_4444, 0x5555_6666]);
            let to = Box::new([0u32; 3]);
            let (src, dst) = (from.as_ptr() as usize, to.as_ptr() as usize);
            after(q.as_raw(), vec![Write::Immediate(va, vec![7, 9]), Write::Copy { dst, src, len: 12 }], Vec::new());
            let t = std::time::Instant::now();
            while (*((dst + 8) as *const AtomicU32)).load(Ordering::Acquire) != 0x5555_6666 {
                assert!(t.elapsed().as_secs() < 5, "never written");
                std::thread::yield_now();
            }
            assert_eq!(*cell, [7, 9]);
            assert_eq!(*to, *from);
        }
    }

    /// (upstream 9db0989) A queue whose fence has not got to its submission keeps that submission's
    /// writes pending – never written early – while another queue's land: each queue has its own
    /// worker (`worker`).
    #[test]
    fn stalled_queue_keeps_writes_pending_without_blocking_other_queues() {
        use std::time::{Duration, Instant};
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
            let dev = dev.unwrap();
            let held: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let done: ID3D12Fence = dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).unwrap();
            let cell = || Box::leak(Box::new(AtomicU32::new(0))) as &AtomicU32;
            let first = cell();
            let second = cell();
            // (each fence stands for a queue of its own: the worker's key)
            let job = |fence: &ID3D12Fence, at: &AtomicU32| Job {
                queue: fence.as_raw() as usize,
                fence: fence.clone(),
                value: 1,
                writes: vec![Write::Immediate(at.as_ptr() as usize, vec![1])],
                done: None,
                lists: Vec::new(),
            };
            let enqueue = |j: Job| worker(j.queue).expect("no worker").send(j).unwrap();
            enqueue(job(&held, first));
            enqueue(job(&done, second));
            let wait = |at: &AtomicU32| {
                let start = Instant::now();
                while at.load(Ordering::Acquire) == 0 && start.elapsed() < Duration::from_secs(2) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                at.load(Ordering::Acquire)
            };
            let second_completed = wait(second);
            let first_before_completion = first.load(Ordering::Acquire);
            let fence_before_completion = held.GetCompletedValue();
            held.Signal(1).unwrap();
            assert_eq!(wait(first), 1);
            assert_eq!(second_completed, 1);
            assert_eq!(first_before_completion, 0);
            assert_eq!(fence_before_completion, 0);
        }
    }

    /// A submission whose fence reads all ones – what a removed device's fences read – while the
    /// device still answers (`real::stop_if_device_removed` finds nothing to stop): its writes are
    /// not done (upstream 9db0989), its `done` fence is still signalled, so a queue that waits on
    /// it goes on, and the queue's next job is done as usual.
    #[test]
    fn a_fence_at_all_ones_leaves_the_writes_out_and_still_signals_done() {
        use std::time::{Duration, Instant};
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
            let dev = dev.unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            fence.Signal(u64::MAX).unwrap();
            assert_eq!(fence.GetCompletedValue(), u64::MAX);
            let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let next_fence: ID3D12Fence = dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).unwrap();
            let marker = Box::leak(Box::new(AtomicU32::new(0))) as &AtomicU32;
            let next = Box::leak(Box::new(AtomicU32::new(0))) as &AtomicU32;
            // (the fence stands for a queue of its own: the worker's key)
            let key = fence.as_raw() as usize;
            let tx = worker(key).expect("no worker");
            let job = |fence: &ID3D12Fence, at: &AtomicU32, word: u32, done: Option<ID3D12Fence>| Job {
                queue: key,
                fence: fence.clone(),
                value: 1,
                writes: vec![Write::Immediate(at.as_ptr() as usize, vec![word])],
                done,
                lists: Vec::new(),
            };
            tx.send(job(&fence, marker, 1, Some(done.clone()))).unwrap();
            tx.send(job(&next_fence, next, 7, None)).unwrap();
            let start = Instant::now();
            while next.load(Ordering::Acquire) == 0 {
                assert!(start.elapsed() < Duration::from_secs(5), "the queue's next job was never done");
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(done.GetCompletedValue(), 1, "done signalled for the job at all ones");
            assert_eq!(marker.load(Ordering::Acquire), 0, "no write for a fence at all ones");
            assert_eq!(next.load(Ordering::Acquire), 7);
        }
    }

    /// The title's own signal on the queue, made right after a submission with a CPU copy,
    /// completes only once the copy has landed (`copy_ordered`) – what GTA VI 1.0.2.1 relies on
    /// when it reads the destination as soon as its fence says the work is done.
    #[test]
    fn a_titles_later_signal_completes_after_the_copy() {
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                    crate::gpu::recomp::runner::skip_test("no GPU");
                    return;
                };
                let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                    crate::gpu::recomp::runner::skip_test("no GPU");
                    return;
                };
                if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                    crate::gpu::recomp::runner::skip_test("no GPU");
                    return;
                }
            }
            let dev = dev.unwrap();
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let title_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            for round in 1..=32u64 {
                // a 16 KiB header, as the title copies it, with a pattern that differs per round
                let from: Vec<u8> = (0..0x4000u32).map(|i| (i as u64 * 31 + round * 7) as u8).collect();
                let to = vec![0u8; 0x4000];
                let (src, dst) = (from.as_ptr() as usize, to.as_ptr() as usize);
                after(q.as_raw(), vec![Write::Copy { dst, src, len: from.len() }], Vec::new());
                q.Signal(&title_fence, round).unwrap();
                let t = std::time::Instant::now();
                while title_fence.GetCompletedValue() < round {
                    assert!(t.elapsed().as_secs() < 15, "the title's signal never completed (round {round})");
                    std::thread::yield_now();
                }
                assert!(to == from, "round {round}: the title's signal completed before the copy landed");
            }
        }
    }

    /// A ReadbackU64 write copies the 64-bit value from the mapped readback buffer after the queue finishes.
    #[test]
    fn readback_u64_lands_after_the_queue() {
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                    crate::gpu::recomp::runner::skip_test("no GPU");
                    return;
                };
                let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                    crate::gpu::recomp::runner::skip_test("no GPU");
                    return;
                };
                if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                    crate::gpu::recomp::runner::skip_test("no GPU");
                    return;
                }
            }
            let dev = dev.unwrap();
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 8,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut rb: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
            let rb = rb.unwrap();
            let mut ptr: *mut c_void = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut ptr)).unwrap();
            let expected = 0x1234_5678_9ABC_DEF0u64;
            (*(ptr as *const AtomicU64)).store(expected, Ordering::Release);

            let dst = Box::new(0u64);
            let va = dst.as_ref() as *const u64 as usize;
            assert!(writable(va, 8));
            after(q.as_raw(), vec![Write::ReadbackU64 { va, src: ptr as usize, _buf: rb }], Vec::new());
            let t = std::time::Instant::now();
            while (*(va as *const AtomicU64)).load(Ordering::Acquire) != expected {
                assert!(t.elapsed().as_secs() < 5, "readback value never written");
                std::thread::yield_now();
            }
            assert_eq!(*dst, expected);
        }
    }
}
