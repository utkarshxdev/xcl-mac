//! Fence #12 of the newer console layout (a retail game): the address of the fence's completed value,
//! which the title reads and sleeps on (`monitorx` / `mwaitx`). On the console the GPU writes
//! that memory; a PC fence's value is only behind GetCompletedValue, so each fence asked gets a
//! cell of its own that a thread keeps equal to it: every Signal the title queues arms an event.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use windows::core::Interface;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows_sys::Win32::System::Threading as th;

/// a cache line of its own: the title's monitors wake on writes to the line
#[repr(C, align(64))]
struct Cell(AtomicU64);

#[derive(Default)]
struct Fence {
    cell: Option<&'static Cell>,
    /// the highest value a queue was told to signal
    signalled: u64,
    /// the highest value a queue was told to wait for
    waited: u64,
}

/// the fences queues were told to signal or wait for – never freed while their values are asked
/// from other threads (`refresh`, `snapshot`): a reference to each is held for good (`entry`)
static FENCES: Mutex<Option<HashMap<usize, Fence>>> = Mutex::new(None);

/// `fence`'s entry. One seen for the first time is held for good: the title's from their
/// creation (`real::dev_create_fence`), any other – one of XCL's that a hooked queue was told
/// to signal – by a reference taken here (D3DMetal's objects are outside the memory
/// `VirtualQuery` reports, so a pointer is not checked: every caller passes a fence a queue
/// was just given).
fn entry(g: &mut Option<HashMap<usize, Fence>>, fence: usize) -> &mut Fence {
    g.get_or_insert_with(HashMap::new).entry(fence).or_insert_with(|| {
        if !super::real::is_title_fence(fence) {
            unsafe { borrowed(fence, |f| std::mem::forget(f.clone())) };
        }
        Fence::default()
    })
}

/// the event a completion sets (auto-reset); the first use starts the thread that follows it
fn event() -> usize {
    static E: OnceLock<usize> = OnceLock::new();
    *E.get_or_init(|| unsafe {
        let e = th::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) as usize;
        if e == 0 {
            crate::xlog_error!("D3D12.X: could not create fence completion event");
            return 0;
        }
        let spawned = std::thread::Builder::new().name("xcl-fences".into()).spawn(move || loop {
            th::WaitForSingleObject(e as _, 10);
            refresh();
        });
        if let Err(err) = spawned {
            crate::xlog_error!("D3D12.X: no thread for the fences' completed values: {err}");
        }
        e
    })
}

unsafe fn borrowed<R>(fence: usize, f: impl FnOnce(&ID3D12Fence) -> R) -> Option<R> {
    let p = fence as *mut c_void;
    ID3D12Fence::from_raw_borrowed(&p).map(f)
}

/// `XCL_TRACE_FENCES=1`: the first 200 fence events (address asked, queue signals, values)
fn trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    *ON.get_or_init(|| std::env::var_os("XCL_TRACE_FENCES").is_some()) && N.fetch_add(1, Ordering::Relaxed) < 200
}

fn refresh() {
    let g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
    for (&p, f) in g.iter().flatten() {
        if let Some(c) = f.cell {
            if let Some(v) = unsafe { borrowed(p, |f| f.GetCompletedValue()) } {
                // (a removed device's all-ones goes to the cell too: the title's wait on it ends,
                // and its next call reaches `real::stop_if_device_removed`)
                let was = c.0.swap(v, Ordering::AcqRel);
                if was != v {
                    unsafe {
                        th::WakeByAddressAll(c.0.as_ptr() as *const c_void);
                    }
                    if trace() {
                        crate::xlog_info!("fence {p:#x}: completed value {was:#x} -> {v:#x} (cell {:p})", c.0.as_ptr());
                    }
                }
            }
        }
    }
}

unsafe fn arm(fence: usize, value: u64) {
    if let Some(Err(e)) = borrowed(fence, |f| f.SetEventOnCompletion(value, HANDLE(event() as *mut c_void))) {
        crate::xlog_warn!("D3D12.X: fence {fence:#x}: SetEventOnCompletion({value:#x}): {e}");
    }
}

/// A queue was told to signal `fence` (one of the title's) with `value`.
pub(super) unsafe fn note_queue_signal(fence: usize, value: u64) {
    let cell = {
        let mut g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
        let f = entry(&mut g, fence);
        f.signalled = f.signalled.max(value);
        f.cell.is_some()
    };
    if trace() {
        crate::xlog_info!("fence {fence:#x}: queue signal {value:#x} ({})", if cell { "cell armed" } else { "no cell asked for yet" });
    }
    if cell {
        arm(fence, value);
    }
}

/// A queue was told to wait for `fence` (one of the title's) to reach `value`.
pub(super) fn note_queue_wait(fence: usize, value: u64) {
    let mut g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
    let f = entry(&mut g, fence);
    f.waited = f.waited.max(value);
}

/// The CPU signalled `fence` with `value`; its completed value was `before`. Signal sets the
/// value: one below `before` rewinds the fence (used again from 0), and the values queues were
/// told of before are behind it then. A Signal forward (a CPU job done – DirectStorage's –
/// while queues still wait for later values, or signal them) changes nothing of theirs.
pub(super) fn note_cpu_signal(fence: usize, value: u64, before: u64) {
    let known = {
        let mut g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
        match g.as_mut().and_then(|m| m.get_mut(&fence)) {
            Some(f) => {
                if value < before {
                    f.signalled = f.signalled.min(value);
                    f.waited = f.waited.min(value);
                }
                f.cell.is_some()
            }
            None => false,
        }
    };
    if known {
        refresh();
    }
}

/// (tests) A fence a test named with a stand-in pointer is forgotten.
#[cfg(test)]
pub(super) fn forget_for_test(fence: usize) {
    if let Some(m) = FENCES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&fence);
    }
}

/// Every title fence a queue was told to signal or wait for: (fence, completed value, highest
/// value a queue was told to signal, highest value a queue was told to wait for) – `stall`.
pub(super) fn snapshot() -> Vec<(usize, u64, u64, u64)> {
    let fences: Vec<(usize, u64, u64)> = {
        let g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
        g.iter().flatten().map(|(&p, f)| (p, f.signalled, f.waited)).collect()
    };
    // (the completed values outside the lock: a queue's Signal takes it)
    fences.into_iter().map(|(p, sig, wait)| (p, unsafe { borrowed(p, |f| f.GetCompletedValue()) }.unwrap_or(u64::MAX), sig, wait)).collect()
}

/// Diagnostic summary of title fences whose completed value lags their signalled or waited value.
pub(super) fn pending_summary() -> String {
    let g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
    let mut parts = Vec::new();
    for (&p, f) in g.iter().flatten() {
        let done = unsafe { borrowed(p, |f| f.GetCompletedValue()) }.unwrap_or(0);
        if done < f.signalled || done < f.waited {
            parts.push(format!("{p:#x}(done={done:#x}/sig={:#x}/wait={:#x},cell={})", f.signalled, f.waited, f.cell.is_some()));
        }
    }
    if parts.is_empty() {
        "none".into()
    } else {
        parts.join(", ")
    }
}

/// fence #12: the address of its completed value
pub(super) unsafe extern "system" fn completed_value_address(this: *mut c_void) -> *const u64 {
    let (cell, pending) = {
        let mut g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
        let f = entry(&mut g, this as usize);
        match f.cell {
            Some(c) => return c.0.as_ptr(),
            None => {
                let c: &'static Cell = Box::leak(Box::new(Cell(AtomicU64::new(0))));
                f.cell = Some(c);
                let _ = event();
                (c, f.signalled)
            }
        }
    };
    if pending > 0 {
        arm(this as usize, pending);
    }
    refresh();
    if trace() {
        crate::xlog_info!("fence {:#x}: completed-value address asked (#12): cell {:p}, value {:#x}, queue signal pending {pending:#x}", this as usize, cell.0.as_ptr(), cell.0.load(Ordering::Acquire));
    }
    cell.0.as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::*;

    /// The cell follows the fence: CPU signals at once, queue signals when the GPU is there –
    /// also one queued before the address was asked for.
    #[test]
    fn the_cell_follows_the_fence() {
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(5, D3D12_FENCE_FLAG_NONE).unwrap();
            let p = fence.as_raw();
            let wait = |cell: *const u64, v: u64| {
                let t = std::time::Instant::now();
                while (*(cell as *const AtomicU64)).load(Ordering::Acquire) != v {
                    assert!(t.elapsed().as_secs() < 5, "cell never became {v}");
                    std::thread::yield_now();
                }
            };
            queue.Signal(&fence, 6).unwrap();
            note_queue_signal(p as usize, 6);
            let cell = completed_value_address(p);
            assert_eq!(cell, completed_value_address(p));
            wait(cell, 6);
            queue.Signal(&fence, 7).unwrap();
            note_queue_signal(p as usize, 7);
            wait(cell, 7);
            fence.Signal(9).unwrap();
            note_cpu_signal(p as usize, 9, 7);
            assert_eq!(*cell, 9);
            // a real fence is held (`entry`): its value can be asked from any thread
            let mine = |p: usize| {
                let g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
                let f = &g.as_ref().unwrap()[&p];
                (unsafe { borrowed(p, |f| f.GetCompletedValue()) }, f.signalled, f.waited)
            };
            assert_eq!(mine(p as usize), (Some(9), 7, 0));
            // a CPU Signal forward, below what a queue waits for or was told to signal: theirs stay
            note_queue_wait(p as usize, 20);
            note_queue_signal(p as usize, 15);
            fence.Signal(12).unwrap();
            note_cpu_signal(p as usize, 12, 9);
            assert_eq!(mine(p as usize), (Some(12), 15, 20));
            // a rewind (below the value it had): what queues were told is behind it
            fence.Signal(2).unwrap();
            note_cpu_signal(p as usize, 2, 12);
            assert_eq!(mine(p as usize), (Some(2), 2, 2));
            assert_eq!(*cell, 2);
            std::mem::forget(fence); // the map keeps its address
        }
    }

    /// The all-ones a removed device's fences read reaches the cell too (here a CPU Signal of
    /// u64::MAX stands for it): the title's wait on the cell ends, and its next call reaches
    /// `real::stop_if_device_removed` – the cell is not left at the last value it had.
    #[test]
    fn the_cell_takes_all_ones_too() {
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.unwrap();
            let fence: ID3D12Fence = dev.CreateFence(3, D3D12_FENCE_FLAG_NONE).unwrap();
            let p = fence.as_raw();
            let cell = completed_value_address(p);
            assert_eq!(*cell, 3);
            fence.Signal(u64::MAX).unwrap();
            assert_eq!(fence.GetCompletedValue(), u64::MAX);
            note_cpu_signal(p as usize, u64::MAX, 3);
            assert_eq!(*cell, u64::MAX, "the cell reads all ones after refresh");
            std::mem::forget(fence); // the map keeps its address
        }
    }
}
