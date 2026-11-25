//! `xcrdapi.dll` – the console's DirectStorage: `DStorageGetFactory` → IDStorageFactoryX.
//!
//! The interfaces are the PC DirectStorage ones in the console's vtable order and structure
//! layouts (as observed on Fortnite, which reads all its data through them):
//! * factory: QueryInterface, AddRef, Release, CreateQueue(desc, riid, out), OpenFile(path,
//!   riid, out), CreateStatusArray(capacity, name, riid, out), SetCpuAffinity(mask),
//!   SetDebugFlags(flags), SetStagingBufferSize(bytes), then 7 more,
//! * queue desc (0x18): source type u32 @0 (0 file, 1 memory), capacity u16 @8, priority i8
//!   @10 (-1 … 2; memory queues 2), name @0x10,
//! * request (0x48): options u64 @0 (`DSTORAGE_REQUEST_OPTIONS`: bit 0 `ZlibDecompress`,
//!   bits 1–4 `BcpackMode`, bits 5–20 `SwizzleMode`, bit 21 `DestinationIsPhysicalPages`,
//!   bit 22 `SourceType` (0 file / 1 memory), bit 23 `SourceIsPhysicalPages`),
//!   destination @8 (`void*` virtual/UMA address or `PULONG_PTR DestinationPageArray`),
//!   `DestinationPageOffset` u16 @0x10, destination size u32 @0x18,
//!   source @0x20 (`IDStorageFileX*`, `const void*`, or `PULONG_PTR SourcePageArray`),
//!   file offset u64 / `SourcePageOffset` u16 @0x28, source size u32 @0x30,
//!   intermediate size u32 @0x34, cancellation tag @0x38, name @0x40,
//! * queue: QueryInterface, AddRef, Release, EnqueueRequest, EnqueueStatus(array, index),
//!   EnqueueSignal(fence, value), Submit, CancelRequestsWithTag(mask, value), Close,
//!   GetErrorEvent, RetrieveErrorRecord (0x290 bytes), Query (0x1C: the desc, then empty
//!   slots u16 @0x18 and requests until the automatic submit u16 @0x1A), then 6 more,
//! * file: QueryInterface, AddRef, Release, Close, GetHandle, 2 unknown, GetId, then 4 more;
//!   status array: QueryInterface, AddRef, Release, IsComplete(index), GetHResult(index),
//!   then 5 more.
//!
//! Each queue has a worker thread: submitted requests run in order (file reads through the
//! VFS like the title's own, memory copies, zlib, BCPack where `hle::bcpack` rebuilds the
//! blocks of the mode), a status entry gets the first failure of the requests since the
//! previous one, a signal sets the fence from the CPU. Methods not listed are logged and
//! answer E_NOTIMPL; BCPack BC2 and modes above 7, and the hardware swizzle, are refused.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::os::windows::fs::FileExt;
use std::os::windows::io::AsRawHandle;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use windows_sys::core::GUID;
use windows_sys::Win32::Foundation::{CloseHandle, DuplicateHandle, DUPLICATE_SAME_ACCESS, HANDLE};
use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
use windows_sys::Win32::System::Threading::{CreateEventW, GetCurrentProcess, ResetEvent, SetEvent};

use crate::util::{HRESULT, S_OK};

const DLL: &str = "xcrdapi.dll";

const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003u32 as i32;
const E_PENDING: HRESULT = 0x8000_000Au32 as i32;
const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
const E_ABORT: HRESULT = 0x8000_4004u32 as i32;
const E_QUEUE_CAPACITY: HRESULT = 0x8924_0003u32 as i32;
const E_END_OF_FILE: HRESULT = 0x8924_0007u32 as i32;
const E_ACCESS_VIOLATION: HRESULT = 0x8924_0009u32 as i32;
const E_DESTINATION_SIZE: HRESULT = 0x8924_000Fu32 as i32;
const E_QUEUE_CLOSED: HRESULT = 0x8924_0010u32 as i32;
const E_QUEUE_PRIORITY: HRESULT = 0x8924_0013u32 as i32;
const E_FILE_HANDLE: HRESULT = 0x8924_0017u32 as i32;
const E_SOURCE_TYPE: HRESULT = 0x8924_001Bu32 as i32;
const E_DECOMPRESSION: HRESULT = 0x8924_0030u32 as i32;
const E_ZLIB_DATA: HRESULT = 0x8924_0032u32 as i32;
const E_QUEUE_TYPE: HRESULT = 0x8924_00F5u32 as i32;

const IID_IUNKNOWN: GUID = GUID::from_u128(0x00000000_0000_0000_c000_000000000046);
const IID_FACTORY: GUID = GUID::from_u128(0xfb3b54ac_bf82_463a_b777_73195837864d);
const IID_FILE: GUID = GUID::from_u128(0x43704f9f_27c6_4a9f_8815_d16527894df4);
const IID_QUEUE: GUID = GUID::from_u128(0xa3f6649a_8c2c_4b3a_8b6e_10186a04b9bc);
/// The factory and queue of a newer SDK (a retail game): the same first methods; the factory's slot 10
/// creates a queue from a 0x20-byte desc (a u64 @0x18 more) with `IID_QUEUE_X1`.
const IID_FACTORY_X1: GUID = GUID::from_u128(0x62959d11_d45f_4884_a0a3_f7862ea243ae);
const IID_QUEUE_X1: GUID = GUID::from_u128(0x3c02cb0c_c050_4195_99a1_a1ce94ba33c5);
const IID_STATUS_ARRAY: GUID = GUID::from_u128(0xcd66d752_2786_44f7_9070_e2a6fdad3f1b);

/// Console `DSTORAGE_REQUEST_OPTIONS` bitfields (Xbox Series X|S `dstorage_xs.h`):
/// - bit  0      : `ZlibDecompress` (1 bit: RFC 1950 zlib)
/// - bits 1..=4  : `BcpackMode` (4 bits: 0 = none, 1..=7 = BC1..BC7)
/// - bits 5..=20 : `SwizzleMode` (16 bits: 0 = none, 1..=4 = hardware texture swizzle)
/// - bit  21     : `DestinationIsPhysicalPages` (1 bit)
/// - bit  22     : `SourceType` (1 bit: 0 = file, 1 = memory)
/// - bit  23     : `SourceIsPhysicalPages` (1 bit)
/// - bits 24..=63: `Reserved` (40 bits)
///
/// Unlike PC DirectStorage (`dstorage.h`), Xbox Series X|S is UMA: placed D3D12 buffers and
/// textures live at virtual addresses in UMA or graphics reservations (tracked by
/// `MEM_WRITE_WATCH`), or in 64 KiB physical page arrays from `AllocateTitlePhysicalPages`.
const ZLIB_BIT: u64 = 1 << 0;
const BCPACK_SHIFT: u32 = 1;
const BCPACK_MASK: u64 = 0xF << BCPACK_SHIFT;
const SWIZZLE_SHIFT: u32 = 5;
const SWIZZLE_MASK: u64 = 0xFFFF << SWIZZLE_SHIFT;
const DEST_PHYS_PAGES_BIT: u64 = 1 << 21;
const SOURCE_MEMORY_BIT: u64 = 1 << 22;
const SOURCE_PHYS_PAGES_BIT: u64 = 1 << 23;
const KNOWN_OPTIONS_MASK: u64 = (1u64 << 24) - 1;
const REQUEST_BYTES: usize = 0x48;
const ERROR_RECORD_BYTES: usize = 0x290;
const NO_COMMAND: u32 = 0xFFFF_FFFF;
const COMMAND_REQUEST: u32 = 0;
/// ID3D12Fence::Signal
const FENCE_SIGNAL: usize = 10;

pub fn exports() -> Vec<(&'static str, usize)> {
    crate::hle_exports![DStorageGetFactory]
}

fn same(a: &GUID, b: &GUID) -> bool {
    (a.data1, a.data2, a.data3, a.data4) == (b.data1, b.data2, b.data3, b.data4)
}

fn warn_once(what: &str, why: std::fmt::Arguments) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap();
    if s.len() < 64 && !s.iter().any(|x| x == what) {
        s.push(what.to_string());
        crate::xlog_warn!("DirectStorage: {what}: {why}");
    }
}

// ---------------------------------------------------------------------------------------
// BCPack refusals (report.json → dstorage)
// ---------------------------------------------------------------------------------------

/// `DSTORAGE_BCPACK_MODE` names (GDK `dstorage_xs.h`); 8..=15 are not in the enum.
const BCPACK_NAMES_ALL: [&str; 16] = [
    "none", "BC1", "BC2", "BC3", "BC4", "BC5", "BC6H", "BC7",
    "mode 8", "mode 9", "mode 10", "mode 11", "mode 12", "mode 13", "mode 14", "mode 15",
];

const BCPACK_NAMES: [&str; 8] = ["none", "BC1", "BC2", "BC3", "BC4", "BC5", "BC6H", "BC7"];

#[inline(always)]
fn bcpack_name_str(mode: u8) -> &'static str {
    BCPACK_NAMES_ALL.get((mode & 0xF) as usize).copied().unwrap_or("unknown")
}

fn bcpack_name(mode: u8) -> String {
    bcpack_name_str(mode).to_string()
}

/// BCPack requests refused at enqueue (BC2, mode 0 and the modes above 7), by mode.
struct BcpackRefusals {
    requests: [AtomicU64; 16],
    with_zlib: [AtomicU64; 16],
    bytes: [AtomicU64; 16],
    filled_bytes: [AtomicU64; 16],
    total: AtomicU64,
}

impl BcpackRefusals {
    const fn new() -> Self {
        const Z: AtomicU64 = AtomicU64::new(0);
        Self { requests: [Z; 16], with_zlib: [Z; 16], bytes: [Z; 16], filled_bytes: [Z; 16], total: AtomicU64::new(0) }
    }

    /// Count a refused request; the number of BCPack refusals so far, this one included.
    fn note(&self, r: &Request) -> u64 {
        let m = r.bcpack() as usize & 0xF;
        self.requests[m].fetch_add(1, Ordering::Relaxed);
        if r.zlib() {
            self.with_zlib[m].fetch_add(1, Ordering::Relaxed);
        }
        self.bytes[m].fetch_add(r.destination_size as u64, Ordering::Relaxed);
        self.total.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn stats(&self) -> BTreeMap<String, BcpackStats> {
        (1..16u8)
            .filter(|&m| self.requests[m as usize].load(Ordering::Relaxed) > 0)
            .map(|m| {
                let i = m as usize;
                let s = BcpackStats {
                    requests: self.requests[i].load(Ordering::Relaxed),
                    with_zlib: self.with_zlib[i].load(Ordering::Relaxed),
                    destination_bytes: self.bytes[i].load(Ordering::Relaxed),
                    filled_bytes: self.filled_bytes[i].load(Ordering::Relaxed),
                };
                (bcpack_name(m), s)
            })
            .collect()
    }

    fn summary(&self) -> String {
        let s = self.stats();
        let parts: Vec<String> = s.iter().map(|(n, v)| format!("{n} {} ({} bytes)", v.requests, v.destination_bytes)).collect();
        parts.join(", ")
    }
}

static BCPACK: BcpackRefusals = BcpackRefusals::new();

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct BcpackStats {
    pub requests: u64,
    /// of `requests`, zlib then BCPack (two-stage)
    pub with_zlib: u64,
    /// bytes the title's destinations were to receive
    pub destination_bytes: u64,
    /// bytes written by `XCL_DSTORAGE_BCPACK_FILL`
    pub filled_bytes: u64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct DStorageStats {
    /// BCPack requests refused at enqueue, by `DSTORAGE_BCPACK_MODE`
    pub bcpack_refused: BTreeMap<String, BcpackStats>,
    /// BCPack requests the decoder ran on, by `DSTORAGE_BCPACK_MODE`
    #[serde(default)]
    pub bcpack_unpacked: BTreeMap<String, BcpackUnpackStats>,
}

pub fn stats() -> DStorageStats {
    DStorageStats { bcpack_refused: BCPACK.stats(), bcpack_unpacked: UNPACKED.stats() }
}

/// BCPack requests that reached the decoder, by mode.
struct BcpackUnpacked {
    requests: [AtomicU64; 16],
    bytes: [AtomicU64; 16],
    failed: [AtomicU64; 16],
}

impl BcpackUnpacked {
    const fn new() -> Self {
        const Z: AtomicU64 = AtomicU64::new(0);
        Self { requests: [Z; 16], bytes: [Z; 16], failed: [Z; 16] }
    }

    fn stats(&self) -> BTreeMap<String, BcpackUnpackStats> {
        (1..16u8)
            .filter(|&m| self.requests[m as usize].load(Ordering::Relaxed) + self.failed[m as usize].load(Ordering::Relaxed) > 0)
            .map(|m| {
                let i = m as usize;
                let s = BcpackUnpackStats {
                    requests: self.requests[i].load(Ordering::Relaxed),
                    destination_bytes: self.bytes[i].load(Ordering::Relaxed),
                    failed: self.failed[i].load(Ordering::Relaxed),
                };
                (bcpack_name(m), s)
            })
            .collect()
    }
}

static UNPACKED: BcpackUnpacked = BcpackUnpacked::new();

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct BcpackUnpackStats {
    /// requests whose blocks were rebuilt
    pub requests: u64,
    /// bytes of blocks rebuilt for them (counted before the write to the destination)
    pub destination_bytes: u64,
    /// requests whose stream the decoder did not take (they fail with E_DECOMPRESSION)
    pub failed: u64,
}

/// The BCPack stage of a request: `packed` to the `n` bytes of blocks of its mode.
fn bcpack_unpack(r: &Request, packed: &[u8], n: usize) -> Result<Vec<u8>, HRESULT> {
    let bc = r.bcpack();
    let i = bc as usize & 0xF;
    match super::bcpack::decode(bc, packed, n) {
        Ok(blocks) => {
            if UNPACKED.requests[i].fetch_add(1, Ordering::Relaxed) == 0 {
                crate::xlog_info!("DirectStorage: BCPack {}: first request unpacked ({} to {n} bytes)", bcpack_name(bc), packed.len());
            }
            UNPACKED.bytes[i].fetch_add(n as u64, Ordering::Relaxed);
            Ok(blocks)
        }
        Err(e) => {
            let k = UNPACKED.failed[i].fetch_add(1, Ordering::Relaxed) + 1;
            // one warning per mode and kind of failure, then a running count
            warn_once(
                &format!("BCPack {} stream ({})", bcpack_name(bc), e.kind()),
                format_args!("{e} (packed={}, dst={n}); the request fails with E_DECOMPRESSION", packed.len()),
            );
            if k <= 16 || k.is_power_of_two() {
                crate::xlog_info!("DirectStorage: BCPack {} streams not unpacked so far: {k}", bcpack_name(bc));
            }
            Err(E_DECOMPRESSION)
        }
    }
}

/// Log a refused BCPack request: one warning per mode and zlib stage, then a running count on
/// the first 16 refusals and every power of two.
fn log_bcpack_refusal(r: &Request, k: u64, fill: bool, accept: bool) {
    let bc = r.bcpack();
    let key = match (r.zlib(), bc) {
        (false, 1) => "BCPack BC1",
        (false, 2) => "BCPack BC2",
        (false, 3) => "BCPack BC3",
        (false, 4) => "BCPack BC4",
        (false, 5) => "BCPack BC5",
        (false, 6) => "BCPack BC6H",
        (false, 7) => "BCPack BC7",
        (true, 1) => "BCPack BC1 after zlib",
        (true, 2) => "BCPack BC2 after zlib",
        (true, 3) => "BCPack BC3 after zlib",
        (true, 4) => "BCPack BC4 after zlib",
        (true, 5) => "BCPack BC5 after zlib",
        (true, 6) => "BCPack BC6H after zlib",
        (true, 7) => "BCPack BC7 after zlib",
        (false, _) => "BCPack unknown",
        (true, _) => "BCPack unknown after zlib",
    };
    let action = if accept {
        "placeholder allowed: request succeeds only after a complete solid-block fill"
    } else if fill {
        "solid-color fill active: request fails with E_DECOMPRESSION"
    } else {
        "the request fails with E_DECOMPRESSION"
    };
    warn_once(
        key,
        format_args!(
            "mode {bc} unsupported or disabled (src={}, intermediate={}, dst={}, swizzle={}); {action}",
            r.source_size,
            r.intermediate_size,
            r.destination_size,
            r.swizzle()
        ),
    );
    if k <= 16 || k.is_power_of_two() {
        crate::xlog_info!("DirectStorage: BCPack refusals so far: {k} requests: {}", BCPACK.summary());
    }
}

/// `XCL_DSTORAGE_BCPACK_FILL=1`: a refused BCPack destination gets solid BCn blocks (magenta, red for BC4/BC5).
/// The request still fails.
fn bcpack_fill_from_env() -> bool {
    std::env::var("XCL_DSTORAGE_BCPACK_FILL").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
}

/// `XCL_DSTORAGE_BCPACK_ACCEPT=1`: allow complete placeholder textures on the Mac host.
fn bcpack_accept_from_env() -> bool {
    bcpack_accept_enabled(crate::util::mac_host(), std::env::var("XCL_DSTORAGE_BCPACK_ACCEPT").ok().as_deref())
}

fn bcpack_accept_enabled(mac: bool, value: Option<&str>) -> bool {
    mac && value.is_some_and(|value| value.trim() == "1")
}

fn bcpack_placeholder_eligible(r: &Request) -> bool {
    let block = match r.bcpack() {
        1 | 4 => 8,
        2 | 3 | 5..=7 => 16,
        _ => return false,
    };
    r.swizzle() == 0
        && r.source_size != 0
        && r.destination_size != 0
        && r.destination_size.is_multiple_of(block)
}

/// BC1 colour block: both endpoints magenta (565 `0xF81F`), every index 0.
const BC1_MAGENTA: [u8; 8] = [0x1F, 0xF8, 0x1F, 0xF8, 0, 0, 0, 0];
/// BC4 block: both endpoints 255, every index 0.
const BC4_FULL: [u8; 8] = [0xFF, 0xFF, 0, 0, 0, 0, 0, 0];
/// BC4 block: both endpoints 0.
const BC4_ZERO: [u8; 8] = [0; 8];

const BC2_BLOCK: [u8; 16] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x1F, 0xF8, 0x1F, 0xF8, 0, 0, 0, 0,
];
const BC3_BLOCK: [u8; 16] = [
    0xFF, 0xFF, 0, 0, 0, 0, 0, 0,
    0x1F, 0xF8, 0x1F, 0xF8, 0, 0, 0, 0,
];
const BC5_BLOCK: [u8; 16] = [
    0xFF, 0xFF, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
];
// mode 11 (5 bits 00011): one region, 10-bit endpoints r/g/b = 495/0/495 (1.0 in UF16), indices 0
const BC6H_BLOCK: [u8; 16] = (3u128 | 495 << 5 | 495 << 25 | 495 << 35 | 495 << 55).to_le_bytes();
// mode 6 (bit 6): 7-bit endpoints r/g/b/a = 127/0/127/127, both p-bits 1, indices 0
const BC7_BLOCK: [u8; 16] = (1u128 << 6 | 127 << 7 | 127 << 14 | 127 << 35 | 127 << 42 | 127 << 49 | 127 << 56 | 1 << 63 | 1 << 64).to_le_bytes();

const CHUNK: usize = 4096;
const CHUNK_PADDED: usize = CHUNK + 16;

const fn make_chunk_8(block: &[u8; 8]) -> [u8; CHUNK_PADDED] {
    let mut buf = [0u8; CHUNK_PADDED];
    let mut i = 0;
    while i < CHUNK_PADDED {
        buf[i] = block[i % 8];
        i += 1;
    }
    buf
}

const fn make_chunk_16(block: &[u8; 16]) -> [u8; CHUNK_PADDED] {
    let mut buf = [0u8; CHUNK_PADDED];
    let mut i = 0;
    while i < CHUNK_PADDED {
        buf[i] = block[i % 16];
        i += 1;
    }
    buf
}

static BC1_CHUNK: [u8; CHUNK_PADDED] = make_chunk_8(&BC1_MAGENTA);
static BC2_CHUNK: [u8; CHUNK_PADDED] = make_chunk_16(&BC2_BLOCK);
static BC3_CHUNK: [u8; CHUNK_PADDED] = make_chunk_16(&BC3_BLOCK);
static BC4_CHUNK: [u8; CHUNK_PADDED] = make_chunk_8(&BC4_FULL);
static BC5_CHUNK: [u8; CHUNK_PADDED] = make_chunk_16(&BC5_BLOCK);
static BC6H_CHUNK: [u8; CHUNK_PADDED] = make_chunk_16(&BC6H_BLOCK);
static BC7_CHUNK: [u8; CHUNK_PADDED] = make_chunk_16(&BC7_BLOCK);

#[inline(always)]
fn bcpack_fill_chunk(mode: u8) -> Option<(&'static [u8; CHUNK_PADDED], usize)> {
    Some(match mode {
        1 => (&BC1_CHUNK, 8),
        2 => (&BC2_CHUNK, 16),
        3 => (&BC3_CHUNK, 16),
        4 => (&BC4_CHUNK, 8),
        5 => (&BC5_CHUNK, 16),
        6 => (&BC6H_CHUNK, 16),
        7 => (&BC7_CHUNK, 16),
        _ => return None,
    })
}

#[inline(always)]
fn bcpack_fill_block_slice(mode: u8) -> Option<&'static [u8]> {
    Some(match mode {
        1 => &BC1_MAGENTA,
        2 => &BC2_BLOCK,
        3 => &BC3_BLOCK,
        4 => &BC4_FULL,
        5 => &BC5_BLOCK,
        6 => &BC6H_BLOCK,
        7 => &BC7_BLOCK,
        _ => return None,
    })
}

/// One solid block of `mode`'s BCn format.
fn bcpack_fill_block(mode: u8) -> Option<Vec<u8>> {
    bcpack_fill_block_slice(mode).map(|s| s.to_vec())
}

const INLINE_PAGES: usize = 32;

#[derive(Clone, Debug)]
enum PageList {
    Inline { pages: [usize; INLINE_PAGES], count: usize },
    Heap(Vec<usize>),
}

impl PageList {
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { pages, count } => &pages[..*count],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn to_vec(&self) -> Vec<usize> {
        self.as_slice().to_vec()
    }
}

impl std::ops::Deref for PageList {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        self.as_slice()
    }
}

/// Where a refused BCPack request's fill goes: its virtual destination, or the physical pages
/// it named (snapshot at enqueue, as for a request that runs).
enum FillTarget {
    Virtual,
    /// the pages at EnqueueRequest and the title's table (`Pages::table`)
    Pages(PageList, Option<u64>),
}

/// Fill the title's destination of `r` (exactly `destination_size` bytes) with solid blocks.
unsafe fn bcpack_fill(r: &Request, target: &FillTarget) -> bool {
    let Some((chunk_pattern, block_len)) = bcpack_fill_chunk(r.bcpack()) else { return false };
    let n = r.destination_size as usize;
    let write = |dst: *mut u8, completed: usize, len: usize| {
        let phase = completed % block_len;
        let src_ptr = chunk_pattern.as_ptr().add(phase);
        for offset in (0..len).step_by(CHUNK) {
            std::ptr::copy_nonoverlapping(src_ptr, dst.add(offset), CHUNK.min(len - offset));
        }
    };
    let ok = match target {
        FillTarget::Pages(pages, table) => {
            let now = pages_now(&Pages { snapshot: pages.to_vec(), table: *table }, r, "destination");
            crate::hle::kernelx::write_physical_pages_with(&now, r.destination_page_offset as usize, n, write)
        }
        FillTarget::Virtual => {
            if !writable(r.destination as usize, n) {
                return false;
            }
            write(r.destination as *mut u8, 0, n);
            true
        }
    };
    if ok {
        BCPACK.filled_bytes[r.bcpack() as usize & 0xF].fetch_add(n as u64, Ordering::Relaxed);
    }
    ok
}

/// A vtable: the listed methods, then logged E_NOTIMPL stubs up to `total` entries.
fn vtable(iface: &str, methods: &[usize], total: usize) -> &'static [usize] {
    let mut v = methods.to_vec();
    for i in methods.len()..total {
        let (stub, _) = crate::stubs::make_stub_info(DLL, &format!("{iface}::#{i}"), E_NOTIMPL as u32 as u64);
        v.push(stub);
    }
    Box::leak(v.into_boxed_slice())
}

/// COM object header: vtable, reference count, the shared part.
#[repr(C)]
struct Object<T> {
    vtbl: *const usize,
    refs: AtomicU32,
    inner: Arc<T>,
}

unsafe fn new_object<T>(vtbl: &'static [usize], inner: Arc<T>) -> *mut c_void {
    Box::into_raw(Box::new(Object { vtbl: vtbl.as_ptr(), refs: AtomicU32::new(1), inner })) as *mut c_void
}

unsafe fn inner<'a, T>(p: *mut c_void) -> &'a Arc<T> {
    &(*(p as *const Object<T>)).inner
}

unsafe fn add_ref<T>(p: *mut c_void) -> u32 {
    (*(p as *const Object<T>)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe fn release<T>(p: *mut c_void) -> u32 {
    let n = (*(p as *const Object<T>)).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        drop(Box::from_raw(p as *mut Object<T>));
    }
    n
}

unsafe fn no_ref(_p: *mut c_void) -> u32 {
    1
}

unsafe fn query(p: *mut c_void, own: &GUID, riid: *const GUID, out: *mut *mut c_void, add: unsafe fn(*mut c_void) -> u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() && (same(&*riid, own) || same(&*riid, &IID_IUNKNOWN)) {
        add(p);
        *out = p;
        return S_OK;
    }
    *out = std::ptr::null_mut();
    // a newer DirectStorage interface version a title asks for: named, so its assert has a cause
    if !riid.is_null() {
        let (r, o) = (&*riid, own);
        crate::xlog_warn!(
            "DirectStorage: QueryInterface({:08x}-{:04x}-{:04x}-{:02x?}) on the object of {:08x}-{:04x}-{:04x} refused (E_NOINTERFACE)",
            r.data1, r.data2, r.data3, r.data4, o.data1, o.data2, o.data3
        );
    }
    E_NOINTERFACE
}

// ---------------------------------------------------------------------------------------
// factory
// ---------------------------------------------------------------------------------------

/// `HRESULT DStorageGetFactory(REFIID riid, void** factory)`
pub unsafe extern "system" fn DStorageGetFactory(riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    static FACTORY: OnceLock<usize> = OnceLock::new();
    let f = *FACTORY.get_or_init(|| {
        let v = vtable(
            "IDStorageFactoryX",
            &[
                factory_qi as usize,
                static_ref as usize,
                static_ref as usize,
                factory_create_queue as usize,
                factory_open_file as usize,
                factory_create_status_array as usize,
                factory_set_cpu_affinity as usize,
                factory_set_debug_flags as usize,
                factory_set_staging_buffer_size as usize,
                factory_unknown as usize,
                factory_create_queue1 as usize,
            ],
            16,
        );
        Box::into_raw(Box::new(v.as_ptr())) as usize
    });
    factory_qi(f as *mut c_void, riid, out)
}

unsafe extern "system" fn static_ref(_p: *mut c_void) -> u32 {
    1
}

unsafe extern "system" fn factory_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if !riid.is_null() && same(&*riid, &IID_FACTORY_X1) {
        return query(p, &IID_FACTORY_X1, riid, out, no_ref);
    }
    let hr = query(p, &IID_FACTORY, riid, out, no_ref);
    if hr == E_NOINTERFACE && !riid.is_null() {
        // A refused factory IID fails far away in the title (rax=0x80004002); name it here
        // so the run log shows the cause (#161).
        let g = &*riid;
        warn_once(
            "DStorageGetFactory",
            format_args!(
                "refused IID {:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x} (E_NOINTERFACE)",
                g.data1, g.data2, g.data3,
                g.data4[0], g.data4[1], g.data4[2], g.data4[3], g.data4[4], g.data4[5], g.data4[6], g.data4[7]
            ),
        );
    }
    hr
}

unsafe extern "system" fn factory_unknown(_p: *mut c_void) -> HRESULT {
    warn_once("IDStorageFactoryX::#9", format_args!("called – answering E_NOTIMPL"));
    E_NOTIMPL
}

/// Slot 10 of the newer factory: CreateQueue with a 0x20-byte desc – the 0x18 of
/// `factory_create_queue`, then a u64 (a retail game: 1).
unsafe extern "system" fn factory_create_queue1(p: *mut c_void, desc: *const u8, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if !desc.is_null() {
        let extra = (desc.add(0x18) as *const u64).read_unaligned();
        static SEEN: AtomicBool = AtomicBool::new(false);
        if !SEEN.swap(true, Ordering::Relaxed) {
            crate::xlog_info!("DirectStorage: CreateQueue (0x20 desc), u64 @0x18 = {extra:#x}");
        }
    }
    factory_create_queue(p, desc, riid, out)
}

unsafe extern "system" fn factory_set_cpu_affinity(_p: *mut c_void, _mask: u64) -> HRESULT {
    S_OK
}

unsafe extern "system" fn factory_set_debug_flags(_p: *mut c_void, _flags: u32) {}

unsafe extern "system" fn factory_set_staging_buffer_size(_p: *mut c_void, _bytes: u32) -> HRESULT {
    S_OK
}

// ---------------------------------------------------------------------------------------
// files
// ---------------------------------------------------------------------------------------

struct FileInner {
    id: u32,
    path: Vec<u16>,
    file: Mutex<Option<Arc<std::fs::File>>>,
}

impl FileInner {
    fn handle(&self) -> Option<Arc<std::fs::File>> {
        self.file.lock().unwrap().clone()
    }
}

fn file_vtbl() -> &'static [usize] {
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        vtable(
            "IDStorageFileX",
            &[file_qi as usize, file_add_ref as usize, file_release as usize, file_close as usize, file_get_handle as usize, file_unknown as usize, file_unknown as usize, file_get_id as usize],
            12,
        )
    })
}

unsafe extern "system" fn factory_open_file(_p: *mut c_void, path: *const u16, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    static NEXT_ID: AtomicU32 = AtomicU32::new(1);
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    let Some(name) = crate::util::from_wide_ptr(path) else { return E_INVALIDARG };
    // through the VFS hooks, as the title's own CreateFileW
    let file = match std::fs::File::open(&name) {
        Ok(f) => f,
        Err(e) => {
            crate::xlog_warn!("DirectStorage: OpenFile '{name}': {e}");
            return e.raw_os_error().map_or(E_INVALIDARG, |c| (0x8007_0000u32 | (c as u32 & 0xFFFF)) as i32);
        }
    };
    let inner = Arc::new(FileInner { id: NEXT_ID.fetch_add(1, Ordering::Relaxed), path: name.encode_utf16().collect(), file: Mutex::new(Some(Arc::new(file))) });
    let o = new_object(file_vtbl(), inner);
    let hr = file_qi(o, riid, out);
    file_release(o);
    hr
}

unsafe extern "system" fn file_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    query(p, &IID_FILE, riid, out, add_ref::<FileInner>)
}

unsafe extern "system" fn file_add_ref(p: *mut c_void) -> u32 {
    add_ref::<FileInner>(p)
}

unsafe extern "system" fn file_release(p: *mut c_void) -> u32 {
    release::<FileInner>(p)
}

unsafe extern "system" fn file_close(p: *mut c_void) {
    inner::<FileInner>(p).file.lock().unwrap().take();
}

/// a handle of the title's own (it closes it)
unsafe extern "system" fn file_get_handle(p: *mut c_void) -> HANDLE {
    let Some(f) = inner::<FileInner>(p).handle() else { return std::ptr::null_mut() };
    let mut h: HANDLE = std::ptr::null_mut();
    let me = GetCurrentProcess();
    if DuplicateHandle(me, f.as_raw_handle() as HANDLE, me, &mut h, 0, 0, DUPLICATE_SAME_ACCESS) == 0 {
        return std::ptr::null_mut();
    }
    h
}

unsafe extern "system" fn file_unknown(_p: *mut c_void) -> HRESULT {
    warn_once("IDStorageFileX #5 / #6", format_args!("not modelled"));
    E_NOTIMPL
}

unsafe extern "system" fn file_get_id(p: *mut c_void) -> u32 {
    let f = inner::<FileInner>(p);
    if f.handle().is_some() {
        f.id
    } else {
        u32::MAX
    }
}

// ---------------------------------------------------------------------------------------
// status arrays
// ---------------------------------------------------------------------------------------

struct StatusInner {
    slots: Box<[AtomicI32]>,
}

fn status_vtbl() -> &'static [usize] {
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        vtable(
            "IDStorageStatusArrayX",
            &[status_qi as usize, status_add_ref as usize, status_release as usize, status_is_complete as usize, status_get_hresult as usize],
            10,
        )
    })
}

unsafe extern "system" fn factory_create_status_array(_p: *mut c_void, capacity: u32, _name: *const u8, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if capacity == 0 || capacity > 1 << 20 {
        return E_INVALIDARG;
    }
    // a slot nothing was enqueued into is complete (S_OK); EnqueueStatus makes it E_PENDING
    let inner = Arc::new(StatusInner { slots: (0..capacity).map(|_| AtomicI32::new(S_OK)).collect() });
    let o = new_object(status_vtbl(), inner);
    let hr = status_qi(o, riid, out);
    status_release(o);
    hr
}

unsafe extern "system" fn status_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    query(p, &IID_STATUS_ARRAY, riid, out, add_ref::<StatusInner>)
}

unsafe extern "system" fn status_add_ref(p: *mut c_void) -> u32 {
    add_ref::<StatusInner>(p)
}

unsafe extern "system" fn status_release(p: *mut c_void) -> u32 {
    release::<StatusInner>(p)
}

unsafe extern "system" fn status_is_complete(p: *mut c_void, index: u32) -> bool {
    inner::<StatusInner>(p).slots.get(index as usize).is_some_and(|s| s.load(Ordering::Acquire) != E_PENDING)
}

unsafe extern "system" fn status_get_hresult(p: *mut c_void, index: u32) -> HRESULT {
    inner::<StatusInner>(p).slots.get(index as usize).map_or(E_INVALIDARG, |s| s.load(Ordering::Acquire))
}

// ---------------------------------------------------------------------------------------
// requests
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Request {
    options: u64,
    destination: u64,
    destination_page_offset: u16,
    destination_size: u32,
    source: u64,
    offset: u64,
    source_page_offset: u16,
    source_size: u32,
    intermediate_size: u32,
    tag: u64,
}

impl Request {
    fn parse(b: &[u8; REQUEST_BYTES]) -> Request {
        let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let d = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let w = |o: usize| u16::from_le_bytes(b[o..o + 2].try_into().unwrap());
        let options = q(0);
        let memory = options & SOURCE_MEMORY_BIT != 0;
        let dest_phys = options & DEST_PHYS_PAGES_BIT != 0;
        let src_phys = memory && (options & SOURCE_PHYS_PAGES_BIT != 0);
        Request {
            options,
            destination: q(8),
            destination_page_offset: if dest_phys { w(0x10) } else { 0 },
            destination_size: d(0x18),
            source: q(0x20),
            offset: if memory { 0 } else { q(0x28) },
            source_page_offset: if src_phys { w(0x28) } else { 0 },
            source_size: d(0x30),
            intermediate_size: d(0x34),
            tag: q(0x38),
        }
    }

    fn zlib(&self) -> bool {
        self.options & ZLIB_BIT != 0
    }

    fn bcpack(&self) -> u8 {
        ((self.options & BCPACK_MASK) >> BCPACK_SHIFT) as u8
    }

    fn swizzle(&self) -> u16 {
        ((self.options & SWIZZLE_MASK) >> SWIZZLE_SHIFT) as u16
    }

    fn dest_physical_pages(&self) -> bool {
        self.options & DEST_PHYS_PAGES_BIT != 0
    }

    fn memory_source(&self) -> bool {
        self.options & SOURCE_MEMORY_BIT != 0
    }

    fn source_physical_pages(&self) -> bool {
        self.options & SOURCE_PHYS_PAGES_BIT != 0
    }

    /// What a queue of `source_memory` refuses at enqueue.
    fn check(&self, source_memory: bool) -> Result<(), HRESULT> {
        if self.memory_source() != source_memory || (self.source_physical_pages() && !self.memory_source()) {
            return Err(E_SOURCE_TYPE);
        }
        if self.destination == 0 || (self.memory_source() && self.source == 0) {
            return Err(E_ACCESS_VIOLATION);
        }
        if self.options & !KNOWN_OPTIONS_MASK != 0 {
            warn_once("DSTORAGE_REQUEST_OPTIONS", format_args!("unknown high option bits {:#x}", self.options & !KNOWN_OPTIONS_MASK));
        }
        if self.swizzle() != 0 {
            warn_once("SwizzleMode", format_args!("hardware swizzle mode {} unsupported", self.swizzle()));
            return Err(E_DECOMPRESSION);
        }
        match (self.zlib(), self.bcpack()) {
            // Uncompressed copy: source and destination sizes must match.
            (false, 0) => {
                if self.destination_size != self.source_size || (self.intermediate_size != 0 && self.intermediate_size != self.destination_size) {
                    return Err(E_DESTINATION_SIZE);
                }
            }
            // Zlib decompression: if `intermediate_size > 0`, inflate into an intermediate buffer
            // of that size (`source_size < intermediate_size <= destination_size`) before copying.
            (true, 0) => {
                if self.intermediate_size == 0 {
                    if self.destination_size <= self.source_size {
                        return Err(E_DESTINATION_SIZE);
                    }
                } else if self.intermediate_size <= self.source_size || self.intermediate_size > self.destination_size {
                    return Err(E_DESTINATION_SIZE);
                }
            }
            // Two-stage zlib -> BCPack: validate intermediate bounds when supplied, then refuse the
            // BCPack modes without a decoder (counted and logged at enqueue, `BcpackRefusals`).
            (true, bc) => {
                if self.intermediate_size != 0 && (self.intermediate_size <= self.source_size || self.destination_size <= self.intermediate_size) {
                    return Err(E_DESTINATION_SIZE);
                }
                if !super::bcpack::can_decode(bc) {
                    return Err(E_DECOMPRESSION);
                }
            }
            // Single-stage BCPack: `intermediate_size` must be 0, then refuse the modes without a decoder.
            (false, bc) => {
                if self.intermediate_size != 0 {
                    return Err(E_DESTINATION_SIZE);
                }
                if !super::bcpack::can_decode(bc) {
                    return Err(E_DECOMPRESSION);
                }
            }
        }
        if let Some(block) = super::bcpack::block_size(self.bcpack()) {
            if self.destination_size == 0 || self.destination_size as usize % block != 0 {
                return Err(E_DESTINATION_SIZE);
            }
        }
        Ok(())
    }
}

/// Snapshot a `PULONG_PTR` physical page array at enqueue time (callers often stack-allocate it).
unsafe fn snapshot_page_list(ptr: u64, offset: u16, byte_len: u32) -> Result<PageList, HRESULT> {
    if byte_len == 0 {
        return Ok(PageList::Inline { pages: [0; INLINE_PAGES], count: 0 });
    }
    let Some(span) = (offset as usize).checked_add(byte_len as usize) else {
        return Err(E_DESTINATION_SIZE);
    };
    let count = span.div_ceil(crate::hle::kernelx::PHYS_PAGE_SIZE);
    let Some(bytes) = count.checked_mul(std::mem::size_of::<usize>()) else {
        return Err(E_ACCESS_VIOLATION);
    };
    if count <= INLINE_PAGES {
        let mut pages = [0usize; INLINE_PAGES];
        if !read_own(ptr as usize, pages.as_mut_ptr() as *mut u8, bytes) {
            return Err(E_ACCESS_VIOLATION);
        }
        Ok(PageList::Inline { pages, count })
    } else {
        let mut pages = vec![0usize; count];
        if !read_own(ptr as usize, pages.as_mut_ptr() as *mut u8, bytes) {
            return Err(E_ACCESS_VIOLATION);
        }
        Ok(PageList::Heap(pages))
    }
}

unsafe fn snapshot_page_array(ptr: u64, offset: u16, byte_len: u32) -> Result<Vec<usize>, HRESULT> {
    snapshot_page_list(ptr, offset, byte_len).map(|l| l.to_vec())
}

/// `XCL_DSTORAGE_LATE_PAGES=0`: a request's page array is what it was at EnqueueRequest (its 0
/// entries read again at the request's turn), and a half-full queue submits all it holds – as
/// before. Otherwise a page array the title keeps in its own memory is read when the request
/// runs (`pages_now`) and a half-full queue leaves such requests for the title's Submit
/// (`QueueInner::submit_auto`). GTA VI fills its streaming page table for a batch in its own
/// submit path, right before Submit (game+0x1400e88f0), and leaves an entry as it was when it
/// frees the page: read at EnqueueRequest, an entry was 0 – refused by the thousand – or named
/// a page that held something else by then, and the data went there (run 63: a texture's
/// blocks over a drawable's texture slots, which the game then read as a pointer).
fn late_pages() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_DSTORAGE_LATE_PAGES").map_or(true, |v| v.trim() != "0"))
}

/// Whether `p` lies on the calling thread's stack: a page array there is gone by the request's
/// turn (titles pass arrays on the stack too), so its snapshot is all there is.
fn on_own_stack(p: u64) -> bool {
    let (mut lo, mut hi) = (0usize, 0usize);
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi) };
    lo != 0 && (lo..hi).contains(&(p as usize))
}

/// A request's physical page array: the pages it named at EnqueueRequest, and where the title
/// keeps it – None for an array on the enqueuing thread's stack (or `XCL_DSTORAGE_LATE_PAGES=0`).
#[derive(Clone)]
struct Pages {
    snapshot: Vec<usize>,
    table: Option<u64>,
}

impl Pages {
    /// `byte_len` bytes at `offset` into the pages the array at `ptr` names.
    unsafe fn take(ptr: u64, offset: u16, byte_len: u32) -> Result<Pages, HRESULT> {
        let snapshot = snapshot_page_array(ptr, offset, byte_len)?;
        let table = (late_pages() && !on_own_stack(ptr)).then_some(ptr);
        Ok(Pages { snapshot, table })
    }
}

/// Entries of the title's page tables read again at their request's turn: (filled since
/// EnqueueRequest – 0 then –, moved to another page, cleared to 0); and requests that found an
/// entry still 0 there: (filled while XCL looked again, left 0).
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// (entries filled, moved to another page, cleared since EnqueueRequest; requests whose 0 entry
/// was filled while XCL looked again, requests whose entry stayed 0)
pub fn late_page_counts() -> [u64; 5] {
    std::array::from_fn(|k| LATE[k].load(Ordering::Relaxed))
}

/// Looks at a page table still naming no page (an entry 0) at its request's turn, 1 ms apart:
/// the title may be filling it right now (a request a full queue sent before the title's
/// Submit). Requests in a row whose looks found nothing (`ZERO_IDLE`) stop the looks for a
/// second – a title that leaves an entry 0 on purpose must not slow its queue down by 8 ms a
/// request.
const ZERO_LOOKS: u32 = 8;
const ZERO_IDLE: u32 = 4;
static ZERO_FRUITLESS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static ZERO_QUIET_UNTIL_MS: AtomicU64 = AtomicU64::new(0);

/// `now` (the table at `at`, `len` bytes) looked at again while an entry is 0 (`ZERO_LOOKS`).
unsafe fn look_again_while_zero(now: &mut [usize], at: u64, len: usize, r: &Request, what: &str) {
    let ms = || (crate::log::uptime() * 1000.0) as u64;
    if ms() < ZERO_QUIET_UNTIL_MS.load(Ordering::Relaxed) {
        LATE[4].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let mut again = vec![0usize; now.len()];
    for _ in 0..ZERO_LOOKS {
        std::thread::sleep(std::time::Duration::from_millis(1));
        if !read_own(at as usize, again.as_mut_ptr() as *mut u8, len) {
            break;
        }
        now.copy_from_slice(&again);
        if !now.contains(&0) {
            LATE[3].fetch_add(1, Ordering::Relaxed);
            ZERO_FRUITLESS.store(0, Ordering::Relaxed);
            return;
        }
    }
    let n = LATE[4].fetch_add(1, Ordering::Relaxed);
    if n < 8 {
        crate::xlog_info!(
            "DirectStorage: {what} page table at {at:#x} still names no page (entry {} of {} is 0) after {ZERO_LOOKS} ms; {} bytes, file offset {:#x}",
            now.iter().position(|&e| e == 0).unwrap_or(0),
            now.len(),
            r.destination_size,
            r.offset
        );
    }
    if ZERO_FRUITLESS.fetch_add(1, Ordering::Relaxed) + 1 >= ZERO_IDLE {
        ZERO_FRUITLESS.store(0, Ordering::Relaxed);
        ZERO_QUIET_UNTIL_MS.store(ms() + 1000, Ordering::Relaxed);
    }
}

/// The pages a request's array names at its turn: the title's table read now (`late_pages`), or
/// the snapshot when there is no table to read or it cannot be read. With
/// `XCL_DSTORAGE_LATE_PAGES=0`, the snapshot with its 0 entries read again (as before).
unsafe fn pages_now(p: &Pages, r: &Request, what: &str) -> Vec<usize> {
    let Some(at) = p.table else {
        return p.snapshot.clone();
    };
    let mut now = vec![0usize; p.snapshot.len()];
    let len = std::mem::size_of_val(&now[..]);
    if !read_own(at as usize, now.as_mut_ptr() as *mut u8, len) {
        return p.snapshot.clone();
    }
    if now.contains(&0) {
        look_again_while_zero(&mut now, at, len, r, what);
    }
    for (k, (&was, &is)) in p.snapshot.iter().zip(&now).enumerate() {
        if was == is {
            continue;
        }
        let class = if was == 0 { 0 } else if is == 0 { 2 } else { 1 };
        let n = LATE[class].fetch_add(1, Ordering::Relaxed);
        if class != 0 && n < 8 {
            crate::xlog_info!(
                "DirectStorage: {what} page table entry {k} at {at:#x} changed after EnqueueRequest: {was:#x} -> {is:#x} (the page it named before: {}); {} bytes, file offset {:#x}",
                crate::hle::kernelx::describe_physical_page(was),
                r.destination_size,
                r.offset
            );
        } else if class == 0 && n.is_power_of_two() && n >= 1024 {
            crate::xlog_info!("DirectStorage: {} page table entries filled in after EnqueueRequest so far", n + 1);
        }
    }
    now
}

unsafe fn read_own(at: usize, out: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0usize;
    at != 0 && ReadProcessMemory(GetCurrentProcess(), at as *const c_void, out as *mut c_void, len, &mut done) != 0 && done == len
}

/// Whether `n` bytes at `p` are committed, writable memory.
fn writable(p: usize, n: usize) -> bool {
    let Some(end) = p.checked_add(n) else { return false };
    crate::hle::kernelx::lazy::ensure(p, n);
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(p, n)) {
        return true;
    }
    let mut at = p;
    while at < end {
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)) } == 0 {
            return false;
        }
        let rw = 0x04 | 0x08 | 0x40 | 0x80; // PAGE_READWRITE / WRITECOPY / EXECUTE_READWRITE / EXECUTE_WRITECOPY
        if m.State != MEM_COMMIT || m.Protect & rw == 0 || m.Protect & 0x100 != 0 {
            return false;
        }
        at = m.BaseAddress as usize + m.RegionSize;
    }
    true
}

fn read_exact_at(f: &std::fs::File, offset: u64, buf: &mut [u8]) -> Result<(), HRESULT> {
    let mut done = 0;
    while done < buf.len() {
        match f.seek_read(&mut buf[done..], offset + done as u64) {
            Ok(0) => return Err(E_END_OF_FILE),
            Ok(n) => done += n,
            Err(e) if e.raw_os_error() == Some(38) => return Err(E_END_OF_FILE), // ERROR_HANDLE_EOF
            Err(e) => return Err(e.raw_os_error().map_or(E_ABORT, |c| (0x8007_0000u32 | (c as u32 & 0xFFFF)) as i32)),
        }
    }
    Ok(())
}

static REQUESTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// (requests run, bytes delivered, requests failed) so far
pub fn counters() -> (u64, u64, u64) {
    (REQUESTS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed), FAILED.load(Ordering::Relaxed))
}

/// Local diagnostic: the last request that wrote each 64 KiB page of title memory (where its
/// bytes landed for the CPU), so a copy out of a GPU view can tell whether its source was ever
/// streamed in, and a crash what last wrote the memory it read (`last_write_at`).
struct PageWrite {
    seq: u64,
    t: f64,
    bytes: u32,
    options: u64,
    dest: u64,
}
static PAGE_WRITES: Mutex<Option<std::collections::HashMap<usize, PageWrite>>> = Mutex::new(None);
static WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Whether `note_written` keeps what each request wrote where (`XCL_DSTORAGE_PAGE_LOG=0`: not):
/// a crash names the request that last wrote the memory its registers point at (`eh`), and
/// `XCL_TRACE_PAGES` the requests that write a traced page.
fn page_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_DSTORAGE_PAGE_LOG").map_or(true, |v| v.trim() != "0"))
}

fn note_written(pages: impl Iterator<Item = usize>, r: &Request) {
    if !page_log() {
        return;
    }
    // (the addresses first: `kernelx::page_address` takes kernelx's locks, which must not be
    // waited on while PAGE_WRITES is held – a crash's report reads it)
    let pages: Vec<usize> = pages.collect();
    let seq = WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let t = crate::log::uptime();
    let mut traced = Vec::new();
    {
        let mut g = PAGE_WRITES.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        for p in pages {
            m.insert(p & !0xFFFF, PageWrite { seq, t, bytes: r.destination_size, options: r.options, dest: r.destination });
            if crate::hle::kernelx::traced(p) {
                traced.push(p & !0xFFFF);
            }
        }
    }
    for p in traced {
        crate::xlog_info!(
            "[trace] DirectStorage request #{seq} (options {:#x}{}) wrote {} bytes at {:#x} (page offset {}): page {p:#x} now {:?} non-zero bytes",
            r.options,
            if r.dest_physical_pages() { ", physical pages" } else { "" },
            r.destination_size,
            r.destination,
            r.destination_page_offset,
            crate::hle::kernelx::page_nonzero(p)
        );
    }
}

/// `last_write_at` for a crash's report: the record is waited for 100 ms at most, once – a thread
/// stopped while it held it would hold it for good; after that each call looks once.
pub fn last_write_at_for_crash(addr: usize) -> String {
    static GAVE_UP: AtomicBool = AtomicBool::new(false);
    let tries = if GAVE_UP.load(Ordering::Relaxed) { 1 } else { 100 };
    for k in 0..tries {
        match PAGE_WRITES.try_lock() {
            Ok(g) => return describe_write(g.as_ref().and_then(|m| m.get(&(addr & !0xFFFF)))),
            Err(std::sync::TryLockError::Poisoned(e)) => return describe_write(e.into_inner().as_ref().and_then(|m| m.get(&(addr & !0xFFFF)))),
            Err(std::sync::TryLockError::WouldBlock) if k + 1 < tries => std::thread::sleep(std::time::Duration::from_millis(1)),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
    }
    GAVE_UP.store(true, Ordering::Relaxed);
    "unknown (the record is busy)".into()
}

fn describe_write(w: Option<&PageWrite>) -> String {
    match w {
        Some(w) => format!("request #{} at {:.3} s (options {:#x}, destination {:#x}, {} bytes)", w.seq, w.t, w.options, w.dest, w.bytes),
        None if page_log() => "no DirectStorage request".into(),
        None => "not recorded (XCL_DSTORAGE_PAGE_LOG=0)".into(),
    }
}

/// The DirectStorage request that last wrote the 64 KiB page of `addr`, as text.
pub fn last_write_at(addr: usize) -> String {
    let g = PAGE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    describe_write(g.as_ref().and_then(|m| m.get(&(addr & !0xFFFF))))
}

/// Local diagnostic: every live queue – entries enqueued and not submitted, entries submitted
/// and not run, requests run – for telling a title waiting on a queue that never ran its work.
static QUEUES: Mutex<Vec<std::sync::Weak<QueueInner>>> = Mutex::new(Vec::new());

pub fn probe_line() -> String {
    let mut g = QUEUES.lock().unwrap();
    g.retain(|w| w.strong_count() > 0);
    let parts: Vec<String> = g
        .iter()
        .filter_map(|w| w.upgrade())
        .enumerate()
        .map(|(k, q)| {
            let pending = q.pending.try_lock().map(|p| p.entries.len().to_string()).unwrap_or_else(|_| "?".into());
            let sent = q.sent.load(Ordering::Relaxed);
            let done = q.processed.load(Ordering::Relaxed);
            format!("q{k}({}, cap {}{}): pending {pending}, in flight {}, run {}", if q.source_memory { "memory" } else { "file" }, q.capacity, if q.closed.load(Ordering::Relaxed) { ", closed" } else { "" }, sent.saturating_sub(done), q.requests_run.load(Ordering::Relaxed))
        })
        .collect();
    let (n, bytes, failed) = counters();
    let l = late_page_counts();
    format!(
        "DirectStorage: {n} requests, {} MB, {failed} failed; title page tables at their turn: {} entries filled, {} moved, {} cleared since EnqueueRequest, 0 entries filled while waiting {} / left 0 {}; batches held for Submit {}, full queues sent {}; {}",
        bytes >> 20,
        l[0],
        l[1],
        l[2],
        l[3],
        l[4],
        HELD.load(Ordering::Relaxed),
        FULL_SENT.load(Ordering::Relaxed),
        parts.join("; ")
    )
}

/// Run a request; the destination gets the bytes or nothing.
unsafe fn execute(r: &Request, file: Option<&FileInner>, dest_pages: Option<&Pages>, src_pages: Option<&Pages>) -> Result<(), HRESULT> {
    let n = r.destination_size as usize;
    {
        // the first requests: where a title's data goes and how it is packed
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let k = N.fetch_add(1, Ordering::Relaxed);
        REQUESTS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n as u64, Ordering::Relaxed);
        if k < 16 || k.is_power_of_two() {
            crate::xlog_info!(
                "DirectStorage: request #{k}: options {:#x} ({} source{}), destination {:#x}{} ({n} bytes, page offset {}), source size {}, intermediate {}",
                r.options,
                if r.memory_source() { "memory" } else { "file" },
                if r.zlib() { ", zlib" } else { "" },
                r.destination,
                if r.dest_physical_pages() { " (physical pages)" } else { "" },
                r.destination_page_offset,
                r.source_size,
                r.intermediate_size
            );
        }
    }
    if !r.dest_physical_pages() && !writable(r.destination as usize, n) {
        return Err(E_ACCESS_VIOLATION);
    }
    let src: Vec<u8> = if r.memory_source() {
        let mut b = vec![0u8; r.source_size as usize];
        if r.source_physical_pages() {
            let pages = pages_now(src_pages.ok_or(E_ACCESS_VIOLATION)?, r, "source");
            if !crate::hle::kernelx::read_physical_pages(&pages, r.source_page_offset as usize, &mut b) {
                return Err(E_ACCESS_VIOLATION);
            }
        } else {
            if !crate::gpu::shader::readable(r.source as usize, r.source_size as usize) {
                return Err(E_ACCESS_VIOLATION);
            }
            if !b.is_empty() {
                std::ptr::copy_nonoverlapping(r.source as *const u8, b.as_mut_ptr(), b.len());
            }
        }
        b
    } else {
        let f = file.and_then(|f| f.handle()).ok_or(E_FILE_HANDLE)?;
        let mut b = vec![0u8; r.source_size as usize];
        read_exact_at(&f, r.offset, &mut b)?;
        b
    };

    let bc = r.bcpack();
    if r.swizzle() != 0 || (bc != 0 && !super::bcpack::can_decode(bc)) {
        return Err(E_DECOMPRESSION);
    }

    // the stages in the console's order: zlib, then BCPack
    let stage1: Vec<u8> = if r.zlib() {
        let stage1_len = if r.intermediate_size != 0 { r.intermediate_size as usize } else { n };
        let mut d = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&src, stage1_len).map_err(|_| E_ZLIB_DATA)?;
        // zlib yields `intermediate_size` bytes; when the title names none, the destination's
        // size, or before BCPack a stream of any size up to it. That last case is XCL's
        // leniency, as is a BCPack stream no smaller than its blocks: the GDK documents
        // `IntermediateSize` as the size of the stream BCPack reads, and what the console does
        // with a request that leaves it 0 was not tested.
        if d.len() != stage1_len && (bc == 0 || r.intermediate_size != 0) {
            return Err(E_ZLIB_DATA);
        }
        if bc == 0 && d.len() < n {
            d.resize(n, 0);
        }
        d
    } else {
        src
    };
    let payload = if bc != 0 { bcpack_unpack(r, &stage1, n)? } else { stage1 };

    if r.dest_physical_pages() {
        let dest = dest_pages.ok_or(E_ACCESS_VIOLATION)?;
        let late: Vec<usize>;
        let pages: &[usize] = if late_pages() {
            // the title's table as it is now (`late_pages`)
            late = pages_now(dest, r, "destination");
            &late
        } else if dest.snapshot.contains(&0) && crate::gpu::shader::readable(r.destination as usize, std::mem::size_of_val(&dest.snapshot[..])) {
            // (as before: an entry that was 0 at enqueue read again now)
            let snap = &dest.snapshot;
            late = (0..snap.len()).map(|k| if snap[k] != 0 { snap[k] } else { (r.destination as *const usize).add(k).read_unaligned() }).collect();
            &late
        } else {
            &dest.snapshot
        };
        let written = crate::hle::kernelx::write_physical_pages(pages, r.destination_page_offset as usize, &payload[..n]);
        if written {
            note_written(pages.iter().filter_map(|&p| crate::hle::kernelx::page_address(p)), r);
        }
        if !written {
            // (the pages the request was given: the title's table at its turn, or the snapshot)
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 64 {
                crate::xlog_warn!(
                    "DirectStorage: {n} bytes (page offset {}, file offset {:#x}) could not be written to its {} page(s) – the first not written: {}",
                    r.destination_page_offset,
                    r.offset,
                    pages.len(),
                    pages
                        .iter()
                        .find(|&&p| crate::hle::kernelx::page_address(p).is_none())
                        .or(pages.first())
                        .map_or("none".to_string(), |&p| crate::hle::kernelx::describe_physical_page(p))
                );
            }
            return Err(E_ACCESS_VIOLATION);
        }
    } else if n > 0 {
        std::ptr::copy_nonoverlapping(payload.as_ptr(), r.destination as *mut u8, n);
        let first = r.destination as usize & !0xFFFF;
        note_written((first..r.destination as usize + n).step_by(0x1_0000), r);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// queues
// ---------------------------------------------------------------------------------------

/// RAII wrapper holding one COM reference to an `ID3D12Fence` so it is never leaked on
/// queue close, cancellation, or drop.
struct FenceRef(usize);

impl FenceRef {
    unsafe fn signal(&self, value: u64) {
        let vt = *(self.0 as *const *const usize);
        let signal: unsafe extern "system" fn(usize, u64) -> HRESULT = std::mem::transmute(*vt.add(FENCE_SIGNAL));
        signal(self.0, value);
    }
}

impl Drop for FenceRef {
    fn drop(&mut self) {
        unsafe {
            let vt = *(self.0 as *const *const usize);
            let release: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(*vt.add(2));
            release(self.0);
        }
    }
}

enum Entry {
    Request {
        seq: u64,
        req: Request,
        file: Option<Arc<FileInner>>,
        dest_pages: Option<Pages>,
        src_pages: Option<Pages>,
    },
    /// refused at enqueue: reported in queue order by the worker (unless cancelled, as a request)
    Refused {
        seq: u64,
        hr: HRESULT,
        req: Request,
        file: Option<Arc<FileInner>>,
        /// a refused BCPack request under `XCL_DSTORAGE_BCPACK_FILL`: where its solid blocks go
        fill: Option<FillTarget>,
    },
    Status(Arc<StatusInner>, u32),
    /// a fence (one reference held) and the value it gets
    Signal(FenceRef, u64),
    #[cfg(test)]
    /// Test-only barrier to hold the worker deterministically while testing submitted-batch cancellation.
    Gate(Arc<std::sync::Barrier>),
}

struct Pending {
    entries: Vec<Entry>,
    next_seq: u64,
}

struct CancelRule {
    /// Cancels requests with `seq <= up_to_seq` (enqueued before this `CancelRequestsWithTag` call).
    up_to_seq: u64,
    mask: u64,
    value: u64,
}

struct FirstError {
    hr: HRESULT,
    request: Request,
    file: Vec<u16>,
}

struct QueueInner {
    desc: [u8; 0x18],
    source_memory: bool,
    capacity: usize,
    pending: Mutex<Pending>,
    cancels: Mutex<Vec<CancelRule>>,
    worker: Mutex<Option<mpsc::Sender<Vec<Entry>>>>,
    worker_active: (Mutex<bool>, Condvar),
    closed: AtomicBool,
    error_event: usize,
    errors: Mutex<(u32, Option<FirstError>)>,
    /// `XCL_DSTORAGE_BCPACK_FILL` when the queue was made
    bcpack_fill: AtomicBool,
    /// `XCL_DSTORAGE_BCPACK_ACCEPT` when the queue was made
    bcpack_accept: AtomicBool,
    /// (diagnostic `probe_line`) entries sent to the worker, entries it took, requests it ran
    sent: AtomicU64,
    processed: AtomicU64,
    requests_run: AtomicU64,
    /// (`submit_auto`) requests into the title's pages are held for its Submit now
    holding: AtomicBool,
}

impl QueueInner {
    fn fail(&self, hr: HRESULT, request: Request, file: Option<&FileInner>) {
        FAILED.fetch_add(1, Ordering::Relaxed);
        // a destination (or source) the request could not use: what that memory is – a title that
        // streams into address space XCL gave it wrongly fails here and nowhere else
        if hr == E_ACCESS_VIOLATION {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                let known = unsafe { VirtualQuery(request.destination as *const c_void, &mut m, std::mem::size_of_val(&m)) } != 0;
                let uma = crate::gpu::uma::get();
                crate::xlog_warn!(
                    "DirectStorage: access violation: options {:#x}, destination {:#x}{} ({} bytes, page offset {}): {} – state {:#x}, protect {:#x}, allocated with {:#x}, region {:#x}+{:#x}; unified memory window {:?}, sparse {}, graphics reservation {}",
                    request.options,
                    request.destination,
                    if request.dest_physical_pages() { " (a page array)" } else { "" },
                    request.destination_size,
                    request.destination_page_offset,
                    if known { "memory there" } else { "nothing known there" },
                    m.State,
                    m.Protect,
                    m.AllocationProtect,
                    m.AllocationBase as usize,
                    m.RegionSize,
                    uma.and_then(|u| u.window_of(request.destination as usize)),
                    uma.is_some_and(|u| u.is_sparse(request.destination as usize)),
                    crate::hle::kernelx::in_graphics_reservation(request.destination as usize)
                );

            }
        }
        // every failure (a title does not look at a request's result: a failed one is a model or
        // a texture left as it was); past 4096, every 1024th
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        let k = LOGGED.fetch_add(1, Ordering::Relaxed);
        if k < 4096 || k % 1024 == 0 {
            let source = if request.memory_source() {
                format!(
                    "{} bytes from memory at {:#x}{}",
                    request.source_size,
                    request.source,
                    if request.source_physical_pages() { format!(" (a page array, page offset {})", request.source_page_offset) } else { String::new() }
                )
            } else {
                format!(
                    "{} bytes at file offset {:#x} of {}",
                    request.source_size,
                    request.offset,
                    // (a request refused at EnqueueRequest has no file of XCL's)
                    file.map(|f| String::from_utf16_lossy(&f.path)).unwrap_or_else(|| format!("file object {:#x} (refused at EnqueueRequest)", request.source))
                )
            };
            crate::xlog_warn!(
                "DirectStorage: request failed ({hr:#x}, failure {}): options {:#x}, {} bytes into {:#x}{}, {source}",
                k + 1,
                request.options,
                request.destination_size,
                request.destination,
                if request.dest_physical_pages() { format!(" (a page array, page offset {})", request.destination_page_offset) } else { String::new() },
            );
        }
        let mut e = self.errors.lock().unwrap();
        e.0 += 1;
        if e.1.is_none() {
            e.1 = Some(FirstError { hr, request, file: file.map(|f| f.path.clone()).unwrap_or_default() });
        }
        unsafe { SetEvent(self.error_event as HANDLE) };
    }

    fn is_cancelled(&self, seq: u64, tag: u64) -> bool {
        let mut rules = self.cancels.lock().unwrap();
        // Worker processes requests in strictly increasing `seq` order, so rules with
        // `up_to_seq < seq` can never match this or any later request.
        rules.retain(|r| r.up_to_seq >= seq);
        rules.iter().any(|r| tag & r.mask == r.value)
    }

    fn submit(self: &Arc<Self>) {
        self.send(|entries| {
            self.holding.store(false, Ordering::Relaxed);
            std::mem::take(entries)
        });
    }

    /// A half-full queue submits by itself (as on the PC), but a request whose pages come from
    /// the title's own table (`Pages::table`), and everything after it, waits for the title's
    /// Submit: the title fills that table for the batch right before it (`late_pages`). In
    /// order, so a status or signal behind such a request waits with it. A full queue (one slot
    /// left, as the console counts them) sends all – the title cannot Submit while it waits for
    /// room.
    fn submit_auto(self: &Arc<Self>) {
        if !late_pages() {
            return self.submit();
        }
        let capacity = self.capacity.max(2);
        self.send(|entries| {
            if entries.len() + 1 >= capacity {
                if entries.iter().any(waits_for_submit) {
                    let n = FULL_SENT.fetch_add(1, Ordering::Relaxed);
                    if n < 4 {
                        crate::xlog_warn!("DirectStorage: a full queue ({} entries) runs requests into the title's pages before its Submit – with its page table as it is", entries.len());
                    }
                }
                self.holding.store(false, Ordering::Relaxed);
                return std::mem::take(entries);
            }
            if entries.len() < (capacity / 2).max(1) {
                // (half full when the title enqueued, no longer: a Submit took the entries meanwhile)
                return Vec::new();
            }
            let k = entries.iter().position(waits_for_submit).unwrap_or(entries.len());
            if k == entries.len() {
                self.holding.store(false, Ordering::Relaxed);
            } else if !self.holding.swap(true, Ordering::Relaxed) {
                // (a batch held: counted once, however many entries the title adds after)
                let n = HELD.fetch_add(1, Ordering::Relaxed);
                if n < 2 || (n + 1).is_power_of_two() && n >= 63 {
                    crate::xlog_info!("DirectStorage: a half-full queue submits {k} of its {} entries; the requests into the title's pages wait for its Submit ({} batches so far)", entries.len(), n + 1);
                }
            }
            entries.drain(..k).collect()
        });
    }

    /// The entries `take` picks from the pending ones, to the worker.
    fn send(self: &Arc<Self>, take: impl FnOnce(&mut Vec<Entry>) -> Vec<Entry>) {
        // Lock `worker` before `pending` so concurrent `Submit()` calls always enqueue
        // batches to the channel in strict `seq` order.
        let mut w = self.worker.lock().unwrap();
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let batch = take(&mut self.pending.lock().unwrap().entries);
        if batch.is_empty() {
            return;
        }
        if w.is_none() {
            let (tx, rx) = mpsc::channel::<Vec<Entry>>();
            let q = Arc::clone(self);
            *self.worker_active.0.lock().unwrap() = true;
            let started = std::thread::Builder::new().name("xcl-dstorage".into()).spawn(move || q.run(rx));
            if started.is_err() {
                *self.worker_active.0.lock().unwrap() = false;
                self.worker_active.1.notify_all();
                // Release `worker` before dropping `batch` so fence `Release` cannot re-enter under lock.
                drop(w);
                drop(batch);
                return;
            }
            *w = Some(tx);
        }
        let entries = batch.len() as u64;
        let sent = w.as_ref().unwrap().send(batch);
        if sent.is_ok() {
            self.sent.fetch_add(entries, Ordering::Relaxed);
        }
        // Release `worker` before dropping any unsent `batch` returned in `Err`.
        drop(w);
        drop(sent);
    }

    fn run(&self, rx: mpsc::Receiver<Vec<Entry>>) {
        struct ActiveGuard<'a>(&'a QueueInner);
        impl Drop for ActiveGuard<'_> {
            fn drop(&mut self) {
                *self.0.worker_active.0.lock().unwrap() = false;
                self.0.worker_active.1.notify_all();
            }
        }
        let _active = ActiveGuard(self);
        // the first failure of the requests since the last status entry
        let mut since_status = S_OK;
        for batch in rx {
            for e in batch {
                self.processed.fetch_add(1, Ordering::Relaxed);
                if self.closed.load(Ordering::Acquire) {
                    if let Entry::Status(s, i) = e {
                        if let Some(slot) = s.slots.get(i as usize) {
                            slot.store(E_QUEUE_CLOSED, Ordering::Release);
                        }
                    }
                    continue;
                }
                match e {
                    Entry::Request { seq, req, file, dest_pages, src_pages } => {
                        if self.is_cancelled(seq, req.tag) {
                            // Cancelled requests are skipped without affecting status or error record.
                            continue;
                        }
                        self.requests_run.fetch_add(1, Ordering::Relaxed);
                        if let Err(hr) = unsafe { execute(&req, file.as_deref(), dest_pages.as_ref(), src_pages.as_ref()) } {
                            self.fail(hr, req, file.as_deref());
                            if since_status >= 0 {
                                since_status = hr;
                            }
                        }
                    }
                    Entry::Refused { seq, hr, req, file, fill } => {
                        // a cancelled request is no failure, refused or not
                        if self.is_cancelled(seq, req.tag) {
                            continue;
                        }
                        let mut ok = false;
                        if let Some(t) = &fill {
                            let filled = unsafe { bcpack_fill(&req, t) };
                            if filled && self.bcpack_accept.load(Ordering::Relaxed) && bcpack_placeholder_eligible(&req) {
                                ok = true;
                                REQUESTS.fetch_add(1, Ordering::Relaxed);
                                BYTES.fetch_add(req.destination_size as u64, Ordering::Relaxed);
                                static ACCEPTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                                let n = ACCEPTED.fetch_add(1, Ordering::Relaxed) + 1;
                                if n <= 4 || n.is_power_of_two() {
                                    crate::xlog_info!(
                                        "DirectStorage: BCPack request #{n} (mode {}, {} bytes) fulfilled with solid-color fallback texture (S_OK)",
                                        req.bcpack(), req.destination_size
                                    );
                                }
                            }
                        }
                        if !ok {
                            self.fail(hr, req, file.as_deref());
                            if since_status >= 0 {
                                since_status = hr;
                            }
                        }
                    }
                    Entry::Status(s, i) => {
                        if let Some(slot) = s.slots.get(i as usize) {
                            slot.store(since_status, Ordering::Release);
                        }
                        since_status = S_OK;
                    }
                    Entry::Signal(fence, value) => unsafe {
                        fence.signal(value);
                    },
                    #[cfg(test)]
                    Entry::Gate(b) => {
                        b.wait();
                    }
                }
            }
        }
    }

    fn enqueue(self: &Arc<Self>, e: Entry) {
        let n = {
            let mut p = self.pending.lock().unwrap();
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            if let Entry::Status(ref s, i) = e {
                if let Some(slot) = s.slots.get(i as usize) {
                    slot.store(E_PENDING, Ordering::Release);
                }
            }
            p.entries.push(e);
            p.entries.len()
        };
        // as on PC: a half-full queue submits by itself
        if n >= (self.capacity / 2).max(1) {
            self.submit_auto();
        }
    }

    fn enqueue_request(self: &Arc<Self>, req: Request, file: Option<Arc<FileInner>>, dest_pages: Option<Pages>, src_pages: Option<Pages>) {
        self.enqueue_numbered(|seq| Entry::Request { seq, req, file, dest_pages, src_pages });
    }

    /// A request refused at enqueue, numbered as a request so `CancelRequestsWithTag` covers it.
    fn enqueue_refused(self: &Arc<Self>, hr: HRESULT, req: Request, file: Option<Arc<FileInner>>, fill: Option<FillTarget>) {
        self.enqueue_numbered(|seq| Entry::Refused { seq, hr, req, file, fill });
    }

    fn enqueue_numbered(self: &Arc<Self>, entry: impl FnOnce(u64) -> Entry) {
        let n = {
            let mut p = self.pending.lock().unwrap();
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            let seq = p.next_seq;
            p.next_seq += 1;
            p.entries.push(entry(seq));
            p.entries.len()
        };
        if n >= (self.capacity / 2).max(1) {
            self.submit_auto();
        }
    }
}

/// Whether `e` waits for the title's Submit when a half-full queue submits by itself
/// (`QueueInner::submit_auto`): a request whose pages come from the title's own table.
fn waits_for_submit(e: &Entry) -> bool {
    match e {
        Entry::Request { dest_pages, src_pages, .. } => [dest_pages, src_pages].into_iter().flatten().any(|p| p.table.is_some()),
        Entry::Refused { fill: Some(FillTarget::Pages(_, table)), .. } => table.is_some(),
        _ => false,
    }
}

/// half-full queues that left requests for the title's Submit; full queues that sent them
static HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FULL_SENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for QueueInner {
    fn drop(&mut self) {
        unsafe { CloseHandle(self.error_event as HANDLE) };
    }
}

fn queue_vtbl() -> &'static [usize] {
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        vtable(
            "IDStorageQueueX",
            &[
                queue_qi as usize,
                queue_add_ref as usize,
                queue_release as usize,
                queue_enqueue_request as usize,
                queue_enqueue_status as usize,
                queue_enqueue_signal as usize,
                queue_submit as usize,
                queue_cancel as usize,
                queue_close as usize,
                queue_get_error_event as usize,
                queue_retrieve_error_record as usize,
                queue_query as usize,
            ],
            18,
        )
    })
}

unsafe extern "system" fn factory_create_queue(_p: *mut c_void, desc: *const u8, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let raw: [u8; 0x18] = (desc as *const [u8; 0x18]).read_unaligned();
    let source = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let capacity = u16::from_le_bytes(raw[8..10].try_into().unwrap()) as usize;
    let priority = raw[10] as i8;
    if source > 1 {
        return E_QUEUE_TYPE;
    }
    if !(-1..=2).contains(&priority) || (source == 1 && priority != 2) {
        return E_QUEUE_PRIORITY;
    }
    if capacity < 2 {
        return E_QUEUE_CAPACITY;
    }
    let ev = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
    if ev.is_null() {
        return E_ABORT;
    }
    let bcpack_accept = bcpack_accept_from_env();
    if bcpack_accept {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::xlog_info!("DirectStorage: XCL_DSTORAGE_BCPACK_ACCEPT=1 active: BCPack requests will complete as S_OK with solid fallback textures");
        }
    }
    let inner = Arc::new(QueueInner {
        desc: raw,
        source_memory: source == 1,
        capacity,
        pending: Mutex::new(Pending { entries: Vec::new(), next_seq: 1 }),
        cancels: Mutex::new(Vec::new()),
        worker: Mutex::new(None),
        worker_active: (Mutex::new(false), Condvar::new()),
        closed: AtomicBool::new(false),
        error_event: ev as usize,
        errors: Mutex::new((0, None)),
        bcpack_fill: AtomicBool::new(bcpack_fill_from_env()),
        bcpack_accept: AtomicBool::new(bcpack_accept),
        sent: AtomicU64::new(0),
        processed: AtomicU64::new(0),
        requests_run: AtomicU64::new(0),
        holding: AtomicBool::new(false),
    });
    QUEUES.lock().unwrap().push(Arc::downgrade(&inner));
    let o = new_object(queue_vtbl(), inner);
    let hr = queue_qi(o, riid, out);
    queue_release(o);
    hr
}

unsafe fn queue<'a>(p: *mut c_void) -> &'a Arc<QueueInner> {
    inner::<QueueInner>(p)
}

unsafe extern "system" fn queue_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if !riid.is_null() && same(&*riid, &IID_QUEUE_X1) {
        return query(p, &IID_QUEUE_X1, riid, out, add_ref::<QueueInner>);
    }
    query(p, &IID_QUEUE, riid, out, add_ref::<QueueInner>)
}

unsafe extern "system" fn queue_add_ref(p: *mut c_void) -> u32 {
    add_ref::<QueueInner>(p)
}

unsafe extern "system" fn queue_release(p: *mut c_void) -> u32 {
    let obj = p as *mut Object<QueueInner>;
    let n = (*obj).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        let obj = Box::from_raw(obj);
        // Drop the channel sender so the worker thread exits and drops its
        // Arc<QueueInner> (breaking the worker <-> queue cycle).
        obj.inner.worker.lock().unwrap().take();
        drop(obj);
    }
    n
}

unsafe extern "system" fn queue_enqueue_request(p: *mut c_void, req: *const u8) {
    let q = queue(p);
    if q.closed.load(Ordering::Acquire) || req.is_null() {
        return;
    }
    let r = Request::parse(&*(req as *const [u8; REQUEST_BYTES]));
    if let Err(hr) = r.check(q.source_memory) {
        warn_once("EnqueueRequest", format_args!("refused ({hr:#x}): {r:x?}"));
        let mut fill = None;
        if hr == E_DECOMPRESSION && r.bcpack() != 0 {
            let diagnostic_fill = q.bcpack_fill.load(Ordering::Relaxed);
            let accept = q.bcpack_accept.load(Ordering::Relaxed) && bcpack_placeholder_eligible(&r);
            log_bcpack_refusal(&r, BCPACK.note(&r), diagnostic_fill, accept);
            if diagnostic_fill || accept {
                fill = if !r.dest_physical_pages() {
                    Some(FillTarget::Virtual)
                } else {
                    let table = (late_pages() && !on_own_stack(r.destination)).then_some(r.destination);
                    snapshot_page_list(r.destination, r.destination_page_offset, r.destination_size).ok().map(|l| FillTarget::Pages(l, table))
                };
            }
        }
        return q.enqueue_refused(hr, r, None, fill);
    }
    let file = if r.memory_source() {
        None
    } else {
        // only a file this factory opened
        let f = r.source as *mut c_void;
        let mut vt = 0usize;
        if !read_own(f as usize, &mut vt as *mut usize as *mut u8, 8) || vt != file_vtbl().as_ptr() as usize {
            return q.enqueue_refused(E_FILE_HANDLE, r, None, None);
        }
        Some(Arc::clone(inner::<FileInner>(f)))
    };
    let dest_pages = if r.dest_physical_pages() {
        match Pages::take(r.destination, r.destination_page_offset, r.destination_size) {
            Ok(pages) => Some(pages),
            Err(hr) => {
                return q.enqueue_refused(hr, r, file, None);
            }
        }
    } else {
        None
    };
    let src_pages = if r.memory_source() && r.source_physical_pages() {
        match Pages::take(r.source, r.source_page_offset, r.source_size) {
            Ok(pages) => Some(pages),
            Err(hr) => {
                return q.enqueue_refused(hr, r, file, None);
            }
        }
    } else {
        None
    };
    q.enqueue_request(r, file, dest_pages, src_pages);
}

unsafe extern "system" fn queue_enqueue_status(p: *mut c_void, array: *mut c_void, index: u32) {
    let q = queue(p);
    if q.closed.load(Ordering::Acquire)
        || array.is_null()
        || !crate::gpu::shader::readable(array as usize, std::mem::size_of::<usize>())
        || *(array as *const *const usize) != status_vtbl().as_ptr()
    {
        return;
    }
    let s = Arc::clone(inner::<StatusInner>(array));
    q.enqueue(Entry::Status(s, index));
}

unsafe extern "system" fn queue_enqueue_signal(p: *mut c_void, fence: *mut c_void, value: u64) {
    let q = queue(p);
    if q.closed.load(Ordering::Acquire) || fence.is_null() || !crate::gpu::shader::readable(fence as usize, std::mem::size_of::<usize>()) {
        return;
    }
    let vt = *(fence as *const *const usize);
    if vt.is_null() || !crate::gpu::shader::readable(vt as usize, (FENCE_SIGNAL + 1) * std::mem::size_of::<usize>()) {
        return;
    }
    let add: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(1));
    add(fence);
    q.enqueue(Entry::Signal(FenceRef(fence as usize), value));
}

unsafe extern "system" fn queue_submit(p: *mut c_void) {
    let q = queue(p);
    if !q.closed.load(Ordering::Acquire) {
        q.submit();
    }
}

/// Requests enqueued before this call (both pending and already submitted but not yet
/// executed) whose tag matches (`tag & mask == value`) are skipped without error.
unsafe extern "system" fn queue_cancel(p: *mut c_void, mask: u64, value: u64) {
    let q = queue(p);
    let (cutoff, was_holding) = {
        let mut pend = q.pending.lock().unwrap();
        let was_holding = q.holding.load(Ordering::Relaxed);
        pend.entries.retain(|e| !matches!(e, Entry::Request { req, .. } | Entry::Refused { req, .. } if req.tag & mask == value));
        (pend.next_seq.saturating_sub(1), was_holding)
    };
    if cutoff != 0 {
        let mut rules = q.cancels.lock().unwrap();
        if let Some(existing) = rules.iter_mut().find(|r| r.mask == mask && r.value == value) {
            existing.up_to_seq = existing.up_to_seq.max(cutoff);
        } else {
            rules.push(CancelRule { up_to_seq: cutoff, mask, value });
        }
    }
    if was_holding {
        // what a held batch kept back and nothing holds back now – the entries before the first
        // request still waiting for the title's Submit, all of them when none is left (the hold
        // ends) – goes: a queue that submits itself at half full had sent them (`submit_auto`)
        q.send(|entries| {
            if !q.holding.load(Ordering::Relaxed) {
                // (the hold ended meanwhile – a Submit, a full queue's send, another Cancel: what
                // is pending now is the title's next batch, for its Submit)
                return Vec::new();
            }
            let k = entries.iter().position(waits_for_submit).unwrap_or(entries.len());
            if k == entries.len() {
                q.holding.store(false, Ordering::Relaxed);
            }
            entries.drain(..k).collect()
        });
    }
}

unsafe extern "system" fn queue_close(p: *mut c_void) {
    let q = queue(p);
    // Lock `worker` then `pending` (same order as `submit`) so no racing enqueue or submit
    // can push new pending entries or spawn a new worker after `closed` is set.
    let drained = {
        let mut w = q.worker.lock().unwrap();
        let mut pend = q.pending.lock().unwrap();
        if q.closed.swap(true, Ordering::AcqRel) {
            Vec::new()
        } else {
            w.take();
            std::mem::take(&mut pend.entries)
        }
    };
    for e in drained {
        if let Entry::Status(s, i) = e {
            if let Some(slot) = s.slots.get(i as usize) {
                slot.store(E_QUEUE_CLOSED, Ordering::Release);
            }
        }
        // `Entry::Signal` drops `FenceRef` (calling Release); `Entry::Request` drops `FileInner`.
    }
    // Wait outside queue locks so no in-flight worker request can still touch caller buffers
    // after `Close()` returns (including for concurrent `Close()` callers).
    let (lock, cvar) = &q.worker_active;
    let mut active = lock.lock().unwrap();
    while *active {
        active = cvar.wait(active).unwrap();
    }
}

/// Returns a duplicated event handle owned by the caller (who closes it with `CloseHandle`).
unsafe extern "system" fn queue_get_error_event(p: *mut c_void) -> HANDLE {
    let mut h: HANDLE = std::ptr::null_mut();
    let me = GetCurrentProcess();
    if DuplicateHandle(me, queue(p).error_event as HANDLE, me, &mut h, 0, 0, DUPLICATE_SAME_ACCESS) == 0 {
        return std::ptr::null_mut();
    }
    h
}

/// DSTORAGE_ERROR_RECORD (0x290): failure count u32 @0, then the first failure: HRESULT @8,
/// command type @0xC (none: 0xFFFFFFFF), the request's options @0x10, destination @0x18 and
/// size @0x20, its file name @0x24 (0x104 UTF-16) and file offset @0x230 or memory source @0x238,
/// source size @0x240, cancellation tag @0x248 (name @0x250 not kept)
unsafe extern "system" fn queue_retrieve_error_record(p: *mut c_void, out: *mut u8) {
    if out.is_null() {
        return;
    }
    let q = queue(p);
    let mut rec = [0u8; ERROR_RECORD_BYTES];
    {
        let mut e = q.errors.lock().unwrap();
        match &e.1 {
            Some(f) => {
                rec[0..4].copy_from_slice(&e.0.to_le_bytes());
                rec[8..12].copy_from_slice(&f.hr.to_le_bytes());
                rec[0xC..0x10].copy_from_slice(&COMMAND_REQUEST.to_le_bytes());
                rec[0x10..0x18].copy_from_slice(&f.request.options.to_le_bytes());
                rec[0x18..0x20].copy_from_slice(&f.request.destination.to_le_bytes());
                rec[0x20..0x24].copy_from_slice(&f.request.destination_size.to_le_bytes());
                if f.request.memory_source() {
                    rec[0x238..0x240].copy_from_slice(&f.request.source.to_le_bytes());
                } else {
                    for (i, c) in f.file.iter().take(0x103).enumerate() {
                        rec[0x24 + 2 * i..0x26 + 2 * i].copy_from_slice(&c.to_le_bytes());
                    }
                    rec[0x230..0x238].copy_from_slice(&f.request.offset.to_le_bytes());
                }
                rec[0x240..0x244].copy_from_slice(&f.request.source_size.to_le_bytes());
                rec[0x248..0x250].copy_from_slice(&f.request.tag.to_le_bytes());
            }
            None => rec[0xC..0x10].copy_from_slice(&NO_COMMAND.to_le_bytes()),
        }
        e.0 = 0;
        e.1 = None;
        ResetEvent(q.error_event as HANDLE);
    }
    std::ptr::copy_nonoverlapping(rec.as_ptr(), out, ERROR_RECORD_BYTES);
}

/// DSTORAGE_QUEUE_INFO (0x1C): the queue's desc, empty slots, requests until it submits by
/// itself. While a batch is held for the title's Submit (`submit_auto`) its entries count as
/// sent – as a queue that submits itself at half full would have them – and the queue submits by
/// itself when it is full: a title that waits for room without a Submit must not wait on them.
unsafe extern "system" fn queue_query(p: *mut c_void, out: *mut u8) {
    if out.is_null() {
        return;
    }
    let q = queue(p);
    let (pending, holding) = {
        let p = q.pending.lock().unwrap();
        (p.entries.len(), q.holding.load(Ordering::Relaxed))
    };
    let (empty, until) = if holding {
        (q.capacity, q.capacity.saturating_sub(1 + pending).max(1))
    } else {
        (q.capacity.saturating_sub(pending), (q.capacity / 2).max(1).saturating_sub(pending).max(1))
    };
    let (empty, until) = (empty.min(u16::MAX as usize) as u16, until.min(u16::MAX as usize) as u16);
    let mut info = [0u8; 0x1C];
    info[..0x18].copy_from_slice(&q.desc);
    info[0x18..0x1A].copy_from_slice(&empty.to_le_bytes());
    info[0x1A..0x1C].copy_from_slice(&until.to_le_bytes());
    std::ptr::copy_nonoverlapping(info.as_ptr(), out, info.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(options: u64, dst: u64, dst_size: u32, src: u64, offset: u64, src_size: u32) -> [u8; REQUEST_BYTES] {
        let mut b = [0u8; REQUEST_BYTES];
        b[0..8].copy_from_slice(&options.to_le_bytes());
        b[8..16].copy_from_slice(&dst.to_le_bytes());
        b[0x18..0x1C].copy_from_slice(&dst_size.to_le_bytes());
        b[0x20..0x28].copy_from_slice(&src.to_le_bytes());
        b[0x28..0x30].copy_from_slice(&offset.to_le_bytes());
        b[0x30..0x34].copy_from_slice(&src_size.to_le_bytes());
        b
    }

    #[test]
    fn a_refused_factory_iid_returns_e_nointerface_and_clears_out() {
        unsafe {
            // The two IIDs the factory answers.
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let mut fx = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY_X1, &mut fx), S_OK);
            // An IID the factory does not answer: refused with E_NOINTERFACE, out pointer
            // cleared, and (per #161) the refusal is named in the log by warn_once.
            let unknown = GUID::from_u128(0xdead_beef_0000_4000_8000_001122334455);
            let mut p = 1usize as *mut c_void; // non-null on entry, must be cleared
            assert_eq!(DStorageGetFactory(&unknown, &mut p), E_NOINTERFACE);
            assert!(p.is_null(), "a refused QueryInterface clears the out pointer");
        }
    }

    #[test]
    fn requests_are_checked_like_the_console() {
        let ok = Request::parse(&request(0, 0x1000, 64, 0x2000, 0, 64));
        assert_eq!(ok.check(false), Ok(()));
        assert_eq!(ok.check(true), Err(E_SOURCE_TYPE));
        let mem = Request::parse(&request(SOURCE_MEMORY_BIT | 1, 0x1000, 64, 0x2000, 0x99, 20));
        assert_eq!((mem.offset, mem.check(true)), (0, Ok(())), "a memory source has no offset");
        assert_eq!(Request::parse(&request(1, 0x1000, 20, 0x2000, 0, 20)).check(false), Err(E_DESTINATION_SIZE));
        assert_eq!(Request::parse(&request(2 << BCPACK_SHIFT, 0x1000, 64, 0x2000, 0, 20)).check(false), Err(E_DECOMPRESSION), "BCPack BC2");
        assert_eq!(Request::parse(&request(6 << BCPACK_SHIFT, 0x1000, 64, 0x2000, 0, 20)).check(false), Ok(()), "BCPack BC6H");
        assert_eq!(Request::parse(&request(7 << BCPACK_SHIFT, 0x1000, 24, 0x2000, 0, 20)).check(false), Err(E_DESTINATION_SIZE), "BCPack BC7 part block");
        assert_eq!(Request::parse(&request(4 << BCPACK_SHIFT, 0x1000, 12, 0x2000, 0, 20)).check(false), Err(E_DESTINATION_SIZE), "BCPack BC4 part block");
        assert_eq!(Request::parse(&request(0, 0, 64, 0x2000, 0, 64)).check(false), Err(E_ACCESS_VIOLATION));
    }

    #[test]
    fn a_memory_queue_inflates_zlib_and_reports_through_status_and_errors() {
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let call = |i: usize| *vt.add(i);
            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[8..10].copy_from_slice(&8u16.to_le_bytes());
            desc[10] = 2;
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(call(3));
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            desc[10] = 0;
            let mut bad = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut bad), E_QUEUE_PRIORITY, "a memory queue is realtime");
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(call(5));
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

            let plain = b"XCL DirectStorage zlib payload, XCL DirectStorage zlib payload".to_vec();
            let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
            let mut dst = vec![0u8; plain.len()];
            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
            enqueue(q, request(SOURCE_MEMORY_BIT | 1, dst.as_mut_ptr() as u64, dst.len() as u32, packed.as_ptr() as u64, 0, packed.len() as u32).as_ptr());
            status(q, s, 0);
            // a refused request: the next status reports it, the error record names it
            enqueue(q, request(SOURCE_MEMORY_BIT, dst.as_mut_ptr() as u64, 8, packed.as_ptr() as u64, 0, 4).as_ptr());
            status(q, s, 1);
            submit(q);
            let sv = *(s as *const *const usize);
            let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));
            let t = std::time::Instant::now();
            while !complete(s, 1) && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert_eq!((hresult(s, 0), hresult(s, 1)), (S_OK, E_DESTINATION_SIZE));
            assert_eq!(dst, plain);
            let record: unsafe extern "system" fn(*mut c_void, *mut u8) = std::mem::transmute(*qv.add(10));
            let mut rec = [0u8; ERROR_RECORD_BYTES];
            record(q, rec.as_mut_ptr());
            assert_eq!((u32::from_le_bytes(rec[0..4].try_into().unwrap()), i32::from_le_bytes(rec[8..12].try_into().unwrap())), (1, E_DESTINATION_SIZE));
            let qinfo: unsafe extern "system" fn(*mut c_void, *mut u8) = std::mem::transmute(*qv.add(11));
            let mut info = [0u8; 0x1C];
            qinfo(q, info.as_mut_ptr());
            assert_eq!((info[10], u16::from_le_bytes([info[0x18], info[0x19]])), (2, 8));
            queue_close(q);
            queue_release(q);
            status_release(s);
        }
    }

    fn request_ex(
        options: u64,
        dst: u64,
        dst_page_offset: u16,
        dst_size: u32,
        src: u64,
        offset_or_page_off: u64,
        src_size: u32,
        intermediate_size: u32,
        tag: u64,
    ) -> [u8; REQUEST_BYTES] {
        let mut b = request(options, dst, dst_size, src, offset_or_page_off, src_size);
        b[0x10..0x12].copy_from_slice(&dst_page_offset.to_le_bytes());
        b[0x34..0x38].copy_from_slice(&intermediate_size.to_le_bytes());
        b[0x38..0x40].copy_from_slice(&tag.to_le_bytes());
        b
    }

    #[repr(C)]
    struct MockFence {
        vtbl: *const usize,
        refs: AtomicU32,
        signalled: std::sync::atomic::AtomicU64,
    }

    fn mock_fence_vtbl() -> &'static [usize] {
        unsafe extern "system" fn qi(_p: *mut c_void, _riid: *const GUID, _out: *mut *mut c_void) -> HRESULT {
            E_NOINTERFACE
        }
        unsafe extern "system" fn add(p: *mut c_void) -> u32 {
            (*(p as *const MockFence)).refs.fetch_add(1, Ordering::Relaxed) + 1
        }
        unsafe extern "system" fn rel(p: *mut c_void) -> u32 {
            (*(p as *const MockFence)).refs.fetch_sub(1, Ordering::AcqRel) - 1
        }
        unsafe extern "system" fn sig(p: *mut c_void, val: u64) -> HRESULT {
            (*(p as *const MockFence)).signalled.store(val, Ordering::Release);
            S_OK
        }
        static V: OnceLock<&'static [usize]> = OnceLock::new();
        V.get_or_init(|| {
            let mut v = vec![0usize; FENCE_SIGNAL + 1];
            v[0] = qi as usize;
            v[1] = add as usize;
            v[2] = rel as usize;
            v[FENCE_SIGNAL] = sig as usize;
            Box::leak(v.into_boxed_slice())
        })
    }

    #[test]
    fn cancel_pending_and_submitted_requests_by_tag() {
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));

            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // memory queue
            desc[8..10].copy_from_slice(&32u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 3, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
            let signal: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) = std::mem::transmute(*qv.add(5));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
            let cancel: unsafe extern "system" fn(*mut c_void, u64, u64) = std::mem::transmute(*qv.add(7));
            let record: unsafe extern "system" fn(*mut c_void, *mut u8) = std::mem::transmute(*qv.add(10));
            let sv = *(s as *const *const usize);
            let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

            let src_a = b"SUBMITTED_CANCELLED";
            let src_b = b"SUBMITTED_KEPT_____";
            let src_c = b"POST_CANCEL_MATCH__";
            let src_d = b"PENDING_CANCELLED__";
            let mut dst_a = vec![0u8; src_a.len()];
            let mut dst_b = vec![0u8; src_b.len()];
            let mut dst_c = vec![0u8; src_c.len()];
            let mut dst_d = vec![0u8; src_d.len()];

            let fence = MockFence {
                vtbl: mock_fence_vtbl().as_ptr(),
                refs: AtomicU32::new(1),
                signalled: std::sync::atomic::AtomicU64::new(0),
            };
            let fence_ptr = &fence as *const MockFence as *mut c_void;

            // Block the worker deterministically so the submitted batch sits in the channel.
            let gate = Arc::new(std::sync::Barrier::new(2));
            queue(q).enqueue(Entry::Gate(Arc::clone(&gate)));
            // Submitted + matching tag (0x1001 & 0xF000 == 0x1000) -> cancelled.
            enqueue(q, request_ex(SOURCE_MEMORY_BIT, dst_a.as_mut_ptr() as u64, 0, dst_a.len() as u32, src_a.as_ptr() as u64, 0, src_a.len() as u32, 0, 0x1001).as_ptr());
            // Submitted + matching tag pointing to unwritable address (0x10) -> cancelled before execute, so S_OK & 0 errors!
            enqueue(q, request_ex(SOURCE_MEMORY_BIT, 0x10, 0, 4, src_a.as_ptr() as u64, 0, 4, 0, 0x1002).as_ptr());
            // Submitted + non-matching tag (0x2001) -> executes.
            enqueue(q, request_ex(SOURCE_MEMORY_BIT, dst_b.as_mut_ptr() as u64, 0, dst_b.len() as u32, src_b.as_ptr() as u64, 0, src_b.len() as u32, 0, 0x2001).as_ptr());
            status(q, s, 0);
            signal(q, fence_ptr, 42);
            submit(q);
            assert_eq!(fence.refs.load(Ordering::Acquire), 2, "queue holds one fence reference");

            // Also enqueue an unsubmitted request with a matching tag before cancelling.
            enqueue(q, request_ex(SOURCE_MEMORY_BIT, dst_d.as_mut_ptr() as u64, 0, dst_d.len() as u32, src_d.as_ptr() as u64, 0, src_d.len() as u32, 0, 0x1003).as_ptr());
            cancel(q, 0xF000, 0x1000);

            // Enqueued AFTER CancelRequestsWithTag with a matching tag -> must NOT be cancelled.
            enqueue(q, request_ex(SOURCE_MEMORY_BIT, dst_c.as_mut_ptr() as u64, 0, dst_c.len() as u32, src_c.as_ptr() as u64, 0, src_c.len() as u32, 0, 0x1004).as_ptr());
            status(q, s, 1);
            submit(q);

            // Release the worker and wait for completion.
            gate.wait();
            let t = std::time::Instant::now();
            while !complete(s, 1) && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert!(complete(s, 0) && complete(s, 1));
            assert_eq!((hresult(s, 0), hresult(s, 1)), (S_OK, S_OK));
            assert!(dst_a.iter().all(|&b| b == 0), "submitted request should be cancelled");
            assert!(dst_d.iter().all(|&b| b == 0), "pending request should be cancelled");
            assert_eq!(dst_b.as_slice(), src_b);
            assert_eq!(dst_c.as_slice(), src_c, "request enqueued after cancel must run");
            assert_eq!(fence.signalled.load(Ordering::Acquire), 42);
            assert_eq!(fence.refs.load(Ordering::Acquire), 1, "fence reference released after signal");
            assert!(queue(q).cancels.lock().unwrap().is_empty(), "expired cancel rules are pruned");

            let mut rec = [0u8; ERROR_RECORD_BYTES];
            record(q, rec.as_mut_ptr());
            assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 0, "cancelled requests do not record errors");

            // Closing a queue with an unsubmitted signal must release its fence ref cleanly.
            signal(q, fence_ptr, 99);
            status(q, s, 2);
            assert_eq!(fence.refs.load(Ordering::Acquire), 2);
            queue_close(q);
            assert_eq!(fence.refs.load(Ordering::Acquire), 1, "queue_close releases pending fence");
            assert_eq!(hresult(s, 2), E_QUEUE_CLOSED);

            queue_release(q);
            status_release(s);
        }
    }

    /// A request refused at enqueue (here a file source on a memory queue) and
    /// then cancelled by tag – submitted or still pending – is no failure: "a cancelled request
    /// is not counted as a failure in either IDStorageStatusArray or DSTORAGE_ERROR_RECORD".
    /// One with a tag the cancel does not match, or enqueued after it, still fails.
    #[test]
    fn a_refused_request_that_is_cancelled_is_no_failure() {
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // memory queue
            desc[8..10].copy_from_slice(&32u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 3, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
            let cancel: unsafe extern "system" fn(*mut c_void, u64, u64) = std::mem::transmute(*qv.add(7));
            let record: unsafe extern "system" fn(*mut c_void, *mut u8) = std::mem::transmute(*qv.add(10));
            let sv = *(s as *const *const usize);
            let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

            // a file source on this memory queue: refused at enqueue with E_SOURCE_TYPE
            let not_a_file = [0usize; 2];
            let mut dst = [0u8; 4];
            let dst_ptr = dst.as_mut_ptr() as u64;
            let refused = |tag: u64| request_ex(0, dst_ptr, 0, 4, not_a_file.as_ptr() as u64, 0, 4, 0, tag);

            let gate = Arc::new(std::sync::Barrier::new(2));
            queue(q).enqueue(Entry::Gate(Arc::clone(&gate)));
            enqueue(q, refused(0x1001).as_ptr()); // submitted, cancelled below
            status(q, s, 0);
            submit(q);
            enqueue(q, refused(0x1002).as_ptr()); // pending, cancelled below
            enqueue(q, refused(0x2001).as_ptr()); // pending, another tag: still fails
            status(q, s, 1);
            cancel(q, 0xF000, 0x1000);
            enqueue(q, refused(0x1003).as_ptr()); // after the cancel: still fails
            status(q, s, 2);
            submit(q);
            gate.wait();
            let t = std::time::Instant::now();
            while !complete(s, 2) && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert!(complete(s, 0) && complete(s, 1) && complete(s, 2));
            assert_eq!(hresult(s, 0), S_OK, "the cancelled submitted request is no failure");
            assert_eq!(hresult(s, 1), E_SOURCE_TYPE, "the cancelled pending one is none; the other tag is one");
            assert_eq!(hresult(s, 2), E_SOURCE_TYPE, "enqueued after the cancel");
            let mut rec = [0u8; ERROR_RECORD_BYTES];
            record(q, rec.as_mut_ptr());
            assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 2, "two failures: tag 0x2001 and the one after the cancel");

            queue_close(q);
            queue_release(q);
            status_release(s);
        }
    }

    #[test]
    fn multi_stage_intermediate_size_validation_and_zlib() {
        // Validation matrix for Request::check
        let bc1 = 1u64 << BCPACK_SHIFT;
        let bc2 = 2u64 << BCPACK_SHIFT;
        let bc6h = 6u64 << BCPACK_SHIFT;
        let swiz = 1u64 << SWIZZLE_SHIFT;

        // Zlib only with valid intermediate_size (== dst and < dst)
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT, 0x1000, 0, 64, 0x2000, 0, 20, 64, 0)).check(false), Ok(()));
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT, 0x1000, 0, 128, 0x2000, 0, 20, 64, 0)).check(false), Ok(()));
        // Zlib only with invalid intermediate_size (<= src or > dst)
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT, 0x1000, 0, 128, 0x2000, 0, 20, 20, 0)).check(false), Err(E_DESTINATION_SIZE));
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT, 0x1000, 0, 64, 0x2000, 0, 20, 96, 0)).check(false), Err(E_DESTINATION_SIZE));
        // Two-stage zlib + BCPack: valid sizes -> Ok for a mode with a decoder, E_DECOMPRESSION for BC2; invalid intermediate -> E_DESTINATION_SIZE
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc6h, 0x1000, 0, 256, 0x2000, 0, 20, 64, 0)).check(false), Ok(()));
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc2, 0x1000, 0, 256, 0x2000, 0, 20, 64, 0)).check(false), Err(E_DECOMPRESSION));
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc1, 0x1000, 0, 256, 0x2000, 0, 20, 64, 0)).check(false), Ok(()));
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc1, 0x1000, 0, 256, 0x2000, 0, 20, 20, 0)).check(false), Err(E_DESTINATION_SIZE));
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc6h, 0x1000, 0, 256, 0x2000, 0, 20, 20, 0)).check(false), Err(E_DESTINATION_SIZE));
        assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc6h, 0x1000, 0, 64, 0x2000, 0, 20, 64, 0)).check(false), Err(E_DESTINATION_SIZE));
        // Single-stage BCPack: intermediate must be 0, then E_DECOMPRESSION for BC2
        assert_eq!(Request::parse(&request_ex(bc6h, 0x1000, 0, 256, 0x2000, 0, 20, 0, 0)).check(false), Ok(()));
        assert_eq!(Request::parse(&request_ex(bc2, 0x1000, 0, 256, 0x2000, 0, 20, 0, 0)).check(false), Err(E_DECOMPRESSION));
        assert_eq!(Request::parse(&request_ex(bc1, 0x1000, 0, 256, 0x2000, 0, 20, 0, 0)).check(false), Ok(()));
        assert_eq!(Request::parse(&request_ex(bc1, 0x1000, 0, 256, 0x2000, 0, 20, 64, 0)).check(false), Err(E_DESTINATION_SIZE));
        // Hardware swizzle mode unsupported
        assert_eq!(Request::parse(&request_ex(swiz, 0x1000, 0, 64, 0x2000, 0, 64, 0, 0)).check(false), Err(E_DECOMPRESSION));
        // SourceIsPhysicalPages requires memory source
        assert_eq!(Request::parse(&request_ex(SOURCE_PHYS_PAGES_BIT, 0x1000, 0, 64, 0x2000, 0, 64, 0, 0)).check(false), Err(E_SOURCE_TYPE));

        // End-to-end execution: zlib with intermediate_size < destination_size (padded destination)
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));

            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[8..10].copy_from_slice(&8u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

            let plain = b"XCL intermediate-buffer zlib test payload! XCL intermediate-buffer zlib test payload!".to_vec();
            let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
            assert!(packed.len() < plain.len());
            let mut dst = vec![0xCCu8; plain.len() + 32];

            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
            let sv = *(s as *const *const usize);
            let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

            // Valid intermediate_size == plain.len() < dst.len()
            enqueue(
                q,
                request_ex(SOURCE_MEMORY_BIT | ZLIB_BIT, dst.as_mut_ptr() as u64, 0, dst.len() as u32, packed.as_ptr() as u64, 0, packed.len() as u32, plain.len() as u32, 0).as_ptr(),
            );
            status(q, s, 0);
            // Wrong intermediate_size (1 byte off) -> E_ZLIB_DATA
            let mut dst_bad = vec![0u8; plain.len() + 32];
            enqueue(
                q,
                request_ex(SOURCE_MEMORY_BIT | ZLIB_BIT, dst_bad.as_mut_ptr() as u64, 0, dst_bad.len() as u32, packed.as_ptr() as u64, 0, packed.len() as u32, (plain.len() + 1) as u32, 0).as_ptr(),
            );
            status(q, s, 1);
            submit(q);

            let t = std::time::Instant::now();
            while !complete(s, 1) && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert_eq!((hresult(s, 0), hresult(s, 1)), (S_OK, E_ZLIB_DATA));
            assert_eq!(&dst[..plain.len()], plain.as_slice());
            assert!(dst[plain.len()..].iter().all(|&b| b == 0), "trailing padding zeroed");

            queue_close(q);
            queue_release(q);
            status_release(s);
        }
    }

    #[test]
    fn error_record_resets_after_retrieval_and_event_is_duplicated() {
        use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::WaitForSingleObject;

        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[8..10].copy_from_slice(&8u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 1, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

            // Caller owns and closes the returned error event handle without breaking the queue.
            let ev1 = queue_get_error_event(q);
            assert!(!ev1.is_null());
            assert_ne!(ev1 as usize, queue(q).error_event, "GetErrorEvent must return a duplicated handle");
            assert_eq!(WaitForSingleObject(ev1, 0), WAIT_TIMEOUT);
            assert_ne!(CloseHandle(ev1), 0);

            let ev2 = queue_get_error_event(q);
            assert!(!ev2.is_null());
            assert_eq!(WaitForSingleObject(ev2, 0), WAIT_TIMEOUT);

            // Trigger a refused request -> reported in queue order on Submit().
            let mut dst = [0u8; 8];
            let src = [0u8; 4];
            queue_enqueue_request(q, request(SOURCE_MEMORY_BIT, dst.as_mut_ptr() as u64, 8, src.as_ptr() as u64, 0, 4).as_ptr());
            queue_enqueue_status(q, s, 0);
            assert_eq!(WaitForSingleObject(ev2, 0), WAIT_TIMEOUT, "error event must not signal before Submit");
            queue_submit(q);
            let start = std::time::Instant::now();
            while !status_is_complete(s, 0) && start.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert_eq!(status_get_hresult(s, 0), E_DESTINATION_SIZE);
            assert_eq!(WaitForSingleObject(ev2, 0), WAIT_OBJECT_0, "error event must signal on failure");

            let mut rec = [0u8; ERROR_RECORD_BYTES];
            queue_retrieve_error_record(q, rec.as_mut_ptr());
            assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 1);
            assert_eq!(i32::from_le_bytes(rec[8..12].try_into().unwrap()), E_DESTINATION_SIZE);
            assert_eq!(u32::from_le_bytes(rec[0xC..0x10].try_into().unwrap()), COMMAND_REQUEST);
            assert_eq!(WaitForSingleObject(ev2, 0), WAIT_TIMEOUT, "RetrieveErrorRecord must reset error event");

            // Second retrieval sees cleared state.
            rec.fill(0xAA);
            queue_retrieve_error_record(q, rec.as_mut_ptr());
            assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 0);
            assert_eq!(u32::from_le_bytes(rec[0xC..0x10].try_into().unwrap()), NO_COMMAND);

            assert_ne!(CloseHandle(ev2), 0);
            queue_close(q);
            queue_release(q);
            status_release(s);
        }
    }

    /// The first failure carries the request's file offset, source size and cancellation tag
    /// (DSTORAGE_ERROR_FIRST_FAILURE @0x230 / 0x240 / 0x248), not only its destination and file.
    #[test]
    fn error_record_has_the_failed_requests_offset_source_size_and_tag() {
        unsafe {
            let path = std::env::temp_dir().join(format!("xcl-dstorage-error-record-{}.bin", std::process::id()));
            std::fs::write(&path, [0u8; 8]).unwrap();
            let wide: Vec<u16> = path.to_str().unwrap().encode_utf16().chain(Some(0)).collect();
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let open_file: unsafe extern "system" fn(*mut c_void, *const u16, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(4));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
            let mut desc = [0u8; 0x18];
            desc[8..10].copy_from_slice(&8u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut file = std::ptr::null_mut();
            assert_eq!(open_file(f, wide.as_ptr(), &IID_FILE, &mut file), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 1, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

            // 16 bytes at 0x100 of an 8-byte file
            let mut dst = [0u8; 16];
            queue_enqueue_request(q, request_ex(0, dst.as_mut_ptr() as u64, 0, 16, file as u64, 0x100, 16, 0, 0xABCD).as_ptr());
            queue_enqueue_status(q, s, 0);
            queue_submit(q);
            let start = std::time::Instant::now();
            while !status_is_complete(s, 0) && start.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert_ne!(status_get_hresult(s, 0), S_OK);

            let mut rec = [0u8; ERROR_RECORD_BYTES];
            queue_retrieve_error_record(q, rec.as_mut_ptr());
            assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 1);
            assert_eq!(u32::from_le_bytes(rec[0x20..0x24].try_into().unwrap()), 16);
            assert_eq!(u64::from_le_bytes(rec[0x230..0x238].try_into().unwrap()), 0x100, "FileOffset");
            assert_eq!(u32::from_le_bytes(rec[0x240..0x244].try_into().unwrap()), 16, "SourceSize");
            assert_eq!(u64::from_le_bytes(rec[0x248..0x250].try_into().unwrap()), 0xABCD, "CancellationTag");

            queue_close(q);
            queue_release(q);
            status_release(s);
            file_release(file);
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn queue_release_concurrent_breaks_worker_cycle() {
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[8..10].copy_from_slice(&8u16.to_le_bytes());
            desc[10] = 2;

            for _ in 0..32 {
                let mut q = std::ptr::null_mut();
                assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
                let mut s = std::ptr::null_mut();
                assert_eq!(create_status(f, 1, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
                let weak = Arc::downgrade(queue(q));

                // Start the worker thread with a buffer-free status entry.
                queue_enqueue_status(q, s, 0);
                queue_submit(q);

                // Race two Release() calls from refs == 2.
                assert_eq!(queue_add_ref(q), 2);
                let barrier = Arc::new(std::sync::Barrier::new(2));
                let q_addr = q as usize;
                let b2 = Arc::clone(&barrier);
                let t = std::thread::spawn(move || {
                    b2.wait();
                    queue_release(q_addr as *mut c_void);
                });
                barrier.wait();
                queue_release(q);
                t.join().unwrap();

                // Worker must exit and drop the final Arc<QueueInner>.
                let start = std::time::Instant::now();
                while weak.upgrade().is_some() && start.elapsed().as_secs() < 5 {
                    std::thread::yield_now();
                }
                assert!(weak.upgrade().is_none(), "concurrent Release leaked QueueInner / worker thread");
                status_release(s);
            }
        }
    }

    #[test]
    fn queue_validates_status_and_fence_pointers_and_closed_rejects_work() {
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[8..10].copy_from_slice(&8u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

            // Foreign object pointer (wrong vtable) must be ignored safely by EnqueueStatus.
            let bogus_vtbl: [usize; 4] = [0; 4];
            let mut bogus_obj: [*const usize; 2] = [bogus_vtbl.as_ptr(), std::ptr::null()];
            queue_enqueue_status(q, bogus_obj.as_mut_ptr() as *mut c_void, 0);
            // Null-vtable fence must be ignored safely by EnqueueSignal.
            let mut null_vtbl_fence: [*const usize; 1] = [std::ptr::null()];
            queue_enqueue_signal(q, null_vtbl_fence.as_mut_ptr() as *mut c_void, 1);
            assert!(queue(q).pending.lock().unwrap().entries.is_empty());

            // Pending status fails with E_QUEUE_CLOSED on Close().
            queue_enqueue_status(q, s, 0);
            queue_close(q);
            assert_eq!(status_get_hresult(s, 0), E_QUEUE_CLOSED);

            // Subsequent EnqueueStatus / Submit on closed queue do not mutate status or spawn a worker.
            inner::<StatusInner>(s).slots[1].store(S_OK, Ordering::Release);
            queue_enqueue_status(q, s, 1);
            queue_submit(q);
            assert_eq!(status_get_hresult(s, 1), S_OK);
            assert!(queue(q).pending.lock().unwrap().entries.is_empty());
            assert!(queue(q).worker.lock().unwrap().is_none());

            queue_release(q);
            status_release(s);
        }
    }

    /// A slot nothing was enqueued into is complete with S_OK, so a title that waits for
    /// IsComplete before (re)using a slot does not wait forever on its first use.
    #[test]
    fn a_new_status_array_slot_is_complete() {
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 4, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
            assert!(status_is_complete(s, 3));
            assert_eq!(status_get_hresult(s, 3), S_OK);
            status_release(s);
        }
    }

    /// A destination page array whose entry is still 0 at EnqueueRequest and gets its page
    /// before the request's turn: the data arrives (a retail title's streaming).
    #[test]
    fn a_destination_page_filled_in_after_enqueue() {
        use crate::hle::kernelx::{AllocateTitlePhysicalPages, FreeTitlePhysicalPages, MapTitlePhysicalPages, PHYS_PAGE_SIZE};
        if crate::gpu::uma::get().is_none() {
            return;
        }
        unsafe {
            let mut count = 2usize;
            let mut pages = [0usize; 2];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, pages.as_mut_ptr()), 1);

            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[8..10].copy_from_slice(&16u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
            let sv = *(s as *const *const usize);
            let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

            // where the pages can be read back: mapped into a reservation
            let reserved = windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(),
                2 * PHYS_PAGE_SIZE,
                windows_sys::Win32::System::Memory::MEM_RESERVE,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
            );
            assert!(!reserved.is_null());
            assert_eq!(MapTitlePhysicalPages(reserved, 2, 0, 4, pages.as_mut_ptr()), reserved);

            // 0. the title's table: the second entry has no page yet when the request is enqueued
            let data: Vec<u8> = (0..0x1800u32).map(|i| (i * 13 + 5) as u8).collect();
            let page_off = (PHYS_PAGE_SIZE - 0x800) as u16;
            let mut table = Box::new([pages[0], 0usize]);
            enqueue(q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, table.as_ptr() as u64, page_off, data.len() as u32, data.as_ptr() as u64, 0, data.len() as u32, 0, 0).as_ptr());
            std::ptr::write_volatile(&mut table[1], pages[1]);
            status(q, s, 0);

            // 1. an entry that is still 0 at the request's turn is refused as before
            let empty = Box::new([0usize]);
            enqueue(q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, empty.as_ptr() as u64, 0, 16, data.as_ptr() as u64, 0, 16, 0, 0).as_ptr());
            status(q, s, 1);

            submit(q);
            let t = std::time::Instant::now();
            while !complete(s, 1) && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert_eq!((hresult(s, 0), hresult(s, 1)), (S_OK, E_ACCESS_VIOLATION));
            let got = std::slice::from_raw_parts((reserved as *const u8).add(page_off as usize), data.len());
            assert_eq!(got, &data[..], "the bytes cross from the page that was there into the one filled in later");

            MapTitlePhysicalPages(reserved, 2, 0, 4, std::ptr::null_mut());
            windows_sys::Win32::System::Memory::VirtualFree(reserved, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
            queue_close(q);
            queue_release(q);
            status_release(s);
        }
    }

    /// (tests) A queue of `capacity` entries reading from memory, a status array, and the methods
    /// the tests call. Dropped – an assertion that fails too – it is closed, which waits for its
    /// worker, and released: declare the buffers its requests read before it.
    struct TestQueue {
        q: *mut c_void,
        s: *mut c_void,
        enqueue: unsafe extern "system" fn(*mut c_void, *const u8),
        status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32),
        submit: unsafe extern "system" fn(*mut c_void),
        query: unsafe extern "system" fn(*mut c_void, *mut u8),
        complete: unsafe extern "system" fn(*mut c_void, u32) -> bool,
        hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT,
    }

    unsafe fn test_queue(capacity: u16, statuses: u32) -> TestQueue {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&capacity.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, statuses, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
        let (qv, sv) = (*(q as *const *const usize), *(s as *const *const usize));
        TestQueue {
            q,
            s,
            enqueue: std::mem::transmute(*qv.add(3)),
            status: std::mem::transmute(*qv.add(4)),
            submit: std::mem::transmute(*qv.add(6)),
            query: std::mem::transmute(*qv.add(11)),
            complete: std::mem::transmute(*sv.add(3)),
            hresult: std::mem::transmute(*sv.add(4)),
        }
    }

    impl TestQueue {
        unsafe fn wait(&self, index: u32) -> HRESULT {
            let t = std::time::Instant::now();
            while !(self.complete)(self.s, index) && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert!((self.complete)(self.s, index), "status {index} never completed");
            (self.hresult)(self.s, index)
        }

        /// DSTORAGE_QUEUE_INFO: (empty slots, requests until the queue submits by itself)
        unsafe fn info(&self) -> (u16, u16) {
            let mut info = [0u8; 0x1C];
            (self.query)(self.q, info.as_mut_ptr());
            (u16::from_le_bytes([info[0x18], info[0x19]]), u16::from_le_bytes([info[0x1A], info[0x1B]]))
        }
    }

    impl Drop for TestQueue {
        fn drop(&mut self) {
            unsafe {
                queue_close(self.q);
                queue_release(self.q);
                status_release(self.s);
            }
        }
    }

    /// (tests) `n` title physical pages mapped side by side into a new reservation at `at`, each
    /// filled with a byte; unmapped and freed when dropped.
    struct Mapped {
        pages: Vec<usize>,
        at: *mut u8,
    }

    unsafe fn mapped_pages(n: usize, fill: u8) -> Mapped {
        use crate::hle::kernelx::{AllocateTitlePhysicalPages, MapTitlePhysicalPages, PHYS_PAGE_SIZE};
        let mut count = n;
        let mut pages = vec![0usize; n];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, pages.as_mut_ptr()), 1);
        let reserved = windows_sys::Win32::System::Memory::VirtualAlloc(
            std::ptr::null(),
            n * PHYS_PAGE_SIZE,
            windows_sys::Win32::System::Memory::MEM_RESERVE,
            windows_sys::Win32::System::Memory::PAGE_READWRITE,
        );
        assert!(!reserved.is_null());
        assert_eq!(MapTitlePhysicalPages(reserved, n, 0, 4, pages.as_mut_ptr()), reserved);
        std::ptr::write_bytes(reserved as *mut u8, fill, n * PHYS_PAGE_SIZE);
        Mapped { pages, at: reserved as *mut u8 }
    }

    impl Drop for Mapped {
        fn drop(&mut self) {
            use crate::hle::kernelx::{FreeTitlePhysicalPages, MapTitlePhysicalPages};
            unsafe {
                MapTitlePhysicalPages(self.at as *mut c_void, self.pages.len(), 0, 4, std::ptr::null_mut());
                windows_sys::Win32::System::Memory::VirtualFree(self.at as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
                FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
            }
        }
    }

    /// An entry of the title's page table that names one page at EnqueueRequest and another by the
    /// request's turn (a page the title freed and took again for the batch): the data goes to the
    /// page the table names then, and the first page keeps what it held. (Read at EnqueueRequest,
    /// a texture's blocks went over a live object's data in GTA VI's world – run 63.)
    #[test]
    fn a_page_table_entry_changed_after_enqueue_is_read_at_the_requests_turn() {
        use crate::hle::kernelx::PHYS_PAGE_SIZE;
        if crate::gpu::uma::get().is_none() || !late_pages() {
            return;
        }
        unsafe {
            let m = mapped_pages(2, 0xAA);
            let data: Vec<u8> = (0..0x400u32).map(|i| (i * 7 + 3) as u8).collect();
            let mut table = Box::new([m.pages[0]]);
            let t = test_queue(16, 1);
            let moved_before = late_page_counts()[1];
            (t.enqueue)(t.q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, table.as_ptr() as u64, 0x100, data.len() as u32, data.as_ptr() as u64, 0, data.len() as u32, 0, 0).as_ptr());
            // the title's table names another page by the time it submits
            std::ptr::write_volatile(&mut table[0], m.pages[1]);
            (t.status)(t.q, t.s, 0);
            (t.submit)(t.q);
            assert_eq!(t.wait(0), S_OK);
            let first = std::slice::from_raw_parts(m.at.add(0x100), data.len());
            let second = std::slice::from_raw_parts(m.at.add(PHYS_PAGE_SIZE + 0x100), data.len());
            assert_eq!(second, &data[..], "the data goes to the page the table names at the request's turn");
            assert!(first.iter().all(|&b| b == 0xAA), "the page the table named before keeps what it held");
            assert!(late_page_counts()[1] > moved_before);
        }
    }

    /// A half-full queue submits by itself, but requests into the title's pages – whose table the
    /// title fills right before its Submit – wait for that Submit: none runs with its entry still
    /// naming the page it named before (a page the title freed: what ran early would write
    /// there), and all run into the pages the title names when it submits.
    #[test]
    fn a_half_full_queue_leaves_requests_into_the_titles_pages_for_its_submit() {
        use crate::hle::kernelx::PHYS_PAGE_SIZE;
        if crate::gpu::uma::get().is_none() || !late_pages() {
            return;
        }
        unsafe {
            // page 0: where the batch goes; page 1: what the table named before
            let m = mapped_pages(2, 0xEE);
            std::ptr::write_bytes(m.at.add(PHYS_PAGE_SIZE), 0xDD, PHYS_PAGE_SIZE);
            let before = std::slice::from_raw_parts(m.at.add(PHYS_PAGE_SIZE), PHYS_PAGE_SIZE);
            let data: Vec<u8> = (0..0x500u32).map(|i| (i * 11 + 1) as u8).collect();
            // one entry per request, all naming the old page when they are enqueued (half of 16
            // is 8: the queue submits by itself at the 8th)
            let mut table = Box::new([m.pages[1]; 10]);
            let t = test_queue(16, 1);
            let held = HELD.load(Ordering::Relaxed);
            for k in 0..10usize {
                (t.enqueue)(t.q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, table.as_ptr().add(k) as u64, (0x100 * k) as u16, 0x80, data.as_ptr().add(0x80 * k) as u64, 0, 0x80, 0, 0).as_ptr());
            }
            (t.status)(t.q, t.s, 0);
            std::thread::sleep(std::time::Duration::from_millis(200));
            assert!(!(t.complete)(t.s, 0), "nothing runs before the title's Submit");
            assert!(before.iter().all(|&b| b == 0xDD), "no request wrote into the page its table named before the title filled it");
            assert!(std::slice::from_raw_parts(m.at, 0x1000).iter().all(|&b| b == 0xEE));
            assert!(HELD.load(Ordering::Relaxed) > held, "the batch was held");
            for k in 0..10 {
                std::ptr::write_volatile(&mut table[k], m.pages[0]);
            }
            (t.submit)(t.q);
            assert_eq!(t.wait(0), S_OK, "every request ran with the table as the title filled it");
            for k in 0..10usize {
                assert_eq!(std::slice::from_raw_parts(m.at.add(0x100 * k), 0x80), &data[0x80 * k..0x80 * (k + 1)], "request {k}");
            }
            assert!(before.iter().all(|&b| b == 0xDD), "the page the table named before keeps what it held");
        }
    }

    /// Query tells the queue as it is: entries pending before the half-full point count against
    /// the empty slots and toward its own submit; while a batch is held for the title's Submit
    /// its entries count as sent and the queue says it submits by itself when it is full – and it
    /// does: a title that waits for room without a Submit gets its requests run by enqueueing on.
    #[test]
    fn query_tells_a_held_batch_as_it_is_and_the_full_queue_sends_it() {
        if crate::gpu::uma::get().is_none() || !late_pages() {
            return;
        }
        unsafe {
            let m = mapped_pages(1, 0x33);
            let data: Vec<u8> = (0..0x780u32).map(|i| (i * 13 + 7) as u8).collect();
            let table = Box::new([m.pages[0]; 15]);
            let t = test_queue(16, 1);
            let request = |k: usize| request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, table.as_ptr().add(k) as u64, (0x100 * k) as u16, 0x80, data.as_ptr().add(0x80 * k) as u64, 0, 0x80, 0, 0);
            assert_eq!(t.info(), (16, 8), "an empty queue: all slots, half of them to its own submit");
            for k in 0..3 {
                (t.enqueue)(t.q, request(k).as_ptr());
            }
            assert_eq!(t.info(), (13, 5), "3 pending, nothing held yet");
            // 10 requests (held at the 8th) and a status: 11 entries, 4 to the full queue's send
            for k in 3..10 {
                (t.enqueue)(t.q, request(k).as_ptr());
            }
            (t.status)(t.q, t.s, 0);
            assert_eq!(t.info(), (16, 4));
            for k in 10..13 {
                (t.enqueue)(t.q, request(k).as_ptr());
                assert_eq!(t.info(), (16, (3 - (k - 10)) as u16), "request {k}");
            }
            assert!(!(t.complete)(t.s, 0), "held until the queue is full");
            (t.enqueue)(t.q, request(13).as_ptr());
            assert_eq!(t.wait(0), S_OK, "the full queue sent the held batch without a Submit");
            for k in 0..10usize {
                assert_eq!(std::slice::from_raw_parts(m.at.add(0x100 * k), 0x80), &data[0x80 * k..0x80 * (k + 1)], "request {k}");
            }
            assert_eq!(t.info(), (16, 8), "nothing held, nothing pending");
        }
    }

    /// Cancelling requests of a held batch: the hold lasts while a request waiting for the
    /// title's Submit is left; once none is, the hold ends and what it kept back – a status here –
    /// goes without a Submit, and Query tells an empty queue again.
    #[test]
    fn cancelling_a_held_batch_ends_the_hold_and_sends_what_it_kept_back() {
        if crate::gpu::uma::get().is_none() || !late_pages() {
            return;
        }
        unsafe {
            let m = mapped_pages(1, 0x44);
            let data = vec![0x5Au8; 0x80 * 10];
            let table = Box::new([m.pages[0]; 10]);
            let t = test_queue(16, 1);
            // requests 0-4 tagged 0x10, 5-9 tagged 0x20 (held at the 8th), then a status
            for k in 0..10usize {
                let tag = if k < 5 { 0x10 } else { 0x20 };
                (t.enqueue)(t.q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, table.as_ptr().add(k) as u64, (0x100 * k) as u16, 0x80, data.as_ptr().add(0x80 * k) as u64, 0, 0x80, 0, tag).as_ptr());
            }
            (t.status)(t.q, t.s, 0);
            let q = queue(t.q);
            assert!(q.holding.load(Ordering::Relaxed), "held at the 8th");
            queue_cancel(t.q, 0xFF, 0x10);
            assert!(q.holding.load(Ordering::Relaxed), "requests 5-9 still wait for the Submit");
            assert_eq!(t.info(), (16, 9), "6 entries held: 9 more to the full queue's send");
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert!(!(t.complete)(t.s, 0), "the status waits behind them");
            queue_cancel(t.q, 0xFF, 0x20);
            assert!(!q.holding.load(Ordering::Relaxed), "no request waits for the Submit any more");
            assert_eq!(t.wait(0), S_OK, "what the hold kept back went without a Submit");
            assert_eq!(t.info(), (16, 8));
            assert!(std::slice::from_raw_parts(m.at, 0x1000).iter().all(|&b| b == 0x44), "the cancelled requests wrote nothing");
        }
    }

    /// A full queue (one slot left) sends all it holds, requests into the title's pages too: the
    /// title cannot Submit while it waits for room.
    #[test]
    fn a_full_queue_sends_requests_into_the_titles_pages() {
        if crate::gpu::uma::get().is_none() || !late_pages() {
            return;
        }
        unsafe {
            let m = mapped_pages(1, 0x11);
            let data: Vec<u8> = (0..0x180u32).map(|i| (i * 5 + 9) as u8).collect();
            let table = Box::new([m.pages[0]; 3]);
            let t = test_queue(4, 1);
            for k in 0..3usize {
                (t.enqueue)(t.q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, table.as_ptr().add(k) as u64, (0x100 * k) as u16, 0x80, data.as_ptr().add(0x80 * k) as u64, 0, 0x80, 0, 0).as_ptr());
            }
            // 3 of 4 slots taken: sent without a Submit
            let last = std::slice::from_raw_parts(m.at.add(0x200), 0x80);
            let t0 = std::time::Instant::now();
            while last != &data[0x100..0x180] && t0.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert_eq!(last, &data[0x100..0x180], "the full queue ran its requests without a Submit");
            (t.status)(t.q, t.s, 0);
            (t.submit)(t.q);
            assert_eq!(t.wait(0), S_OK);
        }
    }

    /// A page table naming no page at its request's turn is looked at again for a few ms: an
    /// entry the title fills by then is used; one it leaves 0 stays 0, and after a few such
    /// requests in a row the looks stop for a second.
    #[test]
    fn a_page_table_entry_still_0_at_its_turn_is_looked_at_again() {
        unsafe {
            ZERO_QUIET_UNTIL_MS.store(0, Ordering::Relaxed);
            ZERO_FRUITLESS.store(0, Ordering::Relaxed);
            let r = Request::default();
            // filled by the time of the first look
            let filled_table = Box::new([0x1234usize, 0x5678]);
            let mut now = vec![0x1234usize, 0];
            let filled = LATE[3].load(Ordering::Relaxed);
            look_again_while_zero(&mut now, filled_table.as_ptr() as u64, 16, &r, "test");
            assert_eq!(now, [0x1234, 0x5678]);
            assert!(LATE[3].load(Ordering::Relaxed) > filled);
            // left 0: the looks end with the entry 0
            let empty = Box::new([0usize; 2]);
            for _ in 0..ZERO_IDLE {
                let mut now = vec![0usize; 2];
                let left = LATE[4].load(Ordering::Relaxed);
                look_again_while_zero(&mut now, empty.as_ptr() as u64, 16, &r, "test");
                assert_eq!(now, [0, 0]);
                assert!(LATE[4].load(Ordering::Relaxed) > left);
            }
            // … and after ZERO_IDLE such requests none looks for a second: a filled table is not
            // read again
            let mut now = vec![0usize; 2];
            look_again_while_zero(&mut now, filled_table.as_ptr() as u64, 16, &r, "test");
            assert_eq!(now, [0, 0], "no look while the looks rest");
            std::thread::sleep(std::time::Duration::from_millis(1100));
            look_again_while_zero(&mut now, filled_table.as_ptr() as u64, 16, &r, "test");
            assert_eq!(now, [0x1234, 0x5678], "looks again a second later");
        }
    }

    #[test]
    fn physical_page_destinations_and_sources() {
        use crate::hle::kernelx::{AllocateTitlePhysicalPages, FreeTitlePhysicalPages, MapTitlePhysicalPages, PHYS_PAGE_SIZE};
        if crate::gpu::uma::get().is_none() {
            return;
        }
        unsafe {
            let mut count = 3usize;
            let mut pages = [0usize; 3];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, pages.as_mut_ptr()), 1);

            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));

            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[8..10].copy_from_slice(&16u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 4, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
            let sv = *(s as *const *const usize);
            let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

            // 1. Zlib inflate into scattered physical pages [pages[2], pages[0]] crossing a 64 KiB boundary.
            let plain: Vec<u8> = (0..0x1000u32).map(|i| ((i * 37) ^ (i >> 3)) as u8).collect();
            let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
            let page_off = (PHYS_PAGE_SIZE - 0x800) as u16;
            let mut scattered = [pages[2], pages[0]];
            enqueue(
                q,
                request_ex(
                    SOURCE_MEMORY_BIT | ZLIB_BIT | DEST_PHYS_PAGES_BIT,
                    scattered.as_ptr() as u64,
                    page_off,
                    plain.len() as u32,
                    packed.as_ptr() as u64,
                    0,
                    packed.len() as u32,
                    0,
                    0,
                )
                .as_ptr(),
            );
            // Clobber the stack array before Submit() to verify the page list was snapshotted at enqueue.
            std::ptr::write_volatile(&mut scattered, [0, 0]);
            status(q, s, 0);

            // 2. Read back from those scattered physical pages via SourceIsPhysicalPages into plain memory.
            let mut readback = vec![0u8; plain.len()];
            let src_scattered = [pages[2], pages[0]];
            enqueue(
                q,
                request_ex(
                    SOURCE_MEMORY_BIT | SOURCE_PHYS_PAGES_BIT,
                    readback.as_mut_ptr() as u64,
                    0,
                    readback.len() as u32,
                    src_scattered.as_ptr() as u64,
                    page_off as u64,
                    readback.len() as u32,
                    0,
                    0,
                )
                .as_ptr(),
            );
            status(q, s, 1);

            // 3. Map pages[1] into a reserved virtual address (like a streamed texture) and write via physical page!
            let reserved = windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(),
                PHYS_PAGE_SIZE,
                windows_sys::Win32::System::Memory::MEM_RESERVE,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
            );
            assert!(!reserved.is_null());
            assert_eq!(MapTitlePhysicalPages(reserved, 1, 0, 4, &mut pages[1]), reserved);
            let streamed = b"DIRECTSTORAGE_TO_MAPPED_PAGE";
            let mapped_list = [pages[1]];
            enqueue(
                q,
                request_ex(
                    SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT,
                    mapped_list.as_ptr() as u64,
                    0x40,
                    streamed.len() as u32,
                    streamed.as_ptr() as u64,
                    0,
                    streamed.len() as u32,
                    0,
                    0,
                )
                .as_ptr(),
            );
            status(q, s, 2);

            // 4. Invalid physical page number -> E_ACCESS_VIOLATION.
            let bogus = [usize::MAX];
            enqueue(
                q,
                request_ex(
                    SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT,
                    bogus.as_ptr() as u64,
                    0,
                    streamed.len() as u32,
                    streamed.as_ptr() as u64,
                    0,
                    streamed.len() as u32,
                    0,
                    0,
                )
                .as_ptr(),
            );
            status(q, s, 3);

            submit(q);
            let t = std::time::Instant::now();
            while !complete(s, 3) && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert_eq!((hresult(s, 0), hresult(s, 1), hresult(s, 2), hresult(s, 3)), (S_OK, S_OK, S_OK, E_ACCESS_VIOLATION));
            assert_eq!(readback, plain);
            let mapped_slice = std::slice::from_raw_parts((reserved as *const u8).add(0x40), streamed.len());
            assert_eq!(mapped_slice, streamed, "DirectStorage physical-page write lands in mapped reservation");

            // Unmap and free cleanly.
            MapTitlePhysicalPages(reserved, 1, 0, 4, std::ptr::null_mut());
            windows_sys::Win32::System::Memory::VirtualFree(reserved, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, pages.as_mut_ptr()), 1);
            queue_close(q);
            queue_release(q);
            status_release(s);
        }
    }
    // Small reference decoders for the fill blocks (from the BCn block layouts; only what the
    // solid blocks use is decoded).

    fn bits(v: u128, at: u32, n: u32) -> u32 {
        ((v >> at) & ((1u128 << n) - 1)) as u32
    }

    /// BC1 colour block → 16 RGBA texels (`opaque`: the BC2/BC3 colour half, always 4 colours).
    fn bc1_texels(b: &[u8], opaque: bool) -> [[u8; 4]; 16] {
        let c0 = u16::from_le_bytes([b[0], b[1]]);
        let c1 = u16::from_le_bytes([b[2], b[3]]);
        let rgb = |c: u16| {
            let (r, g, bl) = ((c >> 11) as u32, ((c >> 5) & 63) as u32, (c & 31) as u32);
            [(r * 255 + 15) / 31, (g * 255 + 31) / 63, (bl * 255 + 15) / 31]
        };
        let (e0, e1) = (rgb(c0), rgb(c1));
        let four = opaque || c0 > c1;
        let mut pal = [[0u8, 0, 0, 255]; 4];
        for c in 0..3 {
            pal[0][c] = e0[c] as u8;
            pal[1][c] = e1[c] as u8;
            if four {
                pal[2][c] = ((2 * e0[c] + e1[c]) / 3) as u8;
                pal[3][c] = ((e0[c] + 2 * e1[c]) / 3) as u8;
            } else {
                pal[2][c] = ((e0[c] + e1[c]) / 2) as u8;
            }
        }
        if !four {
            pal[3] = [0, 0, 0, 0];
        }
        let idx = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        std::array::from_fn(|i| pal[((idx >> (2 * i)) & 3) as usize])
    }

    /// BC4 block (also the BC3 alpha half) → 16 values.
    fn bc4_values(b: &[u8]) -> [u8; 16] {
        let v = u64::from_le_bytes(b[..8].try_into().unwrap());
        let (a0, a1) = (b[0] as u32, b[1] as u32);
        std::array::from_fn(|i| {
            let k = ((v >> (16 + 3 * i)) & 7) as u32;
            match k {
                0 => a0 as u8,
                1 => a1 as u8,
                _ if a0 > a1 => (((8 - k) * a0 + (k - 1) * a1) / 7) as u8,
                6 => 0,
                7 => 255,
                _ => (((6 - k) * a0 + (k - 1) * a1) / 5) as u8,
            }
        })
    }

    /// 4-bit index weights of BC6H and BC7.
    const WEIGHTS4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

    /// Index `i` of a one-region block whose 4-bit indices start at bit 65 (index 0 has 3 bits).
    fn index4(v: u128, i: usize) -> usize {
        (if i == 0 { bits(v, 65, 3) } else { bits(v, 68 + 4 * (i as u32 - 1), 4) }) as usize
    }

    /// BC7 mode 6 block → 16 RGBA texels.
    fn bc7_mode6_texels(b: &[u8]) -> [[u8; 4]; 16] {
        let v = u128::from_le_bytes(b.try_into().unwrap());
        assert_eq!(v.trailing_zeros(), 6, "BC7 mode 6");
        let p = [bits(v, 63, 1), bits(v, 64, 1)];
        let ep = |c: usize, e: usize| bits(v, 7 + 14 * c as u32 + 7 * e as u32, 7) << 1 | p[e];
        std::array::from_fn(|i| {
            let w = WEIGHTS4[index4(v, i)];
            std::array::from_fn(|c| ((ep(c, 0) * (64 - w) + ep(c, 1) * w + 32) >> 6) as u8)
        })
    }

    /// BC6H (UF16) mode 11 block → 16 RGB half-float bit patterns.
    fn bc6h_mode11_texels(b: &[u8]) -> [[u16; 3]; 16] {
        let v = u128::from_le_bytes(b.try_into().unwrap());
        assert_eq!(bits(v, 0, 5), 3, "BC6H mode 11");
        let unq = |e: u32| match e {
            0 => 0,
            1023 => 0xFFFF,
            _ => ((e << 16) + 0x8000) >> 10,
        };
        std::array::from_fn(|i| {
            let w = WEIGHTS4[index4(v, i)];
            std::array::from_fn(|c| {
                let (a, z) = (unq(bits(v, 5 + 10 * c as u32, 10)), unq(bits(v, 35 + 10 * c as u32, 10)));
                let l = (a * (64 - w) + z * w + 32) >> 6;
                ((l * 31) >> 6) as u16
            })
        })
    }

    #[test]
    fn bcpack_fill_blocks_are_solid_in_their_bcn_format() {
        const MAGENTA: [u8; 4] = [255, 0, 255, 255];
        let b = |m| bcpack_fill_block(m).unwrap();
        assert_eq!(b(1).len(), 8);
        assert!(bc1_texels(&b(1), false).iter().all(|t| *t == MAGENTA), "BC1");
        assert_eq!((b(2).len(), &b(2)[..8]), (16, &[0xFF; 8][..]), "BC2 explicit alpha 15");
        assert!(bc1_texels(&b(2)[8..], true).iter().all(|t| *t == MAGENTA), "BC2 colour");
        assert!(bc4_values(&b(3)[..8]).iter().all(|&a| a == 255), "BC3 alpha");
        assert!(bc1_texels(&b(3)[8..], true).iter().all(|t| *t == MAGENTA), "BC3 colour");
        assert_eq!(b(4).len(), 8);
        assert!(bc4_values(&b(4)).iter().all(|&r| r == 255), "BC4");
        assert!(bc4_values(&b(5)[..8]).iter().all(|&r| r == 255) && bc4_values(&b(5)[8..]).iter().all(|&g| g == 0), "BC5");
        assert!(bc6h_mode11_texels(&b(6)).iter().all(|t| *t == [0x3C00, 0, 0x3C00]), "BC6H: 1.0, 0, 1.0");
        assert!(bc7_mode6_texels(&b(7)).iter().all(|t| *t == [255, 1, 255, 255]), "BC7");
        assert_eq!((bcpack_fill_block(0), bcpack_fill_block(8)), (None, None), "not a BCn mode");
    }

    #[test]
    fn bcpack_refusals_are_counted_per_mode_and_still_fail() {
        let counts = BcpackRefusals::new();
        let bc2 = Request::parse(&request(SOURCE_MEMORY_BIT | 2 << BCPACK_SHIFT, 0x1000, 0x10000, 0x2000, 0, 0x4000));
        let bc2_zlib = Request::parse(&request(SOURCE_MEMORY_BIT | ZLIB_BIT | 2 << BCPACK_SHIFT, 0x1000, 0x10000, 0x2000, 0, 0x4000));
        let m8 = Request::parse(&request(SOURCE_MEMORY_BIT | 8 << BCPACK_SHIFT, 0x1000, 0x8000, 0x2000, 0, 0x1000));
        for (i, r) in [&bc2, &bc2_zlib, &m8, &bc2].into_iter().enumerate() {
            assert_eq!(r.check(true), Err(E_DECOMPRESSION), "the request fails as before");
            assert_eq!(counts.note(r), i as u64 + 1);
        }
        let s = counts.stats();
        assert_eq!(s.keys().collect::<Vec<_>>(), ["BC2", "mode 8"]);
        assert_eq!((s["BC2"].requests, s["BC2"].with_zlib, s["BC2"].destination_bytes), (3, 1, 0x30000));
        assert_eq!((s["mode 8"].requests, s["mode 8"].with_zlib, s["mode 8"].destination_bytes), (1, 0, 0x8000));
        assert_eq!(counts.summary(), "BC2 3 (196608 bytes), mode 8 1 (32768 bytes)");
        // every mode with a decoded block format; BC2 and the modes above 7 stay refused
        for m in 1..=15u64 {
            let r = Request::parse(&request(SOURCE_MEMORY_BIT | m << BCPACK_SHIFT, 0x1000, 64, 0x2000, 0, 20));
            assert_eq!(r.check(true), if matches!(m, 1 | 3 | 4 | 5 | 6 | 7) { Ok(()) } else { Err(E_DECOMPRESSION) }, "mode {m}");
        }
    }

    /// BC1 requests through a queue: BCPack alone and after zlib. Retail streams come from
    /// `XCL_SAMPLE_BCPACK` (a folder of `*.bc1` with their blocks in `*.vic1`); without it
    /// only the requests that cannot unpack run.
    #[test]
    fn bcpack_bc1_requests_through_the_queue() {
        let bc1 = SOURCE_MEMORY_BIT | 1 << BCPACK_SHIFT;
        // Not a stream: the failure and control cases do not need one.
        let junk: Vec<u8> = (0..194u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
        // (options, source, destination size, intermediate size) -> status, destination
        let mut cases: Vec<(u64, Vec<u8>, usize, usize, HRESULT, Option<Vec<u8>>)> = Vec::new();
        let mut unpacked = 0u64;
        if let Some(dir) = std::env::var_os("XCL_SAMPLE_BCPACK").map(std::path::PathBuf::from) {
            let mut streams: Vec<_> = std::fs::read_dir(&dir)
                .map(|d| d.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.extension().is_some_and(|x| x == "bc1")).collect())
                .unwrap_or_default();
            streams.sort();
            for stream in streams.into_iter().take(2) {
                let src = std::fs::read(&stream).unwrap();
                let blocks = std::fs::read(stream.with_extension("vic1")).unwrap();
                let zipped = miniz_oxide::deflate::compress_to_vec_zlib(&src, 6);
                let n = blocks.len();
                cases.push((bc1, src.clone(), n, 0, S_OK, Some(blocks.clone())));
                cases.push((bc1 | ZLIB_BIT, zipped, n, 0, S_OK, Some(blocks)));
                unpacked += 2;
            }
        }
        // Bytes that are not a stream: the queue's answer is the decoder's.
        let mut attempts = 0u64;
        let mut failures = 0;
        for src in [junk[..junk.len() / 2].to_vec(), junk.clone()] {
            attempts += 1;
            let dst: usize = if src.len() == junk.len() { 136 } else { 128 };
            let blocks = crate::hle::bcpack::decode(1, &src, dst);
            failures += u64::from(blocks.is_err());
            let status = if blocks.is_ok() { S_OK } else { E_DECOMPRESSION };
            cases.push((bc1, src, dst, 0, status, blocks.ok()));
        }
        // one byte cannot hold a block, whatever the stream says
        let one = vec![0xFFu8];
        assert!(crate::hle::bcpack::decode(1, &one, 8).is_err(), "a one-byte stream is not a block");
        cases.push((bc1, one, 8, 0, E_DECOMPRESSION, None));
        attempts += 1;
        failures += 1;
        // control: the same bytes without the BCPack stage are copied, not decoded
        cases.push((SOURCE_MEMORY_BIT, junk[..128].to_vec(), 128, 0, S_OK, Some(junk[..128].to_vec())));
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[8..10].copy_from_slice(&32u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 8, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
            let sv = *(s as *const *const usize);
            let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));
            let before = stats().bcpack_unpacked.get("BC1").cloned().unwrap_or_default();

            let mut dsts: Vec<Vec<u8>> = cases.iter().map(|c| vec![0xCDu8; c.2 + 64]).collect();
            for (i, (c, dst)) in cases.iter().zip(dsts.iter_mut()).enumerate() {
                enqueue(q, request_ex(c.0, dst.as_mut_ptr() as u64, 0, c.2 as u32, c.1.as_ptr() as u64, 0, c.1.len() as u32, c.3 as u32, 0).as_ptr());
                status(q, s, i as u32);
            }
            submit(q);
            let t = std::time::Instant::now();
            while !complete(s, cases.len() as u32 - 1) && t.elapsed().as_secs() < 10 {
                std::thread::yield_now();
            }
            for (i, (c, dst)) in cases.iter().zip(&dsts).enumerate() {
                assert_eq!(hresult(s, i as u32), c.4, "request {i}");
                match &c.5 {
                    Some(want) => assert!(&dst[..c.2] == want, "request {i}: the destination has the blocks"),
                    None => assert!(dst[..c.2].iter().all(|&b| b == 0xCD), "request {i}: a failed request writes nothing"),
                }
                assert!(dst[c.2..].iter().all(|&b| b == 0xCD), "request {i}: nothing past the destination size");
            }
            let after = stats().bcpack_unpacked["BC1"].clone();
            assert_eq!(after.requests - before.requests, unpacked + attempts - failures);
            assert_eq!(after.failed - before.failed, failures);
            queue_close(q);
            queue_release(q);
            status_release(s);
        }
    }

    #[test]
    fn bcpack_placeholder_success_requires_mac_host_and_explicit_opt_in() {
        for value in [None, Some(""), Some("0"), Some("false"), Some("2")] {
            assert!(!bcpack_accept_enabled(true, value));
        }
        assert!(!bcpack_accept_enabled(false, Some("1")));
        assert!(bcpack_accept_enabled(true, Some("1")));

        let r = |options, size, source| Request::parse(&request(
            SOURCE_MEMORY_BIT | 7 << BCPACK_SHIFT | options, 0x1000, size, 0x2000, 0, source,
        ));
        assert!(bcpack_placeholder_eligible(&r(0, 32, 24)));
        assert!(!bcpack_placeholder_eligible(&r(0, 24, 24)));
        assert!(!bcpack_placeholder_eligible(&r(0, 0, 24)));
        assert!(!bcpack_placeholder_eligible(&r(0, 32, 0)));
        assert!(!bcpack_placeholder_eligible(&r(1 << SWIZZLE_SHIFT, 32, 24)));
    }

    #[test]
    fn a_refused_bcpack_request_is_filled_only_under_the_switch() {
        if bcpack_fill_from_env() {
            return; // the switch starts on, so there is nothing to turn on
        }
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
            let vt = *(f as *const *const usize);
            let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
            let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[8..10].copy_from_slice(&8u16.to_le_bytes());
            desc[10] = 2;
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
            let sv = *(s as *const *const usize);
            let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));
            let packed = [0x5Au8; 64];
            let run = |dst: &mut [u8], n: u32, index: u32| {
                let r = request(SOURCE_MEMORY_BIT | 2 << BCPACK_SHIFT, dst.as_mut_ptr() as u64, n, packed.as_ptr() as u64, 0, packed.len() as u32);
                enqueue(q, r.as_ptr());
                status(q, s, index);
                submit(q);
                let t = std::time::Instant::now();
                while !complete(s, index) && t.elapsed().as_secs() < 5 {
                    std::thread::yield_now();
                }
                hresult(s, index)
            };
            // a BC2 destination of 0x1008 bytes, then guard bytes
            let n = 0x1008usize;
            let mut dst = vec![0xCDu8; n + 64];
            assert!(!queue(q).bcpack_fill.load(Ordering::Relaxed), "off unless XCL_DSTORAGE_BCPACK_FILL is set");
            assert_eq!(run(&mut dst, n as u32, 0), E_DECOMPRESSION);
            assert!(dst.iter().all(|&b| b == 0xCD), "without the switch the destination is left as it was");

            queue(q).bcpack_fill.store(true, Ordering::Relaxed);
            let before = BCPACK.filled_bytes[2].load(Ordering::Relaxed);
            assert_eq!(run(&mut dst, n as u32, 1), E_DECOMPRESSION, "the fill does not change the status");
            let block = bcpack_fill_block(2).unwrap();
            assert!(dst[..n].chunks(16).all(|c| c == &block[..c.len()]), "solid BC2 blocks up to the destination size");
            assert!(dst[n..].iter().all(|&b| b == 0xCD), "nothing past the destination size");
            assert!(BCPACK.filled_bytes[2].load(Ordering::Relaxed) >= before + n as u64);

            queue(q).bcpack_fill.store(false, Ordering::Relaxed);
            queue(q).bcpack_accept.store(true, Ordering::Relaxed);
            dst.fill(0xCD);
            assert_eq!(run(&mut dst, n as u32, 0), E_DECOMPRESSION, "a partial block is refused");
            assert!(dst.iter().all(|&b| b == 0xCD));

            let complete = n - 8;
            assert_eq!(run(&mut dst, complete as u32, 1), S_OK);
            assert!(dst[..complete].chunks_exact(block.len()).all(|b| b == block));
            assert!(dst[complete..].iter().all(|&b| b == 0xCD));

            queue_close(q);
            queue_release(q);
            status_release(s);
        }
    }
}
