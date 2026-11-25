//! A title's 256-bit unaligned stores (VMOVUPS / VMOVUPD / VMOVDQU m256, ymm) and its F16C
//! VCVTPS2PH with a memory destination, replaced when its image is loaded on a host whose
//! translator cannot resume them after a fault.
//!
//! Rosetta 2 cannot deliver a fault in some stores: it prints "rosetta error: unexpectedly need
//! to EmulateForward on a synchronous exception", the faulting thread never runs again, and
//! Rosetta's one exception thread stays with it, so every later exception of the process waits
//! for ever – the title freezes. Measured under CrossOver 26.3 on macOS 26.4, with a page that
//! is write-watched and still clean (read-only until written) right after one already written:
//!
//! * a 256-bit unaligned store that starts 17 to 32 bytes before the clean page, its first
//!   16 bytes on the written page: Rosetta stores the two halves apart, the second faults after
//!   the first has landed. One that starts later (both halves fault, or the first does) resumes,
//!   and so do the aligned and non-temporal forms, which cannot cross a page;
//! * VCVTPS2PH m64 / m128 wherever it faults: Rosetta converts before it stores;
//! * masked stores (`maskmov`).
//!
//! Every other store tried resumes: 128-bit and narrower moves (also across the boundary),
//! VEXTRACTF128 m128, lane extracts, MOVNTI, the x87 and MXCSR stores, FXSAVE, CMPXCHG16B and
//! the other atomics, REP STOSB / MOVSB.
//!
//! XCL's unified memory is write-watched by page protection (`gpu::uma`), and every title
//! submit re-arms the pages it scans (`title_textures`): a page the title keeps writing is clean
//! again after each submit, next to pages it has written since. GTA VI froze at such stores
//! within seconds of its first loading screen.
//!
//! Each store is done in parts Rosetta resumes: the low 16 bytes with the same instruction at
//! VEX.L = 0, the high 16 with VEXTRACTF128 m128, ymm, 1; VCVTPS2PH converts into a scratch
//! XMM (saved and restored whole, in two 16-byte halves, on the helper's stack) and stores that
//! with VMOVDQU m128 / VMOVQ m64. A fault on a part is an ordinary one (Wine's write watch, or
//! XCL, repairs the page and the part runs again); the low half may have landed by then, which
//! x86 allows for a store of 32 bytes. Nothing else changes: no general register, no flag, no
//! other vector register.
//!
//! Stores whose address is RSP- or RIP-based are left: they write the thread's stack or the
//! image's own sections, which are never write-watched.
//!
//! How a store reaches its helper:
//!
//! * five bytes or more: `call helper` and NOPs in the store's own bytes (no other byte of the
//!   title changes, so a branch to any instruction still lands on one);
//! * four bytes (`vmovups [rdi], ymm0`), in this order:
//!   - `jmp rel8` to a five-byte slot in the int3 padding between functions, holding `call
//!     helper`; the helper first sets its return address to the store's end. Only the store's
//!     bytes and padding change.
//!   - an anchor: a `call` before the store, in the same straight run, whose helper does the
//!     whole run – the stores in it in halves, the other instructions moved (an RSP-based
//!     operand 8 further, as the call pushed its return; a RIP-relative one re-aimed; `mov
//!     r64, rsp` as `lea r64, [rsp + 8]`), its conditional jumps taken there too (to the run's
//!     end, or out: each way out sets its own return) – and returns past the run. The call
//!     goes over one instruction of five bytes or more, or over several that end before the
//!     store when those whose start it covers are conditional jumps (no branch lands on one:
//!     it would read the flags of the branch into it) or every branch into the function is
//!     known. No known branch may land in the run after the anchor (a loop's head, a return:
//!     it would skip the helper), and the store's own bytes become a trap's too, for a branch
//!     into the run nothing could see (a jump table's, an exception's continuation).
//!   - the store and the instruction before it (or after it) become `call helper` and NOPs, the
//!     helper doing both – only where nothing can branch to the second of them: the function
//!     has no indirect jump and no exception handler, no direct branch in the image lands
//!     there, and no call returns there. The moved instruction must not branch or be one XCL
//!     emulates, nor use RSP but as a base (`relocate`).
//!   - otherwise `int3` and three more: `eh` sends a thread that reaches it to a stub that
//!     does the store and jumps back (an exception each time – the few sites left: a store a
//!     branch lands on, or right after a call's return, in a function with branches not known).
//!
//! `loader` applies a plan after relocation, before the sections are protected.

use crate::maskmov::{insn_len, Mem, GAP_MAX};

/// Which store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// VEX.256.0F.WIG 11 /r: VMOVUPS m256, ymm
    Ups,
    /// VEX.256.66.0F.WIG 11 /r: VMOVUPD m256, ymm
    Upd,
    /// VEX.256.F3.0F.WIG 7F /r: VMOVDQU m256, ymm
    Dqu,
    /// VEX.128 / 256.66.0F3A.W0 1D /r ib: VCVTPS2PH m64 / m128, xmm / ymm, imm8
    Cvtps2ph,
}

impl Kind {
    pub const ALL: [Kind; 4] = [Kind::Ups, Kind::Upd, Kind::Dqu, Kind::Cvtps2ph];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Ups => "VMOVUPS",
            Kind::Upd => "VMOVUPD",
            Kind::Dqu => "VMOVDQU",
            Kind::Cvtps2ph => "VCVTPS2PH",
        }
    }
}

/// A store `decode` takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Store {
    pub kind: Kind,
    /// Length in bytes.
    pub len: u8,
    /// VEX.L: a YMM source (VCVTPS2PH: 16 bytes stored, else 8).
    pub wide: bool,
    /// The register stored from (ModRM reg, VEX.R).
    pub src: u8,
    /// VCVTPS2PH's rounding control.
    pub imm: u8,
    pub mem: Mem,
    /// The VEX prefix's length (2 or 3): the byte holding VEX.L is `vex - 1`.
    pub vex: u8,
}

impl Store {
    /// Writes memory Rosetta never sees write-watched: the stack, or the image's own sections.
    pub fn safe_place(&self) -> bool {
        self.mem.rip || self.mem.base == Some(4)
    }
}

/// VEX + opcode + a memory ModRM of the stores `decode` takes (cheap, before the walk).
pub fn is_candidate(c: &[u8]) -> bool {
    match *c {
        [0xC5, b1, op, m, ..] => m >> 6 != 3 && b1 & 0x7C == 0x7C && matches!((op, b1 & 3), (0x11, 0 | 1) | (0x7F, 2)),
        [0xC4, b1, b2, op, m, ..] => {
            m >> 6 != 3
                && match (b1 & 0x1F, op) {
                    (1, 0x11) => b2 & 0x7C == 0x7C && b2 & 3 <= 1,
                    (1, 0x7F) => b2 & 0x7C == 0x7C && b2 & 3 == 2,
                    (3, 0x1D) => b2 & 0xF8 == 0x78 && b2 & 3 == 1,
                    _ => false,
                }
        }
        _ => false,
    }
}

/// The memory operand of a ModRM byte at `c[at]` (mod != 3) with the X and B extension bits,
/// and the offset after it (and its SIB and displacement).
pub fn mem_operand(c: &[u8], at: usize, x: u8, b: u8) -> Option<(Mem, usize)> {
    let m = *c.get(at)?;
    let (md, rm) = (m >> 6, m & 7);
    if md == 3 {
        return None;
    }
    let mut i = at + 1;
    let (mut base, mut index, mut scale, mut rip) = (None, None, 0, false);
    let mut disp_len = match md {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    if rm == 4 {
        let sib = *c.get(i)?;
        i += 1;
        scale = sib >> 6;
        let ix = ((sib >> 3) & 7) | x << 3;
        if ix != 4 {
            index = Some(ix);
        }
        if sib & 7 == 5 && md == 0 {
            disp_len = 4;
        } else {
            base = Some((sib & 7) | b << 3);
        }
    } else if rm == 5 && md == 0 {
        rip = true;
        disp_len = 4;
    } else {
        base = Some(rm | b << 3);
    }
    let disp = match disp_len {
        1 => *c.get(i)? as i8 as i32,
        4 => i32::from_le_bytes([*c.get(i)?, *c.get(i + 1)?, *c.get(i + 2)?, *c.get(i + 3)?]),
        _ => 0,
    };
    Some((Mem { base, index, scale, disp, rip }, i + disp_len))
}

/// Decodes the store at the start of `c` (`None`: not one, or cut short).
pub fn decode(c: &[u8]) -> Option<Store> {
    if !is_candidate(c) {
        return None;
    }
    let (vex, r, x, b, l, pp, op) = if c[0] == 0xC5 {
        (2usize, (!c[1] >> 7) & 1, 0, 0, (c[1] >> 2) & 1, c[1] & 3, c[2])
    } else {
        (3, (!c[1] >> 7) & 1, (!c[1] >> 6) & 1, (!c[1] >> 5) & 1, (c[2] >> 2) & 1, c[2] & 3, c[3])
    };
    let kind = match (op, pp) {
        (0x1D, 1) => Kind::Cvtps2ph,
        (0x11, 0) => Kind::Ups,
        (0x11, 1) => Kind::Upd,
        (0x7F, 2) => Kind::Dqu,
        _ => return None,
    };
    let m = c[vex + 1];
    let (mem, mut end) = mem_operand(c, vex + 1, x, b)?;
    let mut imm = 0;
    if kind == Kind::Cvtps2ph {
        imm = *c.get(end)?;
        end += 1;
    }
    (end <= 15).then_some(Store { kind, len: end as u8, wide: l == 1, src: ((m >> 3) & 7) | r << 3, imm, mem, vex: vex as u8 })
}

/// ModRM (`reg` in its reg field), SIB and displacement of `mem` with displacement `disp` (not
/// RIP-relative); and the operand's X and B extension bits.
fn put_mem(out: &mut Vec<u8>, reg: u8, mem: &Mem, disp: i32) -> (u8, u8) {
    let Mem { base, index, scale, .. } = *mem;
    let (x, b) = (index.map_or(0, |i| i >> 3), base.map_or(0, |b| b >> 3));
    let sib = scale << 6 | index.map_or(4, |i| i & 7) << 3;
    let reg = (reg & 7) << 3;
    match base {
        None => {
            out.extend_from_slice(&[reg | 4, sib | 5]);
            out.extend_from_slice(&disp.to_le_bytes());
        }
        Some(bs) => {
            // RBP / R13 as a base have no form without a displacement
            let md = if disp == 0 && bs & 7 != 5 {
                0
            } else if i8::try_from(disp).is_ok() {
                1
            } else {
                2
            };
            if index.is_some() || bs & 7 == 4 {
                out.extend_from_slice(&[md << 6 | reg | 4, sib | (bs & 7)]);
            } else {
                out.push(md << 6 | reg | (bs & 7));
            }
            match md {
                1 => out.push(disp as u8),
                2 => out.extend_from_slice(&disp.to_le_bytes()),
                _ => {}
            }
        }
    }
    (x, b)
}

/// The operand of `vex`.
enum Operand<'a> {
    Reg(u8),
    Mem(&'a Mem, i32),
}

/// A three-byte-VEX instruction: map (1: 0F, 3: 0F3A), pp, VEX.L, W0, no vvvv; ModRM reg
/// `reg`; the operand; an immediate byte.
fn vex(out: &mut Vec<u8>, map: u8, pp: u8, l: u8, op: u8, reg: u8, operand: Operand, imm: Option<u8>) {
    let mut rest = Vec::with_capacity(8);
    let (x, b) = match operand {
        Operand::Reg(rm) => {
            rest.push(0xC0 | (reg & 7) << 3 | (rm & 7));
            (0, rm >> 3)
        }
        Operand::Mem(m, disp) => put_mem(&mut rest, reg, m, disp),
    };
    let r = reg >> 3;
    out.extend_from_slice(&[0xC4, (1 - r) << 7 | (1 - x) << 6 | (1 - b) << 5 | map, 0x78 | l << 2 | pp, op]);
    out.extend_from_slice(&rest);
    if let Some(i) = imm {
        out.push(i);
    }
}

/// Largest helper `helper` writes (a VCVTPS2PH one with a return-address fixup and moved
/// neighbours of at most 15 bytes each).
pub const HELPER_MAX: usize = 112;

/// The register stack's frame a VCVTPS2PH helper uses below its return address.
const F16C_FRAME: u8 = 32;
/// `lea rsp, [rsp - 32]` (no flag written)
const F16C_PROLOGUE: [u8; 5] = [0x48, 0x8D, 0x64, 0x24, 0xE0];
/// `lea rsp, [rsp + 32]`
const F16C_EPILOGUE: [u8; 5] = [0x48, 0x8D, 0x64, 0x24, 0x20];

/// Unwind data of a helper without a frame: `ret` is all there is to undo.
pub const UNWIND_INFO_LEAF: [u8; 4] = [0x01, 0, 0, 0];
/// Unwind data of a VCVTPS2PH helper: a five-byte prologue that allocates 32 bytes.
pub const UNWIND_INFO_F16C: [u8; 8] = [0x01, F16C_PROLOGUE.len() as u8, 1, 0, F16C_PROLOGUE.len() as u8, ((F16C_FRAME / 8 - 1) << 4) | 2, 0, 0];

/// The unwind data a helper needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frame {
    Leaf,
    F16c,
}

/// What surrounds a store in its helper.
#[derive(Clone, Copy, Debug, Default)]
pub struct Around<'a> {
    /// The helper was reached from somewhere else than the store (a padding slot): its first
    /// instruction sets the return address's low half to this.
    pub ret_to: Option<u32>,
    /// Instructions moved from before / after the store, run before / after it.
    pub before: &'a [u8],
    pub after: &'a [u8],
}

/// Appends to `out` the helper for store `s` (its original bytes `bytes`), with what `around`
/// asks for, ending in `ret`; returns its unwind data, or `None` (nothing appended) for a store
/// `plan` does not replace (RSP- or RIP-based).
pub fn helper(s: &Store, bytes: &[u8], around: Around, out: &mut Vec<u8>) -> Option<Frame> {
    if s.safe_place() || bytes.len() < s.len as usize {
        return None;
    }
    let start = out.len();
    if let Some(r) = around.ret_to {
        // mov dword [rsp], imm32
        out.extend_from_slice(&[0xC7, 0x04, 0x24]);
        out.extend_from_slice(&r.to_le_bytes());
    }
    out.extend_from_slice(around.before);
    let frame = if s.kind == Kind::Cvtps2ph {
        let t = if s.src == 15 { 14 } else { 15 };
        let stack = Mem { base: Some(4), index: None, scale: 0, disp: 0, rip: false };
        out.extend_from_slice(&F16C_PROLOGUE);
        vex(out, 1, 2, 0, 0x7F, t, Operand::Mem(&stack, 0), None); // vmovdqu [rsp], xmmT
        vex(out, 3, 1, 1, 0x19, t, Operand::Mem(&stack, 16), Some(1)); // vextractf128 [rsp + 16], ymmT, 1
        vex(out, 3, 1, s.wide as u8, 0x1D, s.src, Operand::Reg(t), Some(s.imm)); // vcvtps2ph xmmT, src, imm
        if s.wide {
            vex(out, 1, 2, 0, 0x7F, t, Operand::Mem(&s.mem, s.mem.disp), None); // vmovdqu m128, xmmT
        } else {
            vex(out, 1, 1, 0, 0xD6, t, Operand::Mem(&s.mem, s.mem.disp), None); // vmovq m64, xmmT
        }
        vex(out, 1, 2, 1, 0x6F, t, Operand::Mem(&stack, 0), None); // vmovdqu ymmT, [rsp]
        out.extend_from_slice(&F16C_EPILOGUE);
        Frame::F16c
    } else {
        let Some(high) = s.mem.disp.checked_add(16) else {
            out.truncate(start);
            return None;
        };
        // the low half: the store itself at VEX.L = 0
        let mut low = bytes[..s.len as usize].to_vec();
        low[s.vex as usize - 1] &= !4;
        out.extend_from_slice(&low);
        vex(out, 3, 1, 1, 0x19, s.src, Operand::Mem(&s.mem, high), Some(1)); // vextractf128 [m + 16], src, 1
        Frame::Leaf
    };
    out.extend_from_slice(around.after);
    out.push(0xC3);
    debug_assert!(out.len() - start <= HELPER_MAX);
    Some(frame)
}

/// The bytes that replace `len` bytes at `site` (5..=30): `call helper`, then NOPs.
pub fn call_site(site: u64, len: usize, helper: u64) -> Option<Vec<u8>> {
    if !(5..=30).contains(&len) {
        return None;
    }
    let rel = i32::try_from(helper.wrapping_sub(site.wrapping_add(5)) as i64).ok()?;
    let mut b = vec![0xE8];
    b.extend_from_slice(&rel.to_le_bytes());
    b.resize(len, 0x90);
    Some(b)
}

/// `jmp rel8` from a four-byte site to a slot, then two int3: `None` out of reach.
pub fn short_jump(site: u64, slot: u64) -> Option<[u8; 4]> {
    let rel = i8::try_from(slot.wrapping_sub(site.wrapping_add(2)) as i64).ok()?;
    Some([0xEB, rel as u8, 0xCC, 0xCC])
}

/// Why a store was left as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// In no function of the unwind data, and further than `GAP_MAX` from the end of one.
    NoFunction,
    /// An instruction on the way there (at this RVA) is not one the walk knows.
    Undecodable(u32),
    /// The walk passes over it: the bytes are part of another instruction (or follow a prefix).
    NotAtBoundary,
    /// At a boundary but not a store this takes.
    Form,
}

/// How a site reaches its helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Patch {
    /// `call helper` + NOPs over `[start, start + len)` – the store, and a moved neighbour.
    Call { start: u32, len: u8 },
    /// `jmp rel8` at the store to a slot (an RVA in padding) holding `call helper`.
    Slot { slot: u32 },
    /// `int3` ×4 at the store; `eh` sends a thread that reaches it to the helper's stub.
    Trap,
    /// Done by the helper of the instruction at `anchor` (five bytes or more, before the store
    /// in the same straight run that no known branch lands in): its call runs everything from
    /// there to the store's end and returns past it. The store's own bytes become a `Trap`'s
    /// too (its stub is the site's `helper`), for a branch into the run the walk could not see
    /// – a jump table's, an exception's continuation – which then costs an exception, not a
    /// store Rosetta cannot resume.
    Anchored { anchor: u32 },
}

/// A store to replace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub rva: u32,
    pub store: Store,
    /// Offset of its helper in `Plan::code` (for `Trap` and `Anchored`: of its stub, which
    /// does the store and jumps back past it).
    pub helper: u32,
    /// Not in a function of the unwind data.
    pub leaf: bool,
    pub patch: Patch,
}

/// What to do to an image.
#[derive(Default, Debug)]
pub struct Plan {
    pub sites: Vec<Site>,
    pub skipped: Vec<(u32, Skip)>,
    /// Stores left because they write the stack or the image (RSP-, RIP-based).
    pub safe_place: usize,
    /// The helpers, each at a multiple of 16; stores with the same bytes share one where they
    /// are reached by a call at the store.
    pub code: Vec<u8>,
    /// (start, end, unwind data) of each helper in `code`, ascending.
    pub helpers: Vec<(u32, u32, Frame)>,
    /// Four-byte sites by how they were done: slot, anchored, merged with a neighbour, trap.
    pub short: [usize; 4],
    /// Anchors that are not stores themselves: (RVA, length, helper) – `call helper` + NOPs.
    pub anchors: Vec<(u32, u8, u32)>,
    /// RIP-relative displacements in moved instructions, fixed once `code` has its address:
    /// (offset of the displacement in `code`, offset of the instruction's end, absolute target).
    pub fixups: Vec<(u32, u32, u64)>,
}

#[cfg(test)]
thread_local! {
    /// A store whose anchor walk `plan` prints (`XCL_PLAN_DEBUG`).
    static DEBUG_RVA: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
}

/// A straight run a helper does for an anchor: at most this many instructions after it.
const RUN_MAX: usize = 8;

/// Writes a trap's stub for the four-byte store `s` (`bytes`) whose end is at `end`: the
/// store in halves, then `jmp qword [rip + 0]; dq end`. Its offset in `p.code`.
fn trap_stub(p: &mut Plan, s: &Store, bytes: &[u8], end: u64) -> Option<u32> {
    let mut stub = Vec::new();
    if helper(s, bytes, Around::default(), &mut stub) != Some(Frame::Leaf) {
        return None;
    }
    stub.pop(); // its ret
    stub.extend_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    stub.extend_from_slice(&end.to_le_bytes());
    while p.code.len() % 16 != 0 {
        p.code.push(0xCC);
    }
    let h = p.code.len() as u32;
    p.code.extend_from_slice(&stub);
    p.helpers.push((h, p.code.len() as u32, Frame::Leaf));
    Some(h)
}

/// What an instruction is to the planner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Insn {
    pub len: u8,
    /// A branch, call, return, interrupt or trap.
    pub flow: bool,
    /// A direct branch's or call's target, relative to the instruction's start.
    pub target: Option<i64>,
    /// An indirect jump that is not RIP-relative (a jump table, a computed tail call).
    pub indirect_jump: bool,
    /// A call (the instruction after it is a return target).
    pub call: bool,
    /// Can run in a helper (`relocate`): not flow, RSP not a register operand nor used
    /// implicitly (an RSP- or RIP-based memory operand is fine: `relocate` adjusts it, and so is
    /// `mov r64, rsp`: `rsp_copy`), nothing a translator traps on or XCL emulates, no masked or
    /// 256-bit store of the kinds replaced here.
    pub movable: bool,
    /// A conditional jump (`jcc rel8` / `jcc rel32`, not `loop` / `jrcxz`): its condition code.
    pub cond: Option<u8>,
    /// `mov r64, rsp` (either form): the register it sets – `lea r64, [rsp + frame]` in a helper.
    pub rsp_copy: Option<u8>,
    /// The memory operand, if any: (operand, offset of its displacement, displacement bytes).
    pub mem: Option<(Mem, u8, u8)>,
    /// Offset of the ModRM byte (when `mem`).
    pub modrm: u8,
}

/// `insn_len`, and what the planner needs to know about the instruction.
pub fn insn_info(c: &[u8]) -> Option<Insn> {
    let len = insn_len(c)?;
    let mut i = 0usize;
    let (mut p66, mut pf2, mut pf3) = (false, false, false);
    loop {
        match c[i] {
            0x66 => p66 = true,
            0xF2 => pf2 = true,
            0xF3 => pf3 = true,
            0x67 | 0xF0 | 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {}
            _ => break,
        }
        i += 1;
    }
    let (mut rex_r, mut rex_x, mut rex_b, mut rex) = (0u8, 0u8, 0u8, false);
    if c[i] & 0xF0 == 0x40 {
        (rex_r, rex_x, rex_b, rex) = ((c[i] >> 2) & 1, (c[i] >> 1) & 1, c[i] & 1, true);
        i += 1;
    }
    let op = c[i];
    let mut ins = Insn { len: len as u8, ..Default::default() };
    // control flow, traps, privileged and system instructions
    let rel = |at: usize, n: usize| -> i64 {
        match n {
            1 => c[at] as i8 as i64,
            _ => i32::from_le_bytes([c[at], c[at + 1], c[at + 2], c[at + 3]]) as i64,
        }
    };
    let modrm_at: Option<usize>;
    let mut vvvv = 0u8;
    let mut vex_map = 0u8;
    let mut vex_op = 0u8;
    match op {
        0x70..=0x7F | 0xEB | 0xE0..=0xE3 => {
            ins.flow = true;
            ins.target = Some(len as i64 + rel(len - 1, 1));
            if op & 0xF0 == 0x70 {
                ins.cond = Some(op & 0xF);
            }
            return Some(ins);
        }
        0xE8 | 0xE9 => {
            ins.flow = true;
            ins.call = op == 0xE8;
            ins.target = Some(len as i64 + rel(len - 4, 4));
            return Some(ins);
        }
        0xC2 | 0xC3 | 0xCA | 0xCB | 0xCC | 0xCD | 0xCF | 0xF1 | 0xF4 | 0xFA | 0xFB | 0xE4..=0xE7 | 0xEC..=0xEF | 0x6C..=0x6F => {
            ins.flow = true;
            return Some(ins);
        }
        0xFF => {
            let m = c[i + 1];
            let r = (m >> 3) & 7;
            if (2..=5).contains(&r) {
                ins.flow = true;
                ins.call = r == 2 || r == 3;
                // jmp r/m64: RIP-relative is an import or a tail call through a pointer
                ins.indirect_jump = r == 5 || (r == 4 && !(m >> 6 == 0 && m & 7 == 5));
                return Some(ins);
            }
            if r == 6 {
                return Some(ins); // push r/m
            }
            modrm_at = Some(i + 1);
        }
        0xC4 | 0xC5 => {
            let (r, x, b, map, w_vvvv) = if op == 0xC5 {
                ((!c[i + 1] >> 7) & 1, 0, 0, 1, c[i + 1])
            } else {
                ((!c[i + 1] >> 7) & 1, (!c[i + 1] >> 6) & 1, (!c[i + 1] >> 5) & 1, c[i + 1] & 0x1F, c[i + 2])
            };
            (rex_r, rex_x, rex_b) = (r, x, b);
            vvvv = (!w_vvvv >> 3) & 15;
            vex_map = map;
            let at = i + if op == 0xC5 { 2 } else { 3 };
            vex_op = c[at];
            if map == 1 && vex_op == 0x77 {
                ins.movable = true; // vzeroupper / vzeroall
                return Some(ins);
            }
            modrm_at = Some(at + 1);
        }
        0x0F => {
            let o = c[i + 1];
            match o {
                0x80..=0x8F => {
                    ins.flow = true;
                    ins.target = Some(len as i64 + rel(len - 4, 4));
                    ins.cond = Some(o & 0xF);
                    return Some(ins);
                }
                // system, traps, and what XCL emulates or a translator may trap on
                0x00..=0x09 | 0x0B | 0x0D | 0x30..=0x37 | 0xA0..=0xA2 | 0xA8..=0xAA | 0xAE | 0xC7 | 0xFF => return Some(ins),
                0x78 | 0x79 if p66 || pf2 => return Some(ins),
                0x2B if pf2 || pf3 => return Some(ins),
                0x38 => {
                    if c[i + 2] == 0xF6 || c[i + 2] == 0xF0 || c[i + 2] == 0xF1 {
                        return Some(ins); // ADCX / ADOX, MOVBE
                    }
                    modrm_at = Some(i + 3);
                }
                0x3A => modrm_at = Some(i + 3),
                0x40..=0x4F | 0x10..=0x17 | 0x18..=0x1F | 0x28..=0x2F | 0x50..=0x7F | 0x90..=0x9F | 0xA3..=0xA5 | 0xAB..=0xAD | 0xAF | 0xB0..=0xBF | 0xC0..=0xC6 | 0xD0..=0xFE => {
                    modrm_at = Some(i + 2);
                }
                _ => return Some(ins),
            }
        }
        // implicit stack use, string I/O, segment pushes / pops, BCD and other odd ones
        0x50..=0x5F | 0x68 | 0x6A | 0x8F | 0x9C | 0x9D | 0xC8 | 0xC9 | 0x9A | 0xEA => return Some(ins),
        // the plain ALU and move groups with a ModRM byte
        0x00..=0x3F if op & 7 <= 3 => modrm_at = Some(i + 1),
        0x00..=0x3F => {
            ins.movable = op & 7 <= 5; // AL / eAX, imm
            return Some(ins);
        }
        0x63 | 0x69 | 0x6B | 0x80..=0x8B | 0x8D | 0xC0 | 0xC1 | 0xC6 | 0xC7 | 0xD0..=0xD3 | 0xF6 | 0xF7 | 0xFE => {
            modrm_at = Some(i + 1);
        }
        0x90..=0x99 | 0xA8 | 0xA9 | 0xB0..=0xBF => {
            // NOP, XCHG eAX, CBW / CWD; TEST eAX, imm; MOV r, imm – not into RSP or SPL (B4
            // with a REX prefix)
            ins.movable = !((matches!(op, 0x94 | 0xBC) || op == 0xB4 && rex) && rex_b == 0);
            return Some(ins);
        }
        _ => return Some(ins),
    }
    let Some(at) = modrm_at else { return Some(ins) };
    let m = *c.get(at)?;
    let (md, reg, rm) = (m >> 6, ((m >> 3) & 7) | rex_r << 3, (m & 7) | rex_b << 3);
    // DIV / IDIV can raise #DE, MUL / IMUL by memory are fine; F6/F7 /6 /7 left
    if matches!(op, 0xF6 | 0xF7) && (m >> 3) & 7 >= 6 {
        return Some(ins);
    }
    // masked stores (`maskmov`) and the stores replaced here stay where they are
    if (op == 0xC4 || op == 0xC5) && ((vex_map == 2 && matches!(vex_op, 0x2C..=0x2F | 0x8C | 0x8E)) || is_candidate(&c[i..])) {
        return Some(ins);
    }
    let mut rsp = reg == 4 || (op == 0xC4 || op == 0xC5) && vvvv == 4;
    if md == 3 {
        rsp |= rm == 4;
        // mov r64, rsp (89 /r with RSP the source, 8B /r with RSP the r/m): a copy of RSP
        let w = rex && c[i - 1] & 8 != 0;
        let copy = match op {
            0x89 if w && reg == 4 && rm != 4 => Some(rm),
            0x8B if w && rm == 4 && reg != 4 => Some(reg),
            _ => None,
        };
        if copy.is_some() && !p66 && !pf2 && !pf3 {
            ins.rsp_copy = copy;
            ins.movable = true;
            return Some(ins);
        }
    } else {
        let Some((mem, end)) = mem_operand(c, at, rex_x, rex_b) else { return Some(ins) };
        let disp_len = if mem.rip || mem.base.is_none() { 4 } else { [0, 1, 4][md as usize] };
        ins.mem = Some((mem, (end - disp_len) as u8, disp_len as u8));
        ins.modrm = at as u8;
        rsp |= mem.index == Some(4);
    }
    ins.movable = !rsp;
    Some(ins)
}

/// The instruction `c` (`ins` its `insn_info`, `at` its address) as it must be to run in a
/// helper entered by `call` (RSP lower by `frame`): an RSP-based displacement grows by `frame`
/// (its form may grow too), a RIP-relative one is to be fixed once the helper's address is
/// known – (offset of the displacement, offset of the instruction's end, the absolute target).
pub fn relocate(c: &[u8], ins: &Insn, at: u64, frame: i32) -> Option<(Vec<u8>, Option<(usize, usize, u64)>)> {
    let len = ins.len as usize;
    let c = c.get(..len)?;
    if let Some(d) = ins.rsp_copy {
        // lea d, [rsp + frame]
        let frame = i8::try_from(frame).ok()?;
        return Some((vec![0x48 | (d >> 3) << 2, 0x8D, 0x44 | (d & 7) << 3, 0x24, frame as u8], None));
    }
    let Some((mem, disp_at, disp_len)) = ins.mem else { return Some((c.to_vec(), None)) };
    let (disp_at, disp_len) = (disp_at as usize, disp_len as usize);
    if mem.rip {
        let target = at.wrapping_add(len as u64).wrapping_add(mem.disp as i64 as u64);
        return Some((c.to_vec(), Some((disp_at, len, target))));
    }
    if mem.base != Some(4) {
        return Some((c.to_vec(), None));
    }
    // [rsp + index * s + disp]: always a SIB; rewrite mod and the displacement
    let disp = mem.disp.checked_add(frame)?;
    let md = if disp == 0 { 0 } else if i8::try_from(disp).is_ok() { 1 } else { 2 };
    let modrm = ins.modrm as usize;
    let mut out = c[..disp_at].to_vec();
    out[modrm] = (out[modrm] & 0x3F) | md << 6;
    match md {
        1 => out.push(disp as u8),
        2 => out.extend_from_slice(&disp.to_le_bytes()),
        _ => {}
    }
    out.extend_from_slice(&c[disp_at + disp_len..]);
    (out.len() <= 15).then_some((out, None))
}

/// Writes the plan for an image: the stores (`decode`) at instruction boundaries of the
/// executable sections, their helpers, and how each is reached. `image` is the image as mapped
/// (relocated), `base` its address, `sections` the (RVA, length) of each executable section,
/// `functions` the (start, end, flags) of the unwind data's entries – flags: bit 0 an exception
/// handler, bit 1 none known (its unwind data could not be read).
pub fn plan(image: &[u8], base: u64, sections: &[(u32, u32)], functions: &[(u32, u32, u8)]) -> Plan {
    let mut p = Plan::default();
    let mut funcs: Vec<(u32, u32, u8)> = functions.iter().copied().filter(|f| f.0 < f.1).collect();
    funcs.sort_unstable();
    funcs.dedup_by_key(|f| f.0);
    let mut shared: std::collections::HashMap<Vec<u8>, u32> = std::collections::HashMap::new();
    for &(s_rva, s_len) in sections {
        let (s_start, s_end) = (s_rva as usize, (s_rva as usize).saturating_add(s_len as usize).min(image.len()));
        let Some(code) = image.get(s_start..s_end) else { continue };
        // 1. every function (and leaf gap) walked once: instruction starts, direct targets
        //    (and returns), what is reached by falling through, the stores
        let n = code.len();
        let words = n / 64 + 1;
        // `multi`: more than one branch (or return) lands there
        let (mut starts, mut targets, mut fall, mut multi) = (vec![0u64; words], vec![0u64; words], vec![0u64; words], vec![0u64; words]);
        fn set(v: &mut [u64], k: usize) {
            v[k / 64] |= 1 << (k % 64);
        }
        fn has(v: &[u64], k: usize) -> bool {
            v[k / 64] & (1 << (k % 64)) != 0
        }
        fn land(targets: &mut [u64], multi: &mut [u64], k: usize) {
            if has(targets, k) {
                set(multi, k);
            } else {
                set(targets, k);
            }
        }
        // (start, end, flags, leaf) of each walked range, section offsets, not overlapping
        let mut ranges: Vec<(usize, usize, u8, bool)> = Vec::new();
        let first = funcs.partition_point(|f| (f.1 as usize) <= s_start);
        let mut prev_end = s_start;
        for k in first..=funcs.len() {
            let f = funcs.get(k).copied().filter(|f| (f.0 as usize) < s_end);
            let next_start = f.map_or(s_end, |f| f.0 as usize);
            // the gap before this function: leaf functions without unwind data and padding
            if next_start > prev_end && next_start - prev_end <= GAP_MAX as usize {
                ranges.push((prev_end - s_start, next_start - s_start, 0, true));
            }
            let Some(f) = f else { break };
            let (fs, fe) = ((f.0 as usize).max(s_start), (f.1 as usize).min(s_end));
            if fs >= prev_end && fs < fe {
                ranges.push((fs - s_start, fe - s_start, f.2, false));
                prev_end = fe;
            }
        }
        // per range: (an indirect jump in it, where its walk stopped short)
        let mut range_flags: Vec<(bool, Option<usize>)> = Vec::with_capacity(ranges.len());
        let mut found: Vec<(usize, usize, Store)> = Vec::new(); // (offset, range, store)
        for (ri, &(rs, re, _, _)) in ranges.iter().enumerate() {
            let (mut at, mut indirect, mut bad) = (rs, false, None);
            while at < re {
                let Some(ins) = insn_info(&code[at..re]) else {
                    bad = Some(at);
                    break;
                };
                set(&mut starts, at);
                let next = at + ins.len as usize;
                if let Some(t) = ins.target {
                    let t = at as i64 + t;
                    if (0..n as i64).contains(&t) {
                        land(&mut targets, &mut multi, t as usize);
                    }
                }
                if next < n {
                    if ins.call {
                        land(&mut targets, &mut multi, next); // a return lands there
                    }
                    // falls through to the next one unless it always goes elsewhere
                    let ends = matches!(code[at], 0xC3 | 0xC2 | 0xCC | 0xEB | 0xE9 | 0xF4) || ins.indirect_jump || (ins.flow && !ins.call && ins.target.is_none() && code[at] == 0xFF);
                    if !ends {
                        set(&mut fall, next);
                    }
                }
                indirect |= ins.indirect_jump;
                if is_candidate(&code[at..re]) {
                    if let Some(s) = decode(&code[at..re]).filter(|s| s.len == ins.len) {
                        found.push((at, ri, s));
                    }
                }
                at = next;
            }
            range_flags.push((indirect, bad));
        }
        // padding slots: five int3 in a gap, each one an instruction start of the gap's walk,
        // none a branch target or reached by falling through
        let mut free: Vec<usize> = Vec::new();
        for &(rs, re, _, leaf) in &ranges {
            if !leaf {
                continue;
            }
            let mut k = rs;
            while k + 5 <= re {
                if code[k..k + 5].iter().all(|&b| b == 0xCC) && (k..k + 5).all(|j| has(&starts, j) && !has(&targets, j)) && !has(&fall, k) {
                    free.push(k);
                    k += 5;
                } else {
                    k += 1;
                }
            }
        }
        let mut free_at = 0usize; // first slot not used (slots are taken in order)
        let mut free_used = vec![false; free.len()];
        // bytes some patch has: the stores', and those a merge or an anchor takes
        let mut taken = vec![0u64; words];
        for &(at, _, s) in &found {
            for j in at..at + s.len as usize {
                set(&mut taken, j);
            }
        }
        let store_at: std::collections::HashMap<usize, Store> = found.iter().map(|&(at, _, s)| (at, s)).collect();
        // anchor offset → (end of the run it does, the anchor's site index if it is a store,
        // bytes its call goes over)
        let mut groups: std::collections::BTreeMap<usize, (usize, Option<usize>, usize)> = std::collections::BTreeMap::new();
        // each run's instructions → its anchor
        let mut in_run: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        // (site index) of stores done by an anchor, to point at its helper once it is written
        let mut anchored: Vec<(usize, usize)> = Vec::new(); // (site index, anchor offset)
        let mut site_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new(); // offset → site index
        // 2. each store
        for &(at, ri, s) in &found {
            let rva = (s_start + at) as u32;
            let (rs, re, flags, leaf) = ranges[ri];
            if s.safe_place() {
                p.safe_place += 1;
                continue;
            }
            let bytes = &code[at..at + s.len as usize];
            let mut add = |p: &mut Plan, key: Option<Vec<u8>>, around: Around| -> Option<u32> {
                if let Some(h) = key.as_ref().and_then(|k| shared.get(k)) {
                    return Some(*h);
                }
                while p.code.len() % 16 != 0 {
                    p.code.push(0xCC);
                }
                let h = p.code.len() as u32;
                let frame = helper(&s, bytes, around, &mut p.code)?;
                p.helpers.push((h, p.code.len() as u32, frame));
                if let Some(k) = key {
                    shared.insert(k, h);
                }
                Some(h)
            };
            if s.len >= 5 {
                let Some(h) = add(&mut p, Some(bytes.to_vec()), Around::default()) else {
                    p.skipped.push((rva, Skip::Form));
                    continue;
                };
                site_of.insert(at, p.sites.len());
                p.sites.push(Site { rva, store: s, helper: h, leaf, patch: Patch::Call { start: rva, len: s.len } });
                continue;
            }
            // four bytes: a padding slot in reach (slot + 5 and the store's end in the same
            // 4 GiB, as the helper only rewrites the low half of its return address)
            let end = at + 4;
            let ret = base + (s_start + end) as u64;
            while free_at < free.len() && (free[free_at] as i64) < at as i64 + 2 - 128 {
                free_at += 1;
            }
            let slot = (free_at..free.len())
                .take_while(|&k| free[k] as i64 <= at as i64 + 2 + 127)
                .find(|&k| !free_used[k] && (base + (s_start + free[k] + 5) as u64) >> 32 == ret >> 32);
            if let Some(k) = slot {
                if let Some(h) = add(&mut p, None, Around { ret_to: Some(ret as u32), ..Default::default() }) {
                    free_used[k] = true;
                    site_of.insert(at, p.sites.len());
                    p.sites.push(Site { rva, store: s, helper: h, leaf, patch: Patch::Slot { slot: (s_start + free[k]) as u32 } });
                    p.short[0] += 1;
                    continue;
                }
            }
            // An anchor: where a call can go before the store, in a straight run of
            // instructions a helper can do – moved ones; stores (the anchor may be one; no
            // VCVTPS2PH, whose helper has a frame, and none left on the stack or in the image);
            // conditional jumps, which the helper takes too (to an instruction of the run, to its
            // end, or out: it returns to their target) – none after the anchor a known branch
            // from outside lands on (a loop's head, a return: that branch would skip the helper).
            // The call goes over one instruction of five bytes or more, or over several that end
            // before the store when those whose start it covers are conditional jumps no branch
            // lands on (nothing branches to one unseen: it would read the flags of the branch
            // into it) or every branch into the function is known. A store whose run reaches an
            // instruction of an earlier run (a merge's, an anchor's) joins that run instead.
            let complete = flags == 0 && !range_flags[ri].0 && range_flags[ri].1.is_none();
            let near = |t: i64| ((base as i64 + s_start as i64 + t) as u64) >> 32 == ret >> 32;
            // A loop around the store: on from it, instructions a helper can do, up to a
            // conditional jump back to the store or before it that is the only branch landing
            // there – the run goes on to that jump, and the whole loop runs in the helper (its
            // head may then be in the run: no branch from outside lands on it).
            let mut run_end = end;
            let mut back = None; // the loop's head
            let mut ext: Vec<usize> = Vec::new(); // the run's instructions after the store
            {
                let mut k2 = end;
                let mut seen = Vec::new();
                for _ in 0..RUN_MAX {
                    if k2 >= re || !has(&starts, k2) || has(&targets, k2) {
                        break;
                    }
                    let Some(ki) = insn_info(&code[k2..re]) else { break };
                    seen.push(k2);
                    if let (Some(_), Some(t)) = (ki.cond, ki.target) {
                        let t = k2 as i64 + t;
                        if !near(t) {
                            break;
                        }
                        if (rs as i64..=at as i64).contains(&t) {
                            if !has(&multi, t as usize) {
                                run_end = k2 + ki.len as usize;
                                back = Some(t as usize);
                                ext = seen;
                            }
                            break;
                        }
                    } else {
                        let st = store_at.get(&k2).copied();
                        if ki.flow || st.is_some_and(|w| w.kind == Kind::Cvtps2ph || w.safe_place()) || (!ki.movable && st.is_none()) || relocate(&code[k2..re], &ki, 0, 8).is_none() {
                            break;
                        }
                    }
                    k2 += ki.len as usize;
                }
            }
            let mut k = at;
            let mut anchor = None; // (offset, own, bytes the call goes over)
            let mut after: Vec<(usize, usize, bool, bool)> = Vec::new(); // the run's instructions after k: (start, length, a conditional jump, a branch target)
            #[cfg(test)]
            let debug = DEBUG_RVA.with(|d| d.get()) == rva;
            for _ in 0..RUN_MAX {
                if has(&targets, k) && back != Some(k) {
                    #[cfg(test)]
                    if debug {
                        println!("  {:#x}: a branch target", s_start + k);
                    }
                    break;
                }
                let Some(pk) = (k.saturating_sub(15).max(rs)..k).rev().find(|&j| has(&starts, j)) else { break };
                let Some(pi) = insn_info(&code[pk..re]).filter(|pi| pk + pi.len as usize == k) else { break };
                let st = store_at.get(&pk).copied();
                #[cfg(test)]
                if debug {
                    println!("  {:#x}: {:02x?} {pi:?} store {st:?} taken {} run {:?}", s_start + pk, &code[pk..k], (pk..k).any(|j| has(&taken, j)), in_run.get(&pk));
                }
                let fits = match pi.cond {
                    Some(_) => pi.target.is_some_and(|t| near(pk as i64 + t)),
                    None => !(pi.flow || st.is_some_and(|w| w.kind == Kind::Cvtps2ph || w.safe_place()) || (!pi.movable && st.is_none()) || relocate(&code[pk..re], &pi, 0, 8).is_none()),
                };
                if !fits {
                    break;
                }
                if let Some(&g) = in_run.get(&pk) {
                    let (_, own, len) = groups[&g];
                    anchor = Some((g, own.is_some(), len));
                    break;
                }
                if pi.len >= 5 {
                    // its bytes must be its own: a store site of its own, the anchor of runs
                    // before this one, or no other patch's
                    let own = st.is_some() && site_of.contains_key(&pk);
                    if own || groups.contains_key(&pk) || !(pk..k).any(|j| has(&taken, j)) {
                        anchor = Some((pk, own, pi.len as usize));
                    }
                    break;
                }
                if pk + 5 <= at {
                    let covered: Vec<&(usize, usize, bool, bool)> = after.iter().filter(|r| r.0 < pk + 5).collect();
                    let len = covered.iter().map(|r| r.0 + r.1).max().unwrap_or(0).max(pk + 5) - pk;
                    if covered.iter().all(|r| complete || r.2 && !r.3) && (groups.contains_key(&pk) || !(pk..pk + len).any(|j| has(&taken, j))) {
                        anchor = Some((pk, false, len));
                        break;
                    }
                }
                after.push((pk, pi.len as usize, pi.cond.is_some(), has(&targets, pk)));
                k = pk;
            }
            if let Some((a, own, len)) = anchor.filter(|&(a, _, _)| (base + (s_start + a + 5) as u64) >> 32 == ret >> 32) {
                let Some(stub) = trap_stub(&mut p, &s, bytes, ret) else {
                    p.skipped.push((rva, Skip::Form));
                    continue;
                };
                let e = groups.entry(a).or_insert((run_end, if own { site_of.get(&a).copied() } else { None }, len));
                e.0 = e.0.max(run_end);
                if !own {
                    for j in a..a + len {
                        set(&mut taken, j);
                    }
                }
                // the run's instructions, for stores after this one to join
                in_run.insert(a, a);
                for r in &after {
                    in_run.insert(r.0, a);
                }
                in_run.insert(at, a);
                for &x in &ext {
                    in_run.insert(x, a);
                }
                anchored.push((p.sites.len(), a));
                site_of.insert(at, p.sites.len());
                p.sites.push(Site { rva, store: s, helper: stub, leaf, patch: Patch::Anchored { anchor: (s_start + a) as u32 } });
                p.short[1] += 1;
                continue;
            }
            // a neighbour moved into the helper, where nothing can branch to the second of the
            // two: the function has no indirect jump and no exception handler and was walked
            // to its end, and no direct branch or return lands there – a run of two, which a
            // store after them may join
            if complete {
                let mut merged = false;
                let prev = (at.saturating_sub(15).max(rs)..at).rev().find(|&j| has(&starts, j));
                if let Some(pk) = prev.filter(|&pk| !has(&targets, at) && !(pk..at).any(|j| has(&taken, j))) {
                    if let Some(pi) = insn_info(&code[pk..at]).filter(|pi| pi.movable && pi.len as usize == at - pk) {
                        if relocate(&code[pk..at], &pi, 0, 8).is_some() {
                            for j in pk..at {
                                set(&mut taken, j);
                            }
                            let si = p.sites.len();
                            groups.insert(pk, (end, Some(si), end - pk));
                            in_run.insert(pk, pk);
                            in_run.insert(at, pk);
                            site_of.insert(at, si);
                            p.sites.push(Site { rva, store: s, helper: 0, leaf, patch: Patch::Call { start: (s_start + pk) as u32, len: (end - pk) as u8 } });
                            merged = true;
                        }
                    }
                }
                if !merged && end < re && has(&starts, end) && !has(&targets, end) {
                    if let Some(ni) = insn_info(&code[end..re]).filter(|ni| ni.movable) {
                        let after_end = end + ni.len as usize;
                        if !(end..after_end).any(|j| has(&taken, j)) && relocate(&code[end..re], &ni, 0, 8).is_some() {
                            for j in end..after_end {
                                set(&mut taken, j);
                            }
                            let si = p.sites.len();
                            groups.insert(at, (after_end, Some(si), after_end - at));
                            in_run.insert(at, at);
                            in_run.insert(end, at);
                            site_of.insert(at, si);
                            p.sites.push(Site { rva, store: s, helper: 0, leaf, patch: Patch::Call { start: rva, len: (after_end - at) as u8 } });
                            merged = true;
                        }
                    }
                }
                if merged {
                    p.short[2] += 1;
                    continue;
                }
            }
            // a trap: a stub that does the store and jumps back to its end
            let Some(h) = trap_stub(&mut p, &s, bytes, ret) else {
                p.skipped.push((rva, Skip::Form));
                continue;
            };
            site_of.insert(at, p.sites.len());
            p.sites.push(Site { rva, store: s, helper: h, leaf, patch: Patch::Trap });
            p.short[3] += 1;
        }
        // 3. the runs' helpers: from the anchor to the last store it covers, the stores in two
        //    halves, the rest moved, conditional jumps inside the run, to its end or out (each
        //    way out sets its own return); then a return past the run. A run that ends where
        //    the call's bytes do (a merge) returns where the call does: NOPs lead to its end.
        let mut group_helper: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
        for (&a, &(e, own, len)) in &groups {
            while p.code.len() % 16 != 0 {
                p.code.push(0xCC);
            }
            let h = p.code.len() as u32;
            let lo32 = |off: i64| ((base as i64 + s_start as i64 + off) as u64 as u32).to_le_bytes();
            let mut out = Vec::new();
            if a + len != e {
                out.extend_from_slice(&[0xC7, 0x04, 0x24]);
                out.extend_from_slice(&lo32(e as i64));
            }
            let mut fixups = Vec::new();
            let mut jumps: Vec<(usize, i64)> = Vec::new(); // (offset of a rel32 in `out`, its target)
            let mut pos: std::collections::HashMap<usize, usize> = std::collections::HashMap::new(); // the run's instructions in `out`
            let mut k = a;
            let mut ok = true;
            while k < e {
                let Some(ki) = insn_info(&code[k..e.min(n)]) else {
                    ok = false;
                    break;
                };
                pos.insert(k, out.len());
                if let (Some(cc), Some(t)) = (ki.cond, ki.target) {
                    out.extend_from_slice(&[0x0F, 0x80 | cc, 0, 0, 0, 0]);
                    jumps.push((out.len() - 4, k as i64 + t));
                    k += ki.len as usize;
                    continue;
                }
                if ki.flow {
                    ok = false; // (the walk stops at these: not in a run)
                    break;
                }
                match store_at.get(&k) {
                    // (the walk stops at these: not in a run) its operand would need moving
                    Some(w) if w.safe_place() || w.kind == Kind::Cvtps2ph => {
                        ok = false;
                        break;
                    }
                    Some(w) => {
                        let mut part = Vec::new();
                        if helper(w, &code[k..k + w.len as usize], Around::default(), &mut part).is_none() {
                            ok = false;
                            break;
                        }
                        part.pop(); // its ret
                        out.extend_from_slice(&part);
                    }
                    None => {
                        let Some((b, fix)) = relocate(&code[k..e.min(n)], &ki, base + (s_start + k) as u64, 8) else {
                            ok = false;
                            break;
                        };
                        if let Some((d, en, t)) = fix {
                            fixups.push((out.len() + d, out.len() + en, t));
                        }
                        out.extend_from_slice(&b);
                    }
                }
                k += ki.len as usize;
            }
            if !ok || k != e {
                continue; // (cannot happen: the run was walked before) – its stores trap below
            }
            let ret_at = out.len();
            out.push(0xC3);
            // the jumps: to the run's end, the ret; to an instruction of the run (a loop's
            // head), its place here; anywhere else, out – return there instead
            for (at_rel, t) in jumps {
                let inside = usize::try_from(t).ok().and_then(|t| pos.get(&t).copied());
                let dest = if t == e as i64 {
                    ret_at
                } else if let Some(x) = inside {
                    x
                } else {
                    let x = out.len();
                    out.extend_from_slice(&[0xC7, 0x04, 0x24]);
                    out.extend_from_slice(&lo32(t));
                    out.push(0xC3);
                    x
                };
                out[at_rel..at_rel + 4].copy_from_slice(&((dest as i64 - (at_rel as i64 + 4)) as i32).to_le_bytes());
            }
            p.code.extend_from_slice(&out);
            p.helpers.push((h, p.code.len() as u32, Frame::Leaf));
            for (d, en, t) in fixups {
                p.fixups.push((h + d as u32, h + en as u32, t));
            }
            group_helper.insert(a, h);
            match own {
                Some(si) => p.sites[si].helper = h,
                None => p.anchors.push(((s_start + a) as u32, len as u8, h)),
            }
        }
        // (not expected: each run was walked before) a merge whose helper could not be written
        // leaves its store to a trap
        let failed: Vec<usize> = groups.iter().filter(|(a, g)| !group_helper.contains_key(a) && g.1.is_some()).map(|(_, g)| g.1.unwrap()).collect();
        for si in failed {
            let site = p.sites[si];
            let at = site.rva as usize - s_start;
            if site.store.len >= 5 {
                continue; // its own helper stays
            }
            if let Some(h) = trap_stub(&mut p, &site.store, &code[at..at + 4], base + site.rva as u64 + 4) {
                p.sites[si].helper = h;
                p.sites[si].patch = Patch::Trap;
                p.short[2] -= 1;
                p.short[3] += 1;
            }
        }
        // (not expected: each run was walked before) the stores of a run whose helper could not
        // be written are left to their traps alone
        for (si, a) in anchored {
            if !group_helper.contains_key(&a) {
                p.sites[si].patch = Patch::Trap;
                p.short[1] -= 1;
                p.short[3] += 1;
            }
        }
        // stores after a byte a walk could not decode: left, and said
        for (ri, &(_, bad)) in range_flags.iter().enumerate() {
            let Some(b) = bad else { continue };
            let re = ranges[ri].1;
            let mut k = b;
            while let Some(j) = code[k..re].iter().position(|&x| x == 0xC4 || x == 0xC5) {
                let at = k + j;
                if decode(&code[at..re]).is_some_and(|s| !s.safe_place()) {
                    p.skipped.push(((s_start + at) as u32, Skip::Undecodable((s_start + b) as u32)));
                }
                k = at + 1;
            }
        }
    }
    p.sites.sort_unstable_by_key(|s| s.rva);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(c: &[u8]) -> Store {
        decode(c).unwrap_or_else(|| panic!("{c:02x?} not decoded"))
    }

    /// The stores this takes, in every operand shape the retail game has; what it leaves.
    #[test]
    fn decodes_the_stores() {
        // vmovups [rdi], ymm0
        let s = d(&[0xC5, 0xFC, 0x11, 0x07]);
        assert_eq!((s.kind, s.len, s.wide, s.src, s.vex), (Kind::Ups, 4, true, 0, 2));
        assert_eq!(s.mem, Mem { base: Some(7), index: None, scale: 0, disp: 0, rip: false });
        // vmovdqu [rcx + r9 - 0xc0], ymm1 (vcruntime140+0x1597)
        let s = d(&[0xC4, 0xA1, 0x7E, 0x7F, 0x8C, 0x09, 0x40, 0xFF, 0xFF, 0xFF]);
        assert_eq!((s.kind, s.len, s.src, s.vex), (Kind::Dqu, 10, 1, 3));
        assert_eq!(s.mem, Mem { base: Some(1), index: Some(9), scale: 0, disp: -0xC0, rip: false });
        // vmovupd [r13 + 8], ymm9
        let s = d(&[0xC4, 0x41, 0x7D, 0x11, 0x4D, 0x08]);
        assert_eq!((s.kind, s.len, s.src), (Kind::Upd, 6, 9));
        assert_eq!(s.mem.base, Some(13));
        // vmovups [rsp + 0x20], ymm2 and [rip + 0x100], ymm3: decoded, a place left alone
        assert!(d(&[0xC5, 0xFC, 0x11, 0x54, 0x24, 0x20]).safe_place());
        assert!(d(&[0xC5, 0xFC, 0x11, 0x1D, 0, 1, 0, 0]).safe_place());
        // vcvtps2ph [r15 + 0x20], ymm9, 3 (GTA V's) and vcvtps2ph [rax], xmm1, 0
        let s = d(&[0xC4, 0x43, 0x7D, 0x1D, 0x4F, 0x20, 0x03]);
        assert_eq!((s.kind, s.len, s.wide, s.src, s.imm), (Kind::Cvtps2ph, 7, true, 9, 3));
        assert_eq!(s.mem.base, Some(15));
        let s = d(&[0xC4, 0xE3, 0x79, 0x1D, 0x08, 0x00]);
        assert_eq!((s.kind, s.len, s.wide, s.src), (Kind::Cvtps2ph, 6, false, 1));
        // left: loads, register destinations, 128-bit stores, aligned and non-temporal forms,
        // vmovss / vmovsd, a register VCVTPS2PH, W1 VCVTPS2PH, a vvvv operand
        for c in [
            &[0xC5, 0xFC, 0x10, 0x07][..],       // vmovups ymm0, [rdi]
            &[0xC5, 0xFC, 0x11, 0xC1],           // vmovups ymm1, ymm0 (register)
            &[0xC5, 0xF8, 0x11, 0x07],           // vmovups [rdi], xmm0
            &[0xC5, 0xFC, 0x29, 0x07],           // vmovaps [rdi], ymm0
            &[0xC5, 0xFD, 0x7F, 0x07],           // vmovdqa [rdi], ymm0
            &[0xC5, 0xFD, 0xE7, 0x07],           // vmovntdq [rdi], ymm0
            &[0xC5, 0xFA, 0x11, 0x07],           // vmovss [rdi], xmm0
            &[0xC4, 0xE3, 0x7D, 0x1D, 0xC1, 0x00], // vcvtps2ph xmm1, ymm0, 0
            &[0xC4, 0xE3, 0xFD, 0x1D, 0x07, 0x00], // W1
            &[0xC5, 0xF4, 0x11, 0x07],           // vvvv != 1111
        ] {
            assert!(decode(c).is_none(), "{c:02x?}");
        }
        // every store `decode` takes is as long as `insn_len` says
        for c in [
            &[0xC5, 0xFC, 0x11, 0x07][..],
            &[0xC4, 0xA1, 0x7E, 0x7F, 0x8C, 0x09, 0x40, 0xFF, 0xFF, 0xFF],
            &[0xC4, 0x41, 0x7D, 0x11, 0x4D, 0x08],
            &[0xC4, 0x43, 0x7D, 0x1D, 0x4F, 0x20, 0x03],
            &[0xC4, 0xE3, 0x79, 0x1D, 0x08, 0x00],
            &[0xC5, 0xFE, 0x7F, 0x04, 0x25, 0x00, 0x10, 0x00, 0x00], // no base: [disp32]
        ] {
            assert_eq!(insn_len(c), Some(d(c).len as usize), "{c:02x?}");
        }
    }

    /// The helpers' exact bytes (checked with the llvm-mingw assembler).
    #[test]
    fn helper_bytes() {
        let h = |c: &[u8], around: Around| {
            let mut out = Vec::new();
            let f = helper(&d(c), c, around, &mut out);
            (f, out)
        };
        // vmovups [rdi], ymm0 → vmovups [rdi], xmm0; vextractf128 [rdi + 16], ymm0, 1; ret
        assert_eq!(h(&[0xC5, 0xFC, 0x11, 0x07], Around::default()), (Some(Frame::Leaf), vec![0xC5, 0xF8, 0x11, 0x07, 0xC4, 0xE3, 0x7D, 0x19, 0x47, 0x10, 0x01, 0xC3]));
        // vcruntime140+0x1597
        let (f, b) = h(&[0xC4, 0xA1, 0x7E, 0x7F, 0x8C, 0x09, 0x40, 0xFF, 0xFF, 0xFF], Around::default());
        assert_eq!(f, Some(Frame::Leaf));
        assert_eq!(b, [0xC4, 0xA1, 0x7A, 0x7F, 0x8C, 0x09, 0x40, 0xFF, 0xFF, 0xFF, 0xC4, 0xA3, 0x7D, 0x19, 0x8C, 0x09, 0x50, 0xFF, 0xFF, 0xFF, 0x01, 0xC3]);
        // vmovups [rbp], ymm8 → disp8 0 for RBP, then +16
        let (_, b) = h(&[0xC5, 0x7C, 0x11, 0x45, 0x00], Around::default());
        assert_eq!(b, [0xC5, 0x78, 0x11, 0x45, 0x00, 0xC4, 0x63, 0x7D, 0x19, 0x45, 0x10, 0x01, 0xC3]);
        // vmovdqu [rax + 0x78], ymm1: disp8 0x78 + 16 → disp32
        let (_, b) = h(&[0xC5, 0xFE, 0x7F, 0x48, 0x78], Around::default());
        assert_eq!(b, [0xC5, 0xFA, 0x7F, 0x48, 0x78, 0xC4, 0xE3, 0x7D, 0x19, 0x88, 0x88, 0x00, 0x00, 0x00, 0x01, 0xC3]);
        // a padding slot's helper first sets its return address; a moved instruction before
        let (_, b) = h(&[0xC5, 0xFC, 0x11, 0x07], Around { ret_to: Some(0x0D84_679C), before: &[0xC5, 0xF8, 0x57, 0xC0], after: &[] });
        assert_eq!(b, [0xC7, 0x04, 0x24, 0x9C, 0x67, 0x84, 0x0D, 0xC5, 0xF8, 0x57, 0xC0, 0xC5, 0xF8, 0x11, 0x07, 0xC4, 0xE3, 0x7D, 0x19, 0x47, 0x10, 0x01, 0xC3]);
        // vcvtps2ph [r15 + 0x20], ymm9, 3 through xmm15
        let (f, b) = h(&[0xC4, 0x43, 0x7D, 0x1D, 0x4F, 0x20, 0x03], Around::default());
        assert_eq!(f, Some(Frame::F16c));
        assert_eq!(
            b,
            [
                0x48, 0x8D, 0x64, 0x24, 0xE0, // lea rsp, [rsp - 32]
                0xC4, 0x61, 0x7A, 0x7F, 0x3C, 0x24, // vmovdqu [rsp], xmm15
                0xC4, 0x63, 0x7D, 0x19, 0x7C, 0x24, 0x10, 0x01, // vextractf128 [rsp + 16], ymm15, 1
                0xC4, 0x43, 0x7D, 0x1D, 0xCF, 0x03, // vcvtps2ph xmm15, ymm9, 3
                0xC4, 0x41, 0x7A, 0x7F, 0x7F, 0x20, // vmovdqu [r15 + 0x20], xmm15
                0xC4, 0x61, 0x7E, 0x6F, 0x3C, 0x24, // vmovdqu ymm15, [rsp]
                0x48, 0x8D, 0x64, 0x24, 0x20, // lea rsp, [rsp + 32]
                0xC3,
            ]
        );
        // vcvtps2ph [rax], xmm15, 0: scratch xmm14, an 8-byte vmovq
        let (_, b) = h(&[0xC4, 0x63, 0x79, 0x1D, 0x38, 0x00], Around::default());
        assert_eq!(&b[25..30], &[0xC4, 0x61, 0x79, 0xD6, 0x30]);
        // stack and image stores have no helper
        assert_eq!(h(&[0xC5, 0xFC, 0x11, 0x54, 0x24, 0x20], Around::default()), (None, vec![]));
        assert!(UNWIND_INFO_F16C == [0x01, 5, 1, 0, 5, 0x32, 0, 0]);
    }

    #[test]
    fn call_and_jump_bytes() {
        assert_eq!(call_site(0x1000, 8, 0x2000).unwrap(), [0xE8, 0xFB, 0x0F, 0, 0, 0x90, 0x90, 0x90]);
        assert_eq!(call_site(0x1000, 4, 0x2000), None);
        assert_eq!(short_jump(0x1000, 0x1050), Some([0xEB, 0x4E, 0xCC, 0xCC]));
        assert_eq!(short_jump(0x1000, 0x0F84), Some([0xEB, 0x82, 0xCC, 0xCC]));
        assert_eq!(short_jump(0x1000, 0x1082), None);
    }

    /// What `insn_info` says of instructions the planner meets.
    #[test]
    fn instruction_info() {
        let i = |c: &[u8]| insn_info(c).unwrap_or_else(|| panic!("{c:02x?}"));
        // movable: register and memory ALU, moves, AVX; RSP- and RIP-based memory operands
        // (`relocate` moves their displacements)
        for c in [
            &[0xC5, 0xF8, 0x57, 0xC0][..],
            &[0x48, 0x8B, 0x47, 0x08],
            &[0x45, 0x0F, 0xB6, 0x7E, 0x01],
            &[0x48, 0x83, 0xC0, 0x40],
            &[0xC5, 0xFC, 0x10, 0x4F, 0x20],
            &[0x48, 0x8D, 0x0C, 0x49],
            &[0x48, 0x8B, 0x44, 0x24, 0x08], // mov rax, [rsp + 8]
            &[0x48, 0x8B, 0x05, 0, 0, 0, 0], // mov rax, [rip]
        ] {
            assert!(i(c).movable, "{c:02x?}");
        }
        // relocated into a helper entered by call: RSP-based displacements + 8 (the form grows
        // where it must, an immediate after it kept), RIP-relative ones to be fixed
        let r = |c: &[u8]| relocate(c, &i(c), 0x1000, 8).unwrap();
        assert_eq!(r(&[0x48, 0x8B, 0x44, 0x24, 0x08]), (vec![0x48, 0x8B, 0x44, 0x24, 0x10], None));
        assert_eq!(r(&[0x48, 0x8B, 0x04, 0x24]), (vec![0x48, 0x8B, 0x44, 0x24, 0x08], None)); // [rsp] → [rsp + 8]
        assert_eq!(r(&[0x48, 0x8B, 0x44, 0x24, 0x78]), (vec![0x48, 0x8B, 0x84, 0x24, 0x80, 0, 0, 0], None));
        assert_eq!(r(&[0x48, 0x8D, 0x4C, 0x44, 0x10]), (vec![0x48, 0x8D, 0x4C, 0x44, 0x18], None)); // lea rcx, [rsp + rax*2 + 0x10]
        assert_eq!(r(&[0xC7, 0x44, 0x24, 0x78, 1, 0, 0, 0]), (vec![0xC7, 0x84, 0x24, 0x80, 0, 0, 0, 1, 0, 0, 0], None));
        assert_eq!(r(&[0x48, 0x8B, 0x44, 0x24, 0xF8]), (vec![0x48, 0x8B, 0x04, 0x24], None)); // [rsp - 8] → [rsp]
        assert_eq!(r(&[0x48, 0x8B, 0x47, 0x08]), (vec![0x48, 0x8B, 0x47, 0x08], None));
        assert_eq!(r(&[0x48, 0x8B, 0x05, 0x00, 0x01, 0, 0]), (vec![0x48, 0x8B, 0x05, 0x00, 0x01, 0, 0], Some((3, 7, 0x1107))));
        assert_eq!(r(&[0x81, 0x3D, 0x10, 0, 0, 0, 1, 0, 0, 0]), (vec![0x81, 0x3D, 0x10, 0, 0, 0, 1, 0, 0, 0], Some((2, 10, 0x101A)))); // cmp dword [rip + 0x10], 1
        // a copy of RSP: lea, 8 on
        assert_eq!(i(&[0x48, 0x89, 0xE2]).rsp_copy, Some(2)); // mov rdx, rsp
        assert_eq!(r(&[0x48, 0x89, 0xE2]), (vec![0x48, 0x8D, 0x54, 0x24, 0x08], None));
        assert_eq!(r(&[0x48, 0x89, 0xE5]), (vec![0x48, 0x8D, 0x6C, 0x24, 0x08], None)); // mov rbp, rsp
        assert_eq!(r(&[0x4C, 0x8B, 0xE4]), (vec![0x4C, 0x8D, 0x64, 0x24, 0x08], None)); // mov r12, rsp
        assert_eq!(r(&[0x49, 0x89, 0xE1]), (vec![0x4C, 0x8D, 0x4C, 0x24, 0x08], None)); // mov r9, rsp
        // conditional jumps: their condition
        assert_eq!(i(&[0x74, 0x04]).cond, Some(4));
        assert_eq!(i(&[0x0F, 0x85, 0, 1, 0, 0]).cond, Some(5));
        assert_eq!(i(&[0xEB, 0x04]).cond, None);
        assert_eq!(i(&[0xE3, 0x04]).cond, None); // jrcxz
        // not movable: RSP as a register, stack ops, flow, emulated, the stores themselves
        for c in [
            &[0x48, 0x83, 0xC4, 0x08][..],      // add rsp, 8
            &[0x48, 0x89, 0xEC],                // mov rsp, rbp
            &[0x89, 0xE2],                      // mov edx, esp
            &[0x48, 0x8D, 0x64, 0x24, 0x08],    // lea rsp, [rsp + 8]
            &[0x50],                            // push rax
            &[0x0F, 0x01, 0xFC],                // clzero
            &[0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10], // insertq
            &[0x66, 0x0F, 0x38, 0xF6, 0xC1],    // adcx
            &[0xC5, 0xFC, 0x11, 0x07],          // vmovups [rdi], ymm0
            &[0xC4, 0xE2, 0x7D, 0x8E, 0x07],    // vpmaskmovd [rdi], ymm0, ymm0
            &[0xF7, 0xF1],                      // div ecx
        ] {
            assert!(!i(c).movable, "{c:02x?}");
        }
        assert_eq!(i(&[0x75, 0x10]).target, Some(0x12));
        assert_eq!(i(&[0x0F, 0x85, 0x00, 0x01, 0, 0]).target, Some(0x106));
        assert!(i(&[0xE8, 0, 0, 0, 0]).call);
        assert!(i(&[0xFF, 0xE0]).indirect_jump); // jmp rax
        assert!(!i(&[0xFF, 0x25, 0, 0, 0, 0]).indirect_jump); // jmp [rip]: an import
    }

    /// `XCL_PLAN_IMAGE=<pe file>`: the plan of a real image, mapped from its file (no
    /// relocation), with what it did and how long it took.
    #[test]
    #[ignore]
    fn plan_of_an_image_file() {
        let Ok(path) = std::env::var("XCL_PLAN_IMAGE") else { return };
        let file = std::fs::read(&path).unwrap();
        let pe = crate::pe::Pe::parse(&file, crate::pe::Layout::File).unwrap();
        let mut img = vec![0u8; pe.size_of_image as usize];
        let hdr = (pe.size_of_headers as usize).min(file.len());
        img[..hdr].copy_from_slice(&file[..hdr]);
        for sec in &pe.sections {
            let raw = (sec.raw_size as usize).min(sec.mapped_size() as usize);
            img[sec.va as usize..sec.va as usize + raw].copy_from_slice(&file[sec.raw_ptr as usize..sec.raw_ptr as usize + raw]);
        }
        let code: Vec<(u32, u32)> = pe.sections.iter().filter(|s| s.characteristics & 0x2000_0000 != 0).map(|s| (s.va, s.mapped_size())).collect();
        let ex = pe.dir(crate::pe::DIR_EXCEPTION);
        if let Ok(d) = std::env::var("XCL_PLAN_DEBUG") {
            DEBUG_RVA.with(|c| c.set(u32::from_str_radix(d.trim_start_matches("0x"), 16).unwrap()));
        }
        let t = std::time::Instant::now();
        let funcs = unsafe { crate::loader::unwind_entries(img.as_ptr() as usize, img.len(), (ex.rva, ex.size)) };
        let p = plan(&img, pe.image_base, &code, &funcs);
        let took = t.elapsed();
        let mut kinds = std::collections::HashMap::new();
        for s in &p.sites {
            *kinds.entry((s.store.kind, s.store.len >= 5)).or_insert(0usize) += 1;
        }
        let handlers = funcs.iter().filter(|f| f.2 & 1 != 0).count();
        let unread = funcs.iter().filter(|f| f.2 & 2 != 0).count();
        println!("{path}: {} functions ({handlers} with a handler, {unread} unreadable); {} sites {kinds:?}; short {:?}; safe place {}; skipped {}; {} helpers, {} bytes; {} ms", funcs.len(), p.sites.len(), p.short, p.safe_place, p.skipped.len(), p.helpers.len(), p.code.len(), took.as_millis());
        let mut why = std::collections::HashMap::new();
        for (_, w) in &p.skipped {
            *why.entry(format!("{:?}", std::mem::discriminant(w))).or_insert(0usize) += 1;
        }
        println!("skipped by reason: {why:?}; first: {:x?}", &p.skipped[..p.skipped.len().min(8)]);
        if let Some(s) = p.sites.iter().find(|s| s.rva == 0x4f96798) {
            println!("+0x4f96798: {:?}", s.patch);
        }
        let traps: Vec<String> = p.sites.iter().filter(|s| s.patch == Patch::Trap).take(12).map(|s| format!("{:#x}", s.rva)).collect();
        println!("first traps: {}", traps.join(" "));
        // `XCL_PLAN_SITES=<file of RVAs>` (sites seen trapping in a run): how each is done now
        if let Ok(list) = std::env::var("XCL_PLAN_SITES") {
            let mut by = std::collections::BTreeMap::new();
            for l in std::fs::read_to_string(list).unwrap().lines() {
                let Ok(rva) = u32::from_str_radix(l.trim().trim_start_matches("0x"), 16) else { continue };
                let what = p.sites.iter().find(|s| s.rva == rva).map_or("none".to_string(), |s| format!("{:?}", s.patch).split([' ', '{']).next().unwrap().to_string());
                if what == "Trap" || what == "none" {
                    println!("still {what}: {rva:#x}");
                }
                *by.entry(what).or_insert(0usize) += 1;
            }
            println!("listed sites: {by:?}");
        }
        if let Ok(out) = std::env::var("XCL_PLAN_TRAPS") {
            let all: Vec<String> = p.sites.iter().filter(|s| s.patch == Patch::Trap).map(|s| format!("{:#x}", s.rva)).collect();
            std::fs::write(out, all.join("\n")).unwrap();
        }
    }

    /// Made-up images: every way a four-byte store is done, and the rules that pick it.
    #[test]
    fn plan_of_small_images() {
        let put = |img: &mut Vec<u8>, at: usize, b: &[u8]| img[at..at + b.len()].copy_from_slice(b);
        // no padding anywhere (NOP filler): merges and traps
        let mut img = vec![0x90u8; 0x400];
        // A [0x100, 0x180)
        put(&mut img, 0x100, &[0xC5, 0xF8, 0x57, 0xC0]); //       vxorps xmm0, xmm0, xmm0
        put(&mut img, 0x104, &[0xC5, 0xFC, 0x11, 0x07]); // S1    vmovups [rdi], ymm0: merged with the vxorps
        put(&mut img, 0x108, &[0xE8, 0x00, 0x00, 0x00, 0x00]); // call 0x10D: S2 is a return target
        put(&mut img, 0x10D, &[0xC5, 0xFC, 0x11, 0x06]); // S2    vmovups [rsi], ymm0: merged with the mov after it
        put(&mut img, 0x111, &[0x48, 0x8B, 0x47, 0x08]); //       mov rax, [rdi + 8]
        put(&mut img, 0x115, &[0xC5, 0xFE, 0x7F, 0x4F, 0x20]); // S3 vmovdqu [rdi + 0x20], ymm1: five bytes, in place
        put(&mut img, 0x11A, &[0x75, 0x04]); //                   jne 0x120: S4 is a branch target
        put(&mut img, 0x11C, &[0x48, 0x89, 0xC1]); //             mov rcx, rax
        put(&mut img, 0x11F, &[0x90]); //                         nop
        put(&mut img, 0x120, &[0xC5, 0xFC, 0x11, 0x01]); // S4    vmovups [rcx], ymm0: merged forward
        put(&mut img, 0x124, &[0x48, 0x89, 0xC2]); //             mov rdx, rax
        put(&mut img, 0x127, &[0x48, 0x89, 0xEC]); //             mov rsp, rbp: not movable
        put(&mut img, 0x12A, &[0xC5, 0xFC, 0x11, 0x03]); // S5    vmovups [rbx], ymm0: neither neighbour moves – trap
        put(&mut img, 0x12E, &[0xC5, 0xFC, 0x11, 0x04, 0x24]); // vmovups [rsp], ymm0: the stack, left
        put(&mut img, 0x133, &[0xC3]);
        // B [0x200, 0x240): an indirect jump
        put(&mut img, 0x200, &[0xC5, 0xF8, 0x57, 0xC0]);
        put(&mut img, 0x204, &[0xC5, 0xFC, 0x11, 0x02]); // S6: trap
        put(&mut img, 0x208, &[0xFF, 0xE0]);
        // C [0x280, 0x2C0): an exception handler
        put(&mut img, 0x280, &[0xC5, 0xF8, 0x57, 0xC0]);
        put(&mut img, 0x284, &[0xC5, 0xFC, 0x11, 0x02]); // S7: trap
        put(&mut img, 0x288, &[0xC3]);
        let funcs = [(0x100, 0x180, 0), (0x200, 0x240, 0), (0x280, 0x2C0, 1)];
        let p = plan(&img, 0x1_4000_0000, &[(0x100, 0x300)], &funcs);
        let site = |rva: u32| p.sites.iter().find(|s| s.rva == rva).map(|s| s.patch);
        assert_eq!(site(0x104), Some(Patch::Call { start: 0x100, len: 8 }), "{:#x?}", p.sites);
        assert_eq!(site(0x10D), Some(Patch::Call { start: 0x10D, len: 8 }));
        assert_eq!(site(0x115), Some(Patch::Call { start: 0x115, len: 5 }));
        assert_eq!(site(0x120), Some(Patch::Call { start: 0x120, len: 7 }));
        assert_eq!(site(0x12A), Some(Patch::Trap));
        assert_eq!(site(0x204), Some(Patch::Trap));
        assert_eq!(site(0x284), Some(Patch::Trap));
        // (no anchor: the instructions before S1, S4, S5 are short, S2's is a call)
        assert_eq!((p.sites.len(), p.safe_place, p.short, p.skipped.len()), (7, 1, [0, 0, 3, 3], 0));
        // helpers: S3's is the store alone; S1's starts with the moved vxorps; S2's ends with the mov
        let h = |rva: u32| p.sites.iter().find(|s| s.rva == rva).unwrap().helper as usize;
        assert_eq!(&p.code[h(0x115)..h(0x115) + 5], &[0xC5, 0xFA, 0x7F, 0x4F, 0x20]);
        assert_eq!(&p.code[h(0x104)..h(0x104) + 8], &[0xC5, 0xF8, 0x57, 0xC0, 0xC5, 0xF8, 0x11, 0x07]);
        assert_eq!(&p.code[h(0x10D) + 11..h(0x10D) + 16], &[0x48, 0x8B, 0x47, 0x08, 0xC3]);
        // a trap stub ends in a jump back to the store's end
        let t = h(0x12A);
        assert_eq!(&p.code[t + 11..t + 17], &[0xFF, 0x25, 0, 0, 0, 0]);
        assert_eq!(u64::from_le_bytes(p.code[t + 17..t + 25].try_into().unwrap()), 0x1_4000_012E);

        // anchors: a five-byte store before (its own helper does both), a non-store
        // instruction before (an RSP-based load, moved with its displacement + 8), a RIP-based
        // load before a run of two short stores
        let mut img = vec![0x90u8; 0x400];
        put(&mut img, 0x100, &[0xC5, 0xFC, 0x11, 0x43, 0x60]); // W  vmovups [rbx + 0x60], ymm0
        put(&mut img, 0x105, &[0xC5, 0xFC, 0x11, 0x03]); //       S9 vmovups [rbx], ymm0
        put(&mut img, 0x109, &[0xC5, 0xFC, 0x10, 0x84, 0x24, 0xF0, 0x00, 0x00, 0x00]); // vmovups ymm0, [rsp + 0xf0]
        put(&mut img, 0x112, &[0xC5, 0xFC, 0x11, 0x06]); //       S10 vmovups [rsi], ymm0
        put(&mut img, 0x116, &[0x8B, 0x05, 0x00, 0x01, 0x00, 0x00]); // mov eax, [rip + 0x100]
        put(&mut img, 0x11C, &[0x48, 0x89, 0xC1]); //             mov rcx, rax
        put(&mut img, 0x11F, &[0xC5, 0xFC, 0x11, 0x07]); //       S11 vmovups [rdi], ymm0
        put(&mut img, 0x123, &[0xC5, 0xFC, 0x11, 0x01]); //       S12 vmovups [rcx], ymm0
        put(&mut img, 0x127, &[0xFF, 0xE0]); //                   jmp rax: no merges here, anchors do not care
        // a loop whose head is the store, its back branch the only one landing there: the whole
        // loop in the run
        put(&mut img, 0x130, &[0x48, 0x8B, 0x87, 0x00, 0x01, 0x00, 0x00]); // mov rax, [rdi + 0x100]
        put(&mut img, 0x137, &[0xC5, 0xFC, 0x11, 0x06]); //       S13 vmovups [rsi], ymm0
        put(&mut img, 0x13B, &[0x48, 0x83, 0xC6, 0x20]); //       add rsi, 0x20
        put(&mut img, 0x13F, &[0xFF, 0xC9]); //                   dec ecx
        put(&mut img, 0x141, &[0x75, 0xF4]); //                   jne 0x137
        put(&mut img, 0x143, &[0xC3]);
        let p = plan(&img, 0x1_4000_0000, &[(0x100, 0x300)], &[(0x100, 0x180, 1)]);
        let site = |rva: u32| p.sites.iter().find(|s| s.rva == rva).copied().unwrap_or_else(|| panic!("{rva:#x}: {:#x?}", p.sites));
        assert_eq!(site(0x105).patch, Patch::Anchored { anchor: 0x100 });
        assert_eq!(site(0x112).patch, Patch::Anchored { anchor: 0x109 });
        assert_eq!(site(0x11F).patch, Patch::Anchored { anchor: 0x116 });
        assert_eq!(site(0x123).patch, Patch::Anchored { anchor: 0x116 });
        assert_eq!(site(0x100).patch, Patch::Call { start: 0x100, len: 5 });
        assert_eq!(site(0x137).patch, Patch::Anchored { anchor: 0x130 });
        assert_eq!((p.short, p.skipped.len()), ([0, 5, 0, 0], 0));
        assert_eq!(p.anchors.iter().map(|a| (a.0, a.1)).collect::<Vec<_>>(), [(0x109, 9), (0x116, 6), (0x130, 7)]);
        // the loop's helper: back to S13 in it (jne rel32 to the store's halves), past the loop
        let h = p.anchors[2].2 as usize;
        assert_eq!(&p.code[h..h + 14], &[0xC7, 0x04, 0x24, 0x43, 0x01, 0x00, 0x40, 0x48, 0x8B, 0x87, 0x00, 0x01, 0x00, 0x00]);
        assert_eq!(&p.code[h + 31..h + 38], &[0x0F, 0x85, 0xE9, 0xFF, 0xFF, 0xFF, 0xC3]); // to h + 14 (from h + 37)
        // W's helper does both: return past S9; W in halves; S9 in halves; ret
        let h = site(0x100).helper as usize;
        let w = [0xC5, 0xF8, 0x11, 0x43, 0x60, 0xC4, 0xE3, 0x7D, 0x19, 0x43, 0x70, 0x01];
        let s9 = [0xC5, 0xF8, 0x11, 0x03, 0xC4, 0xE3, 0x7D, 0x19, 0x43, 0x10, 0x01];
        assert_eq!(&p.code[h..h + 7], &[0xC7, 0x04, 0x24, 0x09, 0x01, 0x00, 0x40]);
        assert_eq!(&p.code[h + 7..h + 19], &w);
        assert_eq!(&p.code[h + 19..h + 31], &[&s9[..], &[0xC3]].concat()[..]);
        // S9's own bytes trap to a stub: S9 in halves, then back to its end
        let t = site(0x105).helper as usize;
        assert_eq!(&p.code[t..t + 11], &s9);
        assert_eq!(&p.code[t + 11..t + 17], &[0xFF, 0x25, 0, 0, 0, 0]);
        assert_eq!(u64::from_le_bytes(p.code[t + 17..t + 25].try_into().unwrap()), 0x1_4000_0109);
        // the RSP load's helper: [rsp + 0xf8] (still a disp32)
        let h = p.anchors[0].2 as usize;
        assert_eq!(&p.code[h + 7..h + 16], &[0xC5, 0xFC, 0x10, 0x84, 0x24, 0xF8, 0x00, 0x00, 0x00]);
        // the RIP load's helper: its displacement is a fixup to the same target
        let h = p.anchors[1].2 as usize;
        assert_eq!(p.fixups, [(h as u32 + 7 + 2, h as u32 + 7 + 6, 0x1_4000_0116 + 6 + 0x100)]);
        // the run's end: S12's end
        assert_eq!(&p.code[h..h + 7], &[0xC7, 0x04, 0x24, 0x27, 0x01, 0x00, 0x40]);

        // conditional jumps in runs, in a function whose branches are not all known: a call
        // over `test` + `je` (the jump it covers cannot be a branch's target), a jump out, a
        // copy of RSP moved
        let mut img = vec![0x90u8; 0x400];
        put(&mut img, 0x100, &[0x48, 0x85, 0xC0]); //             test rax, rax (a loop's head)
        put(&mut img, 0x103, &[0x74, 0x04]); //                   je 0x109
        put(&mut img, 0x105, &[0xC5, 0xFC, 0x11, 0x00]); //       S14 vmovups [rax], ymm0
        put(&mut img, 0x109, &[0x48, 0x83, 0xC0, 0x20]); //       add rax, 0x20
        put(&mut img, 0x10D, &[0x48, 0x83, 0xC1, 0xE0]); //       add rcx, -0x20
        put(&mut img, 0x111, &[0x75, 0xED]); //                   jne 0x100
        put(&mut img, 0x113, &[0x48, 0x39, 0x0A]); //             cmp [rdx], rcx
        put(&mut img, 0x116, &[0x75, 0x08]); //                   jne 0x120: out
        put(&mut img, 0x118, &[0xC5, 0xFC, 0x11, 0x02]); //       S15 vmovups [rdx], ymm0
        put(&mut img, 0x11C, &[0x48, 0x89, 0x42, 0x20]); //       mov [rdx + 0x20], rax
        put(&mut img, 0x120, &[0x85, 0xC9]); //                   test ecx, ecx (a branch lands here)
        put(&mut img, 0x122, &[0x74, 0x04]); //                   je 0x128
        put(&mut img, 0x124, &[0xC5, 0xFC, 0x11, 0x01]); //       S16 vmovups [rcx], ymm0: four bytes before it – trap
        put(&mut img, 0x128, &[0xC3]);
        put(&mut img, 0x130, &[0xC5, 0xFC, 0x28, 0x0D, 0x00, 0x01, 0x00, 0x00]); // vmovaps ymm1, [rip + 0x100]
        put(&mut img, 0x138, &[0x48, 0x89, 0xE2]); //             mov rdx, rsp
        put(&mut img, 0x13B, &[0xC5, 0xFC, 0x11, 0x0A]); //       S17 vmovups [rdx], ymm1
        put(&mut img, 0x13F, &[0xC3]);
        let p = plan(&img, 0x1_4000_0000, &[(0x100, 0x300)], &[(0x100, 0x180, 1)]);
        let site = |rva: u32| p.sites.iter().find(|s| s.rva == rva).copied().unwrap_or_else(|| panic!("{rva:#x}: {:#x?}", p.sites));
        assert_eq!(site(0x105).patch, Patch::Anchored { anchor: 0x100 });
        assert_eq!(site(0x118).patch, Patch::Anchored { anchor: 0x113 });
        assert_eq!(site(0x124).patch, Patch::Trap);
        assert_eq!(site(0x13B).patch, Patch::Anchored { anchor: 0x130 });
        assert_eq!((p.short, p.skipped.len()), ([0, 3, 0, 1], 0));
        assert_eq!(p.anchors.iter().map(|a| (a.0, a.1)).collect::<Vec<_>>(), [(0x100, 5), (0x113, 5), (0x130, 8)]);
        // test; je → the ret; S14 in halves
        let h = p.anchors[0].2 as usize;
        assert_eq!(&p.code[h..h + 28], &[0xC7, 0x04, 0x24, 0x09, 0x01, 0x00, 0x40, 0x48, 0x85, 0xC0, 0x0F, 0x84, 0x0B, 0, 0, 0, 0xC5, 0xF8, 0x11, 0x00, 0xC4, 0xE3, 0x7D, 0x19, 0x40, 0x10, 0x01, 0xC3]);
        // cmp; jne → out (return to 0x120); S15 in halves; ret
        let h = p.anchors[1].2 as usize;
        assert_eq!(&p.code[h..h + 36], &[0xC7, 0x04, 0x24, 0x1C, 0x01, 0x00, 0x40, 0x48, 0x39, 0x0A, 0x0F, 0x85, 0x0C, 0, 0, 0, 0xC5, 0xF8, 0x11, 0x02, 0xC4, 0xE3, 0x7D, 0x19, 0x42, 0x10, 0x01, 0xC3, 0xC7, 0x04, 0x24, 0x20, 0x01, 0x00, 0x40, 0xC3]);
        // vmovaps (its displacement fixed later); lea rdx, [rsp + 8]; S17 in halves
        let h = p.anchors[2].2 as usize;
        assert_eq!(&p.code[h + 7..h + 11], &[0xC5, 0xFC, 0x28, 0x0D]);
        assert_eq!(&p.code[h + 15..h + 20], &[0x48, 0x8D, 0x54, 0x24, 0x08]);
        assert_eq!(p.fixups, [(h as u32 + 11, h as u32 + 15, 0x1_4000_0238)]);

        // a store that joins a merge's run (a swap through the stack, every branch known):
        // S21 merged with the load after it, S22 – whose only anchor that load is – in the
        // same helper, which then returns past S22
        let mut img = vec![0x90u8; 0x400];
        put(&mut img, 0x100, &[0xC5, 0xFC, 0x10, 0x02]); //       vmovups ymm0, [rdx]
        put(&mut img, 0x104, &[0xC5, 0xFC, 0x10, 0x17]); //       vmovups ymm2, [rdi]
        put(&mut img, 0x108, &[0xC5, 0xFC, 0x11, 0x04, 0x24]); // vmovups [rsp], ymm0: left
        put(&mut img, 0x10D, &[0xC5, 0xFC, 0x11, 0x12]); //       S21 vmovups [rdx], ymm2
        put(&mut img, 0x111, &[0xC5, 0xFC, 0x10, 0x0C, 0x24]); // vmovups ymm1, [rsp]
        put(&mut img, 0x116, &[0xC5, 0xFC, 0x11, 0x0F]); //       S22 vmovups [rdi], ymm1
        put(&mut img, 0x11A, &[0xC3]);
        let p = plan(&img, 0x1_4000_0000, &[(0x100, 0x300)], &[(0x100, 0x180, 0)]);
        let site = |rva: u32| p.sites.iter().find(|s| s.rva == rva).copied().unwrap_or_else(|| panic!("{rva:#x}: {:#x?}", p.sites));
        assert_eq!(site(0x10D).patch, Patch::Call { start: 0x10D, len: 9 });
        assert_eq!(site(0x116).patch, Patch::Anchored { anchor: 0x10D });
        assert_eq!((p.short, p.safe_place, p.anchors.len()), ([0, 1, 1, 0], 1, 0));
        let h = site(0x10D).helper as usize;
        assert_eq!(
            &p.code[h..h + 36],
            &[
                0xC7, 0x04, 0x24, 0x1A, 0x01, 0x00, 0x40, // return past S22
                0xC5, 0xF8, 0x11, 0x12, 0xC4, 0xE3, 0x7D, 0x19, 0x52, 0x10, 0x01, // S21
                0xC5, 0xFC, 0x10, 0x4C, 0x24, 0x08, // vmovups ymm1, [rsp + 8]
                0xC5, 0xF8, 0x11, 0x0F, 0xC4, 0xE3, 0x7D, 0x19, 0x4F, 0x10, 0x01, // S22
                0xC3,
            ]
        );

        // loops in the run, branches not all known: the loop's head (its back branch the only
        // one landing there) inside the run, the whole loop in the helper; a head a second
        // branch lands on cannot be
        let mut img = vec![0x90u8; 0x400];
        put(&mut img, 0x100, &[0x4C, 0x8D, 0x0C, 0xCD, 0, 0, 0, 0]); // lea r9, [rcx*8]
        put(&mut img, 0x108, &[0xC5, 0xEC, 0x59, 0x00]); //       L: vmulps ymm0, ymm2, [rax]
        put(&mut img, 0x10C, &[0xC5, 0xFC, 0x11, 0x00]); //       S18 vmovups [rax], ymm0
        put(&mut img, 0x110, &[0x48, 0x8D, 0x40, 0x20]); //       lea rax, [rax + 0x20]
        put(&mut img, 0x114, &[0x48, 0x83, 0xE9, 0x01]); //       sub rcx, 1
        put(&mut img, 0x118, &[0x75, 0xEE]); //                   jne L
        put(&mut img, 0x11A, &[0xC3]);
        put(&mut img, 0x120, &[0x4A, 0x8D, 0x0C, 0x85, 0x1F, 0, 0, 0]); // lea rcx, [r8*4 + 0x1f]
        put(&mut img, 0x128, &[0x48, 0xC1, 0xE9, 0x05]); //       shr rcx, 5
        put(&mut img, 0x12C, &[0xC5, 0xF8, 0x57, 0xC0]); //       vxorps xmm0, xmm0, xmm0
        put(&mut img, 0x130, &[0xC5, 0xFC, 0x11, 0x00]); //       S19 M: vmovups [rax], ymm0
        put(&mut img, 0x134, &[0x48, 0x8D, 0x40, 0x20]); //       lea rax, [rax + 0x20]
        put(&mut img, 0x138, &[0x48, 0x83, 0xE9, 0x01]); //       sub rcx, 1
        put(&mut img, 0x13C, &[0x75, 0xF2]); //                   jne M
        put(&mut img, 0x13E, &[0xC3]);
        put(&mut img, 0x140, &[0x48, 0x85, 0xD2]); //             test rdx, rdx
        put(&mut img, 0x143, &[0x74, 0x0B]); //                   je N: a second branch to the head
        put(&mut img, 0x145, &[0x48, 0x8B, 0x87, 0x00, 0x01, 0x00, 0x00]); // mov rax, [rdi + 0x100]
        put(&mut img, 0x14C, &[0xC5, 0xF8, 0x57, 0xC0]); //       vxorps xmm0, xmm0, xmm0
        put(&mut img, 0x150, &[0xC5, 0xFC, 0x11, 0x00]); //       S20 N: vmovups [rax], ymm0: trap
        put(&mut img, 0x154, &[0x48, 0x83, 0xC0, 0x20]); //       add rax, 0x20
        put(&mut img, 0x158, &[0xFF, 0xC9]); //                   dec ecx
        put(&mut img, 0x15A, &[0x75, 0xF4]); //                   jne N
        put(&mut img, 0x15C, &[0xC3]);
        let p = plan(&img, 0x1_4000_0000, &[(0x100, 0x300)], &[(0x100, 0x11B, 1), (0x120, 0x13F, 1), (0x140, 0x15D, 1)]);
        let site = |rva: u32| p.sites.iter().find(|s| s.rva == rva).copied().unwrap_or_else(|| panic!("{rva:#x}: {:#x?}", p.sites));
        assert_eq!(site(0x10C).patch, Patch::Anchored { anchor: 0x100 });
        assert_eq!(site(0x130).patch, Patch::Anchored { anchor: 0x120 });
        assert_eq!(site(0x150).patch, Patch::Trap);
        assert_eq!(p.short, [0, 2, 0, 1]);
        // lea r9; L: vmulps; S18; lea; sub; jne L (back in the helper); ret – past the loop
        let h = p.anchors[0].2 as usize;
        assert_eq!(&p.code[h..h + 7], &[0xC7, 0x04, 0x24, 0x1A, 0x01, 0x00, 0x40]);
        assert_eq!(&p.code[h + 15..h + 19], &[0xC5, 0xEC, 0x59, 0x00]);
        assert_eq!(&p.code[h + 38..h + 45], &[0x0F, 0x85, 0xE3, 0xFF, 0xFF, 0xFF, 0xC3]); // to h + 15

        // padding behind a function: a slot (after the ret, so nothing falls into it)
        let mut img = vec![0x90u8; 0x300];
        put(&mut img, 0x100, &[0xC5, 0xF8, 0x57, 0xC0]);
        put(&mut img, 0x104, &[0xC5, 0xFC, 0x11, 0x07]); // S8
        put(&mut img, 0x108, &[0xC3]);
        img[0x109..0x200].fill(0xCC);
        put(&mut img, 0x200, &[0xC3]);
        let p = plan(&img, 0x1_4000_0000, &[(0x100, 0x200)], &[(0x100, 0x109, 0), (0x200, 0x201, 0)]);
        assert_eq!(p.sites.iter().map(|s| (s.rva, s.patch)).collect::<Vec<_>>(), [(0x104, Patch::Slot { slot: 0x109 })]);
        let h = p.sites[0].helper as usize;
        // mov dword [rsp], lo32(store's end)
        assert_eq!(&p.code[h..h + 7], &[0xC7, 0x04, 0x24, 0x08, 0x01, 0x00, 0x40]);
        assert_eq!(p.short, [1, 0, 0, 0]);
    }
}

/// The helpers run against the instructions they stand for (`maskmov::exec`'s harness): a
/// made-up register file and memory, the instruction or its replacement, everything compared.
#[cfg(all(test, windows, target_arch = "x86_64"))]
mod exec {
    use super::*;
    use crate::maskmov::exec::{has_avx2, run, Code, Rng, State};
    use std::ffi::c_void;
    use windows_sys::Win32::System::Memory::{GetWriteWatch, VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// The instruction's bytes, the reverse of `decode` (two-byte VEX when `short` allows it).
    fn encode(kind: Kind, wide: bool, src: u8, mem: &Mem, imm: u8, short: bool) -> Vec<u8> {
        let (map, pp, op) = match kind {
            Kind::Ups => (1, 0, 0x11),
            Kind::Upd => (1, 1, 0x11),
            Kind::Dqu => (1, 2, 0x7F),
            Kind::Cvtps2ph => (3, 1, 0x1D),
        };
        let mut operand = Vec::new();
        let (x, b) = put_mem(&mut operand, src, mem, mem.disp);
        let r = src >> 3;
        let l = wide as u8;
        let mut c = if short && map == 1 && x == 0 && b == 0 {
            vec![0xC5, (1 - r) << 7 | 0x78 | l << 2 | pp, op]
        } else {
            vec![0xC4, (1 - r) << 7 | (1 - x) << 6 | (1 - b) << 5 | map, 0x78 | l << 2 | pp, op]
        };
        c.extend_from_slice(&operand);
        if kind == Kind::Cvtps2ph {
            c.push(imm);
        }
        c
    }

    /// Operand shapes: (base, index, scale, disp) – no RSP base (stack stores are left alone),
    /// no RIP; RBP / R13 bases need a displacement, R12 needs a SIB.
    fn shapes() -> Vec<(Option<u8>, Option<u8>, u8, i32)> {
        let mut v = Vec::new();
        for base in [0u8, 1, 2, 3, 5, 6, 7, 8, 9, 12, 13, 15] {
            for disp in [0i32, 0x10, -0x40, 0x7F, 0x80, -0x1000, 0x123] {
                v.push((Some(base), None, 0, disp));
            }
            v.push((Some(base), Some(if base == 9 { 10 } else { 9 }), 3, 0x20));
            v.push((Some(base), Some(if base == 12 { 11 } else { 12 }), 1, -0x18));
        }
        v.push((Some(1), Some(5), 2, 0x40)); // RBP as an index
        v
    }

    /// Memory for the stores: 64 KiB, the operand aimed at its middle.
    struct Buf(usize);
    impl Buf {
        unsafe fn new(flags: u32) -> Buf {
            let p = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE | MEM_COMMIT | flags, PAGE_READWRITE) as usize;
            assert!(p != 0);
            Buf(p)
        }
    }
    impl Drop for Buf {
        fn drop(&mut self) {
            unsafe { VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE) };
        }
    }

    /// Registers that make `mem` address `target` (the index register gets a small value).
    fn aim(s: &mut State, mem: &Mem, target: usize, rng: &mut Rng) {
        let mut at = target as i64 - mem.disp as i64;
        if let Some(i) = mem.index {
            let v = (rng.next() % 16) as i64;
            s.gpr[i as usize] = v as u64;
            at -= v << mem.scale;
        }
        if let Some(b) = mem.base {
            assert_ne!(mem.index, Some(b), "the shapes use different base and index registers");
            s.gpr[b as usize] = at as u64;
        }
    }

    /// The instruction and a replacement (`code` bytes laid out by `lay`) run on the same state
    /// and memory; both results must agree everywhere.
    unsafe fn compare(code: &mut Code, insn: &[u8], replacement: usize, state: &State, buf: &Buf, what: &str) {
        let mut original = insn.to_vec();
        original.push(0xC3);
        let o = code.put(&original);
        let mem = |seed: u64| {
            let mut r = Rng(seed);
            let m = std::slice::from_raw_parts_mut(buf.0 as *mut u8, 0x1_0000);
            r.fill(m);
        };
        mem(7);
        let a = run(o, state);
        let after_a = std::slice::from_raw_parts(buf.0 as *const u8, 0x1_0000).to_vec();
        mem(7);
        let b = run(replacement, state);
        let after_b = std::slice::from_raw_parts(buf.0 as *const u8, 0x1_0000).to_vec();
        assert_eq!(a, b, "registers / flags / stack differ: {what}, {insn:02x?}");
        assert!(after_a == after_b, "memory differs: {what}, {insn:02x?}");
    }

    /// Every store kind, every operand shape, sources 0–15: `call helper; nops; ret` does what
    /// the instruction does.
    #[test]
    fn a_helper_does_what_the_store_does() {
        if !has_avx2() {
            return;
        }
        unsafe {
            let mut code = Code::new();
            let buf = Buf::new(0);
            let mut rng = Rng(0x5EED_1234_ABCD_0001);
            let mut n = 0;
            for kind in Kind::ALL {
                for wide in [true, false] {
                    if !wide && kind != Kind::Cvtps2ph {
                        continue;
                    }
                    for (k, &(base, index, scale, disp)) in shapes().iter().enumerate() {
                        let src = (k % 16) as u8;
                        let mem = Mem { base, index, scale, disp, rip: false };
                        let imm = (k % 4) as u8;
                        for short in [true, false] {
                            let insn = encode(kind, wide, src, &mem, imm, short);
                            let s = decode(&insn).unwrap_or_else(|| panic!("{insn:02x?}"));
                            assert_eq!((s.kind, s.wide, s.src, s.mem, s.len as usize), (kind, wide, src, mem, insn.len()));
                            let mut h = Vec::new();
                            assert!(helper(&s, &insn, Around::default(), &mut h).is_some());
                            let site = code.next();
                            let mut r = call_site(site as u64, insn.len().max(5), (site + 32) as u64).unwrap();
                            r.push(0xC3);
                            r.resize(32, 0xCC);
                            r.extend_from_slice(&h);
                            let replacement = code.put(&r);
                            assert_eq!(replacement, site);
                            let mut state = rng.state(k % 2 == 0);
                            aim(&mut state, &mem, buf.0 + 0x8000 + (k % 48), &mut rng);
                            compare(&mut code, &insn, replacement, &state, &buf, kind.name());
                            n += 1;
                        }
                    }
                }
            }
            assert!(n > 400);
        }
    }

    /// The four-byte forms: through a padding slot (`jmp rel8`, a `call` in the slot, the helper
    /// sets its return to the store's end), merged with the instruction before or after, and by
    /// trap (`int3`, `loader`'s handler, the stub).
    #[test]
    fn four_byte_stores_by_slot_merge_and_trap() {
        if !has_avx2() {
            return;
        }
        unsafe {
            let mut code = Code::new();
            let buf = Buf::new(0);
            let mut rng = Rng(0x5EED_0000_0004);
            for (k, (rm, src)) in [(0u8, 0u8), (1, 3), (2, 7), (3, 9), (6, 12), (7, 15)].into_iter().enumerate() {
                let mem = Mem { base: Some(rm), index: None, scale: 0, disp: 0, rip: false };
                let insn = encode(Kind::Ups, true, src, &mem, 0, true);
                assert_eq!(insn.len(), 4, "{insn:02x?}");
                let s = decode(&insn).unwrap();
                let mut state = rng.state(k % 2 == 1);
                aim(&mut state, &mem, buf.0 + 0x8000 + k * 8, &mut rng);
                // slot: site: jmp rel8 → slot (16 bytes on): call helper; the helper returns to the site's end
                let site = code.next();
                let mut h = Vec::new();
                helper(&s, &insn, Around { ret_to: Some((site + 4) as u32), ..Default::default() }, &mut h).unwrap();
                assert_eq!((site + 4) >> 32, (site + 16 + 5) >> 32, "the test's code is in one 4 GiB");
                let mut r = short_jump(site as u64, (site + 16) as u64).unwrap().to_vec();
                r.push(0xC3); // the store's end: ret
                r.resize(16, 0xCC);
                r.extend_from_slice(&call_site((site + 16) as u64, 5, (site + 32) as u64).unwrap());
                r.resize(32, 0xCC);
                r.extend_from_slice(&h);
                assert_eq!(code.put(&r), site);
                compare(&mut code, &insn, site, &state, &buf, "slot");
                // merged with an instruction before (vxorps xmm0..) and one after (add rax, 0x40)
                for (before, after) in [(&[0xC5, 0xF8, 0x57, 0xC0][..], &[][..]), (&[][..], &[0x48, 0x83, 0xC0, 0x40][..])] {
                    let mut h = Vec::new();
                    helper(&s, &insn, Around { before, after, ..Default::default() }, &mut h).unwrap();
                    let site = code.next();
                    let len = before.len() + 4 + after.len();
                    let mut r = call_site(site as u64, len, (site + 32) as u64).unwrap();
                    r.push(0xC3);
                    r.resize(32, 0xCC);
                    r.extend_from_slice(&h);
                    assert_eq!(code.put(&r), site);
                    let mut whole = before.to_vec();
                    whole.extend_from_slice(&insn);
                    whole.extend_from_slice(after);
                    compare(&mut code, &whole, site, &state, &buf, "merge");
                }
                // trap: int3 ×4 at the site, the stub (the store, then a jump back to the end)
                let site = code.next();
                let mut stub = Vec::new();
                helper(&s, &insn, Around::default(), &mut stub).unwrap();
                stub.pop();
                stub.extend_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
                stub.extend_from_slice(&((site + 4) as u64).to_le_bytes());
                let mut r = vec![0xCC; 4];
                r.push(0xC3);
                r.resize(32, 0xCC);
                r.extend_from_slice(&stub);
                assert_eq!(code.put(&r), site);
                crate::loader::add_wide_store_traps_for_test(&[(site, site + 32)]);
                compare(&mut code, &insn, site, &state, &buf, "trap");
            }
        }
    }

    /// Anchored runs: `call` at the anchor, the helper doing the run with the return set past
    /// it – an anchor that is a store, an RSP-based load (displacement + 8), a run of two short
    /// stores with a moved instruction between them – each against the instructions themselves.
    #[test]
    fn anchored_runs_do_what_the_instructions_do() {
        if !has_avx2() {
            return;
        }
        unsafe {
            let mut code = Code::new();
            let buf = Buf::new(0);
            let mut rng = Rng(0x5EED_0000_0A0C);
            // (the run's bytes, the stores' offsets in it)
            let runs: [(&[u8], &[usize]); 3] = [
                (&[0xC5, 0xFC, 0x11, 0x43, 0x60, 0xC5, 0xFC, 0x11, 0x03], &[0, 5]),           // vmovups [rbx+0x60], ymm0; vmovups [rbx], ymm0
                (&[0xC5, 0xFC, 0x10, 0x44, 0x24, 0x20, 0xC5, 0xFC, 0x11, 0x06], &[6]),        // vmovups ymm0, [rsp+0x20]; vmovups [rsi], ymm0
                (&[0x48, 0x8B, 0x44, 0x24, 0x28, 0xC5, 0xFC, 0x11, 0x07, 0x48, 0x89, 0xC1, 0xC5, 0xF4, 0x11, 0x00][..], &[5, 12]), // mov rax, [rsp+0x28]; S; mov rcx, rax; vmovups [rax], ymm1? (vvvv) – see below
            ];
            for (n, (run, stores)) in runs.iter().enumerate() {
                // the third run's last store must be a real one: vmovups [rax], ymm1 is C5 FC 11 08
                let mut run = run.to_vec();
                if n == 2 {
                    run.truncate(12);
                    run.extend_from_slice(&[0xC5, 0xFC, 0x11, 0x08]);
                }
                let mut state = rng.state(n % 2 == 0);
                for r in [0usize, 1, 3, 6, 7] {
                    state.gpr[r] = (buf.0 + 0x4000 + r * 0x200) as u64;
                }
                // what the RSP loads read: an address in the buffer at [rsp + 0x28] (stack[0x10])
                state.stack[0x10..0x18].copy_from_slice(&((buf.0 + 0x9000) as u64).to_le_bytes());
                // the helper: return past the run, then each instruction (stores in halves, the rest relocated)
                let site = code.next();
                let end = site + run.len();
                let mut h = vec![0xC7, 0x04, 0x24];
                h.extend_from_slice(&(end as u32).to_le_bytes());
                let mut k = 0;
                while k < run.len() {
                    let ki = insn_info(&run[k..]).unwrap();
                    if stores.contains(&k) {
                        let s = decode(&run[k..]).unwrap();
                        let mut part = Vec::new();
                        helper(&s, &run[k..], Around::default(), &mut part).unwrap();
                        part.pop();
                        h.extend_from_slice(&part);
                    } else {
                        let (b, fix) = relocate(&run[k..], &ki, (site + k) as u64, 8).unwrap();
                        assert!(fix.is_none());
                        h.extend_from_slice(&b);
                    }
                    k += ki.len as usize;
                }
                h.push(0xC3);
                assert_eq!(end >> 32, (site + 5) >> 32);
                let first = insn_len(&run).unwrap();
                let mut r = call_site(site as u64, first, (site + 64) as u64).unwrap();
                r.extend_from_slice(&run[first..]); // the rest of the run's bytes stay as they were
                r.push(0xC3); // past the run: ret
                r.resize(64, 0xCC);
                r.extend_from_slice(&h);
                assert_eq!(code.put(&r), site);
                compare(&mut code, &run, site, &state, &buf, "anchored run");
            }
        }
    }

    /// `plan` on an image of `bytes` at `img` (code at 0x100 on, `funcs` its functions), applied
    /// as the loader does it: the helpers at `pool`, RIP-relative operands fixed, the patches,
    /// the traps known to the handler.
    unsafe fn apply(bytes: &[u8], img: usize, pool: usize, funcs: &[(u32, u32, u8)]) -> Plan {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), img as *mut u8, bytes.len());
        let p = plan(bytes, img as u64, &[(0x100, (bytes.len() - 0x100) as u32)], funcs);
        std::ptr::copy_nonoverlapping(p.code.as_ptr(), pool as *mut u8, p.code.len());
        for &(d, end, target) in &p.fixups {
            let rel = i32::try_from(target as i64 - (pool as i64 + end as i64)).unwrap();
            ((pool + d as usize) as *mut [u8; 4]).write_unaligned(rel.to_le_bytes());
        }
        let write = |at: usize, b: &[u8]| std::ptr::copy_nonoverlapping(b.as_ptr(), at as *mut u8, b.len());
        let mut traps = Vec::new();
        for s in &p.sites {
            let helper = (pool + s.helper as usize) as u64;
            let site = img + s.rva as usize;
            match s.patch {
                Patch::Call { start, len } => write(img + start as usize, &call_site((img + start as usize) as u64, len as usize, helper).unwrap()),
                Patch::Slot { slot } => {
                    write(img + slot as usize, &call_site((img + slot as usize) as u64, 5, helper).unwrap());
                    write(site, &short_jump(site as u64, (img + slot as usize) as u64).unwrap());
                }
                Patch::Trap | Patch::Anchored { .. } => {
                    write(site, &[0xCC; 4]);
                    traps.push((site, helper as usize));
                }
            }
        }
        for &(start, len, h) in &p.anchors {
            write(img + start as usize, &call_site((img + start as usize) as u64, len as usize, (pool + h as usize) as u64).unwrap());
        }
        crate::loader::add_wide_store_traps_for_test(&traps);
        p
    }

    /// Runs with conditional jumps, planned and applied as for a title: a call over `test` +
    /// `je` to the run's end, over `test` + `jne` out of the run (its own return), a copy of
    /// RSP moved; each way through, against the title's instructions – and a branch into a run
    /// that lands on its store, which traps to the stub.
    #[test]
    fn runs_with_conditional_jumps_do_what_the_instructions_do() {
        if !has_avx2() {
            return;
        }
        unsafe {
            use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE;
            let region = VirtualAlloc(std::ptr::null(), 0x2_0000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize;
            assert!(region != 0);
            let (img, pool) = (region, region + 0x1_0000);
            // (RVA, the title's bytes – a function each, with a handler: not every branch known)
            let cases: [(u32, &[u8]); 3] = [
                (0x100, &[0x48, 0x85, 0xC9, 0x74, 0x04, 0xC5, 0xFC, 0x11, 0x00, 0xC3]), // test rcx, rcx; je end; vmovups [rax], ymm0; end: ret
                (0x140, &[0x48, 0x85, 0xC9, 0x75, 0x05, 0xC5, 0xFC, 0x11, 0x06, 0xC3, 0x48, 0xFF, 0xC0, 0xC3]), // test rcx, rcx; jne out; vmovups [rsi], ymm0; ret; out: inc rax; ret
                (0x180, &[0x48, 0x8B, 0x87, 0x00, 0x01, 0x00, 0x00, 0x48, 0x89, 0xE2, 0xC5, 0xFC, 0x11, 0x07, 0xC3]), // mov rax, [rdi + 0x100]; mov rdx, rsp; vmovups [rdi], ymm0; ret
            ];
            let mut bytes = vec![0x90u8; 0x1C0]; // (no padding: no slots)
            for (rva, c) in cases {
                bytes[rva as usize..rva as usize + c.len()].copy_from_slice(c);
            }
            let funcs: Vec<(u32, u32, u8)> = cases.iter().map(|&(rva, c)| (rva, rva + c.len() as u32, 1)).collect();
            let p = apply(&bytes, img, pool, &funcs);
            assert_eq!(p.sites.iter().map(|s| s.patch).collect::<Vec<_>>(), [Patch::Anchored { anchor: 0x100 }, Patch::Anchored { anchor: 0x140 }, Patch::Anchored { anchor: 0x180 }]);
            let mut code = Code::new();
            let buf = Buf::new(0);
            let mut rng = Rng(0x5EED_0000_0CC0);
            for (n, (rva, c)) in cases.iter().enumerate() {
                for taken in [false, true] {
                    let mut state = rng.state(taken);
                    for r in [0usize, 6, 7] {
                        state.gpr[r] = (buf.0 + 0x4000 + r * 0x400) as u64;
                    }
                    state.gpr[1] = taken as u64; // rcx: the jumps' condition
                    compare(&mut code, &c[..c.len() - 1], img + *rva as usize, &state, &buf, &format!("run {n}, rcx {}", taken as u8));
                }
            }
            // a branch into the first run, to its store: the trap, the stub, back to the end
            let mut state = rng.state(false);
            state.gpr[0] = (buf.0 + 0x4100) as u64;
            compare(&mut code, &[0xC5, 0xFC, 0x11, 0x00], img + 0x105, &state, &buf, "into the run");
            VirtualFree(region as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A store that joins a merge's run (a swap through the stack), and loops run whole in a
    /// helper (the loop's head inside the run), planned and applied as for a title, against
    /// the title's instructions.
    #[test]
    fn joined_runs_and_loops_do_what_the_instructions_do() {
        if !has_avx2() {
            return;
        }
        unsafe {
            use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE;
            let region = VirtualAlloc(std::ptr::null(), 0x2_0000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize;
            assert!(region != 0);
            let (img, pool) = (region, region + 0x1_0000);
            // (RVA, the title's bytes, flags: 0 every branch known, 1 a handler)
            let cases: [(u32, &[u8], u8); 3] = [
                (
                    0x100,
                    &[
                        0xC5, 0xFC, 0x10, 0x02, // vmovups ymm0, [rdx]
                        0xC5, 0xFC, 0x10, 0x17, // vmovups ymm2, [rdi]
                        0xC5, 0xFC, 0x11, 0x44, 0x24, 0x20, // vmovups [rsp + 0x20], ymm0
                        0xC5, 0xFC, 0x11, 0x12, // vmovups [rdx], ymm2
                        0xC5, 0xFC, 0x10, 0x4C, 0x24, 0x20, // vmovups ymm1, [rsp + 0x20]
                        0xC5, 0xFC, 0x11, 0x0F, // vmovups [rdi], ymm1
                        0xC3,
                    ],
                    0,
                ),
                (
                    0x140,
                    &[
                        0x4C, 0x8D, 0x0C, 0xCD, 0, 0, 0, 0, // lea r9, [rcx*8]
                        0xC5, 0xEC, 0x59, 0x00, // L: vmulps ymm0, ymm2, [rax]
                        0xC5, 0xFC, 0x11, 0x00, // vmovups [rax], ymm0
                        0x48, 0x8D, 0x40, 0x20, // lea rax, [rax + 0x20]
                        0x48, 0x83, 0xE9, 0x01, // sub rcx, 1
                        0x75, 0xEE, // jne L
                        0xC3,
                    ],
                    1,
                ),
                (
                    0x180,
                    &[
                        0x4A, 0x8D, 0x0C, 0x85, 0x1F, 0, 0, 0, // lea rcx, [r8*4 + 0x1f]
                        0x48, 0xC1, 0xE9, 0x05, // shr rcx, 5
                        0xC5, 0xF8, 0x57, 0xC0, // vxorps xmm0, xmm0, xmm0
                        0xC5, 0xFC, 0x11, 0x00, // M: vmovups [rax], ymm0
                        0x48, 0x8D, 0x40, 0x20, // lea rax, [rax + 0x20]
                        0x48, 0x83, 0xE9, 0x01, // sub rcx, 1
                        0x75, 0xF2, // jne M
                        0xC3,
                    ],
                    1,
                ),
            ];
            let mut bytes = vec![0x90u8; 0x1C0]; // (no padding: no slots)
            for (rva, c, _) in cases {
                bytes[rva as usize..rva as usize + c.len()].copy_from_slice(c);
            }
            let funcs: Vec<(u32, u32, u8)> = cases.iter().map(|&(rva, c, f)| (rva, rva + c.len() as u32, f)).collect();
            let p = apply(&bytes, img, pool, &funcs);
            assert_eq!(
                p.sites.iter().map(|s| (s.rva, s.patch)).collect::<Vec<_>>(),
                [
                    (0x10E, Patch::Call { start: 0x10E, len: 10 }),
                    (0x118, Patch::Anchored { anchor: 0x10E }),
                    (0x14C, Patch::Anchored { anchor: 0x140 }),
                    (0x190, Patch::Anchored { anchor: 0x180 }),
                ]
            );
            let mut code = Code::new();
            let buf = Buf::new(0);
            let mut rng = Rng(0x5EED_0000_100B);
            for (n, (rva, c, _)) in cases.iter().enumerate() {
                for round in 0..3u64 {
                    let mut state = rng.state(round == 1);
                    state.gpr[0] = (buf.0 + 0x4000) as u64; // rax
                    state.gpr[2] = (buf.0 + 0x7000) as u64; // rdx
                    state.gpr[7] = (buf.0 + 0x7400) as u64; // rdi
                    state.gpr[1] = 1 + round * 3; // rcx: the second loop's count
                    state.gpr[8] = 1 + round * 20; // r8: the third's (r8 * 4 + 31) / 32
                    compare(&mut code, &c[..c.len() - 1], img + *rva as usize, &state, &buf, &format!("case {n}, round {round}"));
                }
            }
            VirtualFree(region as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// The case Rosetta cannot resume: a 32-byte store whose first half lands on a written page
    /// and whose second half reaches a write-watched page that is still clean. The helper's
    /// two halves fault and resume (this would never return with the instruction itself); both
    /// pages are reported written; the bytes are the instruction's. Also VCVTPS2PH, which
    /// Rosetta cannot resume wherever it faults.
    #[test]
    fn a_helper_resumes_across_a_clean_write_watched_page() {
        if !has_avx2() {
            return;
        }
        unsafe {
            let mut code = Code::new();
            let mut rng = Rng(0x5EED_0000_0777);
            for (insn, offset) in [
                (encode(Kind::Ups, true, 1, &Mem { base: Some(7), index: None, scale: 0, disp: 0, rip: false }, 0, true), 0x1000 - 16),
                (encode(Kind::Dqu, true, 9, &Mem { base: Some(1), index: Some(9), scale: 0, disp: -0xC0, rip: false }, 0, false), 0x1000 - 20),
                (encode(Kind::Cvtps2ph, true, 3, &Mem { base: Some(15), index: None, scale: 0, disp: 0x20, rip: false }, 3, false), 0x1000 + 0x40),
                (encode(Kind::Cvtps2ph, false, 14, &Mem { base: Some(2), index: None, scale: 0, disp: 0, rip: false }, 0, false), 0x1000 - 4),
            ] {
                let buf = Buf::new(MEM_WRITE_WATCH);
                std::ptr::write_volatile(buf.0 as *mut u8, 1); // page 0 written; page 1 still clean
                let s = decode(&insn).unwrap();
                let mut h = Vec::new();
                helper(&s, &insn, Around::default(), &mut h).unwrap();
                let site = code.next();
                let mut r = call_site(site as u64, insn.len().max(5), (site + 32) as u64).unwrap();
                r.push(0xC3);
                r.resize(32, 0xCC);
                r.extend_from_slice(&h);
                code.put(&r);
                let mut state = rng.state(false);
                aim(&mut state, &s.mem, buf.0 + offset, &mut rng);
                let after = run(site, &state);
                assert_eq!(after.gpr, state.gpr);
                // what was stored: the instruction run on an ordinary buffer
                let plain = Buf::new(0);
                let mut st2 = state.clone();
                aim(&mut st2, &s.mem, plain.0 + offset, &mut rng);
                let mut o = insn.clone();
                o.push(0xC3);
                let _ = run(code.put(&o), &st2);
                let n = if s.kind == Kind::Cvtps2ph { if s.wide { 16 } else { 8 } } else { 32 };
                let got = std::slice::from_raw_parts((buf.0 + offset) as *const u8, n);
                let want = std::slice::from_raw_parts((plain.0 + offset) as *const u8, n);
                assert_eq!(got, want, "{insn:02x?}");
                let mut pages = [std::ptr::null_mut(); 16];
                let (mut count, mut grain) = (16usize, 0u32);
                assert_eq!(GetWriteWatch(0, buf.0 as *const c_void, 0x1_0000, pages.as_mut_ptr(), &mut count, &mut grain), 0);
                assert!(pages[..count].iter().any(|&p| p as usize == buf.0 + 0x1000), "{insn:02x?}: page 1 written");
            }
        }
    }
}
