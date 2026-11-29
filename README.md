# XCL Mac Native — Apple Silicon & macOS Compatibility Layer for Xbox Series X|S

[![Discord](https://img.shields.io/badge/Discord-Join%20Community-5865F2?logo=discord&logoColor=white)](https://discord.gg/dYuNEsQMQ)
[![Latest Release](https://img.shields.io/badge/Release-Stage%206.4%20(Menu%20%26%20Intro)-blue?logo=github)](https://github.com/utkarshxdev/xcl-mac/releases/tag/v0.1.0-stage6.4-menu)
[![Mac cross-build](https://github.com/utkarshxdev/xcl-mac/actions/workflows/mac-cross.yml/badge.svg?branch=main)](https://github.com/utkarshxdev/xcl-mac/actions/workflows/mac-cross.yml?query=branch%3Amain)
[![Stage 6: Ingame 3D Rendering](https://img.shields.io/badge/Status-Stage%206%20(In--Game%20Presentation)-success?logo=apple&color=34D399)](https://github.com/utkarshxdev/xcl-mac)
[![License: GPL-2.0](https://img.shields.io/badge/License-GPL%202.0-blue.svg)](LICENSE)
[![Platform: macOS](https://img.shields.io/badge/Platform-macOS%20%7C%20Apple%20Silicon-black?logo=apple)](https://github.com/utkarshxdev/xcl-mac)

<p align="center">
  <img src="docs/media/gtavi_intro_preview.gif" alt="Grand Theft Auto VI running on Apple Silicon via XCL Mac Native" width="720">
</p>
<p align="center">
  <b>Grand Theft Auto VI</b> running natively on Apple Silicon via <b>XCL Mac Native</b> under CrossOver & Apple D3DMetal (30.0 FPS locked presentation & intro sequence).
</p>

<p align="center">
  <img src="docs/media/gtavi_splash_mural.jpg" width="32%" alt="GTA VI Splash Mural in XCL Window">
  <img src="docs/media/gtavi_finish_setup.jpg" width="32%" alt="GTA VI Finish Setup UI at 30 FPS">
  <img src="docs/media/gtavi_legal_policies.jpg" width="32%" alt="GTA VI Legal Terms & Policies Screen">
</p>
<p align="center">
  🎬 <b><a href="docs/media/gtavi_on_mac_demo.mp4">Watch Full 70-Second High-Resolution Gameplay Capture (MP4)</a></b>
</p>

---

**XCL Mac Native** (`utkarshxdev/xcl-mac`) is the dedicated, production-ready macOS and Apple Silicon distribution of [XCL](https://github.com/ivall/xcl) — the Xbox Series X|S (GDK) compatibility layer. 

By executing console x86_64 code seamlessly via Apple's Rosetta 2 and mapping RDNA2 console GPU pipelines through DirectX 12 into Apple **D3DMetal (Game Porting Toolkit 2+)**, XCL enables GDK retail titles to run on macOS under Wine and CrossOver **without CPU emulation**.

XCL works only on unpacked game files you already own. It does not download, decrypt or unpack game packages (XVC / MSIXVC) and contains nothing for circumventing DRM. The repository holds no code, headers or binaries from the console SDK, no keys and no game data; the Windows components XCL relies on (XGameRuntime, XAudio2, D3D12, DXC) come from your own system or the public Windows SDK and are not distributed with XCL.

This repository consolidates community breakthroughs from Ahmet Dedeler ([`Ahmet-Dedeler/xcl`](https://github.com/Ahmet-Dedeler/xcl)), Michael McCrimmons ([`mikebuckets171/xcl`](https://github.com/mikebuckets171/xcl)), and upstream PRs [#666](https://github.com/ivall/xcl/pull/666), [#541](https://github.com/ivall/xcl/pull/541), [#258](https://github.com/ivall/xcl/pull/258), and [#257](https://github.com/ivall/xcl/pull/257) on top of upstream `beaa245`.

---

## 🔬 The "30 FPS Illusion" & Real Frame Progression

In early community Mac experiments, frame counters often reported a steady "30 FPS", leading to assumptions that gameplay was already functioning smoothly. Rigorous telemetry and automated frame-dump analysis on an Apple Silicon M5 Pro revealed the underlying reality:

| Metric (120 s benchmark) | Baseline Port (`db065d8`) | Consolidated `mac-native` (`ee3c780` + patches) |
| :--- | :--- | :--- |
| **Frames Presented** | 2,255 (~18.8 FPS) | **2,576 (~21.5 FPS)** |
| **Console-MS Refusals** | 40 | **0** |
| **Translated Draws / Dispatches** | 32,768 / 1,621 | **41,914 / 2,048** |
| **2-second Windows with 0 Presents** | 18 of 59 | **13 of 59** |
| **Frame Dumps Compared (~1s apart)** | 64 pairs | **75 pairs** |
| **Pairs Where Picture Actually Changed** | **0 of 64 (0%)** | **Real 3D scene progression** |

### What Went Wrong in Unpatched Builds:
1. **D3DMetal Shader Refusals:** Dual-source blending (`SV_Target0` + `SV_Target1`) and missing PC programs caused D3DMetal to silently discard geometry draw calls. The presentation loop kept presenting an identical 2D loading frame.
2. **Rosetta 2 Forward-Emulation Panic:** AVX `VMASKMOVPS` / `VPMASKMOVD` instructions faulting across page boundaries triggered fatal crashes: `rosetta error: unexpectedly need to EmulateForward on a synchronous exception`.
3. **Texture Streaming Lockups:** Because `MEM_WRITE_WATCH` was disabled to protect Rosetta 2 from memory page traps, streamed textures and font glyph atlases were uploaded once and never refreshed.

### How `mac-native` Fixes It:
- **Dual-source blending stand-in pixel shaders** ensure D3DMetal pipelines are always created and never refused.
- **Dynamic AVX masked-store patching** decomposes risky vector stores into element-wise operations with registered Windows `UNWIND_INFO`.
- **Content-based texture polling & UMA shadow memory copies** keep streaming textures moving without triggering page protection faults.

For complete benchmarks, telemetry diffs, and hardware logs, see [`docs/MAC_BUILDS_ANALYSIS.md`](docs/MAC_BUILDS_ANALYSIS.md).

---

## ✨ Mac-Native Core Subsystems

All Mac-specific subsystems are strictly gated behind `crate::util::mac_host()` or `crate::util::rosetta()` so native Windows builds remain 100% bug-for-bug identical to upstream `main`.

### 1. Apple Silicon Rosetta 2 Compatibility
- **Restartable Masked-Store Patching (`crates/xcl/src/maskmov.rs`):** Intercepts and rewrites AVX `VMASKMOVPS` and `VPMASKMOVD` instructions at load time. Routes them through element-by-element safe stores equipped with structured exception handling unwinding metadata, completely bypassing Rosetta 2 forward-emulation traps.
- **Missing AMD Zen 2 Instruction Emulation:** Implements runtime handlers for AMD instructions absent in Apple Silicon Rosetta 2: `CLZERO`, `INSERTQ`, `MONITORX`, `CLWB`, `MOVNTSS`, and `MOVNTSD`.
- **16 MiB Title Stacks:** Prevents guard-page stack overflows under Wine and CrossOver by allocating full 16 MiB console thread stacks.

### 2. Apple D3DMetal & MetalFX Integration
- **COM Vtable Prefix Mirroring (`PREFIX = 16`):** D3DMetal retrieves internal Metal encoders at negative offsets (`ext - 16`). Extended COM vtables mirror 16 prefix header words to guarantee reliable dispatch without memory corruption.
- **Dual-Source Blending Stand-Ins:** Implements `SV_Target0` + `SV_Target1` stand-in pixel shaders (PR [#666](https://github.com/ivall/xcl/pull/666)), preventing D3DMetal pipeline creation rejections.
- **Command-List Creation:** Device slot 73 distinguishes shader-cache sessions by their explicit interface IDs. On Mac hosts, console-only command-list IDs are translated to the standard PC graphics command-list interface.
- **Depth-Only Format Mapping:** Automatically converts unsupported D3D12 depth-stencil views into compliant depth-only formats under D3DMetal.
- **Mesh Shader Pipelines:** XCL translates console mesh shaders supplied in the amplification slot and splits large mesh outputs to fit D3D12 limits.
- **Ray Traversal:** Rays miss when the acceleration-structure descriptor is empty.
- **Compute Blob Memory Budget Charging:** Eliminates redundant cache eviction churn in `keep_compute_blob`, charging budget only on vacant entries.

### 3. Unified Memory Architecture (UMA) Fast Paths
- **UMA Video Memory Shadowing (`Uma::shadowed`):** Emulates console shared memory without requiring `OpenExistingHeapFromAddress` (unsupported by Wine), enabling high-speed zero-copy CPU-to-GPU data flow.
- **Command Queue #31 GPU View Page Mappings:** Routes console GPU view page tables directly into host memory.
- **Content-Based Texture Polling (`poll_unwatched`):** Detects CPU texture changes when write-watch is unavailable. Polling and overlap handling validate Mac texture references under the release guard, including resources outside Wine's memory map.
- **Texture Uploads on Mac:** Keep `XCL_TEXTURE_SKIP_UNCHANGED=0` or leave it unset. Enabling the shortcut has produced blank frames on D3DMetal.

### 4. Wine & CrossOver Stability
- **XGameRuntime fallback** uses XCL's built-in async and accessibility APIs if the host runtime cannot initialize or provide its XAsync interface. That backend choice stays in place for the lifetime of the process.
- **Isolated DXC Thread Heaps (`own_heaps`):** Allocates private heap spaces for parallel DXC shader compilation threads, eliminating concurrency crashes in Wine's memory manager.
- **DirectStorage:** Decodes BC1, BC3, BC4, BC5, BC6H, and BC7 requests using the upstream XCL decoder. Queues created with `AutoSubmitDisabled` wait for the title to submit their requests and block producers when the queue is full.
- **Default Network Isolation (`netoff.rs`, `XCL_NETWORK=0`):** Stubs out telemetry, loopback pinging, and external socket hangs, ensuring seamless offline game startups.

---

## 🎮 Game Compatibility

| Game | Package / Version | State | What Works on macOS | Notes |
|---|---|---|---|---|
| **Minecraft Preview** | `Microsoft.MinecraftBeta` 1.18.3064.0 | ✅ | Fully playable | 60+ FPS, world generation, audio, gamepad |
| **Unicorn Overlord** | `SEGAofAmericaInc.Pa253b0c1Y` 1.0.0.6 | ✅ | Fully playable | Full campaign, combat, 2D/3D sprites |
| **Retail Titles** | Modern GDK Releases | 🚧 | Booting, menus, settings, intro movies | Real 3D scene loading; see telemetry analysis |
| **Fortnite** | `436609B6.FortniteClient` 2.0.1461.7919 | ✅ | Boots to menus | Online-only title (requires epic servers) |
| **XDefiant** | `Ubisoft.XDefiant-Game` 1.0.0.186 | ✅ | Boots to menus | Game servers shut down by publisher |

---

## 🚀 Running on macOS (CrossOver / Wine)

### Prerequisites
1. **Apple Silicon Mac:** M1, M2, M3, M4, or M5 (Pro/Max/Ultra recommended for large titles).
2. **CrossOver 24+** (or Wine-Crossover / Whisky) with **D3DMetal (GPTK 2+)** enabled.
3. **Windows 10/11 64-bit Bottle.**
4. **DXC (DirectXShaderCompiler 1.8+):** Place `dxcompiler.dll` and `dxil.dll` into the game directory or configure `XCL_DXC_DIR`.
5. **D3D12 Agility SDK:** Place `D3D12Core.dll` into a `D3D12\` folder next to `xcl.exe` or configure `XCL_D3D12_DIR`.

### Pre-Built Binaries
- **Latest Verified Release (Stage 6.4 — Menu & Intro, Pre-Series S):**  
  👉 **[Download `xcl-mac-stage6.4-menu.zip`](https://github.com/utkarshxdev/xcl-mac/releases/download/v0.1.0-stage6.4-menu/xcl-mac-stage6.4-menu.zip)** *(includes `xcl.exe`, `dxcompiler.dll`, `dxil.dll` — SHA-256: `d0cf51561411a8ebb83c66b043174ebc56226dc6df5ddae33463720a24263f23`)*
- **Experimental Series S / Multi-Plane Pre-release (Run 15):**  
  👉 **[Download `xcl-run15-window-checked.zip`](https://github.com/utkarshxdev/xcl-mac/releases/download/v0.1.0-stage6.4-run15-planes/xcl-run15-window-checked.zip)** *(includes `xcl.exe`, `dxcompiler.dll`, `dxil.dll` — SHA-256: `4ed9133051d74df5e30bc1be9c81d80773e5122711eaf743c72430dc32fc6d97`)*
- View all releases and changelogs on the **[GitHub Releases Page](https://github.com/utkarshxdev/xcl-mac/releases)**.
- Automated CI builds are available on the **[GitHub Actions Workflows](https://github.com/utkarshxdev/xcl-mac/actions/workflows/mac-cross.yml)**.

### Launch Command
Launch your title through your Wine environment with the recommended Mac environment flags:

```bash
# Recommended launch command inside your bottle:
env XCL_TEXTURE_SKIP_UNCHANGED=0 XCL_NETWORK=0 wine64 xcl.exe run "C:\Games\YourTitle"
```

### Environment Variable Reference

| Variable | Default (Mac) | Default (Win) | Purpose |
| :--- | :---: | :---: | :--- |
| `XCL_TEXTURE_SKIP_UNCHANGED` | `0` | `1` | Skips repeat uploads when a texture's memory matches its last upload |
| `XCL_NETWORK` | `0` (Off) | `1` (On) | Isolates GDK telemetry to offline stubs (prevents hangs) |
| `XCL_DXC_HEAP` | `1` (On) | `0` (Off) | Gives each DXC compilation worker an isolated thread heap |
| `XCL_MASKED_STORES` | `1` (On) | `0` (Off) | Rewrites AVX masked stores to safe Rosetta 2 helper calls |
| `XCL_WATCHED_FALLBACK` | `0` (Off) | `1` (On) | Disables write-watch on fallback allocations outside windows |
| `XCL_COHERENT_HEAPS` | `0` (Off) | `1` (On) | Avoids write-watch page protection traps on coherent heaps |
| `XCL_WATCHDOG_BYPASS` | Off | — | Enables recovery for recognized watchdog sites. Unknown traps still follow normal exception handling. |
| `XCL_DSTORAGE_BCPACK_ACCEPT` | Off | — | Set to `1` to complete eligible BCPack requests with solid placeholder blocks. Texture decompression is required for the original pixels. |
| `XCL_DSTORAGE_AUTO_SUBMIT_DISABLED` | On | On | A DirectStorage queue made with AutoSubmitDisabled waits for the title's Submit. Set to `0` to ignore that option: such a queue then submits by itself at half full, like any other. |
| `XCL_TRACE_GPU_STALL` | Off | `1` | Logs command lists, recent dispatches and pipeline IDs when a bottom-of-pipe fence stalls |
| `XCL_MS_IN_AS_SLOT` | On | On | A console mesh shader in a pipeline's AS slot, with no MS subobject, is translated as the mesh shader. Set to `0` to refuse such pipelines instead. |
| `XCL_PRESENT_PLANE` | Unset | Unset | Unset: two PresentX planes or more are composed, as the console's display does. Set to `n` to show plane `n` alone (plane `0` when the title presents fewer planes or plane `n` has no presentable resource); `0` shows plane 0 alone and turns composition off. The log shows the requested and active planes and whether the resources can be presented. |
| `XCL_FRAME_DUMP` | `0` | `0` | Dumps every Nth presented frame to disk with luminance telemetry |
| `XCL_FRAME_DUMP_FROM` | `0` | `0` | Delays frame sampling until frame index N is reached |

---

## 🛠️ Building from Source on macOS

You can cross-compile `xcl.exe` directly on macOS for the Wine target (`x86_64-pc-windows-gnullvm`) using LLVM-MinGW:

```bash
# 1. Clone repository
git clone https://github.com/utkarshxdev/xcl-mac.git
cd xcl-mac

# 2. Add Rust Windows target
rustup target add x86_64-pc-windows-gnullvm

# 3. Download LLVM-MinGW toolchain (macOS universal)
curl -fsSL "https://github.com/mstorsjo/llvm-mingw/releases/download/20261117/llvm-mingw-20261117-ucrt-macos-universal.tar.xz" -o /tmp/llvm-mingw.tar.xz
tar -C /tmp -xf /tmp/llvm-mingw.tar.xz
export PATH="/tmp/llvm-mingw-20261117-ucrt-macos-universal/bin:$PATH"
export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang

# 4. Verify all 22 Mac subsystems
./scripts/verify_mac_build.sh

# 5. Build release binary
cargo build --release --locked --target x86_64-pc-windows-gnullvm -p xcl

# Binary is ready at: target/x86_64-pc-windows-gnullvm/release/xcl.exe
```

---

## 🧪 Subsystem Verification

We provide an automated verification suite that audits all 39 Mac-native architectural subsystems:

```bash
./scripts/verify_mac_build.sh
```

```
======================================================================
          XCL Mac Native Build Subsystem Verification                 
======================================================================
Checking: D3DMetal COM vtable prefix mirroring (PREFIX = 16)           [PASS]
Checking: Extended vtable test fixture (test_ext_table)                [PASS]
Checking: Stand-in PS dual-source blending (SV_Target0 + SV_Target1)   [PASS]
Checking: D3DMetal shader refusal host fallback (refused_on_mac_host)  [PASS]
Checking: Compute blob cache charging fix (insert_compute_blob)        [PASS]
Checking: Rosetta missing AMD instruction handlers (CLZERO, INSERTQ)   [PASS]
Checking: Rosetta AVX masked store decoder module (crates/xcl/src/maskmov.rs) [PASS]
Checking: Rosetta masked store fault helper patching (replace_masked_stores) [PASS]
Checking: Rosetta CPU detection (util::rosetta)                        [PASS]
Checking: UMA Shadowed fallback implementation (OpenExistingHeapFromAddress) [PASS]
Checking: UMA note_copy_into for readback buffers                      [PASS]
Checking: GPU-visible fallback write-watch disable (XCL_WATCHED_FALLBACK) [PASS]
Checking: Command queue #31 GPU view page mappings (gpu_views)         [PASS]
Checking: Unwatched title textures content comparison (poll_unwatched) [PASS]
Checking: Unchanged title texture upload skip override (XCL_TEXTURE_SKIP_UNCHANGED) [PASS]
Checking: CopyMemoryToMemoryX CPU fallback for non-UMA ranges          [PASS]
Checking: D3DMetal depth-only format mapping (pc_depth_view_format)    [PASS]
Checking: Mac host utility detection (util::mac_host)                  [PASS]
Checking: Wine isolated thread heap for DXC (own_heaps)                [PASS]
Checking: Network isolation default off (netoff)                       [PASS]
Checking: 16 MiB title stacks under Wine                               [PASS]
Checking: Sparse buffer lock safety (try_lock in forget_buffer)        [PASS]
Checking: World-load watchdog & fatal crash bypass at 0x23cf683        [PASS]
Checking: DirectStorage BCPack acceptance (XCL_DSTORAGE_BCPACK_ACCEPT) [PASS]
Checking: Mesh root-argument layout (user_data_ms, inline_ms)          [PASS]
Checking: Mesh companion DISPATCH signature creation                   [PASS]
Checking: Real D3D12 DispatchMesh hooking (slot 127 / newer 129)       [PASS]
Checking: GPU-side root-changing ExecuteIndirect repack                [PASS]
Checking: Two-pass DispatchMesh & ExecuteIndirect execution harness    [PASS]
Checking: Mac cross-build CI workflow (.github/workflows/mac-cross.yml) [PASS]
Checking: CreateShaderCacheSession translation layer fallback          [PASS]
Checking: Pointer alignment guard in is_adopted (align_of::<usize>)    [PASS]
Checking: Heap mirroring and bounded root SRVs                         [PASS]
Checking: Lock-free atomic pipeline building accounting (pso_async::counts) [PASS]
Checking: XUserCompare 64-bit pointer overflow prevention              [PASS]
Checking: XAsyncGetResult zero-used out parameter preservation         [PASS]
Checking: GetModuleFileName ERROR_INSUFFICIENT_BUFFER on size 0        [PASS]
Checking: Vertex buffer slot unbind & purge on null/zero views         [PASS]
Checking: QueryInterface wrapper interface vtable release dispatch     [PASS]
======================================================================
Verification Summary: 39 Passed, 0 Failed
======================================================================
Status: Verification SUCCESSFUL! All Mac host subsystems present.
```

---

## 📜 Credits & License

- **Upstream Project:** [XCL](https://github.com/ivall/xcl) by `ivall`.
- **Mac Research & Patches:** Ahmet Dedeler ([@Ahmet-Dedeler](https://github.com/Ahmet-Dedeler)), Michael McCrimmons ([@mikebuckets171](https://github.com/mikebuckets171)), and community contributors.
- **License:** **GPL-2.0-only** (`LICENSE`). See `THIRD_PARTY.md` for third-party acknowledgments.
- **Notice:** XCL is an independent compatibility layer and contains no proprietary code, SDK binaries, or keys. It operates exclusively on unpacked game files that you legally own.
