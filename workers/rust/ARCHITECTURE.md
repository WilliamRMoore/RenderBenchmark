# RenderBenchmark — Rust Worker Architecture

This document is the blueprint for building the **Rust** software renderer worker inside `workers/rust/`. It mirrors the locked **C++ reference renderer** ([workers/cpp/](file:///home/will/Repos/RenderBenchmark/workers/cpp/) and [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md)) and follows the same **compiler-enforced Safe vs Unsafe split** used in [workers/c#/](file:///home/will/Repos/RenderBenchmark/workers/c%23/).

> **Current Focus:** **Safe variant first** (`rb_worker_rs_safe`, `#![forbid(unsafe_code)]`), optimized specifically for Rust's ownership model, slices, const generics, and safe SIMD (`wide`). The Unsafe variant (`rb_worker_rs_unsafe`) follows once Safe is built, verified, and benchmarked.

---

## 1. Runtime Units & Process Topology

Just like C++ and C#, there are **zero background daemons or network servers**. At runtime, `rb_host` spawns one Rust worker process which maps POSIX shared memory directly and communicates over the existing control pipes.

```mermaid
flowchart LR
    subgraph Host["Host Process (C++ / SDL2)"]
        H["rb_host"]
    end

    subgraph Shared["OS IPC"]
        SHM["POSIX Shared Memory (256B Header + 2x RGBA8 Buffer)"]
        PIPE["Control Pipes (--cmd-fd / --ack-fd)"]
    end

    subgraph RSWorker["Rust Cargo Workspace (workers/rust)"]
        subgraph SHARED["crates/shared (rb-shared)"]
            PROTO["protocol.rs (#[repr(C)] structs & flags)"]
            MATH["math.rs (Vec3, Mat4, fast rsqrt/log2/floor)"]
            SCENE["scene.rs (.rbscene loader -> aligned SoA + mips)"]
            SHMC["shm_client.rs (libc shm_open/mmap + pipe I/O)"]
            POOL["thread_pool.rs (N-1 persistent threads + spin-wait)"]
        end

        subgraph SAFE["crates/safe (#![forbid(unsafe_code)])"]
            SMAIN["main.rs (CLI, IPC loop & monotonic timers)"]
            SREN["renderer_safe.rs (Tile-major SoA, wide SIMD, const generics)"]
        end

        subgraph UNSAFE["crates/unsafe (planned second phase)"]
            UMAIN["main.rs (CLI, IPC loop & monotonic timers)"]
            UARENA["arena.rs (64B aligned raw bump arena)"]
            UREN["renderer_unsafe.rs (raw ptrs, get_unchecked, std::arch AVX2)"]
        end

        SMAIN --> SHMC
        SMAIN --> SCENE
        SMAIN --> POOL
        SMAIN --> SREN
        SREN -- "safe &mut [u32] write" --> SHMC

        UMAIN --> SHMC
        UMAIN --> SCENE
        UMAIN --> POOL
        UMAIN --> UARENA
        UMAIN --> UREN
        UREN -- "raw *mut u32 write" --> SHMC
    end

    H -- "maps R/W" --> SHM
    SHM <-- "shm_open + mmap" --> SHMC
    H <-- "RbCmd (32B) / RbAck (64B)" --> PIPE
    PIPE <-- "libc read/write" --> SHMC
```

### Why a 3-Crate Workspace?
Using a Cargo workspace (`Cargo.toml` at `workers/rust/`) mirrors the C# 3-`.csproj` split:
- **`rb-shared`**: Holds the OS boundary (`shm_open`/`mmap`/`read`/`write` FFI lives only in `shm_client.rs`), binary `.rbscene` loading, math helpers, protocol structs, and the persistent spin-wait thread pool.
- **`rb-worker-rs-safe`**: Has **`#![forbid(unsafe_code)]`** at the top of `src/main.rs`. The Rust compiler itself rejects any `unsafe` block anywhere in this crate. It is still heavily data-oriented and fast — zero strawmen!
- **`rb-worker-rs-unsafe`** *(Phase 2)*: Pushes Rust to the metal using 64B-aligned raw bump arenas, raw pointers, `get_unchecked`, and explicit `std::arch::x86_64` AVX2/FMA/Gather intrinsics.

---

## 2. Single-Frame Data Flow (Safe Rust, Zero Frame Allocations)

All transient geometry and tile bins live in preallocated flat `Vec<T>` pools whose cursors reset to `0` in $O(1)$ at the start of every frame.

```mermaid
flowchart TD
    INIT["Startup: Open SHM + Load .rbscene + Prealloc Pools + Spawn N-1 Threads"] --> WAIT["Wait for RbCmd(RENDER, write_buf_idx)"]

    WAIT --> RESET["1. Frame Reset (O(1) cursor=0 + f32x8 clear tile-major depth & sky)"]
    RESET --> XFORM["2. Transform ALL Meshes (f32x8 SoA clip_x/y/z/w scratch)"]
    XFORM --> GEOMBIN["3. Fused Single geom_bin Dispatch (private sub-pool per thread, zero locks)"]
    GEOMBIN --> LIGHTS["4. Prepare Lights (pre-normalize directional lights once per frame)"]
    LIGHTS --> RAST["5. Tile-Parallel 2x2 Quad Rasterizer (32x32 tiles via chunks_exact_mut(1024))"]
    RAST --> EARLYZ["5a. True Early-Z (reject occluded pixels BEFORE 1/w divide & aniso setup)"]
    EARLYZ --> ANISO["5b. Quad UV Jacobian + AnisoParams (hoisted once per 2x2 quad)"]
    ANISO --> TEX["5c. Packed u32 Texel Loads + i32x4 Fixed-Point Bilinear (pow2 mask)"]
    TEX --> SHADE["5d. Const-Generic Shader (4x bool compile-time specialization, 0 branches)"]
    SHADE --> FXAA["6. Row-Band-Parallel 8-Wide FXAA (3-row L1d luma buf + f32x8 sqrt -> SHM &mut [u32])"]
    FXAA --> ACK["7. Send RbAck(DONE, total_ns, clear_ns, geom_ns, raster_ns, fxaa_ns, arena_peak)"]
    ACK --> WAIT
```

---

## 3. Memory Layout & The Rust Borrow Checker Advantage

```mermaid
flowchart LR
    subgraph SHM["POSIX Shared Memory (Host-Owned)"]
        HDR["RbShmHeader (256 B, #[repr(C)])"]
        FB0["Framebuffer 0 (W*H*4, RGBA8)"]
        FB1["Framebuffer 1 (W*H*4, RGBA8)"]
    end

    subgraph SAFE_MEM["Safe Variant Memory (Preallocated Vec&lt;T&gt; + Slices)"]
        S_PERM["Vec&lt;u8&gt; scene blob + SoA descriptors"]
        S_TARGETS["Tile-Major SoA: depth, color_r/g/b (920 x 1024 floats = 4 KB/tile/ch)"]
        S_FRAME["Per-chunk Vec&lt;ScreenTri&gt; + Vec&lt;TileBinNode&gt; + Vec&lt;TileBin&gt;"]
        S_SCRATCH["Vec&lt;f32&gt; clip_x/y/z/w + Vec&lt;PreparedLight&gt;"]
    end

    subgraph UNSAFE_MEM["Unsafe Variant Memory (Phase 2: 64B Raw Aligned)"]
        U_PERM["PermanentArena (raw 64B-aligned .rbscene blob)"]
        U_TARGETS["64B-aligned *mut f32 depth, color_r/g/b (row-major)"]
        U_FRAME["FrameArena (ScreenTri* + exact 256B TileBinNode*)"]
        U_SCRATCH["ScratchArena (clip_x/y/z/w* + PreparedLight*)"]
    end
```

### Key Rust-Specific Design Choice: Tile-Major Render Targets in `safe`
In C++ and C#, threads write to `(x, y)` inside a flat row-major `1280×720` framebuffer (`depth[y * width + x]`). In **safe Rust** (`#![forbid(unsafe_code)]`), the borrow checker forbids two threads from mutating the same `&mut [f32]` simultaneously unless the compiler can prove their slices do **not** overlap.

By storing `depth_buf`, `color_r`, `color_g`, and `color_b` in **tile-major order** (`[tile_idx * 1024 .. (tile_idx + 1) * 1024]` for `32×32` tiles):
1. Each tile's buffer is a **contiguous 4 KB block** (all 4 channels = 16 KB, fits completely inside L1d cache).
2. We can split the slice cleanly with **`chunks_exact_mut(1024)`**, giving every thread exclusive, lock-free `&mut [f32]` ownership of its tile — **zero `unsafe`**, **zero bounds checks inside the tile** (fixed `[f32; 1024]` / exact 1024 length!), and **zero false sharing** between CPU cores!
3. During FXAA (which only **reads** the color buffers), threads share immutable `&[f32]` references safely and write directly into disjoint output row bands of SHM via `dst_u32.chunks_exact_mut(stride_px * 16)`.

*(Note: we'll double-check whether tile-major indexing costs anything measurable in FXAA; if needed, the Unsafe variant can compare directly against row-major.)*

---

## 4. Quick Rust Primer (C++ / C# → Rust Equivalents)

Since Rust is new for this repo, here is how each C++ / C# pattern translates directly:

| Concept | C++ (`workers/cpp`) | C# (`workers/c#`) | Safe Rust (`workers/rust`) |
| :--- | :--- | :--- | :--- |
| **POD data struct** | `struct ScreenTri { ... };` | `struct ScreenTri { ... }` | `#[derive(Clone, Copy)] struct ScreenTri { ... }` |
| **Exact C ABI layout** | `static_assert(sizeof(...) == 256)` | `[StructLayout(LayoutKind.Explicit)]` | `#[repr(C, align(64))]` + `const _: () = assert!(size_of::<T>() == 256);` |
| **Non-owning array view** | `float* ptr, size_t len` | `Span<float>` / `ReadOnlySpan<float>` | `&mut [f32]` / `&[f32]` (bounds-checked slice; LLVM elides checks when length is known) |
| **Shader specialization** | `template<bool A, bool N, bool C, bool E>` (`if constexpr`) | `where TShader : struct` (`IShaderFlags`) | `fn rasterize_tri<const A: bool, const N: bool, const C: bool, const E: bool>(...)` |
| **4-wide / 8-wide SIMD** | `__m128` / `__m256` (`<immintrin.h>`) | `Vector128<float>` / `Vector256<float>` | `wide::f32x4` / `wide::f32x8` (safe wrapper, compiles to native SSE/AVX2/FMA) |
| **Fast `rsqrt` / bit cast** | `std::memcpy(&bits, &x, 4)` | `BitConverter.SingleToUInt32Bits` | `x.to_bits()` / `f32::from_bits(bits)` (zero cost, built in!) |
| **Compiler-enforced safety** | — | `<AllowUnsafeBlocks>false</AllowUnsafeBlocks>` | `#![forbid(unsafe_code)]` |
| **Release native flags** | `-O3 -march=native -fno-exceptions -fno-rtti` | `PublishAot=true`, `IlcInstructionSet=native` | `RUSTFLAGS="-C target-cpu=native" cargo build --release` (with `lto = "fat"`, `codegen-units = 1`) |

---

## 5. Exact File Breakdown (`workers/rust/`)

```text
workers/rust/
├── ARCHITECTURE.md
├── PROGRESS_REPORT.md
├── Cargo.toml                         # Workspace root (opt-level=3, lto="fat", panic="abort")
├── rb_worker_rs_safe                  # Thin launcher script for rb_host --worker
├── rb_worker_rs_unsafe                # (Phase 2) Thin launcher script for unsafe binary
└── crates/
    ├── shared/                        # rb-shared library
    │   ├── Cargo.toml                 # Deps: libc (minimal OS FFI)
    │   └── src/
    │       ├── lib.rs
    │       ├── protocol.rs            # RbShmHeader (256B), RbCmd (32B), RbAck (64B), .rbscene structs
    │       ├── math.rs                # Vec3, Mat4, fast_rsqrt, fast_log2, fast_floor_i32
    │       ├── scene.rs               # Single-read .rbscene loader + pow2 mip masks/shifts
    │       ├── shm_client.rs          # POSIX shm_open/mmap/read/write (ONLY unsafe in safe build!)
    │       └── thread_pool.rs         # Persistent spin-wait pool (--threads 1 strictly inline)
    ├── safe/                          # rb-worker-rs-safe binary (#![forbid(unsafe_code)])
    │   ├── Cargo.toml                 # Deps: rb-shared, wide
    │   └── src/
    │       ├── main.rs                # CLI parser, IPC loop & Instant monotonic pass timers
    │       └── renderer_safe.rs       # Full pipeline (zero unsafe, tile-major SoA, wide SIMD)
    └── unsafe/                        # (Phase 2) rb-worker-rs-unsafe binary
        ├── Cargo.toml                 # Deps: rb-shared
        └── src/
            ├── main.rs
            ├── arena.rs               # 64B-aligned raw bump arena
            └── renderer_unsafe.rs     # Raw ptrs, get_unchecked, std::arch AVX2/FMA/Gather
```

---

## 6. Optimization Parity Matrix (vs C++ & C#)

| # | Optimization (from `CPP_OPTIMIZATIONS.md` & C# learnings) | `renderer_safe.rs` (`#![forbid(unsafe_code)]`) | `renderer_unsafe.rs` (Phase 2 peak) |
| :-: | :--- | :--- | :--- |
| **1** | **Linear bump arenas (0 frame allocs)** | Preallocated `Vec<T>` pools + `O(1)` cursor reset | 64B-aligned raw bump arenas |
| **2** | **SoA layout everywhere** | Flat `&[f32]` / **tile-major** render targets | 64B-aligned raw `*mut f32` |
| **3** | **Power-of-2 mip masks & row shifts** | `ix & w_mask`, `(y0 << w_shift) + x0` | `ix & w_mask`, `(y0 << w_shift) + x0` |
| **4** | **Lock-free fused `geom_bin` (5 → 3 wakes)** | Per-thread chunk pool slice | Per-thread sub-arena slice |
| **5** | **True Early-Z before `1/w` & aniso setup** | 4-bit mask early-out | 4-bit mask early-out |
| **6** | **Hoisted quad aniso + matched-mip normal** | Once per 2×2 quad | Once per 2×2 quad |
| **7** | **Hoist invariants (`PreparedLight`, edge slopes)** | Pre-normalized per frame | Pre-normalized per frame |
| **8** | **Packed `u32` texel loads + fixed-point bilinear** | `u32::from_ne_bytes` + `wide::i32x4` | Raw `*const u32` + `_mm_cvtepu8_epi32` |
| **9** | **4-wide SIMD 2×2 quad shading** | `wide::f32x4` (safe SSE/AVX) | `std::arch` `__m128` + FMA |
| **10** | **Hybrid AVX2 Gather aniso (`taps >= 5`)** | `wide::i32x4` loop fallback | `_mm256_mask_i32gather_epi32` (`taps >= 5`) |
| **11** | **8-wide FXAA + 3-row L1d luma buf + `sqrt` gamma** | `wide::f32x8` + 16-row bands + direct SHM `&mut [u32]` | `__m256` + 16-row bands + direct SHM `*mut u32` |
| **12** | **Compile-time shader permutations** | `const` generic booleans (`<A, N, C, E>`) | `const` generic booleans (`<A, N, C, E>`) |
| **13** | **Spin-wait thread pool (`1T` inline)** | `RbThreadPool` (`std::hint::spin_loop()`) | `RbThreadPool` (`_mm_pause()`) |
| **14** | **`32×32` tile size** | `32×32` (920 tiles @ 1280×720) | `32×32` (920 tiles @ 1280×720) |
| — | **`4×4` Morton swizzled textures** | **Skipped** (proven loser in C++) | **Skipped** (proven loser in C++) |

---

## 7. Reference Targets to Compare Against (`1280×720`, All Passes ON)

| Implementation | `slum_house` 1T | `slum_house` 8T | `slum_house` 16T | `test_scene` 1T | `test_scene` 8T | `test_scene` 16T |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C++ Ref** | `26.444 ms` | `4.637 ms` | `3.735 ms` | `37.976 ms` | `5.512 ms` | `4.781 ms` |
| **C# Unsafe (AOT)** | `26.914 ms` | `4.583 ms` | `4.566 ms` *(p50 `4.13`)* | `44.327 ms` | `6.611 ms` | `5.799 ms` |
| **C# Safe (AOT)** | `30.934 ms` | `5.158 ms` | `4.369 ms` | `57.939 ms` | `8.586 ms` | `7.172 ms` |
| **ECMAScript (V8)** | `61.248 ms` | `10.458 ms` | `8.649 ms` | `110.521 ms` | `17.057 ms` | `13.084 ms` |
