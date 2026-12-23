# RenderBenchmark — C# (.NET 10) Worker Architecture

This document is the blueprint for building the **C# (`.NET 10.0.116` / RyuJIT)** software renderer worker inside `workers/c#/`. It mirrors the locked **C++ reference renderer** ([workers/cpp/](file:///home/will/Repos/RenderBenchmark/workers/cpp/) and [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md)) as closely as possible — **SoA layout, POD `struct`s, linear bump arenas, zero per-frame allocations, and explicit SIMD** — with **two heavily optimized renderer variants** selectable at runtime (`--variant safe|unsafe`).

---

## 1. Runtime Units & Process Topology

Like the C++ worker, there are **zero background daemons or network servers**. At runtime, `rb_host` spawns one `.NET` worker process which maps POSIX shared memory directly and communicates over the existing control pipes.

```mermaid
flowchart LR
    subgraph Host["Host Process (C++ / SDL2)"]
        H["rb_host"]
    end

    subgraph Shared["OS IPC"]
        SHM["POSIX Shared Memory (256B Header + 2x RGBA8 Buffer)"]
        PIPE["Control Pipes (--cmd-fd / --ack-fd)"]
    end

    subgraph CSWorker[".NET 10 Worker Projects (workers/c#)"]
        subgraph SHARED["shared/ (RenderBenchmark.Shared.csproj)"]
            SHMC["ShmClient.cs (POSIX shm_open/mmap + Pipe I/O)"]
            SCENE["Scene.cs (.rbscene Loader -> SoA Structs)"]
            PROTO["Protocol.cs (RbShmHeader / RbCmd / RbAck)"]
            MATH["MathSimd.cs (Vec3, Mat4, Fast Math)"]
            POOL["RbThreadPool.cs (N-1 Persistent Threads + SpinWait)"]
        end

        subgraph SAFE["safe/ (AllowUnsafeBlocks=false)"]
            SMAIN["Program.cs (IPC Loop & Timers)"]
            SREN["RendererSafe.cs (Span&lt;T&gt;, Vector128/256)"]
        end

        subgraph UNSAFE["unsafe/ (AllowUnsafeBlocks=true)"]
            UMAIN["Program.cs (IPC Loop & Timers)"]
            UARENA["NativeArena.cs (64B NativeMemory Bump Arena)"]
            UREN["RendererUnsafe.cs (Raw Ptrs, Avx2/Fma/Gather)"]
        end

        SMAIN --> SHMC
        SMAIN --> SCENE
        SMAIN --> POOL
        SMAIN --> SREN
        SREN -- "RGBA8 write" --> SHMC

        UMAIN --> SHMC
        UMAIN --> SCENE
        UMAIN --> POOL
        UMAIN --> UARENA
        UMAIN --> UREN
        UREN -- "RGBA8 write" --> SHMC
    end

    H -- "maps R/W" --> SHM
    SHM <-- "shm_open + mmap" --> SHMC
    H <-- "RbCmd (32B) / RbAck (64B)" --> PIPE
    PIPE <-- "libc read/write" --> SHMC
```

### Why Two Variants (`safe` vs `unsafe`)?
Both variants are **fully data-oriented and heavily optimized** — neither is a naive strawman:
- **Safe (`--variant safe`, zero `unsafe` blocks):** Shows how close idiomatic, memory-safe C# (`struct`, `Span<T>`, `ReadOnlySpan<T>`, safe `Vector128<float>` / `Vector256<float>`, preallocated managed arrays) gets to C++ with zero GC allocations in the frame loop.
- **Unsafe (`--variant unsafe`, `AllowUnsafeBlocks`):** Shows peak C# close-to-the-metal (`NativeMemory.AlignedAlloc` 64B-aligned arenas, raw `float*`/`uint*` pointers, zero bounds checks, explicit `Sse` / `Sse41` / `Avx` / `Avx2` / `Fma` intrinsics including hybrid AVX2 gather anisotropic sampling).

---

## 2. Single-Frame Data Flow (Mirrors C++ 1:1)

Zero heap allocations or GC activity occur inside `RenderFrame()`. All transient geometry and tile bins live in `FrameArena` / `ScratchArena` (reset in $O(1)$ per frame).

```mermaid
flowchart TD
    INIT["Startup: Open SHM + Load .rbscene + Alloc Arenas + Spawn N-1 Threads"] --> WAIT["Wait for RbCmd(RENDER, write_buf_idx)"]

    WAIT --> RESET["1. Frame Reset (O(1) arena offset = 0 + Vector256 clear depth & sky gradient)"]
    RESET --> XFORM["2. Transform ALL Meshes (Avx/Vector256 SoA clipX/Y/Z/W in ScratchArena)"]
    XFORM --> GEOMBIN["3. Fused Single geom_bin Dispatch (private sub-arena per thread, zero locks)"]
    GEOMBIN --> LIGHTS["4. Prepare Lights (pre-normalize directional lights once per frame)"]
    LIGHTS --> RAST["5. Tile-Parallel 2x2 Quad Rasterizer (32x32 tiles, dynamic Interlocked queue)"]
    RAST --> EARLYZ["5a. True Early-Z (reject occluded pixels BEFORE 1/w divide & aniso setup)"]
    EARLYZ --> ANISO["5b. Quad UV Jacobian + AnisoParams (hoisted once per 2x2 quad)"]
    ANISO --> TEX["5c. Packed uint32 Texel Loads + Fixed-Point Bilinear (Unsafe: hybrid AVX2 Gather >= 5 taps)"]
    TEX --> SHADE["5d. Specialized Material Shader (generic struct TShader, zero inner-loop branches)"]
    SHADE --> FXAA["6. Row-Parallel 8-Wide FXAA (flat-region mask skip + Vector256 Sqrt gamma -> SHM RGBA8)"]
    FXAA --> ACK["7. Send RbAck(DONE, total_ns, clear_ns, geom_ns, raster_ns, fxaa_ns, arena_peak)"]
    ACK --> WAIT
```

---

## 3. Memory Layout (Safe vs Unsafe Comparison)

```mermaid
flowchart LR
    subgraph SHM["POSIX Shared Memory (Host-Owned)"]
        HDR["RbShmHeader (256 B, explicit StructLayout)"]
        FB0["Framebuffer 0 (W*H*4, RGBA8)"]
        FB1["Framebuffer 1 (W*H*4, RGBA8)"]
    end

    subgraph SAFE_MEM["Safe Variant Memory (Preallocated Managed Arrays + Span&lt;T&gt;)"]
        S_PERM["byte[] PermanentBlob + SoA structs"]
        S_TARGETS["float[] depthBuf, colorR, colorG, colorB"]
        S_FRAME["ScreenTri[] + TileBinNode[] (flat struct pools, O(1) cursor reset)"]
        S_SCRATCH["float[] clipX/Y/Z/W + PreparedLight[]"]
    end

    subgraph UNSAFE_MEM["Unsafe Variant Memory (NativeMemory.AlignedAlloc 64B)"]
        U_PERM["PermanentArena (raw 64B-aligned .rbscene blob + SoA ptrs)"]
        U_TARGETS["64B-aligned float* depthBuf, colorR, colorG, colorB"]
        U_FRAME["FrameArena (ScreenTri* + exact 256B TileBinNode* linked blocks)"]
        U_SCRATCH["ScratchArena (clipX/Y/Z/W* + PreparedLight*)"]
    end
```

### Shared Value-Type (`struct`) Design (Mirrors C++ POD Structs)
All hot types are flat `struct`s with zero inheritance, zero virtual calls, and zero boxing:
- `RbShmHeader`, `RbCmd`, `RbAck`, `RbSceneHeader`, `RbSceneMaterial`, `RbSceneTexture`, `RbSceneMesh`, `RbSceneLight` — `[StructLayout(LayoutKind.Sequential, Pack = 1)]` / explicit offsets matching `protocol/rb_protocol.h` byte-for-byte.
- `ScreenTri` (208B struct — pre-multiplied by `invW` once during geometry setup).
- `TileBinNode` (exact 256B = 4 cache lines: `count`, 61 `uint` indices, `next` pointer/index).
- `AnisoParams`, `PreparedLight`, `TexSample`, `RenderStats` — small stack-allocated `struct`s.
- **Zero-cost shader specialization:** Use generic `where TShader : struct` marker structs (e.g. `AlbedoOnly`, `AlbedoNormal`, `AlbedoAlpha`, `AlbedoNormalAlpha`, etc.) so RyuJIT **monomorphizes** each material permutation at compile/JIT time — the exact C# equivalent of C++20 `if constexpr` templates!

---

## 4. Exact File Breakdown (`workers/c#/`)

Split into **3 clean `.csproj` projects** so the C# compiler itself **guarantees** zero `unsafe` code inside the Safe renderer (`<AllowUnsafeBlocks>false</AllowUnsafeBlocks>`):

```text
workers/c#/
├── ARCHITECTURE.md
├── PROGRESS_REPORT.md
├── rb_worker_cs_safe
├── rb_worker_cs_unsafe
├── shared/
│   ├── RenderBenchmark.Shared.csproj
│   ├── Protocol.cs
│   ├── MathSimd.cs
│   ├── Scene.cs
│   ├── ShmClient.cs
│   └── RbThreadPool.cs
├── safe/
│   ├── RenderBenchmark.Safe.csproj       # <AllowUnsafeBlocks>false</AllowUnsafeBlocks>
│   ├── RendererSafe.cs
│   └── Program.cs
└── unsafe/
    ├── RenderBenchmark.Unsafe.csproj     # <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
    ├── NativeArena.cs
    ├── RendererUnsafe.cs
    └── Program.cs
```

| File | Responsibility |
| :--- | :--- |
| `shared/RenderBenchmark.Shared.csproj` | `.NET 10.0` shared class library (zero NuGet dependencies). |
| `shared/Protocol.cs` | Constants, pass flags, and exact `[StructLayout]` structs mirroring [protocol/rb_protocol.h](file:///home/will/Repos/RenderBenchmark/protocol/rb_protocol.h) (`RbShmHeader` 256B, `RbCmd` 32B, `RbAck` 64B, `.rbscene` structs). |
| `shared/MathSimd.cs` | `Vec3`, `Mat4` (column-major, Z ∈ `[0, 1]`), `FastRsqrt`, `FastLog2`, `FastFloorI32`, scalar helpers, plus safe `Vector128<float>`/`Vector256<float>` helpers. |
| `shared/Scene.cs` | Single-read `.rbscene` loader into pinned 64B-friendly SoA byte storage with precomputed power-of-2 mip `wMask`/`hMask` tables, materials, and lights. |
| `shared/ShmClient.cs` | P/Invoke POSIX `shm_open` / `fstat` / `mmap` / `munmap` / `close` + blocking pipe `read`/`write` for `--cmd-fd` / `--ack-fd`. Writes `worker_pid` and exposes `RbShmHeader` + `fb0`/`fb1`. |
| `shared/RbThreadPool.cs` | Persistent `Thread` pool with cache-line-padded atomic counters (`[StructLayout(LayoutKind.Explicit, Size = 64)]`). **`--threads 1` runs strictly inline with zero atomics/locks/waits.** `--threads N` uses brief `Thread.SpinWait` before `ManualResetEventSlim` fallback. |
| `safe/RenderBenchmark.Safe.csproj` | `.NET 10.0` executable with **`<AllowUnsafeBlocks>false</AllowUnsafeBlocks>`** (compiler-enforced safety). References `Shared`. |
| `safe/RendererSafe.cs` | Full pipeline with **zero `unsafe` code**: `Span<T>` / `ReadOnlySpan<T>`, `Vector128<float>` / `Vector256<float>` safe ops, `Vector128<int>` fixed-point bilinear, generic `struct` shader permutations, 32×32 tiles, True Early-Z, row-parallel FXAA. |
| `safe/Program.cs` | CLI parser (`--shm`, `--cmd-fd`, `--ack-fd`, `--threads`, `--scene`), runs `RENDER`/`QUIT` loop reporting monotonic nanosecond pass timings via `Stopwatch.GetTimestamp()`. |
| `unsafe/RenderBenchmark.Unsafe.csproj` | `.NET 10.0` executable with **`<AllowUnsafeBlocks>true</AllowUnsafeBlocks>`**. References `Shared`. |
| `unsafe/NativeArena.cs` | 64B-aligned `NativeMemory.AlignedAlloc` bump arena (`Permanent`, `Frame`, `Scratch`) with `O(1)` reset, rewind markers, peak tracking, and sub-arena slicing. |
| `unsafe/RendererUnsafe.cs` | Full peak pipeline with `unsafe`: `NativeMemory` 64B-aligned arenas, raw `float*`/`uint*`/`byte*`, zero bounds checks, explicit `Sse`/`Sse41`/`Avx`/`Avx2`/`Fma`, **hybrid AVX2 Gather aniso (`taps >= 5`)**, generic `struct` shader permutations, AVX2 8-wide FXAA with `Vector256.Sqrt`. |
| `unsafe/Program.cs` | CLI parser (`--shm`, `--cmd-fd`, `--ack-fd`, `--threads`, `--scene`), runs `RENDER`/`QUIT` loop reporting monotonic nanosecond pass timings via `Stopwatch.GetTimestamp()`. |
| `rb_worker_cs_safe` / `rb_worker_cs_unsafe` | Thin executable bash wrappers invoking the respective Release binaries directly. |

---

## 5. Optimization Parity Matrix (vs Locked C++ Reference)

| # | Optimization (from `CPP_OPTIMIZATIONS.md`) | `RendererSafe.cs` (0 `unsafe`) | `RendererUnsafe.cs` (`unsafe` peak) |
| :-: | :--- | :--- | :--- |
| **1** | **Linear bump arenas (0 frame allocs)** | Preallocated managed arrays + cursor | `NativeMemory.AlignedAlloc` 64B bump arenas |
| **2** | **SoA layout everywhere** | Flat `float[]` / `Span<float>` | 64B-aligned raw `float*` |
| **3** | **Power-of-2 mip masks** | `ix & wMask`, `iy & hMask` | `ix & wMask`, `iy & hMask` |
| **4** | **Lock-free fused `geom_bin` (5 → 3 wakes)** | Per-thread sub-arena slice | Per-thread sub-arena slice |
| **5** | **True Early-Z before `1/w` & aniso setup** | 4-bit mask early-out | 4-bit mask early-out |
| **6** | **Hoisted quad aniso + matched-mip normal** | Once per 2×2 quad | Once per 2×2 quad |
| **7** | **Hoist invariants (`PreparedLight`, edge slopes)** | Pre-normalized per frame | Pre-normalized per frame |
| **8** | **Packed `uint` texel loads + fixed-point bilinear** | `MemoryMarshal.Cast` + `Vector128<int>` | Raw `uint*` + `Sse41.ConvertToVector128Int32` |
| **9** | **4-wide SSE/Vector128 2×2 quad shading** | `Vector128<float>` safe APIs | `Sse` / `Sse41` / `Fma` intrinsics |
| **10** | **Hybrid AVX2 Gather aniso (`taps >= 5`)** | Scalar/Vector128 fixed-point fallback | `Avx2.GatherMaskVector256` (`taps >= 5`) |
| **11** | **AVX2 8-wide FXAA + vectorized `Sqrt` gamma** | `Vector256<float>` + `Vector256.Sqrt` | `Avx`/`Avx2`/`Fma` + `Avx.Sqrt` + flat skip |
| **12** | **Generic `struct` shader permutations** | `where TShader : struct` monomorphized | `where TShader : struct` monomorphized |
| **13** | **Spin-wait thread pool (`1T` inline)** | `RbThreadPool` (`Thread.SpinWait`) | `RbThreadPool` (`Thread.SpinWait`) |
| **14** | **`32×32` tile size** | `32×32` (920 tiles @ 1280×720) | `32×32` (920 tiles @ 1280×720) |
| — | **`4×4` Morton swizzled textures** | **Skipped** (proven loser in C++) | **Skipped** (proven loser in C++) |

---

## 6. Locked C++ Reference Targets (`1280×720`, All Passes ON)

| Scene | C++ 1T | C++ 8T | C++ 16T |
| :--- | :---: | :---: | :---: |
| **`slum_house`** (127,846 tris) | `26.610 ms` (`37.6 FPS`) | `4.693 ms` (`213.1 FPS`) | `3.799 ms` (`263.2 FPS`) |
| **`test_scene`** (176 tris, grazing floor) | `38.189 ms` (`26.2 FPS`) | `5.786 ms` (`172.8 FPS`) | `4.743 ms` (`210.8 FPS`) |

*(And for context, locked ECMAScript/V8 numbers: `slum_house` `63.84 ms` 1T / `10.21 ms` 16T; `test_scene` `107.81 ms` 1T / `12.90 ms` 16T.)*
