# C# (.NET 10) Worker — Rolling Progress Report

**Status:** **Baseline Complete & Benchmarked** (all 3 `.csproj` projects build with 0 warnings / 0 errors; backface winding & `z_far` parity fixed)  
**Target Runtime:** `.NET 10.0.116` (RyuJIT, Release; optional NativeAOT later)  
**Hardware:** AMD Ryzen 7 9700X (8C / 16T, `AVX2`, `FMA`)  
**Reference Docs:** [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/workers/c#/ARCHITECTURE.md) | [CODING_RULES.md](file:///home/will/Repos/RenderBenchmark/CODING_RULES.md) | [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md)

---

## Coding Style & Design Contract

- **SoA, close to the metal:** Mirrors `workers/cpp/` closely using flat POD `struct`s, linear bump arenas, zero per-frame heap/GC allocations, and explicit SIMD.
- **Zero-cost abstractions only:** `readonly struct`, `ref struct`, generic `struct`-constrained shader permutations (`where TShader : struct`), `[MethodImpl(MethodImplOptions.AggressiveInlining)]`. No OOP hierarchies, virtual dispatch, closures, or LINQ in hot paths.
- **Two heavily optimized variants:**
  - **`safe` (`RendererSafe.cs`):** Zero `unsafe` keyword anywhere in the renderer. Uses `Span<T>`, `ReadOnlySpan<T>`, preallocated managed arrays, and safe `Vector128<float>` / `Vector256<float>` operations.
  - **`unsafe` (`RendererUnsafe.cs`):** Uses `NativeMemory.AlignedAlloc` (64B), raw pointers (`float*`, `uint*`, `byte*`), zero bounds checks, and explicit `Sse` / `Sse41` / `Avx` / `Avx2` / `Fma` intrinsics including hybrid AVX2 gather anisotropic sampling (`taps >= 5`).

---

## Build Checklist (Option B: Compiler-Enforced Split)

| # | File | Status | Notes |
| :-: | :--- | :---: | :--- |
| 1 | `shared/RenderBenchmark.Shared.csproj` | **Done** | `.NET 10.0` shared class library, zero NuGet deps |
| 2 | `shared/Protocol.cs` | **Done** | Exact `[StructLayout]` structs & constants mirroring `protocol/rb_protocol.h` |
| 3 | `shared/MathSimd.cs` | **Done** | `Vec3`/`Mat4`, fast math (`rsqrt`, `log2`, `floor`), safe SIMD helpers |
| 4 | `shared/Scene.cs` | **Done** | Single-read `.rbscene` loader into POH-pinned SoA blob + pow2 mip masks |
| 5 | `shared/ShmClient.cs` | **Done** | P/Invoke POSIX `shm_open`/`mmap` + blocking pipe `RbCmd`/`RbAck` I/O |
| 6 | `shared/RbThreadPool.cs` | **Done** | Persistent `Thread` pool (`--threads 1` inline, cache-line-padded spin-wait MT) |
| 7 | `safe/RenderBenchmark.Safe.csproj` | **Done** | `.NET 10.0` exe with **`<AllowUnsafeBlocks>false</AllowUnsafeBlocks>`** |
| 8 | `safe/RendererSafe.cs` | **Done** | Zero-`unsafe` heavily optimized SoA renderer (`Span<T>`, `Vector128`/`Vector256`) |
| 9 | `safe/Program.cs` | **Done** | CLI + IPC loop + `Stopwatch` pass timers for Safe binary |
| 10 | `unsafe/RenderBenchmark.Unsafe.csproj` | **Done** | `.NET 10.0` exe with **`<AllowUnsafeBlocks>true</AllowUnsafeBlocks>`** |
| 11 | `unsafe/NativeArena.cs` | **Done** | 64B-aligned `NativeMemory` bump arena (`Permanent`, `Frame`, `Scratch`) |
| 12 | `unsafe/RendererUnsafe.cs` | **Done** | Peak `unsafe` SoA renderer (`NativeMemory`, raw ptrs, `Avx2`/`Fma`/Gather) |
| 13 | `unsafe/Program.cs` | **Done** | CLI + IPC loop + `Stopwatch` pass timers for Unsafe binary |
| 14 | `rb_worker_cs_safe` / `rb_worker_cs_unsafe` | **Done** | Thin `exec dotnet` launchers for `rb_host --worker` |

---

## Benchmark Results (`1280×720`, All Passes ON, `32×32` Tiles)

*(To be populated once built and verified against C++ golden reference.)*

### Reference Targets to Compare Against

| Implementation | Scene | 1T | 8T | 16T |
| :--- | :--- | :---: | :---: | :---: |
| **C++ Reference** | `slum_house` | `26.610 ms` (`37.6 FPS`) | `4.693 ms` (`213.1 FPS`) | `3.799 ms` (`263.2 FPS`) |
| **C++ Reference** | `test_scene` | `38.189 ms` (`26.2 FPS`) | `5.786 ms` (`172.8 FPS`) | `4.743 ms` (`210.8 FPS`) |
| **ECMAScript (V8)** | `slum_house` | `63.842 ms` (`15.7 FPS`) | — | `10.211 ms` (`97.9 FPS`) |
| **ECMAScript (V8)** | `test_scene` | `107.813 ms` (`9.3 FPS`) | — | `12.897 ms` (`77.5 FPS`) |

### C# Safe (`safe/`, Zero `unsafe`, Compiler-Enforced — Post Lighting Fix)

| Scene | Threads | Mean Frame | FPS | Clear | Geom | Raster | FXAA | Peak RSS | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `slum_house` | 1 | **`33.042 ms`** | **30.3** | `0.35` | `3.42` | `26.29` | `2.97` | `150.2 MB` | **1.25×** |
| `slum_house` | 8 | **`5.650 ms`** | **177.0** | `0.35` | `0.86` | `3.84` | `0.60` | `156.1 MB` | **1.20×** |
| `slum_house` | 16 | **`5.025 ms`** | **199.0** | `0.36` | `1.00` | `2.95` | `0.72` | `156.6 MB` | **1.32×** |
| `test_scene` | 1 | **`56.423 ms`** | **17.7** | `0.25` | `0.02` | `50.98` | `5.17` | `67.1 MB` | **1.48×** |
| `test_scene` | 8 | **`8.392 ms`** | **119.2** | `0.30` | `0.02` | `7.24` | `0.83` | `67.7 MB` | **1.45×** |
| `test_scene` | 16 | **`7.019 ms`** | **142.5** | `0.34` | `0.02` | `5.90` | `0.76` | `68.0 MB` | **1.48×** |

### C# Unsafe (`unsafe/`, `NativeMemory` + `Avx2`/`Fma`/Gather — Post Lighting Fix)

| Scene | Threads | Mean Frame | FPS | Clear | Geom | Raster | FXAA | Peak RSS | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `slum_house` | 1 | **`29.014 ms`** | **34.5** | `0.35` | `3.51` | `22.77` | `2.38` | `235.9 MB` | **1.09×** |
| `slum_house` | 8 | **`4.900 ms`** | **204.1** | `0.35` | `0.78` | `3.34` | `0.43` | `239.4 MB` | **1.04×** |
| `slum_house` | 16 | **`4.187 ms`** | **238.8** | `0.35` | `0.88` | `2.50` | `0.45` | `240.0 MB` | **1.10×** |
| `test_scene` | 1 | **`41.845 ms`** | **23.9** | `0.18` | `0.02` | `37.15` | `4.50` | `61.1 MB` | **1.10×** |
| `test_scene` | 8 | **`6.509 ms`** | **153.6** | `0.33` | `0.02` | `5.48` | `0.68` | `61.6 MB` | **1.12×** |
| `test_scene` | 16 | **`5.499 ms`** | **181.9** | `0.36` | `0.02` | `4.55` | `0.57` | `61.7 MB` | **1.16×** |

---

## Step-by-Step Optimization Log (`--warmup 300 --frames 30`)

| Step | Change | Variant | `slum_house` 1T | `slum_house` 8T | `slum_house` 16T | `test_scene` 1T | RSS (`slum` 1T) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | Baseline (`w300`, post lighting fix) | Unsafe | `28.204 ms` | `4.786 ms` | `4.104 ms` | `44.693 ms` | `236.1 MB` |
| **1** | **`[module: SkipLocalsInit]`** | Unsafe | `27.806 ms` | **`4.647 ms`** | `5.166 ms` *(spike)* | `44.834 ms` | `236.1 MB` |
| **2** | **Per-thread `FrameArena` chunks** | Unsafe | `27.163 ms` | `5.101 ms` | `4.223 ms` | `45.387 ms` | **`179.4 MB`** |
| **3** | **`ShiftLeftLogical` + scalar bilinear weights** | Unsafe | **`26.898 ms`** | `4.897 ms` | `4.224 ms` | `44.656 ms` | `179.5 MB` |
| **5a** | FXAA `.GetElement/.WithElement` *(reverted)* | Unsafe | `27.162 ms` | `4.781 ms` | `4.115 ms` | `45.237 ms` | `179.4 MB` |
| **5b** | FXAA hoisted consts + single `stackalloc float[72]` | Unsafe | `27.422 ms` | `4.701 ms` | `4.054 ms` | `44.704 ms` | `179.4 MB` |
| **5c** | **FXAA 16-row bands + 3-row L1d luma rolling buf** | Unsafe | `26.907 ms` | **`4.689 ms`** | **`3.971 ms`** | **`44.067 ms`** | `179.5 MB` |
| **0** | Baseline (`w300`, post lighting fix) | Safe | `32.453 ms` | `5.408 ms` | `4.547 ms` | `60.332 ms` | `150.9 MB` |
| **4** | **Mip-span slice + `<< wShift` + scalar weights** | Safe | `32.022 ms` | `5.576 ms` | `4.533 ms` | `58.202 ms` | `151.2 MB` |
| **S1** | **Per-thread `FrameArena` chunks** | Safe | `31.374 ms` | `5.705 ms` | `4.697 ms` | `58.307 ms` | `146.2 MB` |
| **S2** | **FXAA 16-row bands + 3-row L1d luma rolling buf** | Safe | `31.453 ms` | `5.962 ms` | `4.589 ms` | `58.061 ms` | `146.8 MB` |
| **S3** | **Direct SHM `Memory<uint>` (zero staging copy)** | Safe | **`31.254 ms`** | **`5.380 ms`** | **`4.417 ms`** | **`57.885 ms`** | **`143.6 MB`** |

- **Note on C# Unsafe `slum_house` 1T (`26.898 ms` vs C++ `26.526 ms`):** C# Unsafe **beats C++** in both `Geom+Bin` (`3.23` vs `3.26 ms`) and `Raster+Shade` (`20.97` vs `21.35 ms`), and ties `Clear` (`0.31` vs `0.31 ms`). The entire remaining `0.37 ms` (`1.4%`) gap is `FXAA` (`2.40` vs `1.60 ms`).

---

## Changelog

- **2026-12-22:** Built all 3 Option-B `.csproj` projects (`shared/`, `safe/` with `AllowUnsafeBlocks=false`, `unsafe/` with `AllowUnsafeBlocks=true`) and launcher scripts (`rb_worker_cs_safe`, `rb_worker_cs_unsafe`). Zero warnings, zero errors.
- **2026-12-22:** Fixed inverted backface winding (`area >= 0.0f` in Y-down screen space), `z_far = 100.0f`, and directional light sign parity with C++.
- **2026-12-22:** Applied and benchmarked 4 isolated optimizations (`[SkipLocalsInit]`, per-thread `FrameArena` chunks, `ShiftLeftLogical` + scalar bilinear weights, and Safe mip-span slicing + `<< wShift`). **C# Unsafe reached `1.01×` of C++ on `slum_house` 1T (`26.898 ms`)** and cut RSS by `56.6 MB`.
- **2026-12-22:** Published & benchmarked **NativeAOT** (`-r linux-x64 -p:PublishAot=true -p:IlcInstructionSet=native -p:OptimizationPreference=Speed`). **C# Unsafe NativeAOT `slum_house` 8T hit `4.583 ms` (`218.2 FPS`, `0.96×` of C++!)**. **RSS dropped 33–38% below C++** (`test_scene` 1T: `35.1 MB` Safe / `35.8 MB` Unsafe vs C++ `56.8 MB`; `slum_house` 1T: `113.3 MB` Safe / `153.2 MB` Unsafe vs C++ `169.9 MB`). Zero CLR crashes across all 12 AOT runs.
