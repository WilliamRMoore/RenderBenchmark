# RenderBenchmark — Progress Report

**Date:** 2026-12-22  
**Status:** Milestones **0, 1, 2, and 3 complete & C++ reference optimized/locked** (see [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md) for the full porting guide).

---

## 1. Environment & Toolchains

- **CPU:** AMD Ryzen 7 9700X (8C / 16T — `AVX2`, `FMA`, `AVX-512`)
- **C/C++:** GCC `15.2.0`, Clang `21.1.8`, `make` (no `cmake` — using Makefiles)
- **Windowing:** SDL2 `2.32.10` (`/usr/include/SDL2/SDL.h`)
- **.NET:** `10.0.116` (ready for Milestone 5)
- **Node.js:** `v22.22.1` (ready for Milestone 6)
- **Python:** `3.14.4` + Pillow `12.1.1`
- **Rust:** **Not installed yet** (needed before Milestone 4)

---

## 2. Completed Milestones & Key Files

### Docs & Rules
- [PROJECT_PLAN.md](file:///home/will/Repos/RenderBenchmark/PROJECT_PLAN.md) — Full plan, tracks, `--threads N` scaling spec, `safe` + `unsafe` variants for Rust and C#.
- [CODING_RULES.md](file:///home/will/Repos/RenderBenchmark/CODING_RULES.md) — "C with muscle" philosophy (arenas, SoA, SIMD, zero per-frame heap allocs, benchmark fairness).
- [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/ARCHITECTURE.md) — Mermaid system/pipeline/memory diagrams & atomic file breakdown.
- [MILESTONE3_ROADMAP.md](file:///home/will/Repos/RenderBenchmark/MILESTONE3_ROADMAP.md) — Ordered file-by-file breakdown of the C++ worker.
- [.gitignore](file:///home/will/Repos/RenderBenchmark/.gitignore) — Ignores builds, `results/`, generated `.rbscene`, and PNG dumps.

### Milestone 1 — Protocol & Host
- [protocol/rb_protocol.h](file:///home/will/Repos/RenderBenchmark/protocol/rb_protocol.h) — Single source of truth for SHM (`RbShmHeader` 256B), IPC (`RbCmd` 32B, `RbAck` 64B), pass toggles (`RB_PASS_*`), and `.rbscene` binary structs (`RbSceneHeader` 80B, `RbSceneMaterial` 32B, `RbSceneTexture` 32B, `RbSceneMesh` 152B, `RbSceneLight` 48B).
- `host/` (`Makefile`, `src/main.cpp`, `src/shm.h/.cpp`, `src/ipc.h/.cpp`, `src/display.h/.cpp`) — SDL2 presentation, POSIX `shm_open`/`mmap` double buffering, pipe sync, Linux `/proc/<pid>/status` RSS sampling, live pass toggles (`1` Aniso, `2` Normal Map, `3` FXAA, `4` Alpha Cutout, `Esc` quit), headless benchmark mode + CSV export.

### Milestone 2 — Asset Pipeline (`.rbscene`)
- [tools/asset_builder/build_assets.py](file:///home/will/Repos/RenderBenchmark/tools/asset_builder/build_assets.py) & [README.md](file:///home/will/Repos/RenderBenchmark/tools/asset_builder/README.md)
- Generated assets (64B-aligned SoA meshes + precomputed RGBA8 mip chains):
  - `assets/test_scene.rbscene` — **2.69 MB** | 1 mesh, 352 verts, 176 tris, 1 mat, 2 textures (`512×512`), 4 lights
  - `assets/slum_house.rbscene` — **59.92 MB** | 3 merged SoA batches (from 1,552 glTF nodes / 754 meshes), **111,913 verts, 127,846 tris**, 3 mats, 10 textures (`1024×1024`), 4 lights
- Source model `slum_house.zip` is **`CC-BY-4.0`** (attribution saved in `tools/asset_builder/README.md`). `alien_animation_test.zip` (`CC-BY-NC-ND-4.0`) was removed.

### Milestone 3 — C++ Reference Worker (`workers/cpp/`)
Zero-warning build (`-std=c++20 -O3 -march=native -DNDEBUG -fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic`):
- `src/arena.h` — 64B-aligned linear/bump allocator (`Permanent`, `Frame`, `Scratch`) with `O(1)` reset & rewind markers.
- `src/math_simd.h` — POD `Vec3`/`Mat4` (column-major, clip Z in `[0, 1]`), `rb_fast_rsqrt`, `rb_fast_log2`, AVX2 8-wide & SSE 4-wide helpers.
- `src/scene.h` / `src/scene.cpp` — Single-`fread` `.rbscene` loader directly into `PermanentArena` with zero-copy SoA pointer hookup & precomputed mip power-of-2 masks.
- `src/thread_pool.h` — Persistent POSIX thread pool (`--threads 1` strictly inline with zero atomics/locks; `--threads N` dynamic atomic tile queue; cache-line separated counters).
- `src/renderer.h` — SoA render targets (`depth_buf`, `color_r`, `color_g`, `color_b`), `ScreenTri` (208B, perspective pre-multiplied), exact 256B `TileBinNode` (`static_assert`).
- `src/renderer.cpp` — Full pipeline:
  1. AVX2 8-wide buffer clear (depth + linear sky gradient).
  2. AVX2 SoA vertex transform + **lock-free fused parallel Geometry + Tile Binning** using private sub-arenas carved from `FrameArena` (zero mutexes, zero atomics, zero merge pass).
  3. 2×2 quad edge-function rasterizer with Early-Z before shading.
  4. Up to **8× anisotropic filtering** (footprint hoisted once per 2×2 quad, `fast_floor_i32`, power-of-2 fast path) on albedo + matched-mip bilinear on normal map.
  5. Tangent-space normal mapping (Gram-Schmidt TBN) + Blinn-Phong lighting (hemisphere ambient + directional key + 3 attenuated point lights) + optional emissive + alpha cutout.
  6. Row-parallel FXAA post-process with fast `sqrt` gamma encoding directly into shared memory RGBA8.
- `src/main.cpp` — Wires `ShmClient`, `PermanentArena`, `Scene`, `ThreadPool`, `Renderer`; supports `--threads 0` auto-detect; reports per-pass timings & peak arena bytes in `RbAck`.
- `Makefile` — Tracks all headers including `protocol/rb_protocol.h`.

---

## 3. Locked Golden C++ Reference Numbers (`1280×720`, All Passes ON, `32×32` Tiles)

*(Full optimization guide & porting notes: [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md).)*

| Scene | Threads | Mean Frame Time | FPS | RSS (Peak) | Speedup vs Pre-Backlog |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** | 1 | **`26.610 ms`** | **37.6 FPS** | `169.9 MB` | **1.50×** *(from `39.96 ms`)* |
| **`slum_house`** | 8 | **`4.693 ms`** | **213.1 FPS** | `170.0 MB` | **1.44×** *(from `6.75 ms`)* |
| **`slum_house`** | 16 | **`3.799 ms`** | **263.2 FPS** | `170.0 MB` | **1.67×** *(from `6.33 ms`)* |
| **`test_scene`** | 1 | **`38.189 ms`** | **26.2 FPS** | `56.9 MB` | **2.31×** *(from `88.16 ms`)* |
| **`test_scene`** | 8 | **`5.786 ms`** | **172.8 FPS** | `56.9 MB` | **1.83×** *(from `10.57 ms`)* |
| **`test_scene`** | 16 | **`4.743 ms`** | **210.8 FPS** | `57.0 MB` | — |

---

## 4. Build & Run Commands

```bash
# Build
make -C host
make -C workers/cpp

# Run live (keys: 1=Aniso, 2=NormalMap, 3=FXAA, 4=AlphaCutout, Esc=Quit)
./host/build/rb_host --worker ./workers/cpp/build/rb_worker_cpp --scene assets/test_scene.rbscene --threads 8
./host/build/rb_host --worker ./workers/cpp/build/rb_worker_cpp --scene assets/slum_house.rbscene --threads 8

# Run headless + CSV
./host/build/rb_host --worker ./workers/cpp/build/rb_worker_cpp \
  --scene assets/slum_house.rbscene --headless --warmup 10 --frames 60 \
  --threads 8 --csv results/cpp_slum_8t.csv
```

---

## 5. Known Quirks & Notes

- **`slum_house` grass cutout:** In `textures/03_-_Default_baseColor.png`, the grass UV patch (`x=[1556..1824], y=[1940..2044]`) has `alpha = 0` from the original Sketchfab export. With Alpha Cutout ON (key `4`), those pixels are correctly discarded; toggling `4` OFF draws the solid card. Left as-is by user choice.
- **No golden PNG dump script yet:** Adding a quick `--dump-raw <path>` flag to `rb_host` (or a script in `scripts/diff_frames.py`) will be helpful when verifying pixel parity for C#, JS, and Rust workers.
- **Future optional C++ upgrades:** Explicit 4-wide SSE inside `rasterize_tile_job`, AVX2 `fxaa_row_job`, optional depth-only SSAO pass (hotkey `5`).

---

## 6. C++ Optimization Backlog (Before Locking Final Reference Numbers)

To make sure **nobody can say we left performance on the table in C++**, apply and benchmark these ranked optimizations in the C++ worker (`workers/cpp/`) before locking the final reference baseline:

| Priority | Optimization | File(s) | Expected Impact |
| :-: | :--- | :--- | :--- |
| **P0** | **True Early-Z before UV perspective divide & aniso setup** — Check `z < depth[pidx]` for all covered pixels in the 2×2 quad *before* computing `qu/qv/qw`, UV gradients, and `compute_aniso_params()`. Skips dead occluded quads completely in `slum_house`. | `renderer.cpp` | High (`slum_house` overdraw) |
| **P0** | **4-wide SSE shading inside the 2×2 quad** — Vectorize edge evaluation, perspective divide, interpolation, TBN dot products, and Blinn-Phong lighting across all 4 pixels of a quad (`__m128`). | `renderer.cpp`, `math_simd.h` | Very high (`raster` is 74–87% of frame time) |
| **P1** | **Hoist per-frame invariants out of the pixel loop** — Pre-normalize directional light vectors once per frame; remove unused `d0_dx..d1_dy` variables; keep `inv_255` and lighting constants in registers. | `renderer.cpp` | Low–Medium (free win) |
| **P1** | **Packed `uint32_t` texel loads + fixed-point/SIMD bilinear filter** — Replace 16 separate byte loads + float multiplies per tap with packed 32-bit loads and fast integer/SSE blending. | `renderer.cpp` | High (`test_scene` & grazing floors) |
| **P1** | **Pre-linearized / fast sRGB texture handling** — Avoid repeated `c * c` conversion per tap where possible (or store linear/LUT). | `scene.cpp`, `renderer.cpp` | Low–Medium |
| **P1** | **AVX2 8-wide FXAA + gamma LUT** — Stop recomputing `rgb_luma` 5× per pixel (or compute a luma buffer once / vectorize luma), replace 921,600 `std::sqrt` calls with a fast linear→sRGB LUT or AVX2 `_mm256_sqrt_ps`, and replace `std::round` ×4 with fast integer rounding. | `renderer.cpp` | High (`fxaa`: `5.2 ms` 1T → ~`1–1.5 ms`) |
| **P2** | **Morton / Z-order (swizzled) textures** — Store texture mips in 2D Z-order blocks (real GPU layout) so diagonal/grazing anisotropic taps hit far fewer L1/L2 cache lines. | `build_assets.py` / `scene.cpp`, `renderer.cpp` | Medium–High (grazing aniso) |
| **P2** | **Reduce thread-pool wake overhead** — Fuse the 3 mesh loops into a single `geom_bin` dispatch (drops pool wakes from 5 → 3 per frame), add a brief spin-wait before `pthread_cond_wait`, and test `32×32` vs `64×64` tiles for 16T load balancing. | `thread_pool.h`, `renderer.cpp` | Medium (`slum_house` 8T–16T) |
| **P3** | **Unified arena targets & optional AVX-512 track** — Carve `depth_buf`/`color_r`/`color_g`/`color_b` from `PermanentArena` (100% arena-backed). Keep **AVX2** as the primary fair baseline (matches C# `Avx2`), and optionally add a separate labeled `avx512` peak run since the 9700X supports it. | `renderer.cpp`, `math_simd.h` | Cleanliness / bonus peak metric |

*Note:* Every algorithmic/precision change applied to C++ (like fast sRGB LUT, fixed-point bilinear, or Morton textures) should be mirrored fairly in Rust (`unsafe`), C# (`unsafe`), and documented wherever JS cannot match it (e.g., SIMD).

### Optimization Progress Log (`1280×720`, All Passes ON, Mean Frame Time)

| Step | Optimization | `slum_house` 1T | `slum_house` 8T | `test_scene` 8T | Notes |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **0** | **Baseline** (pre-backlog) | `39.960 ms` (`25.0 FPS`) | `6.753 ms` (`148.1 FPS`) | `10.573 ms` (`94.6 FPS`) | Starting reference point |
| **1** | **P0: True Early-Z** (before UV divide & aniso setup) | `38.957 ms` (`25.7 FPS`) | `6.468 ms` (`154.6 FPS`) | `10.503 ms` (`95.2 FPS`) | Skips dead occluded quads (`-1.00 ms` 1T) |
| **2** | **P0: 4-wide SSE shading** inside 2×2 quad (`__m128`) | **`30.421 ms`** (`32.9 FPS`) | **`5.184 ms`** (`192.9 FPS`) | **`7.487 ms`** (`133.6 FPS`) | **-23.9%** 1T, **-23.2%** 8T, **-29.2%** test_scene vs baseline |
| **3** | **P1: Hoist invariants** (analytic edge steps, pre-normalized lights) | `30.688 ms` (`32.6 FPS`) | `5.426 ms` (`184.3 FPS`) | `7.427 ms` (`134.6 FPS`) | Neutral (within jitter); cleaner code & zero dead `edge_fn` calls |
| **4** | **P1: Packed `uint32_t` texel loads + fixed-point SSE bilinear** | `29.280 ms` (`34.2 FPS`) | `5.096 ms` (`196.3 FPS`) | `6.466 ms` (`154.7 FPS`) | **-1.41 ms** 1T, **-0.96 ms (-12.9%)** on grazing `test_scene`! |
| **5** | **P1: AVX2 8-wide FXAA + vectorized gamma** (`_mm256_sqrt_ps`) | `25.748 ms` (`38.8 FPS`) | `4.801 ms` (`208.3 FPS`) | `5.893 ms` (`169.7 FPS`) | **-3.53 ms** 1T; broke **200 FPS** on `slum_house` 8T! |
| **6** | **P2: Spin-wait thread pool** (`_mm_pause` + `seq_cst` wake) | *(unchanged — 1T inline)* | **`4.413 ms`** (`226.6 FPS`) | `6.103 ms` (`163.9 FPS`) | `slum_house` 8T **-0.12 ms**, p99 **`4.86 ms`** (down from `5.31 ms`); 16T = `3.730 ms` (`268.1 FPS`) |
| **7** | **P2: Tile size `32×32` vs `64×64`** (920 vs 240 tiles) | `25.915 ms` (`38.6 FPS`) | `4.585 ms` (`218.1 FPS`) | **`5.684 ms`** (`175.9 FPS`) | **Kept `32×32`**: 16T best **`3.647 ms`** (`274.2 FPS`); `test_scene` **-0.42 ms** |
| **8** | **P2: `4×4` Morton Z-order textures** *(tested & reverted)* | `26.861 ms` (`37.2 FPS`) | `4.851 ms` (`206.1 FPS`) | `6.546 ms` (`152.8 FPS`) | **Reverted** (+0.24–0.95 ms slower): extra addr math > cache win on Ryzen 9700X L1/L2 |

---

## 7. Recommended Next Session Pickup

1. **Milestone 5 — C# Worker (`workers/csharp/`, `.NET 10.0.116`)** *(toolchain already installed!)*
   - Shared SHM client (`MemoryMappedFile` + pipe FDs) & `.rbscene` loader.
   - **Two renderer variants:** `RendererSafe.cs` (zero `unsafe`, `Span<T>`, `Vector256`/`Vector128`, `Parallel.For`) and `RendererUnsafe.cs` (`NativeMemory.AlignedAlloc`, raw pointers, `Avx2`/`Fma`, `Parallel.For`), both supporting `--threads N` and mirroring [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md).
2. **Milestone 6 — JavaScript Worker (`workers/js/`, Node.js `v22.22.1`)** *(toolchain already installed!)*
   - Tiny N-API C addon (~60 lines) exposing `shm_open`/`mmap` as a `Uint8Array`.
   - Flat `TypedArray` SoA renderer mirroring `renderer.cpp`, plus optional `worker_threads` + `SharedArrayBuffer` for `--threads N`.
3. **Milestone 4 — Rust Worker (`workers/rust/`)** *(install `rustup`/Cargo first)*
   - Shared harness + `renderer_safe.rs` (zero `unsafe`) and `renderer_unsafe.rs` (raw pointers, `get_unchecked`, `std::arch` AVX2), both supporting `--threads N`.
4. **Milestone 7 — Scripts (`scripts/run_bench.py`, `diff_frames.py`, `plot_results.py`)**
   - Full sweep across languages, variants, and thread counts (`1, 2, 4, 8, 16`) with pixel-parity checks and charts.
