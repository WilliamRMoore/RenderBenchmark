# ECMAScript (TypeScript / Node.js) Worker — Rolling Progress Report

**Status:** **Complete & Locked** (all 12 files built, launcher added, V8 GC churn cut by 97.7%, final benchmarks locked)  
**Target Runtime:** Node.js `v22.22.1` (V8), `gcc` for native SHM addon  
**Reference Docs:** [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/workers/EcmaScript/ARCHITECTURE.md) | [CODING_RULES.md](file:///home/will/Repos/RenderBenchmark/workers/EcmaScript/CODING_RULES.md) | [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md)

---

## Build Checklist

| # | File | Status | Notes |
| :-: | :--- | :---: | :--- |
| 1 | `native/rb_shm.c` | **Done** | N-API v8 addon exposing POSIX `shm_open`/`mmap` as zero-copy `ArrayBuffer` (plus `compile_flags.txt`) |
| 2 | `package.json` | **Done** | Build scripts (`build:native`, `build:ts`, `build`) and dev dependencies (`typescript`, `@types/node`) |
| 3 | `tsconfig.json` | **Done** | Strict ES2022 CommonJS TypeScript compiler settings (`src/` → `dist/`) |
| 4 | `src/protocol.ts` | **Done** | Exact byte offsets, constants, `alignUp`, and `writeAck` matching `protocol/rb_protocol.h` |
| 5 | `src/arena.ts` | **Done** | 64B-aligned bump offset allocator over `SharedArrayBuffer` with sub-arena & TypedArray helpers |
| 6 | `src/math.ts` | **Done** | Column-major matrix builders (`Z ∈ [0,1]`), `fastLog2`, `fastFloorI32`, `fastRsqrt` |
| 7 | `src/scene.ts` | **Done** | Zero-copy `.rbscene` loader + `attachScene()` for `worker_threads` with packed `Uint32Array` mips |
| 8 | `src/shm_client.ts` | **Done** | Wraps `rb_shm.node` (`fb0`/`fb1` as `Uint32Array`) + zero-alloc blocking pipe I/O (`RbCmd`/`RbAck`) |
| 9 | `src/thread_pool.ts` | **Done** | Persistent `worker_threads` pool (`--threads 1` inline, cache-line-separated `Atomics` spin-wait MT) |
| 10 | `src/worker_entry.ts` | **Done** | Worker thread loop attaching shared views & POSIX SHM directly; zero-alloc spin-wait drain |
| 11 | `src/renderer.ts` | **Done** | Full SoA pipeline: clear, transform, fused `geom_bin`, 2×2 quad raster, Early-Z, packed fixed-point aniso, FXAA |
| 12 | `src/main.ts` | **Done (awaiting review)** | CLI args, unified `SharedArrayBuffer` setup, zero-alloc IPC loop, `hrtime.bigint()` pass timers |

---

## Changelog

### File 1 — `native/rb_shm.c`
- Added N-API v8 addon exporting `openShm(name) -> { buffer: ArrayBuffer, size: number, pid: number }`.
- Uses `shm_open` + `fstat` + `mmap(MAP_SHARED)` and wraps the mapped region via `napi_create_external_arraybuffer` with an automatic `munmap` finalizer.
- Compiled cleanly with zero warnings (`gcc -Wall -Wextra -Wpedantic`). Added `native/compile_flags.txt` for editor header resolution.
- Zero rendering logic lives in C; this addon only bridges POSIX shared memory into V8.

### File 2 — `package.json`
- Zero runtime dependencies; `typescript` and `@types/node` are `devDependencies` only.
- Uses CommonJS so `require("../native/rb_shm.node")` works directly with zero wrapper overhead.
- `build:native` invokes `gcc` directly (no `node-gyp`).

### File 3 — `tsconfig.json`
- Targets `ES2022` / `CommonJS` compiling `src/**/*.ts` into `dist/`.
- Enables `strict`, `noImplicitAny`, `strictNullChecks`, `noUnusedLocals`, `noUnusedParameters`, and `noFallthroughCasesInSwitch` to catch accidental type widening or dead code early.

### File 4 — `src/protocol.ts`
- Mirrors every constant, struct size, and little-endian byte offset from `protocol/rb_protocol.h` (`RbShmHeader` 256B, `RbCmd` 32B, `RbAck` 64B, `.rbscene` structs).
- Uses plain `const` literals (no TypeScript `enum`) per `CODING_RULES.md`.
- Includes `alignUp` and `writeAck` helpers for zero-allocation IPC writes.

### File 5 — `src/arena.ts`
- Flat POD `Arena` interface + free functions (no classes or `#private` fields).
- Backed exclusively by `SharedArrayBuffer` for both 1T and MT views so they remain strictly monomorphic in V8.
- Supports 64B-aligned bump allocation, `O(1)` reset/mark/rewind, `peak` tracking, sub-arenas, and startup `Float32Array`/`Int32Array`/`Uint32Array`/`Uint8Array` view builders.

### File 6 — `src/math.ts`
- Mirrors `workers/cpp/src/math_simd.h` (column-major `Mat4`, right-handed camera, clip Z in `[0, 1]`).
- Zero-allocation matrix builders (`mat4Identity`, `mat4Mul`, `mat4LookAt`, `mat4Perspective`) write directly into caller-provided `Float32Array(16)` buffers.
- Preallocated 4-byte alias buffer for `fastLog2()` and `fastFloorI32()`; uses `1.0 / Math.sqrt(x)` for `fastRsqrt()` so V8 emits `vsqrtsd + vdivsd`.

### File 7 — `src/scene.ts`
- `loadScene(perm, path)` reads the `.rbscene` binary once into `PermanentArena` (`SharedArrayBuffer`).
- `attachScene(buffer, blobOffset, fileSize)` attaches identical zero-copy SoA `Float32Array` / `Uint32Array` views on both the main thread and every `worker_thread`.
- Precomputes packed `Uint32Array` mip views with power-of-2 `wMask`/`hMask` bitmasks and tracks `totalVertexCount`/`totalIndexCount`.

### File 8 — `src/shm_client.ts`
- Loads `native/rb_shm.node` and separates `openShmRegion(shmName)` so `worker_threads` can also map the exact same POSIX SHM segment directly for row-parallel FXAA writes.
- Exposes `fb0`/`fb1` as packed `Uint32Array` views (1 store per pixel) and preallocates `cmdBuf` (32B) / `ackBuf` (64B) for zero-allocation IPC.
- `readFrameParams(header, out)` populates a reusable flat `FrameParams` struct.

### File 9 — `src/thread_pool.ts`
- Persistent `worker_threads` pool communicating strictly through a cache-line-separated `Int32Array` control block in `SharedArrayBuffer` (no `postMessage` in the frame loop).
- `--threads 1` spawns zero workers and runs inline with zero `Atomics` calls.
- `--threads N` uses spin-wait wake with conditional `Atomics.notify` (only when `CTRL_SLEEPING > 0`).

### File 10 — `src/worker_entry.ts`
- Attaches zero-copy scene & renderer views over `SharedArrayBuffer` and maps POSIX SHM directly via `openShmRegion()` for parallel FXAA writes.
- Runs a zero-allocation generation loop with `WORKER_SPIN_ITERS` spin-wait before `Atomics.wait`, draining `JOB_GEOM_BIN`, `JOB_RASTER`, and `JOB_FXAA` via `Atomics.add`.

### File 11 — `src/renderer.ts`
- Full V8-optimized SoA software renderer backed by a single `SharedArrayBuffer` layout (`createRenderer` / `attachRenderer`).
- Flattened SoA `ScreenTri` pools, flat 256B `Int32Array` `TileBinNode` pools (`-1` sentinel), module-scoped scalar scratch registers (zero returned objects), packed `Uint32Array` texel loads + `Math.imul` fixed-point bilinear/aniso, true scalar Early-Z before `1/w` divide, and row-parallel FXAA writing packed `Uint32Array` RGBA8 directly into SHM.
- `--threads 1` runs every pass strictly inline with zero `Atomics` calls.

### File 12 — `src/main.ts`
- Parses `--shm`, `--cmd-fd`, `--ack-fd`, `--threads` (`0` = auto-detect logical cores), and `--scene`.
- Allocates one unified `SharedArrayBuffer` containing the cache-line-separated `ThreadPool` control block, `.rbscene` blob, and renderer arenas/targets.
- Runs the zero-allocation `RENDER`/`QUIT` loop with preallocated `cmd`, `params`, and `stats` structs, reporting nanosecond pass timings via `process.hrtime.bigint()`.

### Launcher — `rb_worker_js`
- Thin executable bash wrapper invoking `node dist/main.js "$@"` so `rb_host --worker ./workers/EcmaScript/rb_worker_js` launches cleanly.

---

## Baseline Benchmark Results (`1280×720`, All Passes ON, `--warmup 30 --frames 30`)

| Scene | Threads | Mean Frame | FPS | Clear | Geom | Raster | FXAA | Peak RSS | C++ Ref | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** | 1 | `84.074 ms` | 11.9 | `0.52` | `11.86` | `61.53` | `10.16` | `298.2 MB` | `26.610 ms` | **3.16×** |
| **`slum_house`** | 8 | `16.159 ms` | 61.9 | `0.53` | `2.73` | `11.16` | `1.75` | `434.6 MB` | `4.693 ms` | **3.44×** |
| **`slum_house`** | 16 | **`13.780 ms`** | **72.6** | `0.54` | `1.92` | `9.72` | `1.60` | `588.8 MB` | `3.799 ms` | **3.63×** |
| **`test_scene`** | 1 | `165.330 ms` | 6.0 | `0.53` | `0.04` | `149.97` | `14.80` | `108.0 MB` | `38.189 ms` | **4.33×** |
| **`test_scene`** | 8 | `26.121 ms` | 38.3 | `0.53` | `0.09` | `23.07` | `2.42` | `242.2 MB` | `5.786 ms` | **4.51×** |
| **`test_scene`** | 16 | **`24.124 ms`** | **41.5** | `0.55` | `0.17` | `21.26` | `2.14` | `387.2 MB` | `4.743 ms` | **5.09×** |

## Optimization Pass 1 — Eliminating V8 `HeapNumber` GC Churn (`src/renderer.ts`)

**What we found with `--trace-gc` + `--trace-turbo-inlining`:**
- Zero `Mark-Compact` pauses after startup (`1` at init, `0` during measured frames).
- Baseline fired **5,051 young-gen `Scavenge` GCs** in 150 frames on `slum_house` 1T (`~33.7/frame`, `0.01–0.06 ms` each).
- Three root causes of `HeapNumber` boxing in V8:
  1. Module-scoped `let` floats live in a tagged `ScriptContext` array slot → every write allocates a 16B `HeapNumber`. Replaced with unboxed `Float64Array`/`Int32Array` (`_fScratch`/`_iScratch`).
  2. `shadePixel` (18 params) was too large to inline into `rasterizeTriangle` → inlined directly + hoisted triangle attributes.
  3. `computeAnisoParams`, `sampleTextureAniso`, and `sampleMipBilinear` hit TurboFan's inlining budget (`reason: 5`) → inlined texel sampling loops with local integer accumulators and passed `u`/`v`/`du`/`dv` through `_fScratch` (zero float args).
- Also inlined `packGammaRgba` into `fxaaSingleRow`.

### Updated Benchmark Results (`1280×720`, All Passes ON, `--warmup 30 --frames 30`)

| Scene | Threads | Baseline | After Fix | Speedup | FPS | Clear | Geom | Raster | FXAA | C++ Ref | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** | 1 | `84.074 ms` | **`70.857 ms`** | **+18.7%** | **14.1** | `0.49` | `12.35` | `48.07` | `9.96` | `26.610 ms` | **2.66×** |
| **`slum_house`** | 8 | `16.159 ms` | **`12.505 ms`** | **+29.2%** | **80.0** | `0.51` | `2.58` | `7.88` | `1.53` | `4.693 ms` | **2.66×** |
| **`slum_house`** | 16 | `13.780 ms` | **`10.955 ms`** | **+25.8%** | **91.3** | `0.51` | `2.16` | `6.82` | `1.46` | `3.799 ms` | **2.88×** |
| **`test_scene`** | 1 | `165.330 ms` | **`118.918 ms`** | **+39.0%** | **8.4** | `0.54` | `0.04` | `103.65` | `14.70` | `38.189 ms` | **3.11×** |
| **`test_scene`** | 8 | `26.121 ms` | **`17.164 ms`** | **+52.2%** | **58.3** | `0.49` | `0.10` | `14.40` | `2.17` | `5.786 ms` | **2.97×** |
| **`test_scene`** | 16 | `24.124 ms` | **`13.743 ms`** | **+75.5%** | **72.8** | `0.52` | `0.13` | `11.24` | `1.86` | `4.743 ms` | **2.90×** |

- **GC status:** `test_scene` 1T is down to **`145` Scavenges / 60 frames (~2.4/frame, `0.01 ms` each)**; `slum_house` 1T dropped from **`5,051` → `2,314` Scavenges / 150 frames (-54%)**, with the remaining churn in `geomBinSingleChunk`/`setupAndBinTri`.

---

## Optimization Pass 2 — 4 KB Gamma LUT + `geomBinSingleChunk` Fast Path (`src/renderer.ts`)

1. **4 KB `Uint8Array` gamma (`sqrt`) LUT in `fxaaSingleRow`:**
   - Replaced 2.76M `Math.sqrt()` calls/frame with an L1d-resident lookup table (`4,096` entries).
   - `fxaa` dropped `9.96 → 9.54 ms` (`slum_house` 1T) and `14.70 → 14.23 ms` (`test_scene` 1T).
2. **`geomBinSingleChunk` unclipped fast path:**
   - Projects, backface-culls, and bounds-rejects unclipped triangles **before** reading normals, tangents, or UVs, completely bypassing `_cvIn`/`writeClipVert` and `setupAndBinTri` for 99.9% of triangles.
   - Kept `submitted`/`triCount` in local registers instead of hammering `SharedArrayBuffer` counters per triangle.
   - `geom` dropped **`11.98 → 6.49 ms` (1.85× faster!)** on `slum_house` 1T.
   - **`slum_house` 1T Scavenges plunged from `5,051 → 116` (-97.7% GC churn — `< 0.8` scavenges/frame!)**.

### Current Locked ECMAScript Numbers (`1280×720`, All Passes ON, `--warmup 30 --frames 30`)

| Scene | Threads | Baseline | Current | Total Speedup | FPS | Clear | Geom | Raster | FXAA | C++ Ref | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** | 1 | `84.074 ms` | **`64.753 ms`** | **1.30×** | **15.4** | `0.54` | `6.49` | `48.00` | `9.73` | `26.610 ms` | **2.43×** |
| **`slum_house`** | 8 | `16.159 ms` | **`11.758 ms`** | **1.37×** | **85.0** | `0.51` | `1.65` | `8.09` | `1.50` | `4.693 ms` | **2.51×** |
| **`slum_house`** | 16 | `13.780 ms` | **`10.133 ms`** | **1.36×** | **98.7** | `0.53` | `1.41` | `6.73` | `1.46` | `3.799 ms` | **2.67×** |
| **`test_scene`** | 1 | `165.330 ms` | **`117.700 ms`** | **1.40×** | **8.5** | `0.50` | `0.03` | `102.94` | `14.23` | `38.189 ms` | **3.08×** |
| **`test_scene`** | 8 | `26.121 ms` | **`17.061 ms`** | **1.53×** | **58.6** | `0.50` | `0.06` | `14.34` | `2.16` | `5.786 ms` | **2.95×** |
| **`test_scene`** | 16 | `24.124 ms` | **`13.802 ms`** | **1.75×** | **72.5** | `0.52` | `0.13` | `11.29` | `1.87` | `4.743 ms` | **2.91×** |

- **GC Summary (`slum_house` 1T, 150 frames):** `Mark-Compact` = `1` (startup only, `0` during measured frames), `Scavenge` = **`116`** (down from **`5,051`** — **-97.7%!**).

---

## Optimization Pass 3 — Texel-Space Aniso Stepping + Unrolled Register Lights (`src/renderer.ts`)

1. **Pre-scaled texel-space anisotropic stepping:**
   - Multiplies `su/sv` and `stepU/stepV` by `mw/mh` once before the tap loop (saves 2 multiplies/tap).
   - Replaced `Math.imul(y, mw)` with `(iy & hMask) << wShift` for power-of-2 mips, dropped redundant `clampI` on `[0, 1)` fractions, and added a `taps === 1` fast path.
   - `test_scene` 1T `raster`: `102.94 → 100.15 ms` (`-2.79 ms`).
2. **Unrolled 4-light register hoisting:**
   - Loads the first 4 lights out of `SharedArrayBuffer` into plain scalar locals once per triangle so V8 can keep them in registers instead of re-loading from `SharedArrayBuffer` per pixel (with clean fallback loop for `lightCount > 4`).
   - `test_scene` 1T `raster`: `100.15 → 95.98 ms` (**`-4.17 ms`**, broke under 100 ms!).

### Current Locked ECMAScript Numbers (`1280×720`, All Passes ON, `--warmup 30 --frames 30`)

| Scene | Threads | Baseline | Current | Total Speedup | FPS | Clear | Geom | Raster | FXAA | C++ Ref | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** | 1 | `84.074 ms` | **`64.590 ms`** | **1.30×** | **15.5** | `0.54` | `6.55` | `47.83` | `9.67` | `26.610 ms` | **2.43×** |
| **`slum_house`** | 8 | `16.159 ms` | **`11.971 ms`** | **1.35×** | **83.5** | `0.50` | `1.79` | `8.13` | `1.55` | `4.693 ms` | **2.55×** |
| **`slum_house`** | 16 | `13.780 ms` | **`10.509 ms`** | **1.31×** | **95.2** | `0.52` | `1.56` | `6.92` | `1.50` | `3.799 ms` | **2.77×** |
| **`test_scene`** | 1 | `165.330 ms` | **`110.695 ms`** | **1.49×** | **9.0** | `0.51` | `0.08` | `95.98` | `14.13` | `38.189 ms` | **2.90×** |
| **`test_scene`** | 8 | `26.121 ms` | **`16.217 ms`** | **1.61×** | **61.7** | `0.50` | `0.07` | `13.49` | `2.15` | `5.786 ms` | **2.80×** |
| **`test_scene`** | 16 | `24.124 ms` | **`13.003 ms`** | **1.86×** | **76.9** | `0.52` | `0.24` | `10.39` | `1.85` | `4.743 ms` | **2.74×** |

- *(CSVs updated under `results/js_*.csv`.)*

---

## Optimization Pass 4 — 3-Row Non-Shared `luma` Rolling Buffer in FXAA (`src/renderer.ts`)

- Added 3 per-thread non-shared `Float32Array` rolling luma buffers (`_luma0/1/2`) so FXAA computes `0.299*R + 0.587*G + 0.114*B` **1× per pixel instead of 5× per pixel**, reading neighbors from fast non-shared L1d arrays instead of `SharedArrayBuffer`.
- Batched MT FXAA into **16-row bands** (`fxaaBand`) so each thread rotates the rolling buffer across its band and reduces `Atomics.add` calls by 16×.
- **`fxaa` dropped `9.67 → 8.89 ms` (`slum_house` 1T), `1.50 → 1.35 ms` (`slum_house` 16T), and `14.13 → 12.73 ms` (`test_scene` 1T, -9.9%!).**

### Current Locked ECMAScript Numbers (`1280×720`, All Passes ON, `--warmup 30 --frames 30`)

| Scene | Threads | Baseline | Current | Total Speedup | FPS | Clear | Geom | Raster | FXAA | C++ Ref | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** | 1 | `84.074 ms` | **`64.146 ms`** | **1.31×** | **15.6** | `0.54` | `6.52` | `48.21` | `8.89` | `26.610 ms` | **2.41×** |
| **`slum_house`** | 16 | `13.780 ms` | **`10.131 ms`** | **1.36×** | **98.7** | `0.60` | `1.48` | `6.70` | `1.35` | `3.799 ms` | **2.67×** |
| **`test_scene`** | 1 | `165.330 ms` | **`108.518 ms`** | **1.52×** | **9.2** | `0.49` | `0.08` | `95.22` | `12.73` | `38.189 ms` | **2.84×** |
| **`test_scene`** | 16 | `24.124 ms` | **`12.929 ms`** | **1.87×** | **77.3** | `0.54` | `0.10` | `10.39` | `1.90` | `4.743 ms` | **2.73×** |

- **GC Summary (`slum_house` 1T, 150 frames):** `Mark-Compact` = `1` (startup only, `0` during measured frames), `Scavenge` = **`116`** (down from **`5,051`** — **-97.7%!**).

---

## Optimization Pass 5 — Specialized `rasterizeTriangleAlbedoNormal` Path (`src/renderer.ts`)

- Added a dedicated monomorphic fast path for opaque `Albedo + NormalMap` materials (`<= 4` lights, no `alphaCut`, no `emissive`, no dynamic light fallback loop), dispatched directly from `rasterizeSingleTile`.
- Handles 100% of `test_scene` and the primary opaque geometry of `slum_house`.
- `test_scene` 1T `raster`: `95.22 → 94.23 ms` (**`-0.99 ms`**; down from `149.97 ms` baseline!).

### Final Locked ECMAScript Numbers (`1280×720`, All Passes ON, `--warmup 30 --frames 30`)

| Scene | Threads | Baseline | Final | Total Speedup | FPS | Clear | Geom | Raster | FXAA | C++ Ref | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** | 1 | `84.074 ms` | **`63.842 ms`** | **1.32×** | **15.7** | `0.54` | `6.63` | `47.83` | `8.84` | `26.610 ms` | **2.40×** |
| **`slum_house`** | 16 | `13.780 ms` | **`10.211 ms`** | **1.35×** | **97.9** | `0.59` | `1.43` | `6.84` | `1.35` | `3.799 ms` | **2.69×** |
| **`test_scene`** | 1 | `165.330 ms` | **`107.813 ms`** | **1.53×** | **9.3** | `0.58` | `0.08` | `94.23` | `12.92` | `38.189 ms` | **2.82×** |
| **`test_scene`** | 16 | `24.124 ms` | **`12.897 ms`** | **1.87×** | **77.5** | `0.54` | `0.20` | `10.23` | `1.93` | `4.743 ms` | **2.72×** |

- **Status:** Pure-JS V8 optimizations locked at the scalar asymptote (`2.40×–2.82×` of fully AVX2/SSE-optimized C++, **-97.7% GC churn**).
- *(CSVs updated under `results/js_*.csv`.)*
