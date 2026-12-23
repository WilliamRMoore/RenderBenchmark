# RenderBenchmark — ECMAScript (TypeScript / Node.js / V8) Worker Architecture

This document is the blueprint for building the **TypeScript → JavaScript (Node.js `v22.22.1` / V8)** software renderer worker inside `workers/EcmaScript/` (`src/*.ts` compiled via `tsc` to `dist/*.js`). Coding standards, zero-allocation rules, monomorphism, and V8 TurboFan guidelines live in [CODING_RULES.md](file:///home/will/Repos/RenderBenchmark/workers/EcmaScript/CODING_RULES.md). It mirrors the locked **C++ reference renderer** ([workers/cpp/](file:///home/will/Repos/RenderBenchmark/workers/cpp/) and [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md)) as closely as possible so the benchmark stays apples-to-apples and gives V8 the absolute best chance to shine.

---

## 1. Runtime Units & Process Topology

Like the C++ worker, there are **zero network servers or extra daemons**. At runtime, `rb_host` spawns one Node.js worker process which writes RGBA8 pixels directly into POSIX shared memory through a **tiny N-API C addon** (~60 lines of C using Node's built-in `node_api.h` — zero npm dependencies).

```mermaid
flowchart LR
    subgraph Host["Host Process (C++ / SDL2)"]
        H["rb_host"]
    end

    subgraph Shared["OS IPC"]
        SHM["POSIX Shared Memory (256B Header + 2x RGBA8 Buffer)"]
        PIPE["Control Pipes (--cmd-fd / --ack-fd)"]
    end

    subgraph JSWorker["Node.js Worker Process (workers/EcmaScript)"]
        ADDON["native/rb_shm.node (~60 LOC N-API mmap)"]
        MAIN["src/main.js (IPC Loop & Timing)"]
        POOL["src/thread_pool.js (N-1 worker_threads)"]
        REN["src/renderer.js (Flat TypedArray SoA Pipeline)"]
        SAB["SharedArrayBuffer (Scene + Targets + FrameArena)"]

        ADDON -- "zero-copy ArrayBuffer" --> MAIN
        MAIN -- "dispatches via Atomics" --> POOL
        MAIN -- "1T inline / MT worker #0" --> REN
        POOL -- "tiles & bins" --> REN
        REN <-- "Float32Array / Uint32Array views" --> SAB
        REN -- "FXAA writes RGBA8" --> ADDON
    end

    H -- "maps R/W" --> SHM
    SHM <-- "shm_open + mmap" --> ADDON
    H <-- "RbCmd (32B) / RbAck (64B)" --> PIPE
    PIPE <-- "fs.readSync / writeSync" --> MAIN
```

### Why a Tiny N-API Addon?
- Node.js has no built-in `shm_open()` / `mmap()` API.
- A ~60-line C addon (`native/rb_shm.c`) compiled with `gcc -shared -fPIC` exposes the mapped POSIX shared memory as a zero-copy `ArrayBuffer` (wrapped in `Uint8Array` / `Uint32Array` / `DataView`).
- **No rendering happens in C** — the addon only does `shm_open`, `fstat`, `mmap`, `munmap`, and `close`.

---

## 2. Single-Frame Data Flow (Mirrors C++ 1:1)

Zero JS objects, arrays, closures, or strings may be allocated inside `renderFrame()`. All hot buffers are preallocated views over `ArrayBuffer` / `SharedArrayBuffer`.

```mermaid
flowchart TD
    INIT["Startup: Load .rbscene into SharedArrayBuffer + Init TypedArray Arenas + Spawn N-1 worker_threads"] --> WAIT["Wait for RbCmd(RENDER, write_buf_idx)"]

    WAIT --> RESET["1. Frame Reset (O(1) arena cursor = 0 + Clear depth & sky gradient)"]
    RESET --> XFORM["2. Transform ALL Meshes (flat SoA clipX/Y/Z/W in ScratchArena)"]
    XFORM --> GEOMBIN["3. Fused Single geom_bin Dispatch (private sub-arena per thread, zero locks)"]
    GEOMBIN --> LIGHTS["4. Prepare Lights (pre-normalize directional lights once per frame)"]
    LIGHTS --> RAST["5. Tile-Parallel 2x2 Quad Rasterizer (32x32 tiles, dynamic Atomics queue)"]
    RAST --> EARLYZ["5a. True Early-Z (reject occluded pixels BEFORE 1/w divide & aniso setup)"]
    EARLYZ --> ANISO["5b. Quad UV Jacobian + AnisoParams (hoisted once per 2x2 quad)"]
    ANISO --> TEX["5c. Packed Uint32Array Bilinear (fixed-point integer blend, up to 8x aniso)"]
    TEX --> SHADE["5d. Specialized Material Shader (Normal Map TBN + Blinn-Phong + Emissive)"]
    SHADE --> FXAA["6. Row-Parallel FXAA (flat-region skip + fast sqrt gamma -> SHM RGBA8)"]
    FXAA --> ACK["7. Send RbAck(DONE, total_ns, clear_ns, geom_ns, raster_ns, fxaa_ns, arena_peak)"]
    ACK --> WAIT
```

---

## 3. Memory Layout (`SharedArrayBuffer` & `TypedArray` Views)

When `--threads 1`, `ArrayBuffer` or `SharedArrayBuffer` can be used (using `SharedArrayBuffer` unconditionally keeps one clean code path; on Node.js there is no COOP/COEP restriction).

```mermaid
flowchart LR
    subgraph SHM["POSIX Shared Memory (via rb_shm.node)"]
        HDR["RbShmHeader (256 B, DataView)"]
        FB0["Framebuffer 0 (Uint32Array, W*H)"]
        FB1["Framebuffer 1 (Uint32Array, W*H)"]
    end

    subgraph SAB["Preallocated SharedArrayBuffer (Single Startup Alloc)"]
        PERM["PermanentArena (.rbscene raw bytes -> zero-copy Float32Array/Uint32Array SoA views)"]
        TARGETS["SoA Render Targets (depthBuf, colorR, colorG, colorB — Float32Array[W*H])"]
        FRAME["FrameArena (SoA ScreenTri arrays + TileBinNode linked blocks + per-thread sub-arenas)"]
        SCRATCH["ScratchArena (clipX/Y/Z/W + meshVoff + prepared lights)"]
        SYNC["ThreadPool Control Block (Int32Array: nextItem, done, generation, sleeping, quit)"]
    end
```

### Critical JS Difference vs C++: **SoA `ScreenTri` Instead of Struct Array**
In C++, `ScreenTri` is a 208-byte POD struct stored contiguously (`ScreenTri tris[]`).
In JavaScript, an array of `{ sx: [...], sy: [...] }` objects would cause catastrophic GC & pointer-chasing overhead.
**Instead, flatten `ScreenTri` into SoA `Float32Array` / `Int32Array` / `Uint32Array` pools** inside `FrameArena` (one array per attribute, indexed by `triIdx`):
- `sx0[], sy0[], sz0[], sx1[], sy1[], sz1[], sx2[], sy2[], sz2[]`
- `invW0[], invW1[], invW2[], uOw0[], vOw0[], ...`
- `wxOw0..2[], wyOw0..2[], wzOw0..2[]`
- `nxOw0..2[], nyOw0..2[], nzOw0..2[]`
- `txOw0..2[], tyOw0..2[], tzOw0..2[], tanW[]`
- `minX[], maxX[], minY[], maxY[]` (`Int32Array`)
- `invArea[]` (`Float32Array`), `matIdx[]` (`Uint32Array`)

Same for `TileBinNode`: a single flat `Int32Array` of 64-int blocks (`[count, idx0..idx61, nextNodeOffset]` — 256 bytes exact, matching C++!).

---

## 4. Exact File Breakdown (`workers/EcmaScript/`)

Keep the layout small and mirrored 1:1 with `workers/cpp/`:

| File | Responsibility |
| :--- | :--- |
| `package.json` | Module config + `build` script (`tsc` + compile `native/rb_shm.node`). |
| `tsconfig.json` | `strict: true`, `target: "ES2022"`, `outDir: "dist"`, `rootDir: "src"`. |
| `native/rb_shm.c` | ~60-line N-API C addon: `openShm(name)` → `{ buffer: ArrayBuffer, size, pid }`, `closeShm()`. Compiled directly with `gcc -shared -fPIC` against Node's headers (no `node-gyp` required if Node headers are present, or tiny Makefile). |
| `src/protocol.ts` | Constants mirroring [protocol/rb_protocol.h](file:///home/will/Repos/RenderBenchmark/protocol/rb_protocol.h): magic numbers, `RB_FLAG_*`, `RB_PASS_*`, `RB_CMD_*`, `RB_ACK_*`, `RbShmHeader` offsets, `RbCmd`/`RbAck` readers/writers. |
| `src/arena.ts` | Linear/bump offset allocator over `SharedArrayBuffer` with 64B alignment (`alignUp`), `reset()`, `mark()`, `rewind()`, and `allocFloat32/Int32/Uint32` helpers. |
| `src/math.ts` | Flat helper functions: `mat4LookAt`, `mat4Perspective`, `mat4Mul`, `fastRsqrt` (IEEE-754 `Float32Array`/`Uint32Array` bit-cast or `1/Math.sqrt(x)` — **benchmark both in V8!**), `fastLog2`, `clamp`, `saturate`, `lerp`, `fastFloorI32`. |
| `src/scene.ts` | Loads `.rbscene` via `fs.readFileSync` directly into a `SharedArrayBuffer`, validates header magic/version/size, and builds zero-copy `Float32Array` / `Uint32Array` SoA views for meshes, mip offset tables (`wMask`, `hMask`, `pixelBase`), materials, and lights. |
| `src/shm_client.ts` | Opens POSIX SHM via `rb_shm.node`, creates typed views for `RbShmHeader` and `fb0`/`fb1` (`Uint32Array`), and handles blocking pipe I/O (`fs.readSync` / `fs.writeSync` on `--cmd-fd` / `--ack-fd`). |
| `src/thread_pool.ts` | Persistent `worker_threads` pool backed by `SharedArrayBuffer` + `Int32Array` control block. **When `--threads 1`, spawns ZERO workers and executes inline with zero `Atomics`.** When `N >= 2`, spins briefly (`Atomics.load`) before falling back to `Atomics.wait` / `Atomics.notify`. |
| `src/worker_entry.ts` | Worker thread loop: attaches typed views to the shared `SharedArrayBuffer` + SHM buffer once at startup, waits on generation counter, drains dynamic tile/chunk/row work via `Atomics.add`, signals completion. |
| `src/renderer.ts` | Full pipeline mirroring `workers/cpp/src/renderer.cpp`: Clear, Transform, Fused `geom_bin`, PreparedLights, 32×32 tile 2×2 quad rasterizer, True Early-Z, Aniso sampler (packed `Uint32Array` fixed-point bilinear), specialized material shading, FXAA → SHM `Uint32Array`. |
| `src/main.ts` | Parses CLI args (`--shm`, `--cmd-fd`, `--ack-fd`, `--threads`, `--scene`), initializes `ShmClient`, `Scene`, `ThreadPool`, `Renderer`, writes `worker_pid` to SHM header, and runs the `RENDER`/`QUIT` loop reporting nanosecond pass timings via `process.hrtime.bigint()`. |

---

## 5. Target Optimizations (Mirroring C++ + V8-Specific Rules)

Every single optimization below maps directly from [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md) to what **actually works in V8**:

### A. Port Directly From C++ (Keep All of These!)

| # | C++ Optimization | ECMAScript / V8 Implementation | Expected Impact |
| :-: | :--- | :--- | :--- |
| **1** | **Linear Bump Arenas (0 frame allocs)** | `SharedArrayBuffer` + integer `offset` cursor; `reset()` sets `offset = 0`. Zero `{}` / `[]` / `new` inside `renderFrame()`. | **Massive** (eliminates GC pauses!) |
| **2** | **SoA Layout Everywhere** | Separate `Float32Array` for `posX`, `posY`, `posZ`, `depthBuf`, `colorR/G/B`, and **flattened SoA `ScreenTri`**. | **Very High** (cache locality + TurboFan bounds/hoist wins) |
| **3** | **Power-of-2 Mip Masks** | Precompute `wMask = w - 1`, `hMask = h - 1`; wrap with `(ix & wMask) \| 0` instead of `% width`. | **High** (avoids integer division) |
| **4** | **Lock-Free Fused `geom_bin`** | One private sub-arena per worker thread; transform all meshes first into contiguous `clipX/Y/Z/W`, then **1 single dispatch** across all meshes (`5 → 3` pool wakes!). | **Very High** (multi-threaded scaling) |
| **5** | **True Early-Z Before `1/w` & Aniso Setup** | Check `qz < depth[pidx] && qz >= 0 && qz <= 1` for all covered pixels in the 2×2 quad **before** computing `1/w`, UV Jacobian, and `computeAnisoParams()`. Clear bits in 4-bit `mask` (`mask &= ~(1 << p)`); skip quad if `mask === 0`. | **High** (`slum_house` overdraw) |
| **6** | **Hoisted Quad Aniso Footprint & Matched-Mip Normal Map** | Compute `du_dx, dv_dx, du_dy, dv_dy` and `AnisoParams` **once per 2×2 quad** (pass via module-scoped flat scratch variables, NOT a returned `{}` object!). Sample normal map at matched mip with bilinear only. | **High** (cuts redundant math & fetches) |
| **7** | **Hoist Per-Frame Invariants** | Analytic edge slopes (`step0X = (sy1 - sy2) * invArea`, etc.) + pre-normalized directional lights (`PreparedLights` flat `Float32Array` filled once per frame). | **Medium** (TurboFan loves hoisted flat arrays) |
| **8** | **Packed `Uint32Array` Texel Loads + Fixed-Point Bilinear** | View each texture mip as a **`Uint32Array`** (1 load per pixel instead of 4!). Unpack channels with `c & 255`, `(c >>> 8) & 255`, `(c >>> 16) & 255`, `c >>> 24`. Blend with integer weights `tx, ty ∈ [0, 256]` (use `Math.imul()`!) and accumulate all 1–8 anisotropic taps as **integers**, multiplying by `invTaps / (255 * 65536)` **once at the end**! | **Very High** (huge win in V8 — no float per tap!) |
| **9** | **Fast Math Approximations** | `pow(ndh, 32)` = 5 squarings; `fastLog2` via preallocated 1-element `Float32Array`/`Uint32Array` alias (zero alloc!); `sqrt(c)` fast gamma (~2.0); `fastFloorI32(x)` = `(x \| 0) - (x < (x \| 0) ? 1 : 0)`. | **High** |
| **10** | **Specialized Material Shader Functions** | Mirror C++ `if constexpr` permutations using **separate monomorphic functions** (e.g., `rasterTri_Albedo`, `rasterTri_AlbedoNormal`, `rasterTri_AlbedoAlpha`, `rasterTri_AlbedoNormalAlpha`) dispatched via `switch (perm)` **outside** the `qy`/`qx` pixel loop! | **High** (V8 loves monomorphic branch-free loops) |
| **11** | **FXAA Flat-Region Early-Out & Packed `Uint32Array` Write** | Skip edge-direction math and extra taps on flat pixels (`range <= Math.max(0.0312, lMax * 0.125)`). Replace `Math.round(v)` with `(v + 0.5) \| 0`. Pack final `RGBA8` into one `uint32` (`r \| (g << 8) \| (b << 16) \| 0xFF000000`) and write directly to the SHM **`Uint32Array`**. *(Also test a `4096`-entry `Uint8Array` linear→sRGB `sqrt` LUT vs `Math.sqrt`!)* | **High** (`fxaa` touches 921,600 pixels/frame) |
| **12** | **Spin-Wait `worker_threads` Pool** | Brief `Atomics.load` spin loop before `Atomics.wait` (with a `sleepingHelpers` counter so main thread skips `Atomics.notify` when helpers are already spinning). Exact `--threads 1` inline fast path (zero `Atomics`). | **Medium–High** (lower jitter at 8T/16T) |
| **13** | **`32×32` Tile Size** | Matches locked C++ reference (`40 × 23 = 920` tiles at `1280×720`) for best 16T load balancing and L1 cache fit. | **Medium** |

### B. Explicitly SKIP (Proven Loser in C++)
- **`4×4` Morton Z-order swizzled textures:** Tested in C++ on Ryzen 7 9700X and was **+0.24 to +0.95 ms slower across every benchmark** (`test_scene` was 15% slower!). Keep linear row-major textures in JS.

### C. Honest Platform Limitations (Document in Benchmark Results!)
- **No explicit 128-bit SSE / 256-bit AVX2 / AVX2 Gather intrinsics in V8:** JavaScript cannot issue `__m128`, `__m256`, `_mm256_sqrt_ps`, or `_mm256_mask_i32gather_epi32` directly.
- **No `worker_threads` shared raw `ArrayBuffer` pointers:** `SharedArrayBuffer` works cleanly across threads, though accessing `Atomics` and typed-array views has minor runtime overhead compared to raw C++ pointers.
- *Optional future follow-up (separate track):* A **Wasm SIMD128** track could be added later, clearly labeled separate from pure ECMAScript.

### D. V8 TurboFan Performance Rules (Write JS Like C!)
1. **Zero object/array creation in the hot path:** Never return `{ r, g, b, a }` from `sampleMipBilinear` or `computeAnisoParams`. Write outputs into **module-scoped scalar scratch variables** (`let sampR = 0.0, sampG = 0.0, sampB = 0.0, sampA = 0.0;` and `let apMip = 0, apTaps = 1, ...;`).
   - *Why:* Returning objects kills performance in JS unless escape analysis is 100% perfect. Writing to flat scalars compiles to plain CPU registers!
2. **Use `Math.imul(a, b)` for 32-bit integer multiplies** inside fixed-point bilinear blending and index math (compiles to a single `imul` instead of double-precision float multiply!).
3. **Use `| 0` and `>>> 0` hints** on loop counters, bitmasks, and array indices so TurboFan keeps them as raw 32-bit integers instead of boxing or using IEEE-754 doubles.
4. **Keep functions monomorphic:** Always pass the same `TypedArray` type (never mix `ArrayBuffer` and `SharedArrayBuffer` views on the same hot function parameter — standardize on `SharedArrayBuffer` views for both 1T and MT!).
5. **Pre-allocate 4-element quad scratch `Float32Array(4)` / `Int32Array(4)` (or 4 scalar locals!)** outside the loop. Scalar locals (`let qz0 = 0, qz1 = 0, qz2 = 0, qz3 = 0;`) are even faster than `Float32Array(4)` in V8 because they live purely in registers!
6. **Note on `Math.sqrt` vs `fastRsqrt` in V8:** Unlike C++ (which has the single-instruction `_mm_rsqrt_ss`), JS's `1.0 / Math.sqrt(x)` maps directly to hardware `vsqrtsd` + `vdivsd`, which is often **faster** than bit-casting through a `Float32Array` buffer. **Benchmark both** in V8 and keep whichever is faster!
7. **Note on `Float32` vs `Float64`:** V8 operates natively on 64-bit doubles in registers (unless reading/writing `Float32Array`). Only use `Math.fround()` where needed for parity, not blindly everywhere — benchmark before adding it.
8. **Warm-up:** Always use `--warmup 60` (or at least 30–120) when benchmarking JS so **V8 TurboFan** finishes tiering up hot functions before timing begins!

---

## 6. Protocol Contract Reference (`protocol/rb_protocol.h`)

Exact byte offsets (all little-endian) for `src/protocol.js`:

- **`RbShmHeader` (256 bytes, magic `0x4B4D4252` = `"RBMK"`, version `1`):**
  - `0`: `uint32 magic`, `4`: `uint32 version`, `8`: `uint32 width`, `12`: `uint32 height`
  - `16`: `uint32 stride`, `20`: `uint32 active_buffer`, `24`: `uint32 flags`, `28`: `uint32 pass_flags`
  - `32`: `uint64 frame_index`, `40`: `uint64 fb0_offset`, `48`: `uint64 fb1_offset`, `56`: `uint64 total_size`
  - `64`: `float sim_time_sec`, `68`: `float fov_y_rad`
  - `72..80`: `float cam_pos[3]`, `84..92`: `float cam_target[3]`, `96..104`: `float cam_up[3]`
  - `108`: `uint32 threads`, `112`: `uint32 worker_pid`, `116`: `uint32 _pad0`
  - `120`: `uint64 worker_render_ns`, `128`: `uint64 worker_arena_peak_bytes`
- **`RbCmd` (32 bytes, Host → Worker):** `uint32 type` (`1=RENDER, 2=QUIT`), `uint32 write_buf_idx`, `uint64 frame_index`, `uint64[2] reserved`
- **`RbAck` (64 bytes, Worker → Host):** `uint32 type` (`1=DONE, 2=ERROR`), `uint32 write_buf_idx`, `uint64 frame_index`, `uint64 total_ns`, `clear_ns`, `geom_ns`, `raster_ns`, `fxaa_ns`, `arena_peak_bytes`
- **Pass flags (`RB_PASS_*`):** bit 0 = `ANISO`, bit 1 = `NORMALMAP`, bit 2 = `FXAA`, bit 3 = `ALPHA`

---

## 7. Run & Verification Commands (Target)

```bash
# Run live
./host/build/rb_host --worker "node" --scene assets/test_scene.rbscene --threads 8
# (or via a thin executable wrapper script workers/EcmaScript/rb_worker_js)
./host/build/rb_host --worker ./workers/EcmaScript/rb_worker_js --scene assets/slum_house.rbscene --threads 8

# Run headless benchmark (higher warmup for V8 TurboFan!)
./host/build/rb_host --worker ./workers/EcmaScript/rb_worker_js \
  --scene assets/slum_house.rbscene --headless --warmup 60 --frames 60 \
  --threads 1 --csv results/js_slum_1t.csv
```

### Locked C++ Reference Targets to Compare Against (`1280×720`, All Passes ON)
| Scene | C++ 1T | C++ 8T | C++ 16T |
| :--- | :---: | :---: | :---: |
| **`slum_house`** | `26.610 ms` (`37.6 FPS`) | `4.693 ms` (`213.1 FPS`) | `3.799 ms` (`263.2 FPS`) |
| **`test_scene`** | `38.189 ms` (`26.2 FPS`) | `5.786 ms` (`172.8 FPS`) | `4.743 ms` (`210.8 FPS`) |
