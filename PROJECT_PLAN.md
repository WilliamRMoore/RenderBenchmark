# RenderBenchmark — Project Plan

A real-time 3D software renderer benchmark built for a YouTube programming video comparing **C++**, **Rust**, **C#**, and **JavaScript**.

The core thesis: when you write throughput-critical code in managed languages, you end up adopting the same data-oriented patterns as C/C++—and the performance gap narrows dramatically—*even when the C++ baseline is written flat-out for speed ("C with muscle", arenas, SoA, SIMD).*

Coding rules and optimization standards are defined in [CODING_RULES.md](file:///home/will/Repos/RenderBenchmark/CODING_RULES.md).

---

## 1. Architecture Overview

One thin native **Host** owns the window, timing UI, deterministic camera clock, and CSV/JSON logging. Each language runs as an isolated **Worker** process on its real runtime and writes rendered RGBA pixels directly into a **POSIX shared memory** double buffer.

```text
┌──────────────────────────────────────────────────────────┐
│                 Host (C++ + SDL3 / SDL2)                 │
│  • Window & GPU texture upload (presentation only)       │
│  • Deterministic camera path & frame clock               │
│  • Live HUD (frame ms, FPS, p50/p95/p99, RSS MB)         │
│  • Headless benchmark runner & CSV/JSON exporter         │
└─────────────────────────┬────────────────────────────────┘
                          │  Shared Memory (shm_open + mmap)
                          │  + control pipe / eventfd
        ┌─────────────────┼─────────────────┬──────────────┐
        ▼                 ▼                 ▼              ▼
  [C++ Worker]      [Rust Worker]     [C# Worker]    [JS Worker]
  Clang/GCC -O3     cargo --release   .NET Release   Node.js (V8)
  Arenas/SoA/SIMD   Arenas/SoA/SIMD   Span/SIMD      TypedArrays
```

### Why Out-of-Process Shared Memory?
- **Zero serialization / zero copy:** Every worker writes RGBA directly into mapped memory.
- **Real runtimes:** Node.js/V8, .NET RyuJIT, Rust, and C++ all run natively—no awkward embedded VM quirks.
- **Accurate per-language memory:** Host measures each worker's actual OS RSS/working set separately from the host.
- **Crash isolation & hot swapping:** You can re-run or switch workers freely without restarting the host.

---

## 2. Shared Memory & Sync Protocol

Defined once in `protocol/rb_protocol.h` (single source of truth; mirrored in Rust, C#, and JS).

### Memory Layout (64-byte aligned sections)
```text
[ RbShmHeader (256 bytes, 64B aligned) ]
[ Framebuffer 0: width * height * 4 bytes (RGBA8) ]
[ Framebuffer 1: width * height * 4 bytes (RGBA8) ]
```

### `RbShmHeader` Fields
- `uint32_t magic` (`'R','B','M','K'`) & `uint32_t version`
- `uint32_t width`, `uint32_t height`, `uint32_t stride`
- `uint32_t active_buffer` (0 or 1, swapped on completion)
- `uint64_t frame_index` (deterministic key for camera & animations)
- `float sim_time_sec`
- `float cam_pos[3]`, `float cam_target[3]`, `float cam_up[3]`, `float fov_y_rad`
- `uint64_t worker_render_ns` (pure render time reported by worker, excluding IPC)
- `uint64_t worker_bytes_arena_used` (peak frame arena bytes used)
- `uint32_t flags` (`RUN`, `HEADLESS`, `RESET`, `QUIT`)
- `uint32_t worker_pid` (for host RSS sampling via `/proc/<pid>/status` on Linux)

### Synchronization
- Minimal binary command/ack over a pair of pipes (or Unix domain socket):
  - Host → Worker: `RENDER(frame_index, write_buf_idx)` or `QUIT`
  - Worker → Host: `DONE(frame_index, worker_render_ns)`
- Avoids busy-waiting so idle waiting does not steal CPU cycles or skew measurements.

---

## 3. Software Renderer Specification

### Resolution & Scene
- **Default benchmark resolution:** `1280 × 720` (also support `960 × 540` for fast debug iteration and `1920 × 1080` for stress runs).
- **Scene design** (intentionally showcases every pass on camera):
  - A long, grazing-angle tiled stone/grid floor (makes **anisotropic filtering** dramatically visible).
  - Normal-mapped architectural pillars / crates / hero spheres or statues with clear bevels and surface relief.
  - 1 directional key light + 3 moving colored point lights (drives visible normal-mapped specular highlights).
  - Deterministic smooth fly-through camera path lasting ~600 frames (loopable in live mode, fixed length in headless mode).

### Pass Pipeline (All Workers Identical)
1. **Frame Reset (`O(1)`)**
   - Reset `FrameArena` cursor to 0.
   - Clear color/HDR-lite buffer and depth buffer (flat aligned `memset`/vectorized store).
2. **Vertex Transform, Clipping & Culling**
   - SoA vertex buffers transformed to clip space and screen space.
   - Backface culling and near-plane/frustum clipping.
   - Store surviving screen-space triangles in `FrameArena` (SoA layout).
3. **Rasterization (2×2 Quad Edge-Function)**
   - Compute triangle bounding box clipped to screen (or tile bounds in MT track).
   - Incremental barycentric edge stepping across 2×2 pixel quads (SIMD-friendly and provides screen-space UV gradients directly).
   - Early-Z depth test (`z` buffer check before texture sampling/shading).
   - Perspective-correct interpolation of `u, v`, world position, world normal, world tangent (or TBN).
4. **Anisotropic Texture Filtering**
   - Derive Jacobian (`du/dx, dv/dx, du/dy, dv/dy`) per 2×2 quad.
   - Select mip level and major/minor axes; perform up to **8× anisotropic taps** (bilinear within mip, optional trilinear between mips).
   - Precomputed mip chains stored in `PermanentArena`.
5. **Bump / Normal Mapping + Lighting**
   - Sample tangent-space normal map, unpack to `[-1, 1]`, transform via TBN matrix.
   - Blinn-Phong lighting: ambient + directional diffuse/specular + 3 attenuated point lights.
   - Convert linear color to sRGB / clamped RGBA8 into the intermediate color buffer.
6. **FXAA Post-Process Pass**
   - Full-screen pass reading the rendered color buffer.
   - Luma computation (`0.299R + 0.587G + 0.114B` or fast green-weighted luma), 3×3 neighborhood edge detection, directional blend.
   - Writes final `RGBA8` pixels directly into the active shared-memory framebuffer.

*(Debug toggle flags in the renderer: toggle Aniso vs Bilinear, Normal Map on/off, FXAA on/off—awesome for visual side-by-side B-roll in the video.)*

---

## 4. Custom Binary Asset Format (`.rbscene`)

One tiny, fixed-layout binary format so all four languages load the exact same geometry and textures in milliseconds with zero heavy parser dependencies.

- **Header:** magic, version, counts of meshes, materials, textures, lights, camera keyframes.
- **Textures:** pre-decoded RGBA8 pixels + **precomputed mip chain** concatenated linearly (so every language starts with identical mipmaps).
- **Meshes:** raw SoA float32 arrays (`posX[], posY[], posZ[], normX[], normY[], normZ[], tanX[], tanY[], tanZ[], u[], v[]`) + `uint32_t indices[]`.
- **Lights & Camera Path:** flat float arrays.
- Generated once by a small offline tool (`scripts/build_assets.py` or C++ tool) from simple procedural geometry + PNG textures (or procedurally generated PBR-ish stone/brick/tile maps for zero copyright issues on YouTube).

---

## 5. Language Tracks & Optimization Tiers

Both **Rust** and **C#** will have **two distinct renderer implementations**—a **Safe** version (no `unsafe` blocks in the renderer) and an **Unsafe** version (raw pointers, manual bounds-check elision, and explicit low-level optimizations)—so viewers can see exactly how much performance safety costs versus pushing each language to the metal.

| Language | Variant | Runtime / Compiler | Baseline Track (Data-Oriented Scalar) | Peak Track (SIMD / MT) |
| :--- | :--- | :--- | :--- | :--- |
| **C++** | Reference | GCC/Clang `-O3 -march=native -fno-exceptions -fno-rtti` | Arenas, SoA, flat POD structs, `__restrict`, branchless scalar | Explicit SSE4.2 / AVX2 intrinsics + tile thread pool |
| **Rust** | **Safe** | `rustc --release`, `target-cpu=native`, LTO | Safe slices, `split_at_mut`, SoA, zero `unsafe` in renderer | Portable SIMD / safe `wide` + `rayon` tiles |
| **Rust** | **Unsafe** | `rustc --release`, `target-cpu=native`, LTO | Raw pointers, `get_unchecked`, custom bump arena, SoA | Explicit `std::arch` AVX2/SSE4.2 intrinsics + `rayon` tiles |
| **C#** | **Safe** | .NET 8/9/10 Release (RyuJIT, compare optional NativeAOT) | Managed arrays, `Span<T>`, SoA, zero GC in frame loop, no `unsafe` | `Vector256`/`Vector128` (where safe) + `Parallel.For` tiles |
| **C#** | **Unsafe** | .NET 8/9/10 Release (RyuJIT, compare optional NativeAOT) | `NativeMemory.AlignedAlloc`, raw pointers, `Unsafe`, SoA | Explicit `Avx2`/`Fma` intrinsics + raw-ptr `Parallel.For` tiles |
| **JavaScript** | Pure JS | Node.js (V8, latest LTS) | Preallocated `ArrayBuffer` + `Float32Array`/`Uint32Array`, SoA, zero object alloc | `worker_threads` + `SharedArrayBuffer` tiles *(note: no native 256-bit AVX2 in V8)* |

*Optional storytelling track (`Track 0 — Idiomatic`):* A short naive implementation (OOP classes / per-pixel allocs) to visually demonstrate **why** managed languages look slow at first and how data-oriented design closes the gap.

---

## 6. Benchmarking, Metrics & Verification

### Metrics Collected
- **Primary (CPU throughput):**
  - Pure worker frame time (`ms`): mean, median (p50), p95, p99, min, max, std dev.
  - Equivalent FPS (`1000 / mean_ms`).
  - Optional per-pass breakdown (Clear, Transform/Cull, Raster+Shade+Aniso, FXAA) so you can show *where* each language actually wins or loses.
- **Secondary (Memory):**
  - Peak & steady-state OS RSS (`VmRSS` / `VmHWM` on Linux).
  - Arena bytes allocated vs. used per frame.
- **Metadata stored with every run:**
  - Language, variant (`ref` / `safe` / `unsafe` / `js`), track, **thread count (`--threads N`)**, compiler/runtime version, build flags, CPU model, OS/kernel, resolution, warm-up count, measured frame count, timestamp.

### Configurable Thread Scaling (`--threads N`)
Every worker accepts `--threads N` (passed from the Host or CLI; `0` = auto-detect logical cores, default `1`):
- **`--threads 1`:** Runs strictly inline on the main thread with **zero thread-pool dispatch or atomic sync overhead** (pure single-threaded baseline).
- **`--threads N` (`N >= 2`):** Uses a persistent worker pool (never spawning threads per frame) pulling screen tiles from a shared work queue so we can sweep `1, 2, 4, 8, ...` cores and plot real scaling curves.
  - **C++:** Persistent `std::thread`/pthreads pool + atomic tile counter.
  - **Rust:** `rayon::ThreadPoolBuilder::new().num_threads(N)` (or custom scoped pool).
  - **C#:** `ParallelOptions { MaxDegreeOfParallelism = N }` (or persistent worker threads for lower jitter).
  - **JavaScript:** Persistent pool of `N - 1` `worker_threads` sharing a `SharedArrayBuffer` woken via `Atomics.wait`/`Atomics.notify`.

### Verification Harness
- Host/script dumps a specific frame (e.g., frame 150) as PNG + raw RGBA from each worker.
- `scripts/diff_frames.py` compares every worker against the C++ golden reference:
  - Reports max channel error, mean absolute error (MAE), and PSNR.
  - Fails the run if output diverges unexpectedly (catches accidental skipped work, broken FXAA, or missing aniso taps).

### Export Format
- CSV for quick spreadsheets/plotting (`results/<run_id>.csv`):
  - `lang,variant,track,threads,frame,render_ms,clear_ms,geom_ms,raster_ms,fxaa_ms,rss_mb`
- JSON summary (`results/<run_id>.summary.json`) with percentiles and system metadata.

---

## 7. Repository Structure

```text
RenderBenchmark/
├── PROJECT_PLAN.md
├── CODING_RULES.md
├── protocol/
│   └── rb_protocol.h          # Shared memory header + IPC command structs
├── assets/
│   ├── scene.rbscene          # Generated binary scene + SoA meshes + mip chains
│   └── build_assets/          # Offline generator (procedural textures + geometry)
├── host/
│   ├── CMakeLists.txt
│   └── src/                   # SDL window, shm manager, HUD overlay, CSV logger
├── workers/
│   ├── cpp/                   # Reference "C with muscle" renderer
│   ├── rust/                  # Rust port (shared harness + safe & unsafe renderers)
│   ├── csharp/                # C# / .NET port (shared harness + safe & unsafe renderers)
│   └── js/                    # Node.js worker + tiny N-API shm addon
├── scripts/
│   ├── run_bench.py           # Runs all workers headlessly across tracks
│   ├── diff_frames.py         # Pixel parity checker vs C++ golden frame
│   └── plot_results.py        # Generates YouTube-ready charts
└── results/                   # Gitignored benchmark outputs & dumps
```

---

## 8. Phased Milestones

- [ ] **Milestone 0 — Environment & Protocol Lock**
  - Verify installed toolchains (C++ compiler, SDL2/SDL3, Rust/Cargo, .NET SDK, Node.js, Python).
  - Finalize `protocol/rb_protocol.h` and confirm the decisions in Section 9.
- [ ] **Milestone 1 — Host + Shared Memory Skeleton**
  - Build minimal C++ host with window, shared memory creation, pipe sync, and live frame-time overlay.
  - Build trivial C++ dummy worker (animated gradient) to verify end-to-end IPC & double buffering.
- [ ] **Milestone 2 — Asset Generator & Binary Loader**
  - Generate procedural tiled floor + normal-mapped architectural meshes + mipmaps into `assets/scene.rbscene`.
  - Write the deterministic camera spline.
- [ ] **Milestone 3 — C++ Reference Renderer ("C with Muscle")**
  - Implement arenas, SoA scene storage, 2×2 quad rasterizer, depth buffer, 8× anisotropic filtering, normal mapping + Blinn-Phong lighting, and FXAA.
  - Add per-pass timers and debug toggles.
  - Add explicit SIMD fast path (SSE4.2 / AVX2) and optional tile-based multithreading.
  - Export golden reference frames for parity checking.
- [ ] **Milestone 4 — Rust Worker (`safe` & `unsafe`)**
  - Implement shared binary loader and shm client.
  - Build **safe** renderer (no `unsafe` in renderer) and **unsafe** optimized renderer (raw pointers, `get_unchecked`, explicit `std::arch` SIMD).
  - Verify pixel parity for both variants against C++ golden frames.
- [ ] **Milestone 5 — C# Worker (`safe` & `unsafe`)**
  - Implement shared binary loader and shm client (MemoryMappedFile).
  - Build **safe** renderer (managed arrays/`Span<T>`, no `unsafe`) and **unsafe** optimized renderer (`NativeMemory`, raw pointers, `Avx2`/`Fma` intrinsics).
  - Verify pixel parity for both variants; test standard RyuJIT and optional NativeAOT.
- [ ] **Milestone 6 — JavaScript (Node.js) Worker**
  - Build tiny N-API addon (or mmap binding) exposing the shared-memory buffer as a `Uint8Array`/`Uint32Array`.
  - Implement binary loader and matching flat-TypedArray renderer.
  - Verify pixel parity against C++ golden frames.
- [ ] **Milestone 7 — Benchmark Suite, Verification & Charts**
  - Build `run_bench.py`, `diff_frames.py`, and `plot_results.py`.
  - Execute clean, pinned-core / quiet-system runs across tracks.
  - Capture B-roll from live mode + before/after pass toggles.

---

## 9. Decisions to Confirm Before Milestone 1

1. **Host windowing library:** `SDL3` (if installed) vs `SDL2` (ubiquitous and easy to package).
2. **Primary benchmark resolution:** `1280 × 720` (good balance for both single-threaded and multi-threaded runs) or `960 × 540`.
3. **Target SIMD baseline for C++ peak track:** `AVX2 + FMA` (standard modern x86-64) or portable `SSE4.2`.
4. **C# benchmark target:** Standard `.NET` RyuJIT only, or also compare `NativeAOT`?
5. **JavaScript shared-memory approach:** Minimal custom Node N-API C addon (cleanest, zero external deps, ~50 lines of C).
6. **Scene assets:** Procedural textures & geometry (zero licensing risk for YouTube) vs. CC0 textures/models.
