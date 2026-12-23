# Milestone 3 Roadmap — C++ Reference Renderer ("C with Muscle")

This roadmap lists every file we will create or update for **Milestone 3**, the order we will build them in, and exactly what each piece does.

> **Workflow Rule:** One file at a time. Each file is written, explained, and accepted before moving to the next.

---

## Services / Runtime Units

No new processes or services are added in Milestone 3. We keep the exact two-process architecture from [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/ARCHITECTURE.md):

1. **Host (`rb_host`)** — Already built in Milestone 1. Owns the SDL2 window, shared memory, deterministic camera clock, pass-toggle hotkeys (`1`–`4`), and CSV stats.
2. **C++ Worker (`rb_worker_cpp`)** — Upgraded from the Milestone 1 rainbow dummy into the full multi-pass 3D software renderer with configurable `--threads N`.

---

## Ordered File-by-File Plan

| Order | File | Action | Atomic Responsibility |
| :-: | :--- | :--- | :--- |
| 1 | `workers/cpp/src/arena.h` | **Create** | Linear/bump memory allocator (`PermanentArena`, `FrameArena`, `ScratchArena`). Aligned allocation (`64B` / `32B`), `O(1)` frame reset, rewind markers, zero `malloc`/`new` in hot loops. |
| 2 | `workers/cpp/src/math_simd.h` | **Create** | Flat POD math types (`Vec3`, `Mat4`), view/projection builders, fast scalar helpers (branchless clamps, fast `rsqrt`/reciprocal), plus **AVX2/SSE4.2** 4-wide/8-wide vector helpers used by the inner loops. |
| 3 | `workers/cpp/src/scene.h` | **Create** | Runtime POD structs (`Scene`, `MeshSoA`, `Texture`, `Material`, `Light`) pointing directly into flat `PermanentArena` memory with precomputed mip-level offsets. |
| 4 | `workers/cpp/src/scene.cpp` | **Create** | Loads `.rbscene` binaries (`test_scene.rbscene` or `slum_house.rbscene`) straight into `PermanentArena`, validates magic/version/alignment, and precomputes mip offset tables so texture sampling is just pointer arithmetic. |
| 5 | `workers/cpp/src/thread_pool.h` | **Create** | Lightweight persistent worker pool for `--threads N`. When `N == 1`, dispatches **inline on the calling thread** with zero synchronization overhead. When `N >= 2`, wakes `N - 1` persistent threads to pull screen tiles via an atomic counter. |
| 6 | `workers/cpp/src/renderer.h` | **Create** | Public renderer state (`Renderer`): owns `FrameArena`, `ScratchArena`, flat aligned depth buffer (`float[]`), linear HDR-lite RGB color buffer, transformed vertex SoA scratch arrays, screen-space triangle lists, tile bins, and pass-timing structs. |
| 7 | `workers/cpp/src/renderer.cpp` | **Create** | The full **C-with-muscle** 3D software pipeline (~850–1,200 LOC, clearly sectioned by pass):<br>1. **Clear & Reset** (`FrameArena` rewind, vectorized depth/color clear)<br>2. **Geometry** (SoA vertex transform, backface cull, near-plane clip → screen-space tris)<br>3. **Binning** (tile triangle lists for `--threads N`, single-bin fast path for `--threads 1`)<br>4. **2×2 Quad Rasterizer** (edge functions, incremental stepping, early-Z test, perspective-correct barycentrics)<br>5. **Anisotropic Sampler** (UV Jacobian `du/dx, dv/dx, du/dy, dv/dy` → mip level → up to **8× bilinear taps** along major axis; toggles to bilinear with key `1`)<br>6. **Normal Map + Lighting** (tangent-space unpack → TBN → Blinn-Phong directional + 3 point lights + emissive + alpha cutout; toggles with keys `2` & `4`)<br>7. **FXAA Post-Process** (luma, 3×3 neighborhood edge detect, directional blend → final `RGBA8` straight into shared memory; toggles with key `3`) |
| 8 | `workers/cpp/src/main.cpp` | **Update** | Connects `ShmClient`, `Scene`, `ThreadPool`, and `Renderer`; replaces `render_gradient()` with `renderer.render_frame()`; reports exact per-pass timings (`clear_ns`, `geom_ns`, `raster_ns`, `fxaa_ns`) and peak arena usage back in `RbAck`. |
| 9 | `workers/cpp/Makefile` | **Update** | Adds the new `.cpp` sources and `protocol/rb_protocol.h` header dependency so edits always rebuild cleanly. Keeps `-O3 -march=native -DNDEBUG -fno-exceptions -fno-rtti`. |

---

## Optional Follow-Up (After First Working Frame)

Once all 9 files compile and render both `test_scene.rbscene` and `slum_house.rbscene` cleanly:

- Add a `--dump-ppm` / PNG export helper (or Python converter) so we can save **golden reference frames** for Rust, C#, and JS pixel-diff verification.
- Verify live pass toggles (`1` Aniso, `2` Normal Map, `3` FXAA, `4` Alpha Cutout).
- Run the first C++ baseline benchmark sweep (`--threads 1, 2, 4, 8, 16`) on both scenes!

---

## Key Design Constraints Carried Forward

- **Zero heap allocations per frame** — everything transient lives in `FrameArena` or preallocated render targets.
- **SoA everywhere** — vertex transform, culling, and clipped triangle storage operate on flat contiguous arrays.
- **Exact `--threads 1` fast path** — no mutexes, condition variables, or atomics when running single-threaded.
- **Mirror-ready** — every pass in `renderer.cpp` is cleanly bounded and commented so it maps 1:1 when we port to Rust (`safe`/`unsafe`), C# (`safe`/`unsafe`), and JavaScript.
