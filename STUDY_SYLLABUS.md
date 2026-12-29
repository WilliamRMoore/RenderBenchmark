# RenderBenchmark 6-Hour Study Syllabus

> **Goal:** Go from "I don't know how this renderer works" to confidently explaining the **pipeline, math, memory layout, algorithmic optimizations, AVX-512 vs. AVX2 results, and cross-language takeaways** in one focused 6-hour session.
>
> **Background Assumed:** Comfortable with C# and arithmetic; light algebra refresher included inline.
>
> **Primary Reading File:** [workers/c#/safe/RendererSafe.cs](file:///home/will/Repos/RenderBenchmark/workers/c#/safe/RendererSafe.cs) (same algorithm as C++, much easier to read than raw intrinsics).

---

## Schedule Overview

| Hour | Module | Focus | Outcome |
| :---: | --- | --- | --- |
| **1** | **The Big Picture** | The 4-pass frame pipeline & profiling split | Sketch the pipeline on a napkin |
| **2** | **The 4 Math Ideas** | MVP matrix, edge function / barycentrics, dot product, `lerp` | Explain every formula in 1 sentence |
| **3** | **Memory Patterns** | SoA vs. AoS, `32×32` L1d tiles, bump arenas | Explain why memory beats raw FLOPs |
| **4** | **The 3 Algorithmic Optimizations** | VisBuffer, `8×8` block accept/reject, per-tile Hi-Z | Explain each optimization + why it helps |
| **5** | **SIMD & Language Differences** | SSE vs. AVX2 vs. AVX-512, gathers, C++ vs. C# vs. `llvmpipe` | Tie every benchmark number to hardware |
| **6** | **Code Walkthrough & Rehearsal** | Trace one frame end-to-end + 60-second pitch | Ready to present & answer Q&A |

---

## Hour 1 — The Big Picture (0:00 – 1:00)

```mermaid
flowchart LR
    A["1. Clear<br/>(depth = 1.0, sky)"] --> B["2. Geom & Bin<br/>(3D → 2D, sort into 32×32 tiles)"]
    B --> C["3A. VisBuffer Phase A<br/>(depth + tri_id only)"]
    C --> D["3B. VisBuffer Phase B<br/>(shade winning pixel 1×)"]
    D --> E["4. FXAA & Gamma<br/>(edge AA + sqrt → RGBA8)"]
```

### Topics to Cover
- [ ] **Where time is spent:** On `slum_house` (1T C++ AVX2), `geom_ms` ≈ `2.0 ms` (9%), **`raster_ms` ≈ `19.7 ms` (85%)**, `fxaa_ms` ≈ `1.4 ms` (6%). On `test_scene`, `raster_ms` is **91%** of frame time.
- [ ] **Amdahl's Law in 10 seconds:** Making a 6% pass twice as fast only speeds up the whole frame by 3%.
- [ ] **Scene stats:**
  - `slum_house`: **127,846 triangles**, small tris, geometry + texture heavy.
  - `test_scene`: **176 triangles**, huge screen-filling tris, pixel-shading + overdraw heavy.
- [ ] **Why `test_scene` can be slower than `slum_house` at 1T:** More pixels covered, more overdraw, more anisotropic taps, more FXAA edge work.

### Checkpoint Question
> *If someone asks "why didn't speeding up vertex transform make the renderer twice as fast?", what do you say?*

---

## Hour 2 — The Only 4 Pieces of Math You Need (1:00 – 2:00)

### 2.1 Linear Interpolation (`lerp`) — 10 min
- Formula: `result = a + (b - a) * t` (where `t` goes from `0` to `1`).
- Where it's used: Sky gradient, bilinear texture filtering (blending 4 neighboring texels), clipping triangles at the near plane.

### 2.2 The Matrix Multiply (MVP Transform) — 15 min
- A `4×4` matrix (`vp`) is a compact recipe that takes a 3D point `(x, y, z, 1)` and outputs a 4D clip-space point `(cx, cy, cz, cw)`.
- **Perspective divide:** Divide `cx, cy, cz` by `cw` → objects twice as far away appear half as big.
- **Where in code:** `TransformMeshVerts` in [RendererSafe.cs](file:///home/will/Repos/RenderBenchmark/workers/c#/safe/RendererSafe.cs).

### 2.3 Edge Function & Barycentric Coordinates (`b0, b1, b2`) — 20 min
- **Edge function:** Given edge `A → B` and pixel `P`, compute `(Bx - Ax)*(Py - Ay) - (By - Ay)*(Px - Ax)`.
  - Positive = left side of edge; negative = right side; zero = right on the line.
- **Inside test:** If `P` is on the inside of all 3 edges, the pixel is **inside the triangle**.
- **Barycentric weights:** Divide those 3 values by the triangle's area → `b0, b1, b2` where `b0 + b1 + b2 = 1.0`.
  - Think of them as "gravity weights" pulling the pixel toward corners 0, 1, and 2.
  - Multiply corner attributes (`depth`, `UV`, `normal`, `worldPos`) by `b0, b1, b2` to blend them smoothly across the triangle.
- **Where in code:** `EdgeFn` and `VisWriteTri` in [RendererSafe.cs](file:///home/will/Repos/RenderBenchmark/workers/c#/safe/RendererSafe.cs).

### 2.4 Dot Product (`a · b`) — 15 min
- Formula: `ax*bx + ay*by + az*bz`.
- Intuition: "How much do these two unit arrows point in the same direction?"
  - `1.0` = same direction (hit straight-on → brightest)
  - `0.0` = perpendicular (grazing angle → dark)
  - `< 0.0` = facing away (clamped to `0.0`)
- **All lighting in this renderer:**
  - **Diffuse:** `max(0, dot(Normal, LightDir))`
  - **Specular (Blinn-Phong):** `pow(max(0, dot(Normal, HalfVec)), 32) * 0.22`
  - **Normal mapping:** Perturbs `Normal` using a texture + TBN frame before those same two dot products.
- **Where in code:** `ShadeVisQuad` in [RendererSafe.cs](file:///home/will/Repos/RenderBenchmark/workers/c#/safe/RendererSafe.cs).

### Checkpoint Question
> *In plain English, what do barycentric coordinates give you inside a triangle, and what does the dot product measure in lighting?*

---

## Hour 3 — Memory Patterns (2:00 – 3:00)

### 3.1 SoA vs. AoS (Struct of Arrays vs. Array of Structs) — 20 min
- **AoS (normal OOP):** `[ {x,y,z}, {x,y,z}, {x,y,z}, ... ]` — loading 16 `x` values requires skipping around in memory.
- **SoA (data-oriented):** `[ x,x,x... ], [ y,y,y... ], [ z,z,z... ]` — loading 16 `x` values is **one contiguous SIMD load**.
- **Where in code:** `MeshSoA` in [scene.h](file:///home/will/Repos/RenderBenchmark/workers/cpp/src/scene.h) and `posX/posY/posZ` in C#.

### 3.2 Tile-Based Rendering & L1d Cache (`32×32` px) — 20 min
- The `1280×720` screen is cut into **`40 × 23 = 920` tiles** of `32×32` pixels.
- One tile's VisBuffer = `1024 × 4B (depth)` + `1024 × 4B (vis_id)` = **8 KB total**.
- Modern CPU **L1d cache** is ~32–48 KB per core (~4 cycles latency vs. ~100+ cycles for DRAM!).
- Each worker thread grabs its own independent tile → **zero locking, zero false sharing, great 8T/16T scaling**.

### 3.3 Bump Arenas (Zero Per-Frame Allocation) — 20 min
- Instead of calling `new` / `malloc` thousands of times per frame, allocate one big contiguous buffer at startup.
- Each frame just bumps an offset pointer forward (`offset += size`), then resets `offset = 0` at the end of the frame.
- **Why it matters:** Eliminates allocator locks, heap fragmentation, and GC pauses.

### Checkpoint Question
> *Why is `32×32` pixels such a sweet spot for CPU tile rendering, and how do bump arenas affect both C++ and C#?*

---

## Hour 4 — The 3 Big Algorithmic Optimizations (3:00 – 4:00)

### 4.1 Visibility Buffer (Phase A / Phase B) — 20 min
- **Before (Forward):** Every time a triangle passed the depth test, we immediately sampled textures, normal maps, and all 4 lights — even if another closer triangle drew over it 10 µs later (**overdraw** was `1.40×`–`1.47×`).
- **After (VisBuffer):**
  - **Phase A:** Write only `depth` + `vis_id` (which triangle won). Zero lighting, zero normal maps, zero opaque texture reads.
  - **Phase B:** Loop over the tile's final `vis_id` buffer and shade each pixel **exactly once (`1.0×`)**.
- **Bonus:** Unlocks free mouse picking, depth/ID buffers, and clean `4×4` coherent shading!

### 4.2 Hierarchical `8×8` Block Accept / Reject — 20 min
- For triangles covering at least `8×8` pixels, test the **4 corners of each `8×8` block** first:
  - **Trivial reject:** All 4 corners outside the same edge → skip all 64 pixels in one `if`.
  - **Trivial accept:** All 4 corners inside all 3 edges → skip the per-pixel edge test for all 64 pixels.
- Cuts wasted work on both empty bounding-box corners and solid triangle interiors.

### 4.3 Per-Tile `max_z` Hi-Z Reject — 20 min
- Once every pixel in a tile has been written (`unfilled == 0`), compute `tile_max_z` = the **farthest visible depth** in that tile.
- Any later triangle whose closest corner (`tri.min_z`) is `>= tile_max_z` is **guaranteed completely hidden** → skip it before touching a single pixel.

### Checkpoint Question
> *What is the difference between Early-Z and a Visibility Buffer? When does a tile's `max_z` Hi-Z reject kick in?*

---

## Hour 5 — SIMD (AVX2 vs. AVX-512) & Benchmark Storytelling (4:00 – 5:00)

### 5.1 What SIMD Width Means (Plain English) — 15 min
- **Scalar:** 1 float per instruction.
- **SSE (128-bit):** 4 floats = **1 pixel quad (`2×2`)** — naturally matches GPU-style `du/dx`, `du/dy` derivatives for mipmapping & anisotropic filtering.
- **AVX2 (256-bit):** 8 floats = 2 quads (also matches 8-tap aniso gather nicely).
- **AVX-512 (512-bit):** 16 floats = **4 quads (`4×4` block)** — plus **masked stores** (`__mmask16`) and **native 16-lane hardware gathers**.

### 5.2 The Two Big AVX-512 Lessons From Our Repo — 25 min
- **Lesson 1 (Amdahl's Law):** Our first AVX-512 attempt only widened `geom`, `clear`, `max_z`, and `fxaa` → only **`-0.3%` to `-2.1%`** overall because `raster_ms` was still 4-wide.
- **Lesson 2 (Full-pipeline AVX-512):** Widening **Phase A (`4×4` block), Phase B (`4×4` coherent shading), and 16-wide texture gathers** in [workers/cpp_avx512/src/renderer.cpp](file:///home/will/Repos/RenderBenchmark/workers/cpp_avx512/src/renderer.cpp) gave **`2.20×` faster `test_scene` (1T)** and **`2.43×` faster `raster_ms`**!
- **Lesson 3 (Language API surface matters):**
  - **C# Safe AVX-512 (`Vector512<float>`):** No gather, no masked stores → `2.32×` slower than C++ on `test_scene` 1T (vs. `1.35×` on AVX2).
  - **C# Unsafe AVX-512 (`.NET 10`):** Even `.NET 10/11` doesn't expose `Avx512F.GatherVector512` yet, forcing paired 256-bit gathers → `1.84×` behind C++ on `test_scene` 1T, while staying within **`1.21×` on `slum_house` 1T**.

### 5.3 Mesa `llvmpipe` Context — 20 min
- Review [LLVMPIPE_COMPARISON.md](file:///home/will/Repos/RenderBenchmark/LLVMPIPE_COMPARISON.md):
  - Even at **equal 256-bit width**, C++ AVX2 beats `llvmpipe` by **`1.6×–4.0×`**.
  - C++ AVX-512 beats `llvmpipe` by **`3.1×–4.6×`** (**351 FPS** `slum_house`, **546 FPS** `test_scene` at 16T).
  - **Always add the fairness disclaimer:** `llvmpipe` is a full OpenGL 4.6 driver; ours is a specialized VisBuffer renderer with zero API/driver overhead.

### Checkpoint Question
> *Why did C# Unsafe fall further behind C++ under AVX-512 than under AVX2 on `test_scene`, and why does it stay close on `slum_house`?*

---

## Hour 6 — Code Walkthrough & Rehearsal (5:00 – 6:00)

### 6.1 Trace One Frame Top-to-Bottom in C# — 30 min
Open [workers/c#/safe/RendererSafe.cs](file:///home/will/Repos/RenderBenchmark/workers/c#/safe/RendererSafe.cs) and skim these 6 methods in order:
- [ ] `RenderFrame` — orchestrates the 4 passes and thread-pool dispatch
- [ ] `ClearBandJob` — parallel sky + depth clear
- [ ] `TransformMeshVerts` — SoA MVP matrix multiply
- [ ] `VisWriteTri` — `8×8` block accept/reject + Phase A depth/`vis_id` write
- [ ] `ShadeVisQuad` — Phase B interpolation, textures, normal map, 4 lights
- [ ] `FxaaBandJob` — rolling 3-row luma buffer, edge skip, `sqrt` gamma, RGBA pack

### 6.2 Review the 3 Comparison Docs — 15 min
- [ ] [BENCHMARK_COMPARISON.md](file:///home/will/Repos/RenderBenchmark/BENCHMARK_COMPARISON.md) (all 12 AVX2/scalar tracks)
- [ ] [AVX512_COMPARISON.md](file:///home/will/Repos/RenderBenchmark/AVX512_COMPARISON.md) (C++ vs. C# Unsafe vs. C# Safe AVX-512)
- [ ] [LLVMPIPE_COMPARISON.md](file:///home/will/Repos/RenderBenchmark/LLVMPIPE_COMPARISON.md) (vs. Mesa `llvmpipe`)

### 6.3 Practice Your 60-Second Elevator Pitch — 15 min
> *"This is a cross-language CPU software rasterizer benchmark running at 1280×720 with mipmapped 8× anisotropic filtering, normal mapping, 4 lights, and FXAA. Every track uses the same tiled Visibility Buffer architecture — Phase A writes depth and triangle IDs into an L1d-resident 32×32 tile, Phase B shades each visible pixel exactly once, and we pair that with 8×8 hierarchical block culling and per-tile Hi-Z rejection. Because it's data-oriented SoA with bump arenas, even our portable C++ AVX2 build beats Mesa `llvmpipe` by 1.6–4×, and our dedicated C++ AVX-512 build hits 351–546 FPS at 16T. More importantly, comparing C++ vs. C# Safe/Unsafe under AVX-512 clearly shows how language and runtime API surface — specifically missing `GatherVector512` and raw opmask stores in .NET — affects real hardware-limit throughput."*

---

## Live Run Commands Cheat Sheet

```bash
# C++ AVX-512 (live window, 16T, slum_house)
./host/build/rb_host \
  --worker ./workers/cpp_avx512/build/rb_worker_cpp_avx512 \
  --scene assets/slum_house.rbscene \
  --threads 16

# C++ AVX2 baseline (live window, 16T, slum_house)
./host/build/rb_host \
  --worker ./workers/cpp/build/rb_worker_cpp \
  --scene assets/slum_house.rbscene \
  --threads 16
```
