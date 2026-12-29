# Future Architectural Optimizations Roadmap (AVX2 Baseline)

A concrete, prioritized plan for pushing **RenderBenchmark** beyond the current **tile-binned 2×2-quad (128-bit SSE) forward rasterizer** ceiling — **without relying on AVX-512** — so a future session can pick up immediately with clear targets, tradeoffs, and hard-won lessons.

---

## 1. Current Baseline to Beat (`--headless --warmup 300 --frames 1000`)

Measured on **AMD Ryzen 7 9700X (8C/16T, AVX2/FMA)**, `1280×720`, `32×32` tiles, all passes ON (8× aniso, normal mapping, alpha cutout, FXAA).

| Worker | `slum_house` (1T / 8T / 16T) | `test_scene` (1T / 8T / 16T) |
| :--- | :---: | :---: |
| **Rust Unsafe** | `24.281` / `3.871` / **`3.147 ms`** (`317.7 FPS`) | `40.511` / `5.646` / `4.949 ms` |
| **C++ Ref** | `24.921` / `3.906` / `3.303 ms` (`302.8 FPS`) | **`40.050`** / **`5.621`** / **`4.792 ms`** (`208.7 FPS`) |
| **C# Unsafe (AOT)** | `27.986` / `4.438` / `3.794 ms` (`263.6 FPS`) | `43.951` / `6.334` / `5.404 ms` (`185.1 FPS`) |
| **C# Unsafe (JIT)** | `27.768` / `4.429` / `3.840 ms` (`260.4 FPS`) | `43.997` / `6.362` / `5.496 ms` (`182.0 FPS`) |
| **Rust Safe** | `29.712` / `4.894` / `4.042 ms` (`247.4 FPS`) | `51.621` / `7.178` / `6.250 ms` (`160.0 FPS`) |
| **C# Safe (JIT)** | `30.910` / `4.933` / `4.240 ms` (`235.8 FPS`) | `51.102` / `7.279` / `6.311 ms` (`158.4 FPS`) |
| **Java Safe (Vector)** | `37.036` / `6.101` / `5.066 ms` (`197.4 FPS`) | `51.969` / `7.900` / `6.935 ms` (`144.2 FPS`) |
| **Go (`archsimd`)** | `36.311` / `7.074` / `5.167 ms` (`193.5 FPS`) | `64.776` / `11.578` / `8.215 ms` (`121.7 FPS`) |

**Realistic combined AVX2 ceiling:** **`~380–480 FPS`** on `slum_house` (`1.2×–1.5×`) and **`~260–330 FPS`** on `test_scene` (`1.25×–1.6×`).

---

## 2. Step 0 — Measure Before Building

Before modifying any renderer, add temporary counters in `C++ Ref` (`workers/cpp/src/renderer.cpp`) for a single frame of `slum_house`:

1. **`early_z_passed_pixels`:** How many pixels pass Early-Z and execute aniso + normal map + lighting.
2. **`unique_lit_pixels`:** Number of screen pixels actually covered (`<= 921,600`).
3. **Overdraw ratio:** `early_z_passed_pixels / unique_lit_pixels`.
   - If **`>= 1.5×`**: **Visibility Buffer** is the clear #1 priority.
   - If **`~1.1×–1.3×`**: Skip straight to **`4×2` AVX2 packets** + hierarchical block accept.
4. **Optional `perf stat`:** Record IPC, L1d load/miss rate, and branch misses for `C++ Ref` vs `Rust Unsafe` vs `C# Unsafe`.

---

## 3. Prioritized Architectural Upgrades (No AVX-512)

### Priority 1: Visibility Buffer (Exact `1.0×` Shading Overdraw)
- **Expected payoff:**
  - `slum_house`: **`~1.15×–1.40×`** (scales directly with overdraw ratio).
  - `test_scene`: **`~0.98×–1.00×`** (almost zero overdraw; verify it doesn't regress).
- **Applies to:** **Every track** (Unsafe, Safe, Java, Go, V8, and LuaJIT!).
- **Design:**
  1. Replace the 16 KB `TileTarget` raster phase with an **8 KB L1d tile Visibility Buffer**:
     - `depth[1024]` (`float`, 4 KB)
     - `tri_id[1024]` (`uint32_t`, 4 KB, `0xFFFFFFFF` = sky / empty)
  2. **Phase A (Depth + Vis Write):** Rasterize all triangles in the tile updating `depth` and `tri_id` only.
     - *Alpha-cutout materials:* Still sample albedo alpha (level 0 or simple UV) before committing `depth`/`tri_id`.
     - *Opaque materials:* Zero texture fetches, zero normal mapping, zero lighting!
  3. **Phase B (Single Shade Pass):** Walk the `32×32` tile in `2×2` quads (or `4×2` packets) and shade each non-sky pixel **exactly once** by looking up `tri_id` → barycentrics → perspective-correct UVs + derivatives → aniso + normal map + Blinn-Phong.
     - *Derivative note:* When all 4 pixels in a `2×2` quad share the same `tri_id`, compute analytical/quad UV Jacobian once; when mixed, compute analytical screen-space `dFdx`/`dFdy` from the triangle's edge gradients (already precomputed in `ScreenTri`!).
  4. Flush linear `R/G/B` rows to row-major buffers for FXAA (keeping the 16 KB stack tile hot in L1d).

### Priority 2: `4×2` (8-Wide AVX2) Pixel Packets + Hierarchical Block Accept/Reject
- **Expected payoff:**
  - `test_scene`: **`~1.25×–1.60×`** (huge grazing triangles → near-100% lane utilization).
  - `slum_house`: **`~1.05×–1.25×`** (smaller triangles waste lanes unless paired with block accept).
- **Applies to:** SIMD tracks (`C++ Ref`, `Rust Unsafe`, `C# Unsafe`, `Rust Safe`, `C# Safe`, `Java Safe`, `Go archsimd`).
- **Design:**
  1. Add a fast **block-level edge test** at `8×8` (or `4×2`) granularity:
     - Compute the 3 edge functions at the 4 corners of the block.
     - If **all 4 corners** are outside any single edge → **trivially reject** the entire block.
     - If **all 4 corners** are inside all 3 edges → **trivially accept** (skip per-pixel edge tests and coverage mask math entirely!).
  2. Shade **8 pixels at once** (`4×2` stamp) using `AVX2` (`__m256` / `Vector256<float>` / `f32x8`), falling back to `2×2` quad math for tiny triangles whose bounding box is `<= 4×4`.
  3. Keep `2×2` quad UV derivatives intact for each half of the `4×2` packet (`lanes 0..3` = left/top quad, `lanes 4..7` = right/bottom quad) so anisotropic filtering stays accurate.

### Priority 3: Per-Tile `max_z` Hi-Z Reject & Coarse-to-Fine Binning
- **Expected payoff:**
  - `slum_house`: **`~1.03×–1.12×`** (faster reject on occluded small triangles + less bin-list contention).
  - `test_scene`: **`~1.00×`**.
- **Design:**
  1. During the opaque depth/vis pass (or forward pass), track `tile_max_z` (the farthest depth currently stored in the `32×32` tile).
  2. Before testing a triangle's bounding box against a tile, check if `tri.min_z >= tile_max_z` (once the tile is fully covered / has no `depth == 1.0` sky pixels left). If so, **skip the entire triangle in 1 compare**.
  3. For binning: optionally bin `128×128` coarse bins first (only `10×6 = 60` bins at `720p`) and refine to `32×32` tiles only for surviving coarse triangles.

### Priority 4: Front-to-Back Triangle Ordering *(Lightweight Alternative to Priority 1)*
- **Expected payoff:** **`~1.05×–1.15×`** on `slum_house` if keeping the forward pipeline.
- **Design:** Sort tile bin entries (or coarse buckets) by approximate `min_z` / centroid depth before rasterizing, so Early-Z rejects occluded triangles earlier without rewriting the shader pipeline.

### Optional Separate Track: AVX-512 `4×4` (16-Wide) Packets
- **Hardware note:** The Ryzen 7 9700X supports native full-width 512-bit AVX-512 (`__m512`, 16 pixels/step).
- **Fairness rule:** If ever explored, put it in a **separate `avx512` track** so it is never mixed into the portable AVX2 cross-language comparison.

---

## 4. Hard-Won Lessons — Do Not Repeat These

Every item below was already implemented, benchmarked over `1,000` frames, and **reverted** because it regressed performance:

1. **`4×4` Morton-swizzled textures in C++:** `+0.24` to `+0.95 ms` slower than row-major mip arrays.
2. **15 MB tile-major `_tiles` framebuffer in `C# Unsafe`:** Regressed **all 12 runs** (`+0.8 ms` 1T, `+0.12–0.17 ms` 16T). Reusing the exact same **16 KB `SkipLocalsInit` stack `TileTarget`** keeps it pinned inside the 48 KB L1d cache and beats walking 15 MB through L1d/L2.
3. **Per-band `_fxaaLumaScratch` array in `C# Unsafe`:** `45 bands × 15 KB = 675 KB` spilled out of L1d/L2; reusing a `15 KB` `stackalloc` slice won (`2.18` vs `2.27 ms` on `slum_house` 1T).
4. **`TileTarget` and `simd4Rcp` in Go (`1.27.5` `goexperiment.simd`):** Even after un-hoisting 49 → 7 live `Float32x4` locals and switching from slice headers to fixed-array pointers (`&tt.Depth`), `goexperiment.simd` still regressed 1T (`36.3 → 42.9 ms` `slum_house`, `64.8 → 83.9 ms` `test_scene`). Keep Go's parallel 16-row Clear + un-hoisted `inv.Mul(inv)` baseline.
5. **`[ThreadStatic]` scratch under C# NativeAOT:** Great win on **RyuJIT `TieredPGO`** (`30.91 / 4.93 / 4.24 ms`), slight overhead under static NativeAOT (`31.92 → 32.22 ms`).
6. **LuaJIT trace-breaking micro-edits:** Duplicating the `sample_aniso` loop, unrolling 4 `shade_pixel` calls, and adding a second `shade_pixel_opaque_an` call target all regressed LuaJIT traces.

---

## 5. Verification Checklist for the Next Session

- [ ] **Automated image parity check:** Add a single-frame RMSE / pixel-hash check comparing every modified worker against `C++ Ref` (especially after adding a Visibility Buffer or `4×2` packet math).
- [ ] **Consistent methodology:** `--headless --warmup 300 --frames 1000` (frames `300..1299`) for every run.
- [ ] **Variance check:** For photo-finish gaps `< 3%` at `16T`, take the median of 3 runs.
- [ ] **Keep wins, revert regressions:** Test one architectural change at a time in `C++ Ref` and `Rust Unsafe` first before porting across Safe / managed / scripting tracks.
- [ ] **Update `BENCHMARK_COMPARISON.md`:** Keep all tables sorted fastest → slowest and recalculate Section 4 `% C++` values directly from live CSVs.
