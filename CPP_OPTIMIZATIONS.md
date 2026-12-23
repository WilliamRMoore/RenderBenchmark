# C++ Reference Renderer — Optimization Guide & Porting Blueprint

This document explains **every optimization** built into the C++ reference worker ([workers/cpp/](file:///home/will/Repos/RenderBenchmark/workers/cpp/)), **why** it works, how much faster it made the renderer, and **how to recreate it** in **Rust** (`safe` & `unsafe`), **C#** (`safe` & `unsafe`), and **JavaScript** (Node.js / V8).

> **Target Hardware:** AMD Ryzen 7 9700X (8C / 16T, `AVX2`, `FMA`, `48 KB` L1d / `1 MB` L2 per core, `32 MB` L3)  
> **Build Flags:** `-std=c++20 -O3 -march=native -DNDEBUG -fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic`  
> **Resolution & Settings:** `1280×720`, all passes ON (8× Anisotropic Filtering, Normal Mapping, FXAA, Alpha Cutout)

---

## 1. Locked Golden Reference Numbers

| Scene | Threads | Mean Frame Time | FPS | RSS (Peak) | Total Speedup vs Start |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** (127,846 tris) | **1** | **`26.610 ms`** | **37.6 FPS** | `169.9 MB` | **1.50×** *(from `39.96 ms`)* |
| **`slum_house`** (127,846 tris) | **8** | **`4.693 ms`** | **213.1 FPS** | `170.0 MB` | **1.44×** *(from `6.75 ms`)* |
| **`slum_house`** (127,846 tris) | **16** | **`3.799 ms`** | **263.2 FPS** | `170.0 MB` | **1.67×** *(from `6.33 ms`)* |
| **`test_scene`** (176 tris, heavy grazing floor) | **1** | **`38.189 ms`** | **26.2 FPS** | `56.9 MB` | **2.31×** *(from `88.16 ms`)* |
| **`test_scene`** (176 tris, heavy grazing floor) | **8** | **`5.786 ms`** | **172.8 FPS** | `56.9 MB` | **1.83×** *(from `10.57 ms`)* |
| **`test_scene`** (176 tris, heavy grazing floor) | **16** | **`4.743 ms`** | **210.8 FPS** | `57.0 MB` | — |

---

## 2. Foundational Architecture Optimizations (Built-In From Day 1)

These core data-oriented patterns are mandatory across **all** languages so the benchmark stays apples-to-apples:

1. **Zero per-frame heap allocations (Linear Bump Arenas)**
   - **What:** `PermanentArena` (scene meshes, textures, mips), `FrameArena` (transformed tris, tile bins — reset to `offset = 0` in `O(1)` every frame), and `ScratchArena` (per-pass temporaries).
   - **Why:** Eliminates `malloc`/`free` and garbage collector (GC) pauses inside the frame loop.
   - **Porting:**
     - **Rust:** Preallocated `Vec<u8>` / raw aligned buffer + offset counter.
     - **C#:** `Span<T>` over preallocated arrays (`safe`) or `NativeMemory.AlignedAlloc` (`unsafe`).
     - **JS:** Preallocated `ArrayBuffer` / `SharedArrayBuffer` with manual cursor offsets.

2. **Structure of Arrays (SoA) Memory Layout**
   - **What:** Store positions, normals, tangents, UVs, and render targets as separate flat contiguous arrays (`pos_x[]`, `pos_y[]`, `pos_z[]`, `color_r[]`, `color_g[]`, `color_b[]`, `depth_buf[]`).
   - **Why:** Matches SIMD register layout directly (load 8 `x` values in one instruction) and avoids wasting cache bandwidth on unused fields during passes like clear, vertex transform, and FXAA.
   - **Porting:** Identical in Rust, C#, and JS (`Float32Array` per channel).

3. **Zero-Copy `.rbscene` Loading & Power-of-2 Mip Masks**
   - **What:** One binary read straight into `PermanentArena` with precomputed `w_mask = width - 1` and `h_mask = height - 1`.
   - **Why:** Replaces slow `% width` / `% height` modulo divisions during texture wrapping with a single bitwise `& w_mask`.
   - **Porting:** Identical in all languages.

4. **Lock-Free Fused Geometry + Tile Binning**
   - **What:** Partition `FrameArena` into one private sub-arena per worker thread. Each thread transforms, clips, and bins its own slice of triangles with **zero mutexes, zero atomics, and zero merge pass**.
   - **Why:** Cut `slum_house` 8T geometry + binning time from `4.49 ms` → `0.73 ms` (**6.1× speedup**).
   - **Porting:** Identical using scoped thread slices (Rust), `Parallel.For` thread-local bins (C#), or `worker_threads` chunk offsets (JS).

5. **Fast Math Approximations & Pre-multiplied Perspective Attributes**
   - **What:** `rb_fast_rsqrt` (`_mm_rsqrt_ss` + 1 Newton-Raphson step), branchless IEEE-754 `rb_fast_log2` for mip selection, `pow(ndh, 32)` as **5 squarings**, `sqrt(c)` fast gamma (~2.0), and attributes pre-multiplied by `1/w` once per triangle.
   - **Why:** Replaces expensive `powf`, `log2f`, and `1/sqrt` calls with a handful of multiply-adds.
   - **Porting:** Mirror the exact same formulas across all workers for pixel parity.

6. **Anisotropic Footprint Hoisting & Matched-Mip Normal Mapping**
   - **What:** Compute the UV Jacobian (`du_dx, dv_dx, du_dy, dv_dy`) and `AnisoParams` **once per 2×2 quad** instead of once per pixel, and sample the normal map at the matched mip level with bilinear filtering.
   - **Why:** Cuts redundant `rsqrt`/`log2`/aniso setup by up to 4× and halves texture fetches for normal-mapped surfaces.
   - **Porting:** Identical in all languages.

7. **Exact `--threads 1` Inline Fast Path**
   - **What:** When `--threads 1`, `thread_pool_parallel_for` executes directly on the calling thread with zero atomics, locks, or condition variables.
   - **Why:** Guarantees pure single-threaded throughput measurements with zero threading tax.
   - **Porting:** Same check in Rust, C#, and JS.

---

## 3. Step-by-Step Optimization Backlog Results

| Step | Optimization | File(s) | `slum_house` 1T | `slum_house` 8T | `test_scene` 8T | Verdict |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **0** | **Starting Baseline** | — | `39.960 ms` | `6.753 ms` | `10.573 ms` | Reference |
| **1** | **True Early-Z** (before UV divide & aniso setup) | `renderer.cpp` | `38.957 ms` | `6.468 ms` | `10.503 ms` | **Kept** (`-1.00 ms` 1T) |
| **2** | **4-Wide SSE Quad Shading** (`__m128`) | `math_simd.h`, `renderer.cpp` | **`30.421 ms`** | **`5.184 ms`** | **`7.487 ms`** | **Kept** (**-23% to -29%!**) |
| **3** | **Hoist Invariants** (`PreparedLight` + analytic edge slopes) | `renderer.cpp` | `30.688 ms` | `5.426 ms` | `7.427 ms` | **Kept** (cleaner, zero dead code) |
| **4** | **Packed `uint32_t` Texel Loads + Fixed-Point SSE Bilinear** | `renderer.cpp` | **`29.280 ms`** | **`5.096 ms`** | **`6.466 ms`** | **Kept** (**-0.96 ms** grazing floors) |
| **5** | **AVX2 8-Wide FXAA + Vectorized Gamma** (`_mm256_sqrt_ps`) | `renderer.cpp` | **`25.748 ms`** | **`4.801 ms`** | **`5.893 ms`** | **Kept** (**-3.53 ms** 1T!) |
| **6** | **Spin-Wait Thread Pool** (`_mm_pause` + `seq_cst` wake) | `thread_pool.h` | *(inline)* | **`4.413 ms`** | `6.103 ms` | **Kept** (tighter p99: `5.31` → `4.86 ms`) |
| **7** | **Tile Size `32×32` vs `64×64`** (920 vs 240 tiles) | `renderer.h` | `25.915 ms` | `4.585 ms` | **`5.684 ms`** | **Kept `32×32`** (best 16T: **`3.646 ms`**) |
| **8** | **`4×4` Morton Z-Order Swizzled Textures** | `scene.h/.cpp`, `renderer.cpp` | `26.861 ms` | `4.851 ms` | `6.546 ms` | **Reverted** (`+0.24` to `+0.95 ms` slower!) |
| **9** | **Templated Shader Permutations** (`if constexpr`) | `renderer.cpp` | **`26.292 ms`** | `4.672 ms` | `5.944 ms` | **Kept** (zero material branches in pixel loop; `-0.22 ms` 1T) |
| **10** | **Fused Single `geom_bin` Dispatch** (`5 → 3` barriers) | `renderer.cpp` | `26.530 ms` | `4.798 ms` | `5.834 ms` | **Kept** (16T **`3.679 ms`**, `-0.23 ms` vs Step 9) |
| **11** | **Hybrid AVX2 Gather Aniso** (`taps >= 5` only) | `renderer.cpp` | `26.610 ms` | `4.693 ms` | `5.786 ms` | **Kept** (`test_scene` 1T **`38.189 ms`**, 16T **`4.743 ms` / `210.8 FPS`**!) |

---

## 4. Deep Dive on Each Optimization & How to Port It

### 1. True Early-Z Before UV Divide & Aniso Setup (`-2.6%` 1T, `-4.4%` 8T)
- **What:** Test `z < depth[pidx]` and `z ∈ [0, 1]` for all covered pixels in the 2×2 quad **before** computing `1/w`, UV gradients, or `compute_aniso_params()`. Clear failing bits from the 4-bit `mask` (`mask &= ~(1u << p)`). If `mask == 0`, skip the quad completely.
- **Why:** In dense scenes like `slum_house`, occluded pixels fail depth immediately instead of wasting perspective divides and anisotropic setup math.
- **Porting:** **All languages** (C#, Rust, JS — pure algorithmic win!).

### 2. 4-Wide SSE Shading Inside the 2×2 Quad (`-22%` 1T, `-20%` 8T, `-29%` test_scene)
- **What:** Vectorize edge evaluation, `_mm_movemask_ps` coverage mask, Early-Z depth calc, perspective divide, attribute interpolation, normal/tangent normalization, Gram-Schmidt TBN, hemisphere ambient, and Blinn-Phong lighting across all 4 pixels of a quad using `__m128` + branchless `simd4_select_ps`.
- **Why:** A 2×2 quad has **exactly 4 pixels**, mapping 1-to-1 onto a 128-bit SSE register (4 floats). One instruction updates all 4 pixels at once.
- **Porting:**
  - **Rust `unsafe`:** `std::arch::x86_64` (`__m128`).
  - **Rust `safe`:** `wide::f32x4` (or portable SIMD).
  - **C# `unsafe`:** `System.Runtime.Intrinsics.X86.Sse` / `Fma` (`Vector128<float>`).
  - **C# `safe`:** `System.Numerics.Vector<float>` / `Vector128<float>` safe ops.
  - **JS:** Scalar 4-pixel unroll (V8 has no native x86 SIMD intrinsics — note this explicitly in the benchmark!).

### 3. Hoist Per-Frame Invariants & Analytic Edge Slopes (Neutral / Code Cleanliness)
- **What:** Removed unused `d0_dx..d1_dy` and 4 redundant `edge_fn()` calls per triangle; added `PreparedLight` in `ScratchArena` so directional light vectors are normalized **once per frame** instead of per quad.
- **Why:** Eliminates dead math and keeps inner loops clean. GCC 15 `-O3` already optimized away much of the overhead, and only 1 of 4 lights is directional, so runtime was neutral.
- **Porting:** **All languages** (clean, cheap win in managed runtimes where JIT hoisting is slightly less aggressive).

### 4. Packed `uint32_t` Texel Loads + Fixed-Point SSE Bilinear (`-4.6%` 1T, `-12.9%` test_scene)
- **What:** Load each RGBA8 texel as a single `uint32_t` (using `std::memcpy` for strict-aliasing safety — compiles to 1 `mov` instruction instead of 4 byte loads). Unpack with `_mm_cvtepu8_epi32` and blend all 4 channels in **integer fixed-point** (`tx, ty ∈ [0, 256]`, weights sum to `65,536`). Sum all 1–8 anisotropic taps as integers in `__m128i` and convert to `float` **only once at the end**.
- **Why:** Cuts memory load instructions by 4× and eliminates per-tap `byte→float` conversions and `1/255` multiplies. Maximum sum for 8 taps is `~133M`, safely below `INT32_MAX` (`2.1B`).
- **Porting:**
  - **Rust `unsafe` / `safe`:** `u32::from_ne_bytes` + `i32x4` SIMD (or scalar integer packing).
  - **C# `unsafe` / `safe`:** `uint` / `Vector128<int>` (`Sse41.ConvertToVector128Int32`).
  - **JS:** `Uint32Array` view over the texture `ArrayBuffer` + bitwise shifts `(c & 0xFF)` (works great in V8!).

### 5. AVX2 8-Wide FXAA + Vectorized Gamma (`-12.1%` 1T, `-5.8%` 8T, `-8.9%` test_scene)
- **What:** Process 8 horizontal pixels at a time with `__m256`: compute 5 luma values with FMA, generate an 8-bit `edge_mask` via `_mm256_movemask_ps`. If `edge_mask == 0` (flat regions — majority of the frame), **skip all edge math** and jump straight to `store_gamma8_rgba()`. For active edge pixels, iterate only set bits (`__builtin_ctz` + `mask &= mask - 1`). Replace 2.76M scalar `std::sqrt()` calls with `_mm256_sqrt_ps` and `std::round()` with fast positive truncation.
- **Why:** FXAA touches all `921,600` pixels every frame, making it a massive win for wide SIMD.
- **Porting:**
  - **Rust `unsafe`:** `std::arch::x86_64` AVX2 (`__m256`).
  - **Rust `safe`:** `wide::f32x8` + bitmask skip.
  - **C# `unsafe`:** `Avx2` / `Avx` (`Vector256<float>`).
  - **C# `safe`:** `Vector256<float>` safe APIs.
  - **JS:** Early-out flat check + fast `Math.sqrt` (no AVX2).

### 6. Spin-Wait Thread Pool (`-2.8%` 8T, p99 jitter `5.31` → `4.86 ms`)
- **What:** Helper threads spin briefly (`RB_SPIN_ITERS = 4096`) with `_mm_pause()` checking `generation_atomic` before falling back to `pthread_cond_wait()`. Uses a `std::atomic<uint32_t> sleeping_helpers` counter with `std::memory_order_seq_cst` so the main thread skips kernel `pthread_cond_broadcast()` when helpers are already awake (and guarantees zero data races / zero missed wakeups).
- **Why:** With 5 dispatches per frame and `< 5 ms` frame times, OS kernel sleep/wake latency adds noticeable overhead and jitter.
- **Porting:**
  - **Rust:** `rayon` (already has built-in spin-wait work stealing!) or custom spin-wait pool.
  - **C#:** `Parallel.For` or persistent `Thread` pool with `SpinWait`.
  - **JS:** `worker_threads` + `SharedArrayBuffer` with brief `Atomics.load` spin before `Atomics.wait`.

### 7. Tile Size `32×32` vs `64×64` (`-2.2%` 16T, `-6.9%` test_scene)
- **What:** Changed `RB_TILE_SIZE` from `64u` (240 tiles, ~`64 KB` working set) to `32u` (920 tiles, ~`16 KB` working set).
- **Why:** Much better dynamic load balancing across 16 threads and fits comfortably inside L1 data cache. Slight extra binning duplication on 1T/8T (`+0.17 ms`), which is a great systems tradeoff to discuss.
- **Porting:** Use `32×32` across all workers for apples-to-apples tile comparisons.

### 8. *Tested & Reverted:* `4×4` Morton Z-Order Swizzled Textures
- **What:** Swizzled power-of-2 mips at load time into `4×4` pixel Morton Z-order blocks (`64 bytes` = 1 exact x86 cache line).
- **Why we reverted it:** It was **`+0.24 ms` to `+0.95 ms` slower on every single benchmark** (`test_scene` was **15% slower!**). On a modern Ryzen 7 9700X with mipmaps and huge L1/L2 caches, the extra per-tap bit-shifts, masks, LUT lookups, and branch cost **more** than the cache misses saved. GPUs decode Morton in dedicated silicon wires; CPUs pay real instructions for it.
- **Porting:** Keep linear row-major textures in all workers! *(Awesome "myth-busted" talking point for the video.)*

### 9. Templated Shader Permutations (`if constexpr`, zero inner-loop material branches)
- **What:** Wrapped the SSE triangle loop in `template <bool HasAlbedo, bool HasNormal, bool AlphaCut, bool HasEmiss> static void rasterize_tri_sse(...)` and dispatched the exact permutation once per triangle via a `switch`. Non-inlined (`static`, not `static inline`) to avoid 16× I-cache bloat inside `rasterize_tile_job`.
- **Why:** Removes every material-flag `if` check from the 2×2 pixel loop using idiomatic C++20 `if constexpr`.
- **Porting:**
  - **Rust:** Generic `const` booleans (`fn rasterize_tri<const HAS_ALBEDO: bool, ...>`).
  - **C#:** Generic struct-constrained specialization (`where T : struct`) or branch-hoisted per-material loops.
  - **JS:** Specialized small functions per material flag combo (V8 inlines them monomorphically!).

### 10. Fused Single `geom_bin` Dispatch (`5 → 3` thread-pool wakes)
- **What:** Pre-transform all meshes into one contiguous `clip_x/y/z/w` scratch buffer (indexed by `mesh_voff[mi]`), then dispatch `thread_pool_parallel_for` **once** for all meshes instead of once per mesh.
- **Why:** Cuts `slum_house` thread-pool barriers from 5 → 3 per frame (`geom_bin`, `raster`, `fxaa`), saving `~0.23 ms` at 16T.
- **Porting:** **All languages** — straightforward single parallel dispatch across all meshes.

### 11. Hybrid AVX2 Gather Anisotropic Sampler (`ap.taps >= 5` only)
- **What:** When `ap.taps >= 5`, compute all 8 UV coords, floors, wrap masks, and fixed-point weights in 8-wide AVX2, then fetch all 4 bilinear corners per tap with `_mm256_mask_i32gather_epi32` and blend in 8-wide integer AVX2. For `ap.taps <= 4`, fall back to the fast fixed-point SSE loop (because 8-wide gather setup overhead hurt 2–3 tap surfaces in `slum_house` by `+1.08 ms`!).
- **Why:** New all-time records on grazing `test_scene` (**`38.189 ms` 1T**, **`4.743 ms` / `210.8 FPS` 16T**) while keeping `slum_house` fast.
- **Porting:**
  - **Rust `unsafe`:** `std::arch::x86_64::_mm256_mask_i32gather_epi32` when `taps >= 5`.
  - **C# `unsafe`:** `Avx2.GatherVector256` (or `Avx2.MaskGather` where supported).
  - **JS:** Scalar loop (no gather instruction in V8).
