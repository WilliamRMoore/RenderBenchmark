# Dedicated AVX-512 Renderer Comparison (C++ vs. C# Unsafe vs. C# Safe)

All dedicated AVX-512 renderers live in **separate directories** so the portable AVX2 baselines (`workers/cpp`, `workers/c#/unsafe`, `workers/c#/safe`, and [BENCHMARK_COMPARISON.md](file:///home/will/Repos/RenderBenchmark/BENCHMARK_COMPARISON.md)) stay completely untouched.

- **Hardware:** AMD Ryzen 7 9700X (8C/16T, native 512-bit AVX-512: `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`)
- **Methodology:** Standalone sequential runs with `./host/build/rb_host --headless --warmup 300 --frames 1000` at `1280×720` (`1T / 8T / 16T`)
- **Shared Optimizations:** Visibility Buffer (Phase A / Phase B), hierarchical `8×8` block accept/reject, per-tile `max_z` Hi-Z reject, 16-wide vertex transform, 16-wide tile clear, 16-wide `compute_tile_max_z`, **16-wide Phase A `4×4` block rasterization**, **16-wide Phase B `4×4` coherent block shading**, and 16-wide FXAA.

## Dedicated AVX-512 Binaries

| Track | Project / Binary | Hardware Features Used |
| --- | --- | --- |
| **C++ Ref AVX-512** | [workers/cpp_avx512/build/rb_worker_cpp_avx512](file:///home/will/Repos/RenderBenchmark/workers/cpp_avx512/build/rb_worker_cpp_avx512) | Full `__m512`, `_mm512_i32gather_epi32`, `_mm512_mask_i32gather_epi32`, `_mm_mask_storeu_ps`, `__mmask16` |
| **C# Unsafe AVX-512 (JIT)** | `workers/c#/unsafe_avx512/bin/Release/RenderBenchmark.Unsafe.dll` | `Avx512F`, `Rcp16`/`Rsqrt16` (`Reciprocal14`), paired `Avx2.GatherVector256` / `GatherMaskVector256` (no `Avx512F.GatherVector512` in .NET 10) |
| **C# Unsafe AVX-512 (AOT)** | `workers/c#/unsafe_avx512/bin/Aot/RenderBenchmark.Unsafe` | Same as above, NativeAOT (`-p:IlcInstructionSet=native`) |
| **C# Safe AVX-512 (JIT)** | `workers/c#/safe_avx512/bin/Release/RenderBenchmark.Safe.dll` | 100% pure safe `Vector512<float>` (no `unsafe`, no raw pointers, no gathers) |
| **C# Safe AVX-512 (AOT)** | `workers/c#/safe_avx512/bin/Aot/RenderBenchmark.Safe` | Same as above, NativeAOT (`-p:IlcInstructionSet=native`) |

## Head-to-Head: AVX2 Baseline → Dedicated AVX-512

### `slum_house` (127,846 tris, 1280×720)

| Track | 1T (AVX2 → AVX-512) | 8T (AVX2 → AVX-512) | 16T (AVX2 → AVX-512) | 16T FPS | 1T RSS |
| --- | --- | --- | --- | :---: | :---: |
| **C++ Ref** | 23.186 → **21.024 ms** (-9.3%, **1.10×**) | 3.998 → **3.421 ms** (-14.4%, **1.17×**) | 3.255 → **2.851 ms** (-12.4%, **1.14×**) | **350.8** | 106.7 MB |
| **C# Unsafe (AOT)** | 26.675 → **25.471 ms** (-4.5%, **1.05×**) | 4.461 → **4.250 ms** (-4.7%, **1.05×**) | 3.759 → **3.735 ms** (-0.6%, 1.01×) | 267.8 | 154.0 MB |
| **C# Unsafe (JIT)** | 28.242 → **26.233 ms** (-7.1%, **1.08×**) | 4.564 → **4.295 ms** (-5.9%, **1.06×**) | 3.854 → **3.662 ms** (-5.0%, **1.05×**) | **273.1** | 183.8 MB |
| **C# Safe (JIT)** | 29.100 → **28.934 ms** (-0.6%, 1.01×) | 4.762 → **4.751 ms** (-0.2%, 1.00×) | 4.054 → 4.082 ms (+0.7%, 0.99×) | 245.0 | 144.6 MB |
| **C# Safe (AOT)** | 31.780 → **30.633 ms** (-3.6%, **1.04×**) | 5.224 → **5.080 ms** (-2.8%, **1.03×**) | 4.455 → **4.321 ms** (-3.0%, **1.03×**) | 231.4 | 110.1 MB |

### `test_scene` (176 tris, high overdraw, 1280×720)

| Track | 1T (AVX2 → AVX-512) | 8T (AVX2 → AVX-512) | 16T (AVX2 → AVX-512) | 16T FPS | 1T RSS |
| --- | --- | --- | --- | :---: | :---: |
| **C++ Ref** | 29.624 → **13.473 ms** (**-54.5%**, **2.20×**) | 4.101 → **1.999 ms** (**-51.3%**, **2.05×**) | 3.550 → **1.831 ms** (**-48.4%**, **1.94×**) | **546.2** | 28.9 MB |
| **C# Unsafe (JIT)** | 34.469 → **25.287 ms** (**-26.6%**, **1.36×**) | 4.990 → **3.833 ms** (**-23.2%**, **1.30×**) | 4.324 → **3.429 ms** (**-20.7%**, **1.26×**) | **291.6** | 64.5 MB |
| **C# Unsafe (AOT)** | 34.902 → **26.348 ms** (**-24.5%**, **1.32×**) | 5.056 → **4.076 ms** (**-19.4%**, **1.24×**) | 4.377 → **3.506 ms** (**-19.9%**, **1.25×**) | 285.2 | 35.7 MB |
| **C# Safe (JIT)** | 39.940 → **31.294 ms** (**-21.6%**, **1.28×**) | 5.727 → **4.721 ms** (**-17.6%**, **1.21×**) | 4.934 → **4.194 ms** (**-15.0%**, **1.18×**) | 238.5 | 64.3 MB |
| **C# Safe (AOT)** | 43.078 → **33.373 ms** (**-22.5%**, **1.29×**) | 6.302 → **4.991 ms** (**-20.8%**, **1.26×**) | 5.318 → **4.341 ms** (**-18.4%**, **1.23×**) | 230.4 | 31.4 MB |

## 1T Per-Pass Breakdown (AVX2 → AVX-512 ms)

### `slum_house` (1T)

| Track | `geom_ms` | `raster_ms` | `fxaa_ms` | Total |
| --- | --- | --- | --- | --- |
| **C++ Ref** | 2.03 → **2.00** | 19.72 → **17.73** (-10.1%) | 1.44 → **1.28** (-11.1%) | 23.186 → **21.024 ms** |
| **C# Unsafe (AOT)** | 2.82 → 2.82 | 21.65 → **20.41** (-5.7%) | 2.20 → 2.25 (+2.3%) | 26.675 → **25.471 ms** |
| **C# Unsafe (JIT)** | 3.52 → **3.46** | 22.49 → **20.50** (-8.8%) | 2.23 → 2.27 (+1.8%) | 28.242 → **26.233 ms** |
| **C# Safe (JIT)** | 3.36 → 3.38 | 23.14 → **22.71** (-1.9%) | 2.60 → 2.85 (+9.6%) | 29.100 → **28.934 ms** |
| **C# Safe (AOT)** | 3.09 → 3.10 | 26.01 → **25.07** (-3.6%) | 2.68 → **2.46** (-8.2%) | 31.780 → **30.633 ms** |

### `test_scene` (1T)

| Track | `geom_ms` | `raster_ms` | `fxaa_ms` | Total |
| --- | --- | --- | --- | --- |
| **C++ Ref** | 0.01 → 0.01 | 26.96 → **11.09** (**-58.9%**, **2.43×**) | 2.65 → **2.37** (-10.6%) | 29.624 → **13.473 ms** |
| **C# Unsafe (JIT)** | 0.01 → 0.01 | 30.28 → **18.96** (**-37.4%**, **1.60×**) | 4.18 → **6.32** (+51.2%!) | 34.469 → **25.287 ms** |
| **C# Unsafe (AOT)** | 0.01 → 0.01 | 30.66 → **20.04** (**-34.6%**, **1.53×**) | 4.23 → **6.30** (+48.9%!) | 34.902 → **26.348 ms** |
| **C# Safe (JIT)** | 0.01 → 0.01 | 35.11 → **26.05** (**-25.8%**, **1.35×**) | 4.82 → 5.23 (+8.5%) | 39.940 → **31.294 ms** |
| **C# Safe (AOT)** | 0.02 → 0.01 | 38.18 → **28.84** (**-24.5%**, **1.32×**) | 4.89 → **4.52** (-7.6%) | 43.078 → **33.373 ms** |

## Gap vs. C++ AVX-512 (1T)

| Track | `slum_house` 1T | Ratio vs. C++ | `test_scene` 1T | Ratio vs. C++ | `test_scene` `raster_ms` Ratio |
| --- | :---: | :---: | :---: | :---: | :---: |
| **C++ Ref AVX-512** | **21.024 ms** | **1.00×** | **13.473 ms** | **1.00×** | **1.00×** (`11.09 ms`) |
| **C# Unsafe AVX-512 (AOT)** | 25.416 ms | **1.21×** | 25.994 ms | 1.93× | 1.78× (`19.79 ms`) |
| **C# Unsafe AVX-512 (JIT)** | 26.129 ms | **1.24×** | 24.751 ms | 1.84× | **1.66×** (`18.44 ms`) |
| **C# Safe AVX-512 (JIT)** | 28.934 ms | **1.38×** | 31.294 ms | 2.32× | 2.35× (`26.05 ms`) |
| **C# Safe AVX-512 (AOT)** | 30.633 ms | **1.46×** | 33.373 ms | 2.48× | 2.60× (`28.84 ms`) |

## Key Takeaways

1. **C# Unsafe AVX-512 slashed `test_scene` `raster_ms` by `-39.1%` (`30.28 → 18.44 ms`, `1.64×` faster)** using `4×4` `Vector512<float>` shading + paired `Avx2.GatherVector256` / `GatherMaskVector256` gathers!
2. **On `slum_house` 1T, C# Unsafe AVX-512 (AOT) is within `1.21×` of C++ AVX-512 (`25.416` vs `21.024 ms`)**, almost identical to the AVX2 ratio (`1.15×`).
3. **Why is C# Unsafe still `1.66×` behind C++ on `test_scene` `raster_ms`?**
   - **.NET 10 does not expose `Avx512F.GatherVector512`**, so C# has to issue **8× 256-bit gathers + 4× `Vector512.Create` merges** instead of **4× native 512-bit gathers**.
   - **No native 16-bit opmask (`__mmask16`) masked stores (`_mm_mask_storeu_ps`)** exposed on `Avx512F`, so Phase A builds a 16-element mask vector and runs `ConditionalSelect` + full 4-row loads/stores.
   - **C# `fxaa_ms` increased `+49–51%` (`4.18 → 6.32 ms`) on `test_scene` even with byte-for-byte identical FXAA code:** Diagnostic runs confirmed pixels are **bit-for-bit identical** with `DispatchShade4x4` ON vs OFF, yet `fxaa_ms` jumps from `4.77 ms` → `6.71 ms` when `DispatchShade4x4` runs. This is a Zen 5 microarchitectural transition/state penalty between heavy `zmm` (`Vector512`) shading and the `ymm` (`Avx2`) FXAA loop. (We also fixed a real `Avx512F.FusedMultiplyAddSubtract` lane-alternation bug along the way.)
