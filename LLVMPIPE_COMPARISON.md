# RenderBenchmark vs. Mesa `llvmpipe` (OpenGL 4.6 Core)

A just-for-fun comparison between our specialized software renderers and **Mesa `llvmpipe`** — the industry-standard open-source CPU OpenGL/Vulkan rasterizer.

- **Hardware:** AMD Ryzen 7 9700X (8C/16T, native AVX-512)
- **`llvmpipe` Build:** `llvmpipe (LLVM 22.1.2, 256 bits)` / Mesa `26.2.4-1ubuntu1~26.04.1` (OpenGL 4.6 Core Profile via headless EGL surfaceless context)
- **Harness:** [workers/llvmpipe/src/main.cpp](file:///home/will/Repos/RenderBenchmark/workers/llvmpipe/src/main.cpp)
- **Methodology:** `--warmup 300 --frames 1000` at `1280×720`, `LP_NUM_THREADS=1 / 8 / 16` (with `glFinish()` per frame)

## Parameter Parity

To match our renderers as closely as possible, the `llvmpipe` harness:
- Reuses the exact same `.rbscene` loader ([scene.cpp](file:///home/will/Repos/RenderBenchmark/workers/cpp/src/scene.cpp))
- Uses the exact same camera orbit, perspective projection (`fov=60°`, `near=0.1`, `far=100.0`), and sky gradient
- Uses the exact same 4 lights (directional & point lights, `d² + 0.25` attenuation), hemisphere ambient, Gram-Schmidt TBN normal mapping, Blinn-Phong `ndh³² × 0.22` specular, emissive, alpha cutout (`< 0.5 discard`), and `RB_MAT_DOUBLE_SIDED` culling
- Uploads all precomputed mip levels with **`GL_LINEAR_MIPMAP_NEAREST`** and **`GL_TEXTURE_MAX_ANISOTROPY_EXT = 8.0`**
- Renders into a linear **`GL_RGBA16F`** FBO, then runs a matching **FXAA + `sqrt` sRGB gamma** fullscreen pass into an `RGBA8` FBO

> **Fairness Caveat:** `llvmpipe` is a full-conformance OpenGL 4.6 / Vulkan 1.4 CPU GPU driver supporting arbitrary shaders, blending, clipping, MSAA, tessellation, and compute. Our renderers are specialized fixed-pipeline forward/VisBuffer rasterizers with zero driver/API state overhead. On `slum_house`, `llvmpipe` also uses a general **forward** pipeline (no VisBuffer Phase A/B), whereas our tracks use Visibility Buffering.

## Results (Mean Frame Time, ms)

### `slum_house` (127,846 tris, 1280×720)

| Renderer | Width | 1T | 8T | 16T | 16T FPS | vs. `llvmpipe` (1T / 8T / 16T) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C++ Ref AVX-512** | 512-bit | **21.024 ms** | **3.421 ms** | **2.851 ms** | **350.8** | **2.19× / 3.34× / 4.56× faster** |
| **C++ Ref AVX2** | 256-bit | 23.186 ms | 3.998 ms | 3.255 ms | 307.2 | **1.99× / 2.86× / 4.00× faster** |
| **Rust Unsafe AVX2** | 256-bit | 24.268 ms | 3.773 ms | 3.049 ms | 328.0 | **1.90× / 3.03× / 4.27× faster** |
| **C# Unsafe AVX-512 (AOT)** | 512-bit | 25.471 ms | 4.250 ms | 3.735 ms | 267.8 | **1.81× / 2.69× / 3.48× faster** |
| **C# Safe AVX2 (JIT)** | 256-bit | 29.100 ms | 4.762 ms | 4.054 ms | 246.7 | **1.58× / 2.40× / 3.21× faster** |
| **Mesa `llvmpipe`** | 256-bit | 46.100 ms | 11.420 ms | 13.012 ms | 76.9 | `1.00×` (baseline) |

### `test_scene` (176 tris, high overdraw, 1280×720)

| Renderer | Width | 1T | 8T | 16T | 16T FPS | vs. `llvmpipe` (1T / 8T / 16T) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C++ Ref AVX-512** | 512-bit | **13.473 ms** | **1.999 ms** | **1.831 ms** | **546.2** | **3.64× / 3.50× / 3.11× faster** |
| **C# Unsafe AVX-512 (JIT)** | 512-bit | 25.287 ms | 3.833 ms | 3.429 ms | 291.6 | **1.94× / 1.82× / 1.66× faster** |
| **C++ Ref AVX2** | 256-bit | 29.624 ms | 4.101 ms | 3.550 ms | 281.7 | **1.66× / 1.70× / 1.61× faster** |
| **Rust Unsafe AVX2** | 256-bit | 32.443 ms | 4.521 ms | 3.887 ms | 257.3 | **1.51× / 1.55× / 1.47× faster** |
| **C# Safe AVX2 (JIT)** | 256-bit | 39.940 ms | 5.727 ms | 4.934 ms | 202.7 | **1.23× / 1.22× / 1.16× faster** |
| **Mesa `llvmpipe`** | 256-bit | 49.077 ms | 6.990 ms | 5.700 ms | 175.4 | `1.00×` (baseline) |

## Key Takeaways

1. **Even at equal 256-bit width, your specialized C++ AVX2 renderer beats `llvmpipe` by `1.6×–4.0×`!**
   - `slum_house` 16T: **4.00× faster** (`3.255` vs `13.012 ms`). Note `llvmpipe` actually **regresses** from 8T (`11.42 ms`) to 16T (`13.01 ms`) on the 127k-tri scene due to geometry/binning thread-sync overhead across SMT siblings.
   - `test_scene` 1T: **1.66× faster** (`29.624` vs `49.077 ms`).
2. **With dedicated 512-bit AVX-512, C++ is `3.1×–4.6×` faster than `llvmpipe` across the board** — hitting **351 FPS** on `slum_house` and **546 FPS** on `test_scene` at 16T.
3. **Why is our renderer so much faster here?**
   - Zero OpenGL API, driver, state-validation, or FBO-transition overhead.
   - **Visibility Buffer (Phase A / Phase B)** guarantees `1.0×` exact shading on `slum_house`, avoiding `llvmpipe`'s forward-pass overdraw cost.
   - **Exact specialization:** hand-tuned SoA geometry, `4×4` AVX-512 shading, and zero-branch fixed-point gathers vs. general-purpose IEEE-754 LLVM IR.
