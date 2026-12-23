# Go Worker — Progress Report

**Status:** **Complete & Benchmarked** (`go1.27.5 linux/amd64`, zero external deps, zero cgo)  
**Build Flags:** `GOEXPERIMENT=simd GOAMD64=v3 go build -C workers/go -o rb_worker_go_bin .` (portable scalar build also supported with plain `go build`)  
**Hardware:** AMD Ryzen 7 9700X (8C / 16T, `AVX2`, `FMA`)

---

## Final 1,000-Frame Benchmark — Go `archsimd` (`--warmup 300 --frames 1000`, `1280×720`, All Passes ON)

*(Matches the exact methodology and frames `300..1299` in [BENCHMARK_COMPARISON.md](file:///home/will/Repos/RenderBenchmark/BENCHMARK_COMPARISON.md).)*

| Scene | Threads | Mean Frame | FPS | Clear | Geom | Raster | FXAA | p50 / p95 / p99 | Peak RSS | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** | 1 | **`36.604 ms`** | **27.3** | `0.30` | `3.57` | `29.37` | `3.36` | `36.615 / 39.896 / 40.647` | **`142.8 MB`** | **1.38×** |
| **`slum_house`** | 8 | **`7.336 ms`** | **136.3** | `0.19` | `0.97` | `5.61` | `0.57` | `7.294 / 8.095 / 8.446` | **`147.9 MB`** | **1.72×** |
| **`slum_house`** | 16 | **`5.401 ms`** | **185.1** | `0.19` | `0.78` | `3.95` | `0.48` | `5.327 / 6.061 / 7.066` | **`149.9 MB`** | **1.49×** |
| **`test_scene`** | 1 | **`64.597 ms`** | **15.5** | `0.22` | `0.02` | `57.93` | `6.44` | `63.818 / 72.861 / 76.816` | **`30.1 MB`** | **1.61×** |
| **`test_scene`** | 8 | **`11.537 ms`** | **86.7** | `0.07` | `0.03` | `10.40` | `1.03` | `11.479 / 13.213 / 13.984` | **`32.1 MB`** | **2.06×** |
| **`test_scene`** | 16 | **`8.385 ms`** | **119.3** | `0.09` | `0.06` | `7.40` | `0.84` | `8.273 / 9.902 / 10.821` | **`32.9 MB`** | **1.76×** |

## Final 1,000-Frame Benchmark — Go Scalar (`go build`, no SIMD)

| Scene | Threads | Mean Frame | FPS | Clear | Geom | Raster | FXAA | p50 / p95 / p99 | Peak RSS | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slum_house`** | 1 | **`51.611 ms`** | **19.4** | `0.41` | `3.51` | `40.54` | `7.15` | `52.048 / 53.870 / 54.331` | **`142.8 MB`** | **1.94×** |
| **`slum_house`** | 8 | **`9.446 ms`** | **105.9** | `0.20` | `1.10` | `6.89` | `1.24` | `9.407 / 10.410 / 10.842` | **`147.0 MB`** | **2.22×** |
| **`slum_house`** | 16 | **`7.264 ms`** | **137.7** | `0.21` | `0.93` | `5.04` | `1.08` | `7.221 / 7.983 / 8.591` | **`149.7 MB`** | **2.00×** |
| **`test_scene`** | 1 | **`109.545 ms`** | **9.1** | `0.38` | `0.02` | `98.59` | `10.56` | `110.400 / 121.248 / 125.712` | **`30.4 MB`** | **2.74×** |
| **`test_scene`** | 8 | **`17.579 ms`** | **56.9** | `0.12` | `0.03` | `15.56` | `1.88` | `17.538 / 19.606 / 20.360` | **`32.3 MB`** | **3.14×** |
| **`test_scene`** | 16 | **`13.051 ms`** | **76.6** | `0.15` | `0.05` | `11.29` | `1.56` | `13.023 / 14.574 / 15.084` | **`33.1 MB`** | **2.74×** |

---

## Optimization Progression (`--warmup 30 --frames 60`, `1280×720`, All Passes ON)

| Step | Change | `slum_house` 1T | `slum_house` 8T | `slum_house` 16T | `test_scene` 1T | `test_scene` 8T | `test_scene` 16T |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | Pure Go scalar baseline | `52.681 ms` | `9.884 ms` | `7.415 ms` | `102.881 ms` | `16.714 ms` | `12.425 ms` |
| **1** | `simd/archsimd` (opaque `Albedo+Normal` only) | `47.983 ms` | `10.610 ms` | `7.293 ms` | `59.157 ms` | `10.560 ms` | `9.235 ms` |
| **2** | **`simd/archsimd` for ALL material flags (alpha cutout)** | **`39.481 ms`** | **`7.608 ms`** | **`5.578 ms`** | `60.437 ms` | `10.744 ms` | `7.865 ms` |
| **3** | `sampleTextureAnisoSIMD` stack-spill *(reverted)* | `46.785 ms` | `7.944 ms` | `5.829 ms` | `73.021 ms` | `11.813 ms` | `7.953 ms` |
| **4** | **Packed AVX2 `storeGamma8RGBA` (FXAA `-8.8%` to `-14.0%`)** | **`36.604 ms`** *(f1000)* | **`7.336 ms`** *(f1000)* | **`5.401 ms`** *(f1000)* | `64.597 ms` *(f1000)* | `11.537 ms` *(f1000)* | `8.385 ms` *(f1000)* |

Raw CSVs: `results/f1000_go_simd_*.csv` and `results/go_base_*.csv`.
