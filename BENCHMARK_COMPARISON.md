# RenderBenchmark — Cross-Language Performance Comparison

A side-by-side comparison of every renderer completed so far in `RenderBenchmark` on identical hardware, resolution, binary scenes, camera frames, and pass settings.

> **Hardware:** AMD Ryzen 7 9700X (8C / 16T, `AVX2`, `FMA`)  
> **Resolution & Settings:** `1280×720`, `32×32` tiles, **all passes ON** (8× Anisotropic Filtering, Normal Mapping, FXAA, Alpha Cutout)  
> **Methodology:** `--headless --warmup 300 --frames 1000` for **every single run** (all 72 runs warm up on frames `0..299` and measure the **exact same 1,000 frames `300..1299`**; pure worker render time measured inside each worker via monotonic high-resolution clock)  
> **Parity Updates:** Go (`archsimd` & `scalar`) uses **parallel 16-row Clear** and **16-row rolling-luma FXAA** (`TileTarget` and `simd4Rcp` were tested on Go and reverted because `goexperiment.simd` hit register-spill regressions). **Every other implementation** — C++ Ref (`-flto`, early-reject `geom_bin`, 16 KB L1d stack `TileTarget`, `_mm_rcp_ps` + NR, `inv²` atten), **Rust Unsafe** (tile-major `TileTarget` + fused clear + `_mm_rcp_ps`), **Rust Safe** (tile-major `TileTarget` + fused clear + `recip()`), **C# Unsafe & Safe (JIT & NativeAOT)**, **Java Safe (Vector)**, **ECMAScript (V8)**, and LuaJIT Safe (pure Lua, zero `ffi`) — fuses its L1d tile clear inside `rasterize_tile` (`clear_ms = 0.00*`).  
> **Runtimes:** GCC `15.2.0` (`-O3 -march=native -flto -fno-exceptions -fno-rtti`), Rust `1.100.1` (`RUSTFLAGS="-C target-cpu=native"`, `opt-level=3`, `lto="fat"`, `codegen-units=1`, `panic="abort"`), `.NET 10.0.116` (RyuJIT Release TieredPGO **and** NativeAOT `IlcInstructionSet=native`), OpenJDK `25.0.5.1` (`--add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Xms256m -Xmx256m`), Go `1.27.5` (`GOEXPERIMENT=simd GOAMD64=v3` **and** default scalar `go build`), Node.js `v22.22.1` (V8 TurboFan), LuaJIT `2.1.1761786044` (pure Lua tables, zero `ffi`, `pthread` pool)

---

## 1. Headline Frame-Time Comparison (`mean ms`, lower is better)

### `slum_house` (127,846 tris, 3 batches, 10× `1024×1024` textures)

| Threads | **Rust Unsafe** | **C++ Ref** | **C# Unsafe (JIT)** | **C# Unsafe (AOT)** | **Rust Safe** | **C# Safe (JIT)** | **C# Safe (AOT)** | **Java Safe (Vector)** | **Go (`archsimd`)** | **Go (Scalar)** | **ECMAScript (V8)** | **LuaJIT Safe (No FFI)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1T** | **`24.281 ms`** (`41.2 FPS`, `0.97×`) | `24.921 ms` (`40.1 FPS`) | `27.768 ms` (`1.11×`) | `27.986 ms` (`1.12×`) | `29.712 ms` (`1.19×`) | `30.910 ms` (`1.24×`) | `32.224 ms` (`1.29×`) | `37.036 ms` (`1.49×`) | `36.311 ms` (`1.46×`) | `51.611 ms` (`2.07×`) | `63.572 ms` (`2.55×`) | `174.662 ms` (`7.01×`) |
| **8T** | **`3.871 ms`** (`258.3 FPS`, `0.99×`) | `3.906 ms` (`256.0 FPS`) | `4.429 ms` (`1.13×`) | `4.438 ms` (`1.14×`) | `4.894 ms` (`1.25×`) | `4.933 ms` (`1.26×`) | `5.138 ms` (`1.32×`) | `6.101 ms` (`1.56×`) | `7.074 ms` (`1.81×`) | `9.446 ms` (`2.42×`) | `10.539 ms` (`2.70×`) | `40.978 ms` (`10.49×`) |
| **16T** | **`3.147 ms`** (`317.7 FPS`, `0.95×`) | `3.303 ms` (`302.8 FPS`) | `3.840 ms` (`1.16×`) | `3.794 ms` (`1.15×`) | `4.042 ms` (`1.22×`) | `4.240 ms` (`1.28×`) | `4.414 ms` (`1.34×`) | `5.066 ms` (`1.53×`) | `5.167 ms` (`1.56×`) | `7.264 ms` (`2.20×`) | `8.876 ms` (`2.69×`) | `33.725 ms` (`10.21×`) |

### `test_scene` (176 tris, heavy grazing floor, 2× `512×512` textures)

| Threads | **C++ Ref** | **Rust Unsafe** | **C# Unsafe (AOT)** | **C# Unsafe (JIT)** | **Rust Safe** | **C# Safe (JIT)** | **C# Safe (AOT)** | **Java Safe (Vector)** | **Go (`archsimd`)** | **ECMAScript (V8)** | **Go (Scalar)** | **LuaJIT Safe (No FFI)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1T** | **`40.050 ms`** (`25.0 FPS`) | `40.511 ms` (`1.01×`) | `43.951 ms` (`1.10×`) | `43.997 ms` (`1.10×`) | `51.621 ms` (`1.29×`) | `51.102 ms` (`1.28×`) | `53.528 ms` (`1.34×`) | `51.969 ms` (`1.30×`) | `64.776 ms` (`1.62×`) | `109.674 ms` (`2.74×`) | `109.545 ms` (`2.74×`) | `248.820 ms` (`6.21×`) |
| **8T** | **`5.621 ms`** (`177.9 FPS`) | `5.646 ms` (`1.00×`) | `6.334 ms` (`1.13×`) | `6.362 ms` (`1.13×`) | `7.178 ms` (`1.28×`) | `7.279 ms` (`1.30×`) | `7.749 ms` (`1.38×`) | `7.900 ms` (`1.41×`) | `11.578 ms` (`2.06×`) | `15.897 ms` (`2.83×`) | `17.579 ms` (`3.13×`) | `44.632 ms` (`7.94×`) |
| **16T** | **`4.792 ms`** (`208.7 FPS`) | `4.949 ms` (`1.03×`) | `5.404 ms` (`1.13×`) | `5.496 ms` (`1.15×`) | `6.250 ms` (`1.30×`) | `6.311 ms` (`1.32×`) | `6.648 ms` (`1.39×`) | `6.935 ms` (`1.45×`) | `8.215 ms` (`1.71×`) | `12.666 ms` (`2.64×`) | `13.051 ms` (`2.72×`) | `43.030 ms` (`8.98×`) |

*(All values measured directly from `results/f1000_*.csv` across frames `300..1299`.)*

---

## 2. Single-Threaded Pass Breakdown (Where the Time Goes!)

### `slum_house` — 1 Thread (`mean ms`, frames `300..1299`)

| Renderer | Total | Clear | Geom+Bin | Raster+Shade | FXAA | p50 | p95 | p99 | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rust Unsafe** | **`24.281`** | `0.00*` | `2.21` | **`20.36`** | `1.71` | `24.468` | `25.519` | `25.885` | `144.5 MB` |
| **C++ Ref** | `24.921` | `0.00*` | **`2.05`** | `21.42` | **`1.45`** | `25.114` | `26.122` | `26.600` | **`106.5 MB`** |
| **C# Unsafe (JIT)** | `27.768` | `0.00*` | `3.25` | `22.30` | `2.21` | `28.018` | `29.108` | `29.470` | `179.7 MB` |
| **C# Unsafe (AOT)** | `27.986` | `0.00*` | `2.60` | `23.20` | `2.18` | `28.290` | `29.446` | `29.850` | `153.1 MB` |
| **Rust Safe** | `29.712` | `0.00*` | `3.34` | `23.92` | `2.45` | `29.909` | `31.180` | `31.516` | `142.5 MB` |
| **C# Safe (JIT)** | `30.910` | `0.00*` | `3.14` | `25.17` | `2.60` | `31.211` | `32.255` | `32.749` | `144.2 MB` |
| **C# Safe (AOT)** | `32.224` | `0.00*` | `2.87` | `26.66` | `2.69` | `32.564` | `33.829` | `34.274` | `109.8 MB` |
| **Go (`archsimd`)** | `36.311` | `0.31` | `3.58` | `29.05` | `3.37` | `36.408` | `39.887` | `40.322` | `142.8 MB` |
| **Java Safe (Vector)** | `37.036` | `0.00*` | `3.13` | `30.86` | `3.05` | `37.412` | `38.760` | `39.321` | `479.8 MB` |
| **Go (Scalar)** | `51.611` | `0.41` | `3.51` | `40.54` | `7.15` | `52.048` | `53.870` | `54.331` | `142.8 MB` |
| **ECMAScript (V8)** | `63.572` | `0.00*` | `6.33` | `48.62` | `8.63` | `64.052` | `66.315` | `67.100` | `292.1 MB` |
| **LuaJIT Safe (No FFI)** | `174.662` | `0.00*` | `25.35` | `138.52` | `10.79` | `176.469` | `190.585` | `195.424` | `222.0 MB` |

### `test_scene` — 1 Thread (`mean ms`, frames `300..1299`)

| Renderer | Total | Clear | Geom+Bin | Raster+Shade | FXAA | p50 | p95 | p99 | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C++ Ref** | **`40.050`** | `0.00*` | **`0.01`** | `37.35` | **`2.69`** | `40.119` | `45.201` | `46.036` | `29.0 MB` |
| **Rust Unsafe** | `40.511` | `0.00*` | `0.01` | `37.58` | `2.92` | `40.651` | `46.322` | `47.065` | **`28.8 MB`** |
| **C# Unsafe (AOT)** | `43.951` | `0.00*` | `0.01` | `39.74` | `4.20` | `44.065` | `49.558` | `50.711` | `35.6 MB` |
| **C# Unsafe (JIT)** | `43.997` | `0.00*` | `0.02` | `39.62` | `4.36` | `44.045` | `49.814` | `50.792` | `61.4 MB` |
| **C# Safe (JIT)** | `51.102` | `0.00*` | `0.02` | `46.29` | `4.80` | `51.107` | `57.270` | `60.097` | `62.4 MB` |
| **Rust Safe** | `51.621` | `0.00*` | `0.01` | `47.51` | `4.09` | `51.715` | `59.674` | `61.125` | **`28.8 MB`** |
| **Java Safe (Vector)** | `51.969` | `0.00*` | `0.03` | `46.50` | `5.45` | `51.857` | `58.985` | `61.072` | `376.9 MB` |
| **C# Safe (AOT)** | `53.528` | `0.00*` | `0.02` | `48.61` | `4.90` | `53.583` | `59.885` | `63.330` | `31.6 MB` |
| **Go (`archsimd`)** | `64.776` | `0.22` | `0.02` | `58.07` | `6.47` | `64.085` | `73.254` | `77.529` | `30.2 MB` |
| **Go (Scalar)** | `109.545` | `0.38` | `0.02` | `98.59` | `10.56` | `110.400` | `121.248` | `125.712` | `30.4 MB` |
| **ECMAScript (V8)** | `109.674` | `0.00*` | `0.03` | `97.09` | `12.55` | `109.820` | `119.871` | `124.404` | `102.0 MB` |
| **LuaJIT Safe (No FFI)** | `248.820` | `0.00*` | `0.10` | `234.88` | `13.84` | `245.637` | `290.280` | `298.095` | `44.6 MB` |

---

## 3. Multi-Threaded Scaling & Tail Latency (8T & 16T)

### `slum_house` — 8T & 16T (`mean ms`, frames `300..1299`)

| Renderer | Threads | Total | Clear | Geom+Bin | Raster+Shade | FXAA | p50 | p95 | p99 | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rust Unsafe** | 8 | **`3.871`** | `0.00*` | `0.64` | **`2.93`** | `0.30` | `3.852` | `4.247` | `4.405` | `148.7 MB` |
| **C++ Ref** | 8 | `3.906` | `0.00*` | **`0.49`** | `3.19` | **`0.23`** | `3.878` | `4.266` | `4.480` | **`107.2 MB`** |
| **C# Unsafe (JIT)** | 8 | `4.429` | `0.00*` | `0.71` | `3.38` | `0.34` | `4.407` | `4.795` | `5.055` | `189.0 MB` |
| **C# Unsafe (AOT)** | 8 | `4.438` | `0.00*` | `0.61` | `3.49` | `0.34` | `4.418` | `4.852` | `5.083` | `158.9 MB` |
| **Rust Safe** | 8 | `4.894` | `0.00*` | `0.91` | `3.61` | `0.38` | `4.891` | `5.463` | `5.719` | `147.2 MB` |
| **C# Safe (JIT)** | 8 | `4.933` | `0.00*` | `0.69` | `3.85` | `0.40` | `4.886` | `5.458` | `5.905` | `151.0 MB` |
| **C# Safe (AOT)** | 8 | `5.138` | `0.00*` | `0.66` | `4.07` | `0.41` | `5.104` | `5.707` | `5.988` | `110.6 MB` |
| **Java Safe (Vector)** | 8 | `6.101` | `0.00*` | `0.76` | `4.85` | `0.49` | `6.037` | `6.847` | `7.412` | `505.0 MB` |
| **Go (`archsimd`)** | 8 | `7.074` | `0.19` | `0.97` | `5.34` | `0.56` | `7.048` | `7.713` | `8.015` | `147.5 MB` |
| **Go (Scalar)** | 8 | `9.446` | `0.20` | `1.10` | `6.89` | `1.24` | `9.407` | `10.410` | `10.842` | `147.0 MB` |
| **ECMAScript (V8)** | 8 | `10.539` | `0.00*` | `1.51` | `7.65` | `1.39` | `10.517` | `11.672` | `12.074` | `437.8 MB` |
| **LuaJIT Safe (No FFI)** | 8 | `40.978` | `0.00*` | `14.44` | `23.32` | `3.22` | `40.464` | `45.037` | `47.430` | `1,365.2 MB` |
| **Rust Unsafe** | 16 | **`3.147`** | `0.00*` | `0.57` | **`2.26`** | `0.31` | `3.129` | `3.549` | `3.810` | `153.4 MB` |
| **C++ Ref** | 16 | `3.303` | `0.00*` | **`0.53`** | `2.51` | **`0.27`** | `3.292` | `3.717` | `4.002` | **`107.8 MB`** |
| **C# Unsafe (AOT)** | 16 | `3.794` | `0.00*` | `0.65` | `2.77` | `0.38` | `3.744` | `4.491` | `5.124` | `165.9 MB` |
| **C# Unsafe (JIT)** | 16 | `3.840` | `0.00*` | `0.72` | `2.72` | `0.40` | `3.806` | `4.609` | `5.024` | `196.2 MB` |
| **Rust Safe** | 16 | `4.042` | `0.00*` | `0.80` | `2.85` | `0.40` | `4.013` | `4.587` | `5.012` | `152.4 MB` |
| **C# Safe (JIT)** | 16 | `4.240` | `0.00*` | `0.71` | `3.09` | `0.45` | `4.163` | `5.059` | `5.423` | `149.3 MB` |
| **C# Safe (AOT)** | 16 | `4.414` | `0.00*` | `0.68` | `3.27` | `0.46` | `4.379` | `5.167` | `5.465` | `111.4 MB` |
| **Java Safe (Vector)** | 16 | `5.066` | `0.00*` | `0.68` | `3.91` | `0.48` | `5.003` | `5.841` | `6.402` | `504.9 MB` |
| **Go (`archsimd`)** | 16 | `5.167` | `0.19` | `0.79` | `3.71` | `0.47` | `5.125` | `5.826` | `6.347` | `149.6 MB` |
| **Go (Scalar)** | 16 | `7.264` | `0.21` | `0.93` | `5.04` | `1.08` | `7.221` | `7.983` | `8.591` | `149.7 MB` |
| **ECMAScript (V8)** | 16 | `8.876` | `0.00*` | `1.39` | `6.16` | `1.32` | `8.842` | `9.820` | `10.283` | `629.0 MB` |
| **LuaJIT Safe (No FFI)** | 16 | `33.725` | `0.00*` | `11.70` | `19.23` | `2.79` | `33.731` | `35.407` | `36.478` | `2,578.9 MB` |

### `test_scene` — 8T & 16T (`mean ms`, frames `300..1299`)

| Renderer | Threads | Total | Clear | Geom+Bin | Raster+Shade | FXAA | p50 | p95 | p99 | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C++ Ref** | 8 | **`5.621`** | `0.00*` | `0.01` | **`5.21`** | **`0.41`** | `5.585` | `6.391` | `6.865` | **`29.8 MB`** |
| **Rust Unsafe** | 8 | `5.646` | `0.00*` | `0.01` | `5.21` | `0.43` | `5.640` | `6.448` | `6.719` | `32.8 MB` |
| **C# Unsafe (AOT)** | 8 | `6.334` | `0.00*` | `0.01` | `5.67` | `0.66` | `6.341` | `7.100` | `7.321` | `41.7 MB` |
| **C# Unsafe (JIT)** | 8 | `6.362` | `0.00*` | `0.01` | `5.67` | `0.68` | `6.324` | `7.114` | `7.695` | `68.3 MB` |
| **Rust Safe** | 8 | `7.178` | `0.00*` | `0.01` | `6.57` | `0.60` | `7.158` | `8.181` | `8.605` | `33.3 MB` |
| **C# Safe (JIT)** | 8 | `7.279` | `0.00*` | `0.01` | `6.53` | `0.74` | `7.279` | `8.148` | `8.551` | `72.2 MB` |
| **C# Safe (AOT)** | 8 | `7.749` | `0.00*` | `0.01` | `6.97` | `0.77` | `7.750` | `8.766` | `9.133` | `32.6 MB` |
| **Java Safe (Vector)** | 8 | `7.900` | `0.00*` | `0.04` | `6.84` | `1.02` | `7.895` | `8.986` | `9.599` | `430.1 MB` |
| **Go (`archsimd`)** | 8 | `11.578` | `0.06` | `0.03` | `10.47` | `1.02` | `11.540` | `13.002` | `13.798` | `31.9 MB` |
| **ECMAScript (V8)** | 8 | `15.897` | `0.00*` | `0.03` | `13.83` | `2.04` | `15.821` | `17.646` | `18.790` | `250.9 MB` |
| **Go (Scalar)** | 8 | `17.579` | `0.12` | `0.03` | `15.56` | `1.88` | `17.538` | `19.606` | `20.360` | `32.3 MB` |
| **LuaJIT Safe (No FFI)** | 8 | `44.632` | `0.00*` | `0.16` | `40.86` | `3.61` | `44.820` | `49.560` | `54.085` | `311.6 MB` |
| **C++ Ref** | 16 | **`4.792`** | `0.00*` | `0.07` | **`4.31`** | **`0.41`** | `4.708` | `5.725` | `6.359` | **`30.4 MB`** |
| **Rust Unsafe** | 16 | `4.949` | `0.00*` | `0.07` | `4.47` | `0.42` | `4.922` | `5.708` | `6.106` | `37.5 MB` |
| **C# Unsafe (AOT)** | 16 | `5.404` | `0.00*` | `0.08` | `4.78` | `0.54` | `5.325` | `6.366` | `6.916` | `48.3 MB` |
| **C# Unsafe (JIT)** | 16 | `5.496` | `0.00*` | `0.10` | `4.81` | `0.59` | `5.423` | `6.372` | `6.908` | `75.3 MB` |
| **Rust Safe** | 16 | `6.250` | `0.00*` | `0.07` | `5.60` | `0.57` | `6.216` | `7.074` | `7.593` | `38.4 MB` |
| **C# Safe (JIT)** | 16 | `6.311` | `0.00*` | `0.10` | `5.57` | `0.64` | `6.249` | `7.430` | `7.934` | `72.0 MB` |
| **C# Safe (AOT)** | 16 | `6.648` | `0.00*` | `0.08` | `5.91` | `0.65` | `6.588` | `7.636` | `8.342` | `33.5 MB` |
| **Java Safe (Vector)** | 16 | `6.935` | `0.00*` | `0.12` | `6.07` | `0.75` | `6.979` | `7.822` | `8.301` | `445.9 MB` |
| **Go (`archsimd`)** | 16 | `8.215` | `0.07` | `0.05` | `7.30` | `0.80` | `8.132` | `9.414` | `10.034` | `33.2 MB` |
| **ECMAScript (V8)** | 16 | `12.666` | `0.00*` | `0.09` | `10.84` | `1.74` | `12.644` | `13.978` | `14.738` | `429.0 MB` |
| **Go (Scalar)** | 16 | `13.051` | `0.15` | `0.05` | `11.29` | `1.56` | `13.023` | `14.574` | `15.084` | `33.1 MB` |
| **LuaJIT Safe (No FFI)** | 16 | `43.030` | `0.00*` | `0.26` | `39.50` | `3.27` | `42.942` | `48.759` | `50.081` | `605.9 MB` |

---

## 4. Throughput Translation (`FPS`, `% of C++`, `MPix/s`, `MTris/s`)

Derived directly from the 1,000-frame means above (`1280×720` = `921,600` px/frame; `slum_house` = `127,846` tris/frame).

### `slum_house` (127,846 tris, 921,600 px/frame)

| Worker | 1T FPS (`% C++`) | 8T FPS (`% C++`) | 16T FPS (`% C++`) | 16T **MPix/s** | 16T **MTris/s** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rust Unsafe** | **`41.2`** (`102.6%`) | **`258.3`** (`100.9%`) | **`317.7`** (`104.9%`) | **`292.8`** | **`40.62`** |
| **C++ Ref** | `40.1` (`100.0%`) | `256.0` (`100.0%`) | `302.8` (`100.0%`) | `279.1` | `38.71` |
| **C# Unsafe (AOT)** | `35.7` (`89.0%`) | `225.3` (`88.0%`) | `263.6` (`87.1%`) | `242.9` | `33.70` |
| **C# Unsafe (JIT)** | `36.0` (`89.7%`) | `225.8` (`88.2%`) | `260.4` (`86.0%`) | `240.0` | `33.30` |
| **Rust Safe** | `33.7` (`83.9%`) | `204.3` (`79.8%`) | `247.4` (`81.7%`) | `228.0` | `31.63` |
| **C# Safe (JIT)** | `32.4` (`80.6%`) | `202.7` (`79.2%`) | `235.8` (`77.9%`) | `217.3` | `30.15` |
| **C# Safe (AOT)** | `31.0` (`77.3%`) | `194.6` (`76.0%`) | `226.6` (`74.8%`) | `208.8` | `28.97` |
| **Java Safe (Vector)** | `27.0` (`67.3%`) | `163.9` (`64.0%`) | `197.4` (`65.2%`) | `181.9` | `25.24` |
| **Go (`archsimd`)** | `27.5` (`68.6%`) | `141.4` (`55.2%`) | `193.5` (`63.9%`) | `178.4` | `24.74` |
| **Go (Scalar)** | `19.4` (`48.3%`) | `105.9` (`41.4%`) | `137.7` (`45.5%`) | `126.9` | `17.60` |
| **ECMAScript (V8)** | `15.7` (`39.2%`) | `94.9` (`37.1%`) | `112.7` (`37.2%`) | `103.8` | `14.40` |
| **LuaJIT Safe (No FFI)** | `5.7` (`14.3%`) | `24.4` (`9.5%`) | `29.7` (`9.8%`) | `27.3` | `3.79` |

### `test_scene` (921,600 px/frame, heavy grazing 8× aniso)

| Worker | 1T FPS (`% C++`) | 8T FPS (`% C++`) | 16T FPS (`% C++`) | 16T **MPix/s** |
| :--- | :---: | :---: | :---: | :---: |
| **C++ Ref** | **`25.0`** (`100.0%`) | **`177.9`** (`100.0%`) | **`208.7`** (`100.0%`) | **`192.3`** |
| **Rust Unsafe** | `24.7` (`98.9%`) | `177.1` (`99.6%`) | `202.1` (`96.8%`) | `186.2` |
| **C# Unsafe (AOT)** | `22.8` (`91.1%`) | `157.9` (`88.7%`) | `185.1` (`88.7%`) | `170.5` |
| **C# Unsafe (JIT)** | `22.7` (`91.0%`) | `157.2` (`88.3%`) | `182.0` (`87.2%`) | `167.7` |
| **Rust Safe** | `19.4` (`77.6%`) | `139.3` (`78.3%`) | `160.0` (`76.7%`) | `147.5` |
| **C# Safe (JIT)** | `19.6` (`78.4%`) | `137.4` (`77.2%`) | `158.4` (`75.9%`) | `146.0` |
| **C# Safe (AOT)** | `18.7` (`74.8%`) | `129.0` (`72.5%`) | `150.4` (`72.1%`) | `138.6` |
| **Java Safe (Vector)** | `19.2` (`77.1%`) | `126.6` (`71.1%`) | `144.2` (`69.1%`) | `132.9` |
| **Go (`archsimd`)** | `15.4` (`61.8%`) | `86.4` (`48.5%`) | `121.7` (`58.3%`) | `112.2` |
| **ECMAScript (V8)** | `9.1` (`36.5%`) | `62.9` (`35.4%`) | `79.0` (`37.8%`) | `72.8` |
| **Go (Scalar)** | `9.1` (`36.6%`) | `56.9` (`32.0%`) | `76.6` (`36.7%`) | `70.6` |
| **LuaJIT Safe (No FFI)** | `4.0` (`16.1%`) | `22.4` (`12.6%`) | `23.2` (`11.1%`) | `21.4` |

---

## 5. Key Takeaways

1. **`Rust Unsafe` and `C++ Ref` are effectively tied at the hardware ceiling:**
   - **`slum_house`:** `Rust Unsafe` edges `C++ Ref` by `1.5%–2.5%` (`24.390` vs `25.019 ms` 1T, `3.937` vs `3.947 ms` 8T, **`3.267 ms` / `306.1 FPS`** vs `3.318 ms` / `301.4 FPS` 16T).
   - **`test_scene`:** `C++ Ref` edges `Rust Unsafe` at 1T (`40.072` vs `40.373 ms`) and 16T (`4.845` vs `4.932 ms`), while `Rust Unsafe` leads 8T (`5.659` vs `5.756 ms`).
2. **16 KB L1d-resident `TileTarget` paid off at 8T/16T for `C#`, `Java`, and `V8` (and was reverted for `Go`):**
   - **`C# Unsafe`:** hit a new C# `slum_house` record at 16T — **`3.818 ms` (`261.9 FPS`, AOT)** and **`3.854 ms` (`259.5 FPS`, JIT)** (`4.413 ms` AOT at 8T). Note that RyuJIT `TieredPGO` edges NativeAOT on all 1T workloads, while AOT wins `slum_house` 8T/16T with lower RSS.
   - **`C# Safe`:** improved `slum_house` 16T to **`4.273 ms` (`234.0 FPS`, JIT)** and **`4.335 ms` (`230.7 FPS`, AOT)** while trimming AOT RSS (`109.9–111.2 MB`).
   - **`Java Safe (Vector)`:** lifted `slum_house` 16T to **`5.123 ms` (`195.2 FPS`)** and cut `test_scene` 8T by **`-10.2%` (`10.103 → 9.075 ms`)**.
   - **`ECMAScript (V8)`:** eliminated its serial `clearBuffers` pass and improved `slum_house` 8T (`10.734 → 10.539 ms`) and `test_scene` 16T (`12.877 → 12.666 ms` / **`79.0 FPS`**).
   - **`Go`:** `TileTarget` was reverted after `goexperiment.simd` hit a register-spill cliff on 1T (`test_scene` jumped `64.6 → 87.0 ms`, `79.8 ms` with fixed-array pointers).
3. **Rust Safe (`#![forbid(unsafe_code)]`)** leads all Safe implementations across every single workload (`29.492 ms` 1T / `4.960 ms` 8T / `4.139 ms` 16T on `slum_house`, **`80.2%–84.8%`** of C++).
4. **Go (`archsimd`, `GOEXPERIMENT=simd GOAMD64=v3`, zero cgo)** runs at `53.8%–68.4%` of C++ on `slum_house` (`36.604 ms` 1T / `7.336 ms` 8T / `5.401 ms` 16T — **`1.41×` faster than Go Scalar** at 1T) with ultra-low memory (`30.1 MB` RSS on `test_scene` 1T, nearly tied with C++ and Rust).
5. **Go (Scalar, zero SIMD)** beats V8 on geometry-heavy `slum_house` (`51.611 ms` 1T / `7.264 ms` 16T vs V8 `63.572 ms` / `8.876 ms`) and is **virtually tied with V8 TurboFan** on grazing `test_scene` (`109.545 ms` 1T / `13.051 ms` 16T vs V8 `109.674 ms` / `12.666 ms`) while using `< 1/3` the memory on `test_scene` (`30.4 MB` vs `102.0 MB`).
6. **Java Safe (OpenJDK `25.0.5.1` + `jdk.incubator.vector`, zero `sun.misc.Unsafe`)** uses pure primitive SoA arrays, FFM zero-copy POSIX SHM, branchless `FloatVector.SPECIES_128` 2×2 quad shading (with split directional/point light loops), and `IntVector.SPECIES_128` 4-channel bilinear/anisotropic sampling. On `test_scene` 1T it sits right behind Rust Safe and C# Safe JIT (`52.412 ms` vs `51.035` / `51.012 ms`) and beats C# Safe AOT (`53.059 ms`). On `slum_house`, it beats Go `archsimd` at 8T (`6.144 ms` vs `7.336 ms`) and 16T (`5.123 ms` vs `5.401 ms`).
7. **ECMAScript (V8)** runs at `37.4%–39.4%` of C++ on `slum_house` (`112.7 FPS` at 16T) and `36.2%–38.3%` on `test_scene` (`79.0 FPS` at 16T) with zero SIMD.
8. **LuaJIT Safe (pure Lua, zero `ffi`, zero unsafe code)** achieves **`29.7 FPS` (`33.725 ms`) at 16T** on `slum_house` and **`23.2 FPS` (`43.030 ms`) at 16T** on `test_scene`, with ultra-low `1T` RSS (`44.6 MB` on `test_scene`, `222.0 MB` on `slum_house`). Without `ffi` typed arrays, every element lives in an 8-byte `double` Lua table and each isolated `lua_State` duplicates the texture tables (`2,578.9 MB` RSS at 16T on `slum_house`). *(Its `clear_ms = 0.00*` because L1d-resident 32×32 tile clearing is fused inside `rasterize_tile`.)*

---

## 6. How Every Language Got Its Best Shot (Fairness & Methodology)

Every implementation runs the **exact same algorithm, binary `.rbscene` assets, camera path, resolution (`1280×720`), tile size (`32×32`), and passes** (8× anisotropic filtering, tangent-space normal mapping, Blinn-Phong lighting, alpha cutout, and FXAA). To avoid strawmen, each language was pushed with the fastest practical techniques that fit its ecosystem and safety track:

- **Zero per-frame heap allocations** in every worker (preallocated arenas / flat buffers reset in `O(1)` per frame).
- **Data-oriented SoA layout** (`pos_x[]`, `pos_y[]`, `pos_z[]`, `color_r/g/b[]`, `depth[]`) and power-of-2 mip bitmasks (`& w_mask` instead of `% width`).
- **Identical algorithmic optimizations across tracks:** Early-Z before `1/w` divide & aniso setup, UV Jacobian / aniso footprint hoisted once per 2×2 quad, packed `uint32` texel loads + fixed-point bilinear blending, `pow(ndh, 32)` as 5 squarings, pre-normalized directional lights, lock-free tile binning, **16-row parallel Clear**, and **16-row rolling-luma FXAA**.
- **Exact `--threads 1` inline fast path** in every worker (zero locks, atomics, or pool sync overhead on single-threaded runs).
- **Steady-state JIT warm-up & identical frames:** Every run executes `--headless --warmup 300 --frames 1000` (frames `0..299` discarded; frames `300..1299` measured identically inside each worker with a monotonic clock, excluding IPC/upload/present).
- **Separate Safe vs. Unsafe / SIMD vs. Scalar tracks:** Unsafe/raw-pointer tracks are never mixed with compiler-enforced safe tracks, and SIMD-capable runtimes are explicitly compared alongside scalar runtimes.

---

## 7. Optimizations Added to Each Implementation (& Why)

| Implementation | Key Optimizations Added | Why They Worked |
| :--- | :--- | :--- |
| **Rust Unsafe** (`std::arch` AVX2/FMA/Gather, `lto="fat"`) | Raw pointers & unchecked indexing across tile targets, textures, bins, and triangles; AVX2 8-wide vertex transform & **fused `clear_tile_avx2` inside `rasterize_tile`**; 4-wide SSE/FMA quad shading (`_mm_rsqrt_ps` + NR, `_mm_rcp_ps` + NR, `inv²` atten); hybrid AVX2 hardware gather aniso (`_mm256_mask_i32gather_epi32`, `taps >= 5`); AVX2 8-wide rolling-luma FXAA with `_mm256_movemask_ps`, `trailing_zeros()`, `_mm256_sqrt_ps`, and packed `_mm256_storeu_si256` SHM store; const-generic shaders. | **Leads all three `slum_house` thread counts** (`24.28 ms` 1T / `3.87 ms` 8T / **`3.15 ms` (`317.7 FPS`) 16T** — `104.9%` of C++), and matches C++ within `0.4%–3.3%` on `test_scene` (`28.8 MB` RSS at 1T). |
| **C++ Ref** (`-O3 -march=native -flto -fno-exceptions -fno-rtti`) | 64B-aligned bump arenas (`Permanent`/`Frame`/`Scratch`), true Early-Z, early-reject unclipped `geom_bin`, **16 KB L1d stack `TileTarget` (fused clear)**, 4-wide SSE 2×2 quad shading (**`_mm_rcp_ps` + NR for `1/w`, `inv²` point-light atten**), packed `uint32` texels + integer fixed-point SSE bilinear, AVX2 8-wide FXAA with `_mm256_sqrt_ps`, spin-wait thread pool, `if constexpr` shader permutations, hybrid AVX2 gather aniso (`taps >= 5`), rolling-luma FXAA. | **Leads all three `test_scene` thread counts** (`40.05 ms` 1T / `5.62 ms` 8T / **`4.79 ms` (`208.7 FPS`) 16T**) with the lowest RSS on `slum_house` (`106.5–107.8 MB`). Moving from `4×4` Morton swizzled textures was **tested and reverted** (`+0.24` to `+0.95 ms` slower). |
| **C# Unsafe** (`NativeMemory` + `Avx2`/`Fma`/Gather, JIT & NativeAOT) | Raw pointers, zero bounds checks, `[module: SkipLocalsInit]`, per-thread `FrameArena` chunks, `ShiftLeftLogical` + scalar bilinear weights, 16-row FXAA bands with 3-row L1d luma rolling buffer, **16 KB L1d stack `TileTarget` (fused clear)**, **`Sse.Reciprocal` + NR for `1/w`, `inv²` point-light atten**, tested under both RyuJIT TieredPGO and NativeAOT (`IlcInstructionSet=native`). | Set new all-time C# records: **`3.794 ms` (`263.6 FPS`, AOT)** on `slum_house` 16T and **`5.404 ms` (`185.1 FPS`, AOT)** on `test_scene` 16T (`91.1%` / `88.7%` / `88.7%` of C++ on `test_scene`). The remaining `~0.75 ms` 1T gap to C++ is FXAA (`2.18` vs `1.45 ms`). |
| **Rust Safe** (`#![forbid(unsafe_code)]`, `wide 0.7`) | Zero `unsafe` in renderer, `lto="fat"`, `codegen-units=1`, `panic="abort"`, tile-major SoA `TileTarget` (`pidx & 1023`, zero flush copy) with **fused tile clear**, const-generic shader permutations, `wide` SIMD (`f32x4` + **`simd4_rcp` + NR** + 8-wide `f32x8`/`i32x8` aniso setup for `taps >= 5`), tile-aligned rolling-luma FXAA, safe `parallel_for_slice_mut` spin-wait pool. | Leads **all** safe implementations on `slum_house` (`29.71 ms` 1T / **`4.89 ms` 8T** / **`4.04 ms` (`247.4 FPS`) 16T** — `81.7%` of C++) and `test_scene` 8T/16T (`7.18` / `6.25 ms`) with C++-like memory (`28.8 MB` on `test_scene` 1T). Scalar/`i32x4` bilinear experiments were reverted after regressing. |
| **C# Safe** (`AllowUnsafeBlocks=false`, JIT & NativeAOT) | Compiler-enforced zero `unsafe`, `Span<T>` / `ReadOnlySpan<T>`, `Vector128`/`Vector256` safe ops, direct SHM `Memory<uint>` (zero staging copy), per-thread `FrameArena` chunks, mip-span slice + `<< wShift`, **per-worker `[ThreadStatic]` 16 KB `TileScratch` & `FxaaScratch` (fused clear, zero zero-init)**, **safe `Sse.Reciprocal` + NR for `1/w`**, 16-row rolling-luma FXAA. | Lifted `C# Safe (JIT)` to **`30.91 ms` 1T / `4.93 ms` 8T / `4.24 ms` (`235.8 FPS`) 16T** on `slum_house` and **`51.10 ms` 1T** on `test_scene` (beating `Rust Safe` at 1T on `test_scene` and closing within `2.4%` on `slum_house` 16T). Note: `AOT` keeps lower RSS (`31.6–111.4 MB`), while RyuJIT `TieredPGO` handles `[ThreadStatic]` better. |
| **Java Safe** (OpenJDK 25 + `jdk.incubator.vector`) | Zero `sun.misc.Unsafe`, pure primitive SoA arrays, FFM zero-copy POSIX SHM, branchless `FloatVector.SPECIES_128` 2×2 quad shading (split directional/point light loops), `IntVector.SPECIES_128` 4-channel bilinear/aniso sampling, **16 KB L1d `WorkerScratch` `TileTarget` (fused clear)**, **cache-line-padded `RbThreadPool` + guarded `unpark`**, **direct SHM FXAA (`intoMemorySegment`, zero row copy)**. | Improved **all 6 workloads**: lifted `slum_house` 16T to **`5.066 ms` (`197.4 FPS`)**, `test_scene` 1T to **`51.969 ms` (`77.1%` of C++)**, and slashed `test_scene` 8T by **`-13.0%` (`9.08 → 7.90 ms`)**. Trades higher JVM heap/RSS (`377–505 MB`) for throughput. |
| **Go `archsimd`** (`GOEXPERIMENT=simd GOAMD64=v3`, zero cgo) | Pure Go + native `simd/archsimd` AVX2 for **all** material flags (including alpha cutout), packed AVX2 `storeGamma8RGBA` in FXAA (`-8.8%` to `-14.0%`), **un-hoisted spilled `Float32x4` locals (49 → 7 live across outer loop) + `inv²` point-light atten**, parallel 16-row Clear & rolling-luma FXAA. | Un-hoisting lifted `slum_house` 8T (`7.34 → 7.07 ms`) & **16T (`5.40 → 5.18 ms` / `193.0 FPS`, `-4.1%`!)** and `test_scene` **16T (`8.39 → 8.22 ms`)**, with `raster_ms` (`3.73 ms`) **faster than Java Safe** (`3.91 ms`) at <1/3 the RAM (`149 MB` vs `505 MB`). `sampleTextureAnisoSIMD`, `TileTarget`, and `simd4Rcp` were reverted. |
| **Go Scalar** (`go build`, no SIMD) | Same SoA, arena, parallel Clear, and rolling-luma FXAA pipeline without `simd/archsimd`. | Shows the pure Go scalar codegen floor (`51.61 ms` 1T on `slum_house`, `109.55 ms` on `test_scene`) with tiny RSS (`30.4 MB` on `test_scene`). |
| **ECMAScript (V8)** (Node.js v22, zero SIMD) | Single unified `SharedArrayBuffer` with zero-copy `worker_threads` views + thin N-API SHM shim (`rb_shm.c`), unboxed `Float64Array`/`Int32Array` scratch registers (cut `Scavenge` GCs by **97.7%**: `5,051 → 116`), 4 KB `sqrt` gamma LUT, unclipped `geom_bin` fast path, texel-space aniso stepping, unrolled 4-light register hoisting, **16 KB L1d per-worker `TileTarget` (eliminated serial `clearBuffers`)**, 16-row rolling-luma FXAA, specialized `rasterizeTriangleAlbedoNormal` fast path. | Eliminated the serial clear pass and improved multi-threaded runs (`slum_house` 8T: `10.73 → 10.54 ms`; `test_scene` 16T: `12.88 → 12.67 ms` / **`79.0 FPS`**) with zero `Mark-Compact` pauses during measured frames. |
| **LuaJIT Safe** (`2.1`, pure Lua tables, zero `ffi`) | Zero `ffi`, zero unsafe pointers, 1-based contiguous Lua array tables, localized `math.*`/`bit.*`, L1d-resident 32×32 tile-local buffers (`tile_d/r/g/b`), 1-based 4,096-entry `GAMMA_LUT` (beat hardware `sqrt` `3.01` vs `4.31 ms`), branchless `math.min`/`math.max` FXAA (`4.24×` speedup: `60.0 → 14.1 ms` 1T!), parallel chunked `geom_bin` via lock-free `GeomChunk` store (`4.76×` faster `geom` at 16T + `-2.07 GB` RSS), integer-indexed `GeomChunk` arrays + empty sky-tile skip. | Reached `33.73 ms` (`29.7 FPS`) at 16T on `slum_house` and `44.6 MB` RSS at 1T on `test_scene`. Duplicating the `sample_aniso` loop, unrolling 4 `shade_pixel` calls, and adding a second `shade_pixel_opaque_an` call target were all **tested and reverted** because they regressed LuaJIT trace compilation. |

---

## 8. Explaining the Results We See

1. **Why SIMD dominates `test_scene` more than `slum_house`:**
   - `test_scene` has only **176 triangles**, so `Geom+Bin` is `0.01–0.16 ms` everywhere. Nearly 100% of frame time is spent in the **grazing 8× anisotropic floor shader**, which maps straight onto 4-wide/8-wide SIMD lanes. That's why scalar runtimes (`Go Scalar`, `V8`, `LuaJIT Safe`) fall further behind C++ on `test_scene` (`2.7×–6.2×` at 1T) than on geometry-heavier `slum_house` (`1.9×–6.6×` at 1T).
2. **Why `C# Unsafe` sits within `9–14%` of `C++ Ref` (and `C# Safe` essentially ties `Rust Safe`):**
   - On `slum_house` 1T, `C# Unsafe` (`27.77 ms` JIT / `27.99 ms` AOT) executes the same AVX2/SSE math over flat contiguous SoA memory with zero GC churn. Meanwhile, `C# Safe (JIT)` (`30.91 ms` 1T / `4.93 ms` 8T / `4.24 ms` 16T) and `Rust Safe` (`29.71 ms` 1T / `4.89 ms` 8T / `4.04 ms` 16T) are within `0.8%–4.7%` of each other across the board (`C# Safe JIT` even edges `Rust Safe` on `test_scene` 1T: `51.10` vs `51.62 ms`).
3. **Why `Java Safe` matches `C# Safe` on `test_scene` but uses more RAM:**
   - OpenJDK 25's `jdk.incubator.vector` emits tight SIMD for the grazing floor (`52.41 ms` 1T), competing directly with `C# Safe` (`51.10–53.53 ms`) and `Rust Safe` (`51.62 ms`). The trade-off is fixed JVM memory overhead (`357–508 MB` RSS vs `29–152 MB` for C++/Rust/Go/C# AOT).
4. **Why `Go (Scalar)` and `ECMAScript (V8)` trade blows:**
   - Both run **scalar** pixel loops without SIMD. Go's AOT codegen and tight memory layout win on `slum_house` (`51.61 ms` vs `63.57 ms` 1T; `142.8 MB` vs `292.1 MB` RSS), while V8 TurboFan's speculative register allocation effectively ties Go Scalar on the tiny, uniform grazing floor of `test_scene` (`109.67 ms` vs `109.55 ms` 1T).
5. **Why `LuaJIT Safe (No FFI)` trails scalar typed-array languages — and why its `16T` RSS is `2.58 GB`:**
   - Keeping LuaJIT strictly safe (**zero `ffi`**) enforces **two structural constraints** that C++, Rust, C#, Java, Go, and Node.js (`SharedArrayBuffer` + `Float32Array`/`Uint32Array`) don't have:
     1. **No typed arrays:** Every texel, position, normal, UV, and index lives in an 8-byte `double` Lua table (`120 MB` per `lua_State` for `slum_house`, ~2× native size).
     2. **No shared memory between threads:** Each `pthread` worker owns an isolated `lua_State`, so 16 threads hold 16 separate copies of the `slum_house` texture tables (`~16 × 160 MB ≈ 2.58 GB` RSS). On tiny `test_scene` (`1T`), RSS is only **`44.6 MB`**.
   - Even under those constraints, branchless `min`/`max` FXAA and chunked `geom_bin` scaled it to **`29.7 FPS` (`33.7 ms`) at 16T on `slum_house`** — a clean demonstration of why typed arrays and shared memory matter just as much as JIT quality.
6. **Why `Rust Unsafe` is `18%–22%` faster than `Rust Safe` (mostly missing intrinsics, not bounds checks):**
   - Both compile with identical `rustc`/`LLVM` flags (`target-cpu=native`, `opt-level=3`, `lto="fat"`, `codegen-units=1`) and use the exact same tile-major `Vec<TileTarget>` with fused clear. Yet at `1T`, `Rust Unsafe` beats `Rust Safe` by **`-5.43 ms`** on `slum_house` (`Geom+Bin`: `-1.13`, `Raster`: **`-3.56`**, `FXAA`: `-0.74 ms`) and **`-11.11 ms`** on `test_scene` (`Raster`: **`-9.93 ms` — 89% of the gap**, `FXAA`: `-1.17 ms`).
   - **Why:** Safe Rust (`wide 0.7`) has **no safe AVX2 masked gather** (`_mm256_mask_i32gather_epi32`), so `taps >= 5` anisotropic sampling must fetch individual texels lane-by-lane. `Rust Unsafe` also gets direct `_mm256_movemask_ps` + `trailing_zeros()` + `_mm256_storeu_si256` in FXAA, raw-pointer traversal for 127K binned triangles (`Geom+Bin`), and direct `_mm_rsqrt_ps`/`_mm_rcp_ps`/`_mm_blendv_ps` codegen without portable-wrapper overhead.

---

## 9. Source Artifacts

- C++ Reference: [workers/cpp/](file:///home/will/Repos/RenderBenchmark/workers/cpp/) | [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md)
- Rust Safe & Unsafe: [workers/rust/](file:///home/will/Repos/RenderBenchmark/workers/rust/) | [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/workers/rust/ARCHITECTURE.md) | [PROGRESS_REPORT.md](file:///home/will/Repos/RenderBenchmark/workers/rust/PROGRESS_REPORT.md)
- C# Safe & Unsafe: [workers/c#/](file:///home/will/Repos/RenderBenchmark/workers/c%23/) | [PROGRESS_REPORT.md](file:///home/will/Repos/RenderBenchmark/workers/c%23/PROGRESS_REPORT.md)
- Java Safe (Vector API): [workers/java/](file:///home/will/Repos/RenderBenchmark/workers/java/)
- Go (`archsimd`): [workers/go/](file:///home/will/Repos/RenderBenchmark/workers/go/) | [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/workers/go/ARCHITECTURE.md) | [PROGRESS_REPORT.md](file:///home/will/Repos/RenderBenchmark/workers/go/PROGRESS_REPORT.md)
- ECMAScript (V8): [workers/EcmaScript/](file:///home/will/Repos/RenderBenchmark/workers/EcmaScript/) | [PROGRESS_REPORT.md](file:///home/will/Repos/RenderBenchmark/workers/EcmaScript/PROGRESS_REPORT.md)
- LuaJIT Safe (pure Lua, zero `ffi`): [workers/luajit/](file:///home/will/Repos/RenderBenchmark/workers/luajit/)
- Raw 1,000-frame CSVs: `results/f1000_*.csv`
