# RenderBenchmark — Cross-Language Performance Comparison

A side-by-side comparison of every renderer completed so far in `RenderBenchmark` on identical hardware, resolution, binary scenes, camera frames, and pass settings.

> **Hardware:** AMD Ryzen 7 9700X (8C / 16T, `AVX2`, `FMA`)  
> **Resolution & Settings:** `1280×720`, `32×32` tiles, **all passes ON** (8× Anisotropic Filtering, Normal Mapping, FXAA, Alpha Cutout)  
> **Architecture (v2 — current):** **Visibility Buffer (`8 KB` L1d tile depth + `tri_id`, exact `1.0×` shading overdraw)** + **`8×8` Hierarchical Block Accept/Reject** + **Per-Tile `max_z` Hi-Z Reject** across all 12 tracks below.  
> **Methodology:** Standalone sequential runs with `--headless --warmup 300 --frames 1000` (frames `300..1299`, except LuaJIT 1T which ran `--warmup 100 --frames 300`). Pure worker render time measured inside each worker via monotonic high-resolution clock.  
> **Raw CSVs:** `results/opt_cpp_*.csv` (`C++ Ref`) and `results/f1000_v2_*.csv` (all other 11 tracks).  
> **Runtimes:** GCC `15.2.0` (`-O3 -march=native -flto -fno-exceptions -fno-rtti`), Rust `1.100.1` (`RUSTFLAGS="-C target-cpu=native"`, `opt-level=3`, `lto="fat"`, `codegen-units=1`, `panic="abort"`), `.NET 10.0.116` (RyuJIT Release TieredPGO **and** NativeAOT `IlcInstructionSet=native`), OpenJDK `25.0.5.1` (`--add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Xms256m -Xmx256m`), Go `1.27.5` (`GOEXPERIMENT=simd GOAMD64=v3` **and** default scalar `go build`), Node.js `v22.22.1` (V8 TurboFan), LuaJIT `2.1.1761786044` (pure Lua tables, zero `ffi`, `pthread` pool)

---

## 1. Headline Frame-Time Comparison (`mean ms`, lower is better)

### `slum_house` (127,846 tris, 3 batches, 10× `1024×1024` textures)

| Threads | **Rust Unsafe** | **C++ Ref** | **C# Unsafe (AOT)** | **C# Unsafe (JIT)** | **Rust Safe** | **C# Safe (JIT)** | **C# Safe (AOT)** | **Java Safe (Vector)** | **Go (`archsimd`)** | **Go (Scalar)** | **ECMAScript (V8)** | **LuaJIT Safe (No FFI)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1T** | `24.268 ms` (`41.2 FPS`, `1.05×`) | **`23.186 ms` (`43.1 FPS`)** | `26.675 ms` (`37.5 FPS`, `1.15×`) | `28.242 ms` (`35.4 FPS`, `1.22×`) | `28.109 ms` (`35.6 FPS`, `1.21×`) | `29.100 ms` (`34.4 FPS`, `1.26×`) | `31.780 ms` (`31.5 FPS`, `1.37×`) | `32.733 ms` (`30.6 FPS`, `1.41×`) | `40.161 ms` (`24.9 FPS`, `1.73×`) | `47.775 ms` (`20.9 FPS`, `2.06×`) | `59.295 ms` (`16.9 FPS`, `2.56×`) | `163.420 ms` (`6.1 FPS`, `7.05×`) |
| **8T** | **`3.773 ms` (`265.0 FPS`, `0.94×`)** | `3.998 ms` (`250.1 FPS`) | `4.461 ms` (`224.2 FPS`, `1.12×`) | `4.564 ms` (`219.1 FPS`, `1.14×`) | `4.725 ms` (`211.6 FPS`, `1.18×`) | `4.762 ms` (`210.0 FPS`, `1.19×`) | `5.224 ms` (`191.4 FPS`, `1.31×`) | `5.537 ms` (`180.6 FPS`, `1.38×`) | `8.195 ms` (`122.0 FPS`, `2.05×`) | `8.820 ms` (`113.4 FPS`, `2.21×`) | `9.886 ms` (`101.1 FPS`, `2.47×`) | `43.013 ms` (`23.2 FPS`, `10.76×`) |
| **16T** | **`3.049 ms` (`327.9 FPS`, `0.94×`)** | `3.255 ms` (`307.2 FPS`) | `3.759 ms` (`266.0 FPS`, `1.15×`) | `3.854 ms` (`259.5 FPS`, `1.18×`) | `3.892 ms` (`257.0 FPS`, `1.20×`) | `4.054 ms` (`246.7 FPS`, `1.25×`) | `4.455 ms` (`224.5 FPS`, `1.37×`) | `4.546 ms` (`220.0 FPS`, `1.40×`) | `5.831 ms` (`171.5 FPS`, `1.79×`) | `6.698 ms` (`149.3 FPS`, `2.06×`) | `8.488 ms` (`117.8 FPS`, `2.61×`) | `35.515 ms` (`28.2 FPS`, `10.91×`) |

### `test_scene` (176 tris, heavy grazing floor, 2× `512×512` textures)

| Threads | **C++ Ref** | **Rust Unsafe** | **C# Unsafe (JIT)** | **C# Unsafe (AOT)** | **Rust Safe** | **C# Safe (JIT)** | **C# Safe (AOT)** | **Java Safe (Vector)** | **Go (`archsimd`)** | **Go (Scalar)** | **ECMAScript (V8)** | **LuaJIT Safe (No FFI)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1T** | **`29.624 ms` (`33.8 FPS`)** | `32.443 ms` (`30.8 FPS`, `1.10×`) | `34.469 ms` (`29.0 FPS`, `1.16×`) | `34.902 ms` (`28.7 FPS`, `1.18×`) | `38.825 ms` (`25.8 FPS`, `1.31×`) | `39.940 ms` (`25.0 FPS`, `1.35×`) | `43.078 ms` (`23.2 FPS`, `1.45×`) | `39.923 ms` (`25.0 FPS`, `1.35×`) | `53.148 ms` (`18.8 FPS`, `1.79×`) | `83.455 ms` (`12.0 FPS`, `2.82×`) | `92.905 ms` (`10.8 FPS`, `3.14×`) | `143.448 ms` (`7.0 FPS`, `4.84×`) |
| **8T** | **`4.101 ms` (`243.8 FPS`)** | `4.521 ms` (`221.2 FPS`, `1.10×`) | `4.990 ms` (`200.4 FPS`, `1.22×`) | `5.056 ms` (`197.8 FPS`, `1.23×`) | `5.444 ms` (`183.7 FPS`, `1.33×`) | `5.727 ms` (`174.6 FPS`, `1.40×`) | `6.302 ms` (`158.7 FPS`, `1.54×`) | `7.437 ms` (`134.5 FPS`, `1.81×`) | `9.467 ms` (`105.6 FPS`, `2.31×`) | `13.806 ms` (`72.4 FPS`, `3.37×`) | `13.767 ms` (`72.6 FPS`, `3.36×`) | `31.372 ms` (`31.9 FPS`, `7.65×`) |
| **16T** | **`3.550 ms` (`281.7 FPS`)** | `3.887 ms` (`257.3 FPS`, `1.09×`) | `4.324 ms` (`231.2 FPS`, `1.22×`) | `4.377 ms` (`228.5 FPS`, `1.23×`) | `4.750 ms` (`210.5 FPS`, `1.34×`) | `4.934 ms` (`202.7 FPS`, `1.39×`) | `5.318 ms` (`188.0 FPS`, `1.50×`) | `5.459 ms` (`183.2 FPS`, `1.54×`) | `6.607 ms` (`151.4 FPS`, `1.86×`) | `10.397 ms` (`96.2 FPS`, `2.93×`) | `11.555 ms` (`86.5 FPS`, `3.25×`) | `35.514 ms` (`28.2 FPS`, `10.00×`) |

*(All values computed directly from `results/opt_cpp_*.csv` and `results/f1000_v2_*.csv`.)*

---

## 2. Single-Threaded Pass Breakdown (Where the Time Goes!)

### `slum_house` — 1 Thread (`mean ms`)

| Renderer | Total | Clear | Geom+Bin | Raster+Shade | FXAA | p50 | p95 | p99 | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C++ Ref** | **`23.186`** | `0.00*` | **`2.03`** | **`19.72`** | **`1.44`** | `23.269` | `24.793` | `25.847` | **`106.7 MB`** |
| **Rust Unsafe** | `24.268` | `0.00*` | `2.22` | `20.35` | `1.70` | `24.442` | `25.647` | `26.276` | `145.5 MB` |
| **C# Unsafe (AOT)** | `26.675` | `0.00*` | `2.82` | `21.65` | `2.20` | `26.920` | `28.137` | `28.747` | `153.8 MB` |
| **Rust Safe** | `28.109` | `0.00*` | `3.27` | `22.47` | `2.36` | `28.371` | `29.736` | `30.212` | `143.5 MB` |
| **C# Unsafe (JIT)** | `28.242` | `0.00*` | `3.52` | `22.49` | `2.23` | `28.537` | `30.254` | `36.285` | `180.0 MB` |
| **C# Safe (JIT)** | `29.100` | `0.00*` | `3.36` | `23.14` | `2.60` | `29.318` | `30.641` | `30.892` | `140.9 MB` |
| **C# Safe (AOT)** | `31.780` | `0.00*` | `3.09` | `26.01` | `2.68` | `31.960` | `33.545` | `34.110` | `109.9 MB` |
| **Java Safe (Vector)** | `32.733` | `0.00*` | `3.11` | `26.57` | `3.05` | `33.214` | `34.556` | `35.255` | `439.1 MB` |
| **Go (`archsimd`)** | `40.161` | `0.31` | `3.57` | `32.92` | `3.36` | `40.162` | `42.333` | `46.097` | `143.3 MB` |
| **Go (Scalar)** | `47.775` | `0.41` | `3.48` | `36.72` | `7.17` | `47.811` | `50.470` | `50.759` | `142.7 MB` |
| **ECMAScript (V8)** | `59.295` | `0.00*` | `6.34` | `44.37` | `8.58` | `59.463` | `62.505` | `62.979` | `296.6 MB` |
| **LuaJIT Safe (No FFI)** | `163.420` | `0.00*` | `24.90` | `127.50` | `11.02` | `162.885` | `168.865` | `169.591` | `223.4 MB` |

### `test_scene` — 1 Thread (`mean ms`)

| Renderer | Total | Clear | Geom+Bin | Raster+Shade | FXAA | p50 | p95 | p99 | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C++ Ref** | **`29.624`** | `0.00*` | **`0.01`** | **`26.96`** | **`2.65`** | `29.653` | `33.055` | `33.827` | `28.8 MB` |
| **Rust Unsafe** | `32.443` | `0.00*` | `0.01` | `29.46` | `2.97` | `32.272` | `36.889` | `37.278` | **`28.6 MB`** |
| **C# Unsafe (JIT)** | `34.469` | `0.00*` | `0.01` | `30.28` | `4.18` | `34.511` | `38.568` | `39.318` | `61.2 MB` |
| **C# Unsafe (AOT)** | `34.902` | `0.00*` | `0.01` | `30.66` | `4.23` | `34.913` | `39.292` | `40.147` | `35.6 MB` |
| **Rust Safe** | `38.825` | `0.00*` | `0.01` | `34.78` | `4.03` | `38.570` | `44.296` | `45.259` | `28.7 MB` |
| **Java Safe (Vector)** | `39.923` | `0.00*` | `0.03` | `34.52` | `5.38` | `39.562` | `45.225` | `46.985` | `355.0 MB` |
| **C# Safe (JIT)** | `39.940` | `0.00*` | `0.01` | `35.11` | `4.82` | `39.889` | `44.541` | `47.154` | `62.2 MB` |
| **C# Safe (AOT)** | `43.078` | `0.00*` | `0.02` | `38.18` | `4.89` | `43.063` | `48.175` | `50.918` | `31.4 MB` |
| **Go (`archsimd`)** | `53.148` | `0.22` | `0.02` | `46.47` | `6.44` | `52.425` | `59.700` | `62.216` | `30.6 MB` |
| **Go (Scalar)** | `83.455` | `0.37` | `0.02` | `72.50` | `10.56` | `83.106` | `92.763` | `96.049` | `30.2 MB` |
| **ECMAScript (V8)** | `92.905` | `0.00*` | `0.03` | `80.39` | `12.48` | `93.090` | `101.658` | `105.663` | `106.1 MB` |
| **LuaJIT Safe (No FFI)** | `143.448` | `0.00*` | `0.11` | `128.84` | `14.50` | `144.192` | `149.797` | `151.008` | `45.9 MB` |

---

## 3. Multi-Threaded Scaling & Tail Latency (8T & 16T)

### `slum_house` — 8T & 16T (`mean ms`)

| Renderer | Threads | Total | Clear | Geom+Bin | Raster+Shade | FXAA | p50 | p95 | p99 | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rust Unsafe** | 8 | **`3.773`** | `0.00*` | `0.64` | **`2.87`** | `0.27` | `3.776` | `4.169` | `4.372` | `149.6 MB` |
| **C++ Ref** | 8 | `3.998` | `0.00*` | **`0.61`** | `3.14` | **`0.24`** | `3.963` | `4.556` | `5.277` | **`107.3 MB`** |
| **C# Unsafe (AOT)** | 8 | `4.461` | `0.00*` | `0.70` | `3.43` | `0.34` | `4.447` | `4.830` | `5.333` | `160.0 MB` |
| **C# Unsafe (JIT)** | 8 | `4.564` | `0.00*` | `0.76` | `3.47` | `0.34` | `4.552` | `4.976` | `5.194` | `186.7 MB` |
| **Rust Safe** | 8 | `4.725` | `0.00*` | `0.89` | `3.47` | `0.36` | `4.690` | `5.226` | `5.378` | `148.1 MB` |
| **C# Safe (JIT)** | 8 | `4.762` | `0.00*` | `0.73` | `3.64` | `0.39` | `4.754` | `5.155` | `5.344` | `150.7 MB` |
| **C# Safe (AOT)** | 8 | `5.224` | `0.00*` | `0.70` | `4.12` | `0.41` | `5.234` | `5.615` | `5.843` | `110.8 MB` |
| **Java Safe (Vector)** | 8 | `5.537` | `0.00*` | `0.76` | `4.30` | `0.48` | `5.508` | `6.118` | `6.610` | `477.2 MB` |
| **Go (`archsimd`)** | 8 | `8.195` | `0.20` | `0.95` | `6.49` | `0.56` | `8.202` | `8.815` | `9.037` | `147.6 MB` |
| **Go (Scalar)** | 8 | `8.820` | `0.20` | `1.11` | `6.25` | `1.26` | `8.835` | `9.603` | `9.896` | `147.1 MB` |
| **ECMAScript (V8)** | 8 | `9.886` | `0.00*` | `1.46` | `7.06` | `1.37` | `9.893` | `10.892` | `11.330` | `436.2 MB` |
| **LuaJIT Safe (No FFI)** | 8 | `43.013` | `0.00*` | `14.07` | `25.77` | `3.18` | `42.724` | `47.360` | `49.539` | `1382.1 MB` |
| **Rust Unsafe** | 16 | **`3.049`** | `0.00*` | **`0.57`** | **`2.19`** | `0.29` | `3.014` | `3.466` | `3.758` | `154.4 MB` |
| **C++ Ref** | 16 | `3.255` | `0.00*` | `0.60` | `2.38` | **`0.28`** | `3.164` | `3.976` | `4.605` | **`107.8 MB`** |
| **C# Unsafe (AOT)** | 16 | `3.759` | `0.00*` | `0.67` | `2.71` | `0.37` | `3.700` | `4.508` | `4.947` | `166.7 MB` |
| **C# Unsafe (JIT)** | 16 | `3.854` | `0.00*` | `0.72` | `2.76` | `0.37` | `3.743` | `4.629` | `5.157` | `193.7 MB` |
| **Rust Safe** | 16 | `3.892` | `0.00*` | `0.81` | `2.70` | `0.38` | `3.861` | `4.407` | `4.785` | `153.2 MB` |
| **C# Safe (JIT)** | 16 | `4.054` | `0.00*` | `0.73` | `2.89` | `0.44` | `3.965` | `4.792` | `5.146` | `151.6 MB` |
| **C# Safe (AOT)** | 16 | `4.455` | `0.00*` | `0.70` | `3.31` | `0.45` | `4.380` | `5.181` | `5.678` | `111.6 MB` |
| **Java Safe (Vector)** | 16 | `4.546` | `0.00*` | `0.72` | `3.36` | `0.46` | `4.470` | `5.207` | `5.686` | `474.3 MB` |
| **Go (`archsimd`)** | 16 | `5.831` | `0.20` | `0.77` | `4.39` | `0.47` | `5.806` | `6.455` | `6.982` | `149.9 MB` |
| **Go (Scalar)** | 16 | `6.698` | `0.21` | `0.94` | `4.47` | `1.08` | `6.684` | `7.315` | `7.674` | `149.4 MB` |
| **ECMAScript (V8)** | 16 | `8.488` | `0.00*` | `1.39` | `5.78` | `1.32` | `8.467` | `9.222` | `9.683` | `601.1 MB` |
| **LuaJIT Safe (No FFI)** | 16 | `35.515` | `0.00*` | `11.57` | `21.13` | `2.82` | `35.626` | `37.384` | `38.571` | `2629.5 MB` |

### `test_scene` — 8T & 16T (`mean ms`)

| Renderer | Threads | Total | Clear | Geom+Bin | Raster+Shade | FXAA | p50 | p95 | p99 | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C++ Ref** | 8 | **`4.101`** | `0.00*` | `0.01` | **`3.69`** | **`0.40`** | `4.094` | `4.602` | `5.030` | **`29.5 MB`** |
| **Rust Unsafe** | 8 | `4.521` | `0.00*` | `0.01` | `4.08` | `0.43` | `4.480` | `5.109` | `5.586` | `32.8 MB` |
| **C# Unsafe (JIT)** | 8 | `4.990` | `0.00*` | `0.01` | `4.32` | `0.67` | `4.978` | `5.557` | `5.678` | `68.1 MB` |
| **C# Unsafe (AOT)** | 8 | `5.056` | `0.00*` | **`0.00`** | `4.40` | `0.66` | `5.028` | `5.689` | `5.816` | `41.6 MB` |
| **Rust Safe** | 8 | `5.444` | `0.00*` | `0.01` | `4.84` | `0.59` | `5.401` | `6.251` | `6.613` | `33.3 MB` |
| **C# Safe (JIT)** | 8 | `5.727` | `0.00*` | `0.01` | `4.98` | `0.74` | `5.729` | `6.467` | `6.724` | `71.8 MB` |
| **C# Safe (AOT)** | 8 | `6.302` | `0.00*` | `0.01` | `5.52` | `0.77` | `6.305` | `7.078` | `7.487` | `32.4 MB` |
| **Java Safe (Vector)** | 8 | `7.437` | `0.00*` | `0.02` | `6.54` | `0.87` | `7.371` | `8.458` | `8.821` | `400.5 MB` |
| **Go (`archsimd`)** | 8 | `9.467` | `0.06` | `0.03` | `8.36` | `1.01` | `9.431` | `10.633` | `11.309` | `32.0 MB` |
| **ECMAScript (V8)** | 8 | `13.767` | `0.00*` | `0.03` | `11.68` | `2.06` | `13.749` | `15.075` | `15.622` | `244.9 MB` |
| **Go (Scalar)** | 8 | `13.806` | `0.11` | `0.03` | `11.77` | `1.90` | `13.721` | `15.467` | `16.489` | `32.1 MB` |
| **LuaJIT Safe (No FFI)** | 8 | `31.372` | `0.00*` | `0.16` | `27.63` | `3.58` | `31.278` | `34.395` | `36.187` | `326.0 MB` |
| **C++ Ref** | 16 | **`3.550`** | `0.00*` | `0.06` | **`3.11`** | **`0.39`** | `3.499` | `4.074` | `4.482` | **`30.1 MB`** |
| **Rust Unsafe** | 16 | `3.887` | `0.00*` | `0.05` | `3.43` | `0.40` | `3.849` | `4.393` | `4.711` | `37.5 MB` |
| **C# Unsafe (JIT)** | 16 | `4.324` | `0.00*` | `0.07` | `3.69` | `0.56` | `4.229` | `5.115` | `5.882` | `75.2 MB` |
| **C# Unsafe (AOT)** | 16 | `4.377` | `0.00*` | `0.07` | `3.77` | `0.54` | `4.275` | `5.053` | `5.569` | `48.4 MB` |
| **Rust Safe** | 16 | `4.750` | `0.00*` | `0.06` | `4.12` | `0.56` | `4.689` | `5.409` | `5.892` | `38.4 MB` |
| **C# Safe (JIT)** | 16 | `4.934` | `0.00*` | `0.09` | `4.22` | `0.63` | `4.821` | `5.814` | `6.348` | `73.5 MB` |
| **C# Safe (AOT)** | 16 | `5.318` | `0.00*` | `0.07` | `4.60` | `0.65` | `5.252` | `6.123` | `6.347` | `33.5 MB` |
| **Java Safe (Vector)** | 16 | `5.459` | `0.00*` | `0.12` | `4.52` | `0.81` | `5.458` | `6.141` | `6.552` | `405.9 MB` |
| **Go (`archsimd`)** | 16 | `6.607` | `0.07` | `0.05` | `5.70` | `0.79` | `6.525` | `7.621` | `8.114` | `33.1 MB` |
| **Go (Scalar)** | 16 | `10.397` | `0.13` | **`0.05`** | `8.66` | `1.56` | `10.321` | `11.563` | `12.397` | `33.1 MB` |
| **ECMAScript (V8)** | 16 | `11.555` | `0.00*` | `0.08` | `9.71` | `1.77` | `11.496` | `12.736` | `13.274` | `415.3 MB` |
| **LuaJIT Safe (No FFI)** | 16 | `35.514` | `0.00*` | `0.25` | `31.98` | `3.28` | `35.592` | `40.431` | `42.206` | `630.5 MB` |

---

## 4. Throughput Translation (`FPS`, `% of C++`, `MPix/s`, `MTris/s`)

Derived directly from the standalone means above (`1280×720` = `921,600` px/frame; `slum_house` = `127,846` tris/frame).

### `slum_house` (127,846 tris, 921,600 px/frame)

| Worker | 1T FPS (`% C++`) | 8T FPS (`% C++`) | 16T FPS (`% C++`) | 16T **MPix/s** | 16T **MTris/s** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rust Unsafe** | `41.2` (`95.5%`) | **`265.0`** (`106.0%`) | **`327.9`** (`106.8%`) | **`302.2`** | **`41.93`** |
| **C++ Ref** | **`43.1`** (`100.0%`) | `250.1` (`100.0%`) | `307.2` (`100.0%`) | `283.1` | `39.27` |
| **C# Unsafe (AOT)** | `37.5` (`86.9%`) | `224.2` (`89.6%`) | `266.0` (`86.6%`) | `245.2` | `34.01` |
| **C# Unsafe (JIT)** | `35.4` (`82.1%`) | `219.1` (`87.6%`) | `259.5` (`84.5%`) | `239.1` | `33.17` |
| **Rust Safe** | `35.6` (`82.5%`) | `211.6` (`84.6%`) | `257.0` (`83.6%`) | `236.8` | `32.85` |
| **C# Safe (JIT)** | `34.4` (`79.7%`) | `210.0` (`84.0%`) | `246.7` (`80.3%`) | `227.3` | `31.54` |
| **C# Safe (AOT)** | `31.5` (`73.0%`) | `191.4` (`76.5%`) | `224.5` (`73.1%`) | `206.9` | `28.70` |
| **Java Safe (Vector)** | `30.6` (`70.8%`) | `180.6` (`72.2%`) | `220.0` (`71.6%`) | `202.7` | `28.13` |
| **Go (`archsimd`)** | `24.9` (`57.7%`) | `122.0` (`48.8%`) | `171.5` (`55.8%`) | `158.0` | `21.92` |
| **Go (Scalar)** | `20.9` (`48.5%`) | `113.4` (`45.3%`) | `149.3` (`48.6%`) | `137.6` | `19.09` |
| **ECMAScript (V8)** | `16.9` (`39.1%`) | `101.1` (`40.4%`) | `117.8` (`38.3%`) | `108.6` | `15.06` |
| **LuaJIT Safe (No FFI)** | `6.1` (`14.2%`) | `23.2` (`9.3%`) | `28.2` (`9.2%`) | `25.9` | `3.60` |

### `test_scene` (921,600 px/frame, heavy grazing 8× aniso)

| Worker | 1T FPS (`% C++`) | 8T FPS (`% C++`) | 16T FPS (`% C++`) | 16T **MPix/s** |
| :--- | :---: | :---: | :---: | :---: |
| **C++ Ref** | **`33.8`** (`100.0%`) | **`243.8`** (`100.0%`) | **`281.7`** (`100.0%`) | **`259.6`** |
| **Rust Unsafe** | `30.8` (`91.3%`) | `221.2` (`90.7%`) | `257.3` (`91.3%`) | `237.1` |
| **C# Unsafe (JIT)** | `29.0` (`85.9%`) | `200.4` (`82.2%`) | `231.2` (`82.1%`) | `213.1` |
| **C# Unsafe (AOT)** | `28.7` (`84.9%`) | `197.8` (`81.1%`) | `228.5` (`81.1%`) | `210.6` |
| **Rust Safe** | `25.8` (`76.3%`) | `183.7` (`75.3%`) | `210.5` (`74.7%`) | `194.0` |
| **C# Safe (JIT)** | `25.0` (`74.2%`) | `174.6` (`71.6%`) | `202.7` (`72.0%`) | `186.8` |
| **C# Safe (AOT)** | `23.2` (`68.8%`) | `158.7` (`65.1%`) | `188.0` (`66.8%`) | `173.3` |
| **Java Safe (Vector)** | `25.0` (`74.2%`) | `134.5` (`55.1%`) | `183.2` (`65.0%`) | `168.8` |
| **Go (`archsimd`)** | `18.8` (`55.7%`) | `105.6` (`43.3%`) | `151.4` (`53.7%`) | `139.5` |
| **Go (Scalar)** | `12.0` (`35.5%`) | `72.4` (`29.7%`) | `96.2` (`34.1%`) | `88.6` |
| **ECMAScript (V8)** | `10.8` (`31.9%`) | `72.6` (`29.8%`) | `86.5` (`30.7%`) | `79.8` |
| **LuaJIT Safe (No FFI)** | `7.0` (`20.7%`) | `31.9` (`13.1%`) | `28.2` (`10.0%`) | `25.9` |

---

## 5. Key Takeaways (Visibility Buffer + `8×8` Block + Hi-Z Upgrade)

1. **Massive universal win on `test_scene` (`1.10×–1.73×` faster):**
   - Step 0 overdraw measurement revealed **`test_scene` actually had *more* Early-Z overdraw than `slum_house`** (`1.473×` vs. `1.400×`, with Early-Z rejecting `0` pixels on `test_scene`).
   - Eliminating shading overdraw + adding `8×8` block accept/reject slashed frame times across **every single track**.
2. **New `slum_house` records:**
   - **Rust Unsafe** hit **`3.049 ms` (`327.9 FPS`, `41.93 MTris/s`)** at 16T (up from `3.147 ms` / `317.7 FPS`).
   - **C++ Ref** improved 1T to **`23.186 ms` (`43.1 FPS`)** and 16T to **`3.255 ms` (`307.2 FPS`)**.
   - **C# Unsafe (NativeAOT)** beat JIT on all `slum_house` thread counts (`26.675` vs `28.242 ms` 1T, `4.461` vs `4.564 ms` 8T, **`3.759 ms` / `266.0 FPS`** vs `3.854 ms` 16T) while cutting RSS (`153.9` vs `180.0 MB` on `slum_house`, `35.6` vs `61.2 MB` on `test_scene`).
   - **C# Safe (JIT)** after removing `NoInlining`, hoisting per-quad scratch buffers into `TileScratch`, and writing Phase B to L1d `TileTarget`: dropped from `32.264 →` **`29.100 ms`** (1T, **`-3.16 ms`**) and `42.960 →` **`39.940 ms`** (`test_scene` 1T, **`-3.02 ms`**), tying **Rust Safe** at `slum_house` 8T (`4.762` vs `4.725 ms`). **C# Safe (AOT)** keeps ultra-low RSS (`31.4–111.6 MB`).
   - **Java Safe (Vector)** posted one of the biggest `slum_house` jumps: `37.036 → 32.733 ms` (1T, **`1.13×`**) and `5.066 → 4.546 ms` (16T, **`1.11×`**).
   - **ECMAScript (V8)** improved `slum_house` across every thread count (`63.57 → 59.30 ms` 1T, `10.54 → 9.89 ms` 8T, `8.88 → 8.49 ms` 16T).
3. **Hard-won lessons verified:**
   - **Caching `step0/step1` edge steps on `ScreenTri`** regressed `slum_house` 1T in Rust/C# (`+0.15` to `+1.0 ms`) due to 16 extra bytes per triangle across 127k triangles, so it was reverted.
   - **C# `NoInlining` + per-quad `stackalloc` + direct row-major Phase B writes** cost `~3 ms` at 1T on both scenes; hoisting scratch buffers and keeping Phase B inside the L1d tile buffer recovered all of it.
   - **LuaJIT closures** inside `rasterize_tile` caused a severe trace regression on `slum_house` (`174 → 255 ms`); lifting them to module-level `local function`s dropped it straight down to **`163.420 ms`** (faster than the old baseline!).
   - **Go (`archsimd`)** needs its `shadeVisQuadImpl` wired through `simd/archsimd` in `simd_hooks_avx2.go` (scalar Phase B regressed `36.3 → 74.8 ms`; wiring `archsimd` restored `40.16 ms` on `slum_house` and drove `test_scene` to **`53.15 ms` / `6.61 ms` at 16T**).

---

## 6. Source Artifacts

- C++ Reference: [workers/cpp/](file:///home/will/Repos/RenderBenchmark/workers/cpp/) | [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md)
- Rust Safe & Unsafe: [workers/rust/](file:///home/will/Repos/RenderBenchmark/workers/rust/) | [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/workers/rust/ARCHITECTURE.md) | [PROGRESS_REPORT.md](file:///home/will/Repos/RenderBenchmark/workers/rust/PROGRESS_REPORT.md)
- C# Safe & Unsafe: [workers/c#/](file:///home/will/Repos/RenderBenchmark/workers/c%23/) | [PROGRESS_REPORT.md](file:///home/will/Repos/RenderBenchmark/workers/c%23/PROGRESS_REPORT.md)
- Java Safe (Vector API): [workers/java/](file:///home/will/Repos/RenderBenchmark/workers/java/)
- Go (`archsimd`): [workers/go/](file:///home/will/Repos/RenderBenchmark/workers/go/) | [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/workers/go/ARCHITECTURE.md) | [PROGRESS_REPORT.md](file:///home/will/Repos/RenderBenchmark/workers/go/PROGRESS_REPORT.md)
- ECMAScript (V8): [workers/EcmaScript/](file:///home/will/Repos/RenderBenchmark/workers/EcmaScript/) | [PROGRESS_REPORT.md](file:///home/will/Repos/RenderBenchmark/workers/EcmaScript/PROGRESS_REPORT.md)
- LuaJIT Safe (pure Lua, zero `ffi`): [workers/luajit/](file:///home/will/Repos/RenderBenchmark/workers/luajit/)
- Optimization roadmap: [ARCHITECTURAL_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/ARCHITECTURAL_OPTIMIZATIONS.md)
- Raw CSVs: `results/opt_cpp_*.csv`, `results/f1000_v2_*.csv` (and prior baseline `results/f1000_*.csv`)
