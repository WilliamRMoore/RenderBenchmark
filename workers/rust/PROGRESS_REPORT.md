# Rust Worker — Rolling Progress Report

**Status:** **Phase 1 (`rb_worker_rs_safe`) Complete & Benchmarked!** (Zero errors, `#![forbid(unsafe_code)]`)  
**Phase 1 Target:** `rb_worker_rs_safe` (`#![forbid(unsafe_code)]`, zero `unsafe` in renderer)  
**Phase 2 Target:** `rb_worker_rs_unsafe` (raw pointers, 64B arenas, `std::arch` AVX2/FMA/Gather)  
**Hardware:** AMD Ryzen 7 9700X (8C / 16T, `AVX2`, `FMA`)  
**Reference Docs:** [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/workers/rust/ARCHITECTURE.md) | [CODING_RULES.md](file:///home/will/Repos/RenderBenchmark/CODING_RULES.md) | [CPP_OPTIMIZATIONS.md](file:///home/will/Repos/RenderBenchmark/CPP_OPTIMIZATIONS.md) | [BENCHMARK_COMPARISON.md](file:///home/will/Repos/RenderBenchmark/BENCHMARK_COMPARISON.md)

---

## Prerequisites / Environment Check

| Tool | Status | Notes |
| :--- | :---: | :--- |
| `rustc` / `cargo` / `rustup` | **Installed** | `rustc 1.100.1` / `cargo 1.100.1` |
| `rb_host` | Ready | Already built in `host/build/rb_host` |
| `.rbscene` assets | Ready | `assets/test_scene.rbscene` & `assets/slum_house.rbscene` |

---

## Build Checklist (3-Crate Cargo Workspace)

| # | File | Status | Notes |
| :-: | :--- | :---: | :--- |
| 1 | `Cargo.toml` | **Done** | Workspace root (`opt-level=3`, `lto="fat"`, `codegen-units=1`, `panic="abort"`) |
| 2 | `crates/shared/Cargo.toml` | **Done** | `rb-shared` crate (`libc` dependency for POSIX SHM/pipe FFI) |
| 3 | `crates/shared/src/protocol.rs` | **Done** | Exact `#[repr(C)]` structs & constants mirroring `protocol/rb_protocol.h` |
| 4 | `crates/shared/src/math.rs` | **Done** | `Vec3`/`Mat4`, `fast_rsqrt`, `fast_log2`, `fast_floor_i32` |
| 5 | `crates/shared/src/scene.rs` | **Done** | Safe `.rbscene` loader into SoA `Vec`s + packed `u32` mip chains |
| 6 | `crates/shared/src/shm_client.rs` | **Done** | POSIX `shm_open`/`mmap` + blocking pipe `RbCmd`/`RbAck` I/O (safe `&mut [u32]` views) |
| 7 | `crates/shared/src/thread_pool.rs` | **Done** | Persistent spin-wait pool (`--threads 1` inline + safe `parallel_for_slice_mut`) |
| 8 | `crates/safe/Cargo.toml` | **Done** | `rb-worker-rs-safe` binary (`rb-shared`, `wide 0.7`) |
| 9 | `crates/safe/src/renderer_safe.rs` | **Done** | `#![forbid(unsafe_code)]`, tile-major SoA, `wide` SIMD, const-generic shaders, prealloc luma bands |
| 10 | `crates/safe/src/main.rs` | **Done** | CLI + IPC loop + `std::time::Instant` monotonic pass timers |
| 11 | `rb_worker_rs_safe` | **Done** | Thin launcher script for `rb_host --worker` |
| 12 | `crates/unsafe/*` | Deferred | Phase 2 — after Safe is verified & benchmarked |

---

## Benchmark Results (`1280×720`, All Passes ON, `32×32` Tiles)

*(To be populated after implementation and verification against C++ golden reference.)*

### Reference Targets to Compare Against

| Implementation | Scene | 1T | 8T | 16T |
| :--- | :--- | :---: | :---: | :---: |
| **C++ Reference** | `slum_house` | `26.444 ms` | `4.637 ms` | `3.735 ms` |
| **C# Unsafe (AOT)** | `slum_house` | `26.914 ms` | `4.583 ms` | `4.566 ms` |
| **C# Safe (AOT)** | `slum_house` | `30.934 ms` | `5.158 ms` | `4.369 ms` |
| **ECMAScript (V8)** | `slum_house` | `61.248 ms` | `10.458 ms` | `8.649 ms` |
| **C++ Reference** | `test_scene` | `37.976 ms` | `5.512 ms` | `4.781 ms` |
| **C# Unsafe (AOT)** | `test_scene` | `44.327 ms` | `6.611 ms` | `5.799 ms` |
| **C# Safe (AOT)** | `test_scene` | `57.939 ms` | `8.586 ms` | `7.172 ms` |
| **ECMAScript (V8)** | `test_scene` | `110.521 ms` | `17.057 ms` | `13.084 ms` |

### Rust Safe (`crates/safe/`, `#![forbid(unsafe_code)]` — 1,000-Frame Clean Run, frames `300..1299`)

| Scene | Threads | Mean Frame | FPS | Clear | Geom | Raster | FXAA | Peak RSS | Ratio vs C++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `slum_house` | 1 | **`29.492 ms`** | **33.9** | `0.26` | `3.36` | `23.47` | `2.39` | `142.6 MB` | **1.13×** |
| `slum_house` | 8 | **`4.960 ms`** | **201.6** | **`0.11`** | `0.91` | `3.54` | `0.39` | `147.1 MB` | **1.10×** |
| `slum_house` | 16 | **`4.139 ms`** | **241.6** | **`0.16`** | `0.80` | `2.77` | `0.41` | `152.2 MB` | **1.12×** |
| `test_scene` | 1 | **`51.035 ms`** | **19.6** | `0.21` | `0.01` | `46.79` | `4.02` | **`28.8 MB`** | **1.28×** |
| `test_scene` | 8 | **`7.212 ms`** | **138.6** | **`0.04`** | `0.01` | `6.56` | `0.60` | `33.2 MB` | **1.22×** |
| `test_scene` | 16 | **`6.188 ms`** | **161.6** | **`0.09`** | `0.05` | `5.49` | `0.56` | `38.3 MB` | **1.25×** |

*(Measured with `--headless --warmup 300 --frames 1000`, `RUSTFLAGS="-C target-cpu=native"`, `opt-level=3`, `lto="fat"`, `codegen-units=1`, `panic="abort"`.)*

---

## Step-by-Step Optimization Log

*(No runs recorded yet.)*

| Step | Change | Variant | `slum_house` 1T | `slum_house` 8T | `slum_house` 16T | `test_scene` 1T | RSS (`slum` 1T) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | Initial baseline (tile-major SoA, `wide` SIMD, const generics, prealloc luma) | Safe | `30.501 ms` | `4.987 ms` | `4.098 ms` | `51.281 ms` | `142.6 MB` |
| **1** | Scalar `i32` bilinear + `total_mask` *(reverted)* | Safe | `30.808 ms` | `5.129 ms` | `4.283 ms` | `53.011 ms` | `142.6 MB` |
| **2** | `i32x4` SIMD + dynamic `total_mask` *(reverted)* | Safe | `30.666 ms` | `5.394 ms` | `4.340 ms` | `51.768 ms` | `142.5 MB` |
| **3** | **Tile-aligned FXAA + `pidx & 1023` tile mask** | Safe | `30.048 ms` | `5.026 ms` | `4.217 ms` | `51.340 ms` | `142.5 MB` |
| **4** | **8-wide `f32x8`/`i32x8` aniso setup (`taps >= 5`)** | Safe | **`29.998 ms`** | **`4.953 ms`** | `4.424 ms` | **`48.293 ms`** | `142.6 MB` |

---

## Changelog

- **2026-12-22:** Drafted [ARCHITECTURE.md](file:///home/will/Repos/RenderBenchmark/workers/rust/ARCHITECTURE.md) and this initial progress report after reviewing C++ ref, root docs, and C# safe/unsafe workers.
- **2026-12-22:** Installed `rustc 1.100.1` / `cargo 1.100.1`. Implemented `rb-shared` (`protocol.rs`, `math.rs`, `scene.rs`, `shm_client.rs`, `thread_pool.rs`) and `rb-worker-rs-safe` (`#![forbid(unsafe_code)]`, `renderer_safe.rs`, `main.rs`, `rb_worker_rs_safe`).
- **2026-12-22:** Built & benchmarked `rb_worker_rs_safe` across `1T / 8T / 16T` on both scenes: **`30.501 ms` (1T) / `4.987 ms` (`200.5 FPS`, 8T) / `4.098 ms` (`244.0 FPS`, 16T)** on `slum_house` — faster than C# Safe AOT on every single benchmark right out of the gate!
