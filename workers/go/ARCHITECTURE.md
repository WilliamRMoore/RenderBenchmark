# RenderBenchmark — Go Worker Architecture

This document describes the **Go (`go1.27.5 linux/amd64`)** software renderer worker inside [workers/go/](file:///home/will/Repos/RenderBenchmark/workers/go/). It mirrors the locked C++ reference ([workers/cpp/](file:///home/will/Repos/RenderBenchmark/workers/cpp/)), Rust Safe ([workers/rust/](file:///home/will/Repos/RenderBenchmark/workers/rust/)), and C# ([workers/c#/](file:///home/will/Repos/RenderBenchmark/workers/c%23/)) implementations with **zero external dependencies** and **zero cgo**.

---

## 1. File Breakdown

| File | Responsibility |
| :--- | :--- |
| `go.mod` | Go module definition (zero dependencies). |
| `protocol.go` | Exact constants & little-endian encode/decode structs mirroring [protocol/rb_protocol.h](file:///home/will/Repos/RenderBenchmark/protocol/rb_protocol.h). |
| `math.go` | Column-major `Mat4` (clip Z ∈ `[0, 1]`), `Vec3`, `fastRsqrt`, IEEE-754 `fastLog2`, `fastFloorI32`. |
| `scene.go` | `.rbscene` loader into flat pointer-free SoA slices + packed `uint32` mip chains with power-of-2 masks & shifts. |
| `shm_client.go` | Pure-Go POSIX shared memory (`os.OpenFile("/dev/shm/...")` + `syscall.Mmap`) and blocking pipe IPC (`RbCmd`/`RbAck`). |
| `thread_pool.go` | Persistent goroutine pool with cache-line-padded atomic counters (`--threads 1` strictly inline; `--threads N` spawns `N-1` OS-pinned worker goroutines with spin-wait). |
| `renderer.go` | Full SoA pipeline: parallel 16-row Clear, fused single `geom_bin` dispatch with unclipped fast path, `32×32` tile 2×2 quad rasterizer, True Early-Z, packed `uint32` fixed-point bilinear/aniso, specialized shader paths, 16-row rolling-luma FXAA with 4 KB gamma LUT. |
| `simd_hooks_scalar.go` | Portable scalar fallback (`//go:build !goexperiment.simd \|\| !amd64`). |
| `simd_hooks_avx2.go` | Native hardware **AVX2 + FMA + SSE** acceleration using Go 1.27's experimental `simd/archsimd` (`//go:build goexperiment.simd && amd64`): 8-wide Clear, 8-wide Vertex Transform, 4-wide SSE 2×2 quad rasterizer & Blinn-Phong lighting (all material flags), and 8-wide FXAA with packed single-instruction `VMOVDQU` RGBA8 store. |
| `main.go` | CLI parsing, startup GC hint, zero-alloc IPC loop, monotonic pass timers (`time.Now()`). |
| `rb_worker_go` | Thin executable launcher for `rb_host --worker` (AVX2/SSE `archsimd` binary). |
| `rb_worker_go_scalar` | Thin executable launcher for `rb_host --worker` (portable scalar binary). |

---

## 2. Build Commands

```bash
# Peak AVX2/FMA/SSE build (Go 1.27+)
GOEXPERIMENT=simd GOAMD64=v3 go build -C workers/go -o rb_worker_go_bin .

# Portable scalar build (zero experimental flags)
go build -C workers/go -o rb_worker_go_scalar_bin .
```

---

## 3. Go-Specific Performance Choices

1. **Zero per-frame heap allocations:** Preallocated flat slices (`DepthBuf`, `ColorR/G/B`, `ClipX/Y/Z/W`, `LumaScratch`, per-chunk `Tris`/`Bins`/`Nodes`) and pre-bound job method values (`r.clearJobFn`, `r.geomBinJobFn`, `r.rasterJobFn`, `r.fxaaJobFn`) so `ParallelFor` allocates 0 bytes per frame.
2. **Zero GC scanning on hot pools:** `ScreenTri`, `TileBinNode`, and `GeomBinChunk` pools use **integer node indices (`int32`, `-1` sentinel)** instead of Go pointers, so Go's GC completely ignores them.
3. **Zero cgo IPC:** Maps Linux POSIX shared memory directly via `/dev/shm/<name>` + `syscall.Mmap` and talks to `rb_host` via `syscall.Read` / `syscall.Write`.
4. **Native `simd/archsimd` (`GOEXPERIMENT=simd GOAMD64=v3`):** Emits hardware `VFMADD213PS`, `VRSQRTPS`, `VSQRTPS`, `VCVTTPS2DQ`, and `VMOVDQU` instructions inside pure Go!
