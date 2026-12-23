# Coding Rules & Performance Philosophy

These rules govern **all** code in `RenderBenchmark`. They exist to ensure the benchmark is technically honest, reproducible, and worthy of a deep-dive engineering video.

> **Prime Directive:** Do **not** go easy on the unmanaged baseline—and do **not** sandbag the managed languages. Every language gets pushed using the fastest practical techniques that fit its ecosystem. The C++ reference is the gold standard: **C with muscle, explicit memory, SoA data layout, and SIMD.**

---

## 1. The C++ Reference Standard ("C with Muscle")

1. **Simple, explicit memory management**
   - Allocate one or more large contiguous, aligned blocks at startup (`posix_memalign` / `aligned_alloc` / `mmap`).
   - Organize memory into explicit **linear/bump arenas**:
     - `PermanentArena` — meshes, textures, precomputed mip chains, scene descriptors, LUTs.
     - `FrameArena` — per-frame transforms, clipped triangles, tile/bin lists. Reset to `offset = 0` at the start of every frame in $O(1)$.
     - `ScratchArena` — temporary per-pass working memory (rewound on scope/pass exit).
   - **Zero** `new`, `delete`, `malloc`, `free`, or dynamic `std::vector` resizing inside the frame loop or any hot pass.

2. **Data-Oriented Design & SoA Layout**
   - Store hot collections as **Structure of Arrays (SoA)**, not Array of Structures (AoS):
     - Separate contiguous arrays for `posX[]`, `posY[]`, `posZ[]`, `normX[]`, `normY[]`, `normZ[]`, `tanX[]`, `tanY[]`, `tanZ[]`, `u[]`, `v[]`.
     - Framebuffers and G-buffers are flat, aligned, contiguous arrays.
   - Align hot arrays to **32 bytes** (AVX2) or **64 bytes** (cache line) so aligned vector loads/stores work cleanly and buffers do not false-share across threads.
   - Keep structs plain-old-data (POD), flat, and tightly packed. Avoid pointer chasing and deeply nested object graphs.

3. **Vectorization (SIMD) First**
   - Design inner loops around **wide lanes** from the start (2×2 pixel quads / 4-wide or 8-wide pixel spans), not scalar-first code bolted onto SIMD later.
   - Use explicit SIMD intrinsics (`<immintrin.h>` for SSE4.2 / AVX2, or `<arm_neon.h>` on ARM) where they materially beat auto-vectorization.
   - Always include a clean scalar tail (or masked SIMD store) for partial edges/tiles.
   - Favor **branchless** math inside pixel loops (comparison masks + blend/select instead of `if/else` per pixel).
   - Use `__restrict` on non-aliasing hot loop pointers so the compiler can keep values in registers and schedule vector instructions freely.

4. **Minimal Abstraction & Zero Hidden Cost**
   - Write C-style C++: POD structs, free functions, `static inline` helpers, explicit fixed-width integer types (`uint8_t`, `uint32_t`, `int32_t`, `size_t`).
   - Disable exceptions and RTTI (`-fno-exceptions -fno-rtti`) in the C++ worker build.
   - No virtual dispatch, no `std::function`, no `std::shared_ptr`, no iostreams in the hot path.
   - Compile release builds with `-O3 -march=native -DNDEBUG` (and evaluate `-flto` and `-ffast-math` carefully—document exact flags used).

5. **Math Precision & Parity**
   - Fast approximations (e.g., `rsqrt`, reciprocal estimates with Newton-Raphson refinement, fast clamps) are encouraged in the renderer, **provided** the algorithmic approximation is documented and replicated fairly across languages so pixel output stays within the parity tolerance.

---

## 2. Rules for Rust, C#, and JavaScript

We want each language to show what it can *actually* do when written for throughput—not an artificial strawman.

- **Same algorithm, same passes, same data:** Every worker must execute the exact same pipeline (transform/cull, rasterize, depth test, anisotropic filtering, tangent-space normal mapping + lighting, FXAA) on the exact same binary scene and camera path.
- **No per-pixel heap allocations:** Preallocate flat buffers up front in every language.
- **Allow each language's real performance tools:**
  - **Rust:** Slices, manual arena/bump pools, SoA structs, `unsafe` bounds-check elision where proven safe, explicit SIMD (`std::arch` / `wide` / intrinsics) in the optimized track.
  - **C# (.NET):** `NativeMemory` or pinned managed arrays, `Span<T>`, `Unsafe`, `ArrayPool<T>`/arena pattern, SoA layout, `System.Runtime.Intrinsics` (`Avx2` / `Vector256` / `Vector128`) in the optimized track.
  - **JavaScript (Node.js / V8):** Flat `Float32Array` / `Uint32Array` / `Uint8Array` backed by a preallocated `ArrayBuffer` (or `SharedArrayBuffer`), SoA layout, monomorphic helper calls, zero object creation inside loops, and explicit notes where V8 does not expose native 256-bit AVX2 (plus optional Wasm SIMD track if desired later).
- **Document the convergence:** Keep code formatting clear and parallel across languages so viewers can literally put the C++, Rust, C#, and JS hot loops side by side on screen.

---

## 3. Benchmark Fairness & Discipline

1. **Separate tracks (never mix apples and oranges):**
   - **Track A — Single-Threaded Scalar/Data-Oriented** (pure per-core codegen & memory throughput).
   - **Track B — Single-Threaded SIMD** (explicit vectorization where the runtime supports it).
   - **Track C — Multi-Threaded + SIMD** (tile-based parallelism across all cores).
   - *(Optional video reveal branch)* **Track 0 — Idiomatic / Naive** (shows the "before" gap caused by allocations and OOP abstraction).
2. **Warm-up before measuring:** Discard the first `N` frames (e.g., 120 frames) so JIT compilers (V8 TurboFan, .NET RyuJIT) reach steady state before timing begins.
3. **Pure render timing:** Measure render time **inside** the worker around the frame function using a monotonic high-resolution clock. Report IPC / upload / present time separately in the host.
4. **Deterministic verification:** Every worker must pass a pixel-diff check against the C++ golden reference frame before its numbers are trusted.
5. **Configurable thread scaling (`--threads N`):** Every worker must support `--threads N` (with `N=1` running strictly inline with zero thread-pool/sync overhead, and `N>=2` using a persistent pool across screen tiles) so scaling curves (`1, 2, 4, 8, ...`) are measured identically across languages.
6. **Reproducible flags & environment:** Record compiler/runtime versions, exact build flags, CPU model, resolution, thread count, and frame count in every benchmark CSV/JSON export.
