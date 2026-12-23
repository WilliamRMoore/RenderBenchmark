# RenderBenchmark — Architecture & Atomic Breakdown

This document is the **single reference blueprint** for the entire project. Every language worker (Rust, C#, JavaScript) mirrors the C++ worker's exact pipeline, memory layout, and protocol so comparisons stay apples-to-apples.

---

## 1. Processes & Services (How Many Are There?)

There are **zero background daemons or network servers**. At runtime, only **two processes** exist at any time:

| Unit | Type | Count | Responsibility |
| :--- | :--- | :---: | :--- |
| **Host** | Native process (C++ + SDL) | 1 | Window, GPU texture present, deterministic clock, RSS sampling, HUD, CSV/JSON logging |
| **Worker** | Native/managed process (C++, Rust, C#, or JS) | 1 active | Loads `.rbscene`, runs the software renderer, writes RGBA8 directly into shared memory |
| **Asset Builder** | Offline CLI tool (run once) | 1 | Converts glTF / procedural scenes into flat, aligned `.rbscene` binaries + mip chains |
| **Bench Scripts** | Offline Python helpers | 3 | Run headless matrix, pixel-diff vs golden frame, generate charts |

---

## 2. System Topology

```mermaid
flowchart LR
    subgraph Offline["Offline (Run Once)"]
        SRC["glTF / Procedural Source"] --> BUILD["asset_builder"]
        BUILD --> SCENE[".rbscene (SoA + Mips)"]
    end

    subgraph Runtime["Runtime (2 Processes)"]
        HOST["Host (C++ / SDL)"]
        SHM["POSIX Shared Memory (Header + 2x RGBA8 Buffer)"]
        PIPE["Control Pipe (RENDER / DONE / QUIT)"]
        WORKER["Active Worker (C++ | Rust | C# | JS)"]

        HOST -- "maps R/W" --> SHM
        WORKER -- "writes RGBA8" --> SHM
        HOST <-- "sync cmd/ack" --> PIPE
        PIPE <-- "sync cmd/ack" --> WORKER
        SCENE -. "mmap / read at startup" .-> WORKER
    end

    subgraph Analysis["Offline Analysis"]
        HOST --> CSV["results/*.csv + summary.json"]
        HOST --> PNG["frame_ref.png / frame_*.png"]
        PNG --> DIFF["diff_frames.py"]
        CSV --> PLOT["plot_results.py"]
    end
```

---

## 3. Target Worker Architecture (C++ Reference)

All workers implement this exact **single-frame data flow**. Zero heap allocations occur inside the frame loop.

```mermaid
flowchart TD
    INIT["Startup: Open SHM + Load .rbscene + Alloc Arenas"] --> WAIT["Wait for RENDER(frame_idx, write_buf)"]

    WAIT --> RESET["1. Frame Reset (O(1) arena rewind + clear depth/color)"]
    RESET --> GEOM["2. Vertex Transform, Cull & Clip (SoA -> FrameArena)"]
    GEOM --> BIN["3. Binning / Tile Dispatch (--threads 1 inline | --threads N pool)"]
    BIN --> RAST["4. 2x2 Quad Rasterizer (Edge funcs + Early-Z + Persp Barycentrics)"]
    RAST --> ANISO["5. Anisotropic Sampler (UV Jacobian -> mip -> up to 8x bilinear)"]
    ANISO --> SHADE["6. Normal Map + Lighting (TBN unpack + Blinn-Phong + alpha cutout)"]
    SHADE --> FXAA["7. FXAA Pass (Luma -> edge detect -> blend -> SHM RGBA8)"]
    FXAA --> ACK["8. Send DONE(frame_idx, total_ns, pass_ns[])"]
    ACK --> WAIT
```

### Atomic Renderer Components (Inside Each Worker)

| # | Component | Inputs | Outputs | Key Constraint |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **`arena`** | OS aligned block | Bump/rewind pointers | `Permanent`, `Frame`, `Scratch`. Reset in $O(1)$. |
| 2 | **`scene_loader`** | `.rbscene` file | SoA mesh batches + mip textures + lights | Loaded once into `PermanentArena`. |
| 3 | **`shm_client`** | `shm_name`, pipe FDs | Mapped header + `uint8_t*` front/back buffers | Zero-copy pixel writes; reports PID + timings. |
| 4 | **`math_simd`** | Scalars / SoA arrays | Vec/Mat ops, fast `rsqrt`, masks | Branchless helpers; explicit SIMD in peak track. |
| 5 | **`geometry`** | SoA vertices + camera matrix | Clipped, culled screen-space tris in `FrameArena` | Backface cull + near-plane clip. |
| 6 | **`rasterizer`** | Screen-space tris + tile rect | Covered 2×2 quads + barycentrics + `du/dx, dv/dx, du/dy, dv/dy` | Early-Z depth test before texture sampling. |
| 7 | **`texture_aniso`** | UV + Jacobian + mip chain | Filtered linear RGB (+ alpha) | Up to 8× taps along major axis; precomputed mips. |
| 8 | **`lighting`** | Albedo, normal map, TBN, lights | Lit RGB in linear float/color buffer | Tangent-space normal + Blinn-Phong + alpha cutout. |
| 9 | **`fxaa`** | Linear/sRGB color buffer | Final `RGBA8` in active SHM framebuffer | Full-screen sequential pass. |
| 10 | **`main_worker`** | CLI args (`--shm`, `--scene`, `--threads`) | Runs IPC loop + monotonic pass timers | Pure render time measured inside worker. |

---

## 4. Memory Layout (Target C++ Worker)

```mermaid
flowchart LR
    subgraph SHM["Shared Memory (Host-Owned)"]
        HDR["RbShmHeader (256 B)"]
        FB0["Framebuffer 0 (W*H*4)"]
        FB1["Framebuffer 1 (W*H*4)"]
    end

    subgraph ARENAS["Worker Arenas (Preallocated Once at Startup)"]
        PERM["PermanentArena (SoA meshes, textures + mips, lights, camera)"]
        FRAME["FrameArena (Transformed verts, clipped tris, tile lists — reset per frame)"]
        SCRATCH["ScratchArena (Pass temporaries — rewound per pass)"]
        TARGETS["Render Targets (Depth float32[], Color buffer, optional G-buffer)"]
    end
```

---

## 5. Exact File Count Breakdown

Keeping the codebase small and readable is a priority (and makes it much better to show on screen in the video).

### Shared Contract — **1 file**
- `protocol/rb_protocol.h` — Shared memory header struct, IPC command/ack structs, magic/version constants, `.rbscene` binary header struct.

### Host (`host/`) — **5 files**
- `CMakeLists.txt` (or `Makefile`)
- `src/main.cpp` — CLI flags, main loop (live vs headless), camera clock, CSV/JSON writer
- `src/shm.cpp` / `.h` — `shm_open` / `mmap` setup and double-buffer management
- `src/ipc.cpp` / `.h` — spawn worker, pipe protocol, `/proc/<pid>/status` RSS sampling
- `src/display.cpp` / `.h` — SDL window, texture upload, minimal stats HUD overlay

### Asset Builder (`tools/asset_builder/`) — **2 files**
- `build_assets.py` (or small C++ tool) — Builds both the tiny **procedural test scene** (floor + cube/sphere) and converts **`slum_house.zip`** into 3 flat SoA batches + precomputed mip chains (`--tex-size 512|1024|2048`).
- `README.md` — Documents `.rbscene` layout & `CC-BY-4.0` attribution for *Slum house*.

### C++ Reference Worker (`workers/cpp/`) — **7–8 files**
*(Unity/minimal-header C-with-muscle style — easy to read side-by-side in the video.)*
- `CMakeLists.txt` (or `Makefile`)
- `src/arena.h` — Linear/bump arena allocator
- `src/math_simd.h` — Scalar + SSE4.2/AVX2 helpers & fast math
- `src/scene.h` / `.cpp` — `.rbscene` loader into `PermanentArena` (SoA)
- `src/shm_client.h` / `.cpp` — Maps shared memory & runs pipe handshake
- `src/renderer.h` / `.cpp` — Clear, geometry, binning, 2×2 rasterizer, aniso sampler, normal map + lighting, FXAA *(cleanly separated by section/pass; can be split per pass if preferred)*
- `src/main.cpp` — Worker entry point, thread pool setup, per-pass timing loop

### Ported Workers (Mirror C++ Structure)
- **Rust (`workers/rust/`):** `Cargo.toml` + shared harness (`arena.rs`, `scene.rs`, `shm_client.rs`, `main.rs`) + **2 renderer variants** (`renderer_safe.rs`, `renderer_unsafe.rs` with `math_simd.rs`)
- **C# (`workers/csharp/`):** `.csproj` + shared harness (`Arena.cs`, `Scene.cs`, `ShmClient.cs`, `Program.cs`) + **2 renderer variants** (`RendererSafe.cs`, `RendererUnsafe.cs` with `MathSimd.cs`)
- **JavaScript (`workers/js/`):** `package.json` + 1 tiny N-API C addon (~60 lines for `shm_open`/`mmap`) + ~5 `.js` files (`arena.js`, `scene.js`, `shm_client.js`, `renderer.js`, `main.js`)

### Scripts (`scripts/`) — **3 files**
- `run_bench.py` — Runs every worker headlessly with warm-up & fixed camera path
- `diff_frames.py` — Pixel error / PSNR verification against C++ golden frame
- `plot_results.py` — Generates charts from `results/*.csv`

**Total core project size (excluding build/generated files):**
- Shared + Host + Asset Builder + Scripts: **~11 files**
- C++ Reference Worker: **~7 files**
- Each ported worker (Rust, C#, JS): **~6–7 files**

---

## 6. Why This Breakdown Works
- **Mirrored 1:1:** `renderer.cpp`, `renderer.rs`, `Renderer.cs`, and `renderer.js` map to each other directly—great for side-by-side YouTube segments.
- **No accidental bottlenecks:** Shared memory removes IPC copy cost, and the pipe sync prevents idle busy-waiting.
- **Testable at every step:** You can validate the Host + IPC with a 30-line gradient worker before writing a single line of rasterizer code.
