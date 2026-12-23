# ECMAScript (TypeScript / V8) Coding Rules & Performance Philosophy

These rules govern **all** code inside `workers/EcmaScript/`. They mirror the root [CODING_RULES.md](file:///home/will/Repos/RenderBenchmark/CODING_RULES.md) and adapt the C++ **"C with muscle"** standard to **TypeScript running on Node.js `v22.22.1` (V8 TurboFan)**.

> **Prime Directive:** Write TypeScript like **C with types**. No OOP abstractions, no GC churn, no polymorphic call sites, no surprise deoptimizations. Give V8 TurboFan the cleanest, flattest, most predictable machine code it can possibly emit.

---

## 1. Zero Per-Frame Memory Allocations (Arenas & Pools)

1. **Allocate once at startup inside `SharedArrayBuffer`.**
   - `PermanentArena` — `.rbscene` raw bytes, SoA mesh views, precomputed mip descriptors, material & light tables.
   - `FrameArena` — flattened SoA `ScreenTri` pools, `TileBinNode` linked blocks (`256B` = 64 `Int32`s), per-thread private sub-arenas. Reset `offset = 0` in `O(1)` every frame.
   - `ScratchArena` — `clipX/Y/Z/W`, `meshVoff`, `PreparedLights` flat array. Rewound per pass.
   - `RenderTargets` — `depthBuf`, `colorR`, `colorG`, `colorB` (`Float32Array[W * H]`).
2. **ABSOLUTELY ZERO allocations inside `renderFrame()` or any hot loop:**
   - **Forbidden:** `{}`, `[]`, `[a, b]`, `new ...`, `...spread`, `Array.from`, `.map()`, `.filter()`, `.forEach()`, arrow closures (`() => {}`), template strings, `try/catch` in inner loops.
   - **Never return objects or tuples from hot helpers** (e.g., `computeAnisoParams`, `sampleMipBilinear`, `vec3Normalize`). Write results into **module-scoped scalar scratch variables**:
     ```ts
     let sampR = 0.0;
     let sampG = 0.0;
     let sampB = 0.0;
     let sampA = 0.0;
     ```
     *(Scalar `let` bindings compile to plain CPU registers — zero heap allocation, zero escape-analysis gambling.)*
3. **Use bump-allocated pools everywhere variable-length lists exist.**
   - Triangle bins (`TileBinNode`), surviving screen-space triangles, and per-thread sub-arenas all use integer indices/offsets into preallocated `Int32Array` / `Float32Array` pools. Never call `.push()` on a JS `Array`.

---

## 2. Strict Monomorphism in Hot Loops

V8 optimizes JavaScript using **hidden classes (Maps)** and **inline caches (ICs)**. If a function sees two different shapes or types, it turns **polymorphic** (slower) or **megamorphic** (catastrophically slow).

1. **One `TypedArray` kind per parameter — never mix!**
   - Standardize on `SharedArrayBuffer`-backed `Float32Array` / `Int32Array` / `Uint32Array` for **both** `--threads 1` and `--threads N`. Never pass an `ArrayBuffer` view in 1T mode and a `SharedArrayBuffer` view in MT mode to the same function.
2. **Never let variables change type.**
   - Initialize numbers to `0` (integer) or `0.0` (float) and keep them that way.
   - Initialize booleans to `false`/`true` and never assign `0`/`1`/`null`/`undefined` to them.
   - **Never** leave optional fields as `undefined` or `null` in hot structs — use sentinel integers like `-1` (e.g., `albedoTex: number = -1`).
3. **Freeze object shapes at creation (when descriptor objects are used at startup).**
   - Always assign every property in the exact same order, with the exact same initial value types, in a single factory function or constructor. Never add/delete properties later.
4. **Keep material shader loops strictly monomorphic.**
   - Do **not** branch on `hasAlbedo` / `hasNormal` / `alphaCut` / `hasEmiss` inside the 2×2 pixel loop.
   - Dispatch **once per triangle** via `switch (perm)` to separate, dedicated functions (`rasterTri_Albedo`, `rasterTri_AlbedoNormal`, `rasterTri_AlbedoAlpha`, `rasterTri_AlbedoNormalAlpha`, etc.) — mirroring C++ `if constexpr` permutations.
5. **No dynamic property access (`obj[key]`) or `Map`/`Set` in hot loops.**
   - Always use integer-indexed `TypedArray` lookups (`arr[i | 0]`).

---

## 3. Simple Primitives & V8 TurboFan JIT Hints

1. **Prefer simple primitives in every inner loop:**
   - Plain `number`, `boolean`, and flat `Float32Array` / `Int32Array` / `Uint32Array` / `Uint8Array`.
   - Prefer **4 scalar locals** (`let qz0 = 0.0, qz1 = 0.0, qz2 = 0.0, qz3 = 0.0;`) over allocating or even indexing a tiny 4-element `Float32Array(4)` inside the 2×2 quad loop.
2. **32-bit integer hints (`| 0`, `>>> 0`, `Math.imul`):**
   - Use `Math.imul(a, b)` for 32-bit integer multiplication (fixed-point bilinear weights, pixel indices, tile coordinates).
   - Use `| 0` (signed int32) and `>>> 0` (unsigned uint32) on loop indices, bitmasks (`mask = (mask & ~(1 << p)) | 0`), and wrapped texture coords (`(ix & wMask) | 0`).
   - Use `(v + 0.5) | 0` for positive rounding (e.g., FXAA edge taps and gamma output) instead of `Math.round(v)`.
3. **Packed `Uint32Array` texel loads & pixel stores:**
   - View RGBA8 mip chains and SHM framebuffers as `Uint32Array`.
   - Read 4 channels in **1 load** (`const c00 = tex[y0 * w + x0]`), unpack with shifts/masks (`c & 255`, `(c >>> 8) & 255`, `(c >>> 16) & 255`, `c >>> 24`).
   - Pack output RGBA8 in **1 store**: `(r | (g << 8) | (b << 16) | 0xFF000000) >>> 0`.
4. **Avoid `Math.pow`, `Math.log2`, and `Math.floor` in inner loops where faster equivalents exist:**
   - `pow(ndh, 32)` = 5 squarings (`s *= s;` × 5).
   - `fastFloorI32(x)` = `const i = x | 0; return x < i ? (i - 1) | 0 : i;`.
   - `fastLog2(x)` via a preallocated 1-element `Float32Array`/`Uint32Array` bit-cast alias (zero alloc!).
   - **Benchmark `1.0 / Math.sqrt(x)` vs bit-cast `fastRsqrt(x)`** in V8 — hardware `vsqrtsd + vdivsd` is often faster than typed-array bit-casting in V8!
5. **Avoid `Math.fround()` spam:**
   - V8 stores hot locals in 64-bit float registers; inserting `Math.fround()` on every op can add extra float32 truncation instructions. Use it only where parity testing requires it, and always benchmark before keeping it.
6. **Keep hot functions small and focused:**
   - TurboFan inlines aggressively when functions are small and clean. Avoid giant monolithic functions that hit V8's inlining or register-pressure budgets.
7. **Always avoid `arguments`, `eval`, `with`, generators, `async/await`, and `try/catch` inside hot loops.**

---

## 4. TypeScript-Specific Rules

1. **Compile `src/*.ts` → `dist/*.js` with `tsc` (`"target": "ES2022"`, `"module": "NodeNext"` / `"CommonJS"`, `"strict": true`).**
   - TypeScript types are erased at runtime — they make your code safer and clearer, **not** faster by themselves. Still write `number`/`boolean`/`Float32Array` annotations strictly so you never accidentally introduce `any`, unions (`number | null`), or mixed types!
2. **Avoid TypeScript features that emit extra runtime overhead:**
   - **No** `enum` (use `const` literals or `const RB_PASS_ANISO = 1 << 0;`).
   - **No** `class` inheritance / virtual methods / getters & setters in hot paths.
   - **No** `private #fields` in hot paths (plain top-level functions + flat `TypedArray` arguments are cleaner and faster).
   - **No** `for...of`, `for...in`, or destructuring (`const { r, g, b } = ...`) in hot loops. Use plain indexed `for (let i = 0; i < n; i = (i + 1) | 0)`.
3. **Flatten `ScreenTri` to SoA:**
   - Never store `ScreenTri` as an array of TS objects/interfaces. Use separate flat `Float32Array` / `Int32Array` / `Uint32Array` pools indexed by `triIdx`.

---

## 5. Benchmarking & Verification Rules

1. **Warm-up before measuring:** Use `--warmup 60` (or higher) so V8 TurboFan finishes optimizing all hot loops before timing begins.
2. **Pure single-threaded baseline (`--threads 1`):** Spawn **zero** `worker_threads` and execute inline with zero `Atomics` calls.
3. **Multi-threaded (`--threads N`):** Persistent pool of `N - 1` `worker_threads` sharing the `SharedArrayBuffer`, woken with brief `Atomics.load` spin-wait before `Atomics.wait` / `Atomics.notify`.
4. **Honest parity:** Match the C++ algorithm, pass flags (`1`–`4`), `32×32` tile size, linear row-major textures (NO Morton swizzle), and report pure render time + pass breakdowns via `process.hrtime.bigint()`.
5. **Optional V8 deopt check during dev:**
   ```bash
   node --trace-deopt --trace-opt dist/main.js ...
   ```
   Verify that `rasterTri_*`, `sampleMipBilinear*`, `fxaaRowJob`, and `geomBinChunkJob` stay **optimized with zero deopts** during the benchmark loop!
