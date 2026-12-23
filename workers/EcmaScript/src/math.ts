// Math helpers mirroring workers/cpp/src/math_simd.h.
// - Column-major 4x4 matrices stored in flat Float32Array(16): m[col * 4 + row].
// - Right-handed camera, clip-space Z in [0, 1].
// - Zero heap allocations: matrix builders write directly into caller-provided output arrays.

// Preallocated 4-byte alias for zero-allocation IEEE-754 float-bit manipulation (fastLog2).
const _logBuf = new ArrayBuffer(4);
const _logF32 = new Float32Array(_logBuf);
const _logU32 = new Uint32Array(_logBuf);

export function minF(a: number, b: number): number {
  return a < b ? a : b;
}

export function maxF(a: number, b: number): number {
  return a > b ? a : b;
}

export function clampF(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function saturate(v: number): number {
  return v < 0.0 ? 0.0 : v > 1.0 ? 1.0 : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function minI(a: number, b: number): number {
  return (a < b ? a : b) | 0;
}

export function maxI(a: number, b: number): number {
  return (a > b ? a : b) | 0;
}

export function clampI(v: number, lo: number, hi: number): number {
  return (v < lo ? lo : v > hi ? hi : v) | 0;
}

// Fast branchless integer floor matching C++ fast_floor_i32().
export function fastFloorI32(x: number): number {
  const i = x | 0;
  return x < i ? (i - 1) | 0 : i;
}

// In V8, 1.0 / Math.sqrt(x) compiles directly to vsqrtsd + vdivsd,
// beating JS typed-array bit-cast Quake rsqrt approximations.
export function fastRsqrt(x: number): number {
  return 1.0 / Math.sqrt(x);
}

// Branchless IEEE-754 float-bits log2 approximation matching C++ rb_fast_log2().
// (~0.01 max error, used for anisotropic mip-level selection.)
export function fastLog2(x: number): number {
  _logF32[0] = x;
  let bits = _logU32[0] >>> 0;
  const expF = ((bits >>> 23) & 0xff) - 127;
  bits = ((bits & 0x007fffff) | 0x3f800000) >>> 0; // mantissa in [1, 2)
  _logU32[0] = bits;
  const m = _logF32[0];
  return expF + (-0.34484843 * m + 2.02466578) * m - 1.67487759;
}

export function mat4Identity(out: Float32Array): void {
  out.fill(0.0);
  out[0] = 1.0;
  out[5] = 1.0;
  out[10] = 1.0;
  out[15] = 1.0;
}

export function mat4Mul(
  out: Float32Array,
  a: Float32Array,
  b: Float32Array,
): void {
  for (let c = 0; c < 4; c = (c + 1) | 0) {
    const c4 = c << 2;
    const b0 = b[c4 + 0];
    const b1 = b[c4 + 1];
    const b2 = b[c4 + 2];
    const b3 = b[c4 + 3];
    for (let row = 0; row < 4; row = (row + 1) | 0) {
      out[c4 + row] =
        a[row] * b0 +
        a[4 + row] * b1 +
        a[8 + row] * b2 +
        a[12 + row] * b3;
    }
  }
}

export function mat4LookAt(
  out: Float32Array,
  ex: number,
  ey: number,
  ez: number,
  tx: number,
  ty: number,
  tz: number,
  ux: number,
  uy: number,
  uz: number,
): void {
  // f = normalize(target - eye)
  let fx = tx - ex;
  let fy = ty - ey;
  let fz = tz - ez;
  let lenSq = fx * fx + fy * fy + fz * fz;
  if (lenSq > 1e-12) {
    const inv = 1.0 / Math.sqrt(lenSq);
    fx *= inv;
    fy *= inv;
    fz *= inv;
  } else {
    fx = 0.0;
    fy = 1.0;
    fz = 0.0;
  }

  // s = normalize(cross(f, up))
  let sx = fy * uz - fz * uy;
  let sy = fz * ux - fx * uz;
  let sz = fx * uy - fy * ux;
  lenSq = sx * sx + sy * sy + sz * sz;
  if (lenSq > 1e-12) {
    const inv = 1.0 / Math.sqrt(lenSq);
    sx *= inv;
    sy *= inv;
    sz *= inv;
  } else {
    sx = 0.0;
    sy = 1.0;
    sz = 0.0;
  }

  // u = cross(s, f)
  const rx = sy * fz - sz * fy;
  const ry = sz * fx - sx * fz;
  const rz = sx * fy - sy * fx;

  out[0] = sx;
  out[4] = sy;
  out[8] = sz;
  out[12] = -(sx * ex + sy * ey + sz * ez);

  out[1] = rx;
  out[5] = ry;
  out[9] = rz;
  out[13] = -(rx * ex + ry * ey + rz * ez);

  out[2] = -fx;
  out[6] = -fy;
  out[10] = -fz;
  out[14] = fx * ex + fy * ey + fz * ez;

  out[3] = 0.0;
  out[7] = 0.0;
  out[11] = 0.0;
  out[15] = 1.0;
}

// Right-handed perspective mapping clip-space Z to [0, 1].
export function mat4Perspective(
  out: Float32Array,
  fovYRad: number,
  aspect: number,
  zNear: number,
  zFar: number,
): void {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  out.fill(0.0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = zFar / (zNear - zFar);
  out[11] = -1.0;
  out[14] = (zNear * zFar) / (zNear - zFar);
}
