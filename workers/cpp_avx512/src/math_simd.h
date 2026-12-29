#pragma once

/*
 * Math & SIMD helpers ("C with muscle" style).
 *
 * - Flat POD structs (Vec3, Mat4) — column-major to match glTF / build_assets.py.
 * - Right-handed camera, clip-space Z in [0, 1] (clean for depth buffering).
 * - Fast, documented approximations (fast rsqrt, fast log2) that mirror cleanly
 *   in Rust, C#, and JavaScript for pixel parity.
 * - Explicit SSE (4-wide, ideal for 2x2 pixel quads) and AVX2 (8-wide, ideal for
 *   SoA vertex transforms, clears, and linear post-process passes) helpers.
 */

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define RB_HAS_SSE 1
#if defined(__AVX2__)
#define RB_HAS_AVX2 1
#endif
#if defined(__FMA__)
#define RB_HAS_FMA 1
#endif
#endif

/* -------------------------------------------------------------------------
 * Scalar POD types & helpers
 * ------------------------------------------------------------------------- */
struct Vec3 {
    float x, y, z;
};

struct Mat4 {
    float m[16]; /* column-major: m[col * 4 + row] */
};

static inline float rb_minf(float a, float b) { return a < b ? a : b; }
static inline float rb_maxf(float a, float b) { return a > b ? a : b; }
static inline float rb_clampf(float v, float lo, float hi) {
    return rb_minf(rb_maxf(v, lo), hi);
}
static inline float rb_saturate(float v) { return rb_clampf(v, 0.0f, 1.0f); }
static inline float rb_lerp(float a, float b, float t) { return a + (b - a) * t; }

static inline int32_t rb_mini(int32_t a, int32_t b) { return a < b ? a : b; }
static inline int32_t rb_maxi(int32_t a, int32_t b) { return a > b ? a : b; }
static inline int32_t rb_clampi(int32_t v, int32_t lo, int32_t hi) {
    return rb_mini(rb_maxi(v, lo), hi);
}

static inline float rb_fast_rsqrt(float x) {
#if defined(RB_HAS_SSE)
    __m128 vx = _mm_set_ss(x);
    __m128 y  = _mm_rsqrt_ss(vx);
    /* One Newton-Raphson step: y = y * (1.5 - 0.5 * x * y * y) */
    const float yf = _mm_cvtss_f32(y);
    return yf * (1.5f - 0.5f * x * yf * yf);
#else
    return 1.0f / std::sqrt(x);
#endif
}

/* Branchless IEEE-754 float-bits log2 approximation (~0.01 max error, super fast for mip selection) */
static inline float rb_fast_log2(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const float exp_f = static_cast<float>(static_cast<int32_t>((bits >> 23) & 0xFFu) - 127);
    bits = (bits & 0x007FFFFFu) | 0x3F800000u; /* mantissa in [1, 2) */
    float m = 1.0f;
    std::memcpy(&m, &bits, sizeof(m));
    /* Quadratic fit for log2(m) on [1, 2) */
    return exp_f + (-0.34484843f * m + 2.02466578f) * m - 1.67487759f;
}

static inline Vec3 vec3_add(Vec3 a, Vec3 b) { return Vec3{ a.x + b.x, a.y + b.y, a.z + b.z }; }
static inline Vec3 vec3_sub(Vec3 a, Vec3 b) { return Vec3{ a.x - b.x, a.y - b.y, a.z - b.z }; }
static inline Vec3 vec3_scale(Vec3 a, float s) { return Vec3{ a.x * s, a.y * s, a.z * s }; }
static inline float vec3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 vec3_cross(Vec3 a, Vec3 b) {
    return Vec3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}
static inline Vec3 vec3_normalize(Vec3 v) {
    const float len_sq = vec3_dot(v, v);
    if (len_sq <= 1e-12f) return Vec3{ 0.0f, 1.0f, 0.0f };
    return vec3_scale(v, rb_fast_rsqrt(len_sq));
}

static inline Mat4 mat4_identity() {
    Mat4 r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
}

static inline Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            r.m[c * 4 + row] =
                a.m[0 * 4 + row] * b.m[c * 4 + 0] +
                a.m[1 * 4 + row] * b.m[c * 4 + 1] +
                a.m[2 * 4 + row] * b.m[c * 4 + 2] +
                a.m[3 * 4 + row] * b.m[c * 4 + 3];
        }
    }
    return r;
}

static inline Mat4 mat4_look_at(Vec3 eye, Vec3 target, Vec3 up) {
    const Vec3 f = vec3_normalize(vec3_sub(target, eye));
    const Vec3 s = vec3_normalize(vec3_cross(f, up));
    const Vec3 u = vec3_cross(s, f);

    Mat4 r = mat4_identity();
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -vec3_dot(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -vec3_dot(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  vec3_dot(f, eye);
    return r;
}

/* Right-handed perspective mapping Z to [0, 1] */
static inline Mat4 mat4_perspective(float fov_y_rad, float aspect, float z_near, float z_far) {
    const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
    Mat4 r{};
    r.m[0]  = f / aspect;
    r.m[5]  = f;
    r.m[10] = z_far / (z_near - z_far);
    r.m[11] = -1.0f;
    r.m[14] = (z_near * z_far) / (z_near - z_far);
    return r;
}

/* -------------------------------------------------------------------------
 * 8-wide AVX2 helpers (SoA vertex transform, clears, post-process)
 * ------------------------------------------------------------------------- */
#if defined(RB_HAS_AVX2)
static inline __m256 simd_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(RB_HAS_FMA)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline __m256 simd_clamp01_ps(__m256 v) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one  = _mm256_set1_ps(1.0f);
    return _mm256_min_ps(_mm256_max_ps(v, zero), one);
}

static inline __m256 simd_rsqrt_ps(__m256 x) {
    const __m256 y    = _mm256_rsqrt_ps(x);
    const __m256 half = _mm256_set1_ps(-0.5f);
    const __m256 t15  = _mm256_set1_ps(1.5f);
    /* y * (1.5 - 0.5 * x * y * y) */
    const __m256 yy   = _mm256_mul_ps(y, y);
    const __m256 xyy  = _mm256_mul_ps(x, yy);
    return _mm256_mul_ps(y, simd_fmadd_ps(half, xyy, t15));
}

static inline __m256 simd_dot3_ps(
    __m256 ax, __m256 ay, __m256 az,
    __m256 bx, __m256 by, __m256 bz) {
    return simd_fmadd_ps(ax, bx, simd_fmadd_ps(ay, by, _mm256_mul_ps(az, bz)));
}

/* Branchless select: mask ? a : b */
static inline __m256 simd_select_ps(__m256 mask, __m256 a, __m256 b) {
    return _mm256_blendv_ps(b, a, mask);
}
#endif

/* -------------------------------------------------------------------------
 * 4-wide SSE helpers (natural fit for 2x2 pixel quads)
 * ------------------------------------------------------------------------- */
#if defined(RB_HAS_SSE)
static inline __m128 simd4_fmadd_ps(__m128 a, __m128 b, __m128 c) {
#if defined(RB_HAS_FMA)
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}

static inline __m128 simd4_clamp01_ps(__m128 v) {
    return _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), _mm_set1_ps(1.0f));
}

static inline __m128 simd4_rsqrt_ps(__m128 x) {
    const __m128 y    = _mm_rsqrt_ps(x);
    const __m128 half = _mm_set1_ps(-0.5f);
    const __m128 t15  = _mm_set1_ps(1.5f);
    const __m128 yy   = _mm_mul_ps(y, y);
    const __m128 xyy  = _mm_mul_ps(x, yy);
    return _mm_mul_ps(y, simd4_fmadd_ps(half, xyy, t15));
}

static inline __m128 simd4_dot3_ps(
    __m128 ax, __m128 ay, __m128 az,
    __m128 bx, __m128 by, __m128 bz) {
    return simd4_fmadd_ps(ax, bx, simd4_fmadd_ps(ay, by, _mm_mul_ps(az, bz)));
}

/* Branchless 4-wide select: mask ? a : b */
static inline __m128 simd4_select_ps(__m128 mask, __m128 a, __m128 b) {
    return _mm_blendv_ps(b, a, mask);
}
#endif
