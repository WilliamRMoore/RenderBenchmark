//! Explicit x86_64 SSE4.1 / AVX2 / FMA helpers for `rb-worker-rs-unsafe`.
//! Mirrors `workers/cpp/src/math_simd.h`.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Fast 4-wide reciprocal square root with 1 Newton-Raphson refinement step.
#[inline(always)]
pub unsafe fn simd4_rsqrt(x: __m128) -> __m128 {
    let est = _mm_rsqrt_ps(x);
    let half = _mm_set1_ps(0.5);
    let three_half = _mm_set1_ps(1.5);
    let muls = _mm_mul_ps(_mm_mul_ps(x, est), est);
    _mm_mul_ps(est, _mm_fnmadd_ps(half, muls, three_half))
}

/// Fast 4-wide reciprocal with 1 Newton-Raphson refinement step.
#[inline(always)]
pub unsafe fn simd4_rcp(x: __m128) -> __m128 {
    let est = _mm_rcp_ps(x);
    // est * (2 - x * est)
    _mm_mul_ps(est, _mm_fnmadd_ps(x, est, _mm_set1_ps(2.0)))
}

#[inline(always)]
pub unsafe fn simd4_dot3(
    ax: __m128,
    ay: __m128,
    az: __m128,
    bx: __m128,
    by: __m128,
    bz: __m128,
) -> __m128 {
    _mm_fmadd_ps(ax, bx, _mm_fmadd_ps(ay, by, _mm_mul_ps(az, bz)))
}

#[inline(always)]
pub unsafe fn simd4_select(mask: __m128, a: __m128, b: __m128) -> __m128 {
    _mm_blendv_ps(b, a, mask)
}

#[inline(always)]
pub unsafe fn simd8_clamp01(x: __m256) -> __m256 {
    _mm256_min_ps(_mm256_max_ps(x, _mm256_setzero_ps()), _mm256_set1_ps(1.0))
}

#[inline(always)]
pub unsafe fn simd8_clamp(x: __m256, lo: __m256, hi: __m256) -> __m256 {
    _mm256_min_ps(_mm256_max_ps(x, lo), hi)
}

#[inline(always)]
pub unsafe fn simd8_abs(x: __m256) -> __m256 {
    let mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    _mm256_and_ps(x, mask)
}

/// Pack 8 linear float RGB values -> gamma sqrt(c)*255 -> RGBA8 -> single 256-bit store into SHM.
#[inline(always)]
pub unsafe fn store_gamma8_rgba_avx2(out: *mut u32, fr: __m256, fg: __m256, fb: __m256) {
    let v_255 = _mm256_set1_ps(255.0);
    let v_half = _mm256_set1_ps(0.5);
    let alpha = _mm256_set1_epi32(0xFF00_0000u32 as i32);

    let ir = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_sqrt_ps(simd8_clamp01(fr)), v_255, v_half));
    let ig = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_sqrt_ps(simd8_clamp01(fg)), v_255, v_half));
    let ib = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_sqrt_ps(simd8_clamp01(fb)), v_255, v_half));

    let rg = _mm256_or_si256(ir, _mm256_slli_epi32(ig, 8));
    let ba = _mm256_or_si256(_mm256_slli_epi32(ib, 16), alpha);
    let packed = _mm256_or_si256(rg, ba);
    _mm256_storeu_si256(out as *mut __m256i, packed);
}

#[inline(always)]
pub unsafe fn horizontal_sum_i32x8(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
    _mm_cvtsi128_si32(s1)
}
