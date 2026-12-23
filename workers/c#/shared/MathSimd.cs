using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace RenderBenchmark.Shared;

/*
 * Math & SIMD helpers mirroring workers/cpp/src/math_simd.h.
 * - Flat POD structs (Vec3, Mat4) — column-major to match glTF / build_assets.py.
 * - Right-handed camera, clip-space Z in [0, 1].
 * - Documented fast approximations (FastRsqrt, FastLog2, FastFloorI32).
 * - Safe Vector128<float> / Vector256<float> helpers usable by BOTH Safe and Unsafe renderers.
 */
public struct Vec3
{
    public float X, Y, Z;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vec3(float x, float y, float z) { X = x; Y = y; Z = z; }
}

[InlineArray(16)]
public struct Mat4Data
{
    private float _element0;
}

public struct Mat4
{
    public Mat4Data M; // column-major: M[col * 4 + row]
}

public static class MathSimd
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float MinF(float a, float b) => a < b ? a : b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float MaxF(float a, float b) => a > b ? a : b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ClampF(float v, float lo, float hi) => MinF(MaxF(v, lo), hi);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Saturate(float v) => ClampF(v, 0.0f, 1.0f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Lerp(float a, float b, float t) => a + (b - a) * t;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int MinI(int a, int b) => a < b ? a : b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int MaxI(int a, int b) => a > b ? a : b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ClampI(int v, int lo, int hi) => MinI(MaxI(v, lo), hi);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int FastFloorI32(float x)
    {
        int i = (int)x;
        return x < i ? i - 1 : i;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float FastRsqrt(float x)
    {
        if (Sse.IsSupported)
        {
            Vector128<float> vx = Vector128.CreateScalar(x);
            Vector128<float> vy = Sse.ReciprocalSqrtScalar(vx);
            float yf = vy.ToScalar();
            return yf * (1.5f - 0.5f * x * yf * yf);
        }
        return 1.0f / MathF.Sqrt(x);
    }

    // Branchless IEEE-754 float-bits log2 approximation (~0.01 max error, mirrors rb_fast_log2)
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float FastLog2(float x)
    {
        uint bits = BitConverter.SingleToUInt32Bits(x);
        float expF = (float)((int)((bits >> 23) & 0xFFu) - 127);
        bits = (bits & 0x007FFFFFu) | 0x3F800000u; // mantissa in [1, 2)
        float m = BitConverter.UInt32BitsToSingle(bits);
        return expF + (-0.34484843f * m + 2.02466578f) * m - 1.67487759f;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vec3 Vec3Add(Vec3 a, Vec3 b) => new(a.X + b.X, a.Y + b.Y, a.Z + b.Z);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vec3 Vec3Sub(Vec3 a, Vec3 b) => new(a.X - b.X, a.Y - b.Y, a.Z - b.Z);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vec3 Vec3Scale(Vec3 a, float s) => new(a.X * s, a.Y * s, a.Z * s);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Vec3Dot(Vec3 a, Vec3 b) => a.X * b.X + a.Y * b.Y + a.Z * b.Z;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vec3 Vec3Cross(Vec3 a, Vec3 b) => new(
        a.Y * b.Z - a.Z * b.Y,
        a.Z * b.X - a.X * b.Z,
        a.X * b.Y - a.Y * b.X);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vec3 Vec3Normalize(Vec3 v)
    {
        float lenSq = Vec3Dot(v, v);
        if (lenSq <= 1e-12f) return new Vec3(0.0f, 1.0f, 0.0f);
        return Vec3Scale(v, FastRsqrt(lenSq));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Mat4 Mat4Identity()
    {
        Mat4 r = default;
        r.M[0] = r.M[5] = r.M[10] = r.M[15] = 1.0f;
        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Mat4 Mat4Mul(in Mat4 a, in Mat4 b)
    {
        Mat4 r = default;
        for (int c = 0; c < 4; c++)
        {
            for (int row = 0; row < 4; row++)
            {
                r.M[c * 4 + row] =
                    a.M[0 * 4 + row] * b.M[c * 4 + 0] +
                    a.M[1 * 4 + row] * b.M[c * 4 + 1] +
                    a.M[2 * 4 + row] * b.M[c * 4 + 2] +
                    a.M[3 * 4 + row] * b.M[c * 4 + 3];
            }
        }
        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Mat4 Mat4LookAt(Vec3 eye, Vec3 target, Vec3 up)
    {
        Vec3 f = Vec3Normalize(Vec3Sub(target, eye));
        Vec3 s = Vec3Normalize(Vec3Cross(f, up));
        Vec3 u = Vec3Cross(s, f);

        Mat4 r = Mat4Identity();
        r.M[0] = s.X;  r.M[4] = s.Y;  r.M[8]  = s.Z;  r.M[12] = -Vec3Dot(s, eye);
        r.M[1] = u.X;  r.M[5] = u.Y;  r.M[9]  = u.Z;  r.M[13] = -Vec3Dot(u, eye);
        r.M[2] = -f.X; r.M[6] = -f.Y; r.M[10] = -f.Z; r.M[14] =  Vec3Dot(f, eye);
        return r;
    }

    // Right-handed perspective mapping Z to [0, 1]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Mat4 Mat4Perspective(float fovYRad, float aspect, float zNear, float zFar)
    {
        float f = 1.0f / MathF.Tan(fovYRad * 0.5f);
        Mat4 r = default;
        r.M[0] = f / aspect;
        r.M[5] = f;
        r.M[10] = zFar / (zNear - zFar);
        r.M[11] = -1.0f;
        r.M[14] = (zNear * zFar) / (zNear - zFar);
        return r;
    }

    // ---------------------------------------------------------------------
    // Safe 4-wide Vector128<float> helpers (2x2 pixel quads)
    // ---------------------------------------------------------------------
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Fmadd4(Vector128<float> a, Vector128<float> b, Vector128<float> c) =>
        Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : a * b + c;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Clamp01_4(Vector128<float> v) =>
        Vector128.Min(Vector128.Max(v, Vector128<float>.Zero), Vector128<float>.One);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Rsqrt4(Vector128<float> x)
    {
        if (Sse.IsSupported)
        {
            Vector128<float> y = Sse.ReciprocalSqrt(x);
            Vector128<float> half = Vector128.Create(-0.5f);
            Vector128<float> t15 = Vector128.Create(1.5f);
            Vector128<float> xyy = x * (y * y);
            return y * Fmadd4(half, xyy, t15);
        }
        return Vector128<float>.One / Vector128.Sqrt(x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Dot3_4(
        Vector128<float> ax, Vector128<float> ay, Vector128<float> az,
        Vector128<float> bx, Vector128<float> by, Vector128<float> bz) =>
        Fmadd4(ax, bx, Fmadd4(ay, by, az * bz));

    // Branchless select: mask ? a : b
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Select4(Vector128<float> mask, Vector128<float> a, Vector128<float> b) =>
        Vector128.ConditionalSelect(mask, a, b);

    // ---------------------------------------------------------------------
    // Safe 8-wide Vector256<float> helpers (transforms, clears, FXAA)
    // ---------------------------------------------------------------------
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Fmadd8(Vector256<float> a, Vector256<float> b, Vector256<float> c) =>
        Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : a * b + c;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Clamp01_8(Vector256<float> v) =>
        Vector256.Min(Vector256.Max(v, Vector256<float>.Zero), Vector256<float>.One);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Select8(Vector256<float> mask, Vector256<float> a, Vector256<float> b) =>
        Vector256.ConditionalSelect(mask, a, b);
}
