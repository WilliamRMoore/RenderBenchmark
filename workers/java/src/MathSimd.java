/*
 * Math helpers mirroring workers/cpp/src/math_simd.h.
 * Column-major Mat4, right-handed camera, clip-space Z in [0, 1].
 */
public final class MathSimd {
    private MathSimd() {}

    public static float minF(float a, float b) { return a < b ? a : b; }
    public static float maxF(float a, float b) { return a > b ? a : b; }
    public static float clampF(float v, float lo, float hi) { return minF(maxF(v, lo), hi); }
    public static float saturate(float v) { return clampF(v, 0.0f, 1.0f); }
    public static float lerp(float a, float b, float t) { return Math.fma(b - a, t, a); }

    public static int minI(int a, int b) { return a < b ? a : b; }
    public static int maxI(int a, int b) { return a > b ? a : b; }
    public static int clampI(int v, int lo, int hi) { return minI(maxI(v, lo), hi); }

    public static int fastFloorI32(float x) {
        int i = (int) x;
        return x < i ? i - 1 : i;
    }

    // Fast IEEE-754 float inverse sqrt with 1 Newton-Raphson step (zero double conversion, zero divss!)
    public static float fastRsqrt(float x) {
        float xhalf = 0.5f * x;
        int i = Float.floatToRawIntBits(x);
        i = 0x5f3759df - (i >>> 1);
        float y = Float.intBitsToFloat(i);
        return y * (1.5f - xhalf * y * y);
    }

    // Branchless IEEE-754 float-bits log2 approximation (~0.01 max error, mirrors rb_fast_log2)
    public static float fastLog2(float x) {
        int bits = Float.floatToRawIntBits(x);
        float expF = (float) (((bits >>> 23) & 0xFF) - 127);
        bits = (bits & 0x007FFFFF) | 0x3F800000;
        float m = Float.intBitsToFloat(bits);
        return expF + (-0.34484843f * m + 2.02466578f) * m - 1.67487759f;
    }

    public static void mat4Mul(float[] out, float[] a, float[] b) {
        for (int c = 0; c < 4; c++) {
            int c4 = c * 4;
            float b0 = b[c4];
            float b1 = b[c4 + 1];
            float b2 = b[c4 + 2];
            float b3 = b[c4 + 3];
            for (int row = 0; row < 4; row++) {
                out[c4 + row] = a[row] * b0 + a[4 + row] * b1 + a[8 + row] * b2 + a[12 + row] * b3;
            }
        }
    }

    public static void mat4LookAt(
            float[] r,
            float ex, float ey, float ez,
            float tx, float ty, float tz,
            float ux, float uy, float uz) {
        float fx = tx - ex, fy = ty - ey, fz = tz - ez;
        float fl2 = fx * fx + fy * fy + fz * fz;
        float fi = fl2 > 1e-12f ? fastRsqrt(fl2) : 0.0f;
        if (fl2 <= 1e-12f) { fx = 0.0f; fy = 1.0f; fz = 0.0f; }
        else { fx *= fi; fy *= fi; fz *= fi; }

        float sx = fy * uz - fz * uy;
        float sy = fz * ux - fx * uz;
        float sz = fx * uy - fy * ux;
        float sl2 = sx * sx + sy * sy + sz * sz;
        if (sl2 <= 1e-12f) { sx = 0.0f; sy = 1.0f; sz = 0.0f; }
        else {
            float si = fastRsqrt(sl2);
            sx *= si; sy *= si; sz *= si;
        }

        float rx = sy * fz - sz * fy;
        float ry = sz * fx - sx * fz;
        float rz = sx * fy - sy * fx;

        r[0] = sx;  r[4] = sy;  r[8]  = sz;  r[12] = -(sx * ex + sy * ey + sz * ez);
        r[1] = rx;  r[5] = ry;  r[9]  = rz;  r[13] = -(rx * ex + ry * ey + rz * ez);
        r[2] = -fx; r[6] = -fy; r[10] = -fz; r[14] =  (fx * ex + fy * ey + fz * ez);
        r[3] = 0f;  r[7] = 0f;  r[11] = 0f;  r[15] = 1f;
    }

    // Right-handed perspective mapping Z to [0, 1]
    public static void mat4Perspective(float[] r, float fovYRad, float aspect, float zNear, float zFar) {
        java.util.Arrays.fill(r, 0.0f);
        float f = 1.0f / (float) Math.tan(fovYRad * 0.5f);
        r[0] = f / aspect;
        r[5] = f;
        r[10] = zFar / (zNear - zFar);
        r[11] = -1.0f;
        r[14] = (zNear * zFar) / (zNear - zFar);
    }
}
