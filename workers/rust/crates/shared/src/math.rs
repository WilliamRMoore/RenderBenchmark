//! Scalar POD math types and fast approximations shared by Safe & Unsafe workers.
//!
//! Mirrors `workers/cpp/src/math_simd.h`:
//!   - Column-major `Mat4` (`m[col * 4 + row]`) to match glTF / `build_assets.py`.
//!   - Right-handed camera, clip-space Z in `[0, 1]`.
//!   - Same fast `log2` IEEE-754 approximation as C++ and C# for pixel parity.

#[derive(Clone, Copy, Default, Debug)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Mat4 {
    pub m: [f32; 16], // column-major: m[col * 4 + row]
}

#[inline(always)]
pub fn min_f32(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
pub fn max_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
pub fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    min_f32(max_f32(v, lo), hi)
}

#[inline(always)]
pub fn saturate(v: f32) -> f32 {
    clamp_f32(v, 0.0, 1.0)
}

#[inline(always)]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline(always)]
pub fn min_i32(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

#[inline(always)]
pub fn max_i32(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

#[inline(always)]
pub fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    min_i32(max_i32(v, lo), hi)
}

#[inline(always)]
pub fn fast_floor_i32(x: f32) -> i32 {
    let i = x as i32;
    if x < i as f32 { i - 1 } else { i }
}

/// Safe reciprocal square root (1.0 / sqrt(x)).
#[inline(always)]
pub fn fast_rsqrt(x: f32) -> f32 {
    1.0 / x.sqrt()
}

/// Branchless IEEE-754 float-bits `log2` approximation (~0.01 max error, used for mip selection).
/// Safe Rust gives us `to_bits()` / `from_bits()` directly — zero `unsafe`, compiles to a single mov.
#[inline(always)]
pub fn fast_log2(x: f32) -> f32 {
    let mut bits = x.to_bits();
    let exp_f = (((bits >> 23) & 0xFF) as i32 - 127) as f32;
    bits = (bits & 0x007F_FFFF) | 0x3F80_0000; // mantissa in [1, 2)
    let m = f32::from_bits(bits);
    exp_f + (-0.344_848_43 * m + 2.024_665_8) * m - 1.674_877_6
}

impl Vec3 {
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub fn add(self, b: Self) -> Self {
        Self { x: self.x + b.x, y: self.y + b.y, z: self.z + b.z }
    }

    #[inline(always)]
    pub fn sub(self, b: Self) -> Self {
        Self { x: self.x - b.x, y: self.y - b.y, z: self.z - b.z }
    }

    #[inline(always)]
    pub fn scale(self, s: f32) -> Self {
        Self { x: self.x * s, y: self.y * s, z: self.z * s }
    }

    #[inline(always)]
    pub fn dot(self, b: Self) -> f32 {
        self.x * b.x + self.y * b.y + self.z * b.z
    }

    #[inline(always)]
    pub fn cross(self, b: Self) -> Self {
        Self {
            x: self.y * b.z - self.z * b.y,
            y: self.z * b.x - self.x * b.z,
            z: self.x * b.y - self.y * b.x,
        }
    }

    #[inline(always)]
    pub fn normalize(self) -> Self {
        let len_sq = self.dot(self);
        if len_sq <= 1e-12 {
            return Self::new(0.0, 1.0, 0.0);
        }
        self.scale(fast_rsqrt(len_sq))
    }
}

impl Mat4 {
    #[inline(always)]
    pub const fn identity() -> Self {
        Self {
            m: [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    #[inline(always)]
    pub fn mul(&self, b: &Self) -> Self {
        let mut r = Self::default();
        for c in 0..4 {
            for row in 0..4 {
                r.m[c * 4 + row] =
                    self.m[row]      * b.m[c * 4] +
                    self.m[4 + row]  * b.m[c * 4 + 1] +
                    self.m[8 + row]  * b.m[c * 4 + 2] +
                    self.m[12 + row] * b.m[c * 4 + 3];
            }
        }
        r
    }

    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = target.sub(eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);

        let mut r = Self::identity();
        r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -s.dot(eye);
        r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -u.dot(eye);
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  f.dot(eye);
        r
    }

    /// Right-handed perspective mapping Z to `[0, 1]`.
    pub fn perspective(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let mut r = Self::default();
        r.m[0] = f / aspect;
        r.m[5] = f;
        r.m[10] = z_far / (z_near - z_far);
        r.m[11] = -1.0;
        r.m[14] = (z_near * z_far) / (z_near - z_far);
        r
    }
}
