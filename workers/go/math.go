package main

import "math"

// Vec3 is a flat 3D float32 vector.
type Vec3 struct {
	X, Y, Z float32
}

// Mat4 is a column-major 4x4 float32 matrix (m[col*4 + row]).
type Mat4 struct {
	M [16]float32
}

func minF32(a, b float32) float32 {
	if a < b {
		return a
	}
	return b
}

func maxF32(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}

func clampF32(v, lo, hi float32) float32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func saturateF32(v float32) float32 {
	if v < 0.0 {
		return 0.0
	}
	if v > 1.0 {
		return 1.0
	}
	return v
}

func lerpF32(a, b, t float32) float32 {
	return a + (b-a)*t
}

func minI32(a, b int32) int32 {
	if a < b {
		return a
	}
	return b
}

func maxI32(a, b int32) int32 {
	if a > b {
		return a
	}
	return b
}

func clampI32(v, lo, hi int32) int32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func absF32(x float32) float32 {
	return math.Float32frombits(math.Float32bits(x) & 0x7FFFFFFF)
}

func fastFloorI32(x float32) int32 {
	i := int32(x)
	if x < float32(i) {
		return i - 1
	}
	return i
}

// fastRsqrt computes 1.0 / sqrt(x) using hardware sqrtsd + divsd.
func fastRsqrt(x float32) float32 {
	return float32(1.0 / math.Sqrt(float64(x)))
}

// fastLog2 mirrors C++/Rust/C# branchless IEEE-754 float-bits log2 approximation (~0.01 max error).
func fastLog2(x float32) float32 {
	bits := math.Float32bits(x)
	expF := float32(int32((bits>>23)&0xFF) - 127)
	bits = (bits & 0x007FFFFF) | 0x3F800000
	m := math.Float32frombits(bits)
	return expF + (-0.34484843*m+2.02466578)*m - 1.67487759
}

func vec3Sub(a, b Vec3) Vec3 {
	return Vec3{a.X - b.X, a.Y - b.Y, a.Z - b.Z}
}

func vec3Dot(a, b Vec3) float32 {
	return a.X*b.X + a.Y*b.Y + a.Z*b.Z
}

func vec3Cross(a, b Vec3) Vec3 {
	return Vec3{
		a.Y*b.Z - a.Z*b.Y,
		a.Z*b.X - a.X*b.Z,
		a.X*b.Y - a.Y*b.X,
	}
}

func vec3Normalize(v Vec3) Vec3 {
	lenSq := vec3Dot(v, v)
	if lenSq <= 1e-12 {
		return Vec3{0.0, 1.0, 0.0}
	}
	inv := fastRsqrt(lenSq)
	return Vec3{v.X * inv, v.Y * inv, v.Z * inv}
}

func mat4Identity() Mat4 {
	var r Mat4
	r.M[0] = 1.0
	r.M[5] = 1.0
	r.M[10] = 1.0
	r.M[15] = 1.0
	return r
}

func mat4Mul(a, b Mat4) Mat4 {
	var r Mat4
	for c := 0; c < 4; c++ {
		c4 := c * 4
		b0 := b.M[c4+0]
		b1 := b.M[c4+1]
		b2 := b.M[c4+2]
		b3 := b.M[c4+3]
		for row := 0; row < 4; row++ {
			r.M[c4+row] =
				a.M[row]*b0 +
					a.M[4+row]*b1 +
					a.M[8+row]*b2 +
					a.M[12+row]*b3
		}
	}
	return r
}

func mat4LookAt(eye, target, up Vec3) Mat4 {
	f := vec3Normalize(vec3Sub(target, eye))
	s := vec3Normalize(vec3Cross(f, up))
	u := vec3Cross(s, f)

	r := mat4Identity()
	r.M[0] = s.X
	r.M[4] = s.Y
	r.M[8] = s.Z
	r.M[12] = -vec3Dot(s, eye)
	r.M[1] = u.X
	r.M[5] = u.Y
	r.M[9] = u.Z
	r.M[13] = -vec3Dot(u, eye)
	r.M[2] = -f.X
	r.M[6] = -f.Y
	r.M[10] = -f.Z
	r.M[14] = vec3Dot(f, eye)
	return r
}

// mat4Perspective builds a right-handed perspective matrix mapping Z to [0, 1].
func mat4Perspective(fovYRad, aspect, zNear, zFar float32) Mat4 {
	f := float32(1.0 / math.Tan(float64(fovYRad)*0.5))
	var r Mat4
	r.M[0] = f / aspect
	r.M[5] = f
	r.M[10] = zFar / (zNear - zFar)
	r.M[11] = -1.0
	r.M[14] = (zNear * zFar) / (zNear - zFar)
	return r
}
