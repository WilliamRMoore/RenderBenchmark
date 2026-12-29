//go:build goexperiment.simd && amd64

package main

import (
	"math/bits"
	"simd/archsimd"
)

func simd4Rsqrt(x archsimd.Float32x4) archsimd.Float32x4 {
	y := x.ReciprocalSqrt()
	half := archsimd.BroadcastFloat32x4(-0.5)
	t15 := archsimd.BroadcastFloat32x4(1.5)
	xyy := x.Mul(y.Mul(y))
	return y.Mul(half.MulAdd(xyy, t15))
}

func simd4Dot3(
	ax, ay, az archsimd.Float32x4,
	bx, by, bz archsimd.Float32x4,
) archsimd.Float32x4 {
	return ax.MulAdd(bx, ay.MulAdd(by, az.Mul(bz)))
}

func simd4NormalizeSafe(
	vx, vy, vz archsimd.Float32x4,
	zero, one, eps archsimd.Float32x4,
) (archsimd.Float32x4, archsimd.Float32x4, archsimd.Float32x4) {
	len2 := simd4Dot3(vx, vy, vz, vx, vy, vz)
	ok := len2.Greater(eps)
	inv := simd4Rsqrt(len2.Max(eps))
	return vx.Mul(inv).IfElse(ok, zero),
		vy.Mul(inv).IfElse(ok, one),
		vz.Mul(inv).IfElse(ok, zero)
}

/* -------------------------------------------------------------------------
 * Pass 1: 8-Wide AVX2 Clear
 * ------------------------------------------------------------------------- */
func (r *Renderer) clearBandImpl(bandIdx uint32) {
	w := int(r.Width)
	h := int(r.Height)
	yStart := int(bandIdx) * rbClearBandRows
	yEnd := yStart + rbClearBandRows
	if yEnd > h {
		yEnd = h
	}
	invH := r.curInvH
	depth := r.DepthBuf
	cr := r.ColorR
	cg := r.ColorG
	cb := r.ColorB

	vOne := archsimd.BroadcastFloat32x8(1.0)
	for y := yStart; y < yEnd; y++ {
		t := float32(y) * invH
		sr := lerpF32(0.06, 0.22, t)
		sg := lerpF32(0.09, 0.26, t)
		sb := lerpF32(0.16, 0.34, t)

		vSR := archsimd.BroadcastFloat32x8(sr)
		vSG := archsimd.BroadcastFloat32x8(sg)
		vSB := archsimd.BroadcastFloat32x8(sb)

		row := y * w
		x := 0
		for ; x+8 <= w; x += 8 {
			i := row + x
			vOne.Store(depth[i:])
			vSR.Store(cr[i:])
			vSG.Store(cg[i:])
			vSB.Store(cb[i:])
		}
		for ; x < w; x++ {
			i := row + x
			depth[i] = 1.0
			cr[i] = sr
			cg[i] = sg
			cb[i] = sb
		}
	}
}

/* -------------------------------------------------------------------------
 * Pass 2: 8-Wide AVX2 + FMA SoA Vertex Transform
 * ------------------------------------------------------------------------- */
func transformMeshVertsImpl(mesh *MeshSoA, vp Mat4, clipX, clipY, clipZ, clipW []float32) {
	m := vp.M
	vc := int(mesh.VertexCount)
	if vc == 0 {
		return
	}
	px := mesh.PosX[:vc]
	py := mesh.PosY[:vc]
	pz := mesh.PosZ[:vc]
	cx := clipX[:vc]
	cy := clipY[:vc]
	cz := clipZ[:vc]
	cw := clipW[:vc]

	m0 := archsimd.BroadcastFloat32x8(m[0])
	m4 := archsimd.BroadcastFloat32x8(m[4])
	m8 := archsimd.BroadcastFloat32x8(m[8])
	m12 := archsimd.BroadcastFloat32x8(m[12])
	m1 := archsimd.BroadcastFloat32x8(m[1])
	m5 := archsimd.BroadcastFloat32x8(m[5])
	m9 := archsimd.BroadcastFloat32x8(m[9])
	m13 := archsimd.BroadcastFloat32x8(m[13])
	m2 := archsimd.BroadcastFloat32x8(m[2])
	m6 := archsimd.BroadcastFloat32x8(m[6])
	m10 := archsimd.BroadcastFloat32x8(m[10])
	m14 := archsimd.BroadcastFloat32x8(m[14])
	m3 := archsimd.BroadcastFloat32x8(m[3])
	m7 := archsimd.BroadcastFloat32x8(m[7])
	m11 := archsimd.BroadcastFloat32x8(m[11])
	m15 := archsimd.BroadcastFloat32x8(m[15])

	i := 0
	for ; i+8 <= vc; i += 8 {
		vx := archsimd.LoadFloat32x8(px[i:])
		vy := archsimd.LoadFloat32x8(py[i:])
		vz := archsimd.LoadFloat32x8(pz[i:])

		m0.MulAdd(vx, m4.MulAdd(vy, m8.MulAdd(vz, m12))).Store(cx[i:])
		m1.MulAdd(vx, m5.MulAdd(vy, m9.MulAdd(vz, m13))).Store(cy[i:])
		m2.MulAdd(vx, m6.MulAdd(vy, m10.MulAdd(vz, m14))).Store(cz[i:])
		m3.MulAdd(vx, m7.MulAdd(vy, m11.MulAdd(vz, m15))).Store(cw[i:])
	}
	for ; i < vc; i++ {
		vx, vy, vz := px[i], py[i], pz[i]
		cx[i] = m[0]*vx + m[4]*vy + m[8]*vz + m[12]
		cy[i] = m[1]*vx + m[5]*vy + m[9]*vz + m[13]
		cz[i] = m[2]*vx + m[6]*vy + m[10]*vz + m[14]
		cw[i] = m[3]*vx + m[7]*vy + m[11]*vz + m[15]
	}
}

/* -------------------------------------------------------------------------
 * Pass 4-6: 4-Wide SSE + FMA 2x2 Quad Rasterizer (Albedo + NormalMap, <=4 lights)
 * ------------------------------------------------------------------------- */
func (r *Renderer) rasterizeTriImpl(
	tri *ScreenTri,
	mat *Material,
	hasAlbedo, hasNormal, alphaCut, hasEmiss bool,
	x0, y0, x1, y1 int32,
	rowB0, rowB1, step0X, step0Y, step1X, step1Y float32,
	useAniso bool,
) {
	if alphaCut && !hasAlbedo && mat.BaseColor[3] < 0.5 {
		return
	}
	sc := r.curScene
	var atex, ntex *Texture
	if hasAlbedo {
		atex = &sc.Textures[mat.AlbedoTex]
	}
	if hasNormal {
		ntex = &sc.Textures[mat.NormalTex]
	}
	depth := r.DepthBuf
	cr := r.ColorR
	cg := r.ColorG
	cb := r.ColorB
	fbW := int(r.Width)

	step0OffArr := [4]float32{0.0, step0X, step0Y, step0X + step0Y}
	step1OffArr := [4]float32{0.0, step1X, step1Y, step1X + step1Y}
	vStep0Off := archsimd.LoadFloat32x4Array(&step0OffArr)
	vStep1Off := archsimd.LoadFloat32x4Array(&step1OffArr)

	vZero := archsimd.BroadcastFloat32x4(0.0)
	vOne := archsimd.BroadcastFloat32x4(1.0)
	vSZ0 := archsimd.BroadcastFloat32x4(tri.SZ[0])
	vSZ1 := archsimd.BroadcastFloat32x4(tri.SZ[1])
	vSZ2 := archsimd.BroadcastFloat32x4(tri.SZ[2])

	baseR, baseG, baseB, baseA := mat.BaseColor[0], mat.BaseColor[1], mat.BaseColor[2], mat.BaseColor[3]
	lights := r.Lights[:r.LightCount]
	lightCount := len(lights)

	step0X2 := step0X * 2.0
	step1X2 := step1X * 2.0
	step0Y2 := step0Y * 2.0
	step1Y2 := step1Y * 2.0

	var qzArr, quArr, qvArr [4]float32
	var arArr, agArr, abArr [4]float32
	var tnxArr, tnyArr, tnzArr [4]float32
	var orArr, ogArr, obArr [4]float32
	var qpidx [4]int

	for qy := y0; qy <= y1; qy += 2 {
		b0Cur := rowB0
		b1Cur := rowB1
		var yMask uint8 = 0x3
		if qy+1 <= y1 {
			yMask = 0xF
		}

		for qx := x0; qx <= x1; qx += 2 {
			vb0 := archsimd.BroadcastFloat32x4(b0Cur).Add(vStep0Off)
			vb1 := archsimd.BroadcastFloat32x4(b1Cur).Add(vStep1Off)
			vb2 := vOne.Sub(vb0).Sub(vb1)

			vIn := vb0.GreaterEqual(vZero).And(vb1.GreaterEqual(vZero)).And(vb2.GreaterEqual(vZero))
			var xMask uint8 = 0x5
			if qx+1 <= x1 {
				xMask = 0xF
			}
			mask := vIn.ToBits() & xMask & yMask

			if mask != 0 {
				// True Early-Z before perspective divide & aniso setup
				vz := vb0.MulAdd(vSZ0, vb1.MulAdd(vSZ1, vb2.Mul(vSZ2)))
				vz.StoreArray(&qzArr)

				if (mask & 1) != 0 {
					pidx := int(qy)*fbW + int(qx)
					if qzArr[0] >= depth[pidx] || qzArr[0] < 0.0 || qzArr[0] > 1.0 {
						mask &^= 1
					} else {
						qpidx[0] = pidx
					}
				}
				if (mask & 2) != 0 {
					pidx := int(qy)*fbW + int(qx+1)
					if qzArr[1] >= depth[pidx] || qzArr[1] < 0.0 || qzArr[1] > 1.0 {
						mask &^= 2
					} else {
						qpidx[1] = pidx
					}
				}
				if (mask & 4) != 0 {
					pidx := int(qy+1)*fbW + int(qx)
					if qzArr[2] >= depth[pidx] || qzArr[2] < 0.0 || qzArr[2] > 1.0 {
						mask &^= 4
					} else {
						qpidx[2] = pidx
					}
				}
				if (mask & 8) != 0 {
					pidx := int(qy+1)*fbW + int(qx+1)
					if qzArr[3] >= depth[pidx] || qzArr[3] < 0.0 || qzArr[3] > 1.0 {
						mask &^= 8
					} else {
						qpidx[3] = pidx
					}
				}

				if mask != 0 {
					vEpsW := archsimd.BroadcastFloat32x4(1e-8)
					vEpsN := archsimd.BroadcastFloat32x4(1e-12)
					viw := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.InvW[0]),
						vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.InvW[1]),
							vb2.Mul(archsimd.BroadcastFloat32x4(tri.InvW[2]))))
					vValidW := viw.Greater(vEpsW)
					vw := vOne.Div(viw.Max(vEpsW)).IfElse(vValidW, vZero)

					var ap AnisoParams
					if hasAlbedo || hasNormal || hasEmiss {
						vu := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.Uow[0]),
							vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.Uow[1]),
								vb2.Mul(archsimd.BroadcastFloat32x4(tri.Uow[2])))).Mul(vw)
						vv := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.Vow[0]),
							vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.Vow[1]),
								vb2.Mul(archsimd.BroadcastFloat32x4(tri.Vow[2])))).Mul(vw)
						vu.StoreArray(&quArr)
						vv.StoreArray(&qvArr)

						if hasAlbedo {
							ap = computeAnisoParams(atex, quArr[1]-quArr[0], qvArr[1]-qvArr[0], quArr[2]-quArr[0], qvArr[2]-qvArr[0], useAniso)
						} else if hasNormal {
							ap = computeAnisoParams(ntex, quArr[1]-quArr[0], qvArr[1]-qvArr[0], quArr[2]-quArr[0], qvArr[2]-qvArr[0], useAniso)
						}
					}

					arArr[0], arArr[1], arArr[2], arArr[3] = baseR, baseR, baseR, baseR
					agArr[0], agArr[1], agArr[2], agArr[3] = baseG, baseG, baseG, baseG
					abArr[0], abArr[1], abArr[2], abArr[3] = baseB, baseB, baseB, baseB
					if hasAlbedo {
						for p := 0; p < 4; p++ {
							if (mask & (uint8(1) << p)) == 0 {
								continue
							}
							sr, sg, sb, sa := sampleTextureAniso(atex, ap, quArr[p], qvArr[p])
							if alphaCut && (baseA*sa) < 0.5 {
								mask &^= uint8(1) << p
								continue
							}
							arArr[p] *= sr
							agArr[p] *= sg
							abArr[p] *= sb
						}
					}
					if mask == 0 {
						b0Cur += step0X2
						b1Cur += step1X2
						continue
					}

					// Convert sRGB albedo to approximate linear (square) in 4-wide SSE
					vLR := archsimd.LoadFloat32x4Array(&arArr)
					vLR = vLR.Mul(vLR)
					vLG := archsimd.LoadFloat32x4Array(&agArr)
					vLG = vLG.Mul(vLG)
					vLB := archsimd.LoadFloat32x4Array(&abArr)
					vLB = vLB.Mul(vLB)

					// 4-wide world pos & normal (broadcast straight from L1d-hot tri)
					vWPX := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.WXow[0]),
						vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.WXow[1]),
							vb2.Mul(archsimd.BroadcastFloat32x4(tri.WXow[2])))).Mul(vw)
					vWPY := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.WYow[0]),
						vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.WYow[1]),
							vb2.Mul(archsimd.BroadcastFloat32x4(tri.WYow[2])))).Mul(vw)
					vWPZ := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.WZow[0]),
						vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.WZow[1]),
							vb2.Mul(archsimd.BroadcastFloat32x4(tri.WZow[2])))).Mul(vw)

					vNX := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.NXow[0]),
						vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.NXow[1]),
							vb2.Mul(archsimd.BroadcastFloat32x4(tri.NXow[2])))).Mul(vw)
					vNY := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.NYow[0]),
						vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.NYow[1]),
							vb2.Mul(archsimd.BroadcastFloat32x4(tri.NYow[2])))).Mul(vw)
					vNZ := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.NZow[0]),
						vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.NZow[1]),
							vb2.Mul(archsimd.BroadcastFloat32x4(tri.NZow[2])))).Mul(vw)
					vNX, vNY, vNZ = simd4NormalizeSafe(vNX, vNY, vNZ, vZero, vOne, vEpsN)

					if hasNormal {
						nmipIdx := ap.MipIdx
						if nmipIdx >= ntex.MipCount {
							nmipIdx = ntex.MipCount - 1
						}
						nmip := &ntex.Mips[nmipIdx]
						tnxArr[0], tnxArr[1], tnxArr[2], tnxArr[3] = 0.0, 0.0, 0.0, 0.0
						tnyArr[0], tnyArr[1], tnyArr[2], tnyArr[3] = 0.0, 0.0, 0.0, 0.0
						tnzArr[0], tnzArr[1], tnzArr[2], tnzArr[3] = 1.0, 1.0, 1.0, 1.0
						for p := 0; p < 4; p++ {
							if (mask & (uint8(1) << p)) == 0 {
								continue
							}
							nsr, nsg, nsb, _ := sampleMipBilinearGeneral(nmip, quArr[p], qvArr[p])
							tnxArr[p] = nsr*2.0 - 1.0
							tnyArr[p] = nsg*2.0 - 1.0
							tnzArr[p] = nsb*2.0 - 1.0
						}

						// 4-wide Gram-Schmidt TBN normal perturbation
						vTNX := archsimd.LoadFloat32x4Array(&tnxArr)
						vTNY := archsimd.LoadFloat32x4Array(&tnyArr)
						vTNZ := archsimd.LoadFloat32x4Array(&tnzArr)

						vTX := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.TXow[0]),
							vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.TXow[1]),
								vb2.Mul(archsimd.BroadcastFloat32x4(tri.TXow[2])))).Mul(vw)
						vTY := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.TYow[0]),
							vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.TYow[1]),
								vb2.Mul(archsimd.BroadcastFloat32x4(tri.TYow[2])))).Mul(vw)
						vTZ := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.TZow[0]),
							vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.TZow[1]),
								vb2.Mul(archsimd.BroadcastFloat32x4(tri.TZow[2])))).Mul(vw)
						vNegNdt := vZero.Sub(simd4Dot3(vNX, vNY, vNZ, vTX, vTY, vTZ))
						vTX = vNegNdt.MulAdd(vNX, vTX)
						vTY = vNegNdt.MulAdd(vNY, vTY)
						vTZ = vNegNdt.MulAdd(vNZ, vTZ)
						vTX, vTY, vTZ = simd4NormalizeSafe(vTX, vTY, vTZ, vZero, vOne, vEpsN)

						vTanW := archsimd.BroadcastFloat32x4(tri.TanW)
						vBX := vNY.Mul(vTZ).Sub(vNZ.Mul(vTY)).Mul(vTanW)
						vBY := vNZ.Mul(vTX).Sub(vNX.Mul(vTZ)).Mul(vTanW)
						vBZ := vNX.Mul(vTY).Sub(vNY.Mul(vTX)).Mul(vTanW)

						vPNX := vTX.MulAdd(vTNX, vBX.MulAdd(vTNY, vNX.Mul(vTNZ)))
						vPNY := vTY.MulAdd(vTNX, vBY.MulAdd(vTNY, vNY.Mul(vTNZ)))
						vPNZ := vTZ.MulAdd(vTNX, vBZ.MulAdd(vTNY, vNZ.Mul(vTNZ)))
						vNX, vNY, vNZ = simd4NormalizeSafe(vPNX, vPNY, vPNZ, vZero, vOne, vEpsN)
					}

					// Hemisphere ambient
					vHalf := archsimd.BroadcastFloat32x4(0.5)
					vHemi := vNY.MulAdd(vHalf, vHalf)
					vOutR := vLR.Mul(archsimd.BroadcastFloat32x4(0.14).MulAdd(vHemi, archsimd.BroadcastFloat32x4(0.10)))
					vOutG := vLG.Mul(archsimd.BroadcastFloat32x4(0.15).MulAdd(vHemi, archsimd.BroadcastFloat32x4(0.11)))
					vOutB := vLB.Mul(archsimd.BroadcastFloat32x4(0.16).MulAdd(vHemi, archsimd.BroadcastFloat32x4(0.14)))

					// View vector
					vVX, vVY, vVZ := simd4NormalizeSafe(
						archsimd.BroadcastFloat32x4(r.curCamPos.X).Sub(vWPX),
						archsimd.BroadcastFloat32x4(r.curCamPos.Y).Sub(vWPY),
						archsimd.BroadcastFloat32x4(r.curCamPos.Z).Sub(vWPZ),
						vZero, vOne, vEpsN)

					// 4-wide Blinn-Phong lighting loop
					vD2Off := archsimd.BroadcastFloat32x4(0.25)
					vSpecS := archsimd.BroadcastFloat32x4(0.22)
					for li := 0; li < lightCount; li++ {
						lgt := lights[li]
						var vLX, vLY, vLZ, vAtten archsimd.Float32x4
						if lgt.Type == rbLightDirectional {
							vLX = archsimd.BroadcastFloat32x4(lgt.PX)
							vLY = archsimd.BroadcastFloat32x4(lgt.PY)
							vLZ = archsimd.BroadcastFloat32x4(lgt.PZ)
							vAtten = archsimd.BroadcastFloat32x4(lgt.Intensity)
						} else {
							tlx := archsimd.BroadcastFloat32x4(lgt.PX).Sub(vWPX)
							tly := archsimd.BroadcastFloat32x4(lgt.PY).Sub(vWPY)
							tlz := archsimd.BroadcastFloat32x4(lgt.PZ).Sub(vWPZ)
							d2 := simd4Dot3(tlx, tly, tlz, tlx, tly, tlz).Add(vD2Off)
							inv := simd4Rsqrt(d2)
							vLX = tlx.Mul(inv)
							vLY = tly.Mul(inv)
							vLZ = tlz.Mul(inv)
							vAtten = archsimd.BroadcastFloat32x4(lgt.Intensity).Mul(inv.Mul(inv))
						}

						vNdl := simd4Dot3(vNX, vNY, vNZ, vLX, vLY, vLZ).Max(vZero)
						vLit := vNdl.Greater(vZero)
						if vLit.ToBits() != 0 {
							vHX, vHY, vHZ := simd4NormalizeSafe(vLX.Add(vVX), vLY.Add(vVY), vLZ.Add(vVZ), vZero, vOne, vEpsN)
							vNdh := simd4Dot3(vNX, vNY, vNZ, vHX, vHY, vHZ).Max(vZero)
							vSpec := vNdh.Mul(vNdh)
							vSpec = vSpec.Mul(vSpec)
							vSpec = vSpec.Mul(vSpec)
							vSpec = vSpec.Mul(vSpec)
							vSpec = vSpec.Mul(vSpec)
							vSpec = vSpec.Mul(vSpecS)

							vDiff := vNdl.Mul(vAtten)
							vSp := vSpec.Mul(vAtten).IfElse(vLit, vZero)

							vOutR = vLR.MulAdd(vDiff, vSp).MulAdd(archsimd.BroadcastFloat32x4(lgt.CR), vOutR)
							vOutG = vLG.MulAdd(vDiff, vSp).MulAdd(archsimd.BroadcastFloat32x4(lgt.CG), vOutG)
							vOutB = vLB.MulAdd(vDiff, vSp).MulAdd(archsimd.BroadcastFloat32x4(lgt.CB), vOutB)
						}
					}

					vOutR.StoreArray(&orArr)
					vOutG.StoreArray(&ogArr)
					vOutB.StoreArray(&obArr)

					for p := 0; p < 4; p++ {
						if (mask & (uint8(1) << p)) == 0 {
							continue
						}
						outR, outG, outB := orArr[p], ogArr[p], obArr[p]
						if hasEmiss {
							esr, esg, esb, _ := sampleMipBilinearGeneral(&sc.Textures[mat.EmissiveTex].Mips[0], quArr[p], qvArr[p])
							outR += esr * esr
							outG += esg * esg
							outB += esb * esb
						}
						pidx := qpidx[p]
						depth[pidx] = qzArr[p]
						cr[pidx] = outR
						cg[pidx] = outG
						cb[pidx] = outB
					}
				}
			}

			b0Cur += step0X2
			b1Cur += step1X2
		}
		rowB0 += step0Y2
		rowB1 += step1Y2
	}
}

func (r *Renderer) shadeVisQuadImpl(
	tri *ScreenTri, mat *Material, sc *Scene,
	qx, qy int32, mask uint32,
	useAniso, useNorm bool,
) {
	sx0, sy0 := tri.SX[0], tri.SY[0]
	sx1, sy1 := tri.SX[1], tri.SY[1]
	sx2, sy2 := tri.SX[2], tri.SY[2]
	invArea := tri.InvArea
	step0X := (sy1 - sy2) * invArea
	step0Y := (sx2 - sx1) * invArea
	step1X := (sy2 - sy0) * invArea
	step1Y := (sx0 - sx2) * invArea
	px0 := float32(qx) + 0.5
	py0 := float32(qy) + 0.5
	b00 := edgeFn(sx1, sy1, sx2, sy2, px0, py0) * invArea
	b10 := edgeFn(sx2, sy2, sx0, sy0, px0, py0) * invArea

	off0 := [4]float32{0, step0X, step0Y, step0X + step0Y}
	off1 := [4]float32{0, step1X, step1Y, step1X + step1Y}
	vZero := archsimd.BroadcastFloat32x4(0.0)
	vOne := archsimd.BroadcastFloat32x4(1.0)
	vEpsW := archsimd.BroadcastFloat32x4(1e-8)
	vEpsN := archsimd.BroadcastFloat32x4(1e-12)
	vb0 := archsimd.BroadcastFloat32x4(b00).Add(archsimd.LoadFloat32x4Array(&off0))
	vb1 := archsimd.BroadcastFloat32x4(b10).Add(archsimd.LoadFloat32x4Array(&off1))
	vb2 := vOne.Sub(vb0).Sub(vb1)

	viw := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.InvW[0]),
		vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.InvW[1]),
			vb2.Mul(archsimd.BroadcastFloat32x4(tri.InvW[2]))))
	vw := vOne.Div(viw.Max(vEpsW)).IfElse(viw.Greater(vEpsW), vZero)

	hasAlbedo := mat.AlbedoTex >= 0
	hasNormal := useNorm && mat.NormalTex >= 0
	hasEmiss := mat.EmissiveTex >= 0

	var quArr, qvArr [4]float32
	var ap AnisoParams
	if hasAlbedo || hasNormal || hasEmiss {
		vu := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.Uow[0]),
			vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.Uow[1]),
				vb2.Mul(archsimd.BroadcastFloat32x4(tri.Uow[2])))).Mul(vw)
		vv := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.Vow[0]),
			vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.Vow[1]),
				vb2.Mul(archsimd.BroadcastFloat32x4(tri.Vow[2])))).Mul(vw)
		vu.StoreArray(&quArr)
		vv.StoreArray(&qvArr)
		if hasAlbedo {
			ap = computeAnisoParams(&sc.Textures[mat.AlbedoTex], quArr[1]-quArr[0], qvArr[1]-qvArr[0], quArr[2]-quArr[0], qvArr[2]-qvArr[0], useAniso)
		} else if hasNormal {
			ap = computeAnisoParams(&sc.Textures[mat.NormalTex], quArr[1]-quArr[0], qvArr[1]-qvArr[0], quArr[2]-quArr[0], qvArr[2]-qvArr[0], useAniso)
		}
	}

	arArr := [4]float32{mat.BaseColor[0], mat.BaseColor[0], mat.BaseColor[0], mat.BaseColor[0]}
	agArr := [4]float32{mat.BaseColor[1], mat.BaseColor[1], mat.BaseColor[1], mat.BaseColor[1]}
	abArr := [4]float32{mat.BaseColor[2], mat.BaseColor[2], mat.BaseColor[2], mat.BaseColor[2]}
	if hasAlbedo {
		atex := &sc.Textures[mat.AlbedoTex]
		for p := 0; p < 4; p++ {
			if (mask & (1 << p)) == 0 {
				continue
			}
			sr, sg, sb, _ := sampleTextureAniso(atex, ap, quArr[p], qvArr[p])
			arArr[p] *= sr
			agArr[p] *= sg
			abArr[p] *= sb
		}
	}

	vLR := archsimd.LoadFloat32x4Array(&arArr)
	vLR = vLR.Mul(vLR)
	vLG := archsimd.LoadFloat32x4Array(&agArr)
	vLG = vLG.Mul(vLG)
	vLB := archsimd.LoadFloat32x4Array(&abArr)
	vLB = vLB.Mul(vLB)

	vWPX := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.WXow[0]),
		vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.WXow[1]),
			vb2.Mul(archsimd.BroadcastFloat32x4(tri.WXow[2])))).Mul(vw)
	vWPY := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.WYow[0]),
		vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.WYow[1]),
			vb2.Mul(archsimd.BroadcastFloat32x4(tri.WYow[2])))).Mul(vw)
	vWPZ := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.WZow[0]),
		vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.WZow[1]),
			vb2.Mul(archsimd.BroadcastFloat32x4(tri.WZow[2])))).Mul(vw)

	vNX := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.NXow[0]),
		vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.NXow[1]),
			vb2.Mul(archsimd.BroadcastFloat32x4(tri.NXow[2])))).Mul(vw)
	vNY := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.NYow[0]),
		vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.NYow[1]),
			vb2.Mul(archsimd.BroadcastFloat32x4(tri.NYow[2])))).Mul(vw)
	vNZ := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.NZow[0]),
		vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.NZow[1]),
			vb2.Mul(archsimd.BroadcastFloat32x4(tri.NZow[2])))).Mul(vw)
	vNX, vNY, vNZ = simd4NormalizeSafe(vNX, vNY, vNZ, vZero, vOne, vEpsN)

	if hasNormal {
		ntex := &sc.Textures[mat.NormalTex]
		nmipIdx := ap.MipIdx
		if nmipIdx >= ntex.MipCount {
			nmipIdx = ntex.MipCount - 1
		}
		nmip := &ntex.Mips[nmipIdx]
		var tnxArr, tnyArr [4]float32
		tnzArr := [4]float32{1, 1, 1, 1}
		for p := 0; p < 4; p++ {
			if (mask & (1 << p)) == 0 {
				continue
			}
			nsr, nsg, nsb, _ := sampleMipBilinearGeneral(nmip, quArr[p], qvArr[p])
			tnxArr[p] = nsr*2.0 - 1.0
			tnyArr[p] = nsg*2.0 - 1.0
			tnzArr[p] = nsb*2.0 - 1.0
		}
		vTNX := archsimd.LoadFloat32x4Array(&tnxArr)
		vTNY := archsimd.LoadFloat32x4Array(&tnyArr)
		vTNZ := archsimd.LoadFloat32x4Array(&tnzArr)
		vTX := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.TXow[0]),
			vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.TXow[1]),
				vb2.Mul(archsimd.BroadcastFloat32x4(tri.TXow[2])))).Mul(vw)
		vTY := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.TYow[0]),
			vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.TYow[1]),
				vb2.Mul(archsimd.BroadcastFloat32x4(tri.TYow[2])))).Mul(vw)
		vTZ := vb0.MulAdd(archsimd.BroadcastFloat32x4(tri.TZow[0]),
			vb1.MulAdd(archsimd.BroadcastFloat32x4(tri.TZow[1]),
				vb2.Mul(archsimd.BroadcastFloat32x4(tri.TZow[2])))).Mul(vw)
		vNegNdt := vZero.Sub(simd4Dot3(vNX, vNY, vNZ, vTX, vTY, vTZ))
		vTX = vNegNdt.MulAdd(vNX, vTX)
		vTY = vNegNdt.MulAdd(vNY, vTY)
		vTZ = vNegNdt.MulAdd(vNZ, vTZ)
		vTX, vTY, vTZ = simd4NormalizeSafe(vTX, vTY, vTZ, vZero, vOne, vEpsN)
		vTanW := archsimd.BroadcastFloat32x4(tri.TanW)
		vBX := vNY.Mul(vTZ).Sub(vNZ.Mul(vTY)).Mul(vTanW)
		vBY := vNZ.Mul(vTX).Sub(vNX.Mul(vTZ)).Mul(vTanW)
		vBZ := vNX.Mul(vTY).Sub(vNY.Mul(vTX)).Mul(vTanW)
		vPNX := vTX.MulAdd(vTNX, vBX.MulAdd(vTNY, vNX.Mul(vTNZ)))
		vPNY := vTY.MulAdd(vTNX, vBY.MulAdd(vTNY, vNY.Mul(vTNZ)))
		vPNZ := vTZ.MulAdd(vTNX, vBZ.MulAdd(vTNY, vNZ.Mul(vTNZ)))
		vNX, vNY, vNZ = simd4NormalizeSafe(vPNX, vPNY, vPNZ, vZero, vOne, vEpsN)
	}

	vHalf := archsimd.BroadcastFloat32x4(0.5)
	vHemi := vNY.MulAdd(vHalf, vHalf)
	vOutR := vLR.Mul(archsimd.BroadcastFloat32x4(0.14).MulAdd(vHemi, archsimd.BroadcastFloat32x4(0.10)))
	vOutG := vLG.Mul(archsimd.BroadcastFloat32x4(0.15).MulAdd(vHemi, archsimd.BroadcastFloat32x4(0.11)))
	vOutB := vLB.Mul(archsimd.BroadcastFloat32x4(0.16).MulAdd(vHemi, archsimd.BroadcastFloat32x4(0.14)))

	vVX, vVY, vVZ := simd4NormalizeSafe(
		archsimd.BroadcastFloat32x4(r.curCamPos.X).Sub(vWPX),
		archsimd.BroadcastFloat32x4(r.curCamPos.Y).Sub(vWPY),
		archsimd.BroadcastFloat32x4(r.curCamPos.Z).Sub(vWPZ),
		vZero, vOne, vEpsN)

	vD2Off := archsimd.BroadcastFloat32x4(0.25)
	vSpecS := archsimd.BroadcastFloat32x4(0.22)
	lights := r.Lights[:r.LightCount]
	for li := range lights {
		lgt := lights[li]
		var vLX, vLY, vLZ, vAtten archsimd.Float32x4
		if lgt.Type == rbLightDirectional {
			vLX = archsimd.BroadcastFloat32x4(lgt.PX)
			vLY = archsimd.BroadcastFloat32x4(lgt.PY)
			vLZ = archsimd.BroadcastFloat32x4(lgt.PZ)
			vAtten = archsimd.BroadcastFloat32x4(lgt.Intensity)
		} else {
			tlx := archsimd.BroadcastFloat32x4(lgt.PX).Sub(vWPX)
			tly := archsimd.BroadcastFloat32x4(lgt.PY).Sub(vWPY)
			tlz := archsimd.BroadcastFloat32x4(lgt.PZ).Sub(vWPZ)
			d2 := simd4Dot3(tlx, tly, tlz, tlx, tly, tlz).Add(vD2Off)
			inv := simd4Rsqrt(d2)
			vLX = tlx.Mul(inv)
			vLY = tly.Mul(inv)
			vLZ = tlz.Mul(inv)
			vAtten = archsimd.BroadcastFloat32x4(lgt.Intensity).Mul(inv.Mul(inv))
		}
		vNdl := simd4Dot3(vNX, vNY, vNZ, vLX, vLY, vLZ).Max(vZero)
		vLit := vNdl.Greater(vZero)
		if vLit.ToBits() != 0 {
			vHX, vHY, vHZ := simd4NormalizeSafe(vLX.Add(vVX), vLY.Add(vVY), vLZ.Add(vVZ), vZero, vOne, vEpsN)
			vNdh := simd4Dot3(vNX, vNY, vNZ, vHX, vHY, vHZ).Max(vZero)
			vSpec := vNdh.Mul(vNdh)
			vSpec = vSpec.Mul(vSpec)
			vSpec = vSpec.Mul(vSpec)
			vSpec = vSpec.Mul(vSpec)
			vSpec = vSpec.Mul(vSpec)
			vSpec = vSpec.Mul(vSpecS)
			vDiff := vNdl.Mul(vAtten)
			vSp := vSpec.Mul(vAtten).IfElse(vLit, vZero)
			vOutR = vLR.MulAdd(vDiff, vSp).MulAdd(archsimd.BroadcastFloat32x4(lgt.CR), vOutR)
			vOutG = vLG.MulAdd(vDiff, vSp).MulAdd(archsimd.BroadcastFloat32x4(lgt.CG), vOutG)
			vOutB = vLB.MulAdd(vDiff, vSp).MulAdd(archsimd.BroadcastFloat32x4(lgt.CB), vOutB)
		}
	}

	var orArr, ogArr, obArr [4]float32
	vOutR.StoreArray(&orArr)
	vOutG.StoreArray(&ogArr)
	vOutB.StoreArray(&obArr)

	w := int(r.Width)
	cr, cg, cb := r.ColorR, r.ColorG, r.ColorB
	for p := 0; p < 4; p++ {
		if (mask & (1 << p)) == 0 {
			continue
		}
		outR, outG, outB := orArr[p], ogArr[p], obArr[p]
		if hasEmiss {
			esr, esg, esb, _ := sampleMipBilinearGeneral(&sc.Textures[mat.EmissiveTex].Mips[0], quArr[p], qvArr[p])
			outR += esr * esr
			outG += esg * esg
			outB += esb * esb
		}
		pidx := (int(qy)+(p>>1))*w + (int(qx) + (p & 1))
		cr[pidx] = outR
		cg[pidx] = outG
		cb[pidx] = outB
	}
}

/* -------------------------------------------------------------------------
 * Pass 7: 8-Wide AVX2 FXAA + Vectorized Sqrt Gamma
 * ------------------------------------------------------------------------- */
func computeLumaRowAVX2(row, w int, cr, cg, cb, dst []float32) {
	vLR := archsimd.BroadcastFloat32x8(0.299)
	vLG := archsimd.BroadcastFloat32x8(0.587)
	vLB := archsimd.BroadcastFloat32x8(0.114)
	rRow := cr[row : row+w]
	gRow := cg[row : row+w]
	bRow := cb[row : row+w]
	dRow := dst[:w]

	x := 0
	for ; x+8 <= w; x += 8 {
		vr := archsimd.LoadFloat32x8(rRow[x:])
		vg := archsimd.LoadFloat32x8(gRow[x:])
		vb := archsimd.LoadFloat32x8(bRow[x:])
		vLR.MulAdd(vr, vLG.MulAdd(vg, vLB.Mul(vb))).Store(dRow[x:])
	}
	for ; x < w; x++ {
		dRow[x] = 0.299*rRow[x] + 0.587*gRow[x] + 0.114*bRow[x]
	}
}

func storeGamma8RGBA(out []uint32, fr, fg, fb archsimd.Float32x8) {
	vZero := archsimd.BroadcastFloat32x8(0.0)
	vOne := archsimd.BroadcastFloat32x8(1.0)
	v255 := archsimd.BroadcastFloat32x8(255.0)
	vHalf := archsimd.BroadcastFloat32x8(0.5)
	vAlpha := archsimd.BroadcastUint32x8(0xFF000000)

	sr := fr.Max(vZero).Min(vOne).Sqrt().MulAdd(v255, vHalf).ConvertToInt32().AsUint32x8()
	sg := fg.Max(vZero).Min(vOne).Sqrt().MulAdd(v255, vHalf).ConvertToInt32().ShiftAllLeft(8).AsUint32x8()
	sb := fb.Max(vZero).Min(vOne).Sqrt().MulAdd(v255, vHalf).ConvertToInt32().ShiftAllLeft(16).AsUint32x8()

	sr.Or(sg).Or(sb).Or(vAlpha).Store(out)
}

func (r *Renderer) fxaaBandImpl(bandIdx uint32) {
	w := int(r.Width)
	h := int(r.Height)
	stridePx := int(r.StridePx)
	yStart := int(bandIdx) * rbFXAABandRows
	yEnd := yStart + rbFXAABandRows
	if yEnd > h {
		yEnd = h
	}
	if yStart >= yEnd {
		return
	}

	cr := r.ColorR
	cg := r.ColorG
	cb := r.ColorB
	dst := r.curDstU32

	if !r.curFXAA {
		for y := yStart; y < yEnd; y++ {
			row := y * w
			outOff := y * stridePx
			rRow := cr[row : row+w]
			gRow := cg[row : row+w]
			bRow := cb[row : row+w]
			outRow := dst[outOff : outOff+w]
			x := 0
			for ; x+8 <= w; x += 8 {
				storeGamma8RGBA(outRow[x:], archsimd.LoadFloat32x8(rRow[x:]), archsimd.LoadFloat32x8(gRow[x:]), archsimd.LoadFloat32x8(bRow[x:]))
			}
			for ; x < w; x++ {
				outRow[x] = r.packGammaRGBA(rRow[x], gRow[x], bRow[x])
			}
		}
		return
	}

	base := int(bandIdx) * w * 3
	lPrev := r.LumaScratch[base : base+w]
	lCurr := r.LumaScratch[base+w : base+w*2]
	lNext := r.LumaScratch[base+w*2 : base+w*3]

	if yStart > 0 {
		computeLumaRowAVX2((yStart-1)*w, w, cr, cg, cb, lPrev)
	}
	computeLumaRowAVX2(yStart*w, w, cr, cg, cb, lCurr)
	if yStart+1 < h {
		computeLumaRowAVX2((yStart+1)*w, w, cr, cg, cb, lNext)
	}

	vEdgeAbs := archsimd.BroadcastFloat32x8(0.0312)
	vEdgeRel := archsimd.BroadcastFloat32x8(0.125)
	fwM1 := int32(w - 1)
	fhM1 := int32(h - 1)

	var frArr, fgArr, fbArr [8]float32
	var lnwArr, lneArr, lswArr, lseArr, lminArr, lmaxArr [8]float32

	for y := yStart; y < yEnd; y++ {
		row := y * w
		outOff := y * stridePx
		rRow := cr[row : row+w]
		gRow := cg[row : row+w]
		bRow := cb[row : row+w]
		outRow := dst[outOff : outOff+w]

		if y == 0 || y+1 >= h {
			x := 0
			for ; x+8 <= w; x += 8 {
				storeGamma8RGBA(outRow[x:], archsimd.LoadFloat32x8(rRow[x:]), archsimd.LoadFloat32x8(gRow[x:]), archsimd.LoadFloat32x8(bRow[x:]))
			}
			for ; x < w; x++ {
				outRow[x] = r.packGammaRGBA(rRow[x], gRow[x], bRow[x])
			}
		} else {
			outRow[0] = r.packGammaRGBA(rRow[0], gRow[0], bRow[0])
			fy := float32(y)

			x := 1
			for ; x+8 < w; x += 8 {
				vLC := archsimd.LoadFloat32x8(lCurr[x:])
				vLNW := archsimd.LoadFloat32x8(lPrev[x-1:])
				vLNE := archsimd.LoadFloat32x8(lPrev[x+1:])
				vLSW := archsimd.LoadFloat32x8(lNext[x-1:])
				vLSE := archsimd.LoadFloat32x8(lNext[x+1:])

				vLMin := vLC.Min(vLNW.Min(vLNE).Min(vLSW.Min(vLSE)))
				vLMax := vLC.Max(vLNW.Max(vLNE).Max(vLSW.Max(vLSE)))
				vRange := vLMax.Sub(vLMin)
				vThresh := vEdgeAbs.Max(vLMax.Mul(vEdgeRel))
				edgeMask := vRange.Greater(vThresh).ToBits()

				vRC := archsimd.LoadFloat32x8(rRow[x:])
				vGC := archsimd.LoadFloat32x8(gRow[x:])
				vBC := archsimd.LoadFloat32x8(bRow[x:])

				if edgeMask == 0 {
					storeGamma8RGBA(outRow[x:], vRC, vGC, vBC)
				} else {
					vRC.StoreArray(&frArr)
					vGC.StoreArray(&fgArr)
					vBC.StoreArray(&fbArr)
					vLNW.StoreArray(&lnwArr)
					vLNE.StoreArray(&lneArr)
					vLSW.StoreArray(&lswArr)
					vLSE.StoreArray(&lseArr)
					vLMin.StoreArray(&lminArr)
					vLMax.StoreArray(&lmaxArr)

					for edgeMask != 0 {
						i := bits.TrailingZeros8(edgeMask)
						edgeMask &= edgeMask - 1
						lnw, lne, lsw, lse := lnwArr[i], lneArr[i], lswArr[i], lseArr[i]
						lMin, lMax := lminArr[i], lmaxArr[i]

						dirX := -((lnw + lne) - (lsw + lse))
						dirY := (lnw + lsw) - (lne + lse)
						reduce := maxF32((lnw+lne+lsw+lse)*0.03125, 1.0/128.0)
						invMin := 1.0 / (minF32(absF32(dirX), absF32(dirY)) + reduce)
						dirX = clampF32(dirX*invMin, -4.0, 4.0)
						dirY = clampF32(dirY*invMin, -4.0, 4.0)

						fx := float32(x + i)
						sx1 := clampI32(int32(fx+dirX*(1.0/3.0-0.5)+0.5), 0, fwM1)
						sy1 := clampI32(int32(fy+dirY*(1.0/3.0-0.5)+0.5), 0, fhM1)
						sx2 := clampI32(int32(fx+dirX*(2.0/3.0-0.5)+0.5), 0, fwM1)
						sy2 := clampI32(int32(fy+dirY*(2.0/3.0-0.5)+0.5), 0, fhM1)

						i1 := int(sy1)*w + int(sx1)
						i2 := int(sy2)*w + int(sx2)
						ar := 0.5 * (cr[i1] + cr[i2])
						ag := 0.5 * (cg[i1] + cg[i2])
						ab := 0.5 * (cb[i1] + cb[i2])
						la := rgbLuma(ar, ag, ab)
						if la >= lMin && la <= lMax {
							frArr[i], fgArr[i], fbArr[i] = ar, ag, ab
						}
					}

					storeGamma8RGBA(outRow[x:], archsimd.LoadFloat32x8Array(&frArr), archsimd.LoadFloat32x8Array(&fgArr), archsimd.LoadFloat32x8Array(&fbArr))
				}
			}

			for ; x+1 < w; x++ {
				rc, gc, bc := rRow[x], gRow[x], bRow[x]
				lc := lCurr[x]
				lnw, lne := lPrev[x-1], lPrev[x+1]
				lsw, lse := lNext[x-1], lNext[x+1]
				lMin := minF32(lc, minF32(minF32(lnw, lne), minF32(lsw, lse)))
				lMax := maxF32(lc, maxF32(maxF32(lnw, lne), maxF32(lsw, lse)))
				fr, fg, fb := rc, gc, bc
				if lMax-lMin > maxF32(0.0312, lMax*0.125) {
					dirX := -((lnw + lne) - (lsw + lse))
					dirY := (lnw + lsw) - (lne + lse)
					reduce := maxF32((lnw+lne+lsw+lse)*0.03125, 1.0/128.0)
					invMin := 1.0 / (minF32(absF32(dirX), absF32(dirY)) + reduce)
					dirX = clampF32(dirX*invMin, -4.0, 4.0)
					dirY = clampF32(dirY*invMin, -4.0, 4.0)
					fx := float32(x)
					sx1 := clampI32(int32(fx+dirX*(1.0/3.0-0.5)+0.5), 0, fwM1)
					sy1 := clampI32(int32(fy+dirY*(1.0/3.0-0.5)+0.5), 0, fhM1)
					sx2 := clampI32(int32(fx+dirX*(2.0/3.0-0.5)+0.5), 0, fwM1)
					sy2 := clampI32(int32(fy+dirY*(2.0/3.0-0.5)+0.5), 0, fhM1)
					i1 := int(sy1)*w + int(sx1)
					i2 := int(sy2)*w + int(sx2)
					ar := 0.5 * (cr[i1] + cr[i2])
					ag := 0.5 * (cg[i1] + cg[i2])
					ab := 0.5 * (cb[i1] + cb[i2])
					la := rgbLuma(ar, ag, ab)
					if la >= lMin && la <= lMax {
						fr, fg, fb = ar, ag, ab
					}
				}
				outRow[x] = r.packGammaRGBA(fr, fg, fb)
			}
			outRow[w-1] = r.packGammaRGBA(rRow[w-1], gRow[w-1], bRow[w-1])
		}

		if y+1 < yEnd {
			lPrev, lCurr, lNext = lCurr, lNext, lPrev
			if y+2 < h {
				computeLumaRowAVX2((y+2)*w, w, cr, cg, cb, lNext)
			}
		}
	}
}
