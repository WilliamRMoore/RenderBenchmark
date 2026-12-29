package main

import (
	"fmt"
	"math"
	"time"
)

const (
	rbTileSize      = 32
	rbBinBlockTris  = 61
	rbClearBandRows = 16
	rbFXAABandRows  = 16
	rbGammaLUTSize  = 4096
	rbInv255Fixed16 = float32(1.0 / (255.0 * 65536.0))
)

// RenderStats reports per-pass monotonic nanosecond timings and frame counters.
type RenderStats struct {
	ClearNS        uint64
	GeomNS         uint64
	RasterNS       uint64
	FXAANS         uint64
	TotalNS        uint64
	ArenaPeakBytes uint64
	TrisSubmitted  uint32
	TrisSurviving  uint32
}

// ScreenTri is a flat POD struct (zero pointers -> zero GC scanning).
type ScreenTri struct {
	SX, SY, SZ, InvW    [3]float32
	Uow, Vow            [3]float32
	WXow, WYow, WZow    [3]float32
	NXow, NYow, NZow    [3]float32
	TXow, TYow, TZow    [3]float32
	TanW                float32
	MinX, MaxX          int32
	MinY, MaxY          int32
	InvArea             float32
	MaterialIndex       uint32
}

// TileBinNode is a flat POD linked node using integer indices (-1 sentinel) — zero GC pointers!
type TileBinNode struct {
	Count   int32
	Indices [rbBinBlockTris]uint32
	Next    int32
}

// TileBin holds head/tail indices into a chunk's Nodes slice (-1 when empty).
type TileBin struct {
	Head int32
	Tail int32
}

// GeomBinChunk owns private per-thread geometry and tile bin pools (lock-free, O(1) reset).
type GeomBinChunk struct {
	Tris      []ScreenTri
	TriCount  uint32
	Submitted uint32
	Bins      []TileBin
	Nodes     []TileBinNode
	NodeCount int32
}

// ClipVert is a temporary stack-allocated vertex used only for near-plane clipping.
type ClipVert struct {
	CX, CY, CZ, CW float32
	WX, WY, WZ     float32
	NX, NY, NZ     float32
	TX, TY, TZ, TW float32
	U, V           float32
}

// AnisoParams holds hoisted per-quad anisotropic sampling parameters.
type AnisoParams struct {
	MipIdx    uint32
	Taps      int32
	InvTaps   float32
	StepU     float32
	StepV     float32
	StartOffU float32
	StartOffV float32
}

// PreparedLight holds pre-normalized directional light vectors hoisted once per frame.
type PreparedLight struct {
	Type       uint32
	PX, PY, PZ float32
	CR, CG, CB float32
	Intensity  float32
}

// Renderer owns all preallocated SoA render targets, scratch pools, and bound job closures.
// Zero heap allocations occur inside RenderFrame().
type Renderer struct {
	Width     uint32
	Height    uint32
	StridePx  uint32
	TilesX    uint32
	TilesY    uint32
	TileCount uint32

	// Persistent SoA render targets (flat, pointer-free)
	DepthBuf []float32
	ColorR   []float32
	ColorG   []float32
	ColorB   []float32

	// Scratch vertex transform buffers (all meshes concatenated)
	MeshVoff []uint32
	ClipX    []float32
	ClipY    []float32
	ClipZ    []float32
	ClipW    []float32

	// Per-frame chunks (one per thread)
	Chunks     []GeomBinChunk
	ChunkCount uint32

	// Prepared lights
	Lights     []PreparedLight
	LightCount uint32

	// FXAA 3-row rolling luma buffer per band (L1d-resident) + 4 KB gamma LUT
	LumaScratch []float32
	GammaLUT    [rbGammaLUTSize]uint8

	// Active frame parameters read by pre-bound job closures (zero closure allocs!)
	curScene     *Scene
	curDstU32    []uint32
	curCamPos    Vec3
	curPassFlags uint32
	curZNear     float32
	curInvH      float32
	curFXAA      bool
	clearBands   uint32
	fxaaBands    uint32

	// Pre-bound job closures so ParallelFor allocates 0 bytes per frame
	clearJobFn   ThreadJobFn
	geomBinJobFn ThreadJobFn
	rasterJobFn  ThreadJobFn
	fxaaJobFn    ThreadJobFn
}

func newRenderer(sc *Scene, width, height, stride, threadCount uint32) *Renderer {
	if threadCount == 0 {
		threadCount = 1
	}
	tilesX := (width + rbTileSize - 1) / rbTileSize
	tilesY := (height + rbTileSize - 1) / rbTileSize
	tileCount := tilesX * tilesY
	pxCount := int(width) * int(height)

	meshVoff := make([]uint32, len(sc.Meshes))
	var totalVerts uint32
	for i := range sc.Meshes {
		meshVoff[i] = totalVerts
		totalVerts += (sc.Meshes[i].VertexCount + 7) &^ 7
	}

	maxTris := (sc.TotalIndexCount/3)*2 + 1024
	baseTriCap := (maxTris+threadCount-1)/threadCount + 256
	baseNodeCap := (baseTriCap*4)/rbBinBlockTris + tileCount*2 + 64

	chunks := make([]GeomBinChunk, threadCount)
	for i := range chunks {
		chunks[i] = GeomBinChunk{
			Tris:  make([]ScreenTri, baseTriCap),
			Bins:  make([]TileBin, tileCount),
			Nodes: make([]TileBinNode, baseNodeCap),
		}
	}

	clearBands := (height + rbClearBandRows - 1) / rbClearBandRows
	fxaaBands := (height + rbFXAABandRows - 1) / rbFXAABandRows

	var invH float32
	if height > 1 {
		invH = 1.0 / float32(height-1)
	}

	r := &Renderer{
		Width:       width,
		Height:      height,
		StridePx:    stride >> 2,
		TilesX:      tilesX,
		TilesY:      tilesY,
		TileCount:   tileCount,
		DepthBuf:    make([]float32, pxCount),
		ColorR:      make([]float32, pxCount),
		ColorG:      make([]float32, pxCount),
		ColorB:      make([]float32, pxCount),
		MeshVoff:    meshVoff,
		ClipX:       make([]float32, totalVerts),
		ClipY:       make([]float32, totalVerts),
		ClipZ:       make([]float32, totalVerts),
		ClipW:       make([]float32, totalVerts),
		Chunks:      chunks,
		ChunkCount:  threadCount,
		Lights:      make([]PreparedLight, len(sc.Lights)),
		LumaScratch: make([]float32, int(fxaaBands)*int(width)*3),
		curInvH:     invH,
		clearBands:  clearBands,
		fxaaBands:   fxaaBands,
	}

	// Build 4 KB fast gamma (~2.0) LUT: index = saturate(v) * (N-1)
	for i := 0; i < rbGammaLUTSize; i++ {
		v := float64(i) / float64(rbGammaLUTSize-1)
		g := int32(math.Sqrt(v)*255.0 + 0.5)
		if g > 255 {
			g = 255
		}
		r.GammaLUT[i] = uint8(g)
	}

	// Bind job methods once at startup
	r.clearJobFn = r.clearBandImpl
	r.geomBinJobFn = r.geomBinChunkJob
	r.rasterJobFn = r.rasterizeTileJob
	r.fxaaJobFn = r.fxaaBandImpl

	fmt.Printf("Go Renderer init: %dx%d (%dx%d tiles of %d px), %d thread chunks\n",
		width, height, tilesX, tilesY, rbTileSize, threadCount)
	return r
}

func (r *Renderer) gammaByte(v float32) uint32 {
	if v <= 0.0 {
		return 0
	}
	if v >= 1.0 {
		return 255
	}
	idx := int(v * float32(rbGammaLUTSize-1))
	return uint32(r.GammaLUT[idx])
}

func (r *Renderer) packGammaRGBA(fr, fg, fb float32) uint32 {
	return r.gammaByte(fr) | (r.gammaByte(fg) << 8) | (r.gammaByte(fb) << 16) | 0xFF000000
}

/* -------------------------------------------------------------------------
 * Pass 1: Parallel Clear (16-row bands, sky gradient + depth = 1.0)
 * ------------------------------------------------------------------------- */
func (r *Renderer) clearBandScalar(bandIdx uint32) {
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

	for y := yStart; y < yEnd; y++ {
		t := float32(y) * invH
		sr := lerpF32(0.06, 0.22, t)
		sg := lerpF32(0.09, 0.26, t)
		sb := lerpF32(0.16, 0.34, t)

		row := y * w
		dRow := depth[row : row+w]
		rRow := cr[row : row+w]
		gRow := cg[row : row+w]
		bRow := cb[row : row+w]
		for x := 0; x < w; x++ {
			dRow[x] = 1.0
			rRow[x] = sr
			gRow[x] = sg
			bRow[x] = sb
		}
	}
}

/* -------------------------------------------------------------------------
 * Pass 2 & 3: SoA Vertex Transform + Lock-Free Fused Geometry & Tile Binning
 * ------------------------------------------------------------------------- */
func lerpClipVert(a, b ClipVert, t float32) ClipVert {
	return ClipVert{
		CX: lerpF32(a.CX, b.CX, t),
		CY: lerpF32(a.CY, b.CY, t),
		CZ: lerpF32(a.CZ, b.CZ, t),
		CW: lerpF32(a.CW, b.CW, t),
		WX: lerpF32(a.WX, b.WX, t),
		WY: lerpF32(a.WY, b.WY, t),
		WZ: lerpF32(a.WZ, b.WZ, t),
		NX: lerpF32(a.NX, b.NX, t),
		NY: lerpF32(a.NY, b.NY, t),
		NZ: lerpF32(a.NZ, b.NZ, t),
		TX: lerpF32(a.TX, b.TX, t),
		TY: lerpF32(a.TY, b.TY, t),
		TZ: lerpF32(a.TZ, b.TZ, t),
		TW: a.TW,
		U:  lerpF32(a.U, b.U, t),
		V:  lerpF32(a.V, b.V, t),
	}
}

func clipTriNearPlane(inV [3]ClipVert, zNear float32, outV *[4]ClipVert) int {
	outCount := 0
	for i := 0; i < 3; i++ {
		cur := inV[i]
		prev := inV[(i+2)%3]
		curIn := cur.CW >= zNear && cur.CZ >= 0.0
		prevIn := prev.CW >= zNear && prev.CZ >= 0.0

		if curIn != prevIn {
			dPrev := prev.CW - zNear
			dCur := cur.CW - zNear
			denom := dPrev - dCur
			var t float32
			if absF32(denom) > 1e-6 {
				t = saturateF32(dPrev / denom)
			}
			if outCount < 4 {
				outV[outCount] = lerpClipVert(prev, cur, t)
				outCount++
			}
		}
		if curIn && outCount < 4 {
			outV[outCount] = cur
			outCount++
		}
	}
	return outCount
}

func setupScreenTriFromClip(out *ScreenTri, v0, v1, v2 ClipVert, w, h uint32, matIdx uint32, doubleSided bool) bool {
	fw := float32(w)
	fh := float32(h)

	iw0 := 1.0 / v0.CW
	iw1 := 1.0 / v1.CW
	iw2 := 1.0 / v2.CW

	sx0 := (v0.CX*iw0*0.5 + 0.5) * fw
	sy0 := (1.0 - (v0.CY*iw0*0.5 + 0.5)) * fh
	sx1 := (v1.CX*iw1*0.5 + 0.5) * fw
	sy1 := (1.0 - (v1.CY*iw1*0.5 + 0.5)) * fh
	sx2 := (v2.CX*iw2*0.5 + 0.5) * fw
	sy2 := (1.0 - (v2.CY*iw2*0.5 + 0.5)) * fh

	area2 := (sx1-sx0)*(sy2-sy0) - (sy1-sy0)*(sx2-sx0)
	if !doubleSided && area2 >= 0.0 {
		return false
	}
	if absF32(area2) < 1e-4 {
		return false
	}

	fminX := minF32(sx0, minF32(sx1, sx2))
	fmaxX := maxF32(sx0, maxF32(sx1, sx2))
	fminY := minF32(sy0, minF32(sy1, sy2))
	fmaxY := maxF32(sy0, maxF32(sy1, sy2))
	if fmaxX < 0.0 || fminX >= fw || fmaxY < 0.0 || fminY >= fh {
		return false
	}

	minX := maxI32(0, fastFloorI32(fminX)&^1)
	minY := maxI32(0, fastFloorI32(fminY)&^1)
	maxX := minI32(int32(w)-1, fastFloorI32(fmaxX+1.0))
	maxY := minI32(int32(h)-1, fastFloorI32(fmaxY+1.0))
	if minX > maxX || minY > maxY {
		return false
	}

	out.InvArea = 1.0 / area2
	out.MaterialIndex = matIdx
	out.MinX = minX
	out.MaxX = maxX
	out.MinY = minY
	out.MaxY = maxY
	out.TanW = v0.TW

	out.SX = [3]float32{sx0, sx1, sx2}
	out.SY = [3]float32{sy0, sy1, sy2}
	out.SZ = [3]float32{v0.CZ * iw0, v1.CZ * iw1, v2.CZ * iw2}
	out.InvW = [3]float32{iw0, iw1, iw2}

	out.Uow = [3]float32{v0.U * iw0, v1.U * iw1, v2.U * iw2}
	out.Vow = [3]float32{v0.V * iw0, v1.V * iw1, v2.V * iw2}

	out.WXow = [3]float32{v0.WX * iw0, v1.WX * iw1, v2.WX * iw2}
	out.WYow = [3]float32{v0.WY * iw0, v1.WY * iw1, v2.WY * iw2}
	out.WZow = [3]float32{v0.WZ * iw0, v1.WZ * iw1, v2.WZ * iw2}

	out.NXow = [3]float32{v0.NX * iw0, v1.NX * iw1, v2.NX * iw2}
	out.NYow = [3]float32{v0.NY * iw0, v1.NY * iw1, v2.NY * iw2}
	out.NZow = [3]float32{v0.NZ * iw0, v1.NZ * iw1, v2.NZ * iw2}

	out.TXow = [3]float32{v0.TX * iw0, v1.TX * iw1, v2.TX * iw2}
	out.TYow = [3]float32{v0.TY * iw0, v1.TY * iw1, v2.TY * iw2}
	out.TZow = [3]float32{v0.TZ * iw0, v1.TZ * iw1, v2.TZ * iw2}
	return true
}

func (c *GeomBinChunk) pushTileTri(tilesX, tilesY uint32, t *ScreenTri, triIdx uint32) {
	maxTX := int32(tilesX) - 1
	maxTY := int32(tilesY) - 1
	tx0 := clampI32(t.MinX/rbTileSize, 0, maxTX)
	tx1 := clampI32(t.MaxX/rbTileSize, 0, maxTX)
	ty0 := clampI32(t.MinY/rbTileSize, 0, maxTY)
	ty1 := clampI32(t.MaxY/rbTileSize, 0, maxTY)

	for ty := ty0; ty <= ty1; ty++ {
		rowOff := ty * int32(tilesX)
		for tx := tx0; tx <= tx1; tx++ {
			bin := &c.Bins[rowOff+tx]
			tail := bin.Tail
			if tail < 0 || c.Nodes[tail].Count >= rbBinBlockTris {
				if int(c.NodeCount) >= len(c.Nodes) {
					continue
				}
				ni := c.NodeCount
				c.NodeCount++
				c.Nodes[ni].Count = 0
				c.Nodes[ni].Next = -1
				if bin.Head < 0 {
					bin.Head = ni
				} else {
					c.Nodes[tail].Next = ni
				}
				bin.Tail = ni
				tail = ni
			}
			node := &c.Nodes[tail]
			node.Indices[node.Count] = triIdx
			node.Count++
		}
	}
}

func transformMeshVertsScalar(mesh *MeshSoA, vp Mat4, clipX, clipY, clipZ, clipW []float32) {
	m := vp.M
	m0, m4, m8, m12 := m[0], m[4], m[8], m[12]
	m1, m5, m9, m13 := m[1], m[5], m[9], m[13]
	m2, m6, m10, m14 := m[2], m[6], m[10], m[14]
	m3, m7, m11, m15 := m[3], m[7], m[11], m[15]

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

	for i := 0; i < vc; i++ {
		vx := px[i]
		vy := py[i]
		vz := pz[i]
		cx[i] = m0*vx + m4*vy + m8*vz + m12
		cy[i] = m1*vx + m5*vy + m9*vz + m13
		cz[i] = m2*vx + m6*vy + m10*vz + m14
		cw[i] = m3*vx + m7*vy + m11*vz + m15
	}
}

func (r *Renderer) geomBinChunkJob(chunkIdx uint32) {
	sc := r.curScene
	chunk := &r.Chunks[chunkIdx]
	bins := chunk.Bins
	for i := range bins {
		bins[i].Head = -1
		bins[i].Tail = -1
	}
	chunk.TriCount = 0
	chunk.NodeCount = 0
	chunk.Submitted = 0

	zNear := r.curZNear
	w := r.Width
	h := r.Height
	fw := float32(w)
	fh := float32(h)
	tilesX := r.TilesX
	tilesY := r.TilesY
	triCap := uint32(len(chunk.Tris))
	chunkCount := uint64(r.ChunkCount)

	var submitted uint32
	for mi := range sc.Meshes {
		mesh := &sc.Meshes[mi]
		mat := &sc.Materials[mesh.MaterialIndex]
		doubleSided := (mat.Flags & rbMatDoubleSided) != 0

		totalTris := uint64(mesh.IndexCount / 3)
		triStart := uint32((totalTris * uint64(chunkIdx)) / chunkCount)
		triEnd := uint32((totalTris * uint64(chunkIdx+1)) / chunkCount)
		if triStart >= triEnd {
			continue
		}

		voff := r.MeshVoff[mi]
		clipX := r.ClipX[voff:]
		clipY := r.ClipY[voff:]
		clipZ := r.ClipZ[voff:]
		clipW := r.ClipW[voff:]
		idx := mesh.Indices

		for t := triStart; t < triEnd; t++ {
			submitted++
			ii := t * 3
			i0 := idx[ii]
			i1 := idx[ii+1]
			i2 := idx[ii+2]

			w0, w1, w2 := clipW[i0], clipW[i1], clipW[i2]
			z0, z1, z2 := clipZ[i0], clipZ[i1], clipZ[i2]

			in0 := w0 >= zNear && z0 >= 0.0
			in1 := w1 >= zNear && z1 >= 0.0
			in2 := w2 >= zNear && z2 >= 0.0
			if !in0 && !in1 && !in2 {
				continue
			}

			x0, x1, x2 := clipX[i0], clipX[i1], clipX[i2]
			y0, y1, y2 := clipY[i0], clipY[i1], clipY[i2]
			if x0 < -w0 && x1 < -w1 && x2 < -w2 {
				continue
			}
			if x0 > w0 && x1 > w1 && x2 > w2 {
				continue
			}
			if y0 < -w0 && y1 < -w1 && y2 < -w2 {
				continue
			}
			if y0 > w0 && y1 > w1 && y2 > w2 {
				continue
			}
			if z0 > w0 && z1 > w1 && z2 > w2 {
				continue
			}

			// Fast path for unclipped triangles: project, backface-cull & bounds-reject
			// BEFORE reading normals, tangents, or UVs!
			if in0 && in1 && in2 {
				if chunk.TriCount >= triCap {
					continue
				}
				iw0 := 1.0 / w0
				iw1 := 1.0 / w1
				iw2 := 1.0 / w2
				sx0 := (x0*iw0*0.5 + 0.5) * fw
				sy0 := (1.0 - (y0*iw0*0.5 + 0.5)) * fh
				sx1 := (x1*iw1*0.5 + 0.5) * fw
				sy1 := (1.0 - (y1*iw1*0.5 + 0.5)) * fh
				sx2 := (x2*iw2*0.5 + 0.5) * fw
				sy2 := (1.0 - (y2*iw2*0.5 + 0.5)) * fh

				area2 := (sx1-sx0)*(sy2-sy0) - (sy1-sy0)*(sx2-sx0)
				if !doubleSided && area2 >= 0.0 {
					continue
				}
				if absF32(area2) < 1e-4 {
					continue
				}

				fminX := minF32(sx0, minF32(sx1, sx2))
				fmaxX := maxF32(sx0, maxF32(sx1, sx2))
				fminY := minF32(sy0, minF32(sy1, sy2))
				fmaxY := maxF32(sy0, maxF32(sy1, sy2))
				if fmaxX < 0.0 || fminX >= fw || fmaxY < 0.0 || fminY >= fh {
					continue
				}

				minX := maxI32(0, fastFloorI32(fminX)&^1)
				minY := maxI32(0, fastFloorI32(fminY)&^1)
				maxX := minI32(int32(w)-1, fastFloorI32(fmaxX+1.0))
				maxY := minI32(int32(h)-1, fastFloorI32(fmaxY+1.0))
				if minX > maxX || minY > maxY {
					continue
				}

				localIdx := chunk.TriCount
				out := &chunk.Tris[localIdx]
				out.InvArea = 1.0 / area2
				out.MaterialIndex = mesh.MaterialIndex
				out.MinX = minX
				out.MaxX = maxX
				out.MinY = minY
				out.MaxY = maxY
				out.TanW = mesh.TanW[i0]

				out.SX = [3]float32{sx0, sx1, sx2}
				out.SY = [3]float32{sy0, sy1, sy2}
				out.SZ = [3]float32{z0 * iw0, z1 * iw1, z2 * iw2}
				out.InvW = [3]float32{iw0, iw1, iw2}

				out.Uow = [3]float32{mesh.UvU[i0] * iw0, mesh.UvU[i1] * iw1, mesh.UvU[i2] * iw2}
				out.Vow = [3]float32{mesh.UvV[i0] * iw0, mesh.UvV[i1] * iw1, mesh.UvV[i2] * iw2}

				out.WXow = [3]float32{mesh.PosX[i0] * iw0, mesh.PosX[i1] * iw1, mesh.PosX[i2] * iw2}
				out.WYow = [3]float32{mesh.PosY[i0] * iw0, mesh.PosY[i1] * iw1, mesh.PosY[i2] * iw2}
				out.WZow = [3]float32{mesh.PosZ[i0] * iw0, mesh.PosZ[i1] * iw1, mesh.PosZ[i2] * iw2}

				out.NXow = [3]float32{mesh.NormX[i0] * iw0, mesh.NormX[i1] * iw1, mesh.NormX[i2] * iw2}
				out.NYow = [3]float32{mesh.NormY[i0] * iw0, mesh.NormY[i1] * iw1, mesh.NormY[i2] * iw2}
				out.NZow = [3]float32{mesh.NormZ[i0] * iw0, mesh.NormZ[i1] * iw1, mesh.NormZ[i2] * iw2}

				out.TXow = [3]float32{mesh.TanX[i0] * iw0, mesh.TanX[i1] * iw1, mesh.TanX[i2] * iw2}
				out.TYow = [3]float32{mesh.TanY[i0] * iw0, mesh.TanY[i1] * iw1, mesh.TanY[i2] * iw2}
				out.TZow = [3]float32{mesh.TanZ[i0] * iw0, mesh.TanZ[i1] * iw1, mesh.TanZ[i2] * iw2}

				chunk.TriCount++
				chunk.pushTileTri(tilesX, tilesY, out, localIdx)
				continue
			}

			// Near-plane clipping path
			ids := [3]uint32{i0, i1, i2}
			var cv [3]ClipVert
			for k := 0; k < 3; k++ {
				id := ids[k]
				cv[k] = ClipVert{
					CX: clipX[id], CY: clipY[id], CZ: clipZ[id], CW: clipW[id],
					WX: mesh.PosX[id], WY: mesh.PosY[id], WZ: mesh.PosZ[id],
					NX: mesh.NormX[id], NY: mesh.NormY[id], NZ: mesh.NormZ[id],
					TX: mesh.TanX[id], TY: mesh.TanY[id], TZ: mesh.TanZ[id], TW: mesh.TanW[id],
					U: mesh.UvU[id], V: mesh.UvV[id],
				}
			}
			var clipped [4]ClipVert
			n := clipTriNearPlane(cv, zNear, &clipped)
			for c := 1; c+1 < n; c++ {
				if chunk.TriCount >= triCap {
					break
				}
				localIdx := chunk.TriCount
				out := &chunk.Tris[localIdx]
				if setupScreenTriFromClip(out, clipped[0], clipped[c], clipped[c+1], w, h, mesh.MaterialIndex, doubleSided) {
					chunk.TriCount++
					chunk.pushTileTri(tilesX, tilesY, out, localIdx)
				}
			}
		}
	}
	chunk.Submitted = submitted
}

/* -------------------------------------------------------------------------
 * Pass 5: Texture Sampling (Packed uint32 Fixed-Point Bilinear + 8x Aniso)
 * ------------------------------------------------------------------------- */
func computeAnisoParams(tex *Texture, duDX, dvDX, duDY, dvDY float32, enableAniso bool) AnisoParams {
	if !enableAniso || tex.MipCount <= 1 {
		return AnisoParams{MipIdx: 0, Taps: 1, InvTaps: 1.0}
	}

	fw := float32(tex.Width)
	fh := float32(tex.Height)
	dux, dvx := duDX*fw, dvDX*fh
	duy, dvy := duDY*fw, dvDY*fh

	lenXSq := dux*dux + dvx*dvx
	lenYSq := duy*duy + dvy*dvy

	var majorLenSq, minorLenSq, majDU, majDV float32
	if lenXSq >= lenYSq {
		majorLenSq, minorLenSq = lenXSq, lenYSq
		majDU, majDV = duDX, dvDX
	} else {
		majorLenSq, minorLenSq = lenYSq, lenXSq
		majDU, majDV = duDY, dvDY
	}

	majorInv := fastRsqrt(maxF32(majorLenSq, 1e-6))
	majorLen := majorLenSq * majorInv
	minorLen := float32(math.Sqrt(float64(maxF32(minorLenSq, 1e-6))))

	ratio := majorLen / minorLen
	if ratio > 8.0 {
		ratio = 8.0
	}
	taps := clampI32(int32(ratio+0.9999), 1, 8)
	invTaps := 1.0 / float32(taps)
	effMinor := maxF32(majorLen*invTaps, minorLen)
	lodF := maxF32(0.0, fastLog2(maxF32(effMinor, 1.0)))
	maxMip := int32(tex.MipCount - 1)
	mipIdx := uint32(clampI32(int32(lodF), 0, maxMip))

	stepU := majDU * invTaps
	stepV := majDV * invTaps
	return AnisoParams{
		MipIdx:    mipIdx,
		Taps:      taps,
		InvTaps:   invTaps,
		StepU:     stepU,
		StepV:     stepV,
		StartOffU: -majDU*0.5 + stepU*0.5,
		StartOffV: -majDV*0.5 + stepV*0.5,
	}
}

func sampleMipBilinearPow2(mip *TextureMip, u, v float32) (float32, float32, float32, float32) {
	fx := u*float32(mip.Width) - 0.5
	fy := v*float32(mip.Height) - 0.5
	ix := fastFloorI32(fx)
	iy := fastFloorI32(fy)
	tx := int32((fx - float32(ix)) * 256.0)
	ty := int32((fy - float32(iy)) * 256.0)
	omX := 256 - tx
	omY := 256 - ty

	wMask := mip.WMask
	hMask := mip.HMask
	wShift := mip.WShift
	pixels := mip.Pixels

	x0 := ix & wMask
	x1 := (ix + 1) & wMask
	r0 := (iy & hMask) << wShift
	r1 := ((iy + 1) & hMask) << wShift

	c00 := pixels[r0+x0]
	c10 := pixels[r0+x1]
	c01 := pixels[r1+x0]
	c11 := pixels[r1+x1]

	w00 := omX * omY
	w10 := tx * omY
	w01 := omX * ty
	w11 := tx * ty

	sr := int32(c00&0xFF)*w00 + int32(c10&0xFF)*w10 + int32(c01&0xFF)*w01 + int32(c11&0xFF)*w11
	sg := int32((c00>>8)&0xFF)*w00 + int32((c10>>8)&0xFF)*w10 + int32((c01>>8)&0xFF)*w01 + int32((c11>>8)&0xFF)*w11
	sb := int32((c00>>16)&0xFF)*w00 + int32((c10>>16)&0xFF)*w10 + int32((c01>>16)&0xFF)*w01 + int32((c11>>16)&0xFF)*w11
	sa := int32(c00>>24)*w00 + int32(c10>>24)*w10 + int32(c01>>24)*w01 + int32(c11>>24)*w11

	return float32(sr) * rbInv255Fixed16, float32(sg) * rbInv255Fixed16, float32(sb) * rbInv255Fixed16, float32(sa) * rbInv255Fixed16
}

func sampleMipBilinearGeneral(mip *TextureMip, u, v float32) (float32, float32, float32, float32) {
	if mip.IsPow2 {
		return sampleMipBilinearPow2(mip, u, v)
	}
	fx := u*float32(mip.Width) - 0.5
	fy := v*float32(mip.Height) - 0.5
	ix := fastFloorI32(fx)
	iy := fastFloorI32(fy)
	tx := clampI32(int32((fx-float32(ix))*256.0), 0, 256)
	ty := clampI32(int32((fy-float32(iy))*256.0), 0, 256)
	omX := 256 - tx
	omY := 256 - ty

	mw := mip.Width
	mh := mip.Height
	x0 := ((ix % mw) + mw) % mw
	x1 := (x0 + 1) % mw
	y0 := ((iy % mh) + mh) % mh
	y1 := (y0 + 1) % mh

	pixels := mip.Pixels
	r0 := y0 * mw
	r1 := y1 * mw
	c00 := pixels[r0+x0]
	c10 := pixels[r0+x1]
	c01 := pixels[r1+x0]
	c11 := pixels[r1+x1]

	w00 := omX * omY
	w10 := tx * omY
	w01 := omX * ty
	w11 := tx * ty

	sr := int32(c00&0xFF)*w00 + int32(c10&0xFF)*w10 + int32(c01&0xFF)*w01 + int32(c11&0xFF)*w11
	sg := int32((c00>>8)&0xFF)*w00 + int32((c10>>8)&0xFF)*w10 + int32((c01>>8)&0xFF)*w01 + int32((c11>>8)&0xFF)*w11
	sb := int32((c00>>16)&0xFF)*w00 + int32((c10>>16)&0xFF)*w10 + int32((c01>>16)&0xFF)*w01 + int32((c11>>16)&0xFF)*w11
	sa := int32(c00>>24)*w00 + int32(c10>>24)*w10 + int32(c01>>24)*w01 + int32(c11>>24)*w11

	return float32(sr) * rbInv255Fixed16, float32(sg) * rbInv255Fixed16, float32(sb) * rbInv255Fixed16, float32(sa) * rbInv255Fixed16
}

func sampleTextureAniso(tex *Texture, ap AnisoParams, u, v float32) (float32, float32, float32, float32) {
	mipIdx := ap.MipIdx
	if mipIdx >= tex.MipCount {
		mipIdx = tex.MipCount - 1
	}
	mip := &tex.Mips[mipIdx]

	if ap.Taps == 1 {
		return sampleMipBilinearGeneral(mip, u, v)
	}

	if mip.IsPow2 {
		// Pre-scale into texel space once before the tap loop!
		fw := float32(mip.Width)
		fh := float32(mip.Height)
		sx := (u+ap.StartOffU)*fw - 0.5
		sy := (v+ap.StartOffV)*fh - 0.5
		stepX := ap.StepU * fw
		stepY := ap.StepV * fh
		wMask := mip.WMask
		hMask := mip.HMask
		wShift := mip.WShift
		pixels := mip.Pixels

		var accR, accG, accB, accA int32
		taps := ap.Taps
		for t := int32(0); t < taps; t++ {
			ix := fastFloorI32(sx)
			iy := fastFloorI32(sy)
			tx := int32((sx - float32(ix)) * 256.0)
			ty := int32((sy - float32(iy)) * 256.0)
			omX := 256 - tx
			omY := 256 - ty

			x0 := ix & wMask
			x1 := (ix + 1) & wMask
			r0 := (iy & hMask) << wShift
			r1 := ((iy + 1) & hMask) << wShift

			c00 := pixels[r0+x0]
			c10 := pixels[r0+x1]
			c01 := pixels[r1+x0]
			c11 := pixels[r1+x1]

			w00 := omX * omY
			w10 := tx * omY
			w01 := omX * ty
			w11 := tx * ty

			accR += int32(c00&0xFF)*w00 + int32(c10&0xFF)*w10 + int32(c01&0xFF)*w01 + int32(c11&0xFF)*w11
			accG += int32((c00>>8)&0xFF)*w00 + int32((c10>>8)&0xFF)*w10 + int32((c01>>8)&0xFF)*w01 + int32((c11>>8)&0xFF)*w11
			accB += int32((c00>>16)&0xFF)*w00 + int32((c10>>16)&0xFF)*w10 + int32((c01>>16)&0xFF)*w01 + int32((c11>>16)&0xFF)*w11
			accA += int32(c00>>24)*w00 + int32(c10>>24)*w10 + int32(c01>>24)*w01 + int32(c11>>24)*w11

			sx += stepX
			sy += stepY
		}

		scale := ap.InvTaps * rbInv255Fixed16
		return float32(accR) * scale, float32(accG) * scale, float32(accB) * scale, float32(accA) * scale
	}

	su := u + ap.StartOffU
	sv := v + ap.StartOffV
	var ar, ag, ab, aa float32
	for t := int32(0); t < ap.Taps; t++ {
		tr, tg, tb, ta := sampleMipBilinearGeneral(mip, su, sv)
		ar += tr
		ag += tg
		ab += tb
		aa += ta
		su += ap.StepU
		sv += ap.StepV
	}
	inv := ap.InvTaps
	return ar * inv, ag * inv, ab * inv, aa * inv
}

/* -------------------------------------------------------------------------
 * Pass 4 & 6: 2x2 Quad Tile Rasterizer + Normal Mapping + Blinn-Phong
 * ------------------------------------------------------------------------- */
func edgeFn(ax, ay, bx, by, px, py float32) float32 {
	return (bx-ax)*(py-ay) - (by-ay)*(px-ax)
}

func (r *Renderer) rasterizeTriAlbedoNormalScalar(
	tri *ScreenTri,
	mat *Material,
	atex *Texture,
	ntex *Texture,
	x0, y0, x1, y1 int32,
	rowB0, rowB1, step0X, step0Y, step1X, step1Y float32,
	useAniso bool,
) {
	depth := r.DepthBuf
	cr := r.ColorR
	cg := r.ColorG
	cb := r.ColorB
	fbW := int(r.Width)

	sz0, sz1, sz2 := tri.SZ[0], tri.SZ[1], tri.SZ[2]
	iw0, iw1, iw2 := tri.InvW[0], tri.InvW[1], tri.InvW[2]
	u0, u1, u2 := tri.Uow[0], tri.Uow[1], tri.Uow[2]
	v0, v1, v2 := tri.Vow[0], tri.Vow[1], tri.Vow[2]
	wx0, wx1, wx2 := tri.WXow[0], tri.WXow[1], tri.WXow[2]
	wy0, wy1, wy2 := tri.WYow[0], tri.WYow[1], tri.WYow[2]
	wz0, wz1, wz2 := tri.WZow[0], tri.WZow[1], tri.WZow[2]
	nx0, nx1, nx2 := tri.NXow[0], tri.NXow[1], tri.NXow[2]
	ny0, ny1, ny2 := tri.NYow[0], tri.NYow[1], tri.NYow[2]
	nz0, nz1, nz2 := tri.NZow[0], tri.NZow[1], tri.NZow[2]
	tx0, tx1, tx2 := tri.TXow[0], tri.TXow[1], tri.TXow[2]
	ty0, ty1, ty2 := tri.TYow[0], tri.TYow[1], tri.TYow[2]
	tz0, tz1, tz2 := tri.TZow[0], tri.TZow[1], tri.TZow[2]
	tanW := tri.TanW

	baseR, baseG, baseB := mat.BaseColor[0], mat.BaseColor[1], mat.BaseColor[2]
	camX, camY, camZ := r.curCamPos.X, r.curCamPos.Y, r.curCamPos.Z

	lights := r.Lights[:r.LightCount]
	// Hoist up to 4 lights into local registers (matches ECMAScript & avoids slice reloads per pixel)
	hasL0 := len(lights) > 0
	hasL1 := len(lights) > 1
	hasL2 := len(lights) > 2
	hasL3 := len(lights) > 3
	var l0, l1, l2, l3 PreparedLight
	if hasL0 {
		l0 = lights[0]
	}
	if hasL1 {
		l1 = lights[1]
	}
	if hasL2 {
		l2 = lights[2]
	}
	if hasL3 {
		l3 = lights[3]
	}

	step0X2 := step0X * 2.0
	step1X2 := step1X * 2.0
	step0Y2 := step0Y * 2.0
	step1Y2 := step1Y * 2.0

	for qy := y0; qy <= y1; qy += 2 {
		b0Cur := rowB0
		b1Cur := rowB1
		var yMask uint32 = 0x3
		if qy+1 <= y1 {
			yMask = 0xF
		}

		for qx := x0; qx <= x1; qx += 2 {
			// Evaluate 2x2 quad barycentrics
			b00 := b0Cur
			b10 := b1Cur
			b20 := 1.0 - b00 - b10

			b01 := b0Cur + step0X
			b11 := b1Cur + step1X
			b21 := 1.0 - b01 - b11

			b02 := b0Cur + step0Y
			b12 := b1Cur + step1Y
			b22 := 1.0 - b02 - b12

			b03 := b01 + step0Y
			b13 := b11 + step1Y
			b23 := 1.0 - b03 - b13

			var mask uint32
			if b00 >= 0 && b10 >= 0 && b20 >= 0 {
				mask |= 1
			}
			if b01 >= 0 && b11 >= 0 && b21 >= 0 {
				mask |= 2
			}
			if b02 >= 0 && b12 >= 0 && b22 >= 0 {
				mask |= 4
			}
			if b03 >= 0 && b13 >= 0 && b23 >= 0 {
				mask |= 8
			}
			var xMask uint32 = 0x5
			if qx+1 <= x1 {
				xMask = 0xF
			}
			mask &= xMask & yMask

			if mask != 0 {
				// True Early-Z before perspective divide & aniso setup
				var qz [4]float32
				var qpidx [4]int
				if (mask & 1) != 0 {
					z := b00*sz0 + b10*sz1 + b20*sz2
					pidx := int(qy)*fbW + int(qx)
					if z >= depth[pidx] || z < 0.0 || z > 1.0 {
						mask &^= 1
					} else {
						qz[0], qpidx[0] = z, pidx
					}
				}
				if (mask & 2) != 0 {
					z := b01*sz0 + b11*sz1 + b21*sz2
					pidx := int(qy)*fbW + int(qx+1)
					if z >= depth[pidx] || z < 0.0 || z > 1.0 {
						mask &^= 2
					} else {
						qz[1], qpidx[1] = z, pidx
					}
				}
				if (mask & 4) != 0 {
					z := b02*sz0 + b12*sz1 + b22*sz2
					pidx := int(qy+1)*fbW + int(qx)
					if z >= depth[pidx] || z < 0.0 || z > 1.0 {
						mask &^= 4
					} else {
						qz[2], qpidx[2] = z, pidx
					}
				}
				if (mask & 8) != 0 {
					z := b03*sz0 + b13*sz1 + b23*sz2
					pidx := int(qy+1)*fbW + int(qx+1)
					if z >= depth[pidx] || z < 0.0 || z > 1.0 {
						mask &^= 8
					} else {
						qz[3], qpidx[3] = z, pidx
					}
				}

				if mask != 0 {
					// Quad perspective-correct UVs for Jacobian + hoisted AnisoParams
					var qw, qu, qv [4]float32
					b0a := [4]float32{b00, b01, b02, b03}
					b1a := [4]float32{b10, b11, b12, b13}
					b2a := [4]float32{b20, b21, b22, b23}
					for p := 0; p < 4; p++ {
						iw := b0a[p]*iw0 + b1a[p]*iw1 + b2a[p]*iw2
						if iw > 1e-8 {
							w := 1.0 / iw
							qw[p] = w
							qu[p] = (b0a[p]*u0 + b1a[p]*u1 + b2a[p]*u2) * w
							qv[p] = (b0a[p]*v0 + b1a[p]*v1 + b2a[p]*v2) * w
						}
					}

					ap := computeAnisoParams(atex, qu[1]-qu[0], qv[1]-qv[0], qu[2]-qu[0], qv[2]-qv[0], useAniso)
					nmipIdx := ap.MipIdx
					if nmipIdx >= ntex.MipCount {
						nmipIdx = ntex.MipCount - 1
					}
					nmip := &ntex.Mips[nmipIdx]

					for p := 0; p < 4; p++ {
						if (mask & (uint32(1) << p)) == 0 {
							continue
						}
						pb0, pb1, pb2 := b0a[p], b1a[p], b2a[p]
						pw := qw[p]
						pu, pv := qu[p], qv[p]

						sr, sg, sb, _ := sampleTextureAniso(atex, ap, pu, pv)
						lr := baseR * sr
						lg := baseG * sg
						lb := baseB * sb
						lr *= lr
						lg *= lg
						lb *= lb

						wpx := (pb0*wx0 + pb1*wx1 + pb2*wx2) * pw
						wpy := (pb0*wy0 + pb1*wy1 + pb2*wy2) * pw
						wpz := (pb0*wz0 + pb1*wz1 + pb2*wz2) * pw

						// Interpolate & normalize N
						nx := (pb0*nx0 + pb1*nx1 + pb2*nx2) * pw
						ny := (pb0*ny0 + pb1*ny1 + pb2*ny2) * pw
						nz := (pb0*nz0 + pb1*nz1 + pb2*nz2) * pw
						nlen2 := nx*nx + ny*ny + nz*nz
						if nlen2 > 1e-12 {
							inv := fastRsqrt(nlen2)
							nx *= inv
							ny *= inv
							nz *= inv
						} else {
							nx, ny, nz = 0, 1, 0
						}

						// Tangent-space normal map perturbation (Gram-Schmidt TBN)
						nsr, nsg, nsb, _ := sampleMipBilinearGeneral(nmip, pu, pv)
						tnx := nsr*2.0 - 1.0
						tny := nsg*2.0 - 1.0
						tnz := nsb*2.0 - 1.0

						tx := (pb0*tx0 + pb1*tx1 + pb2*tx2) * pw
						ty := (pb0*ty0 + pb1*ty1 + pb2*ty2) * pw
						tz := (pb0*tz0 + pb1*tz1 + pb2*tz2) * pw
						ndt := nx*tx + ny*ty + nz*tz
						tx -= ndt * nx
						ty -= ndt * ny
						tz -= ndt * nz
						tlen2 := tx*tx + ty*ty + tz*tz
						if tlen2 > 1e-12 {
							inv := fastRsqrt(tlen2)
							tx *= inv
							ty *= inv
							tz *= inv
						} else {
							tx, ty, tz = 0, 1, 0
						}

						bx := (ny*tz - nz*ty) * tanW
						by := (nz*tx - nx*tz) * tanW
						bz := (nx*ty - ny*tx) * tanW

						pnx := tx*tnx + bx*tny + nx*tnz
						pny := ty*tnx + by*tny + ny*tnz
						pnz := tz*tnx + bz*tny + nz*tnz
						plen2 := pnx*pnx + pny*pny + pnz*pnz
						if plen2 > 1e-12 {
							inv := fastRsqrt(plen2)
							nx = pnx * inv
							ny = pny * inv
							nz = pnz * inv
						} else {
							nx, ny, nz = 0, 1, 0
						}

						// Hemisphere ambient
						hemi := ny*0.5 + 0.5
						outR := lr * (0.14*hemi + 0.10)
						outG := lg * (0.15*hemi + 0.11)
						outB := lb * (0.16*hemi + 0.14)

						// View vector V
						vx := camX - wpx
						vy := camY - wpy
						vz := camZ - wpz
						vlen2 := vx*vx + vy*vy + vz*vz
						if vlen2 > 1e-12 {
							inv := fastRsqrt(vlen2)
							vx *= inv
							vy *= inv
							vz *= inv
						} else {
							vx, vy, vz = 0, 1, 0
						}

						// Unrolled 4-light Blinn-Phong
						if hasL0 {
							outR, outG, outB = shadeOneLight(l0, lr, lg, lb, wpx, wpy, wpz, nx, ny, nz, vx, vy, vz, outR, outG, outB)
						}
						if hasL1 {
							outR, outG, outB = shadeOneLight(l1, lr, lg, lb, wpx, wpy, wpz, nx, ny, nz, vx, vy, vz, outR, outG, outB)
						}
						if hasL2 {
							outR, outG, outB = shadeOneLight(l2, lr, lg, lb, wpx, wpy, wpz, nx, ny, nz, vx, vy, vz, outR, outG, outB)
						}
						if hasL3 {
							outR, outG, outB = shadeOneLight(l3, lr, lg, lb, wpx, wpy, wpz, nx, ny, nz, vx, vy, vz, outR, outG, outB)
						}

						pidx := qpidx[p]
						depth[pidx] = qz[p]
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

func shadeOneLight(
	l PreparedLight,
	lr, lg, lb float32,
	wpx, wpy, wpz float32,
	nx, ny, nz float32,
	vx, vy, vz float32,
	outR, outG, outB float32,
) (float32, float32, float32) {
	var lx, ly, lz, atten float32
	if l.Type == rbLightDirectional {
		lx, ly, lz = l.PX, l.PY, l.PZ
		atten = l.Intensity
	} else {
		tlx := l.PX - wpx
		tly := l.PY - wpy
		tlz := l.PZ - wpz
		d2 := tlx*tlx + tly*tly + tlz*tlz + 0.25
		inv := fastRsqrt(d2)
		lx = tlx * inv
		ly = tly * inv
		lz = tlz * inv
		atten = l.Intensity / d2
	}

	ndl := nx*lx + ny*ly + nz*lz
	if ndl > 0.0 {
		hx := lx + vx
		hy := ly + vy
		hz := lz + vz
		hlen2 := hx*hx + hy*hy + hz*hz
		if hlen2 > 1e-12 {
			inv := fastRsqrt(hlen2)
			hx *= inv
			hy *= inv
			hz *= inv
		} else {
			hx, hy, hz = 0, 1, 0
		}

		ndh := nx*hx + ny*hy + nz*hz
		var spec float32
		if ndh > 0.0 {
			// pow(ndh, 32) = 5 squarings
			spec = ndh * ndh
			spec *= spec
			spec *= spec
			spec *= spec
			spec *= spec
			spec *= 0.22
		}
		diff := ndl * atten
		sp := spec * atten
		outR += (lr*diff + sp) * l.CR
		outG += (lg*diff + sp) * l.CG
		outB += (lb*diff + sp) * l.CB
	}
	return outR, outG, outB
}

func (r *Renderer) rasterizeTriGeneral(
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
	depth := r.DepthBuf
	cr := r.ColorR
	cg := r.ColorG
	cb := r.ColorB
	fbW := int(r.Width)

	sz0, sz1, sz2 := tri.SZ[0], tri.SZ[1], tri.SZ[2]
	iw0, iw1, iw2 := tri.InvW[0], tri.InvW[1], tri.InvW[2]
	u0, u1, u2 := tri.Uow[0], tri.Uow[1], tri.Uow[2]
	v0, v1, v2 := tri.Vow[0], tri.Vow[1], tri.Vow[2]
	wx0, wx1, wx2 := tri.WXow[0], tri.WXow[1], tri.WXow[2]
	wy0, wy1, wy2 := tri.WYow[0], tri.WYow[1], tri.WYow[2]
	wz0, wz1, wz2 := tri.WZow[0], tri.WZow[1], tri.WZow[2]
	nx0, nx1, nx2 := tri.NXow[0], tri.NXow[1], tri.NXow[2]
	ny0, ny1, ny2 := tri.NYow[0], tri.NYow[1], tri.NYow[2]
	nz0, nz1, nz2 := tri.NZow[0], tri.NZow[1], tri.NZow[2]
	tx0, tx1, tx2 := tri.TXow[0], tri.TXow[1], tri.TXow[2]
	ty0, ty1, ty2 := tri.TYow[0], tri.TYow[1], tri.TYow[2]
	tz0, tz1, tz2 := tri.TZow[0], tri.TZow[1], tri.TZow[2]
	tanW := tri.TanW

	baseR, baseG, baseB, baseA := mat.BaseColor[0], mat.BaseColor[1], mat.BaseColor[2], mat.BaseColor[3]
	camX, camY, camZ := r.curCamPos.X, r.curCamPos.Y, r.curCamPos.Z
	lights := r.Lights[:r.LightCount]

	step0X2 := step0X * 2.0
	step1X2 := step1X * 2.0
	step0Y2 := step0Y * 2.0
	step1Y2 := step1Y * 2.0

	for qy := y0; qy <= y1; qy += 2 {
		b0Cur := rowB0
		b1Cur := rowB1
		var yMask uint32 = 0x3
		if qy+1 <= y1 {
			yMask = 0xF
		}

		for qx := x0; qx <= x1; qx += 2 {
			b00, b10 := b0Cur, b1Cur
			b20 := 1.0 - b00 - b10
			b01, b11 := b0Cur+step0X, b1Cur+step1X
			b21 := 1.0 - b01 - b11
			b02, b12 := b0Cur+step0Y, b1Cur+step1Y
			b22 := 1.0 - b02 - b12
			b03, b13 := b01+step0Y, b11+step1Y
			b23 := 1.0 - b03 - b13

			var mask uint32
			if b00 >= 0 && b10 >= 0 && b20 >= 0 {
				mask |= 1
			}
			if b01 >= 0 && b11 >= 0 && b21 >= 0 {
				mask |= 2
			}
			if b02 >= 0 && b12 >= 0 && b22 >= 0 {
				mask |= 4
			}
			if b03 >= 0 && b13 >= 0 && b23 >= 0 {
				mask |= 8
			}
			var xMask uint32 = 0x5
			if qx+1 <= x1 {
				xMask = 0xF
			}
			mask &= xMask & yMask

			if mask != 0 {
				var qz [4]float32
				var qpidx [4]int
				b0a := [4]float32{b00, b01, b02, b03}
				b1a := [4]float32{b10, b11, b12, b13}
				b2a := [4]float32{b20, b21, b22, b23}
				for p := 0; p < 4; p++ {
					if (mask & (uint32(1) << p)) == 0 {
						continue
					}
					z := b0a[p]*sz0 + b1a[p]*sz1 + b2a[p]*sz2
					px := int(qx) + (p & 1)
					py := int(qy) + (p >> 1)
					pidx := py*fbW + px
					if z >= depth[pidx] || z < 0.0 || z > 1.0 {
						mask &^= uint32(1) << p
					} else {
						qz[p], qpidx[p] = z, pidx
					}
				}

				if mask != 0 {
					var qw, qu, qv [4]float32
					var quadAP AnisoParams
					if hasAlbedo || hasNormal || hasEmiss {
						for p := 0; p < 4; p++ {
							iw := b0a[p]*iw0 + b1a[p]*iw1 + b2a[p]*iw2
							if iw > 1e-8 {
								w := 1.0 / iw
								qw[p] = w
								qu[p] = (b0a[p]*u0 + b1a[p]*u1 + b2a[p]*u2) * w
								qv[p] = (b0a[p]*v0 + b1a[p]*v1 + b2a[p]*v2) * w
							}
						}
						if hasAlbedo {
							quadAP = computeAnisoParams(&sc.Textures[mat.AlbedoTex], qu[1]-qu[0], qv[1]-qv[0], qu[2]-qu[0], qv[2]-qv[0], useAniso)
						} else if hasNormal {
							quadAP = computeAnisoParams(&sc.Textures[mat.NormalTex], qu[1]-qu[0], qv[1]-qv[0], qu[2]-qu[0], qv[2]-qv[0], useAniso)
						}
					} else {
						for p := 0; p < 4; p++ {
							iw := b0a[p]*iw0 + b1a[p]*iw1 + b2a[p]*iw2
							if iw > 1e-8 {
								qw[p] = 1.0 / iw
							}
						}
					}

					for p := 0; p < 4; p++ {
						if (mask & (uint32(1) << p)) == 0 {
							continue
						}
						pb0, pb1, pb2 := b0a[p], b1a[p], b2a[p]
						pw := qw[p]
						pu, pv := qu[p], qv[p]

						ar, ag, ab := baseR, baseG, baseB
						if hasAlbedo {
							sr, sg, sb, sa := sampleTextureAniso(&sc.Textures[mat.AlbedoTex], quadAP, pu, pv)
							if alphaCut && (baseA*sa) < 0.5 {
								continue
							}
							ar *= sr
							ag *= sg
							ab *= sb
						}
						lr := ar * ar
						lg := ag * ag
						lb := ab * ab

						wpx := (pb0*wx0 + pb1*wx1 + pb2*wx2) * pw
						wpy := (pb0*wy0 + pb1*wy1 + pb2*wy2) * pw
						wpz := (pb0*wz0 + pb1*wz1 + pb2*wz2) * pw

						nx := (pb0*nx0 + pb1*nx1 + pb2*nx2) * pw
						ny := (pb0*ny0 + pb1*ny1 + pb2*ny2) * pw
						nz := (pb0*nz0 + pb1*nz1 + pb2*nz2) * pw
						nlen2 := nx*nx + ny*ny + nz*nz
						if nlen2 > 1e-12 {
							inv := fastRsqrt(nlen2)
							nx *= inv
							ny *= inv
							nz *= inv
						} else {
							nx, ny, nz = 0, 1, 0
						}

						if hasNormal {
							ntex := &sc.Textures[mat.NormalTex]
							nmipIdx := quadAP.MipIdx
							if nmipIdx >= ntex.MipCount {
								nmipIdx = ntex.MipCount - 1
							}
							nsr, nsg, nsb, _ := sampleMipBilinearGeneral(&ntex.Mips[nmipIdx], pu, pv)
							tnx := nsr*2.0 - 1.0
							tny := nsg*2.0 - 1.0
							tnz := nsb*2.0 - 1.0

							tx := (pb0*tx0 + pb1*tx1 + pb2*tx2) * pw
							ty := (pb0*ty0 + pb1*ty1 + pb2*ty2) * pw
							tz := (pb0*tz0 + pb1*tz1 + pb2*tz2) * pw
							ndt := nx*tx + ny*ty + nz*tz
							tx -= ndt * nx
							ty -= ndt * ny
							tz -= ndt * nz
							tlen2 := tx*tx + ty*ty + tz*tz
							if tlen2 > 1e-12 {
								inv := fastRsqrt(tlen2)
								tx *= inv
								ty *= inv
								tz *= inv
							} else {
								tx, ty, tz = 0, 1, 0
							}
							bx := (ny*tz - nz*ty) * tanW
							by := (nz*tx - nx*tz) * tanW
							bz := (nx*ty - ny*tx) * tanW
							pnx := tx*tnx + bx*tny + nx*tnz
							pny := ty*tnx + by*tny + ny*tnz
							pnz := tz*tnx + bz*tny + nz*tnz
							plen2 := pnx*pnx + pny*pny + pnz*pnz
							if plen2 > 1e-12 {
								inv := fastRsqrt(plen2)
								nx, ny, nz = pnx*inv, pny*inv, pnz*inv
							} else {
								nx, ny, nz = 0, 1, 0
							}
						}

						hemi := ny*0.5 + 0.5
						outR := lr * (0.14*hemi + 0.10)
						outG := lg * (0.15*hemi + 0.11)
						outB := lb * (0.16*hemi + 0.14)

						vx := camX - wpx
						vy := camY - wpy
						vz := camZ - wpz
						vlen2 := vx*vx + vy*vy + vz*vz
						if vlen2 > 1e-12 {
							inv := fastRsqrt(vlen2)
							vx, vy, vz = vx*inv, vy*inv, vz*inv
						} else {
							vx, vy, vz = 0, 1, 0
						}

						for li := range lights {
							outR, outG, outB = shadeOneLight(lights[li], lr, lg, lb, wpx, wpy, wpz, nx, ny, nz, vx, vy, vz, outR, outG, outB)
						}

						if hasEmiss {
							esr, esg, esb, _ := sampleMipBilinearGeneral(&sc.Textures[mat.EmissiveTex].Mips[0], pu, pv)
							outR += esr * esr
							outG += esg * esg
							outB += esb * esb
						}

						pidx := qpidx[p]
						depth[pidx] = qz[p]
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

const visEmpty uint32 = 0xFFFFFFFF

func computeTileMaxZGo(depth *[rbTileSize * rbTileSize]float32, tw, th int) float32 {
	var maxZ float32
	for ly := 0; ly < th; ly++ {
		row := ly << 5
		for lx := 0; lx < tw; lx++ {
			if depth[row+lx] > maxZ {
				maxZ = depth[row+lx]
			}
		}
	}
	return maxZ
}

func (r *Renderer) visWriteQuadGo(
	tri *ScreenTri, mat *Material, sc *Scene, visID uint32, alphaCut bool,
	depth *[rbTileSize * rbTileSize]float32, vis *[rbTileSize * rbTileSize]uint32,
	tileX0, tileY0, qx, qy int32,
	b00, b10, b20, b01, b11, b21, b02, b12, b22, b03, b13, b23 float32,
	mask uint32, useAniso bool, unfilled *int,
) {
	sz0, sz1, sz2 := tri.SZ[0], tri.SZ[1], tri.SZ[2]
	ly := int(qy - tileY0)
	lx := int(qx - tileX0)
	p0 := (ly << 5) + lx
	p1 := p0 + 1
	p2 := p0 + rbTileSize
	p3 := p2 + 1
	qpidx := [4]int{p0, p1, p2, p3}
	qb0 := [4]float32{b00, b01, b02, b03}
	qb1 := [4]float32{b10, b11, b12, b13}
	qb2 := [4]float32{b20, b21, b22, b23}
	var qz [4]float32
	var survive uint32
	for p := 0; p < 4; p++ {
		if (mask & (1 << p)) == 0 {
			continue
		}
		z := qb0[p]*sz0 + qb1[p]*sz1 + qb2[p]*sz2
		if z >= 0.0 && z <= 1.0 && z < depth[qpidx[p]] {
			qz[p] = z
			survive |= 1 << p
		}
	}
	if survive == 0 {
		return
	}
	if alphaCut {
		if mat.AlbedoTex < 0 {
			if mat.BaseColor[3] < 0.5 {
				return
			}
		} else {
			iw0, iw1, iw2 := tri.InvW[0], tri.InvW[1], tri.InvW[2]
			u0, u1, u2 := tri.Uow[0], tri.Uow[1], tri.Uow[2]
			v0, v1, v2 := tri.Vow[0], tri.Vow[1], tri.Vow[2]
			var qu, qv [4]float32
			for p := 0; p < 4; p++ {
				iw := qb0[p]*iw0 + qb1[p]*iw1 + qb2[p]*iw2
				var pw float32
				if iw > 1e-8 {
					pw = 1.0 / iw
				}
				qu[p] = (qb0[p]*u0 + qb1[p]*u1 + qb2[p]*u2) * pw
				qv[p] = (qb0[p]*v0 + qb1[p]*v1 + qb2[p]*v2) * pw
			}
			atex := &sc.Textures[mat.AlbedoTex]
			ap := computeAnisoParams(atex, qu[1]-qu[0], qv[1]-qv[0], qu[2]-qu[0], qv[2]-qv[0], useAniso)
			baseA := mat.BaseColor[3]
			for p := 0; p < 4; p++ {
				if (survive & (1 << p)) == 0 {
					continue
				}
				_, _, _, sa := sampleTextureAniso(atex, ap, qu[p], qv[p])
				if baseA*sa < 0.5 {
					survive &^= 1 << p
				}
			}
		}
	}
	for p := 0; p < 4; p++ {
		if (survive & (1 << p)) == 0 {
			continue
		}
		pidx := qpidx[p]
		if *unfilled != 0 && depth[pidx] == 1.0 {
			*unfilled--
		}
		depth[pidx] = qz[p]
		vis[pidx] = visID
	}
}

func (r *Renderer) shadeVisQuadGo(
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
	qb0 := [4]float32{b00, b00 + step0X, b00 + step0Y, b00 + step0X + step0Y}
	qb1 := [4]float32{b10, b10 + step1X, b10 + step1Y, b10 + step1X + step1Y}
	qb2 := [4]float32{1.0 - qb0[0] - qb1[0], 1.0 - qb0[1] - qb1[1], 1.0 - qb0[2] - qb1[2], 1.0 - qb0[3] - qb1[3]}

	iw0, iw1, iw2 := tri.InvW[0], tri.InvW[1], tri.InvW[2]
	u0, u1, u2 := tri.Uow[0], tri.Uow[1], tri.Uow[2]
	v0, v1, v2 := tri.Vow[0], tri.Vow[1], tri.Vow[2]
	var qu, qv, qw [4]float32
	for p := 0; p < 4; p++ {
		iw := qb0[p]*iw0 + qb1[p]*iw1 + qb2[p]*iw2
		var pw float32
		if iw > 1e-8 {
			pw = 1.0 / iw
		}
		qw[p] = pw
		qu[p] = (qb0[p]*u0 + qb1[p]*u1 + qb2[p]*u2) * pw
		qv[p] = (qb0[p]*v0 + qb1[p]*v1 + qb2[p]*v2) * pw
	}

	hasAlbedo := mat.AlbedoTex >= 0
	hasNormal := useNorm && mat.NormalTex >= 0
	hasEmiss := mat.EmissiveTex >= 0
	var ap AnisoParams
	if hasAlbedo {
		ap = computeAnisoParams(&sc.Textures[mat.AlbedoTex], qu[1]-qu[0], qv[1]-qv[0], qu[2]-qu[0], qv[2]-qv[0], useAniso)
	} else if hasNormal {
		ap = computeAnisoParams(&sc.Textures[mat.NormalTex], qu[1]-qu[0], qv[1]-qv[0], qu[2]-qu[0], qv[2]-qv[0], useAniso)
	}

	w := int(r.Width)
	cr := r.ColorR
	cg := r.ColorG
	cb := r.ColorB
	camX, camY, camZ := r.curCamPos.X, r.curCamPos.Y, r.curCamPos.Z
	lights := r.Lights[:r.LightCount]
	wx0, wx1, wx2 := tri.WXow[0], tri.WXow[1], tri.WXow[2]
	wy0, wy1, wy2 := tri.WYow[0], tri.WYow[1], tri.WYow[2]
	wz0, wz1, wz2 := tri.WZow[0], tri.WZow[1], tri.WZow[2]
	nx0, nx1, nx2 := tri.NXow[0], tri.NXow[1], tri.NXow[2]
	ny0, ny1, ny2 := tri.NYow[0], tri.NYow[1], tri.NYow[2]
	nz0, nz1, nz2 := tri.NZow[0], tri.NZow[1], tri.NZow[2]
	tx0, tx1, tx2 := tri.TXow[0], tri.TXow[1], tri.TXow[2]
	ty0, ty1, ty2 := tri.TYow[0], tri.TYow[1], tri.TYow[2]
	tz0, tz1, tz2 := tri.TZow[0], tri.TZow[1], tri.TZow[2]
	tanW := tri.TanW

	for p := 0; p < 4; p++ {
		if (mask & (1 << p)) == 0 {
			continue
		}
		pb0, pb1, pb2, pw := qb0[p], qb1[p], qb2[p], qw[p]
		pu, pv := qu[p], qv[p]
		ar, ag, ab := mat.BaseColor[0], mat.BaseColor[1], mat.BaseColor[2]
		if hasAlbedo {
			sr, sg, sb, _ := sampleTextureAniso(&sc.Textures[mat.AlbedoTex], ap, pu, pv)
			ar *= sr; ag *= sg; ab *= sb
		}
		lr, lg, lb := ar*ar, ag*ag, ab*ab
		wpx := (pb0*wx0 + pb1*wx1 + pb2*wx2) * pw
		wpy := (pb0*wy0 + pb1*wy1 + pb2*wy2) * pw
		wpz := (pb0*wz0 + pb1*wz1 + pb2*wz2) * pw
		nx := (pb0*nx0 + pb1*nx1 + pb2*nx2) * pw
		ny := (pb0*ny0 + pb1*ny1 + pb2*ny2) * pw
		nz := (pb0*nz0 + pb1*nz1 + pb2*nz2) * pw
		nlen2 := nx*nx + ny*ny + nz*nz
		if nlen2 > 1e-12 {
			inv := fastRsqrt(nlen2)
			nx *= inv; ny *= inv; nz *= inv
		} else {
			nx, ny, nz = 0, 1, 0
		}
		if hasNormal {
			ntex := &sc.Textures[mat.NormalTex]
			nmip := int(ap.MipIdx)
			if nmip >= int(ntex.MipCount) {
				nmip = int(ntex.MipCount) - 1
			}
			nr, ng, nb, _ := sampleMipBilinearGeneral(&ntex.Mips[nmip], pu, pv)
			tnx, tny, tnz := nr*2.0-1.0, ng*2.0-1.0, nb*2.0-1.0
			tx := (pb0*tx0 + pb1*tx1 + pb2*tx2) * pw
			ty := (pb0*ty0 + pb1*ty1 + pb2*ty2) * pw
			tz := (pb0*tz0 + pb1*tz1 + pb2*tz2) * pw
			ndt := nx*tx + ny*ty + nz*tz
			tx -= ndt * nx; ty -= ndt * ny; tz -= ndt * nz
			tlen2 := tx*tx + ty*ty + tz*tz
			if tlen2 > 1e-12 {
				inv := fastRsqrt(tlen2)
				tx *= inv; ty *= inv; tz *= inv
			} else {
				tx, ty, tz = 0, 1, 0
			}
			bx := (ny*tz - nz*ty) * tanW
			by := (nz*tx - nx*tz) * tanW
			bz := (nx*ty - ny*tx) * tanW
			pnx := tx*tnx + bx*tny + nx*tnz
			pny := ty*tnx + by*tny + ny*tnz
			pnz := tz*tnx + bz*tny + nz*tnz
			plen2 := pnx*pnx + pny*pny + pnz*pnz
			if plen2 > 1e-12 {
				inv := fastRsqrt(plen2)
				nx, ny, nz = pnx*inv, pny*inv, pnz*inv
			} else {
				nx, ny, nz = 0, 1, 0
			}
		}
		hemi := ny*0.5 + 0.5
		outR := lr * (0.14*hemi + 0.10)
		outG := lg * (0.15*hemi + 0.11)
		outB := lb * (0.16*hemi + 0.14)
		vx, vy, vz := camX-wpx, camY-wpy, camZ-wpz
		vlen2 := vx*vx + vy*vy + vz*vz
		if vlen2 > 1e-12 {
			inv := fastRsqrt(vlen2)
			vx *= inv; vy *= inv; vz *= inv
		} else {
			vx, vy, vz = 0, 1, 0
		}
		for li := range lights {
			outR, outG, outB = shadeOneLight(lights[li], lr, lg, lb, wpx, wpy, wpz, nx, ny, nz, vx, vy, vz, outR, outG, outB)
		}
		if hasEmiss {
			esr, esg, esb, _ := sampleMipBilinearGeneral(&sc.Textures[mat.EmissiveTex].Mips[0], pu, pv)
			outR += esr * esr; outG += esg * esg; outB += esb * esb
		}
		pidx := (int(qy)+(p>>1))*w + (int(qx) + (p & 1))
		cr[pidx] = outR; cg[pidx] = outG; cb[pidx] = outB
	}
}

func (r *Renderer) rasterizeTileJob(tileIdx uint32) {
	tx := tileIdx % r.TilesX
	ty := tileIdx / r.TilesX
	tileX0 := int32(tx * rbTileSize)
	tileY0 := int32(ty * rbTileSize)
	tileX1 := minI32(int32(r.Width)-1, tileX0+rbTileSize-1)
	tileY1 := minI32(int32(r.Height)-1, tileY0+rbTileSize-1)
	tw := int(tileX1 - tileX0 + 1)
	th := int(tileY1 - tileY0 + 1)

	passFlags := r.curPassFlags
	useAniso := (passFlags & rbPassAniso) != 0
	useNorm := (passFlags & rbPassNormalMap) != 0
	useAlpha := (passFlags & rbPassAlpha) != 0
	sc := r.curScene

	// 8 KB L1d-resident stack Visibility Buffer
	var tDepth [rbTileSize * rbTileSize]float32
	var tVis [rbTileSize * rbTileSize]uint32
	for ly := 0; ly < th; ly++ {
		row := ly << 5
		for lx := 0; lx < tw; lx++ {
			tDepth[row+lx] = 1.0
			tVis[row+lx] = visEmpty
		}
	}

	unfilled := tw * th
	var tileMaxZ float32 = 1.0
	trisSinceHiZ := 0

	for ci := uint32(0); ci < r.ChunkCount; ci++ {
		ch := &r.Chunks[ci]
		nodeIdx := ch.Bins[tileIdx].Head
		for nodeIdx >= 0 {
			node := &ch.Nodes[nodeIdx]
			cnt := node.Count
			for k := int32(0); k < cnt; k++ {
				localIdx := node.Indices[k]
				tri := &ch.Tris[localIdx]
				if tileMaxZ < 1.0 {
					minZ := minF32(tri.SZ[0], minF32(tri.SZ[1], tri.SZ[2]))
					if minZ >= tileMaxZ {
						continue
					}
				}
				x0 := maxI32(tileX0, tri.MinX) &^ 1
				y0 := maxI32(tileY0, tri.MinY) &^ 1
				x1 := minI32(tileX1, tri.MaxX)
				y1 := minI32(tileY1, tri.MaxY)
				if x0 > x1 || y0 > y1 {
					continue
				}

				mat := &sc.Materials[tri.MaterialIndex]
				alphaCut := useAlpha && (mat.Flags&rbMatAlphaCutout) != 0
				sx0, sy0 := tri.SX[0], tri.SY[0]
				sx1, sy1 := tri.SX[1], tri.SY[1]
				sx2, sy2 := tri.SX[2], tri.SY[2]
				invArea := tri.InvArea
				step0X := (sy1 - sy2) * invArea
				step0Y := (sx2 - sx1) * invArea
				step1X := (sy2 - sy0) * invArea
				step1Y := (sx0 - sx2) * invArea
				px0 := float32(x0) + 0.5
				py0 := float32(y0) + 0.5
				rowB0 := edgeFn(sx1, sy1, sx2, sy2, px0, py0) * invArea
				rowB1 := edgeFn(sx2, sy2, sx0, sy0, px0, py0) * invArea
				visID := (ci << 24) | uint32(localIdx)

				if (x1-x0) >= 7 && (y1-y0) >= 7 {
					blockRowB0, blockRowB1 := rowB0, rowB1
					for by := y0; by <= y1; by += 8 {
						byEnd := minI32(by+7, y1)
						dy := float32(byEnd - by)
						blkB0, blkB1 := blockRowB0, blockRowB1
						for bx := x0; bx <= x1; bx += 8 {
							bxEnd := minI32(bx+7, x1)
							dx := float32(bxEnd - bx)
							c00_0, c00_1 := blkB0, blkB1
							c00_2 := 1.0 - c00_0 - c00_1
							c10_0, c10_1 := blkB0+step0X*dx, blkB1+step1X*dx
							c10_2 := 1.0 - c10_0 - c10_1
							c01_0, c01_1 := blkB0+step0Y*dy, blkB1+step1Y*dy
							c01_2 := 1.0 - c01_0 - c01_1
							c11_0, c11_1 := c10_0+step0Y*dy, c10_1+step1Y*dy
							c11_2 := 1.0 - c11_0 - c11_1
							if (c00_0 < 0 && c10_0 < 0 && c01_0 < 0 && c11_0 < 0) ||
								(c00_1 < 0 && c10_1 < 0 && c01_1 < 0 && c11_1 < 0) ||
								(c00_2 < 0 && c10_2 < 0 && c01_2 < 0 && c11_2 < 0) {
								blkB0 += step0X * 8; blkB1 += step1X * 8; continue
							}
							trivialIn := (c00_0 >= 0 && c10_0 >= 0 && c01_0 >= 0 && c11_0 >= 0) &&
								(c00_1 >= 0 && c10_1 >= 0 && c01_1 >= 0 && c11_1 >= 0) &&
								(c00_2 >= 0 && c10_2 >= 0 && c01_2 >= 0 && c11_2 >= 0)
							rb0, rb1 := blkB0, blkB1
							for qy := by; qy <= byEnd; qy += 2 {
								yMask := uint32(0x3)
								if qy+1 <= byEnd {
									yMask = 0xF
								}
								b0Cur, b1Cur := rb0, rb1
								for qx := bx; qx <= bxEnd; qx += 2 {
									xMask := uint32(0x5)
									if qx+1 <= bxEnd {
										xMask = 0xF
									}
									b00, b10, b20 := b0Cur, b1Cur, 1.0-b0Cur-b1Cur
									b01, b11, b21 := b0Cur+step0X, b1Cur+step1X, 1.0-(b0Cur+step0X)-(b1Cur+step1X)
									b02, b12, b22 := b0Cur+step0Y, b1Cur+step1Y, 1.0-(b0Cur+step0Y)-(b1Cur+step1Y)
									b03, b13, b23 := b01+step0Y, b11+step1Y, 1.0-(b01+step0Y)-(b11+step1Y)
									mask := xMask & yMask
									if !trivialIn {
										var cov uint32
										if b00 >= 0 && b10 >= 0 && b20 >= 0 { cov |= 1 }
										if b01 >= 0 && b11 >= 0 && b21 >= 0 { cov |= 2 }
										if b02 >= 0 && b12 >= 0 && b22 >= 0 { cov |= 4 }
										if b03 >= 0 && b13 >= 0 && b23 >= 0 { cov |= 8 }
										mask &= cov
									}
									if mask != 0 {
										r.visWriteQuadGo(tri, mat, sc, visID, alphaCut, &tDepth, &tVis, tileX0, tileY0, qx, qy, b00, b10, b20, b01, b11, b21, b02, b12, b22, b03, b13, b23, mask, useAniso, &unfilled)
									}
									b0Cur += step0X * 2; b1Cur += step1X * 2
								}
								rb0 += step0Y * 2; rb1 += step1Y * 2
							}
							blkB0 += step0X * 8; blkB1 += step1X * 8
						}
						blockRowB0 += step0Y * 8; blockRowB1 += step1Y * 8
					}
				} else {
					for qy := y0; qy <= y1; qy += 2 {
						yMask := uint32(0x3)
						if qy+1 <= y1 {
							yMask = 0xF
						}
						b0Cur, b1Cur := rowB0, rowB1
						for qx := x0; qx <= x1; qx += 2 {
							xMask := uint32(0x5)
							if qx+1 <= x1 {
								xMask = 0xF
							}
							b00, b10, b20 := b0Cur, b1Cur, 1.0-b0Cur-b1Cur
							b01, b11, b21 := b0Cur+step0X, b1Cur+step1X, 1.0-(b0Cur+step0X)-(b1Cur+step1X)
							b02, b12, b22 := b0Cur+step0Y, b1Cur+step1Y, 1.0-(b0Cur+step0Y)-(b1Cur+step1Y)
							b03, b13, b23 := b01+step0Y, b11+step1Y, 1.0-(b01+step0Y)-(b11+step1Y)
							var cov uint32
							if b00 >= 0 && b10 >= 0 && b20 >= 0 { cov |= 1 }
							if b01 >= 0 && b11 >= 0 && b21 >= 0 { cov |= 2 }
							if b02 >= 0 && b12 >= 0 && b22 >= 0 { cov |= 4 }
							if b03 >= 0 && b13 >= 0 && b23 >= 0 { cov |= 8 }
							mask := xMask & yMask & cov
							if mask != 0 {
								r.visWriteQuadGo(tri, mat, sc, visID, alphaCut, &tDepth, &tVis, tileX0, tileY0, qx, qy, b00, b10, b20, b01, b11, b21, b02, b12, b22, b03, b13, b23, mask, useAniso, &unfilled)
							}
							b0Cur += step0X * 2; b1Cur += step1X * 2
						}
						rowB0 += step0Y * 2; rowB1 += step1Y * 2
					}
				}
				if unfilled == 0 {
					trisSinceHiZ++
					if tileMaxZ >= 1.0 || trisSinceHiZ >= 64 {
						tileMaxZ = computeTileMaxZGo(&tDepth, tw, th)
						trisSinceHiZ = 0
					}
				}
			}
			nodeIdx = node.Next
		}
	}

	// Phase B: Exact 1.0x Single Shade Pass (sky already cleared in Pass 1!)
	dispatchShade := func(visID uint32, qx, qy int32, mask uint32) {
		ci := visID >> 24
		li := visID & 0x00FFFFFF
		tri := &r.Chunks[ci].Tris[li]
		mat := &sc.Materials[tri.MaterialIndex]
		r.shadeVisQuadImpl(tri, mat, sc, qx, qy, mask, useAniso, useNorm)
	}
	for ly := 0; ly < th; ly += 2 {
		yMask := uint32(0x3)
		if ly+1 < th {
			yMask = 0xF
		}
		qy := tileY0 + int32(ly)
		row0 := ly << 5
		row1 := (ly + 1) << 5
		for lx := 0; lx < tw; lx += 2 {
			xMask := uint32(0x5)
			if lx+1 < tw {
				xMask = 0xF
			}
			valid := xMask & yMask
			qx := tileX0 + int32(lx)
			id0 := tVis[row0+lx]
			id1 := visEmpty
			if (valid & 2) != 0 { id1 = tVis[row0+lx+1] }
			id2 := visEmpty
			if (valid & 4) != 0 { id2 = tVis[row1+lx] }
			id3 := visEmpty
			if (valid & 8) != 0 { id3 = tVis[row1+lx+1] }
			if (id0 & id1 & id2 & id3) == visEmpty {
				continue
			}
			if id0 != visEmpty && ((valid&2) == 0 || id1 == id0) && ((valid&4) == 0 || id2 == id0) && ((valid&8) == 0 || id3 == id0) {
				dispatchShade(id0, qx, qy, valid)
				continue
			}
			ids := [4]uint32{id0, id1, id2, id3}
			rem := valid
			for p := 0; p < 4; p++ {
				if (rem & (1 << p)) == 0 {
					continue
				}
				tid := ids[p]
				if tid == visEmpty {
					rem &^= 1 << p
					continue
				}
				sub := uint32(1 << p)
				for q := p + 1; q < 4; q++ {
					if (rem&(1<<q)) != 0 && ids[q] == tid {
						sub |= 1 << q
					}
				}
				rem &^= sub
				dispatchShade(tid, qx, qy, sub)
			}
		}
	}
}

/* -------------------------------------------------------------------------
 * Pass 7: FXAA Post-Process (16-row bands + 3-row L1d luma rolling buf)
 * ------------------------------------------------------------------------- */
func rgbLuma(r, g, b float32) float32 {
	return 0.299*r + 0.587*g + 0.114*b
}

func computeLumaRow(row, w int, cr, cg, cb, dst []float32) {
	rRow := cr[row : row+w]
	gRow := cg[row : row+w]
	bRow := cb[row : row+w]
	dRow := dst[:w]
	for x := 0; x < w; x++ {
		dRow[x] = 0.299*rRow[x] + 0.587*gRow[x] + 0.114*bRow[x]
	}
}

func (r *Renderer) fxaaBandScalar(bandIdx uint32) {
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
			for x := 0; x < w; x++ {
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
		computeLumaRow((yStart-1)*w, w, cr, cg, cb, lPrev)
	}
	computeLumaRow(yStart*w, w, cr, cg, cb, lCurr)
	if yStart+1 < h {
		computeLumaRow((yStart+1)*w, w, cr, cg, cb, lNext)
	}

	fwM1 := int32(w - 1)
	fhM1 := int32(h - 1)

	for y := yStart; y < yEnd; y++ {
		row := y * w
		outOff := y * stridePx
		rRow := cr[row : row+w]
		gRow := cg[row : row+w]
		bRow := cb[row : row+w]
		outRow := dst[outOff : outOff+w]

		if y == 0 || y+1 >= h {
			for x := 0; x < w; x++ {
				outRow[x] = r.packGammaRGBA(rRow[x], gRow[x], bRow[x])
			}
		} else {
			outRow[0] = r.packGammaRGBA(rRow[0], gRow[0], bRow[0])
			fy := float32(y)
			for x := 1; x+1 < w; x++ {
				rc, gc, bc := rRow[x], gRow[x], bRow[x]
				lc := lCurr[x]
				lnw := lPrev[x-1]
				lne := lPrev[x+1]
				lsw := lNext[x-1]
				lse := lNext[x+1]

				lMin := minF32(lc, minF32(minF32(lnw, lne), minF32(lsw, lse)))
				lMax := maxF32(lc, maxF32(maxF32(lnw, lne), maxF32(lsw, lse)))
				rng := lMax - lMin

				fr, fg, fb := rc, gc, bc
				if rng > maxF32(0.0312, lMax*0.125) {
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
				computeLumaRow((y+2)*w, w, cr, cg, cb, lNext)
			}
		}
	}
}

/* -------------------------------------------------------------------------
 * Top-level Frame Entry Point
 * ------------------------------------------------------------------------- */
func (r *Renderer) RenderFrame(sc *Scene, hdr *RbShmHeader, pool *ThreadPool, dstU32 []uint32, stats *RenderStats) {
	tStart := time.Now()

	// 1. Parallel clear
	pool.ParallelFor(r.clearBands, r.clearJobFn)
	tClear := time.Now()

	// 2. Camera matrices + SoA vertex transform for ALL meshes
	eye := Vec3{hdr.CamPos[0], hdr.CamPos[1], hdr.CamPos[2]}
	target := Vec3{hdr.CamTarget[0], hdr.CamTarget[1], hdr.CamTarget[2]}
	up := Vec3{hdr.CamUp[0], hdr.CamUp[1], hdr.CamUp[2]}
	aspect := float32(r.Width) / float32(r.Height)
	const zNear float32 = 0.1
	const zFar float32 = 100.0

	view := mat4LookAt(eye, target, up)
	proj := mat4Perspective(hdr.FovYRad, aspect, zNear, zFar)
	vp := mat4Mul(proj, view)

	for mi := range sc.Meshes {
		vo := r.MeshVoff[mi]
		transformMeshVertsImpl(&sc.Meshes[mi], vp, r.ClipX[vo:], r.ClipY[vo:], r.ClipZ[vo:], r.ClipW[vo:])
	}

	// 3. Single fused geom_bin dispatch (5 -> 3 pool wakes!)
	r.curScene = sc
	r.curZNear = zNear
	pool.ParallelFor(r.ChunkCount, r.geomBinJobFn)

	var submitted, surviving uint32
	for ci := uint32(0); ci < r.ChunkCount; ci++ {
		submitted += r.Chunks[ci].Submitted
		surviving += r.Chunks[ci].TriCount
	}
	tGeom := time.Now()

	// Pre-normalize directional lights once per frame
	r.LightCount = uint32(len(sc.Lights))
	for li := range sc.Lights {
		src := &sc.Lights[li]
		dst := &r.Lights[li]
		dst.Type = src.Type
		dst.CR = src.Color[0]
		dst.CG = src.Color[1]
		dst.CB = src.Color[2]
		dst.Intensity = src.Intensity
		if src.Type == rbLightDirectional {
			d := vec3Normalize(Vec3{src.PosOrDir[0], src.PosOrDir[1], src.PosOrDir[2]})
			dst.PX, dst.PY, dst.PZ = d.X, d.Y, d.Z
		} else {
			dst.PX, dst.PY, dst.PZ = src.PosOrDir[0], src.PosOrDir[1], src.PosOrDir[2]
		}
	}

	// 4-6. Tile-parallel 2x2 quad rasterization + aniso + normal map + lighting
	r.curCamPos = eye
	r.curPassFlags = hdr.PassFlags
	pool.ParallelFor(r.TileCount, r.rasterJobFn)
	tRaster := time.Now()

	// 7. FXAA post-process -> SHM packed uint32 RGBA8
	r.curDstU32 = dstU32
	r.curFXAA = (hdr.PassFlags & rbPassFXAA) != 0
	pool.ParallelFor(r.fxaaBands, r.fxaaJobFn)
	tFXAA := time.Now()

	if stats != nil {
		stats.ClearNS = uint64(tClear.Sub(tStart).Nanoseconds())
		stats.GeomNS = uint64(tGeom.Sub(tClear).Nanoseconds())
		stats.RasterNS = uint64(tRaster.Sub(tGeom).Nanoseconds())
		stats.FXAANS = uint64(tFXAA.Sub(tRaster).Nanoseconds())
		stats.TotalNS = uint64(tFXAA.Sub(tStart).Nanoseconds())
		stats.ArenaPeakBytes = uint64(surviving) * 208
		stats.TrisSubmitted = submitted
		stats.TrisSurviving = surviving
	}
}
