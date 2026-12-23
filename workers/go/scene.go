package main

import (
	"fmt"
	"math/bits"
	"os"
)

const rbMaxMips = 16

// MeshSoA holds flat Structure-of-Arrays mesh attributes.
// Zero pointers inside elements -> zero GC scanning cost.
type MeshSoA struct {
	VertexCount   uint32
	IndexCount    uint32
	MaterialIndex uint32

	PosX []float32
	PosY []float32
	PosZ []float32

	NormX []float32
	NormY []float32
	NormZ []float32

	TanX []float32
	TanY []float32
	TanZ []float32
	TanW []float32

	UvU []float32
	UvV []float32

	Indices []uint32

	AABBMin [3]float32
	AABBMax [3]float32
}

// TextureMip holds one mip level as packed RGBA8 uint32 texels (R in bits 0..7, A in bits 24..31).
type TextureMip struct {
	Pixels []uint32
	Width  int32
	Height int32
	WMask  int32 // width - 1 when power-of-2, else 0
	HMask  int32 // height - 1 when power-of-2, else 0
	WShift uint32
	IsPow2 bool
}

// Texture holds a texture and its precomputed mip chain.
type Texture struct {
	Width    uint32
	Height   uint32
	MipCount uint32
	IsPow2   bool
	Mips     [rbMaxMips]TextureMip
}

// Material holds flat material descriptors.
type Material struct {
	AlbedoTex   int32
	NormalTex   int32
	EmissiveTex int32
	Flags       uint32
	BaseColor   [4]float32
}

// Light holds a scene light descriptor.
type Light struct {
	Type      uint32
	Intensity float32
	Radius    float32
	PosOrDir  [3]float32
	Color     [3]float32
}

// Scene holds the entire loaded .rbscene asset in flat SoA slices.
type Scene struct {
	Meshes    []MeshSoA
	Materials []Material
	Textures  []Texture
	Lights    []Light

	MaxVertexCount  uint32
	TotalIndexCount uint32
}

func isPow2U32(v uint32) bool {
	return v > 0 && (v&(v-1)) == 0
}

func readF32Slice(data []byte, off uint64, count uint32) []float32 {
	out := make([]float32, count)
	base := int(off)
	for i := uint32(0); i < count; i++ {
		out[i] = readF32LE(data, base+int(i)*4)
	}
	return out
}

func readU32Slice(data []byte, off uint64, count uint32) []uint32 {
	out := make([]uint32, count)
	base := int(off)
	for i := uint32(0); i < count; i++ {
		out[i] = readU32LE(data, base+int(i)*4)
	}
	return out
}

// loadScene loads a .rbscene binary file into flat Go SoA slices.
// The temporary raw file buffer is discarded after parsing so steady-state RSS stays lean.
func loadScene(path string) (*Scene, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read scene %q: %w", path, err)
	}
	if len(data) < rbSceneHeaderSize {
		return nil, fmt.Errorf("scene %q too small (%d bytes)", path, len(data))
	}

	magic := readU32LE(data, 0)
	version := readU32LE(data, 4)
	if magic != rbSceneMagic || version != rbSceneVersion {
		return nil, fmt.Errorf("scene %q invalid magic/version (0x%08x / %d)", path, magic, version)
	}

	meshCount := readU32LE(data, 8)
	matCount := readU32LE(data, 12)
	texCount := readU32LE(data, 16)
	lightCount := readU32LE(data, 20)
	fileSize := readU64LE(data, 32)
	meshesOff := readU64LE(data, 40)
	matsOff := readU64LE(data, 48)
	texsOff := readU64LE(data, 56)
	lightsOff := readU64LE(data, 64)

	if uint64(len(data)) < fileSize {
		return nil, fmt.Errorf("scene %q truncated (got %d, header %d)", path, len(data), fileSize)
	}

	sc := &Scene{
		Meshes:    make([]MeshSoA, meshCount),
		Materials: make([]Material, matCount),
		Textures:  make([]Texture, texCount),
		Lights:    make([]Light, lightCount),
	}

	// Materials
	for i := uint32(0); i < matCount; i++ {
		off := int(matsOff) + int(i)*rbSceneMaterialSize
		sc.Materials[i] = Material{
			AlbedoTex:   readI32LE(data, off+0),
			NormalTex:   readI32LE(data, off+4),
			EmissiveTex: readI32LE(data, off+8),
			Flags:       readU32LE(data, off+12),
			BaseColor: [4]float32{
				readF32LE(data, off+16),
				readF32LE(data, off+20),
				readF32LE(data, off+24),
				readF32LE(data, off+28),
			},
		}
	}

	// Textures & precomputed mip chains
	for i := uint32(0); i < texCount; i++ {
		off := int(texsOff) + int(i)*rbSceneTextureSize
		w := readU32LE(data, off+0)
		h := readU32LE(data, off+4)
		mipCount := readU32LE(data, off+8)
		dataOff := readU64LE(data, off+16)
		if mipCount > rbMaxMips {
			mipCount = rbMaxMips
		}

		tex := Texture{
			Width:    w,
			Height:   h,
			MipCount: mipCount,
			IsPow2:   isPow2U32(w) && isPow2U32(h),
		}

		mw := w
		mh := h
		curOff := dataOff
		for m := uint32(0); m < mipCount; m++ {
			pxCount := mw * mh
			pixels := readU32Slice(data, curOff, pxCount)
			curOff += uint64(pxCount) * 4

			mipPow2 := isPow2U32(mw) && isPow2U32(mh)
			var wMask, hMask int32
			var wShift uint32
			if mipPow2 {
				wMask = int32(mw - 1)
				hMask = int32(mh - 1)
				wShift = uint32(bits.TrailingZeros32(mw))
			}

			tex.Mips[m] = TextureMip{
				Pixels: pixels,
				Width:  int32(mw),
				Height: int32(mh),
				WMask:  wMask,
				HMask:  hMask,
				WShift: wShift,
				IsPow2: mipPow2,
			}

			if mw > 1 {
				mw >>= 1
			}
			if mh > 1 {
				mh >>= 1
			}
		}
		sc.Textures[i] = tex
	}

	// Meshes (SoA)
	for i := uint32(0); i < meshCount; i++ {
		off := int(meshesOff) + int(i)*rbSceneMeshSize
		vc := readU32LE(data, off+0)
		ic := readU32LE(data, off+4)
		matIdx := readU32LE(data, off+8)

		m := MeshSoA{
			VertexCount:   vc,
			IndexCount:    ic,
			MaterialIndex: matIdx,
			PosX:          readF32Slice(data, readU64LE(data, off+16), vc),
			PosY:          readF32Slice(data, readU64LE(data, off+24), vc),
			PosZ:          readF32Slice(data, readU64LE(data, off+32), vc),
			NormX:         readF32Slice(data, readU64LE(data, off+40), vc),
			NormY:         readF32Slice(data, readU64LE(data, off+48), vc),
			NormZ:         readF32Slice(data, readU64LE(data, off+56), vc),
			TanX:          readF32Slice(data, readU64LE(data, off+64), vc),
			TanY:          readF32Slice(data, readU64LE(data, off+72), vc),
			TanZ:          readF32Slice(data, readU64LE(data, off+80), vc),
			TanW:          readF32Slice(data, readU64LE(data, off+88), vc),
			UvU:           readF32Slice(data, readU64LE(data, off+96), vc),
			UvV:           readF32Slice(data, readU64LE(data, off+104), vc),
			Indices:       readU32Slice(data, readU64LE(data, off+112), ic),
			AABBMin: [3]float32{
				readF32LE(data, off+120),
				readF32LE(data, off+124),
				readF32LE(data, off+128),
			},
			AABBMax: [3]float32{
				readF32LE(data, off+132),
				readF32LE(data, off+136),
				readF32LE(data, off+140),
			},
		}

		if vc > sc.MaxVertexCount {
			sc.MaxVertexCount = vc
		}
		sc.TotalIndexCount += ic
		sc.Meshes[i] = m
	}

	// Lights
	for i := uint32(0); i < lightCount; i++ {
		off := int(lightsOff) + int(i)*rbSceneLightSize
		sc.Lights[i] = Light{
			Type:      readU32LE(data, off+0),
			Intensity: readF32LE(data, off+4),
			Radius:    readF32LE(data, off+8),
			PosOrDir: [3]float32{
				readF32LE(data, off+16),
				readF32LE(data, off+20),
				readF32LE(data, off+24),
			},
			Color: [3]float32{
				readF32LE(data, off+32),
				readF32LE(data, off+36),
				readF32LE(data, off+40),
			},
		}
	}

	return sc, nil
}
