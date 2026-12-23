package main

import (
	"encoding/binary"
	"math"
)

const (
	rbShmMagic   uint32 = 0x4B4D4252 // "RBMK" little-endian
	rbShmVersion uint32 = 1
	rbAlignBytes uint64 = 64

	rbFlagRun      uint32 = 1 << 0
	rbFlagHeadless uint32 = 1 << 1
	rbFlagReset    uint32 = 1 << 2
	rbFlagQuit     uint32 = 1 << 3

	rbCmdRender uint32 = 1
	rbCmdQuit   uint32 = 2

	rbAckDone  uint32 = 1
	rbAckError uint32 = 2

	// Debug pass toggles (passed in RbShmHeader.pass_flags)
	rbPassAniso     uint32 = 1 << 0
	rbPassNormalMap uint32 = 1 << 1
	rbPassFXAA      uint32 = 1 << 2
	rbPassAlpha     uint32 = 1 << 3
	rbPassDefault   uint32 = rbPassAniso | rbPassNormalMap | rbPassFXAA | rbPassAlpha

	// .rbscene binary asset format constants
	rbSceneMagic   uint32 = 0x43534252 // "RBSC" little-endian
	rbSceneVersion uint32 = 1

	rbMatAlphaCutout uint32 = 1 << 0
	rbMatDoubleSided uint32 = 1 << 1

	rbLightDirectional uint32 = 0
	rbLightPoint       uint32 = 1

	// Struct sizes (exact match with protocol/rb_protocol.h)
	rbShmHeaderSize     = 256
	rbCmdSize           = 32
	rbAckSize           = 64
	rbSceneHeaderSize   = 80
	rbSceneMaterialSize = 32
	rbSceneTextureSize  = 32
	rbSceneMeshSize     = 152
	rbSceneLightSize    = 48
)

// RbShmHeader mirrors protocol/rb_protocol.h RbShmHeader (exact 256 bytes, 64B aligned).
type RbShmHeader struct {
	Magic        uint32
	Version      uint32
	Width        uint32
	Height       uint32
	Stride       uint32
	ActiveBuffer uint32
	Flags        uint32
	PassFlags    uint32

	FrameIndex uint64
	FB0Offset  uint64
	FB1Offset  uint64
	TotalSize  uint64

	SimTimeSec float32
	FovYRad    float32
	CamPos     [3]float32
	CamTarget  [3]float32
	CamUp      [3]float32
	Threads    uint32

	WorkerPID            uint32
	Pad0                 uint32
	WorkerRenderNS       uint64
	WorkerArenaPeakBytes uint64

	Reserved [256 - 136]byte
}

// RbCmd mirrors protocol/rb_protocol.h RbCmd (exact 32 bytes).
type RbCmd struct {
	Type        uint32
	WriteBufIdx uint32
	FrameIndex  uint64
	Reserved    [2]uint64
}

// RbAck mirrors protocol/rb_protocol.h RbAck (exact 64 bytes).
type RbAck struct {
	Type           uint32
	WriteBufIdx    uint32
	FrameIndex     uint64
	TotalNS        uint64
	ClearNS        uint64
	GeomNS         uint64
	RasterNS       uint64
	FXAANS         uint64
	ArenaPeakBytes uint64
}

func readU32LE(b []byte, off int) uint32 {
	return binary.LittleEndian.Uint32(b[off : off+4])
}

func readI32LE(b []byte, off int) int32 {
	return int32(binary.LittleEndian.Uint32(b[off : off+4]))
}

func readU64LE(b []byte, off int) uint64 {
	return binary.LittleEndian.Uint64(b[off : off+8])
}

func readF32LE(b []byte, off int) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(b[off : off+4]))
}

func encodeAckLE(buf []byte, ack *RbAck) {
	binary.LittleEndian.PutUint32(buf[0:4], ack.Type)
	binary.LittleEndian.PutUint32(buf[4:8], ack.WriteBufIdx)
	binary.LittleEndian.PutUint64(buf[8:16], ack.FrameIndex)
	binary.LittleEndian.PutUint64(buf[16:24], ack.TotalNS)
	binary.LittleEndian.PutUint64(buf[24:32], ack.ClearNS)
	binary.LittleEndian.PutUint64(buf[32:40], ack.GeomNS)
	binary.LittleEndian.PutUint64(buf[40:48], ack.RasterNS)
	binary.LittleEndian.PutUint64(buf[48:56], ack.FXAANS)
	binary.LittleEndian.PutUint64(buf[56:64], ack.ArenaPeakBytes)
}

func decodeCmdLE(buf []byte, cmd *RbCmd) {
	cmd.Type = binary.LittleEndian.Uint32(buf[0:4])
	cmd.WriteBufIdx = binary.LittleEndian.Uint32(buf[4:8])
	cmd.FrameIndex = binary.LittleEndian.Uint64(buf[8:16])
}
