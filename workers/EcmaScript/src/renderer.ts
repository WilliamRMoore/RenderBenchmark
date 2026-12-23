// High-throughput ECMAScript (V8) software 3D renderer.
//
// Designed for V8 TurboFan speed (NOT a line-by-line C++ port):
// - Flattened SoA ScreenTri pools inside SharedArrayBuffer (zero JS objects).
// - Flat Int32Array TileBinNode pools (64 ints = 256B per node, -1 sentinel).
// - Module-scoped scalar scratch registers for texel sampling & aniso params
//   (zero returned objects/tuples in any hot helper).
// - Packed Uint32Array texel loads + integer fixed-point bilinear blending
//   using Math.imul(), accumulating all 1-8 aniso taps as integers.
// - True Early-Z using plain scalar locals before 1/w divide & aniso setup.
// - Monomorphic specialized triangle loops dispatched once per triangle.
// - Exact --threads 1 inline path (zero Atomics); lock-free per-chunk MT bins.
// - Row-parallel FXAA writing packed RGBA8 directly into SHM Uint32Array.

import { Arena, arenaAllocFloat32, arenaAllocInt32, arenaAllocUint32 } from "./arena";
import {
  clampF,
  clampI,
  fastFloorI32,
  fastLog2,
  mat4LookAt,
  mat4Mul,
  mat4Perspective,
  maxF,
  minF,
  saturate,
} from "./math";
import {
  RB_LIGHT_DIRECTIONAL,
  RB_MAT_ALPHA_CUTOUT,
  RB_MAT_DOUBLE_SIDED,
  RB_PASS_ALPHA,
  RB_PASS_ANISO,
  RB_PASS_FXAA,
  RB_PASS_NORMALMAP,
} from "./protocol";
import { Scene, Texture, TextureMip } from "./scene";
import { FrameParams } from "./shm_client";
import {
  JOB_FXAA,
  JOB_GEOM_BIN,
  JOB_RASTER,
  ThreadPool,
  poolDispatch,
} from "./thread_pool";

export const RB_TILE_SIZE = 32;
const BIN_NODE_INTS = 64; // 256 bytes exact: [count, idx0..idx61, nextNodeIdx]
const BIN_NODE_TRIS = 62;
const BIN_NODE_NEXT = 63;

const INV_255_FIXED16 = 1.0 / (255.0 * 65536.0);
const Z_NEAR = 0.1;
const Z_FAR = 100.0;

// Shared layout metadata stored at rendererLayoutOffset (Int32Array).
const LAYOUT_SLOTS = 64;
const L_WIDTH = 0;
const L_HEIGHT = 1;
const L_TILES_X = 2;
const L_TILES_Y = 3;
const L_TILE_COUNT = 4;
const L_CHUNK_COUNT = 5;
const L_TOTAL_VERTS = 6;
const L_CHUNK_TRI_CAP = 7;
const L_CHUNK_NODE_CAP = 8;
const L_DEPTH_OFF = 9;
const L_CR_OFF = 10;
const L_CG_OFF = 11;
const L_CB_OFF = 12;
const L_CLIP_X_OFF = 13;
const L_CLIP_Y_OFF = 14;
const L_CLIP_Z_OFF = 15;
const L_CLIP_W_OFF = 16;
const L_MESH_VOFF_OFF = 17;
const L_LIGHT_DATA_OFF = 18;
const L_LIGHT_TYPE_OFF = 19;
const L_CAM_DATA_OFF = 20;
const L_CHUNKS_BASE_OFF = 21;
const L_CHUNK_STRIDE_BYTES = 22;
const L_ARENA_PEAK_BYTES = 23;

// Fixed number of Float32/Int32/Uint32 arrays per ScreenTri SoA chunk.
const TRI_FLOAT_ARRAYS = 47;
// PreparedLight stride: px, py, pz, cr, cg, cb, intensity (7 floats per light)
const LIGHT_FLOAT_STRIDE = 7;
// Cam data: camPosX, camPosY, camPosZ, lightCount (4 floats)
const CAM_DATA_FLOATS = 4;

export interface ChunkSoA {
  triCap: number;
  nodeCap: number;
  // Counters stored in SharedArrayBuffer: [triCount, nodeCount, submitted]
  counters: Int32Array;
  binHead: Int32Array;
  binTail: Int32Array;
  binNodes: Int32Array;

  sx0: Float32Array; sy0: Float32Array; sz0: Float32Array;
  sx1: Float32Array; sy1: Float32Array; sz1: Float32Array;
  sx2: Float32Array; sy2: Float32Array; sz2: Float32Array;
  iw0: Float32Array; iw1: Float32Array; iw2: Float32Array;
  u0: Float32Array; v0: Float32Array;
  u1: Float32Array; v1: Float32Array;
  u2: Float32Array; v2: Float32Array;
  wx0: Float32Array; wy0: Float32Array; wz0: Float32Array;
  wx1: Float32Array; wy1: Float32Array; wz1: Float32Array;
  wx2: Float32Array; wy2: Float32Array; wz2: Float32Array;
  nx0: Float32Array; ny0: Float32Array; nz0: Float32Array;
  nx1: Float32Array; ny1: Float32Array; nz1: Float32Array;
  nx2: Float32Array; ny2: Float32Array; nz2: Float32Array;
  tx0: Float32Array; ty0: Float32Array; tz0: Float32Array;
  tx1: Float32Array; ty1: Float32Array; tz1: Float32Array;
  tx2: Float32Array; ty2: Float32Array; tz2: Float32Array;
  tanW: Float32Array;
  invArea: Float32Array;

  minX: Int32Array;
  maxX: Int32Array;
  minY: Int32Array;
  maxY: Int32Array;
  matIdx: Uint32Array;
}

export interface RenderStats {
  clearNs: bigint;
  geomNs: bigint;
  rasterNs: bigint;
  fxaaNs: bigint;
  totalNs: bigint;
  arenaPeakBytes: bigint;
  trisSubmitted: number;
  trisSurviving: number;
}

export interface Renderer {
  layoutOffset: number;
  layoutMeta: Int32Array;
  width: number;
  height: number;
  stridePixels: number;
  tilesX: number;
  tilesY: number;
  tileCount: number;
  chunkCount: number;
  totalVerts: number;

  depthBuf: Float32Array;
  colorR: Float32Array;
  colorG: Float32Array;
  colorB: Float32Array;

  clipX: Float32Array;
  clipY: Float32Array;
  clipZ: Float32Array;
  clipW: Float32Array;
  meshVoff: Uint32Array;

  lightData: Float32Array;
  lightType: Uint32Array;
  camData: Float32Array;

  chunks: ChunkSoA[];

  // Main-thread reusable matrix scratch (never allocated per frame)
  matView: Float32Array;
  matProj: Float32Array;
  matVP: Float32Array;
}

// ---------------------------------------------------------------------------
// Unboxed TypedArray scratch registers (ZERO HeapNumber boxing / GC churn!)
//
// In V8, module-scoped `let` floats live in a tagged ScriptContext array slot,
// so EVERY float write allocates a 16-byte HeapNumber on the young-gen heap!
// Storing them in flat Float64Array/Int32Array keeps them completely unboxed.
// ---------------------------------------------------------------------------
const _fScratch = new Float64Array(16);
const SF_R = 0;
const SF_G = 1;
const SF_B = 2;
const SF_A = 3;
const SF_AP_INV_TAPS = 4;
const SF_AP_STEP_U = 5;
const SF_AP_STEP_V = 6;
const SF_AP_START_U = 7;
const SF_AP_START_V = 8;
const SF_IN_U = 9;
const SF_IN_V = 10;
const SF_IN_DU_DX = 11;
const SF_IN_DV_DX = 12;
const SF_IN_DU_DY = 13;
const SF_IN_DV_DY = 14;

const _iScratch = new Int32Array(2);
const SI_AP_MIP = 0;
const SI_AP_TAPS = 1;

// Preallocated near-plane clipper vertex scratch (max 4 output verts × 16 floats)
const _cvIn = new Float32Array(3 * 16);
const _cvOut = new Float32Array(4 * 16);
const _cvSub = new Float32Array(3 * 16);

// ---------------------------------------------------------------------------
// Startup allocation & worker attach (zero-copy over SharedArrayBuffer)
// ---------------------------------------------------------------------------
function align64(n: number): number {
  return (n + 63) & ~63;
}

export function estimateRendererBytes(
  scene: Scene,
  width: number,
  height: number,
  threadCount: number,
): number {
  const pxCount = Math.imul(width, height);
  const tilesX = ((width + RB_TILE_SIZE - 1) / RB_TILE_SIZE) | 0;
  const tilesY = ((height + RB_TILE_SIZE - 1) / RB_TILE_SIZE) | 0;
  const tileCount = Math.imul(tilesX, tilesY);
  const chunks = threadCount < 1 ? 1 : threadCount | 0;

  let totalVerts = 0;
  for (let i = 0; i < scene.meshCount; i++) {
    totalVerts += (scene.meshes[i].vertexCount + 7) & ~7;
  }

  const maxTris = (((scene.totalIndexCount / 3) | 0) * 2 + 1024) | 0;
  const triCap = (((maxTris + chunks - 1) / chunks) | 0) + 256;
  const nodeCap = (((triCap * 6) / BIN_NODE_TRIS) | 0) + tileCount * 2 + 256;

  const metaBytes = align64(LAYOUT_SLOTS * 4);
  const targetBytes = align64(pxCount * 4) * 4;
  const clipBytes = align64(totalVerts * 4) * 4 + align64(Math.max(scene.meshCount, 1) * 4);
  const lightBytes =
    align64(Math.max(scene.lightCount, 1) * LIGHT_FLOAT_STRIDE * 4) +
    align64(Math.max(scene.lightCount, 1) * 4) +
    align64(CAM_DATA_FLOATS * 4);

  const chunkStride =
    align64(16) +
    align64(tileCount * 4) * 2 +
    align64(nodeCap * BIN_NODE_INTS * 4) +
    align64(triCap * 4) * (TRI_FLOAT_ARRAYS + 5);

  return metaBytes + targetBytes + clipBytes + lightBytes + chunkStride * chunks + 4096;
}

function buildChunkViews(
  sab: SharedArrayBuffer,
  baseOff: number,
  tileCount: number,
  triCap: number,
  nodeCap: number,
): ChunkSoA {
  let off = baseOff;
  const takeF32 = (n: number): Float32Array => {
    const a = new Float32Array(sab, off, n);
    off += align64(n * 4);
    return a;
  };
  const takeI32 = (n: number): Int32Array => {
    const a = new Int32Array(sab, off, n);
    off += align64(n * 4);
    return a;
  };
  const takeU32 = (n: number): Uint32Array => {
    const a = new Uint32Array(sab, off, n);
    off += align64(n * 4);
    return a;
  };

  const counters = takeI32(4);
  const binHead = takeI32(tileCount);
  const binTail = takeI32(tileCount);
  const binNodes = takeI32(Math.imul(nodeCap, BIN_NODE_INTS));

  const sx0 = takeF32(triCap), sy0 = takeF32(triCap), sz0 = takeF32(triCap);
  const sx1 = takeF32(triCap), sy1 = takeF32(triCap), sz1 = takeF32(triCap);
  const sx2 = takeF32(triCap), sy2 = takeF32(triCap), sz2 = takeF32(triCap);
  const iw0 = takeF32(triCap), iw1 = takeF32(triCap), iw2 = takeF32(triCap);
  const u0 = takeF32(triCap), v0 = takeF32(triCap);
  const u1 = takeF32(triCap), v1 = takeF32(triCap);
  const u2 = takeF32(triCap), v2 = takeF32(triCap);
  const wx0 = takeF32(triCap), wy0 = takeF32(triCap), wz0 = takeF32(triCap);
  const wx1 = takeF32(triCap), wy1 = takeF32(triCap), wz1 = takeF32(triCap);
  const wx2 = takeF32(triCap), wy2 = takeF32(triCap), wz2 = takeF32(triCap);
  const nx0 = takeF32(triCap), ny0 = takeF32(triCap), nz0 = takeF32(triCap);
  const nx1 = takeF32(triCap), ny1 = takeF32(triCap), nz1 = takeF32(triCap);
  const nx2 = takeF32(triCap), ny2 = takeF32(triCap), nz2 = takeF32(triCap);
  const tx0 = takeF32(triCap), ty0 = takeF32(triCap), tz0 = takeF32(triCap);
  const tx1 = takeF32(triCap), ty1 = takeF32(triCap), tz1 = takeF32(triCap);
  const tx2 = takeF32(triCap), ty2 = takeF32(triCap), tz2 = takeF32(triCap);
  const tanW = takeF32(triCap);
  const invArea = takeF32(triCap);

  const minX = takeI32(triCap);
  const maxX = takeI32(triCap);
  const minY = takeI32(triCap);
  const maxY = takeI32(triCap);
  const matIdx = takeU32(triCap);

  return {
    triCap, nodeCap, counters, binHead, binTail, binNodes,
    sx0, sy0, sz0, sx1, sy1, sz1, sx2, sy2, sz2,
    iw0, iw1, iw2, u0, v0, u1, v1, u2, v2,
    wx0, wy0, wz0, wx1, wy1, wz1, wx2, wy2, wz2,
    nx0, ny0, nz0, nx1, ny1, nz1, nx2, ny2, nz2,
    tx0, ty0, tz0, tx1, ty1, tz1, tx2, ty2, tz2,
    tanW, invArea, minX, maxX, minY, maxY, matIdx,
  };
}

export function createRenderer(
  arena: Arena,
  scene: Scene,
  width: number,
  height: number,
  stridePixels: number,
  threadCount: number,
): Renderer {
  const pxCount = Math.imul(width, height);
  const tilesX = ((width + RB_TILE_SIZE - 1) / RB_TILE_SIZE) | 0;
  const tilesY = ((height + RB_TILE_SIZE - 1) / RB_TILE_SIZE) | 0;
  const tileCount = Math.imul(tilesX, tilesY);
  const chunkCount = threadCount < 1 ? 1 : threadCount | 0;

  let totalVerts = 0;
  for (let i = 0; i < scene.meshCount; i++) {
    totalVerts += (scene.meshes[i].vertexCount + 7) & ~7;
  }

  const maxTris = (((scene.totalIndexCount / 3) | 0) * 2 + 1024) | 0;
  const triCap = (((maxTris + chunkCount - 1) / chunkCount) | 0) + 256;
  const nodeCap = (((triCap * 6) / BIN_NODE_TRIS) | 0) + tileCount * 2 + 256;

  const layoutMeta = arenaAllocInt32(arena, LAYOUT_SLOTS, 64);
  const layoutOffset = layoutMeta.byteOffset;

  const depthBuf = arenaAllocFloat32(arena, pxCount, 64);
  const colorR = arenaAllocFloat32(arena, pxCount, 64);
  const colorG = arenaAllocFloat32(arena, pxCount, 64);
  const colorB = arenaAllocFloat32(arena, pxCount, 64);

  const clipX = arenaAllocFloat32(arena, totalVerts, 64);
  const clipY = arenaAllocFloat32(arena, totalVerts, 64);
  const clipZ = arenaAllocFloat32(arena, totalVerts, 64);
  const clipW = arenaAllocFloat32(arena, totalVerts, 64);
  const meshVoff = arenaAllocUint32(arena, Math.max(scene.meshCount, 1), 64);

  let voff = 0;
  for (let i = 0; i < scene.meshCount; i++) {
    meshVoff[i] = voff >>> 0;
    voff += (scene.meshes[i].vertexCount + 7) & ~7;
  }

  const lightAllocCount = Math.max(scene.lightCount, 1);
  const lightData = arenaAllocFloat32(arena, lightAllocCount * LIGHT_FLOAT_STRIDE, 64);
  const lightType = arenaAllocUint32(arena, lightAllocCount, 64);
  const camData = arenaAllocFloat32(arena, CAM_DATA_FLOATS, 64);

  const chunkStride =
    align64(16) +
    align64(tileCount * 4) * 2 +
    align64(nodeCap * BIN_NODE_INTS * 4) +
    align64(triCap * 4) * (TRI_FLOAT_ARRAYS + 5);

  const chunksBase = align64(arena.baseOffset + arena.offset);
  const chunks: ChunkSoA[] = new Array(chunkCount);
  arena.offset = chunksBase - arena.baseOffset + chunkStride * chunkCount;
  if (arena.offset > arena.capacity) {
    throw new Error(`Renderer arena overflow: need=${arena.offset}, cap=${arena.capacity}`);
  }
  arena.peak = arena.offset;

  for (let ci = 0; ci < chunkCount; ci++) {
    chunks[ci] = buildChunkViews(
      arena.buffer,
      chunksBase + ci * chunkStride,
      tileCount,
      triCap,
      nodeCap,
    );
  }

  layoutMeta[L_WIDTH] = width | 0;
  layoutMeta[L_HEIGHT] = height | 0;
  layoutMeta[L_TILES_X] = tilesX | 0;
  layoutMeta[L_TILES_Y] = tilesY | 0;
  layoutMeta[L_TILE_COUNT] = tileCount | 0;
  layoutMeta[L_CHUNK_COUNT] = chunkCount | 0;
  layoutMeta[L_TOTAL_VERTS] = totalVerts | 0;
  layoutMeta[L_CHUNK_TRI_CAP] = triCap | 0;
  layoutMeta[L_CHUNK_NODE_CAP] = nodeCap | 0;
  layoutMeta[L_DEPTH_OFF] = depthBuf.byteOffset | 0;
  layoutMeta[L_CR_OFF] = colorR.byteOffset | 0;
  layoutMeta[L_CG_OFF] = colorG.byteOffset | 0;
  layoutMeta[L_CB_OFF] = colorB.byteOffset | 0;
  layoutMeta[L_CLIP_X_OFF] = clipX.byteOffset | 0;
  layoutMeta[L_CLIP_Y_OFF] = clipY.byteOffset | 0;
  layoutMeta[L_CLIP_Z_OFF] = clipZ.byteOffset | 0;
  layoutMeta[L_CLIP_W_OFF] = clipW.byteOffset | 0;
  layoutMeta[L_MESH_VOFF_OFF] = meshVoff.byteOffset | 0;
  layoutMeta[L_LIGHT_DATA_OFF] = lightData.byteOffset | 0;
  layoutMeta[L_LIGHT_TYPE_OFF] = lightType.byteOffset | 0;
  layoutMeta[L_CAM_DATA_OFF] = camData.byteOffset | 0;
  layoutMeta[L_CHUNKS_BASE_OFF] = chunksBase | 0;
  layoutMeta[L_CHUNK_STRIDE_BYTES] = chunkStride | 0;
  layoutMeta[L_ARENA_PEAK_BYTES] = arena.peak | 0;

  console.log(
    `Renderer init: ${width}x${height} (${tilesX}x${tilesY} tiles of ${RB_TILE_SIZE}px), ` +
      `${chunkCount} chunk(s), ${(arena.peak / (1024 * 1024)).toFixed(2)} MB`,
  );

  return {
    layoutOffset,
    layoutMeta,
    width,
    height,
    stridePixels,
    tilesX,
    tilesY,
    tileCount,
    chunkCount,
    totalVerts,
    depthBuf,
    colorR,
    colorG,
    colorB,
    clipX,
    clipY,
    clipZ,
    clipW,
    meshVoff,
    lightData,
    lightType,
    camData,
    chunks,
    matView: new Float32Array(16),
    matProj: new Float32Array(16),
    matVP: new Float32Array(16),
  };
}

export function attachRenderer(
  sab: SharedArrayBuffer,
  layoutOffset: number,
  scene: Scene,
  _width: number,
  _height: number,
  stridePixels: number,
  _threadCount: number,
): Renderer {
  const m = new Int32Array(sab, layoutOffset, LAYOUT_SLOTS);
  const width = m[L_WIDTH] | 0;
  const height = m[L_HEIGHT] | 0;
  const tilesX = m[L_TILES_X] | 0;
  const tilesY = m[L_TILES_Y] | 0;
  const tileCount = m[L_TILE_COUNT] | 0;
  const chunkCount = m[L_CHUNK_COUNT] | 0;
  const totalVerts = m[L_TOTAL_VERTS] | 0;
  const triCap = m[L_CHUNK_TRI_CAP] | 0;
  const nodeCap = m[L_CHUNK_NODE_CAP] | 0;
  const pxCount = Math.imul(width, height);
  const lightAllocCount = Math.max(scene.lightCount, 1);

  const chunksBase = m[L_CHUNKS_BASE_OFF] | 0;
  const chunkStride = m[L_CHUNK_STRIDE_BYTES] | 0;
  const chunks: ChunkSoA[] = new Array(chunkCount);
  for (let ci = 0; ci < chunkCount; ci++) {
    chunks[ci] = buildChunkViews(sab, chunksBase + ci * chunkStride, tileCount, triCap, nodeCap);
  }

  return {
    layoutOffset,
    layoutMeta: m,
    width,
    height,
    stridePixels,
    tilesX,
    tilesY,
    tileCount,
    chunkCount,
    totalVerts,
    depthBuf: new Float32Array(sab, m[L_DEPTH_OFF], pxCount),
    colorR: new Float32Array(sab, m[L_CR_OFF], pxCount),
    colorG: new Float32Array(sab, m[L_CG_OFF], pxCount),
    colorB: new Float32Array(sab, m[L_CB_OFF], pxCount),
    clipX: new Float32Array(sab, m[L_CLIP_X_OFF], totalVerts),
    clipY: new Float32Array(sab, m[L_CLIP_Y_OFF], totalVerts),
    clipZ: new Float32Array(sab, m[L_CLIP_Z_OFF], totalVerts),
    clipW: new Float32Array(sab, m[L_CLIP_W_OFF], totalVerts),
    meshVoff: new Uint32Array(sab, m[L_MESH_VOFF_OFF], Math.max(scene.meshCount, 1)),
    lightData: new Float32Array(sab, m[L_LIGHT_DATA_OFF], lightAllocCount * LIGHT_FLOAT_STRIDE),
    lightType: new Uint32Array(sab, m[L_LIGHT_TYPE_OFF], lightAllocCount),
    camData: new Float32Array(sab, m[L_CAM_DATA_OFF], CAM_DATA_FLOATS),
    chunks,
    matView: new Float32Array(16),
    matProj: new Float32Array(16),
    matVP: new Float32Array(16),
  };
}

// ---------------------------------------------------------------------------
// Pass 1: Clear depth & linear sky-gradient color buffers
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Pass 2 & 3: SoA Vertex Transform + Near-Plane Clip + Lock-Free Tile Binning
// ---------------------------------------------------------------------------
function transformAllMeshes(r: Renderer, scene: Scene, vp: Float32Array): void {
  const m0 = vp[0], m4 = vp[4], m8 = vp[8], m12 = vp[12];
  const m1 = vp[1], m5 = vp[5], m9 = vp[9], m13 = vp[13];
  const m2 = vp[2], m6 = vp[6], m10 = vp[10], m14 = vp[14];
  const m3 = vp[3], m7 = vp[7], m11 = vp[11], m15 = vp[15];

  const clipX = r.clipX;
  const clipY = r.clipY;
  const clipZ = r.clipZ;
  const clipW = r.clipW;

  for (let mi = 0; mi < scene.meshCount; mi = (mi + 1) | 0) {
    const mesh = scene.meshes[mi];
    const vc = mesh.vertexCount | 0;
    const voff = r.meshVoff[mi] | 0;
    const px = mesh.posX;
    const py = mesh.posY;
    const pz = mesh.posZ;

    for (let vi = 0; vi < vc; vi = (vi + 1) | 0) {
      const vx = px[vi];
      const vy = py[vi];
      const vz = pz[vi];
      const dst = (voff + vi) | 0;
      clipX[dst] = m0 * vx + m4 * vy + m8 * vz + m12;
      clipY[dst] = m1 * vx + m5 * vy + m9 * vz + m13;
      clipZ[dst] = m2 * vx + m6 * vy + m10 * vz + m14;
      clipW[dst] = m3 * vx + m7 * vy + m11 * vz + m15;
    }
  }
}

function writeClipVert(
  buf: Float32Array,
  slot: number,
  cx: number, cy: number, cz: number, cw: number,
  wx: number, wy: number, wz: number,
  nx: number, ny: number, nz: number,
  tx: number, ty: number, tz: number, tw: number,
  u: number, v: number,
): void {
  const o = slot << 4;
  buf[o + 0] = cx; buf[o + 1] = cy; buf[o + 2] = cz; buf[o + 3] = cw;
  buf[o + 4] = wx; buf[o + 5] = wy; buf[o + 6] = wz;
  buf[o + 7] = nx; buf[o + 8] = ny; buf[o + 9] = nz;
  buf[o + 10] = tx; buf[o + 11] = ty; buf[o + 12] = tz; buf[o + 13] = tw;
  buf[o + 14] = u; buf[o + 15] = v;
}

function clipTriNearPlane(): number {
  let outCount = 0;
  for (let i = 0; i < 3; i = (i + 1) | 0) {
    const curO = i << 4;
    const prevO = ((i + 2) % 3) << 4;
    const curIn = _cvIn[curO + 3] >= Z_NEAR && _cvIn[curO + 2] >= 0.0;
    const prevIn = _cvIn[prevO + 3] >= Z_NEAR && _cvIn[prevO + 2] >= 0.0;

    if (curIn !== prevIn) {
      const dPrev = _cvIn[prevO + 3] - Z_NEAR;
      const dCur = _cvIn[curO + 3] - Z_NEAR;
      const denom = dPrev - dCur;
      const t = Math.abs(denom) > 1e-6 ? saturate(dPrev / denom) : 0.0;
      if (outCount < 4) {
        const dstO = outCount << 4;
        for (let k = 0; k < 16; k = (k + 1) | 0) {
          _cvOut[dstO + k] = _cvIn[prevO + k] + (_cvIn[curO + k] - _cvIn[prevO + k]) * t;
        }
        _cvOut[dstO + 13] = _cvIn[prevO + 13];
        outCount = (outCount + 1) | 0;
      }
    }
    if (curIn && outCount < 4) {
      const dstO = outCount << 4;
      for (let k = 0; k < 16; k = (k + 1) | 0) {
        _cvOut[dstO + k] = _cvIn[curO + k];
      }
      outCount = (outCount + 1) | 0;
    }
  }
  return outCount;
}

function tileBinPush(ch: ChunkSoA, tileIdx: number, triIdx: number): void {
  const binHead = ch.binHead;
  const binTail = ch.binTail;
  const nodes = ch.binNodes;

  let tail = binTail[tileIdx] | 0;
  let needNode = tail < 0;
  if (!needNode) {
    const tailBase = Math.imul(tail, BIN_NODE_INTS);
    if ((nodes[tailBase] | 0) >= BIN_NODE_TRIS) {
      needNode = true;
    }
  }

  if (needNode) {
    const nodeIdx = ch.counters[1] | 0;
    if (nodeIdx >= ch.nodeCap) return;
    ch.counters[1] = (nodeIdx + 1) | 0;
    const nodeBase = Math.imul(nodeIdx, BIN_NODE_INTS);
    nodes[nodeBase] = 0;
    nodes[nodeBase + BIN_NODE_NEXT] = -1;
    if (tail < 0) {
      binHead[tileIdx] = nodeIdx;
    } else {
      nodes[Math.imul(tail, BIN_NODE_INTS) + BIN_NODE_NEXT] = nodeIdx;
    }
    binTail[tileIdx] = nodeIdx;
    tail = nodeIdx;
  }

  const base = Math.imul(tail, BIN_NODE_INTS);
  const cnt = nodes[base] | 0;
  nodes[base + 1 + cnt] = triIdx | 0;
  nodes[base] = (cnt + 1) | 0;
}

function setupAndBinTri(
  ch: ChunkSoA,
  buf: Float32Array,
  r: Renderer,
  matIdx: number,
  doubleSided: boolean,
): void {
  const triIdx = ch.counters[0] | 0;
  if (triIdx >= ch.triCap) return;

  const fw = r.width;
  const fh = r.height;

  const iw0 = 1.0 / buf[3];
  const iw1 = 1.0 / buf[19];
  const iw2 = 1.0 / buf[35];

  const sx0 = (buf[0] * iw0 * 0.5 + 0.5) * fw;
  const sy0 = (1.0 - (buf[1] * iw0 * 0.5 + 0.5)) * fh;
  const sz0 = buf[2] * iw0;

  const sx1 = (buf[16] * iw1 * 0.5 + 0.5) * fw;
  const sy1 = (1.0 - (buf[17] * iw1 * 0.5 + 0.5)) * fh;
  const sz1 = buf[18] * iw1;

  const sx2 = (buf[32] * iw2 * 0.5 + 0.5) * fw;
  const sy2 = (1.0 - (buf[33] * iw2 * 0.5 + 0.5)) * fh;
  const sz2 = buf[34] * iw2;

  const area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
  if (!doubleSided && area2 >= 0.0) return;
  if (Math.abs(area2) < 1e-4) return;

  const fminX = minF(sx0, minF(sx1, sx2));
  const fmaxX = maxF(sx0, maxF(sx1, sx2));
  const fminY = minF(sy0, minF(sy1, sy2));
  const fmaxY = maxF(sy0, maxF(sy1, sy2));
  if (fmaxX < 0.0 || fminX >= fw || fmaxY < 0.0 || fminY >= fh) return;

  const minX = Math.max(0, fastFloorI32(fminX) & ~1) | 0;
  const minY = Math.max(0, fastFloorI32(fminY) & ~1) | 0;
  const maxX = Math.min((r.width - 1) | 0, Math.ceil(fmaxX) | 0) | 0;
  const maxY = Math.min((r.height - 1) | 0, Math.ceil(fmaxY) | 0) | 0;
  if (minX > maxX || minY > maxY) return;

  ch.sx0[triIdx] = sx0; ch.sy0[triIdx] = sy0; ch.sz0[triIdx] = sz0;
  ch.sx1[triIdx] = sx1; ch.sy1[triIdx] = sy1; ch.sz1[triIdx] = sz1;
  ch.sx2[triIdx] = sx2; ch.sy2[triIdx] = sy2; ch.sz2[triIdx] = sz2;
  ch.iw0[triIdx] = iw0; ch.iw1[triIdx] = iw1; ch.iw2[triIdx] = iw2;

  ch.u0[triIdx] = buf[14] * iw0; ch.v0[triIdx] = buf[15] * iw0;
  ch.u1[triIdx] = buf[30] * iw1; ch.v1[triIdx] = buf[31] * iw1;
  ch.u2[triIdx] = buf[46] * iw2; ch.v2[triIdx] = buf[47] * iw2;

  ch.wx0[triIdx] = buf[4] * iw0; ch.wy0[triIdx] = buf[5] * iw0; ch.wz0[triIdx] = buf[6] * iw0;
  ch.wx1[triIdx] = buf[20] * iw1; ch.wy1[triIdx] = buf[21] * iw1; ch.wz1[triIdx] = buf[22] * iw1;
  ch.wx2[triIdx] = buf[36] * iw2; ch.wy2[triIdx] = buf[37] * iw2; ch.wz2[triIdx] = buf[38] * iw2;

  ch.nx0[triIdx] = buf[7] * iw0; ch.ny0[triIdx] = buf[8] * iw0; ch.nz0[triIdx] = buf[9] * iw0;
  ch.nx1[triIdx] = buf[23] * iw1; ch.ny1[triIdx] = buf[24] * iw1; ch.nz1[triIdx] = buf[25] * iw1;
  ch.nx2[triIdx] = buf[39] * iw2; ch.ny2[triIdx] = buf[40] * iw2; ch.nz2[triIdx] = buf[41] * iw2;

  ch.tx0[triIdx] = buf[10] * iw0; ch.ty0[triIdx] = buf[11] * iw0; ch.tz0[triIdx] = buf[12] * iw0;
  ch.tx1[triIdx] = buf[26] * iw1; ch.ty1[triIdx] = buf[27] * iw1; ch.tz1[triIdx] = buf[28] * iw1;
  ch.tx2[triIdx] = buf[42] * iw2; ch.ty2[triIdx] = buf[43] * iw2; ch.tz2[triIdx] = buf[44] * iw2;

  ch.tanW[triIdx] = buf[13];
  ch.invArea[triIdx] = 1.0 / area2;
  ch.minX[triIdx] = minX;
  ch.maxX[triIdx] = maxX;
  ch.minY[triIdx] = minY;
  ch.maxY[triIdx] = maxY;
  ch.matIdx[triIdx] = matIdx >>> 0;

  ch.counters[0] = (triIdx + 1) | 0;

  const tilesX = r.tilesX | 0;
  const maxTx = (tilesX - 1) | 0;
  const maxTy = (r.tilesY - 1) | 0;
  const tx0 = clampI((minX / RB_TILE_SIZE) | 0, 0, maxTx);
  const tx1 = clampI((maxX / RB_TILE_SIZE) | 0, 0, maxTx);
  const ty0 = clampI((minY / RB_TILE_SIZE) | 0, 0, maxTy);
  const ty1 = clampI((maxY / RB_TILE_SIZE) | 0, 0, maxTy);

  for (let ty = ty0; ty <= ty1; ty = (ty + 1) | 0) {
    const row = Math.imul(ty, tilesX);
    for (let tx = tx0; tx <= tx1; tx = (tx + 1) | 0) {
      tileBinPush(ch, (row + tx) | 0, triIdx);
    }
  }
}

function geomBinSingleChunk(r: Renderer, scene: Scene, chunkIdx: number, chunkCount: number): void {
  const ch = r.chunks[chunkIdx];
  ch.counters[0] = 0;
  ch.counters[1] = 0;
  ch.counters[2] = 0;
  ch.binHead.fill(-1);
  ch.binTail.fill(-1);

  const clipX = r.clipX;
  const clipY = r.clipY;
  const clipZ = r.clipZ;
  const clipW = r.clipW;
  const fw = r.width;
  const fh = r.height;
  const maxXBound = (r.width - 1) | 0;
  const maxYBound = (r.height - 1) | 0;
  const tilesX = r.tilesX | 0;
  const maxTx = (tilesX - 1) | 0;
  const maxTy = (r.tilesY - 1) | 0;
  const triCap = ch.triCap | 0;

  let submitted = 0;
  let triCount = 0;

  for (let mi = 0; mi < scene.meshCount; mi = (mi + 1) | 0) {
    const mesh = scene.meshes[mi];
    const matIdx = mesh.materialIndex | 0;
    const mat = scene.materials[matIdx];
    const doubleSided = (mat.flags & RB_MAT_DOUBLE_SIDED) !== 0;

    const totalTris = (mesh.indexCount / 3) | 0;
    const triStart = ((Math.imul(totalTris, chunkIdx) / chunkCount) | 0);
    const triEnd = ((Math.imul(totalTris, (chunkIdx + 1) | 0) / chunkCount) | 0);
    if (triStart >= triEnd) continue;

    const voff = r.meshVoff[mi] | 0;
    const idx = mesh.indices;
    const px = mesh.posX, py = mesh.posY, pz = mesh.posZ;
    const nx = mesh.normX, ny = mesh.normY, nz = mesh.normZ;
    const tx = mesh.tanX, ty = mesh.tanY, tz = mesh.tanZ, tw = mesh.tanW;
    const u = mesh.uvU, v = mesh.uvV;

    for (let t = triStart; t < triEnd; t = (t + 1) | 0) {
      submitted = (submitted + 1) | 0;
      const ii = Math.imul(t, 3);
      const i0 = idx[ii] | 0;
      const i1 = idx[ii + 1] | 0;
      const i2 = idx[ii + 2] | 0;

      const c0 = (voff + i0) | 0;
      const c1 = (voff + i1) | 0;
      const c2 = (voff + i2) | 0;

      const w0 = clipW[c0], w1 = clipW[c1], w2 = clipW[c2];
      const z0 = clipZ[c0], z1 = clipZ[c1], z2 = clipZ[c2];
      const in0 = w0 >= Z_NEAR && z0 >= 0.0;
      const in1 = w1 >= Z_NEAR && z1 >= 0.0;
      const in2 = w2 >= Z_NEAR && z2 >= 0.0;
      if (!in0 && !in1 && !in2) continue;

      const x0 = clipX[c0], x1 = clipX[c1], x2 = clipX[c2];
      const y0 = clipY[c0], y1 = clipY[c1], y2 = clipY[c2];
      if (x0 < -w0 && x1 < -w1 && x2 < -w2) continue;
      if (x0 > w0 && x1 > w1 && x2 > w2) continue;
      if (y0 < -w0 && y1 < -w1 && y2 < -w2) continue;
      if (y0 > w0 && y1 > w1 && y2 > w2) continue;
      if (z0 > w0 && z1 > w1 && z2 > w2) continue;

      if (in0 && in1 && in2) {
        // Fast path: project, backface-cull & bounds-reject BEFORE touching
        // normals, tangents, UVs, or _cvIn!
        if (triCount >= triCap) continue;
        const iw0 = 1.0 / w0;
        const iw1 = 1.0 / w1;
        const iw2 = 1.0 / w2;
        const sx0 = (x0 * iw0 * 0.5 + 0.5) * fw;
        const sy0 = (1.0 - (y0 * iw0 * 0.5 + 0.5)) * fh;
        const sx1 = (x1 * iw1 * 0.5 + 0.5) * fw;
        const sy1 = (1.0 - (y1 * iw1 * 0.5 + 0.5)) * fh;
        const sx2 = (x2 * iw2 * 0.5 + 0.5) * fw;
        const sy2 = (1.0 - (y2 * iw2 * 0.5 + 0.5)) * fh;

        const area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
        if (!doubleSided && area2 >= 0.0) continue;
        if (area2 < 1e-4 && area2 > -1e-4) continue;

        const fminX = minF(sx0, minF(sx1, sx2));
        const fmaxX = maxF(sx0, maxF(sx1, sx2));
        const fminY = minF(sy0, minF(sy1, sy2));
        const fmaxY = maxF(sy0, maxF(sy1, sy2));
        if (fmaxX < 0.0 || fminX >= fw || fmaxY < 0.0 || fminY >= fh) continue;

        const bMinX = Math.max(0, fastFloorI32(fminX) & ~1) | 0;
        const bMinY = Math.max(0, fastFloorI32(fminY) & ~1) | 0;
        const bMaxX = Math.min(maxXBound, (fmaxX + 0.9999) | 0) | 0;
        const bMaxY = Math.min(maxYBound, (fmaxY + 0.9999) | 0) | 0;
        if (bMinX > bMaxX || bMinY > bMaxY) continue;

        const triIdx = triCount;
        triCount = (triCount + 1) | 0;

        ch.sx0[triIdx] = sx0; ch.sy0[triIdx] = sy0; ch.sz0[triIdx] = z0 * iw0;
        ch.sx1[triIdx] = sx1; ch.sy1[triIdx] = sy1; ch.sz1[triIdx] = z1 * iw1;
        ch.sx2[triIdx] = sx2; ch.sy2[triIdx] = sy2; ch.sz2[triIdx] = z2 * iw2;
        ch.iw0[triIdx] = iw0; ch.iw1[triIdx] = iw1; ch.iw2[triIdx] = iw2;

        ch.u0[triIdx] = u[i0] * iw0; ch.v0[triIdx] = v[i0] * iw0;
        ch.u1[triIdx] = u[i1] * iw1; ch.v1[triIdx] = v[i1] * iw1;
        ch.u2[triIdx] = u[i2] * iw2; ch.v2[triIdx] = v[i2] * iw2;

        ch.wx0[triIdx] = px[i0] * iw0; ch.wy0[triIdx] = py[i0] * iw0; ch.wz0[triIdx] = pz[i0] * iw0;
        ch.wx1[triIdx] = px[i1] * iw1; ch.wy1[triIdx] = py[i1] * iw1; ch.wz1[triIdx] = pz[i1] * iw1;
        ch.wx2[triIdx] = px[i2] * iw2; ch.wy2[triIdx] = py[i2] * iw2; ch.wz2[triIdx] = pz[i2] * iw2;

        ch.nx0[triIdx] = nx[i0] * iw0; ch.ny0[triIdx] = ny[i0] * iw0; ch.nz0[triIdx] = nz[i0] * iw0;
        ch.nx1[triIdx] = nx[i1] * iw1; ch.ny1[triIdx] = ny[i1] * iw1; ch.nz1[triIdx] = nz[i1] * iw1;
        ch.nx2[triIdx] = nx[i2] * iw2; ch.ny2[triIdx] = ny[i2] * iw2; ch.nz2[triIdx] = nz[i2] * iw2;

        ch.tx0[triIdx] = tx[i0] * iw0; ch.ty0[triIdx] = ty[i0] * iw0; ch.tz0[triIdx] = tz[i0] * iw0;
        ch.tx1[triIdx] = tx[i1] * iw1; ch.ty1[triIdx] = ty[i1] * iw1; ch.tz1[triIdx] = tz[i1] * iw1;
        ch.tx2[triIdx] = tx[i2] * iw2; ch.ty2[triIdx] = ty[i2] * iw2; ch.tz2[triIdx] = tz[i2] * iw2;

        ch.tanW[triIdx] = tw[i0];
        ch.invArea[triIdx] = 1.0 / area2;
        ch.minX[triIdx] = bMinX;
        ch.maxX[triIdx] = bMaxX;
        ch.minY[triIdx] = bMinY;
        ch.maxY[triIdx] = bMaxY;
        ch.matIdx[triIdx] = matIdx >>> 0;

        const btx0 = clampI(bMinX >>> 5, 0, maxTx);
        const btx1 = clampI(bMaxX >>> 5, 0, maxTx);
        const bty0 = clampI(bMinY >>> 5, 0, maxTy);
        const bty1 = clampI(bMaxY >>> 5, 0, maxTy);
        for (let tyI = bty0; tyI <= bty1; tyI = (tyI + 1) | 0) {
          const row = Math.imul(tyI, tilesX);
          for (let txI = btx0; txI <= btx1; txI = (txI + 1) | 0) {
            tileBinPush(ch, (row + txI) | 0, triIdx);
          }
        }
      } else {
        ch.counters[0] = triCount;
        writeClipVert(_cvIn, 0, x0, y0, z0, w0, px[i0], py[i0], pz[i0], nx[i0], ny[i0], nz[i0], tx[i0], ty[i0], tz[i0], tw[i0], u[i0], v[i0]);
        writeClipVert(_cvIn, 1, x1, y1, z1, w1, px[i1], py[i1], pz[i1], nx[i1], ny[i1], nz[i1], tx[i1], ty[i1], tz[i1], tw[i1], u[i1], v[i1]);
        writeClipVert(_cvIn, 2, x2, y2, z2, w2, px[i2], py[i2], pz[i2], nx[i2], ny[i2], nz[i2], tx[i2], ty[i2], tz[i2], tw[i2], u[i2], v[i2]);
        const n = clipTriNearPlane();
        for (let k = 1; k + 1 < n; k = (k + 1) | 0) {
          const o1 = k << 4;
          const o2 = (k + 1) << 4;
          for (let j = 0; j < 16; j = (j + 1) | 0) {
            _cvSub[j] = _cvOut[j];
            _cvSub[16 + j] = _cvOut[o1 + j];
            _cvSub[32 + j] = _cvOut[o2 + j];
          }
          setupAndBinTri(ch, _cvSub, r, matIdx, doubleSided);
        }
        triCount = ch.counters[0] | 0;
      }
    }
  }

  ch.counters[0] = triCount;
  ch.counters[2] = submitted;
}

export function geomBinDrainJob(
  r: Renderer,
  scene: Scene,
  _threadIdx: number,
  chunkCount: number,
  _passFlags: number,
  ctrl: Int32Array,
  nextSlot: number,
): void {
  for (;;) {
    const ci = Atomics.add(ctrl, nextSlot, 1) | 0;
    if (ci >= chunkCount) break;
    geomBinSingleChunk(r, scene, ci, chunkCount);
  }
}

// ---------------------------------------------------------------------------
// Pass 5: Packed Uint32Array Bilinear + Up to 8x Anisotropic Filtering
// ---------------------------------------------------------------------------
function computeAnisoParams(tex: Texture, enableAniso: boolean): void {
  if (!enableAniso || tex.mipCount <= 1) {
    _iScratch[SI_AP_MIP] = 0;
    _iScratch[SI_AP_TAPS] = 1;
    _fScratch[SF_AP_INV_TAPS] = 1.0;
    _fScratch[SF_AP_STEP_U] = 0.0;
    _fScratch[SF_AP_STEP_V] = 0.0;
    _fScratch[SF_AP_START_U] = 0.0;
    _fScratch[SF_AP_START_V] = 0.0;
    return;
  }

  const duDx = _fScratch[SF_IN_DU_DX];
  const dvDx = _fScratch[SF_IN_DV_DX];
  const duDy = _fScratch[SF_IN_DU_DY];
  const dvDy = _fScratch[SF_IN_DV_DY];

  const fw = tex.width;
  const fh = tex.height;
  const dux = duDx * fw, dvx = dvDx * fh;
  const duy = duDy * fw, dvy = dvDy * fh;
  const lenXSq = dux * dux + dvx * dvx;
  const lenYSq = duy * duy + dvy * dvy;

  let majorLenSq: number;
  let minorLenSq: number;
  let majDu: number;
  let majDv: number;
  if (lenXSq >= lenYSq) {
    majorLenSq = lenXSq;
    minorLenSq = lenYSq;
    majDu = duDx;
    majDv = dvDx;
  } else {
    majorLenSq = lenYSq;
    minorLenSq = lenXSq;
    majDu = duDy;
    majDv = dvDy;
  }

  const majorLen = Math.sqrt(majorLenSq > 1e-6 ? majorLenSq : 1e-6);
  const minorLen = Math.sqrt(minorLenSq > 1e-6 ? minorLenSq : 1e-6);
  let ratio = majorLen / minorLen;
  if (ratio > 8.0) ratio = 8.0;
  const taps = clampI((ratio + 0.9999) | 0, 1, 8);
  const invTaps = 1.0 / taps;
  const effectiveMinor = maxF(majorLen * invTaps, minorLen);
  const lodF = maxF(0.0, fastLog2(effectiveMinor > 1.0 ? effectiveMinor : 1.0));
  const maxMip = (tex.mipCount - 1) | 0;
  const stepU = majDu * invTaps;
  const stepV = majDv * invTaps;

  _iScratch[SI_AP_MIP] = clampI(lodF | 0, 0, maxMip);
  _iScratch[SI_AP_TAPS] = taps;
  _fScratch[SF_AP_INV_TAPS] = invTaps;
  _fScratch[SF_AP_STEP_U] = stepU;
  _fScratch[SF_AP_STEP_V] = stepV;
  _fScratch[SF_AP_START_U] = -majDu * 0.5 + stepU * 0.5;
  _fScratch[SF_AP_START_V] = -majDv * 0.5 + stepV * 0.5;
}

function sampleMipBilinear(mip: TextureMip): void {
  const mw = mip.width | 0;
  const mh = mip.height | 0;
  const fx = _fScratch[SF_IN_U] * mw - 0.5;
  const fy = _fScratch[SF_IN_V] * mh - 0.5;
  const ix = fastFloorI32(fx);
  const iy = fastFloorI32(fy);
  const tx = ((fx - ix) * 256.0) | 0;
  const ty = ((fy - iy) * 256.0) | 0;
  const omTx = (256 - tx) | 0;
  const omTy = (256 - ty) | 0;

  const wMask = mip.wMask | 0;
  const hMask = mip.hMask | 0;
  let r0 = 0, r1 = 0, x0 = 0, x1 = 0;
  if (wMask !== 0 && hMask !== 0) {
    const wShift = (31 - Math.clz32(mw)) | 0;
    x0 = ix & wMask;
    x1 = (ix + 1) & wMask;
    r0 = (iy & hMask) << wShift;
    r1 = ((iy + 1) & hMask) << wShift;
  } else {
    x0 = (((ix % mw) + mw) % mw) | 0;
    x1 = ((x0 + 1) % mw) | 0;
    r0 = Math.imul((((iy % mh) + mh) % mh) | 0, mw);
    r1 = Math.imul(((r0 / mw + 1) | 0) % mh, mw);
  }

  const px = mip.pixels;
  const c00 = px[(r0 + x0) | 0] >>> 0;
  const c10 = px[(r0 + x1) | 0] >>> 0;
  const c01 = px[(r1 + x0) | 0] >>> 0;
  const c11 = px[(r1 + x1) | 0] >>> 0;

  const w00 = Math.imul(omTx, omTy);
  const w10 = Math.imul(tx, omTy);
  const w01 = Math.imul(omTx, ty);
  const w11 = Math.imul(tx, ty);

  const r = (Math.imul(c00 & 255, w00) + Math.imul(c10 & 255, w10) + Math.imul(c01 & 255, w01) + Math.imul(c11 & 255, w11)) | 0;
  const g = (Math.imul((c00 >>> 8) & 255, w00) + Math.imul((c10 >>> 8) & 255, w10) + Math.imul((c01 >>> 8) & 255, w01) + Math.imul((c11 >>> 8) & 255, w11)) | 0;
  const b = (Math.imul((c00 >>> 16) & 255, w00) + Math.imul((c10 >>> 16) & 255, w10) + Math.imul((c01 >>> 16) & 255, w01) + Math.imul((c11 >>> 16) & 255, w11)) | 0;
  const a = (Math.imul(c00 >>> 24, w00) + Math.imul(c10 >>> 24, w10) + Math.imul(c01 >>> 24, w01) + Math.imul(c11 >>> 24, w11)) | 0;

  _fScratch[SF_R] = r * INV_255_FIXED16;
  _fScratch[SF_G] = g * INV_255_FIXED16;
  _fScratch[SF_B] = b * INV_255_FIXED16;
  _fScratch[SF_A] = a * INV_255_FIXED16;
}

function sampleTextureAniso(tex: Texture): void {
  const u = _fScratch[SF_IN_U];
  const v = _fScratch[SF_IN_V];
  const maxMip = (tex.mipCount - 1) | 0;
  const apMip = _iScratch[SI_AP_MIP] | 0;
  const mipIdx = apMip < maxMip ? apMip : maxMip;
  const mip = tex.mips[mipIdx];
  const mw = mip.width | 0;
  const mh = mip.height | 0;
  const wMask = mip.wMask | 0;
  const hMask = mip.hMask | 0;
  const px = mip.pixels;

  const taps = _iScratch[SI_AP_TAPS] | 0;

  if (wMask !== 0 && hMask !== 0) {
    const wShift = (31 - Math.clz32(mw)) | 0;

    // Fast path for isotropic/bilinear pixels (1 tap, no loop setup).
    if (taps === 1) {
      const fx = u * mw - 0.5;
      const fy = v * mh - 0.5;
      const ix = fastFloorI32(fx);
      const iy = fastFloorI32(fy);
      const tx = ((fx - ix) * 256.0) | 0;
      const ty = ((fy - iy) * 256.0) | 0;
      const omTx = (256 - tx) | 0;
      const omTy = (256 - ty) | 0;

      const x0 = ix & wMask;
      const x1 = (ix + 1) & wMask;
      const r0 = (iy & hMask) << wShift;
      const r1 = ((iy + 1) & hMask) << wShift;

      const c00 = px[(r0 + x0) | 0] >>> 0;
      const c10 = px[(r0 + x1) | 0] >>> 0;
      const c01 = px[(r1 + x0) | 0] >>> 0;
      const c11 = px[(r1 + x1) | 0] >>> 0;

      const w00 = Math.imul(omTx, omTy);
      const w10 = Math.imul(tx, omTy);
      const w01 = Math.imul(omTx, ty);
      const w11 = Math.imul(tx, ty);

      _fScratch[SF_R] = ((Math.imul(c00 & 255, w00) + Math.imul(c10 & 255, w10) + Math.imul(c01 & 255, w01) + Math.imul(c11 & 255, w11)) | 0) * INV_255_FIXED16;
      _fScratch[SF_G] = ((Math.imul((c00 >>> 8) & 255, w00) + Math.imul((c10 >>> 8) & 255, w10) + Math.imul((c01 >>> 8) & 255, w01) + Math.imul((c11 >>> 8) & 255, w11)) | 0) * INV_255_FIXED16;
      _fScratch[SF_B] = ((Math.imul((c00 >>> 16) & 255, w00) + Math.imul((c10 >>> 16) & 255, w10) + Math.imul((c01 >>> 16) & 255, w01) + Math.imul((c11 >>> 16) & 255, w11)) | 0) * INV_255_FIXED16;
      _fScratch[SF_A] = ((Math.imul(c00 >>> 24, w00) + Math.imul(c10 >>> 24, w10) + Math.imul(c01 >>> 24, w01) + Math.imul(c11 >>> 24, w11)) | 0) * INV_255_FIXED16;
      return;
    }

    // Pre-scale into texel space once (eliminates 2 multiplies per tap).
    let fx = (u + _fScratch[SF_AP_START_U]) * mw - 0.5;
    let fy = (v + _fScratch[SF_AP_START_V]) * mh - 0.5;
    const dFx = _fScratch[SF_AP_STEP_U] * mw;
    const dFy = _fScratch[SF_AP_STEP_V] * mh;

    let accR = 0;
    let accG = 0;
    let accB = 0;
    let accA = 0;

    for (let t = 0; t < taps; t = (t + 1) | 0) {
      const ix = fastFloorI32(fx);
      const iy = fastFloorI32(fy);
      const tx = ((fx - ix) * 256.0) | 0;
      const ty = ((fy - iy) * 256.0) | 0;
      const omTx = (256 - tx) | 0;
      const omTy = (256 - ty) | 0;

      const x0 = ix & wMask;
      const x1 = (ix + 1) & wMask;
      const r0 = (iy & hMask) << wShift;
      const r1 = ((iy + 1) & hMask) << wShift;

      const c00 = px[(r0 + x0) | 0] >>> 0;
      const c10 = px[(r0 + x1) | 0] >>> 0;
      const c01 = px[(r1 + x0) | 0] >>> 0;
      const c11 = px[(r1 + x1) | 0] >>> 0;

      const w00 = Math.imul(omTx, omTy);
      const w10 = Math.imul(tx, omTy);
      const w01 = Math.imul(omTx, ty);
      const w11 = Math.imul(tx, ty);

      accR = (accR + Math.imul(c00 & 255, w00) + Math.imul(c10 & 255, w10) + Math.imul(c01 & 255, w01) + Math.imul(c11 & 255, w11)) | 0;
      accG = (accG + Math.imul((c00 >>> 8) & 255, w00) + Math.imul((c10 >>> 8) & 255, w10) + Math.imul((c01 >>> 8) & 255, w01) + Math.imul((c11 >>> 8) & 255, w11)) | 0;
      accB = (accB + Math.imul((c00 >>> 16) & 255, w00) + Math.imul((c10 >>> 16) & 255, w10) + Math.imul((c01 >>> 16) & 255, w01) + Math.imul((c11 >>> 16) & 255, w11)) | 0;
      accA = (accA + Math.imul(c00 >>> 24, w00) + Math.imul(c10 >>> 24, w10) + Math.imul(c01 >>> 24, w01) + Math.imul(c11 >>> 24, w11)) | 0;

      fx += dFx;
      fy += dFy;
    }

    const scale = _fScratch[SF_AP_INV_TAPS] * INV_255_FIXED16;
    _fScratch[SF_R] = accR * scale;
    _fScratch[SF_G] = accG * scale;
    _fScratch[SF_B] = accB * scale;
    _fScratch[SF_A] = accA * scale;
    return;
  }

  let fx = (taps === 1 ? u : u + _fScratch[SF_AP_START_U]) * mw - 0.5;
  let fy = (taps === 1 ? v : v + _fScratch[SF_AP_START_V]) * mh - 0.5;
  const dFx = _fScratch[SF_AP_STEP_U] * mw;
  const dFy = _fScratch[SF_AP_STEP_V] * mh;
  let accR = 0, accG = 0, accB = 0, accA = 0;

  for (let t = 0; t < taps; t = (t + 1) | 0) {
    const ix = fastFloorI32(fx);
    const iy = fastFloorI32(fy);
    const tx = ((fx - ix) * 256.0) | 0;
    const ty = ((fy - iy) * 256.0) | 0;
    const omTx = (256 - tx) | 0;
    const omTy = (256 - ty) | 0;

    const x0 = (((ix % mw) + mw) % mw) | 0;
    const x1 = ((x0 + 1) % mw) | 0;
    const y0 = (((iy % mh) + mh) % mh) | 0;
    const y1 = ((y0 + 1) % mh) | 0;

    const r0 = Math.imul(y0, mw);
    const r1 = Math.imul(y1, mw);
    const c00 = px[(r0 + x0) | 0] >>> 0;
    const c10 = px[(r0 + x1) | 0] >>> 0;
    const c01 = px[(r1 + x0) | 0] >>> 0;
    const c11 = px[(r1 + x1) | 0] >>> 0;

    const w00 = Math.imul(omTx, omTy);
    const w10 = Math.imul(tx, omTy);
    const w01 = Math.imul(omTx, ty);
    const w11 = Math.imul(tx, ty);

    accR = (accR + Math.imul(c00 & 255, w00) + Math.imul(c10 & 255, w10) + Math.imul(c01 & 255, w01) + Math.imul(c11 & 255, w11)) | 0;
    accG = (accG + Math.imul((c00 >>> 8) & 255, w00) + Math.imul((c10 >>> 8) & 255, w10) + Math.imul((c01 >>> 8) & 255, w01) + Math.imul((c11 >>> 8) & 255, w11)) | 0;
    accB = (accB + Math.imul((c00 >>> 16) & 255, w00) + Math.imul((c10 >>> 16) & 255, w10) + Math.imul((c01 >>> 16) & 255, w01) + Math.imul((c11 >>> 16) & 255, w11)) | 0;
    accA = (accA + Math.imul(c00 >>> 24, w00) + Math.imul(c10 >>> 24, w10) + Math.imul(c01 >>> 24, w01) + Math.imul(c11 >>> 24, w11)) | 0;

    fx += dFx;
    fy += dFy;
  }

  const scale = taps === 1 ? INV_255_FIXED16 : _fScratch[SF_AP_INV_TAPS] * INV_255_FIXED16;
  _fScratch[SF_R] = accR * scale;
  _fScratch[SF_G] = accG * scale;
  _fScratch[SF_B] = accB * scale;
  _fScratch[SF_A] = accA * scale;
}

// ---------------------------------------------------------------------------
// Pass 4 & 6: 2x2 Quad Rasterizer + Normal Mapping + Blinn-Phong Lighting
//
// NOTE: Pixel shading is intentionally kept inline inside rasterizeTriangle()
// (NOT behind an 18-parameter shadePixel() helper). When V8 refuses to inline
// a large callee, every floating-point argument gets boxed into a 16-byte
// HeapNumber on the young-gen heap, causing constant Scavenge GC churn.
// Keeping it inline keeps all floats unboxed in registers.
// ---------------------------------------------------------------------------
// Non-shared 16 KB L1d-resident tile buffers (private per worker thread).
// Eliminates the serial full-framebuffer clear pass and keeps rasterization in L1d.
const _tileD = new Float32Array(RB_TILE_SIZE * RB_TILE_SIZE);
const _tileR = new Float32Array(RB_TILE_SIZE * RB_TILE_SIZE);
const _tileG = new Float32Array(RB_TILE_SIZE * RB_TILE_SIZE);
const _tileB = new Float32Array(RB_TILE_SIZE * RB_TILE_SIZE);

function rasterizeTriangle(
  r: Renderer,
  scene: Scene,
  ch: ChunkSoA,
  triIdx: number,
  tileX0: number, tileY0: number, tileX1: number, tileY1: number,
  useAniso: boolean, useNormal: boolean, useAlpha: boolean,
  lightCount: number,
): void {
  const matIdx = ch.matIdx[triIdx] | 0;
  const mat = scene.materials[matIdx];
  const alphaCut = useAlpha && (mat.flags & RB_MAT_ALPHA_CUTOUT) !== 0;

  const albedoTexIdx = mat.albedoTex | 0;
  const normalTexIdx = mat.normalTex | 0;
  const emissTexIdx = mat.emissiveTex | 0;
  const texCount = scene.textureCount | 0;
  const hasAlbedo = albedoTexIdx >= 0 && albedoTexIdx < texCount;
  const hasNormal = useNormal && normalTexIdx >= 0 && normalTexIdx < texCount;
  const hasEmiss = emissTexIdx >= 0 && emissTexIdx < texCount;
  if (alphaCut && !hasAlbedo && mat.baseA < 0.5) return;

  const x0 = (tileX0 > ch.minX[triIdx] ? tileX0 : ch.minX[triIdx]) & ~1;
  const y0 = (tileY0 > ch.minY[triIdx] ? tileY0 : ch.minY[triIdx]) & ~1;
  const x1 = (tileX1 < ch.maxX[triIdx] ? tileX1 : ch.maxX[triIdx]) | 0;
  const y1 = (tileY1 < ch.maxY[triIdx] ? tileY1 : ch.maxY[triIdx]) | 0;
  if (x0 > x1 || y0 > y1) return;

  const sx0 = ch.sx0[triIdx], sy0 = ch.sy0[triIdx];
  const sx1 = ch.sx1[triIdx], sy1 = ch.sy1[triIdx];
  const sx2 = ch.sx2[triIdx], sy2 = ch.sy2[triIdx];
  const invArea = ch.invArea[triIdx];

  const step0X = (sy1 - sy2) * invArea;
  const step0Y = (sx2 - sx1) * invArea;
  const step1X = (sy2 - sy0) * invArea;
  const step1Y = (sx0 - sx2) * invArea;

  const startPx = x0 + 0.5;
  const startPy = y0 + 0.5;
  let rowB0 = ((sx2 - sx1) * (startPy - sy1) - (sy2 - sy1) * (startPx - sx1)) * invArea;
  let rowB1 = ((sx0 - sx2) * (startPy - sy2) - (sy0 - sy2) * (startPx - sx2)) * invArea;

  // Hoist all per-triangle vertex attributes & material properties once.
  const sz0 = ch.sz0[triIdx], sz1 = ch.sz1[triIdx], sz2 = ch.sz2[triIdx];
  const iw0 = ch.iw0[triIdx], iw1 = ch.iw1[triIdx], iw2 = ch.iw2[triIdx];
  const u0 = ch.u0[triIdx], u1 = ch.u1[triIdx], u2 = ch.u2[triIdx];
  const v0 = ch.v0[triIdx], v1 = ch.v1[triIdx], v2 = ch.v2[triIdx];

  const wx0 = ch.wx0[triIdx], wx1 = ch.wx1[triIdx], wx2 = ch.wx2[triIdx];
  const wy0 = ch.wy0[triIdx], wy1 = ch.wy1[triIdx], wy2 = ch.wy2[triIdx];
  const wz0 = ch.wz0[triIdx], wz1 = ch.wz1[triIdx], wz2 = ch.wz2[triIdx];

  const nx0 = ch.nx0[triIdx], nx1 = ch.nx1[triIdx], nx2 = ch.nx2[triIdx];
  const ny0 = ch.ny0[triIdx], ny1 = ch.ny1[triIdx], ny2 = ch.ny2[triIdx];
  const nz0 = ch.nz0[triIdx], nz1 = ch.nz1[triIdx], nz2 = ch.nz2[triIdx];

  const tx0 = ch.tx0[triIdx], tx1 = ch.tx1[triIdx], tx2 = ch.tx2[triIdx];
  const ty0 = ch.ty0[triIdx], ty1 = ch.ty1[triIdx], ty2 = ch.ty2[triIdx];
  const tz0 = ch.tz0[triIdx], tz1 = ch.tz1[triIdx], tz2 = ch.tz2[triIdx];
  const tanW = ch.tanW[triIdx];

  const baseR = mat.baseR, baseG = mat.baseG, baseB = mat.baseB, baseA = mat.baseA;
  const textures = scene.textures;
  const aTex = hasAlbedo ? textures[albedoTexIdx] : textures[0];
  const nTex = hasNormal ? textures[normalTexIdx] : textures[0];
  const eTex = hasEmiss ? textures[emissTexIdx] : textures[0];
  const camX = r.camData[0], camY = r.camData[1], camZ = r.camData[2];
  const ld = r.lightData;
  const lt = r.lightType;

  // Hoist up to 4 lights out of SharedArrayBuffer into plain register locals
  // (V8 cannot CSE/hoist SharedArrayBuffer loads across writes inside the pixel loop).
  const hasL0 = lightCount > 0;
  const l0Dir = hasL0 && (lt[0] | 0) === RB_LIGHT_DIRECTIONAL;
  const l0Px = hasL0 ? ld[0] : 0.0, l0Py = hasL0 ? ld[1] : 0.0, l0Pz = hasL0 ? ld[2] : 0.0;
  const l0Cr = hasL0 ? ld[3] : 0.0, l0Cg = hasL0 ? ld[4] : 0.0, l0Cb = hasL0 ? ld[5] : 0.0;
  const l0Int = hasL0 ? ld[6] : 0.0;

  const hasL1 = lightCount > 1;
  const l1Dir = hasL1 && (lt[1] | 0) === RB_LIGHT_DIRECTIONAL;
  const l1Px = hasL1 ? ld[7] : 0.0, l1Py = hasL1 ? ld[8] : 0.0, l1Pz = hasL1 ? ld[9] : 0.0;
  const l1Cr = hasL1 ? ld[10] : 0.0, l1Cg = hasL1 ? ld[11] : 0.0, l1Cb = hasL1 ? ld[12] : 0.0;
  const l1Int = hasL1 ? ld[13] : 0.0;

  const hasL2 = lightCount > 2;
  const l2Dir = hasL2 && (lt[2] | 0) === RB_LIGHT_DIRECTIONAL;
  const l2Px = hasL2 ? ld[14] : 0.0, l2Py = hasL2 ? ld[15] : 0.0, l2Pz = hasL2 ? ld[16] : 0.0;
  const l2Cr = hasL2 ? ld[17] : 0.0, l2Cg = hasL2 ? ld[18] : 0.0, l2Cb = hasL2 ? ld[19] : 0.0;
  const l2Int = hasL2 ? ld[20] : 0.0;

  const hasL3 = lightCount > 3;
  const l3Dir = hasL3 && (lt[3] | 0) === RB_LIGHT_DIRECTIONAL;
  const l3Px = hasL3 ? ld[21] : 0.0, l3Py = hasL3 ? ld[22] : 0.0, l3Pz = hasL3 ? ld[23] : 0.0;
  const l3Cr = hasL3 ? ld[24] : 0.0, l3Cg = hasL3 ? ld[25] : 0.0, l3Cb = hasL3 ? ld[26] : 0.0;
  const l3Int = hasL3 ? ld[27] : 0.0;

  const depth = _tileD;
  const colR = _tileR;
  const colG = _tileG;
  const colB = _tileB;

  for (let qy = y0; qy <= y1; qy = (qy + 2) | 0) {
    let b0Cur = rowB0;
    let b1Cur = rowB1;
    const hasRow1 = qy + 1 <= y1;

    for (let qx = x0; qx <= x1; qx = (qx + 2) | 0) {
      const hasCol1 = qx + 1 <= x1;

      const b00 = b0Cur, b10 = b1Cur, b20 = 1.0 - b00 - b10;
      const b01 = b0Cur + step0X, b11 = b1Cur + step1X, b21 = 1.0 - b01 - b11;
      const b02 = b0Cur + step0Y, b12 = b1Cur + step1Y, b22 = 1.0 - b02 - b12;
      const b03 = b01 + step0Y, b13 = b11 + step1Y, b23 = 1.0 - b03 - b13;

      let mask = 0;
      if (b00 >= 0.0 && b10 >= 0.0 && b20 >= 0.0) mask |= 1;
      if (hasCol1 && b01 >= 0.0 && b11 >= 0.0 && b21 >= 0.0) mask |= 2;
      if (hasRow1 && b02 >= 0.0 && b12 >= 0.0 && b22 >= 0.0) mask |= 4;
      if (hasCol1 && hasRow1 && b03 >= 0.0 && b13 >= 0.0 && b23 >= 0.0) mask |= 8;

      if (mask !== 0) {
        // True Early-Z before 1/w divide and anisotropic setup (plain scalar locals)
        const basePidx = (((qy - tileY0) << 5) | (qx - tileX0)) | 0;
        let qz0 = 0.0, qz1 = 0.0, qz2 = 0.0, qz3 = 0.0;
        let pidx0 = 0, pidx1 = 0, pidx2 = 0, pidx3 = 0;

        if ((mask & 1) !== 0) {
          qz0 = b00 * sz0 + b10 * sz1 + b20 * sz2;
          pidx0 = basePidx;
          if (qz0 >= depth[pidx0] || qz0 < 0.0 || qz0 > 1.0) mask &= ~1;
        }
        if ((mask & 2) !== 0) {
          qz1 = b01 * sz0 + b11 * sz1 + b21 * sz2;
          pidx1 = (basePidx + 1) | 0;
          if (qz1 >= depth[pidx1] || qz1 < 0.0 || qz1 > 1.0) mask &= ~2;
        }
        if ((mask & 4) !== 0) {
          qz2 = b02 * sz0 + b12 * sz1 + b22 * sz2;
          pidx2 = (basePidx + 32) | 0;
          if (qz2 >= depth[pidx2] || qz2 < 0.0 || qz2 > 1.0) mask &= ~4;
        }
        if ((mask & 8) !== 0) {
          qz3 = b03 * sz0 + b13 * sz1 + b23 * sz2;
          pidx3 = (basePidx + 33) | 0;
          if (qz3 >= depth[pidx3] || qz3 < 0.0 || qz3 > 1.0) mask &= ~8;
        }

        if (mask !== 0) {
          const iwp0 = b00 * iw0 + b10 * iw1 + b20 * iw2;
          const iwp1 = b01 * iw0 + b11 * iw1 + b21 * iw2;
          const iwp2 = b02 * iw0 + b12 * iw1 + b22 * iw2;
          const iwp3 = b03 * iw0 + b13 * iw1 + b23 * iw2;

          const wp0 = iwp0 > 1e-8 ? 1.0 / iwp0 : 0.0;
          const wp1 = iwp1 > 1e-8 ? 1.0 / iwp1 : 0.0;
          const wp2 = iwp2 > 1e-8 ? 1.0 / iwp2 : 0.0;
          const wp3 = iwp3 > 1e-8 ? 1.0 / iwp3 : 0.0;

          const qu0 = (b00 * u0 + b10 * u1 + b20 * u2) * wp0;
          const qv0 = (b00 * v0 + b10 * v1 + b20 * v2) * wp0;
          const qu1 = (b01 * u0 + b11 * u1 + b21 * u2) * wp1;
          const qv1 = (b01 * v0 + b11 * v1 + b21 * v2) * wp1;
          const qu2 = (b02 * u0 + b12 * u1 + b22 * u2) * wp2;
          const qv2 = (b02 * v0 + b12 * v1 + b22 * v2) * wp2;
          const qu3 = (b03 * u0 + b13 * u1 + b23 * u2) * wp3;
          const qv3 = (b03 * v0 + b13 * v1 + b23 * v2) * wp3;

          if (hasAlbedo || hasNormal) {
            _fScratch[SF_IN_DU_DX] = qu1 - qu0;
            _fScratch[SF_IN_DV_DX] = qv1 - qv0;
            _fScratch[SF_IN_DU_DY] = qu2 - qu0;
            _fScratch[SF_IN_DV_DY] = qv2 - qv0;
            if (hasAlbedo) {
              computeAnisoParams(aTex, useAniso);
            } else {
              computeAnisoParams(nTex, useAniso);
            }
          }

          for (let p = 0; p < 4; p = (p + 1) | 0) {
            if ((mask & (1 << p)) === 0) continue;

            let b0 = 0.0, b1 = 0.0, b2 = 0.0, w = 0.0;
            let u = 0.0, v = 0.0, z = 0.0, pidx = 0;
            if (p === 0) {
              b0 = b00; b1 = b10; b2 = b20; w = wp0; u = qu0; v = qv0; z = qz0; pidx = pidx0;
            } else if (p === 1) {
              b0 = b01; b1 = b11; b2 = b21; w = wp1; u = qu1; v = qv1; z = qz1; pidx = pidx1;
            } else if (p === 2) {
              b0 = b02; b1 = b12; b2 = b22; w = wp2; u = qu2; v = qv2; z = qz2; pidx = pidx2;
            } else {
              b0 = b03; b1 = b13; b2 = b23; w = wp3; u = qu3; v = qv3; z = qz3; pidx = pidx3;
            }

            let ar = baseR, ag = baseG, ab = baseB, aa = baseA;
            if (hasAlbedo || hasNormal || hasEmiss) {
              _fScratch[SF_IN_U] = u;
              _fScratch[SF_IN_V] = v;
            }
            if (hasAlbedo) {
              sampleTextureAniso(aTex);
              ar *= _fScratch[SF_R];
              ag *= _fScratch[SF_G];
              ab *= _fScratch[SF_B];
              aa *= _fScratch[SF_A];
            }
            if (alphaCut && aa < 0.5) continue;

            const lr = ar * ar;
            const lg = ag * ag;
            const lb = ab * ab;

            const wpx = (b0 * wx0 + b1 * wx1 + b2 * wx2) * w;
            const wpy = (b0 * wy0 + b1 * wy1 + b2 * wy2) * w;
            const wpz = (b0 * wz0 + b1 * wz1 + b2 * wz2) * w;

            let nx = (b0 * nx0 + b1 * nx1 + b2 * nx2) * w;
            let ny = (b0 * ny0 + b1 * ny1 + b2 * ny2) * w;
            let nz = (b0 * nz0 + b1 * nz1 + b2 * nz2) * w;
            let nLen2 = nx * nx + ny * ny + nz * nz;
            if (nLen2 > 1e-12) {
              const inv = 1.0 / Math.sqrt(nLen2);
              nx *= inv; ny *= inv; nz *= inv;
            } else {
              nx = 0.0; ny = 1.0; nz = 0.0;
            }

            if (hasNormal) {
              const apMip = _iScratch[SI_AP_MIP] | 0;
              const nmipIdx = apMip < nTex.mipCount ? apMip : (nTex.mipCount - 1) | 0;
              sampleMipBilinear(nTex.mips[nmipIdx]);
              const tnx = _fScratch[SF_R] * 2.0 - 1.0;
              const tny = _fScratch[SF_G] * 2.0 - 1.0;
              const tnz = _fScratch[SF_B] * 2.0 - 1.0;

              let tx = (b0 * tx0 + b1 * tx1 + b2 * tx2) * w;
              let ty = (b0 * ty0 + b1 * ty1 + b2 * ty2) * w;
              let tz = (b0 * tz0 + b1 * tz1 + b2 * tz2) * w;

              const ndt = nx * tx + ny * ty + nz * tz;
              tx -= ndt * nx;
              ty -= ndt * ny;
              tz -= ndt * nz;
              const tLen2 = tx * tx + ty * ty + tz * tz;
              if (tLen2 > 1e-12) {
                const inv = 1.0 / Math.sqrt(tLen2);
                tx *= inv; ty *= inv; tz *= inv;
              } else {
                tx = 0.0; ty = 1.0; tz = 0.0;
              }

              const bx = (ny * tz - nz * ty) * tanW;
              const by = (nz * tx - nx * tz) * tanW;
              const bz = (nx * ty - ny * tx) * tanW;

              const pnx = tx * tnx + bx * tny + nx * tnz;
              const pny = ty * tnx + by * tny + ny * tnz;
              const pnz = tz * tnx + bz * tny + nz * tnz;
              nLen2 = pnx * pnx + pny * pny + pnz * pnz;
              if (nLen2 > 1e-12) {
                const inv = 1.0 / Math.sqrt(nLen2);
                nx = pnx * inv; ny = pny * inv; nz = pnz * inv;
              } else {
                nx = 0.0; ny = 1.0; nz = 0.0;
              }
            }

            const hemi = ny * 0.5 + 0.5;
            let outR = lr * (0.10 + 0.14 * hemi);
            let outG = lg * (0.11 + 0.15 * hemi);
            let outB = lb * (0.14 + 0.16 * hemi);

            let vx = camX - wpx;
            let vy = camY - wpy;
            let vz = camZ - wpz;
            const vLen2 = vx * vx + vy * vy + vz * vz;
            if (vLen2 > 1e-12) {
              const inv = 1.0 / Math.sqrt(vLen2);
              vx *= inv; vy *= inv; vz *= inv;
            } else {
              vx = 0.0; vy = 1.0; vz = 0.0;
            }

            // Unrolled 4-light Blinn-Phong from register locals (zero SharedArrayBuffer loads!)
            if (hasL0) {
              let lx = l0Px, ly = l0Py, lz = l0Pz, atten = l0Int;
              if (!l0Dir) {
                const toLx = l0Px - wpx, toLy = l0Py - wpy, toLz = l0Pz - wpz;
                const d2 = toLx * toLx + toLy * toLy + toLz * toLz + 0.25;
                const inv = 1.0 / Math.sqrt(d2);
                lx = toLx * inv; ly = toLy * inv; lz = toLz * inv;
                atten /= d2;
              }
              const ndl = nx * lx + ny * ly + nz * lz;
              if (ndl > 0.0) {
                let hx = lx + vx, hy = ly + vy, hz = lz + vz;
                const hLen2 = hx * hx + hy * hy + hz * hz;
                const hInv = hLen2 > 1e-12 ? 1.0 / Math.sqrt(hLen2) : 0.0;
                const ndhRaw = nx * hx * hInv + ny * hy * hInv + nz * hz * hInv;
                const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
                let spec = ndh * ndh; spec *= spec; spec *= spec; spec *= spec; spec *= spec; spec *= 0.22;
                const diff = ndl * atten, sp = spec * atten;
                outR += (lr * diff + sp) * l0Cr;
                outG += (lg * diff + sp) * l0Cg;
                outB += (lb * diff + sp) * l0Cb;
              }
            }
            if (hasL1) {
              let lx = l1Px, ly = l1Py, lz = l1Pz, atten = l1Int;
              if (!l1Dir) {
                const toLx = l1Px - wpx, toLy = l1Py - wpy, toLz = l1Pz - wpz;
                const d2 = toLx * toLx + toLy * toLy + toLz * toLz + 0.25;
                const inv = 1.0 / Math.sqrt(d2);
                lx = toLx * inv; ly = toLy * inv; lz = toLz * inv;
                atten /= d2;
              }
              const ndl = nx * lx + ny * ly + nz * lz;
              if (ndl > 0.0) {
                let hx = lx + vx, hy = ly + vy, hz = lz + vz;
                const hLen2 = hx * hx + hy * hy + hz * hz;
                const hInv = hLen2 > 1e-12 ? 1.0 / Math.sqrt(hLen2) : 0.0;
                const ndhRaw = nx * hx * hInv + ny * hy * hInv + nz * hz * hInv;
                const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
                let spec = ndh * ndh; spec *= spec; spec *= spec; spec *= spec; spec *= spec; spec *= 0.22;
                const diff = ndl * atten, sp = spec * atten;
                outR += (lr * diff + sp) * l1Cr;
                outG += (lg * diff + sp) * l1Cg;
                outB += (lb * diff + sp) * l1Cb;
              }
            }
            if (hasL2) {
              let lx = l2Px, ly = l2Py, lz = l2Pz, atten = l2Int;
              if (!l2Dir) {
                const toLx = l2Px - wpx, toLy = l2Py - wpy, toLz = l2Pz - wpz;
                const d2 = toLx * toLx + toLy * toLy + toLz * toLz + 0.25;
                const inv = 1.0 / Math.sqrt(d2);
                lx = toLx * inv; ly = toLy * inv; lz = toLz * inv;
                atten /= d2;
              }
              const ndl = nx * lx + ny * ly + nz * lz;
              if (ndl > 0.0) {
                let hx = lx + vx, hy = ly + vy, hz = lz + vz;
                const hLen2 = hx * hx + hy * hy + hz * hz;
                const hInv = hLen2 > 1e-12 ? 1.0 / Math.sqrt(hLen2) : 0.0;
                const ndhRaw = nx * hx * hInv + ny * hy * hInv + nz * hz * hInv;
                const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
                let spec = ndh * ndh; spec *= spec; spec *= spec; spec *= spec; spec *= spec; spec *= 0.22;
                const diff = ndl * atten, sp = spec * atten;
                outR += (lr * diff + sp) * l2Cr;
                outG += (lg * diff + sp) * l2Cg;
                outB += (lb * diff + sp) * l2Cb;
              }
            }
            if (hasL3) {
              let lx = l3Px, ly = l3Py, lz = l3Pz, atten = l3Int;
              if (!l3Dir) {
                const toLx = l3Px - wpx, toLy = l3Py - wpy, toLz = l3Pz - wpz;
                const d2 = toLx * toLx + toLy * toLy + toLz * toLz + 0.25;
                const inv = 1.0 / Math.sqrt(d2);
                lx = toLx * inv; ly = toLy * inv; lz = toLz * inv;
                atten /= d2;
              }
              const ndl = nx * lx + ny * ly + nz * lz;
              if (ndl > 0.0) {
                let hx = lx + vx, hy = ly + vy, hz = lz + vz;
                const hLen2 = hx * hx + hy * hy + hz * hz;
                const hInv = hLen2 > 1e-12 ? 1.0 / Math.sqrt(hLen2) : 0.0;
                const ndhRaw = nx * hx * hInv + ny * hy * hInv + nz * hz * hInv;
                const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
                let spec = ndh * ndh; spec *= spec; spec *= spec; spec *= spec; spec *= spec; spec *= 0.22;
                const diff = ndl * atten, sp = spec * atten;
                outR += (lr * diff + sp) * l3Cr;
                outG += (lg * diff + sp) * l3Cg;
                outB += (lb * diff + sp) * l3Cb;
              }
            }
            for (let li = 4; li < lightCount; li = (li + 1) | 0) {
              const lo = Math.imul(li, LIGHT_FLOAT_STRIDE);
              let lx: number, ly: number, lz: number, atten = ld[lo + 6];
              if ((lt[li] | 0) === RB_LIGHT_DIRECTIONAL) {
                lx = ld[lo + 0]; ly = ld[lo + 1]; lz = ld[lo + 2];
              } else {
                const toLx = ld[lo + 0] - wpx, toLy = ld[lo + 1] - wpy, toLz = ld[lo + 2] - wpz;
                const d2 = toLx * toLx + toLy * toLy + toLz * toLz + 0.25;
                const inv = 1.0 / Math.sqrt(d2);
                lx = toLx * inv; ly = toLy * inv; lz = toLz * inv;
                atten /= d2;
              }
              const ndl = nx * lx + ny * ly + nz * lz;
              if (ndl > 0.0) {
                let hx = lx + vx, hy = ly + vy, hz = lz + vz;
                const hLen2 = hx * hx + hy * hy + hz * hz;
                const hInv = hLen2 > 1e-12 ? 1.0 / Math.sqrt(hLen2) : 0.0;
                const ndhRaw = nx * hx * hInv + ny * hy * hInv + nz * hz * hInv;
                const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
                let spec = ndh * ndh; spec *= spec; spec *= spec; spec *= spec; spec *= spec; spec *= 0.22;
                const diff = ndl * atten, sp = spec * atten;
                outR += (lr * diff + sp) * ld[lo + 3];
                outG += (lg * diff + sp) * ld[lo + 4];
                outB += (lb * diff + sp) * ld[lo + 5];
              }
            }

            if (hasEmiss) {
              sampleMipBilinear(eTex.mips[0]);
              outR += _fScratch[SF_R] * _fScratch[SF_R];
              outG += _fScratch[SF_G] * _fScratch[SF_G];
              outB += _fScratch[SF_B] * _fScratch[SF_B];
            }

            depth[pidx] = z;
            colR[pidx] = outR;
            colG[pidx] = outG;
            colB[pidx] = outB;
          }
        }
      }

      b0Cur += step0X * 2.0;
      b1Cur += step1X * 2.0;
    }
    rowB0 += step0Y * 2.0;
    rowB1 += step1Y * 2.0;
  }
}

// Monomorphic fast-path specialization for opaque Albedo + NormalMap materials
// with <= 4 lights (no alpha cutout, no emissive, no dynamic light loop).
// Handles 100% of test_scene and primary opaque batches in slum_house.
function rasterizeTriangleAlbedoNormal(
  r: Renderer,
  scene: Scene,
  ch: ChunkSoA,
  triIdx: number,
  tileX0: number, tileY0: number, tileX1: number, tileY1: number,
  useAniso: boolean,
  lightCount: number,
): void {
  const mat = scene.materials[ch.matIdx[triIdx] | 0];
  const x0 = (tileX0 > ch.minX[triIdx] ? tileX0 : ch.minX[triIdx]) & ~1;
  const y0 = (tileY0 > ch.minY[triIdx] ? tileY0 : ch.minY[triIdx]) & ~1;
  const x1 = (tileX1 < ch.maxX[triIdx] ? tileX1 : ch.maxX[triIdx]) | 0;
  const y1 = (tileY1 < ch.maxY[triIdx] ? tileY1 : ch.maxY[triIdx]) | 0;
  if (x0 > x1 || y0 > y1) return;

  const sx0 = ch.sx0[triIdx], sy0 = ch.sy0[triIdx];
  const sx1 = ch.sx1[triIdx], sy1 = ch.sy1[triIdx];
  const sx2 = ch.sx2[triIdx], sy2 = ch.sy2[triIdx];
  const invArea = ch.invArea[triIdx];

  const step0X = (sy1 - sy2) * invArea;
  const step0Y = (sx2 - sx1) * invArea;
  const step1X = (sy2 - sy0) * invArea;
  const step1Y = (sx0 - sx2) * invArea;

  const startPx = x0 + 0.5;
  const startPy = y0 + 0.5;
  let rowB0 = ((sx2 - sx1) * (startPy - sy1) - (sy2 - sy1) * (startPx - sx1)) * invArea;
  let rowB1 = ((sx0 - sx2) * (startPy - sy2) - (sy0 - sy2) * (startPx - sx2)) * invArea;

  const sz0 = ch.sz0[triIdx], sz1 = ch.sz1[triIdx], sz2 = ch.sz2[triIdx];
  const iw0 = ch.iw0[triIdx], iw1 = ch.iw1[triIdx], iw2 = ch.iw2[triIdx];
  const u0 = ch.u0[triIdx], u1 = ch.u1[triIdx], u2 = ch.u2[triIdx];
  const v0 = ch.v0[triIdx], v1 = ch.v1[triIdx], v2 = ch.v2[triIdx];

  const wx0 = ch.wx0[triIdx], wx1 = ch.wx1[triIdx], wx2 = ch.wx2[triIdx];
  const wy0 = ch.wy0[triIdx], wy1 = ch.wy1[triIdx], wy2 = ch.wy2[triIdx];
  const wz0 = ch.wz0[triIdx], wz1 = ch.wz1[triIdx], wz2 = ch.wz2[triIdx];

  const nx0 = ch.nx0[triIdx], nx1 = ch.nx1[triIdx], nx2 = ch.nx2[triIdx];
  const ny0 = ch.ny0[triIdx], ny1 = ch.ny1[triIdx], ny2 = ch.ny2[triIdx];
  const nz0 = ch.nz0[triIdx], nz1 = ch.nz1[triIdx], nz2 = ch.nz2[triIdx];

  const tx0 = ch.tx0[triIdx], tx1 = ch.tx1[triIdx], tx2 = ch.tx2[triIdx];
  const ty0 = ch.ty0[triIdx], ty1 = ch.ty1[triIdx], ty2 = ch.ty2[triIdx];
  const tz0 = ch.tz0[triIdx], tz1 = ch.tz1[triIdx], tz2 = ch.tz2[triIdx];
  const tanW = ch.tanW[triIdx];

  const baseR = mat.baseR, baseG = mat.baseG, baseB = mat.baseB;
  const aTex = scene.textures[mat.albedoTex | 0];
  const nTex = scene.textures[mat.normalTex | 0];
  const nMaxMip = (nTex.mipCount - 1) | 0;
  const camX = r.camData[0], camY = r.camData[1], camZ = r.camData[2];
  const ld = r.lightData;
  const lt = r.lightType;

  const hasL0 = lightCount > 0;
  const l0Dir = hasL0 && (lt[0] | 0) === RB_LIGHT_DIRECTIONAL;
  const l0Px = hasL0 ? ld[0] : 0.0, l0Py = hasL0 ? ld[1] : 0.0, l0Pz = hasL0 ? ld[2] : 0.0;
  const l0Cr = hasL0 ? ld[3] : 0.0, l0Cg = hasL0 ? ld[4] : 0.0, l0Cb = hasL0 ? ld[5] : 0.0;
  const l0Int = hasL0 ? ld[6] : 0.0;

  const hasL1 = lightCount > 1;
  const l1Dir = hasL1 && (lt[1] | 0) === RB_LIGHT_DIRECTIONAL;
  const l1Px = hasL1 ? ld[7] : 0.0, l1Py = hasL1 ? ld[8] : 0.0, l1Pz = hasL1 ? ld[9] : 0.0;
  const l1Cr = hasL1 ? ld[10] : 0.0, l1Cg = hasL1 ? ld[11] : 0.0, l1Cb = hasL1 ? ld[12] : 0.0;
  const l1Int = hasL1 ? ld[13] : 0.0;

  const hasL2 = lightCount > 2;
  const l2Dir = hasL2 && (lt[2] | 0) === RB_LIGHT_DIRECTIONAL;
  const l2Px = hasL2 ? ld[14] : 0.0, l2Py = hasL2 ? ld[15] : 0.0, l2Pz = hasL2 ? ld[16] : 0.0;
  const l2Cr = hasL2 ? ld[17] : 0.0, l2Cg = hasL2 ? ld[18] : 0.0, l2Cb = hasL2 ? ld[19] : 0.0;
  const l2Int = hasL2 ? ld[20] : 0.0;

  const hasL3 = lightCount > 3;
  const l3Dir = hasL3 && (lt[3] | 0) === RB_LIGHT_DIRECTIONAL;
  const l3Px = hasL3 ? ld[21] : 0.0, l3Py = hasL3 ? ld[22] : 0.0, l3Pz = hasL3 ? ld[23] : 0.0;
  const l3Cr = hasL3 ? ld[24] : 0.0, l3Cg = hasL3 ? ld[25] : 0.0, l3Cb = hasL3 ? ld[26] : 0.0;
  const l3Int = hasL3 ? ld[27] : 0.0;

  const depth = _tileD;
  const colR = _tileR;
  const colG = _tileG;
  const colB = _tileB;

  for (let qy = y0; qy <= y1; qy = (qy + 2) | 0) {
    let b0Cur = rowB0;
    let b1Cur = rowB1;
    const hasRow1 = qy + 1 <= y1;

    for (let qx = x0; qx <= x1; qx = (qx + 2) | 0) {
      const hasCol1 = qx + 1 <= x1;

      const b00 = b0Cur, b10 = b1Cur, b20 = 1.0 - b00 - b10;
      const b01 = b0Cur + step0X, b11 = b1Cur + step1X, b21 = 1.0 - b01 - b11;
      const b02 = b0Cur + step0Y, b12 = b1Cur + step1Y, b22 = 1.0 - b02 - b12;
      const b03 = b01 + step0Y, b13 = b11 + step1Y, b23 = 1.0 - b03 - b13;

      let mask = 0;
      if (b00 >= 0.0 && b10 >= 0.0 && b20 >= 0.0) mask |= 1;
      if (hasCol1 && b01 >= 0.0 && b11 >= 0.0 && b21 >= 0.0) mask |= 2;
      if (hasRow1 && b02 >= 0.0 && b12 >= 0.0 && b22 >= 0.0) mask |= 4;
      if (hasCol1 && hasRow1 && b03 >= 0.0 && b13 >= 0.0 && b23 >= 0.0) mask |= 8;

      if (mask !== 0) {
        const basePidx = (((qy - tileY0) << 5) | (qx - tileX0)) | 0;
        let qz0 = 0.0, qz1 = 0.0, qz2 = 0.0, qz3 = 0.0;
        let pidx0 = 0, pidx1 = 0, pidx2 = 0, pidx3 = 0;

        if ((mask & 1) !== 0) {
          qz0 = b00 * sz0 + b10 * sz1 + b20 * sz2;
          pidx0 = basePidx;
          if (qz0 >= depth[pidx0] || qz0 < 0.0 || qz0 > 1.0) mask &= ~1;
        }
        if ((mask & 2) !== 0) {
          qz1 = b01 * sz0 + b11 * sz1 + b21 * sz2;
          pidx1 = (basePidx + 1) | 0;
          if (qz1 >= depth[pidx1] || qz1 < 0.0 || qz1 > 1.0) mask &= ~2;
        }
        if ((mask & 4) !== 0) {
          qz2 = b02 * sz0 + b12 * sz1 + b22 * sz2;
          pidx2 = (basePidx + 32) | 0;
          if (qz2 >= depth[pidx2] || qz2 < 0.0 || qz2 > 1.0) mask &= ~4;
        }
        if ((mask & 8) !== 0) {
          qz3 = b03 * sz0 + b13 * sz1 + b23 * sz2;
          pidx3 = (basePidx + 33) | 0;
          if (qz3 >= depth[pidx3] || qz3 < 0.0 || qz3 > 1.0) mask &= ~8;
        }

        if (mask !== 0) {
          const iwp0 = b00 * iw0 + b10 * iw1 + b20 * iw2;
          const iwp1 = b01 * iw0 + b11 * iw1 + b21 * iw2;
          const iwp2 = b02 * iw0 + b12 * iw1 + b22 * iw2;
          const iwp3 = b03 * iw0 + b13 * iw1 + b23 * iw2;

          const wp0 = iwp0 > 1e-8 ? 1.0 / iwp0 : 0.0;
          const wp1 = iwp1 > 1e-8 ? 1.0 / iwp1 : 0.0;
          const wp2 = iwp2 > 1e-8 ? 1.0 / iwp2 : 0.0;
          const wp3 = iwp3 > 1e-8 ? 1.0 / iwp3 : 0.0;

          const qu0 = (b00 * u0 + b10 * u1 + b20 * u2) * wp0;
          const qv0 = (b00 * v0 + b10 * v1 + b20 * v2) * wp0;
          const qu1 = (b01 * u0 + b11 * u1 + b21 * u2) * wp1;
          const qv1 = (b01 * v0 + b11 * v1 + b21 * v2) * wp1;
          const qu2 = (b02 * u0 + b12 * u1 + b22 * u2) * wp2;
          const qv2 = (b02 * v0 + b12 * v1 + b22 * v2) * wp2;
          const qu3 = (b03 * u0 + b13 * u1 + b23 * u2) * wp3;
          const qv3 = (b03 * v0 + b13 * v1 + b23 * v2) * wp3;

          _fScratch[SF_IN_DU_DX] = qu1 - qu0;
          _fScratch[SF_IN_DV_DX] = qv1 - qv0;
          _fScratch[SF_IN_DU_DY] = qu2 - qu0;
          _fScratch[SF_IN_DV_DY] = qv2 - qv0;
          computeAnisoParams(aTex, useAniso);
          const apMip = _iScratch[SI_AP_MIP] | 0;
          const nMip = nTex.mips[apMip < nMaxMip ? apMip : nMaxMip];

          for (let p = 0; p < 4; p = (p + 1) | 0) {
            if ((mask & (1 << p)) === 0) continue;

            let b0 = 0.0, b1 = 0.0, b2 = 0.0, w = 0.0;
            let u = 0.0, v = 0.0, z = 0.0, pidx = 0;
            if (p === 0) {
              b0 = b00; b1 = b10; b2 = b20; w = wp0; u = qu0; v = qv0; z = qz0; pidx = pidx0;
            } else if (p === 1) {
              b0 = b01; b1 = b11; b2 = b21; w = wp1; u = qu1; v = qv1; z = qz1; pidx = pidx1;
            } else if (p === 2) {
              b0 = b02; b1 = b12; b2 = b22; w = wp2; u = qu2; v = qv2; z = qz2; pidx = pidx2;
            } else {
              b0 = b03; b1 = b13; b2 = b23; w = wp3; u = qu3; v = qv3; z = qz3; pidx = pidx3;
            }

            _fScratch[SF_IN_U] = u;
            _fScratch[SF_IN_V] = v;
            sampleTextureAniso(aTex);
            const ar = baseR * _fScratch[SF_R];
            const ag = baseG * _fScratch[SF_G];
            const ab = baseB * _fScratch[SF_B];
            const lr = ar * ar, lg = ag * ag, lb = ab * ab;

            const wpx = (b0 * wx0 + b1 * wx1 + b2 * wx2) * w;
            const wpy = (b0 * wy0 + b1 * wy1 + b2 * wy2) * w;
            const wpz = (b0 * wz0 + b1 * wz1 + b2 * wz2) * w;

            let nx = (b0 * nx0 + b1 * nx1 + b2 * nx2) * w;
            let ny = (b0 * ny0 + b1 * ny1 + b2 * ny2) * w;
            let nz = (b0 * nz0 + b1 * nz1 + b2 * nz2) * w;
            let nLen2 = nx * nx + ny * ny + nz * nz;
            if (nLen2 > 1e-12) {
              const inv = 1.0 / Math.sqrt(nLen2);
              nx *= inv; ny *= inv; nz *= inv;
            } else {
              nx = 0.0; ny = 1.0; nz = 0.0;
            }

            sampleMipBilinear(nMip);
            const tnx = _fScratch[SF_R] * 2.0 - 1.0;
            const tny = _fScratch[SF_G] * 2.0 - 1.0;
            const tnz = _fScratch[SF_B] * 2.0 - 1.0;

            let tx = (b0 * tx0 + b1 * tx1 + b2 * tx2) * w;
            let ty = (b0 * ty0 + b1 * ty1 + b2 * ty2) * w;
            let tz = (b0 * tz0 + b1 * tz1 + b2 * tz2) * w;
            const ndt = nx * tx + ny * ty + nz * tz;
            tx -= ndt * nx; ty -= ndt * ny; tz -= ndt * nz;
            const tLen2 = tx * tx + ty * ty + tz * tz;
            if (tLen2 > 1e-12) {
              const inv = 1.0 / Math.sqrt(tLen2);
              tx *= inv; ty *= inv; tz *= inv;
            } else {
              tx = 0.0; ty = 1.0; tz = 0.0;
            }

            const bx = (ny * tz - nz * ty) * tanW;
            const by = (nz * tx - nx * tz) * tanW;
            const bz = (nx * ty - ny * tx) * tanW;
            const pnx = tx * tnx + bx * tny + nx * tnz;
            const pny = ty * tnx + by * tny + ny * tnz;
            const pnz = tz * tnx + bz * tny + nz * tnz;
            nLen2 = pnx * pnx + pny * pny + pnz * pnz;
            if (nLen2 > 1e-12) {
              const inv = 1.0 / Math.sqrt(nLen2);
              nx = pnx * inv; ny = pny * inv; nz = pnz * inv;
            } else {
              nx = 0.0; ny = 1.0; nz = 0.0;
            }

            const hemi = ny * 0.5 + 0.5;
            let outR = lr * (0.10 + 0.14 * hemi);
            let outG = lg * (0.11 + 0.15 * hemi);
            let outB = lb * (0.14 + 0.16 * hemi);

            let vx = camX - wpx, vy = camY - wpy, vz = camZ - wpz;
            const vLen2 = vx * vx + vy * vy + vz * vz;
            if (vLen2 > 1e-12) {
              const inv = 1.0 / Math.sqrt(vLen2);
              vx *= inv; vy *= inv; vz *= inv;
            } else {
              vx = 0.0; vy = 1.0; vz = 0.0;
            }

            if (hasL0) {
              let lx = l0Px, ly = l0Py, lz = l0Pz, atten = l0Int;
              if (!l0Dir) {
                const toLx = l0Px - wpx, toLy = l0Py - wpy, toLz = l0Pz - wpz;
                const d2 = toLx * toLx + toLy * toLy + toLz * toLz + 0.25;
                const inv = 1.0 / Math.sqrt(d2);
                lx = toLx * inv; ly = toLy * inv; lz = toLz * inv; atten /= d2;
              }
              const ndl = nx * lx + ny * ly + nz * lz;
              if (ndl > 0.0) {
                const hx = lx + vx, hy = ly + vy, hz = lz + vz;
                const hLen2 = hx * hx + hy * hy + hz * hz;
                const hInv = hLen2 > 1e-12 ? 1.0 / Math.sqrt(hLen2) : 0.0;
                const ndhRaw = (nx * hx + ny * hy + nz * hz) * hInv;
                const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
                let spec = ndh * ndh; spec *= spec; spec *= spec; spec *= spec; spec *= spec; spec *= 0.22;
                const diff = ndl * atten, sp = spec * atten;
                outR += (lr * diff + sp) * l0Cr;
                outG += (lg * diff + sp) * l0Cg;
                outB += (lb * diff + sp) * l0Cb;
              }
            }
            if (hasL1) {
              let lx = l1Px, ly = l1Py, lz = l1Pz, atten = l1Int;
              if (!l1Dir) {
                const toLx = l1Px - wpx, toLy = l1Py - wpy, toLz = l1Pz - wpz;
                const d2 = toLx * toLx + toLy * toLy + toLz * toLz + 0.25;
                const inv = 1.0 / Math.sqrt(d2);
                lx = toLx * inv; ly = toLy * inv; lz = toLz * inv; atten /= d2;
              }
              const ndl = nx * lx + ny * ly + nz * lz;
              if (ndl > 0.0) {
                const hx = lx + vx, hy = ly + vy, hz = lz + vz;
                const hLen2 = hx * hx + hy * hy + hz * hz;
                const hInv = hLen2 > 1e-12 ? 1.0 / Math.sqrt(hLen2) : 0.0;
                const ndhRaw = (nx * hx + ny * hy + nz * hz) * hInv;
                const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
                let spec = ndh * ndh; spec *= spec; spec *= spec; spec *= spec; spec *= spec; spec *= 0.22;
                const diff = ndl * atten, sp = spec * atten;
                outR += (lr * diff + sp) * l1Cr;
                outG += (lg * diff + sp) * l1Cg;
                outB += (lb * diff + sp) * l1Cb;
              }
            }
            if (hasL2) {
              let lx = l2Px, ly = l2Py, lz = l2Pz, atten = l2Int;
              if (!l2Dir) {
                const toLx = l2Px - wpx, toLy = l2Py - wpy, toLz = l2Pz - wpz;
                const d2 = toLx * toLx + toLy * toLy + toLz * toLz + 0.25;
                const inv = 1.0 / Math.sqrt(d2);
                lx = toLx * inv; ly = toLy * inv; lz = toLz * inv; atten /= d2;
              }
              const ndl = nx * lx + ny * ly + nz * lz;
              if (ndl > 0.0) {
                const hx = lx + vx, hy = ly + vy, hz = lz + vz;
                const hLen2 = hx * hx + hy * hy + hz * hz;
                const hInv = hLen2 > 1e-12 ? 1.0 / Math.sqrt(hLen2) : 0.0;
                const ndhRaw = (nx * hx + ny * hy + nz * hz) * hInv;
                const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
                let spec = ndh * ndh; spec *= spec; spec *= spec; spec *= spec; spec *= spec; spec *= 0.22;
                const diff = ndl * atten, sp = spec * atten;
                outR += (lr * diff + sp) * l2Cr;
                outG += (lg * diff + sp) * l2Cg;
                outB += (lb * diff + sp) * l2Cb;
              }
            }
            if (hasL3) {
              let lx = l3Px, ly = l3Py, lz = l3Pz, atten = l3Int;
              if (!l3Dir) {
                const toLx = l3Px - wpx, toLy = l3Py - wpy, toLz = l3Pz - wpz;
                const d2 = toLx * toLx + toLy * toLy + toLz * toLz + 0.25;
                const inv = 1.0 / Math.sqrt(d2);
                lx = toLx * inv; ly = toLy * inv; lz = toLz * inv; atten /= d2;
              }
              const ndl = nx * lx + ny * ly + nz * lz;
              if (ndl > 0.0) {
                const hx = lx + vx, hy = ly + vy, hz = lz + vz;
                const hLen2 = hx * hx + hy * hy + hz * hz;
                const hInv = hLen2 > 1e-12 ? 1.0 / Math.sqrt(hLen2) : 0.0;
                const ndhRaw = (nx * hx + ny * hy + nz * hz) * hInv;
                const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
                let spec = ndh * ndh; spec *= spec; spec *= spec; spec *= spec; spec *= spec; spec *= 0.22;
                const diff = ndl * atten, sp = spec * atten;
                outR += (lr * diff + sp) * l3Cr;
                outG += (lg * diff + sp) * l3Cg;
                outB += (lb * diff + sp) * l3Cb;
              }
            }

            depth[pidx] = z;
            colR[pidx] = outR;
            colG[pidx] = outG;
            colB[pidx] = outB;
          }
        }
      }

      b0Cur += step0X * 2.0;
      b1Cur += step1X * 2.0;
    }
    rowB0 += step0Y * 2.0;
    rowB1 += step1Y * 2.0;
  }
}

function rasterizeSingleTile(
  r: Renderer,
  scene: Scene,
  tileIdx: number,
  passFlags: number,
): void {
  const tilesX = r.tilesX | 0;
  const tx = (tileIdx % tilesX) | 0;
  const ty = (tileIdx / tilesX) | 0;
  const tileX0 = Math.imul(tx, RB_TILE_SIZE);
  const tileY0 = Math.imul(ty, RB_TILE_SIZE);
  const tileX1 = Math.min((r.width - 1) | 0, (tileX0 + RB_TILE_SIZE - 1) | 0) | 0;
  const tileY1 = Math.min((r.height - 1) | 0, (tileY0 + RB_TILE_SIZE - 1) | 0) | 0;
  const tileW = (tileX1 - tileX0 + 1) | 0;
  const tileH = (tileY1 - tileY0 + 1) | 0;

  // Fused L1d tile clear (zero full-framebuffer clear pass!)
  const h = r.height | 0;
  const invH = h > 1 ? 1.0 / (h - 1) : 0.0;
  for (let ly = 0; ly < tileH; ly = (ly + 1) | 0) {
    const t = ((tileY0 + ly) | 0) * invH;
    const sr = 0.06 + 0.16 * t;
    const sg = 0.09 + 0.17 * t;
    const sb = 0.16 + 0.18 * t;
    const off = ly << 5;
    for (let lx = 0; lx < tileW; lx = (lx + 1) | 0) {
      const idx = (off + lx) | 0;
      _tileD[idx] = 1.0;
      _tileR[idx] = sr;
      _tileG[idx] = sg;
      _tileB[idx] = sb;
    }
  }

  const useAniso = (passFlags & RB_PASS_ANISO) !== 0;
  const useNormal = (passFlags & RB_PASS_NORMALMAP) !== 0;
  const useAlpha = (passFlags & RB_PASS_ALPHA) !== 0;
  const lightCount = r.camData[3] | 0;
  const texCount = scene.textureCount | 0;

  for (let ci = 0; ci < r.chunkCount; ci = (ci + 1) | 0) {
    const ch = r.chunks[ci];
    let nodeIdx = ch.binHead[tileIdx] | 0;
    if (nodeIdx < 0) continue;
    const nodes = ch.binNodes;

    while (nodeIdx >= 0) {
      const base = Math.imul(nodeIdx, BIN_NODE_INTS);
      const cnt = nodes[base] | 0;
      for (let bi = 0; bi < cnt; bi = (bi + 1) | 0) {
        const triIdx = nodes[base + 1 + bi] | 0;
        const mat = scene.materials[ch.matIdx[triIdx] | 0];
        if (
          useNormal &&
          lightCount <= 4 &&
          mat.albedoTex >= 0 && mat.albedoTex < texCount &&
          mat.normalTex >= 0 && mat.normalTex < texCount &&
          mat.emissiveTex < 0 &&
          (!useAlpha || (mat.flags & RB_MAT_ALPHA_CUTOUT) === 0)
        ) {
          rasterizeTriangleAlbedoNormal(
            r, scene, ch, triIdx, tileX0, tileY0, tileX1, tileY1, useAniso, lightCount,
          );
        } else {
          rasterizeTriangle(
            r, scene, ch, triIdx, tileX0, tileY0, tileX1, tileY1,
            useAniso, useNormal, useAlpha, lightCount,
          );
        }
      }
      nodeIdx = nodes[base + BIN_NODE_NEXT] | 0;
    }
  }

  // Flush L1d tile color buffers back to row-major colorR/G/B for FXAA
  const fbW = r.width | 0;
  const dstR = r.colorR;
  const dstG = r.colorG;
  const dstB = r.colorB;
  for (let ly = 0; ly < tileH; ly = (ly + 1) | 0) {
    const srcOff = ly << 5;
    const dstOff = (Math.imul((tileY0 + ly) | 0, fbW) + tileX0) | 0;
    for (let lx = 0; lx < tileW; lx = (lx + 1) | 0) {
      const s = (srcOff + lx) | 0;
      const d = (dstOff + lx) | 0;
      dstR[d] = _tileR[s];
      dstG[d] = _tileG[s];
      dstB[d] = _tileB[s];
    }
  }
}

export function rasterDrainJob(
  r: Renderer,
  scene: Scene,
  tileCount: number,
  passFlags: number,
  ctrl: Int32Array,
  nextSlot: number,
): void {
  for (;;) {
    const tileIdx = Atomics.add(ctrl, nextSlot, 1) | 0;
    if (tileIdx >= tileCount) break;
    rasterizeSingleTile(r, scene, tileIdx, passFlags);
  }
}

// ---------------------------------------------------------------------------
// Pass 7: FXAA Post-Process -> Packed Uint32Array straight into SHM
// ---------------------------------------------------------------------------
// Precomputed 4KB linear -> sRGB gamma (sqrt) lookup table for FXAA.
// Eliminates 2.76M Math.sqrt() calls/frame at 1280x720 while staying L1d-resident.
const GAMMA_LUT_SIZE = 4096;
const GAMMA_LUT_MAX = GAMMA_LUT_SIZE - 1;
const _gammaLut = new Uint8Array(GAMMA_LUT_SIZE);
for (let i = 0; i < GAMMA_LUT_SIZE; i++) {
  const s = Math.sqrt(i / GAMMA_LUT_MAX) * 255.0 + 0.5;
  _gammaLut[i] = s < 0 ? 0 : s > 255 ? 255 : s | 0;
}

// Non-shared rolling luma buffers (per worker thread, supports up to 4096px wide).
// Caches 0.299*R + 0.587*G + 0.114*B so FXAA computes luma 1x/pixel instead of 5x/pixel.
const FXAA_MAX_W = 4096;
const _luma0 = new Float32Array(FXAA_MAX_W);
const _luma1 = new Float32Array(FXAA_MAX_W);
const _luma2 = new Float32Array(FXAA_MAX_W);

function fillLumaRow(
  dst: Float32Array,
  cr: Float32Array,
  cg: Float32Array,
  cb: Float32Array,
  rowStart: number,
  w: number,
): void {
  for (let x = 0; x < w; x = (x + 1) | 0) {
    const idx = (rowStart + x) | 0;
    dst[x] = 0.299 * cr[idx] + 0.587 * cg[idx] + 0.114 * cb[idx];
  }
}

function fxaaRowWithLuma(
  r: Renderer,
  outFb: Uint32Array,
  y: number,
  lPrev: Float32Array,
  lCur: Float32Array,
  lNext: Float32Array,
): void {
  const w = r.width | 0;
  const h = r.height | 0;
  const cr = r.colorR;
  const cg = r.colorG;
  const cb = r.colorB;
  const lut = _gammaLut;
  const srcRow = Math.imul(y, w);
  const dstRow = Math.imul(y, r.stridePixels);

  if (y === 0 || y + 1 >= h) {
    for (let x = 0; x < w; x = (x + 1) | 0) {
      const s = (srcRow + x) | 0;
      const lr = cr[s], lg = cg[s], lb = cb[s];
      const ir = lr <= 0.0 ? 0 : lr >= 1.0 ? GAMMA_LUT_MAX : (lr * GAMMA_LUT_MAX) | 0;
      const ig = lg <= 0.0 ? 0 : lg >= 1.0 ? GAMMA_LUT_MAX : (lg * GAMMA_LUT_MAX) | 0;
      const ib = lb <= 0.0 ? 0 : lb >= 1.0 ? GAMMA_LUT_MAX : (lb * GAMMA_LUT_MAX) | 0;
      outFb[(dstRow + x) | 0] = (lut[ir] | (lut[ig] << 8) | (lut[ib] << 16) | 0xff000000) >>> 0;
    }
    return;
  }

  const maxW = (w - 1) | 0;
  const maxH = (h - 1) | 0;

  {
    const lr = cr[srcRow], lg = cg[srcRow], lb = cb[srcRow];
    const ir = lr <= 0.0 ? 0 : lr >= 1.0 ? GAMMA_LUT_MAX : (lr * GAMMA_LUT_MAX) | 0;
    const ig = lg <= 0.0 ? 0 : lg >= 1.0 ? GAMMA_LUT_MAX : (lg * GAMMA_LUT_MAX) | 0;
    const ib = lb <= 0.0 ? 0 : lb >= 1.0 ? GAMMA_LUT_MAX : (lb * GAMMA_LUT_MAX) | 0;
    outFb[dstRow] = (lut[ir] | (lut[ig] << 8) | (lut[ib] << 16) | 0xff000000) >>> 0;
  }

  for (let x = 1; x < maxW; x = (x + 1) | 0) {
    const c = (srcRow + x) | 0;
    const lc = lCur[x];
    const lnw = lPrev[(x - 1) | 0];
    const lne = lPrev[(x + 1) | 0];
    const lsw = lNext[(x - 1) | 0];
    const lse = lNext[(x + 1) | 0];

    const lMin = minF(lc, minF(minF(lnw, lne), minF(lsw, lse)));
    const lMax = maxF(lc, maxF(maxF(lnw, lne), maxF(lsw, lse)));
    const range = lMax - lMin;

    let fr = cr[c];
    let fg = cg[c];
    let fb = cb[c];
    if (range > maxF(0.0312, lMax * 0.125)) {
      let dirX = -((lnw + lne) - (lsw + lse));
      let dirY = (lnw + lsw) - (lne + lse);
      const reduce = maxF((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
      const invMin = 1.0 / (minF(Math.abs(dirX), Math.abs(dirY)) + reduce);
      dirX = clampF(dirX * invMin, -4.0, 4.0);
      dirY = clampF(dirY * invMin, -4.0, 4.0);

      const sx1 = clampI((x + dirX * (1.0 / 3.0 - 0.5) + 0.5) | 0, 0, maxW);
      const sy1 = clampI((y + dirY * (1.0 / 3.0 - 0.5) + 0.5) | 0, 0, maxH);
      const sx2 = clampI((x + dirX * (2.0 / 3.0 - 0.5) + 0.5) | 0, 0, maxW);
      const sy2 = clampI((y + dirY * (2.0 / 3.0 - 0.5) + 0.5) | 0, 0, maxH);

      const i1 = (Math.imul(sy1, w) + sx1) | 0;
      const i2 = (Math.imul(sy2, w) + sx2) | 0;
      const ar = 0.5 * (cr[i1] + cr[i2]);
      const ag = 0.5 * (cg[i1] + cg[i2]);
      const ab = 0.5 * (cb[i1] + cb[i2]);
      const la = 0.299 * ar + 0.587 * ag + 0.114 * ab;
      if (la >= lMin && la <= lMax) {
        fr = ar; fg = ag; fb = ab;
      }
    }

    const ir = fr <= 0.0 ? 0 : fr >= 1.0 ? GAMMA_LUT_MAX : (fr * GAMMA_LUT_MAX) | 0;
    const ig = fg <= 0.0 ? 0 : fg >= 1.0 ? GAMMA_LUT_MAX : (fg * GAMMA_LUT_MAX) | 0;
    const ib = fb <= 0.0 ? 0 : fb >= 1.0 ? GAMMA_LUT_MAX : (fb * GAMMA_LUT_MAX) | 0;
    outFb[(dstRow + x) | 0] = (lut[ir] | (lut[ig] << 8) | (lut[ib] << 16) | 0xff000000) >>> 0;
  }

  const rs = (srcRow + maxW) | 0;
  {
    const lr = cr[rs], lg = cg[rs], lb = cb[rs];
    const ir = lr <= 0.0 ? 0 : lr >= 1.0 ? GAMMA_LUT_MAX : (lr * GAMMA_LUT_MAX) | 0;
    const ig = lg <= 0.0 ? 0 : lg >= 1.0 ? GAMMA_LUT_MAX : (lg * GAMMA_LUT_MAX) | 0;
    const ib = lb <= 0.0 ? 0 : lb >= 1.0 ? GAMMA_LUT_MAX : (lb * GAMMA_LUT_MAX) | 0;
    outFb[(dstRow + maxW) | 0] = (lut[ir] | (lut[ig] << 8) | (lut[ib] << 16) | 0xff000000) >>> 0;
  }
}

function fxaaBand(
  r: Renderer,
  outFb: Uint32Array,
  yStart: number,
  yEnd: number,
  enableFxaa: boolean,
): void {
  const w = r.width | 0;
  const h = r.height | 0;
  const cr = r.colorR;
  const cg = r.colorG;
  const cb = r.colorB;
  const lut = _gammaLut;

  if (!enableFxaa || w > FXAA_MAX_W) {
    for (let y = yStart; y < yEnd; y = (y + 1) | 0) {
      const srcRow = Math.imul(y, w);
      const dstRow = Math.imul(y, r.stridePixels);
      for (let x = 0; x < w; x = (x + 1) | 0) {
        const s = (srcRow + x) | 0;
        const lr = cr[s], lg = cg[s], lb = cb[s];
        const ir = lr <= 0.0 ? 0 : lr >= 1.0 ? GAMMA_LUT_MAX : (lr * GAMMA_LUT_MAX) | 0;
        const ig = lg <= 0.0 ? 0 : lg >= 1.0 ? GAMMA_LUT_MAX : (lg * GAMMA_LUT_MAX) | 0;
        const ib = lb <= 0.0 ? 0 : lb >= 1.0 ? GAMMA_LUT_MAX : (lb * GAMMA_LUT_MAX) | 0;
        outFb[(dstRow + x) | 0] = (lut[ir] | (lut[ig] << 8) | (lut[ib] << 16) | 0xff000000) >>> 0;
      }
    }
    return;
  }

  let lPrev = _luma0;
  let lCur = _luma1;
  let lNext = _luma2;

  const yPrev = yStart > 0 ? (yStart - 1) | 0 : 0;
  const yNext = yStart + 1 < h ? (yStart + 1) | 0 : (h - 1) | 0;
  fillLumaRow(lPrev, cr, cg, cb, Math.imul(yPrev, w), w);
  fillLumaRow(lCur, cr, cg, cb, Math.imul(yStart, w), w);
  fillLumaRow(lNext, cr, cg, cb, Math.imul(yNext, w), w);

  for (let y = yStart; y < yEnd; y = (y + 1) | 0) {
    fxaaRowWithLuma(r, outFb, y, lPrev, lCur, lNext);
    // Rotate rolling non-shared luma buffers (zero copy, zero alloc!)
    const tmp = lPrev;
    lPrev = lCur;
    lCur = lNext;
    lNext = tmp;
    const ny = (y + 2) | 0;
    if (ny < h) {
      fillLumaRow(lNext, cr, cg, cb, Math.imul(ny, w), w);
    }
  }
}

export function fxaaDrainJob(
  r: Renderer,
  outFb: Uint32Array,
  height: number,
  passFlags: number,
  ctrl: Int32Array,
  nextSlot: number,
): void {
  const enableFxaa = (passFlags & RB_PASS_FXAA) !== 0;
  const BAND_ROWS = 16;
  for (;;) {
    const y0 = Atomics.add(ctrl, nextSlot, BAND_ROWS) | 0;
    if (y0 >= height) break;
    const y1 = y0 + BAND_ROWS < height ? (y0 + BAND_ROWS) | 0 : height;
    fxaaBand(r, outFb, y0, y1, enableFxaa);
  }
}

// ---------------------------------------------------------------------------
// Top-level Frame Entry Point
// ---------------------------------------------------------------------------
export function renderFrame(
  r: Renderer,
  scene: Scene,
  params: FrameParams,
  pool: ThreadPool,
  outFb: Uint32Array,
  writeBufIdx: number,
  stats: RenderStats,
): void {
  const tStart = process.hrtime.bigint();
  const passFlags = params.passFlags | 0;

  // 1. Tile clear is fused inside rasterizeSingleTile (16 KB L1d tile buffers)
  const tClear = tStart;

  // 2. Build camera matrices & transform all meshes into flat clip SoA arrays
  const aspect = r.width / (r.height > 0 ? r.height : 1);
  mat4LookAt(
    r.matView,
    params.camPosX, params.camPosY, params.camPosZ,
    params.camTargetX, params.camTargetY, params.camTargetZ,
    params.camUpX, params.camUpY, params.camUpZ,
  );
  mat4Perspective(r.matProj, params.fovYRad, aspect, Z_NEAR, Z_FAR);
  mat4Mul(r.matVP, r.matProj, r.matView);
  transformAllMeshes(r, scene, r.matVP);

  // 3. Fused single geom_bin dispatch across all chunks
  const chunkCount = r.chunkCount | 0;
  if (pool.helperCount <= 0) {
    for (let ci = 0; ci < chunkCount; ci = (ci + 1) | 0) {
      geomBinSingleChunk(r, scene, ci, chunkCount);
    }
  } else {
    poolDispatch(pool, JOB_GEOM_BIN, chunkCount, passFlags, writeBufIdx, (count) => {
      geomBinDrainJob(r, scene, 0, count, passFlags, pool.ctrl, 16);
    });
  }

  let submitted = 0;
  let surviving = 0;
  for (let ci = 0; ci < chunkCount; ci = (ci + 1) | 0) {
    surviving = (surviving + r.chunks[ci].counters[0]) | 0;
    submitted = (submitted + r.chunks[ci].counters[2]) | 0;
  }
  const tGeom = process.hrtime.bigint();

  // Prepare lights (pre-normalize directional lights once per frame)
  const lightCount = scene.lightCount | 0;
  r.camData[0] = params.camPosX;
  r.camData[1] = params.camPosY;
  r.camData[2] = params.camPosZ;
  r.camData[3] = lightCount;
  for (let li = 0; li < lightCount; li = (li + 1) | 0) {
    const src = scene.lights[li];
    const lo = Math.imul(li, LIGHT_FLOAT_STRIDE);
    r.lightType[li] = src.type >>> 0;
    r.lightData[lo + 3] = src.cr;
    r.lightData[lo + 4] = src.cg;
    r.lightData[lo + 5] = src.cb;
    r.lightData[lo + 6] = src.intensity;
    if (src.type === RB_LIGHT_DIRECTIONAL) {
      const lenSq = src.px * src.px + src.py * src.py + src.pz * src.pz;
      const inv = lenSq > 1e-12 ? 1.0 / Math.sqrt(lenSq) : 0.0;
      r.lightData[lo + 0] = src.px * inv;
      r.lightData[lo + 1] = src.py * inv;
      r.lightData[lo + 2] = src.pz * inv;
    } else {
      r.lightData[lo + 0] = src.px;
      r.lightData[lo + 1] = src.py;
      r.lightData[lo + 2] = src.pz;
    }
  }

  // 4-6. Tile-parallel 2x2 quad rasterization + aniso + normal map + Blinn-Phong
  const tileCount = r.tileCount | 0;
  if (pool.helperCount <= 0) {
    for (let ti = 0; ti < tileCount; ti = (ti + 1) | 0) {
      rasterizeSingleTile(r, scene, ti, passFlags);
    }
  } else {
    poolDispatch(pool, JOB_RASTER, tileCount, passFlags, writeBufIdx, (count) => {
      rasterDrainJob(r, scene, count, passFlags, pool.ctrl, 16);
    });
  }
  const tRaster = process.hrtime.bigint();

  // 7. Row-parallel FXAA -> packed RGBA8 straight into SHM Uint32Array
  const height = r.height | 0;
  const enableFxaa = (passFlags & RB_PASS_FXAA) !== 0;
  if (pool.helperCount <= 0) {
    fxaaBand(r, outFb, 0, height, enableFxaa);
  } else {
    poolDispatch(pool, JOB_FXAA, height, passFlags, writeBufIdx, (count) => {
      fxaaDrainJob(r, outFb, count, passFlags, pool.ctrl, 16);
    });
  }
  const tFxaa = process.hrtime.bigint();

  stats.clearNs = tClear - tStart;
  stats.geomNs = tGeom - tClear;
  stats.rasterNs = tRaster - tGeom;
  stats.fxaaNs = tFxaa - tRaster;
  stats.totalNs = tFxaa - tStart;
  stats.arenaPeakBytes = BigInt(r.layoutMeta[L_ARENA_PEAK_BYTES] >>> 0);
  stats.trisSubmitted = submitted;
  stats.trisSurviving = surviving;
}
