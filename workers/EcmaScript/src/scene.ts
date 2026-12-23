// Zero-copy .rbscene binary loader & SharedArrayBuffer descriptor builder.
// Mirrors workers/cpp/src/scene.h + scene.cpp.
//
// Main thread reads the file once into PermanentArena (inside SharedArrayBuffer).
// Worker threads call attachScene(sab, blobOffset, fileSize) to create identical
// zero-copy TypedArray views without cloning a single byte.

import * as fs from "fs";
import { Arena, arenaAllocBytes } from "./arena";
import {
  LIGHT_OFF_COLOR,
  LIGHT_OFF_INTENSITY,
  LIGHT_OFF_POS_OR_DIR,
  LIGHT_OFF_RADIUS,
  LIGHT_OFF_TYPE,
  MAT_OFF_ALBEDO_TEX,
  MAT_OFF_BASE_COLOR,
  MAT_OFF_EMISSIVE_TEX,
  MAT_OFF_FLAGS,
  MAT_OFF_NORMAL_TEX,
  MESH_OFF_AABB_MAX,
  MESH_OFF_AABB_MIN,
  MESH_OFF_INDEX_COUNT,
  MESH_OFF_INDICES,
  MESH_OFF_MATERIAL_INDEX,
  MESH_OFF_NORM_X,
  MESH_OFF_NORM_Y,
  MESH_OFF_NORM_Z,
  MESH_OFF_POS_X,
  MESH_OFF_POS_Y,
  MESH_OFF_POS_Z,
  MESH_OFF_TAN_W,
  MESH_OFF_TAN_X,
  MESH_OFF_TAN_Y,
  MESH_OFF_TAN_Z,
  MESH_OFF_UV_U,
  MESH_OFF_UV_V,
  MESH_OFF_VERTEX_COUNT,
  RB_ALIGN_BYTES,
  RB_SCENE_HEADER_SIZE,
  RB_SCENE_LIGHT_SIZE,
  RB_SCENE_MAGIC,
  RB_SCENE_MATERIAL_SIZE,
  RB_SCENE_MESH_SIZE,
  RB_SCENE_TEXTURE_SIZE,
  RB_SCENE_VERSION,
  SCENE_OFF_FILE_SIZE,
  SCENE_OFF_LIGHTS_OFFSET,
  SCENE_OFF_LIGHT_COUNT,
  SCENE_OFF_MAGIC,
  SCENE_OFF_MATERIALS_OFFSET,
  SCENE_OFF_MATERIAL_COUNT,
  SCENE_OFF_MESHES_OFFSET,
  SCENE_OFF_MESH_COUNT,
  SCENE_OFF_TEXTURES_OFFSET,
  SCENE_OFF_TEXTURE_COUNT,
  SCENE_OFF_VERSION,
  TEX_OFF_DATA_OFFSET,
  TEX_OFF_HEIGHT,
  TEX_OFF_MIP_COUNT,
  TEX_OFF_WIDTH,
} from "./protocol";

export const RB_MAX_MIPS = 14;

export interface TextureMip {
  pixels: Uint32Array; // Packed RGBA8 (1 load per texel!)
  width: number;
  height: number;
  wMask: number; // width - 1 if pow2, else 0
  hMask: number; // height - 1 if pow2, else 0
}

export interface Texture {
  width: number;
  height: number;
  mipCount: number;
  isPow2: boolean;
  mips: TextureMip[];
}

export interface Material {
  albedoTex: number; // -1 if none
  normalTex: number; // -1 if none
  emissiveTex: number; // -1 if none
  flags: number; // RB_MAT_*
  baseR: number;
  baseG: number;
  baseB: number;
  baseA: number;
}

export interface MeshSoA {
  vertexCount: number;
  indexCount: number;
  materialIndex: number;
  posX: Float32Array;
  posY: Float32Array;
  posZ: Float32Array;
  normX: Float32Array;
  normY: Float32Array;
  normZ: Float32Array;
  tanX: Float32Array;
  tanY: Float32Array;
  tanZ: Float32Array;
  tanW: Float32Array;
  uvU: Float32Array;
  uvV: Float32Array;
  indices: Uint32Array;
  aabbMinX: number;
  aabbMinY: number;
  aabbMinZ: number;
  aabbMaxX: number;
  aabbMaxY: number;
  aabbMaxZ: number;
}

export interface Light {
  type: number; // RB_LIGHT_*
  intensity: number;
  radius: number;
  px: number;
  py: number;
  pz: number;
  cr: number;
  cg: number;
  cb: number;
}

export interface Scene {
  blobOffset: number;
  fileSize: number;
  meshCount: number;
  materialCount: number;
  textureCount: number;
  lightCount: number;
  maxVertexCount: number;
  totalVertexCount: number;
  totalIndexCount: number;
  meshes: MeshSoA[];
  materials: Material[];
  textures: Texture[];
  lights: Light[];
}

function isPowerOfTwo(v: number): boolean {
  return v > 0 && (v & (v - 1)) === 0;
}

/**
 * Reads an .rbscene binary file from disk directly into `perm` (SharedArrayBuffer)
 * and builds zero-copy TypedArray views for all meshes, textures, materials, and lights.
 */
export function loadScene(perm: Arena, filePath: string): Scene {
  const fileBuf = fs.readFileSync(filePath);
  const fileSize = fileBuf.byteLength;
  if (fileSize < RB_SCENE_HEADER_SIZE) {
    throw new Error(`scene_load: file too small '${filePath}' (${fileSize} B)`);
  }

  const blobOffset = arenaAllocBytes(perm, fileSize, RB_ALIGN_BYTES);
  const dst = new Uint8Array(perm.buffer, blobOffset, fileSize);
  dst.set(fileBuf);

  const scene = attachScene(perm.buffer, blobOffset, fileSize);
  console.log(
    `Loaded '${filePath}': ${scene.meshCount} meshes, ${(scene.totalIndexCount / 3) | 0} tris, ` +
      `${scene.materialCount} mats, ${scene.textureCount} tex, ${scene.lightCount} lights ` +
      `(${(fileSize / (1024 * 1024)).toFixed(2)} MB)`,
  );
  return scene;
}

/**
 * Attaches zero-copy TypedArray views to an .rbscene blob already stored inside
 * a SharedArrayBuffer (called by both main thread and worker_threads).
 */
export function attachScene(
  buffer: SharedArrayBuffer,
  blobOffset: number,
  fileSize: number,
): Scene {
  const dv = new DataView(buffer, blobOffset, fileSize);

  const magic = dv.getUint32(SCENE_OFF_MAGIC, true);
  const version = dv.getUint32(SCENE_OFF_VERSION, true);
  if (magic !== RB_SCENE_MAGIC || version !== RB_SCENE_VERSION) {
    throw new Error(
      `scene_load: invalid magic/version (magic=0x${magic.toString(16)}, ver=${version})`,
    );
  }
  const hdrFileSize = Number(dv.getBigUint64(SCENE_OFF_FILE_SIZE, true));
  if (hdrFileSize !== fileSize) {
    throw new Error(`scene_load: size mismatch (${hdrFileSize} !== ${fileSize})`);
  }

  const meshCount = dv.getUint32(SCENE_OFF_MESH_COUNT, true);
  const materialCount = dv.getUint32(SCENE_OFF_MATERIAL_COUNT, true);
  const textureCount = dv.getUint32(SCENE_OFF_TEXTURE_COUNT, true);
  const lightCount = dv.getUint32(SCENE_OFF_LIGHT_COUNT, true);

  const meshesOffset = Number(dv.getBigUint64(SCENE_OFF_MESHES_OFFSET, true));
  const materialsOffset = Number(dv.getBigUint64(SCENE_OFF_MATERIALS_OFFSET, true));
  const texturesOffset = Number(dv.getBigUint64(SCENE_OFF_TEXTURES_OFFSET, true));
  const lightsOffset = Number(dv.getBigUint64(SCENE_OFF_LIGHTS_OFFSET, true));

  // Materials
  const materials: Material[] = new Array(materialCount);
  for (let i = 0; i < materialCount; i++) {
    const o = materialsOffset + i * RB_SCENE_MATERIAL_SIZE;
    materials[i] = {
      albedoTex: dv.getInt32(o + MAT_OFF_ALBEDO_TEX, true),
      normalTex: dv.getInt32(o + MAT_OFF_NORMAL_TEX, true),
      emissiveTex: dv.getInt32(o + MAT_OFF_EMISSIVE_TEX, true),
      flags: dv.getUint32(o + MAT_OFF_FLAGS, true),
      baseR: dv.getFloat32(o + MAT_OFF_BASE_COLOR + 0, true),
      baseG: dv.getFloat32(o + MAT_OFF_BASE_COLOR + 4, true),
      baseB: dv.getFloat32(o + MAT_OFF_BASE_COLOR + 8, true),
      baseA: dv.getFloat32(o + MAT_OFF_BASE_COLOR + 12, true),
    };
  }

  // Textures + precomputed mip chain views (packed Uint32Array)
  const textures: Texture[] = new Array(textureCount);
  for (let i = 0; i < textureCount; i++) {
    const o = texturesOffset + i * RB_SCENE_TEXTURE_SIZE;
    const width = dv.getUint32(o + TEX_OFF_WIDTH, true);
    const height = dv.getUint32(o + TEX_OFF_HEIGHT, true);
    const rawMipCount = dv.getUint32(o + TEX_OFF_MIP_COUNT, true);
    const mipCount = rawMipCount > RB_MAX_MIPS ? RB_MAX_MIPS : rawMipCount;
    const isPow2 = isPowerOfTwo(width) && isPowerOfTwo(height);

    let byteOff = blobOffset + Number(dv.getBigUint64(o + TEX_OFF_DATA_OFFSET, true));
    let cw = width;
    let ch = height;
    const mips: TextureMip[] = new Array(mipCount);

    for (let m = 0; m < mipCount; m++) {
      const texelCount = Math.imul(cw, ch);
      mips[m] = {
        pixels: new Uint32Array(buffer, byteOff, texelCount),
        width: cw,
        height: ch,
        wMask: isPowerOfTwo(cw) ? (cw - 1) | 0 : 0,
        hMask: isPowerOfTwo(ch) ? (ch - 1) | 0 : 0,
      };
      byteOff += texelCount * 4;
      cw = cw > 1 ? cw >>> 1 : 1;
      ch = ch > 1 ? ch >>> 1 : 1;
    }

    textures[i] = { width, height, mipCount, isPow2, mips };
  }

  // Meshes (zero-copy SoA views directly into 64B-aligned SharedArrayBuffer data)
  const meshes: MeshSoA[] = new Array(meshCount);
  let maxVertexCount = 0;
  let totalVertexCount = 0;
  let totalIndexCount = 0;

  for (let i = 0; i < meshCount; i++) {
    const o = meshesOffset + i * RB_SCENE_MESH_SIZE;
    const vc = dv.getUint32(o + MESH_OFF_VERTEX_COUNT, true);
    const ic = dv.getUint32(o + MESH_OFF_INDEX_COUNT, true);
    const matIdx = dv.getUint32(o + MESH_OFF_MATERIAL_INDEX, true);

    const posXOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_POS_X, true));
    const posYOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_POS_Y, true));
    const posZOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_POS_Z, true));
    const normXOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_NORM_X, true));
    const normYOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_NORM_Y, true));
    const normZOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_NORM_Z, true));
    const tanXOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_TAN_X, true));
    const tanYOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_TAN_Y, true));
    const tanZOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_TAN_Z, true));
    const tanWOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_TAN_W, true));
    const uvUOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_UV_U, true));
    const uvVOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_UV_V, true));
    const idxOff = blobOffset + Number(dv.getBigUint64(o + MESH_OFF_INDICES, true));

    meshes[i] = {
      vertexCount: vc,
      indexCount: ic,
      materialIndex: matIdx,
      posX: new Float32Array(buffer, posXOff, vc),
      posY: new Float32Array(buffer, posYOff, vc),
      posZ: new Float32Array(buffer, posZOff, vc),
      normX: new Float32Array(buffer, normXOff, vc),
      normY: new Float32Array(buffer, normYOff, vc),
      normZ: new Float32Array(buffer, normZOff, vc),
      tanX: new Float32Array(buffer, tanXOff, vc),
      tanY: new Float32Array(buffer, tanYOff, vc),
      tanZ: new Float32Array(buffer, tanZOff, vc),
      tanW: new Float32Array(buffer, tanWOff, vc),
      uvU: new Float32Array(buffer, uvUOff, vc),
      uvV: new Float32Array(buffer, uvVOff, vc),
      indices: new Uint32Array(buffer, idxOff, ic),
      aabbMinX: dv.getFloat32(o + MESH_OFF_AABB_MIN + 0, true),
      aabbMinY: dv.getFloat32(o + MESH_OFF_AABB_MIN + 4, true),
      aabbMinZ: dv.getFloat32(o + MESH_OFF_AABB_MIN + 8, true),
      aabbMaxX: dv.getFloat32(o + MESH_OFF_AABB_MAX + 0, true),
      aabbMaxY: dv.getFloat32(o + MESH_OFF_AABB_MAX + 4, true),
      aabbMaxZ: dv.getFloat32(o + MESH_OFF_AABB_MAX + 8, true),
    };

    if (vc > maxVertexCount) maxVertexCount = vc;
    totalVertexCount += vc;
    totalIndexCount += ic;
  }

  // Lights
  const lights: Light[] = new Array(lightCount);
  for (let i = 0; i < lightCount; i++) {
    const o = lightsOffset + i * RB_SCENE_LIGHT_SIZE;
    lights[i] = {
      type: dv.getUint32(o + LIGHT_OFF_TYPE, true),
      intensity: dv.getFloat32(o + LIGHT_OFF_INTENSITY, true),
      radius: dv.getFloat32(o + LIGHT_OFF_RADIUS, true),
      px: dv.getFloat32(o + LIGHT_OFF_POS_OR_DIR + 0, true),
      py: dv.getFloat32(o + LIGHT_OFF_POS_OR_DIR + 4, true),
      pz: dv.getFloat32(o + LIGHT_OFF_POS_OR_DIR + 8, true),
      cr: dv.getFloat32(o + LIGHT_OFF_COLOR + 0, true),
      cg: dv.getFloat32(o + LIGHT_OFF_COLOR + 4, true),
      cb: dv.getFloat32(o + LIGHT_OFF_COLOR + 8, true),
    };
  }

  return {
    blobOffset,
    fileSize,
    meshCount,
    materialCount,
    textureCount,
    lightCount,
    maxVertexCount,
    totalVertexCount,
    totalIndexCount,
    meshes,
    materials,
    textures,
    lights,
  };
}
