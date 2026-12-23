// Mirror of protocol/rb_protocol.h (single source of truth).
// All multi-byte values are little-endian. No enums (plain const numbers for V8).

export const RB_SHM_MAGIC = 0x4b4d4252; // "RBMK" little-endian
export const RB_SHM_VERSION = 1;
export const RB_ALIGN_BYTES = 64;

export const RB_FLAG_RUN = 1 << 0;
export const RB_FLAG_HEADLESS = 1 << 1;
export const RB_FLAG_RESET = 1 << 2;
export const RB_FLAG_QUIT = 1 << 3;

export const RB_CMD_RENDER = 1;
export const RB_CMD_QUIT = 2;

export const RB_ACK_DONE = 1;
export const RB_ACK_ERROR = 2;

// Debug pass toggles (passed in RbShmHeader.pass_flags)
export const RB_PASS_ANISO = 1 << 0;
export const RB_PASS_NORMALMAP = 1 << 1;
export const RB_PASS_FXAA = 1 << 2;
export const RB_PASS_ALPHA = 1 << 3;
export const RB_PASS_DEFAULT =
  RB_PASS_ANISO | RB_PASS_NORMALMAP | RB_PASS_FXAA | RB_PASS_ALPHA;

// .rbscene binary asset format constants
export const RB_SCENE_MAGIC = 0x43534252; // "RBSC" little-endian
export const RB_SCENE_VERSION = 1;

export const RB_MAT_ALPHA_CUTOUT = 1 << 0;
export const RB_MAT_DOUBLE_SIDED = 1 << 1;

export const RB_LIGHT_DIRECTIONAL = 0;
export const RB_LIGHT_POINT = 1;

// Struct sizes (bytes)
export const RB_SHM_HEADER_SIZE = 256;
export const RB_CMD_SIZE = 32;
export const RB_ACK_SIZE = 64;
export const RB_SCENE_HEADER_SIZE = 80;
export const RB_SCENE_MATERIAL_SIZE = 32;
export const RB_SCENE_TEXTURE_SIZE = 32;
export const RB_SCENE_MESH_SIZE = 152;
export const RB_SCENE_LIGHT_SIZE = 48;

// RbShmHeader byte offsets (256 bytes total)
export const SHM_OFF_MAGIC = 0;
export const SHM_OFF_VERSION = 4;
export const SHM_OFF_WIDTH = 8;
export const SHM_OFF_HEIGHT = 12;
export const SHM_OFF_STRIDE = 16;
export const SHM_OFF_ACTIVE_BUFFER = 20;
export const SHM_OFF_FLAGS = 24;
export const SHM_OFF_PASS_FLAGS = 28;
export const SHM_OFF_FRAME_INDEX = 32;
export const SHM_OFF_FB0_OFFSET = 40;
export const SHM_OFF_FB1_OFFSET = 48;
export const SHM_OFF_TOTAL_SIZE = 56;
export const SHM_OFF_SIM_TIME_SEC = 64;
export const SHM_OFF_FOV_Y_RAD = 68;
export const SHM_OFF_CAM_POS = 72; // float[3]
export const SHM_OFF_CAM_TARGET = 84; // float[3]
export const SHM_OFF_CAM_UP = 96; // float[3]
export const SHM_OFF_THREADS = 108;
export const SHM_OFF_WORKER_PID = 112;
export const SHM_OFF_WORKER_RENDER_NS = 120;
export const SHM_OFF_WORKER_ARENA_PEAK_BYTES = 128;

// RbCmd byte offsets (32 bytes total, Host -> Worker)
export const CMD_OFF_TYPE = 0;
export const CMD_OFF_WRITE_BUF_IDX = 4;
export const CMD_OFF_FRAME_INDEX = 8;

// RbAck byte offsets (64 bytes total, Worker -> Host)
export const ACK_OFF_TYPE = 0;
export const ACK_OFF_WRITE_BUF_IDX = 4;
export const ACK_OFF_FRAME_INDEX = 8;
export const ACK_OFF_TOTAL_NS = 16;
export const ACK_OFF_CLEAR_NS = 24;
export const ACK_OFF_GEOM_NS = 32;
export const ACK_OFF_RASTER_NS = 40;
export const ACK_OFF_FXAA_NS = 48;
export const ACK_OFF_ARENA_PEAK_BYTES = 56;

// RbSceneHeader byte offsets (80 bytes total)
export const SCENE_OFF_MAGIC = 0;
export const SCENE_OFF_VERSION = 4;
export const SCENE_OFF_MESH_COUNT = 8;
export const SCENE_OFF_MATERIAL_COUNT = 12;
export const SCENE_OFF_TEXTURE_COUNT = 16;
export const SCENE_OFF_LIGHT_COUNT = 20;
export const SCENE_OFF_CAMERA_KEY_COUNT = 24;
export const SCENE_OFF_FILE_SIZE = 32;
export const SCENE_OFF_MESHES_OFFSET = 40;
export const SCENE_OFF_MATERIALS_OFFSET = 48;
export const SCENE_OFF_TEXTURES_OFFSET = 56;
export const SCENE_OFF_LIGHTS_OFFSET = 64;
export const SCENE_OFF_CAMERA_OFFSET = 72;

// RbSceneMaterial byte offsets (32 bytes total)
export const MAT_OFF_ALBEDO_TEX = 0;
export const MAT_OFF_NORMAL_TEX = 4;
export const MAT_OFF_EMISSIVE_TEX = 8;
export const MAT_OFF_FLAGS = 12;
export const MAT_OFF_BASE_COLOR = 16; // float[4]

// RbSceneTexture byte offsets (32 bytes total)
export const TEX_OFF_WIDTH = 0;
export const TEX_OFF_HEIGHT = 4;
export const TEX_OFF_MIP_COUNT = 8;
export const TEX_OFF_FLAGS = 12;
export const TEX_OFF_DATA_OFFSET = 16;
export const TEX_OFF_DATA_SIZE = 24;

// RbSceneMesh byte offsets (152 bytes total)
export const MESH_OFF_VERTEX_COUNT = 0;
export const MESH_OFF_INDEX_COUNT = 4;
export const MESH_OFF_MATERIAL_INDEX = 8;
export const MESH_OFF_POS_X = 16;
export const MESH_OFF_POS_Y = 24;
export const MESH_OFF_POS_Z = 32;
export const MESH_OFF_NORM_X = 40;
export const MESH_OFF_NORM_Y = 48;
export const MESH_OFF_NORM_Z = 56;
export const MESH_OFF_TAN_X = 64;
export const MESH_OFF_TAN_Y = 72;
export const MESH_OFF_TAN_Z = 80;
export const MESH_OFF_TAN_W = 88;
export const MESH_OFF_UV_U = 96;
export const MESH_OFF_UV_V = 104;
export const MESH_OFF_INDICES = 112;
export const MESH_OFF_AABB_MIN = 120; // float[3]
export const MESH_OFF_AABB_MAX = 132; // float[3]

// RbSceneLight byte offsets (48 bytes total)
export const LIGHT_OFF_TYPE = 0;
export const LIGHT_OFF_INTENSITY = 4;
export const LIGHT_OFF_RADIUS = 8;
export const LIGHT_OFF_POS_OR_DIR = 16; // float[3]
export const LIGHT_OFF_COLOR = 32; // float[3]

export function alignUp(value: number, align: number): number {
  const mask = (align - 1) | 0;
  return (value + mask) & ~mask;
}

export function writeAck(
  view: DataView,
  type: number,
  writeBufIdx: number,
  frameIndex: bigint,
  totalNs: bigint,
  clearNs: bigint,
  geomNs: bigint,
  rasterNs: bigint,
  fxaaNs: bigint,
  arenaPeakBytes: bigint,
): void {
  view.setUint32(ACK_OFF_TYPE, type >>> 0, true);
  view.setUint32(ACK_OFF_WRITE_BUF_IDX, writeBufIdx >>> 0, true);
  view.setBigUint64(ACK_OFF_FRAME_INDEX, frameIndex, true);
  view.setBigUint64(ACK_OFF_TOTAL_NS, totalNs, true);
  view.setBigUint64(ACK_OFF_CLEAR_NS, clearNs, true);
  view.setBigUint64(ACK_OFF_GEOM_NS, geomNs, true);
  view.setBigUint64(ACK_OFF_RASTER_NS, rasterNs, true);
  view.setBigUint64(ACK_OFF_FXAA_NS, fxaaNs, true);
  view.setBigUint64(ACK_OFF_ARENA_PEAK_BYTES, arenaPeakBytes, true);
}
