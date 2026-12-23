#pragma once

/*
 * RenderBenchmark Shared Protocol (Single Source of Truth)
 *
 * Mirrored in:
 *   - workers/cpp/
 *   - workers/rust/
 *   - workers/csharp/
 *   - workers/js/
 *
 * All multi-byte integers are little-endian.
 * Shared memory layout (64-byte aligned sections):
 *   [ RbShmHeader : 256 bytes ]
 *   [ Framebuffer 0 : stride * height bytes (RGBA8, byte order R,G,B,A) ]
 *   [ Framebuffer 1 : stride * height bytes (RGBA8, byte order R,G,B,A) ]
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RB_SHM_MAGIC   0x4B4D4252u /* "RBMK" little-endian */
#define RB_SHM_VERSION 1u
#define RB_ALIGN_BYTES 64u

#define RB_FLAG_RUN      (1u << 0)
#define RB_FLAG_HEADLESS (1u << 1)
#define RB_FLAG_RESET    (1u << 2)
#define RB_FLAG_QUIT     (1u << 3)

#define RB_CMD_RENDER 1u
#define RB_CMD_QUIT   2u

#define RB_ACK_DONE  1u
#define RB_ACK_ERROR 2u

/* Debug pass toggles (passed in RbShmHeader.pass_flags) */
#define RB_PASS_ANISO     (1u << 0)
#define RB_PASS_NORMALMAP (1u << 1)
#define RB_PASS_FXAA      (1u << 2)
#define RB_PASS_ALPHA     (1u << 3)
#define RB_PASS_DEFAULT   (RB_PASS_ANISO | RB_PASS_NORMALMAP | RB_PASS_FXAA | RB_PASS_ALPHA)

static inline uint64_t rb_align_up_u64(uint64_t v, uint64_t align) {
    return (v + (align - 1u)) & ~(align - 1u);
}

#if defined(__cplusplus)
#define RB_ALIGNAS(x) alignas(x)
#else
#define RB_ALIGNAS(x) _Alignas(x)
#endif

typedef struct RB_ALIGNAS(64) RbShmHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t width;
    uint32_t height;

    uint32_t stride;          /* bytes per row (multiple of 64) */
    uint32_t active_buffer;   /* 0 or 1 */
    uint32_t flags;           /* RB_FLAG_* */
    uint32_t pass_flags;      /* RB_PASS_* */

    uint64_t frame_index;     /* deterministic key */
    uint64_t fb0_offset;      /* byte offset from shm base */
    uint64_t fb1_offset;      /* byte offset from shm base */
    uint64_t total_size;      /* total shm size in bytes */

    float    sim_time_sec;
    float    fov_y_rad;
    float    cam_pos[3];
    float    cam_target[3];
    float    cam_up[3];
    uint32_t threads;         /* requested worker thread count */

    uint32_t worker_pid;      /* written by worker for RSS sampling */
    uint32_t _pad0;
    uint64_t worker_render_ns;
    uint64_t worker_arena_peak_bytes;

    /* Pad to exact 256 bytes */
    uint8_t  _reserved[256 - 136];
} RbShmHeader;

#ifdef __cplusplus
static_assert(sizeof(RbShmHeader) == 256, "RbShmHeader must be 256 bytes");
#else
_Static_assert(sizeof(RbShmHeader) == 256, "RbShmHeader must be 256 bytes");
#endif

/* Host -> Worker command over pipe (32 bytes) */
typedef struct RbCmd {
    uint32_t type;            /* RB_CMD_* */
    uint32_t write_buf_idx;   /* 0 or 1 */
    uint64_t frame_index;
    uint64_t _reserved[2];
} RbCmd;

/* Worker -> Host acknowledgement over pipe (64 bytes) */
typedef struct RbAck {
    uint32_t type;            /* RB_ACK_* */
    uint32_t write_buf_idx;
    uint64_t frame_index;
    uint64_t total_ns;
    uint64_t clear_ns;
    uint64_t geom_ns;
    uint64_t raster_ns;
    uint64_t fxaa_ns;
    uint64_t arena_peak_bytes;
} RbAck;

#ifdef __cplusplus
static_assert(sizeof(RbCmd) == 32, "RbCmd must be 32 bytes");
static_assert(sizeof(RbAck) == 64, "RbAck must be 64 bytes");
#else
_Static_assert(sizeof(RbCmd) == 32, "RbCmd must be 32 bytes");
_Static_assert(sizeof(RbAck) == 64, "RbAck must be 64 bytes");
#endif

/* -------------------------------------------------------------------------
 * .rbscene binary asset format (used starting Milestone 2)
 * All section offsets are absolute byte offsets from file start, 64B aligned.
 * ------------------------------------------------------------------------- */
#define RB_SCENE_MAGIC   0x43534252u /* "RBSC" little-endian */
#define RB_SCENE_VERSION 1u

#define RB_MAT_ALPHA_CUTOUT (1u << 0)
#define RB_MAT_DOUBLE_SIDED (1u << 1)

#define RB_LIGHT_DIRECTIONAL 0u
#define RB_LIGHT_POINT       1u

typedef struct RbSceneHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t mesh_count;
    uint32_t material_count;
    uint32_t texture_count;
    uint32_t light_count;
    uint32_t camera_key_count;
    uint32_t _pad0;
    uint64_t file_size;
    uint64_t meshes_offset;
    uint64_t materials_offset;
    uint64_t textures_offset;
    uint64_t lights_offset;
    uint64_t camera_offset;
} RbSceneHeader;

typedef struct RbSceneMaterial {
    int32_t  albedo_tex;     /* -1 if none */
    int32_t  normal_tex;     /* -1 if none */
    int32_t  emissive_tex;   /* -1 if none */
    uint32_t flags;          /* RB_MAT_* */
    float    base_color[4];
} RbSceneMaterial;

typedef struct RbSceneTexture {
    uint32_t width;
    uint32_t height;
    uint32_t mip_count;
    uint32_t flags;
    uint64_t data_offset;    /* contiguous RGBA8 mip chain, level 0..mip_count-1 */
    uint64_t data_size;
} RbSceneTexture;

typedef struct RbSceneMesh {
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t material_index;
    uint32_t _pad0;

    uint64_t pos_x_off;
    uint64_t pos_y_off;
    uint64_t pos_z_off;
    uint64_t norm_x_off;
    uint64_t norm_y_off;
    uint64_t norm_z_off;
    uint64_t tan_x_off;
    uint64_t tan_y_off;
    uint64_t tan_z_off;
    uint64_t tan_w_off;
    uint64_t uv_u_off;
    uint64_t uv_v_off;
    uint64_t indices_off;

    float    aabb_min[3];
    float    aabb_max[3];
    uint64_t _pad1;
} RbSceneMesh;

typedef struct RbSceneLight {
    uint32_t type;           /* RB_LIGHT_* */
    float    intensity;
    float    radius;
    uint32_t _pad0;
    float    pos_or_dir[3];
    float    _pad1;
    float    color[3];
    float    _pad2;
} RbSceneLight;

#ifdef __cplusplus
static_assert(sizeof(RbSceneHeader) == 80, "RbSceneHeader must be 80 bytes");
static_assert(sizeof(RbSceneMaterial) == 32, "RbSceneMaterial must be 32 bytes");
static_assert(sizeof(RbSceneTexture) == 32, "RbSceneTexture must be 32 bytes");
static_assert(sizeof(RbSceneMesh) == 152, "RbSceneMesh must be 152 bytes");
static_assert(sizeof(RbSceneLight) == 48, "RbSceneLight must be 48 bytes");
#endif

#ifdef __cplusplus
}
#endif
