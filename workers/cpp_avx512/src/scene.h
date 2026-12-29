#pragma once

/*
 * Runtime scene structs ("C with muscle", pure POD, SoA layout).
 *
 * All arrays live inside PermanentArena and are populated once at startup
 * from a .rbscene binary file by scene_load().
 *
 * Precomputed mip descriptors (TextureMip) let the anisotropic sampler index
 * any mip level in O(1) with zero division or loops.
 */

#include "arena.h"
#include "../../../protocol/rb_protocol.h"
#include <cstdint>

static constexpr uint32_t RB_MAX_MIPS = 16u; /* supports up to 32768 x 32768 */

struct MeshSoA {
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t material_index;
    uint32_t _pad0;

    const float* __restrict pos_x;
    const float* __restrict pos_y;
    const float* __restrict pos_z;

    const float* __restrict norm_x;
    const float* __restrict norm_y;
    const float* __restrict norm_z;

    const float* __restrict tan_x;
    const float* __restrict tan_y;
    const float* __restrict tan_z;
    const float* __restrict tan_w;

    const float* __restrict uv_u;
    const float* __restrict uv_v;

    const uint32_t* __restrict indices;

    float aabb_min[3];
    float aabb_max[3];
};

struct TextureMip {
    const uint8_t* __restrict pixels; /* tightly packed RGBA8 */
    uint32_t width;
    uint32_t height;
    int32_t  w_mask; /* width - 1 when power-of-2, else 0 */
    int32_t  h_mask; /* height - 1 when power-of-2, else 0 */
};

struct Texture {
    uint32_t   width;
    uint32_t   height;
    uint32_t   mip_count;
    uint32_t   is_pow2;
    TextureMip mips[RB_MAX_MIPS];
};

struct Material {
    int32_t  albedo_tex;   /* -1 if none */
    int32_t  normal_tex;   /* -1 if none */
    int32_t  emissive_tex; /* -1 if none */
    uint32_t flags;        /* RB_MAT_* */
    float    base_color[4];
};

struct Light {
    uint32_t type;         /* RB_LIGHT_* */
    float    intensity;
    float    radius;
    float    pos_or_dir[3];
    float    color[3];
};

struct Scene {
    uint32_t  mesh_count;
    uint32_t  material_count;
    uint32_t  texture_count;
    uint32_t  light_count;

    MeshSoA*  meshes;
    Material* materials;
    Texture*  textures;
    Light*    lights;

    uint32_t  max_vertex_count; /* largest mesh vertex_count (sizes FrameArena SoA scratch) */
    uint32_t  total_index_count;
    float     aabb_min[3];
    float     aabb_max[3];
};

bool scene_load(Scene* out, Arena* perm, const char* path);
