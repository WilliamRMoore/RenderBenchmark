#pragma once

/*
 * Software renderer state & public interface ("C with muscle", SoA + Arenas).
 *
 * Render targets are stored in SoA layout (separate flat depth, R, G, B arrays)
 * so clears, shading writes, and FXAA reads stream contiguously into AVX2 lanes.
 *
 * Transient per-frame geometry (transformed vertices, surviving screen-space
 * triangles, and tile triangle bins) lives strictly inside FrameArena, which
 * resets to offset = 0 in O(1) at the start of every frame.
 */

#include "arena.h"
#include "math_simd.h"
#include "scene.h"
#include "thread_pool.h"
#include "../../../protocol/rb_protocol.h"
#include <cstdint>

static constexpr uint32_t RB_TILE_SIZE      = 32u; /* 32x32 px (16 KB total SoA, better 16T load balance) */
static constexpr uint32_t RB_BIN_BLOCK_TRIS = 61u; /* 4 (count) + 244 (indices) + 8 (next) = 256B exact */

struct RenderStats {
    uint64_t clear_ns;
    uint64_t geom_ns;
    uint64_t raster_ns;
    uint64_t fxaa_ns;
    uint64_t total_ns;
    uint64_t arena_peak_bytes;
    uint32_t tris_submitted;
    uint32_t tris_surviving;
};

/*
 * Pre-setup screen-space triangle stored in FrameArena.
 * All vertex attributes are pre-multiplied by inv_w (1/w) once during geometry
 * setup so the 2x2 quad rasterizer only interpolates linearly + multiplies by w.
 */
struct ScreenTri {
    float sx[3], sy[3], sz[3], inv_w[3];
    float u_ow[3], v_ow[3];
    float wx_ow[3], wy_ow[3], wz_ow[3];
    float nx_ow[3], ny_ow[3], nz_ow[3];
    float tx_ow[3], ty_ow[3], tz_ow[3];
    float tan_w;

    int32_t  min_x, max_x, min_y, max_y; /* screen-clamped bbox, even-aligned for 2x2 quads */
    float    inv_area;
    float    min_z;
    uint32_t material_index;
};

/* Linked chunk of triangle indices allocated out of FrameArena (zero realloc, O(1) push). */
struct TileBinNode {
    uint32_t     count;
    uint32_t     indices[RB_BIN_BLOCK_TRIS];
    TileBinNode* next;
};
static_assert(sizeof(TileBinNode) == 256, "TileBinNode must be exactly 256 bytes (4 cache lines)");

struct TileBin {
    TileBinNode* head;
    TileBinNode* tail;
};

struct Renderer {
    uint32_t width;
    uint32_t height;
    uint32_t stride;

    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t tile_count;

    Arena frame_arena;   /* reset O(1) every frame */
    Arena scratch_arena; /* rewound per pass */

    /* Persistent 64B-aligned SoA render targets (allocated once at startup) */
    float* depth_buf; /* width * height */
    float* color_r;   /* width * height (linear HDR-lite) */
    float* color_g;   /* width * height */
    float* color_b;   /* width * height */
};

bool renderer_init(
    Renderer*    r,
    const Scene* scene,
    uint32_t     width,
    uint32_t     height,
    uint32_t     stride);

void renderer_destroy(Renderer* r);

void renderer_render_frame(
    Renderer*          r,
    const Scene*       scene,
    const RbShmHeader* hdr,
    ThreadPool*        pool,
    uint8_t*           dst_rgba,
    RenderStats*       stats);
