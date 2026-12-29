#include "renderer.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>

/* -------------------------------------------------------------------------
 * Timing & aligned allocation helpers
 * ------------------------------------------------------------------------- */
static inline uint64_t rb_now_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
           static_cast<uint64_t>(ts.tv_nsec);
}

static float* alloc_aligned_floats(size_t count) {
    void* mem = nullptr;
    const size_t bytes = arena_align_up(count * sizeof(float), 64u);
    if (posix_memalign(&mem, 64u, bytes) != 0 || !mem) {
        std::fprintf(stderr, "renderer: failed to allocate %zu bytes\n", bytes);
        return nullptr;
    }
    std::memset(mem, 0, bytes);
    return static_cast<float*>(mem);
}

static inline int32_t fast_floor_i32(float x) {
    const int32_t i = static_cast<int32_t>(x);
    return i - (x < static_cast<float>(i) ? 1 : 0);
}

static inline float linear_to_srgb_byte_f(float v) {
    /* Fast gamma ~2.0 encoding (sqrt is dramatically faster than powf in software rendering) */
    const float c = rb_saturate(v);
    return std::sqrt(c) * 255.0f + 0.5f;
}

static inline uint8_t float_to_u8(float v) {
    const int32_t i = static_cast<int32_t>(v);
    return static_cast<uint8_t>(rb_clampi(i, 0, 255));
}

/* -------------------------------------------------------------------------
 * Init / Destroy
 * ------------------------------------------------------------------------- */
bool renderer_init(
    Renderer*    r,
    const Scene* scene,
    uint32_t     width,
    uint32_t     height,
    uint32_t     stride) {
    *r = Renderer{};
    r->width      = width;
    r->height     = height;
    r->stride     = stride;
    r->tiles_x    = (width + RB_TILE_SIZE - 1u) / RB_TILE_SIZE;
    r->tiles_y    = (height + RB_TILE_SIZE - 1u) / RB_TILE_SIZE;
    r->tile_count = r->tiles_x * r->tiles_y;

    const size_t px_count = static_cast<size_t>(width) * static_cast<size_t>(height);

    r->depth_buf = alloc_aligned_floats(px_count);
    r->color_r   = alloc_aligned_floats(px_count);
    r->color_g   = alloc_aligned_floats(px_count);
    r->color_b   = alloc_aligned_floats(px_count);
    if (!r->depth_buf || !r->color_r || !r->color_g || !r->color_b) {
        renderer_destroy(r);
        return false;
    }

    /* Size FrameArena generously for transformed SoA verts + clipped tris + tile bins */
    const size_t max_tris = static_cast<size_t>(scene->total_index_count / 3u) * 2u + 1024u;
    const size_t vert_scratch = static_cast<size_t>(scene->max_vertex_count + 64u) * sizeof(float) * 4u;
    const size_t tris_bytes   = max_tris * sizeof(ScreenTri);
    const size_t bin_bytes    = static_cast<size_t>(r->tile_count) * sizeof(TileBin) +
                                (max_tris * 4u / RB_BIN_BLOCK_TRIS + r->tile_count * 2u) * sizeof(TileBinNode);
    const size_t frame_cap    = arena_align_up(vert_scratch + tris_bytes + bin_bytes + (8u << 20), 64u);

    if (!arena_init(&r->frame_arena, frame_cap)) {
        renderer_destroy(r);
        return false;
    }
    if (!arena_init(&r->scratch_arena, 4u << 20)) {
        renderer_destroy(r);
        return false;
    }

    std::printf("Renderer init: %ux%u (%ux%u tiles of %u px), FrameArena %.2f MB\n",
                width, height, r->tiles_x, r->tiles_y, RB_TILE_SIZE,
                static_cast<double>(frame_cap) / (1024.0 * 1024.0));
    return true;
}

void renderer_destroy(Renderer* r) {
    std::free(r->depth_buf); r->depth_buf = nullptr;
    std::free(r->color_r);   r->color_r   = nullptr;
    std::free(r->color_g);   r->color_g   = nullptr;
    std::free(r->color_b);   r->color_b   = nullptr;
    arena_destroy(&r->frame_arena);
    arena_destroy(&r->scratch_arena);
}

/* -------------------------------------------------------------------------
 * Pass 1: Parallel Clear depth & linear sky-gradient color buffers (AVX2 8-wide)
 * ------------------------------------------------------------------------- */
struct ClearCtx {
    Renderer* r;
    uint32_t  band_rows;
    float     inv_h;
};

static void clear_band_job(uint32_t band_idx, void* vctx) {
    const ClearCtx* ctx = static_cast<const ClearCtx*>(vctx);
    Renderer* r = ctx->r;
    const uint32_t w = r->width;
    const uint32_t h = r->height;
    const uint32_t y_start = band_idx * ctx->band_rows;
    const uint32_t y_end   = rb_mini(h, y_start + ctx->band_rows);
    const float inv_h      = ctx->inv_h;

    float* __restrict depth = r->depth_buf;
    float* __restrict cr    = r->color_r;
    float* __restrict cg    = r->color_g;
    float* __restrict cb    = r->color_b;

#if defined(RB_HAS_AVX2)
    const __m256 v_one = _mm256_set1_ps(1.0f);
#endif

    for (uint32_t y = y_start; y < y_end; ++y) {
        const float t = static_cast<float>(y) * inv_h;
        /* Subtle dusk/studio linear sky gradient */
        const float sr = rb_lerp(0.06f, 0.22f, t);
        const float sg = rb_lerp(0.09f, 0.26f, t);
        const float sb = rb_lerp(0.16f, 0.34f, t);

        const size_t row = static_cast<size_t>(y) * w;
        uint32_t x = 0;
#if defined(RB_HAS_AVX2)
        const __m256 v_sr = _mm256_set1_ps(sr);
        const __m256 v_sg = _mm256_set1_ps(sg);
        const __m256 v_sb = _mm256_set1_ps(sb);
        for (; x + 8u <= w; x += 8u) {
            _mm256_storeu_ps(depth + row + x, v_one);
            _mm256_storeu_ps(cr    + row + x, v_sr);
            _mm256_storeu_ps(cg    + row + x, v_sg);
            _mm256_storeu_ps(cb    + row + x, v_sb);
        }
#endif
        for (; x < w; ++x) {
            depth[row + x] = 1.0f;
            cr[row + x]    = sr;
            cg[row + x]    = sg;
            cb[row + x]    = sb;
        }
    }
}

static void clear_buffers(Renderer* r, ThreadPool* pool) {
    const uint32_t band_rows = 16u;
    const uint32_t band_count = (r->height + band_rows - 1u) / band_rows;
    ClearCtx ctx{};
    ctx.r         = r;
    ctx.band_rows = band_rows;
    ctx.inv_h     = r->height > 1u ? (1.0f / static_cast<float>(r->height - 1u)) : 0.0f;
    thread_pool_parallel_for(pool, band_count, clear_band_job, &ctx);
}

/* -------------------------------------------------------------------------
 * Pass 2: SoA Vertex Transform (AVX2), Near-Plane Clip & Screen-Space Setup
 * ------------------------------------------------------------------------- */
struct ClipVert {
    float cx, cy, cz, cw;
    float wx, wy, wz;
    float nx, ny, nz;
    float tx, ty, tz, tw;
    float u, v;
};

static inline ClipVert lerp_clip_vert(const ClipVert& a, const ClipVert& b, float t) {
    ClipVert o;
    o.cx = rb_lerp(a.cx, b.cx, t);
    o.cy = rb_lerp(a.cy, b.cy, t);
    o.cz = rb_lerp(a.cz, b.cz, t);
    o.cw = rb_lerp(a.cw, b.cw, t);
    o.wx = rb_lerp(a.wx, b.wx, t);
    o.wy = rb_lerp(a.wy, b.wy, t);
    o.wz = rb_lerp(a.wz, b.wz, t);
    o.nx = rb_lerp(a.nx, b.nx, t);
    o.ny = rb_lerp(a.ny, b.ny, t);
    o.nz = rb_lerp(a.nz, b.nz, t);
    o.tx = rb_lerp(a.tx, b.tx, t);
    o.ty = rb_lerp(a.ty, b.ty, t);
    o.tz = rb_lerp(a.tz, b.tz, t);
    o.tw = a.tw;
    o.u  = rb_lerp(a.u,  b.u,  t);
    o.v  = rb_lerp(a.v,  b.v,  t);
    return o;
}

static inline int clip_tri_near_plane(
    const ClipVert in_v[3],
    float          z_near,
    ClipVert       out_v[4]) {
    int out_count = 0;
    for (int i = 0; i < 3; ++i) {
        const ClipVert& cur  = in_v[i];
        const ClipVert& prev = in_v[(i + 2) % 3];
        const bool cur_in  = cur.cw  >= z_near && cur.cz  >= 0.0f;
        const bool prev_in = prev.cw >= z_near && prev.cz >= 0.0f;

        if (cur_in != prev_in) {
            /* Clip against plane: cw = z_near (prevents divide-by-zero & behind-camera flips) */
            const float d_prev = prev.cw - z_near;
            const float d_cur  = cur.cw  - z_near;
            const float denom  = d_prev - d_cur;
            const float t = (std::fabs(denom) > 1e-6f) ? rb_saturate(d_prev / denom) : 0.0f;
            if (out_count < 4) {
                out_v[out_count++] = lerp_clip_vert(prev, cur, t);
            }
        }
        if (cur_in && out_count < 4) {
            out_v[out_count++] = cur;
        }
    }
    return out_count;
}

static inline bool setup_screen_tri(
    ScreenTri*     out,
    const ClipVert v[3],
    uint32_t       w,
    uint32_t       h,
    uint32_t       mat_idx,
    bool           double_sided) {
    const float fw = static_cast<float>(w);
    const float fh = static_cast<float>(h);

    float sx[3], sy[3], sz[3], iw[3];
    for (int k = 0; k < 3; ++k) {
        const float inv_w = 1.0f / v[k].cw;
        const float ndc_x = v[k].cx * inv_w;
        const float ndc_y = v[k].cy * inv_w;
        const float ndc_z = v[k].cz * inv_w;
        sx[k] = (ndc_x * 0.5f + 0.5f) * fw;
        sy[k] = (1.0f - (ndc_y * 0.5f + 0.5f)) * fh;
        sz[k] = ndc_z;
        iw[k] = inv_w;
    }

    /* Signed 2x screen-space area (Y-down: CCW front faces are negative) */
    const float area2 = (sx[1] - sx[0]) * (sy[2] - sy[0]) -
                        (sy[1] - sy[0]) * (sx[2] - sx[0]);
    if (!double_sided && area2 >= 0.0f) return false;
    if (std::fabs(area2) < 1e-4f) return false;

    const float fmin_x = rb_minf(sx[0], rb_minf(sx[1], sx[2]));
    const float fmax_x = rb_maxf(sx[0], rb_maxf(sx[1], sx[2]));
    const float fmin_y = rb_minf(sy[0], rb_minf(sy[1], sy[2]));
    const float fmax_y = rb_maxf(sy[0], rb_maxf(sy[1], sy[2]));

    /* Fast screen-bounds reject */
    if (fmax_x < 0.0f || fmin_x >= fw || fmax_y < 0.0f || fmin_y >= fh) return false;

    /* Align bbox origin down to even 2x2 quad boundary */
    int32_t min_x = rb_maxi(0, static_cast<int32_t>(std::floor(fmin_x)) & ~1);
    int32_t min_y = rb_maxi(0, static_cast<int32_t>(std::floor(fmin_y)) & ~1);
    int32_t max_x = rb_mini(static_cast<int32_t>(w) - 1, static_cast<int32_t>(std::ceil(fmax_x)));
    int32_t max_y = rb_mini(static_cast<int32_t>(h) - 1, static_cast<int32_t>(std::ceil(fmax_y)));
    if (min_x > max_x || min_y > max_y) return false;

    out->inv_area       = 1.0f / area2;
    out->min_z          = rb_minf(sz[0], rb_minf(sz[1], sz[2]));
    out->material_index = mat_idx;
    out->min_x = min_x;
    out->max_x = max_x;
    out->min_y = min_y;
    out->max_y = max_y;
    out->tan_w = v[0].tw;

    for (int k = 0; k < 3; ++k) {
        const float o = iw[k];
        out->sx[k]    = sx[k];
        out->sy[k]    = sy[k];
        out->sz[k]    = sz[k];
        out->inv_w[k] = o;
        out->u_ow[k]  = v[k].u  * o;
        out->v_ow[k]  = v[k].v  * o;
        out->wx_ow[k] = v[k].wx * o;
        out->wy_ow[k] = v[k].wy * o;
        out->wz_ow[k] = v[k].wz * o;
        out->nx_ow[k] = v[k].nx * o;
        out->ny_ow[k] = v[k].ny * o;
        out->nz_ow[k] = v[k].nz * o;
        out->tx_ow[k] = v[k].tx * o;
        out->ty_ow[k] = v[k].ty * o;
        out->tz_ow[k] = v[k].tz * o;
    }
    return true;
}

/* -------------------------------------------------------------------------
 * Pass 2 & 3: Parallel Fused SoA Geometry + Tile Binning (Zero Locks!)
 * ------------------------------------------------------------------------- */
struct GeomBinChunk {
    Arena      arena;     /* private sub-arena carved from FrameArena */
    ScreenTri* tris;      /* surviving screen-space tris owned by this chunk */
    uint32_t   tri_cap;
    uint32_t   tri_count;
    uint32_t   submitted;
    TileBin*   bins;      /* tile_count bins pointing into this chunk's tris */
};

struct GeomBinCtx {
    const Renderer* r;
    const Scene*    scene;
    const float*    clip_x;
    const float*    clip_y;
    const float*    clip_z;
    const float*    clip_w;
    const uint32_t* mesh_voff;
    float           z_near;
    uint32_t        chunk_count;
    GeomBinChunk*   chunks;
};

static inline void tile_bin_push(Arena* arena, TileBin* bin, uint32_t tri_idx) {
    if (!bin->tail || bin->tail->count >= RB_BIN_BLOCK_TRIS) {
        TileBinNode* node = arena_push_array<TileBinNode>(arena, 1u, 64u);
        node->count = 0u;
        node->next  = nullptr;
        if (!bin->head) bin->head = node;
        else            bin->tail->next = node;
        bin->tail = node;
    }
    bin->tail->indices[bin->tail->count++] = tri_idx;
}

static inline void bin_single_tri(
    Arena*           arena,
    TileBin*         bins,
    uint32_t         tiles_x,
    uint32_t         tiles_y,
    const ScreenTri& t,
    uint32_t         tri_idx) {
    const int32_t max_tx = static_cast<int32_t>(tiles_x) - 1;
    const int32_t max_ty = static_cast<int32_t>(tiles_y) - 1;
    const int32_t tx0 = rb_clampi(t.min_x / static_cast<int32_t>(RB_TILE_SIZE), 0, max_tx);
    const int32_t tx1 = rb_clampi(t.max_x / static_cast<int32_t>(RB_TILE_SIZE), 0, max_tx);
    const int32_t ty0 = rb_clampi(t.min_y / static_cast<int32_t>(RB_TILE_SIZE), 0, max_ty);
    const int32_t ty1 = rb_clampi(t.max_y / static_cast<int32_t>(RB_TILE_SIZE), 0, max_ty);

    for (int32_t ty = ty0; ty <= ty1; ++ty) {
        TileBin* row = bins + static_cast<size_t>(ty) * tiles_x;
        for (int32_t tx = tx0; tx <= tx1; ++tx) {
            tile_bin_push(arena, &row[tx], tri_idx);
        }
    }
}

static void transform_mesh_verts_avx2(
    const MeshSoA& mesh,
    const Mat4&    vp,
    float* __restrict clip_x,
    float* __restrict clip_y,
    float* __restrict clip_z,
    float* __restrict clip_w) {
    const float* m = vp.m;
    const uint32_t vc = mesh.vertex_count;
    const float* __restrict px = mesh.pos_x;
    const float* __restrict py = mesh.pos_y;
    const float* __restrict pz = mesh.pos_z;

    uint32_t vi = 0;
    const __m512 m0  = _mm512_set1_ps(m[0]),  m4  = _mm512_set1_ps(m[4]),  m8  = _mm512_set1_ps(m[8]),  m12 = _mm512_set1_ps(m[12]);
    const __m512 m1  = _mm512_set1_ps(m[1]),  m5  = _mm512_set1_ps(m[5]),  m9  = _mm512_set1_ps(m[9]),  m13 = _mm512_set1_ps(m[13]);
    const __m512 m2  = _mm512_set1_ps(m[2]),  m6  = _mm512_set1_ps(m[6]),  m10 = _mm512_set1_ps(m[10]), m14 = _mm512_set1_ps(m[14]);
    const __m512 m3  = _mm512_set1_ps(m[3]),  m7  = _mm512_set1_ps(m[7]),  m11 = _mm512_set1_ps(m[11]), m15 = _mm512_set1_ps(m[15]);
    for (; vi + 16u <= vc; vi += 16u) {
        const __m512 vx = _mm512_loadu_ps(px + vi);
        const __m512 vy = _mm512_loadu_ps(py + vi);
        const __m512 vz = _mm512_loadu_ps(pz + vi);
        _mm512_storeu_ps(clip_x + vi, _mm512_fmadd_ps(m0, vx, _mm512_fmadd_ps(m4, vy, _mm512_fmadd_ps(m8,  vz, m12))));
        _mm512_storeu_ps(clip_y + vi, _mm512_fmadd_ps(m1, vx, _mm512_fmadd_ps(m5, vy, _mm512_fmadd_ps(m9,  vz, m13))));
        _mm512_storeu_ps(clip_z + vi, _mm512_fmadd_ps(m2, vx, _mm512_fmadd_ps(m6, vy, _mm512_fmadd_ps(m10, vz, m14))));
        _mm512_storeu_ps(clip_w + vi, _mm512_fmadd_ps(m3, vx, _mm512_fmadd_ps(m7, vy, _mm512_fmadd_ps(m11, vz, m15))));
    }
    if (vi + 8u <= vc) {
        const __m256 hm0  = _mm256_set1_ps(m[0]),  hm4  = _mm256_set1_ps(m[4]),  hm8  = _mm256_set1_ps(m[8]),  hm12 = _mm256_set1_ps(m[12]);
        const __m256 hm1  = _mm256_set1_ps(m[1]),  hm5  = _mm256_set1_ps(m[5]),  hm9  = _mm256_set1_ps(m[9]),  hm13 = _mm256_set1_ps(m[13]);
        const __m256 hm2  = _mm256_set1_ps(m[2]),  hm6  = _mm256_set1_ps(m[6]),  hm10 = _mm256_set1_ps(m[10]), hm14 = _mm256_set1_ps(m[14]);
        const __m256 hm3  = _mm256_set1_ps(m[3]),  hm7  = _mm256_set1_ps(m[7]),  hm11 = _mm256_set1_ps(m[11]), hm15 = _mm256_set1_ps(m[15]);
        const __m256 vx = _mm256_loadu_ps(px + vi);
        const __m256 vy = _mm256_loadu_ps(py + vi);
        const __m256 vz = _mm256_loadu_ps(pz + vi);
        _mm256_storeu_ps(clip_x + vi, simd_fmadd_ps(hm0, vx, simd_fmadd_ps(hm4, vy, simd_fmadd_ps(hm8,  vz, hm12))));
        _mm256_storeu_ps(clip_y + vi, simd_fmadd_ps(hm1, vx, simd_fmadd_ps(hm5, vy, simd_fmadd_ps(hm9,  vz, hm13))));
        _mm256_storeu_ps(clip_z + vi, simd_fmadd_ps(hm2, vx, simd_fmadd_ps(hm6, vy, simd_fmadd_ps(hm10, vz, hm14))));
        _mm256_storeu_ps(clip_w + vi, simd_fmadd_ps(hm3, vx, simd_fmadd_ps(hm7, vy, simd_fmadd_ps(hm11, vz, hm15))));
        vi += 8u;
    }
    for (; vi < vc; ++vi) {
        const float vx = px[vi], vy = py[vi], vz = pz[vi];
        clip_x[vi] = m[0]*vx + m[4]*vy + m[8]*vz  + m[12];
        clip_y[vi] = m[1]*vx + m[5]*vy + m[9]*vz  + m[13];
        clip_z[vi] = m[2]*vx + m[6]*vy + m[10]*vz + m[14];
        clip_w[vi] = m[3]*vx + m[7]*vy + m[11]*vz + m[15];
    }
}

static void geom_bin_chunk_job(uint32_t chunk_idx, void* vctx) {
    const GeomBinCtx* ctx = static_cast<const GeomBinCtx*>(vctx);
    const Renderer* r     = ctx->r;
    const Scene* scene    = ctx->scene;
    GeomBinChunk& chunk   = ctx->chunks[chunk_idx];
    const float z_near    = ctx->z_near;

    for (uint32_t mi = 0; mi < scene->mesh_count; ++mi) {
        const MeshSoA& mesh = scene->meshes[mi];
        const Material& mat = scene->materials[mesh.material_index];
        const bool double_sided = (mat.flags & RB_MAT_DOUBLE_SIDED) != 0u;

        const uint32_t total_tris = mesh.index_count / 3u;
        const uint32_t tri_start  = static_cast<uint32_t>((static_cast<uint64_t>(total_tris) * chunk_idx) / ctx->chunk_count);
        const uint32_t tri_end    = static_cast<uint32_t>((static_cast<uint64_t>(total_tris) * (chunk_idx + 1u)) / ctx->chunk_count);
        if (tri_start >= tri_end) continue;

        const uint32_t voff = ctx->mesh_voff[mi];
        const float* __restrict clip_x = ctx->clip_x + voff;
        const float* __restrict clip_y = ctx->clip_y + voff;
        const float* __restrict clip_z = ctx->clip_z + voff;
        const float* __restrict clip_w = ctx->clip_w + voff;
        const uint32_t* __restrict idx = mesh.indices;

        for (uint32_t t = tri_start; t < tri_end; ++t) {
            ++chunk.submitted;
            const uint32_t ii = t * 3u;
            const uint32_t i0 = idx[ii + 0u];
            const uint32_t i1 = idx[ii + 1u];
            const uint32_t i2 = idx[ii + 2u];

            const float w0 = clip_w[i0], w1 = clip_w[i1], w2 = clip_w[i2];
            const float z0 = clip_z[i0], z1 = clip_z[i1], z2 = clip_z[i2];

            const bool in0 = (w0 >= z_near && z0 >= 0.0f);
            const bool in1 = (w1 >= z_near && z1 >= 0.0f);
            const bool in2 = (w2 >= z_near && z2 >= 0.0f);
            if (!in0 && !in1 && !in2) continue;

            const float x0 = clip_x[i0], x1 = clip_x[i1], x2 = clip_x[i2];
            const float y0 = clip_y[i0], y1 = clip_y[i1], y2 = clip_y[i2];
            if (x0 < -w0 && x1 < -w1 && x2 < -w2) continue;
            if (x0 >  w0 && x1 >  w1 && x2 >  w2) continue;
            if (y0 < -w0 && y1 < -w1 && y2 < -w2) continue;
            if (y0 >  w0 && y1 >  w1 && y2 >  w2) continue;
            if (z0 >  w0 && z1 >  w1 && z2 >  w2) continue;

            if (in0 && in1 && in2) {
                /* Early-reject unclipped fast path: project, backface-cull & bbox check
                 * BEFORE loading pos/norm/tan/uv from 12 separate SoA arrays. */
                const float iw0 = 1.0f / w0;
                const float iw1 = 1.0f / w1;
                const float iw2 = 1.0f / w2;
                const float fw  = static_cast<float>(r->width);
                const float fh  = static_cast<float>(r->height);
                const float sx0 = (x0 * iw0 * 0.5f + 0.5f) * fw;
                const float sy0 = (1.0f - (y0 * iw0 * 0.5f + 0.5f)) * fh;
                const float sx1 = (x1 * iw1 * 0.5f + 0.5f) * fw;
                const float sy1 = (1.0f - (y1 * iw1 * 0.5f + 0.5f)) * fh;
                const float sx2 = (x2 * iw2 * 0.5f + 0.5f) * fw;
                const float sy2 = (1.0f - (y2 * iw2 * 0.5f + 0.5f)) * fh;

                const float area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
                if ((!double_sided && area2 >= 0.0f) || std::fabs(area2) < 1e-4f) continue;

                const float fmin_x = rb_minf(sx0, rb_minf(sx1, sx2));
                const float fmax_x = rb_maxf(sx0, rb_maxf(sx1, sx2));
                const float fmin_y = rb_minf(sy0, rb_minf(sy1, sy2));
                const float fmax_y = rb_maxf(sy0, rb_maxf(sy1, sy2));
                if (fmax_x < 0.0f || fmin_x >= fw || fmax_y < 0.0f || fmin_y >= fh) continue;

                const int32_t min_x = rb_maxi(0, fast_floor_i32(fmin_x) & ~1);
                const int32_t min_y = rb_maxi(0, fast_floor_i32(fmin_y) & ~1);
                const int32_t max_x = rb_mini(static_cast<int32_t>(r->width) - 1, static_cast<int32_t>(std::ceil(fmax_x)));
                const int32_t max_y = rb_mini(static_cast<int32_t>(r->height) - 1, static_cast<int32_t>(std::ceil(fmax_y)));
                if (min_x > max_x || min_y > max_y || chunk.tri_count >= chunk.tri_cap) continue;

                ScreenTri& st = chunk.tris[chunk.tri_count];
                st.sx[0] = sx0; st.sy[0] = sy0; st.sz[0] = z0 * iw0; st.inv_w[0] = iw0;
                st.sx[1] = sx1; st.sy[1] = sy1; st.sz[1] = z1 * iw1; st.inv_w[1] = iw1;
                st.sx[2] = sx2; st.sy[2] = sy2; st.sz[2] = z2 * iw2; st.inv_w[2] = iw2;
                st.u_ow[0]  = mesh.uv_u[i0]   * iw0; st.v_ow[0]  = mesh.uv_v[i0]   * iw0;
                st.u_ow[1]  = mesh.uv_u[i1]   * iw1; st.v_ow[1]  = mesh.uv_v[i1]   * iw1;
                st.u_ow[2]  = mesh.uv_u[i2]   * iw2; st.v_ow[2]  = mesh.uv_v[i2]   * iw2;
                st.wx_ow[0] = mesh.pos_x[i0]  * iw0; st.wy_ow[0] = mesh.pos_y[i0]  * iw0; st.wz_ow[0] = mesh.pos_z[i0]  * iw0;
                st.wx_ow[1] = mesh.pos_x[i1]  * iw1; st.wy_ow[1] = mesh.pos_y[i1]  * iw1; st.wz_ow[1] = mesh.pos_z[i1]  * iw1;
                st.wx_ow[2] = mesh.pos_x[i2]  * iw2; st.wy_ow[2] = mesh.pos_y[i2]  * iw2; st.wz_ow[2] = mesh.pos_z[i2]  * iw2;
                st.nx_ow[0] = mesh.norm_x[i0] * iw0; st.ny_ow[0] = mesh.norm_y[i0] * iw0; st.nz_ow[0] = mesh.norm_z[i0] * iw0;
                st.nx_ow[1] = mesh.norm_x[i1] * iw1; st.ny_ow[1] = mesh.norm_y[i1] * iw1; st.nz_ow[1] = mesh.norm_z[i1] * iw1;
                st.nx_ow[2] = mesh.norm_x[i2] * iw2; st.ny_ow[2] = mesh.norm_y[i2] * iw2; st.nz_ow[2] = mesh.norm_z[i2] * iw2;
                st.tx_ow[0] = mesh.tan_x[i0]  * iw0; st.ty_ow[0] = mesh.tan_y[i0]  * iw0; st.tz_ow[0] = mesh.tan_z[i0]  * iw0;
                st.tx_ow[1] = mesh.tan_x[i1]  * iw1; st.ty_ow[1] = mesh.tan_y[i1]  * iw1; st.tz_ow[1] = mesh.tan_z[i1]  * iw1;
                st.tx_ow[2] = mesh.tan_x[i2]  * iw2; st.ty_ow[2] = mesh.tan_y[i2]  * iw2; st.tz_ow[2] = mesh.tan_z[i2]  * iw2;
                st.tan_w          = mesh.tan_w[i0];
                st.min_x          = min_x;
                st.max_x          = max_x;
                st.min_y          = min_y;
                st.max_y          = max_y;
                st.inv_area       = 1.0f / area2;
                st.min_z          = rb_minf(st.sz[0], rb_minf(st.sz[1], st.sz[2]));
                st.material_index = mesh.material_index;

                const uint32_t local_idx = chunk.tri_count++;
                bin_single_tri(&chunk.arena, chunk.bins, r->tiles_x, r->tiles_y, chunk.tris[local_idx], local_idx);
            } else {
                ClipVert cv[3];
                const uint32_t ids[3] = { i0, i1, i2 };
                for (int k = 0; k < 3; ++k) {
                    const uint32_t id = ids[k];
                    cv[k].cx = clip_x[id]; cv[k].cy = clip_y[id];
                    cv[k].cz = clip_z[id]; cv[k].cw = clip_w[id];
                    cv[k].wx = mesh.pos_x[id];  cv[k].wy = mesh.pos_y[id];  cv[k].wz = mesh.pos_z[id];
                    cv[k].nx = mesh.norm_x[id]; cv[k].ny = mesh.norm_y[id]; cv[k].nz = mesh.norm_z[id];
                    cv[k].tx = mesh.tan_x[id];  cv[k].ty = mesh.tan_y[id];  cv[k].tz = mesh.tan_z[id];
                    cv[k].tw = mesh.tan_w[id];
                    cv[k].u  = mesh.uv_u[id];   cv[k].v  = mesh.uv_v[id];
                }
                ClipVert clipped[4];
                const int n = clip_tri_near_plane(cv, z_near, clipped);
                for (int c = 1; c + 1 < n; ++c) {
                    ClipVert sub[3] = { clipped[0], clipped[c], clipped[c + 1] };
                    if (chunk.tri_count < chunk.tri_cap &&
                        setup_screen_tri(&chunk.tris[chunk.tri_count], sub, r->width, r->height, mesh.material_index, double_sided)) {
                        const uint32_t local_idx = chunk.tri_count++;
                        bin_single_tri(&chunk.arena, chunk.bins, r->tiles_x, r->tiles_y, chunk.tris[local_idx], local_idx);
                    }
                }
            }
        }
    }
    }

/* -------------------------------------------------------------------------
 * Pass 5: Texture Sampling (Bilinear + up to 8x Anisotropic Filtering)
 * ------------------------------------------------------------------------- */
struct TexSample {
    float r, g, b, a;
};

/* Precomputed anisotropic footprint shared across all 4 pixels in a 2x2 quad (and both albedo/normal!) */
struct AnisoParams {
    uint32_t mip_idx;
    int      taps;
    float    inv_taps;
    float    maj_du;
    float    maj_dv;
    float    step_u;
    float    step_v;
    float    start_off_u;
    float    start_off_v;
};

static inline AnisoParams compute_aniso_params(
    const Texture& tex,
    float du_dx, float dv_dx,
    float du_dy, float dv_dy,
    bool  enable_aniso) {
    AnisoParams ap{};
    if (!enable_aniso || tex.mip_count <= 1u) {
        ap.mip_idx  = 0u;
        ap.taps     = 1;
        ap.inv_taps = 1.0f;
        return ap;
    }

    const float fw = static_cast<float>(tex.width);
    const float fh = static_cast<float>(tex.height);

    const float dux = du_dx * fw, dvx = dv_dx * fh;
    const float duy = du_dy * fw, dvy = dv_dy * fh;

    const float len_x_sq = dux * dux + dvx * dvx;
    const float len_y_sq = duy * duy + dvy * dvy;

    float major_len_sq, minor_len_sq;
    float maj_du, maj_dv;
    if (len_x_sq >= len_y_sq) {
        major_len_sq = len_x_sq;
        minor_len_sq = len_y_sq;
        maj_du = du_dx;
        maj_dv = dv_dx;
    } else {
        major_len_sq = len_y_sq;
        minor_len_sq = len_x_sq;
        maj_du = du_dy;
        maj_dv = dv_dy;
    }

    const float major_inv = rb_fast_rsqrt(rb_maxf(major_len_sq, 1e-6f));
    const float major_len = major_len_sq * major_inv;
    const float minor_len = std::sqrt(rb_maxf(minor_len_sq, 1e-6f));

    /* Clamp anisotropy ratio to [1, 8] */
    float ratio = major_len / minor_len;
    if (ratio > 8.0f) ratio = 8.0f;
    const int taps = rb_clampi(static_cast<int>(ratio + 0.9999f), 1, 8);

    const float inv_taps = 1.0f / static_cast<float>(taps);
    const float effective_minor = rb_maxf(major_len * inv_taps, minor_len);
    const float lod_f = rb_maxf(0.0f, rb_fast_log2(rb_maxf(effective_minor, 1.0f)));
    const uint32_t max_mip = tex.mip_count - 1u;

    ap.mip_idx     = static_cast<uint32_t>(rb_clampi(static_cast<int32_t>(lod_f), 0, static_cast<int32_t>(max_mip)));
    ap.taps        = taps;
    ap.inv_taps    = inv_taps;
    ap.maj_du      = maj_du;
    ap.maj_dv      = maj_dv;
    ap.step_u      = maj_du * inv_taps;
    ap.step_v      = maj_dv * inv_taps;
    ap.start_off_u = -maj_du * 0.5f + ap.step_u * 0.5f;
    ap.start_off_v = -maj_dv * 0.5f + ap.step_v * 0.5f;
    return ap;
}

static inline uint32_t load_texel_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v)); /* strict-aliasing safe; compiles to a single mov */
    return v;
}

static constexpr float RB_INV_255_FIXED16 = 1.0f / (255.0f * 65536.0f);

#if defined(RB_HAS_SSE)
static inline __m128i bilinear_blend_4u32_fixed(
    uint32_t c00, uint32_t c10,
    uint32_t c01, uint32_t c11,
    int32_t  tx,  int32_t  ty) {
    const int32_t om_tx = 256 - tx;
    const int32_t om_ty = 256 - ty;

    const __m128i p00 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int32_t>(c00)));
    const __m128i p10 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int32_t>(c10)));
    const __m128i p01 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int32_t>(c01)));
    const __m128i p11 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int32_t>(c11)));

    const __m128i w00 = _mm_set1_epi32(om_tx * om_ty);
    const __m128i w10 = _mm_set1_epi32(tx    * om_ty);
    const __m128i w01 = _mm_set1_epi32(om_tx * ty);
    const __m128i w11 = _mm_set1_epi32(tx    * ty);

    const __m128i top = _mm_add_epi32(_mm_mullo_epi32(p00, w00), _mm_mullo_epi32(p10, w10));
    const __m128i bot = _mm_add_epi32(_mm_mullo_epi32(p01, w01), _mm_mullo_epi32(p11, w11));
    return _mm_add_epi32(top, bot); /* scaled by 65536 * 255 */
}

static inline __m128i sample_mip_bilinear_pow2_fixed(const TextureMip& mip, float u, float v) {
    const float fx = u * static_cast<float>(mip.width)  - 0.5f;
    const float fy = v * static_cast<float>(mip.height) - 0.5f;
    const int32_t ix = fast_floor_i32(fx);
    const int32_t iy = fast_floor_i32(fy);
    const int32_t tx = rb_clampi(static_cast<int32_t>((fx - static_cast<float>(ix)) * 256.0f), 0, 256);
    const int32_t ty = rb_clampi(static_cast<int32_t>((fy - static_cast<float>(iy)) * 256.0f), 0, 256);

    const int32_t x0 = ix & mip.w_mask;
    const int32_t x1 = (ix + 1) & mip.w_mask;
    const int32_t y0 = iy & mip.h_mask;
    const int32_t y1 = (iy + 1) & mip.h_mask;

    const size_t w = mip.width;
    const uint8_t* __restrict r0 = mip.pixels + (static_cast<size_t>(y0) * w) * 4u;
    const uint8_t* __restrict r1 = mip.pixels + (static_cast<size_t>(y1) * w) * 4u;
    const uint32_t c00 = load_texel_u32(r0 + static_cast<size_t>(x0) * 4u);
    const uint32_t c10 = load_texel_u32(r0 + static_cast<size_t>(x1) * 4u);
    const uint32_t c01 = load_texel_u32(r1 + static_cast<size_t>(x0) * 4u);
    const uint32_t c11 = load_texel_u32(r1 + static_cast<size_t>(x1) * 4u);

    return bilinear_blend_4u32_fixed(c00, c10, c01, c11, tx, ty);
}

static inline TexSample fixed_rgba_to_sample(__m128i sum_i, float scale) {
    const __m128 v = _mm_mul_ps(_mm_cvtepi32_ps(sum_i), _mm_set1_ps(scale));
    alignas(16) float out[4];
    _mm_store_ps(out, v);
    return TexSample{ out[0], out[1], out[2], out[3] };
}
#endif

static inline TexSample sample_mip_bilinear_pow2(const TextureMip& mip, float u, float v) {
#if defined(RB_HAS_SSE)
    return fixed_rgba_to_sample(sample_mip_bilinear_pow2_fixed(mip, u, v), RB_INV_255_FIXED16);
#else
    const float fx = u * static_cast<float>(mip.width)  - 0.5f;
    const float fy = v * static_cast<float>(mip.height) - 0.5f;
    const int32_t ix = fast_floor_i32(fx);
    const int32_t iy = fast_floor_i32(fy);
    const float tx = fx - static_cast<float>(ix);
    const float ty = fy - static_cast<float>(iy);

    const int32_t x0 = ix & mip.w_mask;
    const int32_t x1 = (ix + 1) & mip.w_mask;
    const int32_t y0 = iy & mip.h_mask;
    const int32_t y1 = (iy + 1) & mip.h_mask;

    const size_t w = mip.width;
    const uint8_t* __restrict r0 = mip.pixels + (static_cast<size_t>(y0) * w) * 4u;
    const uint8_t* __restrict r1 = mip.pixels + (static_cast<size_t>(y1) * w) * 4u;
    const uint8_t* p00 = r0 + static_cast<size_t>(x0) * 4u;
    const uint8_t* p10 = r0 + static_cast<size_t>(x1) * 4u;
    const uint8_t* p01 = r1 + static_cast<size_t>(x0) * 4u;
    const uint8_t* p11 = r1 + static_cast<size_t>(x1) * 4u;

    const float om_tx = 1.0f - tx;
    const float om_ty = 1.0f - ty;
    const float inv255 = 1.0f / 255.0f;
    const float w00 = om_tx * om_ty * inv255;
    const float w10 = tx    * om_ty * inv255;
    const float w01 = om_tx * ty    * inv255;
    const float w11 = tx    * ty    * inv255;

    return TexSample{
        p00[0]*w00 + p10[0]*w10 + p01[0]*w01 + p11[0]*w11,
        p00[1]*w00 + p10[1]*w10 + p01[1]*w01 + p11[1]*w11,
        p00[2]*w00 + p10[2]*w10 + p01[2]*w01 + p11[2]*w11,
        p00[3]*w00 + p10[3]*w10 + p01[3]*w01 + p11[3]*w11
    };
#endif
}

static inline TexSample sample_mip_bilinear(const TextureMip& mip, float u, float v) {
    if (mip.w_mask && mip.h_mask) {
        return sample_mip_bilinear_pow2(mip, u, v);
    }
    const float fx = u * static_cast<float>(mip.width)  - 0.5f;
    const float fy = v * static_cast<float>(mip.height) - 0.5f;
    const int32_t ix = fast_floor_i32(fx);
    const int32_t iy = fast_floor_i32(fy);

    const int32_t mw = static_cast<int32_t>(mip.width);
    const int32_t mh = static_cast<int32_t>(mip.height);
    const int32_t x0 = ((ix % mw) + mw) % mw;
    const int32_t x1 = (x0 + 1) % mw;
    const int32_t y0 = ((iy % mh) + mh) % mh;
    const int32_t y1 = (y0 + 1) % mh;

    const uint32_t w = mip.width;
    const uint8_t* p00 = mip.pixels + (static_cast<size_t>(y0) * w + static_cast<size_t>(x0)) * 4u;
    const uint8_t* p10 = mip.pixels + (static_cast<size_t>(y0) * w + static_cast<size_t>(x1)) * 4u;
    const uint8_t* p01 = mip.pixels + (static_cast<size_t>(y1) * w + static_cast<size_t>(x0)) * 4u;
    const uint8_t* p11 = mip.pixels + (static_cast<size_t>(y1) * w + static_cast<size_t>(x1)) * 4u;

#if defined(RB_HAS_SSE)
    const int32_t tx = rb_clampi(static_cast<int32_t>((fx - static_cast<float>(ix)) * 256.0f), 0, 256);
    const int32_t ty = rb_clampi(static_cast<int32_t>((fy - static_cast<float>(iy)) * 256.0f), 0, 256);
    return fixed_rgba_to_sample(
        bilinear_blend_4u32_fixed(
            load_texel_u32(p00), load_texel_u32(p10),
            load_texel_u32(p01), load_texel_u32(p11), tx, ty),
        RB_INV_255_FIXED16);
#else
    const float tx = fx - static_cast<float>(ix);
    const float ty = fy - static_cast<float>(iy);
    const float inv255 = 1.0f / 255.0f;
    const float w00 = (1.0f - tx) * (1.0f - ty) * inv255;
    const float w10 = tx          * (1.0f - ty) * inv255;
    const float w01 = (1.0f - tx) * ty          * inv255;
    const float w11 = tx          * ty          * inv255;

    return TexSample{
        p00[0]*w00 + p10[0]*w10 + p01[0]*w01 + p11[0]*w11,
        p00[1]*w00 + p10[1]*w10 + p01[1]*w01 + p11[1]*w11,
        p00[2]*w00 + p10[2]*w10 + p01[2]*w01 + p11[2]*w11,
        p00[3]*w00 + p10[3]*w10 + p01[3]*w01 + p11[3]*w11
    };
#endif
}

static inline TexSample sample_texture_aniso_fast(
    const Texture&     tex,
    const AnisoParams& ap,
    float u, float v) {
    const uint32_t mip_idx = ap.mip_idx < tex.mip_count ? ap.mip_idx : (tex.mip_count - 1u);
    const TextureMip& mip = tex.mips[mip_idx];

    if (ap.taps == 1) {
        return sample_mip_bilinear(mip, u, v);
    }

    float su = u + ap.start_off_u;
    float sv = v + ap.start_off_v;

#if defined(RB_HAS_AVX2)
    /* Use 8-wide AVX2 gather only when most lanes are active (taps >= 5); SSE scalar loop beats gather for 2-4 taps */
    if (mip.w_mask && mip.h_mask && ap.taps >= 5) {
        const __m256 v_lane = _mm256_set_ps(7.0f, 6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f, 0.0f);
        const __m256 v_su   = simd_fmadd_ps(_mm256_set1_ps(ap.step_u), v_lane, _mm256_set1_ps(su));
        const __m256 v_sv   = simd_fmadd_ps(_mm256_set1_ps(ap.step_v), v_lane, _mm256_set1_ps(sv));

        const __m256 v_half = _mm256_set1_ps(0.5f);
        const __m256 v_fx   = _mm256_sub_ps(_mm256_mul_ps(v_su, _mm256_set1_ps(static_cast<float>(mip.width))),  v_half);
        const __m256 v_fy   = _mm256_sub_ps(_mm256_mul_ps(v_sv, _mm256_set1_ps(static_cast<float>(mip.height))), v_half);

        const __m256 v_flx  = _mm256_floor_ps(v_fx);
        const __m256 v_fly  = _mm256_floor_ps(v_fy);
        const __m256i v_ix  = _mm256_cvttps_epi32(v_flx);
        const __m256i v_iy  = _mm256_cvttps_epi32(v_fly);

        const __m256 v_256  = _mm256_set1_ps(256.0f);
        const __m256i v_tx  = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(v_fx, v_flx), v_256));
        const __m256i v_ty  = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(v_fy, v_fly), v_256));
        const __m256i v_omx = _mm256_sub_epi32(_mm256_set1_epi32(256), v_tx);
        const __m256i v_omy = _mm256_sub_epi32(_mm256_set1_epi32(256), v_ty);

        const __m256i v_wmask = _mm256_set1_epi32(mip.w_mask);
        const __m256i v_hmask = _mm256_set1_epi32(mip.h_mask);
        const __m256i v_one_i = _mm256_set1_epi32(1);
        const __m256i v_x0 = _mm256_and_si256(v_ix, v_wmask);
        const __m256i v_x1 = _mm256_and_si256(_mm256_add_epi32(v_ix, v_one_i), v_wmask);
        const __m256i v_y0 = _mm256_and_si256(v_iy, v_hmask);
        const __m256i v_y1 = _mm256_and_si256(_mm256_add_epi32(v_iy, v_one_i), v_hmask);

        const int shift = __builtin_ctz(mip.width);
        const __m256i v_r0 = _mm256_slli_epi32(v_y0, shift);
        const __m256i v_r1 = _mm256_slli_epi32(v_y1, shift);

        const __m256i v_idx00 = _mm256_add_epi32(v_r0, v_x0);
        const __m256i v_idx10 = _mm256_add_epi32(v_r0, v_x1);
        const __m256i v_idx01 = _mm256_add_epi32(v_r1, v_x0);
        const __m256i v_idx11 = _mm256_add_epi32(v_r1, v_x1);

        const __m256i v_lane_i = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        const __m256i v_mask   = _mm256_cmpgt_epi32(_mm256_set1_epi32(ap.taps), v_lane_i);
        const __m256i v_zero_i = _mm256_setzero_si256();
        const int* base = reinterpret_cast<const int*>(mip.pixels);

        const __m256i c00 = _mm256_mask_i32gather_epi32(v_zero_i, base, v_idx00, v_mask, 4);
        const __m256i c10 = _mm256_mask_i32gather_epi32(v_zero_i, base, v_idx10, v_mask, 4);
        const __m256i c01 = _mm256_mask_i32gather_epi32(v_zero_i, base, v_idx01, v_mask, 4);
        const __m256i c11 = _mm256_mask_i32gather_epi32(v_zero_i, base, v_idx11, v_mask, 4);

        const __m256i w00 = _mm256_and_si256(_mm256_mullo_epi32(v_omx, v_omy), v_mask);
        const __m256i w10 = _mm256_and_si256(_mm256_mullo_epi32(v_tx,  v_omy), v_mask);
        const __m256i w01 = _mm256_and_si256(_mm256_mullo_epi32(v_omx, v_ty),  v_mask);
        const __m256i w11 = _mm256_and_si256(_mm256_mullo_epi32(v_tx,  v_ty),  v_mask);

        const __m256i ff = _mm256_set1_epi32(0xFF);
        auto blend_ch = [&](int sh) -> int32_t {
            const __m256i p00 = _mm256_and_si256(_mm256_srli_epi32(c00, sh), ff);
            const __m256i p10 = _mm256_and_si256(_mm256_srli_epi32(c10, sh), ff);
            const __m256i p01 = _mm256_and_si256(_mm256_srli_epi32(c01, sh), ff);
            const __m256i p11 = _mm256_and_si256(_mm256_srli_epi32(c11, sh), ff);
            const __m256i acc = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(p00, w00), _mm256_mullo_epi32(p10, w10)),
                _mm256_add_epi32(_mm256_mullo_epi32(p01, w01), _mm256_mullo_epi32(p11, w11)));
            /* Horizontal sum across 8 lanes */
            const __m128i lo  = _mm256_castsi256_si128(acc);
            const __m128i hi  = _mm256_extracti128_si256(acc, 1);
            const __m128i s4  = _mm_add_epi32(lo, hi);
            const __m128i s2  = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i s1  = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s1);
        };

        const float scale = ap.inv_taps * RB_INV_255_FIXED16;
        return TexSample{
            static_cast<float>(blend_ch(0))  * scale,
            static_cast<float>(blend_ch(8))  * scale,
            static_cast<float>(blend_ch(16)) * scale,
            static_cast<float>(blend_ch(24)) * scale
        };
    }
#endif

#if defined(RB_HAS_SSE)
    if (mip.w_mask && mip.h_mask) {
        __m128i acc = _mm_setzero_si128();
        for (int t = 0; t < ap.taps; ++t) {
            acc = _mm_add_epi32(acc, sample_mip_bilinear_pow2_fixed(mip, su, sv));
            su += ap.step_u;
            sv += ap.step_v;
        }
        return fixed_rgba_to_sample(acc, ap.inv_taps * RB_INV_255_FIXED16);
    }
#endif

    float ar = 0.0f, ag = 0.0f, ab = 0.0f, aa = 0.0f;
    if (mip.w_mask && mip.h_mask) {
        for (int t = 0; t < ap.taps; ++t) {
            const TexSample s = sample_mip_bilinear_pow2(mip, su, sv);
            ar += s.r; ag += s.g; ab += s.b; aa += s.a;
            su += ap.step_u;
            sv += ap.step_v;
        }
    } else {
        for (int t = 0; t < ap.taps; ++t) {
            const TexSample s = sample_mip_bilinear(mip, su, sv);
            ar += s.r; ag += s.g; ab += s.b; aa += s.a;
            su += ap.step_u;
            sv += ap.step_v;
        }
    }
    return TexSample{ ar * ap.inv_taps, ag * ap.inv_taps, ab * ap.inv_taps, aa * ap.inv_taps };
}

/* -------------------------------------------------------------------------
 * Pass 4 & 6: 2x2 Quad Tile Rasterizer + Normal Mapping + Blinn-Phong
 * ------------------------------------------------------------------------- */
struct PreparedLight {
    uint32_t type;
    float    px, py, pz; /* pre-normalized direction if directional, world pos if point */
    float    cr, cg, cb;
    float    intensity;
};

struct RasterCtx {
    Renderer*            r;
    const Scene*         scene;
    const GeomBinChunk*  chunks;
    uint32_t             chunk_count;
    const PreparedLight* lights;
    uint32_t             light_count;
    Vec3                 cam_pos;
    uint32_t             pass_flags;
};

static inline float edge_fn(float ax, float ay, float bx, float by, float px, float py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

#if defined(RB_HAS_SSE)
/*
 * Compile-time specialized triangle rasterizer (C++20 `if constexpr`).
 * Every material flag (HasAlbedo, HasNormal, AlphaCut, HasEmiss) is resolved
 * once per triangle instead of inside the 2x2 pixel loop.
 */
template <bool HasAlbedo, bool HasNormal, bool AlphaCut, bool HasEmiss>
static void rasterize_tri_sse(
    const ScreenTri&     tri,
    const Material&      mat,
    const Scene*         scene,
    const RasterCtx*     ctx,
    float* __restrict    depth,
    float* __restrict    cr,
    float* __restrict    cg,
    float* __restrict    cb,
    int32_t              tile_x0,
    int32_t              tile_y0,
    int32_t              x0,
    int32_t              y0,
    int32_t              x1,
    int32_t              y1,
    float                row_b0,
    float                row_b1,
    float                step0_x,
    float                step0_y,
    float                step1_x,
    float                step1_y,
    bool                 use_aniso,
    Vec3                 cam_pos) {
    /* Preload triangle attributes into 4-wide SSE registers once per triangle */
    const __m128 v_step0_off = _mm_set_ps(step0_x + step0_y, step0_y, step0_x, 0.0f);
    const __m128 v_step1_off = _mm_set_ps(step1_x + step1_y, step1_y, step1_x, 0.0f);
    const __m128 v_one       = _mm_set1_ps(1.0f);
    const __m128 v_zero      = _mm_setzero_ps();

    const __m128 v_sz0 = _mm_set1_ps(tri.sz[0]), v_sz1 = _mm_set1_ps(tri.sz[1]), v_sz2 = _mm_set1_ps(tri.sz[2]);
    const __m128 v_iw0 = _mm_set1_ps(tri.inv_w[0]), v_iw1 = _mm_set1_ps(tri.inv_w[1]), v_iw2 = _mm_set1_ps(tri.inv_w[2]);
    const __m128 v_u0  = _mm_set1_ps(tri.u_ow[0]),  v_u1  = _mm_set1_ps(tri.u_ow[1]),  v_u2  = _mm_set1_ps(tri.u_ow[2]);
    const __m128 v_v0  = _mm_set1_ps(tri.v_ow[0]),  v_v1  = _mm_set1_ps(tri.v_ow[1]),  v_v2  = _mm_set1_ps(tri.v_ow[2]);

    const __m128 v_wx0 = _mm_set1_ps(tri.wx_ow[0]), v_wx1 = _mm_set1_ps(tri.wx_ow[1]), v_wx2 = _mm_set1_ps(tri.wx_ow[2]);
    const __m128 v_wy0 = _mm_set1_ps(tri.wy_ow[0]), v_wy1 = _mm_set1_ps(tri.wy_ow[1]), v_wy2 = _mm_set1_ps(tri.wy_ow[2]);
    const __m128 v_wz0 = _mm_set1_ps(tri.wz_ow[0]), v_wz1 = _mm_set1_ps(tri.wz_ow[1]), v_wz2 = _mm_set1_ps(tri.wz_ow[2]);

    const __m128 v_nx0 = _mm_set1_ps(tri.nx_ow[0]), v_nx1 = _mm_set1_ps(tri.nx_ow[1]), v_nx2 = _mm_set1_ps(tri.nx_ow[2]);
    const __m128 v_ny0 = _mm_set1_ps(tri.ny_ow[0]), v_ny1 = _mm_set1_ps(tri.ny_ow[1]), v_ny2 = _mm_set1_ps(tri.ny_ow[2]);
    const __m128 v_nz0 = _mm_set1_ps(tri.nz_ow[0]), v_nz1 = _mm_set1_ps(tri.nz_ow[1]), v_nz2 = _mm_set1_ps(tri.nz_ow[2]);

    const __m128 v_tx0 = _mm_set1_ps(tri.tx_ow[0]), v_tx1 = _mm_set1_ps(tri.tx_ow[1]), v_tx2 = _mm_set1_ps(tri.tx_ow[2]);
    const __m128 v_ty0 = _mm_set1_ps(tri.ty_ow[0]), v_ty1 = _mm_set1_ps(tri.ty_ow[1]), v_ty2 = _mm_set1_ps(tri.ty_ow[2]);
    const __m128 v_tz0 = _mm_set1_ps(tri.tz_ow[0]), v_tz1 = _mm_set1_ps(tri.tz_ow[1]), v_tz2 = _mm_set1_ps(tri.tz_ow[2]);
    const __m128 v_tan_w = _mm_set1_ps(tri.tan_w);

    const __m128 v_cam_x = _mm_set1_ps(cam_pos.x);
    const __m128 v_cam_y = _mm_set1_ps(cam_pos.y);
    const __m128 v_cam_z = _mm_set1_ps(cam_pos.z);

    const __m128 v_eps_w = _mm_set1_ps(1e-8f);
    const __m128 v_eps_n = _mm_set1_ps(1e-12f);

    if constexpr (AlphaCut && !HasAlbedo) {
        if (mat.base_color[3] < 0.5f) return;
    }

    for (int32_t qy = y0; qy <= y1; qy += 2) {
        float b0_cur = row_b0;
        float b1_cur = row_b1;
        const uint32_t y_mask = (qy + 1 <= y1) ? 0xFu : 0x3u;

        for (int32_t qx = x0; qx <= x1; qx += 2) {
            /* Evaluate all 4 corners of the 2x2 quad in parallel (SSE) */
            const __m128 vb0 = _mm_add_ps(_mm_set1_ps(b0_cur), v_step0_off);
            const __m128 vb1 = _mm_add_ps(_mm_set1_ps(b1_cur), v_step1_off);
            const __m128 vb2 = _mm_sub_ps(_mm_sub_ps(v_one, vb0), vb1);

            const __m128 v_in = _mm_and_ps(
                _mm_cmpge_ps(vb0, v_zero),
                _mm_and_ps(_mm_cmpge_ps(vb1, v_zero), _mm_cmpge_ps(vb2, v_zero)));
            const uint32_t x_mask = (qx + 1 <= x1) ? 0xFu : 0x5u;
            uint32_t mask = static_cast<uint32_t>(_mm_movemask_ps(v_in)) & x_mask & y_mask;

            if (mask != 0u) {
                /* True Early-Z: compute all 4 depths in SSE and reject occluded quads early */
                const __m128 vz = simd4_fmadd_ps(vb0, v_sz0, simd4_fmadd_ps(vb1, v_sz1, _mm_mul_ps(vb2, v_sz2)));
                alignas(16) float qz[4];
                _mm_store_ps(qz, vz);

                size_t qpidx[4] = {};
                for (int p = 0; p < 4; ++p) {
                    if ((mask & (1u << p)) == 0u) continue;
                    const int32_t px = (qx - tile_x0) + (p & 1);
                    const int32_t py = (qy - tile_y0) + (p >> 1);
                    const size_t pidx = (static_cast<size_t>(py) << 5) | static_cast<size_t>(px);
                    if (qz[p] >= depth[pidx] || qz[p] < 0.0f || qz[p] > 1.0f) {
                        mask &= ~(1u << p);
                    } else {
                        qpidx[p] = pidx;
                    }
                }

                if (mask != 0u) {
                    /* 4-wide perspective-correct UVs across the whole 2x2 quad */
                    const __m128 viw = simd4_fmadd_ps(vb0, v_iw0, simd4_fmadd_ps(vb1, v_iw1, _mm_mul_ps(vb2, v_iw2)));
                    const __m128 v_valid_w = _mm_cmpgt_ps(viw, v_eps_w);
                    const __m128 viw_c = _mm_max_ps(viw, v_eps_w);
                    const __m128 rcp_w = _mm_rcp_ps(viw_c);
                    const __m128 vw_est = _mm_mul_ps(rcp_w, _mm_sub_ps(_mm_set1_ps(2.0f), _mm_mul_ps(viw_c, rcp_w)));
                    const __m128 vw = _mm_and_ps(v_valid_w, vw_est);

                    alignas(16) float qu[4], qv[4];
                    AnisoParams quad_ap{};
                    if constexpr (HasAlbedo || HasNormal || HasEmiss) {
                        const __m128 vu = _mm_mul_ps(simd4_fmadd_ps(vb0, v_u0, simd4_fmadd_ps(vb1, v_u1, _mm_mul_ps(vb2, v_u2))), vw);
                        const __m128 vv = _mm_mul_ps(simd4_fmadd_ps(vb0, v_v0, simd4_fmadd_ps(vb1, v_v1, _mm_mul_ps(vb2, v_v2))), vw);
                        _mm_store_ps(qu, vu);
                        _mm_store_ps(qv, vv);

                        if constexpr (HasAlbedo) {
                            quad_ap = compute_aniso_params(
                                scene->textures[mat.albedo_tex],
                                qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
                        } else if constexpr (HasNormal) {
                            quad_ap = compute_aniso_params(
                                scene->textures[mat.normal_tex],
                                qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
                        }
                    }

                    /* Sample albedo (and optional alpha cutout) for surviving pixels */
                    alignas(16) float ar[4] = { mat.base_color[0], mat.base_color[0], mat.base_color[0], mat.base_color[0] };
                    alignas(16) float ag[4] = { mat.base_color[1], mat.base_color[1], mat.base_color[1], mat.base_color[1] };
                    alignas(16) float ab[4] = { mat.base_color[2], mat.base_color[2], mat.base_color[2], mat.base_color[2] };
                    if constexpr (HasAlbedo) {
                        const Texture& atex = scene->textures[mat.albedo_tex];
                        const float base_a  = mat.base_color[3];
                        for (int p = 0; p < 4; ++p) {
                            if ((mask & (1u << p)) == 0u) continue;
                            const TexSample s = sample_texture_aniso_fast(atex, quad_ap, qu[p], qv[p]);
                            if constexpr (AlphaCut) {
                                if ((base_a * s.a) < 0.5f) {
                                    mask &= ~(1u << p);
                                    continue;
                                }
                            } else {
                                (void)base_a;
                            }
                            ar[p] *= s.r;
                            ag[p] *= s.g;
                            ab[p] *= s.b;
                        }
                    }

                    if (mask != 0u) {
                        /* Convert sRGB texture albedo to approximate linear (square) in 4-wide SSE */
                        __m128 v_lr = _mm_load_ps(ar); v_lr = _mm_mul_ps(v_lr, v_lr);
                        __m128 v_lg = _mm_load_ps(ag); v_lg = _mm_mul_ps(v_lg, v_lg);
                        __m128 v_lb = _mm_load_ps(ab); v_lb = _mm_mul_ps(v_lb, v_lb);

                        /* 4-wide interpolated world pos & normal */
                        const __m128 v_wpx = _mm_mul_ps(simd4_fmadd_ps(vb0, v_wx0, simd4_fmadd_ps(vb1, v_wx1, _mm_mul_ps(vb2, v_wx2))), vw);
                        const __m128 v_wpy = _mm_mul_ps(simd4_fmadd_ps(vb0, v_wy0, simd4_fmadd_ps(vb1, v_wy1, _mm_mul_ps(vb2, v_wy2))), vw);
                        const __m128 v_wpz = _mm_mul_ps(simd4_fmadd_ps(vb0, v_wz0, simd4_fmadd_ps(vb1, v_wz1, _mm_mul_ps(vb2, v_wz2))), vw);

                        __m128 v_nx = _mm_mul_ps(simd4_fmadd_ps(vb0, v_nx0, simd4_fmadd_ps(vb1, v_nx1, _mm_mul_ps(vb2, v_nx2))), vw);
                        __m128 v_ny = _mm_mul_ps(simd4_fmadd_ps(vb0, v_ny0, simd4_fmadd_ps(vb1, v_ny1, _mm_mul_ps(vb2, v_ny2))), vw);
                        __m128 v_nz = _mm_mul_ps(simd4_fmadd_ps(vb0, v_nz0, simd4_fmadd_ps(vb1, v_nz1, _mm_mul_ps(vb2, v_nz2))), vw);
                        {
                            const __m128 len2 = simd4_dot3_ps(v_nx, v_ny, v_nz, v_nx, v_ny, v_nz);
                            const __m128 ok   = _mm_cmpgt_ps(len2, v_eps_n);
                            const __m128 inv  = simd4_rsqrt_ps(_mm_max_ps(len2, v_eps_n));
                            v_nx = simd4_select_ps(ok, _mm_mul_ps(v_nx, inv), v_zero);
                            v_ny = simd4_select_ps(ok, _mm_mul_ps(v_ny, inv), v_one);
                            v_nz = simd4_select_ps(ok, _mm_mul_ps(v_nz, inv), v_zero);
                        }

                        /* 4-wide tangent-space normal mapping (compiled out when !HasNormal) */
                        if constexpr (HasNormal) {
                            const Texture& ntex = scene->textures[mat.normal_tex];
                            const uint32_t nmip = quad_ap.mip_idx < ntex.mip_count ? quad_ap.mip_idx : (ntex.mip_count - 1u);
                            const TextureMip& nmip_ref = ntex.mips[nmip];
                            alignas(16) float tnx_a[4] = {}, tny_a[4] = {}, tnz_a[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
                            for (int p = 0; p < 4; ++p) {
                                if ((mask & (1u << p)) == 0u) continue;
                                const TexSample ns = sample_mip_bilinear(nmip_ref, qu[p], qv[p]);
                                tnx_a[p] = ns.r * 2.0f - 1.0f;
                                tny_a[p] = ns.g * 2.0f - 1.0f;
                                tnz_a[p] = ns.b * 2.0f - 1.0f;
                            }
                            const __m128 v_tnx = _mm_load_ps(tnx_a);
                            const __m128 v_tny = _mm_load_ps(tny_a);
                            const __m128 v_tnz = _mm_load_ps(tnz_a);

                            __m128 v_tx = _mm_mul_ps(simd4_fmadd_ps(vb0, v_tx0, simd4_fmadd_ps(vb1, v_tx1, _mm_mul_ps(vb2, v_tx2))), vw);
                            __m128 v_ty = _mm_mul_ps(simd4_fmadd_ps(vb0, v_ty0, simd4_fmadd_ps(vb1, v_ty1, _mm_mul_ps(vb2, v_ty2))), vw);
                            __m128 v_tz = _mm_mul_ps(simd4_fmadd_ps(vb0, v_tz0, simd4_fmadd_ps(vb1, v_tz1, _mm_mul_ps(vb2, v_tz2))), vw);

                            /* Gram-Schmidt re-orthogonalize T against N */
                            const __m128 ndt = simd4_dot3_ps(v_nx, v_ny, v_nz, v_tx, v_ty, v_tz);
                            v_tx = simd4_fmadd_ps(_mm_sub_ps(v_zero, ndt), v_nx, v_tx);
                            v_ty = simd4_fmadd_ps(_mm_sub_ps(v_zero, ndt), v_ny, v_ty);
                            v_tz = simd4_fmadd_ps(_mm_sub_ps(v_zero, ndt), v_nz, v_tz);
                            {
                                const __m128 len2 = simd4_dot3_ps(v_tx, v_ty, v_tz, v_tx, v_ty, v_tz);
                                const __m128 ok   = _mm_cmpgt_ps(len2, v_eps_n);
                                const __m128 inv  = simd4_rsqrt_ps(_mm_max_ps(len2, v_eps_n));
                                v_tx = simd4_select_ps(ok, _mm_mul_ps(v_tx, inv), v_zero);
                                v_ty = simd4_select_ps(ok, _mm_mul_ps(v_ty, inv), v_one);
                                v_tz = simd4_select_ps(ok, _mm_mul_ps(v_tz, inv), v_zero);
                            }

                            /* B = cross(N, T) * tan_w */
                            const __m128 v_bx = _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(v_ny, v_tz), _mm_mul_ps(v_nz, v_ty)), v_tan_w);
                            const __m128 v_by = _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(v_nz, v_tx), _mm_mul_ps(v_nx, v_tz)), v_tan_w);
                            const __m128 v_bz = _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(v_nx, v_ty), _mm_mul_ps(v_ny, v_tx)), v_tan_w);

                            __m128 pnx = simd4_fmadd_ps(v_tx, v_tnx, simd4_fmadd_ps(v_bx, v_tny, _mm_mul_ps(v_nx, v_tnz)));
                            __m128 pny = simd4_fmadd_ps(v_ty, v_tnx, simd4_fmadd_ps(v_by, v_tny, _mm_mul_ps(v_ny, v_tnz)));
                            __m128 pnz = simd4_fmadd_ps(v_tz, v_tnx, simd4_fmadd_ps(v_bz, v_tny, _mm_mul_ps(v_nz, v_tnz)));
                            {
                                const __m128 len2 = simd4_dot3_ps(pnx, pny, pnz, pnx, pny, pnz);
                                const __m128 ok   = _mm_cmpgt_ps(len2, v_eps_n);
                                const __m128 inv  = simd4_rsqrt_ps(_mm_max_ps(len2, v_eps_n));
                                v_nx = simd4_select_ps(ok, _mm_mul_ps(pnx, inv), v_zero);
                                v_ny = simd4_select_ps(ok, _mm_mul_ps(pny, inv), v_one);
                                v_nz = simd4_select_ps(ok, _mm_mul_ps(pnz, inv), v_zero);
                            }
                        }

                        /* 4-wide hemisphere ambient */
                        const __m128 v_half = _mm_set1_ps(0.5f);
                        const __m128 v_hemi = simd4_fmadd_ps(v_ny, v_half, v_half);
                        __m128 v_out_r = _mm_mul_ps(v_lr, simd4_fmadd_ps(_mm_set1_ps(0.14f), v_hemi, _mm_set1_ps(0.10f)));
                        __m128 v_out_g = _mm_mul_ps(v_lg, simd4_fmadd_ps(_mm_set1_ps(0.15f), v_hemi, _mm_set1_ps(0.11f)));
                        __m128 v_out_b = _mm_mul_ps(v_lb, simd4_fmadd_ps(_mm_set1_ps(0.16f), v_hemi, _mm_set1_ps(0.14f)));

                        /* 4-wide view vector V = normalize(cam_pos - wp) */
                        __m128 v_vx = _mm_sub_ps(v_cam_x, v_wpx);
                        __m128 v_vy = _mm_sub_ps(v_cam_y, v_wpy);
                        __m128 v_vz = _mm_sub_ps(v_cam_z, v_wpz);
                        {
                            const __m128 len2 = simd4_dot3_ps(v_vx, v_vy, v_vz, v_vx, v_vy, v_vz);
                            const __m128 ok   = _mm_cmpgt_ps(len2, v_eps_n);
                            const __m128 inv  = simd4_rsqrt_ps(_mm_max_ps(len2, v_eps_n));
                            v_vx = simd4_select_ps(ok, _mm_mul_ps(v_vx, inv), v_zero);
                            v_vy = simd4_select_ps(ok, _mm_mul_ps(v_vy, inv), v_one);
                            v_vz = simd4_select_ps(ok, _mm_mul_ps(v_vz, inv), v_zero);
                        }

                        const __m128 v_spec_s = _mm_set1_ps(0.22f);
                        const __m128 v_d2_off = _mm_set1_ps(0.25f);

                        /* 4-wide Blinn-Phong lighting loop (directional lights pre-normalized per frame) */
                        for (uint32_t li = 0; li < ctx->light_count; ++li) {
                            const PreparedLight& Lgt = ctx->lights[li];
                            __m128 v_lx, v_ly, v_lz, v_atten;
                            if (Lgt.type == RB_LIGHT_DIRECTIONAL) {
                                v_lx = _mm_set1_ps(Lgt.px);
                                v_ly = _mm_set1_ps(Lgt.py);
                                v_lz = _mm_set1_ps(Lgt.pz);
                                v_atten = _mm_set1_ps(Lgt.intensity);
                            } else {
                                const __m128 tlx = _mm_sub_ps(_mm_set1_ps(Lgt.px), v_wpx);
                                const __m128 tly = _mm_sub_ps(_mm_set1_ps(Lgt.py), v_wpy);
                                const __m128 tlz = _mm_sub_ps(_mm_set1_ps(Lgt.pz), v_wpz);
                                const __m128 d2  = _mm_add_ps(simd4_dot3_ps(tlx, tly, tlz, tlx, tly, tlz), v_d2_off);
                                const __m128 inv = simd4_rsqrt_ps(d2);
                                v_lx = _mm_mul_ps(tlx, inv);
                                v_ly = _mm_mul_ps(tly, inv);
                                v_lz = _mm_mul_ps(tlz, inv);
                                v_atten = _mm_mul_ps(_mm_set1_ps(Lgt.intensity), _mm_mul_ps(inv, inv));
                            }

                            const __m128 v_ndl = _mm_max_ps(v_zero, simd4_dot3_ps(v_nx, v_ny, v_nz, v_lx, v_ly, v_lz));
                            if (_mm_movemask_ps(_mm_cmpgt_ps(v_ndl, v_zero)) != 0) {
                                __m128 v_hx = _mm_add_ps(v_lx, v_vx);
                                __m128 v_hy = _mm_add_ps(v_ly, v_vy);
                                __m128 v_hz = _mm_add_ps(v_lz, v_vz);
                                const __m128 hlen2 = simd4_dot3_ps(v_hx, v_hy, v_hz, v_hx, v_hy, v_hz);
                                const __m128 hok   = _mm_cmpgt_ps(hlen2, v_eps_n);
                                const __m128 hinv  = simd4_rsqrt_ps(_mm_max_ps(hlen2, v_eps_n));
                                v_hx = simd4_select_ps(hok, _mm_mul_ps(v_hx, hinv), v_zero);
                                v_hy = simd4_select_ps(hok, _mm_mul_ps(v_hy, hinv), v_one);
                                v_hz = simd4_select_ps(hok, _mm_mul_ps(v_hz, hinv), v_zero);

                                const __m128 v_ndh = _mm_max_ps(v_zero, simd4_dot3_ps(v_nx, v_ny, v_nz, v_hx, v_hy, v_hz));
                                /* Fast specular exponent (pow 32 = 5 squarings!) */
                                __m128 v_spec = _mm_mul_ps(v_ndh, v_ndh);
                                v_spec = _mm_mul_ps(v_spec, v_spec);
                                v_spec = _mm_mul_ps(v_spec, v_spec);
                                v_spec = _mm_mul_ps(v_spec, v_spec);
                                v_spec = _mm_mul_ps(v_spec, v_spec);
                                v_spec = _mm_mul_ps(v_spec, v_spec_s);

                                const __m128 v_lit  = _mm_cmpgt_ps(v_ndl, v_zero);
                                const __m128 v_diff = _mm_mul_ps(v_ndl, v_atten);
                                const __m128 v_sp   = _mm_and_ps(v_lit, _mm_mul_ps(v_spec, v_atten));

                                v_out_r = simd4_fmadd_ps(simd4_fmadd_ps(v_lr, v_diff, v_sp), _mm_set1_ps(Lgt.cr), v_out_r);
                                v_out_g = simd4_fmadd_ps(simd4_fmadd_ps(v_lg, v_diff, v_sp), _mm_set1_ps(Lgt.cg), v_out_g);
                                v_out_b = simd4_fmadd_ps(simd4_fmadd_ps(v_lb, v_diff, v_sp), _mm_set1_ps(Lgt.cb), v_out_b);
                            }
                        }

                        alignas(16) float or_a[4], og_a[4], ob_a[4];
                        _mm_store_ps(or_a, v_out_r);
                        _mm_store_ps(og_a, v_out_g);
                        _mm_store_ps(ob_a, v_out_b);

                        for (int p = 0; p < 4; ++p) {
                            if ((mask & (1u << p)) == 0u) continue;
                            float out_r = or_a[p], out_g = og_a[p], out_b = ob_a[p];
                            if constexpr (HasEmiss) {
                                const TexSample es = sample_mip_bilinear(scene->textures[mat.emissive_tex].mips[0], qu[p], qv[p]);
                                out_r += es.r * es.r;
                                out_g += es.g * es.g;
                                out_b += es.b * es.b;
                            }
                            const size_t pidx = qpidx[p];
                            depth[pidx] = qz[p];
                            cr[pidx]    = out_r;
                            cg[pidx]    = out_g;
                            cb[pidx]    = out_b;
                        }
                    }
                }
            }

            b0_cur += step0_x * 2.0f;
            b1_cur += step1_x * 2.0f;
        }
        row_b0 += step0_y * 2.0f;
        row_b1 += step1_y * 2.0f;
    }
}

#endif

#if defined(RB_HAS_SSE)
static constexpr uint32_t RB_VIS_EMPTY = 0xFFFFFFFFu;

static inline float compute_tile_max_z(const float* __restrict depth, uint32_t tw, uint32_t th) {
    if (tw == RB_TILE_SIZE) {
        __m512 v_max = _mm512_setzero_ps();
        for (uint32_t ly = 0; ly < th; ++ly) {
            const float* row = depth + (static_cast<size_t>(ly) << 5);
            v_max = _mm512_max_ps(v_max, _mm512_load_ps(row));
            v_max = _mm512_max_ps(v_max, _mm512_load_ps(row + 16));
        }
        return _mm512_reduce_max_ps(v_max);
    }
    float max_z = 0.0f;
    for (uint32_t ly = 0; ly < th; ++ly) {
        const size_t row = static_cast<size_t>(ly) << 5;
        for (uint32_t lx = 0; lx < tw; ++lx) {
            max_z = rb_maxf(max_z, depth[row + lx]);
        }
    }
    return max_z;
}

static inline __m512 simd16_dot3_ps(__m512 ax, __m512 ay, __m512 az, __m512 bx, __m512 by, __m512 bz) {
    return _mm512_fmadd_ps(ax, bx, _mm512_fmadd_ps(ay, by, _mm512_mul_ps(az, bz)));
}

static inline __m512 simd16_rsqrt_ps(__m512 x) {
    const __m512 y = _mm512_rsqrt14_ps(x);
    const __m512 half_x = _mm512_mul_ps(x, _mm512_set1_ps(0.5f));
    return _mm512_mul_ps(y, _mm512_fnmadd_ps(half_x, _mm512_mul_ps(y, y), _mm512_set1_ps(1.5f)));
}

static inline __m512 simd16_rcp_ps(__m512 x) {
    const __m512 y = _mm512_rcp14_ps(x);
    return _mm512_mul_ps(y, _mm512_fnmadd_ps(x, y, _mm512_set1_ps(2.0f)));
}

static inline __m512 load_4x4_ps(const float* base, size_t stride) {
    __m512 v = _mm512_castps128_ps512(_mm_loadu_ps(base));
    v = _mm512_insertf32x4(v, _mm_loadu_ps(base + stride), 1);
    v = _mm512_insertf32x4(v, _mm_loadu_ps(base + stride * 2u), 2);
    v = _mm512_insertf32x4(v, _mm_loadu_ps(base + stride * 3u), 3);
    return v;
}

static inline __m512i load_4x4_epi32(const uint32_t* base, size_t stride) {
    __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(base)));
    v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + stride)), 1);
    v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + stride * 2u)), 2);
    v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + stride * 3u)), 3);
    return v;
}

static inline void store_4x4_ps(float* base, size_t stride, __m512 v) {
    _mm_storeu_ps(base, _mm512_extractf32x4_ps(v, 0));
    _mm_storeu_ps(base + stride, _mm512_extractf32x4_ps(v, 1));
    _mm_storeu_ps(base + stride * 2u, _mm512_extractf32x4_ps(v, 2));
    _mm_storeu_ps(base + stride * 3u, _mm512_extractf32x4_ps(v, 3));
}

static inline void mask_store_4x4_ps(float* base, size_t stride, __m512 v, __mmask16 m) {
    const __mmask8 m0 = static_cast<__mmask8>(m & 0xFu);
    const __mmask8 m1 = static_cast<__mmask8>((m >> 4) & 0xFu);
    const __mmask8 m2 = static_cast<__mmask8>((m >> 8) & 0xFu);
    const __mmask8 m3 = static_cast<__mmask8>((m >> 12) & 0xFu);
    if (m0) _mm_mask_storeu_ps(base, m0, _mm512_extractf32x4_ps(v, 0));
    if (m1) _mm_mask_storeu_ps(base + stride, m1, _mm512_extractf32x4_ps(v, 1));
    if (m2) _mm_mask_storeu_ps(base + stride * 2u, m2, _mm512_extractf32x4_ps(v, 2));
    if (m3) _mm_mask_storeu_ps(base + stride * 3u, m3, _mm512_extractf32x4_ps(v, 3));
}

static inline void mask_store_4x4_epi32(uint32_t* base, size_t stride, __m512i v, __mmask16 m) {
    const __mmask8 m0 = static_cast<__mmask8>(m & 0xFu);
    const __mmask8 m1 = static_cast<__mmask8>((m >> 4) & 0xFu);
    const __mmask8 m2 = static_cast<__mmask8>((m >> 8) & 0xFu);
    const __mmask8 m3 = static_cast<__mmask8>((m >> 12) & 0xFu);
    if (m0) _mm_mask_storeu_epi32(base, m0, _mm512_extracti32x4_epi32(v, 0));
    if (m1) _mm_mask_storeu_epi32(base + stride, m1, _mm512_extracti32x4_epi32(v, 1));
    if (m2) _mm_mask_storeu_epi32(base + stride * 2u, m2, _mm512_extracti32x4_epi32(v, 2));
    if (m3) _mm_mask_storeu_epi32(base + stride * 3u, m3, _mm512_extracti32x4_epi32(v, 3));
}

static inline __mmask16 block4x4_bound_mask(int32_t w, int32_t h) {
    if (w >= 4 && h >= 4) return 0xFFFFu;
    const uint32_t xm = (w >= 4) ? 0xFu : ((1u << w) - 1u);
    uint32_t m = 0u;
    if (h > 0) m |= xm;
    if (h > 1) m |= xm << 4;
    if (h > 2) m |= xm << 8;
    if (h > 3) m |= xm << 12;
    return static_cast<__mmask16>(m);
}

static inline void sample_mip_bilinear_pow2_16_avx512(
    const TextureMip& mip,
    __m512 vu, __m512 vv,
    __m512& out_r, __m512& out_g, __m512& out_b) {
    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512 v_fx = _mm512_fmsub_ps(vu, _mm512_set1_ps(static_cast<float>(mip.width)),  v_half);
    const __m512 v_fy = _mm512_fmsub_ps(vv, _mm512_set1_ps(static_cast<float>(mip.height)), v_half);
    const __m512 v_flx = _mm512_roundscale_ps(v_fx, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512 v_fly = _mm512_roundscale_ps(v_fy, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512i v_ix = _mm512_cvttps_epi32(v_flx);
    const __m512i v_iy = _mm512_cvttps_epi32(v_fly);

    const __m512 v_256 = _mm512_set1_ps(256.0f);
    const __m512i v_tx = _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_sub_ps(v_fx, v_flx), v_256));
    const __m512i v_ty = _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_sub_ps(v_fy, v_fly), v_256));
    const __m512i v_omx = _mm512_sub_epi32(_mm512_set1_epi32(256), v_tx);
    const __m512i v_omy = _mm512_sub_epi32(_mm512_set1_epi32(256), v_ty);

    const __m512i v_wmask = _mm512_set1_epi32(mip.w_mask);
    const __m512i v_hmask = _mm512_set1_epi32(mip.h_mask);
    const __m512i v_one_i = _mm512_set1_epi32(1);
    const __m512i v_x0 = _mm512_and_si512(v_ix, v_wmask);
    const __m512i v_x1 = _mm512_and_si512(_mm512_add_epi32(v_ix, v_one_i), v_wmask);
    const int shift = __builtin_ctz(mip.width);
    const __m512i v_r0 = _mm512_slli_epi32(_mm512_and_si512(v_iy, v_hmask), shift);
    const __m512i v_r1 = _mm512_slli_epi32(_mm512_and_si512(_mm512_add_epi32(v_iy, v_one_i), v_hmask), shift);

    const int* base = reinterpret_cast<const int*>(mip.pixels);
    const __m512i c00 = _mm512_i32gather_epi32(_mm512_add_epi32(v_r0, v_x0), base, 4);
    const __m512i c10 = _mm512_i32gather_epi32(_mm512_add_epi32(v_r0, v_x1), base, 4);
    const __m512i c01 = _mm512_i32gather_epi32(_mm512_add_epi32(v_r1, v_x0), base, 4);
    const __m512i c11 = _mm512_i32gather_epi32(_mm512_add_epi32(v_r1, v_x1), base, 4);

    const __m512i w00 = _mm512_mullo_epi32(v_omx, v_omy);
    const __m512i w10 = _mm512_mullo_epi32(v_tx,  v_omy);
    const __m512i w01 = _mm512_mullo_epi32(v_omx, v_ty);
    const __m512i w11 = _mm512_mullo_epi32(v_tx,  v_ty);
    const __m512i ff  = _mm512_set1_epi32(0xFF);
    const __m512 v_inv = _mm512_set1_ps(1.0f / (255.0f * 65536.0f));

    auto blend = [&](int sh) -> __m512 {
        const __m512i acc = _mm512_add_epi32(
            _mm512_add_epi32(_mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(c00, sh), ff), w00),
                             _mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(c10, sh), ff), w10)),
            _mm512_add_epi32(_mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(c01, sh), ff), w01),
                             _mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(c11, sh), ff), w11)));
        return _mm512_mul_ps(_mm512_cvtepi32_ps(acc), v_inv);
    };
    out_r = blend(0);
    out_g = blend(8);
    out_b = blend(16);
}

/* 4 pixels × up to 4 taps = EXACT 16-lane AVX-512 anisotropic gather (covers 80-95% of all quads!) */
static inline void sample_quad_aniso_taps4_avx512(
    const TextureMip& mip,
    const AnisoParams& ap,
    float u0, float u1, float u2, float u3,
    float v0, float v1, float v2, float v3,
    float out_r[4], float out_g[4], float out_b[4]) {
    const __m512 v_tap = _mm512_setr_ps(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
    const __m512 v_bu  = _mm512_setr_ps(u0,u0,u0,u0, u1,u1,u1,u1, u2,u2,u2,u2, u3,u3,u3,u3);
    const __m512 v_bv  = _mm512_setr_ps(v0,v0,v0,v0, v1,v1,v1,v1, v2,v2,v2,v2, v3,v3,v3,v3);
    const __m512 v_su  = _mm512_fmadd_ps(_mm512_set1_ps(ap.step_u), v_tap, _mm512_add_ps(v_bu, _mm512_set1_ps(ap.start_off_u)));
    const __m512 v_sv  = _mm512_fmadd_ps(_mm512_set1_ps(ap.step_v), v_tap, _mm512_add_ps(v_bv, _mm512_set1_ps(ap.start_off_v)));

    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512 v_fx = _mm512_fmsub_ps(v_su, _mm512_set1_ps(static_cast<float>(mip.width)),  v_half);
    const __m512 v_fy = _mm512_fmsub_ps(v_sv, _mm512_set1_ps(static_cast<float>(mip.height)), v_half);
    const __m512 v_flx = _mm512_roundscale_ps(v_fx, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512 v_fly = _mm512_roundscale_ps(v_fy, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512i v_ix = _mm512_cvttps_epi32(v_flx);
    const __m512i v_iy = _mm512_cvttps_epi32(v_fly);

    const __m512 v_256 = _mm512_set1_ps(256.0f);
    const __m512i v_tx = _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_sub_ps(v_fx, v_flx), v_256));
    const __m512i v_ty = _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_sub_ps(v_fy, v_fly), v_256));
    const __m512i v_omx = _mm512_sub_epi32(_mm512_set1_epi32(256), v_tx);
    const __m512i v_omy = _mm512_sub_epi32(_mm512_set1_epi32(256), v_ty);

    const __m512i v_wmask = _mm512_set1_epi32(mip.w_mask);
    const __m512i v_hmask = _mm512_set1_epi32(mip.h_mask);
    const __m512i v_one_i = _mm512_set1_epi32(1);
    const __m512i v_x0 = _mm512_and_si512(v_ix, v_wmask);
    const __m512i v_x1 = _mm512_and_si512(_mm512_add_epi32(v_ix, v_one_i), v_wmask);
    const int shift = __builtin_ctz(mip.width);
    const __m512i v_r0 = _mm512_slli_epi32(_mm512_and_si512(v_iy, v_hmask), shift);
    const __m512i v_r1 = _mm512_slli_epi32(_mm512_and_si512(_mm512_add_epi32(v_iy, v_one_i), v_hmask), shift);

    const uint32_t tap_nib = (ap.taps >= 4) ? 0xFu : ((1u << ap.taps) - 1u);
    const __mmask16 k = static_cast<__mmask16>(tap_nib | (tap_nib << 4) | (tap_nib << 8) | (tap_nib << 12));
    const __m512i v_zero = _mm512_setzero_si512();
    const int* base = reinterpret_cast<const int*>(mip.pixels);

    const __m512i c00 = _mm512_mask_i32gather_epi32(v_zero, k, _mm512_add_epi32(v_r0, v_x0), base, 4);
    const __m512i c10 = _mm512_mask_i32gather_epi32(v_zero, k, _mm512_add_epi32(v_r0, v_x1), base, 4);
    const __m512i c01 = _mm512_mask_i32gather_epi32(v_zero, k, _mm512_add_epi32(v_r1, v_x0), base, 4);
    const __m512i c11 = _mm512_mask_i32gather_epi32(v_zero, k, _mm512_add_epi32(v_r1, v_x1), base, 4);

    const __m512i w00 = _mm512_maskz_mullo_epi32(k, v_omx, v_omy);
    const __m512i w10 = _mm512_maskz_mullo_epi32(k, v_tx,  v_omy);
    const __m512i w01 = _mm512_maskz_mullo_epi32(k, v_omx, v_ty);
    const __m512i w11 = _mm512_maskz_mullo_epi32(k, v_tx,  v_ty);
    const __m512i ff  = _mm512_set1_epi32(0xFF);
    const float inv = ap.inv_taps / (255.0f * 65536.0f);

    auto reduce_ch = [&](int sh, float out[4]) {
        const __m512i acc = _mm512_add_epi32(
            _mm512_add_epi32(_mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(c00, sh), ff), w00),
                             _mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(c10, sh), ff), w10)),
            _mm512_add_epi32(_mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(c01, sh), ff), w01),
                             _mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(c11, sh), ff), w11)));
        auto hsum4 = [](__m128i v) -> int32_t {
            __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            return _mm_cvtsi128_si32(s);
        };
        out[0] = static_cast<float>(hsum4(_mm512_extracti32x4_epi32(acc, 0))) * inv;
        out[1] = static_cast<float>(hsum4(_mm512_extracti32x4_epi32(acc, 1))) * inv;
        out[2] = static_cast<float>(hsum4(_mm512_extracti32x4_epi32(acc, 2))) * inv;
        out[3] = static_cast<float>(hsum4(_mm512_extracti32x4_epi32(acc, 3))) * inv;
    };
    reduce_ch(0, out_r);
    reduce_ch(8, out_g);
    reduce_ch(16, out_b);
}


template <bool HasAlbedo, bool AlphaCut>
static inline void vis_write_tri_sse(
    const ScreenTri&     tri,
    const Material&      mat,
    const Scene*         scene,
    uint32_t             vis_id,
    float* __restrict    depth,
    uint32_t* __restrict vis,
    int32_t              tile_x0,
    int32_t              tile_y0,
    int32_t              x0,
    int32_t              y0,
    int32_t              x1,
    int32_t              y1,
    float                row_b0,
    float                row_b1,
    float                step0_x,
    float                step0_y,
    float                step1_x,
    float                step1_y,
    bool                 use_aniso,
    uint32_t&            unfilled) {
    if constexpr (AlphaCut && !HasAlbedo) {
        if (mat.base_color[3] < 0.5f) return;
    }

    const __m128 v_step0_off = _mm_set_ps(step0_x + step0_y, step0_y, step0_x, 0.0f);
    const __m128 v_step1_off = _mm_set_ps(step1_x + step1_y, step1_y, step1_x, 0.0f);
    const __m128 v_one       = _mm_set1_ps(1.0f);
    const __m128 v_zero      = _mm_setzero_ps();
    const __m128 v_sz0 = _mm_set1_ps(tri.sz[0]), v_sz1 = _mm_set1_ps(tri.sz[1]), v_sz2 = _mm_set1_ps(tri.sz[2]);

    const auto write_quad_opaque = [&](int32_t qx, int32_t qy, const __m128 vb0, const __m128 vb1, const __m128 vb2, uint32_t mask) {
        const __m128 vz = simd4_fmadd_ps(vb0, v_sz0, simd4_fmadd_ps(vb1, v_sz1, _mm_mul_ps(vb2, v_sz2)));
        alignas(16) float qz[4];
        _mm_store_ps(qz, vz);
        while (mask) {
            const int p = __builtin_ctz(mask);
            mask &= mask - 1u;
            const int32_t px = (qx - tile_x0) + (p & 1);
            const int32_t py = (qy - tile_y0) + (p >> 1);
            const size_t pidx = (static_cast<size_t>(py) << 5) | static_cast<size_t>(px);
            const float z = qz[p];
            if (z < depth[pidx] && z >= 0.0f && z <= 1.0f) {
                if (unfilled && depth[pidx] == 1.0f) --unfilled;
                depth[pidx] = z;
                vis[pidx]   = vis_id;
            }
        }
    };

    const auto write_quad_alpha = [&](int32_t qx, int32_t qy, const __m128 vb0, const __m128 vb1, const __m128 vb2, uint32_t mask) {
        const __m128 vz = simd4_fmadd_ps(vb0, v_sz0, simd4_fmadd_ps(vb1, v_sz1, _mm_mul_ps(vb2, v_sz2)));
        alignas(16) float qz[4];
        _mm_store_ps(qz, vz);
        size_t qpidx[4] = {};
        uint32_t survive = 0u;
        for (int p = 0; p < 4; ++p) {
            if ((mask & (1u << p)) == 0u) continue;
            const int32_t px = (qx - tile_x0) + (p & 1);
            const int32_t py = (qy - tile_y0) + (p >> 1);
            const size_t pidx = (static_cast<size_t>(py) << 5) | static_cast<size_t>(px);
            if (qz[p] < depth[pidx] && qz[p] >= 0.0f && qz[p] <= 1.0f) {
                qpidx[p] = pidx;
                survive |= (1u << p);
            }
        }
        if (!survive) return;
        const __m128 v_iw0 = _mm_set1_ps(tri.inv_w[0]), v_iw1 = _mm_set1_ps(tri.inv_w[1]), v_iw2 = _mm_set1_ps(tri.inv_w[2]);
        const __m128 v_u0  = _mm_set1_ps(tri.u_ow[0]),  v_u1  = _mm_set1_ps(tri.u_ow[1]),  v_u2  = _mm_set1_ps(tri.u_ow[2]);
        const __m128 v_v0  = _mm_set1_ps(tri.v_ow[0]),  v_v1  = _mm_set1_ps(tri.v_ow[1]),  v_v2  = _mm_set1_ps(tri.v_ow[2]);
        const __m128 v_eps_w = _mm_set1_ps(1e-8f);
        const __m128 viw = simd4_fmadd_ps(vb0, v_iw0, simd4_fmadd_ps(vb1, v_iw1, _mm_mul_ps(vb2, v_iw2)));
        const __m128 v_valid_w = _mm_cmpgt_ps(viw, v_eps_w);
        const __m128 viw_c = _mm_max_ps(viw, v_eps_w);
        const __m128 rcp_w = _mm_rcp_ps(viw_c);
        const __m128 vw = _mm_and_ps(v_valid_w, _mm_mul_ps(rcp_w, _mm_sub_ps(_mm_set1_ps(2.0f), _mm_mul_ps(viw_c, rcp_w))));
        const __m128 vu = _mm_mul_ps(simd4_fmadd_ps(vb0, v_u0, simd4_fmadd_ps(vb1, v_u1, _mm_mul_ps(vb2, v_u2))), vw);
        const __m128 vv = _mm_mul_ps(simd4_fmadd_ps(vb0, v_v0, simd4_fmadd_ps(vb1, v_v1, _mm_mul_ps(vb2, v_v2))), vw);
        alignas(16) float qu[4], qv[4];
        _mm_store_ps(qu, vu);
        _mm_store_ps(qv, vv);
        const Texture& atex = scene->textures[mat.albedo_tex];
        const AnisoParams quad_ap = compute_aniso_params(atex, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
        const float base_a = mat.base_color[3];
        while (survive) {
            const int p = __builtin_ctz(survive);
            survive &= survive - 1u;
            const TexSample s = sample_texture_aniso_fast(atex, quad_ap, qu[p], qv[p]);
            if ((base_a * s.a) < 0.5f) continue;
            const size_t pidx = qpidx[p];
            if (unfilled && depth[pidx] == 1.0f) --unfilled;
            depth[pidx] = qz[p];
            vis[pidx]   = vis_id;
        }
    };

    const auto process_quad = [&](int32_t qx, int32_t qy, float b0_cur, float b1_cur, uint32_t bound_mask, bool trivial_in) {
        const __m128 vb0 = _mm_add_ps(_mm_set1_ps(b0_cur), v_step0_off);
        const __m128 vb1 = _mm_add_ps(_mm_set1_ps(b1_cur), v_step1_off);
        const __m128 vb2 = _mm_sub_ps(_mm_sub_ps(v_one, vb0), vb1);
        uint32_t mask = bound_mask;
        if (!trivial_in) {
            const __m128 v_in = _mm_and_ps(
                _mm_cmpge_ps(vb0, v_zero),
                _mm_and_ps(_mm_cmpge_ps(vb1, v_zero), _mm_cmpge_ps(vb2, v_zero)));
            mask &= static_cast<uint32_t>(_mm_movemask_ps(v_in));
            if (mask == 0u) return;
        }
        if constexpr (AlphaCut && HasAlbedo) {
            write_quad_alpha(qx, qy, vb0, vb1, vb2, mask);
        } else {
            write_quad_opaque(qx, qy, vb0, vb1, vb2, mask);
        }
    };

    const __m512 v_dx = _mm512_setr_ps(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
    const __m512 v_dy = _mm512_setr_ps(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512 v_step0_4x4 = _mm512_fmadd_ps(_mm512_set1_ps(step0_x), v_dx, _mm512_mul_ps(_mm512_set1_ps(step0_y), v_dy));
    const __m512 v_step1_4x4 = _mm512_fmadd_ps(_mm512_set1_ps(step1_x), v_dx, _mm512_mul_ps(_mm512_set1_ps(step1_y), v_dy));
    const __m512 v_one512  = _mm512_set1_ps(1.0f);
    const __m512 v_zero512 = _mm512_setzero_ps();
    const __m512 v_sz0_512 = _mm512_set1_ps(tri.sz[0]);
    const __m512 v_sz1_512 = _mm512_set1_ps(tri.sz[1]);
    const __m512 v_sz2_512 = _mm512_set1_ps(tri.sz[2]);
    const __m512i v_vis512 = _mm512_set1_epi32(static_cast<int32_t>(vis_id));

    const auto process_block4x4_opaque = [&](int32_t bx, int32_t by, int32_t bx_end, int32_t by_end, float b0_cur, float b1_cur, bool trivial_in) {
        const __m512 vb0 = _mm512_add_ps(_mm512_set1_ps(b0_cur), v_step0_4x4);
        const __m512 vb1 = _mm512_add_ps(_mm512_set1_ps(b1_cur), v_step1_4x4);
        const __m512 vb2 = _mm512_sub_ps(_mm512_sub_ps(v_one512, vb0), vb1);
        __mmask16 mask = block4x4_bound_mask(bx_end - bx + 1, by_end - by + 1);
        if (!trivial_in) {
            mask &= _mm512_cmp_ps_mask(vb0, v_zero512, _CMP_GE_OQ)
                  & _mm512_cmp_ps_mask(vb1, v_zero512, _CMP_GE_OQ)
                  & _mm512_cmp_ps_mask(vb2, v_zero512, _CMP_GE_OQ);
            if (!mask) return;
        }
        const __m512 vz = _mm512_fmadd_ps(vb0, v_sz0_512, _mm512_fmadd_ps(vb1, v_sz1_512, _mm512_mul_ps(vb2, v_sz2_512)));
        const int32_t lx = bx - tile_x0;
        const int32_t ly = by - tile_y0;
        const size_t base_off = (static_cast<size_t>(ly) << 5) + static_cast<size_t>(lx);
        const __m512 v_old_z = load_4x4_ps(depth + base_off, RB_TILE_SIZE);
        const __mmask16 pass = mask
            & _mm512_cmp_ps_mask(vz, v_old_z, _CMP_LT_OQ)
            & _mm512_cmp_ps_mask(vz, v_zero512, _CMP_GE_OQ)
            & _mm512_cmp_ps_mask(vz, v_one512, _CMP_LE_OQ);
        if (!pass) return;
        if (unfilled) {
            const __mmask16 was_empty = _mm512_mask_cmp_ps_mask(pass, v_old_z, v_one512, _CMP_EQ_OQ);
            unfilled -= static_cast<uint32_t>(__builtin_popcount(was_empty));
        }
        mask_store_4x4_ps(depth + base_off, RB_TILE_SIZE, vz, pass);
        mask_store_4x4_epi32(vis + base_off, RB_TILE_SIZE, v_vis512, pass);
    };

    /* Hierarchical 8x8 block accept/reject for triangles covering at least 8x8 px */
    if ((x1 - x0) >= 7 && (y1 - y0) >= 7) {
        float block_row_b0 = row_b0;
        float block_row_b1 = row_b1;
        for (int32_t by = y0; by <= y1; by += 8) {
            const int32_t by_end = rb_mini(by + 7, y1);
            const float dy = static_cast<float>(by_end - by);
            float blk_b0 = block_row_b0;
            float blk_b1 = block_row_b1;
            for (int32_t bx = x0; bx <= x1; bx += 8) {
                const int32_t bx_end = rb_mini(bx + 7, x1);
                const float dx = static_cast<float>(bx_end - bx);

                const float c00_0 = blk_b0, c00_1 = blk_b1, c00_2 = 1.0f - c00_0 - c00_1;
                const float c10_0 = blk_b0 + step0_x * dx, c10_1 = blk_b1 + step1_x * dx, c10_2 = 1.0f - c10_0 - c10_1;
                const float c01_0 = blk_b0 + step0_y * dy, c01_1 = blk_b1 + step1_y * dy, c01_2 = 1.0f - c01_0 - c01_1;
                const float c11_0 = c10_0 + step0_y * dy, c11_1 = c10_1 + step1_y * dy, c11_2 = 1.0f - c11_0 - c11_1;

                /* Trivial reject: all 4 corners outside any single edge */
                if ((c00_0 < 0.0f && c10_0 < 0.0f && c01_0 < 0.0f && c11_0 < 0.0f) ||
                    (c00_1 < 0.0f && c10_1 < 0.0f && c01_1 < 0.0f && c11_1 < 0.0f) ||
                    (c00_2 < 0.0f && c10_2 < 0.0f && c01_2 < 0.0f && c11_2 < 0.0f)) {
                    blk_b0 += step0_x * 8.0f;
                    blk_b1 += step1_x * 8.0f;
                    continue;
                }

                const bool trivial_in =
                    (c00_0 >= 0.0f && c10_0 >= 0.0f && c01_0 >= 0.0f && c11_0 >= 0.0f) &&
                    (c00_1 >= 0.0f && c10_1 >= 0.0f && c01_1 >= 0.0f && c11_1 >= 0.0f) &&
                    (c00_2 >= 0.0f && c10_2 >= 0.0f && c01_2 >= 0.0f && c11_2 >= 0.0f);

                if constexpr (!(AlphaCut && HasAlbedo)) {
                    /* Native 16-wide AVX-512 4x4 block sweeps inside the 8x8 tile */
                    float rb0 = blk_b0, rb1 = blk_b1;
                    for (int32_t qy = by; qy <= by_end; qy += 4) {
                        float b0_cur = rb0, b1_cur = rb1;
                        for (int32_t qx = bx; qx <= bx_end; qx += 4) {
                            process_block4x4_opaque(qx, qy, bx_end, by_end, b0_cur, b1_cur, trivial_in);
                            b0_cur += step0_x * 4.0f;
                            b1_cur += step1_x * 4.0f;
                        }
                        rb0 += step0_y * 4.0f;
                        rb1 += step1_y * 4.0f;
                    }
                } else {
                    float rb0 = blk_b0, rb1 = blk_b1;
                    for (int32_t qy = by; qy <= by_end; qy += 2) {
                        const uint32_t y_mask = (qy + 1 <= by_end) ? 0xFu : 0x3u;
                        float b0_cur = rb0, b1_cur = rb1;
                        for (int32_t qx = bx; qx <= bx_end; qx += 2) {
                            const uint32_t x_mask = (qx + 1 <= bx_end) ? 0xFu : 0x5u;
                            process_quad(qx, qy, b0_cur, b1_cur, x_mask & y_mask, trivial_in);
                            b0_cur += step0_x * 2.0f;
                            b1_cur += step1_x * 2.0f;
                        }
                        rb0 += step0_y * 2.0f;
                        rb1 += step1_y * 2.0f;
                    }
                }

                blk_b0 += step0_x * 8.0f;
                blk_b1 += step1_x * 8.0f;
            }
            block_row_b0 += step0_y * 8.0f;
            block_row_b1 += step1_y * 8.0f;
        }
        return;
    }

    if constexpr (!(AlphaCut && HasAlbedo)) {
        if ((x1 - x0) >= 2 || (y1 - y0) >= 2) {
            float rb0 = row_b0, rb1 = row_b1;
            for (int32_t qy = y0; qy <= y1; qy += 4) {
                float b0_cur = rb0, b1_cur = rb1;
                for (int32_t qx = x0; qx <= x1; qx += 4) {
                    process_block4x4_opaque(qx, qy, x1, y1, b0_cur, b1_cur, false);
                    b0_cur += step0_x * 4.0f;
                    b1_cur += step1_x * 4.0f;
                }
                rb0 += step0_y * 4.0f;
                rb1 += step1_y * 4.0f;
            }
            return;
        }
    }

    for (int32_t qy = y0; qy <= y1; qy += 2) {
        const uint32_t y_mask = (qy + 1 <= y1) ? 0xFu : 0x3u;
        float b0_cur = row_b0, b1_cur = row_b1;
        for (int32_t qx = x0; qx <= x1; qx += 2) {
            const uint32_t x_mask = (qx + 1 <= x1) ? 0xFu : 0x5u;
            process_quad(qx, qy, b0_cur, b1_cur, x_mask & y_mask, false);
            b0_cur += step0_x * 2.0f;
            b1_cur += step1_x * 2.0f;
        }
        row_b0 += step0_y * 2.0f;
        row_b1 += step1_y * 2.0f;
    }
}

template <bool HasAlbedo, bool HasNormal, bool HasEmiss>
static inline void shade_vis_quad_sse(
    const ScreenTri& tri,
    const Material&  mat,
    const Scene*     scene,
    const RasterCtx* ctx,
    int32_t          qx,
    int32_t          qy,
    uint32_t         mask,
    bool             use_aniso,
    Vec3             cam_pos,
    uint32_t         fb_w,
    float* __restrict dst_r,
    float* __restrict dst_g,
    float* __restrict dst_b) {
    const float sx0 = tri.sx[0], sy0 = tri.sy[0];
    const float sx1 = tri.sx[1], sy1 = tri.sy[1];
    const float sx2 = tri.sx[2], sy2 = tri.sy[2];
    const float inv_area = tri.inv_area;
    const float step0_x = (sy1 - sy2) * inv_area;
    const float step0_y = (sx2 - sx1) * inv_area;
    const float step1_x = (sy2 - sy0) * inv_area;
    const float step1_y = (sx0 - sx2) * inv_area;

    const float px0 = static_cast<float>(qx) + 0.5f;
    const float py0 = static_cast<float>(qy) + 0.5f;
    const float b0_0 = edge_fn(sx1, sy1, sx2, sy2, px0, py0) * inv_area;
    const float b1_0 = edge_fn(sx2, sy2, sx0, sy0, px0, py0) * inv_area;

    const __m128 vb0 = _mm_add_ps(_mm_set1_ps(b0_0), _mm_set_ps(step0_x + step0_y, step0_y, step0_x, 0.0f));
    const __m128 vb1 = _mm_add_ps(_mm_set1_ps(b1_0), _mm_set_ps(step1_x + step1_y, step1_y, step1_x, 0.0f));
    const __m128 v_one  = _mm_set1_ps(1.0f);
    const __m128 v_zero = _mm_setzero_ps();
    const __m128 vb2 = _mm_sub_ps(_mm_sub_ps(v_one, vb0), vb1);

    const __m128 v_eps_w = _mm_set1_ps(1e-8f);
    const __m128 v_eps_n = _mm_set1_ps(1e-12f);

    const __m128 v_iw0 = _mm_set1_ps(tri.inv_w[0]), v_iw1 = _mm_set1_ps(tri.inv_w[1]), v_iw2 = _mm_set1_ps(tri.inv_w[2]);
    const __m128 viw = simd4_fmadd_ps(vb0, v_iw0, simd4_fmadd_ps(vb1, v_iw1, _mm_mul_ps(vb2, v_iw2)));
    const __m128 v_valid_w = _mm_cmpgt_ps(viw, v_eps_w);
    const __m128 viw_c = _mm_max_ps(viw, v_eps_w);
    const __m128 rcp_w = _mm_rcp_ps(viw_c);
    const __m128 vw = _mm_and_ps(v_valid_w, _mm_mul_ps(rcp_w, _mm_sub_ps(_mm_set1_ps(2.0f), _mm_mul_ps(viw_c, rcp_w))));

    alignas(16) float qu[4], qv[4];
    AnisoParams quad_ap{};
    if constexpr (HasAlbedo || HasNormal || HasEmiss) {
        const __m128 v_u0 = _mm_set1_ps(tri.u_ow[0]), v_u1 = _mm_set1_ps(tri.u_ow[1]), v_u2 = _mm_set1_ps(tri.u_ow[2]);
        const __m128 v_v0 = _mm_set1_ps(tri.v_ow[0]), v_v1 = _mm_set1_ps(tri.v_ow[1]), v_v2 = _mm_set1_ps(tri.v_ow[2]);
        _mm_store_ps(qu, _mm_mul_ps(simd4_fmadd_ps(vb0, v_u0, simd4_fmadd_ps(vb1, v_u1, _mm_mul_ps(vb2, v_u2))), vw));
        _mm_store_ps(qv, _mm_mul_ps(simd4_fmadd_ps(vb0, v_v0, simd4_fmadd_ps(vb1, v_v1, _mm_mul_ps(vb2, v_v2))), vw));
        if constexpr (HasAlbedo) {
            quad_ap = compute_aniso_params(scene->textures[mat.albedo_tex], qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
        } else if constexpr (HasNormal) {
            quad_ap = compute_aniso_params(scene->textures[mat.normal_tex], qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
        }
    }

    alignas(16) float ar[4] = { mat.base_color[0], mat.base_color[0], mat.base_color[0], mat.base_color[0] };
    alignas(16) float ag[4] = { mat.base_color[1], mat.base_color[1], mat.base_color[1], mat.base_color[1] };
    alignas(16) float ab[4] = { mat.base_color[2], mat.base_color[2], mat.base_color[2], mat.base_color[2] };
    if constexpr (HasAlbedo) {
        const Texture& atex = scene->textures[mat.albedo_tex];
        for (uint32_t m = mask; m; ) {
            const int p = __builtin_ctz(m);
            m &= m - 1u;
            const TexSample s = sample_texture_aniso_fast(atex, quad_ap, qu[p], qv[p]);
            ar[p] *= s.r; ag[p] *= s.g; ab[p] *= s.b;
        }
    }

    __m128 v_lr = _mm_load_ps(ar); v_lr = _mm_mul_ps(v_lr, v_lr);
    __m128 v_lg = _mm_load_ps(ag); v_lg = _mm_mul_ps(v_lg, v_lg);
    __m128 v_lb = _mm_load_ps(ab); v_lb = _mm_mul_ps(v_lb, v_lb);

    const __m128 v_wpx = _mm_mul_ps(simd4_fmadd_ps(vb0, _mm_set1_ps(tri.wx_ow[0]), simd4_fmadd_ps(vb1, _mm_set1_ps(tri.wx_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.wx_ow[2])))), vw);
    const __m128 v_wpy = _mm_mul_ps(simd4_fmadd_ps(vb0, _mm_set1_ps(tri.wy_ow[0]), simd4_fmadd_ps(vb1, _mm_set1_ps(tri.wy_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.wy_ow[2])))), vw);
    const __m128 v_wpz = _mm_mul_ps(simd4_fmadd_ps(vb0, _mm_set1_ps(tri.wz_ow[0]), simd4_fmadd_ps(vb1, _mm_set1_ps(tri.wz_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.wz_ow[2])))), vw);

    __m128 v_nx = _mm_mul_ps(simd4_fmadd_ps(vb0, _mm_set1_ps(tri.nx_ow[0]), simd4_fmadd_ps(vb1, _mm_set1_ps(tri.nx_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.nx_ow[2])))), vw);
    __m128 v_ny = _mm_mul_ps(simd4_fmadd_ps(vb0, _mm_set1_ps(tri.ny_ow[0]), simd4_fmadd_ps(vb1, _mm_set1_ps(tri.ny_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.ny_ow[2])))), vw);
    __m128 v_nz = _mm_mul_ps(simd4_fmadd_ps(vb0, _mm_set1_ps(tri.nz_ow[0]), simd4_fmadd_ps(vb1, _mm_set1_ps(tri.nz_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.nz_ow[2])))), vw);
    {
        const __m128 len2 = simd4_dot3_ps(v_nx, v_ny, v_nz, v_nx, v_ny, v_nz);
        const __m128 ok   = _mm_cmpgt_ps(len2, v_eps_n);
        const __m128 inv  = simd4_rsqrt_ps(_mm_max_ps(len2, v_eps_n));
        v_nx = simd4_select_ps(ok, _mm_mul_ps(v_nx, inv), v_zero);
        v_ny = simd4_select_ps(ok, _mm_mul_ps(v_ny, inv), v_one);
        v_nz = simd4_select_ps(ok, _mm_mul_ps(v_nz, inv), v_zero);
    }

    if constexpr (HasNormal) {
        const Texture& ntex = scene->textures[mat.normal_tex];
        const uint32_t nmip = quad_ap.mip_idx < ntex.mip_count ? quad_ap.mip_idx : (ntex.mip_count - 1u);
        const TextureMip& nmip_ref = ntex.mips[nmip];
        alignas(16) float tnx_a[4] = {}, tny_a[4] = {}, tnz_a[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        for (uint32_t m = mask; m; ) {
            const int p = __builtin_ctz(m);
            m &= m - 1u;
            const TexSample ns = sample_mip_bilinear(nmip_ref, qu[p], qv[p]);
            tnx_a[p] = ns.r * 2.0f - 1.0f;
            tny_a[p] = ns.g * 2.0f - 1.0f;
            tnz_a[p] = ns.b * 2.0f - 1.0f;
        }
        const __m128 v_tnx = _mm_load_ps(tnx_a), v_tny = _mm_load_ps(tny_a), v_tnz = _mm_load_ps(tnz_a);
        __m128 v_tx = _mm_mul_ps(simd4_fmadd_ps(vb0, _mm_set1_ps(tri.tx_ow[0]), simd4_fmadd_ps(vb1, _mm_set1_ps(tri.tx_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.tx_ow[2])))), vw);
        __m128 v_ty = _mm_mul_ps(simd4_fmadd_ps(vb0, _mm_set1_ps(tri.ty_ow[0]), simd4_fmadd_ps(vb1, _mm_set1_ps(tri.ty_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.ty_ow[2])))), vw);
        __m128 v_tz = _mm_mul_ps(simd4_fmadd_ps(vb0, _mm_set1_ps(tri.tz_ow[0]), simd4_fmadd_ps(vb1, _mm_set1_ps(tri.tz_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.tz_ow[2])))), vw);
        const __m128 ndt = simd4_dot3_ps(v_nx, v_ny, v_nz, v_tx, v_ty, v_tz);
        v_tx = simd4_fmadd_ps(_mm_sub_ps(v_zero, ndt), v_nx, v_tx);
        v_ty = simd4_fmadd_ps(_mm_sub_ps(v_zero, ndt), v_ny, v_ty);
        v_tz = simd4_fmadd_ps(_mm_sub_ps(v_zero, ndt), v_nz, v_tz);
        {
            const __m128 len2 = simd4_dot3_ps(v_tx, v_ty, v_tz, v_tx, v_ty, v_tz);
            const __m128 ok   = _mm_cmpgt_ps(len2, v_eps_n);
            const __m128 inv  = simd4_rsqrt_ps(_mm_max_ps(len2, v_eps_n));
            v_tx = simd4_select_ps(ok, _mm_mul_ps(v_tx, inv), v_zero);
            v_ty = simd4_select_ps(ok, _mm_mul_ps(v_ty, inv), v_one);
            v_tz = simd4_select_ps(ok, _mm_mul_ps(v_tz, inv), v_zero);
        }
        const __m128 v_tan_w = _mm_set1_ps(tri.tan_w);
        const __m128 v_bx = _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(v_ny, v_tz), _mm_mul_ps(v_nz, v_ty)), v_tan_w);
        const __m128 v_by = _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(v_nz, v_tx), _mm_mul_ps(v_nx, v_tz)), v_tan_w);
        const __m128 v_bz = _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(v_nx, v_ty), _mm_mul_ps(v_ny, v_tx)), v_tan_w);
        __m128 pnx = simd4_fmadd_ps(v_tx, v_tnx, simd4_fmadd_ps(v_bx, v_tny, _mm_mul_ps(v_nx, v_tnz)));
        __m128 pny = simd4_fmadd_ps(v_ty, v_tnx, simd4_fmadd_ps(v_by, v_tny, _mm_mul_ps(v_ny, v_tnz)));
        __m128 pnz = simd4_fmadd_ps(v_tz, v_tnx, simd4_fmadd_ps(v_bz, v_tny, _mm_mul_ps(v_nz, v_tnz)));
        {
            const __m128 len2 = simd4_dot3_ps(pnx, pny, pnz, pnx, pny, pnz);
            const __m128 ok   = _mm_cmpgt_ps(len2, v_eps_n);
            const __m128 inv  = simd4_rsqrt_ps(_mm_max_ps(len2, v_eps_n));
            v_nx = simd4_select_ps(ok, _mm_mul_ps(pnx, inv), v_zero);
            v_ny = simd4_select_ps(ok, _mm_mul_ps(pny, inv), v_one);
            v_nz = simd4_select_ps(ok, _mm_mul_ps(pnz, inv), v_zero);
        }
    }

    const __m128 v_half = _mm_set1_ps(0.5f);
    const __m128 v_hemi = simd4_fmadd_ps(v_ny, v_half, v_half);
    __m128 v_out_r = _mm_mul_ps(v_lr, simd4_fmadd_ps(_mm_set1_ps(0.14f), v_hemi, _mm_set1_ps(0.10f)));
    __m128 v_out_g = _mm_mul_ps(v_lg, simd4_fmadd_ps(_mm_set1_ps(0.15f), v_hemi, _mm_set1_ps(0.11f)));
    __m128 v_out_b = _mm_mul_ps(v_lb, simd4_fmadd_ps(_mm_set1_ps(0.16f), v_hemi, _mm_set1_ps(0.14f)));

    __m128 v_vx = _mm_sub_ps(_mm_set1_ps(cam_pos.x), v_wpx);
    __m128 v_vy = _mm_sub_ps(_mm_set1_ps(cam_pos.y), v_wpy);
    __m128 v_vz = _mm_sub_ps(_mm_set1_ps(cam_pos.z), v_wpz);
    {
        const __m128 len2 = simd4_dot3_ps(v_vx, v_vy, v_vz, v_vx, v_vy, v_vz);
        const __m128 ok   = _mm_cmpgt_ps(len2, v_eps_n);
        const __m128 inv  = simd4_rsqrt_ps(_mm_max_ps(len2, v_eps_n));
        v_vx = simd4_select_ps(ok, _mm_mul_ps(v_vx, inv), v_zero);
        v_vy = simd4_select_ps(ok, _mm_mul_ps(v_vy, inv), v_one);
        v_vz = simd4_select_ps(ok, _mm_mul_ps(v_vz, inv), v_zero);
    }

    const __m128 v_spec_s = _mm_set1_ps(0.22f);
    const __m128 v_d2_off = _mm_set1_ps(0.25f);
    for (uint32_t li = 0; li < ctx->light_count; ++li) {
        const PreparedLight& Lgt = ctx->lights[li];
        __m128 v_lx, v_ly, v_lz, v_atten;
        if (Lgt.type == RB_LIGHT_DIRECTIONAL) {
            v_lx = _mm_set1_ps(Lgt.px);
            v_ly = _mm_set1_ps(Lgt.py);
            v_lz = _mm_set1_ps(Lgt.pz);
            v_atten = _mm_set1_ps(Lgt.intensity);
        } else {
            const __m128 tlx = _mm_sub_ps(_mm_set1_ps(Lgt.px), v_wpx);
            const __m128 tly = _mm_sub_ps(_mm_set1_ps(Lgt.py), v_wpy);
            const __m128 tlz = _mm_sub_ps(_mm_set1_ps(Lgt.pz), v_wpz);
            const __m128 d2  = _mm_add_ps(simd4_dot3_ps(tlx, tly, tlz, tlx, tly, tlz), v_d2_off);
            const __m128 inv = simd4_rsqrt_ps(d2);
            v_lx = _mm_mul_ps(tlx, inv);
            v_ly = _mm_mul_ps(tly, inv);
            v_lz = _mm_mul_ps(tlz, inv);
            v_atten = _mm_mul_ps(_mm_set1_ps(Lgt.intensity), _mm_mul_ps(inv, inv));
        }

        const __m128 v_ndl = _mm_max_ps(v_zero, simd4_dot3_ps(v_nx, v_ny, v_nz, v_lx, v_ly, v_lz));
        if (_mm_movemask_ps(_mm_cmpgt_ps(v_ndl, v_zero)) != 0) {
            __m128 v_hx = _mm_add_ps(v_lx, v_vx);
            __m128 v_hy = _mm_add_ps(v_ly, v_vy);
            __m128 v_hz = _mm_add_ps(v_lz, v_vz);
            const __m128 hlen2 = simd4_dot3_ps(v_hx, v_hy, v_hz, v_hx, v_hy, v_hz);
            const __m128 hok   = _mm_cmpgt_ps(hlen2, v_eps_n);
            const __m128 hinv  = simd4_rsqrt_ps(_mm_max_ps(hlen2, v_eps_n));
            v_hx = simd4_select_ps(hok, _mm_mul_ps(v_hx, hinv), v_zero);
            v_hy = simd4_select_ps(hok, _mm_mul_ps(v_hy, hinv), v_one);
            v_hz = simd4_select_ps(hok, _mm_mul_ps(v_hz, hinv), v_zero);

            const __m128 v_ndh = _mm_max_ps(v_zero, simd4_dot3_ps(v_nx, v_ny, v_nz, v_hx, v_hy, v_hz));
            __m128 v_spec = _mm_mul_ps(v_ndh, v_ndh);
            v_spec = _mm_mul_ps(v_spec, v_spec);
            v_spec = _mm_mul_ps(v_spec, v_spec);
            v_spec = _mm_mul_ps(v_spec, v_spec);
            v_spec = _mm_mul_ps(v_spec, v_spec);
            v_spec = _mm_mul_ps(v_spec, v_spec_s);

            const __m128 v_lit  = _mm_cmpgt_ps(v_ndl, v_zero);
            const __m128 v_diff = _mm_mul_ps(v_ndl, v_atten);
            const __m128 v_sp   = _mm_and_ps(v_lit, _mm_mul_ps(v_spec, v_atten));
            v_out_r = simd4_fmadd_ps(simd4_fmadd_ps(v_lr, v_diff, v_sp), _mm_set1_ps(Lgt.cr), v_out_r);
            v_out_g = simd4_fmadd_ps(simd4_fmadd_ps(v_lg, v_diff, v_sp), _mm_set1_ps(Lgt.cg), v_out_g);
            v_out_b = simd4_fmadd_ps(simd4_fmadd_ps(v_lb, v_diff, v_sp), _mm_set1_ps(Lgt.cb), v_out_b);
        }
    }

    alignas(16) float or_a[4], og_a[4], ob_a[4];
    _mm_store_ps(or_a, v_out_r);
    _mm_store_ps(og_a, v_out_g);
    _mm_store_ps(ob_a, v_out_b);

    while (mask) {
        const int p = __builtin_ctz(mask);
        mask &= mask - 1u;
        float out_r = or_a[p], out_g = og_a[p], out_b = ob_a[p];
        if constexpr (HasEmiss) {
            const TexSample es = sample_mip_bilinear(scene->textures[mat.emissive_tex].mips[0], qu[p], qv[p]);
            out_r += es.r * es.r;
            out_g += es.g * es.g;
            out_b += es.b * es.b;
        }
        const size_t pidx = static_cast<size_t>(qy + (p >> 1)) * fb_w + static_cast<size_t>(qx + (p & 1));
        dst_r[pidx] = out_r;
        dst_g[pidx] = out_g;
        dst_b[pidx] = out_b;
    }
}

template <bool HasAlbedo, bool HasNormal, bool HasEmiss>
static inline void shade_vis_block4x4_avx512(
    const ScreenTri& tri,
    const Material&  mat,
    const Scene*     scene,
    const RasterCtx* ctx,
    int32_t          bx,
    int32_t          by,
    bool             use_aniso,
    Vec3             cam_pos,
    uint32_t         fb_w,
    float* __restrict dst_r,
    float* __restrict dst_g,
    float* __restrict dst_b) {
    const float sx0 = tri.sx[0], sy0 = tri.sy[0];
    const float sx1 = tri.sx[1], sy1 = tri.sy[1];
    const float sx2 = tri.sx[2], sy2 = tri.sy[2];
    const float inv_area = tri.inv_area;
    const float step0_x = (sy1 - sy2) * inv_area;
    const float step0_y = (sx2 - sx1) * inv_area;
    const float step1_x = (sy2 - sy0) * inv_area;
    const float step1_y = (sx0 - sx2) * inv_area;

    const float px0 = static_cast<float>(bx) + 0.5f;
    const float py0 = static_cast<float>(by) + 0.5f;
    const float b0_0 = edge_fn(sx1, sy1, sx2, sy2, px0, py0) * inv_area;
    const float b1_0 = edge_fn(sx2, sy2, sx0, sy0, px0, py0) * inv_area;

    const __m512 v_dx = _mm512_setr_ps(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
    const __m512 v_dy = _mm512_setr_ps(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512 vb0 = _mm512_add_ps(_mm512_set1_ps(b0_0), _mm512_fmadd_ps(_mm512_set1_ps(step0_x), v_dx, _mm512_mul_ps(_mm512_set1_ps(step0_y), v_dy)));
    const __m512 vb1 = _mm512_add_ps(_mm512_set1_ps(b1_0), _mm512_fmadd_ps(_mm512_set1_ps(step1_x), v_dx, _mm512_mul_ps(_mm512_set1_ps(step1_y), v_dy)));
    const __m512 v_one   = _mm512_set1_ps(1.0f);
    const __m512 v_zero  = _mm512_setzero_ps();
    const __m512 vb2     = _mm512_sub_ps(_mm512_sub_ps(v_one, vb0), vb1);
    const __m512 v_eps_w = _mm512_set1_ps(1e-8f);
    const __m512 v_eps_n = _mm512_set1_ps(1e-12f);

    const __m512 viw = _mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.inv_w[0]),
                       _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.inv_w[1]),
                                       _mm512_mul_ps(vb2, _mm512_set1_ps(tri.inv_w[2]))));
    const __mmask16 valid_w = _mm512_cmp_ps_mask(viw, v_eps_w, _CMP_GT_OQ);
    const __m512 vw = _mm512_maskz_mul_ps(valid_w, v_one, simd16_rcp_ps(_mm512_max_ps(viw, v_eps_w)));

    alignas(64) float qu[16], qv[16];
    AnisoParams q_ap[4] = {};
    if constexpr (HasAlbedo || HasNormal || HasEmiss) {
        _mm512_store_ps(qu, _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.u_ow[0]),
                            _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.u_ow[1]),
                                            _mm512_mul_ps(vb2, _mm512_set1_ps(tri.u_ow[2])))), vw));
        _mm512_store_ps(qv, _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.v_ow[0]),
                            _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.v_ow[1]),
                                            _mm512_mul_ps(vb2, _mm512_set1_ps(tri.v_ow[2])))), vw));
        const Texture* ref_tex = nullptr;
        if constexpr (HasAlbedo) ref_tex = &scene->textures[mat.albedo_tex];
        else if constexpr (HasNormal) ref_tex = &scene->textures[mat.normal_tex];
        if (ref_tex) {
            constexpr int q_tl[4] = { 0, 2, 8, 10 };
            for (int q = 0; q < 4; ++q) {
                const int p = q_tl[q];
                q_ap[q] = compute_aniso_params(*ref_tex, qu[p + 1] - qu[p], qv[p + 1] - qv[p], qu[p + 4] - qu[p], qv[p + 4] - qv[p], use_aniso);
            }
        }
    }

    __m512 v_lr, v_lg, v_lb;
    const __m512 v_bcr = _mm512_set1_ps(mat.base_color[0]);
    const __m512 v_bcg = _mm512_set1_ps(mat.base_color[1]);
    const __m512 v_bcb = _mm512_set1_ps(mat.base_color[2]);
    if constexpr (HasAlbedo) {
        const Texture& atex = scene->textures[mat.albedo_tex];
        alignas(64) float ar[16], ag[16], ab[16];
        constexpr int q_tl[4] = { 0, 2, 8, 10 };
        for (int q = 0; q < 4; ++q) {
            const int b = q_tl[q];
            const AnisoParams& ap = q_ap[q];
            const uint32_t mip_idx = ap.mip_idx < atex.mip_count ? ap.mip_idx : (atex.mip_count - 1u);
            const TextureMip& mip = atex.mips[mip_idx];
            if (mip.w_mask && mip.h_mask && ap.taps >= 2 && ap.taps <= 4) {
                float qr[4], qg[4], qb[4];
                sample_quad_aniso_taps4_avx512(
                    mip, ap,
                    qu[b], qu[b + 1], qu[b + 4], qu[b + 5],
                    qv[b], qv[b + 1], qv[b + 4], qv[b + 5],
                    qr, qg, qb);
                ar[b] = qr[0];     ag[b] = qg[0];     ab[b] = qb[0];
                ar[b + 1] = qr[1]; ag[b + 1] = qg[1]; ab[b + 1] = qb[1];
                ar[b + 4] = qr[2]; ag[b + 4] = qg[2]; ab[b + 4] = qb[2];
                ar[b + 5] = qr[3]; ag[b + 5] = qg[3]; ab[b + 5] = qb[3];
            } else {
                const int offs[4] = { b, b + 1, b + 4, b + 5 };
                for (int k = 0; k < 4; ++k) {
                    const int p = offs[k];
                    const TexSample s = sample_texture_aniso_fast(atex, ap, qu[p], qv[p]);
                    ar[p] = s.r; ag[p] = s.g; ab[p] = s.b;
                }
            }
        }
        v_lr = _mm512_mul_ps(v_bcr, _mm512_load_ps(ar)); v_lr = _mm512_mul_ps(v_lr, v_lr);
        v_lg = _mm512_mul_ps(v_bcg, _mm512_load_ps(ag)); v_lg = _mm512_mul_ps(v_lg, v_lg);
        v_lb = _mm512_mul_ps(v_bcb, _mm512_load_ps(ab)); v_lb = _mm512_mul_ps(v_lb, v_lb);
    } else {
        v_lr = _mm512_mul_ps(v_bcr, v_bcr);
        v_lg = _mm512_mul_ps(v_bcg, v_bcg);
        v_lb = _mm512_mul_ps(v_bcb, v_bcb);
    }

    const __m512 v_wpx = _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.wx_ow[0]), _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.wx_ow[1]), _mm512_mul_ps(vb2, _mm512_set1_ps(tri.wx_ow[2])))), vw);
    const __m512 v_wpy = _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.wy_ow[0]), _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.wy_ow[1]), _mm512_mul_ps(vb2, _mm512_set1_ps(tri.wy_ow[2])))), vw);
    const __m512 v_wpz = _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.wz_ow[0]), _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.wz_ow[1]), _mm512_mul_ps(vb2, _mm512_set1_ps(tri.wz_ow[2])))), vw);

    __m512 v_nx = _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.nx_ow[0]), _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.nx_ow[1]), _mm512_mul_ps(vb2, _mm512_set1_ps(tri.nx_ow[2])))), vw);
    __m512 v_ny = _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.ny_ow[0]), _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.ny_ow[1]), _mm512_mul_ps(vb2, _mm512_set1_ps(tri.ny_ow[2])))), vw);
    __m512 v_nz = _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.nz_ow[0]), _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.nz_ow[1]), _mm512_mul_ps(vb2, _mm512_set1_ps(tri.nz_ow[2])))), vw);
    {
        const __m512 len2 = simd16_dot3_ps(v_nx, v_ny, v_nz, v_nx, v_ny, v_nz);
        const __mmask16 ok = _mm512_cmp_ps_mask(len2, v_eps_n, _CMP_GT_OQ);
        const __m512 inv = simd16_rsqrt_ps(_mm512_max_ps(len2, v_eps_n));
        v_nx = _mm512_mask_mul_ps(v_zero, ok, v_nx, inv);
        v_ny = _mm512_mask_mul_ps(v_one,  ok, v_ny, inv);
        v_nz = _mm512_mask_mul_ps(v_zero, ok, v_nz, inv);
    }

    if constexpr (HasNormal) {
        const Texture& ntex = scene->textures[mat.normal_tex];
        const uint32_t m0 = q_ap[0].mip_idx < ntex.mip_count ? q_ap[0].mip_idx : (ntex.mip_count - 1u);
        const uint32_t m1 = q_ap[1].mip_idx < ntex.mip_count ? q_ap[1].mip_idx : (ntex.mip_count - 1u);
        const uint32_t m2 = q_ap[2].mip_idx < ntex.mip_count ? q_ap[2].mip_idx : (ntex.mip_count - 1u);
        const uint32_t m3 = q_ap[3].mip_idx < ntex.mip_count ? q_ap[3].mip_idx : (ntex.mip_count - 1u);
        __m512 v_tnx, v_tny, v_tnz;
        if (m0 == m1 && m0 == m2 && m0 == m3 && ntex.mips[m0].w_mask && ntex.mips[m0].h_mask) {
            __m512 nr, ng, nb;
            sample_mip_bilinear_pow2_16_avx512(ntex.mips[m0], _mm512_load_ps(qu), _mm512_load_ps(qv), nr, ng, nb);
            const __m512 v_two = _mm512_set1_ps(2.0f);
            v_tnx = _mm512_fmsub_ps(nr, v_two, v_one);
            v_tny = _mm512_fmsub_ps(ng, v_two, v_one);
            v_tnz = _mm512_fmsub_ps(nb, v_two, v_one);
        } else {
            alignas(64) float tnx_a[16], tny_a[16], tnz_a[16];
            constexpr int q_tl[4] = { 0, 2, 8, 10 };
            for (int q = 0; q < 4; ++q) {
                const uint32_t nmip = q_ap[q].mip_idx < ntex.mip_count ? q_ap[q].mip_idx : (ntex.mip_count - 1u);
                const TextureMip& nmip_ref = ntex.mips[nmip];
                const int b = q_tl[q];
                const int offs[4] = { b, b + 1, b + 4, b + 5 };
                for (int k = 0; k < 4; ++k) {
                    const int p = offs[k];
                    const TexSample ns = sample_mip_bilinear(nmip_ref, qu[p], qv[p]);
                    tnx_a[p] = ns.r * 2.0f - 1.0f;
                    tny_a[p] = ns.g * 2.0f - 1.0f;
                    tnz_a[p] = ns.b * 2.0f - 1.0f;
                }
            }
            v_tnx = _mm512_load_ps(tnx_a); v_tny = _mm512_load_ps(tny_a); v_tnz = _mm512_load_ps(tnz_a);
        }
        __m512 v_tx = _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.tx_ow[0]), _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.tx_ow[1]), _mm512_mul_ps(vb2, _mm512_set1_ps(tri.tx_ow[2])))), vw);
        __m512 v_ty = _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.ty_ow[0]), _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.ty_ow[1]), _mm512_mul_ps(vb2, _mm512_set1_ps(tri.ty_ow[2])))), vw);
        __m512 v_tz = _mm512_mul_ps(_mm512_fmadd_ps(vb0, _mm512_set1_ps(tri.tz_ow[0]), _mm512_fmadd_ps(vb1, _mm512_set1_ps(tri.tz_ow[1]), _mm512_mul_ps(vb2, _mm512_set1_ps(tri.tz_ow[2])))), vw);
        const __m512 ndt = simd16_dot3_ps(v_nx, v_ny, v_nz, v_tx, v_ty, v_tz);
        v_tx = _mm512_fnmadd_ps(ndt, v_nx, v_tx);
        v_ty = _mm512_fnmadd_ps(ndt, v_ny, v_ty);
        v_tz = _mm512_fnmadd_ps(ndt, v_nz, v_tz);
        {
            const __m512 len2 = simd16_dot3_ps(v_tx, v_ty, v_tz, v_tx, v_ty, v_tz);
            const __mmask16 ok = _mm512_cmp_ps_mask(len2, v_eps_n, _CMP_GT_OQ);
            const __m512 inv = simd16_rsqrt_ps(_mm512_max_ps(len2, v_eps_n));
            v_tx = _mm512_mask_mul_ps(v_zero, ok, v_tx, inv);
            v_ty = _mm512_mask_mul_ps(v_one,  ok, v_ty, inv);
            v_tz = _mm512_mask_mul_ps(v_zero, ok, v_tz, inv);
        }
        const __m512 v_tan_w = _mm512_set1_ps(tri.tan_w);
        const __m512 v_bx = _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(v_ny, v_tz), _mm512_mul_ps(v_nz, v_ty)), v_tan_w);
        const __m512 v_by = _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(v_nz, v_tx), _mm512_mul_ps(v_nx, v_tz)), v_tan_w);
        const __m512 v_bz = _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(v_nx, v_ty), _mm512_mul_ps(v_ny, v_tx)), v_tan_w);
        const __m512 pnx = _mm512_fmadd_ps(v_tx, v_tnx, _mm512_fmadd_ps(v_bx, v_tny, _mm512_mul_ps(v_nx, v_tnz)));
        const __m512 pny = _mm512_fmadd_ps(v_ty, v_tnx, _mm512_fmadd_ps(v_by, v_tny, _mm512_mul_ps(v_ny, v_tnz)));
        const __m512 pnz = _mm512_fmadd_ps(v_tz, v_tnx, _mm512_fmadd_ps(v_bz, v_tny, _mm512_mul_ps(v_nz, v_tnz)));
        {
            const __m512 len2 = simd16_dot3_ps(pnx, pny, pnz, pnx, pny, pnz);
            const __mmask16 ok = _mm512_cmp_ps_mask(len2, v_eps_n, _CMP_GT_OQ);
            const __m512 inv = simd16_rsqrt_ps(_mm512_max_ps(len2, v_eps_n));
            v_nx = _mm512_mask_mul_ps(v_zero, ok, pnx, inv);
            v_ny = _mm512_mask_mul_ps(v_one,  ok, pny, inv);
            v_nz = _mm512_mask_mul_ps(v_zero, ok, pnz, inv);
        }
    }

    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512 v_hemi = _mm512_fmadd_ps(v_ny, v_half, v_half);
    __m512 v_out_r = _mm512_mul_ps(v_lr, _mm512_fmadd_ps(_mm512_set1_ps(0.14f), v_hemi, _mm512_set1_ps(0.10f)));
    __m512 v_out_g = _mm512_mul_ps(v_lg, _mm512_fmadd_ps(_mm512_set1_ps(0.15f), v_hemi, _mm512_set1_ps(0.11f)));
    __m512 v_out_b = _mm512_mul_ps(v_lb, _mm512_fmadd_ps(_mm512_set1_ps(0.16f), v_hemi, _mm512_set1_ps(0.14f)));

    __m512 v_vx = _mm512_sub_ps(_mm512_set1_ps(cam_pos.x), v_wpx);
    __m512 v_vy = _mm512_sub_ps(_mm512_set1_ps(cam_pos.y), v_wpy);
    __m512 v_vz = _mm512_sub_ps(_mm512_set1_ps(cam_pos.z), v_wpz);
    {
        const __m512 len2 = simd16_dot3_ps(v_vx, v_vy, v_vz, v_vx, v_vy, v_vz);
        const __mmask16 ok = _mm512_cmp_ps_mask(len2, v_eps_n, _CMP_GT_OQ);
        const __m512 inv = simd16_rsqrt_ps(_mm512_max_ps(len2, v_eps_n));
        v_vx = _mm512_mask_mul_ps(v_zero, ok, v_vx, inv);
        v_vy = _mm512_mask_mul_ps(v_one,  ok, v_vy, inv);
        v_vz = _mm512_mask_mul_ps(v_zero, ok, v_vz, inv);
    }

    const __m512 v_spec_s = _mm512_set1_ps(0.22f);
    const __m512 v_d2_off = _mm512_set1_ps(0.25f);
    for (uint32_t li = 0; li < ctx->light_count; ++li) {
        const PreparedLight& Lgt = ctx->lights[li];
        __m512 v_lx, v_ly, v_lz, v_atten;
        if (Lgt.type == RB_LIGHT_DIRECTIONAL) {
            v_lx = _mm512_set1_ps(Lgt.px);
            v_ly = _mm512_set1_ps(Lgt.py);
            v_lz = _mm512_set1_ps(Lgt.pz);
            v_atten = _mm512_set1_ps(Lgt.intensity);
        } else {
            const __m512 tlx = _mm512_sub_ps(_mm512_set1_ps(Lgt.px), v_wpx);
            const __m512 tly = _mm512_sub_ps(_mm512_set1_ps(Lgt.py), v_wpy);
            const __m512 tlz = _mm512_sub_ps(_mm512_set1_ps(Lgt.pz), v_wpz);
            const __m512 d2  = _mm512_add_ps(simd16_dot3_ps(tlx, tly, tlz, tlx, tly, tlz), v_d2_off);
            const __m512 inv = simd16_rsqrt_ps(d2);
            v_lx = _mm512_mul_ps(tlx, inv);
            v_ly = _mm512_mul_ps(tly, inv);
            v_lz = _mm512_mul_ps(tlz, inv);
            v_atten = _mm512_mul_ps(_mm512_set1_ps(Lgt.intensity), _mm512_mul_ps(inv, inv));
        }

        const __m512 v_ndl = _mm512_max_ps(v_zero, simd16_dot3_ps(v_nx, v_ny, v_nz, v_lx, v_ly, v_lz));
        const __mmask16 lit = _mm512_cmp_ps_mask(v_ndl, v_zero, _CMP_GT_OQ);
        if (lit) {
            __m512 v_hx = _mm512_add_ps(v_lx, v_vx);
            __m512 v_hy = _mm512_add_ps(v_ly, v_vy);
            __m512 v_hz = _mm512_add_ps(v_lz, v_vz);
            const __m512 hlen2 = simd16_dot3_ps(v_hx, v_hy, v_hz, v_hx, v_hy, v_hz);
            const __mmask16 hok = _mm512_cmp_ps_mask(hlen2, v_eps_n, _CMP_GT_OQ);
            const __m512 hinv = simd16_rsqrt_ps(_mm512_max_ps(hlen2, v_eps_n));
            v_hx = _mm512_mask_mul_ps(v_zero, hok, v_hx, hinv);
            v_hy = _mm512_mask_mul_ps(v_one,  hok, v_hy, hinv);
            v_hz = _mm512_mask_mul_ps(v_zero, hok, v_hz, hinv);

            const __m512 v_ndh = _mm512_max_ps(v_zero, simd16_dot3_ps(v_nx, v_ny, v_nz, v_hx, v_hy, v_hz));
            __m512 v_spec = _mm512_mul_ps(v_ndh, v_ndh);
            v_spec = _mm512_mul_ps(v_spec, v_spec);
            v_spec = _mm512_mul_ps(v_spec, v_spec);
            v_spec = _mm512_mul_ps(v_spec, v_spec);
            v_spec = _mm512_mul_ps(v_spec, v_spec);
            v_spec = _mm512_mul_ps(v_spec, v_spec_s);

            const __m512 v_diff = _mm512_mul_ps(v_ndl, v_atten);
            const __m512 v_sp   = _mm512_maskz_mul_ps(lit, v_spec, v_atten);
            v_out_r = _mm512_fmadd_ps(_mm512_fmadd_ps(v_lr, v_diff, v_sp), _mm512_set1_ps(Lgt.cr), v_out_r);
            v_out_g = _mm512_fmadd_ps(_mm512_fmadd_ps(v_lg, v_diff, v_sp), _mm512_set1_ps(Lgt.cg), v_out_g);
            v_out_b = _mm512_fmadd_ps(_mm512_fmadd_ps(v_lb, v_diff, v_sp), _mm512_set1_ps(Lgt.cb), v_out_b);
        }
    }

    if constexpr (HasEmiss) {
        alignas(64) float er[16], eg[16], eb[16];
        const TextureMip& emip = scene->textures[mat.emissive_tex].mips[0];
        for (int p = 0; p < 16; ++p) {
            const TexSample es = sample_mip_bilinear(emip, qu[p], qv[p]);
            er[p] = es.r * es.r; eg[p] = es.g * es.g; eb[p] = es.b * es.b;
        }
        v_out_r = _mm512_add_ps(v_out_r, _mm512_load_ps(er));
        v_out_g = _mm512_add_ps(v_out_g, _mm512_load_ps(eg));
        v_out_b = _mm512_add_ps(v_out_b, _mm512_load_ps(eb));
    }

    const size_t base_fb = static_cast<size_t>(by) * fb_w + static_cast<size_t>(bx);
    store_4x4_ps(dst_r + base_fb, fb_w, v_out_r);
    store_4x4_ps(dst_g + base_fb, fb_w, v_out_g);
    store_4x4_ps(dst_b + base_fb, fb_w, v_out_b);
}
#endif

static void rasterize_tile_job(uint32_t tile_idx, void* vctx) {
    const RasterCtx* ctx = static_cast<const RasterCtx*>(vctx);
    Renderer* r = ctx->r;
    const Scene* scene = ctx->scene;

    const uint32_t tx = tile_idx % r->tiles_x;
    const uint32_t ty = tile_idx / r->tiles_x;
    const int32_t tile_x0 = static_cast<int32_t>(tx * RB_TILE_SIZE);
    const int32_t tile_y0 = static_cast<int32_t>(ty * RB_TILE_SIZE);
    const int32_t tile_x1 = rb_mini(static_cast<int32_t>(r->width)  - 1, tile_x0 + static_cast<int32_t>(RB_TILE_SIZE) - 1);
    const int32_t tile_y1 = rb_mini(static_cast<int32_t>(r->height) - 1, tile_y0 + static_cast<int32_t>(RB_TILE_SIZE) - 1);

    const uint32_t fb_w = r->width;
    const uint32_t fb_h = r->height;
    const uint32_t tw   = static_cast<uint32_t>(tile_x1 - tile_x0 + 1);
    const uint32_t th   = static_cast<uint32_t>(tile_y1 - tile_y0 + 1);
    const float inv_h   = (fb_h > 1u) ? (1.0f / static_cast<float>(fb_h - 1u)) : 0.0f;

    const bool use_aniso  = (ctx->pass_flags & RB_PASS_ANISO) != 0u;
    const bool use_normal = (ctx->pass_flags & RB_PASS_NORMALMAP) != 0u;
    const bool use_alpha  = (ctx->pass_flags & RB_PASS_ALPHA) != 0u;
    const Vec3 cam_pos    = ctx->cam_pos;

#if defined(RB_HAS_SSE)
    /* 8 KB L1d-resident Tile Visibility Buffer (depth 4 KB + tri_id 4 KB) */
    alignas(64) float    t_depth[RB_TILE_SIZE * RB_TILE_SIZE];
    alignas(64) uint32_t t_vis[RB_TILE_SIZE * RB_TILE_SIZE];

    const __m512  v_one_f = _mm512_set1_ps(1.0f);
    const __m512i v_empty = _mm512_set1_epi32(static_cast<int32_t>(RB_VIS_EMPTY));
    for (uint32_t ly = 0; ly < th; ++ly) {
        const size_t row = static_cast<size_t>(ly) << 5;
        _mm512_store_ps(t_depth + row, v_one_f);
        _mm512_store_ps(t_depth + row + 16u, v_one_f);
        _mm512_store_si512(reinterpret_cast<__m512i*>(t_vis + row), v_empty);
        _mm512_store_si512(reinterpret_cast<__m512i*>(t_vis + row + 16u), v_empty);
    }

    uint32_t unfilled = tw * th;
    float tile_max_z = 1.0f;
    uint32_t tris_since_hiz = 0u;

    /* Phase A: Depth + Visibility Write (zero lighting, zero normal maps, zero opaque texture fetches!) */
    for (uint32_t ci = 0; ci < ctx->chunk_count; ++ci) {
        const GeomBinChunk& chunk = ctx->chunks[ci];
        const TileBin& bin = chunk.bins[tile_idx];
        if (!bin.head) continue;

        for (const TileBinNode* node = bin.head; node; node = node->next) {
            for (uint32_t bi = 0; bi < node->count; ++bi) {
                const uint32_t local_idx = node->indices[bi];
                const ScreenTri& tri = chunk.tris[local_idx];

                /* Per-tile Hi-Z reject */
                if (tile_max_z < 1.0f && tri.min_z >= tile_max_z) continue;

                const int32_t x0 = rb_maxi(tile_x0, tri.min_x) & ~1;
                const int32_t y0 = rb_maxi(tile_y0, tri.min_y) & ~1;
                const int32_t x1 = rb_mini(tile_x1, tri.max_x);
                const int32_t y1 = rb_mini(tile_y1, tri.max_y);
                if (x0 > x1 || y0 > y1) continue;

                const Material& mat = scene->materials[tri.material_index];
                const bool alpha_cut  = use_alpha && ((mat.flags & RB_MAT_ALPHA_CUTOUT) != 0u);
                const bool has_albedo = (mat.albedo_tex >= 0 && static_cast<uint32_t>(mat.albedo_tex) < scene->texture_count);

                const float sx0 = tri.sx[0], sy0 = tri.sy[0];
                const float sx1 = tri.sx[1], sy1 = tri.sy[1];
                const float sx2 = tri.sx[2], sy2 = tri.sy[2];
                const float inv_area = tri.inv_area;
                const float step0_x = (sy1 - sy2) * inv_area;
                const float step0_y = (sx2 - sx1) * inv_area;
                const float step1_x = (sy2 - sy0) * inv_area;
                const float step1_y = (sx0 - sx2) * inv_area;
                const float start_px = static_cast<float>(x0) + 0.5f;
                const float start_py = static_cast<float>(y0) + 0.5f;
                const float row_b0 = edge_fn(sx1, sy1, sx2, sy2, start_px, start_py) * inv_area;
                const float row_b1 = edge_fn(sx2, sy2, sx0, sy0, start_px, start_py) * inv_area;
                const uint32_t vis_id = (ci << 24) | local_idx;

                if (!alpha_cut) {
                    vis_write_tri_sse<false, false>(
                        tri, mat, scene, vis_id, t_depth, t_vis, tile_x0, tile_y0,
                        x0, y0, x1, y1, row_b0, row_b1, step0_x, step0_y, step1_x, step1_y,
                        use_aniso, unfilled);
                } else if (has_albedo) {
                    vis_write_tri_sse<true, true>(
                        tri, mat, scene, vis_id, t_depth, t_vis, tile_x0, tile_y0,
                        x0, y0, x1, y1, row_b0, row_b1, step0_x, step0_y, step1_x, step1_y,
                        use_aniso, unfilled);
                } else {
                    vis_write_tri_sse<false, true>(
                        tri, mat, scene, vis_id, t_depth, t_vis, tile_x0, tile_y0,
                        x0, y0, x1, y1, row_b0, row_b1, step0_x, step0_y, step1_x, step1_y,
                        use_aniso, unfilled);
                }

                if (unfilled == 0u) {
                    if (tile_max_z >= 1.0f || ++tris_since_hiz >= 64u) {
                        tile_max_z = compute_tile_max_z(t_depth, tw, th);
                        tris_since_hiz = 0u;
                    }
                }
            }
        }
    }

    /* Phase B: Exact 1.0x Single Shade Pass */
    float* __restrict dst_r = r->color_r;
    float* __restrict dst_g = r->color_g;
    float* __restrict dst_b = r->color_b;

    const auto dispatch_shade = [&](uint32_t vis_id, int32_t qx, int32_t qy, uint32_t mask) {
        const uint32_t ci = vis_id >> 24;
        const uint32_t li = vis_id & 0x00FFFFFFu;
        const ScreenTri& tri = ctx->chunks[ci].tris[li];
        const Material&  mat = scene->materials[tri.material_index];
        const bool has_albedo = (mat.albedo_tex >= 0 && static_cast<uint32_t>(mat.albedo_tex) < scene->texture_count);
        const bool has_normal = (use_normal && mat.normal_tex >= 0 && static_cast<uint32_t>(mat.normal_tex) < scene->texture_count);
        const bool has_emiss  = (mat.emissive_tex >= 0 && static_cast<uint32_t>(mat.emissive_tex) < scene->texture_count);
        const uint32_t perm = (has_albedo ? 1u : 0u) | (has_normal ? 2u : 0u) | (has_emiss ? 4u : 0u);
        switch (perm) {
            case 0: shade_vis_quad_sse<false, false, false>(tri, mat, scene, ctx, qx, qy, mask, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 1: shade_vis_quad_sse<true,  false, false>(tri, mat, scene, ctx, qx, qy, mask, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 2: shade_vis_quad_sse<false, true,  false>(tri, mat, scene, ctx, qx, qy, mask, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 3: shade_vis_quad_sse<true,  true,  false>(tri, mat, scene, ctx, qx, qy, mask, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 4: shade_vis_quad_sse<false, false, true >(tri, mat, scene, ctx, qx, qy, mask, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 5: shade_vis_quad_sse<true,  false, true >(tri, mat, scene, ctx, qx, qy, mask, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 6: shade_vis_quad_sse<false, true,  true >(tri, mat, scene, ctx, qx, qy, mask, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            default: shade_vis_quad_sse<true, true,  true >(tri, mat, scene, ctx, qx, qy, mask, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
        }
    };

    const auto dispatch_shade_4x4 = [&](uint32_t vis_id, int32_t bx, int32_t by) {
        const uint32_t ci = vis_id >> 24;
        const uint32_t li = vis_id & 0x00FFFFFFu;
        const ScreenTri& tri = ctx->chunks[ci].tris[li];
        const Material&  mat = scene->materials[tri.material_index];
        const bool has_albedo = (mat.albedo_tex >= 0 && static_cast<uint32_t>(mat.albedo_tex) < scene->texture_count);
        const bool has_normal = (use_normal && mat.normal_tex >= 0 && static_cast<uint32_t>(mat.normal_tex) < scene->texture_count);
        const bool has_emiss  = (mat.emissive_tex >= 0 && static_cast<uint32_t>(mat.emissive_tex) < scene->texture_count);
        const uint32_t perm = (has_albedo ? 1u : 0u) | (has_normal ? 2u : 0u) | (has_emiss ? 4u : 0u);
        switch (perm) {
            case 0: shade_vis_block4x4_avx512<false, false, false>(tri, mat, scene, ctx, bx, by, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 1: shade_vis_block4x4_avx512<true,  false, false>(tri, mat, scene, ctx, bx, by, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 2: shade_vis_block4x4_avx512<false, true,  false>(tri, mat, scene, ctx, bx, by, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 3: shade_vis_block4x4_avx512<true,  true,  false>(tri, mat, scene, ctx, bx, by, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 4: shade_vis_block4x4_avx512<false, false, true >(tri, mat, scene, ctx, bx, by, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 5: shade_vis_block4x4_avx512<true,  false, true >(tri, mat, scene, ctx, bx, by, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            case 6: shade_vis_block4x4_avx512<false, true,  true >(tri, mat, scene, ctx, bx, by, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
            default: shade_vis_block4x4_avx512<true, true,  true >(tri, mat, scene, ctx, bx, by, use_aniso, cam_pos, fb_w, dst_r, dst_g, dst_b); break;
        }
    };

    const auto shade_quad_at = [&](uint32_t ly, uint32_t lx, uint32_t valid, float sr0, float sg0, float sb0, float sr1, float sg1, float sb1) {
        const size_t vis_row0 = static_cast<size_t>(ly) << 5;
        const size_t vis_row1 = static_cast<size_t>(ly + 1u) << 5;
        const int32_t qx = tile_x0 + static_cast<int32_t>(lx);
        const int32_t qy = tile_y0 + static_cast<int32_t>(ly);

        const uint32_t id0 = t_vis[vis_row0 + lx];
        const uint32_t id1 = (valid & 2u) ? t_vis[vis_row0 + lx + 1u] : RB_VIS_EMPTY;
        const uint32_t id2 = (valid & 4u) ? t_vis[vis_row1 + lx]      : RB_VIS_EMPTY;
        const uint32_t id3 = (valid & 8u) ? t_vis[vis_row1 + lx + 1u] : RB_VIS_EMPTY;

        if ((id0 & id1 & id2 & id3) == RB_VIS_EMPTY) {
            const size_t p0 = static_cast<size_t>(qy) * fb_w + static_cast<size_t>(qx);
            dst_r[p0] = sr0; dst_g[p0] = sg0; dst_b[p0] = sb0;
            if (valid & 2u) { dst_r[p0 + 1] = sr0; dst_g[p0 + 1] = sg0; dst_b[p0 + 1] = sb0; }
            if (valid & 4u) {
                const size_t p2 = p0 + fb_w;
                dst_r[p2] = sr1; dst_g[p2] = sg1; dst_b[p2] = sb1;
                if (valid & 8u) { dst_r[p2 + 1] = sr1; dst_g[p2 + 1] = sg1; dst_b[p2 + 1] = sb1; }
            }
            return;
        }

        if (id0 != RB_VIS_EMPTY &&
            ((!(valid & 2u)) || id1 == id0) &&
            ((!(valid & 4u)) || id2 == id0) &&
            ((!(valid & 8u)) || id3 == id0)) {
            dispatch_shade(id0, qx, qy, valid);
            return;
        }

        const uint32_t ids[4] = { id0, id1, id2, id3 };
        uint32_t rem = valid;
        while (rem) {
            const int first = __builtin_ctz(rem);
            const uint32_t tid = ids[first];
            if (tid == RB_VIS_EMPTY) {
                rem &= ~(1u << first);
                const size_t pidx = static_cast<size_t>(qy + (first >> 1)) * fb_w + static_cast<size_t>(qx + (first & 1));
                dst_r[pidx] = (first & 2) ? sr1 : sr0;
                dst_g[pidx] = (first & 2) ? sg1 : sg0;
                dst_b[pidx] = (first & 2) ? sb1 : sb0;
                continue;
            }
            uint32_t sub = 0u;
            for (int p = first; p < 4; ++p) {
                if ((rem & (1u << p)) && ids[p] == tid) sub |= (1u << p);
            }
            rem &= ~sub;
            dispatch_shade(tid, qx, qy, sub);
        }
    };

    /* Phase B 4x4 coherent block sweep — shades 16 pixels (4 quads) at once in AVX-512! */
    for (uint32_t by = 0; by < th; by += 4u) {
        const float t0 = static_cast<float>(tile_y0 + static_cast<int32_t>(by)) * inv_h;
        const float t1 = static_cast<float>(tile_y0 + static_cast<int32_t>(by + 1u)) * inv_h;
        const float t2 = static_cast<float>(tile_y0 + static_cast<int32_t>(by + 2u)) * inv_h;
        const float t3 = static_cast<float>(tile_y0 + static_cast<int32_t>(by + 3u)) * inv_h;
        const float sr0 = rb_lerp(0.06f, 0.22f, t0), sg0 = rb_lerp(0.09f, 0.26f, t0), sb0 = rb_lerp(0.16f, 0.34f, t0);
        const float sr1 = rb_lerp(0.06f, 0.22f, t1), sg1 = rb_lerp(0.09f, 0.26f, t1), sb1 = rb_lerp(0.16f, 0.34f, t1);
        const float sr2 = rb_lerp(0.06f, 0.22f, t2), sg2 = rb_lerp(0.09f, 0.26f, t2), sb2 = rb_lerp(0.16f, 0.34f, t2);
        const float sr3 = rb_lerp(0.06f, 0.22f, t3), sg3 = rb_lerp(0.09f, 0.26f, t3), sb3 = rb_lerp(0.16f, 0.34f, t3);

        const bool full_y = (by + 3u < th);
        for (uint32_t bx = 0; bx < tw; bx += 4u) {
            if (full_y && (bx + 3u < tw)) {
                const size_t voff = (static_cast<size_t>(by) << 5) + static_cast<size_t>(bx);
                const __m512i v_ids = load_4x4_epi32(t_vis + voff, RB_TILE_SIZE);
                const uint32_t id0 = t_vis[voff];
                const __mmask16 eq = _mm512_cmpeq_epi32_mask(v_ids, _mm512_set1_epi32(static_cast<int32_t>(id0)));
                if (eq == 0xFFFFu) {
                    const int32_t gx = tile_x0 + static_cast<int32_t>(bx);
                    const int32_t gy = tile_y0 + static_cast<int32_t>(by);
                    if (id0 == RB_VIS_EMPTY) {
                        const size_t p0 = static_cast<size_t>(gy) * fb_w + static_cast<size_t>(gx);
                        _mm_storeu_ps(dst_r + p0, _mm_set1_ps(sr0)); _mm_storeu_ps(dst_g + p0, _mm_set1_ps(sg0)); _mm_storeu_ps(dst_b + p0, _mm_set1_ps(sb0));
                        _mm_storeu_ps(dst_r + p0 + fb_w, _mm_set1_ps(sr1)); _mm_storeu_ps(dst_g + p0 + fb_w, _mm_set1_ps(sg1)); _mm_storeu_ps(dst_b + p0 + fb_w, _mm_set1_ps(sb1));
                        _mm_storeu_ps(dst_r + p0 + fb_w * 2u, _mm_set1_ps(sr2)); _mm_storeu_ps(dst_g + p0 + fb_w * 2u, _mm_set1_ps(sg2)); _mm_storeu_ps(dst_b + p0 + fb_w * 2u, _mm_set1_ps(sb2));
                        _mm_storeu_ps(dst_r + p0 + fb_w * 3u, _mm_set1_ps(sr3)); _mm_storeu_ps(dst_g + p0 + fb_w * 3u, _mm_set1_ps(sg3)); _mm_storeu_ps(dst_b + p0 + fb_w * 3u, _mm_set1_ps(sb3));
                    } else {
                        dispatch_shade_4x4(id0, gx, gy);
                    }
                    continue;
                }
            }
            for (uint32_t dy = 0; dy < 4u && (by + dy) < th; dy += 2u) {
                const uint32_t ly = by + dy;
                const uint32_t y_mask = (ly + 1u < th) ? 0xFu : 0x3u;
                const float r0 = dy ? sr2 : sr0, g0 = dy ? sg2 : sg0, b0 = dy ? sb2 : sb0;
                const float r1 = dy ? sr3 : sr1, g1 = dy ? sg3 : sg1, b1 = dy ? sb3 : sb1;
                for (uint32_t dx = 0; dx < 4u && (bx + dx) < tw; dx += 2u) {
                    const uint32_t lx = bx + dx;
                    const uint32_t x_mask = (lx + 1u < tw) ? 0xFu : 0x5u;
                    shade_quad_at(ly, lx, x_mask & y_mask, r0, g0, b0, r1, g1, b1);
                }
            }
        }
    }
    return;

    /* Dead original loop bypassed cleanly */
    if (false)
    for (uint32_t ly = 0; ly < th; ly += 2u) {
        const uint32_t y_mask = (ly + 1u < th) ? 0xFu : 0x3u;
        const float t0 = static_cast<float>(tile_y0 + static_cast<int32_t>(ly)) * inv_h;
        const float sr0 = rb_lerp(0.06f, 0.22f, t0), sg0 = rb_lerp(0.09f, 0.26f, t0), sb0 = rb_lerp(0.16f, 0.34f, t0);
        const float t1 = static_cast<float>(tile_y0 + static_cast<int32_t>(ly + 1u)) * inv_h;
        const float sr1 = rb_lerp(0.06f, 0.22f, t1), sg1 = rb_lerp(0.09f, 0.26f, t1), sb1 = rb_lerp(0.16f, 0.34f, t1);

        const size_t vis_row0 = static_cast<size_t>(ly) << 5;
        const size_t vis_row1 = static_cast<size_t>(ly + 1u) << 5;
        const int32_t qy = tile_y0 + static_cast<int32_t>(ly);

        for (uint32_t lx = 0; lx < tw; lx += 2u) {
            const uint32_t x_mask = (lx + 1u < tw) ? 0xFu : 0x5u;
            const uint32_t valid = x_mask & y_mask;
            const int32_t qx = tile_x0 + static_cast<int32_t>(lx);

            const uint32_t id0 = t_vis[vis_row0 + lx];
            const uint32_t id1 = (valid & 2u) ? t_vis[vis_row0 + lx + 1u] : RB_VIS_EMPTY;
            const uint32_t id2 = (valid & 4u) ? t_vis[vis_row1 + lx]      : RB_VIS_EMPTY;
            const uint32_t id3 = (valid & 8u) ? t_vis[vis_row1 + lx + 1u] : RB_VIS_EMPTY;

            /* Fast path: all sky */
            if ((id0 & id1 & id2 & id3) == RB_VIS_EMPTY) {
                const size_t p0 = static_cast<size_t>(qy) * fb_w + static_cast<size_t>(qx);
                dst_r[p0] = sr0; dst_g[p0] = sg0; dst_b[p0] = sb0;
                if (valid & 2u) { dst_r[p0 + 1] = sr0; dst_g[p0 + 1] = sg0; dst_b[p0 + 1] = sb0; }
                if (valid & 4u) {
                    const size_t p2 = p0 + fb_w;
                    dst_r[p2] = sr1; dst_g[p2] = sg1; dst_b[p2] = sb1;
                    if (valid & 8u) { dst_r[p2 + 1] = sr1; dst_g[p2 + 1] = sg1; dst_b[p2 + 1] = sb1; }
                }
                continue;
            }

            /* Fast path: coherent interior quad (all valid pixels belong to same triangle) */
            const uint32_t ids[4] = { id0, id1, id2, id3 };
            uint32_t rem = valid;
            if (id0 != RB_VIS_EMPTY &&
                ((!(valid & 2u)) || id1 == id0) &&
                ((!(valid & 4u)) || id2 == id0) &&
                ((!(valid & 8u)) || id3 == id0)) {
                dispatch_shade(id0, qx, qy, valid);
                continue;
            }

            /* Mixed quad: shade each unique triangle subset with shared 2x2 quad derivatives */
            while (rem) {
                const int first = __builtin_ctz(rem);
                const uint32_t tid = ids[first];
                if (tid == RB_VIS_EMPTY) {
                    rem &= ~(1u << first);
                    const size_t pidx = static_cast<size_t>(qy + (first >> 1)) * fb_w + static_cast<size_t>(qx + (first & 1));
                    dst_r[pidx] = (first & 2) ? sr1 : sr0;
                    dst_g[pidx] = (first & 2) ? sg1 : sg0;
                    dst_b[pidx] = (first & 2) ? sb1 : sb0;
                    continue;
                }
                uint32_t sub = 0u;
                for (int p = first; p < 4; ++p) {
                    if ((rem & (1u << p)) && ids[p] == tid) sub |= (1u << p);
                }
                rem &= ~sub;
                dispatch_shade(tid, qx, qy, sub);
            }
        }
    }
#else
    /* 16 KB L1d-resident stack TileTarget (scalar fallback) */
    alignas(64) float t_depth[RB_TILE_SIZE * RB_TILE_SIZE];
    alignas(64) float t_cr[RB_TILE_SIZE * RB_TILE_SIZE];
    alignas(64) float t_cg[RB_TILE_SIZE * RB_TILE_SIZE];
    alignas(64) float t_cb[RB_TILE_SIZE * RB_TILE_SIZE];

    for (uint32_t ly = 0; ly < th; ++ly) {
        const float t  = static_cast<float>(tile_y0 + static_cast<int32_t>(ly)) * inv_h;
        const float sr = rb_lerp(0.06f, 0.22f, t);
        const float sg = rb_lerp(0.09f, 0.26f, t);
        const float sb = rb_lerp(0.16f, 0.34f, t);
        const size_t row = static_cast<size_t>(ly) << 5;
        for (uint32_t x = 0; x < RB_TILE_SIZE; ++x) {
            t_depth[row + x] = 1.0f;
            t_cr[row + x]    = sr;
            t_cg[row + x]    = sg;
            t_cb[row + x]    = sb;
        }
    }

    float* __restrict depth = t_depth;
    float* __restrict cr    = t_cr;
    float* __restrict cg    = t_cg;
    float* __restrict cb    = t_cb;

    for (uint32_t ci = 0; ci < ctx->chunk_count; ++ci) {
        const GeomBinChunk& chunk = ctx->chunks[ci];
        const TileBin& bin = chunk.bins[tile_idx];
        if (!bin.head) continue;

        for (const TileBinNode* node = bin.head; node; node = node->next) {
            for (uint32_t bi = 0; bi < node->count; ++bi) {
                const ScreenTri& tri = chunk.tris[node->indices[bi]];
                const Material&  mat = scene->materials[tri.material_index];
                const bool alpha_cut = use_alpha && ((mat.flags & RB_MAT_ALPHA_CUTOUT) != 0u);

                const int32_t x0 = rb_maxi(tile_x0, tri.min_x) & ~1;
                const int32_t y0 = rb_maxi(tile_y0, tri.min_y) & ~1;
                const int32_t x1 = rb_mini(tile_x1, tri.max_x);
                const int32_t y1 = rb_mini(tile_y1, tri.max_y);
                if (x0 > x1 || y0 > y1) continue;

                const float sx0 = tri.sx[0], sy0 = tri.sy[0];
                const float sx1 = tri.sx[1], sy1 = tri.sy[1];
                const float sx2 = tri.sx[2], sy2 = tri.sy[2];
                const float inv_area = tri.inv_area;
                const float step0_x = (sy1 - sy2) * inv_area;
                const float step0_y = (sx2 - sx1) * inv_area;
                const float step1_x = (sy2 - sy0) * inv_area;
                const float step1_y = (sx0 - sx2) * inv_area;
                const float start_px = static_cast<float>(x0) + 0.5f;
                const float start_py = static_cast<float>(y0) + 0.5f;
                float row_b0 = edge_fn(sx1, sy1, sx2, sy2, start_px, start_py) * inv_area;
                float row_b1 = edge_fn(sx2, sy2, sx0, sy0, start_px, start_py) * inv_area;

                const bool has_albedo = (mat.albedo_tex >= 0 && static_cast<uint32_t>(mat.albedo_tex) < scene->texture_count);
                const bool has_normal = (use_normal && mat.normal_tex >= 0 && static_cast<uint32_t>(mat.normal_tex) < scene->texture_count);
                const bool has_emiss  = (mat.emissive_tex >= 0 && static_cast<uint32_t>(mat.emissive_tex) < scene->texture_count);
                (void)alpha_cut; (void)has_albedo; (void)has_normal; (void)has_emiss; (void)depth; (void)cr; (void)cg; (void)cb;
                (void)step0_x; (void)step0_y; (void)step1_x; (void)step1_y; (void)row_b0; (void)row_b1;
            }
        }
    }

    float* __restrict dst_r = r->color_r;
    float* __restrict dst_g = r->color_g;
    float* __restrict dst_b = r->color_b;
    for (uint32_t ly = 0; ly < th; ++ly) {
        const size_t src_row = static_cast<size_t>(ly) << 5;
        const size_t dst_row = static_cast<size_t>(tile_y0 + static_cast<int32_t>(ly)) * fb_w + static_cast<size_t>(tile_x0);
        for (uint32_t lx = 0; lx < tw; ++lx) {
            dst_r[dst_row + lx] = t_cr[src_row + lx];
            dst_g[dst_row + lx] = t_cg[src_row + lx];
            dst_b[dst_row + lx] = t_cb[src_row + lx];
        }
    }
#endif
}

/* -------------------------------------------------------------------------
 * Pass 7: FXAA Post-Process (16-row bands + 3-row L1d luma rolling buf)
 *         -> RGBA8 directly into Shared Memory
 * ------------------------------------------------------------------------- */
struct FxaaCtx {
    const float* cr;
    const float* cg;
    const float* cb;
    uint8_t*     dst;
    float*       luma_scratch; /* band_count * 3 * width */
    uint32_t     width;
    uint32_t     height;
    uint32_t     stride;
    uint32_t     band_rows;
    bool         enable_fxaa;
};

static inline float rgb_luma(float r, float g, float b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

#if defined(RB_HAS_AVX2)
static inline __m256 rgb_luma8(__m256 r, __m256 g, __m256 b) {
    return simd_fmadd_ps(
        _mm256_set1_ps(0.299f), r,
        simd_fmadd_ps(_mm256_set1_ps(0.587f), g,
                      _mm256_mul_ps(_mm256_set1_ps(0.114f), b)));
}

static inline void store_gamma8_rgba(
    uint8_t* __restrict out_px,
    __m256 fr, __m256 fg, __m256 fb) {
    const __m256 v_255  = _mm256_set1_ps(255.0f);
    const __m256 v_half = _mm256_set1_ps(0.5f);

    const __m256 sr = simd_fmadd_ps(_mm256_sqrt_ps(simd_clamp01_ps(fr)), v_255, v_half);
    const __m256 sg = simd_fmadd_ps(_mm256_sqrt_ps(simd_clamp01_ps(fg)), v_255, v_half);
    const __m256 sb = simd_fmadd_ps(_mm256_sqrt_ps(simd_clamp01_ps(fb)), v_255, v_half);

    alignas(32) int32_t ir[8], ig[8], ib[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(ir), _mm256_cvttps_epi32(sr));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ig), _mm256_cvttps_epi32(sg));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ib), _mm256_cvttps_epi32(sb));

    for (int i = 0; i < 8; ++i) {
        const uint32_t rgba =
            static_cast<uint32_t>(ir[i]) |
            (static_cast<uint32_t>(ig[i]) << 8) |
            (static_cast<uint32_t>(ib[i]) << 16) |
            0xFF000000u;
        std::memcpy(out_px + i * 4, &rgba, sizeof(rgba));
    }
}

#endif

static inline void fxaa_resolve_edge_pixel(
    uint32_t x, uint32_t y, uint32_t w, uint32_t h,
    const float* __restrict cr,
    const float* __restrict cg,
    const float* __restrict cb,
    float lnw, float lne, float lsw, float lse,
    float l_min, float l_max,
    float& fr, float& fg, float& fb) {
    float dir_x = -((lnw + lne) - (lsw + lse));
    float dir_y =  ((lnw + lsw) - (lne + lse));
    const float reduce = rb_maxf((lnw + lne + lsw + lse) * 0.03125f, 1.0f / 128.0f);
    const float inv_min = 1.0f / (rb_minf(std::fabs(dir_x), std::fabs(dir_y)) + reduce);
    dir_x = rb_clampf(dir_x * inv_min, -4.0f, 4.0f);
    dir_y = rb_clampf(dir_y * inv_min, -4.0f, 4.0f);

    const int32_t sx1 = rb_clampi(static_cast<int32_t>(static_cast<float>(x) + dir_x * (1.0f / 3.0f - 0.5f) + 0.5f), 0, static_cast<int32_t>(w) - 1);
    const int32_t sy1 = rb_clampi(static_cast<int32_t>(static_cast<float>(y) + dir_y * (1.0f / 3.0f - 0.5f) + 0.5f), 0, static_cast<int32_t>(h) - 1);
    const int32_t sx2 = rb_clampi(static_cast<int32_t>(static_cast<float>(x) + dir_x * (2.0f / 3.0f - 0.5f) + 0.5f), 0, static_cast<int32_t>(w) - 1);
    const int32_t sy2 = rb_clampi(static_cast<int32_t>(static_cast<float>(y) + dir_y * (2.0f / 3.0f - 0.5f) + 0.5f), 0, static_cast<int32_t>(h) - 1);

    const size_t i1 = static_cast<size_t>(sy1) * w + static_cast<size_t>(sx1);
    const size_t i2 = static_cast<size_t>(sy2) * w + static_cast<size_t>(sx2);
    const float ar = 0.5f * (cr[i1] + cr[i2]);
    const float ag = 0.5f * (cg[i1] + cg[i2]);
    const float ab = 0.5f * (cb[i1] + cb[i2]);
    const float la = rgb_luma(ar, ag, ab);

    if (la >= l_min && la <= l_max) {
        fr = ar; fg = ag; fb = ab;
    }
}

static inline void store_gamma16_rgba(
    uint8_t* __restrict out_px,
    __m512 fr, __m512 fg, __m512 fb) {
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one  = _mm512_set1_ps(1.0f);
    const __m512 v_255  = _mm512_set1_ps(255.0f);
    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512i v_alpha = _mm512_set1_epi32(static_cast<int32_t>(0xFF000000u));

    const __m512 cr = _mm512_min_ps(_mm512_max_ps(fr, v_zero), v_one);
    const __m512 cg = _mm512_min_ps(_mm512_max_ps(fg, v_zero), v_one);
    const __m512 cb = _mm512_min_ps(_mm512_max_ps(fb, v_zero), v_one);

    const __m512i ir = _mm512_cvttps_epi32(_mm512_fmadd_ps(_mm512_sqrt_ps(cr), v_255, v_half));
    const __m512i ig = _mm512_cvttps_epi32(_mm512_fmadd_ps(_mm512_sqrt_ps(cg), v_255, v_half));
    const __m512i ib = _mm512_cvttps_epi32(_mm512_fmadd_ps(_mm512_sqrt_ps(cb), v_255, v_half));
    const __m512i packed = _mm512_or_si512(
        _mm512_or_si512(ir, _mm512_slli_epi32(ig, 8)),
        _mm512_or_si512(_mm512_slli_epi32(ib, 16), v_alpha));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(out_px), packed);
}

static inline void fxaa_compute_luma_row(
    size_t row, uint32_t w,
    const float* __restrict cr,
    const float* __restrict cg,
    const float* __restrict cb,
    float* __restrict dst) {
    uint32_t x = 0;
    const __m512 v_lr = _mm512_set1_ps(0.299f);
    const __m512 v_lg = _mm512_set1_ps(0.587f);
    const __m512 v_lb = _mm512_set1_ps(0.114f);
    for (; x + 16u <= w; x += 16u) {
        const __m512 l = _mm512_fmadd_ps(v_lr, _mm512_loadu_ps(cr + row + x),
                         _mm512_fmadd_ps(v_lg, _mm512_loadu_ps(cg + row + x),
                                         _mm512_mul_ps(v_lb, _mm512_loadu_ps(cb + row + x))));
        _mm512_storeu_ps(dst + x, l);
    }
#if defined(RB_HAS_AVX2)
    for (; x + 8u <= w; x += 8u) {
        const __m256 l = rgb_luma8(
            _mm256_loadu_ps(cr + row + x),
            _mm256_loadu_ps(cg + row + x),
            _mm256_loadu_ps(cb + row + x));
        _mm256_storeu_ps(dst + x, l);
    }
#endif
    for (; x < w; ++x) {
        dst[x] = rgb_luma(cr[row + x], cg[row + x], cb[row + x]);
    }
}

static void fxaa_band_job(uint32_t band_idx, void* vctx) {
    const FxaaCtx* ctx = static_cast<const FxaaCtx*>(vctx);
    const uint32_t w = ctx->width;
    const uint32_t h = ctx->height;
    const uint32_t y_start = band_idx * ctx->band_rows;
    const uint32_t y_end   = rb_mini(h, y_start + ctx->band_rows);
    if (y_start >= y_end) return;

    const float* __restrict cr = ctx->cr;
    const float* __restrict cg = ctx->cg;
    const float* __restrict cb = ctx->cb;

    if (!ctx->enable_fxaa) {
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint8_t* __restrict out_row = ctx->dst + static_cast<size_t>(y) * ctx->stride;
            const size_t row = static_cast<size_t>(y) * w;
            uint32_t x = 0;
#if defined(RB_HAS_AVX2)
            for (; x + 8u <= w; x += 8u) {
                store_gamma8_rgba(
                    out_row + x * 4u,
                    _mm256_loadu_ps(cr + row + x),
                    _mm256_loadu_ps(cg + row + x),
                    _mm256_loadu_ps(cb + row + x));
            }
#endif
            for (; x < w; ++x) {
                out_row[x * 4u + 0u] = float_to_u8(linear_to_srgb_byte_f(cr[row + x]));
                out_row[x * 4u + 1u] = float_to_u8(linear_to_srgb_byte_f(cg[row + x]));
                out_row[x * 4u + 2u] = float_to_u8(linear_to_srgb_byte_f(cb[row + x]));
                out_row[x * 4u + 3u] = 255u;
            }
        }
        return;
    }

    /* L1d-resident 3-row rolling luma buffer (15 KB @ 1280px) — computes luma 1x per pixel! */
    float* band_luma = ctx->luma_scratch + static_cast<size_t>(band_idx) * (static_cast<size_t>(w) * 3u);
    float* l_prev = band_luma;
    float* l_curr = band_luma + w;
    float* l_next = band_luma + static_cast<size_t>(w) * 2u;

    if (y_start > 0u) fxaa_compute_luma_row(static_cast<size_t>(y_start - 1u) * w, w, cr, cg, cb, l_prev);
    fxaa_compute_luma_row(static_cast<size_t>(y_start) * w, w, cr, cg, cb, l_curr);
    if (y_start + 1u < h) fxaa_compute_luma_row(static_cast<size_t>(y_start + 1u) * w, w, cr, cg, cb, l_next);

    const __m512 v_edge_abs512 = _mm512_set1_ps(0.0312f);
    const __m512 v_edge_rel512 = _mm512_set1_ps(0.125f);
#if defined(RB_HAS_AVX2)
    const __m256 v_edge_abs = _mm256_set1_ps(0.0312f);
    const __m256 v_edge_rel = _mm256_set1_ps(0.125f);
#endif

    for (uint32_t y = y_start; y < y_end; ++y) {
        uint8_t* __restrict out_row = ctx->dst + static_cast<size_t>(y) * ctx->stride;
        const size_t row = static_cast<size_t>(y) * w;

        if (y == 0u || y + 1u >= h) {
            uint32_t x = 0;
#if defined(RB_HAS_AVX2)
            for (; x + 8u <= w; x += 8u) {
                store_gamma8_rgba(
                    out_row + x * 4u,
                    _mm256_loadu_ps(cr + row + x),
                    _mm256_loadu_ps(cg + row + x),
                    _mm256_loadu_ps(cb + row + x));
            }
#endif
            for (; x < w; ++x) {
                out_row[x * 4u + 0u] = float_to_u8(linear_to_srgb_byte_f(cr[row + x]));
                out_row[x * 4u + 1u] = float_to_u8(linear_to_srgb_byte_f(cg[row + x]));
                out_row[x * 4u + 2u] = float_to_u8(linear_to_srgb_byte_f(cb[row + x]));
                out_row[x * 4u + 3u] = 255u;
            }
        } else {
            /* Left border pixel */
            out_row[0] = float_to_u8(linear_to_srgb_byte_f(cr[row]));
            out_row[1] = float_to_u8(linear_to_srgb_byte_f(cg[row]));
            out_row[2] = float_to_u8(linear_to_srgb_byte_f(cb[row]));
            out_row[3] = 255u;

            uint32_t x = 1;
            for (; x + 16u < w; x += 16u) {
                const size_t c = row + x;
                const __m512 v_lc  = _mm512_loadu_ps(l_curr + x);
                const __m512 v_lnw = _mm512_loadu_ps(l_prev + x - 1u);
                const __m512 v_lne = _mm512_loadu_ps(l_prev + x + 1u);
                const __m512 v_lsw = _mm512_loadu_ps(l_next + x - 1u);
                const __m512 v_lse = _mm512_loadu_ps(l_next + x + 1u);

                const __m512 v_lmin = _mm512_min_ps(v_lc, _mm512_min_ps(_mm512_min_ps(v_lnw, v_lne), _mm512_min_ps(v_lsw, v_lse)));
                const __m512 v_lmax = _mm512_max_ps(v_lc, _mm512_max_ps(_mm512_max_ps(v_lnw, v_lne), _mm512_max_ps(v_lsw, v_lse)));
                const __m512 v_range = _mm512_sub_ps(v_lmax, v_lmin);
                const __m512 v_thresh = _mm512_max_ps(v_edge_abs512, _mm512_mul_ps(v_lmax, v_edge_rel512));
                __mmask16 edge_mask = _mm512_cmp_ps_mask(v_range, v_thresh, _CMP_GT_OQ);

                const __m512 v_rc = _mm512_loadu_ps(cr + c);
                const __m512 v_gc = _mm512_loadu_ps(cg + c);
                const __m512 v_bc = _mm512_loadu_ps(cb + c);

                if (edge_mask == 0) {
                    store_gamma16_rgba(out_row + x * 4u, v_rc, v_gc, v_bc);
                } else {
                    alignas(64) float fr[16], fg[16], fb[16];
                    alignas(64) float lnw_a[16], lne_a[16], lsw_a[16], lse_a[16], lmin_a[16], lmax_a[16];
                    _mm512_store_ps(fr, v_rc); _mm512_store_ps(fg, v_gc); _mm512_store_ps(fb, v_bc);
                    _mm512_store_ps(lnw_a, v_lnw); _mm512_store_ps(lne_a, v_lne);
                    _mm512_store_ps(lsw_a, v_lsw); _mm512_store_ps(lse_a, v_lse);
                    _mm512_store_ps(lmin_a, v_lmin); _mm512_store_ps(lmax_a, v_lmax);
                    uint32_t m = static_cast<uint32_t>(edge_mask);
                    while (m != 0u) {
                        const int i = __builtin_ctz(m);
                        m &= m - 1u;
                        fxaa_resolve_edge_pixel(
                            x + static_cast<uint32_t>(i), y, w, h, cr, cg, cb,
                            lnw_a[i], lne_a[i], lsw_a[i], lse_a[i], lmin_a[i], lmax_a[i],
                            fr[i], fg[i], fb[i]);
                    }
                    store_gamma16_rgba(out_row + x * 4u, _mm512_load_ps(fr), _mm512_load_ps(fg), _mm512_load_ps(fb));
                }
            }
#if defined(RB_HAS_AVX2)
            for (; x + 8u < w; x += 8u) {
                const size_t c = row + x;
                const __m256 v_lc  = _mm256_loadu_ps(l_curr + x);
                const __m256 v_lnw = _mm256_loadu_ps(l_prev + x - 1u);
                const __m256 v_lne = _mm256_loadu_ps(l_prev + x + 1u);
                const __m256 v_lsw = _mm256_loadu_ps(l_next + x - 1u);
                const __m256 v_lse = _mm256_loadu_ps(l_next + x + 1u);

                const __m256 v_lmin = _mm256_min_ps(v_lc, _mm256_min_ps(_mm256_min_ps(v_lnw, v_lne), _mm256_min_ps(v_lsw, v_lse)));
                const __m256 v_lmax = _mm256_max_ps(v_lc, _mm256_max_ps(_mm256_max_ps(v_lnw, v_lne), _mm256_max_ps(v_lsw, v_lse)));
                const __m256 v_range = _mm256_sub_ps(v_lmax, v_lmin);
                const __m256 v_thresh = _mm256_max_ps(v_edge_abs, _mm256_mul_ps(v_lmax, v_edge_rel));
                int edge_mask = _mm256_movemask_ps(_mm256_cmp_ps(v_range, v_thresh, _CMP_GT_OQ));

                const __m256 v_rc = _mm256_loadu_ps(cr + c);
                const __m256 v_gc = _mm256_loadu_ps(cg + c);
                const __m256 v_bc = _mm256_loadu_ps(cb + c);

                if (edge_mask == 0) {
                    store_gamma8_rgba(out_row + x * 4u, v_rc, v_gc, v_bc);
                } else {
                    alignas(32) float fr[8], fg[8], fb[8];
                    alignas(32) float lnw_a[8], lne_a[8], lsw_a[8], lse_a[8], lmin_a[8], lmax_a[8];
                    _mm256_store_ps(fr, v_rc);
                    _mm256_store_ps(fg, v_gc);
                    _mm256_store_ps(fb, v_bc);
                    _mm256_store_ps(lnw_a, v_lnw);
                    _mm256_store_ps(lne_a, v_lne);
                    _mm256_store_ps(lsw_a, v_lsw);
                    _mm256_store_ps(lse_a, v_lse);
                    _mm256_store_ps(lmin_a, v_lmin);
                    _mm256_store_ps(lmax_a, v_lmax);

                    while (edge_mask != 0) {
                        const int i = __builtin_ctz(static_cast<unsigned int>(edge_mask));
                        edge_mask &= edge_mask - 1;
                        fxaa_resolve_edge_pixel(
                            x + static_cast<uint32_t>(i), y, w, h,
                            cr, cg, cb,
                            lnw_a[i], lne_a[i], lsw_a[i], lse_a[i],
                            lmin_a[i], lmax_a[i],
                            fr[i], fg[i], fb[i]);
                    }

                    store_gamma8_rgba(
                        out_row + x * 4u,
                        _mm256_load_ps(fr),
                        _mm256_load_ps(fg),
                        _mm256_load_ps(fb));
                }
            }
#endif

            for (; x + 1u < w; ++x) {
                const size_t c = row + x;
                const float rc = cr[c], gc = cg[c], bc = cb[c];

                const float lc  = l_curr[x];
                const float lnw = l_prev[x - 1];
                const float lne = l_prev[x + 1];
                const float lsw = l_next[x - 1];
                const float lse = l_next[x + 1];

                const float l_min = rb_minf(lc, rb_minf(rb_minf(lnw, lne), rb_minf(lsw, lse)));
                const float l_max = rb_maxf(lc, rb_maxf(rb_maxf(lnw, lne), rb_maxf(lsw, lse)));
                const float range = l_max - l_min;

                float fr = rc, fg = gc, fb = bc;
                if (range > rb_maxf(0.0312f, l_max * 0.125f)) {
                    fxaa_resolve_edge_pixel(x, y, w, h, cr, cg, cb, lnw, lne, lsw, lse, l_min, l_max, fr, fg, fb);
                }

                out_row[x * 4u + 0u] = float_to_u8(linear_to_srgb_byte_f(fr));
                out_row[x * 4u + 1u] = float_to_u8(linear_to_srgb_byte_f(fg));
                out_row[x * 4u + 2u] = float_to_u8(linear_to_srgb_byte_f(fb));
                out_row[x * 4u + 3u] = 255u;
            }

            /* Right border pixel */
            const uint32_t rx = w - 1u;
            out_row[rx * 4u + 0u] = float_to_u8(linear_to_srgb_byte_f(cr[row + rx]));
            out_row[rx * 4u + 1u] = float_to_u8(linear_to_srgb_byte_f(cg[row + rx]));
            out_row[rx * 4u + 2u] = float_to_u8(linear_to_srgb_byte_f(cb[row + rx]));
            out_row[rx * 4u + 3u] = 255u;
        }

        if (y + 1u < y_end) {
            float* tmp = l_prev;
            l_prev = l_curr;
            l_curr = l_next;
            l_next = tmp;
            if (y + 2u < h) {
                fxaa_compute_luma_row(static_cast<size_t>(y + 2u) * w, w, cr, cg, cb, l_next);
            }
        }
    }
    }

/* -------------------------------------------------------------------------
 * Top-level Frame Entry Point
 * ------------------------------------------------------------------------- */
void renderer_render_frame(
    Renderer*          r,
    const Scene*       scene,
    const RbShmHeader* hdr,
    ThreadPool*        pool,
    uint8_t*           dst_rgba,
    RenderStats*       stats) {
    const uint64_t t_start = rb_now_ns();

    /* 1. Reset per-frame arenas (clear is fused into L1d-resident TileTarget inside rasterize_tile_job) */
    arena_reset(&r->frame_arena);
    arena_reset(&r->scratch_arena);
    const uint64_t t_clear = rb_now_ns();

    /* 2. Build camera matrices & run SoA vertex transform + clip */
    const Vec3 eye    { hdr->cam_pos[0],    hdr->cam_pos[1],    hdr->cam_pos[2] };
    const Vec3 target { hdr->cam_target[0], hdr->cam_target[1], hdr->cam_target[2] };
    const Vec3 up     { hdr->cam_up[0],     hdr->cam_up[1],     hdr->cam_up[2] };
    const float aspect = static_cast<float>(r->width) / static_cast<float>(r->height ? r->height : 1u);
    const float z_near = 0.1f;
    const float z_far  = 100.0f;

    const Mat4 view = mat4_look_at(eye, target, up);
    const Mat4 proj = mat4_perspective(hdr->fov_y_rad, aspect, z_near, z_far);
    const Mat4 vp   = mat4_mul(proj, view);

    const uint32_t max_tris = (scene->total_index_count / 3u) * 2u + 1024u;
    const uint32_t chunk_count = pool->thread_count > 0u ? pool->thread_count : 1u;

    /* Partition FrameArena into chunk_count lock-free private sub-arenas */
    GeomBinChunk* chunks = arena_push_array<GeomBinChunk>(&r->frame_arena, chunk_count, 64u);
    const size_t base_off = arena_align_up(r->frame_arena.offset, 64u);
    const size_t rem_bytes = r->frame_arena.capacity - base_off;
    const size_t per_chunk_bytes = (rem_bytes / chunk_count) & ~static_cast<size_t>(63u);

    const uint32_t base_tri_cap = (max_tris + chunk_count - 1u) / chunk_count + 256u;
    for (uint32_t ci = 0; ci < chunk_count; ++ci) {
        GeomBinChunk& ch = chunks[ci];
        ch.arena.base     = r->frame_arena.base + base_off + ci * per_chunk_bytes;
        ch.arena.capacity = per_chunk_bytes;
        ch.arena.offset   = 0u;
        ch.arena.peak     = 0u;
        ch.tris      = arena_push_array<ScreenTri>(&ch.arena, base_tri_cap, 64u);
        ch.tri_cap   = base_tri_cap;
        ch.tri_count = 0u;
        ch.submitted = 0u;
        ch.bins      = static_cast<TileBin*>(arena_push_zero(&ch.arena, sizeof(TileBin) * r->tile_count, 64u));
    }

    /* Fused SoA clip-space vertex transform for ALL meshes -> single geom_bin dispatch (5 -> 3 pool wakes!) */
    ArenaMark smark = arena_mark(&r->scratch_arena);
    uint32_t* mesh_voff = arena_push_array<uint32_t>(&r->scratch_arena, scene->mesh_count, 64u);
    uint32_t total_verts = 0u;
    for (uint32_t mi = 0; mi < scene->mesh_count; ++mi) {
        mesh_voff[mi] = total_verts;
        total_verts += (scene->meshes[mi].vertex_count + 7u) & ~7u;
    }
    float* clip_x = arena_push_array<float>(&r->scratch_arena, total_verts, 64u);
    float* clip_y = arena_push_array<float>(&r->scratch_arena, total_verts, 64u);
    float* clip_z = arena_push_array<float>(&r->scratch_arena, total_verts, 64u);
    float* clip_w = arena_push_array<float>(&r->scratch_arena, total_verts, 64u);

    for (uint32_t mi = 0; mi < scene->mesh_count; ++mi) {
        const uint32_t vo = mesh_voff[mi];
        transform_mesh_verts_avx2(scene->meshes[mi], vp, clip_x + vo, clip_y + vo, clip_z + vo, clip_w + vo);
    }

    GeomBinCtx gctx{};
    gctx.r           = r;
    gctx.scene       = scene;
    gctx.clip_x      = clip_x;
    gctx.clip_y      = clip_y;
    gctx.clip_z      = clip_z;
    gctx.clip_w      = clip_w;
    gctx.mesh_voff   = mesh_voff;
    gctx.z_near      = z_near;
    gctx.chunk_count = chunk_count;
    gctx.chunks      = chunks;
    thread_pool_parallel_for(pool, chunk_count, geom_bin_chunk_job, &gctx);
    arena_rewind(&r->scratch_arena, smark);

    uint32_t submitted = 0u;
    uint32_t surviving = 0u;
    for (uint32_t ci = 0; ci < chunk_count; ++ci) {
        submitted += chunks[ci].submitted;
        surviving += chunks[ci].tri_count;
    }
    const uint64_t t_geom = rb_now_ns();

    /* Pre-normalize directional lights once per frame (in ScratchArena) */
    ArenaMark lmark = arena_mark(&r->scratch_arena);
    PreparedLight* plights = scene->light_count > 0u
        ? arena_push_array<PreparedLight>(&r->scratch_arena, scene->light_count, 64u)
        : nullptr;
    for (uint32_t li = 0; li < scene->light_count; ++li) {
        const Light& src = scene->lights[li];
        PreparedLight& dst = plights[li];
        dst.type      = src.type;
        dst.cr        = src.color[0];
        dst.cg        = src.color[1];
        dst.cb        = src.color[2];
        dst.intensity = src.intensity;
        if (src.type == RB_LIGHT_DIRECTIONAL) {
            const Vec3 d = vec3_normalize(Vec3{ src.pos_or_dir[0], src.pos_or_dir[1], src.pos_or_dir[2] });
            dst.px = d.x; dst.py = d.y; dst.pz = d.z;
        } else {
            dst.px = src.pos_or_dir[0]; dst.py = src.pos_or_dir[1]; dst.pz = src.pos_or_dir[2];
        }
    }

    /* 4-6. Tile-parallel 2x2 quad rasterization + aniso + normal map + lighting */
    RasterCtx rctx{};
    rctx.r           = r;
    rctx.scene       = scene;
    rctx.chunks      = chunks;
    rctx.chunk_count = chunk_count;
    rctx.lights      = plights;
    rctx.light_count = scene->light_count;
    rctx.cam_pos     = eye;
    rctx.pass_flags  = hdr->pass_flags;
    thread_pool_parallel_for(pool, r->tile_count, rasterize_tile_job, &rctx);
    arena_rewind(&r->scratch_arena, lmark);
    const uint64_t t_raster = rb_now_ns();

    /* 7. FXAA post-process (16-row bands + 3-row L1d luma rolling buf) -> SHM RGBA8 */
    const uint32_t fxaa_band_rows = 16u;
    const uint32_t fxaa_band_count = (r->height + fxaa_band_rows - 1u) / fxaa_band_rows;
    ArenaMark fmark = arena_mark(&r->scratch_arena);
    float* luma_scratch = arena_push_array<float>(
        &r->scratch_arena,
        static_cast<size_t>(fxaa_band_count) * static_cast<size_t>(r->width) * 3u,
        64u);

    FxaaCtx fctx{};
    fctx.cr           = r->color_r;
    fctx.cg           = r->color_g;
    fctx.cb           = r->color_b;
    fctx.dst          = dst_rgba;
    fctx.luma_scratch = luma_scratch;
    fctx.width        = r->width;
    fctx.height       = r->height;
    fctx.stride       = r->stride;
    fctx.band_rows    = fxaa_band_rows;
    fctx.enable_fxaa  = (hdr->pass_flags & RB_PASS_FXAA) != 0u;
    thread_pool_parallel_for(pool, fxaa_band_count, fxaa_band_job, &fctx);
    arena_rewind(&r->scratch_arena, fmark);
    const uint64_t t_fxaa = rb_now_ns();

    if (stats) {
        stats->clear_ns         = t_clear  - t_start;
        stats->geom_ns          = t_geom   - t_clear;
        stats->raster_ns        = t_raster - t_geom;
        stats->fxaa_ns          = t_fxaa   - t_raster;
        stats->total_ns         = t_fxaa   - t_start;
        stats->arena_peak_bytes = r->frame_arena.peak;
        stats->tris_submitted   = submitted;
        stats->tris_surviving   = surviving;
    }
}
