/*
 * RenderBenchmark — LuaJIT native IPC, scene I/O, and pthread pool shim.
 *
 * Strictly zero rendering logic here. Provides only what pure LuaJIT lacks:
 *   1. POSIX shared memory (shm_open / mmap / munmap) + header read/write
 *   2. Raw pipe FD blocking read/write for RbCmd / RbAck
 *   3. Monotonic nanosecond clock (clock_gettime(CLOCK_MONOTONIC))
 *   4. Safe bounds-checked .rbscene binary loading into Lua tables
 *   5. Persistent pthread pool running isolated lua_State workers + safe
 *      bounds-checked bulk load/store of shared render bands/tiles.
 *
 * All multi-byte values are little-endian (matching protocol/rb_protocol.h).
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <lua.h>
#include <lauxlib.h>
#include <lualib.h>

#include "../../../protocol/rb_protocol.h"

/* -------------------------------------------------------------------------
 * Helpers: monotonic clock & exact pipe I/O
 * ------------------------------------------------------------------------- */
static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int read_all(int fd, void* dst, size_t n) {
    uint8_t* p = (uint8_t*)dst;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r > 0) got += (size_t)r;
        else if (r < 0 && errno == EINTR) continue;
        else return 0;
    }
    return 1;
}

static int write_all(int fd, const void* src, size_t n) {
    const uint8_t* p = (const uint8_t*)src;
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = write(fd, p + sent, n - sent);
        if (r > 0) sent += (size_t)r;
        else if (r < 0 && errno == EINTR) continue;
        else return 0;
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * Shared memory context (singleton per worker process)
 * ------------------------------------------------------------------------- */
typedef struct ShmCtx {
    int shm_fd;
    size_t total_size;
    uint8_t* base;
    RbShmHeader* header;
    uint32_t* fb[2];
    uint32_t width;
    uint32_t height;
    uint32_t stride_px;
    int opened;
} ShmCtx;

static ShmCtx g_shm = { .shm_fd = -1, .opened = 0 };

#define RB_TRI_FLOAT_COUNT 47

typedef struct GeomChunk {
    int tri_count;
    int tri_cap;
    int bin_count;
    int bin_cap;
    int tile_count;
    int* bin_head;
    int* bin_tri;
    int* bin_next;
    int* mat_idx1;
    int* min_x;
    int* max_x;
    int* min_y;
    int* max_y;
    float* fdata[RB_TRI_FLOAT_COUNT];
} GeomChunk;

/* -------------------------------------------------------------------------
 * Shared cross-thread linear color buffer (for MT FXAA) & tile job state
 * ------------------------------------------------------------------------- */
typedef struct PoolCtx {
    int num_threads;        /* total requested threads (>= 1) */
    int num_helpers;        /* pthread helpers spawned (num_threads - 1) */
    int started;
    uint32_t width;
    uint32_t height;
    uint32_t stride_px;
    uint32_t tile_count;

    float* color_r;
    float* color_g;
    float* color_b;
    size_t px_count;

    GeomChunk* chunks;      /* num_threads lock-free geom chunks */

    /* Per-frame broadcast parameters */
    uint32_t job_kind;      /* 1 = geom_chunks, 2 = raster_tiles, 3 = fxaa_bands */
    uint32_t pass_flags;
    uint32_t write_buf_idx;
    uint32_t job_total;
    float fov_y_rad;
    float cam_pos[3];
    float cam_target[3];
    float cam_up[3];

    /* Persistent pool synchronization */
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    uint64_t generation;
    int helpers_done;
    int quit;
    _Atomic uint32_t next_item;

    pthread_t* threads;
    char worker_script[1024];
    char scene_path[1024];
    int* thread_ids;
} PoolCtx;

static PoolCtx g_pool;

/* -------------------------------------------------------------------------
 * Lua API: clock, ncpu, SHM open/close, pipe cmd/ack
 * ------------------------------------------------------------------------- */
static int l_now_ns(lua_State* L) {
    lua_pushnumber(L, (lua_Number)now_ns());
    return 1;
}

static int l_num_cpus(lua_State* L) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    lua_pushinteger(L, n > 0 ? (lua_Integer)n : 1);
    return 1;
}

static int l_shm_open(lua_State* L) {
    const char* name = luaL_checkstring(L, 1);
    int fd = shm_open(name, O_RDWR, 0);
    if (fd < 0) return luaL_error(L, "shm_open('%s') failed: %s", name, strerror(errno));

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(RbShmHeader)) {
        close(fd);
        return luaL_error(L, "shm fstat failed");
    }

    size_t total = (size_t)st.st_size;
    void* mem = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        close(fd);
        return luaL_error(L, "shm mmap failed: %s", strerror(errno));
    }

    RbShmHeader* hdr = (RbShmHeader*)mem;
    if (hdr->magic != RB_SHM_MAGIC || hdr->version != RB_SHM_VERSION) {
        munmap(mem, total);
        close(fd);
        return luaL_error(L, "invalid SHM header magic/version");
    }

    g_shm.shm_fd = fd;
    g_shm.total_size = total;
    g_shm.base = (uint8_t*)mem;
    g_shm.header = hdr;
    g_shm.width = hdr->width;
    g_shm.height = hdr->height;
    g_shm.stride_px = hdr->stride / 4u;
    g_shm.fb[0] = (uint32_t*)(g_shm.base + hdr->fb0_offset);
    g_shm.fb[1] = (uint32_t*)(g_shm.base + hdr->fb1_offset);
    g_shm.opened = 1;

    hdr->worker_pid = (uint32_t)getpid();

    lua_pushinteger(L, (lua_Integer)g_shm.width);
    lua_pushinteger(L, (lua_Integer)g_shm.height);
    lua_pushinteger(L, (lua_Integer)g_shm.stride_px);
    return 3;
}

static int l_shm_close(lua_State* L) {
    (void)L;
    if (g_shm.opened) {
        munmap(g_shm.base, g_shm.total_size);
        close(g_shm.shm_fd);
        g_shm.opened = 0;
        g_shm.shm_fd = -1;
        g_shm.base = NULL;
    }
    return 0;
}

static int l_read_cmd(lua_State* L) {
    int cmd_fd = (int)luaL_checkinteger(L, 1);
    RbCmd cmd;
    if (!read_all(cmd_fd, &cmd, sizeof(cmd))) {
        lua_pushnil(L);
        return 1;
    }
    if (!g_shm.opened) return luaL_error(L, "SHM not opened");
    RbShmHeader* h = g_shm.header;

    lua_pushinteger(L, (lua_Integer)cmd.type);
    lua_pushinteger(L, (lua_Integer)(cmd.write_buf_idx & 1u));
    lua_pushnumber(L, (lua_Number)cmd.frame_index);
    lua_pushinteger(L, (lua_Integer)h->pass_flags);
    lua_pushnumber(L, (lua_Number)h->fov_y_rad);
    lua_pushnumber(L, (lua_Number)h->cam_pos[0]);
    lua_pushnumber(L, (lua_Number)h->cam_pos[1]);
    lua_pushnumber(L, (lua_Number)h->cam_pos[2]);
    lua_pushnumber(L, (lua_Number)h->cam_target[0]);
    lua_pushnumber(L, (lua_Number)h->cam_target[1]);
    lua_pushnumber(L, (lua_Number)h->cam_target[2]);
    lua_pushnumber(L, (lua_Number)h->cam_up[0]);
    lua_pushnumber(L, (lua_Number)h->cam_up[1]);
    lua_pushnumber(L, (lua_Number)h->cam_up[2]);
    return 14;
}

static int l_write_ack(lua_State* L) {
    int ack_fd = (int)luaL_checkinteger(L, 1);
    RbAck ack;
    memset(&ack, 0, sizeof(ack));
    ack.type = RB_ACK_DONE;
    ack.write_buf_idx = (uint32_t)luaL_checkinteger(L, 2) & 1u;
    ack.frame_index = (uint64_t)luaL_checknumber(L, 3);
    ack.total_ns = (uint64_t)luaL_checknumber(L, 4);
    ack.clear_ns = (uint64_t)luaL_checknumber(L, 5);
    ack.geom_ns = (uint64_t)luaL_checknumber(L, 6);
    ack.raster_ns = (uint64_t)luaL_checknumber(L, 7);
    ack.fxaa_ns = (uint64_t)luaL_checknumber(L, 8);
    ack.arena_peak_bytes = (uint64_t)luaL_checknumber(L, 9);

    if (g_shm.opened) {
        g_shm.header->worker_render_ns = ack.total_ns;
        g_shm.header->worker_arena_peak_bytes = ack.arena_peak_bytes;
    }

    int ok = write_all(ack_fd, &ack, sizeof(ack));
    lua_pushboolean(L, ok);
    return 1;
}

/* -------------------------------------------------------------------------
 * Safe bulk SHM & shared linear color buffer helpers (bounds-checked!)
 * ------------------------------------------------------------------------- */
static int l_store_fb_band(lua_State* L) {
    if (!g_shm.opened) return luaL_error(L, "SHM not opened");
    int buf_idx = (int)luaL_checkinteger(L, 1) & 1;
    int y0 = (int)luaL_checkinteger(L, 2);
    int y1 = (int)luaL_checkinteger(L, 3);
    luaL_checktype(L, 4, LUA_TTABLE);

    if (y0 < 0 || y1 > (int)g_shm.height || y0 > y1) {
        return luaL_error(L, "store_fb_band row range out of bounds: [%d, %d)", y0, y1);
    }

    uint32_t w = g_shm.width;
    uint32_t stride_px = g_shm.stride_px;
    uint32_t* fb = g_shm.fb[buf_idx];
    int idx = 1;
    for (int y = y0; y < y1; ++y) {
        uint32_t* row = fb + (size_t)y * stride_px;
        for (uint32_t x = 0; x < w; ++x) {
            lua_rawgeti(L, 4, idx++);
            row[x] = (uint32_t)(int32_t)lua_tonumber(L, -1);
            lua_pop(L, 1);
        }
    }
    return 0;
}

static int l_store_color_tile(lua_State* L) {
    int x0 = (int)luaL_checkinteger(L, 1);
    int y0 = (int)luaL_checkinteger(L, 2);
    int tw = (int)luaL_checkinteger(L, 3);
    int th = (int)luaL_checkinteger(L, 4);
    luaL_checktype(L, 5, LUA_TTABLE);
    luaL_checktype(L, 6, LUA_TTABLE);
    luaL_checktype(L, 7, LUA_TTABLE);

    if (!g_pool.color_r) return luaL_error(L, "pool color buffer not initialized");
    if (x0 < 0 || y0 < 0 || x0 + tw > (int)g_pool.width || y0 + th > (int)g_pool.height) {
        return luaL_error(L, "store_color_tile out of bounds");
    }

    uint32_t w = g_pool.width;
    int idx = 1;
    for (int ty = 0; ty < th; ++ty) {
        size_t row = (size_t)(y0 + ty) * w + (size_t)x0;
        for (int tx = 0; tx < tw; ++tx) {
            lua_rawgeti(L, 5, idx);
            g_pool.color_r[row + tx] = (float)lua_tonumber(L, -1);
            lua_rawgeti(L, 6, idx);
            g_pool.color_g[row + tx] = (float)lua_tonumber(L, -1);
            lua_rawgeti(L, 7, idx);
            g_pool.color_b[row + tx] = (float)lua_tonumber(L, -1);
            lua_pop(L, 3);
            idx++;
        }
    }
    return 0;
}

static int l_load_color_band(lua_State* L) {
    int y0 = (int)luaL_checkinteger(L, 1);
    int y1 = (int)luaL_checkinteger(L, 2);
    luaL_checktype(L, 3, LUA_TTABLE);
    luaL_checktype(L, 4, LUA_TTABLE);
    luaL_checktype(L, 5, LUA_TTABLE);

    if (!g_pool.color_r) return luaL_error(L, "pool color buffer not initialized");
    if (y0 < 0 || y1 > (int)g_pool.height || y0 > y1) {
        return luaL_error(L, "load_color_band out of bounds");
    }

    uint32_t w = g_pool.width;
    int idx = 1;
    for (int y = y0; y < y1; ++y) {
        size_t row = (size_t)y * w;
        for (uint32_t x = 0; x < w; ++x) {
            lua_pushnumber(L, (lua_Number)g_pool.color_r[row + x]);
            lua_rawseti(L, 3, idx);
            lua_pushnumber(L, (lua_Number)g_pool.color_g[row + x]);
            lua_rawseti(L, 4, idx);
            lua_pushnumber(L, (lua_Number)g_pool.color_b[row + x]);
            lua_rawseti(L, 5, idx);
            idx++;
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Safe .rbscene loader -> pure Lua tables (1-based dense arrays!)
 * ------------------------------------------------------------------------- */
static void push_f32_array(lua_State* L, const uint8_t* base, uint64_t off, uint32_t count) {
    const float* p = (const float*)(base + off);
    lua_createtable(L, (int)count, 0);
    for (uint32_t i = 0; i < count; ++i) {
        lua_pushnumber(L, (lua_Number)p[i]);
        lua_rawseti(L, -2, (int)i + 1);
    }
}

static void push_u32_array(lua_State* L, const uint8_t* base, uint64_t off, uint32_t count) {
    const uint32_t* p = (const uint32_t*)(base + off);
    lua_createtable(L, (int)count, 0);
    for (uint32_t i = 0; i < count; ++i) {
        lua_pushinteger(L, (lua_Integer)p[i]);
        lua_rawseti(L, -2, (int)i + 1);
    }
}

static int l_load_scene(lua_State* L) {
    const char* path = luaL_checkstring(L, 1);
    FILE* f = fopen(path, "rb");
    if (!f) return luaL_error(L, "cannot open scene '%s'", path);

    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < (long)sizeof(RbSceneHeader)) {
        fclose(f);
        return luaL_error(L, "scene file too small: '%s'", path);
    }

    uint8_t* blob = (uint8_t*)malloc((size_t)sz);
    if (!blob) {
        fclose(f);
        return luaL_error(L, "OOM reading scene '%s'", path);
    }
    if (fread(blob, 1, (size_t)sz, f) != (size_t)sz) {
        free(blob);
        fclose(f);
        return luaL_error(L, "short read on scene '%s'", path);
    }
    fclose(f);

    const RbSceneHeader* hdr = (const RbSceneHeader*)blob;
    if (hdr->magic != RB_SCENE_MAGIC || hdr->version != RB_SCENE_VERSION) {
        free(blob);
        return luaL_error(L, "invalid .rbscene magic/version");
    }

    lua_createtable(L, 0, 8);
    lua_pushinteger(L, (lua_Integer)hdr->mesh_count); lua_setfield(L, -2, "mesh_count");
    lua_pushinteger(L, (lua_Integer)hdr->material_count); lua_setfield(L, -2, "material_count");
    lua_pushinteger(L, (lua_Integer)hdr->texture_count); lua_setfield(L, -2, "texture_count");
    lua_pushinteger(L, (lua_Integer)hdr->light_count); lua_setfield(L, -2, "light_count");
    lua_pushnumber(L, (lua_Number)hdr->file_size); lua_setfield(L, -2, "file_size");

    /* Meshes (1-based) */
    uint32_t total_verts = 0;
    uint32_t total_indices = 0;
    const RbSceneMesh* meshes = (const RbSceneMesh*)(blob + hdr->meshes_offset);
    lua_createtable(L, (int)hdr->mesh_count, 0);
    for (uint32_t i = 0; i < hdr->mesh_count; ++i) {
        const RbSceneMesh* m = &meshes[i];
        total_verts += m->vertex_count;
        total_indices += m->index_count;

        lua_createtable(L, 0, 16);
        lua_pushinteger(L, (lua_Integer)m->vertex_count); lua_setfield(L, -2, "vertex_count");
        lua_pushinteger(L, (lua_Integer)m->index_count); lua_setfield(L, -2, "index_count");
        lua_pushinteger(L, (lua_Integer)m->material_index); lua_setfield(L, -2, "material_index");

        push_f32_array(L, blob, m->pos_x_off, m->vertex_count); lua_setfield(L, -2, "pos_x");
        push_f32_array(L, blob, m->pos_y_off, m->vertex_count); lua_setfield(L, -2, "pos_y");
        push_f32_array(L, blob, m->pos_z_off, m->vertex_count); lua_setfield(L, -2, "pos_z");
        push_f32_array(L, blob, m->norm_x_off, m->vertex_count); lua_setfield(L, -2, "norm_x");
        push_f32_array(L, blob, m->norm_y_off, m->vertex_count); lua_setfield(L, -2, "norm_y");
        push_f32_array(L, blob, m->norm_z_off, m->vertex_count); lua_setfield(L, -2, "norm_z");
        push_f32_array(L, blob, m->tan_x_off, m->vertex_count); lua_setfield(L, -2, "tan_x");
        push_f32_array(L, blob, m->tan_y_off, m->vertex_count); lua_setfield(L, -2, "tan_y");
        push_f32_array(L, blob, m->tan_z_off, m->vertex_count); lua_setfield(L, -2, "tan_z");
        push_f32_array(L, blob, m->tan_w_off, m->vertex_count); lua_setfield(L, -2, "tan_w");
        push_f32_array(L, blob, m->uv_u_off, m->vertex_count); lua_setfield(L, -2, "uv_u");
        push_f32_array(L, blob, m->uv_v_off, m->vertex_count); lua_setfield(L, -2, "uv_v");
        push_u32_array(L, blob, m->indices_off, m->index_count); lua_setfield(L, -2, "indices");

        lua_rawseti(L, -2, (int)i + 1);
    }
    lua_setfield(L, -2, "meshes");
    lua_pushinteger(L, (lua_Integer)total_verts); lua_setfield(L, -2, "total_verts");
    lua_pushinteger(L, (lua_Integer)total_indices); lua_setfield(L, -2, "total_indices");

    /* Materials (1-based) */
    const RbSceneMaterial* mats = (const RbSceneMaterial*)(blob + hdr->materials_offset);
    lua_createtable(L, (int)hdr->material_count, 0);
    for (uint32_t i = 0; i < hdr->material_count; ++i) {
        const RbSceneMaterial* m = &mats[i];
        lua_createtable(L, 0, 8);
        lua_pushinteger(L, (lua_Integer)m->albedo_tex); lua_setfield(L, -2, "albedo_tex");
        lua_pushinteger(L, (lua_Integer)m->normal_tex); lua_setfield(L, -2, "normal_tex");
        lua_pushinteger(L, (lua_Integer)m->emissive_tex); lua_setfield(L, -2, "emissive_tex");
        lua_pushinteger(L, (lua_Integer)m->flags); lua_setfield(L, -2, "flags");
        lua_pushnumber(L, (lua_Number)m->base_color[0]); lua_setfield(L, -2, "base_r");
        lua_pushnumber(L, (lua_Number)m->base_color[1]); lua_setfield(L, -2, "base_g");
        lua_pushnumber(L, (lua_Number)m->base_color[2]); lua_setfield(L, -2, "base_b");
        lua_pushnumber(L, (lua_Number)m->base_color[3]); lua_setfield(L, -2, "base_a");
        lua_rawseti(L, -2, (int)i + 1);
    }
    lua_setfield(L, -2, "materials");

    /* Textures (1-based, RGBA8 packed into uint32 numbers per mip level) */
    const RbSceneTexture* texs = (const RbSceneTexture*)(blob + hdr->textures_offset);
    lua_createtable(L, (int)hdr->texture_count, 0);
    for (uint32_t i = 0; i < hdr->texture_count; ++i) {
        const RbSceneTexture* t = &texs[i];
        lua_createtable(L, 0, 5);
        lua_pushinteger(L, (lua_Integer)t->width); lua_setfield(L, -2, "width");
        lua_pushinteger(L, (lua_Integer)t->height); lua_setfield(L, -2, "height");
        lua_pushinteger(L, (lua_Integer)t->mip_count); lua_setfield(L, -2, "mip_count");

        lua_createtable(L, (int)t->mip_count, 0);
        uint64_t off = t->data_offset;
        uint32_t mw = t->width;
        uint32_t mh = t->height;
        for (uint32_t m = 0; m < t->mip_count; ++m) {
            uint32_t cnt = mw * mh;
            lua_createtable(L, 0, 5);
            lua_pushinteger(L, (lua_Integer)mw); lua_setfield(L, -2, "width");
            lua_pushinteger(L, (lua_Integer)mh); lua_setfield(L, -2, "height");
            int is_pot_w = (mw & (mw - 1)) == 0;
            int is_pot_h = (mh & (mh - 1)) == 0;
            lua_pushinteger(L, is_pot_w ? (lua_Integer)(mw - 1) : 0); lua_setfield(L, -2, "w_mask");
            lua_pushinteger(L, is_pot_h ? (lua_Integer)(mh - 1) : 0); lua_setfield(L, -2, "h_mask");
            push_u32_array(L, blob, off, cnt); lua_setfield(L, -2, "pixels");
            lua_rawseti(L, -2, (int)m + 1);

            off += (uint64_t)cnt * 4ULL;
            if (mw > 1) mw >>= 1;
            if (mh > 1) mh >>= 1;
        }
        lua_setfield(L, -2, "mips");
        lua_rawseti(L, -2, (int)i + 1);
    }
    lua_setfield(L, -2, "textures");

    /* Lights (1-based) */
    const RbSceneLight* lights = (const RbSceneLight*)(blob + hdr->lights_offset);
    lua_createtable(L, (int)hdr->light_count, 0);
    for (uint32_t i = 0; i < hdr->light_count; ++i) {
        const RbSceneLight* lt = &lights[i];
        lua_createtable(L, 0, 8);
        lua_pushinteger(L, (lua_Integer)lt->type); lua_setfield(L, -2, "type");
        lua_pushnumber(L, (lua_Number)lt->intensity); lua_setfield(L, -2, "intensity");
        lua_pushnumber(L, (lua_Number)lt->pos_or_dir[0]); lua_setfield(L, -2, "px");
        lua_pushnumber(L, (lua_Number)lt->pos_or_dir[1]); lua_setfield(L, -2, "py");
        lua_pushnumber(L, (lua_Number)lt->pos_or_dir[2]); lua_setfield(L, -2, "pz");
        lua_pushnumber(L, (lua_Number)lt->color[0]); lua_setfield(L, -2, "cr");
        lua_pushnumber(L, (lua_Number)lt->color[1]); lua_setfield(L, -2, "cg");
        lua_pushnumber(L, (lua_Number)lt->color[2]); lua_setfield(L, -2, "cb");
        lua_rawseti(L, -2, (int)i + 1);
    }
    lua_setfield(L, -2, "lights");

    free(blob);
    return 1;
}

static void ensure_chunk_caps(GeomChunk* ch, int need_tris, int need_bins, int tile_count) {
    if (ch->tile_count < tile_count) {
        free(ch->bin_head);
        ch->bin_head = (int*)calloc((size_t)tile_count, sizeof(int));
        ch->tile_count = tile_count;
    }
    if (ch->tri_cap < need_tris) {
        int nc = need_tris < 1024 ? 1024 : (need_tris * 3 / 2);
        ch->mat_idx1 = (int*)realloc(ch->mat_idx1, (size_t)nc * sizeof(int));
        ch->min_x    = (int*)realloc(ch->min_x,    (size_t)nc * sizeof(int));
        ch->max_x    = (int*)realloc(ch->max_x,    (size_t)nc * sizeof(int));
        ch->min_y    = (int*)realloc(ch->min_y,    (size_t)nc * sizeof(int));
        ch->max_y    = (int*)realloc(ch->max_y,    (size_t)nc * sizeof(int));
        for (int f = 0; f < RB_TRI_FLOAT_COUNT; ++f) {
            ch->fdata[f] = (float*)realloc(ch->fdata[f], (size_t)nc * sizeof(float));
        }
        ch->tri_cap = nc;
    }
    if (ch->bin_cap < need_bins) {
        int nc = need_bins < 4096 ? 4096 : (need_bins * 3 / 2);
        ch->bin_tri  = (int*)realloc(ch->bin_tri,  (size_t)nc * sizeof(int));
        ch->bin_next = (int*)realloc(ch->bin_next, (size_t)nc * sizeof(int));
        ch->bin_cap = nc;
    }
}

static int l_geom_publish_chunk(lua_State* L) {
    int tid = (int)luaL_checkinteger(L, 1);
    luaL_checktype(L, 2, LUA_TTABLE);
    if (!g_pool.chunks || tid < 0 || tid >= g_pool.num_threads) {
        return luaL_error(L, "geom_publish_chunk: invalid tid %d", tid);
    }

    int top = lua_gettop(L);
    GeomChunk* ch = &g_pool.chunks[tid];
    lua_getfield(L, 2, "tri_count");  int tc = (int)lua_tointeger(L, -1);
    lua_getfield(L, 2, "bin_count");  int bc = (int)lua_tointeger(L, -1);
    lua_getfield(L, 2, "tile_count"); int tile_count = (int)lua_tointeger(L, -1);
    lua_settop(L, top);

    ensure_chunk_caps(ch, tc, bc, tile_count);
    ch->tri_count = tc;
    ch->bin_count = bc;

    lua_getfield(L, 2, "bin_head");
    int t_bh = lua_gettop(L);
    for (int i = 0; i < tile_count; ++i) {
        lua_rawgeti(L, t_bh, i + 1);
        ch->bin_head[i] = (int)lua_tointeger(L, -1);
        lua_pop(L, 1);
    }
    lua_settop(L, top);

    if (bc > 0) {
        lua_getfield(L, 2, "bin_tri");
        int t_bt = lua_gettop(L);
        for (int i = 0; i < bc; ++i) {
            lua_rawgeti(L, t_bt, i + 1);
            ch->bin_tri[i] = (int)lua_tointeger(L, -1);
            lua_pop(L, 1);
        }
        lua_getfield(L, 2, "bin_next");
        int t_bn = lua_gettop(L);
        for (int i = 0; i < bc; ++i) {
            lua_rawgeti(L, t_bn, i + 1);
            ch->bin_next[i] = (int)lua_tointeger(L, -1);
            lua_pop(L, 1);
        }
        lua_settop(L, top);
    }

    if (tc > 0) {
        /* Use integer-indexed r.geom_arrays (1..5 = int arrays, 6..52 = float arrays) — zero string hashing! */
        lua_getfield(L, 2, "geom_arrays");
        int t_arr = lua_gettop(L);

        int* idst[5] = { ch->mat_idx1, ch->min_x, ch->max_x, ch->min_y, ch->max_y };
        for (int a = 0; a < 5; ++a) {
            lua_rawgeti(L, t_arr, a + 1);
            int t_cur = lua_gettop(L);
            int* dst = idst[a];
            for (int i = 0; i < tc; ++i) {
                lua_rawgeti(L, t_cur, i + 1);
                dst[i] = (int)lua_tointeger(L, -1);
                lua_pop(L, 1);
            }
            lua_pop(L, 1);
        }

        for (int f = 0; f < RB_TRI_FLOAT_COUNT; ++f) {
            lua_rawgeti(L, t_arr, 6 + f);
            int t_cur = lua_gettop(L);
            float* dst = ch->fdata[f];
            for (int i = 0; i < tc; ++i) {
                lua_rawgeti(L, t_cur, i + 1);
                dst[i] = (float)lua_tonumber(L, -1);
                lua_pop(L, 1);
            }
            lua_pop(L, 1);
        }
        lua_settop(L, top);
    }
    return 0;
}

static int l_geom_load_tile(lua_State* L) {
    int tile_idx0 = (int)luaL_checkinteger(L, 1);
    luaL_checktype(L, 2, LUA_TTABLE);
    int max_out = (int)luaL_checkinteger(L, 3);
    if (!g_pool.chunks || tile_idx0 < 0) {
        lua_pushinteger(L, 0);
        return 1;
    }

    /* Fast skip for empty sky tiles before touching any Lua tables */
    int any = 0;
    for (int c = 0; c < g_pool.num_threads; ++c) {
        const GeomChunk* ch = &g_pool.chunks[c];
        if (tile_idx0 < ch->tile_count && ch->bin_head[tile_idx0] != 0) {
            any = 1;
            break;
        }
    }
    if (!any) {
        lua_pushinteger(L, 0);
        return 1;
    }

    int top = lua_gettop(L);
    lua_getfield(L, 2, "geom_arrays");
    int t_arr = lua_gettop(L);
    int t_tbls[5 + RB_TRI_FLOAT_COUNT];
    for (int k = 0; k < 5 + RB_TRI_FLOAT_COUNT; ++k) {
        lua_rawgeti(L, t_arr, k + 1);
        t_tbls[k] = lua_gettop(L);
    }

    int out = 0;
    for (int c = 0; c < g_pool.num_threads; ++c) {
        const GeomChunk* ch = &g_pool.chunks[c];
        if (tile_idx0 >= ch->tile_count) continue;
        int node = ch->bin_head[tile_idx0];
        while (node != 0 && out < max_out) {
            int src = ch->bin_tri[node - 1] - 1;
            node = ch->bin_next[node - 1];
            if (src < 0 || src >= ch->tri_count) continue;
            out++;
            lua_pushinteger(L, ch->mat_idx1[src]); lua_rawseti(L, t_tbls[0], out);
            lua_pushinteger(L, ch->min_x[src]);    lua_rawseti(L, t_tbls[1], out);
            lua_pushinteger(L, ch->max_x[src]);    lua_rawseti(L, t_tbls[2], out);
            lua_pushinteger(L, ch->min_y[src]);    lua_rawseti(L, t_tbls[3], out);
            lua_pushinteger(L, ch->max_y[src]);    lua_rawseti(L, t_tbls[4], out);
            for (int f = 0; f < RB_TRI_FLOAT_COUNT; ++f) {
                lua_pushnumber(L, (lua_Number)ch->fdata[f][src]);
                lua_rawseti(L, t_tbls[5 + f], out);
            }
        }
    }

    lua_settop(L, top);
    lua_pushinteger(L, (lua_Integer)out);
    return 1;
}

/* -------------------------------------------------------------------------
 * Persistent pthread pool with isolated lua_State per worker
 * ------------------------------------------------------------------------- */
static void* helper_thread_main(void* arg) {
    int tid = *(int*)arg;
    lua_State* L = luaL_newstate();
    if (!L) {
        fprintf(stderr, "rb_native: luaL_newstate failed for thread %d\n", tid);
        return NULL;
    }
    luaL_openlibs(L);

    /* Ensure lua/ directory is on package.path (inherited via worker script dir) */
    if (luaL_dofile(L, g_pool.worker_script) != 0) {
        fprintf(stderr, "rb_native: worker %d failed to load '%s': %s\n",
                tid, g_pool.worker_script, lua_tostring(L, -1));
        lua_close(L);
        return NULL;
    }

    /* Call worker_init(scene_path, width, height, stride_px, tid, num_threads) */
    lua_getglobal(L, "worker_init");
    lua_pushstring(L, g_pool.scene_path);
    lua_pushinteger(L, (lua_Integer)g_pool.width);
    lua_pushinteger(L, (lua_Integer)g_pool.height);
    lua_pushinteger(L, (lua_Integer)g_pool.stride_px);
    lua_pushinteger(L, (lua_Integer)tid);
    lua_pushinteger(L, (lua_Integer)g_pool.num_threads);
    if (lua_pcall(L, 6, 0, 0) != 0) {
        fprintf(stderr, "rb_native: worker_init failed: %s\n", lua_tostring(L, -1));
        lua_close(L);
        return NULL;
    }

    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (g_pool.generation == seen_gen && !g_pool.quit) {
            pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
        }
        if (g_pool.quit) {
            pthread_mutex_unlock(&g_pool.mu);
            break;
        }
        seen_gen = g_pool.generation;
        uint32_t kind = g_pool.job_kind;
        uint32_t pflags = g_pool.pass_flags;
        uint32_t bidx = g_pool.write_buf_idx;
        uint32_t total = g_pool.job_total;
        float fov = g_pool.fov_y_rad;
        float cpx = g_pool.cam_pos[0], cpy = g_pool.cam_pos[1], cpz = g_pool.cam_pos[2];
        float ctx = g_pool.cam_target[0], cty = g_pool.cam_target[1], ctz = g_pool.cam_target[2];
        float cux = g_pool.cam_up[0], cuy = g_pool.cam_up[1], cuz = g_pool.cam_up[2];
        pthread_mutex_unlock(&g_pool.mu);

        if (kind == 1u) {
            /* Parallel chunked geom_bin: each worker processes 1/N of triangles */
            lua_getglobal(L, "worker_geom_chunk");
            lua_pushinteger(L, (lua_Integer)tid);
            lua_pushinteger(L, (lua_Integer)g_pool.num_threads);
            lua_pushnumber(L, fov);
            lua_pushnumber(L, cpx); lua_pushnumber(L, cpy); lua_pushnumber(L, cpz);
            lua_pushnumber(L, ctx); lua_pushnumber(L, cty); lua_pushnumber(L, ctz);
            lua_pushnumber(L, cux); lua_pushnumber(L, cuy); lua_pushnumber(L, cuz);
            if (lua_pcall(L, 12, 0, 0) != 0) {
                fprintf(stderr, "rb_native: worker_geom_chunk err: %s\n", lua_tostring(L, -1));
            }
        } else if (kind == 2u) {
            /* Parallel tile rasterization from shared GeomChunks */
            for (;;) {
                uint32_t ti = atomic_fetch_add_explicit(&g_pool.next_item, 1u, memory_order_relaxed);
                if (ti >= total) break;
                lua_getglobal(L, "worker_raster_tile");
                lua_pushinteger(L, (lua_Integer)ti);
                lua_pushinteger(L, (lua_Integer)pflags);
                if (lua_pcall(L, 2, 0, 0) != 0) {
                    fprintf(stderr, "rb_native: worker_raster_tile err: %s\n", lua_tostring(L, -1));
                }
            }
        } else if (kind == 3u) {
            /* FXAA 16-row band job */
            for (;;) {
                uint32_t y0 = atomic_fetch_add_explicit(&g_pool.next_item, 16u, memory_order_relaxed);
                if (y0 >= total) break;
                uint32_t y1 = y0 + 16u < total ? y0 + 16u : total;
                lua_getglobal(L, "worker_fxaa_band");
                lua_pushinteger(L, (lua_Integer)bidx);
                lua_pushinteger(L, (lua_Integer)y0);
                lua_pushinteger(L, (lua_Integer)y1);
                lua_pushinteger(L, (lua_Integer)pflags);
                if (lua_pcall(L, 4, 0, 0) != 0) {
                    fprintf(stderr, "rb_native: worker_fxaa_band err: %s\n", lua_tostring(L, -1));
                }
            }
        }

        pthread_mutex_lock(&g_pool.mu);
        g_pool.helpers_done++;
        if (g_pool.helpers_done >= g_pool.num_helpers) {
            pthread_cond_signal(&g_pool.cv_done);
        }
        pthread_mutex_unlock(&g_pool.mu);
    }

    lua_close(L);
    return NULL;
}

static int l_pool_init(lua_State* L) {
    int num_threads = (int)luaL_checkinteger(L, 1);
    uint32_t w = (uint32_t)luaL_checkinteger(L, 2);
    uint32_t h = (uint32_t)luaL_checkinteger(L, 3);
    uint32_t stride_px = (uint32_t)luaL_checkinteger(L, 4);
    const char* worker_script = luaL_checkstring(L, 5);
    const char* scene_path = luaL_checkstring(L, 6);

    if (num_threads < 1) num_threads = 1;
    memset(&g_pool, 0, sizeof(g_pool));
    g_pool.num_threads = num_threads;
    g_pool.num_helpers = num_threads - 1;
    g_pool.width = w;
    g_pool.height = h;
    g_pool.stride_px = stride_px;
    g_pool.px_count = (size_t)w * (size_t)h;
    snprintf(g_pool.worker_script, sizeof(g_pool.worker_script), "%s", worker_script);
    snprintf(g_pool.scene_path, sizeof(g_pool.scene_path), "%s", scene_path);

    if (g_pool.num_helpers <= 0) {
        g_pool.started = 1;
        return 0;
    }

    g_pool.color_r = (float*)calloc(g_pool.px_count, sizeof(float));
    g_pool.color_g = (float*)calloc(g_pool.px_count, sizeof(float));
    g_pool.color_b = (float*)calloc(g_pool.px_count, sizeof(float));
    g_pool.chunks  = (GeomChunk*)calloc((size_t)g_pool.num_threads, sizeof(GeomChunk));
    if (!g_pool.color_r || !g_pool.color_g || !g_pool.color_b || !g_pool.chunks) {
        return luaL_error(L, "pool OOM allocating shared buffers");
    }

    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_start, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);

    g_pool.threads = (pthread_t*)calloc((size_t)g_pool.num_helpers, sizeof(pthread_t));
    g_pool.thread_ids = (int*)calloc((size_t)g_pool.num_helpers, sizeof(int));
    for (int i = 0; i < g_pool.num_helpers; ++i) {
        g_pool.thread_ids[i] = i + 1;
        if (pthread_create(&g_pool.threads[i], NULL, helper_thread_main, &g_pool.thread_ids[i]) != 0) {
            return luaL_error(L, "pthread_create failed");
        }
    }
    g_pool.started = 1;
    return 0;
}

static int l_pool_begin_geom(lua_State* L) {
    g_pool.fov_y_rad = (float)luaL_checknumber(L, 1);
    g_pool.cam_pos[0] = (float)luaL_checknumber(L, 2);
    g_pool.cam_pos[1] = (float)luaL_checknumber(L, 3);
    g_pool.cam_pos[2] = (float)luaL_checknumber(L, 4);
    g_pool.cam_target[0] = (float)luaL_checknumber(L, 5);
    g_pool.cam_target[1] = (float)luaL_checknumber(L, 6);
    g_pool.cam_target[2] = (float)luaL_checknumber(L, 7);
    g_pool.cam_up[0] = (float)luaL_checknumber(L, 8);
    g_pool.cam_up[1] = (float)luaL_checknumber(L, 9);
    g_pool.cam_up[2] = (float)luaL_checknumber(L, 10);

    pthread_mutex_lock(&g_pool.mu);
    g_pool.job_kind = 1u;
    g_pool.helpers_done = 0;
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);
    return 0;
}

static int l_pool_begin_raster(lua_State* L) {
    uint32_t tile_count = (uint32_t)luaL_checkinteger(L, 1);
    uint32_t pflags = (uint32_t)luaL_checkinteger(L, 2);

    pthread_mutex_lock(&g_pool.mu);
    atomic_store_explicit(&g_pool.next_item, 0u, memory_order_relaxed);
    g_pool.job_kind = 2u;
    g_pool.pass_flags = pflags;
    g_pool.job_total = tile_count;
    g_pool.helpers_done = 0;
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);
    return 0;
}

static int l_pool_begin_fxaa(lua_State* L) {
    uint32_t bidx = (uint32_t)luaL_checkinteger(L, 1) & 1u;
    uint32_t height = (uint32_t)luaL_checkinteger(L, 2);
    uint32_t pflags = (uint32_t)luaL_checkinteger(L, 3);

    pthread_mutex_lock(&g_pool.mu);
    atomic_store_explicit(&g_pool.next_item, 0u, memory_order_relaxed);
    g_pool.job_kind = 3u;
    g_pool.write_buf_idx = bidx;
    g_pool.pass_flags = pflags;
    g_pool.job_total = height;
    g_pool.helpers_done = 0;
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);
    return 0;
}

static int l_pool_next_item(lua_State* L) {
    uint32_t step = (uint32_t)luaL_checkinteger(L, 1);
    uint32_t idx = atomic_fetch_add_explicit(&g_pool.next_item, step, memory_order_relaxed);
    lua_pushinteger(L, (lua_Integer)idx);
    return 1;
}

static int l_pool_wait_done(lua_State* L) {
    (void)L;
    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.helpers_done < g_pool.num_helpers) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
    return 0;
}

static int l_pool_destroy(lua_State* L) {
    (void)L;
    if (!g_pool.started) return 0;
    if (g_pool.num_helpers > 0) {
        pthread_mutex_lock(&g_pool.mu);
        g_pool.quit = 1;
        pthread_cond_broadcast(&g_pool.cv_start);
        pthread_mutex_unlock(&g_pool.mu);
        for (int i = 0; i < g_pool.num_helpers; ++i) {
            pthread_join(g_pool.threads[i], NULL);
        }
        pthread_mutex_destroy(&g_pool.mu);
        pthread_cond_destroy(&g_pool.cv_start);
        pthread_cond_destroy(&g_pool.cv_done);
        free(g_pool.threads);
        free(g_pool.thread_ids);
        if (g_pool.chunks) {
            for (int c = 0; c < g_pool.num_threads; ++c) {
                GeomChunk* ch = &g_pool.chunks[c];
                free(ch->bin_head);
                free(ch->bin_tri);
                free(ch->bin_next);
                free(ch->mat_idx1);
                free(ch->min_x);
                free(ch->max_x);
                free(ch->min_y);
                free(ch->max_y);
                for (int f = 0; f < RB_TRI_FLOAT_COUNT; ++f) free(ch->fdata[f]);
            }
            free(g_pool.chunks);
        }
        free(g_pool.color_r);
        free(g_pool.color_g);
        free(g_pool.color_b);
    }
    g_pool.started = 0;
    return 0;
}

static const luaL_Reg rb_native_funcs[] = {
    { "now_ns",             l_now_ns },
    { "num_cpus",           l_num_cpus },
    { "shm_open",           l_shm_open },
    { "shm_close",          l_shm_close },
    { "read_cmd",           l_read_cmd },
    { "write_ack",          l_write_ack },
    { "store_fb_band",      l_store_fb_band },
    { "store_color_tile",   l_store_color_tile },
    { "load_color_band",    l_load_color_band },
    { "geom_publish_chunk", l_geom_publish_chunk },
    { "geom_load_tile",     l_geom_load_tile },
    { "load_scene",         l_load_scene },
    { "pool_init",          l_pool_init },
    { "pool_begin_geom",    l_pool_begin_geom },
    { "pool_begin_raster",  l_pool_begin_raster },
    { "pool_begin_fxaa",    l_pool_begin_fxaa },
    { "pool_next_item",     l_pool_next_item },
    { "pool_wait_done",     l_pool_wait_done },
    { "pool_destroy",       l_pool_destroy },
    { NULL, NULL }
};

int luaopen_rb_native(lua_State* L) {
    luaL_register(L, "rb_native", rb_native_funcs);
    return 1;
}
