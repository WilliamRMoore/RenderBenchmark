#include "scene.h"

#include <cfloat>
#include <cstdio>
#include <cstring>

static inline bool is_power_of_two(uint32_t v) {
    return v > 0u && (v & (v - 1u)) == 0u;
}

bool scene_load(Scene* out, Arena* perm, const char* path) {
    std::memset(out, 0, sizeof(*out));

    FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "scene_load: failed to open '%s'\n", path);
        return false;
    }

    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        return false;
    }
    const long fsize_l = std::ftell(f);
    if (fsize_l < static_cast<long>(sizeof(RbSceneHeader))) {
        std::fprintf(stderr, "scene_load: file too small '%s'\n", path);
        std::fclose(f);
        return false;
    }
    std::fseek(f, 0, SEEK_SET);

    const size_t file_size = static_cast<size_t>(fsize_l);
    /* Single 64B-aligned read directly into PermanentArena — zero parsing, zero extra copy. */
    uint8_t* blob = static_cast<uint8_t*>(arena_push_raw(perm, file_size, 64u));
    const size_t got = std::fread(blob, 1, file_size, f);
    std::fclose(f);
    if (got != file_size) {
        std::fprintf(stderr, "scene_load: short read (%zu / %zu bytes)\n", got, file_size);
        return false;
    }

    const RbSceneHeader* hdr = reinterpret_cast<const RbSceneHeader*>(blob);
    if (hdr->magic != RB_SCENE_MAGIC || hdr->version != RB_SCENE_VERSION) {
        std::fprintf(stderr, "scene_load: invalid magic/version in '%s'\n", path);
        return false;
    }
    if (hdr->file_size != static_cast<uint64_t>(file_size)) {
        std::fprintf(stderr, "scene_load: size mismatch (%llu != %zu)\n",
                     static_cast<unsigned long long>(hdr->file_size), file_size);
        return false;
    }

    out->mesh_count     = hdr->mesh_count;
    out->material_count = hdr->material_count;
    out->texture_count  = hdr->texture_count;
    out->light_count    = hdr->light_count;

    out->meshes    = arena_push_array<MeshSoA>(perm, out->mesh_count);
    out->materials = arena_push_array<Material>(perm, out->material_count);
    out->textures  = arena_push_array<Texture>(perm, out->texture_count);
    out->lights    = arena_push_array<Light>(perm, out->light_count);

    /* Materials */
    const RbSceneMaterial* src_mats = reinterpret_cast<const RbSceneMaterial*>(blob + hdr->materials_offset);
    for (uint32_t i = 0; i < out->material_count; ++i) {
        Material& d = out->materials[i];
        d.albedo_tex   = src_mats[i].albedo_tex;
        d.normal_tex   = src_mats[i].normal_tex;
        d.emissive_tex = src_mats[i].emissive_tex;
        d.flags        = src_mats[i].flags;
        for (int k = 0; k < 4; ++k) d.base_color[k] = src_mats[i].base_color[k];
    }

    /* Textures + precomputed mip offset tables */
    const RbSceneTexture* src_tex = reinterpret_cast<const RbSceneTexture*>(blob + hdr->textures_offset);
    for (uint32_t i = 0; i < out->texture_count; ++i) {
        Texture& t = out->textures[i];
        t.width     = src_tex[i].width;
        t.height    = src_tex[i].height;
        t.mip_count = src_tex[i].mip_count > RB_MAX_MIPS ? RB_MAX_MIPS : src_tex[i].mip_count;
        t.is_pow2   = (is_power_of_two(t.width) && is_power_of_two(t.height)) ? 1u : 0u;

        const uint8_t* mip_ptr = blob + src_tex[i].data_offset;
        uint32_t cw = t.width;
        uint32_t ch = t.height;
        for (uint32_t m = 0; m < t.mip_count; ++m) {
            TextureMip& dm = t.mips[m];
            dm.pixels = mip_ptr;
            dm.width  = cw;
            dm.height = ch;
            dm.w_mask = is_power_of_two(cw) ? static_cast<int32_t>(cw - 1u) : 0;
            dm.h_mask = is_power_of_two(ch) ? static_cast<int32_t>(ch - 1u) : 0;

            mip_ptr += static_cast<size_t>(cw) * static_cast<size_t>(ch) * 4u;
            cw = cw > 1u ? (cw >> 1) : 1u;
            ch = ch > 1u ? (ch >> 1) : 1u;
        }
    }

    /* Meshes (zero-copy pointer hookups straight into 64B-aligned SoA arrays) */
    const RbSceneMesh* src_meshes = reinterpret_cast<const RbSceneMesh*>(blob + hdr->meshes_offset);
    out->aabb_min[0] = out->aabb_min[1] = out->aabb_min[2] =  FLT_MAX;
    out->aabb_max[0] = out->aabb_max[1] = out->aabb_max[2] = -FLT_MAX;

    for (uint32_t i = 0; i < out->mesh_count; ++i) {
        const RbSceneMesh& s = src_meshes[i];
        MeshSoA& d = out->meshes[i];
        d.vertex_count   = s.vertex_count;
        d.index_count    = s.index_count;
        d.material_index = s.material_index;
        d._pad0          = 0;

        d.pos_x   = reinterpret_cast<const float*>(blob + s.pos_x_off);
        d.pos_y   = reinterpret_cast<const float*>(blob + s.pos_y_off);
        d.pos_z   = reinterpret_cast<const float*>(blob + s.pos_z_off);
        d.norm_x  = reinterpret_cast<const float*>(blob + s.norm_x_off);
        d.norm_y  = reinterpret_cast<const float*>(blob + s.norm_y_off);
        d.norm_z  = reinterpret_cast<const float*>(blob + s.norm_z_off);
        d.tan_x   = reinterpret_cast<const float*>(blob + s.tan_x_off);
        d.tan_y   = reinterpret_cast<const float*>(blob + s.tan_y_off);
        d.tan_z   = reinterpret_cast<const float*>(blob + s.tan_z_off);
        d.tan_w   = reinterpret_cast<const float*>(blob + s.tan_w_off);
        d.uv_u    = reinterpret_cast<const float*>(blob + s.uv_u_off);
        d.uv_v    = reinterpret_cast<const float*>(blob + s.uv_v_off);
        d.indices = reinterpret_cast<const uint32_t*>(blob + s.indices_off);

        for (int k = 0; k < 3; ++k) {
            d.aabb_min[k] = s.aabb_min[k];
            d.aabb_max[k] = s.aabb_max[k];
            if (s.aabb_min[k] < out->aabb_min[k]) out->aabb_min[k] = s.aabb_min[k];
            if (s.aabb_max[k] > out->aabb_max[k]) out->aabb_max[k] = s.aabb_max[k];
        }
        if (s.vertex_count > out->max_vertex_count) out->max_vertex_count = s.vertex_count;
        out->total_index_count += s.index_count;
    }

    /* Lights */
    const RbSceneLight* src_lights = reinterpret_cast<const RbSceneLight*>(blob + hdr->lights_offset);
    for (uint32_t i = 0; i < out->light_count; ++i) {
        Light& d = out->lights[i];
        d.type      = src_lights[i].type;
        d.intensity = src_lights[i].intensity;
        d.radius    = src_lights[i].radius;
        for (int k = 0; k < 3; ++k) {
            d.pos_or_dir[k] = src_lights[i].pos_or_dir[k];
            d.color[k]      = src_lights[i].color[k];
        }
    }

    std::printf("Loaded '%s': %u meshes, %u tris, %u mats, %u tex, %u lights (%.2f MB)\n",
                path, out->mesh_count, out->total_index_count / 3u,
                out->material_count, out->texture_count, out->light_count,
                static_cast<double>(file_size) / (1024.0 * 1024.0));
    return true;
}
