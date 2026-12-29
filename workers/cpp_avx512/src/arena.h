#pragma once

/*
 * Linear / bump arena allocator ("C with muscle").
 *
 * Used for three explicit lifetimes across the renderer:
 *   - PermanentArena : meshes, mipmapped textures, materials, lights (allocated once)
 *   - FrameArena     : transformed SoA verts, clipped tris, tile bins (reset O(1) per frame)
 *   - ScratchArena   : temporary per-pass working memory (rewound via ArenaMark)
 *
 * Zero malloc/new calls occur inside the frame loop.
 */

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct Arena {
    uint8_t* base     = nullptr;
    size_t   capacity = 0;
    size_t   offset   = 0;
    size_t   peak     = 0;
};

struct ArenaMark {
    size_t saved_offset;
};

static inline size_t arena_align_up(size_t value, size_t align) {
    return (value + (align - 1u)) & ~(align - 1u);
}

static inline bool arena_init(Arena* a, size_t capacity) {
    const size_t cap = arena_align_up(capacity, 64u);
    void* mem = nullptr;
    if (posix_memalign(&mem, 64u, cap) != 0 || !mem) {
        std::fprintf(stderr, "arena_init: failed to allocate %zu bytes\n", cap);
        return false;
    }
    a->base     = static_cast<uint8_t*>(mem);
    a->capacity = cap;
    a->offset   = 0;
    a->peak     = 0;
    return true;
}

static inline void arena_destroy(Arena* a) {
    if (a->base) {
        std::free(a->base);
        a->base = nullptr;
    }
    a->capacity = 0;
    a->offset   = 0;
    a->peak     = 0;
}

static inline void arena_reset(Arena* a) {
    a->offset = 0;
}

static inline ArenaMark arena_mark(const Arena* a) {
    return ArenaMark{ a->offset };
}

static inline void arena_rewind(Arena* a, ArenaMark mark) {
    a->offset = mark.saved_offset;
}

static inline void* arena_push_raw(Arena* a, size_t size, size_t align = 64u) {
    const size_t aligned_off = arena_align_up(a->offset, align);
    if (aligned_off > a->capacity || size > (a->capacity - aligned_off)) {
        std::fprintf(stderr,
            "arena_push_raw: OOM (requested %zu B, align %zu B, used %zu / %zu B)\n",
            size, align, a->offset, a->capacity);
        std::abort();
    }
    void* ptr = a->base + aligned_off;
    a->offset = aligned_off + size;
    if (a->offset > a->peak) {
        a->peak = a->offset;
    }
    return ptr;
}

template <typename T>
static inline T* arena_push_array(Arena* a, size_t count, size_t align = 64u) {
    const size_t bytes = sizeof(T) * count;
    return static_cast<T*>(arena_push_raw(a, bytes, align));
}

static inline void* arena_push_zero(Arena* a, size_t size, size_t align = 64u) {
    void* ptr = arena_push_raw(a, size, align);
    std::memset(ptr, 0, size);
    return ptr;
}
