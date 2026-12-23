#include "arena.h"
#include "renderer.h"
#include "scene.h"
#include "shm_client.h"
#include "thread_pool.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

static bool read_all(int fd, void* data, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r > 0) got += static_cast<size_t>(r);
        else if (r < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

static bool write_all(int fd, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = write(fd, p + sent, n - sent);
        if (r > 0) sent += static_cast<size_t>(r);
        else if (r < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

static size_t query_file_size(const char* path) {
    struct stat st{};
    if (stat(path, &st) != 0 || st.st_size <= 0) return 0u;
    return static_cast<size_t>(st.st_size);
}

int main(int argc, char** argv) {
    std::string shm_name;
    std::string scene_path = "assets/test_scene.rbscene";
    int cmd_fd = -1;
    int ack_fd = -1;
    uint32_t threads = 1u;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) std::exit(2);
            return argv[++i];
        };
        if (a == "--shm") shm_name = next();
        else if (a == "--cmd-fd") cmd_fd = std::atoi(next());
        else if (a == "--ack-fd") ack_fd = std::atoi(next());
        else if (a == "--threads") threads = static_cast<uint32_t>(std::strtoul(next(), nullptr, 10));
        else if (a == "--scene") scene_path = next();
    }

    if (shm_name.empty() || cmd_fd < 0 || ack_fd < 0) {
        std::fprintf(stderr, "worker: missing --shm/--cmd-fd/--ack-fd\n");
        return 1;
    }

    if (threads == 0u) {
        const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        threads = ncpu > 0 ? static_cast<uint32_t>(ncpu) : 1u;
    }

    ShmClient shm;
    if (!shm.open(shm_name)) return 1;

    /* Size PermanentArena straight from the scene file size + headroom for descriptor tables */
    const size_t scene_bytes = query_file_size(scene_path.c_str());
    if (scene_bytes == 0u) {
        std::fprintf(stderr, "worker: cannot stat scene '%s'\n", scene_path.c_str());
        shm.close_shm();
        return 1;
    }

    Arena perm_arena{};
    if (!arena_init(&perm_arena, scene_bytes + (1u << 20))) {
        shm.close_shm();
        return 1;
    }

    Scene scene{};
    if (!scene_load(&scene, &perm_arena, scene_path.c_str())) {
        arena_destroy(&perm_arena);
        shm.close_shm();
        return 1;
    }

    ThreadPool pool{};
    if (!thread_pool_init(&pool, threads)) {
        arena_destroy(&perm_arena);
        shm.close_shm();
        return 1;
    }

    Renderer renderer{};
    if (!renderer_init(&renderer, &scene, shm.header->width, shm.header->height, shm.header->stride)) {
        thread_pool_destroy(&pool);
        arena_destroy(&perm_arena);
        shm.close_shm();
        return 1;
    }

    RbCmd cmd{};
    while (read_all(cmd_fd, &cmd, sizeof(cmd))) {
        if (cmd.type == RB_CMD_QUIT) break;
        if (cmd.type != RB_CMD_RENDER) continue;

        const uint32_t buf_idx = cmd.write_buf_idx & 1u;
        RenderStats stats{};
        renderer_render_frame(&renderer, &scene, shm.header, &pool, shm.fb[buf_idx], &stats);

        RbAck ack{};
        ack.type             = RB_ACK_DONE;
        ack.write_buf_idx    = buf_idx;
        ack.frame_index      = cmd.frame_index;
        ack.total_ns         = stats.total_ns;
        ack.clear_ns         = stats.clear_ns;
        ack.geom_ns          = stats.geom_ns;
        ack.raster_ns        = stats.raster_ns;
        ack.fxaa_ns          = stats.fxaa_ns;
        ack.arena_peak_bytes = stats.arena_peak_bytes;

        shm.header->worker_render_ns        = stats.total_ns;
        shm.header->worker_arena_peak_bytes = stats.arena_peak_bytes;

        if (!write_all(ack_fd, &ack, sizeof(ack))) break;
    }

    renderer_destroy(&renderer);
    thread_pool_destroy(&pool);
    arena_destroy(&perm_arena);
    shm.close_shm();
    return 0;
}
