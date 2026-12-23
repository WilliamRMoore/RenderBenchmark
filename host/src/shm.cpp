#include "shm.h"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

bool HostShm::create(uint32_t width, uint32_t height) {
    char name_buf[64];
    std::snprintf(name_buf, sizeof(name_buf), "/rb_shm_%d", static_cast<int>(getpid()));
    name = name_buf;

    const uint32_t stride = static_cast<uint32_t>(rb_align_up_u64(static_cast<uint64_t>(width) * 4u, RB_ALIGN_BYTES));
    const uint64_t fb_bytes = rb_align_up_u64(static_cast<uint64_t>(stride) * height, RB_ALIGN_BYTES);
    const uint64_t fb0_off = rb_align_up_u64(sizeof(RbShmHeader), RB_ALIGN_BYTES);
    const uint64_t fb1_off = fb0_off + fb_bytes;
    const uint64_t total = fb1_off + fb_bytes;

    shm_unlink(name.c_str());
    fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
    if (fd < 0) {
        std::perror("shm_open");
        return false;
    }

    if (ftruncate(fd, static_cast<off_t>(total)) != 0) {
        std::perror("ftruncate");
        destroy();
        return false;
    }

    base = mmap(nullptr, static_cast<size_t>(total), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        base = nullptr;
        std::perror("mmap");
        destroy();
        return false;
    }

    total_size = static_cast<size_t>(total);
    std::memset(base, 0, total_size);

    header = reinterpret_cast<RbShmHeader*>(base);
    header->magic = RB_SHM_MAGIC;
    header->version = RB_SHM_VERSION;
    header->width = width;
    header->height = height;
    header->stride = stride;
    header->active_buffer = 0;
    header->flags = RB_FLAG_RUN;
    header->pass_flags = RB_PASS_DEFAULT;
    header->fb0_offset = fb0_off;
    header->fb1_offset = fb1_off;
    header->total_size = total;
    header->fov_y_rad = 1.04719755f; /* 60 deg */
    header->cam_up[0] = 0.0f;
    header->cam_up[1] = 1.0f;
    header->cam_up[2] = 0.0f;

    fb[0] = reinterpret_cast<uint8_t*>(base) + fb0_off;
    fb[1] = reinterpret_cast<uint8_t*>(base) + fb1_off;
    return true;
}

void HostShm::destroy() {
    if (base) {
        munmap(base, total_size);
        base = nullptr;
    }
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
    if (!name.empty()) {
        shm_unlink(name.c_str());
        name.clear();
    }
    header = nullptr;
    fb[0] = fb[1] = nullptr;
    total_size = 0;
}
