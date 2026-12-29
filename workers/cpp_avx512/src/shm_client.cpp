#include "shm_client.h"

#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

bool ShmClient::open(const std::string& shm_name) {
    fd = shm_open(shm_name.c_str(), O_RDWR, 0);
    if (fd < 0) {
        std::perror("worker shm_open");
        return false;
    }

    struct stat st{};
    if (fstat(fd, &st) != 0) {
        std::perror("worker fstat");
        close_shm();
        return false;
    }

    total_size = static_cast<size_t>(st.st_size);
    base = mmap(nullptr, total_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        base = nullptr;
        std::perror("worker mmap");
        close_shm();
        return false;
    }

    header = reinterpret_cast<RbShmHeader*>(base);
    if (header->magic != RB_SHM_MAGIC || header->version != RB_SHM_VERSION) {
        std::fprintf(stderr, "worker: invalid SHM header magic/version\n");
        close_shm();
        return false;
    }

    header->worker_pid = static_cast<uint32_t>(getpid());
    fb[0] = reinterpret_cast<uint8_t*>(base) + header->fb0_offset;
    fb[1] = reinterpret_cast<uint8_t*>(base) + header->fb1_offset;
    return true;
}

void ShmClient::close_shm() {
    if (base) {
        munmap(base, total_size);
        base = nullptr;
    }
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
    header = nullptr;
    fb[0] = fb[1] = nullptr;
    total_size = 0;
}
