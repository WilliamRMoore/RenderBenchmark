#pragma once

#include "../../../protocol/rb_protocol.h"
#include <string>

struct ShmClient {
    int fd = -1;
    void* base = nullptr;
    size_t total_size = 0;
    RbShmHeader* header = nullptr;
    uint8_t* fb[2] = { nullptr, nullptr };

    bool open(const std::string& shm_name);
    void close_shm();
};
