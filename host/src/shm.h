#pragma once

#include "../../protocol/rb_protocol.h"
#include <string>

struct HostShm {
    int fd = -1;
    std::string name;
    void* base = nullptr;
    size_t total_size = 0;
    RbShmHeader* header = nullptr;
    uint8_t* fb[2] = { nullptr, nullptr };

    bool create(uint32_t width, uint32_t height);
    void destroy();
};
