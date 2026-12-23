#pragma once

#include "../../protocol/rb_protocol.h"
#include <string>
#include <sys/types.h>

struct WorkerProc {
    pid_t pid = -1;
    int cmd_write_fd = -1;
    int ack_read_fd = -1;

    bool spawn(const std::string& worker_cmd,
               const std::string& shm_name,
               const std::string& scene_path,
               uint32_t threads);
    bool send_cmd(const RbCmd& cmd);
    bool recv_ack(RbAck& ack);
    void stop();

    /* Samples Linux /proc/<pid>/status for VmRSS / VmHWM in MiB. Returns false if unavailable. */
    bool sample_memory_mb(double& rss_mb, double& peak_rss_mb) const;
};
