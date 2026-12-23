#include "ipc.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static bool write_all(int fd, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = write(fd, p + sent, n - sent);
        if (r > 0) {
            sent += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

static bool read_all(int fd, void* data, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

static std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    std::string tok;
    while (iss >> tok) out.push_back(tok);
    return out;
}

bool WorkerProc::spawn(const std::string& worker_cmd,
                       const std::string& shm_name,
                       const std::string& scene_path,
                       uint32_t threads) {
    int cmd_pipe[2];
    int ack_pipe[2];
    if (pipe(cmd_pipe) != 0 || pipe(ack_pipe) != 0) {
        std::perror("pipe");
        return false;
    }

    pid_t child = fork();
    if (child < 0) {
        std::perror("fork");
        close(cmd_pipe[0]); close(cmd_pipe[1]);
        close(ack_pipe[0]); close(ack_pipe[1]);
        return false;
    }

    if (child == 0) {
        close(cmd_pipe[1]);
        close(ack_pipe[0]);

        /* Ensure pipe FDs survive exec */
        fcntl(cmd_pipe[0], F_SETFD, 0);
        fcntl(ack_pipe[1], F_SETFD, 0);

        std::vector<std::string> args = split_ws(worker_cmd);
        args.push_back("--shm");
        args.push_back(shm_name);
        args.push_back("--cmd-fd");
        args.push_back(std::to_string(cmd_pipe[0]));
        args.push_back("--ack-fd");
        args.push_back(std::to_string(ack_pipe[1]));
        args.push_back("--threads");
        args.push_back(std::to_string(threads));
        if (!scene_path.empty()) {
            args.push_back("--scene");
            args.push_back(scene_path);
        }

        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);

        execvp(argv[0], argv.data());
        std::perror("execvp worker");
        _exit(127);
    }

    close(cmd_pipe[0]);
    close(ack_pipe[1]);
    pid = child;
    cmd_write_fd = cmd_pipe[1];
    ack_read_fd = ack_pipe[0];
    return true;
}

bool WorkerProc::send_cmd(const RbCmd& cmd) {
    if (cmd_write_fd < 0) return false;
    return write_all(cmd_write_fd, &cmd, sizeof(cmd));
}

bool WorkerProc::recv_ack(RbAck& ack) {
    if (ack_read_fd < 0) return false;
    return read_all(ack_read_fd, &ack, sizeof(ack));
}

void WorkerProc::stop() {
    if (cmd_write_fd >= 0) {
        RbCmd quit{};
        quit.type = RB_CMD_QUIT;
        write_all(cmd_write_fd, &quit, sizeof(quit));
        close(cmd_write_fd);
        cmd_write_fd = -1;
    }
    if (ack_read_fd >= 0) {
        close(ack_read_fd);
        ack_read_fd = -1;
    }
    if (pid > 0) {
        int status = 0;
        waitpid(pid, &status, 0);
        pid = -1;
    }
}

bool WorkerProc::sample_memory_mb(double& rss_mb, double& peak_rss_mb) const {
    if (pid <= 0) return false;
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/%d/status", static_cast<int>(pid));
    FILE* f = std::fopen(path, "r");
    if (!f) return false;

    rss_mb = 0.0;
    peak_rss_mb = 0.0;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long kb = 0;
        if (std::sscanf(line, "VmRSS: %lu kB", &kb) == 1) {
            rss_mb = static_cast<double>(kb) / 1024.0;
        } else if (std::sscanf(line, "VmHWM: %lu kB", &kb) == 1) {
            peak_rss_mb = static_cast<double>(kb) / 1024.0;
        }
    }
    std::fclose(f);
    return true;
}
