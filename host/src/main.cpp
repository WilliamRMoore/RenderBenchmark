#include "display.h"
#include "ipc.h"
#include "shm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

struct HostConfig {
    std::string worker_cmd;
    std::string scene_path;
    std::string lang = "cpp";
    std::string variant = "ref";
    std::string track = "m1-dummy";
    std::string csv_path;
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t threads = 1;
    uint64_t warmup = 300;
    uint64_t frames = 0; /* 0 = run until closed in live mode */
    bool headless = false;
};

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s --worker <cmd> [options]\n"
        "  --scene <path>     Path to .rbscene asset file\n"
        "  --width <N>        Framebuffer width (default 1280)\n"
        "  --height <N>       Framebuffer height (default 720)\n"
        "  --threads <N>      Worker thread count (default 1)\n"
        "  --warmup <N>       Warm-up frames discarded before stats (default 300)\n"
        "  --frames <N>       Measured frames to run (0 = infinite live)\n"
        "  --headless         No SDL window (benchmark mode)\n"
        "  --lang <name>      Metadata label for CSV (default cpp)\n"
        "  --variant <name>   Metadata label (ref|safe|unsafe|js)\n"
        "  --track <name>     Metadata label for CSV\n"
        "  --csv <path>       Write per-frame timings CSV\n",
        argv0);
}

static bool parse_args(int argc, char** argv, HostConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--worker") cfg.worker_cmd = next();
        else if (a == "--scene") cfg.scene_path = next();
        else if (a == "--width") cfg.width = static_cast<uint32_t>(std::strtoul(next(), nullptr, 10));
        else if (a == "--height") cfg.height = static_cast<uint32_t>(std::strtoul(next(), nullptr, 10));
        else if (a == "--threads") cfg.threads = static_cast<uint32_t>(std::strtoul(next(), nullptr, 10));
        else if (a == "--warmup") cfg.warmup = std::strtoull(next(), nullptr, 10);
        else if (a == "--frames") cfg.frames = std::strtoull(next(), nullptr, 10);
        else if (a == "--headless") cfg.headless = true;
        else if (a == "--lang") cfg.lang = next();
        else if (a == "--variant") cfg.variant = next();
        else if (a == "--track") cfg.track = next();
        else if (a == "--csv") cfg.csv_path = next();
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); std::exit(0); }
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    if (cfg.worker_cmd.empty()) {
        print_usage(argv[0]);
        return false;
    }
    if (cfg.headless && cfg.frames == 0) cfg.frames = 120;
    return true;
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, v.size() - 1);
    double t = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - t) + v[hi] * t;
}

static void update_camera(RbShmHeader* h, uint64_t frame_index) {
    const float t = static_cast<float>(frame_index) * (1.0f / 60.0f);
    const float angle = t * 0.35f;
    h->frame_index = frame_index;
    h->sim_time_sec = t;
    h->cam_pos[0] = std::cos(angle) * 6.0f;
    h->cam_pos[1] = 2.2f + std::sin(angle * 0.5f) * 0.4f;
    h->cam_pos[2] = std::sin(angle) * 6.0f;
    h->cam_target[0] = 0.0f;
    h->cam_target[1] = 1.0f;
    h->cam_target[2] = 0.0f;
    h->cam_up[0] = 0.0f;
    h->cam_up[1] = 1.0f;
    h->cam_up[2] = 0.0f;
}

int main(int argc, char** argv) {
    HostConfig cfg;
    if (!parse_args(argc, argv, cfg)) return 1;

    HostShm shm;
    if (!shm.create(cfg.width, cfg.height)) return 1;

    shm.header->threads = cfg.threads;
    shm.header->flags = cfg.headless ? (RB_FLAG_RUN | RB_FLAG_HEADLESS) : RB_FLAG_RUN;

    Display display;
    if (!cfg.headless) {
        if (!display.init(cfg.width, cfg.height, "RenderBenchmark Host")) {
            shm.destroy();
            return 1;
        }
    }

    WorkerProc worker;
    if (!worker.spawn(cfg.worker_cmd, shm.name, cfg.scene_path, cfg.threads)) {
        if (!cfg.headless) display.destroy();
        shm.destroy();
        return 1;
    }

    FILE* csv = nullptr;
    if (!cfg.csv_path.empty()) {
        csv = std::fopen(cfg.csv_path.c_str(), "w");
        if (!csv) {
            std::perror("fopen csv");
        } else {
            std::fprintf(csv, "lang,variant,track,threads,frame,render_ms,clear_ms,geom_ms,raster_ms,fxaa_ms,rss_mb\n");
        }
    }

    std::vector<double> render_ms_samples;
    if (cfg.frames > 0) render_ms_samples.reserve(cfg.frames);

    bool running = true;
    uint64_t frame_idx = 0;
    uint64_t measured = 0;
    double last_rss_mb = 0.0;
    double peak_rss_mb = 0.0;
    uint32_t write_buf = 0;

    while (running) {
        if (!cfg.headless) {
            SDL_Event ev;
            while (SDL_PollEvent(&ev)) {
                if (ev.type == SDL_QUIT) {
                    running = false;
                } else if (ev.type == SDL_KEYDOWN) {
                    switch (ev.key.keysym.sym) {
                        case SDLK_ESCAPE: running = false; break;
                        case SDLK_1: shm.header->pass_flags ^= RB_PASS_ANISO; break;
                        case SDLK_2: shm.header->pass_flags ^= RB_PASS_NORMALMAP; break;
                        case SDLK_3: shm.header->pass_flags ^= RB_PASS_FXAA; break;
                        case SDLK_4: shm.header->pass_flags ^= RB_PASS_ALPHA; break;
                        default: break;
                    }
                }
            }
            if (!running) break;
        }

        update_camera(shm.header, frame_idx);

        RbCmd cmd{};
        cmd.type = RB_CMD_RENDER;
        cmd.write_buf_idx = write_buf;
        cmd.frame_index = frame_idx;
        if (!worker.send_cmd(cmd)) {
            std::fprintf(stderr, "Failed to send RENDER command\n");
            break;
        }

        RbAck ack{};
        if (!worker.recv_ack(ack) || ack.type != RB_ACK_DONE) {
            std::fprintf(stderr, "Worker failed or disconnected at frame %llu\n",
                         static_cast<unsigned long long>(frame_idx));
            break;
        }

        shm.header->active_buffer = ack.write_buf_idx;

        if (!cfg.headless) {
            display.present(shm.fb[ack.write_buf_idx], static_cast<int>(shm.header->stride));
        }

        const double total_ms = static_cast<double>(ack.total_ns) * 1e-6;
        const bool is_warmup = frame_idx < cfg.warmup;

        if (!is_warmup) {
            render_ms_samples.push_back(total_ms);
            if ((measured & 15u) == 0u || measured + 1u == cfg.frames) {
                worker.sample_memory_mb(last_rss_mb, peak_rss_mb);
            }
            if (csv) {
                std::fprintf(csv, "%s,%s,%s,%u,%llu,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f\n",
                    cfg.lang.c_str(), cfg.variant.c_str(), cfg.track.c_str(), cfg.threads,
                    static_cast<unsigned long long>(frame_idx),
                    total_ms,
                    static_cast<double>(ack.clear_ns) * 1e-6,
                    static_cast<double>(ack.geom_ns) * 1e-6,
                    static_cast<double>(ack.raster_ns) * 1e-6,
                    static_cast<double>(ack.fxaa_ns) * 1e-6,
                    last_rss_mb);
            }
            ++measured;
        }

        if (!cfg.headless && (frame_idx & 15u) == 0u) {
            char title[192];
            std::snprintf(title, sizeof(title),
                "RenderBenchmark | %s/%s (%ut) | %ux%u | %.2f ms (%.1f FPS) | RSS %.1f MB",
                cfg.lang.c_str(), cfg.variant.c_str(), cfg.threads,
                cfg.width, cfg.height, total_ms,
                total_ms > 0.0 ? 1000.0 / total_ms : 0.0,
                last_rss_mb);
            display.set_title(title);
        }

        write_buf ^= 1u;
        ++frame_idx;
        if (cfg.frames > 0 && measured >= cfg.frames) {
            running = false;
        }
    }

    if (csv) std::fclose(csv);

    worker.sample_memory_mb(last_rss_mb, peak_rss_mb);
    worker.stop();
    if (!cfg.headless) display.destroy();
    shm.destroy();

    if (!render_ms_samples.empty()) {
        double sum = std::accumulate(render_ms_samples.begin(), render_ms_samples.end(), 0.0);
        double mean = sum / static_cast<double>(render_ms_samples.size());
        double p50 = percentile(render_ms_samples, 50.0);
        double p95 = percentile(render_ms_samples, 95.0);
        double p99 = percentile(render_ms_samples, 99.0);
        double mn = *std::min_element(render_ms_samples.begin(), render_ms_samples.end());
        double mx = *std::max_element(render_ms_samples.begin(), render_ms_samples.end());

        std::printf("\n=== Summary (%s / %s / %s, %u thread%s, %ux%u) ===\n",
            cfg.lang.c_str(), cfg.variant.c_str(), cfg.track.c_str(),
            cfg.threads, cfg.threads == 1 ? "" : "s", cfg.width, cfg.height);
        std::printf("  Measured frames : %zu (warmup: %llu)\n",
            render_ms_samples.size(), static_cast<unsigned long long>(cfg.warmup));
        std::printf("  Mean            : %.3f ms (%.1f FPS)\n", mean, mean > 0.0 ? 1000.0 / mean : 0.0);
        std::printf("  p50 / p95 / p99 : %.3f / %.3f / %.3f ms\n", p50, p95, p99);
        std::printf("  Min / Max       : %.3f / %.3f ms\n", mn, mx);
        std::printf("  RSS / Peak HWM  : %.2f / %.2f MB\n", last_rss_mb, peak_rss_mb);
    }

    return 0;
}
