//! Unsafe Rust worker entry point (`rb-worker-rs-unsafe`).
//! Uses explicit x86_64 SSE4.1 / AVX2 / FMA / Gather intrinsics & unchecked raw pointers.

mod math_simd;
mod renderer_unsafe;

use std::env;
use std::process;

use rb_shared::protocol::{RbAck, RB_ACK_DONE, RB_CMD_QUIT, RB_CMD_RENDER};
use rb_shared::scene::Scene;
use rb_shared::shm_client::ShmClient;
use rb_shared::thread_pool::RbThreadPool;

use crate::renderer_unsafe::RendererUnsafe;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut shm_name = String::new();
    let mut scene_path = String::from("assets/test_scene.rbscene");
    let mut cmd_fd: i32 = -1;
    let mut ack_fd: i32 = -1;
    let mut threads: usize = 1;

    let mut i = 1usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let mut next = || -> &str {
            i += 1;
            if i >= args.len() {
                process::exit(2);
            }
            &args[i]
        };
        match flag {
            "--shm" => shm_name = next().to_string(),
            "--cmd-fd" => cmd_fd = next().parse().unwrap_or(-1),
            "--ack-fd" => ack_fd = next().parse().unwrap_or(-1),
            "--threads" => threads = next().parse().unwrap_or(1),
            "--scene" => scene_path = next().to_string(),
            _ => {}
        }
        i += 1;
    }

    if shm_name.is_empty() || cmd_fd < 0 || ack_fd < 0 {
        eprintln!("worker: missing --shm/--cmd-fd/--ack-fd");
        process::exit(1);
    }

    let mut shm = match ShmClient::open(&shm_name, cmd_fd, ack_fd) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("worker: shm open failed: {e}");
            process::exit(1);
        }
    };

    let scene = match Scene::load(&scene_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("worker: scene load failed: {e}");
            process::exit(1);
        }
    };

    let pool = RbThreadPool::new(threads);
    let mut renderer = RendererUnsafe::new(
        &scene,
        shm.width as usize,
        shm.height as usize,
        shm.stride_pixels,
        pool.thread_count,
    );

    loop {
        let cmd = match shm.read_cmd() {
            Ok(Some(c)) => c,
            Ok(None) => break,
            Err(e) => {
                eprintln!("worker: read_cmd failed: {e}");
                break;
            }
        };

        if cmd.cmd_type == RB_CMD_QUIT {
            break;
        }
        if cmd.cmd_type != RB_CMD_RENDER {
            continue;
        }

        let buf_idx = cmd.write_buf_idx & 1;
        let hdr = *shm.header();
        let dst_u32 = shm.framebuffer_u32_mut(buf_idx);
        let stats = renderer.render_frame(&scene, &hdr, &pool, dst_u32);

        let hdr_mut = shm.header_mut();
        hdr_mut.worker_render_ns = stats.total_ns;
        hdr_mut.worker_arena_peak_bytes = stats.arena_peak_bytes;

        let ack = RbAck {
            ack_type: RB_ACK_DONE,
            write_buf_idx: buf_idx,
            frame_index: cmd.frame_index,
            total_ns: stats.total_ns,
            clear_ns: stats.clear_ns,
            geom_ns: stats.geom_ns,
            raster_ns: stats.raster_ns,
            fxaa_ns: stats.fxaa_ns,
            arena_peak_bytes: stats.arena_peak_bytes,
        };

        if !shm.write_ack(&ack).unwrap_or(false) {
            break;
        }
    }
}
