//! Shared memory, IPC, and `.rbscene` binary protocol structs.
//!
//! Mirrors `protocol/rb_protocol.h` byte-for-byte. Every struct uses `#[repr(C)]`
//! so Rust lays out fields identically to C/C++, and `const _: () = assert!(...)`
//! verifies every size at compile time (just like C++ `static_assert`).

use core::mem::size_of;

pub const RB_SHM_MAGIC: u32 = 0x4B4D_4252; // "RBMK" little-endian
pub const RB_SHM_VERSION: u32 = 1;
pub const RB_ALIGN_BYTES: usize = 64;

pub const RB_FLAG_RUN: u32 = 1 << 0;
pub const RB_FLAG_HEADLESS: u32 = 1 << 1;
pub const RB_FLAG_RESET: u32 = 1 << 2;
pub const RB_FLAG_QUIT: u32 = 1 << 3;

pub const RB_CMD_RENDER: u32 = 1;
pub const RB_CMD_QUIT: u32 = 2;

pub const RB_ACK_DONE: u32 = 1;
pub const RB_ACK_ERROR: u32 = 2;

// Debug pass toggles (passed in RbShmHeader.pass_flags)
pub const RB_PASS_ANISO: u32 = 1 << 0;
pub const RB_PASS_NORMALMAP: u32 = 1 << 1;
pub const RB_PASS_FXAA: u32 = 1 << 2;
pub const RB_PASS_ALPHA: u32 = 1 << 3;
pub const RB_PASS_DEFAULT: u32 = RB_PASS_ANISO | RB_PASS_NORMALMAP | RB_PASS_FXAA | RB_PASS_ALPHA;

// .rbscene binary asset format constants
pub const RB_SCENE_MAGIC: u32 = 0x4353_4252; // "RBSC" little-endian
pub const RB_SCENE_VERSION: u32 = 1;

pub const RB_MAT_ALPHA_CUTOUT: u32 = 1 << 0;
pub const RB_MAT_DOUBLE_SIDED: u32 = 1 << 1;

pub const RB_LIGHT_DIRECTIONAL: u32 = 0;
pub const RB_LIGHT_POINT: u32 = 1;

/// Shared memory header (exact 256 bytes, 64-byte aligned).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct RbShmHeader {
    pub magic: u32,
    pub version: u32,
    pub width: u32,
    pub height: u32,

    pub stride: u32,        // bytes per row (multiple of 64)
    pub active_buffer: u32, // 0 or 1
    pub flags: u32,         // RB_FLAG_*
    pub pass_flags: u32,    // RB_PASS_*

    pub frame_index: u64,
    pub fb0_offset: u64,
    pub fb1_offset: u64,
    pub total_size: u64,

    pub sim_time_sec: f32,
    pub fov_y_rad: f32,
    pub cam_pos: [f32; 3],
    pub cam_target: [f32; 3],
    pub cam_up: [f32; 3],
    pub threads: u32,

    pub worker_pid: u32,
    pub _pad0: u32,
    pub worker_render_ns: u64,
    pub worker_arena_peak_bytes: u64,

    pub _reserved: [u8; 256 - 136],
}

/// Host -> Worker command over pipe (exact 32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RbCmd {
    pub cmd_type: u32, // RB_CMD_* (`type` is a keyword in Rust)
    pub write_buf_idx: u32,
    pub frame_index: u64,
    pub _reserved: [u64; 2],
}

/// Worker -> Host acknowledgement over pipe (exact 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RbAck {
    pub ack_type: u32, // RB_ACK_*
    pub write_buf_idx: u32,
    pub frame_index: u64,
    pub total_ns: u64,
    pub clear_ns: u64,
    pub geom_ns: u64,
    pub raster_ns: u64,
    pub fxaa_ns: u64,
    pub arena_peak_bytes: u64,
}

/// `.rbscene` file header (exact 80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RbSceneHeader {
    pub magic: u32,
    pub version: u32,
    pub mesh_count: u32,
    pub material_count: u32,
    pub texture_count: u32,
    pub light_count: u32,
    pub camera_key_count: u32,
    pub _pad0: u32,
    pub file_size: u64,
    pub meshes_offset: u64,
    pub materials_offset: u64,
    pub textures_offset: u64,
    pub lights_offset: u64,
    pub camera_offset: u64,
}

/// `.rbscene` material descriptor (exact 32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RbSceneMaterial {
    pub albedo_tex: i32,
    pub normal_tex: i32,
    pub emissive_tex: i32,
    pub flags: u32,
    pub base_color: [f32; 4],
}

/// `.rbscene` texture descriptor (exact 32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RbSceneTexture {
    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
    pub flags: u32,
    pub data_offset: u64,
    pub data_size: u64,
}

/// `.rbscene` mesh SoA offset table (exact 152 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RbSceneMesh {
    pub vertex_count: u32,
    pub index_count: u32,
    pub material_index: u32,
    pub _pad0: u32,

    pub pos_x_off: u64,
    pub pos_y_off: u64,
    pub pos_z_off: u64,
    pub norm_x_off: u64,
    pub norm_y_off: u64,
    pub norm_z_off: u64,
    pub tan_x_off: u64,
    pub tan_y_off: u64,
    pub tan_z_off: u64,
    pub tan_w_off: u64,
    pub uv_u_off: u64,
    pub uv_v_off: u64,
    pub indices_off: u64,

    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub _pad1: u64,
}

/// `.rbscene` light descriptor (exact 48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RbSceneLight {
    pub light_type: u32,
    pub intensity: f32,
    pub radius: f32,
    pub _pad0: u32,
    pub pos_or_dir: [f32; 3],
    pub _pad1: f32,
    pub color: [f32; 3],
    pub _pad2: f32,
}

// Compile-time ABI layout checks (mirrors C++ static_assert).
const _: () = {
    assert!(size_of::<RbShmHeader>() == 256);
    assert!(size_of::<RbCmd>() == 32);
    assert!(size_of::<RbAck>() == 64);
    assert!(size_of::<RbSceneHeader>() == 80);
    assert!(size_of::<RbSceneMaterial>() == 32);
    assert!(size_of::<RbSceneTexture>() == 32);
    assert!(size_of::<RbSceneMesh>() == 152);
    assert!(size_of::<RbSceneLight>() == 48);
};
