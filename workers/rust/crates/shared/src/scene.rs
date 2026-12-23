//! `.rbscene` binary asset loader producing safe, flat SoA vectors and packed `u32` mip chains.
//!
//! Zero `unsafe` code: reads the file once into a temporary buffer, converts each SoA
//! array into aligned `Vec<f32>` / `Vec<u32>`, and drops the temporary buffer immediately
//! so steady-state memory matches the C++ worker.

use std::fs;
use std::io;

use crate::protocol::{
    RB_SCENE_MAGIC, RB_SCENE_VERSION, RbSceneHeader, RbSceneLight, RbSceneMaterial, RbSceneMesh,
    RbSceneTexture,
};

pub const RB_MAX_MIPS: usize = 16;

/// Flat Structure-of-Arrays (SoA) mesh matching `MeshSoA` in C++.
pub struct MeshSoA {
    pub vertex_count: usize,
    pub index_count: usize,
    pub material_index: usize,

    pub pos_x: Vec<f32>,
    pub pos_y: Vec<f32>,
    pub pos_z: Vec<f32>,

    pub norm_x: Vec<f32>,
    pub norm_y: Vec<f32>,
    pub norm_z: Vec<f32>,

    pub tan_x: Vec<f32>,
    pub tan_y: Vec<f32>,
    pub tan_z: Vec<f32>,
    pub tan_w: Vec<f32>,

    pub uv_u: Vec<f32>,
    pub uv_v: Vec<f32>,

    pub indices: Vec<u32>,

    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

/// One mip level stored as packed RGBA8 `u32` texels (`R` in bits 0..8, `A` in bits 24..32).
pub struct TextureMip {
    pub pixels: Vec<u32>,
    pub width: usize,
    pub height: usize,
    pub w_mask: i32,  // width - 1 when power-of-2, else 0
    pub h_mask: i32,  // height - 1 when power-of-2, else 0
    pub w_shift: u32, // log2(width) when power-of-2, else 0
}

pub struct Texture {
    pub width: usize,
    pub height: usize,
    pub mip_count: usize,
    pub is_pow2: bool,
    pub mips: Vec<TextureMip>,
}

#[derive(Clone, Copy)]
pub struct Material {
    pub albedo_tex: i32,
    pub normal_tex: i32,
    pub emissive_tex: i32,
    pub flags: u32,
    pub base_color: [f32; 4],
}

#[derive(Clone, Copy)]
pub struct Light {
    pub light_type: u32,
    pub intensity: f32,
    pub radius: f32,
    pub pos_or_dir: [f32; 3],
    pub color: [f32; 3],
}

pub struct Scene {
    pub meshes: Vec<MeshSoA>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub lights: Vec<Light>,

    pub max_vertex_count: usize,
    pub total_index_count: usize,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

#[inline(always)]
fn is_pow2(v: usize) -> bool {
    v > 0 && (v & (v - 1)) == 0
}

#[inline(always)]
fn read_u32(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(data[off..off + 4].try_into().unwrap())
}

#[inline(always)]
fn read_i32(data: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(data[off..off + 4].try_into().unwrap())
}

#[inline(always)]
fn read_u64(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(data[off..off + 8].try_into().unwrap())
}

#[inline(always)]
fn read_f32(data: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(data[off..off + 4].try_into().unwrap())
}

fn read_f32_vec(data: &[u8], off: usize, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let end = off + count * 4;
    for chunk in data[off..end].chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    out
}

fn read_u32_vec(data: &[u8], off: usize, count: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    let end = off + count * 4;
    for chunk in data[off..end].chunks_exact(4) {
        out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    out
}

fn read_ne_u32_vec(data: &[u8], off: usize, count: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    let end = off + count * 4;
    for chunk in data[off..end].chunks_exact(4) {
        // RGBA8 byte order stays [R, G, B, A] in memory on little-endian x86-64.
        out.push(u32::from_ne_bytes(chunk.try_into().unwrap()));
    }
    out
}

fn parse_header(data: &[u8]) -> io::Result<RbSceneHeader> {
    if data.len() < core::mem::size_of::<RbSceneHeader>() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "scene file too small"));
    }
    Ok(RbSceneHeader {
        magic: read_u32(data, 0),
        version: read_u32(data, 4),
        mesh_count: read_u32(data, 8),
        material_count: read_u32(data, 12),
        texture_count: read_u32(data, 16),
        light_count: read_u32(data, 20),
        camera_key_count: read_u32(data, 24),
        _pad0: read_u32(data, 28),
        file_size: read_u64(data, 32),
        meshes_offset: read_u64(data, 40),
        materials_offset: read_u64(data, 48),
        textures_offset: read_u64(data, 56),
        lights_offset: read_u64(data, 64),
        camera_offset: read_u64(data, 72),
    })
}

fn parse_material(data: &[u8], off: usize) -> RbSceneMaterial {
    RbSceneMaterial {
        albedo_tex: read_i32(data, off),
        normal_tex: read_i32(data, off + 4),
        emissive_tex: read_i32(data, off + 8),
        flags: read_u32(data, off + 12),
        base_color: [
            read_f32(data, off + 16),
            read_f32(data, off + 20),
            read_f32(data, off + 24),
            read_f32(data, off + 28),
        ],
    }
}

fn parse_texture(data: &[u8], off: usize) -> RbSceneTexture {
    RbSceneTexture {
        width: read_u32(data, off),
        height: read_u32(data, off + 4),
        mip_count: read_u32(data, off + 8),
        flags: read_u32(data, off + 12),
        data_offset: read_u64(data, off + 16),
        data_size: read_u64(data, off + 24),
    }
}

fn parse_mesh(data: &[u8], off: usize) -> RbSceneMesh {
    RbSceneMesh {
        vertex_count: read_u32(data, off),
        index_count: read_u32(data, off + 4),
        material_index: read_u32(data, off + 8),
        _pad0: read_u32(data, off + 12),
        pos_x_off: read_u64(data, off + 16),
        pos_y_off: read_u64(data, off + 24),
        pos_z_off: read_u64(data, off + 32),
        norm_x_off: read_u64(data, off + 40),
        norm_y_off: read_u64(data, off + 48),
        norm_z_off: read_u64(data, off + 56),
        tan_x_off: read_u64(data, off + 64),
        tan_y_off: read_u64(data, off + 72),
        tan_z_off: read_u64(data, off + 80),
        tan_w_off: read_u64(data, off + 88),
        uv_u_off: read_u64(data, off + 96),
        uv_v_off: read_u64(data, off + 104),
        indices_off: read_u64(data, off + 112),
        aabb_min: [
            read_f32(data, off + 120),
            read_f32(data, off + 124),
            read_f32(data, off + 128),
        ],
        aabb_max: [
            read_f32(data, off + 132),
            read_f32(data, off + 136),
            read_f32(data, off + 140),
        ],
        _pad1: read_u64(data, off + 144),
    }
}

fn parse_light(data: &[u8], off: usize) -> RbSceneLight {
    RbSceneLight {
        light_type: read_u32(data, off),
        intensity: read_f32(data, off + 4),
        radius: read_f32(data, off + 8),
        _pad0: read_u32(data, off + 12),
        pos_or_dir: [
            read_f32(data, off + 16),
            read_f32(data, off + 20),
            read_f32(data, off + 24),
        ],
        _pad1: read_f32(data, off + 28),
        color: [
            read_f32(data, off + 32),
            read_f32(data, off + 36),
            read_f32(data, off + 40),
        ],
        _pad2: read_f32(data, off + 44),
    }
}

impl Scene {
    /// Load a `.rbscene` file into safe SoA vectors and packed `u32` mip chains.
    pub fn load(path: &str) -> io::Result<Self> {
        let blob = fs::read(path)?;
        let hdr = parse_header(&blob)?;

        if hdr.magic != RB_SCENE_MAGIC || hdr.version != RB_SCENE_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid magic/version in '{path}'"),
            ));
        }
        if hdr.file_size != blob.len() as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("size mismatch ({} != {})", hdr.file_size, blob.len()),
            ));
        }

        // Materials
        let mat_stride = core::mem::size_of::<RbSceneMaterial>();
        let mut materials = Vec::with_capacity(hdr.material_count as usize);
        for i in 0..hdr.material_count as usize {
            let s = parse_material(&blob, hdr.materials_offset as usize + i * mat_stride);
            materials.push(Material {
                albedo_tex: s.albedo_tex,
                normal_tex: s.normal_tex,
                emissive_tex: s.emissive_tex,
                flags: s.flags,
                base_color: s.base_color,
            });
        }

        // Textures + packed u32 mip chains
        let tex_stride = core::mem::size_of::<RbSceneTexture>();
        let mut textures = Vec::with_capacity(hdr.texture_count as usize);
        for i in 0..hdr.texture_count as usize {
            let s = parse_texture(&blob, hdr.textures_offset as usize + i * tex_stride);
            let width = s.width as usize;
            let height = s.height as usize;
            let mip_count = (s.mip_count as usize).min(RB_MAX_MIPS);
            let mut mips = Vec::with_capacity(mip_count);

            let mut byte_off = s.data_offset as usize;
            let mut cw = width;
            let mut ch = height;
            for _ in 0..mip_count {
                let px_count = cw * ch;
                let pixels = read_ne_u32_vec(&blob, byte_off, px_count);
                let pow2_w = is_pow2(cw);
                let pow2_h = is_pow2(ch);
                mips.push(TextureMip {
                    pixels,
                    width: cw,
                    height: ch,
                    w_mask: if pow2_w { (cw - 1) as i32 } else { 0 },
                    h_mask: if pow2_h { (ch - 1) as i32 } else { 0 },
                    w_shift: if pow2_w { cw.trailing_zeros() } else { 0 },
                });
                byte_off += px_count * 4;
                cw = (cw >> 1).max(1);
                ch = (ch >> 1).max(1);
            }

            textures.push(Texture {
                width,
                height,
                mip_count,
                is_pow2: is_pow2(width) && is_pow2(height),
                mips,
            });
        }

        // Meshes (SoA float/u32 vectors)
        let mesh_stride = core::mem::size_of::<RbSceneMesh>();
        let mut meshes = Vec::with_capacity(hdr.mesh_count as usize);
        let mut aabb_min = [f32::MAX; 3];
        let mut aabb_max = [f32::MIN; 3];
        let mut max_vertex_count = 0usize;
        let mut total_index_count = 0usize;

        for i in 0..hdr.mesh_count as usize {
            let s = parse_mesh(&blob, hdr.meshes_offset as usize + i * mesh_stride);
            let vc = s.vertex_count as usize;
            let ic = s.index_count as usize;

            for k in 0..3 {
                aabb_min[k] = aabb_min[k].min(s.aabb_min[k]);
                aabb_max[k] = aabb_max[k].max(s.aabb_max[k]);
            }
            max_vertex_count = max_vertex_count.max(vc);
            total_index_count += ic;

            meshes.push(MeshSoA {
                vertex_count: vc,
                index_count: ic,
                material_index: s.material_index as usize,
                pos_x: read_f32_vec(&blob, s.pos_x_off as usize, vc),
                pos_y: read_f32_vec(&blob, s.pos_y_off as usize, vc),
                pos_z: read_f32_vec(&blob, s.pos_z_off as usize, vc),
                norm_x: read_f32_vec(&blob, s.norm_x_off as usize, vc),
                norm_y: read_f32_vec(&blob, s.norm_y_off as usize, vc),
                norm_z: read_f32_vec(&blob, s.norm_z_off as usize, vc),
                tan_x: read_f32_vec(&blob, s.tan_x_off as usize, vc),
                tan_y: read_f32_vec(&blob, s.tan_y_off as usize, vc),
                tan_z: read_f32_vec(&blob, s.tan_z_off as usize, vc),
                tan_w: read_f32_vec(&blob, s.tan_w_off as usize, vc),
                uv_u: read_f32_vec(&blob, s.uv_u_off as usize, vc),
                uv_v: read_f32_vec(&blob, s.uv_v_off as usize, vc),
                indices: read_u32_vec(&blob, s.indices_off as usize, ic),
                aabb_min: s.aabb_min,
                aabb_max: s.aabb_max,
            });
        }

        // Lights
        let light_stride = core::mem::size_of::<RbSceneLight>();
        let mut lights = Vec::with_capacity(hdr.light_count as usize);
        for i in 0..hdr.light_count as usize {
            let s = parse_light(&blob, hdr.lights_offset as usize + i * light_stride);
            lights.push(Light {
                light_type: s.light_type,
                intensity: s.intensity,
                radius: s.radius,
                pos_or_dir: s.pos_or_dir,
                color: s.color,
            });
        }

        println!(
            "Loaded '{}': {} meshes, {} tris, {} mats, {} tex, {} lights ({:.2} MB)",
            path,
            meshes.len(),
            total_index_count / 3,
            materials.len(),
            textures.len(),
            lights.len(),
            blob.len() as f64 / (1024.0 * 1024.0)
        );

        Ok(Self {
            meshes,
            materials,
            textures,
            lights,
            max_vertex_count,
            total_index_count,
            aabb_min,
            aabb_max,
        })
    }
}
