//! Peak `unsafe` Rust software renderer (`rb-worker-rs-unsafe`).
//!
//! Unlocks every optimization unavailable in `#![forbid(unsafe_code)]`:
//!   - Raw pointers & unchecked indexing across tile targets, textures, bins, and triangles.
//!   - Explicit `core::arch::x86_64` SSE4.1 / AVX2 / FMA intrinsics (`_mm_fmadd_ps`,
//!     `_mm_rsqrt_ps` + Newton-Raphson, `_mm_rcp_ps`, `_mm_movemask_ps`, `_mm_blendv_ps`).
//!   - Hybrid AVX2 hardware gather anisotropic filtering (`_mm256_i32gather_epi32`)
//!     for `taps >= 5`, gathering all 8 taps' bilinear corners in parallel.
//!   - AVX2 8-wide FXAA with `_mm256_movemask_ps` flat-region fast skip, `trailing_zeros()`
//!     edge-only iteration, `_mm256_sqrt_ps` gamma, and single packed 256-bit SHM store.
//!   - 64B-aligned tile-major SoA targets (16 KB/tile, L1d-resident) & parallel 16-row clear.
//!   - Lock-free per-thread `GeomBinChunk` sub-arenas & const-generic shader specialization.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use std::time::Instant;

use rb_shared::math::{
    clamp_f32, clamp_i32, fast_floor_i32, fast_log2, lerp, max_f32, max_i32, min_f32, min_i32,
    saturate, Mat4, Vec3,
};
use rb_shared::protocol::{
    RbShmHeader, RB_LIGHT_DIRECTIONAL, RB_MAT_ALPHA_CUTOUT, RB_MAT_DOUBLE_SIDED, RB_PASS_ALPHA,
    RB_PASS_ANISO, RB_PASS_FXAA, RB_PASS_NORMALMAP,
};
use rb_shared::scene::{Scene, Texture, TextureMip};
use rb_shared::thread_pool::RbThreadPool;

use crate::math_simd::{
    horizontal_sum_i32x8, simd4_dot3, simd4_rcp, simd4_rsqrt, simd4_select, simd8_abs,
    simd8_clamp, store_gamma8_rgba_avx2,
};

pub const RB_TILE_SIZE: usize = 32;
pub const RB_TILE_SHIFT: usize = 5;
pub const RB_TILE_MASK: usize = 31;
pub const RB_TILE_PIXELS: usize = RB_TILE_SIZE * RB_TILE_SIZE;
pub const RB_BIN_BLOCK_TRIS: usize = 61;

const INV_255_FIXED16: f32 = 1.0 / (255.0 * 65536.0);
const NONE_IDX: u32 = u32::MAX;

#[derive(Clone, Copy, Default)]
pub struct RenderStats {
    pub clear_ns: u64,
    pub geom_ns: u64,
    pub raster_ns: u64,
    pub fxaa_ns: u64,
    pub total_ns: u64,
    pub arena_peak_bytes: u64,
    pub tris_submitted: u32,
    pub tris_surviving: u32,
}

#[derive(Clone, Copy, Default)]
struct ClipVert {
    cx: f32,
    cy: f32,
    cz: f32,
    cw: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    tx: f32,
    ty: f32,
    tz: f32,
    tw: f32,
    u: f32,
    v: f32,
}

#[derive(Clone, Copy, Default)]
struct ScreenTri {
    sx: [f32; 3],
    sy: [f32; 3],
    sz: [f32; 3],
    inv_w: [f32; 3],
    u_ow: [f32; 3],
    v_ow: [f32; 3],
    wx_ow: [f32; 3],
    wy_ow: [f32; 3],
    wz_ow: [f32; 3],
    nx_ow: [f32; 3],
    ny_ow: [f32; 3],
    nz_ow: [f32; 3],
    tx_ow: [f32; 3],
    ty_ow: [f32; 3],
    tz_ow: [f32; 3],
    tan_w: f32,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    inv_area: f32,
    min_z: f32,
    material_index: u32,
}

#[derive(Clone, Copy)]
struct TileBinNode {
    count: u32,
    indices: [u32; RB_BIN_BLOCK_TRIS],
    next: u32,
}

impl Default for TileBinNode {
    fn default() -> Self {
        Self {
            count: 0,
            indices: [0; RB_BIN_BLOCK_TRIS],
            next: NONE_IDX,
        }
    }
}

#[derive(Clone, Copy)]
struct TileBin {
    head: u32,
    tail: u32,
}

impl Default for TileBin {
    fn default() -> Self {
        Self {
            head: NONE_IDX,
            tail: NONE_IDX,
        }
    }
}

struct GeomBinChunk {
    tris: Vec<ScreenTri>,
    tri_count: usize,
    submitted: u32,
    nodes: Vec<TileBinNode>,
    node_count: usize,
    bins: Vec<TileBin>,
}

#[repr(align(64))]
struct TileTarget {
    depth: [f32; RB_TILE_PIXELS],
    cr: [f32; RB_TILE_PIXELS],
    cg: [f32; RB_TILE_PIXELS],
    cb: [f32; RB_TILE_PIXELS],
}

impl TileTarget {
    fn new() -> Self {
        Self {
            depth: [1.0; RB_TILE_PIXELS],
            cr: [0.0; RB_TILE_PIXELS],
            cg: [0.0; RB_TILE_PIXELS],
            cb: [0.0; RB_TILE_PIXELS],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct PreparedLight {
    light_type: u32,
    px: f32,
    py: f32,
    pz: f32,
    cr: f32,
    cg: f32,
    cb: f32,
    intensity: f32,
}

#[derive(Clone, Copy)]
struct AnisoParams {
    mip_level: usize,
    taps: i32,
    inv_taps: f32,
    step_u: f32,
    step_v: f32,
    start_u: f32,
    start_v: f32,
}

struct FxaaBandScratch {
    luma_0: Vec<f32>,
    luma_1: Vec<f32>,
    luma_2: Vec<f32>,
}

impl FxaaBandScratch {
    fn new(width: usize) -> Self {
        Self {
            luma_0: vec![0.0; width + 16],
            luma_1: vec![0.0; width + 16],
            luma_2: vec![0.0; width + 16],
        }
    }
}

pub struct RendererUnsafe {
    pub width: usize,
    pub height: usize,
    pub stride_pixels: usize,
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub tile_count: usize,
    pub chunk_count: usize,
    pub arena_peak_bytes: u64,

    tiles: Vec<TileTarget>,
    chunks: Vec<GeomBinChunk>,
    clip_x: Vec<f32>,
    clip_y: Vec<f32>,
    clip_z: Vec<f32>,
    clip_w: Vec<f32>,
    mesh_voff: Vec<usize>,
    lights: Vec<PreparedLight>,
    fxaa_bands: Vec<FxaaBandScratch>,
}

impl RendererUnsafe {
    pub fn new(
        scene: &Scene,
        width: usize,
        height: usize,
        stride_pixels: usize,
        thread_count: usize,
    ) -> Self {
        let tiles_x = (width + RB_TILE_SIZE - 1) >> RB_TILE_SHIFT;
        let tiles_y = (height + RB_TILE_SIZE - 1) >> RB_TILE_SHIFT;
        let tile_count = tiles_x * tiles_y;
        let chunk_count = thread_count.max(1);

        let mut total_verts = 0usize;
        let mut mesh_voff = Vec::with_capacity(scene.meshes.len());
        for m in &scene.meshes {
            mesh_voff.push(total_verts);
            total_verts += (m.vertex_count + 7) & !7;
        }

        let total_tris = scene.total_index_count / 3;
        let max_tris = total_tris * 2 + 1024;
        let tri_cap = (max_tris + chunk_count - 1) / chunk_count + 256;
        let node_cap = (tri_cap * 6) / RB_BIN_BLOCK_TRIS + tile_count * 2 + 256;

        let mut tiles = Vec::with_capacity(tile_count);
        for _ in 0..tile_count {
            tiles.push(TileTarget::new());
        }

        let mut chunks = Vec::with_capacity(chunk_count);
        for _ in 0..chunk_count {
            chunks.push(GeomBinChunk {
                tris: vec![ScreenTri::default(); tri_cap],
                tri_count: 0,
                submitted: 0,
                nodes: vec![TileBinNode::default(); node_cap],
                node_count: 0,
                bins: vec![TileBin::default(); tile_count],
            });
        }

        let fxaa_band_count = (height + 15) / 16;
        let mut fxaa_bands = Vec::with_capacity(fxaa_band_count);
        for _ in 0..fxaa_band_count {
            fxaa_bands.push(FxaaBandScratch::new(width));
        }

        let peak = (tile_count * std::mem::size_of::<TileTarget>()
            + chunk_count
                * (tri_cap * std::mem::size_of::<ScreenTri>()
                    + node_cap * std::mem::size_of::<TileBinNode>()
                    + tile_count * std::mem::size_of::<TileBin>())
            + total_verts * 16) as u64;

        Self {
            width,
            height,
            stride_pixels,
            tiles_x,
            tiles_y,
            tile_count,
            chunk_count,
            arena_peak_bytes: peak,
            tiles,
            chunks,
            clip_x: vec![0.0; total_verts.max(8)],
            clip_y: vec![0.0; total_verts.max(8)],
            clip_z: vec![0.0; total_verts.max(8)],
            clip_w: vec![0.0; total_verts.max(8)],
            mesh_voff,
            lights: vec![PreparedLight::default(); scene.lights.len()],
            fxaa_bands,
        }
    }

    pub fn render_frame(
        &mut self,
        scene: &Scene,
        hdr: &RbShmHeader,
        pool: &RbThreadPool,
        dst_u32: &mut [u32],
    ) -> RenderStats {
        let t0 = Instant::now();
        let pass_flags = hdr.pass_flags;
        let width = self.width;
        let height = self.height;
        let tiles_x = self.tiles_x;
        let stride_pixels = self.stride_pixels;

        // 1. Tile clear is fused into Pass 4-6 rasterize_tile (zero extra pool wake, L1d-hot!)
        let inv_h = if height > 1 {
            1.0 / (height - 1) as f32
        } else {
            0.0
        };
        let tiles_y = self.tiles_y;
        let t_clear = t0;

        // 2. Build camera matrices & transform all meshes into flat clip SoA arrays
        let aspect = width as f32 / height.max(1) as f32;
        let view = Mat4::look_at(
            Vec3::new(hdr.cam_pos[0], hdr.cam_pos[1], hdr.cam_pos[2]),
            Vec3::new(hdr.cam_target[0], hdr.cam_target[1], hdr.cam_target[2]),
            Vec3::new(hdr.cam_up[0], hdr.cam_up[1], hdr.cam_up[2]),
        );
        let proj = Mat4::perspective(hdr.fov_y_rad, aspect, 0.1, 100.0);
        let vp = proj.mul(&view);
        unsafe {
            transform_all_meshes_avx2(
                scene,
                &vp,
                &self.mesh_voff,
                &mut self.clip_x,
                &mut self.clip_y,
                &mut self.clip_z,
                &mut self.clip_w,
            );
        }

        // 3. Fused lock-free chunked geom_bin
        let chunk_count = self.chunk_count;
        let clip_x = &self.clip_x;
        let clip_y = &self.clip_y;
        let clip_z = &self.clip_z;
        let clip_w = &self.clip_w;
        let mesh_voff = &self.mesh_voff;
        pool.parallel_for_slice_mut(&mut self.chunks, |ci, ch| {
            unsafe {
                geom_bin_chunk(
                    ch,
                    scene,
                    ci,
                    chunk_count,
                    width,
                    height,
                    tiles_x,
                    tiles_y,
                    clip_x,
                    clip_y,
                    clip_z,
                    clip_w,
                    mesh_voff,
                );
            }
        });

        let mut tris_submitted = 0u32;
        let mut tris_surviving = 0u32;
        for ch in &self.chunks {
            tris_submitted += ch.submitted;
            tris_surviving += ch.tri_count as u32;
        }
        let t_geom = Instant::now();

        // Prepare lights once per frame
        let cam_pos = Vec3::new(hdr.cam_pos[0], hdr.cam_pos[1], hdr.cam_pos[2]);
        for (dst, src) in self.lights.iter_mut().zip(scene.lights.iter()) {
            dst.light_type = src.light_type;
            dst.cr = src.color[0];
            dst.cg = src.color[1];
            dst.cb = src.color[2];
            dst.intensity = src.intensity;
            if src.light_type == RB_LIGHT_DIRECTIONAL {
                let lx = src.pos_or_dir[0];
                let ly = src.pos_or_dir[1];
                let lz = src.pos_or_dir[2];
                let l2 = lx * lx + ly * ly + lz * lz;
                let inv = if l2 > 1e-12 { 1.0 / l2.sqrt() } else { 0.0 };
                dst.px = lx * inv;
                dst.py = ly * inv;
                dst.pz = lz * inv;
            } else {
                dst.px = src.pos_or_dir[0];
                dst.py = src.pos_or_dir[1];
                dst.pz = src.pos_or_dir[2];
            }
        }

        // 4-6. Tile-parallel 2x2 quad rasterization + hybrid AVX2 gather aniso + normal map + lighting
        let chunks = &self.chunks;
        let lights = &self.lights;
        pool.parallel_for_slice_mut(&mut self.tiles, |ti, tile| {
            let row_idx = ti / tiles_x;
            let y_base = row_idx * RB_TILE_SIZE;
            let ty_end = (height.saturating_sub(y_base)).min(RB_TILE_SIZE);
            unsafe {
                clear_tile_avx2(tile, y_base, ty_end, inv_h);
                rasterize_single_tile(
                    tile,
                    scene,
                    chunks,
                    lights,
                    cam_pos,
                    ti,
                    width,
                    height,
                    tiles_x,
                    pass_flags,
                );
            }
        });
        let t_raster = Instant::now();

        // 7. Parallel 16-row AVX2 8-wide rolling-luma FXAA -> direct packed 256-bit SHM store
        let tiles = &self.tiles;
        let enable_fxaa = (pass_flags & RB_PASS_FXAA) != 0;
        let dst_ptr = dst_u32.as_mut_ptr() as usize;
        let dst_len = dst_u32.len();
        pool.parallel_for_slice_mut(&mut self.fxaa_bands, |band_idx, scratch| {
            let y0 = band_idx * 16;
            let y1 = (y0 + 16).min(height);
            let off = y0 * stride_pixels;
            let count = ((y1 - y0) * stride_pixels).min(dst_len.saturating_sub(off));
            unsafe {
                let out_band = std::slice::from_raw_parts_mut((dst_ptr as *mut u32).add(off), count);
                fxaa_band_avx2(
                    tiles,
                    out_band,
                    scratch,
                    y0,
                    y1,
                    width,
                    height,
                    tiles_x,
                    stride_pixels,
                    enable_fxaa,
                );
            }
        });
        let t_fxaa = Instant::now();

        RenderStats {
            clear_ns: (t_clear - t0).as_nanos() as u64,
            geom_ns: (t_geom - t_clear).as_nanos() as u64,
            raster_ns: (t_raster - t_geom).as_nanos() as u64,
            fxaa_ns: (t_fxaa - t_raster).as_nanos() as u64,
            total_ns: (t_fxaa - t0).as_nanos() as u64,
            arena_peak_bytes: self.arena_peak_bytes,
            tris_submitted,
            tris_surviving,
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn clear_tile_avx2(tile: &mut TileTarget, y_base: usize, ty_end: usize, inv_h: f32) {
    let v_one = _mm256_set1_ps(1.0);
    let dp = tile.depth.as_mut_ptr();
    let rp = tile.cr.as_mut_ptr();
    let gp = tile.cg.as_mut_ptr();
    let bp = tile.cb.as_mut_ptr();
    for ly in 0..ty_end {
        let t = (y_base + ly) as f32 * inv_h;
        let vr = _mm256_set1_ps(0.06 + 0.16 * t);
        let vg = _mm256_set1_ps(0.09 + 0.17 * t);
        let vb = _mm256_set1_ps(0.16 + 0.18 * t);
        let row = ly << RB_TILE_SHIFT;
        for x in (0..RB_TILE_SIZE).step_by(8) {
            let off = row + x;
            _mm256_store_ps(dp.add(off), v_one);
            _mm256_store_ps(rp.add(off), vr);
            _mm256_store_ps(gp.add(off), vg);
            _mm256_store_ps(bp.add(off), vb);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn transform_all_meshes_avx2(
    scene: &Scene,
    vp: &Mat4,
    mesh_voff: &[usize],
    clip_x: &mut [f32],
    clip_y: &mut [f32],
    clip_z: &mut [f32],
    clip_w: &mut [f32],
) {
    let m = &vp.m;
    let m0 = _mm256_set1_ps(m[0]);
    let m4 = _mm256_set1_ps(m[4]);
    let m8 = _mm256_set1_ps(m[8]);
    let m12 = _mm256_set1_ps(m[12]);

    let m1 = _mm256_set1_ps(m[1]);
    let m5 = _mm256_set1_ps(m[5]);
    let m9 = _mm256_set1_ps(m[9]);
    let m13 = _mm256_set1_ps(m[13]);

    let m2 = _mm256_set1_ps(m[2]);
    let m6 = _mm256_set1_ps(m[6]);
    let m10 = _mm256_set1_ps(m[10]);
    let m14 = _mm256_set1_ps(m[14]);

    let m3 = _mm256_set1_ps(m[3]);
    let m7 = _mm256_set1_ps(m[7]);
    let m11 = _mm256_set1_ps(m[11]);
    let m15 = _mm256_set1_ps(m[15]);

    for (mi, mesh) in scene.meshes.iter().enumerate() {
        let vc = mesh.vertex_count;
        let voff = *mesh_voff.get_unchecked(mi);
        let px = mesh.pos_x.as_ptr();
        let py = mesh.pos_y.as_ptr();
        let pz = mesh.pos_z.as_ptr();
        let cx = clip_x.as_mut_ptr().add(voff);
        let cy = clip_y.as_mut_ptr().add(voff);
        let cz = clip_z.as_mut_ptr().add(voff);
        let cw = clip_w.as_mut_ptr().add(voff);

        let mut vi = 0usize;
        while vi + 8 <= vc {
            let vx = _mm256_loadu_ps(px.add(vi));
            let vy = _mm256_loadu_ps(py.add(vi));
            let vz = _mm256_loadu_ps(pz.add(vi));
            _mm256_storeu_ps(cx.add(vi), _mm256_fmadd_ps(m0, vx, _mm256_fmadd_ps(m4, vy, _mm256_fmadd_ps(m8, vz, m12))));
            _mm256_storeu_ps(cy.add(vi), _mm256_fmadd_ps(m1, vx, _mm256_fmadd_ps(m5, vy, _mm256_fmadd_ps(m9, vz, m13))));
            _mm256_storeu_ps(cz.add(vi), _mm256_fmadd_ps(m2, vx, _mm256_fmadd_ps(m6, vy, _mm256_fmadd_ps(m10, vz, m14))));
            _mm256_storeu_ps(cw.add(vi), _mm256_fmadd_ps(m3, vx, _mm256_fmadd_ps(m7, vy, _mm256_fmadd_ps(m11, vz, m15))));
            vi += 8;
        }
        while vi < vc {
            let vx = *px.add(vi);
            let vy = *py.add(vi);
            let vz = *pz.add(vi);
            *cx.add(vi) = m[0] * vx + m[4] * vy + m[8] * vz + m[12];
            *cy.add(vi) = m[1] * vx + m[5] * vy + m[9] * vz + m[13];
            *cz.add(vi) = m[2] * vx + m[6] * vy + m[10] * vz + m[14];
            *cw.add(vi) = m[3] * vx + m[7] * vy + m[11] * vz + m[15];
            vi += 1;
        }
    }
}

#[inline(always)]
fn clip_tri_near_plane(in_v: &[ClipVert; 3], out_v: &mut [ClipVert; 4]) -> usize {
    const Z_NEAR: f32 = 0.1;
    let mut out_n = 0usize;
    for i in 0..3 {
        let cur = in_v[i];
        let prev = in_v[(i + 2) % 3];
        let cur_in = cur.cw >= Z_NEAR && cur.cz >= 0.0;
        let prev_in = prev.cw >= Z_NEAR && prev.cz >= 0.0;

        if cur_in != prev_in {
            let d_prev = prev.cw - Z_NEAR;
            let d_cur = cur.cw - Z_NEAR;
            let denom = d_prev - d_cur;
            let t = if denom.abs() > 1e-6 {
                saturate(d_prev / denom)
            } else {
                0.0
            };
            if out_n < 4 {
                out_v[out_n] = ClipVert {
                    cx: lerp(prev.cx, cur.cx, t),
                    cy: lerp(prev.cy, cur.cy, t),
                    cz: lerp(prev.cz, cur.cz, t),
                    cw: lerp(prev.cw, cur.cw, t),
                    wx: lerp(prev.wx, cur.wx, t),
                    wy: lerp(prev.wy, cur.wy, t),
                    wz: lerp(prev.wz, cur.wz, t),
                    nx: lerp(prev.nx, cur.nx, t),
                    ny: lerp(prev.ny, cur.ny, t),
                    nz: lerp(prev.nz, cur.nz, t),
                    tx: lerp(prev.tx, cur.tx, t),
                    ty: lerp(prev.ty, cur.ty, t),
                    tz: lerp(prev.tz, cur.tz, t),
                    tw: prev.tw,
                    u: lerp(prev.u, cur.u, t),
                    v: lerp(prev.v, cur.v, t),
                };
                out_n += 1;
            }
        }
        if cur_in && out_n < 4 {
            out_v[out_n] = cur;
            out_n += 1;
        }
    }
    out_n
}

#[inline(always)]
unsafe fn tile_bin_push(ch: &mut GeomBinChunk, tile_idx: usize, tri_idx: u32) {
    let bin = ch.bins.get_unchecked_mut(tile_idx);
    let mut tail = bin.tail;
    let need_node = if tail == NONE_IDX {
        true
    } else {
        ch.nodes.get_unchecked(tail as usize).count as usize >= RB_BIN_BLOCK_TRIS
    };
    if need_node {
        if ch.node_count >= ch.nodes.len() {
            return;
        }
        let ni = ch.node_count as u32;
        ch.node_count += 1;
        let node = ch.nodes.get_unchecked_mut(ni as usize);
        node.count = 0;
        node.next = NONE_IDX;
        if tail == NONE_IDX {
            bin.head = ni;
        } else {
            ch.nodes.get_unchecked_mut(tail as usize).next = ni;
        }
        bin.tail = ni;
        tail = ni;
    }
    let node = ch.nodes.get_unchecked_mut(tail as usize);
    let c = node.count as usize;
    *node.indices.get_unchecked_mut(c) = tri_idx;
    node.count = (c + 1) as u32;
}

#[inline(always)]
unsafe fn setup_and_bin_tri(
    ch: &mut GeomBinChunk,
    verts: &[ClipVert; 3],
    width: usize,
    height: usize,
    tiles_x: usize,
    tiles_y: usize,
    mat_idx: u32,
    double_sided: bool,
) {
    if ch.tri_count >= ch.tris.len() {
        return;
    }
    let fw = width as f32;
    let fh = height as f32;
    let iw0 = 1.0 / verts[0].cw;
    let iw1 = 1.0 / verts[1].cw;
    let iw2 = 1.0 / verts[2].cw;

    let sx0 = (verts[0].cx * iw0 * 0.5 + 0.5) * fw;
    let sy0 = (1.0 - (verts[0].cy * iw0 * 0.5 + 0.5)) * fh;
    let sz0 = verts[0].cz * iw0;

    let sx1 = (verts[1].cx * iw1 * 0.5 + 0.5) * fw;
    let sy1 = (1.0 - (verts[1].cy * iw1 * 0.5 + 0.5)) * fh;
    let sz1 = verts[1].cz * iw1;

    let sx2 = (verts[2].cx * iw2 * 0.5 + 0.5) * fw;
    let sy2 = (1.0 - (verts[2].cy * iw2 * 0.5 + 0.5)) * fh;
    let sz2 = verts[2].cz * iw2;

    let area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
    if !double_sided && area2 >= 0.0 {
        return;
    }
    if area2.abs() < 1e-4 {
        return;
    }

    let fmin_x = min_f32(sx0, min_f32(sx1, sx2));
    let fmax_x = max_f32(sx0, max_f32(sx1, sx2));
    let fmin_y = min_f32(sy0, min_f32(sy1, sy2));
    let fmax_y = max_f32(sy0, max_f32(sy1, sy2));
    if fmax_x < 0.0 || fmin_x >= fw || fmax_y < 0.0 || fmin_y >= fh {
        return;
    }

    let min_x = max_i32(0, fast_floor_i32(fmin_x) & !1);
    let min_y = max_i32(0, fast_floor_i32(fmin_y) & !1);
    let max_x = min_i32(width as i32 - 1, fmax_x.ceil() as i32);
    let max_y = min_i32(height as i32 - 1, fmax_y.ceil() as i32);
    if min_x > max_x || min_y > max_y {
        return;
    }

    let ti = ch.tri_count;
    *ch.tris.get_unchecked_mut(ti) = ScreenTri {
        sx: [sx0, sx1, sx2],
        sy: [sy0, sy1, sy2],
        sz: [sz0, sz1, sz2],
        inv_w: [iw0, iw1, iw2],
        u_ow: [verts[0].u * iw0, verts[1].u * iw1, verts[2].u * iw2],
        v_ow: [verts[0].v * iw0, verts[1].v * iw1, verts[2].v * iw2],
        wx_ow: [verts[0].wx * iw0, verts[1].wx * iw1, verts[2].wx * iw2],
        wy_ow: [verts[0].wy * iw0, verts[1].wy * iw1, verts[2].wy * iw2],
        wz_ow: [verts[0].wz * iw0, verts[1].wz * iw1, verts[2].wz * iw2],
        nx_ow: [verts[0].nx * iw0, verts[1].nx * iw1, verts[2].nx * iw2],
        ny_ow: [verts[0].ny * iw0, verts[1].ny * iw1, verts[2].ny * iw2],
        nz_ow: [verts[0].nz * iw0, verts[1].nz * iw1, verts[2].nz * iw2],
        tx_ow: [verts[0].tx * iw0, verts[1].tx * iw1, verts[2].tx * iw2],
        ty_ow: [verts[0].ty * iw0, verts[1].ty * iw1, verts[2].ty * iw2],
        tz_ow: [verts[0].tz * iw0, verts[1].tz * iw1, verts[2].tz * iw2],
        tan_w: verts[0].tw,
        min_x,
        max_x,
        min_y,
        max_y,
        inv_area: 1.0 / area2,
        min_z: min_f32(sz0, min_f32(sz1, sz2)),
        material_index: mat_idx,
    };
    ch.tri_count = ti + 1;

    let tx0 = clamp_i32(min_x >> RB_TILE_SHIFT, 0, tiles_x as i32 - 1) as usize;
    let tx1 = clamp_i32(max_x >> RB_TILE_SHIFT, 0, tiles_x as i32 - 1) as usize;
    let ty0 = clamp_i32(min_y >> RB_TILE_SHIFT, 0, tiles_y as i32 - 1) as usize;
    let ty1 = clamp_i32(max_y >> RB_TILE_SHIFT, 0, tiles_y as i32 - 1) as usize;

    let tid = ti as u32;
    for ty in ty0..=ty1 {
        let row = ty * tiles_x;
        for tx in tx0..=tx1 {
            tile_bin_push(ch, row + tx, tid);
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn geom_bin_chunk(
    ch: &mut GeomBinChunk,
    scene: &Scene,
    chunk_idx: usize,
    chunk_count: usize,
    width: usize,
    height: usize,
    tiles_x: usize,
    tiles_y: usize,
    clip_x: &[f32],
    clip_y: &[f32],
    clip_z: &[f32],
    clip_w: &[f32],
    mesh_voff: &[usize],
) {
    const Z_NEAR: f32 = 0.1;
    ch.tri_count = 0;
    ch.node_count = 0;
    ch.submitted = 0;
    for b in ch.bins.iter_mut() {
        b.head = NONE_IDX;
        b.tail = NONE_IDX;
    }

    let total_tris = scene.total_index_count / 3;
    let per_chunk = (total_tris + chunk_count - 1) / chunk_count;
    let t_start = chunk_idx * per_chunk;
    let t_end = (t_start + per_chunk).min(total_tris);
    let fw = width as f32;
    let fh = height as f32;

    let mut g_tri = 0usize;
    let mut submitted = 0u32;
    let mut cv_out = [ClipVert::default(); 4];

    for (mi, mesh) in scene.meshes.iter().enumerate() {
        let mesh_tris = mesh.index_count / 3;
        let m_end = g_tri + mesh_tris;
        if m_end > t_start && g_tri < t_end {
            let local_t0 = t_start.saturating_sub(g_tri);
            let local_t1 = (t_end - g_tri).min(mesh_tris);
            let voff = *mesh_voff.get_unchecked(mi);
            let mat_idx = mesh.material_index as u32;
            let double_sided = (scene.materials.get_unchecked(mesh.material_index).flags
                & RB_MAT_DOUBLE_SIDED)
                != 0;
            let idx_ptr = mesh.indices.as_ptr();

            for lt in local_t0..local_t1 {
                submitted += 1;
                let ii = lt * 3;
                let i0 = *idx_ptr.add(ii) as usize;
                let i1 = *idx_ptr.add(ii + 1) as usize;
                let i2 = *idx_ptr.add(ii + 2) as usize;
                let c0 = voff + i0;
                let c1 = voff + i1;
                let c2 = voff + i2;

                let cw0 = *clip_w.get_unchecked(c0);
                let cw1 = *clip_w.get_unchecked(c1);
                let cw2 = *clip_w.get_unchecked(c2);
                let cz0 = *clip_z.get_unchecked(c0);
                let cz1 = *clip_z.get_unchecked(c1);
                let cz2 = *clip_z.get_unchecked(c2);

                if cw0 >= Z_NEAR
                    && cw1 >= Z_NEAR
                    && cw2 >= Z_NEAR
                    && cz0 >= 0.0
                    && cz1 >= 0.0
                    && cz2 >= 0.0
                {
                    let iw0 = 1.0 / cw0;
                    let iw1 = 1.0 / cw1;
                    let iw2 = 1.0 / cw2;
                    let sx0 = (*clip_x.get_unchecked(c0) * iw0 * 0.5 + 0.5) * fw;
                    let sy0 = (1.0 - (*clip_y.get_unchecked(c0) * iw0 * 0.5 + 0.5)) * fh;
                    let sx1 = (*clip_x.get_unchecked(c1) * iw1 * 0.5 + 0.5) * fw;
                    let sy1 = (1.0 - (*clip_y.get_unchecked(c1) * iw1 * 0.5 + 0.5)) * fh;
                    let sx2 = (*clip_x.get_unchecked(c2) * iw2 * 0.5 + 0.5) * fw;
                    let sy2 = (1.0 - (*clip_y.get_unchecked(c2) * iw2 * 0.5 + 0.5)) * fh;

                    let area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
                    if (!double_sided && area2 >= 0.0) || area2.abs() < 1e-4 {
                        continue;
                    }
                    let fmin_x = min_f32(sx0, min_f32(sx1, sx2));
                    let fmax_x = max_f32(sx0, max_f32(sx1, sx2));
                    let fmin_y = min_f32(sy0, min_f32(sy1, sy2));
                    let fmax_y = max_f32(sy0, max_f32(sy1, sy2));
                    if fmax_x < 0.0 || fmin_x >= fw || fmax_y < 0.0 || fmin_y >= fh {
                        continue;
                    }
                    let min_x = max_i32(0, fast_floor_i32(fmin_x) & !1);
                    let min_y = max_i32(0, fast_floor_i32(fmin_y) & !1);
                    let max_x = min_i32(width as i32 - 1, fmax_x.ceil() as i32);
                    let max_y = min_i32(height as i32 - 1, fmax_y.ceil() as i32);
                    if min_x > max_x || min_y > max_y || ch.tri_count >= ch.tris.len() {
                        continue;
                    }

                    let ti = ch.tri_count;
                    *ch.tris.get_unchecked_mut(ti) = ScreenTri {
                        sx: [sx0, sx1, sx2],
                        sy: [sy0, sy1, sy2],
                        sz: [cz0 * iw0, cz1 * iw1, cz2 * iw2],
                        inv_w: [iw0, iw1, iw2],
                        u_ow: [
                            *mesh.uv_u.get_unchecked(i0) * iw0,
                            *mesh.uv_u.get_unchecked(i1) * iw1,
                            *mesh.uv_u.get_unchecked(i2) * iw2,
                        ],
                        v_ow: [
                            *mesh.uv_v.get_unchecked(i0) * iw0,
                            *mesh.uv_v.get_unchecked(i1) * iw1,
                            *mesh.uv_v.get_unchecked(i2) * iw2,
                        ],
                        wx_ow: [
                            *mesh.pos_x.get_unchecked(i0) * iw0,
                            *mesh.pos_x.get_unchecked(i1) * iw1,
                            *mesh.pos_x.get_unchecked(i2) * iw2,
                        ],
                        wy_ow: [
                            *mesh.pos_y.get_unchecked(i0) * iw0,
                            *mesh.pos_y.get_unchecked(i1) * iw1,
                            *mesh.pos_y.get_unchecked(i2) * iw2,
                        ],
                        wz_ow: [
                            *mesh.pos_z.get_unchecked(i0) * iw0,
                            *mesh.pos_z.get_unchecked(i1) * iw1,
                            *mesh.pos_z.get_unchecked(i2) * iw2,
                        ],
                        nx_ow: [
                            *mesh.norm_x.get_unchecked(i0) * iw0,
                            *mesh.norm_x.get_unchecked(i1) * iw1,
                            *mesh.norm_x.get_unchecked(i2) * iw2,
                        ],
                        ny_ow: [
                            *mesh.norm_y.get_unchecked(i0) * iw0,
                            *mesh.norm_y.get_unchecked(i1) * iw1,
                            *mesh.norm_y.get_unchecked(i2) * iw2,
                        ],
                        nz_ow: [
                            *mesh.norm_z.get_unchecked(i0) * iw0,
                            *mesh.norm_z.get_unchecked(i1) * iw1,
                            *mesh.norm_z.get_unchecked(i2) * iw2,
                        ],
                        tx_ow: [
                            *mesh.tan_x.get_unchecked(i0) * iw0,
                            *mesh.tan_x.get_unchecked(i1) * iw1,
                            *mesh.tan_x.get_unchecked(i2) * iw2,
                        ],
                        ty_ow: [
                            *mesh.tan_y.get_unchecked(i0) * iw0,
                            *mesh.tan_y.get_unchecked(i1) * iw1,
                            *mesh.tan_y.get_unchecked(i2) * iw2,
                        ],
                        tz_ow: [
                            *mesh.tan_z.get_unchecked(i0) * iw0,
                            *mesh.tan_z.get_unchecked(i1) * iw1,
                            *mesh.tan_z.get_unchecked(i2) * iw2,
                        ],
                        tan_w: *mesh.tan_w.get_unchecked(i0),
                        min_x,
                        max_x,
                        min_y,
                        max_y,
                        inv_area: 1.0 / area2,
                        min_z: min_f32(cz0 * iw0, min_f32(cz1 * iw1, cz2 * iw2)),
                        material_index: mat_idx,
                    };
                    ch.tri_count = ti + 1;

                    let tx0 = clamp_i32(min_x >> RB_TILE_SHIFT, 0, tiles_x as i32 - 1) as usize;
                    let tx1 = clamp_i32(max_x >> RB_TILE_SHIFT, 0, tiles_x as i32 - 1) as usize;
                    let ty0 = clamp_i32(min_y >> RB_TILE_SHIFT, 0, tiles_y as i32 - 1) as usize;
                    let ty1 = clamp_i32(max_y >> RB_TILE_SHIFT, 0, tiles_y as i32 - 1) as usize;
                    let tid = ti as u32;
                    for ty in ty0..=ty1 {
                        let row = ty * tiles_x;
                        for tx in tx0..=tx1 {
                            tile_bin_push(ch, row + tx, tid);
                        }
                    }
                } else if !(cw0 < Z_NEAR && cw1 < Z_NEAR && cw2 < Z_NEAR) {
                    let mk = |vi: usize, ci: usize| ClipVert {
                        cx: *clip_x.get_unchecked(ci),
                        cy: *clip_y.get_unchecked(ci),
                        cz: *clip_z.get_unchecked(ci),
                        cw: *clip_w.get_unchecked(ci),
                        wx: *mesh.pos_x.get_unchecked(vi),
                        wy: *mesh.pos_y.get_unchecked(vi),
                        wz: *mesh.pos_z.get_unchecked(vi),
                        nx: *mesh.norm_x.get_unchecked(vi),
                        ny: *mesh.norm_y.get_unchecked(vi),
                        nz: *mesh.norm_z.get_unchecked(vi),
                        tx: *mesh.tan_x.get_unchecked(vi),
                        ty: *mesh.tan_y.get_unchecked(vi),
                        tz: *mesh.tan_z.get_unchecked(vi),
                        tw: *mesh.tan_w.get_unchecked(vi),
                        u: *mesh.uv_u.get_unchecked(vi),
                        v: *mesh.uv_v.get_unchecked(vi),
                    };
                    let in_v = [mk(i0, c0), mk(i1, c1), mk(i2, c2)];
                    let out_n = clip_tri_near_plane(&in_v, &mut cv_out);
                    if out_n >= 3 {
                        setup_and_bin_tri(ch, &[cv_out[0], cv_out[1], cv_out[2]], width, height, tiles_x, tiles_y, mat_idx, double_sided);
                    }
                    if out_n == 4 {
                        setup_and_bin_tri(ch, &[cv_out[0], cv_out[2], cv_out[3]], width, height, tiles_x, tiles_y, mat_idx, double_sided);
                    }
                }
            }
        }
        g_tri = m_end;
    }
    ch.submitted = submitted;
}

#[inline(always)]
fn compute_aniso_params(tex: &Texture, du_dx: f32, dv_dx: f32, du_dy: f32, dv_dy: f32, enable_aniso: bool) -> AnisoParams {
    if !enable_aniso || tex.mip_count <= 1 {
        return AnisoParams {
            mip_level: 0,
            taps: 1,
            inv_taps: 1.0,
            step_u: 0.0,
            step_v: 0.0,
            start_u: 0.0,
            start_v: 0.0,
        };
    }
    let fw = tex.width as f32;
    let fh = tex.height as f32;
    let dux = du_dx * fw;
    let dvx = dv_dx * fh;
    let duy = du_dy * fw;
    let dvy = dv_dy * fh;
    let len_x_sq = dux * dux + dvx * dvx;
    let len_y_sq = duy * duy + dvy * dvy;

    let (maj_sq, min_sq, maj_du, maj_dv) = if len_x_sq >= len_y_sq {
        (len_x_sq, len_y_sq, du_dx, dv_dx)
    } else {
        (len_y_sq, len_x_sq, du_dy, dv_dy)
    };
    let maj_len = maj_sq.max(1e-6).sqrt();
    let min_len = min_sq.max(1e-6).sqrt();
    let ratio = (maj_len / min_len).min(8.0);
    let taps = clamp_i32((ratio + 0.9999) as i32, 1, 8);
    let inv_taps = 1.0 / taps as f32;
    let eff_min = max_f32(maj_len * inv_taps, min_len);
    let lod_f = max_f32(0.0, fast_log2(eff_min.max(1.0)));
    let step_u = maj_du * inv_taps;
    let step_v = maj_dv * inv_taps;

    AnisoParams {
        mip_level: clamp_i32(lod_f as i32, 0, tex.mip_count as i32 - 1) as usize,
        taps,
        inv_taps,
        step_u,
        step_v,
        start_u: -maj_du * 0.5 + step_u * 0.5,
        start_v: -maj_dv * 0.5 + step_v * 0.5,
    }
}

#[inline(always)]
unsafe fn sample_mip_bilinear(mip: &TextureMip, u: f32, v: f32) -> (f32, f32, f32, f32) {
    let mw = mip.width as i32;
    let mh = mip.height as i32;
    let fx = u * mw as f32 - 0.5;
    let fy = v * mh as f32 - 0.5;
    let ix = fast_floor_i32(fx);
    let iy = fast_floor_i32(fy);
    let tx = ((fx - ix as f32) * 256.0) as i32;
    let ty = ((fy - iy as f32) * 256.0) as i32;
    let om_tx = 256 - tx;
    let om_ty = 256 - ty;

    let (x0, x1, r0, r1) = if mip.w_mask != 0 && mip.h_mask != 0 {
        let ws = mip.w_shift;
        (
            (ix & mip.w_mask) as usize,
            ((ix + 1) & mip.w_mask) as usize,
            ((iy & mip.h_mask) as usize) << ws,
            (((iy + 1) & mip.h_mask) as usize) << ws,
        )
    } else {
        let xm0 = ix.rem_euclid(mw) as usize;
        let ym0 = iy.rem_euclid(mh) as usize;
        let w = mip.width;
        (xm0, (xm0 + 1) % w, ym0 * w, ((ym0 + 1) % mip.height) * w)
    };

    let p = mip.pixels.as_ptr();
    let c00 = *p.add(r0 + x0);
    let c10 = *p.add(r0 + x1);
    let c01 = *p.add(r1 + x0);
    let c11 = *p.add(r1 + x1);

    let w00 = om_tx * om_ty;
    let w10 = tx * om_ty;
    let w01 = om_tx * ty;
    let w11 = tx * ty;

    let r = (c00 & 255) as i32 * w00 + (c10 & 255) as i32 * w10 + (c01 & 255) as i32 * w01 + (c11 & 255) as i32 * w11;
    let g = ((c00 >> 8) & 255) as i32 * w00 + ((c10 >> 8) & 255) as i32 * w10 + ((c01 >> 8) & 255) as i32 * w01 + ((c11 >> 8) & 255) as i32 * w11;
    let b = ((c00 >> 16) & 255) as i32 * w00 + ((c10 >> 16) & 255) as i32 * w10 + ((c01 >> 16) & 255) as i32 * w01 + ((c11 >> 16) & 255) as i32 * w11;
    let a = (c00 >> 24) as i32 * w00 + (c10 >> 24) as i32 * w10 + (c01 >> 24) as i32 * w01 + (c11 >> 24) as i32 * w11;

    (
        r as f32 * INV_255_FIXED16,
        g as f32 * INV_255_FIXED16,
        b as f32 * INV_255_FIXED16,
        a as f32 * INV_255_FIXED16,
    )
}

/// Hybrid AVX2 hardware gather anisotropic sampler for `taps >= 5` on power-of-2 mips!
#[target_feature(enable = "avx2,fma")]
unsafe fn sample_aniso_avx2_gather(mip: &TextureMip, u: f32, v: f32, ap: AnisoParams) -> (f32, f32, f32, f32) {
    let taps = ap.taps;
    let mw = mip.width as f32;
    let mh = mip.height as f32;
    let lane_idx = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let active_mask = _mm256_castps_si256(_mm256_cmp_ps(lane_idx, _mm256_set1_ps(taps as f32), _CMP_LT_OQ));

    let fx = _mm256_fmadd_ps(_mm256_set1_ps(ap.step_u * mw), lane_idx, _mm256_set1_ps((u + ap.start_u) * mw - 0.5));
    let fy = _mm256_fmadd_ps(_mm256_set1_ps(ap.step_v * mh), lane_idx, _mm256_set1_ps((v + ap.start_v) * mh - 0.5));

    let fix = _mm256_floor_ps(fx);
    let fiy = _mm256_floor_ps(fy);
    let ix = _mm256_cvtps_epi32(fix);
    let iy = _mm256_cvtps_epi32(fiy);

    let v_256f = _mm256_set1_ps(256.0);
    let tx = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(fx, fix), v_256f));
    let ty = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(fy, fiy), v_256f));
    let v_256i = _mm256_set1_epi32(256);
    let om_tx = _mm256_sub_epi32(v_256i, tx);
    let om_ty = _mm256_sub_epi32(v_256i, ty);

    let v_one = _mm256_set1_epi32(1);
    let v_wm = _mm256_set1_epi32(mip.w_mask);
    let v_hm = _mm256_set1_epi32(mip.h_mask);
    let ws = mip.w_shift as i32;

    let x0 = _mm256_and_si256(ix, v_wm);
    let x1 = _mm256_and_si256(_mm256_add_epi32(ix, v_one), v_wm);
    let r0 = _mm256_sllv_epi32(_mm256_and_si256(iy, v_hm), _mm256_set1_epi32(ws));
    let r1 = _mm256_sllv_epi32(_mm256_and_si256(_mm256_add_epi32(iy, v_one), v_hm), _mm256_set1_epi32(ws));

    let base = mip.pixels.as_ptr() as *const i32;
    let zero = _mm256_setzero_si256();
    let c00 = _mm256_mask_i32gather_epi32(zero, base, _mm256_add_epi32(r0, x0), active_mask, 4);
    let c10 = _mm256_mask_i32gather_epi32(zero, base, _mm256_add_epi32(r0, x1), active_mask, 4);
    let c01 = _mm256_mask_i32gather_epi32(zero, base, _mm256_add_epi32(r1, x0), active_mask, 4);
    let c11 = _mm256_mask_i32gather_epi32(zero, base, _mm256_add_epi32(r1, x1), active_mask, 4);

    let w00 = _mm256_and_si256(_mm256_mullo_epi32(om_tx, om_ty), active_mask);
    let w10 = _mm256_and_si256(_mm256_mullo_epi32(tx, om_ty), active_mask);
    let w01 = _mm256_and_si256(_mm256_mullo_epi32(om_tx, ty), active_mask);
    let w11 = _mm256_and_si256(_mm256_mullo_epi32(tx, ty), active_mask);

    let ff = _mm256_set1_epi32(0xFF);
    let acc_r = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_and_si256(c00, ff), w00), _mm256_mullo_epi32(_mm256_and_si256(c10, ff), w10)),
        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_and_si256(c01, ff), w01), _mm256_mullo_epi32(_mm256_and_si256(c11, ff), w11)),
    );
    let acc_g = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(c00, 8), ff), w00), _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(c10, 8), ff), w10)),
        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(c01, 8), ff), w01), _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(c11, 8), ff), w11)),
    );
    let acc_b = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(c00, 16), ff), w00), _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(c10, 16), ff), w10)),
        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(c01, 16), ff), w01), _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(c11, 16), ff), w11)),
    );
    let acc_a = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(c00, 24), w00), _mm256_mullo_epi32(_mm256_srli_epi32(c10, 24), w10)),
        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(c01, 24), w01), _mm256_mullo_epi32(_mm256_srli_epi32(c11, 24), w11)),
    );

    let sc = ap.inv_taps * INV_255_FIXED16;
    (
        horizontal_sum_i32x8(acc_r) as f32 * sc,
        horizontal_sum_i32x8(acc_g) as f32 * sc,
        horizontal_sum_i32x8(acc_b) as f32 * sc,
        horizontal_sum_i32x8(acc_a) as f32 * sc,
    )
}

#[inline(always)]
unsafe fn sample_texture_aniso(tex: &Texture, u: f32, v: f32, ap: AnisoParams) -> (f32, f32, f32, f32) {
    let mip_idx = ap.mip_level.min(tex.mip_count - 1);
    let mip = tex.mips.get_unchecked(mip_idx);
    if ap.taps == 1 {
        return sample_mip_bilinear(mip, u, v);
    }
    if ap.taps >= 5 && mip.w_mask != 0 && mip.h_mask != 0 {
        return sample_aniso_avx2_gather(mip, u, v, ap);
    }
    let mw = mip.width as f32;
    let mh = mip.height as f32;
    let mut fx = (u + ap.start_u) * mw - 0.5;
    let mut fy = (v + ap.start_v) * mh - 0.5;
    let dfx = ap.step_u * mw;
    let dfy = ap.step_v * mh;
    let mut acc_r = 0i32;
    let mut acc_g = 0i32;
    let mut acc_b = 0i32;
    let mut acc_a = 0i32;
    let p = mip.pixels.as_ptr();

    for _ in 0..ap.taps {
        let ix = fast_floor_i32(fx);
        let iy = fast_floor_i32(fy);
        let tx = ((fx - ix as f32) * 256.0) as i32;
        let ty = ((fy - iy as f32) * 256.0) as i32;
        let om_tx = 256 - tx;
        let om_ty = 256 - ty;
        let (x0, x1, r0, r1) = if mip.w_mask != 0 && mip.h_mask != 0 {
            let ws = mip.w_shift;
            (
                (ix & mip.w_mask) as usize,
                ((ix + 1) & mip.w_mask) as usize,
                ((iy & mip.h_mask) as usize) << ws,
                (((iy + 1) & mip.h_mask) as usize) << ws,
            )
        } else {
            let xm0 = ix.rem_euclid(mip.width as i32) as usize;
            let ym0 = iy.rem_euclid(mip.height as i32) as usize;
            (xm0, (xm0 + 1) % mip.width, ym0 * mip.width, ((ym0 + 1) % mip.height) * mip.width)
        };
        let c00 = *p.add(r0 + x0);
        let c10 = *p.add(r0 + x1);
        let c01 = *p.add(r1 + x0);
        let c11 = *p.add(r1 + x1);
        let w00 = om_tx * om_ty;
        let w10 = tx * om_ty;
        let w01 = om_tx * ty;
        let w11 = tx * ty;
        acc_r += (c00 & 255) as i32 * w00 + (c10 & 255) as i32 * w10 + (c01 & 255) as i32 * w01 + (c11 & 255) as i32 * w11;
        acc_g += ((c00 >> 8) & 255) as i32 * w00 + ((c10 >> 8) & 255) as i32 * w10 + ((c01 >> 8) & 255) as i32 * w01 + ((c11 >> 8) & 255) as i32 * w11;
        acc_b += ((c00 >> 16) & 255) as i32 * w00 + ((c10 >> 16) & 255) as i32 * w10 + ((c01 >> 16) & 255) as i32 * w01 + ((c11 >> 16) & 255) as i32 * w11;
        acc_a += (c00 >> 24) as i32 * w00 + (c10 >> 24) as i32 * w10 + (c01 >> 24) as i32 * w01 + (c11 >> 24) as i32 * w11;
        fx += dfx;
        fy += dfy;
    }
    let sc = ap.inv_taps * INV_255_FIXED16;
    (acc_r as f32 * sc, acc_g as f32 * sc, acc_b as f32 * sc, acc_a as f32 * sc)
}

const RB_VIS_EMPTY: u32 = u32::MAX;

#[target_feature(enable = "avx2,fma")]
unsafe fn compute_tile_max_z(depth: &[f32; RB_TILE_PIXELS]) -> f32 {
    let mut v_max = _mm256_setzero_ps();
    let ptr = depth.as_ptr();
    let mut i = 0usize;
    while i < RB_TILE_PIXELS {
        v_max = _mm256_max_ps(v_max, _mm256_loadu_ps(ptr.add(i)));
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), v_max);
    let mut m = tmp[0];
    for &v in &tmp[1..] {
        if v > m { m = v; }
    }
    m
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn vis_write_tri<const HAS_ALBEDO: bool, const ALPHA_CUT: bool>(
    depth: &mut [f32; RB_TILE_PIXELS],
    vis: &mut [u32; RB_TILE_PIXELS],
    scene: &Scene,
    tri: &ScreenTri,
    vis_id: u32,
    tile_x0: i32,
    tile_y0: i32,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    use_aniso: bool,
    unfilled: &mut u32,
) {
    let mat = scene.materials.get_unchecked(tri.material_index as usize);
    if ALPHA_CUT && !HAS_ALBEDO && mat.base_color[3] < 0.5 {
        return;
    }
    let inv_area = tri.inv_area;
    let step0_x = (tri.sy[1] - tri.sy[2]) * inv_area;
    let step0_y = (tri.sx[2] - tri.sx[1]) * inv_area;
    let step1_x = (tri.sy[2] - tri.sy[0]) * inv_area;
    let step1_y = (tri.sx[0] - tri.sx[2]) * inv_area;
    let spx = x0 as f32 + 0.5;
    let spy = y0 as f32 + 0.5;
    let row_b0 = ((tri.sx[2] - tri.sx[1]) * (spy - tri.sy[1]) - (tri.sy[2] - tri.sy[1]) * (spx - tri.sx[1])) * inv_area;
    let row_b1 = ((tri.sx[0] - tri.sx[2]) * (spy - tri.sy[2]) - (tri.sy[0] - tri.sy[2]) * (spx - tri.sx[2])) * inv_area;

    let v_dx_off = _mm_set_ps(step0_x + step0_y, step0_y, step0_x, 0.0);
    let v_dy_off = _mm_set_ps(step1_x + step1_y, step1_y, step1_x, 0.0);
    let v_zero = _mm_setzero_ps();
    let v_one = _mm_set1_ps(1.0);
    let v_sz0 = _mm_set1_ps(tri.sz[0]);
    let v_sz1 = _mm_set1_ps(tri.sz[1]);
    let v_sz2 = _mm_set1_ps(tri.sz[2]);

    let dp = depth.as_mut_ptr();
    let vp = vis.as_mut_ptr();

    let mut process_quad = |qx: i32, qy: i32, b0_cur: f32, b1_cur: f32, bound_mask: u32, trivial_in: bool| {
        let vb0 = _mm_add_ps(_mm_set1_ps(b0_cur), v_dx_off);
        let vb1 = _mm_add_ps(_mm_set1_ps(b1_cur), v_dy_off);
        let vb2 = _mm_sub_ps(_mm_sub_ps(v_one, vb0), vb1);
        let mut mask = bound_mask;
        if !trivial_in {
            let cov = _mm_and_ps(_mm_cmpge_ps(vb0, v_zero), _mm_and_ps(_mm_cmpge_ps(vb1, v_zero), _mm_cmpge_ps(vb2, v_zero)));
            mask &= _mm_movemask_ps(cov) as u32;
            if mask == 0 {
                return;
            }
        }
        let vz = _mm_fmadd_ps(vb0, v_sz0, _mm_fmadd_ps(vb1, v_sz1, _mm_mul_ps(vb2, v_sz2)));
        let mut qz = [0.0f32; 4];
        _mm_storeu_ps(qz.as_mut_ptr(), vz);
        let ly = (qy - tile_y0) as usize;
        let lx = (qx - tile_x0) as usize;
        let base = (ly << RB_TILE_SHIFT) | lx;
        let qpidx = [base, base + 1, base + RB_TILE_SIZE, base + RB_TILE_SIZE + 1];

        if ALPHA_CUT && HAS_ALBEDO {
            let mut survive = 0u32;
            for p in 0..4 {
                if (mask & (1u32 << p)) != 0 {
                    let z = qz[p];
                    let pidx = qpidx[p] & (RB_TILE_PIXELS - 1);
                    if z >= 0.0 && z <= 1.0 && z < *dp.add(pidx) {
                        survive |= 1u32 << p;
                    }
                }
            }
            if survive == 0 {
                return;
            }
            let v_iw0 = _mm_set1_ps(tri.inv_w[0]); let v_iw1 = _mm_set1_ps(tri.inv_w[1]); let v_iw2 = _mm_set1_ps(tri.inv_w[2]);
            let v_u0 = _mm_set1_ps(tri.u_ow[0]); let v_u1 = _mm_set1_ps(tri.u_ow[1]); let v_u2 = _mm_set1_ps(tri.u_ow[2]);
            let v_v0 = _mm_set1_ps(tri.v_ow[0]); let v_v1 = _mm_set1_ps(tri.v_ow[1]); let v_v2 = _mm_set1_ps(tri.v_ow[2]);
            let vw = simd4_rcp(_mm_fmadd_ps(vb0, v_iw0, _mm_fmadd_ps(vb1, v_iw1, _mm_mul_ps(vb2, v_iw2))));
            let vu = _mm_mul_ps(_mm_fmadd_ps(vb0, v_u0, _mm_fmadd_ps(vb1, v_u1, _mm_mul_ps(vb2, v_u2))), vw);
            let vv = _mm_mul_ps(_mm_fmadd_ps(vb0, v_v0, _mm_fmadd_ps(vb1, v_v1, _mm_mul_ps(vb2, v_v2))), vw);
            let mut qu = [0.0f32; 4];
            let mut qv = [0.0f32; 4];
            _mm_storeu_ps(qu.as_mut_ptr(), vu);
            _mm_storeu_ps(qv.as_mut_ptr(), vv);
            let atex = scene.textures.get_unchecked(mat.albedo_tex as usize);
            let ap = compute_aniso_params(atex, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
            let base_a = mat.base_color[3];
            while survive != 0 {
                let p = survive.trailing_zeros() as usize;
                survive &= survive - 1;
                let (_, _, _, sa) = sample_texture_aniso(atex, qu[p], qv[p], ap);
                if base_a * sa < 0.5 {
                    continue;
                }
                let pidx = qpidx[p] & (RB_TILE_PIXELS - 1);
                if *unfilled != 0 && *dp.add(pidx) == 1.0 {
                    *unfilled -= 1;
                }
                *dp.add(pidx) = qz[p];
                *vp.add(pidx) = vis_id;
            }
        } else {
            while mask != 0 {
                let p = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let z = qz[p];
                let pidx = qpidx[p] & (RB_TILE_PIXELS - 1);
                if z >= 0.0 && z <= 1.0 && z < *dp.add(pidx) {
                    if *unfilled != 0 && *dp.add(pidx) == 1.0 {
                        *unfilled -= 1;
                    }
                    *dp.add(pidx) = z;
                    *vp.add(pidx) = vis_id;
                }
            }
        }
    };

    /* Hierarchical 8x8 block accept/reject */
    if (x1 - x0) >= 7 && (y1 - y0) >= 7 {
        let mut block_row_b0 = row_b0;
        let mut block_row_b1 = row_b1;
        let mut by = y0;
        while by <= y1 {
            let by_end = min_i32(by + 7, y1);
            let dy = (by_end - by) as f32;
            let mut blk_b0 = block_row_b0;
            let mut blk_b1 = block_row_b1;
            let mut bx = x0;
            while bx <= x1 {
                let bx_end = min_i32(bx + 7, x1);
                let dx = (bx_end - bx) as f32;

                let c00_0 = blk_b0;
                let c00_1 = blk_b1;
                let c00_2 = 1.0 - c00_0 - c00_1;
                let c10_0 = blk_b0 + step0_x * dx;
                let c10_1 = blk_b1 + step1_x * dx;
                let c10_2 = 1.0 - c10_0 - c10_1;
                let c01_0 = blk_b0 + step0_y * dy;
                let c01_1 = blk_b1 + step1_y * dy;
                let c01_2 = 1.0 - c01_0 - c01_1;
                let c11_0 = c10_0 + step0_y * dy;
                let c11_1 = c10_1 + step1_y * dy;
                let c11_2 = 1.0 - c11_0 - c11_1;

                if (c00_0 < 0.0 && c10_0 < 0.0 && c01_0 < 0.0 && c11_0 < 0.0)
                    || (c00_1 < 0.0 && c10_1 < 0.0 && c01_1 < 0.0 && c11_1 < 0.0)
                    || (c00_2 < 0.0 && c10_2 < 0.0 && c01_2 < 0.0 && c11_2 < 0.0)
                {
                    blk_b0 += step0_x * 8.0;
                    blk_b1 += step1_x * 8.0;
                    bx += 8;
                    continue;
                }
                let trivial_in = (c00_0 >= 0.0 && c10_0 >= 0.0 && c01_0 >= 0.0 && c11_0 >= 0.0)
                    && (c00_1 >= 0.0 && c10_1 >= 0.0 && c01_1 >= 0.0 && c11_1 >= 0.0)
                    && (c00_2 >= 0.0 && c10_2 >= 0.0 && c01_2 >= 0.0 && c11_2 >= 0.0);

                let mut rb0 = blk_b0;
                let mut rb1 = blk_b1;
                let mut qy = by;
                while qy <= by_end {
                    let y_mask = if qy + 1 <= by_end { 0xFu32 } else { 0x3u32 };
                    let mut b0_cur = rb0;
                    let mut b1_cur = rb1;
                    let mut qx = bx;
                    while qx <= bx_end {
                        let x_mask = if qx + 1 <= bx_end { 0xFu32 } else { 0x5u32 };
                        process_quad(qx, qy, b0_cur, b1_cur, x_mask & y_mask, trivial_in);
                        b0_cur += step0_x * 2.0;
                        b1_cur += step1_x * 2.0;
                        qx += 2;
                    }
                    rb0 += step0_y * 2.0;
                    rb1 += step1_y * 2.0;
                    qy += 2;
                }
                blk_b0 += step0_x * 8.0;
                blk_b1 += step1_x * 8.0;
                bx += 8;
            }
            block_row_b0 += step0_y * 8.0;
            block_row_b1 += step1_y * 8.0;
            by += 8;
        }
        return;
    }

    let mut rb0 = row_b0;
    let mut rb1 = row_b1;
    let mut qy = y0;
    while qy <= y1 {
        let y_mask = if qy + 1 <= y1 { 0xFu32 } else { 0x3u32 };
        let mut b0_cur = rb0;
        let mut b1_cur = rb1;
        let mut qx = x0;
        while qx <= x1 {
            let x_mask = if qx + 1 <= x1 { 0xFu32 } else { 0x5u32 };
            process_quad(qx, qy, b0_cur, b1_cur, x_mask & y_mask, false);
            b0_cur += step0_x * 2.0;
            b1_cur += step1_x * 2.0;
            qx += 2;
        }
        rb0 += step0_y * 2.0;
        rb1 += step1_y * 2.0;
        qy += 2;
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn shade_vis_quad<const HAS_ALBEDO: bool, const HAS_NORMAL: bool, const HAS_EMISS: bool>(
    tile: &mut TileTarget,
    scene: &Scene,
    tri: &ScreenTri,
    lights: &[PreparedLight],
    cam_pos: Vec3,
    qx: i32,
    qy: i32,
    ly: usize,
    lx: usize,
    mask: u32,
    use_aniso: bool,
) {
    let mat = scene.materials.get_unchecked(tri.material_index as usize);
    let inv_area = tri.inv_area;
    let step0_x = (tri.sy[1] - tri.sy[2]) * inv_area;
    let step0_y = (tri.sx[2] - tri.sx[1]) * inv_area;
    let step1_x = (tri.sy[2] - tri.sy[0]) * inv_area;
    let step1_y = (tri.sx[0] - tri.sx[2]) * inv_area;
    let spx = qx as f32 + 0.5;
    let spy = qy as f32 + 0.5;
    let b0_0 = ((tri.sx[2] - tri.sx[1]) * (spy - tri.sy[1]) - (tri.sy[2] - tri.sy[1]) * (spx - tri.sx[1])) * inv_area;
    let b1_0 = ((tri.sx[0] - tri.sx[2]) * (spy - tri.sy[2]) - (tri.sy[0] - tri.sy[2]) * (spx - tri.sx[2])) * inv_area;

    let vb0 = _mm_add_ps(_mm_set1_ps(b0_0), _mm_set_ps(step0_x + step0_y, step0_y, step0_x, 0.0));
    let vb1 = _mm_add_ps(_mm_set1_ps(b1_0), _mm_set_ps(step1_x + step1_y, step1_y, step1_x, 0.0));
    let v_zero = _mm_setzero_ps();
    let v_one = _mm_set1_ps(1.0);
    let v_half = _mm_set1_ps(0.5);
    let v_eps = _mm_set1_ps(1e-12);
    let v_spec_s = _mm_set1_ps(0.22);
    let v_d2_off = _mm_set1_ps(0.25);
    let vb2 = _mm_sub_ps(_mm_sub_ps(v_one, vb0), vb1);

    let vw = simd4_rcp(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.inv_w[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.inv_w[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.inv_w[2])))));
    let vu = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.u_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.u_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.u_ow[2])))), vw);
    let vv = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.v_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.v_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.v_ow[2])))), vw);
    let mut qu = [0.0f32; 4];
    let mut qv = [0.0f32; 4];
    _mm_storeu_ps(qu.as_mut_ptr(), vu);
    _mm_storeu_ps(qv.as_mut_ptr(), vv);

    let mut ar = [mat.base_color[0]; 4];
    let mut ag = [mat.base_color[1]; 4];
    let mut ab = [mat.base_color[2]; 4];
    let mut mip_lvl = 0usize;

    if HAS_ALBEDO || HAS_NORMAL {
        let tex_ref = if HAS_ALBEDO {
            scene.textures.get_unchecked(mat.albedo_tex as usize)
        } else {
            scene.textures.get_unchecked(mat.normal_tex as usize)
        };
        let ap = compute_aniso_params(tex_ref, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
        mip_lvl = ap.mip_level;
        if HAS_ALBEDO {
            let mut m = mask;
            while m != 0 {
                let p = m.trailing_zeros() as usize;
                m &= m - 1;
                let (sr, sg, sb, _) = sample_texture_aniso(tex_ref, qu[p], qv[p], ap);
                ar[p] *= sr;
                ag[p] *= sg;
                ab[p] *= sb;
            }
        }
    }

    let v_ar = _mm_loadu_ps(ar.as_ptr());
    let v_ag = _mm_loadu_ps(ag.as_ptr());
    let v_ab = _mm_loadu_ps(ab.as_ptr());
    let v_lr = _mm_mul_ps(v_ar, v_ar);
    let v_lg = _mm_mul_ps(v_ag, v_ag);
    let v_lb = _mm_mul_ps(v_ab, v_ab);

    let v_wpx = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.wx_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.wx_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.wx_ow[2])))), vw);
    let v_wpy = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.wy_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.wy_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.wy_ow[2])))), vw);
    let v_wpz = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.wz_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.wz_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.wz_ow[2])))), vw);

    let mut v_nx = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.nx_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.nx_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.nx_ow[2])))), vw);
    let mut v_ny = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.ny_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.ny_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.ny_ow[2])))), vw);
    let mut v_nz = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.nz_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.nz_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.nz_ow[2])))), vw);
    {
        let l2 = simd4_dot3(v_nx, v_ny, v_nz, v_nx, v_ny, v_nz);
        let ok = _mm_cmpgt_ps(l2, v_eps);
        let inv = simd4_rsqrt(_mm_max_ps(l2, v_eps));
        v_nx = simd4_select(ok, _mm_mul_ps(v_nx, inv), v_zero);
        v_ny = simd4_select(ok, _mm_mul_ps(v_ny, inv), v_one);
        v_nz = simd4_select(ok, _mm_mul_ps(v_nz, inv), v_zero);
    }

    if HAS_NORMAL {
        let ntex = scene.textures.get_unchecked(mat.normal_tex as usize);
        let nmip = ntex.mips.get_unchecked(mip_lvl.min(ntex.mip_count - 1));
        let mut tnx = [0.0f32; 4];
        let mut tny = [0.0f32; 4];
        let mut tnz = [1.0f32; 4];
        let mut m = mask;
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            m &= m - 1;
            let (nr, ng, nb, _) = sample_mip_bilinear(nmip, qu[p], qv[p]);
            tnx[p] = nr * 2.0 - 1.0;
            tny[p] = ng * 2.0 - 1.0;
            tnz[p] = nb * 2.0 - 1.0;
        }
        let v_tnx = _mm_loadu_ps(tnx.as_ptr());
        let v_tny = _mm_loadu_ps(tny.as_ptr());
        let v_tnz = _mm_loadu_ps(tnz.as_ptr());
        let mut v_tx = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.tx_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.tx_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.tx_ow[2])))), vw);
        let mut v_ty = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.ty_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.ty_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.ty_ow[2])))), vw);
        let mut v_tz = _mm_mul_ps(_mm_fmadd_ps(vb0, _mm_set1_ps(tri.tz_ow[0]), _mm_fmadd_ps(vb1, _mm_set1_ps(tri.tz_ow[1]), _mm_mul_ps(vb2, _mm_set1_ps(tri.tz_ow[2])))), vw);
        let ndt = simd4_dot3(v_nx, v_ny, v_nz, v_tx, v_ty, v_tz);
        v_tx = _mm_fnmadd_ps(ndt, v_nx, v_tx);
        v_ty = _mm_fnmadd_ps(ndt, v_ny, v_ty);
        v_tz = _mm_fnmadd_ps(ndt, v_nz, v_tz);
        {
            let l2 = simd4_dot3(v_tx, v_ty, v_tz, v_tx, v_ty, v_tz);
            let ok = _mm_cmpgt_ps(l2, v_eps);
            let inv = simd4_rsqrt(_mm_max_ps(l2, v_eps));
            v_tx = simd4_select(ok, _mm_mul_ps(v_tx, inv), v_zero);
            v_ty = simd4_select(ok, _mm_mul_ps(v_ty, inv), v_one);
            v_tz = simd4_select(ok, _mm_mul_ps(v_tz, inv), v_zero);
        }
        let v_tan_w = _mm_set1_ps(tri.tan_w);
        let v_bx = _mm_mul_ps(_mm_fnmadd_ps(v_nz, v_ty, _mm_mul_ps(v_ny, v_tz)), v_tan_w);
        let v_by = _mm_mul_ps(_mm_fnmadd_ps(v_nx, v_tz, _mm_mul_ps(v_nz, v_tx)), v_tan_w);
        let v_bz = _mm_mul_ps(_mm_fnmadd_ps(v_ny, v_tx, _mm_mul_ps(v_nx, v_ty)), v_tan_w);
        let pnx = _mm_fmadd_ps(v_tx, v_tnx, _mm_fmadd_ps(v_bx, v_tny, _mm_mul_ps(v_nx, v_tnz)));
        let pny = _mm_fmadd_ps(v_ty, v_tnx, _mm_fmadd_ps(v_by, v_tny, _mm_mul_ps(v_ny, v_tnz)));
        let pnz = _mm_fmadd_ps(v_tz, v_tnx, _mm_fmadd_ps(v_bz, v_tny, _mm_mul_ps(v_nz, v_tnz)));
        let l2 = simd4_dot3(pnx, pny, pnz, pnx, pny, pnz);
        let ok = _mm_cmpgt_ps(l2, v_eps);
        let inv = simd4_rsqrt(_mm_max_ps(l2, v_eps));
        v_nx = simd4_select(ok, _mm_mul_ps(pnx, inv), v_zero);
        v_ny = simd4_select(ok, _mm_mul_ps(pny, inv), v_one);
        v_nz = simd4_select(ok, _mm_mul_ps(pnz, inv), v_zero);
    }

    let v_hemi = _mm_fmadd_ps(v_ny, v_half, v_half);
    let mut v_or = _mm_mul_ps(v_lr, _mm_fmadd_ps(_mm_set1_ps(0.14), v_hemi, _mm_set1_ps(0.10)));
    let mut v_og = _mm_mul_ps(v_lg, _mm_fmadd_ps(_mm_set1_ps(0.15), v_hemi, _mm_set1_ps(0.11)));
    let mut v_ob = _mm_mul_ps(v_lb, _mm_fmadd_ps(_mm_set1_ps(0.16), v_hemi, _mm_set1_ps(0.14)));

    let mut v_vx = _mm_sub_ps(_mm_set1_ps(cam_pos.x), v_wpx);
    let mut v_vy = _mm_sub_ps(_mm_set1_ps(cam_pos.y), v_wpy);
    let mut v_vz = _mm_sub_ps(_mm_set1_ps(cam_pos.z), v_wpz);
    {
        let l2 = simd4_dot3(v_vx, v_vy, v_vz, v_vx, v_vy, v_vz);
        let ok = _mm_cmpgt_ps(l2, v_eps);
        let inv = simd4_rsqrt(_mm_max_ps(l2, v_eps));
        v_vx = simd4_select(ok, _mm_mul_ps(v_vx, inv), v_zero);
        v_vy = simd4_select(ok, _mm_mul_ps(v_vy, inv), v_one);
        v_vz = simd4_select(ok, _mm_mul_ps(v_vz, inv), v_zero);
    }

    for lgt in lights {
        let (v_lx, v_ly, v_lz, v_atten) = if lgt.light_type == RB_LIGHT_DIRECTIONAL {
            (_mm_set1_ps(lgt.px), _mm_set1_ps(lgt.py), _mm_set1_ps(lgt.pz), _mm_set1_ps(lgt.intensity))
        } else {
            let tlx = _mm_sub_ps(_mm_set1_ps(lgt.px), v_wpx);
            let tly = _mm_sub_ps(_mm_set1_ps(lgt.py), v_wpy);
            let tlz = _mm_sub_ps(_mm_set1_ps(lgt.pz), v_wpz);
            let d2 = _mm_add_ps(simd4_dot3(tlx, tly, tlz, tlx, tly, tlz), v_d2_off);
            let inv = simd4_rsqrt(d2);
            (_mm_mul_ps(tlx, inv), _mm_mul_ps(tly, inv), _mm_mul_ps(tlz, inv), _mm_mul_ps(_mm_set1_ps(lgt.intensity), simd4_rcp(d2)))
        };
        let v_ndl = _mm_max_ps(simd4_dot3(v_nx, v_ny, v_nz, v_lx, v_ly, v_lz), v_zero);
        let v_lit = _mm_cmpgt_ps(v_ndl, v_zero);
        if _mm_movemask_ps(v_lit) != 0 {
            let mut v_hx = _mm_add_ps(v_lx, v_vx);
            let mut v_hy = _mm_add_ps(v_ly, v_vy);
            let mut v_hz = _mm_add_ps(v_lz, v_vz);
            let hl2 = simd4_dot3(v_hx, v_hy, v_hz, v_hx, v_hy, v_hz);
            let hok = _mm_cmpgt_ps(hl2, v_eps);
            let hinv = simd4_rsqrt(_mm_max_ps(hl2, v_eps));
            v_hx = simd4_select(hok, _mm_mul_ps(v_hx, hinv), v_zero);
            v_hy = simd4_select(hok, _mm_mul_ps(v_hy, hinv), v_one);
            v_hz = simd4_select(hok, _mm_mul_ps(v_hz, hinv), v_zero);

            let v_ndh = _mm_max_ps(simd4_dot3(v_nx, v_ny, v_nz, v_hx, v_hy, v_hz), v_zero);
            let mut sp = _mm_mul_ps(v_ndh, v_ndh);
            sp = _mm_mul_ps(sp, sp);
            sp = _mm_mul_ps(sp, sp);
            sp = _mm_mul_ps(sp, sp);
            sp = _mm_mul_ps(sp, sp);
            sp = _mm_mul_ps(sp, v_spec_s);

            let v_diff = _mm_mul_ps(v_ndl, v_atten);
            let v_sp = simd4_select(v_lit, _mm_mul_ps(sp, v_atten), v_zero);
            v_or = _mm_fmadd_ps(_mm_fmadd_ps(v_lr, v_diff, v_sp), _mm_set1_ps(lgt.cr), v_or);
            v_og = _mm_fmadd_ps(_mm_fmadd_ps(v_lg, v_diff, v_sp), _mm_set1_ps(lgt.cg), v_og);
            v_ob = _mm_fmadd_ps(_mm_fmadd_ps(v_lb, v_diff, v_sp), _mm_set1_ps(lgt.cb), v_ob);
        }
    }

    let mut or_a = [0.0f32; 4];
    let mut og_a = [0.0f32; 4];
    let mut ob_a = [0.0f32; 4];
    _mm_storeu_ps(or_a.as_mut_ptr(), v_or);
    _mm_storeu_ps(og_a.as_mut_ptr(), v_og);
    _mm_storeu_ps(ob_a.as_mut_ptr(), v_ob);

    let rp = tile.cr.as_mut_ptr();
    let gp = tile.cg.as_mut_ptr();
    let bp = tile.cb.as_mut_ptr();
    let base = (ly << RB_TILE_SHIFT) | lx;
    let qpidx = [base, base + 1, base + RB_TILE_SIZE, base + RB_TILE_SIZE + 1];
    let mut m = mask;
    while m != 0 {
        let p = m.trailing_zeros() as usize;
        m &= m - 1;
        let mut r = or_a[p];
        let mut g = og_a[p];
        let mut b = ob_a[p];
        if HAS_EMISS {
            let etex = scene.textures.get_unchecked(mat.emissive_tex as usize);
            let (er, eg, eb, _) = sample_mip_bilinear(etex.mips.get_unchecked(0), qu[p], qv[p]);
            r += er * er;
            g += eg * eg;
            b += eb * eb;
        }
        let pidx = qpidx[p] & (RB_TILE_PIXELS - 1);
        *rp.add(pidx) = r;
        *gp.add(pidx) = g;
        *bp.add(pidx) = b;
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rasterize_single_tile(
    tile: &mut TileTarget,
    scene: &Scene,
    chunks: &[GeomBinChunk],
    lights: &[PreparedLight],
    cam_pos: Vec3,
    tile_idx: usize,
    width: usize,
    height: usize,
    tiles_x: usize,
    pass_flags: u32,
) {
    let ty = tile_idx / tiles_x;
    let tx = tile_idx - ty * tiles_x;
    let tile_x0 = (tx << RB_TILE_SHIFT) as i32;
    let tile_y0 = (ty << RB_TILE_SHIFT) as i32;
    let tile_x1 = min_i32(tile_x0 + RB_TILE_SIZE as i32 - 1, width as i32 - 1);
    let tile_y1 = min_i32(tile_y0 + RB_TILE_SIZE as i32 - 1, height as i32 - 1);
    let tw = (tile_x1 - tile_x0 + 1) as usize;
    let th = (tile_y1 - tile_y0 + 1) as usize;

    let use_aniso = (pass_flags & RB_PASS_ANISO) != 0;
    let use_normal = (pass_flags & RB_PASS_NORMALMAP) != 0;
    let use_alpha = (pass_flags & RB_PASS_ALPHA) != 0;

    let mut t_depth = [1.0f32; RB_TILE_PIXELS];
    let mut t_vis = [RB_VIS_EMPTY; RB_TILE_PIXELS];
    let mut unfilled = (tw * th) as u32;
    let mut tile_max_z = 1.0f32;
    let mut tris_since_hiz = 0u32;

    for (ci, ch) in chunks.iter().enumerate() {
        let mut ni = ch.bins.get_unchecked(tile_idx).head;
        while ni != NONE_IDX {
            let node = ch.nodes.get_unchecked(ni as usize);
            let cnt = node.count as usize;
            for k in 0..cnt {
                let local_idx = *node.indices.get_unchecked(k);
                let tri = ch.tris.get_unchecked(local_idx as usize);

                if tile_max_z < 1.0 && tri.min_z >= tile_max_z {
                    continue;
                }
                let x0 = max_i32(tile_x0, tri.min_x) & !1;
                let y0 = max_i32(tile_y0, tri.min_y) & !1;
                let x1 = min_i32(tile_x1, tri.max_x);
                let y1 = min_i32(tile_y1, tri.max_y);
                if x0 > x1 || y0 > y1 {
                    continue;
                }

                let mat = scene.materials.get_unchecked(tri.material_index as usize);
                let alpha = use_alpha && (mat.flags & RB_MAT_ALPHA_CUTOUT) != 0;
                let has_a = mat.albedo_tex >= 0 && (mat.albedo_tex as usize) < scene.textures.len();
                let vis_id = ((ci as u32) << 24) | local_idx;

                if !alpha {
                    vis_write_tri::<false, false>(&mut t_depth, &mut t_vis, scene, tri, vis_id, tile_x0, tile_y0, x0, y0, x1, y1, use_aniso, &mut unfilled);
                } else if has_a {
                    vis_write_tri::<true, true>(&mut t_depth, &mut t_vis, scene, tri, vis_id, tile_x0, tile_y0, x0, y0, x1, y1, use_aniso, &mut unfilled);
                } else {
                    vis_write_tri::<false, true>(&mut t_depth, &mut t_vis, scene, tri, vis_id, tile_x0, tile_y0, x0, y0, x1, y1, use_aniso, &mut unfilled);
                }

                if unfilled == 0 {
                    tris_since_hiz += 1;
                    if tile_max_z >= 1.0 || tris_since_hiz >= 64 {
                        tile_max_z = compute_tile_max_z(&t_depth);
                        tris_since_hiz = 0;
                    }
                }
            }
            ni = node.next;
        }
    }

    let dispatch = |tile: &mut TileTarget, vis_id: u32, qx: i32, qy: i32, ly: usize, lx: usize, mask: u32| {
        let ci = (vis_id >> 24) as usize;
        let li = (vis_id & 0x00FF_FFFF) as usize;
        let tri = chunks.get_unchecked(ci).tris.get_unchecked(li);
        let mat = scene.materials.get_unchecked(tri.material_index as usize);
        let has_a = mat.albedo_tex >= 0 && (mat.albedo_tex as usize) < scene.textures.len();
        let has_n = use_normal && mat.normal_tex >= 0 && (mat.normal_tex as usize) < scene.textures.len();
        let has_e = mat.emissive_tex >= 0 && (mat.emissive_tex as usize) < scene.textures.len();
        match (has_a, has_n, has_e) {
            (false, false, false) => shade_vis_quad::<false, false, false>(tile, scene, tri, lights, cam_pos, qx, qy, ly, lx, mask, use_aniso),
            (true, false, false) => shade_vis_quad::<true, false, false>(tile, scene, tri, lights, cam_pos, qx, qy, ly, lx, mask, use_aniso),
            (false, true, false) => shade_vis_quad::<false, true, false>(tile, scene, tri, lights, cam_pos, qx, qy, ly, lx, mask, use_aniso),
            (true, true, false) => shade_vis_quad::<true, true, false>(tile, scene, tri, lights, cam_pos, qx, qy, ly, lx, mask, use_aniso),
            (false, false, true) => shade_vis_quad::<false, false, true>(tile, scene, tri, lights, cam_pos, qx, qy, ly, lx, mask, use_aniso),
            (true, false, true) => shade_vis_quad::<true, false, true>(tile, scene, tri, lights, cam_pos, qx, qy, ly, lx, mask, use_aniso),
            (false, true, true) => shade_vis_quad::<false, true, true>(tile, scene, tri, lights, cam_pos, qx, qy, ly, lx, mask, use_aniso),
            (true, true, true) => shade_vis_quad::<true, true, true>(tile, scene, tri, lights, cam_pos, qx, qy, ly, lx, mask, use_aniso),
        }
    };

    let mut ly = 0usize;
    while ly < th {
        let y_mask = if ly + 1 < th { 0xFu32 } else { 0x3u32 };
        let qy = tile_y0 + ly as i32;
        let row0 = ly << RB_TILE_SHIFT;
        let row1 = (ly + 1) << RB_TILE_SHIFT;
        let mut lx = 0usize;
        while lx < tw {
            let x_mask = if lx + 1 < tw { 0xFu32 } else { 0x5u32 };
            let valid = x_mask & y_mask;
            let qx = tile_x0 + lx as i32;

            let id0 = t_vis[row0 + lx];
            let id1 = if (valid & 2) != 0 { t_vis[row0 + lx + 1] } else { RB_VIS_EMPTY };
            let id2 = if (valid & 4) != 0 { t_vis[row1 + lx] } else { RB_VIS_EMPTY };
            let id3 = if (valid & 8) != 0 { t_vis[row1 + lx + 1] } else { RB_VIS_EMPTY };

            if (id0 & id1 & id2 & id3) == RB_VIS_EMPTY {
                lx += 2;
                continue;
            }
            if id0 != RB_VIS_EMPTY
                && ((valid & 2) == 0 || id1 == id0)
                && ((valid & 4) == 0 || id2 == id0)
                && ((valid & 8) == 0 || id3 == id0)
            {
                dispatch(tile, id0, qx, qy, ly, lx, valid);
                lx += 2;
                continue;
            }
            let ids = [id0, id1, id2, id3];
            let mut rem = valid;
            while rem != 0 {
                let first = rem.trailing_zeros() as usize;
                let tid = ids[first];
                if tid == RB_VIS_EMPTY {
                    rem &= !(1u32 << first);
                    continue;
                }
                let mut sub = 0u32;
                for p in first..4 {
                    if (rem & (1u32 << p)) != 0 && ids[p] == tid {
                        sub |= 1u32 << p;
                    }
                }
                rem &= !sub;
                dispatch(tile, tid, qx, qy, ly, lx, sub);
            }
            lx += 2;
        }
        ly += 2;
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rasterize_tri<const HAS_ALBEDO: bool, const HAS_NORMAL: bool, const ALPHA_CUT: bool, const HAS_EMISS: bool>(
    tile: &mut TileTarget,
    scene: &Scene,
    tri: &ScreenTri,
    lights: &[PreparedLight],
    cam_pos: Vec3,
    tile_x0: i32,
    tile_y0: i32,
    tile_x1: i32,
    tile_y1: i32,
    use_aniso: bool,
) {
    let mat = scene.materials.get_unchecked(tri.material_index as usize);
    if ALPHA_CUT && !HAS_ALBEDO && mat.base_color[3] < 0.5 {
        return;
    }
    let x0 = max_i32(tile_x0, tri.min_x) & !1;
    let y0 = max_i32(tile_y0, tri.min_y) & !1;
    let x1 = min_i32(tile_x1, tri.max_x);
    let y1 = min_i32(tile_y1, tri.max_y);
    if x0 > x1 || y0 > y1 {
        return;
    }

    let inv_area = tri.inv_area;
    let step0_x = (tri.sy[1] - tri.sy[2]) * inv_area;
    let step0_y = (tri.sx[2] - tri.sx[1]) * inv_area;
    let step1_x = (tri.sy[2] - tri.sy[0]) * inv_area;
    let step1_y = (tri.sx[0] - tri.sx[2]) * inv_area;

    let spx = x0 as f32 + 0.5;
    let spy = y0 as f32 + 0.5;
    let mut row_b0 = ((tri.sx[2] - tri.sx[1]) * (spy - tri.sy[1]) - (tri.sy[2] - tri.sy[1]) * (spx - tri.sx[1])) * inv_area;
    let mut row_b1 = ((tri.sx[0] - tri.sx[2]) * (spy - tri.sy[2]) - (tri.sy[0] - tri.sy[2]) * (spx - tri.sx[2])) * inv_area;

    let v_zero = _mm_setzero_ps();
    let v_one = _mm_set1_ps(1.0);
    let v_half = _mm_set1_ps(0.5);
    let v_eps = _mm_set1_ps(1e-12);
    let v_d2_off = _mm_set1_ps(0.25);
    let v_spec_s = _mm_set1_ps(0.22);
    let v_dx_off = _mm_setr_ps(0.0, step0_x, step0_y, step0_x + step0_y);
    let v_dy_off = _mm_setr_ps(0.0, step1_x, step1_y, step1_x + step1_y);

    let v_sz0 = _mm_set1_ps(tri.sz[0]); let v_sz1 = _mm_set1_ps(tri.sz[1]); let v_sz2 = _mm_set1_ps(tri.sz[2]);
    let v_iw0 = _mm_set1_ps(tri.inv_w[0]); let v_iw1 = _mm_set1_ps(tri.inv_w[1]); let v_iw2 = _mm_set1_ps(tri.inv_w[2]);
    let v_u0 = _mm_set1_ps(tri.u_ow[0]); let v_u1 = _mm_set1_ps(tri.u_ow[1]); let v_u2 = _mm_set1_ps(tri.u_ow[2]);
    let v_v0 = _mm_set1_ps(tri.v_ow[0]); let v_v1 = _mm_set1_ps(tri.v_ow[1]); let v_v2 = _mm_set1_ps(tri.v_ow[2]);

    let v_wx0 = _mm_set1_ps(tri.wx_ow[0]); let v_wx1 = _mm_set1_ps(tri.wx_ow[1]); let v_wx2 = _mm_set1_ps(tri.wx_ow[2]);
    let v_wy0 = _mm_set1_ps(tri.wy_ow[0]); let v_wy1 = _mm_set1_ps(tri.wy_ow[1]); let v_wy2 = _mm_set1_ps(tri.wy_ow[2]);
    let v_wz0 = _mm_set1_ps(tri.wz_ow[0]); let v_wz1 = _mm_set1_ps(tri.wz_ow[1]); let v_wz2 = _mm_set1_ps(tri.wz_ow[2]);
    let v_nx0 = _mm_set1_ps(tri.nx_ow[0]); let v_nx1 = _mm_set1_ps(tri.nx_ow[1]); let v_nx2 = _mm_set1_ps(tri.nx_ow[2]);
    let v_ny0 = _mm_set1_ps(tri.ny_ow[0]); let v_ny1 = _mm_set1_ps(tri.ny_ow[1]); let v_ny2 = _mm_set1_ps(tri.ny_ow[2]);
    let v_nz0 = _mm_set1_ps(tri.nz_ow[0]); let v_nz1 = _mm_set1_ps(tri.nz_ow[1]); let v_nz2 = _mm_set1_ps(tri.nz_ow[2]);
    let v_tx0 = _mm_set1_ps(tri.tx_ow[0]); let v_tx1 = _mm_set1_ps(tri.tx_ow[1]); let v_tx2 = _mm_set1_ps(tri.tx_ow[2]);
    let v_ty0 = _mm_set1_ps(tri.ty_ow[0]); let v_ty1 = _mm_set1_ps(tri.ty_ow[1]); let v_ty2 = _mm_set1_ps(tri.ty_ow[2]);
    let v_tz0 = _mm_set1_ps(tri.tz_ow[0]); let v_tz1 = _mm_set1_ps(tri.tz_ow[1]); let v_tz2 = _mm_set1_ps(tri.tz_ow[2]);
    let v_tan_w = _mm_set1_ps(tri.tan_w);
    let v_cam_x = _mm_set1_ps(cam_pos.x);
    let v_cam_y = _mm_set1_ps(cam_pos.y);
    let v_cam_z = _mm_set1_ps(cam_pos.z);

    let dp = tile.depth.as_mut_ptr();
    let rp = tile.cr.as_mut_ptr();
    let gp = tile.cg.as_mut_ptr();
    let bp = tile.cb.as_mut_ptr();

    let mut qy = y0;
    while qy <= y1 {
        let mut b0_cur = row_b0;
        let mut b1_cur = row_b1;
        let has_r1 = qy + 1 <= y1;
        let ly = (qy - tile_y0) as usize;
        let mut qx = x0;

        while qx <= x1 {
            let has_c1 = qx + 1 <= x1;
            let vb0 = _mm_add_ps(_mm_set1_ps(b0_cur), v_dx_off);
            let vb1 = _mm_add_ps(_mm_set1_ps(b1_cur), v_dy_off);
            let vb2 = _mm_sub_ps(_mm_sub_ps(v_one, vb0), vb1);

            let cov_m = _mm_and_ps(_mm_cmpge_ps(vb0, v_zero), _mm_and_ps(_mm_cmpge_ps(vb1, v_zero), _mm_cmpge_ps(vb2, v_zero)));
            let mut mask = (_mm_movemask_ps(cov_m) as u32) & (1 | if has_c1 { 2 } else { 0 } | if has_r1 { 4 } else { 0 } | if has_c1 && has_r1 { 8 } else { 0 });

            if mask != 0 {
                let vz = _mm_fmadd_ps(vb0, v_sz0, _mm_fmadd_ps(vb1, v_sz1, _mm_mul_ps(vb2, v_sz2)));
                let mut qz = [0.0f32; 4];
                _mm_storeu_ps(qz.as_mut_ptr(), vz);
                let lx = (qx - tile_x0) as usize;
                let base = (ly << RB_TILE_SHIFT) | lx;
                let qpidx = [base, base + 1, base + RB_TILE_SIZE, base + RB_TILE_SIZE + 1];

                for p in 0..4 {
                    if (mask & (1u32 << p)) != 0 {
                        let z = qz[p];
                        if z < 0.0 || z > 1.0 || z >= *dp.add(qpidx[p] & (RB_TILE_PIXELS - 1)) {
                            mask &= !(1u32 << p);
                        }
                    }
                }

                if mask != 0 {
                    let vw = simd4_rcp(_mm_fmadd_ps(vb0, v_iw0, _mm_fmadd_ps(vb1, v_iw1, _mm_mul_ps(vb2, v_iw2))));
                    let vu = _mm_mul_ps(_mm_fmadd_ps(vb0, v_u0, _mm_fmadd_ps(vb1, v_u1, _mm_mul_ps(vb2, v_u2))), vw);
                    let vv = _mm_mul_ps(_mm_fmadd_ps(vb0, v_v0, _mm_fmadd_ps(vb1, v_v1, _mm_mul_ps(vb2, v_v2))), vw);
                    let mut qu = [0.0f32; 4];
                    let mut qv = [0.0f32; 4];
                    _mm_storeu_ps(qu.as_mut_ptr(), vu);
                    _mm_storeu_ps(qv.as_mut_ptr(), vv);

                    let mut ar = [mat.base_color[0]; 4];
                    let mut ag = [mat.base_color[1]; 4];
                    let mut ab = [mat.base_color[2]; 4];
                    let mut aa = [mat.base_color[3]; 4];
                    let mut mip_lvl = 0usize;

                    if HAS_ALBEDO || HAS_NORMAL {
                        let tex_ref = if HAS_ALBEDO {
                            scene.textures.get_unchecked(mat.albedo_tex as usize)
                        } else {
                            scene.textures.get_unchecked(mat.normal_tex as usize)
                        };
                        let ap = compute_aniso_params(tex_ref, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
                        mip_lvl = ap.mip_level;
                        if HAS_ALBEDO {
                            for p in 0..4 {
                                if (mask & (1u32 << p)) != 0 {
                                    let (sr, sg, sb, sa) = sample_texture_aniso(tex_ref, qu[p], qv[p], ap);
                                    ar[p] *= sr;
                                    ag[p] *= sg;
                                    ab[p] *= sb;
                                    aa[p] *= sa;
                                    if ALPHA_CUT && aa[p] < 0.5 {
                                        mask &= !(1u32 << p);
                                    }
                                }
                            }
                        }
                    }

                    if mask != 0 {
                        let v_ar = _mm_loadu_ps(ar.as_ptr());
                        let v_ag = _mm_loadu_ps(ag.as_ptr());
                        let v_ab = _mm_loadu_ps(ab.as_ptr());
                        let v_lr = _mm_mul_ps(v_ar, v_ar);
                        let v_lg = _mm_mul_ps(v_ag, v_ag);
                        let v_lb = _mm_mul_ps(v_ab, v_ab);

                        let v_wpx = _mm_mul_ps(_mm_fmadd_ps(vb0, v_wx0, _mm_fmadd_ps(vb1, v_wx1, _mm_mul_ps(vb2, v_wx2))), vw);
                        let v_wpy = _mm_mul_ps(_mm_fmadd_ps(vb0, v_wy0, _mm_fmadd_ps(vb1, v_wy1, _mm_mul_ps(vb2, v_wy2))), vw);
                        let v_wpz = _mm_mul_ps(_mm_fmadd_ps(vb0, v_wz0, _mm_fmadd_ps(vb1, v_wz1, _mm_mul_ps(vb2, v_wz2))), vw);

                        let mut v_nx = _mm_mul_ps(_mm_fmadd_ps(vb0, v_nx0, _mm_fmadd_ps(vb1, v_nx1, _mm_mul_ps(vb2, v_nx2))), vw);
                        let mut v_ny = _mm_mul_ps(_mm_fmadd_ps(vb0, v_ny0, _mm_fmadd_ps(vb1, v_ny1, _mm_mul_ps(vb2, v_ny2))), vw);
                        let mut v_nz = _mm_mul_ps(_mm_fmadd_ps(vb0, v_nz0, _mm_fmadd_ps(vb1, v_nz1, _mm_mul_ps(vb2, v_nz2))), vw);
                        {
                            let l2 = simd4_dot3(v_nx, v_ny, v_nz, v_nx, v_ny, v_nz);
                            let ok = _mm_cmpgt_ps(l2, v_eps);
                            let inv = simd4_rsqrt(_mm_max_ps(l2, v_eps));
                            v_nx = simd4_select(ok, _mm_mul_ps(v_nx, inv), v_zero);
                            v_ny = simd4_select(ok, _mm_mul_ps(v_ny, inv), v_one);
                            v_nz = simd4_select(ok, _mm_mul_ps(v_nz, inv), v_zero);
                        }

                        if HAS_NORMAL {
                            let ntex = scene.textures.get_unchecked(mat.normal_tex as usize);
                            let nmip = ntex.mips.get_unchecked(mip_lvl.min(ntex.mip_count - 1));
                            let mut tnx = [0.0f32; 4];
                            let mut tny = [0.0f32; 4];
                            let mut tnz = [1.0f32; 4];
                            for p in 0..4 {
                                if (mask & (1u32 << p)) != 0 {
                                    let (nr, ng, nb, _) = sample_mip_bilinear(nmip, qu[p], qv[p]);
                                    tnx[p] = nr * 2.0 - 1.0;
                                    tny[p] = ng * 2.0 - 1.0;
                                    tnz[p] = nb * 2.0 - 1.0;
                                }
                            }
                            let v_tnx = _mm_loadu_ps(tnx.as_ptr());
                            let v_tny = _mm_loadu_ps(tny.as_ptr());
                            let v_tnz = _mm_loadu_ps(tnz.as_ptr());

                            let mut v_tx = _mm_mul_ps(_mm_fmadd_ps(vb0, v_tx0, _mm_fmadd_ps(vb1, v_tx1, _mm_mul_ps(vb2, v_tx2))), vw);
                            let mut v_ty = _mm_mul_ps(_mm_fmadd_ps(vb0, v_ty0, _mm_fmadd_ps(vb1, v_ty1, _mm_mul_ps(vb2, v_ty2))), vw);
                            let mut v_tz = _mm_mul_ps(_mm_fmadd_ps(vb0, v_tz0, _mm_fmadd_ps(vb1, v_tz1, _mm_mul_ps(vb2, v_tz2))), vw);
                            let ndt = simd4_dot3(v_nx, v_ny, v_nz, v_tx, v_ty, v_tz);
                            v_tx = _mm_fnmadd_ps(ndt, v_nx, v_tx);
                            v_ty = _mm_fnmadd_ps(ndt, v_ny, v_ty);
                            v_tz = _mm_fnmadd_ps(ndt, v_nz, v_tz);
                            {
                                let l2 = simd4_dot3(v_tx, v_ty, v_tz, v_tx, v_ty, v_tz);
                                let ok = _mm_cmpgt_ps(l2, v_eps);
                                let inv = simd4_rsqrt(_mm_max_ps(l2, v_eps));
                                v_tx = simd4_select(ok, _mm_mul_ps(v_tx, inv), v_zero);
                                v_ty = simd4_select(ok, _mm_mul_ps(v_ty, inv), v_one);
                                v_tz = simd4_select(ok, _mm_mul_ps(v_tz, inv), v_zero);
                            }

                            let v_bx = _mm_mul_ps(_mm_fnmadd_ps(v_nz, v_ty, _mm_mul_ps(v_ny, v_tz)), v_tan_w);
                            let v_by = _mm_mul_ps(_mm_fnmadd_ps(v_nx, v_tz, _mm_mul_ps(v_nz, v_tx)), v_tan_w);
                            let v_bz = _mm_mul_ps(_mm_fnmadd_ps(v_ny, v_tx, _mm_mul_ps(v_nx, v_ty)), v_tan_w);

                            let pnx = _mm_fmadd_ps(v_tx, v_tnx, _mm_fmadd_ps(v_bx, v_tny, _mm_mul_ps(v_nx, v_tnz)));
                            let pny = _mm_fmadd_ps(v_ty, v_tnx, _mm_fmadd_ps(v_by, v_tny, _mm_mul_ps(v_ny, v_tnz)));
                            let pnz = _mm_fmadd_ps(v_tz, v_tnx, _mm_fmadd_ps(v_bz, v_tny, _mm_mul_ps(v_nz, v_tnz)));
                            let l2 = simd4_dot3(pnx, pny, pnz, pnx, pny, pnz);
                            let ok = _mm_cmpgt_ps(l2, v_eps);
                            let inv = simd4_rsqrt(_mm_max_ps(l2, v_eps));
                            v_nx = simd4_select(ok, _mm_mul_ps(pnx, inv), v_zero);
                            v_ny = simd4_select(ok, _mm_mul_ps(pny, inv), v_one);
                            v_nz = simd4_select(ok, _mm_mul_ps(pnz, inv), v_zero);
                        }

                        let v_hemi = _mm_fmadd_ps(v_ny, v_half, v_half);
                        let mut v_or = _mm_mul_ps(v_lr, _mm_fmadd_ps(_mm_set1_ps(0.14), v_hemi, _mm_set1_ps(0.10)));
                        let mut v_og = _mm_mul_ps(v_lg, _mm_fmadd_ps(_mm_set1_ps(0.15), v_hemi, _mm_set1_ps(0.11)));
                        let mut v_ob = _mm_mul_ps(v_lb, _mm_fmadd_ps(_mm_set1_ps(0.16), v_hemi, _mm_set1_ps(0.14)));

                        let mut v_vx = _mm_sub_ps(v_cam_x, v_wpx);
                        let mut v_vy = _mm_sub_ps(v_cam_y, v_wpy);
                        let mut v_vz = _mm_sub_ps(v_cam_z, v_wpz);
                        {
                            let l2 = simd4_dot3(v_vx, v_vy, v_vz, v_vx, v_vy, v_vz);
                            let ok = _mm_cmpgt_ps(l2, v_eps);
                            let inv = simd4_rsqrt(_mm_max_ps(l2, v_eps));
                            v_vx = simd4_select(ok, _mm_mul_ps(v_vx, inv), v_zero);
                            v_vy = simd4_select(ok, _mm_mul_ps(v_vy, inv), v_one);
                            v_vz = simd4_select(ok, _mm_mul_ps(v_vz, inv), v_zero);
                        }

                        for lgt in lights {
                            let (v_lx, v_ly, v_lz, v_atten) = if lgt.light_type == RB_LIGHT_DIRECTIONAL {
                                (_mm_set1_ps(lgt.px), _mm_set1_ps(lgt.py), _mm_set1_ps(lgt.pz), _mm_set1_ps(lgt.intensity))
                            } else {
                                let tlx = _mm_sub_ps(_mm_set1_ps(lgt.px), v_wpx);
                                let tly = _mm_sub_ps(_mm_set1_ps(lgt.py), v_wpy);
                                let tlz = _mm_sub_ps(_mm_set1_ps(lgt.pz), v_wpz);
                                let d2 = _mm_add_ps(simd4_dot3(tlx, tly, tlz, tlx, tly, tlz), v_d2_off);
                                let inv = simd4_rsqrt(d2);
                                (_mm_mul_ps(tlx, inv), _mm_mul_ps(tly, inv), _mm_mul_ps(tlz, inv), _mm_mul_ps(_mm_set1_ps(lgt.intensity), simd4_rcp(d2)))
                            };
                            let v_ndl = _mm_max_ps(simd4_dot3(v_nx, v_ny, v_nz, v_lx, v_ly, v_lz), v_zero);
                            let v_lit = _mm_cmpgt_ps(v_ndl, v_zero);
                            if _mm_movemask_ps(v_lit) != 0 {
                                let mut v_hx = _mm_add_ps(v_lx, v_vx);
                                let mut v_hy = _mm_add_ps(v_ly, v_vy);
                                let mut v_hz = _mm_add_ps(v_lz, v_vz);
                                let hl2 = simd4_dot3(v_hx, v_hy, v_hz, v_hx, v_hy, v_hz);
                                let hok = _mm_cmpgt_ps(hl2, v_eps);
                                let hinv = simd4_rsqrt(_mm_max_ps(hl2, v_eps));
                                v_hx = simd4_select(hok, _mm_mul_ps(v_hx, hinv), v_zero);
                                v_hy = simd4_select(hok, _mm_mul_ps(v_hy, hinv), v_one);
                                v_hz = simd4_select(hok, _mm_mul_ps(v_hz, hinv), v_zero);

                                let v_ndh = _mm_max_ps(simd4_dot3(v_nx, v_ny, v_nz, v_hx, v_hy, v_hz), v_zero);
                                let mut sp = _mm_mul_ps(v_ndh, v_ndh);
                                sp = _mm_mul_ps(sp, sp);
                                sp = _mm_mul_ps(sp, sp);
                                sp = _mm_mul_ps(sp, sp);
                                sp = _mm_mul_ps(sp, sp);
                                sp = _mm_mul_ps(sp, v_spec_s);

                                let v_diff = _mm_mul_ps(v_ndl, v_atten);
                                let v_sp = simd4_select(v_lit, _mm_mul_ps(sp, v_atten), v_zero);

                                v_or = _mm_fmadd_ps(_mm_fmadd_ps(v_lr, v_diff, v_sp), _mm_set1_ps(lgt.cr), v_or);
                                v_og = _mm_fmadd_ps(_mm_fmadd_ps(v_lg, v_diff, v_sp), _mm_set1_ps(lgt.cg), v_og);
                                v_ob = _mm_fmadd_ps(_mm_fmadd_ps(v_lb, v_diff, v_sp), _mm_set1_ps(lgt.cb), v_ob);
                            }
                        }

                        let mut or_a = [0.0f32; 4];
                        let mut og_a = [0.0f32; 4];
                        let mut ob_a = [0.0f32; 4];
                        _mm_storeu_ps(or_a.as_mut_ptr(), v_or);
                        _mm_storeu_ps(og_a.as_mut_ptr(), v_og);
                        _mm_storeu_ps(ob_a.as_mut_ptr(), v_ob);

                        for p in 0..4 {
                            if (mask & (1u32 << p)) == 0 {
                                continue;
                            }
                            let mut out_r = or_a[p];
                            let mut out_g = og_a[p];
                            let mut out_b = ob_a[p];
                            if HAS_EMISS {
                                let emip = scene.textures.get_unchecked(mat.emissive_tex as usize).mips.get_unchecked(0);
                                let (er, eg, eb, _) = sample_mip_bilinear(emip, qu[p], qv[p]);
                                out_r += er * er;
                                out_g += eg * eg;
                                out_b += eb * eb;
                            }
                            let pidx = qpidx[p] & (RB_TILE_PIXELS - 1);
                            *dp.add(pidx) = qz[p];
                            *rp.add(pidx) = out_r;
                            *gp.add(pidx) = out_g;
                            *bp.add(pidx) = out_b;
                        }
                    }
                }
            }
            b0_cur += step0_x * 2.0;
            b1_cur += step1_x * 2.0;
            qx += 2;
        }
        row_b0 += step0_y * 2.0;
        row_b1 += step1_y * 2.0;
        qy += 2;
    }
}

#[inline(always)]
fn rgb_luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

#[inline(always)]
fn pack_gamma_rgba(r: f32, g: f32, b: f32) -> u32 {
    let ir = clamp_i32((saturate(r).sqrt() * 255.0 + 0.5) as i32, 0, 255) as u32;
    let ig = clamp_i32((saturate(g).sqrt() * 255.0 + 0.5) as i32, 0, 255) as u32;
    let ib = clamp_i32((saturate(b).sqrt() * 255.0 + 0.5) as i32, 0, 255) as u32;
    ir | (ig << 8) | (ib << 16) | 0xFF00_0000
}

#[inline(always)]
unsafe fn read_tile_rgb_unchecked(tiles: &[TileTarget], tiles_x: usize, x: usize, y: usize) -> (f32, f32, f32) {
    let t = tiles.get_unchecked((y >> RB_TILE_SHIFT) * tiles_x + (x >> RB_TILE_SHIFT));
    let li = ((y & RB_TILE_MASK) << RB_TILE_SHIFT) | (x & RB_TILE_MASK);
    (*t.cr.get_unchecked(li), *t.cg.get_unchecked(li), *t.cb.get_unchecked(li))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fill_luma_row(dst: *mut f32, tiles: &[TileTarget], tiles_x: usize, y: usize, w: usize) {
    let ty = y >> RB_TILE_SHIFT;
    let ly = (y & RB_TILE_MASK) << RB_TILE_SHIFT;
    let v_lr = _mm256_set1_ps(0.299);
    let v_lg = _mm256_set1_ps(0.587);
    let v_lb = _mm256_set1_ps(0.114);
    let mut x = 0usize;
    while x < w {
        let t = tiles.get_unchecked(ty * tiles_x + (x >> RB_TILE_SHIFT));
        let span = (w - x).min(RB_TILE_SIZE);
        let rp = t.cr.as_ptr().add(ly);
        let gp = t.cg.as_ptr().add(ly);
        let bp = t.cb.as_ptr().add(ly);
        let mut sx = 0usize;
        while sx + 8 <= span {
            let r = _mm256_load_ps(rp.add(sx));
            let g = _mm256_load_ps(gp.add(sx));
            let b = _mm256_load_ps(bp.add(sx));
            let l = _mm256_fmadd_ps(v_lr, r, _mm256_fmadd_ps(v_lg, g, _mm256_mul_ps(v_lb, b)));
            _mm256_storeu_ps(dst.add(x + sx), l);
            sx += 8;
        }
        while sx < span {
            *dst.add(x + sx) = rgb_luma(*rp.add(sx), *gp.add(sx), *bp.add(sx));
            sx += 1;
        }
        x += span;
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fxaa_band_avx2(
    tiles: &[TileTarget],
    out_band: &mut [u32],
    scratch: &mut FxaaBandScratch,
    y0: usize,
    y1: usize,
    w: usize,
    h: usize,
    tiles_x: usize,
    stride_pixels: usize,
    enable_fxaa: bool,
) {
    if !enable_fxaa {
        for y in y0..y1 {
            let ty = y >> RB_TILE_SHIFT;
            let ly = (y & RB_TILE_MASK) << RB_TILE_SHIFT;
            let out_row = out_band.as_mut_ptr().add((y - y0) * stride_pixels);
            let mut x = 0usize;
            while x < w {
                let t = tiles.get_unchecked(ty * tiles_x + (x >> RB_TILE_SHIFT));
                let span = (w - x).min(RB_TILE_SIZE);
                let mut sx = 0usize;
                while sx + 8 <= span {
                    let off = ly + sx;
                    store_gamma8_rgba_avx2(
                        out_row.add(x + sx),
                        _mm256_load_ps(t.cr.as_ptr().add(off)),
                        _mm256_load_ps(t.cg.as_ptr().add(off)),
                        _mm256_load_ps(t.cb.as_ptr().add(off)),
                    );
                    sx += 8;
                }
                while sx < span {
                    let off = ly + sx;
                    *out_row.add(x + sx) = pack_gamma_rgba(*t.cr.get_unchecked(off), *t.cg.get_unchecked(off), *t.cb.get_unchecked(off));
                    sx += 1;
                }
                x += span;
            }
        }
        return;
    }

    let mut l_prev = scratch.luma_0.as_mut_ptr();
    let mut l_cur = scratch.luma_1.as_mut_ptr();
    let mut l_next = scratch.luma_2.as_mut_ptr();
    let y_prev = y0.saturating_sub(1);
    let y_next = (y0 + 1).min(h - 1);
    fill_luma_row(l_prev, tiles, tiles_x, y_prev, w);
    fill_luma_row(l_cur, tiles, tiles_x, y0, w);
    fill_luma_row(l_next, tiles, tiles_x, y_next, w);

    let v_thr_min = _mm256_set1_ps(0.0312);
    let v_thr_rel = _mm256_set1_ps(0.125);
    let v_red_min = _mm256_set1_ps(1.0 / 128.0);
    let v_red_mul = _mm256_set1_ps(0.03125);
    let v_neg4 = _mm256_set1_ps(-4.0);
    let v_pos4 = _mm256_set1_ps(4.0);

    for y in y0..y1 {
        let ty = y >> RB_TILE_SHIFT;
        let ly = (y & RB_TILE_MASK) << RB_TILE_SHIFT;
        let out_row = out_band.as_mut_ptr().add((y - y0) * stride_pixels);

        if y == 0 || y == h - 1 {
            let mut x = 0usize;
            while x < w {
                let t = tiles.get_unchecked(ty * tiles_x + (x >> RB_TILE_SHIFT));
                let span = (w - x).min(RB_TILE_SIZE);
                let mut sx = 0usize;
                while sx + 8 <= span {
                    let off = ly + sx;
                    store_gamma8_rgba_avx2(
                        out_row.add(x + sx),
                        _mm256_load_ps(t.cr.as_ptr().add(off)),
                        _mm256_load_ps(t.cg.as_ptr().add(off)),
                        _mm256_load_ps(t.cb.as_ptr().add(off)),
                    );
                    sx += 8;
                }
                while sx < span {
                    let off = ly + sx;
                    *out_row.add(x + sx) = pack_gamma_rgba(*t.cr.get_unchecked(off), *t.cg.get_unchecked(off), *t.cb.get_unchecked(off));
                    sx += 1;
                }
                x += span;
            }
        } else {
            let (r0, g0, b0) = read_tile_rgb_unchecked(tiles, tiles_x, 0, y);
            *out_row = pack_gamma_rgba(r0, g0, b0);

            let mut x = 1usize;
            while x + 8 < w {
                let lc = _mm256_loadu_ps(l_cur.add(x));
                let lnw = _mm256_loadu_ps(l_prev.add(x - 1));
                let lne = _mm256_loadu_ps(l_prev.add(x + 1));
                let lsw = _mm256_loadu_ps(l_next.add(x - 1));
                let lse = _mm256_loadu_ps(l_next.add(x + 1));

                let lmin = _mm256_min_ps(lc, _mm256_min_ps(_mm256_min_ps(lnw, lne), _mm256_min_ps(lsw, lse)));
                let lmax = _mm256_max_ps(lc, _mm256_max_ps(_mm256_max_ps(lnw, lne), _mm256_max_ps(lsw, lse)));
                let range = _mm256_sub_ps(lmax, lmin);
                let thresh = _mm256_max_ps(v_thr_min, _mm256_mul_ps(lmax, v_thr_rel));
                let mut edge_mask = _mm256_movemask_ps(_mm256_cmp_ps(range, thresh, _CMP_GT_OQ)) as u32;

                // Load base 8 pixels (contiguous inside a single 32px tile when aligned!)
                let mut fr_a = [0.0f32; 8];
                let mut fg_a = [0.0f32; 8];
                let mut fb_a = [0.0f32; 8];
                for i in 0..8 {
                    let (r, g, b) = read_tile_rgb_unchecked(tiles, tiles_x, x + i, y);
                    fr_a[i] = r;
                    fg_a[i] = g;
                    fb_a[i] = b;
                }

                if edge_mask != 0 {
                    let top = _mm256_add_ps(lnw, lne);
                    let bot = _mm256_add_ps(lsw, lse);
                    let lft = _mm256_add_ps(lnw, lsw);
                    let rgt = _mm256_add_ps(lne, lse);
                    let dx_raw = _mm256_sub_ps(bot, top);
                    let dy_raw = _mm256_sub_ps(lft, rgt);
                    let reduce = _mm256_max_ps(_mm256_mul_ps(_mm256_add_ps(top, bot), v_red_mul), v_red_min);
                    let inv_min = _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_add_ps(_mm256_min_ps(simd8_abs(dx_raw), simd8_abs(dy_raw)), reduce));
                    let mut dx_a = [0.0f32; 8];
                    let mut dy_a = [0.0f32; 8];
                    let mut lmin_a = [0.0f32; 8];
                    let mut lmax_a = [0.0f32; 8];
                    _mm256_storeu_ps(dx_a.as_mut_ptr(), simd8_clamp(_mm256_mul_ps(dx_raw, inv_min), v_neg4, v_pos4));
                    _mm256_storeu_ps(dy_a.as_mut_ptr(), simd8_clamp(_mm256_mul_ps(dy_raw, inv_min), v_neg4, v_pos4));
                    _mm256_storeu_ps(lmin_a.as_mut_ptr(), lmin);
                    _mm256_storeu_ps(lmax_a.as_mut_ptr(), lmax);

                    while edge_mask != 0 {
                        let i = edge_mask.trailing_zeros() as usize;
                        edge_mask &= edge_mask - 1;
                        let px = x + i;
                        let dx = dx_a[i];
                        let dy = dy_a[i];
                        let sx1 = clamp_i32((px as f32 + dx * (1.0 / 3.0 - 0.5) + 0.5) as i32, 0, w as i32 - 1) as usize;
                        let sy1 = clamp_i32((y as f32 + dy * (1.0 / 3.0 - 0.5) + 0.5) as i32, 0, h as i32 - 1) as usize;
                        let sx2 = clamp_i32((px as f32 + dx * (2.0 / 3.0 - 0.5) + 0.5) as i32, 0, w as i32 - 1) as usize;
                        let sy2 = clamp_i32((y as f32 + dy * (2.0 / 3.0 - 0.5) + 0.5) as i32, 0, h as i32 - 1) as usize;
                        let (r1, g1, b1) = read_tile_rgb_unchecked(tiles, tiles_x, sx1, sy1);
                        let (r2, g2, b2) = read_tile_rgb_unchecked(tiles, tiles_x, sx2, sy2);
                        let ar = 0.5 * (r1 + r2);
                        let ag = 0.5 * (g1 + g2);
                        let ab = 0.5 * (b1 + b2);
                        let la = rgb_luma(ar, ag, ab);
                        if la >= lmin_a[i] && la <= lmax_a[i] {
                            fr_a[i] = ar;
                            fg_a[i] = ag;
                            fb_a[i] = ab;
                        }
                    }
                }

                store_gamma8_rgba_avx2(
                    out_row.add(x),
                    _mm256_loadu_ps(fr_a.as_ptr()),
                    _mm256_loadu_ps(fg_a.as_ptr()),
                    _mm256_loadu_ps(fb_a.as_ptr()),
                );
                x += 8;
            }

            while x < w - 1 {
                let lc = *l_cur.add(x);
                let lnw = *l_prev.add(x - 1);
                let lne = *l_prev.add(x + 1);
                let lsw = *l_next.add(x - 1);
                let lse = *l_next.add(x + 1);
                let lmin = min_f32(lc, min_f32(min_f32(lnw, lne), min_f32(lsw, lse)));
                let lmax = max_f32(lc, max_f32(max_f32(lnw, lne), max_f32(lsw, lse)));
                let (mut fr, mut fg, mut fb) = read_tile_rgb_unchecked(tiles, tiles_x, x, y);
                if (lmax - lmin) > max_f32(0.0312, lmax * 0.125) {
                    let mut dx = -((lnw + lne) - (lsw + lse));
                    let mut dy = (lnw + lsw) - (lne + lse);
                    let red = max_f32((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
                    let inv = 1.0 / (min_f32(dx.abs(), dy.abs()) + red);
                    dx = clamp_f32(dx * inv, -4.0, 4.0);
                    dy = clamp_f32(dy * inv, -4.0, 4.0);
                    let sx1 = clamp_i32((x as f32 + dx * (1.0 / 3.0 - 0.5) + 0.5) as i32, 0, w as i32 - 1) as usize;
                    let sy1 = clamp_i32((y as f32 + dy * (1.0 / 3.0 - 0.5) + 0.5) as i32, 0, h as i32 - 1) as usize;
                    let sx2 = clamp_i32((x as f32 + dx * (2.0 / 3.0 - 0.5) + 0.5) as i32, 0, w as i32 - 1) as usize;
                    let sy2 = clamp_i32((y as f32 + dy * (2.0 / 3.0 - 0.5) + 0.5) as i32, 0, h as i32 - 1) as usize;
                    let (r1, g1, b1) = read_tile_rgb_unchecked(tiles, tiles_x, sx1, sy1);
                    let (r2, g2, b2) = read_tile_rgb_unchecked(tiles, tiles_x, sx2, sy2);
                    let ar = 0.5 * (r1 + r2);
                    let ag = 0.5 * (g1 + g2);
                    let ab = 0.5 * (b1 + b2);
                    let la = rgb_luma(ar, ag, ab);
                    if la >= lmin && la <= lmax {
                        fr = ar;
                        fg = ag;
                        fb = ab;
                    }
                }
                *out_row.add(x) = pack_gamma_rgba(fr, fg, fb);
                x += 1;
            }
            let (re, ge, be) = read_tile_rgb_unchecked(tiles, tiles_x, w - 1, y);
            *out_row.add(w - 1) = pack_gamma_rgba(re, ge, be);
        }

        let tmp = l_prev;
        l_prev = l_cur;
        l_cur = l_next;
        l_next = tmp;
        if y + 1 < y1 && y + 2 < h {
            fill_luma_row(l_next, tiles, tiles_x, y + 2, w);
        }
    }
}
