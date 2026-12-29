//! Zero-`unsafe`, data-oriented SoA software renderer mirroring `workers/cpp/src/renderer.cpp`.
//!
//! Rust-specific optimizations (100% safe, enforced by `#![forbid(unsafe_code)]` in `main.rs`):
//!   - Tile-major SoA render targets (`TileTarget` = 4 x `[f32; 1024]` = 16 KB/tile, fits in L1d).
//!     `parallel_for_slice_mut` hands each thread exclusive `&mut TileTarget` with zero locks.
//!   - Preallocated per-chunk `ScreenTri` / `TileBinNode` pools with O(1) cursor reset per frame.
//!   - `wide` portable SIMD (`f32x4` for 2x2 quads, `i32x4` fixed-point bilinear, `f32x8` clears/FXAA).
//!   - Const-generic shader specialization (`<HAS_ALBEDO, HAS_NORMAL, ALPHA_CUT, HAS_EMISS>`).
//!   - FXAA 16-row bands with L1d-resident 3-row rolling luma buffer writing straight into SHM `&mut [u32]`.

use std::time::Instant;

use wide::{f32x4, f32x8, i32x4, i32x8, CmpGe, CmpGt, CmpLt};

use rb_shared::math::{
    clamp_f32, clamp_i32, fast_floor_i32, fast_log2, lerp, max_f32, max_i32, min_f32, min_i32,
    saturate, Mat4, Vec3,
};
use rb_shared::protocol::{
    RbShmHeader, RB_LIGHT_DIRECTIONAL, RB_MAT_ALPHA_CUTOUT, RB_MAT_DOUBLE_SIDED, RB_PASS_ALPHA,
    RB_PASS_ANISO, RB_PASS_FXAA, RB_PASS_NORMALMAP,
};
use rb_shared::scene::{Material, Scene, Texture, TextureMip};
use rb_shared::thread_pool::RbThreadPool;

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

/// Private per-thread geometry + binning sub-arena (zero locks, zero atomics).
struct GeomBinChunk {
    tris: Vec<ScreenTri>,
    tri_count: usize,
    submitted: u32,
    nodes: Vec<TileBinNode>,
    node_count: usize,
    bins: Vec<TileBin>,
}

/// Contiguous L1d-friendly `32x32` tile render target (16 KB total SoA per tile).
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

#[derive(Clone, Copy, Default)]
struct AnisoParams {
    mip_idx: usize,
    taps: usize,
    inv_taps: f32,
    step_u: f32,
    step_v: f32,
    start_off_u: f32,
    start_off_v: f32,
}

#[derive(Clone, Copy, Default)]
struct TexSample {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

pub struct RendererSafe {
    width: usize,
    height: usize,
    stride_pixels: usize,
    tiles_x: usize,
    tiles_y: usize,
    tile_count: usize,
    chunk_count: usize,

    tiles: Vec<TileTarget>,
    chunks: Vec<GeomBinChunk>,

    // Scratch buffers reused every frame (O(1) reuse, zero allocations).
    mesh_voff: Vec<usize>,
    clip_x: Vec<f32>,
    clip_y: Vec<f32>,
    clip_z: Vec<f32>,
    clip_w: Vec<f32>,
    prep_lights: Vec<PreparedLight>,
    luma_bands: Vec<Vec<f32>>,
    arena_peak_bytes: u64,
}

#[inline(always)]
fn simd4_rcp(x: f32x4) -> f32x4 {
    let r = x.recip();
    r * f32x4::splat(2.0).mul_add(f32x4::ONE, -(x * r))
}

#[inline(always)]
fn simd4_rsqrt(x: f32x4) -> f32x4 {
    let y = x.recip_sqrt();
    let half = f32x4::splat(-0.5);
    let t15 = f32x4::splat(1.5);
    let xyy = x * (y * y);
    y * half.mul_add(xyy, t15)
}

#[inline(always)]
fn simd4_dot3(
    ax: f32x4,
    ay: f32x4,
    az: f32x4,
    bx: f32x4,
    by: f32x4,
    bz: f32x4,
) -> f32x4 {
    ax.mul_add(bx, ay.mul_add(by, az * bz))
}

#[inline(always)]
fn simd8_clamp01(v: f32x8) -> f32x8 {
    v.max(f32x8::ZERO).min(f32x8::ONE)
}

#[inline(always)]
fn lerp_clip_vert(a: &ClipVert, b: &ClipVert, t: f32) -> ClipVert {
    ClipVert {
        cx: lerp(a.cx, b.cx, t),
        cy: lerp(a.cy, b.cy, t),
        cz: lerp(a.cz, b.cz, t),
        cw: lerp(a.cw, b.cw, t),
        wx: lerp(a.wx, b.wx, t),
        wy: lerp(a.wy, b.wy, t),
        wz: lerp(a.wz, b.wz, t),
        nx: lerp(a.nx, b.nx, t),
        ny: lerp(a.ny, b.ny, t),
        nz: lerp(a.nz, b.nz, t),
        tx: lerp(a.tx, b.tx, t),
        ty: lerp(a.ty, b.ty, t),
        tz: lerp(a.tz, b.tz, t),
        tw: a.tw,
        u: lerp(a.u, b.u, t),
        v: lerp(a.v, b.v, t),
    }
}

#[inline(always)]
fn clip_tri_near_plane(in_v: &[ClipVert; 3], z_near: f32, out_v: &mut [ClipVert; 4]) -> usize {
    let mut out_count = 0usize;
    for i in 0..3 {
        let cur = &in_v[i];
        let prev = &in_v[(i + 2) % 3];
        let cur_in = cur.cw >= z_near && cur.cz >= 0.0;
        let prev_in = prev.cw >= z_near && prev.cz >= 0.0;

        if cur_in != prev_in {
            let d_prev = prev.cw - z_near;
            let d_cur = cur.cw - z_near;
            let denom = d_prev - d_cur;
            let t = if denom.abs() > 1e-6 {
                saturate(d_prev / denom)
            } else {
                0.0
            };
            if out_count < 4 {
                out_v[out_count] = lerp_clip_vert(prev, cur, t);
                out_count += 1;
            }
        }
        if cur_in && out_count < 4 {
            out_v[out_count] = *cur;
            out_count += 1;
        }
    }
    out_count
}

#[inline(always)]
fn setup_screen_tri(
    v: &[ClipVert; 3],
    w: usize,
    h: usize,
    mat_idx: u32,
    double_sided: bool,
) -> Option<ScreenTri> {
    let fw = w as f32;
    let fh = h as f32;

    let mut sx = [0.0f32; 3];
    let mut sy = [0.0f32; 3];
    let mut sz = [0.0f32; 3];
    let mut iw = [0.0f32; 3];

    for k in 0..3 {
        let inv_w = 1.0 / v[k].cw;
        let ndc_x = v[k].cx * inv_w;
        let ndc_y = v[k].cy * inv_w;
        let ndc_z = v[k].cz * inv_w;
        sx[k] = (ndc_x * 0.5 + 0.5) * fw;
        sy[k] = (1.0 - (ndc_y * 0.5 + 0.5)) * fh;
        sz[k] = ndc_z;
        iw[k] = inv_w;
    }

    // Signed 2x screen-space area (Y-down: CCW front faces are negative).
    let area2 = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
    if !double_sided && area2 >= 0.0 {
        return None;
    }
    if area2.abs() < 1e-4 {
        return None;
    }

    let fmin_x = min_f32(sx[0], min_f32(sx[1], sx[2]));
    let fmax_x = max_f32(sx[0], max_f32(sx[1], sx[2]));
    let fmin_y = min_f32(sy[0], min_f32(sy[1], sy[2]));
    let fmax_y = max_f32(sy[0], max_f32(sy[1], sy[2]));

    if fmax_x < 0.0 || fmin_x >= fw || fmax_y < 0.0 || fmin_y >= fh {
        return None;
    }

    // Align bbox origin down to even 2x2 quad boundary.
    let min_x = max_i32(0, (fmin_x.floor() as i32) & !1);
    let min_y = max_i32(0, (fmin_y.floor() as i32) & !1);
    let max_x = min_i32(w as i32 - 1, fmax_x.ceil() as i32);
    let max_y = min_i32(h as i32 - 1, fmax_y.ceil() as i32);
    if min_x > max_x || min_y > max_y {
        return None;
    }

    let mut out = ScreenTri {
        sx,
        sy,
        sz,
        inv_w: iw,
        tan_w: v[0].tw,
        min_x,
        max_x,
        min_y,
        max_y,
        inv_area: 1.0 / area2,
        min_z: min_f32(sz[0], min_f32(sz[1], sz[2])),
        material_index: mat_idx,
        ..ScreenTri::default()
    };

    for k in 0..3 {
        let o = iw[k];
        out.u_ow[k] = v[k].u * o;
        out.v_ow[k] = v[k].v * o;
        out.wx_ow[k] = v[k].wx * o;
        out.wy_ow[k] = v[k].wy * o;
        out.wz_ow[k] = v[k].wz * o;
        out.nx_ow[k] = v[k].nx * o;
        out.ny_ow[k] = v[k].ny * o;
        out.nz_ow[k] = v[k].nz * o;
        out.tx_ow[k] = v[k].tx * o;
        out.ty_ow[k] = v[k].ty * o;
        out.tz_ow[k] = v[k].tz * o;
    }

    Some(out)
}

#[inline(always)]
fn tile_bin_push(chunk: &mut GeomBinChunk, bin_idx: usize, tri_idx: u32) {
    let tail_id = chunk.bins[bin_idx].tail;
    let need_new = if tail_id == NONE_IDX {
        true
    } else {
        chunk.nodes[tail_id as usize].count as usize >= RB_BIN_BLOCK_TRIS
    };

    let target_id = if need_new {
        if chunk.node_count >= chunk.nodes.len() {
            return;
        }
        let new_id = chunk.node_count as u32;
        chunk.node_count += 1;
        chunk.nodes[new_id as usize].count = 0;
        chunk.nodes[new_id as usize].next = NONE_IDX;
        if chunk.bins[bin_idx].head == NONE_IDX {
            chunk.bins[bin_idx].head = new_id;
        } else {
            chunk.nodes[tail_id as usize].next = new_id;
        }
        chunk.bins[bin_idx].tail = new_id;
        new_id
    } else {
        tail_id
    };

    let node = &mut chunk.nodes[target_id as usize];
    node.indices[node.count as usize] = tri_idx;
    node.count += 1;
}

#[inline(always)]
fn bin_single_tri(
    chunk: &mut GeomBinChunk,
    tiles_x: usize,
    tiles_y: usize,
    tri: &ScreenTri,
    tri_idx: u32,
) {
    let max_tx = tiles_x as i32 - 1;
    let max_ty = tiles_y as i32 - 1;
    let tx0 = clamp_i32(tri.min_x >> RB_TILE_SHIFT, 0, max_tx) as usize;
    let tx1 = clamp_i32(tri.max_x >> RB_TILE_SHIFT, 0, max_tx) as usize;
    let ty0 = clamp_i32(tri.min_y >> RB_TILE_SHIFT, 0, max_ty) as usize;
    let ty1 = clamp_i32(tri.max_y >> RB_TILE_SHIFT, 0, max_ty) as usize;

    for ty in ty0..=ty1 {
        let row = ty * tiles_x;
        for tx in tx0..=tx1 {
            tile_bin_push(chunk, row + tx, tri_idx);
        }
    }
}

#[inline(always)]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

#[inline(always)]
fn compute_aniso_params(
    tex: &Texture,
    du_dx: f32,
    dv_dx: f32,
    du_dy: f32,
    dv_dy: f32,
    enable_aniso: bool,
) -> AnisoParams {
    if !enable_aniso || tex.mip_count <= 1 {
        return AnisoParams {
            mip_idx: 0,
            taps: 1,
            inv_taps: 1.0,
            ..AnisoParams::default()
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

    let (major_len_sq, minor_len_sq, maj_du, maj_dv) = if len_x_sq >= len_y_sq {
        (len_x_sq, len_y_sq, du_dx, dv_dx)
    } else {
        (len_y_sq, len_x_sq, du_dy, dv_dy)
    };

    let major_len = max_f32(major_len_sq, 1e-6).sqrt();
    let minor_len = max_f32(minor_len_sq, 1e-6).sqrt();

    let mut ratio = major_len / minor_len;
    if ratio > 8.0 {
        ratio = 8.0;
    }
    let taps = clamp_i32((ratio + 0.9999) as i32, 1, 8) as usize;

    let inv_taps = 1.0 / (taps as f32);
    let effective_minor = max_f32(major_len * inv_taps, minor_len);
    let lod_f = max_f32(0.0, fast_log2(max_f32(effective_minor, 1.0)));
    let max_mip = (tex.mip_count - 1) as i32;

    let step_u = maj_du * inv_taps;
    let step_v = maj_dv * inv_taps;
    AnisoParams {
        mip_idx: clamp_i32(lod_f as i32, 0, max_mip) as usize,
        taps,
        inv_taps,
        step_u,
        step_v,
        start_off_u: -maj_du * 0.5 + step_u * 0.5,
        start_off_v: -maj_dv * 0.5 + step_v * 0.5,
    }
}

#[inline(always)]
fn unpack_u32_i32x4(c: u32) -> i32x4 {
    i32x4::new([
        (c & 0xFF) as i32,
        ((c >> 8) & 0xFF) as i32,
        ((c >> 16) & 0xFF) as i32,
        ((c >> 24) & 0xFF) as i32,
    ])
}

#[inline(always)]
fn bilinear_blend_4u32_fixed(
    c00: u32,
    c10: u32,
    c01: u32,
    c11: u32,
    tx: i32,
    ty: i32,
) -> i32x4 {
    let om_tx = 256 - tx;
    let om_ty = 256 - ty;

    let p00 = unpack_u32_i32x4(c00);
    let p10 = unpack_u32_i32x4(c10);
    let p01 = unpack_u32_i32x4(c01);
    let p11 = unpack_u32_i32x4(c11);

    let w00 = i32x4::splat(om_tx * om_ty);
    let w10 = i32x4::splat(tx * om_ty);
    let w01 = i32x4::splat(om_tx * ty);
    let w11 = i32x4::splat(tx * ty);

    (p00 * w00 + p10 * w10) + (p01 * w01 + p11 * w11)
}

#[inline(always)]
fn fixed_rgba_to_sample(sum_i: i32x4, scale: f32) -> TexSample {
    let arr = sum_i.to_array();
    TexSample {
        r: arr[0] as f32 * scale,
        g: arr[1] as f32 * scale,
        b: arr[2] as f32 * scale,
        a: arr[3] as f32 * scale,
    }
}

#[inline(always)]
fn sample_mip_bilinear_pow2_fixed(mip: &TextureMip, u: f32, v: f32) -> i32x4 {
    let fx = u * mip.width as f32 - 0.5;
    let fy = v * mip.height as f32 - 0.5;
    let ix = fast_floor_i32(fx);
    let iy = fast_floor_i32(fy);
    let tx = clamp_i32(((fx - ix as f32) * 256.0) as i32, 0, 256);
    let ty = clamp_i32(((fy - iy as f32) * 256.0) as i32, 0, 256);

    let x0 = (ix & mip.w_mask) as usize;
    let x1 = ((ix + 1) & mip.w_mask) as usize;
    let y0 = (iy & mip.h_mask) as usize;
    let y1 = ((iy + 1) & mip.h_mask) as usize;

    let sh = mip.w_shift;
    let r0 = y0 << sh;
    let r1 = y1 << sh;
    let px = &mip.pixels;
    bilinear_blend_4u32_fixed(px[r0 + x0], px[r0 + x1], px[r1 + x0], px[r1 + x1], tx, ty)
}

#[inline(always)]
fn sample_mip_bilinear(mip: &TextureMip, u: f32, v: f32) -> TexSample {
    if mip.w_mask != 0 && mip.h_mask != 0 {
        return fixed_rgba_to_sample(sample_mip_bilinear_pow2_fixed(mip, u, v), INV_255_FIXED16);
    }

    let fx = u * mip.width as f32 - 0.5;
    let fy = v * mip.height as f32 - 0.5;
    let ix = fast_floor_i32(fx);
    let iy = fast_floor_i32(fy);

    let mw = mip.width as i32;
    let mh = mip.height as i32;
    let x0 = (((ix % mw) + mw) % mw) as usize;
    let x1 = (x0 + 1) % mip.width;
    let y0 = (((iy % mh) + mh) % mh) as usize;
    let y1 = (y0 + 1) % mip.height;

    let w = mip.width;
    let px = &mip.pixels;
    let tx = clamp_i32(((fx - ix as f32) * 256.0) as i32, 0, 256);
    let ty = clamp_i32(((fy - iy as f32) * 256.0) as i32, 0, 256);
    fixed_rgba_to_sample(
        bilinear_blend_4u32_fixed(
            px[y0 * w + x0],
            px[y0 * w + x1],
            px[y1 * w + x0],
            px[y1 * w + x1],
            tx,
            ty,
        ),
        INV_255_FIXED16,
    )
}

#[inline(always)]
fn sample_texture_aniso_fast(tex: &Texture, ap: &AnisoParams, u: f32, v: f32) -> TexSample {
    let mip_idx = ap.mip_idx.min(tex.mip_count - 1);
    let mip = &tex.mips[mip_idx];

    if ap.taps == 1 {
        return sample_mip_bilinear(mip, u, v);
    }

    let mut su = u + ap.start_off_u;
    let mut sv = v + ap.start_off_v;

    if mip.w_mask != 0 && mip.h_mask != 0 {
        if ap.taps >= 5 {
            // 8-wide SIMD anisotropic coordinate, wrap, and fixed-point weight setup.
            let v_lane = f32x8::new([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
            let v_su = f32x8::splat(ap.step_u).mul_add(v_lane, f32x8::splat(su));
            let v_sv = f32x8::splat(ap.step_v).mul_add(v_lane, f32x8::splat(sv));

            let v_half = f32x8::splat(0.5);
            let v_fx = v_su.mul_add(f32x8::splat(mip.width as f32), -v_half);
            let v_fy = v_sv.mul_add(f32x8::splat(mip.height as f32), -v_half);

            let v_ix_t = v_fx.trunc_int();
            let v_iy_t = v_fy.trunc_int();
            let v_ix = v_ix_t - v_fx.cmp_lt(v_ix_t.round_float()).blend(f32x8::ONE, f32x8::ZERO).trunc_int();
            let v_iy = v_iy_t - v_fy.cmp_lt(v_iy_t.round_float()).blend(f32x8::ONE, f32x8::ZERO).trunc_int();

            let v_256 = f32x8::splat(256.0);
            let v_tx = ((v_fx - v_ix.round_float()) * v_256).trunc_int();
            let v_ty = ((v_fy - v_iy.round_float()) * v_256).trunc_int();

            let v_wmask = i32x8::splat(mip.w_mask);
            let v_hmask = i32x8::splat(mip.h_mask);
            let v_one = i32x8::splat(1);
            let v_x0 = v_ix & v_wmask;
            let v_x1 = (v_ix + v_one) & v_wmask;
            let v_y0 = v_iy & v_hmask;
            let v_y1 = (v_iy + v_one) & v_hmask;

            let x0a = v_x0.to_array();
            let x1a = v_x1.to_array();
            let y0a = v_y0.to_array();
            let y1a = v_y1.to_array();
            let txa = v_tx.to_array();
            let tya = v_ty.to_array();

            let sh = mip.w_shift;
            let px = &mip.pixels;
            let mut acc = i32x4::ZERO;
            for t in 0..ap.taps {
                let r0 = (y0a[t] as usize) << sh;
                let r1 = (y1a[t] as usize) << sh;
                let c00 = px[r0 + x0a[t] as usize];
                let c10 = px[r0 + x1a[t] as usize];
                let c01 = px[r1 + x0a[t] as usize];
                let c11 = px[r1 + x1a[t] as usize];
                acc += bilinear_blend_4u32_fixed(c00, c10, c01, c11, txa[t], tya[t]);
            }
            return fixed_rgba_to_sample(acc, ap.inv_taps * INV_255_FIXED16);
        }

        let mut acc = i32x4::ZERO;
        for _ in 0..ap.taps {
            acc += sample_mip_bilinear_pow2_fixed(mip, su, sv);
            su += ap.step_u;
            sv += ap.step_v;
        }
        return fixed_rgba_to_sample(acc, ap.inv_taps * INV_255_FIXED16);
    }

    let mut ar = 0.0f32;
    let mut ag = 0.0f32;
    let mut ab = 0.0f32;
    let mut aa = 0.0f32;
    for _ in 0..ap.taps {
        let s = sample_mip_bilinear(mip, su, sv);
        ar += s.r;
        ag += s.g;
        ab += s.b;
        aa += s.a;
        su += ap.step_u;
        sv += ap.step_v;
    }
    TexSample {
        r: ar * ap.inv_taps,
        g: ag * ap.inv_taps,
        b: ab * ap.inv_taps,
        a: aa * ap.inv_taps,
    }
}

/// Const-generic specialized 2x2 quad triangle rasterizer.
/// Mirrors C++20 `template<bool HasAlbedo, bool HasNormal, bool AlphaCut, bool HasEmiss>`.
const RB_VIS_EMPTY: u32 = u32::MAX;

fn compute_tile_max_z(depth: &[f32; RB_TILE_PIXELS]) -> f32 {
    let mut v_max = f32x8::ZERO;
    for chunk in depth.chunks_exact(8) {
        let v = f32x8::new([
            chunk[0], chunk[1], chunk[2], chunk[3],
            chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        v_max = v_max.max(v);
    }
    let tmp = v_max.to_array();
    let mut m = tmp[0];
    for &v in &tmp[1..] {
        if v > m { m = v; }
    }
    m
}

#[allow(clippy::too_many_arguments)]
fn vis_write_tri<const HAS_ALBEDO: bool, const ALPHA_CUT: bool>(
    depth: &mut [f32; RB_TILE_PIXELS],
    vis: &mut [u32; RB_TILE_PIXELS],
    scene: &Scene,
    tri: &ScreenTri,
    mat: &Material,
    vis_id: u32,
    tile_x0: i32,
    tile_y0: i32,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    row_b0: f32,
    row_b1: f32,
    step0_x: f32,
    step0_y: f32,
    step1_x: f32,
    step1_y: f32,
    use_aniso: bool,
    unfilled: &mut u32,
) {
    if ALPHA_CUT && !HAS_ALBEDO && mat.base_color[3] < 0.5 {
        return;
    }
    let v_step0_off = f32x4::new([0.0, step0_x, step0_y, step0_x + step0_y]);
    let v_step1_off = f32x4::new([0.0, step1_x, step1_y, step1_x + step1_y]);
    let v_one = f32x4::ONE;
    let v_zero = f32x4::ZERO;
    let v_sz0 = f32x4::splat(tri.sz[0]);
    let v_sz1 = f32x4::splat(tri.sz[1]);
    let v_sz2 = f32x4::splat(tri.sz[2]);

    let mut process_quad = |qx: i32, qy: i32, b0_cur: f32, b1_cur: f32, bound_mask: u32, trivial_in: bool| {
        let vb0 = f32x4::splat(b0_cur) + v_step0_off;
        let vb1 = f32x4::splat(b1_cur) + v_step1_off;
        let vb2 = (v_one - vb0) - vb1;
        let mut mask = bound_mask;
        if !trivial_in {
            let v_in = vb0.cmp_ge(v_zero) & vb1.cmp_ge(v_zero) & vb2.cmp_ge(v_zero);
            mask &= v_in.move_mask() as u32;
            if mask == 0 {
                return;
            }
        }
        let qz = vb0.mul_add(v_sz0, vb1.mul_add(v_sz1, vb2 * v_sz2)).to_array();
        let ly = (qy - tile_y0) as usize;
        let lx = (qx - tile_x0) as usize;

        if ALPHA_CUT && HAS_ALBEDO {
            let mut survive = 0u32;
            for p in 0..4 {
                if (mask & (1u32 << p)) != 0 {
                    let pidx = (ly + (p >> 1)) * RB_TILE_SIZE + (lx + (p & 1));
                    let z = qz[p];
                    if z >= 0.0 && z <= 1.0 && z < depth[pidx] {
                        survive |= 1u32 << p;
                    }
                }
            }
            if survive == 0 {
                return;
            }
            let v_iw0 = f32x4::splat(tri.inv_w[0]);
            let v_iw1 = f32x4::splat(tri.inv_w[1]);
            let v_iw2 = f32x4::splat(tri.inv_w[2]);
            let v_u0 = f32x4::splat(tri.u_ow[0]);
            let v_u1 = f32x4::splat(tri.u_ow[1]);
            let v_u2 = f32x4::splat(tri.u_ow[2]);
            let v_v0 = f32x4::splat(tri.v_ow[0]);
            let v_v1 = f32x4::splat(tri.v_ow[1]);
            let v_v2 = f32x4::splat(tri.v_ow[2]);
            let viw = vb0.mul_add(v_iw0, vb1.mul_add(v_iw1, vb2 * v_iw2));
            let vw = simd4_rcp(viw.max(f32x4::splat(1e-8)));
            let qu = (vb0.mul_add(v_u0, vb1.mul_add(v_u1, vb2 * v_u2)) * vw).to_array();
            let qv = (vb0.mul_add(v_v0, vb1.mul_add(v_v1, vb2 * v_v2)) * vw).to_array();
            let atex = &scene.textures[mat.albedo_tex as usize];
            let ap = compute_aniso_params(atex, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
            let base_a = mat.base_color[3];
            while survive != 0 {
                let p = survive.trailing_zeros() as usize;
                survive &= survive - 1;
                let s = sample_texture_aniso_fast(atex, &ap, qu[p], qv[p]);
                if base_a * s.a < 0.5 {
                    continue;
                }
                let pidx = (ly + (p >> 1)) * RB_TILE_SIZE + (lx + (p & 1));
                if *unfilled != 0 && depth[pidx] == 1.0 {
                    *unfilled -= 1;
                }
                depth[pidx] = qz[p];
                vis[pidx] = vis_id;
            }
        } else {
            while mask != 0 {
                let p = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let pidx = (ly + (p >> 1)) * RB_TILE_SIZE + (lx + (p & 1));
                let z = qz[p];
                if z >= 0.0 && z <= 1.0 && z < depth[pidx] {
                    if *unfilled != 0 && depth[pidx] == 1.0 {
                        *unfilled -= 1;
                    }
                    depth[pidx] = z;
                    vis[pidx] = vis_id;
                }
            }
        }
    };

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
                let c00_0 = blk_b0; let c00_1 = blk_b1; let c00_2 = 1.0 - c00_0 - c00_1;
                let c10_0 = blk_b0 + step0_x * dx; let c10_1 = blk_b1 + step1_x * dx; let c10_2 = 1.0 - c10_0 - c10_1;
                let c01_0 = blk_b0 + step0_y * dy; let c01_1 = blk_b1 + step1_y * dy; let c01_2 = 1.0 - c01_0 - c01_1;
                let c11_0 = c10_0 + step0_y * dy; let c11_1 = c10_1 + step1_y * dy; let c11_2 = 1.0 - c11_0 - c11_1;
                if (c00_0 < 0.0 && c10_0 < 0.0 && c01_0 < 0.0 && c11_0 < 0.0)
                    || (c00_1 < 0.0 && c10_1 < 0.0 && c01_1 < 0.0 && c11_1 < 0.0)
                    || (c00_2 < 0.0 && c10_2 < 0.0 && c01_2 < 0.0 && c11_2 < 0.0)
                {
                    blk_b0 += step0_x * 8.0; blk_b1 += step1_x * 8.0; bx += 8; continue;
                }
                let trivial_in = (c00_0 >= 0.0 && c10_0 >= 0.0 && c01_0 >= 0.0 && c11_0 >= 0.0)
                    && (c00_1 >= 0.0 && c10_1 >= 0.0 && c01_1 >= 0.0 && c11_1 >= 0.0)
                    && (c00_2 >= 0.0 && c10_2 >= 0.0 && c01_2 >= 0.0 && c11_2 >= 0.0);
                let mut rb0 = blk_b0; let mut rb1 = blk_b1;
                let mut qy = by;
                while qy <= by_end {
                    let y_mask = if qy + 1 <= by_end { 0xFu32 } else { 0x3u32 };
                    let mut b0_cur = rb0; let mut b1_cur = rb1;
                    let mut qx = bx;
                    while qx <= bx_end {
                        let x_mask = if qx + 1 <= bx_end { 0xFu32 } else { 0x5u32 };
                        process_quad(qx, qy, b0_cur, b1_cur, x_mask & y_mask, trivial_in);
                        b0_cur += step0_x * 2.0; b1_cur += step1_x * 2.0; qx += 2;
                    }
                    rb0 += step0_y * 2.0; rb1 += step1_y * 2.0; qy += 2;
                }
                blk_b0 += step0_x * 8.0; blk_b1 += step1_x * 8.0; bx += 8;
            }
            block_row_b0 += step0_y * 8.0; block_row_b1 += step1_y * 8.0; by += 8;
        }
        return;
    }

    let mut rb0 = row_b0; let mut rb1 = row_b1;
    let mut qy = y0;
    while qy <= y1 {
        let y_mask = if qy + 1 <= y1 { 0xFu32 } else { 0x3u32 };
        let mut b0_cur = rb0; let mut b1_cur = rb1;
        let mut qx = x0;
        while qx <= x1 {
            let x_mask = if qx + 1 <= x1 { 0xFu32 } else { 0x5u32 };
            process_quad(qx, qy, b0_cur, b1_cur, x_mask & y_mask, false);
            b0_cur += step0_x * 2.0; b1_cur += step1_x * 2.0; qx += 2;
        }
        rb0 += step0_y * 2.0; rb1 += step1_y * 2.0; qy += 2;
    }
}

#[allow(clippy::too_many_arguments)]
fn shade_vis_quad<const HAS_ALBEDO: bool, const HAS_NORMAL: bool, const HAS_EMISS: bool>(
    tri: &ScreenTri,
    mat: &Material,
    scene: &Scene,
    lights: &[PreparedLight],
    cam_pos: Vec3,
    tile: &mut TileTarget,
    qx: i32,
    qy: i32,
    ly: usize,
    lx: usize,
    mask: u32,
    use_aniso: bool,
) {
    let inv_area = tri.inv_area;
    let step0_x = (tri.sy[1] - tri.sy[2]) * inv_area;
    let step0_y = (tri.sx[2] - tri.sx[1]) * inv_area;
    let step1_x = (tri.sy[2] - tri.sy[0]) * inv_area;
    let step1_y = (tri.sx[0] - tri.sx[2]) * inv_area;
    let spx = qx as f32 + 0.5;
    let spy = qy as f32 + 0.5;
    let b0_0 = edge_fn(tri.sx[1], tri.sy[1], tri.sx[2], tri.sy[2], spx, spy) * inv_area;
    let b1_0 = edge_fn(tri.sx[2], tri.sy[2], tri.sx[0], tri.sy[0], spx, spy) * inv_area;

    let vb0 = f32x4::splat(b0_0) + f32x4::new([0.0, step0_x, step0_y, step0_x + step0_y]);
    let vb1 = f32x4::splat(b1_0) + f32x4::new([0.0, step1_x, step1_y, step1_x + step1_y]);
    let v_one = f32x4::ONE;
    let v_zero = f32x4::ZERO;
    let v_half = f32x4::splat(0.5);
    let v_eps_n = f32x4::splat(1e-12);
    let v_spec_s = f32x4::splat(0.22);
    let v_d2_off = f32x4::splat(0.25);
    let vb2 = (v_one - vb0) - vb1;

    let viw = vb0.mul_add(f32x4::splat(tri.inv_w[0]), vb1.mul_add(f32x4::splat(tri.inv_w[1]), vb2 * f32x4::splat(tri.inv_w[2])));
    let vw = simd4_rcp(viw.max(f32x4::splat(1e-8)));
    let qu = (vb0.mul_add(f32x4::splat(tri.u_ow[0]), vb1.mul_add(f32x4::splat(tri.u_ow[1]), vb2 * f32x4::splat(tri.u_ow[2]))) * vw).to_array();
    let qv = (vb0.mul_add(f32x4::splat(tri.v_ow[0]), vb1.mul_add(f32x4::splat(tri.v_ow[1]), vb2 * f32x4::splat(tri.v_ow[2]))) * vw).to_array();

    let mut quad_ap = AnisoParams::default();
    if HAS_ALBEDO {
        quad_ap = compute_aniso_params(&scene.textures[mat.albedo_tex as usize], qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
    } else if HAS_NORMAL {
        quad_ap = compute_aniso_params(&scene.textures[mat.normal_tex as usize], qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], use_aniso);
    }

    let mut ar = [mat.base_color[0]; 4];
    let mut ag = [mat.base_color[1]; 4];
    let mut ab = [mat.base_color[2]; 4];
    if HAS_ALBEDO {
        let atex = &scene.textures[mat.albedo_tex as usize];
        let mut m = mask;
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            m &= m - 1;
            let s = sample_texture_aniso_fast(atex, &quad_ap, qu[p], qv[p]);
            ar[p] *= s.r; ag[p] *= s.g; ab[p] *= s.b;
        }
    }

    let v_ar = f32x4::new(ar); let v_lr = v_ar * v_ar;
    let v_ag = f32x4::new(ag); let v_lg = v_ag * v_ag;
    let v_ab = f32x4::new(ab); let v_lb = v_ab * v_ab;

    let v_wpx = vb0.mul_add(f32x4::splat(tri.wx_ow[0]), vb1.mul_add(f32x4::splat(tri.wx_ow[1]), vb2 * f32x4::splat(tri.wx_ow[2]))) * vw;
    let v_wpy = vb0.mul_add(f32x4::splat(tri.wy_ow[0]), vb1.mul_add(f32x4::splat(tri.wy_ow[1]), vb2 * f32x4::splat(tri.wy_ow[2]))) * vw;
    let v_wpz = vb0.mul_add(f32x4::splat(tri.wz_ow[0]), vb1.mul_add(f32x4::splat(tri.wz_ow[1]), vb2 * f32x4::splat(tri.wz_ow[2]))) * vw;

    let mut v_nx = vb0.mul_add(f32x4::splat(tri.nx_ow[0]), vb1.mul_add(f32x4::splat(tri.nx_ow[1]), vb2 * f32x4::splat(tri.nx_ow[2]))) * vw;
    let mut v_ny = vb0.mul_add(f32x4::splat(tri.ny_ow[0]), vb1.mul_add(f32x4::splat(tri.ny_ow[1]), vb2 * f32x4::splat(tri.ny_ow[2]))) * vw;
    let mut v_nz = vb0.mul_add(f32x4::splat(tri.nz_ow[0]), vb1.mul_add(f32x4::splat(tri.nz_ow[1]), vb2 * f32x4::splat(tri.nz_ow[2]))) * vw;
    {
        let len2 = simd4_dot3(v_nx, v_ny, v_nz, v_nx, v_ny, v_nz);
        let ok = len2.cmp_gt(v_eps_n);
        let inv = simd4_rsqrt(len2.max(v_eps_n));
        v_nx = ok.blend(v_nx * inv, v_zero);
        v_ny = ok.blend(v_ny * inv, v_one);
        v_nz = ok.blend(v_nz * inv, v_zero);
    }

    if HAS_NORMAL {
        let ntex = &scene.textures[mat.normal_tex as usize];
        let nmip = quad_ap.mip_idx.min(ntex.mip_count - 1);
        let nmip_ref = &ntex.mips[nmip];
        let mut tnx_a = [0.0f32; 4]; let mut tny_a = [0.0f32; 4]; let mut tnz_a = [1.0f32; 4];
        let mut m = mask;
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            m &= m - 1;
            let ns = sample_mip_bilinear(nmip_ref, qu[p], qv[p]);
            tnx_a[p] = ns.r * 2.0 - 1.0; tny_a[p] = ns.g * 2.0 - 1.0; tnz_a[p] = ns.b * 2.0 - 1.0;
        }
        let v_tnx = f32x4::new(tnx_a); let v_tny = f32x4::new(tny_a); let v_tnz = f32x4::new(tnz_a);
        let mut v_tx = vb0.mul_add(f32x4::splat(tri.tx_ow[0]), vb1.mul_add(f32x4::splat(tri.tx_ow[1]), vb2 * f32x4::splat(tri.tx_ow[2]))) * vw;
        let mut v_ty = vb0.mul_add(f32x4::splat(tri.ty_ow[0]), vb1.mul_add(f32x4::splat(tri.ty_ow[1]), vb2 * f32x4::splat(tri.ty_ow[2]))) * vw;
        let mut v_tz = vb0.mul_add(f32x4::splat(tri.tz_ow[0]), vb1.mul_add(f32x4::splat(tri.tz_ow[1]), vb2 * f32x4::splat(tri.tz_ow[2]))) * vw;
        let ndt = simd4_dot3(v_nx, v_ny, v_nz, v_tx, v_ty, v_tz);
        let neg_ndt = v_zero - ndt;
        v_tx = neg_ndt.mul_add(v_nx, v_tx); v_ty = neg_ndt.mul_add(v_ny, v_ty); v_tz = neg_ndt.mul_add(v_nz, v_tz);
        {
            let len2 = simd4_dot3(v_tx, v_ty, v_tz, v_tx, v_ty, v_tz);
            let ok = len2.cmp_gt(v_eps_n); let inv = simd4_rsqrt(len2.max(v_eps_n));
            v_tx = ok.blend(v_tx * inv, v_zero); v_ty = ok.blend(v_ty * inv, v_one); v_tz = ok.blend(v_tz * inv, v_zero);
        }
        let v_tan_w = f32x4::splat(tri.tan_w);
        let v_bx = ((v_ny * v_tz) - (v_nz * v_ty)) * v_tan_w;
        let v_by = ((v_nz * v_tx) - (v_nx * v_tz)) * v_tan_w;
        let v_bz = ((v_nx * v_ty) - (v_ny * v_tx)) * v_tan_w;
        let pnx = v_tx.mul_add(v_tnx, v_bx.mul_add(v_tny, v_nx * v_tnz));
        let pny = v_ty.mul_add(v_tnx, v_by.mul_add(v_tny, v_ny * v_tnz));
        let pnz = v_tz.mul_add(v_tnx, v_bz.mul_add(v_tny, v_nz * v_tnz));
        let len2 = simd4_dot3(pnx, pny, pnz, pnx, pny, pnz);
        let ok = len2.cmp_gt(v_eps_n); let inv = simd4_rsqrt(len2.max(v_eps_n));
        v_nx = ok.blend(pnx * inv, v_zero); v_ny = ok.blend(pny * inv, v_one); v_nz = ok.blend(pnz * inv, v_zero);
    }

    let v_hemi = v_ny.mul_add(v_half, v_half);
    let mut v_out_r = v_lr * f32x4::splat(0.14).mul_add(v_hemi, f32x4::splat(0.10));
    let mut v_out_g = v_lg * f32x4::splat(0.15).mul_add(v_hemi, f32x4::splat(0.11));
    let mut v_out_b = v_lb * f32x4::splat(0.16).mul_add(v_hemi, f32x4::splat(0.14));

    let mut v_vx = f32x4::splat(cam_pos.x) - v_wpx;
    let mut v_vy = f32x4::splat(cam_pos.y) - v_wpy;
    let mut v_vz = f32x4::splat(cam_pos.z) - v_wpz;
    {
        let len2 = simd4_dot3(v_vx, v_vy, v_vz, v_vx, v_vy, v_vz);
        let ok = len2.cmp_gt(v_eps_n); let inv = simd4_rsqrt(len2.max(v_eps_n));
        v_vx = ok.blend(v_vx * inv, v_zero); v_vy = ok.blend(v_vy * inv, v_one); v_vz = ok.blend(v_vz * inv, v_zero);
    }

    for lgt in lights {
        let (v_lx, v_ly, v_lz, v_atten) = if lgt.light_type == RB_LIGHT_DIRECTIONAL {
            (f32x4::splat(lgt.px), f32x4::splat(lgt.py), f32x4::splat(lgt.pz), f32x4::splat(lgt.intensity))
        } else {
            let tlx = f32x4::splat(lgt.px) - v_wpx;
            let tly = f32x4::splat(lgt.py) - v_wpy;
            let tlz = f32x4::splat(lgt.pz) - v_wpz;
            let d2 = simd4_dot3(tlx, tly, tlz, tlx, tly, tlz) + v_d2_off;
            let inv = simd4_rsqrt(d2);
            (tlx * inv, tly * inv, tlz * inv, f32x4::splat(lgt.intensity) * simd4_rcp(d2))
        };
        let v_ndl = simd4_dot3(v_nx, v_ny, v_nz, v_lx, v_ly, v_lz).max(v_zero);
        let v_lit = v_ndl.cmp_gt(v_zero);
        if v_lit.move_mask() != 0 {
            let mut v_hx = v_lx + v_vx; let mut v_hy = v_ly + v_vy; let mut v_hz = v_lz + v_vz;
            let hl2 = simd4_dot3(v_hx, v_hy, v_hz, v_hx, v_hy, v_hz);
            let hok = hl2.cmp_gt(v_eps_n); let hinv = simd4_rsqrt(hl2.max(v_eps_n));
            v_hx = hok.blend(v_hx * hinv, v_zero); v_hy = hok.blend(v_hy * hinv, v_one); v_hz = hok.blend(v_hz * hinv, v_zero);
            let v_ndh = simd4_dot3(v_nx, v_ny, v_nz, v_hx, v_hy, v_hz).max(v_zero);
            let mut v_spec = v_ndh * v_ndh;
            v_spec = v_spec * v_spec; v_spec = v_spec * v_spec; v_spec = v_spec * v_spec; v_spec = v_spec * v_spec;
            v_spec = v_spec * v_spec_s;
            let v_diff = v_ndl * v_atten;
            let v_sp = v_lit.blend(v_spec * v_atten, v_zero);
            v_out_r = v_lr.mul_add(v_diff, v_sp).mul_add(f32x4::splat(lgt.cr), v_out_r);
            v_out_g = v_lg.mul_add(v_diff, v_sp).mul_add(f32x4::splat(lgt.cg), v_out_g);
            v_out_b = v_lb.mul_add(v_diff, v_sp).mul_add(f32x4::splat(lgt.cb), v_out_b);
        }
    }

    let or_a = v_out_r.to_array(); let og_a = v_out_g.to_array(); let ob_a = v_out_b.to_array();
    let mut m = mask;
    while m != 0 {
        let p = m.trailing_zeros() as usize;
        m &= m - 1;
        let mut r = or_a[p]; let mut g = og_a[p]; let mut b = ob_a[p];
        if HAS_EMISS {
            let es = sample_mip_bilinear(&scene.textures[mat.emissive_tex as usize].mips[0], qu[p], qv[p]);
            r += es.r * es.r; g += es.g * es.g; b += es.b * es.b;
        }
        let pidx = (ly + (p >> 1)) * RB_TILE_SIZE + (lx + (p & 1));
        tile.cr[pidx] = r; tile.cg[pidx] = g; tile.cb[pidx] = b;
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_tri<
    const HAS_ALBEDO: bool,
    const HAS_NORMAL: bool,
    const ALPHA_CUT: bool,
    const HAS_EMISS: bool,
>(
    tri: &ScreenTri,
    mat: &rb_shared::scene::Material,
    scene: &Scene,
    lights: &[PreparedLight],
    cam_pos: Vec3,
    tile: &mut TileTarget,
    tile_x0: i32,
    tile_y0: i32,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    mut row_b0: f32,
    mut row_b1: f32,
    step0_x: f32,
    step0_y: f32,
    step1_x: f32,
    step1_y: f32,
    use_aniso: bool,
) {
    if ALPHA_CUT && !HAS_ALBEDO && mat.base_color[3] < 0.5 {
        return;
    }

    let v_step0_off = f32x4::new([0.0, step0_x, step0_y, step0_x + step0_y]);
    let v_step1_off = f32x4::new([0.0, step1_x, step1_y, step1_x + step1_y]);
    let v_one = f32x4::ONE;
    let v_zero = f32x4::ZERO;

    let v_sz0 = f32x4::splat(tri.sz[0]);
    let v_sz1 = f32x4::splat(tri.sz[1]);
    let v_sz2 = f32x4::splat(tri.sz[2]);
    let v_iw0 = f32x4::splat(tri.inv_w[0]);
    let v_iw1 = f32x4::splat(tri.inv_w[1]);
    let v_iw2 = f32x4::splat(tri.inv_w[2]);

    let v_u0 = f32x4::splat(tri.u_ow[0]);
    let v_u1 = f32x4::splat(tri.u_ow[1]);
    let v_u2 = f32x4::splat(tri.u_ow[2]);
    let v_v0 = f32x4::splat(tri.v_ow[0]);
    let v_v1 = f32x4::splat(tri.v_ow[1]);
    let v_v2 = f32x4::splat(tri.v_ow[2]);

    let v_wx0 = f32x4::splat(tri.wx_ow[0]);
    let v_wx1 = f32x4::splat(tri.wx_ow[1]);
    let v_wx2 = f32x4::splat(tri.wx_ow[2]);
    let v_wy0 = f32x4::splat(tri.wy_ow[0]);
    let v_wy1 = f32x4::splat(tri.wy_ow[1]);
    let v_wy2 = f32x4::splat(tri.wy_ow[2]);
    let v_wz0 = f32x4::splat(tri.wz_ow[0]);
    let v_wz1 = f32x4::splat(tri.wz_ow[1]);
    let v_wz2 = f32x4::splat(tri.wz_ow[2]);

    let v_nx0 = f32x4::splat(tri.nx_ow[0]);
    let v_nx1 = f32x4::splat(tri.nx_ow[1]);
    let v_nx2 = f32x4::splat(tri.nx_ow[2]);
    let v_ny0 = f32x4::splat(tri.ny_ow[0]);
    let v_ny1 = f32x4::splat(tri.ny_ow[1]);
    let v_ny2 = f32x4::splat(tri.ny_ow[2]);
    let v_nz0 = f32x4::splat(tri.nz_ow[0]);
    let v_nz1 = f32x4::splat(tri.nz_ow[1]);
    let v_nz2 = f32x4::splat(tri.nz_ow[2]);

    let v_tx0 = f32x4::splat(tri.tx_ow[0]);
    let v_tx1 = f32x4::splat(tri.tx_ow[1]);
    let v_tx2 = f32x4::splat(tri.tx_ow[2]);
    let v_ty0 = f32x4::splat(tri.ty_ow[0]);
    let v_ty1 = f32x4::splat(tri.ty_ow[1]);
    let v_ty2 = f32x4::splat(tri.ty_ow[2]);
    let v_tz0 = f32x4::splat(tri.tz_ow[0]);
    let v_tz1 = f32x4::splat(tri.tz_ow[1]);
    let v_tz2 = f32x4::splat(tri.tz_ow[2]);
    let v_tan_w = f32x4::splat(tri.tan_w);

    let v_cam_x = f32x4::splat(cam_pos.x);
    let v_cam_y = f32x4::splat(cam_pos.y);
    let v_cam_z = f32x4::splat(cam_pos.z);

    let v_eps_w = f32x4::splat(1e-8);
    let v_eps_n = f32x4::splat(1e-12);
    let v_half = f32x4::splat(0.5);
    let v_spec_s = f32x4::splat(0.22);
    let v_d2_off = f32x4::splat(0.25);

    let mut qy = y0;
    while qy <= y1 {
        let mut b0_cur = row_b0;
        let mut b1_cur = row_b1;
        let y_mask = if qy + 1 <= y1 { 0xFu32 } else { 0x3u32 };
        let ly = (qy - tile_y0) as usize;

        let mut qx = x0;
        while qx <= x1 {
            let vb0 = f32x4::splat(b0_cur) + v_step0_off;
            let vb1 = f32x4::splat(b1_cur) + v_step1_off;
            let vb2 = (v_one - vb0) - vb1;

            let v_in = vb0.cmp_ge(v_zero) & vb1.cmp_ge(v_zero) & vb2.cmp_ge(v_zero);
            let x_mask = if qx + 1 <= x1 { 0xFu32 } else { 0x5u32 };
            let mut mask = (v_in.move_mask() as u32) & x_mask & y_mask;

            if mask != 0 {
                let lx = (qx - tile_x0) as usize;

                // True Early-Z: check all 4 depths BEFORE 1/w divide & aniso setup.
                let vz = vb0.mul_add(v_sz0, vb1.mul_add(v_sz1, vb2 * v_sz2));
                let qz = vz.to_array();
                let mut qpidx = [0usize; 4];

                for p in 0..4 {
                    if (mask & (1u32 << p)) == 0 {
                        continue;
                    }
                    let pidx = (((ly + (p >> 1)) << RB_TILE_SHIFT) | (lx + (p & 1))) & (RB_TILE_PIXELS - 1);
                    let z = qz[p];
                    if z >= tile.depth[pidx] || z < 0.0 || z > 1.0 {
                        mask &= !(1u32 << p);
                    } else {
                        qpidx[p] = pidx;
                    }
                }

                if mask != 0 {
                    let viw = vb0.mul_add(v_iw0, vb1.mul_add(v_iw1, vb2 * v_iw2));
                    let v_valid_w = viw.cmp_gt(v_eps_w);
                    let vw = v_valid_w.blend(simd4_rcp(viw.max(v_eps_w)), v_zero);

                    let mut qu = [0.0f32; 4];
                    let mut qv = [0.0f32; 4];
                    let mut quad_ap = AnisoParams::default();

                    if HAS_ALBEDO || HAS_NORMAL || HAS_EMISS {
                        qu = (vb0.mul_add(v_u0, vb1.mul_add(v_u1, vb2 * v_u2)) * vw).to_array();
                        qv = (vb0.mul_add(v_v0, vb1.mul_add(v_v1, vb2 * v_v2)) * vw).to_array();

                        if HAS_ALBEDO {
                            quad_ap = compute_aniso_params(
                                &scene.textures[mat.albedo_tex as usize],
                                qu[1] - qu[0],
                                qv[1] - qv[0],
                                qu[2] - qu[0],
                                qv[2] - qv[0],
                                use_aniso,
                            );
                        } else if HAS_NORMAL {
                            quad_ap = compute_aniso_params(
                                &scene.textures[mat.normal_tex as usize],
                                qu[1] - qu[0],
                                qv[1] - qv[0],
                                qu[2] - qu[0],
                                qv[2] - qv[0],
                                use_aniso,
                            );
                        }
                    }

                    let mut ar = [mat.base_color[0]; 4];
                    let mut ag = [mat.base_color[1]; 4];
                    let mut ab = [mat.base_color[2]; 4];

                    if HAS_ALBEDO {
                        let atex = &scene.textures[mat.albedo_tex as usize];
                        let base_a = mat.base_color[3];
                        for p in 0..4 {
                            if (mask & (1u32 << p)) == 0 {
                                continue;
                            }
                            let s = sample_texture_aniso_fast(atex, &quad_ap, qu[p], qv[p]);
                            if ALPHA_CUT && (base_a * s.a) < 0.5 {
                                mask &= !(1u32 << p);
                                continue;
                            }
                            ar[p] *= s.r;
                            ag[p] *= s.g;
                            ab[p] *= s.b;
                        }
                    }

                    if mask != 0 {
                        // Approximate sRGB -> linear (square) in 4-wide SIMD.
                        let mut v_lr = f32x4::new(ar);
                        v_lr = v_lr * v_lr;
                        let mut v_lg = f32x4::new(ag);
                        v_lg = v_lg * v_lg;
                        let mut v_lb = f32x4::new(ab);
                        v_lb = v_lb * v_lb;

                        let v_wpx = vb0.mul_add(v_wx0, vb1.mul_add(v_wx1, vb2 * v_wx2)) * vw;
                        let v_wpy = vb0.mul_add(v_wy0, vb1.mul_add(v_wy1, vb2 * v_wy2)) * vw;
                        let v_wpz = vb0.mul_add(v_wz0, vb1.mul_add(v_wz1, vb2 * v_wz2)) * vw;

                        let mut v_nx = vb0.mul_add(v_nx0, vb1.mul_add(v_nx1, vb2 * v_nx2)) * vw;
                        let mut v_ny = vb0.mul_add(v_ny0, vb1.mul_add(v_ny1, vb2 * v_ny2)) * vw;
                        let mut v_nz = vb0.mul_add(v_nz0, vb1.mul_add(v_nz1, vb2 * v_nz2)) * vw;
                        {
                            let len2 = simd4_dot3(v_nx, v_ny, v_nz, v_nx, v_ny, v_nz);
                            let ok = len2.cmp_gt(v_eps_n);
                            let inv = simd4_rsqrt(len2.max(v_eps_n));
                            v_nx = ok.blend(v_nx * inv, v_zero);
                            v_ny = ok.blend(v_ny * inv, v_one);
                            v_nz = ok.blend(v_nz * inv, v_zero);
                        }

                        if HAS_NORMAL {
                            let ntex = &scene.textures[mat.normal_tex as usize];
                            let nmip = quad_ap.mip_idx.min(ntex.mip_count - 1);
                            let nmip_ref = &ntex.mips[nmip];
                            let mut tnx_a = [0.0f32; 4];
                            let mut tny_a = [0.0f32; 4];
                            let mut tnz_a = [1.0f32; 4];
                            for p in 0..4 {
                                if (mask & (1u32 << p)) == 0 {
                                    continue;
                                }
                                let ns = sample_mip_bilinear(nmip_ref, qu[p], qv[p]);
                                tnx_a[p] = ns.r * 2.0 - 1.0;
                                tny_a[p] = ns.g * 2.0 - 1.0;
                                tnz_a[p] = ns.b * 2.0 - 1.0;
                            }
                            let v_tnx = f32x4::new(tnx_a);
                            let v_tny = f32x4::new(tny_a);
                            let v_tnz = f32x4::new(tnz_a);

                            let mut v_tx = vb0.mul_add(v_tx0, vb1.mul_add(v_tx1, vb2 * v_tx2)) * vw;
                            let mut v_ty = vb0.mul_add(v_ty0, vb1.mul_add(v_ty1, vb2 * v_ty2)) * vw;
                            let mut v_tz = vb0.mul_add(v_tz0, vb1.mul_add(v_tz1, vb2 * v_tz2)) * vw;

                            // Gram-Schmidt re-orthogonalize T against N.
                            let ndt = simd4_dot3(v_nx, v_ny, v_nz, v_tx, v_ty, v_tz);
                            let neg_ndt = v_zero - ndt;
                            v_tx = neg_ndt.mul_add(v_nx, v_tx);
                            v_ty = neg_ndt.mul_add(v_ny, v_ty);
                            v_tz = neg_ndt.mul_add(v_nz, v_tz);
                            {
                                let len2 = simd4_dot3(v_tx, v_ty, v_tz, v_tx, v_ty, v_tz);
                                let ok = len2.cmp_gt(v_eps_n);
                                let inv = simd4_rsqrt(len2.max(v_eps_n));
                                v_tx = ok.blend(v_tx * inv, v_zero);
                                v_ty = ok.blend(v_ty * inv, v_one);
                                v_tz = ok.blend(v_tz * inv, v_zero);
                            }

                            // B = cross(N, T) * tan_w
                            let v_bx = ((v_ny * v_tz) - (v_nz * v_ty)) * v_tan_w;
                            let v_by = ((v_nz * v_tx) - (v_nx * v_tz)) * v_tan_w;
                            let v_bz = ((v_nx * v_ty) - (v_ny * v_tx)) * v_tan_w;

                            let pnx = v_tx.mul_add(v_tnx, v_bx.mul_add(v_tny, v_nx * v_tnz));
                            let pny = v_ty.mul_add(v_tnx, v_by.mul_add(v_tny, v_ny * v_tnz));
                            let pnz = v_tz.mul_add(v_tnx, v_bz.mul_add(v_tny, v_nz * v_tnz));
                            {
                                let len2 = simd4_dot3(pnx, pny, pnz, pnx, pny, pnz);
                                let ok = len2.cmp_gt(v_eps_n);
                                let inv = simd4_rsqrt(len2.max(v_eps_n));
                                v_nx = ok.blend(pnx * inv, v_zero);
                                v_ny = ok.blend(pny * inv, v_one);
                                v_nz = ok.blend(pnz * inv, v_zero);
                            }
                        }

                        // Hemisphere ambient.
                        let v_hemi = v_ny.mul_add(v_half, v_half);
                        let mut v_out_r = v_lr * f32x4::splat(0.14).mul_add(v_hemi, f32x4::splat(0.10));
                        let mut v_out_g = v_lg * f32x4::splat(0.15).mul_add(v_hemi, f32x4::splat(0.11));
                        let mut v_out_b = v_lb * f32x4::splat(0.16).mul_add(v_hemi, f32x4::splat(0.14));

                        // View vector V = normalize(cam_pos - wp).
                        let mut v_vx = v_cam_x - v_wpx;
                        let mut v_vy = v_cam_y - v_wpy;
                        let mut v_vz = v_cam_z - v_wpz;
                        {
                            let len2 = simd4_dot3(v_vx, v_vy, v_vz, v_vx, v_vy, v_vz);
                            let ok = len2.cmp_gt(v_eps_n);
                            let inv = simd4_rsqrt(len2.max(v_eps_n));
                            v_vx = ok.blend(v_vx * inv, v_zero);
                            v_vy = ok.blend(v_vy * inv, v_one);
                            v_vz = ok.blend(v_vz * inv, v_zero);
                        }

                        // Blinn-Phong lighting loop.
                        for lgt in lights {
                            let (v_lx, v_ly, v_lz, v_atten) = if lgt.light_type == RB_LIGHT_DIRECTIONAL {
                                (
                                    f32x4::splat(lgt.px),
                                    f32x4::splat(lgt.py),
                                    f32x4::splat(lgt.pz),
                                    f32x4::splat(lgt.intensity),
                                )
                            } else {
                                let tlx = f32x4::splat(lgt.px) - v_wpx;
                                let tly = f32x4::splat(lgt.py) - v_wpy;
                                let tlz = f32x4::splat(lgt.pz) - v_wpz;
                                let d2 = simd4_dot3(tlx, tly, tlz, tlx, tly, tlz) + v_d2_off;
                                let inv = simd4_rsqrt(d2);
                                (
                                    tlx * inv,
                                    tly * inv,
                                    tlz * inv,
                                    f32x4::splat(lgt.intensity) / d2,
                                )
                            };

                            let v_ndl = simd4_dot3(v_nx, v_ny, v_nz, v_lx, v_ly, v_lz).max(v_zero);
                            let v_lit = v_ndl.cmp_gt(v_zero);
                            if v_lit.move_mask() != 0 {
                                let mut v_hx = v_lx + v_vx;
                                let mut v_hy = v_ly + v_vy;
                                let mut v_hz = v_lz + v_vz;
                                let hlen2 = simd4_dot3(v_hx, v_hy, v_hz, v_hx, v_hy, v_hz);
                                let hok = hlen2.cmp_gt(v_eps_n);
                                let hinv = simd4_rsqrt(hlen2.max(v_eps_n));
                                v_hx = hok.blend(v_hx * hinv, v_zero);
                                v_hy = hok.blend(v_hy * hinv, v_one);
                                v_hz = hok.blend(v_hz * hinv, v_zero);

                                let v_ndh = simd4_dot3(v_nx, v_ny, v_nz, v_hx, v_hy, v_hz).max(v_zero);
                                // Fast specular exponent (pow 32 = 5 squarings).
                                let mut v_spec = v_ndh * v_ndh;
                                v_spec = v_spec * v_spec;
                                v_spec = v_spec * v_spec;
                                v_spec = v_spec * v_spec;
                                v_spec = v_spec * v_spec;
                                v_spec = v_spec * v_spec_s;

                                let v_diff = v_ndl * v_atten;
                                let v_sp = v_lit.blend(v_spec * v_atten, v_zero);

                                v_out_r = v_lr.mul_add(v_diff, v_sp).mul_add(f32x4::splat(lgt.cr), v_out_r);
                                v_out_g = v_lg.mul_add(v_diff, v_sp).mul_add(f32x4::splat(lgt.cg), v_out_g);
                                v_out_b = v_lb.mul_add(v_diff, v_sp).mul_add(f32x4::splat(lgt.cb), v_out_b);
                            }
                        }

                        let or_a = v_out_r.to_array();
                        let og_a = v_out_g.to_array();
                        let ob_a = v_out_b.to_array();

                        for p in 0..4 {
                            if (mask & (1u32 << p)) == 0 {
                                continue;
                            }
                            let mut out_r = or_a[p];
                            let mut out_g = og_a[p];
                            let mut out_b = ob_a[p];
                            if HAS_EMISS {
                                let es = sample_mip_bilinear(
                                    &scene.textures[mat.emissive_tex as usize].mips[0],
                                    qu[p],
                                    qv[p],
                                );
                                out_r += es.r * es.r;
                                out_g += es.g * es.g;
                                out_b += es.b * es.b;
                            }
                            let pidx = qpidx[p] & (RB_TILE_PIXELS - 1);
                            tile.depth[pidx] = qz[p];
                            tile.cr[pidx] = out_r;
                            tile.cg[pidx] = out_g;
                            tile.cb[pidx] = out_b;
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
fn store_gamma8_rgba(out: &mut [u32], fr: f32x8, fg: f32x8, fb: f32x8) {
    let v_255 = f32x8::splat(255.0);
    let v_half = f32x8::splat(0.5);
    let ir = simd8_clamp01(fr).sqrt().mul_add(v_255, v_half).trunc_int().to_array();
    let ig = simd8_clamp01(fg).sqrt().mul_add(v_255, v_half).trunc_int().to_array();
    let ib = simd8_clamp01(fb).sqrt().mul_add(v_255, v_half).trunc_int().to_array();

    for i in 0..8 {
        out[i] = (ir[i] as u32) | ((ig[i] as u32) << 8) | ((ib[i] as u32) << 16) | 0xFF00_0000;
    }
}

#[inline(always)]
fn read_tile_rgb(tiles: &[TileTarget], tiles_x: usize, x: usize, y: usize) -> (f32, f32, f32) {
    let t = &tiles[(y >> RB_TILE_SHIFT) * tiles_x + (x >> RB_TILE_SHIFT)];
    let li = ((y & RB_TILE_MASK) << RB_TILE_SHIFT) | (x & RB_TILE_MASK);
    (t.cr[li], t.cg[li], t.cb[li])
}

#[inline(always)]
fn fxaa_resolve_edge_pixel(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    tiles: &[TileTarget],
    tiles_x: usize,
    lnw: f32,
    lne: f32,
    lsw: f32,
    lse: f32,
    l_min: f32,
    l_max: f32,
    fr: &mut f32,
    fg: &mut f32,
    fb: &mut f32,
) {
    let mut dir_x = -((lnw + lne) - (lsw + lse));
    let mut dir_y = (lnw + lsw) - (lne + lse);
    let reduce = max_f32((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
    let inv_min = 1.0 / (min_f32(dir_x.abs(), dir_y.abs()) + reduce);
    dir_x = clamp_f32(dir_x * inv_min, -4.0, 4.0);
    dir_y = clamp_f32(dir_y * inv_min, -4.0, 4.0);

    let sx1 = clamp_i32((x as f32 + dir_x * (1.0 / 3.0 - 0.5) + 0.5) as i32, 0, w as i32 - 1) as usize;
    let sy1 = clamp_i32((y as f32 + dir_y * (1.0 / 3.0 - 0.5) + 0.5) as i32, 0, h as i32 - 1) as usize;
    let sx2 = clamp_i32((x as f32 + dir_x * (2.0 / 3.0 - 0.5) + 0.5) as i32, 0, w as i32 - 1) as usize;
    let sy2 = clamp_i32((y as f32 + dir_y * (2.0 / 3.0 - 0.5) + 0.5) as i32, 0, h as i32 - 1) as usize;

    let (r1, g1, b1) = read_tile_rgb(tiles, tiles_x, sx1, sy1);
    let (r2, g2, b2) = read_tile_rgb(tiles, tiles_x, sx2, sy2);
    let ar = 0.5 * (r1 + r2);
    let ag = 0.5 * (g1 + g2);
    let ab = 0.5 * (b1 + b2);
    let la = rgb_luma(ar, ag, ab);

    if la >= l_min && la <= l_max {
        *fr = ar;
        *fg = ag;
        *fb = ab;
    }
}

#[inline(always)]
fn load_rgb_row8(
    tiles: &[TileTarget],
    tiles_x: usize,
    y: usize,
    x: usize,
) -> (f32x8, f32x8, f32x8) {
    let t = &tiles[(y >> RB_TILE_SHIFT) * tiles_x + (x >> RB_TILE_SHIFT)];
    let off = ((y & RB_TILE_MASK) << RB_TILE_SHIFT) | (x & (RB_TILE_SIZE - 8));
    let r: [f32; 8] = t.cr[off..off + 8].try_into().unwrap();
    let g: [f32; 8] = t.cg[off..off + 8].try_into().unwrap();
    let b: [f32; 8] = t.cb[off..off + 8].try_into().unwrap();
    (f32x8::new(r), f32x8::new(g), f32x8::new(b))
}

fn compute_luma_row(tiles: &[TileTarget], tiles_x: usize, w: usize, y: usize, dst: &mut [f32]) {
    let v_lr = f32x8::splat(0.299);
    let v_lg = f32x8::splat(0.587);
    let v_lb = f32x8::splat(0.114);
    let mut x = 0usize;
    while x + 8 <= w {
        let (r, g, b) = load_rgb_row8(tiles, tiles_x, y, x);
        let l = v_lr.mul_add(r, v_lg.mul_add(g, v_lb * b));
        dst[x..x + 8].copy_from_slice(&l.to_array());
        x += 8;
    }
    while x < w {
        let (r, g, b) = read_tile_rgb(tiles, tiles_x, x, y);
        dst[x] = rgb_luma(r, g, b);
        x += 1;
    }
}

impl RendererSafe {
    pub fn new(
        scene: &Scene,
        width: usize,
        height: usize,
        stride_pixels: usize,
        max_threads: usize,
    ) -> Self {
        let tiles_x = (width + RB_TILE_SIZE - 1) / RB_TILE_SIZE;
        let tiles_y = (height + RB_TILE_SIZE - 1) / RB_TILE_SIZE;
        let tile_count = tiles_x * tiles_y;
        let chunk_count = max_threads.max(1);

        let mut tiles = Vec::with_capacity(tile_count);
        for _ in 0..tile_count {
            tiles.push(TileTarget::new());
        }

        let mut mesh_voff = Vec::with_capacity(scene.meshes.len());
        let mut total_verts = 0usize;
        for mesh in &scene.meshes {
            mesh_voff.push(total_verts);
            total_verts += (mesh.vertex_count + 7) & !7;
        }

        let max_tris = (scene.total_index_count / 3) * 2 + 1024;
        let base_tri_cap = (max_tris + chunk_count - 1) / chunk_count + 256;
        let base_node_cap = (tile_count * 2) + (max_tris * 4 / RB_BIN_BLOCK_TRIS / chunk_count) + 512;

        let mut chunks = Vec::with_capacity(chunk_count);
        for _ in 0..chunk_count {
            chunks.push(GeomBinChunk {
                tris: vec![ScreenTri::default(); base_tri_cap],
                tri_count: 0,
                submitted: 0,
                nodes: vec![TileBinNode::default(); base_node_cap],
                node_count: 0,
                bins: vec![TileBin::default(); tile_count],
            });
        }

        let frame_bytes = chunk_count
            * (base_tri_cap * core::mem::size_of::<ScreenTri>()
                + base_node_cap * core::mem::size_of::<TileBinNode>()
                + tile_count * core::mem::size_of::<TileBin>());
        println!(
            "RendererSafe init: {}x{} ({}x{} tiles of {} px), {} chunks, pool {:.2} MB",
            width,
            height,
            tiles_x,
            tiles_y,
            RB_TILE_SIZE,
            chunk_count,
            frame_bytes as f64 / (1024.0 * 1024.0)
        );

        Self {
            width,
            height,
            stride_pixels,
            tiles_x,
            tiles_y,
            tile_count,
            chunk_count,
            tiles,
            chunks,
            mesh_voff,
            clip_x: vec![0.0; total_verts],
            clip_y: vec![0.0; total_verts],
            clip_z: vec![0.0; total_verts],
            clip_w: vec![0.0; total_verts],
            prep_lights: vec![PreparedLight::default(); scene.lights.len()],
            luma_bands: (0..((height + 15) / 16))
                .map(|_| vec![0.0f32; width * 3])
                .collect(),
            arena_peak_bytes: 0,
        }
    }

    pub fn render_frame(
        &mut self,
        scene: &Scene,
        hdr: &RbShmHeader,
        pool: &RbThreadPool,
        dst_u32: &mut [u32],
    ) -> RenderStats {
        let t_start = Instant::now();

        // 1. Tile clear is fused into Pass 3 rasterize_tile (zero extra pool wake, L1d-hot!).
        let h = self.height;
        let w = self.width;
        let tiles_x = self.tiles_x;
        let tiles_y = self.tiles_y;
        let inv_h = if h > 1 { 1.0 / (h - 1) as f32 } else { 0.0 };
        let t_clear = t_start;

        // 2. Pass 2: Camera matrices + SoA vertex transform + fused parallel geom_bin.
        let eye = Vec3::new(hdr.cam_pos[0], hdr.cam_pos[1], hdr.cam_pos[2]);
        let target = Vec3::new(hdr.cam_target[0], hdr.cam_target[1], hdr.cam_target[2]);
        let up = Vec3::new(hdr.cam_up[0], hdr.cam_up[1], hdr.cam_up[2]);
        let aspect = w as f32 / (h.max(1) as f32);
        let z_near = 0.1f32;
        let z_far = 100.0f32;

        let view = Mat4::look_at(eye, target, up);
        let proj = Mat4::perspective(hdr.fov_y_rad, aspect, z_near, z_far);
        let vp = proj.mul(&view);
        let m = &vp.m;

        // 8-wide SoA clip-space transform for ALL meshes.
        let m0 = f32x8::splat(m[0]);
        let m4 = f32x8::splat(m[4]);
        let m8 = f32x8::splat(m[8]);
        let m12 = f32x8::splat(m[12]);
        let m1 = f32x8::splat(m[1]);
        let m5 = f32x8::splat(m[5]);
        let m9 = f32x8::splat(m[9]);
        let m13 = f32x8::splat(m[13]);
        let m2 = f32x8::splat(m[2]);
        let m6 = f32x8::splat(m[6]);
        let m10 = f32x8::splat(m[10]);
        let m14 = f32x8::splat(m[14]);
        let m3 = f32x8::splat(m[3]);
        let m7 = f32x8::splat(m[7]);
        let m11 = f32x8::splat(m[11]);
        let m15 = f32x8::splat(m[15]);

        for (mi, mesh) in scene.meshes.iter().enumerate() {
            let vo = self.mesh_voff[mi];
            let vc = mesh.vertex_count;
            let mut vi = 0usize;
            while vi + 8 <= vc {
                let vx = f32x8::new(mesh.pos_x[vi..vi + 8].try_into().unwrap());
                let vy = f32x8::new(mesh.pos_y[vi..vi + 8].try_into().unwrap());
                let vz = f32x8::new(mesh.pos_z[vi..vi + 8].try_into().unwrap());

                let cx = m0.mul_add(vx, m4.mul_add(vy, m8.mul_add(vz, m12)));
                let cy = m1.mul_add(vx, m5.mul_add(vy, m9.mul_add(vz, m13)));
                let cz = m2.mul_add(vx, m6.mul_add(vy, m10.mul_add(vz, m14)));
                let cw = m3.mul_add(vx, m7.mul_add(vy, m11.mul_add(vz, m15)));

                self.clip_x[vo + vi..vo + vi + 8].copy_from_slice(&cx.to_array());
                self.clip_y[vo + vi..vo + vi + 8].copy_from_slice(&cy.to_array());
                self.clip_z[vo + vi..vo + vi + 8].copy_from_slice(&cz.to_array());
                self.clip_w[vo + vi..vo + vi + 8].copy_from_slice(&cw.to_array());
                vi += 8;
            }
            while vi < vc {
                let vx = mesh.pos_x[vi];
                let vy = mesh.pos_y[vi];
                let vz = mesh.pos_z[vi];
                self.clip_x[vo + vi] = m[0] * vx + m[4] * vy + m[8] * vz + m[12];
                self.clip_y[vo + vi] = m[1] * vx + m[5] * vy + m[9] * vz + m[13];
                self.clip_z[vo + vi] = m[2] * vx + m[6] * vy + m[10] * vz + m[14];
                self.clip_w[vo + vi] = m[3] * vx + m[7] * vy + m[11] * vz + m[15];
                vi += 1;
            }
        }

        // Fused lock-free geometry + tile binning across private chunk pools.
        let chunk_count = self.chunk_count;
        let mesh_voff = &self.mesh_voff;
        let clip_x = &self.clip_x;
        let clip_y = &self.clip_y;
        let clip_z = &self.clip_z;
        let clip_w = &self.clip_w;

        pool.parallel_for_slice_mut(&mut self.chunks, |chunk_idx, chunk| {
            // O(1) per-frame reset.
            chunk.tri_count = 0;
            chunk.node_count = 0;
            chunk.submitted = 0;
            chunk.bins.fill(TileBin::default());

            for (mi, mesh) in scene.meshes.iter().enumerate() {
                let mat = &scene.materials[mesh.material_index];
                let double_sided = (mat.flags & RB_MAT_DOUBLE_SIDED) != 0;

                let total_tris = mesh.index_count / 3;
                let tri_start = (total_tris * chunk_idx) / chunk_count;
                let tri_end = (total_tris * (chunk_idx + 1)) / chunk_count;
                if tri_start >= tri_end {
                    continue;
                }

                let voff = mesh_voff[mi];
                let mcx = &clip_x[voff..];
                let mcy = &clip_y[voff..];
                let mcz = &clip_z[voff..];
                let mcw = &clip_w[voff..];
                let idx = &mesh.indices;

                for t in tri_start..tri_end {
                    chunk.submitted += 1;
                    let ii = t * 3;
                    let i0 = idx[ii] as usize;
                    let i1 = idx[ii + 1] as usize;
                    let i2 = idx[ii + 2] as usize;

                    let (w0, w1, w2) = (mcw[i0], mcw[i1], mcw[i2]);
                    let (z0, z1, z2) = (mcz[i0], mcz[i1], mcz[i2]);

                    let in0 = w0 >= z_near && z0 >= 0.0;
                    let in1 = w1 >= z_near && z1 >= 0.0;
                    let in2 = w2 >= z_near && z2 >= 0.0;
                    if !in0 && !in1 && !in2 {
                        continue;
                    }

                    let (x0, x1, x2) = (mcx[i0], mcx[i1], mcx[i2]);
                    let (y0, y1, y2) = (mcy[i0], mcy[i1], mcy[i2]);
                    if x0 < -w0 && x1 < -w1 && x2 < -w2 {
                        continue;
                    }
                    if x0 > w0 && x1 > w1 && x2 > w2 {
                        continue;
                    }
                    if y0 < -w0 && y1 < -w1 && y2 < -w2 {
                        continue;
                    }
                    if y0 > w0 && y1 > w1 && y2 > w2 {
                        continue;
                    }
                    if z0 > w0 && z1 > w1 && z2 > w2 {
                        continue;
                    }

                    let ids = [i0, i1, i2];
                    let mut cv = [ClipVert::default(); 3];
                    for k in 0..3 {
                        let id = ids[k];
                        cv[k] = ClipVert {
                            cx: mcx[id],
                            cy: mcy[id],
                            cz: mcz[id],
                            cw: mcw[id],
                            wx: mesh.pos_x[id],
                            wy: mesh.pos_y[id],
                            wz: mesh.pos_z[id],
                            nx: mesh.norm_x[id],
                            ny: mesh.norm_y[id],
                            nz: mesh.norm_z[id],
                            tx: mesh.tan_x[id],
                            ty: mesh.tan_y[id],
                            tz: mesh.tan_z[id],
                            tw: mesh.tan_w[id],
                            u: mesh.uv_u[id],
                            v: mesh.uv_v[id],
                        };
                    }

                    if in0 && in1 && in2 {
                        if chunk.tri_count < chunk.tris.len() {
                            if let Some(stri) = setup_screen_tri(
                                &cv,
                                w,
                                h,
                                mesh.material_index as u32,
                                double_sided,
                            ) {
                                let local_idx = chunk.tri_count;
                                chunk.tris[local_idx] = stri;
                                chunk.tri_count += 1;
                                bin_single_tri(chunk, tiles_x, tiles_y, &stri, local_idx as u32);
                            }
                        }
                    } else {
                        let mut clipped = [ClipVert::default(); 4];
                        let n = clip_tri_near_plane(&cv, z_near, &mut clipped);
                        let mut c = 1usize;
                        while c + 1 < n {
                            let sub = [clipped[0], clipped[c], clipped[c + 1]];
                            if chunk.tri_count < chunk.tris.len() {
                                if let Some(stri) = setup_screen_tri(
                                    &sub,
                                    w,
                                    h,
                                    mesh.material_index as u32,
                                    double_sided,
                                ) {
                                    let local_idx = chunk.tri_count;
                                    chunk.tris[local_idx] = stri;
                                    chunk.tri_count += 1;
                                    bin_single_tri(chunk, tiles_x, tiles_y, &stri, local_idx as u32);
                                }
                            }
                            c += 1;
                        }
                    }
                }
            }
        });

        let mut submitted = 0u32;
        let mut surviving = 0u32;
        let mut used_bytes = 0u64;
        for ch in &self.chunks {
            submitted += ch.submitted;
            surviving += ch.tri_count as u32;
            used_bytes += (ch.tri_count * core::mem::size_of::<ScreenTri>()
                + ch.node_count * core::mem::size_of::<TileBinNode>()) as u64;
        }
        if used_bytes > self.arena_peak_bytes {
            self.arena_peak_bytes = used_bytes;
        }
        let t_geom = Instant::now();

        // Pre-normalize directional lights once per frame.
        for (li, src) in scene.lights.iter().enumerate() {
            let (px, py, pz) = if src.light_type == RB_LIGHT_DIRECTIONAL {
                let d = Vec3::new(src.pos_or_dir[0], src.pos_or_dir[1], src.pos_or_dir[2]).normalize();
                (d.x, d.y, d.z)
            } else {
                (src.pos_or_dir[0], src.pos_or_dir[1], src.pos_or_dir[2])
            };
            self.prep_lights[li] = PreparedLight {
                light_type: src.light_type,
                px,
                py,
                pz,
                cr: src.color[0],
                cg: src.color[1],
                cb: src.color[2],
                intensity: src.intensity,
            };
        }

        // 3. Pass 3: Tile-parallel 2x2 quad rasterization (exclusive `&mut TileTarget` per thread!).
        let pass_flags = hdr.pass_flags;
        let use_aniso = (pass_flags & RB_PASS_ANISO) != 0;
        let use_normal = (pass_flags & RB_PASS_NORMALMAP) != 0;
        let use_alpha = (pass_flags & RB_PASS_ALPHA) != 0;
        let chunks = &self.chunks;
        let lights = &self.prep_lights;

        pool.parallel_for_slice_mut(&mut self.tiles, |tile_idx, tile| {
            let tx = tile_idx % tiles_x;
            let ty = tile_idx / tiles_x;
            let tile_x0 = (tx * RB_TILE_SIZE) as i32;
            let tile_y0 = (ty * RB_TILE_SIZE) as i32;
            let tile_x1 = min_i32(w as i32 - 1, tile_x0 + RB_TILE_SIZE as i32 - 1);
            let tile_y1 = min_i32(h as i32 - 1, tile_y0 + RB_TILE_SIZE as i32 - 1);

            // Fused L1d-hot clear of this 16 KB tile right before rasterizing it.
            let base_y = ty * RB_TILE_SIZE;
            let v_one = f32x8::ONE;
            for ly in 0..RB_TILE_SIZE {
                let y = base_y + ly;
                let t = (y.min(h.saturating_sub(1)) as f32) * inv_h;
                let v_sr = f32x8::splat(lerp(0.06, 0.22, t));
                let v_sg = f32x8::splat(lerp(0.09, 0.26, t));
                let v_sb = f32x8::splat(lerp(0.16, 0.34, t));
                let row = ly * RB_TILE_SIZE;
                for x_blk in (0..RB_TILE_SIZE).step_by(8) {
                    let i = row + x_blk;
                    tile.depth[i..i + 8].copy_from_slice(&v_one.to_array());
                    tile.cr[i..i + 8].copy_from_slice(&v_sr.to_array());
                    tile.cg[i..i + 8].copy_from_slice(&v_sg.to_array());
                    tile.cb[i..i + 8].copy_from_slice(&v_sb.to_array());
                }
            }

            let tw = (tile_x1 - tile_x0 + 1) as usize;
            let th = (tile_y1 - tile_y0 + 1) as usize;
            let mut t_depth = [1.0f32; RB_TILE_PIXELS];
            let mut t_vis = [RB_VIS_EMPTY; RB_TILE_PIXELS];
            let mut unfilled = (tw * th) as u32;
            let mut tile_max_z = 1.0f32;
            let mut tris_since_hiz = 0u32;

            for (ci, ch) in chunks.iter().enumerate() {
                let mut node_id = ch.bins[tile_idx].head;
                while node_id != NONE_IDX {
                    let node = &ch.nodes[node_id as usize];
                    for bi in 0..node.count as usize {
                        let local_idx = node.indices[bi];
                        let tri = &ch.tris[local_idx as usize];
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
                        let mat = &scene.materials[tri.material_index as usize];
                        let alpha_cut = use_alpha && (mat.flags & RB_MAT_ALPHA_CUTOUT) != 0;
                        let has_albedo = mat.albedo_tex >= 0 && (mat.albedo_tex as usize) < scene.textures.len();
                        let inv_area = tri.inv_area;
                        let step0_x = (tri.sy[1] - tri.sy[2]) * inv_area;
                        let step0_y = (tri.sx[2] - tri.sx[1]) * inv_area;
                        let step1_x = (tri.sy[2] - tri.sy[0]) * inv_area;
                        let step1_y = (tri.sx[0] - tri.sx[2]) * inv_area;
                        let start_px = x0 as f32 + 0.5;
                        let start_py = y0 as f32 + 0.5;
                        let row_b0 = edge_fn(tri.sx[1], tri.sy[1], tri.sx[2], tri.sy[2], start_px, start_py) * inv_area;
                        let row_b1 = edge_fn(tri.sx[2], tri.sy[2], tri.sx[0], tri.sy[0], start_px, start_py) * inv_area;
                        let vis_id = ((ci as u32) << 24) | local_idx;

                        if !alpha_cut {
                            vis_write_tri::<false, false>(&mut t_depth, &mut t_vis, scene, tri, mat, vis_id, tile_x0, tile_y0, x0, y0, x1, y1, row_b0, row_b1, step0_x, step0_y, step1_x, step1_y, use_aniso, &mut unfilled);
                        } else if has_albedo {
                            vis_write_tri::<true, true>(&mut t_depth, &mut t_vis, scene, tri, mat, vis_id, tile_x0, tile_y0, x0, y0, x1, y1, row_b0, row_b1, step0_x, step0_y, step1_x, step1_y, use_aniso, &mut unfilled);
                        } else {
                            vis_write_tri::<false, true>(&mut t_depth, &mut t_vis, scene, tri, mat, vis_id, tile_x0, tile_y0, x0, y0, x1, y1, row_b0, row_b1, step0_x, step0_y, step1_x, step1_y, use_aniso, &mut unfilled);
                        }
                        if unfilled == 0 {
                            tris_since_hiz += 1;
                            if tile_max_z >= 1.0 || tris_since_hiz >= 64 {
                                tile_max_z = compute_tile_max_z(&t_depth);
                                tris_since_hiz = 0;
                            }
                        }
                    }
                    node_id = node.next;
                }
            }

            let dispatch_shade = |tile: &mut TileTarget, vis_id: u32, qx: i32, qy: i32, ly: usize, lx: usize, mask: u32| {
                let ci = (vis_id >> 24) as usize;
                let li = (vis_id & 0x00FF_FFFF) as usize;
                let tri = &chunks[ci].tris[li];
                let mat = &scene.materials[tri.material_index as usize];
                let has_a = mat.albedo_tex >= 0 && (mat.albedo_tex as usize) < scene.textures.len();
                let has_n = use_normal && mat.normal_tex >= 0 && (mat.normal_tex as usize) < scene.textures.len();
                let has_e = mat.emissive_tex >= 0 && (mat.emissive_tex as usize) < scene.textures.len();
                match (has_a, has_n, has_e) {
                    (false, false, false) => shade_vis_quad::<false, false, false>(tri, mat, scene, lights, eye, tile, qx, qy, ly, lx, mask, use_aniso),
                    (true, false, false) => shade_vis_quad::<true, false, false>(tri, mat, scene, lights, eye, tile, qx, qy, ly, lx, mask, use_aniso),
                    (false, true, false) => shade_vis_quad::<false, true, false>(tri, mat, scene, lights, eye, tile, qx, qy, ly, lx, mask, use_aniso),
                    (true, true, false) => shade_vis_quad::<true, true, false>(tri, mat, scene, lights, eye, tile, qx, qy, ly, lx, mask, use_aniso),
                    (false, false, true) => shade_vis_quad::<false, false, true>(tri, mat, scene, lights, eye, tile, qx, qy, ly, lx, mask, use_aniso),
                    (true, false, true) => shade_vis_quad::<true, false, true>(tri, mat, scene, lights, eye, tile, qx, qy, ly, lx, mask, use_aniso),
                    (false, true, true) => shade_vis_quad::<false, true, true>(tri, mat, scene, lights, eye, tile, qx, qy, ly, lx, mask, use_aniso),
                    (true, true, true) => shade_vis_quad::<true, true, true>(tri, mat, scene, lights, eye, tile, qx, qy, ly, lx, mask, use_aniso),
                }
            };

            let mut ly = 0usize;
            while ly < th {
                let y_mask = if ly + 1 < th { 0xFu32 } else { 0x3u32 };
                let qy = tile_y0 + ly as i32;
                let row0 = ly * RB_TILE_SIZE;
                let row1 = (ly + 1) * RB_TILE_SIZE;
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
                        lx += 2; continue;
                    }
                    if id0 != RB_VIS_EMPTY
                        && ((valid & 2) == 0 || id1 == id0)
                        && ((valid & 4) == 0 || id2 == id0)
                        && ((valid & 8) == 0 || id3 == id0)
                    {
                        dispatch_shade(tile, id0, qx, qy, ly, lx, valid);
                        lx += 2; continue;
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
                            if (rem & (1u32 << p)) != 0 && ids[p] == tid { sub |= 1u32 << p; }
                        }
                        rem &= !sub;
                        dispatch_shade(tile, tid, qx, qy, ly, lx, sub);
                    }
                    lx += 2;
                }
                ly += 2;
            }
        });
        let t_raster = Instant::now();

        // 4. Pass 4: Row-band-parallel 8-wide FXAA directly into SHM `&mut [u32]`.
        let enable_fxaa = (pass_flags & RB_PASS_FXAA) != 0;
        let stride_px = self.stride_pixels;
        let band_rows = 16usize;
        let band_elems = stride_px * band_rows;
        let tiles_ref = &self.tiles;
        let full_bands = h / band_rows;
        let active_len = (h * stride_px).min(dst_u32.len());
        let dst_active = &mut dst_u32[..active_len];

        let run_band = |band_idx: usize, band_slice: &mut [u32], luma_buf: &mut [f32]| {
            let y_start = band_idx * band_rows;
            let y_end = (y_start + band_rows).min(h);
            if y_start >= y_end {
                return;
            }

            if !enable_fxaa {
                for y in y_start..y_end {
                    let row_off = (y - y_start) * stride_px;
                    let out_row = &mut band_slice[row_off..row_off + w];
                    let mut x = 0usize;
                    while x + 8 <= w {
                        let (vr, vg, vb) = load_rgb_row8(tiles_ref, tiles_x, y, x);
                        store_gamma8_rgba(&mut out_row[x..x + 8], vr, vg, vb);
                        x += 8;
                    }
                    while x < w {
                        let (r, g, b) = read_tile_rgb(tiles_ref, tiles_x, x, y);
                        out_row[x] = pack_gamma_rgba(r, g, b);
                        x += 1;
                    }
                }
                return;
            }

            // Preallocated L1d-resident 3-row rolling luma buffer (15 KB @ 1280px, zero allocs!).
            let (l_prev_s, rest) = luma_buf.split_at_mut(w);
            let (l_curr_s, l_next_s) = rest.split_at_mut(w);
            let mut l_prev = l_prev_s;
            let mut l_curr = l_curr_s;
            let mut l_next = l_next_s;

            if y_start > 0 {
                compute_luma_row(tiles_ref, tiles_x, w, y_start - 1, &mut l_prev);
            }
            compute_luma_row(tiles_ref, tiles_x, w, y_start, &mut l_curr);
            if y_start + 1 < h {
                compute_luma_row(tiles_ref, tiles_x, w, y_start + 1, &mut l_next);
            }

            let v_edge_abs = f32x8::splat(0.0312);
            let v_edge_rel = f32x8::splat(0.125);

            for y in y_start..y_end {
                let row_off = (y - y_start) * stride_px;
                let out_row = &mut band_slice[row_off..row_off + w];

                if y == 0 || y + 1 >= h {
                    let mut x = 0usize;
                    while x + 8 <= w {
                        let (vr, vg, vb) = load_rgb_row8(tiles_ref, tiles_x, y, x);
                        store_gamma8_rgba(&mut out_row[x..x + 8], vr, vg, vb);
                        x += 8;
                    }
                    while x < w {
                        let (r, g, b) = read_tile_rgb(tiles_ref, tiles_x, x, y);
                        out_row[x] = pack_gamma_rgba(r, g, b);
                        x += 1;
                    }
                } else {
                    let (r0, g0, b0) = read_tile_rgb(tiles_ref, tiles_x, 0, y);
                    out_row[0] = pack_gamma_rgba(r0, g0, b0);

                    // Left edge (x = 1..8) so the SIMD loop below starts 8-pixel / tile-aligned!
                    let mut x = 1usize;
                    let left_end = 8usize.min(w.saturating_sub(1));
                    while x < left_end {
                        let (rc, gc, bc) = read_tile_rgb(tiles_ref, tiles_x, x, y);
                        let lc = l_curr[x];
                        let lnw = l_prev[x - 1];
                        let lne = l_prev[x + 1];
                        let lsw = l_next[x - 1];
                        let lse = l_next[x + 1];
                        let l_min = min_f32(lc, min_f32(min_f32(lnw, lne), min_f32(lsw, lse)));
                        let l_max = max_f32(lc, max_f32(max_f32(lnw, lne), max_f32(lsw, lse)));
                        let (mut fr, mut fg, mut fb) = (rc, gc, bc);
                        if (l_max - l_min) > max_f32(0.0312, l_max * 0.125) {
                            fxaa_resolve_edge_pixel(
                                x, y, w, h, tiles_ref, tiles_x, lnw, lne, lsw, lse, l_min, l_max,
                                &mut fr, &mut fg, &mut fb,
                            );
                        }
                        out_row[x] = pack_gamma_rgba(fr, fg, fb);
                        x += 1;
                    }

                    // 100% tile-aligned 8-wide SIMD body (x = 8, 16, 24, 32, ...) — ZERO boundary splits!
                    while x + 8 < w {
                        let v_lc = f32x8::new(l_curr[x..x + 8].try_into().unwrap());
                        let v_lnw = f32x8::new(l_prev[x - 1..x + 7].try_into().unwrap());
                        let v_lne = f32x8::new(l_prev[x + 1..x + 9].try_into().unwrap());
                        let v_lsw = f32x8::new(l_next[x - 1..x + 7].try_into().unwrap());
                        let v_lse = f32x8::new(l_next[x + 1..x + 9].try_into().unwrap());

                        let v_lmin = v_lc.min(v_lnw.min(v_lne).min(v_lsw.min(v_lse)));
                        let v_lmax = v_lc.max(v_lnw.max(v_lne).max(v_lsw.max(v_lse)));
                        let mut edge_mask = (v_lmax - v_lmin)
                            .cmp_gt(v_edge_abs.max(v_lmax * v_edge_rel))
                            .move_mask() as u32;

                        let (v_rc, v_gc, v_bc) = load_rgb_row8(tiles_ref, tiles_x, y, x);
                        if edge_mask == 0 {
                            store_gamma8_rgba(&mut out_row[x..x + 8], v_rc, v_gc, v_bc);
                        } else {
                            let mut fr = v_rc.to_array();
                            let mut fg = v_gc.to_array();
                            let mut fb = v_bc.to_array();
                            let lnw_a = v_lnw.to_array();
                            let lne_a = v_lne.to_array();
                            let lsw_a = v_lsw.to_array();
                            let lse_a = v_lse.to_array();
                            let lmin_a = v_lmin.to_array();
                            let lmax_a = v_lmax.to_array();

                            while edge_mask != 0 {
                                let i = edge_mask.trailing_zeros() as usize;
                                edge_mask &= edge_mask - 1;
                                fxaa_resolve_edge_pixel(
                                    x + i,
                                    y,
                                    w,
                                    h,
                                    tiles_ref,
                                    tiles_x,
                                    lnw_a[i],
                                    lne_a[i],
                                    lsw_a[i],
                                    lse_a[i],
                                    lmin_a[i],
                                    lmax_a[i],
                                    &mut fr[i],
                                    &mut fg[i],
                                    &mut fb[i],
                                );
                            }
                            store_gamma8_rgba(
                                &mut out_row[x..x + 8],
                                f32x8::new(fr),
                                f32x8::new(fg),
                                f32x8::new(fb),
                            );
                        }
                        x += 8;
                    }

                    while x + 1 < w {
                        let (rc, gc, bc) = read_tile_rgb(tiles_ref, tiles_x, x, y);
                        let lc = l_curr[x];
                        let lnw = l_prev[x - 1];
                        let lne = l_prev[x + 1];
                        let lsw = l_next[x - 1];
                        let lse = l_next[x + 1];
                        let l_min = min_f32(lc, min_f32(min_f32(lnw, lne), min_f32(lsw, lse)));
                        let l_max = max_f32(lc, max_f32(max_f32(lnw, lne), max_f32(lsw, lse)));
                        let (mut fr, mut fg, mut fb) = (rc, gc, bc);
                        if (l_max - l_min) > max_f32(0.0312, l_max * 0.125) {
                            fxaa_resolve_edge_pixel(
                                x,
                                y,
                                w,
                                h,
                                tiles_ref,
                                tiles_x,
                                lnw,
                                lne,
                                lsw,
                                lse,
                                l_min,
                                l_max,
                                &mut fr,
                                &mut fg,
                                &mut fb,
                            );
                        }
                        out_row[x] = pack_gamma_rgba(fr, fg, fb);
                        x += 1;
                    }

                    let (rl, gl, bl) = read_tile_rgb(tiles_ref, tiles_x, w - 1, y);
                    out_row[w - 1] = pack_gamma_rgba(rl, gl, bl);
                }

                if y + 1 < y_end {
                    core::mem::swap(&mut l_prev, &mut l_curr);
                    core::mem::swap(&mut l_curr, &mut l_next);
                    if y + 2 < h {
                        compute_luma_row(tiles_ref, tiles_x, w, y + 2, &mut l_next);
                    }
                }
            }
        };

        let band_count = (h + band_rows - 1) / band_rows;
        let mut band_pairs: Vec<(&mut [u32], &mut [f32])> = Vec::with_capacity(band_count);
        let mut rem = dst_active;
        let luma_iter = self.luma_bands.iter_mut();
        for (b, lbuf) in (0..band_count).zip(luma_iter) {
            let take = if b < full_bands {
                band_elems.min(rem.len())
            } else {
                rem.len()
            };
            let (head, tail) = rem.split_at_mut(take);
            band_pairs.push((head, lbuf.as_mut_slice()));
            rem = tail;
        }
        pool.parallel_for_slice_mut(&mut band_pairs, |band_idx, (slice, lbuf)| {
            run_band(band_idx, slice, lbuf);
        });
        let t_fxaa = Instant::now();

        RenderStats {
            clear_ns: t_clear.duration_since(t_start).as_nanos() as u64,
            geom_ns: t_geom.duration_since(t_clear).as_nanos() as u64,
            raster_ns: t_raster.duration_since(t_geom).as_nanos() as u64,
            fxaa_ns: t_fxaa.duration_since(t_raster).as_nanos() as u64,
            total_ns: t_fxaa.duration_since(t_start).as_nanos() as u64,
            arena_peak_bytes: self.arena_peak_bytes,
            tris_submitted: submitted,
            tris_surviving: surviving,
        }
    }
}
