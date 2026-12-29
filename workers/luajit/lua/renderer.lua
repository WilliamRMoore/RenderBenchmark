-- Pure LuaJIT Software 3D Renderer (Option 2: zero ffi, zero unsafe code).
--
-- Performance & cache design for LuaJIT 2.1 trace compiler:
-- - 100% pure, bounds-checked 1-based dense Lua array tables (no ffi, no raw pointers).
-- - All stdlib math/bit functions localized at module scope.
-- - Preallocated SoA ScreenTri pools & flat linked-list tile bin arrays (zero GC churn).
-- - L1d-resident 32x32 tile-local buffers (tile_r, tile_g, tile_b, tile_d) used for
--   BOTH 1T and MT so the inner pixel loop has ZERO C calls and ZERO cross-thread contention.
-- - Pre-scaled texel-space anisotropic filtering (up to 8x) with integer fixed-point
--   bilinear blending and a taps == 1 fast path.
-- - True Early-Z check before 1/w perspective divide and anisotropic setup.
-- - Unrolled 4-light Blinn-Phong register locals hoisted outside the pixel loop.
-- - 16-row rolling-luma FXAA with a 4096-entry sqrt gamma LUT.

local bit       = require("bit")
local proto     = require("protocol")
local math_util = require("rb_math")
local rb_native = require("rb_native")

local sqrt   = math.sqrt
local floor  = math.floor
local ceil   = math.ceil
local abs    = math.abs
local log    = math.log
local min    = math.min
local max    = math.max
local band   = bit.band
local bor    = bit.bor
local rshift = bit.rshift
local lshift = bit.lshift

local TILE_SIZE = proto.RB_TILE_SIZE
local Z_NEAR    = proto.Z_NEAR
local Z_FAR     = proto.Z_FAR
local INV_LN2   = 1.4426950408889634074
local INV_255_FIXED16 = 1.0 / (255.0 * 65536.0)

local PASS_ANISO     = proto.RB_PASS_ANISO
local PASS_NORMALMAP = proto.RB_PASS_NORMALMAP
local PASS_FXAA      = proto.RB_PASS_FXAA
local PASS_ALPHA     = proto.RB_PASS_ALPHA

local MAT_ALPHA_CUTOUT = proto.RB_MAT_ALPHA_CUTOUT
local MAT_DOUBLE_SIDED = proto.RB_MAT_DOUBLE_SIDED
local LIGHT_DIR        = proto.RB_LIGHT_DIRECTIONAL

local GAMMA_LUT_MAX = 4095
local GAMMA_LUT = {}
for i = 0, GAMMA_LUT_MAX do
  local v = floor(sqrt(i / GAMMA_LUT_MAX) * 255.0 + 0.5)
  if v > 255 then v = 255 end
  GAMMA_LUT[i + 1] = v
end

local M = {}

local function new_array(n, init)
  local t = {}
  for i = 1, n do t[i] = init end
  return t
end

function M.new(scene, width, height, stride_px, is_mt, num_threads)
  local tiles_x = floor((width + TILE_SIZE - 1) / TILE_SIZE)
  local tiles_y = floor((height + TILE_SIZE - 1) / TILE_SIZE)
  local tile_count = tiles_x * tiles_y
  local total_tris = floor(scene.total_indices / 3)
  local chunks = (is_mt and num_threads and num_threads > 1) and num_threads or 1
  local max_tris = floor((total_tris + chunks - 1) / chunks) + 1024
  -- In MT, keep enough capacity in local r for loading one dense tile's tris (at least 4096)
  if is_mt and max_tris < 4096 then max_tris = 4096 end
  local max_bin_entries = max_tris * 3 + tile_count * 2 + 1024
  local px_count = width * height

  local r = {
    width      = width,
    height     = height,
    stride_px  = stride_px,
    tiles_x    = tiles_x,
    tiles_y    = tiles_y,
    tile_count = tile_count,
    is_mt      = is_mt,

    -- Clip-space vertex SoA (only allocated on 1T; MT transforms inline per chunk)
    clip_x = is_mt and nil or new_array(scene.total_verts, 0.0),
    clip_y = is_mt and nil or new_array(scene.total_verts, 0.0),
    clip_z = is_mt and nil or new_array(scene.total_verts, 0.0),
    clip_w = is_mt and nil or new_array(scene.total_verts, 0.0),

    -- Camera & prepared light SoA
    mat_view = new_array(16, 0.0),
    mat_proj = new_array(16, 0.0),
    mat_vp   = new_array(16, 0.0),
    cam_x = 0.0, cam_y = 0.0, cam_z = 0.0,
    light_count = scene.light_count,
    l_type = new_array(scene.light_count, 0),
    l_px   = new_array(scene.light_count, 0.0),
    l_py   = new_array(scene.light_count, 0.0),
    l_pz   = new_array(scene.light_count, 0.0),
    l_cr   = new_array(scene.light_count, 0.0),
    l_cg   = new_array(scene.light_count, 0.0),
    l_cb   = new_array(scene.light_count, 0.0),
    l_int  = new_array(scene.light_count, 0.0),

    -- ScreenTri SoA pool (1-based, zero object allocations)
    tri_cap   = max_tris,
    tri_count = 0,
    tris_submitted = 0,
    sx0 = new_array(max_tris, 0.0), sy0 = new_array(max_tris, 0.0), sz0 = new_array(max_tris, 0.0),
    sx1 = new_array(max_tris, 0.0), sy1 = new_array(max_tris, 0.0), sz1 = new_array(max_tris, 0.0),
    sx2 = new_array(max_tris, 0.0), sy2 = new_array(max_tris, 0.0), sz2 = new_array(max_tris, 0.0),
    iw0 = new_array(max_tris, 0.0), iw1 = new_array(max_tris, 0.0), iw2 = new_array(max_tris, 0.0),
    u0  = new_array(max_tris, 0.0), v0  = new_array(max_tris, 0.0),
    u1  = new_array(max_tris, 0.0), v1  = new_array(max_tris, 0.0),
    u2  = new_array(max_tris, 0.0), v2  = new_array(max_tris, 0.0),
    wx0 = new_array(max_tris, 0.0), wy0 = new_array(max_tris, 0.0), wz0 = new_array(max_tris, 0.0),
    wx1 = new_array(max_tris, 0.0), wy1 = new_array(max_tris, 0.0), wz1 = new_array(max_tris, 0.0),
    wx2 = new_array(max_tris, 0.0), wy2 = new_array(max_tris, 0.0), wz2 = new_array(max_tris, 0.0),
    nx0 = new_array(max_tris, 0.0), ny0 = new_array(max_tris, 0.0), nz0 = new_array(max_tris, 0.0),
    nx1 = new_array(max_tris, 0.0), ny1 = new_array(max_tris, 0.0), nz1 = new_array(max_tris, 0.0),
    nx2 = new_array(max_tris, 0.0), ny2 = new_array(max_tris, 0.0), nz2 = new_array(max_tris, 0.0),
    tx0 = new_array(max_tris, 0.0), ty0 = new_array(max_tris, 0.0), tz0 = new_array(max_tris, 0.0),
    tx1 = new_array(max_tris, 0.0), ty1 = new_array(max_tris, 0.0), tz1 = new_array(max_tris, 0.0),
    tx2 = new_array(max_tris, 0.0), ty2 = new_array(max_tris, 0.0), tz2 = new_array(max_tris, 0.0),
    tan_w    = new_array(max_tris, 1.0),
    inv_area = new_array(max_tris, 0.0),
    min_x    = new_array(max_tris, 0),
    max_x    = new_array(max_tris, 0),
    min_y    = new_array(max_tris, 0),
    max_y    = new_array(max_tris, 0),
    mat_idx1 = new_array(max_tris, 1),

    -- Flat linked-list tile bins (0 = empty sentinel)
    bin_cap   = max_bin_entries,
    bin_count = 0,
    bin_head  = new_array(tile_count, 0),
    bin_tri   = new_array(max_bin_entries, 0),
    bin_next  = new_array(max_bin_entries, 0),

    -- Near-plane clipper scratch (max 4 output verts x 16 floats)
    cv_in  = new_array(3 * 16, 0.0),
    cv_out = new_array(4 * 16, 0.0),
    cv_sub = new_array(3 * 16, 0.0),

    -- L1d-resident 32x32 tile-local buffers (1024 entries each)
    tile_d = new_array(TILE_SIZE * TILE_SIZE, 1.0),
    tile_vis = new_array(TILE_SIZE * TILE_SIZE, 0),
    tile_r = new_array(TILE_SIZE * TILE_SIZE, 0.0),
    tile_g = new_array(TILE_SIZE * TILE_SIZE, 0.0),
    tile_b = new_array(TILE_SIZE * TILE_SIZE, 0.0),

    -- Single-threaded full-frame color buffer (unused in MT)
    color_r = is_mt and nil or new_array(px_count, 0.0),
    color_g = is_mt and nil or new_array(px_count, 0.0),
    color_b = is_mt and nil or new_array(px_count, 0.0),

    -- Rolling 3-row luma scratch + 16-row FXAA output band buffer
    luma0    = new_array(width, 0.0),
    luma1    = new_array(width, 0.0),
    luma2    = new_array(width, 0.0),
    fxaa_out = new_array(width * 16, 0),
    band_r   = is_mt and new_array(width * 18, 0.0) or nil,
    band_g   = is_mt and new_array(width * 18, 0.0) or nil,
    band_b   = is_mt and new_array(width * 18, 0.0) or nil,

    -- Precomputed sky gradient per row (linear RGB)
    sky_r = new_array(height, 0.0),
    sky_g = new_array(height, 0.0),
    sky_b = new_array(height, 0.0),

    -- Estimated arena bytes for reporting
    arena_peak_bytes = (px_count * 3 + max_tris * 50 + scene.total_verts * 4) * 8,
  }

  local inv_h = height > 1 and (1.0 / (height - 1)) or 0.0
  for y = 0, height - 1 do
    local t = y * inv_h
    r.sky_r[y + 1] = 0.06 + 0.16 * t
    r.sky_g[y + 1] = 0.09 + 0.17 * t
    r.sky_b[y + 1] = 0.16 + 0.18 * t
  end

  -- Integer-indexed array matching rb_native.c (1..5 ints, 6..52 floats) — zero string hashing!
  r.geom_arrays = {
    r.mat_idx1, r.min_x, r.max_x, r.min_y, r.max_y,
    r.sx0, r.sy0, r.sz0, r.sx1, r.sy1, r.sz1, r.sx2, r.sy2, r.sz2,
    r.iw0, r.iw1, r.iw2,
    r.u0, r.v0, r.u1, r.v1, r.u2, r.v2,
    r.wx0, r.wy0, r.wz0, r.wx1, r.wy1, r.wz1, r.wx2, r.wy2, r.wz2,
    r.nx0, r.ny0, r.nz0, r.nx1, r.ny1, r.nz1, r.nx2, r.ny2, r.nz2,
    r.tx0, r.ty0, r.tz0, r.tx1, r.ty1, r.tz1, r.tx2, r.ty2, r.tz2,
    r.tan_w, r.inv_area,
  }

  return r
end

-- ---------------------------------------------------------------------------
-- Geometry: Transform + Near-Plane Clip + Flat Tile Binning
-- ---------------------------------------------------------------------------
local function write_clip_vert(buf, slot, cx, cy, cz, cw, wx, wy, wz, nx, ny, nz, tx, ty, tz, tw, u, v)
  local o = slot * 16
  buf[o + 1]  = cx; buf[o + 2]  = cy; buf[o + 3]  = cz; buf[o + 4]  = cw
  buf[o + 5]  = wx; buf[o + 6]  = wy; buf[o + 7]  = wz
  buf[o + 8]  = nx; buf[o + 9]  = ny; buf[o + 10] = nz
  buf[o + 11] = tx; buf[o + 12] = ty; buf[o + 13] = tz; buf[o + 14] = tw
  buf[o + 15] = u;  buf[o + 16] = v
end

local function clip_tri_near(cv_in, cv_out)
  local out_count = 0
  for i = 0, 2 do
    local cur_o = i * 16
    local prev_o = ((i + 2) % 3) * 16
    local cur_in  = cv_in[cur_o + 4] >= Z_NEAR and cv_in[cur_o + 3] >= 0.0
    local prev_in = cv_in[prev_o + 4] >= Z_NEAR and cv_in[prev_o + 3] >= 0.0

    if cur_in ~= prev_in then
      local d_prev = cv_in[prev_o + 4] - Z_NEAR
      local d_cur  = cv_in[cur_o + 4] - Z_NEAR
      local denom = d_prev - d_cur
      local t = 0.0
      if abs(denom) > 1e-6 then
        t = d_prev / denom
        if t < 0.0 then t = 0.0 elseif t > 1.0 then t = 1.0 end
      end
      if out_count < 4 then
        local dst_o = out_count * 16
        for k = 1, 16 do
          cv_out[dst_o + k] = cv_in[prev_o + k] + (cv_in[cur_o + k] - cv_in[prev_o + k]) * t
        end
        cv_out[dst_o + 14] = cv_in[prev_o + 14]
        out_count = out_count + 1
      end
    end

    if cur_in and out_count < 4 then
      local dst_o = out_count * 16
      for k = 1, 16 do
        cv_out[dst_o + k] = cv_in[cur_o + k]
      end
      out_count = out_count + 1
    end
  end
  return out_count
end

local function setup_and_bin_tri(r, buf, mat_idx1, double_sided)
  local ti = r.tri_count + 1
  if ti > r.tri_cap then return end

  local fw = r.width
  local fh = r.height
  local iw0 = 1.0 / buf[4]
  local iw1 = 1.0 / buf[20]
  local iw2 = 1.0 / buf[36]

  local sx0 = (buf[1]  * iw0 * 0.5 + 0.5) * fw
  local sy0 = (1.0 - (buf[2]  * iw0 * 0.5 + 0.5)) * fh
  local sz0 = buf[3]  * iw0
  local sx1 = (buf[17] * iw1 * 0.5 + 0.5) * fw
  local sy1 = (1.0 - (buf[18] * iw1 * 0.5 + 0.5)) * fh
  local sz1 = buf[19] * iw1
  local sx2 = (buf[33] * iw2 * 0.5 + 0.5) * fw
  local sy2 = (1.0 - (buf[34] * iw2 * 0.5 + 0.5)) * fh
  local sz2 = buf[35] * iw2

  local area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
  if not double_sided and area2 >= 0.0 then return end
  if abs(area2) < 1e-4 then return end

  local fmin_x = sx0; if sx1 < fmin_x then fmin_x = sx1 end; if sx2 < fmin_x then fmin_x = sx2 end
  local fmax_x = sx0; if sx1 > fmax_x then fmax_x = sx1 end; if sx2 > fmax_x then fmax_x = sx2 end
  local fmin_y = sy0; if sy1 < fmin_y then fmin_y = sy1 end; if sy2 < fmin_y then fmin_y = sy2 end
  local fmax_y = sy0; if sy1 > fmax_y then fmax_y = sy1 end; if sy2 > fmax_y then fmax_y = sy2 end
  if fmax_x < 0.0 or fmin_x >= fw or fmax_y < 0.0 or fmin_y >= fh then return end

  local min_x = floor(fmin_x); min_x = min_x - (min_x % 2); if min_x < 0 then min_x = 0 end
  local min_y = floor(fmin_y); min_y = min_y - (min_y % 2); if min_y < 0 then min_y = 0 end
  local max_x = ceil(fmax_x); if max_x >= fw then max_x = fw - 1 end
  local max_y = ceil(fmax_y); if max_y >= fh then max_y = fh - 1 end
  if min_x > max_x or min_y > max_y then return end

  r.sx0[ti] = sx0; r.sy0[ti] = sy0; r.sz0[ti] = sz0
  r.sx1[ti] = sx1; r.sy1[ti] = sy1; r.sz1[ti] = sz1
  r.sx2[ti] = sx2; r.sy2[ti] = sy2; r.sz2[ti] = sz2
  r.iw0[ti] = iw0; r.iw1[ti] = iw1; r.iw2[ti] = iw2
  r.u0[ti] = buf[15] * iw0; r.v0[ti] = buf[16] * iw0
  r.u1[ti] = buf[31] * iw1; r.v1[ti] = buf[32] * iw1
  r.u2[ti] = buf[47] * iw2; r.v2[ti] = buf[48] * iw2
  r.wx0[ti] = buf[5] * iw0;  r.wy0[ti] = buf[6] * iw0;  r.wz0[ti] = buf[7] * iw0
  r.wx1[ti] = buf[21] * iw1; r.wy1[ti] = buf[22] * iw1; r.wz1[ti] = buf[23] * iw1
  r.wx2[ti] = buf[37] * iw2; r.wy2[ti] = buf[38] * iw2; r.wz2[ti] = buf[39] * iw2
  r.nx0[ti] = buf[8] * iw0;  r.ny0[ti] = buf[9] * iw0;  r.nz0[ti] = buf[10] * iw0
  r.nx1[ti] = buf[24] * iw1; r.ny1[ti] = buf[25] * iw1; r.nz1[ti] = buf[26] * iw1
  r.nx2[ti] = buf[40] * iw2; r.ny2[ti] = buf[41] * iw2; r.nz2[ti] = buf[42] * iw2
  r.tx0[ti] = buf[11] * iw0; r.ty0[ti] = buf[12] * iw0; r.tz0[ti] = buf[13] * iw0
  r.tx1[ti] = buf[27] * iw1; r.ty1[ti] = buf[28] * iw1; r.tz1[ti] = buf[29] * iw1
  r.tx2[ti] = buf[43] * iw2; r.ty2[ti] = buf[44] * iw2; r.tz2[ti] = buf[45] * iw2
  r.tan_w[ti] = buf[14]
  r.inv_area[ti] = 1.0 / area2
  r.min_x[ti] = min_x; r.max_x[ti] = max_x
  r.min_y[ti] = min_y; r.max_y[ti] = max_y
  r.mat_idx1[ti] = mat_idx1
  r.tri_count = ti

  local tiles_x = r.tiles_x
  local max_tx = tiles_x - 1
  local max_ty = r.tiles_y - 1
  local tx0 = floor(min_x / TILE_SIZE); if tx0 < 0 then tx0 = 0 elseif tx0 > max_tx then tx0 = max_tx end
  local tx1 = floor(max_x / TILE_SIZE); if tx1 < 0 then tx1 = 0 elseif tx1 > max_tx then tx1 = max_tx end
  local ty0 = floor(min_y / TILE_SIZE); if ty0 < 0 then ty0 = 0 elseif ty0 > max_ty then ty0 = max_ty end
  local ty1 = floor(max_y / TILE_SIZE); if ty1 < 0 then ty1 = 0 elseif ty1 > max_ty then ty1 = max_ty end

  local bin_head = r.bin_head
  local bin_tri  = r.bin_tri
  local bin_next = r.bin_next
  local bc = r.bin_count
  local bcap = r.bin_cap
  for ty = ty0, ty1 do
    local row = ty * tiles_x + 1
    for tx = tx0, tx1 do
      if bc < bcap then
        bc = bc + 1
        local tidx = row + tx
        bin_tri[bc] = ti
        bin_next[bc] = bin_head[tidx]
        bin_head[tidx] = bc
      end
    end
  end
  r.bin_count = bc
end

function M.prepare_frame(r, scene, fov_y_rad, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
  local w = r.width
  local h = r.height
  local aspect = w / (h > 0 and h or 1)
  math_util.mat4_look_at(r.mat_view, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
  math_util.mat4_perspective(r.mat_proj, fov_y_rad, aspect, Z_NEAR, Z_FAR)
  math_util.mat4_mul(r.mat_vp, r.mat_proj, r.mat_view)

  local vp = r.mat_vp
  local m0, m4, m8,  m12 = vp[1], vp[5], vp[9],  vp[13]
  local m1, m5, m9,  m13 = vp[2], vp[6], vp[10], vp[14]
  local m2, m6, m10, m14 = vp[3], vp[7], vp[11], vp[15]
  local m3, m7, m11, m15 = vp[4], vp[8], vp[12], vp[16]

  local clip_x = r.clip_x
  local clip_y = r.clip_y
  local clip_z = r.clip_z
  local clip_w = r.clip_w

  -- Transform all vertices once
  for mi = 1, scene.mesh_count do
    local mesh = scene.meshes[mi]
    local vc = mesh.vertex_count
    local voff = mesh.voff
    local px = mesh.pos_x
    local py = mesh.pos_y
    local pz = mesh.pos_z
    for vi = 1, vc do
      local vx, vy, vz = px[vi], py[vi], pz[vi]
      local dst = voff + vi
      clip_x[dst] = m0 * vx + m4 * vy + m8  * vz + m12
      clip_y[dst] = m1 * vx + m5 * vy + m9  * vz + m13
      clip_z[dst] = m2 * vx + m6 * vy + m10 * vz + m14
      clip_w[dst] = m3 * vx + m7 * vy + m11 * vz + m15
    end
  end

  -- Prepare lights (pre-normalize directional lights once per frame)
  r.cam_x = cpx; r.cam_y = cpy; r.cam_z = cpz
  local lc = scene.light_count
  r.light_count = lc
  for li = 1, lc do
    local src = scene.lights[li]
    r.l_type[li] = src.type
    r.l_cr[li]   = src.cr
    r.l_cg[li]   = src.cg
    r.l_cb[li]   = src.cb
    r.l_int[li]  = src.intensity
    if src.type == LIGHT_DIR then
      local l2 = src.px * src.px + src.py * src.py + src.pz * src.pz
      local inv = l2 > 1e-12 and (1.0 / sqrt(l2)) or 0.0
      r.l_px[li] = src.px * inv
      r.l_py[li] = src.py * inv
      r.l_pz[li] = src.pz * inv
    else
      r.l_px[li] = src.px
      r.l_py[li] = src.py
      r.l_pz[li] = src.pz
    end
  end

  -- Reset bins & triangle pool
  r.tri_count = 0
  r.bin_count = 0
  local bin_head = r.bin_head
  for i = 1, r.tile_count do bin_head[i] = 0 end

  local cv_in  = r.cv_in
  local cv_out = r.cv_out
  local cv_sub = r.cv_sub
  local bin_tri  = r.bin_tri
  local bin_next = r.bin_next
  local tiles_x  = r.tiles_x
  local max_tx   = tiles_x - 1
  local max_ty   = r.tiles_y - 1
  local tri_cap  = r.tri_cap
  local bin_cap  = r.bin_cap
  local submitted = 0
  local tc = 0
  local bc = 0

  -- Cull, clip, project & bin triangles (fast path skips clip buffer for unclipped tris!)
  for mi = 1, scene.mesh_count do
    local mesh = scene.meshes[mi]
    local mat_idx1 = mesh.mat_idx1
    local mat = scene.materials[mat_idx1]
    local double_sided = band(mat.flags, MAT_DOUBLE_SIDED) ~= 0
    local voff = mesh.voff
    local indices = mesh.indices
    local ic = mesh.index_count

    local mpx, mpy, mpz = mesh.pos_x, mesh.pos_y, mesh.pos_z
    local mnx, mny, mnz = mesh.norm_x, mesh.norm_y, mesh.norm_z
    local mtx, mty, mtz, mtw = mesh.tan_x, mesh.tan_y, mesh.tan_z, mesh.tan_w
    local muv_u, muv_v = mesh.uv_u, mesh.uv_v

    for ii = 1, ic, 3 do
      submitted = submitted + 1
      local i0 = indices[ii] + 1
      local i1 = indices[ii + 1] + 1
      local i2 = indices[ii + 2] + 1

      local c0 = voff + i0
      local c1 = voff + i1
      local c2 = voff + i2

      local cw0 = clip_w[c0]; local cw1 = clip_w[c1]; local cw2 = clip_w[c2]
      local cz0 = clip_z[c0]; local cz1 = clip_z[c1]; local cz2 = clip_z[c2]

      if cw0 >= Z_NEAR and cw1 >= Z_NEAR and cw2 >= Z_NEAR and cz0 >= 0.0 and cz1 >= 0.0 and cz2 >= 0.0 then
        -- Unclipped fast path: project & cull BEFORE reading normals/tangents/UVs!
        local iw0 = 1.0 / cw0; local iw1 = 1.0 / cw1; local iw2 = 1.0 / cw2
        local sx0 = (clip_x[c0] * iw0 * 0.5 + 0.5) * w
        local sy0 = (1.0 - (clip_y[c0] * iw0 * 0.5 + 0.5)) * h
        local sx1 = (clip_x[c1] * iw1 * 0.5 + 0.5) * w
        local sy1 = (1.0 - (clip_y[c1] * iw1 * 0.5 + 0.5)) * h
        local sx2 = (clip_x[c2] * iw2 * 0.5 + 0.5) * w
        local sy2 = (1.0 - (clip_y[c2] * iw2 * 0.5 + 0.5)) * h

        local area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
        if (double_sided or area2 < 0.0) and abs(area2) >= 1e-4 then
          local fmin_x = sx0; if sx1 < fmin_x then fmin_x = sx1 end; if sx2 < fmin_x then fmin_x = sx2 end
          local fmax_x = sx0; if sx1 > fmax_x then fmax_x = sx1 end; if sx2 > fmax_x then fmax_x = sx2 end
          local fmin_y = sy0; if sy1 < fmin_y then fmin_y = sy1 end; if sy2 < fmin_y then fmin_y = sy2 end
          local fmax_y = sy0; if sy1 > fmax_y then fmax_y = sy1 end; if sy2 > fmax_y then fmax_y = sy2 end
          if fmax_x >= 0.0 and fmin_x < w and fmax_y >= 0.0 and fmin_y < h and tc < tri_cap then
            local min_x = floor(fmin_x); min_x = min_x - (min_x % 2); if min_x < 0 then min_x = 0 end
            local min_y = floor(fmin_y); min_y = min_y - (min_y % 2); if min_y < 0 then min_y = 0 end
            local max_x = ceil(fmax_x); if max_x >= w then max_x = w - 1 end
            local max_y = ceil(fmax_y); if max_y >= h then max_y = h - 1 end
            if min_x <= max_x and min_y <= max_y then
              tc = tc + 1
              r.sx0[tc] = sx0; r.sy0[tc] = sy0; r.sz0[tc] = cz0 * iw0
              r.sx1[tc] = sx1; r.sy1[tc] = sy1; r.sz1[tc] = cz1 * iw1
              r.sx2[tc] = sx2; r.sy2[tc] = sy2; r.sz2[tc] = cz2 * iw2
              r.iw0[tc] = iw0; r.iw1[tc] = iw1; r.iw2[tc] = iw2
              r.u0[tc] = muv_u[i0] * iw0; r.v0[tc] = muv_v[i0] * iw0
              r.u1[tc] = muv_u[i1] * iw1; r.v1[tc] = muv_v[i1] * iw1
              r.u2[tc] = muv_u[i2] * iw2; r.v2[tc] = muv_v[i2] * iw2
              r.wx0[tc] = mpx[i0] * iw0; r.wy0[tc] = mpy[i0] * iw0; r.wz0[tc] = mpz[i0] * iw0
              r.wx1[tc] = mpx[i1] * iw1; r.wy1[tc] = mpy[i1] * iw1; r.wz1[tc] = mpz[i1] * iw1
              r.wx2[tc] = mpx[i2] * iw2; r.wy2[tc] = mpy[i2] * iw2; r.wz2[tc] = mpz[i2] * iw2
              r.nx0[tc] = mnx[i0] * iw0; r.ny0[tc] = mny[i0] * iw0; r.nz0[tc] = mnz[i0] * iw0
              r.nx1[tc] = mnx[i1] * iw1; r.ny1[tc] = mny[i1] * iw1; r.nz1[tc] = mnz[i1] * iw1
              r.nx2[tc] = mnx[i2] * iw2; r.ny2[tc] = mny[i2] * iw2; r.nz2[tc] = mnz[i2] * iw2
              r.tx0[tc] = mtx[i0] * iw0; r.ty0[tc] = mty[i0] * iw0; r.tz0[tc] = mtz[i0] * iw0
              r.tx1[tc] = mtx[i1] * iw1; r.ty1[tc] = mty[i1] * iw1; r.tz1[tc] = mtz[i1] * iw1
              r.tx2[tc] = mtx[i2] * iw2; r.ty2[tc] = mty[i2] * iw2; r.tz2[tc] = mtz[i2] * iw2
              r.tan_w[tc] = mtw[i0]
              r.inv_area[tc] = 1.0 / area2
              r.min_x[tc] = min_x; r.max_x[tc] = max_x
              r.min_y[tc] = min_y; r.max_y[tc] = max_y
              r.mat_idx1[tc] = mat_idx1

              local tx0 = floor(min_x / TILE_SIZE); if tx0 < 0 then tx0 = 0 elseif tx0 > max_tx then tx0 = max_tx end
              local tx1 = floor(max_x / TILE_SIZE); if tx1 < 0 then tx1 = 0 elseif tx1 > max_tx then tx1 = max_tx end
              local ty0 = floor(min_y / TILE_SIZE); if ty0 < 0 then ty0 = 0 elseif ty0 > max_ty then ty0 = max_ty end
              local ty1 = floor(max_y / TILE_SIZE); if ty1 < 0 then ty1 = 0 elseif ty1 > max_ty then ty1 = max_ty end
              for ty = ty0, ty1 do
                local row = ty * tiles_x + 1
                for tx = tx0, tx1 do
                  if bc < bin_cap then
                    bc = bc + 1
                    local tidx = row + tx
                    bin_tri[bc] = tc
                    bin_next[bc] = bin_head[tidx]
                    bin_head[tidx] = bc
                  end
                end
              end
            end
          end
        end
      elseif not (cw0 < Z_NEAR and cw1 < Z_NEAR and cw2 < Z_NEAR) then
        -- Near-plane clip path
        r.tri_count = tc
        r.bin_count = bc
        write_clip_vert(cv_in, 0, clip_x[c0], clip_y[c0], cz0, cw0,
          mpx[i0], mpy[i0], mpz[i0], mnx[i0], mny[i0], mnz[i0],
          mtx[i0], mty[i0], mtz[i0], mtw[i0], muv_u[i0], muv_v[i0])
        write_clip_vert(cv_in, 1, clip_x[c1], clip_y[c1], cz1, cw1,
          mpx[i1], mpy[i1], mpz[i1], mnx[i1], mny[i1], mnz[i1],
          mtx[i1], mty[i1], mtz[i1], mtw[i1], muv_u[i1], muv_v[i1])
        write_clip_vert(cv_in, 2, clip_x[c2], clip_y[c2], cz2, cw2,
          mpx[i2], mpy[i2], mpz[i2], mnx[i2], mny[i2], mnz[i2],
          mtx[i2], mty[i2], mtz[i2], mtw[i2], muv_u[i2], muv_v[i2])
        local out_n = clip_tri_near(cv_in, cv_out)
        if out_n == 3 then
          setup_and_bin_tri(r, cv_out, mat_idx1, double_sided)
        elseif out_n == 4 then
          for k = 1, 16 do
            cv_sub[k]      = cv_out[k]
            cv_sub[16 + k] = cv_out[16 + k]
            cv_sub[32 + k] = cv_out[32 + k]
          end
          setup_and_bin_tri(r, cv_sub, mat_idx1, double_sided)
          for k = 1, 16 do
            cv_sub[k]      = cv_out[k]
            cv_sub[16 + k] = cv_out[32 + k]
            cv_sub[32 + k] = cv_out[48 + k]
          end
          setup_and_bin_tri(r, cv_sub, mat_idx1, double_sided)
        end
        tc = r.tri_count
        bc = r.bin_count
      end
    end
  end

  r.tri_count = tc
  r.bin_count = bc
  r.tris_submitted = submitted
end

-- ---------------------------------------------------------------------------
-- Multi-threaded chunked geom_bin (transforms ONLY 1/N of triangles per thread!)
-- ---------------------------------------------------------------------------
function M.prepare_frame_chunk(r, scene, chunk_idx, chunk_count, fov_y_rad, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
  local w = r.width
  local h = r.height
  local aspect = w / (h > 0 and h or 1)
  math_util.mat4_look_at(r.mat_view, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
  math_util.mat4_perspective(r.mat_proj, fov_y_rad, aspect, Z_NEAR, Z_FAR)
  math_util.mat4_mul(r.mat_vp, r.mat_proj, r.mat_view)

  local vp = r.mat_vp
  local m0, m4, m8,  m12 = vp[1], vp[5], vp[9],  vp[13]
  local m1, m5, m9,  m13 = vp[2], vp[6], vp[10], vp[14]
  local m2, m6, m10, m14 = vp[3], vp[7], vp[11], vp[15]
  local m3, m7, m11, m15 = vp[4], vp[8], vp[12], vp[16]

  -- Prepare lights & camera once per chunk
  r.cam_x = cpx; r.cam_y = cpy; r.cam_z = cpz
  local lc = scene.light_count
  r.light_count = lc
  for li = 1, lc do
    local src = scene.lights[li]
    r.l_type[li] = src.type
    r.l_cr[li]   = src.cr
    r.l_cg[li]   = src.cg
    r.l_cb[li]   = src.cb
    r.l_int[li]  = src.intensity
    if src.type == LIGHT_DIR then
      local l2 = src.px * src.px + src.py * src.py + src.pz * src.pz
      local inv = l2 > 1e-12 and (1.0 / sqrt(l2)) or 0.0
      r.l_px[li] = src.px * inv
      r.l_py[li] = src.py * inv
      r.l_pz[li] = src.pz * inv
    else
      r.l_px[li] = src.px
      r.l_py[li] = src.py
      r.l_pz[li] = src.pz
    end
  end

  local total_tris = floor(scene.total_indices / 3)
  local per_chunk = floor((total_tris + chunk_count - 1) / chunk_count)
  local tri_start = chunk_idx * per_chunk
  local tri_end = tri_start + per_chunk
  if tri_end > total_tris then tri_end = total_tris end

  -- Reset chunk bins
  local bin_head = r.bin_head
  for i = 1, r.tile_count do bin_head[i] = 0 end
  local bin_tri  = r.bin_tri
  local bin_next = r.bin_next
  local tiles_x  = r.tiles_x
  local max_tx   = tiles_x - 1
  local max_ty   = r.tiles_y - 1
  local tri_cap  = r.tri_cap
  local bin_cap  = r.bin_cap
  local cv_in, cv_out, cv_sub = r.cv_in, r.cv_out, r.cv_sub
  local tc, bc = 0, 0
  local g_tri = 0

  for mi = 1, scene.mesh_count do
    local mesh = scene.meshes[mi]
    local mesh_tris = floor(mesh.index_count / 3)
    local m_end = g_tri + mesh_tris
    if m_end > tri_start and g_tri < tri_end then
      local local_t0 = tri_start > g_tri and (tri_start - g_tri) or 0
      local local_t1 = tri_end < m_end and (tri_end - g_tri) or mesh_tris

      local mat_idx1 = mesh.mat_idx1
      local mat = scene.materials[mat_idx1]
      local double_sided = band(mat.flags, MAT_DOUBLE_SIDED) ~= 0
      local indices = mesh.indices
      local mpx, mpy, mpz = mesh.pos_x, mesh.pos_y, mesh.pos_z
      local mnx, mny, mnz = mesh.norm_x, mesh.norm_y, mesh.norm_z
      local mtx, mty, mtz, mtw = mesh.tan_x, mesh.tan_y, mesh.tan_z, mesh.tan_w
      local muv_u, muv_v = mesh.uv_u, mesh.uv_v

      for lt = local_t0, local_t1 - 1 do
        local ii = lt * 3 + 1
        local i0 = indices[ii] + 1
        local i1 = indices[ii + 1] + 1
        local i2 = indices[ii + 2] + 1

        local x0, y0, z0 = mpx[i0], mpy[i0], mpz[i0]
        local x1, y1, z1 = mpx[i1], mpy[i1], mpz[i1]
        local x2, y2, z2 = mpx[i2], mpy[i2], mpz[i2]

        local cw0 = m3 * x0 + m7 * y0 + m11 * z0 + m15
        local cw1 = m3 * x1 + m7 * y1 + m11 * z1 + m15
        local cw2 = m3 * x2 + m7 * y2 + m11 * z2 + m15
        local cz0 = m2 * x0 + m6 * y0 + m10 * z0 + m14
        local cz1 = m2 * x1 + m6 * y1 + m10 * z1 + m14
        local cz2 = m2 * x2 + m6 * y2 + m10 * z2 + m14

        if cw0 >= Z_NEAR and cw1 >= Z_NEAR and cw2 >= Z_NEAR and cz0 >= 0.0 and cz1 >= 0.0 and cz2 >= 0.0 then
          local cx0 = m0 * x0 + m4 * y0 + m8 * z0 + m12
          local cy0 = m1 * x0 + m5 * y0 + m9 * z0 + m13
          local cx1 = m0 * x1 + m4 * y1 + m8 * z1 + m12
          local cy1 = m1 * x1 + m5 * y1 + m9 * z1 + m13
          local cx2 = m0 * x2 + m4 * y2 + m8 * z2 + m12
          local cy2 = m1 * x2 + m5 * y2 + m9 * z2 + m13

          local iw0, iw1, iw2 = 1.0 / cw0, 1.0 / cw1, 1.0 / cw2
          local sx0 = (cx0 * iw0 * 0.5 + 0.5) * w
          local sy0 = (1.0 - (cy0 * iw0 * 0.5 + 0.5)) * h
          local sx1 = (cx1 * iw1 * 0.5 + 0.5) * w
          local sy1 = (1.0 - (cy1 * iw1 * 0.5 + 0.5)) * h
          local sx2 = (cx2 * iw2 * 0.5 + 0.5) * w
          local sy2 = (1.0 - (cy2 * iw2 * 0.5 + 0.5)) * h

          local area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
          if (double_sided or area2 < 0.0) and abs(area2) >= 1e-4 then
            local fmin_x = min(sx0, min(sx1, sx2))
            local fmax_x = max(sx0, max(sx1, sx2))
            local fmin_y = min(sy0, min(sy1, sy2))
            local fmax_y = max(sy0, max(sy1, sy2))
            if fmax_x >= 0.0 and fmin_x < w and fmax_y >= 0.0 and fmin_y < h and tc < tri_cap then
              local min_x = max(0, floor(fmin_x) - (floor(fmin_x) % 2))
              local min_y = max(0, floor(fmin_y) - (floor(fmin_y) % 2))
              local max_x = min(w - 1, ceil(fmax_x))
              local max_y = min(h - 1, ceil(fmax_y))
              if min_x <= max_x and min_y <= max_y then
                tc = tc + 1
                r.sx0[tc] = sx0; r.sy0[tc] = sy0; r.sz0[tc] = cz0 * iw0
                r.sx1[tc] = sx1; r.sy1[tc] = sy1; r.sz1[tc] = cz1 * iw1
                r.sx2[tc] = sx2; r.sy2[tc] = sy2; r.sz2[tc] = cz2 * iw2
                r.iw0[tc] = iw0; r.iw1[tc] = iw1; r.iw2[tc] = iw2
                r.u0[tc] = muv_u[i0] * iw0; r.v0[tc] = muv_v[i0] * iw0
                r.u1[tc] = muv_u[i1] * iw1; r.v1[tc] = muv_v[i1] * iw1
                r.u2[tc] = muv_u[i2] * iw2; r.v2[tc] = muv_v[i2] * iw2
                r.wx0[tc] = x0 * iw0; r.wy0[tc] = y0 * iw0; r.wz0[tc] = z0 * iw0
                r.wx1[tc] = x1 * iw1; r.wy1[tc] = y1 * iw1; r.wz1[tc] = z1 * iw1
                r.wx2[tc] = x2 * iw2; r.wy2[tc] = y2 * iw2; r.wz2[tc] = z2 * iw2
                r.nx0[tc] = mnx[i0] * iw0; r.ny0[tc] = mny[i0] * iw0; r.nz0[tc] = mnz[i0] * iw0
                r.nx1[tc] = mnx[i1] * iw1; r.ny1[tc] = mny[i1] * iw1; r.nz1[tc] = mnz[i1] * iw1
                r.nx2[tc] = mnx[i2] * iw2; r.ny2[tc] = mny[i2] * iw2; r.nz2[tc] = mnz[i2] * iw2
                r.tx0[tc] = mtx[i0] * iw0; r.ty0[tc] = mty[i0] * iw0; r.tz0[tc] = mtz[i0] * iw0
                r.tx1[tc] = mtx[i1] * iw1; r.ty1[tc] = mty[i1] * iw1; r.tz1[tc] = mtz[i1] * iw1
                r.tx2[tc] = mtx[i2] * iw2; r.ty2[tc] = mty[i2] * iw2; r.tz2[tc] = mtz[i2] * iw2
                r.tan_w[tc] = mtw[i0]
                r.inv_area[tc] = 1.0 / area2
                r.min_x[tc] = min_x; r.max_x[tc] = max_x
                r.min_y[tc] = min_y; r.max_y[tc] = max_y
                r.mat_idx1[tc] = mat_idx1

                local tx0 = min(max(floor(min_x / TILE_SIZE), 0), max_tx)
                local tx1 = min(max(floor(max_x / TILE_SIZE), 0), max_tx)
                local ty0 = min(max(floor(min_y / TILE_SIZE), 0), max_ty)
                local ty1 = min(max(floor(max_y / TILE_SIZE), 0), max_ty)
                for ty = ty0, ty1 do
                  local row = ty * tiles_x + 1
                  for tx = tx0, tx1 do
                    if bc < bin_cap then
                      bc = bc + 1
                      local tidx = row + tx
                      bin_tri[bc] = tc
                      bin_next[bc] = bin_head[tidx]
                      bin_head[tidx] = bc
                    end
                  end
                end
              end
            end
          end
        elseif not (cw0 < Z_NEAR and cw1 < Z_NEAR and cw2 < Z_NEAR) then
          local cx0 = m0 * x0 + m4 * y0 + m8 * z0 + m12
          local cy0 = m1 * x0 + m5 * y0 + m9 * z0 + m13
          local cx1 = m0 * x1 + m4 * y1 + m8 * z1 + m12
          local cy1 = m1 * x1 + m5 * y1 + m9 * z1 + m13
          local cx2 = m0 * x2 + m4 * y2 + m8 * z2 + m12
          local cy2 = m1 * x2 + m5 * y2 + m9 * z2 + m13
          r.tri_count = tc; r.bin_count = bc
          write_clip_vert(cv_in, 0, cx0, cy0, cz0, cw0, x0, y0, z0, mnx[i0], mny[i0], mnz[i0], mtx[i0], mty[i0], mtz[i0], mtw[i0], muv_u[i0], muv_v[i0])
          write_clip_vert(cv_in, 1, cx1, cy1, cz1, cw1, x1, y1, z1, mnx[i1], mny[i1], mnz[i1], mtx[i1], mty[i1], mtz[i1], mtw[i1], muv_u[i1], muv_v[i1])
          write_clip_vert(cv_in, 2, cx2, cy2, cz2, cw2, x2, y2, z2, mnx[i2], mny[i2], mnz[i2], mtx[i2], mty[i2], mtz[i2], mtw[i2], muv_u[i2], muv_v[i2])
          local out_n = clip_tri_near(cv_in, cv_out)
          if out_n == 3 then
            setup_and_bin_tri(r, cv_out, mat_idx1, double_sided)
          elseif out_n == 4 then
            for k = 1, 16 do cv_sub[k] = cv_out[k]; cv_sub[16 + k] = cv_out[16 + k]; cv_sub[32 + k] = cv_out[32 + k] end
            setup_and_bin_tri(r, cv_sub, mat_idx1, double_sided)
            for k = 1, 16 do cv_sub[k] = cv_out[k]; cv_sub[16 + k] = cv_out[32 + k]; cv_sub[32 + k] = cv_out[48 + k] end
            setup_and_bin_tri(r, cv_sub, mat_idx1, double_sided)
          end
          tc = r.tri_count; bc = r.bin_count
        end
      end
    end
    g_tri = m_end
  end

  r.tri_count = tc
  r.bin_count = bc
  rb_native.geom_publish_chunk(chunk_idx, r)
end

-- ---------------------------------------------------------------------------
-- Rasterize a single 32x32 tile strictly inside L1-resident tile-local buffers
-- ---------------------------------------------------------------------------
local function sample_mip_bilinear(mip, u, v)
  local mw = mip.width
  local mh = mip.height
  local fx = u * mw - 0.5
  local fy = v * mh - 0.5
  local ix = floor(fx)
  local iy = floor(fy)
  local tx = floor((fx - ix) * 256.0)
  local ty = floor((fy - iy) * 256.0)
  local om_tx = 256 - tx
  local om_ty = 256 - ty

  local px = mip.pixels
  local x0, x1, r0, r1
  local w_shift = mip.w_shift
  if w_shift >= 0 then
    local wm = mip.w_mask
    local hm = mip.h_mask
    x0 = band(ix, wm) + 1
    x1 = band(ix + 1, wm) + 1
    r0 = lshift(band(iy, hm), w_shift)
    r1 = lshift(band(iy + 1, hm), w_shift)
  else
    local xm0 = ix % mw
    x0 = xm0 + 1
    x1 = ((xm0 + 1) % mw) + 1
    local ym0 = iy % mh
    r0 = ym0 * mw
    r1 = ((ym0 + 1) % mh) * mw
  end

  local c00 = px[r0 + x0]
  local c10 = px[r0 + x1]
  local c01 = px[r1 + x0]
  local c11 = px[r1 + x1]

  local w00 = om_tx * om_ty
  local w10 = tx * om_ty
  local w01 = om_tx * ty
  local w11 = tx * ty

  local sr = (band(c00, 255) * w00 + band(c10, 255) * w10 + band(c01, 255) * w01 + band(c11, 255) * w11) * INV_255_FIXED16
  local sg = (band(rshift(c00, 8), 255) * w00 + band(rshift(c10, 8), 255) * w10 + band(rshift(c01, 8), 255) * w01 + band(rshift(c11, 8), 255) * w11) * INV_255_FIXED16
  local sb = (band(rshift(c00, 16), 255) * w00 + band(rshift(c10, 16), 255) * w10 + band(rshift(c01, 16), 255) * w01 + band(rshift(c11, 16), 255) * w11) * INV_255_FIXED16
  local sa = (rshift(c00, 24) * w00 + rshift(c10, 24) * w10 + rshift(c01, 24) * w01 + rshift(c11, 24) * w11) * INV_255_FIXED16
  return sr, sg, sb, sa
end

local function sample_aniso(tex, u, v, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v)
  local mip = tex.mips[ap_mip]
  if ap_taps == 1 then
    return sample_mip_bilinear(mip, u, v)
  end
  local mw, mh = mip.width, mip.height
  local fx = (u + ap_su) * mw - 0.5
  local fy = (v + ap_sv) * mh - 0.5
  local dfx = ap_step_u * mw
  local dfy = ap_step_v * mh
  local px_arr = mip.pixels
  local w_shift = mip.w_shift
  local wm, hm = mip.w_mask, mip.h_mask
  local acc_r, acc_g, acc_b, acc_a = 0, 0, 0, 0

  for _ = 1, ap_taps do
    local ix = floor(fx)
    local iy = floor(fy)
    local ftx = floor((fx - ix) * 256.0)
    local fty = floor((fy - iy) * 256.0)
    local om_tx = 256 - ftx
    local om_ty = 256 - fty
    local sx_0, sx_1, rr0, rr1
    if w_shift >= 0 then
      sx_0 = band(ix, wm) + 1
      sx_1 = band(ix + 1, wm) + 1
      rr0 = lshift(band(iy, hm), w_shift)
      rr1 = lshift(band(iy + 1, hm), w_shift)
    else
      local xm0 = ix % mw
      sx_0 = xm0 + 1
      sx_1 = ((xm0 + 1) % mw) + 1
      local ym0 = iy % mh
      rr0 = ym0 * mw
      rr1 = ((ym0 + 1) % mh) * mw
    end
    local c00 = px_arr[rr0 + sx_0]
    local c10 = px_arr[rr0 + sx_1]
    local c01 = px_arr[rr1 + sx_0]
    local c11 = px_arr[rr1 + sx_1]
    local w00 = om_tx * om_ty
    local w10 = ftx * om_ty
    local w01 = om_tx * fty
    local w11 = ftx * fty
    acc_r = acc_r + band(c00, 255) * w00 + band(c10, 255) * w10 + band(c01, 255) * w01 + band(c11, 255) * w11
    acc_g = acc_g + band(rshift(c00, 8), 255) * w00 + band(rshift(c10, 8), 255) * w10 + band(rshift(c01, 8), 255) * w01 + band(rshift(c11, 8), 255) * w11
    acc_b = acc_b + band(rshift(c00, 16), 255) * w00 + band(rshift(c10, 16), 255) * w10 + band(rshift(c01, 16), 255) * w01 + band(rshift(c11, 16), 255) * w11
    acc_a = acc_a + rshift(c00, 24) * w00 + rshift(c10, 24) * w10 + rshift(c01, 24) * w01 + rshift(c11, 24) * w11
    fx = fx + dfx
    fy = fy + dfy
  end
  local sc = ap_inv_taps * INV_255_FIXED16
  return acc_r * sc, acc_g * sc, acc_b * sc, acc_a * sc
end

local function shade_lights(r, lr, lg, lb, wpx, wpy, wpz, nx, ny, nz, vx, vy, vz, out_r, out_g, out_b)
  local lc = r.light_count
  local l_type = r.l_type
  local l_px, l_py, l_pz = r.l_px, r.l_py, r.l_pz
  local l_cr, l_cg, l_cb = r.l_cr, r.l_cg, r.l_cb
  local l_int = r.l_int
  for li = 1, lc do
    local lx, ly, lz, atten = l_px[li], l_py[li], l_pz[li], l_int[li]
    if l_type[li] ~= LIGHT_DIR then
      local tlx, tly, tlz = lx - wpx, ly - wpy, lz - wpz
      local d2 = tlx * tlx + tly * tly + tlz * tlz + 0.25
      local inv = 1.0 / sqrt(d2)
      lx = tlx * inv; ly = tly * inv; lz = tlz * inv; atten = atten / d2
    end
    local ndl = nx * lx + ny * ly + nz * lz
    if ndl > 0.0 then
      local hx, hy, hz = lx + vx, ly + vy, lz + vz
      local hl2 = hx * hx + hy * hy + hz * hz
      local hi = hl2 > 1e-12 and (1.0 / sqrt(hl2)) or 0.0
      local ndh = max((nx * hx + ny * hy + nz * hz) * hi, 0.0)
      local sp = ndh * ndh; sp = sp * sp; sp = sp * sp; sp = sp * sp; sp = sp * sp * 0.22
      local diff = ndl * atten; local sp_a = sp * atten
      out_r = out_r + (lr * diff + sp_a) * l_cr[li]
      out_g = out_g + (lg * diff + sp_a) * l_cg[li]
      out_b = out_b + (lb * diff + sp_a) * l_cb[li]
    end
  end
  return out_r, out_g, out_b
end

local function compute_aniso_params(a_tex, qu0, qv0, qu1, qv1, qu2, qv2)
  local du_dx = qu1 - qu0
  local dv_dx = qv1 - qv0
  local du_dy = qu2 - qu0
  local dv_dy = qv2 - qv0
  local fw, fh = a_tex.width, a_tex.height
  local dux, dvx = du_dx * fw, dv_dx * fh
  local duy, dvy = du_dy * fw, dv_dy * fh
  local lx2 = dux * dux + dvx * dvx
  local ly2 = duy * duy + dvy * dvy
  local maj2, min2, mdu, mdv
  if lx2 >= ly2 then
    maj2, min2, mdu, mdv = lx2, ly2, du_dx, dv_dx
  else
    maj2, min2, mdu, mdv = ly2, lx2, du_dy, dv_dy
  end
  local maj_len = sqrt(max(maj2, 1e-6))
  local min_len = sqrt(max(min2, 1e-6))
  local ratio = min(maj_len / min_len, 8.0)
  local taps = min(max(floor(ratio + 0.9999), 1), 8)
  local inv_t = 1.0 / taps
  local eff_min = max(maj_len * inv_t, min_len)
  local lod = eff_min > 1.0 and floor(log(eff_min) * INV_LN2) or 0
  lod = min(max(lod, 0), a_tex.mip_count - 1)
  local step_u = mdu * inv_t
  local step_v = mdv * inv_t
  return lod + 1, taps, inv_t, -mdu * 0.5 + step_u * 0.5, -mdv * 0.5 + step_v * 0.5, step_u, step_v
end

local function shade_pixel(
  r, ti, b0, b1, b2, wp, u, v, qz, pidx,
  mat, has_albedo, has_normal, has_emiss, alpha_cut,
  a_tex, n_tex, e_tex,
  ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v,
  tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z
)
  local ar, ag, ab, aa = mat.base_r, mat.base_g, mat.base_b, mat.base_a
  if has_albedo then
    local sr, sg, sb, sa = sample_aniso(a_tex, u, v, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v)
    ar = ar * sr; ag = ag * sg; ab = ab * sb; aa = aa * sa
  end
  if alpha_cut and aa < 0.5 then return end

  local lr = ar * ar
  local lg = ag * ag
  local lb = ab * ab

  local wpx = (b0 * r.wx0[ti] + b1 * r.wx1[ti] + b2 * r.wx2[ti]) * wp
  local wpy = (b0 * r.wy0[ti] + b1 * r.wy1[ti] + b2 * r.wy2[ti]) * wp
  local wpz = (b0 * r.wz0[ti] + b1 * r.wz1[ti] + b2 * r.wz2[ti]) * wp

  local nx = (b0 * r.nx0[ti] + b1 * r.nx1[ti] + b2 * r.nx2[ti]) * wp
  local ny = (b0 * r.ny0[ti] + b1 * r.ny1[ti] + b2 * r.ny2[ti]) * wp
  local nz = (b0 * r.nz0[ti] + b1 * r.nz1[ti] + b2 * r.nz2[ti]) * wp
  local nl2 = nx * nx + ny * ny + nz * nz
  if nl2 > 1e-12 then
    local inv = 1.0 / sqrt(nl2)
    nx = nx * inv; ny = ny * inv; nz = nz * inv
  else
    nx = 0.0; ny = 1.0; nz = 0.0
  end

  if has_normal then
    local nm_idx = ap_mip <= n_tex.mip_count and ap_mip or n_tex.mip_count
    local nr, ng, nb = sample_mip_bilinear(n_tex.mips[nm_idx], u, v)
    local tnx = nr * 2.0 - 1.0
    local tny = ng * 2.0 - 1.0
    local tnz = nb * 2.0 - 1.0

    local tvx = (b0 * r.tx0[ti] + b1 * r.tx1[ti] + b2 * r.tx2[ti]) * wp
    local tvy = (b0 * r.ty0[ti] + b1 * r.ty1[ti] + b2 * r.ty2[ti]) * wp
    local tvz = (b0 * r.tz0[ti] + b1 * r.tz1[ti] + b2 * r.tz2[ti]) * wp
    local ndt = nx * tvx + ny * tvy + nz * tvz
    tvx = tvx - ndt * nx
    tvy = tvy - ndt * ny
    tvz = tvz - ndt * nz
    local tl2 = tvx * tvx + tvy * tvy + tvz * tvz
    if tl2 > 1e-12 then
      local inv = 1.0 / sqrt(tl2)
      tvx = tvx * inv; tvy = tvy * inv; tvz = tvz * inv
    else
      tvx = 0.0; tvy = 1.0; tvz = 0.0
    end

    local tan_w = r.tan_w[ti]
    local bx = (ny * tvz - nz * tvy) * tan_w
    local by = (nz * tvx - nx * tvz) * tan_w
    local bz = (nx * tvy - ny * tvx) * tan_w
    local pnx = tvx * tnx + bx * tny + nx * tnz
    local pny = tvy * tnx + by * tny + ny * tnz
    local pnz = tvz * tnx + bz * tny + nz * tnz
    nl2 = pnx * pnx + pny * pny + pnz * pnz
    if nl2 > 1e-12 then
      local inv = 1.0 / sqrt(nl2)
      nx = pnx * inv; ny = pny * inv; nz = pnz * inv
    else
      nx = 0.0; ny = 1.0; nz = 0.0
    end
  end

  local hemi = ny * 0.5 + 0.5
  local out_r = lr * (0.10 + 0.14 * hemi)
  local out_g = lg * (0.11 + 0.15 * hemi)
  local out_b = lb * (0.14 + 0.16 * hemi)

  local vx = cam_x - wpx
  local vy = cam_y - wpy
  local vz = cam_z - wpz
  local vl2 = vx * vx + vy * vy + vz * vz
  if vl2 > 1e-12 then
    local inv = 1.0 / sqrt(vl2)
    vx = vx * inv; vy = vy * inv; vz = vz * inv
  else
    vx = 0.0; vy = 1.0; vz = 0.0
  end

  out_r, out_g, out_b = shade_lights(r, lr, lg, lb, wpx, wpy, wpz, nx, ny, nz, vx, vy, vz, out_r, out_g, out_b)

  if has_emiss then
    local em_idx = ap_mip <= e_tex.mip_count and ap_mip or e_tex.mip_count
    local er, eg, eb = sample_mip_bilinear(e_tex.mips[em_idx], u, v)
    out_r = out_r + er * er
    out_g = out_g + eg * eg
    out_b = out_b + eb * eb
  end

  tile_d[pidx] = qz
  tile_r[pidx] = out_r
  tile_g[pidx] = out_g
  tile_b[pidx] = out_b
end

local function vis_write_quad(
  r, ti, tile_x0, tw, qx, ly0,
  b00, b10, b20, b01, b11, b21, b02, b12, b22, b03, b13, b23,
  sz0, sz1, sz2, iw0, iw1, iw2, u0, u1, u2, v0, v1, v2,
  alpha_cut, a_tex, base_a, use_aniso,
  tile_d, tile_vis, mask, unfilled
)
  local lx0 = qx - tile_x0
  local idx0 = ly0 * tw + lx0 + 1
  local idx1, idx2, idx3 = idx0 + 1, idx0 + tw, idx0 + tw + 1
  local qz0, qz1, qz2, qz3 = 0.0, 0.0, 0.0, 0.0
  if band(mask, 1) ~= 0 then qz0 = b00*sz0 + b10*sz1 + b20*sz2; if qz0 >= tile_d[idx0] or qz0 < 0.0 or qz0 > 1.0 then mask = mask - 1 end end
  if band(mask, 2) ~= 0 then qz1 = b01*sz0 + b11*sz1 + b21*sz2; if qz1 >= tile_d[idx1] or qz1 < 0.0 or qz1 > 1.0 then mask = mask - 2 end end
  if band(mask, 4) ~= 0 then qz2 = b02*sz0 + b12*sz1 + b22*sz2; if qz2 >= tile_d[idx2] or qz2 < 0.0 or qz2 > 1.0 then mask = mask - 4 end end
  if band(mask, 8) ~= 0 then qz3 = b03*sz0 + b13*sz1 + b23*sz2; if qz3 >= tile_d[idx3] or qz3 < 0.0 or qz3 > 1.0 then mask = mask - 8 end end
  if mask == 0 then return unfilled end
  if alpha_cut and a_tex then
    local wp0 = 1.0 / (b00*iw0 + b10*iw1 + b20*iw2)
    local wp1 = 1.0 / (b01*iw0 + b11*iw1 + b21*iw2)
    local wp2 = 1.0 / (b02*iw0 + b12*iw1 + b22*iw2)
    local wp3 = 1.0 / (b03*iw0 + b13*iw1 + b23*iw2)
    local qu0, qv0 = (b00*u0 + b10*u1 + b20*u2)*wp0, (b00*v0 + b10*v1 + b20*v2)*wp0
    local qu1, qv1 = (b01*u0 + b11*u1 + b21*u2)*wp1, (b01*v0 + b11*v1 + b21*v2)*wp1
    local qu2, qv2 = (b02*u0 + b12*u1 + b22*u2)*wp2, (b02*v0 + b12*v1 + b22*v2)*wp2
    local qu3, qv3 = (b03*u0 + b13*u1 + b23*u2)*wp3, (b03*v0 + b13*v1 + b23*v2)*wp3
    local ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v = 1, 1, 1.0, 0.0, 0.0, 0.0, 0.0
    if use_aniso and a_tex.mip_count > 1 then
      ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v = compute_aniso_params(a_tex, qu0, qv0, qu1, qv1, qu2, qv2)
    end
    if band(mask, 1) ~= 0 then local _, _, _, sa = sample_aniso(a_tex, qu0, qv0, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v); if base_a*sa < 0.5 then mask = mask - 1 end end
    if band(mask, 2) ~= 0 then local _, _, _, sa = sample_aniso(a_tex, qu1, qv1, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v); if base_a*sa < 0.5 then mask = mask - 2 end end
    if band(mask, 4) ~= 0 then local _, _, _, sa = sample_aniso(a_tex, qu2, qv2, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v); if base_a*sa < 0.5 then mask = mask - 4 end end
    if band(mask, 8) ~= 0 then local _, _, _, sa = sample_aniso(a_tex, qu3, qv3, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v); if base_a*sa < 0.5 then mask = mask - 8 end end
  end
  if band(mask, 1) ~= 0 then if unfilled > 0 and tile_d[idx0] == 1.0 then unfilled = unfilled - 1 end; tile_d[idx0] = qz0; tile_vis[idx0] = ti end
  if band(mask, 2) ~= 0 then if unfilled > 0 and tile_d[idx1] == 1.0 then unfilled = unfilled - 1 end; tile_d[idx1] = qz1; tile_vis[idx1] = ti end
  if band(mask, 4) ~= 0 then if unfilled > 0 and tile_d[idx2] == 1.0 then unfilled = unfilled - 1 end; tile_d[idx2] = qz2; tile_vis[idx2] = ti end
  if band(mask, 8) ~= 0 then if unfilled > 0 and tile_d[idx3] == 1.0 then unfilled = unfilled - 1 end; tile_d[idx3] = qz3; tile_vis[idx3] = ti end
  return unfilled
end

local function shade_vis_subset(
  r, ti, qx, qy, idx0, idx1, idx2, idx3, mask,
  mats, textures, tex_count, use_aniso, use_normal,
  tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z
)
  local mat = mats[r.mat_idx1[ti]]
  local a_idx, n_idx, e_idx = mat.albedo_idx1, mat.normal_idx1, mat.emissive_idx1
  local has_albedo = a_idx >= 1 and a_idx <= tex_count
  local has_normal = use_normal and n_idx >= 1 and n_idx <= tex_count
  local has_emiss  = e_idx >= 1 and e_idx <= tex_count
  local a_tex = has_albedo and textures[a_idx] or nil
  local n_tex = has_normal and textures[n_idx] or nil
  local e_tex = has_emiss  and textures[e_idx] or nil

  local sx0, sy0 = r.sx0[ti], r.sy0[ti]
  local sx1, sy1 = r.sx1[ti], r.sy1[ti]
  local sx2, sy2 = r.sx2[ti], r.sy2[ti]
  local inv_area = r.inv_area[ti]
  local step0_x, step0_y = (sy1 - sy2) * inv_area, (sx2 - sx1) * inv_area
  local step1_x, step1_y = (sy2 - sy0) * inv_area, (sx0 - sx2) * inv_area
  local px0, py0 = qx + 0.5, qy + 0.5
  local b00 = ((sx2 - sx1) * (py0 - sy1) - (sy2 - sy1) * (px0 - sx1)) * inv_area
  local b10 = ((sx0 - sx2) * (py0 - sy2) - (sy0 - sy2) * (px0 - sx2)) * inv_area
  local b20 = 1.0 - b00 - b10
  local b01, b11 = b00 + step0_x, b10 + step1_x; local b21 = 1.0 - b01 - b11
  local b02, b12 = b00 + step0_y, b10 + step1_y; local b22 = 1.0 - b02 - b12
  local b03, b13 = b01 + step0_y, b11 + step1_y; local b23 = 1.0 - b03 - b13

  local iw0, iw1, iw2 = r.iw0[ti], r.iw1[ti], r.iw2[ti]
  local u0, u1, u2 = r.u0[ti], r.u1[ti], r.u2[ti]
  local v0, v1, v2 = r.v0[ti], r.v1[ti], r.v2[ti]
  local wp0 = 1.0 / (b00*iw0 + b10*iw1 + b20*iw2)
  local wp1 = 1.0 / (b01*iw0 + b11*iw1 + b21*iw2)
  local wp2 = 1.0 / (b02*iw0 + b12*iw1 + b22*iw2)
  local wp3 = 1.0 / (b03*iw0 + b13*iw1 + b23*iw2)
  local qu0, qv0 = (b00*u0 + b10*u1 + b20*u2)*wp0, (b00*v0 + b10*v1 + b20*v2)*wp0
  local qu1, qv1 = (b01*u0 + b11*u1 + b21*u2)*wp1, (b01*v0 + b11*v1 + b21*v2)*wp1
  local qu2, qv2 = (b02*u0 + b12*u1 + b22*u2)*wp2, (b02*v0 + b12*v1 + b22*v2)*wp2
  local qu3, qv3 = (b03*u0 + b13*u1 + b23*u2)*wp3, (b03*v0 + b13*v1 + b23*v2)*wp3

  local ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v = 1, 1, 1.0, 0.0, 0.0, 0.0, 0.0
  if use_aniso and a_tex and a_tex.mip_count > 1 then
    ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v = compute_aniso_params(a_tex, qu0, qv0, qu1, qv1, qu2, qv2)
  end

  if band(mask, 1) ~= 0 then shade_pixel(r, ti, b00, b10, b20, wp0, qu0, qv0, tile_d[idx0], idx0, mat, has_albedo, has_normal, has_emiss, false, a_tex, n_tex, e_tex, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v, tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z) end
  if band(mask, 2) ~= 0 then shade_pixel(r, ti, b01, b11, b21, wp1, qu1, qv1, tile_d[idx1], idx1, mat, has_albedo, has_normal, has_emiss, false, a_tex, n_tex, e_tex, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v, tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z) end
  if band(mask, 4) ~= 0 then shade_pixel(r, ti, b02, b12, b22, wp2, qu2, qv2, tile_d[idx2], idx2, mat, has_albedo, has_normal, has_emiss, false, a_tex, n_tex, e_tex, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v, tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z) end
  if band(mask, 8) ~= 0 then shade_pixel(r, ti, b03, b13, b23, wp3, qu3, qv3, tile_d[idx3], idx3, mat, has_albedo, has_normal, has_emiss, false, a_tex, n_tex, e_tex, ap_mip, ap_taps, ap_inv_taps, ap_su, ap_sv, ap_step_u, ap_step_v, tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z) end
end

function M.rasterize_tile(r, scene, tile_idx0, pass_flags)
  local tiles_x = r.tiles_x
  local ty = floor(tile_idx0 / tiles_x)
  local tx = tile_idx0 - ty * tiles_x
  local tile_x0 = tx * TILE_SIZE
  local tile_y0 = ty * TILE_SIZE
  local w = r.width
  local h = r.height
  local tile_x1 = tile_x0 + TILE_SIZE - 1; if tile_x1 >= w then tile_x1 = w - 1 end
  local tile_y1 = tile_y0 + TILE_SIZE - 1; if tile_y1 >= h then tile_y1 = h - 1 end
  local tw = tile_x1 - tile_x0 + 1
  local th = tile_y1 - tile_y0 + 1

  local tile_d = r.tile_d
  local tile_vis = r.tile_vis
  local tile_r = r.tile_r
  local tile_g = r.tile_g
  local tile_b = r.tile_b
  local sky_r = r.sky_r
  local sky_g = r.sky_g
  local sky_b = r.sky_b

  -- Clear L1d-resident tile buffer with sky gradient, depth = 1.0, vis = 0
  for ly = 0, th - 1 do
    local row = ly * tw
    local sr = sky_r[tile_y0 + ly + 1]
    local sg = sky_g[tile_y0 + ly + 1]
    local sb = sky_b[tile_y0 + ly + 1]
    for lx = 1, tw do
      local idx = row + lx
      tile_d[idx] = 1.0
      tile_vis[idx] = 0
      tile_r[idx] = sr
      tile_g[idx] = sg
      tile_b[idx] = sb
    end
  end

  local node = r.bin_head[tile_idx0 + 1]
  if node ~= 0 then
    local use_aniso  = band(pass_flags, PASS_ANISO) ~= 0
    local use_normal = band(pass_flags, PASS_NORMALMAP) ~= 0
    local use_alpha  = band(pass_flags, PASS_ALPHA) ~= 0
    local mats       = scene.materials
    local textures   = scene.textures
    local tex_count  = scene.texture_count
    local cam_x, cam_y, cam_z = r.cam_x, r.cam_y, r.cam_z
    local bin_tri  = r.bin_tri
    local bin_next = r.bin_next

    local unfilled = tw * th
    local tile_max_z = 1.0
    local tris_since_hiz = 0

    -- Phase A: Depth + Visibility Write (with 8x8 block accept/reject & per-tile max_z Hi-Z)
    while node ~= 0 do
      local ti = bin_tri[node]
      node = bin_next[node]

      local sz0, sz1, sz2 = r.sz0[ti], r.sz1[ti], r.sz2[ti]
      local skip_hiz = false
      if tile_max_z < 1.0 then
        local mz = sz0; if sz1 < mz then mz = sz1 end; if sz2 < mz then mz = sz2 end
        if mz >= tile_max_z then skip_hiz = true end
      end

      if not skip_hiz then
        local mat = mats[r.mat_idx1[ti]]
        local alpha_cut = use_alpha and band(mat.flags, MAT_ALPHA_CUTOUT) ~= 0
        local a_idx = mat.albedo_idx1
        local has_albedo = a_idx >= 1 and a_idx <= tex_count

        if not (alpha_cut and not has_albedo and mat.base_a < 0.5) then
          local x0 = tile_x0; if r.min_x[ti] > x0 then x0 = r.min_x[ti] end; x0 = x0 - (x0 % 2)
          local y0 = tile_y0; if r.min_y[ti] > y0 then y0 = r.min_y[ti] end; y0 = y0 - (y0 % 2)
          local x1 = tile_x1; if r.max_x[ti] < x1 then x1 = r.max_x[ti] end
          local y1 = tile_y1; if r.max_y[ti] < y1 then y1 = r.max_y[ti] end

          if x0 <= x1 and y0 <= y1 then
            local sx0, sy0 = r.sx0[ti], r.sy0[ti]
            local sx1, sy1 = r.sx1[ti], r.sy1[ti]
            local sx2, sy2 = r.sx2[ti], r.sy2[ti]
            local inv_area = r.inv_area[ti]
            local step0_x = (sy1 - sy2) * inv_area
            local step0_y = (sx2 - sx1) * inv_area
            local step1_x = (sy2 - sy0) * inv_area
            local step1_y = (sx0 - sx2) * inv_area
            local start_px = x0 + 0.5
            local start_py = y0 + 0.5
            local row_b0 = ((sx2 - sx1) * (start_py - sy1) - (sy2 - sy1) * (start_px - sx1)) * inv_area
            local row_b1 = ((sx0 - sx2) * (start_py - sy2) - (sy0 - sy2) * (start_px - sx2)) * inv_area
            local iw0, iw1, iw2 = r.iw0[ti], r.iw1[ti], r.iw2[ti]
            local u0, u1, u2 = r.u0[ti], r.u1[ti], r.u2[ti]
            local v0, v1, v2 = r.v0[ti], r.v1[ti], r.v2[ti]
            local a_tex = has_albedo and textures[a_idx] or nil
            local base_a = mat.base_a

            if (x1 - x0) >= 7 and (y1 - y0) >= 7 then
              local br_b0, br_b1 = row_b0, row_b1
              for by = y0, y1, 8 do
                local by_end = by + 7; if by_end > y1 then by_end = y1 end
                local dy = by_end - by
                local blk_b0, blk_b1 = br_b0, br_b1
                for bx = x0, x1, 8 do
                  local bx_end = bx + 7; if bx_end > x1 then bx_end = x1 end
                  local dx = bx_end - bx
                  local c00_0, c00_1 = blk_b0, blk_b1; local c00_2 = 1.0 - c00_0 - c00_1
                  local c10_0, c10_1 = blk_b0 + step0_x*dx, blk_b1 + step1_x*dx; local c10_2 = 1.0 - c10_0 - c10_1
                  local c01_0, c01_1 = blk_b0 + step0_y*dy, blk_b1 + step1_y*dy; local c01_2 = 1.0 - c01_0 - c01_1
                  local c11_0, c11_1 = c10_0 + step0_y*dy, c10_1 + step1_y*dy; local c11_2 = 1.0 - c11_0 - c11_1
                  if not ((c00_0 < 0 and c10_0 < 0 and c01_0 < 0 and c11_0 < 0) or
                          (c00_1 < 0 and c10_1 < 0 and c01_1 < 0 and c11_1 < 0) or
                          (c00_2 < 0 and c10_2 < 0 and c01_2 < 0 and c11_2 < 0)) then
                    local trivial_in = (c00_0 >= 0 and c10_0 >= 0 and c01_0 >= 0 and c11_0 >= 0) and
                                       (c00_1 >= 0 and c10_1 >= 0 and c01_1 >= 0 and c11_1 >= 0) and
                                       (c00_2 >= 0 and c10_2 >= 0 and c01_2 >= 0 and c11_2 >= 0)
                    local rb0, rb1 = blk_b0, blk_b1
                    for qy = by, by_end, 2 do
                      local has_row1 = (qy + 1) <= by_end
                      local ly0 = qy - tile_y0
                      local b0_cur, b1_cur = rb0, rb1
                      for qx = bx, bx_end, 2 do
                        local has_col1 = (qx + 1) <= bx_end
                        local b00, b10 = b0_cur, b1_cur; local b20 = 1.0 - b00 - b10
                        local b01, b11 = b0_cur + step0_x, b1_cur + step1_x; local b21 = 1.0 - b01 - b11
                        local b02, b12 = b0_cur + step0_y, b1_cur + step1_y; local b22 = 1.0 - b02 - b12
                        local b03, b13 = b01 + step0_y, b11 + step1_y; local b23 = 1.0 - b03 - b13
                        local mask = 0
                        if trivial_in then
                          mask = 1
                          if has_col1 then mask = mask + 2 end
                          if has_row1 then mask = mask + 4 end
                          if has_col1 and has_row1 then mask = mask + 8 end
                        else
                          if b00 >= 0.0 and b10 >= 0.0 and b20 >= 0.0 then mask = 1 end
                          if has_col1 and b01 >= 0.0 and b11 >= 0.0 and b21 >= 0.0 then mask = mask + 2 end
                          if has_row1 and b02 >= 0.0 and b12 >= 0.0 and b22 >= 0.0 then mask = mask + 4 end
                          if has_col1 and has_row1 and b03 >= 0.0 and b13 >= 0.0 and b23 >= 0.0 then mask = mask + 8 end
                        end
                        if mask ~= 0 then
                          unfilled = vis_write_quad(r, ti, tile_x0, tw, qx, ly0, b00, b10, b20, b01, b11, b21, b02, b12, b22, b03, b13, b23, sz0, sz1, sz2, iw0, iw1, iw2, u0, u1, u2, v0, v1, v2, alpha_cut, a_tex, base_a, use_aniso, tile_d, tile_vis, mask, unfilled)
                        end
                        b0_cur = b0_cur + step0_x * 2.0; b1_cur = b1_cur + step1_x * 2.0
                      end
                      rb0 = rb0 + step0_y * 2.0; rb1 = rb1 + step1_y * 2.0
                    end
                  end
                  blk_b0 = blk_b0 + step0_x * 8.0; blk_b1 = blk_b1 + step1_x * 8.0
                end
                br_b0 = br_b0 + step0_y * 8.0; br_b1 = br_b1 + step1_y * 8.0
              end
            else
              for qy = y0, y1, 2 do
                local b0_cur, b1_cur = row_b0, row_b1
                local has_row1 = (qy + 1) <= y1
                local ly0 = qy - tile_y0
                for qx = x0, x1, 2 do
                  local has_col1 = (qx + 1) <= x1
                  local b00, b10 = b0_cur, b1_cur; local b20 = 1.0 - b00 - b10
                  local b01, b11 = b0_cur + step0_x, b1_cur + step1_x; local b21 = 1.0 - b01 - b11
                  local b02, b12 = b0_cur + step0_y, b1_cur + step1_y; local b22 = 1.0 - b02 - b12
                  local b03, b13 = b01 + step0_y, b11 + step1_y; local b23 = 1.0 - b03 - b13
                  local mask = 0
                  if b00 >= 0.0 and b10 >= 0.0 and b20 >= 0.0 then mask = 1 end
                  if has_col1 and b01 >= 0.0 and b11 >= 0.0 and b21 >= 0.0 then mask = mask + 2 end
                  if has_row1 and b02 >= 0.0 and b12 >= 0.0 and b22 >= 0.0 then mask = mask + 4 end
                  if has_col1 and has_row1 and b03 >= 0.0 and b13 >= 0.0 and b23 >= 0.0 then mask = mask + 8 end
                  if mask ~= 0 then
                    unfilled = vis_write_quad(r, ti, tile_x0, tw, qx, ly0, b00, b10, b20, b01, b11, b21, b02, b12, b22, b03, b13, b23, sz0, sz1, sz2, iw0, iw1, iw2, u0, u1, u2, v0, v1, v2, alpha_cut, a_tex, base_a, use_aniso, tile_d, tile_vis, mask, unfilled)
                  end
                  b0_cur = b0_cur + step0_x * 2.0; b1_cur = b1_cur + step1_x * 2.0
                end
                row_b0 = row_b0 + step0_y * 2.0; row_b1 = row_b1 + step1_y * 2.0
              end
            end

            if unfilled == 0 then
              tris_since_hiz = tris_since_hiz + 1
              if tile_max_z >= 1.0 or tris_since_hiz >= 64 then
                local mz = 0.0
                for idx = 1, tw * th do if tile_d[idx] > mz then mz = tile_d[idx] end end
                tile_max_z = mz
                tris_since_hiz = 0
              end
            end
          end
        end
      end
    end

    -- Phase B: Exact 1.0x Single Shade Pass (module-level helper avoids per-tile closure alloc)
    for ly = 0, th - 1, 2 do
      local has_r1 = (ly + 1) < th
      local qy = tile_y0 + ly
      local row0 = ly * tw
      local row1 = (ly + 1) * tw
      for lx = 0, tw - 1, 2 do
        local has_c1 = (lx + 1) < tw
        local qx = tile_x0 + lx
        local idx0, idx1, idx2, idx3 = row0 + lx + 1, row0 + lx + 2, row1 + lx + 1, row1 + lx + 2
        local id0 = tile_vis[idx0]
        local id1 = has_c1 and tile_vis[idx1] or 0
        local id2 = has_r1 and tile_vis[idx2] or 0
        local id3 = (has_c1 and has_r1) and tile_vis[idx3] or 0
        if id0 ~= 0 or id1 ~= 0 or id2 ~= 0 or id3 ~= 0 then
          local valid = 1
          if has_c1 then valid = valid + 2 end
          if has_r1 then valid = valid + 4 end
          if has_c1 and has_r1 then valid = valid + 8 end
          if id0 ~= 0 and (not has_c1 or id1 == id0) and (not has_r1 or id2 == id0) and (not (has_c1 and has_r1) or id3 == id0) then
            shade_vis_subset(r, id0, qx, qy, idx0, idx1, idx2, idx3, valid, mats, textures, tex_count, use_aniso, use_normal, tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z)
          else
            local rem = valid
            if id0 == 0 then rem = rem - 1 end
            if has_c1 and id1 == 0 then rem = rem - 2 end
            if has_r1 and id2 == 0 then rem = rem - 4 end
            if has_c1 and has_r1 and id3 == 0 then rem = rem - 8 end
            if band(rem, 1) ~= 0 then
              local tid, sub = id0, 1; rem = rem - 1
              if band(rem, 2) ~= 0 and id1 == tid then sub = sub + 2; rem = rem - 2 end
              if band(rem, 4) ~= 0 and id2 == tid then sub = sub + 4; rem = rem - 4 end
              if band(rem, 8) ~= 0 and id3 == tid then sub = sub + 8; rem = rem - 8 end
              shade_vis_subset(r, tid, qx, qy, idx0, idx1, idx2, idx3, sub, mats, textures, tex_count, use_aniso, use_normal, tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z)
            end
            if band(rem, 2) ~= 0 then
              local tid, sub = id1, 2; rem = rem - 2
              if band(rem, 4) ~= 0 and id2 == tid then sub = sub + 4; rem = rem - 4 end
              if band(rem, 8) ~= 0 and id3 == tid then sub = sub + 8; rem = rem - 8 end
              shade_vis_subset(r, tid, qx, qy, idx0, idx1, idx2, idx3, sub, mats, textures, tex_count, use_aniso, use_normal, tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z)
            end
            if band(rem, 4) ~= 0 then
              local tid, sub = id2, 4; rem = rem - 4
              if band(rem, 8) ~= 0 and id3 == tid then sub = sub + 8; rem = rem - 8 end
              shade_vis_subset(r, tid, qx, qy, idx0, idx1, idx2, idx3, sub, mats, textures, tex_count, use_aniso, use_normal, tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z)
            end
            if band(rem, 8) ~= 0 then
              shade_vis_subset(r, id3, qx, qy, idx0, idx1, idx2, idx3, 8, mats, textures, tex_count, use_aniso, use_normal, tile_d, tile_r, tile_g, tile_b, cam_x, cam_y, cam_z)
            end
          end
        end
      end
    end
  end

  -- Flush completed L1d-resident tile into full-frame color buffer
  if r.is_mt then
    rb_native.store_color_tile(tile_x0, tile_y0, tw, th, tile_r, tile_g, tile_b)
  else
    local cr = r.color_r
    local cg = r.color_g
    local cb = r.color_b
    for ly = 0, th - 1 do
      local src = ly * tw
      local dst = (tile_y0 + ly) * w + tile_x0
      for lx = 1, tw do
        local si = src + lx
        local di = dst + lx
        cr[di] = tile_r[si]
        cg[di] = tile_g[si]
        cb[di] = tile_b[si]
      end
    end
  end
end

function M.rasterize_tile_mt(r, scene, tile_idx0, pass_flags)
  local ntris = rb_native.geom_load_tile(tile_idx0, r, r.tri_cap)
  if ntris > 0 then
    local bin_tri = r.bin_tri
    local bin_next = r.bin_next
    for i = 1, ntris do
      bin_tri[i] = i
      bin_next[i] = i + 1
    end
    bin_next[ntris] = 0
    r.bin_head[tile_idx0 + 1] = 1
  else
    r.bin_head[tile_idx0 + 1] = 0
  end
  M.rasterize_tile(r, scene, tile_idx0, pass_flags)
end

-- ---------------------------------------------------------------------------
-- Pass 7: 16-row Rolling-Luma FXAA -> Packed RGBA8 -> POSIX SHM
-- ---------------------------------------------------------------------------
local function pack_gamma_rgba(fr, fg, fb)
  local ir = floor(min(max(fr, 0.0), 1.0) * 4095.0) + 1
  local ig = floor(min(max(fg, 0.0), 1.0) * 4095.0) + 1
  local ib = floor(min(max(fb, 0.0), 1.0) * 4095.0) + 1
  return bor(GAMMA_LUT[ir], lshift(GAMMA_LUT[ig], 8), lshift(GAMMA_LUT[ib], 16), 0xff000000)
end

local function fill_luma_row(dst, cr, cg, cb, row_base, w)
  for x = 1, w do
    local i = row_base + x
    dst[x] = 0.299 * cr[i] + 0.587 * cg[i] + 0.114 * cb[i]
  end
end

function M.fxaa_band(r, buf_idx, y0, y1, pass_flags)
  local w = r.width
  local h = r.height
  local enable_fxaa = band(pass_flags, PASS_FXAA) ~= 0
  local out = r.fxaa_out
  local cr, cg, cb
  local y_origin = 0

  if r.is_mt then
    local ly0 = y0 > 0 and (y0 - 1) or 0
    local ly1 = y1 < h and (y1 + 1) or h
    rb_native.load_color_band(ly0, ly1, r.band_r, r.band_g, r.band_b)
    cr, cg, cb = r.band_r, r.band_g, r.band_b
    y_origin = ly0
  else
    cr, cg, cb = r.color_r, r.color_g, r.color_b
  end

  local out_idx = 0
  if not enable_fxaa then
    for y = y0, y1 - 1 do
      local row_base = (y - y_origin) * w
      for x = 1, w do
        local i = row_base + x
        out_idx = out_idx + 1
        out[out_idx] = pack_gamma_rgba(cr[i], cg[i], cb[i])
      end
    end
    rb_native.store_fb_band(buf_idx, y0, y1, out)
    return
  end

  local l_prev = r.luma0
  local l_cur  = r.luma1
  local l_next = r.luma2
  local y_prev = y0 > 0 and (y0 - 1) or 0
  local y_next = (y0 + 1) < h and (y0 + 1) or (h - 1)
  fill_luma_row(l_prev, cr, cg, cb, (y_prev - y_origin) * w, w)
  fill_luma_row(l_cur,  cr, cg, cb, (y0     - y_origin) * w, w)
  fill_luma_row(l_next, cr, cg, cb, (y_next - y_origin) * w, w)

  local max_w = w - 1
  local max_y_local = (y1 < h and (y1 + 1) or h) - y_origin - 1
  local lut = GAMMA_LUT

  for y = y0, y1 - 1 do
    local yl = y - y_origin
    local row_base = yl * w
    local out_row = (y - y0) * w
    if y == 0 or y == h - 1 then
      for x = 1, w do
        local i = row_base + x
        local ir = floor(min(max(cr[i], 0.0), 1.0) * 4095.0) + 1
        local ig = floor(min(max(cg[i], 0.0), 1.0) * 4095.0) + 1
        local ib = floor(min(max(cb[i], 0.0), 1.0) * 4095.0) + 1
        out[out_row + x] = bor(lut[ir], lshift(lut[ig], 8), lshift(lut[ib], 16), 0xff000000)
      end
    else
      out[out_row + 1] = pack_gamma_rgba(cr[row_base + 1], cg[row_base + 1], cb[row_base + 1])

      for x = 2, max_w do
        local i = row_base + x
        local lc = l_cur[x]
        local lnw = l_prev[x - 1]
        local lne = l_prev[x + 1]
        local lsw = l_next[x - 1]
        local lse = l_next[x + 1]

        local l_min = min(lc, min(min(lnw, lne), min(lsw, lse)))
        local l_max = max(lc, max(max(lnw, lne), max(lsw, lse)))
        local fr, fg, fb = cr[i], cg[i], cb[i]

        if (l_max - l_min) > max(0.0312, l_max * 0.125) then
          local dir_x = -((lnw + lne) - (lsw + lse))
          local dir_y = (lnw + lsw) - (lne + lse)
          local reduce = max((lnw + lne + lsw + lse) * 0.03125, 0.0078125)
          local inv_min = 1.0 / (min(abs(dir_x), abs(dir_y)) + reduce)
          dir_x = min(max(dir_x * inv_min, -4.0), 4.0)
          dir_y = min(max(dir_y * inv_min, -4.0), 4.0)

          local sx1 = min(max(floor((x - 1) + dir_x * (-0.16666666666666666) + 0.5), 0), max_w)
          local sy1 = min(max(floor(yl + dir_y * (-0.16666666666666666) + 0.5), 0), max_y_local)
          local sx2 = min(max(floor((x - 1) + dir_x * (0.16666666666666666) + 0.5), 0), max_w)
          local sy2 = min(max(floor(yl + dir_y * (0.16666666666666666) + 0.5), 0), max_y_local)

          local i1 = sy1 * w + sx1 + 1
          local i2 = sy2 * w + sx2 + 1
          local ar = 0.5 * (cr[i1] + cr[i2])
          local ag = 0.5 * (cg[i1] + cg[i2])
          local ab = 0.5 * (cb[i1] + cb[i2])
          local la = 0.299 * ar + 0.587 * ag + 0.114 * ab
          if la >= l_min and la <= l_max then
            fr, fg, fb = ar, ag, ab
          end
        end

        local ir = floor(min(max(fr, 0.0), 1.0) * 4095.0) + 1
        local ig = floor(min(max(fg, 0.0), 1.0) * 4095.0) + 1
        local ib = floor(min(max(fb, 0.0), 1.0) * 4095.0) + 1
        out[out_row + x] = bor(lut[ir], lshift(lut[ig], 8), lshift(lut[ib], 16), 0xff000000)
      end

      out[out_row + w] = pack_gamma_rgba(cr[row_base + w], cg[row_base + w], cb[row_base + w])
    end

    local tmp = l_prev
    l_prev = l_cur
    l_cur = l_next
    l_next = tmp
    local ny = y + 2
    if y < y1 - 1 and ny < h then
      fill_luma_row(l_next, cr, cg, cb, (ny - y_origin) * w, w)
    end
  end

  rb_native.store_fb_band(buf_idx, y0, y1, out)
end

-- ---------------------------------------------------------------------------
-- Single-threaded full-frame entry point
-- ---------------------------------------------------------------------------
function M.render_frame_1t(r, scene, buf_idx, pass_flags, fov, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
  local t0 = rb_native.now_ns()
  local t_clear = t0 -- tile-local clear runs fused inside rasterize_tile

  M.prepare_frame(r, scene, fov, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
  local t_geom = rb_native.now_ns()

  local tc = r.tile_count
  for ti = 0, tc - 1 do
    M.rasterize_tile(r, scene, ti, pass_flags)
  end
  local t_raster = rb_native.now_ns()

  local h = r.height
  for y0 = 0, h - 1, 16 do
    local y1 = y0 + 16; if y1 > h then y1 = h end
    M.fxaa_band(r, buf_idx, y0, y1, pass_flags)
  end
  local t_fxaa = rb_native.now_ns()

  return t_fxaa - t0, t_clear - t0, t_geom - t_clear, t_raster - t_geom, t_fxaa - t_raster
end

return M
