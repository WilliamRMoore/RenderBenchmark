-- Pure LuaJIT math helpers mirroring workers/cpp/src/math_simd.h.
-- Column-major 4x4 matrices stored as 1-based flat Lua array (indices 1..16).
-- Right-handed camera, clip-space Z in [0, 1].
-- Zero heap allocations inside frame loop (caller provides output tables).

local sqrt = math.sqrt
local tan  = math.tan
local log  = math.log

local INV_LN2 = 1.4426950408889634074

local M = {}

function M.minf(a, b)
  if a < b then return a else return b end
end

function M.maxf(a, b)
  if a > b then return a else return b end
end

function M.clampf(v, lo, hi)
  if v < lo then return lo elseif v > hi then return hi else return v end
end

function M.saturate(v)
  if v < 0.0 then return 0.0 elseif v > 1.0 then return 1.0 else return v end
end

function M.clampi(v, lo, hi)
  if v < lo then return lo elseif v > hi then return hi else return v end
end

function M.fast_log2(x)
  return log(x) * INV_LN2
end

function M.mat4_mul(out, a, b)
  for c = 0, 3 do
    local c4 = c * 4
    local b0 = b[c4 + 1]
    local b1 = b[c4 + 2]
    local b2 = b[c4 + 3]
    local b3 = b[c4 + 4]
    for r = 1, 4 do
      out[c4 + r] = a[r] * b0 + a[4 + r] * b1 + a[8 + r] * b2 + a[12 + r] * b3
    end
  end
end

function M.mat4_look_at(out, ex, ey, ez, tx, ty, tz, ux, uy, uz)
  local fx = tx - ex
  local fy = ty - ey
  local fz = tz - ez
  local len2 = fx * fx + fy * fy + fz * fz
  if len2 > 1e-12 then
    local inv = 1.0 / sqrt(len2)
    fx = fx * inv; fy = fy * inv; fz = fz * inv
  else
    fx = 0.0; fy = 1.0; fz = 0.0
  end

  local sx = fy * uz - fz * uy
  local sy = fz * ux - fx * uz
  local sz = fx * uy - fy * ux
  len2 = sx * sx + sy * sy + sz * sz
  if len2 > 1e-12 then
    local inv = 1.0 / sqrt(len2)
    sx = sx * inv; sy = sy * inv; sz = sz * inv
  else
    sx = 0.0; sy = 1.0; sz = 0.0
  end

  local rx = sy * fz - sz * fy
  local ry = sz * fx - sx * fz
  local rz = sx * fy - sy * fx

  out[1]  = sx; out[5]  = sy; out[9]  = sz; out[13] = -(sx * ex + sy * ey + sz * ez)
  out[2]  = rx; out[6]  = ry; out[10] = rz; out[14] = -(rx * ex + ry * ey + rz * ez)
  out[3]  = -fx; out[7] = -fy; out[11] = -fz; out[15] = fx * ex + fy * ey + fz * ez
  out[4]  = 0.0; out[8] = 0.0; out[12] = 0.0; out[16] = 1.0
end

function M.mat4_perspective(out, fov_y_rad, aspect, z_near, z_far)
  local f = 1.0 / tan(fov_y_rad * 0.5)
  for i = 1, 16 do out[i] = 0.0 end
  out[1]  = f / aspect
  out[6]  = f
  out[11] = z_far / (z_near - z_far)
  out[12] = -1.0
  out[15] = (z_near * z_far) / (z_near - z_far)
end

return M
