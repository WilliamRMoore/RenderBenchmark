-- Pure LuaJIT scene loader wrapper.
-- Loads .rbscene once at startup into 1-based dense Lua array tables via rb_native.

local rb_native = require("rb_native")

local M = {}

function M.load(path)
  local scene = rb_native.load_scene(path)
  -- Precompute mesh vertex offsets (1-based) and 1-based material/texture indices
  local voff = 0
  for i = 1, scene.mesh_count do
    local mesh = scene.meshes[i]
    mesh.voff = voff
    mesh.mat_idx1 = mesh.material_index + 1
    voff = voff + mesh.vertex_count
  end
  scene.total_verts = voff

  -- Precompute 1-based texture indices on materials (-1 means none -> 0)
  for i = 1, scene.material_count do
    local mat = scene.materials[i]
    mat.albedo_idx1 = mat.albedo_tex >= 0 and (mat.albedo_tex + 1) or 0
    mat.normal_idx1 = mat.normal_tex >= 0 and (mat.normal_tex + 1) or 0
    mat.emissive_idx1 = mat.emissive_tex >= 0 and (mat.emissive_tex + 1) or 0
  end

  -- Precompute bit-shift for power-of-two texture mip rows
  for i = 1, scene.texture_count do
    local tex = scene.textures[i]
    for m = 1, tex.mip_count do
      local mip = tex.mips[m]
      if mip.w_mask ~= 0 and mip.h_mask ~= 0 then
        local sh = 0
        local w = mip.width
        while w > 1 do
          w = w * 0.5
          sh = sh + 1
        end
        mip.w_shift = sh
      else
        mip.w_shift = -1
      end
    end
  end

  return scene
end

return M
