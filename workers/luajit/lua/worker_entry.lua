-- Isolated worker lua_State entry point (spawned by rb_native pthread pool).
-- Strictly pure LuaJIT (zero ffi).

local scene_mod = require("scene")
local renderer  = require("renderer")

local g_scene = nil
local g_renderer = nil

function worker_init(scene_path, width, height, stride_px, _tid, num_threads)
  g_scene = scene_mod.load(scene_path)
  g_renderer = renderer.new(g_scene, width, height, stride_px, true, num_threads)
end

function worker_geom_chunk(tid, num_threads, fov, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
  renderer.prepare_frame_chunk(g_renderer, g_scene, tid, num_threads, fov, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
end

function worker_raster_tile(tile_idx0, pass_flags)
  renderer.rasterize_tile_mt(g_renderer, g_scene, tile_idx0, pass_flags)
end

function worker_fxaa_band(buf_idx, y0, y1, pass_flags)
  renderer.fxaa_band(g_renderer, buf_idx, y0, y1, pass_flags)
end
