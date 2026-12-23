-- RenderBenchmark — Pure LuaJIT Worker Main Entry Point (Option 2: zero ffi).
--
-- CLI flags (identical to all other workers):
--   --shm <name>
--   --cmd-fd <fd>
--   --ack-fd <fd>
--   --threads <N>   (0 = auto-detect logical cores, 1 = inline, >=2 = pthread pool)
--   --scene <path>

local rb_native = require("rb_native")
local proto     = require("protocol")
local scene_mod = require("scene")
local renderer  = require("renderer")

local function parse_args(argv)
  local shm_name = nil
  local cmd_fd = -1
  local ack_fd = -1
  local threads = 1
  local scene_path = "assets/test_scene.rbscene"

  local i = 1
  while i <= #argv do
    local a = argv[i]
    if a == "--shm" then
      i = i + 1; shm_name = argv[i]
    elseif a == "--cmd-fd" then
      i = i + 1; cmd_fd = tonumber(argv[i]) or -1
    elseif a == "--ack-fd" then
      i = i + 1; ack_fd = tonumber(argv[i]) or -1
    elseif a == "--threads" then
      i = i + 1; threads = tonumber(argv[i]) or 1
    elseif a == "--scene" then
      i = i + 1; scene_path = argv[i]
    end
    i = i + 1
  end
  return shm_name, cmd_fd, ack_fd, threads, scene_path
end

local function main()
  local shm_name, cmd_fd, ack_fd, threads, scene_path = parse_args(arg)
  if not shm_name or cmd_fd < 0 or ack_fd < 0 then
    io.stderr:write("luajit worker: missing --shm/--cmd-fd/--ack-fd\n")
    os.exit(1)
  end

  if threads == 0 then
    threads = rb_native.num_cpus()
  elseif threads < 1 then
    threads = 1
  end

  local width, height, stride_px = rb_native.shm_open(shm_name)
  local scene = scene_mod.load(scene_path)
  local is_mt = threads > 1
  local r = renderer.new(scene, width, height, stride_px, is_mt, threads)

  local worker_script = os.getenv("RB_LUAJIT_WORKER_SCRIPT") or "workers/luajit/lua/worker_entry.lua"
  rb_native.pool_init(threads, width, height, stride_px, worker_script, scene_path)

  io.write(string.format(
    "LuaJIT worker init: %dx%d (%dx%d tiles), %d thread(s), scene=%s (pure Lua, zero ffi)\n",
    width, height, r.tiles_x, r.tiles_y, threads, scene_path
  ))
  io.flush()

  local CMD_RENDER = proto.RB_CMD_RENDER
  local CMD_QUIT   = proto.RB_CMD_QUIT
  local arena_peak = r.arena_peak_bytes
  local tile_count = r.tile_count

  while true do
    local cmd_type, buf_idx, frame_idx, pass_flags, fov,
          cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz = rb_native.read_cmd(cmd_fd)
    if not cmd_type or cmd_type == CMD_QUIT then
      break
    end
    if cmd_type == CMD_RENDER then
      local total_ns, clear_ns, geom_ns, raster_ns, fxaa_ns
      if not is_mt then
        total_ns, clear_ns, geom_ns, raster_ns, fxaa_ns = renderer.render_frame_1t(
          r, scene, buf_idx, pass_flags, fov, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz
        )
      else
        local t0 = rb_native.now_ns()
        -- 1. Parallel chunked geom_bin (each thread processes 1/N of triangles!)
        rb_native.pool_begin_geom(fov, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
        renderer.prepare_frame_chunk(r, scene, 0, threads, fov, cpx, cpy, cpz, ctx, cty, ctz, cux, cuy, cuz)
        rb_native.pool_wait_done()
        local t_geom = rb_native.now_ns()

        -- 2. Parallel tile rasterization from shared GeomChunks
        rb_native.pool_begin_raster(tile_count, pass_flags)
        while true do
          local ti = rb_native.pool_next_item(1)
          if ti >= tile_count then break end
          renderer.rasterize_tile_mt(r, scene, ti, pass_flags)
        end
        rb_native.pool_wait_done()
        local t_raster = rb_native.now_ns()

        -- 3. Parallel 16-row rolling-luma FXAA straight into SHM
        rb_native.pool_begin_fxaa(buf_idx, height, pass_flags)
        while true do
          local y0 = rb_native.pool_next_item(16)
          if y0 >= height then break end
          local y1 = y0 + 16; if y1 > height then y1 = height end
          renderer.fxaa_band(r, buf_idx, y0, y1, pass_flags)
        end
        rb_native.pool_wait_done()
        local t_fxaa = rb_native.now_ns()

        clear_ns  = 0
        geom_ns   = t_geom - t0
        raster_ns = t_raster - t_geom
        fxaa_ns   = t_fxaa - t_raster
        total_ns  = t_fxaa - t0
      end

      local ok = rb_native.write_ack(
        ack_fd, buf_idx, frame_idx,
        total_ns, clear_ns, geom_ns, raster_ns, fxaa_ns, arena_peak
      )
      if not ok then break end
    end
  end

  rb_native.pool_destroy()
  rb_native.shm_close()
end

main()
