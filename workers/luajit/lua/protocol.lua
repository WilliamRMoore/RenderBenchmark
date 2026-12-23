-- Mirror of protocol/rb_protocol.h (single source of truth).
-- Pure LuaJIT constants (zero ffi).

local M = {
  RB_CMD_RENDER = 1,
  RB_CMD_QUIT   = 2,

  RB_ACK_DONE   = 1,
  RB_ACK_ERROR  = 2,

  RB_PASS_ANISO     = 1,
  RB_PASS_NORMALMAP = 2,
  RB_PASS_FXAA      = 4,
  RB_PASS_ALPHA     = 8,
  RB_PASS_DEFAULT   = 15,

  RB_MAT_ALPHA_CUTOUT = 1,
  RB_MAT_DOUBLE_SIDED = 2,

  RB_LIGHT_DIRECTIONAL = 0,
  RB_LIGHT_POINT       = 1,

  RB_TILE_SIZE = 32,
  Z_NEAR       = 0.1,
  Z_FAR        = 100.0,
}

return M
