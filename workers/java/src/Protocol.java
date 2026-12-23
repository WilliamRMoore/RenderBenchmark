/*
 * Single-source-of-truth protocol constants mirroring protocol/rb_protocol.h.
 * All multi-byte integers are little-endian.
 */
public final class Protocol {
    private Protocol() {}

    public static final int SHM_MAGIC   = 0x4B4D4252; // "RBMK"
    public static final int SHM_VERSION = 1;
    public static final int ALIGN_BYTES = 64;

    public static final int FLAG_RUN      = 1 << 0;
    public static final int FLAG_HEADLESS = 1 << 1;
    public static final int FLAG_RESET    = 1 << 2;
    public static final int FLAG_QUIT     = 1 << 3;

    public static final int CMD_RENDER = 1;
    public static final int CMD_QUIT   = 2;

    public static final int ACK_DONE  = 1;
    public static final int ACK_ERROR = 2;

    // Debug pass toggles (RbShmHeader.pass_flags)
    public static final int PASS_ANISO     = 1 << 0;
    public static final int PASS_NORMALMAP = 1 << 1;
    public static final int PASS_FXAA      = 1 << 2;
    public static final int PASS_ALPHA     = 1 << 3;
    public static final int PASS_DEFAULT   = PASS_ANISO | PASS_NORMALMAP | PASS_FXAA | PASS_ALPHA;

    // .rbscene binary asset format
    public static final int SCENE_MAGIC   = 0x43534252; // "RBSC"
    public static final int SCENE_VERSION = 1;

    public static final int MAT_ALPHA_CUTOUT = 1 << 0;
    public static final int MAT_DOUBLE_SIDED = 1 << 1;

    public static final int LIGHT_DIRECTIONAL = 0;
    public static final int LIGHT_POINT       = 1;

    public static final int SHM_HEADER_SIZE = 256;
    public static final int CMD_SIZE        = 32;
    public static final int ACK_SIZE        = 64;

    public static final int SCENE_HEADER_SIZE   = 80;
    public static final int SCENE_MATERIAL_SIZE = 32;
    public static final int SCENE_TEXTURE_SIZE  = 32;
    public static final int SCENE_MESH_SIZE     = 152;
    public static final int SCENE_LIGHT_SIZE    = 48;

    // RbShmHeader byte offsets (matches protocol/rb_protocol.h)
    public static final long HDR_MAGIC                   = 0;
    public static final long HDR_VERSION                 = 4;
    public static final long HDR_WIDTH                   = 8;
    public static final long HDR_HEIGHT                  = 12;
    public static final long HDR_STRIDE                  = 16;
    public static final long HDR_ACTIVE_BUFFER           = 20;
    public static final long HDR_FLAGS                   = 24;
    public static final long HDR_PASS_FLAGS              = 28;
    public static final long HDR_FRAME_INDEX             = 32;
    public static final long HDR_FB0_OFFSET              = 40;
    public static final long HDR_FB1_OFFSET              = 48;
    public static final long HDR_TOTAL_SIZE              = 56;
    public static final long HDR_SIM_TIME_SEC            = 64;
    public static final long HDR_FOV_Y_RAD               = 68;
    public static final long HDR_CAM_POS_X               = 72;
    public static final long HDR_CAM_POS_Y               = 76;
    public static final long HDR_CAM_POS_Z               = 80;
    public static final long HDR_CAM_TARGET_X            = 84;
    public static final long HDR_CAM_TARGET_Y            = 88;
    public static final long HDR_CAM_TARGET_Z            = 92;
    public static final long HDR_CAM_UP_X                = 96;
    public static final long HDR_CAM_UP_Y                = 100;
    public static final long HDR_CAM_UP_Z                = 104;
    public static final long HDR_THREADS                 = 108;
    public static final long HDR_WORKER_PID              = 112;
    public static final long HDR_WORKER_RENDER_NS        = 120;
    public static final long HDR_WORKER_ARENA_PEAK_BYTES = 128;

    public static final class FrameParams {
        public float simTimeSec;
        public float fovYRad;
        public float camPosX, camPosY, camPosZ;
        public float camTargetX, camTargetY, camTargetZ;
        public float camUpX, camUpY, camUpZ;
        public int passFlags;
    }

    public static final class RenderStats {
        public long clearNs;
        public long geomNs;
        public long rasterNs;
        public long fxaaNs;
        public long totalNs;
        public long arenaPeakBytes;
        public int trisSubmitted;
        public int trisSurviving;
    }
}
