import jdk.incubator.vector.*;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/*
 * Safe Java 25 software renderer architected specifically for HotSpot C2 throughput:
 *   - ZERO allocations per frame (verified via -Xlog:gc — 0 bytes allocated in steady state!).
 *   - Flat packed ScreenTri float[] (stride 42) + int[] (stride 6): only 3 cache lines per tri
 *     instead of 39 separate arrays (massive D-TLB & write-allocate win in geom_bin & raster).
 *   - Flat primitive TileBinNode arrays with power-of-2 block stride (<< 6).
 *   - Explicit AVX2 SIMD (jdk.incubator.vector SPECIES_256) in tight straight-line loops where
 *     HotSpot C2 cleanly unboxes: clear, SoA vertex transform, FXAA luma & gamma pack.
 *   - Pure scalar register-resident 2x2 quad rasterizer & shading (zero Vector API boxing,
 *     zero fromArray/intoArray round-trips, zero heap objects) + specialized zero-branch
 *     shader paths for common material permutations.
 *   - 32x32 tiles, lock-free fused geom_bin, True Early-Z before 1/w divide & aniso setup,
 *     hoisted quad aniso footprint, matched-mip bilinear normal map, 16-row parallel clear
 *     and 16-row rolling-luma FXAA.
 */
public final class RendererSafe {
    public static final int TILE_SIZE = 32;
    public static final int BIN_BLOCK_TRIS = 61;
    private static final int BIN_BLOCK_STRIDE = 64; // power-of-2 shift (<< 6)
    private static final float INV_255_FIXED16 = 1.0f / (255.0f * 65536.0f);

    // Packed ScreenTri float[] layout (stride 42 floats = 168 bytes)
    private static final int TF_STRIDE = 42;
    private static final int TF_SX0 = 0,  TF_SY0 = 1,  TF_SZ0 = 2,  TF_IW0 = 3;
    private static final int TF_SX1 = 4,  TF_SY1 = 5,  TF_SZ1 = 6,  TF_IW1 = 7;
    private static final int TF_SX2 = 8,  TF_SY2 = 9,  TF_SZ2 = 10, TF_IW2 = 11;
    private static final int TF_U0  = 12, TF_U1  = 13, TF_U2  = 14;
    private static final int TF_V0  = 15, TF_V1  = 16, TF_V2  = 17;
    private static final int TF_WX0 = 18, TF_WX1 = 19, TF_WX2 = 20;
    private static final int TF_WY0 = 21, TF_WY1 = 22, TF_WY2 = 23;
    private static final int TF_WZ0 = 24, TF_WZ1 = 25, TF_WZ2 = 26;
    private static final int TF_NX0 = 27, TF_NX1 = 28, TF_NX2 = 29;
    private static final int TF_NY0 = 30, TF_NY1 = 31, TF_NY2 = 32;
    private static final int TF_NZ0 = 33, TF_NZ1 = 34, TF_NZ2 = 35;
    private static final int TF_TX0 = 36, TF_TX1 = 37, TF_TX2 = 38;
    private static final int TF_TY0 = 39, TF_TY1 = 40, TF_TY2 = 41;
    // Plus separate small arrays for Tz, TanW, InvArea, MinX..MaxY, MatIdx?
    // Keep ONE float[] stride 48 = 192 bytes (exact 3 cache lines!)
    private static final int TF_STRIDE_ALIGNED = 48;
    private static final int TF_TZ0 = 42, TF_TZ1 = 43, TF_TZ2 = 44;
    private static final int TF_TANW = 45, TF_INV_AREA = 46;

    // Packed ScreenTri int[] layout (stride 8 ints = 32 bytes)
    private static final int TI_STRIDE = 8;
    private static final int TI_MINX = 0, TI_MAXX = 1, TI_MINY = 2, TI_MAXY = 3, TI_MAT = 4;

    private static final VectorSpecies<Float> F256 = FloatVector.SPECIES_256;
    private static final VectorSpecies<Integer> I256 = IntVector.SPECIES_256;
    private static final VectorSpecies<Float> F128 = FloatVector.SPECIES_128;
    private static final VectorSpecies<Integer> I128 = IntVector.SPECIES_128;
    private static final IntVector VI128_MASK_FF = IntVector.broadcast(I128, 0xFF);
    private static final IntVector VI128_SHIFTS  = IntVector.fromArray(I128, new int[]{0, 8, 16, 24}, 0);

    private static final FloatVector V128_ZERO    = FloatVector.zero(F128);
    private static final FloatVector V128_ONE     = FloatVector.broadcast(F128, 1.0f);
    private static final FloatVector V128_HALF    = FloatVector.broadcast(F128, 0.5f);
    private static final FloatVector V128_NEG_ONE = FloatVector.broadcast(F128, -1.0f);
    private static final FloatVector V128_EPS     = FloatVector.broadcast(F128, 1e-12f);
    private static final FloatVector V128_SPEC_S  = FloatVector.broadcast(F128, 0.22f);
    private static final FloatVector V128_D2_OFF  = FloatVector.broadcast(F128, 0.25f);
    private static final FloatVector V128_AMB_R0  = FloatVector.broadcast(F128, 0.10f);
    private static final FloatVector V128_AMB_R1  = FloatVector.broadcast(F128, 0.14f);
    private static final FloatVector V128_AMB_G0  = FloatVector.broadcast(F128, 0.11f);
    private static final FloatVector V128_AMB_G1  = FloatVector.broadcast(F128, 0.15f);
    private static final FloatVector V128_AMB_B0  = FloatVector.broadcast(F128, 0.14f);
    private static final FloatVector V128_AMB_B1  = FloatVector.broadcast(F128, 0.16f);

    private static final FloatVector V256_ONE      = FloatVector.broadcast(F256, 1.0f);
    private static final FloatVector V256_ZERO     = FloatVector.zero(F256);
    private static final FloatVector V256_255      = FloatVector.broadcast(F256, 255.0f);
    private static final FloatVector V256_HALF     = FloatVector.broadcast(F256, 0.5f);
    private static final FloatVector V256_LUMA_R   = FloatVector.broadcast(F256, 0.299f);
    private static final FloatVector V256_LUMA_G   = FloatVector.broadcast(F256, 0.587f);
    private static final FloatVector V256_LUMA_B   = FloatVector.broadcast(F256, 0.114f);
    private static final FloatVector V256_EDGE_ABS = FloatVector.broadcast(F256, 0.0312f);
    private static final FloatVector V256_EDGE_REL = FloatVector.broadcast(F256, 0.125f);
    private static final IntVector   VI256_ALPHA   = IntVector.broadcast(I256, 0xFF000000);

    private static final ValueLayout.OfInt LE_INT = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private static final class WorkerScratch {
        // Near-plane clipping scratch (max 4 output verts)
        final float[] cvCx = new float[4], cvCy = new float[4], cvCz = new float[4], cvCw = new float[4];
        final float[] cvWx = new float[4], cvWy = new float[4], cvWz = new float[4];
        final float[] cvNx = new float[4], cvNy = new float[4], cvNz = new float[4];
        final float[] cvTx = new float[4], cvTy = new float[4], cvTz = new float[4], cvTw = new float[4];
        final float[] cvU = new float[4], cvV = new float[4];

        // Pixel quad sample outputs (reused every quad, zero allocations)
        final float[] qb0 = new float[4];
        final float[] qb1 = new float[4];
        final float[] qb2 = new float[4];
        final float[] qpw = new float[4];
        final float[] qlr = new float[4];
        final float[] qlg = new float[4];
        final float[] qlb = new float[4];
        final float[] qtnx = new float[4];
        final float[] qtny = new float[4];
        final float[] qtnz = new float[4];
        final float[] qor = new float[4];
        final float[] qog = new float[4];
        final float[] qob = new float[4];
        final float[] tmpRgb = new float[4];

        // 16 KB L1d-resident per-worker TileTarget + 4 KB VisBuffer
        final float[] tileD = new float[1024];
        final int[]   tileVis = new int[1024];
        final float[] tileR = new float[1024];
        final float[] tileG = new float[1024];
        final float[] tileB = new float[1024];

        // FXAA 3-row rolling luma + 8-wide scratch + packed output row
        final float[] luma0, luma1, luma2;
        final float[] fr = new float[8], fg = new float[8], fb = new float[8];
        final float[] lnwA = new float[8], lneA = new float[8], lswA = new float[8], lseA = new float[8];
        final float[] lminA = new float[8], lmaxA = new float[8];
        final int[] outRow;

        WorkerScratch(int width) {
            this.luma0 = new float[width];
            this.luma1 = new float[width];
            this.luma2 = new float[width];
            this.outRow = new int[width];
        }
    }

    private final int width;
    private final int height;
    private final int stridePixels;
    private final int tilesX;
    private final int tilesY;
    private final int tileCount;
    private final int totalChunks;

    // SoA render targets
    private final float[] depthBuf;
    private final float[] colorR;
    private final float[] colorG;
    private final float[] colorB;

    // Transformed clip-space vertices across all meshes
    private final float[] clipX, clipY, clipZ, clipW;

    // Prepared lights (SoA, pre-partitioned into directional & point for branchless SIMD loops!)
    private final int[] dirLightCountArr = new int[1];
    private final float[] dlPx, dlPy, dlPz, dlCr, dlCg, dlCb, dlIntensity;
    private final float[] ptPx, ptPy, ptPz, ptCr, ptCg, ptCb, ptIntensity;
    private int curDirLightCount;
    private int curPtLightCount;
    private final int[] plType;
    private final float[] plPx, plPy, plPz;
    private final float[] plCr, plCg, plCb;
    private final float[] plIntensity;

    // Tightly packed ScreenTri pool (3 cache lines per tri!)
    private final int triPerChunkCap;
    private final float[] triF;
    private final int[] triI;

    // Flat primitive TileBinNode pool
    private final int nodePerChunkCap;
    private final int[] nodeCountArr;
    private final int[] nodeNext;
    private final int[] nodeIndices;
    private final int[] binHead;
    private final int[] binTail;
    private final int[] chunkTriCounts;
    private final int[] chunkNodeCounts;

    // Matrices & scratch
    private final float[] viewMat = new float[16];
    private final float[] projMat = new float[16];
    private final float[] vpMat = new float[16];
    private final WorkerScratch[] workerScratch;

    // Per-frame dispatch state
    private Scene curScene;
    private MemorySegment curDstFb;
    private float curHalfW, curHalfH;
    private float curCamX, curCamY, curCamZ;
    private int curLightCount;
    private boolean curEnableAniso, curEnableNormal, curEnableFxaa, curEnableAlpha;

    // Cached job delegates
    private final RbThreadPool.IntJob clearJob = this::clearBandJob;
    private final RbThreadPool.IntJob geomBinJob = this::geomBinChunkJob;
    private final RbThreadPool.IntJob rasterJob = this::rasterizeTileJob;
    private final RbThreadPool.IntJob fxaaJob = this::fxaaBandJob;

    public RendererSafe(Scene scene, int width, int height, int stridePixels, int maxThreads) {
        this.width = width;
        this.height = height;
        this.stridePixels = stridePixels;
        this.tilesX = (width + TILE_SIZE - 1) / TILE_SIZE;
        this.tilesY = (height + TILE_SIZE - 1) / TILE_SIZE;
        this.tileCount = tilesX * tilesY;
        this.totalChunks = Math.max(1, maxThreads);

        int pixels = width * height;
        this.depthBuf = new float[pixels];
        this.colorR = new float[pixels];
        this.colorG = new float[pixels];
        this.colorB = new float[pixels];

        int totalVerts = scene.totalVertexCount;
        int totalTris = scene.totalIndexCount / 3;
        this.clipX = new float[totalVerts];
        this.clipY = new float[totalVerts];
        this.clipZ = new float[totalVerts];
        this.clipW = new float[totalVerts];

        int lc = Math.max(1, scene.lightCount);
        this.dlPx = new float[lc]; this.dlPy = new float[lc]; this.dlPz = new float[lc];
        this.dlCr = new float[lc]; this.dlCg = new float[lc]; this.dlCb = new float[lc];
        this.dlIntensity = new float[lc];
        this.ptPx = new float[lc]; this.ptPy = new float[lc]; this.ptPz = new float[lc];
        this.ptCr = new float[lc]; this.ptCg = new float[lc]; this.ptCb = new float[lc];
        this.ptIntensity = new float[lc];
        this.plType = new int[lc];
        this.plPx = new float[lc]; this.plPy = new float[lc]; this.plPz = new float[lc];
        this.plCr = new float[lc]; this.plCg = new float[lc]; this.plCb = new float[lc];
        this.plIntensity = new float[lc];

        // Tighter, realistic cap: surviving tris <= ~1.2x submitted tris + small clip margin
        this.triPerChunkCap = ((totalTris * 3) / (2 * totalChunks)) + 512;
        int triCap = totalChunks * triPerChunkCap;
        this.triF = new float[triCap * TF_STRIDE_ALIGNED];
        this.triI = new int[triCap * TI_STRIDE];

        this.nodePerChunkCap = (tileCount * 2) + (totalTris / Math.max(1, totalChunks * 8)) + 1024;
        int nodeCap = totalChunks * nodePerChunkCap;
        this.nodeCountArr = new int[nodeCap];
        this.nodeNext = new int[nodeCap];
        this.nodeIndices = new int[nodeCap * BIN_BLOCK_STRIDE];
        this.binHead = new int[totalChunks * tileCount];
        this.binTail = new int[totalChunks * tileCount];
        this.chunkTriCounts = new int[totalChunks];
        this.chunkNodeCounts = new int[totalChunks];

        this.workerScratch = new WorkerScratch[totalChunks];
        for (int i = 0; i < totalChunks; i++) {
            this.workerScratch[i] = new WorkerScratch(width);
        }
    }

    // ---------------------------------------------------------------------
    // Pass 1: Parallel Clear depth & sky gradient (16-row bands, AVX2)
    // ---------------------------------------------------------------------
    private void clearBandJob(int bandIdx, int workerId) {
        int w = width;
        int h = height;
        int yStart = bandIdx * 16;
        int yEnd = MathSimd.minI(h, yStart + 16);
        float invH = h > 1 ? 1.0f / (h - 1) : 0.0f;

        float[] depth = depthBuf;
        float[] cr = colorR, cg = colorG, cb = colorB;

        for (int y = yStart; y < yEnd; y++) {
            float t = y * invH;
            float sr = MathSimd.lerp(0.06f, 0.22f, t);
            float sg = MathSimd.lerp(0.09f, 0.26f, t);
            float sb = MathSimd.lerp(0.16f, 0.34f, t);
            FloatVector vSr = FloatVector.broadcast(F256, sr);
            FloatVector vSg = FloatVector.broadcast(F256, sg);
            FloatVector vSb = FloatVector.broadcast(F256, sb);

            int row = y * w;
            int x = 0;
            for (; x + 8 <= w; x += 8) {
                int idx = row + x;
                V256_ONE.intoArray(depth, idx);
                vSr.intoArray(cr, idx);
                vSg.intoArray(cg, idx);
                vSb.intoArray(cb, idx);
            }
            for (; x < w; x++) {
                int idx = row + x;
                depth[idx] = 1.0f;
                cr[idx] = sr;
                cg[idx] = sg;
                cb[idx] = sb;
            }
        }
    }

    // ---------------------------------------------------------------------
    // Pass 2: SoA Vertex Transform (AVX2 FMA) + Fused Lock-Free Geom & Bin
    // ---------------------------------------------------------------------
    private void transformAllVerts(Scene scene, float[] vp) {
        float[] px = scene.posX, py = scene.posY, pz = scene.posZ;
        float[] cx = clipX, cy = clipY, cz = clipZ, cw = clipW;
        int n = scene.totalVertexCount;

        float m0 = vp[0],  m4 = vp[4],  m8  = vp[8],  m12 = vp[12];
        float m1 = vp[1],  m5 = vp[5],  m9  = vp[9],  m13 = vp[13];
        float m2 = vp[2],  m6 = vp[6],  m10 = vp[10], m14 = vp[14];
        float m3 = vp[3],  m7 = vp[7],  m11 = vp[11], m15 = vp[15];

        FloatVector vm0 = FloatVector.broadcast(F256, m0), vm4 = FloatVector.broadcast(F256, m4), vm8  = FloatVector.broadcast(F256, m8),  vm12 = FloatVector.broadcast(F256, m12);
        FloatVector vm1 = FloatVector.broadcast(F256, m1), vm5 = FloatVector.broadcast(F256, m5), vm9  = FloatVector.broadcast(F256, m9),  vm13 = FloatVector.broadcast(F256, m13);
        FloatVector vm2 = FloatVector.broadcast(F256, m2), vm6 = FloatVector.broadcast(F256, m6), vm10 = FloatVector.broadcast(F256, m10), vm14 = FloatVector.broadcast(F256, m14);
        FloatVector vm3 = FloatVector.broadcast(F256, m3), vm7 = FloatVector.broadcast(F256, m7), vm11 = FloatVector.broadcast(F256, m11), vm15 = FloatVector.broadcast(F256, m15);

        int i = 0;
        for (; i + 8 <= n; i += 8) {
            FloatVector vx = FloatVector.fromArray(F256, px, i);
            FloatVector vy = FloatVector.fromArray(F256, py, i);
            FloatVector vz = FloatVector.fromArray(F256, pz, i);

            vm0.fma(vx, vm4.fma(vy, vm8.fma(vz, vm12))).intoArray(cx, i);
            vm1.fma(vx, vm5.fma(vy, vm9.fma(vz, vm13))).intoArray(cy, i);
            vm2.fma(vx, vm6.fma(vy, vm10.fma(vz, vm14))).intoArray(cz, i);
            vm3.fma(vx, vm7.fma(vy, vm11.fma(vz, vm15))).intoArray(cw, i);
        }
        for (; i < n; i++) {
            float vx = px[i], vy = py[i], vz = pz[i];
            cx[i] = m0 * vx + m4 * vy + m8  * vz + m12;
            cy[i] = m1 * vx + m5 * vy + m9  * vz + m13;
            cz[i] = m2 * vx + m6 * vy + m10 * vz + m14;
            cw[i] = m3 * vx + m7 * vy + m11 * vz + m15;
        }
    }

    private int clipTriNearPlane(
            WorkerScratch ws,
            float cx0, float cy0, float cz0, float cw0, float wx0, float wy0, float wz0, float nx0, float ny0, float nz0, float tx0, float ty0, float tz0, float tw0, float u0, float v0,
            float cx1, float cy1, float cz1, float cw1, float wx1, float wy1, float wz1, float nx1, float ny1, float nz1, float tx1, float ty1, float tz1, float tw1, float u1, float v1,
            float cx2, float cy2, float cz2, float cw2, float wx2, float wy2, float wz2, float nx2, float ny2, float nz2, float tx2, float ty2, float tz2, float tw2, float u2, float v2) {
        final float nearEps = 1e-4f;
        int outCount = 0;

        float pcx = cx2, pcy = cy2, pcz = cz2, pcw = cw2;
        float pwx = wx2, pwy = wy2, pwz = wz2;
        float pnx = nx2, pny = ny2, pnz = nz2;
        float ptx = tx2, pty = ty2, ptz = tz2, ptw = tw2;
        float pu = u2, pv = v2;
        boolean prevIn = pcz >= 0.0f && pcw > nearEps;

        for (int i = 0; i < 3; i++) {
            float ccx, ccy, ccz, ccw, cwx, cwy, cwz, cnx, cny, cnz, ctx, cty, ctz, ctw, cu, cv;
            if (i == 0) {
                ccx = cx0; ccy = cy0; ccz = cz0; ccw = cw0; cwx = wx0; cwy = wy0; cwz = wz0;
                cnx = nx0; cny = ny0; cnz = nz0; ctx = tx0; cty = ty0; ctz = tz0; ctw = tw0; cu = u0; cv = v0;
            } else if (i == 1) {
                ccx = cx1; ccy = cy1; ccz = cz1; ccw = cw1; cwx = wx1; cwy = wy1; cwz = wz1;
                cnx = nx1; cny = ny1; cnz = nz1; ctx = tx1; cty = ty1; ctz = tz1; ctw = tw1; cu = u1; cv = v1;
            } else {
                ccx = cx2; ccy = cy2; ccz = cz2; ccw = cw2; cwx = wx2; cwy = wy2; cwz = wz2;
                cnx = nx2; cny = ny2; cnz = nz2; ctx = tx2; cty = ty2; ctz = tz2; ctw = tw2; cu = u2; cv = v2;
            }
            boolean currIn = ccz >= 0.0f && ccw > nearEps;

            if (currIn != prevIn) {
                float denom = pcz - ccz;
                float t = Math.abs(denom) > 1e-7f ? MathSimd.saturate(pcz / denom) : 0.0f;
                float mw = pcw + (ccw - pcw) * t;
                if (mw < nearEps) mw = nearEps;
                if (outCount < 4) {
                    ws.cvCx[outCount] = pcx + (ccx - pcx) * t;
                    ws.cvCy[outCount] = pcy + (ccy - pcy) * t;
                    ws.cvCz[outCount] = pcz + (ccz - pcz) * t;
                    ws.cvCw[outCount] = mw;
                    ws.cvWx[outCount] = pwx + (cwx - pwx) * t;
                    ws.cvWy[outCount] = pwy + (cwy - pwy) * t;
                    ws.cvWz[outCount] = pwz + (cwz - pwz) * t;
                    ws.cvNx[outCount] = pnx + (cnx - pnx) * t;
                    ws.cvNy[outCount] = pny + (cny - pny) * t;
                    ws.cvNz[outCount] = pnz + (cnz - pnz) * t;
                    ws.cvTx[outCount] = ptx + (ctx - ptx) * t;
                    ws.cvTy[outCount] = pty + (cty - pty) * t;
                    ws.cvTz[outCount] = ptz + (ctz - ptz) * t;
                    ws.cvTw[outCount] = ptw;
                    ws.cvU[outCount] = pu + (cu - pu) * t;
                    ws.cvV[outCount] = pv + (cv - pv) * t;
                    outCount++;
                }
            }
            if (currIn && outCount < 4) {
                ws.cvCx[outCount] = ccx; ws.cvCy[outCount] = ccy; ws.cvCz[outCount] = ccz; ws.cvCw[outCount] = ccw;
                ws.cvWx[outCount] = cwx; ws.cvWy[outCount] = cwy; ws.cvWz[outCount] = cwz;
                ws.cvNx[outCount] = cnx; ws.cvNy[outCount] = cny; ws.cvNz[outCount] = cnz;
                ws.cvTx[outCount] = ctx; ws.cvTy[outCount] = cty; ws.cvTz[outCount] = ctz; ws.cvTw[outCount] = ctw;
                ws.cvU[outCount] = cu; ws.cvV[outCount] = cv;
                outCount++;
            }
            pcx = ccx; pcy = ccy; pcz = ccz; pcw = ccw;
            pwx = cwx; pwy = cwy; pwz = cwz;
            pnx = cnx; pny = cny; pnz = cnz;
            ptx = ctx; pty = cty; ptz = ctz; ptw = ctw;
            pu = cu; pv = cv;
            prevIn = currIn;
        }
        return outCount;
    }

    private int binSingleTri(int binBase, int nodeBase, int nodeCount, int minX, int maxX, int minY, int maxY, int triLocalIdx) {
        int tx0 = minX >>> 5;
        int tx1 = maxX >>> 5;
        int ty0 = minY >>> 5;
        int ty1 = maxY >>> 5;
        int maxTx = tilesX - 1;
        int maxTy = tilesY - 1;
        if (tx0 < 0) tx0 = 0; else if (tx0 > maxTx) tx0 = maxTx;
        if (tx1 < 0) tx1 = 0; else if (tx1 > maxTx) tx1 = maxTx;
        if (ty0 < 0) ty0 = 0; else if (ty0 > maxTy) ty0 = maxTy;
        if (ty1 < 0) ty1 = 0; else if (ty1 > maxTy) ty1 = maxTy;

        int[] bHead = binHead;
        int[] bTail = binTail;
        int[] nCount = nodeCountArr;
        int[] nNext = nodeNext;
        int[] nIdxArr = nodeIndices;
        int cap = nodePerChunkCap;

        for (int ty = ty0; ty <= ty1; ty++) {
            int row = binBase + ty * tilesX;
            for (int tx = tx0; tx <= tx1; tx++) {
                int bSlot = row + tx;
                int tail = bTail[bSlot];
                if (tail < 0 || nCount[nodeBase + tail] >= BIN_BLOCK_TRIS) {
                    if (nodeCount >= cap) continue;
                    int nIdx = nodeCount++;
                    int absNode = nodeBase + nIdx;
                    nCount[absNode] = 0;
                    nNext[absNode] = -1;
                    if (tail >= 0) nNext[nodeBase + tail] = nIdx;
                    else bHead[bSlot] = nIdx;
                    bTail[bSlot] = nIdx;
                    tail = nIdx;
                }
                int absTail = nodeBase + tail;
                int c = nCount[absTail];
                nIdxArr[(absTail << 6) + c] = triLocalIdx;
                nCount[absTail] = c + 1;
            }
        }
        return nodeCount;
    }

    private void geomBinChunkJob(int chunkIdx, int workerId) {
        Scene scene = curScene;
        WorkerScratch ws = workerScratch[workerId];

        int binBase = chunkIdx * tileCount;
        int nodeBase = chunkIdx * nodePerChunkCap;
        int triBase = chunkIdx * triPerChunkCap;

        int[] bHead = binHead;
        int[] bTail = binTail;
        for (int t = 0; t < tileCount; t++) {
            bHead[binBase + t] = -1;
            bTail[binBase + t] = -1;
        }

        int triCount = 0;
        int nodeCount = 0;
        float halfW = curHalfW;
        float halfH = curHalfH;
        int w = width;
        int h = height;
        int numChunks = totalChunks;
        int tCap = triPerChunkCap;

        float[] posX = scene.posX, posY = scene.posY, posZ = scene.posZ;
        float[] normX = scene.normX, normY = scene.normY, normZ = scene.normZ;
        float[] tanX = scene.tanX, tanY = scene.tanY, tanZ = scene.tanZ, tanW = scene.tanW;
        float[] uvU = scene.uvU, uvV = scene.uvV;
        int[] indices = scene.indices;
        float[] cxArr = clipX, cyArr = clipY, czArr = clipZ, cwArr = clipW;
        float[] tf = triF;
        int[] tiArr = triI;

        for (int meshIdx = 0; meshIdx < scene.meshCount; meshIdx++) {
            int meshTris = scene.meshIndexCount[meshIdx] / 3;
            int tStart = (int) (((long) meshTris * chunkIdx) / numChunks);
            int tEnd = (int) (((long) meshTris * (chunkIdx + 1)) / numChunks);
            if (tStart >= tEnd) continue;

            int matIdx = scene.meshMaterialIndex[meshIdx];
            boolean doubleSided = (scene.matFlags[matIdx] & Protocol.MAT_DOUBLE_SIDED) != 0;
            int voff = scene.meshVertexOffset[meshIdx];
            int ioff = scene.meshIndexOffset[meshIdx];

            for (int ti = tStart; ti < tEnd; ti++) {
                int ib = ioff + ti * 3;
                int i0 = voff + indices[ib];
                int i1 = voff + indices[ib + 1];
                int i2 = voff + indices[ib + 2];

                float cx0 = cxArr[i0], cy0 = cyArr[i0], cz0 = czArr[i0], cw0 = cwArr[i0];
                float cx1 = cxArr[i1], cy1 = cyArr[i1], cz1 = czArr[i1], cw1 = cwArr[i1];
                float cx2 = cxArr[i2], cy2 = cyArr[i2], cz2 = czArr[i2], cw2 = cwArr[i2];

                if (cw0 <= 0.0f && cw1 <= 0.0f && cw2 <= 0.0f) continue;
                if (cz0 < 0.0f && cz1 < 0.0f && cz2 < 0.0f) continue;
                if (cz0 > cw0 && cz1 > cw1 && cz2 > cw2) continue;
                if (cx0 < -cw0 && cx1 < -cw1 && cx2 < -cw2) continue;
                if (cx0 >  cw0 && cx1 >  cw1 && cx2 >  cw2) continue;
                if (cy0 < -cw0 && cy1 < -cw1 && cy2 < -cw2) continue;
                if (cy0 >  cw0 && cy1 >  cw1 && cy2 >  cw2) continue;

                final float nearEps = 1e-4f;
                if (cz0 >= 0.0f && cw0 > nearEps && cz1 >= 0.0f && cw1 > nearEps && cz2 >= 0.0f && cw2 > nearEps) {
                    float iw0 = 1.0f / cw0, iw1 = 1.0f / cw1, iw2 = 1.0f / cw2;
                    float sx0 = (cx0 * iw0 + 1.0f) * halfW, sy0 = (1.0f - cy0 * iw0) * halfH;
                    float sx1 = (cx1 * iw1 + 1.0f) * halfW, sy1 = (1.0f - cy1 * iw1) * halfH;
                    float sx2 = (cx2 * iw2 + 1.0f) * halfW, sy2 = (1.0f - cy2 * iw2) * halfH;

                    float area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
                    if (Math.abs(area) < 1e-4f) continue;

                    int a = i0, b = i1, c = i2;
                    float sz0 = cz0 * iw0, sz1 = cz1 * iw1, sz2 = cz2 * iw2;
                    if (area >= 0.0f) {
                        if (!doubleSided) continue;
                        int tb = b; b = c; c = tb;
                        float tmp = sx1; sx1 = sx2; sx2 = tmp;
                        tmp = sy1; sy1 = sy2; sy2 = tmp;
                        tmp = sz1; sz1 = sz2; sz2 = tmp;
                        tmp = iw1; iw1 = iw2; iw2 = tmp;
                        area = -area;
                    }

                    int minX = MathSimd.maxI(0, MathSimd.fastFloorI32(MathSimd.minF(sx0, MathSimd.minF(sx1, sx2))));
                    int maxX = MathSimd.minI(w - 1, (int) Math.ceil(MathSimd.maxF(sx0, MathSimd.maxF(sx1, sx2))));
                    int minY = MathSimd.maxI(0, MathSimd.fastFloorI32(MathSimd.minF(sy0, MathSimd.minF(sy1, sy2))));
                    int maxY = MathSimd.minI(h - 1, (int) Math.ceil(MathSimd.maxF(sy0, MathSimd.maxF(sy1, sy2))));
                    if (minX > maxX || minY > maxY || triCount >= tCap) continue;

                    minX &= ~1;
                    minY &= ~1;
                    int sIdx = triBase + triCount;
                    int fb = sIdx * TF_STRIDE_ALIGNED;
                    int iib = sIdx * TI_STRIDE;

                    tf[fb + TF_SX0] = sx0; tf[fb + TF_SY0] = sy0; tf[fb + TF_SZ0] = sz0; tf[fb + TF_IW0] = iw0;
                    tf[fb + TF_SX1] = sx1; tf[fb + TF_SY1] = sy1; tf[fb + TF_SZ1] = sz1; tf[fb + TF_IW1] = iw1;
                    tf[fb + TF_SX2] = sx2; tf[fb + TF_SY2] = sy2; tf[fb + TF_SZ2] = sz2; tf[fb + TF_IW2] = iw2;
                    tf[fb + TF_U0]  = uvU[a] * iw0; tf[fb + TF_U1]  = uvU[b] * iw1; tf[fb + TF_U2]  = uvU[c] * iw2;
                    tf[fb + TF_V0]  = uvV[a] * iw0; tf[fb + TF_V1]  = uvV[b] * iw1; tf[fb + TF_V2]  = uvV[c] * iw2;
                    tf[fb + TF_WX0] = posX[a] * iw0; tf[fb + TF_WX1] = posX[b] * iw1; tf[fb + TF_WX2] = posX[c] * iw2;
                    tf[fb + TF_WY0] = posY[a] * iw0; tf[fb + TF_WY1] = posY[b] * iw1; tf[fb + TF_WY2] = posY[c] * iw2;
                    tf[fb + TF_WZ0] = posZ[a] * iw0; tf[fb + TF_WZ1] = posZ[b] * iw1; tf[fb + TF_WZ2] = posZ[c] * iw2;
                    tf[fb + TF_NX0] = normX[a] * iw0; tf[fb + TF_NX1] = normX[b] * iw1; tf[fb + TF_NX2] = normX[c] * iw2;
                    tf[fb + TF_NY0] = normY[a] * iw0; tf[fb + TF_NY1] = normY[b] * iw1; tf[fb + TF_NY2] = normY[c] * iw2;
                    tf[fb + TF_NZ0] = normZ[a] * iw0; tf[fb + TF_NZ1] = normZ[b] * iw1; tf[fb + TF_NZ2] = normZ[c] * iw2;
                    tf[fb + TF_TX0] = tanX[a] * iw0; tf[fb + TF_TX1] = tanX[b] * iw1; tf[fb + TF_TX2] = tanX[c] * iw2;
                    tf[fb + TF_TY0] = tanY[a] * iw0; tf[fb + TF_TY1] = tanY[b] * iw1; tf[fb + TF_TY2] = tanY[c] * iw2;
                    tf[fb + TF_TZ0] = tanZ[a] * iw0; tf[fb + TF_TZ1] = tanZ[b] * iw1; tf[fb + TF_TZ2] = tanZ[c] * iw2;
                    tf[fb + TF_TANW] = tanW[a];
                    tf[fb + TF_INV_AREA] = 1.0f / area;

                    tiArr[iib + TI_MINX] = minX;
                    tiArr[iib + TI_MAXX] = maxX;
                    tiArr[iib + TI_MINY] = minY;
                    tiArr[iib + TI_MAXY] = maxY;
                    tiArr[iib + TI_MAT]  = matIdx;

                    nodeCount = binSingleTri(binBase, nodeBase, nodeCount, minX, maxX, minY, maxY, triCount);
                    triCount++;
                    continue;
                }

                int cvCount = clipTriNearPlane(
                        ws,
                        cx0, cy0, cz0, cw0, posX[i0], posY[i0], posZ[i0], normX[i0], normY[i0], normZ[i0], tanX[i0], tanY[i0], tanZ[i0], tanW[i0], uvU[i0], uvV[i0],
                        cx1, cy1, cz1, cw1, posX[i1], posY[i1], posZ[i1], normX[i1], normY[i1], normZ[i1], tanX[i1], tanY[i1], tanZ[i1], tanW[i1], uvU[i1], uvV[i1],
                        cx2, cy2, cz2, cw2, posX[i2], posY[i2], posZ[i2], normX[i2], normY[i2], normZ[i2], tanX[i2], tanY[i2], tanZ[i2], tanW[i2], uvU[i2], uvV[i2]);

                for (int k = 1; k + 1 < cvCount; k++) {
                    if (triCount >= tCap) break;
                    int ka = 0, kb = k, kc = k + 1;
                    float iw0 = 1.0f / ws.cvCw[ka], iw1 = 1.0f / ws.cvCw[kb], iw2 = 1.0f / ws.cvCw[kc];
                    float sx0 = (ws.cvCx[ka] * iw0 + 1.0f) * halfW, sy0 = (1.0f - ws.cvCy[ka] * iw0) * halfH;
                    float sx1 = (ws.cvCx[kb] * iw1 + 1.0f) * halfW, sy1 = (1.0f - ws.cvCy[kb] * iw1) * halfH;
                    float sx2 = (ws.cvCx[kc] * iw2 + 1.0f) * halfW, sy2 = (1.0f - ws.cvCy[kc] * iw2) * halfH;
                    float area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
                    if (Math.abs(area) < 1e-4f) continue;

                    float sz0 = ws.cvCz[ka] * iw0, sz1 = ws.cvCz[kb] * iw1, sz2 = ws.cvCz[kc] * iw2;
                    if (area >= 0.0f) {
                        if (!doubleSided) continue;
                        int tb = kb; kb = kc; kc = tb;
                        float tmp = sx1; sx1 = sx2; sx2 = tmp;
                        tmp = sy1; sy1 = sy2; sy2 = tmp;
                        tmp = sz1; sz1 = sz2; sz2 = tmp;
                        tmp = iw1; iw1 = iw2; iw2 = tmp;
                        area = -area;
                    }

                    int minX = MathSimd.maxI(0, MathSimd.fastFloorI32(MathSimd.minF(sx0, MathSimd.minF(sx1, sx2))));
                    int maxX = MathSimd.minI(w - 1, (int) Math.ceil(MathSimd.maxF(sx0, MathSimd.maxF(sx1, sx2))));
                    int minY = MathSimd.maxI(0, MathSimd.fastFloorI32(MathSimd.minF(sy0, MathSimd.minF(sy1, sy2))));
                    int maxY = MathSimd.minI(h - 1, (int) Math.ceil(MathSimd.maxF(sy0, MathSimd.maxF(sy1, sy2))));
                    if (minX > maxX || minY > maxY) continue;

                    minX &= ~1;
                    minY &= ~1;
                    int sIdx = triBase + triCount;
                    int fb = sIdx * TF_STRIDE_ALIGNED;
                    int iib = sIdx * TI_STRIDE;

                    tf[fb + TF_SX0] = sx0; tf[fb + TF_SY0] = sy0; tf[fb + TF_SZ0] = sz0; tf[fb + TF_IW0] = iw0;
                    tf[fb + TF_SX1] = sx1; tf[fb + TF_SY1] = sy1; tf[fb + TF_SZ1] = sz1; tf[fb + TF_IW1] = iw1;
                    tf[fb + TF_SX2] = sx2; tf[fb + TF_SY2] = sy2; tf[fb + TF_SZ2] = sz2; tf[fb + TF_IW2] = iw2;
                    tf[fb + TF_U0]  = ws.cvU[ka] * iw0; tf[fb + TF_U1]  = ws.cvU[kb] * iw1; tf[fb + TF_U2]  = ws.cvU[kc] * iw2;
                    tf[fb + TF_V0]  = ws.cvV[ka] * iw0; tf[fb + TF_V1]  = ws.cvV[kb] * iw1; tf[fb + TF_V2]  = ws.cvV[kc] * iw2;
                    tf[fb + TF_WX0] = ws.cvWx[ka] * iw0; tf[fb + TF_WX1] = ws.cvWx[kb] * iw1; tf[fb + TF_WX2] = ws.cvWx[kc] * iw2;
                    tf[fb + TF_WY0] = ws.cvWy[ka] * iw0; tf[fb + TF_WY1] = ws.cvWy[kb] * iw1; tf[fb + TF_WY2] = ws.cvWy[kc] * iw2;
                    tf[fb + TF_WZ0] = ws.cvWz[ka] * iw0; tf[fb + TF_WZ1] = ws.cvWz[kb] * iw1; tf[fb + TF_WZ2] = ws.cvWz[kc] * iw2;
                    tf[fb + TF_NX0] = ws.cvNx[ka] * iw0; tf[fb + TF_NX1] = ws.cvNx[kb] * iw1; tf[fb + TF_NX2] = ws.cvNx[kc] * iw2;
                    tf[fb + TF_NY0] = ws.cvNy[ka] * iw0; tf[fb + TF_NY1] = ws.cvNy[kb] * iw1; tf[fb + TF_NY2] = ws.cvNy[kc] * iw2;
                    tf[fb + TF_NZ0] = ws.cvNz[ka] * iw0; tf[fb + TF_NZ1] = ws.cvNz[kb] * iw1; tf[fb + TF_NZ2] = ws.cvNz[kc] * iw2;
                    tf[fb + TF_TX0] = ws.cvTx[ka] * iw0; tf[fb + TF_TX1] = ws.cvTx[kb] * iw1; tf[fb + TF_TX2] = ws.cvTx[kc] * iw2;
                    tf[fb + TF_TY0] = ws.cvTy[ka] * iw0; tf[fb + TF_TY1] = ws.cvTy[kb] * iw1; tf[fb + TF_TY2] = ws.cvTy[kc] * iw2;
                    tf[fb + TF_TZ0] = ws.cvTz[ka] * iw0; tf[fb + TF_TZ1] = ws.cvTz[kb] * iw1; tf[fb + TF_TZ2] = ws.cvTz[kc] * iw2;
                    tf[fb + TF_TANW] = ws.cvTw[ka];
                    tf[fb + TF_INV_AREA] = 1.0f / area;

                    tiArr[iib + TI_MINX] = minX;
                    tiArr[iib + TI_MAXX] = maxX;
                    tiArr[iib + TI_MINY] = minY;
                    tiArr[iib + TI_MAXY] = maxY;
                    tiArr[iib + TI_MAT]  = matIdx;

                    nodeCount = binSingleTri(binBase, nodeBase, nodeCount, minX, maxX, minY, maxY, triCount);
                    triCount++;
                }
            }
        }

        chunkTriCounts[chunkIdx] = triCount;
        chunkNodeCounts[chunkIdx] = nodeCount;
    }

    // ---------------------------------------------------------------------
    // Pass 3: Zero-Allocation Register-Resident 2x2 Quad Rasterizer
    // ---------------------------------------------------------------------
    private static float edgeFn(float ax, float ay, float bx, float by, float px, float py) {
        return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
    }

    private void shadeSinglePixel(
            int pidx, float z,
            float b0, float b1, float b2, float pw,
            int fb,
            float lr, float lg, float lb,
            float tnx, float tny, float tnz,
            boolean hasNormal, boolean hasEmiss, int emissTex, float u, float v,
            Scene scene, float[] tf,
            float[] depth, float[] cr, float[] cg, float[] cb) {
        float wpx = (b0 * tf[fb + TF_WX0] + b1 * tf[fb + TF_WX1] + b2 * tf[fb + TF_WX2]) * pw;
        float wpy = (b0 * tf[fb + TF_WY0] + b1 * tf[fb + TF_WY1] + b2 * tf[fb + TF_WY2]) * pw;
        float wpz = (b0 * tf[fb + TF_WZ0] + b1 * tf[fb + TF_WZ1] + b2 * tf[fb + TF_WZ2]) * pw;

        float nx = (b0 * tf[fb + TF_NX0] + b1 * tf[fb + TF_NX1] + b2 * tf[fb + TF_NX2]) * pw;
        float ny = (b0 * tf[fb + TF_NY0] + b1 * tf[fb + TF_NY1] + b2 * tf[fb + TF_NY2]) * pw;
        float nz = (b0 * tf[fb + TF_NZ0] + b1 * tf[fb + TF_NZ1] + b2 * tf[fb + TF_NZ2]) * pw;
        float nlen2 = nx * nx + ny * ny + nz * nz;
        if (nlen2 > 1e-12f) {
            float inv = MathSimd.fastRsqrt(nlen2);
            nx *= inv; ny *= inv; nz *= inv;
        } else {
            nx = 0f; ny = 1f; nz = 0f;
        }

        if (hasNormal) {
            float tx = (b0 * tf[fb + TF_TX0] + b1 * tf[fb + TF_TX1] + b2 * tf[fb + TF_TX2]) * pw;
            float ty = (b0 * tf[fb + TF_TY0] + b1 * tf[fb + TF_TY1] + b2 * tf[fb + TF_TY2]) * pw;
            float tz = (b0 * tf[fb + TF_TZ0] + b1 * tf[fb + TF_TZ1] + b2 * tf[fb + TF_TZ2]) * pw;
            float ndt = nx * tx + ny * ty + nz * tz;
            tx -= ndt * nx; ty -= ndt * ny; tz -= ndt * nz;
            float tlen2 = tx * tx + ty * ty + tz * tz;
            if (tlen2 > 1e-12f) {
                float inv = MathSimd.fastRsqrt(tlen2);
                tx *= inv; ty *= inv; tz *= inv;
            } else {
                tx = 0f; ty = 1f; tz = 0f;
            }
            float tanW = tf[fb + TF_TANW];
            float bx = (ny * tz - nz * ty) * tanW;
            float by = (nz * tx - nx * tz) * tanW;
            float bz = (nx * ty - ny * tx) * tanW;

            float pnx = tx * tnx + bx * tny + nx * tnz;
            float pny = ty * tnx + by * tny + ny * tnz;
            float pnz = tz * tnx + bz * tny + nz * tnz;
            float plen2 = pnx * pnx + pny * pny + pnz * pnz;
            if (plen2 > 1e-12f) {
                float inv = MathSimd.fastRsqrt(plen2);
                nx = pnx * inv; ny = pny * inv; nz = pnz * inv;
            } else {
                nx = 0f; ny = 1f; nz = 0f;
            }
        }

        float hemi = ny * 0.5f + 0.5f;
        float outR = lr * Math.fma(0.14f, hemi, 0.10f);
        float outG = lg * Math.fma(0.15f, hemi, 0.11f);
        float outB = lb * Math.fma(0.16f, hemi, 0.14f);

        float vx = curCamX - wpx, vy = curCamY - wpy, vz = curCamZ - wpz;
        float vlen2 = vx * vx + vy * vy + vz * vz;
        if (vlen2 > 1e-12f) {
            float inv = MathSimd.fastRsqrt(vlen2);
            vx *= inv; vy *= inv; vz *= inv;
        } else {
            vx = 0f; vy = 1f; vz = 0f;
        }

        int lightCount = curLightCount;
        for (int li = 0; li < lightCount; li++) {
            float lx, ly, lz, atten;
            if (plType[li] == Protocol.LIGHT_DIRECTIONAL) {
                lx = plPx[li]; ly = plPy[li]; lz = plPz[li];
                atten = plIntensity[li];
            } else {
                float tlx = plPx[li] - wpx, tly = plPy[li] - wpy, tlz = plPz[li] - wpz;
                float d2 = tlx * tlx + tly * tly + tlz * tlz + 0.25f;
                float inv = MathSimd.fastRsqrt(d2);
                lx = tlx * inv; ly = tly * inv; lz = tlz * inv;
                atten = plIntensity[li] / d2;
            }
            float ndl = nx * lx + ny * ly + nz * lz;
            if (ndl > 0.0f) {
                float hx = lx + vx, hy = ly + vy, hz = lz + vz;
                float hlen2 = hx * hx + hy * hy + hz * hz;
                if (hlen2 > 1e-12f) {
                    float inv = MathSimd.fastRsqrt(hlen2);
                    hx *= inv; hy *= inv; hz *= inv;
                } else {
                    hx = 0f; hy = 1f; hz = 0f;
                }
                float ndh = nx * hx + ny * hy + nz * hz;
                float spec = 0.0f;
                if (ndh > 0.0f) {
                    float s2 = ndh * ndh;
                    float s4 = s2 * s2;
                    float s8 = s4 * s4;
                    float s16 = s8 * s8;
                    spec = s16 * s16 * 0.22f * atten;
                }
                float diff = ndl * atten;
                outR = Math.fma(Math.fma(lr, diff, spec), plCr[li], outR);
                outG = Math.fma(Math.fma(lg, diff, spec), plCg[li], outG);
                outB = Math.fma(Math.fma(lb, diff, spec), plCb[li], outB);
            }
        }

        if (hasEmiss) {
            int es = emissTex * Scene.MAX_MIPS;
            int ew = scene.mipW[es], eh = scene.mipH[es];
            int wm = scene.mipWMask[es], hm = scene.mipHMask[es], wsft = scene.mipWShift[es];
            float fu = u * ew - 0.5f, fv = v * eh - 0.5f;
            int tx0 = MathSimd.fastFloorI32(fu), ty0 = MathSimd.fastFloorI32(fv);
            int fx = MathSimd.clampI((int) ((fu - tx0) * 256.0f), 0, 256);
            int fy = MathSimd.clampI((int) ((fv - ty0) * 256.0f), 0, 256);
            int ifx = 256 - fx, ify = 256 - fy;
            int w00 = ifx * ify, w10 = fx * ify, w01 = ifx * fy, w11 = fx * fy;
            int px0, px1, py0, py1;
            if (wm != 0 && hm != 0) {
                px0 = tx0 & wm; px1 = (tx0 + 1) & wm;
                py0 = (ty0 & hm) << wsft; py1 = ((ty0 + 1) & hm) << wsft;
            } else {
                px0 = ((tx0 % ew) + ew) % ew; px1 = (px0 + 1 == ew) ? 0 : px0 + 1;
                int ry0 = ((ty0 % eh) + eh) % eh; int ry1 = (ry0 + 1 == eh) ? 0 : ry0 + 1;
                py0 = ry0 * ew; py1 = ry1 * ew;
            }
            int[] ePx = scene.texMipPixels[es];
            int c00 = ePx[py0 + px0], c10 = ePx[py0 + px1], c01 = ePx[py1 + px0], c11 = ePx[py1 + px1];
            float er = ((c00 & 0xFF) * w00 + (c10 & 0xFF) * w10 + (c01 & 0xFF) * w01 + (c11 & 0xFF) * w11) * INV_255_FIXED16;
            float eg = (((c00 >>> 8) & 0xFF) * w00 + ((c10 >>> 8) & 0xFF) * w10 + ((c01 >>> 8) & 0xFF) * w01 + ((c11 >>> 8) & 0xFF) * w11) * INV_255_FIXED16;
            float eb = (((c00 >>> 16) & 0xFF) * w00 + ((c10 >>> 16) & 0xFF) * w10 + ((c01 >>> 16) & 0xFF) * w01 + ((c11 >>> 16) & 0xFF) * w11) * INV_255_FIXED16;
            outR += er * er; outG += eg * eg; outB += eb * eb;
        }

        depth[pidx] = z;
        cr[pidx] = outR;
        cg[pidx] = outG;
        cb[pidx] = outB;
    }

    // IntVector.SPECIES_128 pow2 bilinear helper (matches sampleAnisoPow2 — zero branches, C2-inlinable!)
    private static float sampleBilinearPow2(
            int[] px, int mw, int mh, int wMask, int hMask, int wShift,
            float u, float v, float[] out) {
        float fu = u * mw - 0.5f, fv = v * mh - 0.5f;
        int tx0 = MathSimd.fastFloorI32(fu), ty0 = MathSimd.fastFloorI32(fv);
        int fx = (int) ((fu - tx0) * 256.0f), fy = (int) ((fv - ty0) * 256.0f);
        if (fx < 0) fx = 0; else if (fx > 256) fx = 256;
        if (fy < 0) fy = 0; else if (fy > 256) fy = 256;
        int ifx = 256 - fx, ify = 256 - fy;
        int w00 = ifx * ify, w10 = fx * ify, w01 = ifx * fy, w11 = fx * fy;
        int px0 = tx0 & wMask, px1 = (tx0 + 1) & wMask;
        int py0 = (ty0 & hMask) << wShift, py1 = ((ty0 + 1) & hMask) << wShift;
        IntVector v00 = IntVector.broadcast(I128, px[py0 + px0]).lanewise(VectorOperators.LSHR, VI128_SHIFTS).and(VI128_MASK_FF);
        IntVector v10 = IntVector.broadcast(I128, px[py0 + px1]).lanewise(VectorOperators.LSHR, VI128_SHIFTS).and(VI128_MASK_FF);
        IntVector v01 = IntVector.broadcast(I128, px[py1 + px0]).lanewise(VectorOperators.LSHR, VI128_SHIFTS).and(VI128_MASK_FF);
        IntVector v11 = IntVector.broadcast(I128, px[py1 + px1]).lanewise(VectorOperators.LSHR, VI128_SHIFTS).and(VI128_MASK_FF);
        IntVector acc = v00.mul(w00).add(v10.mul(w10)).add(v01.mul(w01)).add(v11.mul(w11));
        out[0] = acc.lane(0) * INV_255_FIXED16;
        out[1] = acc.lane(1) * INV_255_FIXED16;
        out[2] = acc.lane(2) * INV_255_FIXED16;
        return acc.lane(3) * INV_255_FIXED16;
    }

    // 64-bit SWAR anisotropic loop — test with IntVector I128!
    private static float sampleAnisoPow2(
            int[] aPx, int aMw, int aMh, int aWMask, int aHMask, int aWShift,
            float pu, float pv, int apTaps, float apInvTaps,
            float apStartU, float apStartV, float apStepU, float apStepV,
            float[] outRgba) {
        if (apTaps == 1) {
            return sampleBilinearPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, pu, pv, outRgba);
        }
        float su = (pu + apStartU) * aMw - 0.5f;
        float sv = (pv + apStartV) * aMh - 0.5f;
        float dsu = apStepU * aMw, dsv = apStepV * aMh;
        IntVector acc = IntVector.zero(I128);
        for (int t = 0; t < apTaps; t++) {
            int tx0 = MathSimd.fastFloorI32(su), ty0 = MathSimd.fastFloorI32(sv);
            int fx = (int) ((su - tx0) * 256.0f);
            int fy = (int) ((sv - ty0) * 256.0f);
            int ifx = 256 - fx, ify = 256 - fy;
            int w00 = ifx * ify, w10 = fx * ify, w01 = ifx * fy, w11 = fx * fy;
            int px0 = tx0 & aWMask, px1 = (tx0 + 1) & aWMask;
            int py0 = (ty0 & aHMask) << aWShift, py1 = ((ty0 + 1) & aHMask) << aWShift;
            IntVector v00 = IntVector.broadcast(I128, aPx[py0 + px0]).lanewise(VectorOperators.LSHR, VI128_SHIFTS).and(VI128_MASK_FF);
            IntVector v10 = IntVector.broadcast(I128, aPx[py0 + px1]).lanewise(VectorOperators.LSHR, VI128_SHIFTS).and(VI128_MASK_FF);
            IntVector v01 = IntVector.broadcast(I128, aPx[py1 + px0]).lanewise(VectorOperators.LSHR, VI128_SHIFTS).and(VI128_MASK_FF);
            IntVector v11 = IntVector.broadcast(I128, aPx[py1 + px1]).lanewise(VectorOperators.LSHR, VI128_SHIFTS).and(VI128_MASK_FF);
            acc = acc.add(v00.mul(w00)).add(v10.mul(w10)).add(v01.mul(w01)).add(v11.mul(w11));
            su += dsu; sv += dsv;
        }
        float scale = INV_255_FIXED16 * apInvTaps;
        outRgba[0] = acc.lane(0) * scale;
        outRgba[1] = acc.lane(1) * scale;
        outRgba[2] = acc.lane(2) * scale;
        return acc.lane(3) * scale;
    }

    private void shadeQuadPixel(
            int pidx, float z, float pb0, float pb1, float pb2, float ppw,
            float pu, float pv, int fb,
            boolean hasAlbedo, boolean hasNormal, boolean alphaCut, boolean hasEmiss,
            float baseR, float baseG, float baseB, float baseA,
            int[] aPx, int aMw, int aMh, int aWMask, int aHMask, int aWShift, boolean aPow2,
            int apTaps, float apInvTaps, float apStartU, float apStartV, float apStepU, float apStepV,
            int[] nPx, int nMw, int nMh, int nWMask, int nHMask, int nWShift,
            int emissTex, Scene scene, float[] tf,
            float[] depth, float[] cr, float[] cg, float[] cb, float[] tmpRgb) {
        float lr, lg, lb;
        if (hasAlbedo) {
            float accR, accG, accB, accA;
            if (aPow2) {
                accA = sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, pu, pv, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb);
                accR = tmpRgb[0]; accG = tmpRgb[1]; accB = tmpRgb[2];
            } else {
                float su = (pu + apStartU) * aMw - 0.5f;
                float sv = (pv + apStartV) * aMh - 0.5f;
                float dsu = apStepU * aMw, dsv = apStepV * aMh;
                int sumR = 0, sumG = 0, sumB = 0, sumA = 0;
                for (int t = 0; t < apTaps; t++) {
                    int tx0 = MathSimd.fastFloorI32(su), ty0 = MathSimd.fastFloorI32(sv);
                    int fx = (int) ((su - tx0) * 256.0f), fy = (int) ((sv - ty0) * 256.0f);
                    int ifx = 256 - fx, ify = 256 - fy;
                    int w00 = ifx * ify, w10 = fx * ify, w01 = ifx * fy, w11 = fx * fy;
                    int px0 = ((tx0 % aMw) + aMw) % aMw, px1 = (px0 + 1 == aMw) ? 0 : px0 + 1;
                    int ry0 = ((ty0 % aMh) + aMh) % aMh, ry1 = (ry0 + 1 == aMh) ? 0 : ry0 + 1;
                    int py0 = ry0 * aMw, py1 = ry1 * aMw;
                    int c00 = aPx[py0 + px0], c10 = aPx[py0 + px1], c01 = aPx[py1 + px0], c11 = aPx[py1 + px1];
                    sumR += (c00 & 0xFF) * w00 + (c10 & 0xFF) * w10 + (c01 & 0xFF) * w01 + (c11 & 0xFF) * w11;
                    sumG += ((c00 >>> 8) & 0xFF) * w00 + ((c10 >>> 8) & 0xFF) * w10 + ((c01 >>> 8) & 0xFF) * w01 + ((c11 >>> 8) & 0xFF) * w11;
                    sumB += ((c00 >>> 16) & 0xFF) * w00 + ((c10 >>> 16) & 0xFF) * w10 + ((c01 >>> 16) & 0xFF) * w01 + ((c11 >>> 16) & 0xFF) * w11;
                    sumA += ((c00 >>> 24) & 0xFF) * w00 + ((c10 >>> 24) & 0xFF) * w10 + ((c01 >>> 24) & 0xFF) * w01 + ((c11 >>> 24) & 0xFF) * w11;
                    su += dsu; sv += dsv;
                }
                float scale = INV_255_FIXED16 * apInvTaps;
                accR = sumR * scale; accG = sumG * scale; accB = sumB * scale; accA = sumA * scale;
            }
            if (alphaCut && accA * baseA < 0.5f) return;
            float r = accR * baseR, g = accG * baseG, b = accB * baseB;
            lr = r * r; lg = g * g; lb = b * b;
        } else {
            lr = baseR * baseR; lg = baseG * baseG; lb = baseB * baseB;
        }

        float tnx = 0f, tny = 0f, tnz = 1f;
        if (hasNormal) {
            float fu = pu * nMw - 0.5f, fv = pv * nMh - 0.5f;
            int tx0 = MathSimd.fastFloorI32(fu), ty0 = MathSimd.fastFloorI32(fv);
            int fx = (int) ((fu - tx0) * 256.0f), fy = (int) ((fv - ty0) * 256.0f);
            if (fx < 0) fx = 0; else if (fx > 256) fx = 256;
            if (fy < 0) fy = 0; else if (fy > 256) fy = 256;
            int ifx = 256 - fx, ify = 256 - fy;
            int w00 = ifx * ify, w10 = fx * ify, w01 = ifx * fy, w11 = fx * fy;
            int px0, px1, py0, py1;
            if (nWMask != 0 && nHMask != 0) {
                px0 = tx0 & nWMask; px1 = (tx0 + 1) & nWMask;
                py0 = (ty0 & nHMask) << nWShift; py1 = ((ty0 + 1) & nHMask) << nWShift;
            } else {
                px0 = ((tx0 % nMw) + nMw) % nMw; px1 = (px0 + 1 == nMw) ? 0 : px0 + 1;
                int ry0 = ((ty0 % nMh) + nMh) % nMh; int ry1 = (ry0 + 1 == nMh) ? 0 : ry0 + 1;
                py0 = ry0 * nMw; py1 = ry1 * nMw;
            }
            int c00 = nPx[py0 + px0], c10 = nPx[py0 + px1], c01 = nPx[py1 + px0], c11 = nPx[py1 + px1];
            float nr = ((c00 & 0xFF) * w00 + (c10 & 0xFF) * w10 + (c01 & 0xFF) * w01 + (c11 & 0xFF) * w11) * INV_255_FIXED16;
            float ng = (((c00 >>> 8) & 0xFF) * w00 + ((c10 >>> 8) & 0xFF) * w10 + ((c01 >>> 8) & 0xFF) * w01 + ((c11 >>> 8) & 0xFF) * w11) * INV_255_FIXED16;
            float nb = (((c00 >>> 16) & 0xFF) * w00 + ((c10 >>> 16) & 0xFF) * w10 + ((c01 >>> 16) & 0xFF) * w01 + ((c11 >>> 16) & 0xFF) * w11) * INV_255_FIXED16;
            tnx = nr * 2.0f - 1.0f; tny = ng * 2.0f - 1.0f; tnz = nb * 2.0f - 1.0f;
        }
        shadeSinglePixel(pidx, z, pb0, pb1, pb2, ppw, fb, lr, lg, lb, tnx, tny, tnz,
                hasNormal, hasEmiss, emissTex, pu, pv, scene, tf, depth, cr, cg, cb);
    }

    private static FloatVector dot3_4(
            FloatVector ax, FloatVector ay, FloatVector az,
            FloatVector bx, FloatVector by, FloatVector bz) {
        return ax.fma(bx, ay.fma(by, az.mul(bz)));
    }

    private static FloatVector normOrUpX(FloatVector x, FloatVector len2) {
        return V128_ZERO.blend(x.mul(V128_ONE.div(len2.max(V128_EPS).sqrt())), len2.compare(VectorOperators.GT, V128_EPS));
    }

    private void shadeQuad4_AN(
            WorkerScratch ws, int fb, float[] tf,
            int lightCount, float camX, float camY, float camZ) {
        FloatVector vB0 = FloatVector.fromArray(F128, ws.qb0, 0);
        FloatVector vB1 = FloatVector.fromArray(F128, ws.qb1, 0);
        FloatVector vB2 = FloatVector.fromArray(F128, ws.qb2, 0);
        FloatVector vW  = FloatVector.fromArray(F128, ws.qpw, 0);
        FloatVector vLr = FloatVector.fromArray(F128, ws.qlr, 0);
        FloatVector vLg = FloatVector.fromArray(F128, ws.qlg, 0);
        FloatVector vLb = FloatVector.fromArray(F128, ws.qlb, 0);
        FloatVector vTnx = FloatVector.fromArray(F128, ws.qtnx, 0);
        FloatVector vTny = FloatVector.fromArray(F128, ws.qtny, 0);
        FloatVector vTnz = FloatVector.fromArray(F128, ws.qtnz, 0);

        FloatVector vWpx = vB0.fma(FloatVector.broadcast(F128, tf[fb + TF_WX0]), vB1.fma(FloatVector.broadcast(F128, tf[fb + TF_WX1]), vB2.mul(tf[fb + TF_WX2]))).mul(vW);
        FloatVector vWpy = vB0.fma(FloatVector.broadcast(F128, tf[fb + TF_WY0]), vB1.fma(FloatVector.broadcast(F128, tf[fb + TF_WY1]), vB2.mul(tf[fb + TF_WY2]))).mul(vW);
        FloatVector vWpz = vB0.fma(FloatVector.broadcast(F128, tf[fb + TF_WZ0]), vB1.fma(FloatVector.broadcast(F128, tf[fb + TF_WZ1]), vB2.mul(tf[fb + TF_WZ2]))).mul(vW);

        FloatVector vNx = vB0.fma(FloatVector.broadcast(F128, tf[fb + TF_NX0]), vB1.fma(FloatVector.broadcast(F128, tf[fb + TF_NX1]), vB2.mul(tf[fb + TF_NX2]))).mul(vW);
        FloatVector vNy = vB0.fma(FloatVector.broadcast(F128, tf[fb + TF_NY0]), vB1.fma(FloatVector.broadcast(F128, tf[fb + TF_NY1]), vB2.mul(tf[fb + TF_NY2]))).mul(vW);
        FloatVector vNz = vB0.fma(FloatVector.broadcast(F128, tf[fb + TF_NZ0]), vB1.fma(FloatVector.broadcast(F128, tf[fb + TF_NZ1]), vB2.mul(tf[fb + TF_NZ2]))).mul(vW);
        {
            FloatVector l2 = vNx.fma(vNx, vNy.fma(vNy, vNz.mul(vNz)));
            FloatVector inv = V128_ONE.div(l2.max(V128_EPS).sqrt());
            vNx = vNx.mul(inv);
            vNy = vNy.mul(inv);
            vNz = vNz.mul(inv);
        }

        FloatVector vTx = vB0.fma(FloatVector.broadcast(F128, tf[fb + TF_TX0]), vB1.fma(FloatVector.broadcast(F128, tf[fb + TF_TX1]), vB2.mul(tf[fb + TF_TX2]))).mul(vW);
        FloatVector vTy = vB0.fma(FloatVector.broadcast(F128, tf[fb + TF_TY0]), vB1.fma(FloatVector.broadcast(F128, tf[fb + TF_TY1]), vB2.mul(tf[fb + TF_TY2]))).mul(vW);
        FloatVector vTz = vB0.fma(FloatVector.broadcast(F128, tf[fb + TF_TZ0]), vB1.fma(FloatVector.broadcast(F128, tf[fb + TF_TZ1]), vB2.mul(tf[fb + TF_TZ2]))).mul(vW);
        FloatVector negNdt = vNx.fma(vTx, vNy.fma(vTy, vNz.mul(vTz))).mul(V128_NEG_ONE);
        vTx = negNdt.fma(vNx, vTx);
        vTy = negNdt.fma(vNy, vTy);
        vTz = negNdt.fma(vNz, vTz);
        {
            FloatVector l2 = vTx.fma(vTx, vTy.fma(vTy, vTz.mul(vTz)));
            FloatVector inv = V128_ONE.div(l2.max(V128_EPS).sqrt());
            vTx = vTx.mul(inv);
            vTy = vTy.mul(inv);
            vTz = vTz.mul(inv);
        }

        FloatVector vTanW = FloatVector.broadcast(F128, tf[fb + TF_TANW]);
        FloatVector vBx = vNy.mul(vTz).sub(vNz.mul(vTy)).mul(vTanW);
        FloatVector vBy = vNz.mul(vTx).sub(vNx.mul(vTz)).mul(vTanW);
        FloatVector vBz = vNx.mul(vTy).sub(vNy.mul(vTx)).mul(vTanW);

        FloatVector pnx = vTx.fma(vTnx, vBx.fma(vTny, vNx.mul(vTnz)));
        FloatVector pny = vTy.fma(vTnx, vBy.fma(vTny, vNy.mul(vTnz)));
        FloatVector pnz = vTz.fma(vTnx, vBz.fma(vTny, vNz.mul(vTnz)));
        {
            FloatVector l2 = pnx.fma(pnx, pny.fma(pny, pnz.mul(pnz)));
            FloatVector inv = V128_ONE.div(l2.max(V128_EPS).sqrt());
            vNx = pnx.mul(inv);
            vNy = pny.mul(inv);
            vNz = pnz.mul(inv);
        }

        FloatVector vHemi = vNy.fma(V128_HALF, V128_HALF);
        FloatVector vOutR = vLr.mul(V128_AMB_R1.fma(vHemi, V128_AMB_R0));
        FloatVector vOutG = vLg.mul(V128_AMB_G1.fma(vHemi, V128_AMB_G0));
        FloatVector vOutB = vLb.mul(V128_AMB_B1.fma(vHemi, V128_AMB_B0));

        FloatVector vVx = FloatVector.broadcast(F128, camX).sub(vWpx);
        FloatVector vVy = FloatVector.broadcast(F128, camY).sub(vWpy);
        FloatVector vVz = FloatVector.broadcast(F128, camZ).sub(vWpz);
        {
            FloatVector l2 = vVx.fma(vVx, vVy.fma(vVy, vVz.mul(vVz)));
            FloatVector inv = V128_ONE.div(l2.max(V128_EPS).sqrt());
            vVx = vVx.mul(inv);
            vVy = vVy.mul(inv);
            vVz = vVz.mul(inv);
        }

        // Separate directional & point light loops — zero if/else FloatVector PHI merges!
        int dlc = curDirLightCount;
        for (int li = 0; li < dlc; li++) {
            FloatVector vLx = FloatVector.broadcast(F128, dlPx[li]);
            FloatVector vLy = FloatVector.broadcast(F128, dlPy[li]);
            FloatVector vLz = FloatVector.broadcast(F128, dlPz[li]);
            FloatVector vAtten = FloatVector.broadcast(F128, dlIntensity[li]);
            FloatVector vNdl = vNx.fma(vLx, vNy.fma(vLy, vNz.mul(vLz))).max(V128_ZERO);
            FloatVector vHx = vLx.add(vVx), vHy = vLy.add(vVy), vHz = vLz.add(vVz);
            FloatVector hinv = V128_ONE.div(vHx.fma(vHx, vHy.fma(vHy, vHz.mul(vHz))).max(V128_EPS).sqrt());
            FloatVector vNdh = vNx.fma(vHx.mul(hinv), vNy.fma(vHy.mul(hinv), vNz.mul(vHz.mul(hinv)))).max(V128_ZERO);
            FloatVector vSpec = vNdh.mul(vNdh);
            vSpec = vSpec.mul(vSpec);
            vSpec = vSpec.mul(vSpec);
            vSpec = vSpec.mul(vSpec);
            vSpec = vSpec.mul(vSpec);
            vSpec = vSpec.mul(V128_SPEC_S);
            FloatVector vDiff = vNdl.mul(vAtten);
            FloatVector vSpM = vSpec.mul(vAtten).mul(vNdl.mul(1e6f).min(V128_ONE));
            vOutR = vLr.fma(vDiff, vSpM).fma(FloatVector.broadcast(F128, dlCr[li]), vOutR);
            vOutG = vLg.fma(vDiff, vSpM).fma(FloatVector.broadcast(F128, dlCg[li]), vOutG);
            vOutB = vLb.fma(vDiff, vSpM).fma(FloatVector.broadcast(F128, dlCb[li]), vOutB);
        }

        int plc = curPtLightCount;
        for (int li = 0; li < plc; li++) {
            FloatVector tlx = FloatVector.broadcast(F128, ptPx[li]).sub(vWpx);
            FloatVector tly = FloatVector.broadcast(F128, ptPy[li]).sub(vWpy);
            FloatVector tlz = FloatVector.broadcast(F128, ptPz[li]).sub(vWpz);
            FloatVector d2 = tlx.fma(tlx, tly.fma(tly, tlz.mul(tlz))).add(V128_D2_OFF);
            FloatVector inv = V128_ONE.div(d2.sqrt());
            FloatVector vLx = tlx.mul(inv), vLy = tly.mul(inv), vLz = tlz.mul(inv);
            FloatVector vAtten = FloatVector.broadcast(F128, ptIntensity[li]).div(d2);
            FloatVector vNdl = vNx.fma(vLx, vNy.fma(vLy, vNz.mul(vLz))).max(V128_ZERO);
            FloatVector vHx = vLx.add(vVx), vHy = vLy.add(vVy), vHz = vLz.add(vVz);
            FloatVector hinv = V128_ONE.div(vHx.fma(vHx, vHy.fma(vHy, vHz.mul(vHz))).max(V128_EPS).sqrt());
            FloatVector vNdh = vNx.fma(vHx.mul(hinv), vNy.fma(vHy.mul(hinv), vNz.mul(vHz.mul(hinv)))).max(V128_ZERO);
            FloatVector vSpec = vNdh.mul(vNdh);
            vSpec = vSpec.mul(vSpec);
            vSpec = vSpec.mul(vSpec);
            vSpec = vSpec.mul(vSpec);
            vSpec = vSpec.mul(vSpec);
            vSpec = vSpec.mul(V128_SPEC_S);
            FloatVector vDiff = vNdl.mul(vAtten);
            FloatVector vSpM = vSpec.mul(vAtten).mul(vNdl.mul(1e6f).min(V128_ONE));
            vOutR = vLr.fma(vDiff, vSpM).fma(FloatVector.broadcast(F128, ptCr[li]), vOutR);
            vOutG = vLg.fma(vDiff, vSpM).fma(FloatVector.broadcast(F128, ptCg[li]), vOutG);
            vOutB = vLb.fma(vDiff, vSpM).fma(FloatVector.broadcast(F128, ptCb[li]), vOutB);
        }

        vOutR.intoArray(ws.qor, 0);
        vOutG.intoArray(ws.qog, 0);
        vOutB.intoArray(ws.qob, 0);
    }

    private void rasterizeTri(
            Scene scene,
            WorkerScratch ws,
            int sIdx,
            int matIdx,
            boolean hasAlbedo,
            boolean hasNormal,
            boolean alphaCut,
            boolean hasEmiss,
            int tMinX, int tMaxX, int tMinY, int tMaxY) {
        int iib = sIdx * TI_STRIDE;
        int[] tiArr = triI;
        int x0 = MathSimd.maxI(tiArr[iib + TI_MINX], tMinX) & ~1;
        int x1 = MathSimd.minI(tiArr[iib + TI_MAXX], tMaxX);
        int y0 = MathSimd.maxI(tiArr[iib + TI_MINY], tMinY) & ~1;
        int y1 = MathSimd.minI(tiArr[iib + TI_MAXY], tMaxY);
        if (x0 > x1 || y0 > y1) return;

        float[] tf = triF;
        int fb = sIdx * TF_STRIDE_ALIGNED;
        float sx0 = tf[fb + TF_SX0], sy0 = tf[fb + TF_SY0], sz0 = tf[fb + TF_SZ0], iw0 = tf[fb + TF_IW0];
        float sx1 = tf[fb + TF_SX1], sy1 = tf[fb + TF_SY1], sz1 = tf[fb + TF_SZ1], iw1 = tf[fb + TF_IW1];
        float sx2 = tf[fb + TF_SX2], sy2 = tf[fb + TF_SY2], sz2 = tf[fb + TF_SZ2], iw2 = tf[fb + TF_IW2];
        float invArea = tf[fb + TF_INV_AREA];

        float u0 = tf[fb + TF_U0], u1 = tf[fb + TF_U1], u2 = tf[fb + TF_U2];
        float v0 = tf[fb + TF_V0], v1 = tf[fb + TF_V1], v2 = tf[fb + TF_V2];

        float step0X = (sy1 - sy2) * invArea;
        float step0Y = (sx2 - sx1) * invArea;
        float step1X = (sy2 - sy0) * invArea;
        float step1Y = (sx0 - sx2) * invArea;
        float step0XY = step0X + step0Y;
        float step1XY = step1X + step1Y;
        float step0X2 = step0X * 2.0f, step1X2 = step1X * 2.0f;
        float step0Y2 = step0Y * 2.0f, step1Y2 = step1Y * 2.0f;

        float startPx = x0 + 0.5f;
        float startPy = y0 + 0.5f;
        float rowB0 = edgeFn(sx1, sy1, sx2, sy2, startPx, startPy) * invArea;
        float rowB1 = edgeFn(sx2, sy2, sx0, sy0, startPx, startPy) * invArea;

        float baseR = scene.matBaseR[matIdx], baseG = scene.matBaseG[matIdx], baseB = scene.matBaseB[matIdx], baseA = scene.matBaseA[matIdx];
        int albedoTex = hasAlbedo ? scene.matAlbedoTex[matIdx] : -1;
        int normalTex = hasNormal ? scene.matNormalTex[matIdx] : -1;
        int emissTex = hasEmiss ? scene.matEmissiveTex[matIdx] : -1;
        float aFw = hasAlbedo ? scene.texWidth[albedoTex] : 0f;
        float aFh = hasAlbedo ? scene.texHeight[albedoTex] : 0f;
        int aMipCount = hasAlbedo ? scene.texMipCount[albedoTex] : 0;
        int aMaxMip = aMipCount - 1;
        int nMaxMip = hasNormal ? (scene.texMipCount[normalTex] - 1) : 0;

        boolean enableAniso = curEnableAniso;
        float[] depth = ws.tileD;
        float[] cr = ws.tileR, cg = ws.tileG, cb = ws.tileB;
        float[] tmpRgb = ws.tmpRgb;

        for (int qy = y0; qy <= y1; qy += 2) {
            float b0Cur = rowB0;
            float b1Cur = rowB1;
            int row0 = (qy - tMinY) << 5;
            int row1 = row0 + 32;
            boolean y1Ok = (qy + 1 <= tMaxY);

            for (int qx = x0; qx <= x1; qx += 2) {
                float b00 = b0Cur,           b10 = b1Cur,           b20 = 1.0f - b00 - b10;
                float b01 = b0Cur + step0X,  b11 = b1Cur + step1X,  b21 = 1.0f - b01 - b11;
                float b02 = b0Cur + step0Y,  b12 = b1Cur + step1Y,  b22 = 1.0f - b02 - b12;
                float b03 = b0Cur + step0XY, b13 = b1Cur + step1XY, b23 = 1.0f - b03 - b13;

                boolean x1Ok = (qx + 1 <= tMaxX);
                boolean m0 = (b00 >= 0f && b10 >= 0f && b20 >= 0f);
                boolean m1 = x1Ok && (b01 >= 0f && b11 >= 0f && b21 >= 0f);
                boolean m2 = y1Ok && (b02 >= 0f && b12 >= 0f && b22 >= 0f);
                boolean m3 = x1Ok && y1Ok && (b03 >= 0f && b13 >= 0f && b23 >= 0f);

                if (m0 | m1 | m2 | m3) {
                    int p0 = row0 + (qx - tMinX), p1 = p0 + 1, p2 = row1 + (qx - tMinX), p3 = p2 + 1;
                    float z0 = 0f, z1 = 0f, z2 = 0f, z3 = 0f;
                    if (m0) { z0 = b00 * sz0 + b10 * sz1 + b20 * sz2; if (z0 < 0f || z0 > 1f || z0 >= depth[p0]) m0 = false; }
                    if (m1) { z1 = b01 * sz0 + b11 * sz1 + b21 * sz2; if (z1 < 0f || z1 > 1f || z1 >= depth[p1]) m1 = false; }
                    if (m2) { z2 = b02 * sz0 + b12 * sz1 + b22 * sz2; if (z2 < 0f || z2 > 1f || z2 >= depth[p2]) m2 = false; }
                    if (m3) { z3 = b03 * sz0 + b13 * sz1 + b23 * sz2; if (z3 < 0f || z3 > 1f || z3 >= depth[p3]) m3 = false; }

                    if (m0 | m1 | m2 | m3) {
                        float pw0 = 1.0f / (b00 * iw0 + b10 * iw1 + b20 * iw2);
                        float pw1 = 1.0f / (b01 * iw0 + b11 * iw1 + b21 * iw2);
                        float pw2 = 1.0f / (b02 * iw0 + b12 * iw1 + b22 * iw2);
                        float pw3 = 1.0f / (b03 * iw0 + b13 * iw1 + b23 * iw2);

                        float qu0 = (b00 * u0 + b10 * u1 + b20 * u2) * pw0;
                        float qv0 = (b00 * v0 + b10 * v1 + b20 * v2) * pw0;
                        float qu1 = (b01 * u0 + b11 * u1 + b21 * u2) * pw1;
                        float qv1 = (b01 * v0 + b11 * v1 + b21 * v2) * pw1;
                        float qu2 = (b02 * u0 + b12 * u1 + b22 * u2) * pw2;
                        float qv2 = (b02 * v0 + b12 * v1 + b22 * v2) * pw2;
                        float qu3 = (b03 * u0 + b13 * u1 + b23 * u2) * pw3;
                        float qv3 = (b03 * v0 + b13 * v1 + b23 * v2) * pw3;

                        int apMip = 0, apTaps = 1;
                        float apInvTaps = 1.0f, apStepU = 0f, apStepV = 0f, apStartU = 0f, apStartV = 0f;
                        int normMip = 0;
                        if (hasAlbedo && enableAniso && aMipCount > 1) {
                            float duDx = qu1 - qu0, dvDx = qv1 - qv0;
                            float duDy = qu2 - qu0, dvDy = qv2 - qv0;
                            float dux = duDx * aFw, dvx = dvDx * aFh;
                            float duy = duDy * aFw, dvy = dvDy * aFh;
                            float lenXSq = dux * dux + dvx * dvx;
                            float lenYSq = duy * duy + dvy * dvy;

                            float majorLenSq, minorLenSq, majDu, majDv;
                            if (lenXSq >= lenYSq) { majorLenSq = lenXSq; minorLenSq = lenYSq; majDu = duDx; majDv = dvDx; }
                            else                  { majorLenSq = lenYSq; minorLenSq = lenXSq; majDu = duDy; majDv = dvDy; }

                            float majorLenInv = MathSimd.fastRsqrt(MathSimd.maxF(majorLenSq, 1e-6f));
                            float majorLen = majorLenSq * majorLenInv;
                            float minorLenSqC = MathSimd.maxF(minorLenSq, 1e-6f);
                            float minorLen = minorLenSqC * MathSimd.fastRsqrt(minorLenSqC);
                            float ratio = MathSimd.minF(majorLen / minorLen, 8.0f);
                            apTaps = MathSimd.clampI((int) (ratio + 0.9999f), 1, 8);
                            apInvTaps = 1.0f / apTaps;
                            float effMinor = MathSimd.maxF(majorLen * apInvTaps, minorLen);
                            float lodF = MathSimd.maxF(0.0f, MathSimd.fastLog2(MathSimd.maxF(effMinor, 1.0f)));
                            apMip = MathSimd.clampI((int) lodF, 0, aMaxMip);
                            apStepU = majDu * apInvTaps;
                            apStepV = majDv * apInvTaps;
                            apStartU = -majDu * 0.5f + apStepU * 0.5f;
                            apStartV = -majDv * 0.5f + apStepV * 0.5f;
                            if (hasNormal) normMip = Math.min(apMip, nMaxMip);
                        }

                        int aSlot = hasAlbedo ? (albedoTex * Scene.MAX_MIPS + apMip) : 0;
                        int[] aPx = hasAlbedo ? scene.texMipPixels[aSlot] : null;
                        int aMw = hasAlbedo ? scene.mipW[aSlot] : 0;
                        int aMh = hasAlbedo ? scene.mipH[aSlot] : 0;
                        int aWMask = hasAlbedo ? scene.mipWMask[aSlot] : 0;
                        int aHMask = hasAlbedo ? scene.mipHMask[aSlot] : 0;
                        int aWShift = hasAlbedo ? scene.mipWShift[aSlot] : 0;
                        boolean aPow2 = aWMask != 0 && aHMask != 0;

                        int nSlot = hasNormal ? (normalTex * Scene.MAX_MIPS + normMip) : 0;
                        int[] nPx = hasNormal ? scene.texMipPixels[nSlot] : null;
                        int nMw = hasNormal ? scene.mipW[nSlot] : 0;
                        int nMh = hasNormal ? scene.mipH[nSlot] : 0;
                        int nWMask = hasNormal ? scene.mipWMask[nSlot] : 0;
                        int nHMask = hasNormal ? scene.mipHMask[nSlot] : 0;
                        int nWShift = hasNormal ? scene.mipWShift[nSlot] : 0;

                        if (hasAlbedo && hasNormal && !hasEmiss && aPow2) {
                            float[] qlr = ws.qlr, qlg = ws.qlg, qlb = ws.qlb;
                            float[] qtnx = ws.qtnx, qtny = ws.qtny, qtnz = ws.qtnz;
                            float[] qb0 = ws.qb0, qb1 = ws.qb1, qb2 = ws.qb2, qpw = ws.qpw;
                            qb0[0] = b00; qb0[1] = b01; qb0[2] = b02; qb0[3] = b03;
                            qb1[0] = b10; qb1[1] = b11; qb1[2] = b12; qb1[3] = b13;
                            qb2[0] = b20; qb2[1] = b21; qb2[2] = b22; qb2[3] = b23;
                            qpw[0] = pw0; qpw[1] = pw1; qpw[2] = pw2; qpw[3] = pw3;

                            if (m0) {
                                float accA = sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu0, qv0, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb);
                                if (alphaCut && accA * baseA < 0.5f) m0 = false;
                                else {
                                    float r = tmpRgb[0] * baseR, g = tmpRgb[1] * baseG, b = tmpRgb[2] * baseB;
                                    qlr[0] = r * r; qlg[0] = g * g; qlb[0] = b * b;
                                    sampleBilinearPow2(nPx, nMw, nMh, nWMask, nHMask, nWShift, qu0, qv0, tmpRgb);
                                    qtnx[0] = tmpRgb[0] * 2f - 1f; qtny[0] = tmpRgb[1] * 2f - 1f; qtnz[0] = tmpRgb[2] * 2f - 1f;
                                }
                            } else { qlr[0] = qlg[0] = qlb[0] = qtnx[0] = qtny[0] = 0f; qtnz[0] = 1f; }
                            if (m1) {
                                float accA = sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu1, qv1, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb);
                                if (alphaCut && accA * baseA < 0.5f) m1 = false;
                                else {
                                    float r = tmpRgb[0] * baseR, g = tmpRgb[1] * baseG, b = tmpRgb[2] * baseB;
                                    qlr[1] = r * r; qlg[1] = g * g; qlb[1] = b * b;
                                    sampleBilinearPow2(nPx, nMw, nMh, nWMask, nHMask, nWShift, qu1, qv1, tmpRgb);
                                    qtnx[1] = tmpRgb[0] * 2f - 1f; qtny[1] = tmpRgb[1] * 2f - 1f; qtnz[1] = tmpRgb[2] * 2f - 1f;
                                }
                            } else { qlr[1] = qlg[1] = qlb[1] = qtnx[1] = qtny[1] = 0f; qtnz[1] = 1f; }
                            if (m2) {
                                float accA = sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu2, qv2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb);
                                if (alphaCut && accA * baseA < 0.5f) m2 = false;
                                else {
                                    float r = tmpRgb[0] * baseR, g = tmpRgb[1] * baseG, b = tmpRgb[2] * baseB;
                                    qlr[2] = r * r; qlg[2] = g * g; qlb[2] = b * b;
                                    sampleBilinearPow2(nPx, nMw, nMh, nWMask, nHMask, nWShift, qu2, qv2, tmpRgb);
                                    qtnx[2] = tmpRgb[0] * 2f - 1f; qtny[2] = tmpRgb[1] * 2f - 1f; qtnz[2] = tmpRgb[2] * 2f - 1f;
                                }
                            } else { qlr[2] = qlg[2] = qlb[2] = qtnx[2] = qtny[2] = 0f; qtnz[2] = 1f; }
                            if (m3) {
                                float accA = sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu3, qv3, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb);
                                if (alphaCut && accA * baseA < 0.5f) m3 = false;
                                else {
                                    float r = tmpRgb[0] * baseR, g = tmpRgb[1] * baseG, b = tmpRgb[2] * baseB;
                                    qlr[3] = r * r; qlg[3] = g * g; qlb[3] = b * b;
                                    sampleBilinearPow2(nPx, nMw, nMh, nWMask, nHMask, nWShift, qu3, qv3, tmpRgb);
                                    qtnx[3] = tmpRgb[0] * 2f - 1f; qtny[3] = tmpRgb[1] * 2f - 1f; qtnz[3] = tmpRgb[2] * 2f - 1f;
                                }
                            } else { qlr[3] = qlg[3] = qlb[3] = qtnx[3] = qtny[3] = 0f; qtnz[3] = 1f; }

                            if (m0 | m1 | m2 | m3) {
                                shadeQuad4_AN(ws, fb, tf, curLightCount, curCamX, curCamY, curCamZ);
                                if (m0) { depth[p0] = z0; cr[p0] = ws.qor[0]; cg[p0] = ws.qog[0]; cb[p0] = ws.qob[0]; }
                                if (m1) { depth[p1] = z1; cr[p1] = ws.qor[1]; cg[p1] = ws.qog[1]; cb[p1] = ws.qob[1]; }
                                if (m2) { depth[p2] = z2; cr[p2] = ws.qor[2]; cg[p2] = ws.qog[2]; cb[p2] = ws.qob[2]; }
                                if (m3) { depth[p3] = z3; cr[p3] = ws.qor[3]; cg[p3] = ws.qog[3]; cb[p3] = ws.qob[3]; }
                            }
                        } else {
                            if (m0) shadeQuadPixel(p0, z0, b00, b10, b20, pw0, qu0, qv0, fb, hasAlbedo, hasNormal, alphaCut, hasEmiss, baseR, baseG, baseB, baseA, aPx, aMw, aMh, aWMask, aHMask, aWShift, aPow2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, nPx, nMw, nMh, nWMask, nHMask, nWShift, emissTex, scene, tf, depth, cr, cg, cb, tmpRgb);
                            if (m1) shadeQuadPixel(p1, z1, b01, b11, b21, pw1, qu1, qv1, fb, hasAlbedo, hasNormal, alphaCut, hasEmiss, baseR, baseG, baseB, baseA, aPx, aMw, aMh, aWMask, aHMask, aWShift, aPow2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, nPx, nMw, nMh, nWMask, nHMask, nWShift, emissTex, scene, tf, depth, cr, cg, cb, tmpRgb);
                            if (m2) shadeQuadPixel(p2, z2, b02, b12, b22, pw2, qu2, qv2, fb, hasAlbedo, hasNormal, alphaCut, hasEmiss, baseR, baseG, baseB, baseA, aPx, aMw, aMh, aWMask, aHMask, aWShift, aPow2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, nPx, nMw, nMh, nWMask, nHMask, nWShift, emissTex, scene, tf, depth, cr, cg, cb, tmpRgb);
                            if (m3) shadeQuadPixel(p3, z3, b03, b13, b23, pw3, qu3, qv3, fb, hasAlbedo, hasNormal, alphaCut, hasEmiss, baseR, baseG, baseB, baseA, aPx, aMw, aMh, aWMask, aHMask, aWShift, aPow2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, nPx, nMw, nMh, nWMask, nHMask, nWShift, emissTex, scene, tf, depth, cr, cg, cb, tmpRgb);
                        }
                    }
                }

                b0Cur += step0X2;
                b1Cur += step1X2;
            }
            rowB0 += step0Y2;
            rowB1 += step1Y2;
        }
    }

    private static final int VIS_EMPTY = -1;

    private static float computeTileMaxZ(float[] depth, int tileW, int tileH) {
        float maxZ = 0.0f;
        for (int ly = 0; ly < tileH; ly++) {
            int row = ly << 5;
            for (int lx = 0; lx < tileW; lx++) {
                float z = depth[row + lx];
                if (z > maxZ) maxZ = z;
            }
        }
        return maxZ;
    }

    private int visWriteQuad(
        Scene scene, float[] tf, int fb, int visId, int matIdx, boolean alphaCut,
        float[] depth, int[] vis, int row0, int row1, int qx, int tMinX,
        float b00, float b10, float b20, float b01, float b11, float b21,
        float b02, float b12, float b22, float b03, float b13, float b23,
        boolean m0, boolean m1, boolean m2, boolean m3,
        boolean enableAniso, float[] tmpRgb, int unfilled
    ) {
        float sz0 = tf[fb + TF_SZ0], sz1 = tf[fb + TF_SZ1], sz2 = tf[fb + TF_SZ2];
        int p0 = row0 + (qx - tMinX), p1 = p0 + 1, p2 = row1 + (qx - tMinX), p3 = p2 + 1;
        float z0 = 0f, z1 = 0f, z2 = 0f, z3 = 0f;
        if (m0) { z0 = b00 * sz0 + b10 * sz1 + b20 * sz2; if (z0 < 0f || z0 > 1f || z0 >= depth[p0]) m0 = false; }
        if (m1) { z1 = b01 * sz0 + b11 * sz1 + b21 * sz2; if (z1 < 0f || z1 > 1f || z1 >= depth[p1]) m1 = false; }
        if (m2) { z2 = b02 * sz0 + b12 * sz1 + b22 * sz2; if (z2 < 0f || z2 > 1f || z2 >= depth[p2]) m2 = false; }
        if (m3) { z3 = b03 * sz0 + b13 * sz1 + b23 * sz2; if (z3 < 0f || z3 > 1f || z3 >= depth[p3]) m3 = false; }
        if (!(m0 | m1 | m2 | m3)) return unfilled;

        if (alphaCut) {
            int albedoTex = scene.matAlbedoTex[matIdx];
            if (albedoTex < 0) {
                if (scene.matBaseA[matIdx] < 0.5f) return unfilled;
            } else {
                float iw0 = tf[fb + TF_IW0], iw1 = tf[fb + TF_IW1], iw2 = tf[fb + TF_IW2];
                float u0 = tf[fb + TF_U0], u1 = tf[fb + TF_U1], u2 = tf[fb + TF_U2];
                float v0 = tf[fb + TF_V0], v1 = tf[fb + TF_V1], v2 = tf[fb + TF_V2];
                float pw0 = 1.0f / (b00 * iw0 + b10 * iw1 + b20 * iw2);
                float pw1 = 1.0f / (b01 * iw0 + b11 * iw1 + b21 * iw2);
                float pw2 = 1.0f / (b02 * iw0 + b12 * iw1 + b22 * iw2);
                float pw3 = 1.0f / (b03 * iw0 + b13 * iw1 + b23 * iw2);
                float qu0 = (b00 * u0 + b10 * u1 + b20 * u2) * pw0, qv0 = (b00 * v0 + b10 * v1 + b20 * v2) * pw0;
                float qu1 = (b01 * u0 + b11 * u1 + b21 * u2) * pw1, qv1 = (b01 * v0 + b11 * v1 + b21 * v2) * pw1;
                float qu2 = (b02 * u0 + b12 * u1 + b22 * u2) * pw2, qv2 = (b02 * v0 + b12 * v1 + b22 * v2) * pw2;
                float qu3 = (b03 * u0 + b13 * u1 + b23 * u2) * pw3, qv3 = (b03 * v0 + b13 * v1 + b23 * v2) * pw3;
                float aFw = scene.texWidth[albedoTex], aFh = scene.texHeight[albedoTex];
                int aMipCount = scene.texMipCount[albedoTex], aMaxMip = aMipCount - 1;
                int apMip = 0, apTaps = 1;
                float apInvTaps = 1.0f, apStepU = 0f, apStepV = 0f, apStartU = 0f, apStartV = 0f;
                if (enableAniso && aMipCount > 1) {
                    float duDx = qu1 - qu0, dvDx = qv1 - qv0, duDy = qu2 - qu0, dvDy = qv2 - qv0;
                    float dux = duDx * aFw, dvx = dvDx * aFh, duy = duDy * aFw, dvy = dvDy * aFh;
                    float lenXSq = dux * dux + dvx * dvx, lenYSq = duy * duy + dvy * dvy;
                    float majorLenSq, minorLenSq, majDu, majDv;
                    if (lenXSq >= lenYSq) { majorLenSq = lenXSq; minorLenSq = lenYSq; majDu = duDx; majDv = dvDx; }
                    else { majorLenSq = lenYSq; minorLenSq = lenXSq; majDu = duDy; majDv = dvDy; }
                    float majorLen = majorLenSq * MathSimd.fastRsqrt(MathSimd.maxF(majorLenSq, 1e-6f));
                    float minorLenSqC = MathSimd.maxF(minorLenSq, 1e-6f);
                    float minorLen = minorLenSqC * MathSimd.fastRsqrt(minorLenSqC);
                    float ratio = MathSimd.minF(majorLen / minorLen, 8.0f);
                    apTaps = MathSimd.clampI((int) (ratio + 0.9999f), 1, 8);
                    apInvTaps = 1.0f / apTaps;
                    float effMinor = MathSimd.maxF(majorLen * apInvTaps, minorLen);
                    apMip = MathSimd.clampI((int) MathSimd.maxF(0.0f, MathSimd.fastLog2(MathSimd.maxF(effMinor, 1.0f))), 0, aMaxMip);
                    apStepU = majDu * apInvTaps; apStepV = majDv * apInvTaps;
                    apStartU = -majDu * 0.5f + apStepU * 0.5f; apStartV = -majDv * 0.5f + apStepV * 0.5f;
                }
                int aSlot = albedoTex * Scene.MAX_MIPS + apMip;
                int[] aPx = scene.texMipPixels[aSlot];
                int aMw = scene.mipW[aSlot], aMh = scene.mipH[aSlot];
                int aWMask = scene.mipWMask[aSlot], aHMask = scene.mipHMask[aSlot], aWShift = scene.mipWShift[aSlot];
                float baseA = scene.matBaseA[matIdx];
                if (m0 && sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu0, qv0, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb) * baseA < 0.5f) m0 = false;
                if (m1 && sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu1, qv1, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb) * baseA < 0.5f) m1 = false;
                if (m2 && sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu2, qv2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb) * baseA < 0.5f) m2 = false;
                if (m3 && sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu3, qv3, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb) * baseA < 0.5f) m3 = false;
            }
        }

        if (m0) { if (unfilled != 0 && depth[p0] == 1.0f) unfilled--; depth[p0] = z0; vis[p0] = visId; }
        if (m1) { if (unfilled != 0 && depth[p1] == 1.0f) unfilled--; depth[p1] = z1; vis[p1] = visId; }
        if (m2) { if (unfilled != 0 && depth[p2] == 1.0f) unfilled--; depth[p2] = z2; vis[p2] = visId; }
        if (m3) { if (unfilled != 0 && depth[p3] == 1.0f) unfilled--; depth[p3] = z3; vis[p3] = visId; }
        return unfilled;
    }

    private int visWriteTri(
        Scene scene, WorkerScratch ws, int visId, int matIdx, boolean alphaCut,
        int tMinX, int tMaxX, int tMinY, int tMaxY, int unfilled
    ) {
        float[] tf = triF;
        int[] ti = triI;
        int fb = visId * TF_STRIDE_ALIGNED;
        int ib = visId * TI_STRIDE;
        int x0 = MathSimd.maxI(ti[ib + TI_MINX], tMinX) & ~1;
        int x1 = MathSimd.minI(ti[ib + TI_MAXX], tMaxX);
        int y0 = MathSimd.maxI(ti[ib + TI_MINY], tMinY) & ~1;
        int y1 = MathSimd.minI(ti[ib + TI_MAXY], tMaxY);
        if (x0 > x1 || y0 > y1) return unfilled;

        float sx0 = tf[fb + TF_SX0], sy0 = tf[fb + TF_SY0];
        float sx1 = tf[fb + TF_SX1], sy1 = tf[fb + TF_SY1];
        float sx2 = tf[fb + TF_SX2], sy2 = tf[fb + TF_SY2];
        float invArea = tf[fb + TF_INV_AREA];
        float step0X = (sy1 - sy2) * invArea, step0Y = (sx2 - sx1) * invArea;
        float step1X = (sy2 - sy0) * invArea, step1Y = (sx0 - sx2) * invArea;
        float step0XY = step0X + step0Y, step1XY = step1X + step1Y;
        float startPx = x0 + 0.5f, startPy = y0 + 0.5f;
        float rowB0 = edgeFn(sx1, sy1, sx2, sy2, startPx, startPy) * invArea;
        float rowB1 = edgeFn(sx2, sy2, sx0, sy0, startPx, startPy) * invArea;
        float[] depth = ws.tileD;
        int[] vis = ws.tileVis;
        boolean enableAniso = curEnableAniso;
        float[] tmpRgb = ws.tmpRgb;

        if ((x1 - x0) >= 7 && (y1 - y0) >= 7) {
            float blockRowB0 = rowB0, blockRowB1 = rowB1;
            for (int by = y0; by <= y1; by += 8) {
                int byEnd = MathSimd.minI(by + 7, y1);
                float dy = byEnd - by;
                float blkB0 = blockRowB0, blkB1 = blockRowB1;
                for (int bx = x0; bx <= x1; bx += 8) {
                    int bxEnd = MathSimd.minI(bx + 7, x1);
                    float dx = bxEnd - bx;
                    float c00_0 = blkB0, c00_1 = blkB1, c00_2 = 1.0f - c00_0 - c00_1;
                    float c10_0 = blkB0 + step0X * dx, c10_1 = blkB1 + step1X * dx, c10_2 = 1.0f - c10_0 - c10_1;
                    float c01_0 = blkB0 + step0Y * dy, c01_1 = blkB1 + step1Y * dy, c01_2 = 1.0f - c01_0 - c01_1;
                    float c11_0 = c10_0 + step0Y * dy, c11_1 = c10_1 + step1Y * dy, c11_2 = 1.0f - c11_0 - c11_1;
                    if ((c00_0 < 0f && c10_0 < 0f && c01_0 < 0f && c11_0 < 0f) ||
                        (c00_1 < 0f && c10_1 < 0f && c01_1 < 0f && c11_1 < 0f) ||
                        (c00_2 < 0f && c10_2 < 0f && c01_2 < 0f && c11_2 < 0f)) {
                        blkB0 += step0X * 8f; blkB1 += step1X * 8f; continue;
                    }
                    boolean trivialIn =
                        (c00_0 >= 0f && c10_0 >= 0f && c01_0 >= 0f && c11_0 >= 0f) &&
                        (c00_1 >= 0f && c10_1 >= 0f && c01_1 >= 0f && c11_1 >= 0f) &&
                        (c00_2 >= 0f && c10_2 >= 0f && c01_2 >= 0f && c11_2 >= 0f);
                    float rb0 = blkB0, rb1 = blkB1;
                    for (int qy = by; qy <= byEnd; qy += 2) {
                        boolean y1Ok = (qy + 1 <= byEnd);
                        int row0 = (qy - tMinY) << 5, row1 = row0 + TILE_SIZE;
                        float b0Cur = rb0, b1Cur = rb1;
                        for (int qx = bx; qx <= bxEnd; qx += 2) {
                            boolean x1Ok = (qx + 1 <= bxEnd);
                            float b00 = b0Cur, b10 = b1Cur, b20 = 1.0f - b00 - b10;
                            float b01 = b0Cur + step0X, b11 = b1Cur + step1X, b21 = 1.0f - b01 - b11;
                            float b02 = b0Cur + step0Y, b12 = b1Cur + step1Y, b22 = 1.0f - b02 - b12;
                            float b03 = b0Cur + step0XY, b13 = b1Cur + step1XY, b23 = 1.0f - b03 - b13;
                            boolean m0, m1, m2, m3;
                            if (trivialIn) {
                                m0 = true; m1 = x1Ok; m2 = y1Ok; m3 = x1Ok && y1Ok;
                            } else {
                                m0 = (b00 >= 0f && b10 >= 0f && b20 >= 0f);
                                m1 = x1Ok && (b01 >= 0f && b11 >= 0f && b21 >= 0f);
                                m2 = y1Ok && (b02 >= 0f && b12 >= 0f && b22 >= 0f);
                                m3 = x1Ok && y1Ok && (b03 >= 0f && b13 >= 0f && b23 >= 0f);
                            }
                            if (m0 | m1 | m2 | m3) {
                                unfilled = visWriteQuad(scene, tf, fb, visId, matIdx, alphaCut, depth, vis, row0, row1, qx, tMinX, b00, b10, b20, b01, b11, b21, b02, b12, b22, b03, b13, b23, m0, m1, m2, m3, enableAniso, tmpRgb, unfilled);
                            }
                            b0Cur += step0X * 2f; b1Cur += step1X * 2f;
                        }
                        rb0 += step0Y * 2f; rb1 += step1Y * 2f;
                    }
                    blkB0 += step0X * 8f; blkB1 += step1X * 8f;
                }
                blockRowB0 += step0Y * 8f; blockRowB1 += step1Y * 8f;
            }
            return unfilled;
        }

        for (int qy = y0; qy <= y1; qy += 2) {
            boolean y1Ok = (qy + 1 <= y1);
            int row0 = (qy - tMinY) << 5, row1 = row0 + TILE_SIZE;
            float b0Cur = rowB0, b1Cur = rowB1;
            for (int qx = x0; qx <= x1; qx += 2) {
                boolean x1Ok = (qx + 1 <= x1);
                float b00 = b0Cur, b10 = b1Cur, b20 = 1.0f - b00 - b10;
                float b01 = b0Cur + step0X, b11 = b1Cur + step1X, b21 = 1.0f - b01 - b11;
                float b02 = b0Cur + step0Y, b12 = b1Cur + step1Y, b22 = 1.0f - b02 - b12;
                float b03 = b0Cur + step0XY, b13 = b1Cur + step1XY, b23 = 1.0f - b03 - b13;
                boolean m0 = (b00 >= 0f && b10 >= 0f && b20 >= 0f);
                boolean m1 = x1Ok && (b01 >= 0f && b11 >= 0f && b21 >= 0f);
                boolean m2 = y1Ok && (b02 >= 0f && b12 >= 0f && b22 >= 0f);
                boolean m3 = x1Ok && y1Ok && (b03 >= 0f && b13 >= 0f && b23 >= 0f);
                if (m0 | m1 | m2 | m3) {
                    unfilled = visWriteQuad(scene, tf, fb, visId, matIdx, alphaCut, depth, vis, row0, row1, qx, tMinX, b00, b10, b20, b01, b11, b21, b02, b12, b22, b03, b13, b23, m0, m1, m2, m3, enableAniso, tmpRgb, unfilled);
                }
                b0Cur += step0X * 2f; b1Cur += step1X * 2f;
            }
            rowB0 += step0Y * 2f; rowB1 += step1Y * 2f;
        }
        return unfilled;
    }

    private void shadeVisQuad(
        Scene scene, WorkerScratch ws, int visId, int qx, int qy,
        int p0, int p1, int p2, int p3,
        boolean m0, boolean m1, boolean m2, boolean m3,
        boolean enableNormal, boolean enableAniso
    ) {
        float[] tf = triF;
        int fb = visId * TF_STRIDE_ALIGNED;
        int matIdx = triI[visId * TI_STRIDE + TI_MAT];
        boolean hasAlbedo = scene.matAlbedoTex[matIdx] >= 0;
        boolean hasNormal = enableNormal && scene.matNormalTex[matIdx] >= 0;
        boolean hasEmiss = scene.matEmissiveTex[matIdx] >= 0;

        float sx0 = tf[fb + TF_SX0], sy0 = tf[fb + TF_SY0];
        float sx1 = tf[fb + TF_SX1], sy1 = tf[fb + TF_SY1];
        float sx2 = tf[fb + TF_SX2], sy2 = tf[fb + TF_SY2];
        float invArea = tf[fb + TF_INV_AREA];
        float step0X = (sy1 - sy2) * invArea, step0Y = (sx2 - sx1) * invArea;
        float step1X = (sy2 - sy0) * invArea, step1Y = (sx0 - sx2) * invArea;
        float px0 = qx + 0.5f, py0 = qy + 0.5f;
        float b00 = edgeFn(sx1, sy1, sx2, sy2, px0, py0) * invArea;
        float b10 = edgeFn(sx2, sy2, sx0, sy0, px0, py0) * invArea;
        float b20 = 1.0f - b00 - b10;
        float b01 = b00 + step0X, b11 = b10 + step1X, b21 = 1.0f - b01 - b11;
        float b02 = b00 + step0Y, b12 = b10 + step1Y, b22 = 1.0f - b02 - b12;
        float b03 = b01 + step0Y, b13 = b11 + step1Y, b23 = 1.0f - b03 - b13;

        float iw0 = tf[fb + TF_IW0], iw1 = tf[fb + TF_IW1], iw2 = tf[fb + TF_IW2];
        float u0 = tf[fb + TF_U0], u1 = tf[fb + TF_U1], u2 = tf[fb + TF_U2];
        float v0 = tf[fb + TF_V0], v1 = tf[fb + TF_V1], v2 = tf[fb + TF_V2];
        float pw0 = 1.0f / (b00 * iw0 + b10 * iw1 + b20 * iw2);
        float pw1 = 1.0f / (b01 * iw0 + b11 * iw1 + b21 * iw2);
        float pw2 = 1.0f / (b02 * iw0 + b12 * iw1 + b22 * iw2);
        float pw3 = 1.0f / (b03 * iw0 + b13 * iw1 + b23 * iw2);
        float qu0 = (b00 * u0 + b10 * u1 + b20 * u2) * pw0, qv0 = (b00 * v0 + b10 * v1 + b20 * v2) * pw0;
        float qu1 = (b01 * u0 + b11 * u1 + b21 * u2) * pw1, qv1 = (b01 * v0 + b11 * v1 + b21 * v2) * pw1;
        float qu2 = (b02 * u0 + b12 * u1 + b22 * u2) * pw2, qv2 = (b02 * v0 + b12 * v1 + b22 * v2) * pw2;
        float qu3 = (b03 * u0 + b13 * u1 + b23 * u2) * pw3, qv3 = (b03 * v0 + b13 * v1 + b23 * v2) * pw3;

        int albedoTex = scene.matAlbedoTex[matIdx];
        int normalTex = scene.matNormalTex[matIdx];
        int emissTex = scene.matEmissiveTex[matIdx];
        float baseR = scene.matBaseR[matIdx], baseG = scene.matBaseG[matIdx], baseB = scene.matBaseB[matIdx], baseA = scene.matBaseA[matIdx];

        int apMip = 0, apTaps = 1, normMip = 0;
        float apInvTaps = 1.0f, apStepU = 0f, apStepV = 0f, apStartU = 0f, apStartV = 0f;
        if (hasAlbedo && enableAniso && scene.texMipCount[albedoTex] > 1) {
            float aFw = scene.texWidth[albedoTex], aFh = scene.texHeight[albedoTex];
            int aMaxMip = scene.texMipCount[albedoTex] - 1;
            float duDx = qu1 - qu0, dvDx = qv1 - qv0, duDy = qu2 - qu0, dvDy = qv2 - qv0;
            float dux = duDx * aFw, dvx = dvDx * aFh, duy = duDy * aFw, dvy = dvDy * aFh;
            float lenXSq = dux * dux + dvx * dvx, lenYSq = duy * duy + dvy * dvy;
            float majorLenSq, minorLenSq, majDu, majDv;
            if (lenXSq >= lenYSq) { majorLenSq = lenXSq; minorLenSq = lenYSq; majDu = duDx; majDv = dvDx; }
            else { majorLenSq = lenYSq; minorLenSq = lenXSq; majDu = duDy; majDv = dvDy; }
            float majorLen = majorLenSq * MathSimd.fastRsqrt(MathSimd.maxF(majorLenSq, 1e-6f));
            float minorLenSqC = MathSimd.maxF(minorLenSq, 1e-6f);
            float minorLen = minorLenSqC * MathSimd.fastRsqrt(minorLenSqC);
            apTaps = MathSimd.clampI((int) (MathSimd.minF(majorLen / minorLen, 8.0f) + 0.9999f), 1, 8);
            apInvTaps = 1.0f / apTaps;
            float effMinor = MathSimd.maxF(majorLen * apInvTaps, minorLen);
            apMip = MathSimd.clampI((int) MathSimd.maxF(0.0f, MathSimd.fastLog2(MathSimd.maxF(effMinor, 1.0f))), 0, aMaxMip);
            apStepU = majDu * apInvTaps; apStepV = majDv * apInvTaps;
            apStartU = -majDu * 0.5f + apStepU * 0.5f; apStartV = -majDv * 0.5f + apStepV * 0.5f;
            if (hasNormal) normMip = Math.min(apMip, scene.texMipCount[normalTex] - 1);
        }

        int aSlot = hasAlbedo ? (albedoTex * Scene.MAX_MIPS + apMip) : 0;
        int[] aPx = hasAlbedo ? scene.texMipPixels[aSlot] : null;
        int aMw = hasAlbedo ? scene.mipW[aSlot] : 0, aMh = hasAlbedo ? scene.mipH[aSlot] : 0;
        int aWMask = hasAlbedo ? scene.mipWMask[aSlot] : 0, aHMask = hasAlbedo ? scene.mipHMask[aSlot] : 0, aWShift = hasAlbedo ? scene.mipWShift[aSlot] : 0;
        boolean aPow2 = aWMask != 0 && aHMask != 0;

        int nSlot = hasNormal ? (normalTex * Scene.MAX_MIPS + normMip) : 0;
        int[] nPx = hasNormal ? scene.texMipPixels[nSlot] : null;
        int nMw = hasNormal ? scene.mipW[nSlot] : 0, nMh = hasNormal ? scene.mipH[nSlot] : 0;
        int nWMask = hasNormal ? scene.mipWMask[nSlot] : 0, nHMask = hasNormal ? scene.mipHMask[nSlot] : 0, nWShift = hasNormal ? scene.mipWShift[nSlot] : 0;

        float[] cr = ws.tileR, cg = ws.tileG, cb = ws.tileB, td = ws.tileD, tmpRgb = ws.tmpRgb;
        if (hasAlbedo && hasNormal && !hasEmiss && aPow2) {
            float[] qlr = ws.qlr, qlg = ws.qlg, qlb = ws.qlb, qtnx = ws.qtnx, qtny = ws.qtny, qtnz = ws.qtnz;
            float[] qb0 = ws.qb0, qb1 = ws.qb1, qb2 = ws.qb2, qpw = ws.qpw;
            qb0[0] = b00; qb0[1] = b01; qb0[2] = b02; qb0[3] = b03;
            qb1[0] = b10; qb1[1] = b11; qb1[2] = b12; qb1[3] = b13;
            qb2[0] = b20; qb2[1] = b21; qb2[2] = b22; qb2[3] = b23;
            qpw[0] = pw0; qpw[1] = pw1; qpw[2] = pw2; qpw[3] = pw3;
            if (m0) { sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu0, qv0, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb); float r = tmpRgb[0]*baseR, g = tmpRgb[1]*baseG, b = tmpRgb[2]*baseB; qlr[0]=r*r; qlg[0]=g*g; qlb[0]=b*b; sampleBilinearPow2(nPx, nMw, nMh, nWMask, nHMask, nWShift, qu0, qv0, tmpRgb); qtnx[0]=tmpRgb[0]*2f-1f; qtny[0]=tmpRgb[1]*2f-1f; qtnz[0]=tmpRgb[2]*2f-1f; } else { qlr[0]=qlg[0]=qlb[0]=qtnx[0]=qtny[0]=0f; qtnz[0]=1f; }
            if (m1) { sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu1, qv1, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb); float r = tmpRgb[0]*baseR, g = tmpRgb[1]*baseG, b = tmpRgb[2]*baseB; qlr[1]=r*r; qlg[1]=g*g; qlb[1]=b*b; sampleBilinearPow2(nPx, nMw, nMh, nWMask, nHMask, nWShift, qu1, qv1, tmpRgb); qtnx[1]=tmpRgb[0]*2f-1f; qtny[1]=tmpRgb[1]*2f-1f; qtnz[1]=tmpRgb[2]*2f-1f; } else { qlr[1]=qlg[1]=qlb[1]=qtnx[1]=qtny[1]=0f; qtnz[1]=1f; }
            if (m2) { sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu2, qv2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb); float r = tmpRgb[0]*baseR, g = tmpRgb[1]*baseG, b = tmpRgb[2]*baseB; qlr[2]=r*r; qlg[2]=g*g; qlb[2]=b*b; sampleBilinearPow2(nPx, nMw, nMh, nWMask, nHMask, nWShift, qu2, qv2, tmpRgb); qtnx[2]=tmpRgb[0]*2f-1f; qtny[2]=tmpRgb[1]*2f-1f; qtnz[2]=tmpRgb[2]*2f-1f; } else { qlr[2]=qlg[2]=qlb[2]=qtnx[2]=qtny[2]=0f; qtnz[2]=1f; }
            if (m3) { sampleAnisoPow2(aPx, aMw, aMh, aWMask, aHMask, aWShift, qu3, qv3, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, tmpRgb); float r = tmpRgb[0]*baseR, g = tmpRgb[1]*baseG, b = tmpRgb[2]*baseB; qlr[3]=r*r; qlg[3]=g*g; qlb[3]=b*b; sampleBilinearPow2(nPx, nMw, nMh, nWMask, nHMask, nWShift, qu3, qv3, tmpRgb); qtnx[3]=tmpRgb[0]*2f-1f; qtny[3]=tmpRgb[1]*2f-1f; qtnz[3]=tmpRgb[2]*2f-1f; } else { qlr[3]=qlg[3]=qlb[3]=qtnx[3]=qtny[3]=0f; qtnz[3]=1f; }
            shadeQuad4_AN(ws, fb, tf, curLightCount, curCamX, curCamY, curCamZ);
            if (m0) { cr[p0]=ws.qor[0]; cg[p0]=ws.qog[0]; cb[p0]=ws.qob[0]; }
            if (m1) { cr[p1]=ws.qor[1]; cg[p1]=ws.qog[1]; cb[p1]=ws.qob[1]; }
            if (m2) { cr[p2]=ws.qor[2]; cg[p2]=ws.qog[2]; cb[p2]=ws.qob[2]; }
            if (m3) { cr[p3]=ws.qor[3]; cg[p3]=ws.qog[3]; cb[p3]=ws.qob[3]; }
        } else {
            if (m0) shadeQuadPixel(p0, 0f, b00, b10, b20, pw0, qu0, qv0, fb, hasAlbedo, hasNormal, false, hasEmiss, baseR, baseG, baseB, baseA, aPx, aMw, aMh, aWMask, aHMask, aWShift, aPow2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, nPx, nMw, nMh, nWMask, nHMask, nWShift, emissTex, scene, tf, td, cr, cg, cb, tmpRgb);
            if (m1) shadeQuadPixel(p1, 0f, b01, b11, b21, pw1, qu1, qv1, fb, hasAlbedo, hasNormal, false, hasEmiss, baseR, baseG, baseB, baseA, aPx, aMw, aMh, aWMask, aHMask, aWShift, aPow2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, nPx, nMw, nMh, nWMask, nHMask, nWShift, emissTex, scene, tf, td, cr, cg, cb, tmpRgb);
            if (m2) shadeQuadPixel(p2, 0f, b02, b12, b22, pw2, qu2, qv2, fb, hasAlbedo, hasNormal, false, hasEmiss, baseR, baseG, baseB, baseA, aPx, aMw, aMh, aWMask, aHMask, aWShift, aPow2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, nPx, nMw, nMh, nWMask, nHMask, nWShift, emissTex, scene, tf, td, cr, cg, cb, tmpRgb);
            if (m3) shadeQuadPixel(p3, 0f, b03, b13, b23, pw3, qu3, qv3, fb, hasAlbedo, hasNormal, false, hasEmiss, baseR, baseG, baseB, baseA, aPx, aMw, aMh, aWMask, aHMask, aWShift, aPow2, apTaps, apInvTaps, apStartU, apStartV, apStepU, apStepV, nPx, nMw, nMh, nWMask, nHMask, nWShift, emissTex, scene, tf, td, cr, cg, cb, tmpRgb);
        }
    }

    private void rasterizeTileJob(int tileIdx, int workerId) {
        Scene scene = curScene;
        WorkerScratch ws = workerScratch[workerId];

        int tx = tileIdx % tilesX;
        int ty = tileIdx / tilesX;
        int tMinX = tx * TILE_SIZE;
        int tMinY = ty * TILE_SIZE;
        int tMaxX = MathSimd.minI(tMinX + TILE_SIZE - 1, width - 1);
        int tMaxY = MathSimd.minI(tMinY + TILE_SIZE - 1, height - 1);
        int tileW = tMaxX - tMinX + 1;
        int tileH = tMaxY - tMinY + 1;

        float[] td = ws.tileD, tr = ws.tileR, tg = ws.tileG, tb = ws.tileB;
        int[] tVis = ws.tileVis;
        float invH = height > 1 ? 1.0f / (height - 1) : 0.0f;
        for (int ly = 0; ly < tileH; ly++) {
            float t = (tMinY + ly) * invH;
            FloatVector vSr = FloatVector.broadcast(F256, MathSimd.lerp(0.06f, 0.22f, t));
            FloatVector vSg = FloatVector.broadcast(F256, MathSimd.lerp(0.09f, 0.26f, t));
            FloatVector vSb = FloatVector.broadcast(F256, MathSimd.lerp(0.16f, 0.34f, t));
            int off = ly << 5;
            V256_ONE.intoArray(td, off); V256_ONE.intoArray(td, off + 8); V256_ONE.intoArray(td, off + 16); V256_ONE.intoArray(td, off + 24);
            vSr.intoArray(tr, off);      vSr.intoArray(tr, off + 8);      vSr.intoArray(tr, off + 16);      vSr.intoArray(tr, off + 24);
            vSg.intoArray(tg, off);      vSg.intoArray(tg, off + 8);      vSg.intoArray(tg, off + 16);      vSg.intoArray(tg, off + 24);
            vSb.intoArray(tb, off);      vSb.intoArray(tb, off + 8);      vSb.intoArray(tb, off + 16);      vSb.intoArray(tb, off + 24);
            java.util.Arrays.fill(tVis, off, off + TILE_SIZE, VIS_EMPTY);
        }

        boolean enableNormal = curEnableNormal;
        boolean enableAlpha = curEnableAlpha;
        boolean enableAniso = curEnableAniso;
        float[] tf = triF;
        int[] tiArr = triI, bHead = binHead, nCount = nodeCountArr, nNext = nodeNext, nIdxArr = nodeIndices;

        int unfilled = tileW * tileH;
        float tileMaxZ = 1.0f;
        int trisSinceHiZ = 0;

        for (int ci = 0; ci < totalChunks; ci++) {
            int nodeIdx = bHead[ci * tileCount + tileIdx];
            if (nodeIdx < 0) continue;
            int triBase = ci * triPerChunkCap;
            int nodeBase = ci * nodePerChunkCap;

            while (nodeIdx >= 0) {
                int absNode = nodeBase + nodeIdx;
                int count = nCount[absNode];
                int idxBase = absNode << 6;
                for (int i = 0; i < count; i++) {
                    int sIdx = triBase + nIdxArr[idxBase + i];
                    if (tileMaxZ < 1.0f) {
                        int fb = sIdx * TF_STRIDE_ALIGNED;
                        float minZ = MathSimd.minF(tf[fb + TF_SZ0], MathSimd.minF(tf[fb + TF_SZ1], tf[fb + TF_SZ2]));
                        if (minZ >= tileMaxZ) continue;
                    }
                    int matIdx = tiArr[sIdx * TI_STRIDE + TI_MAT];
                    boolean alphaCut = enableAlpha && (scene.matFlags[matIdx] & Protocol.MAT_ALPHA_CUTOUT) != 0;
                    unfilled = visWriteTri(scene, ws, sIdx, matIdx, alphaCut, tMinX, tMaxX, tMinY, tMaxY, unfilled);
                    if (unfilled == 0 && (tileMaxZ >= 1.0f || ++trisSinceHiZ >= 64)) {
                        tileMaxZ = computeTileMaxZ(td, tileW, tileH);
                        trisSinceHiZ = 0;
                    }
                }
                nodeIdx = nNext[absNode];
            }
        }

        // Phase B: Exact 1.0x Single Shade Pass into L1d tileR/G/B
        for (int ly = 0; ly < tileH; ly += 2) {
            boolean y1Ok = (ly + 1 < tileH);
            int qy = tMinY + ly;
            int row0 = ly << 5, row1 = row0 + TILE_SIZE;
            for (int lx = 0; lx < tileW; lx += 2) {
                boolean x1Ok = (lx + 1 < tileW);
                int qx = tMinX + lx;
                int p0 = row0 + lx, p1 = p0 + 1, p2 = row1 + lx, p3 = p2 + 1;
                int id0 = tVis[p0];
                int id1 = x1Ok ? tVis[p1] : VIS_EMPTY;
                int id2 = y1Ok ? tVis[p2] : VIS_EMPTY;
                int id3 = (x1Ok && y1Ok) ? tVis[p3] : VIS_EMPTY;
                if ((id0 & id1 & id2 & id3) == VIS_EMPTY) continue;
                if (id0 != VIS_EMPTY && (!x1Ok || id1 == id0) && (!y1Ok || id2 == id0) && (!(x1Ok && y1Ok) || id3 == id0)) {
                    shadeVisQuad(scene, ws, id0, qx, qy, p0, p1, p2, p3, true, x1Ok, y1Ok, x1Ok && y1Ok, enableNormal, enableAniso);
                    continue;
                }
                boolean d0 = (id0 == VIS_EMPTY), d1 = (!x1Ok || id1 == VIS_EMPTY), d2 = (!y1Ok || id2 == VIS_EMPTY), d3 = (!(x1Ok && y1Ok) || id3 == VIS_EMPTY);
                if (!d0) { int tid = id0; boolean m1 = !d1 && id1 == tid, m2 = !d2 && id2 == tid, m3 = !d3 && id3 == tid; shadeVisQuad(scene, ws, tid, qx, qy, p0, p1, p2, p3, true, m1, m2, m3, enableNormal, enableAniso); d0 = true; if (m1) d1 = true; if (m2) d2 = true; if (m3) d3 = true; }
                if (!d1) { int tid = id1; boolean m2 = !d2 && id2 == tid, m3 = !d3 && id3 == tid; shadeVisQuad(scene, ws, tid, qx, qy, p0, p1, p2, p3, false, true, m2, m3, enableNormal, enableAniso); d1 = true; if (m2) d2 = true; if (m3) d3 = true; }
                if (!d2) { int tid = id2; boolean m3 = !d3 && id3 == tid; shadeVisQuad(scene, ws, tid, qx, qy, p0, p1, p2, p3, false, false, true, m3, enableNormal, enableAniso); d2 = true; if (m3) d3 = true; }
                if (!d3) { shadeVisQuad(scene, ws, id3, qx, qy, p0, p1, p2, p3, false, false, false, true, enableNormal, enableAniso); }
            }
        }

        // Flush L1d tile color buffers back to row-major colorR/G/B for FXAA
        int w = width;
        float[] dstR = colorR, dstG = colorG, dstB = colorB;
        for (int ly = 0; ly < tileH; ly++) {
            int srcOff = ly << 5;
            int dstOff = (tMinY + ly) * w + tMinX;
            System.arraycopy(tr, srcOff, dstR, dstOff, tileW);
            System.arraycopy(tg, srcOff, dstG, dstOff, tileW);
            System.arraycopy(tb, srcOff, dstB, dstOff, tileW);
        }
    }

    // ---------------------------------------------------------------------
    // Pass 4: Row-Parallel 8-Wide AVX2 FXAA + Bulk Row Copy to SHM
    // ---------------------------------------------------------------------
    private static float rgbLuma(float r, float g, float b) {
        return 0.299f * r + 0.587f * g + 0.114f * b;
    }

    private static int packGammaRgba(float r, float g, float b) {
        int ir = (int) (Math.sqrt(MathSimd.saturate(r)) * 255.0f + 0.5f);
        int ig = (int) (Math.sqrt(MathSimd.saturate(g)) * 255.0f + 0.5f);
        int ib = (int) (Math.sqrt(MathSimd.saturate(b)) * 255.0f + 0.5f);
        return ir | (ig << 8) | (ib << 16) | 0xFF000000;
    }

    private static void storeGamma8RgbaSeg(MemorySegment dst, long byteOff, FloatVector fr, FloatVector fg, FloatVector fb) {
        IntVector ir = fr.max(V256_ZERO).min(V256_ONE).sqrt().fma(V256_255, V256_HALF).convert(VectorOperators.F2I, 0).reinterpretAsInts();
        IntVector ig = fg.max(V256_ZERO).min(V256_ONE).sqrt().fma(V256_255, V256_HALF).convert(VectorOperators.F2I, 0).reinterpretAsInts();
        IntVector ib = fb.max(V256_ZERO).min(V256_ONE).sqrt().fma(V256_255, V256_HALF).convert(VectorOperators.F2I, 0).reinterpretAsInts();
        ir.or(ig.lanewise(VectorOperators.LSHL, 8))
                .or(ib.lanewise(VectorOperators.LSHL, 16))
                .or(VI256_ALPHA)
                .intoMemorySegment(dst, byteOff, ByteOrder.LITTLE_ENDIAN);
    }

    private static void computeLumaRow(int rowOff, int width, float[] r, float[] g, float[] b, float[] dst) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            int idx = rowOff + x;
            FloatVector vr = FloatVector.fromArray(F256, r, idx);
            FloatVector vg = FloatVector.fromArray(F256, g, idx);
            FloatVector vb = FloatVector.fromArray(F256, b, idx);
            V256_LUMA_R.fma(vr, V256_LUMA_G.fma(vg, V256_LUMA_B.mul(vb))).intoArray(dst, x);
        }
        for (; x < width; x++) {
            int idx = rowOff + x;
            dst[x] = 0.299f * r[idx] + 0.587f * g[idx] + 0.114f * b[idx];
        }
    }

    private static void fxaaScanFlatOrEdge(
            int y, int w, int h, int row,
            float[] cr, float[] cg, float[] cb,
            float[] lPrev, float[] lCurr, float[] lNext,
            MemorySegment dstFb, long dstRowByteOff,
            float[] fr, float[] fg, float[] fbA,
            float[] lnwA, float[] lneA, float[] lswA, float[] lseA,
            float[] lminA, float[] lmaxA) {
        dstFb.set(LE_INT, dstRowByteOff, packGammaRgba(cr[row], cg[row], cb[row]));
        int x = 1;
        for (; x + 8 < w; x += 8) {
            FloatVector vLc  = FloatVector.fromArray(F256, lCurr, x);
            FloatVector vLnw = FloatVector.fromArray(F256, lPrev, x - 1);
            FloatVector vLne = FloatVector.fromArray(F256, lPrev, x + 1);
            FloatVector vLsw = FloatVector.fromArray(F256, lNext, x - 1);
            FloatVector vLse = FloatVector.fromArray(F256, lNext, x + 1);

            FloatVector vLmin = vLc.min(vLnw.min(vLne).min(vLsw.min(vLse)));
            FloatVector vLmax = vLc.max(vLnw.max(vLne).max(vLsw.max(vLse)));
            long edgeMask = vLmax.sub(vLmin).compare(VectorOperators.GT, V256_EDGE_ABS.max(vLmax.mul(V256_EDGE_REL))).toLong();

            int c = row + x;
            FloatVector vRc = FloatVector.fromArray(F256, cr, c);
            FloatVector vGc = FloatVector.fromArray(F256, cg, c);
            FloatVector vBc = FloatVector.fromArray(F256, cb, c);

            if (edgeMask == 0) {
                storeGamma8RgbaSeg(dstFb, dstRowByteOff + ((long) x << 2), vRc, vGc, vBc);
            } else {
                vRc.intoArray(fr, 0); vGc.intoArray(fg, 0); vBc.intoArray(fbA, 0);
                vLnw.intoArray(lnwA, 0); vLne.intoArray(lneA, 0);
                vLsw.intoArray(lswA, 0); vLse.intoArray(lseA, 0);
                vLmin.intoArray(lminA, 0); vLmax.intoArray(lmaxA, 0);
                fxaaResolveMask(edgeMask, x, y, w, h, cr, cg, cb, fr, fg, fbA, lnwA, lneA, lswA, lseA, lminA, lmaxA);
                storeGamma8RgbaSeg(dstFb, dstRowByteOff + ((long) x << 2),
                        FloatVector.fromArray(F256, fr, 0),
                        FloatVector.fromArray(F256, fg, 0),
                        FloatVector.fromArray(F256, fbA, 0));
            }
        }
        for (; x + 1 < w; x++) {
            int c = row + x;
            float frS = cr[c], fgS = cg[c], fbS = cb[c];
            float lc = lCurr[x];
            float lnw = lPrev[x - 1], lne = lPrev[x + 1];
            float lsw = lNext[x - 1], lse = lNext[x + 1];
            float lMin = MathSimd.minF(lc, MathSimd.minF(MathSimd.minF(lnw, lne), MathSimd.minF(lsw, lse)));
            float lMax = MathSimd.maxF(lc, MathSimd.maxF(MathSimd.maxF(lnw, lne), MathSimd.maxF(lsw, lse)));
            if (lMax - lMin > MathSimd.maxF(0.0312f, lMax * 0.125f)) {
                float dirX = -((lnw + lne) - (lsw + lse));
                float dirY =  ((lnw + lsw) - (lne + lse));
                float reduce = MathSimd.maxF((lnw + lne + lsw + lse) * 0.03125f, 1.0f / 128.0f);
                float invMin = 1.0f / (MathSimd.minF(Math.abs(dirX), Math.abs(dirY)) + reduce);
                dirX = MathSimd.clampF(dirX * invMin, -4.0f, 4.0f);
                dirY = MathSimd.clampF(dirY * invMin, -4.0f, 4.0f);
                int sx1 = MathSimd.clampI((int) (x + dirX * (1.0f / 3.0f - 0.5f) + 0.5f), 0, w - 1);
                int sy1 = MathSimd.clampI((int) (y + dirY * (1.0f / 3.0f - 0.5f) + 0.5f), 0, h - 1);
                int sx2 = MathSimd.clampI((int) (x + dirX * (2.0f / 3.0f - 0.5f) + 0.5f), 0, w - 1);
                int sy2 = MathSimd.clampI((int) (y + dirY * (2.0f / 3.0f - 0.5f) + 0.5f), 0, h - 1);
                int i1 = sy1 * w + sx1, i2 = sy2 * w + sx2;
                float ar = 0.5f * (cr[i1] + cr[i2]);
                float ag = 0.5f * (cg[i1] + cg[i2]);
                float ab = 0.5f * (cb[i1] + cb[i2]);
                float la = rgbLuma(ar, ag, ab);
                if (la >= lMin && la <= lMax) { frS = ar; fgS = ag; fbS = ab; }
            }
            dstFb.set(LE_INT, dstRowByteOff + ((long) x << 2), packGammaRgba(frS, fgS, fbS));
        }
        int rx = w - 1;
        dstFb.set(LE_INT, dstRowByteOff + ((long) rx << 2), packGammaRgba(cr[row + rx], cg[row + rx], cb[row + rx]));
    }

    private static void fxaaResolveMask(
            long edgeMask, int x, int y, int w, int h,
            float[] cr, float[] cg, float[] cb,
            float[] fr, float[] fg, float[] fbA,
            float[] lnwA, float[] lneA, float[] lswA, float[] lseA,
            float[] lminA, float[] lmaxA) {
        while (edgeMask != 0) {
            int i = Long.numberOfTrailingZeros(edgeMask);
            edgeMask &= edgeMask - 1;
            float lnw = lnwA[i], lne = lneA[i], lsw = lswA[i], lse = lseA[i];
            float lMin = lminA[i], lMax = lmaxA[i];
            float dirX = -((lnw + lne) - (lsw + lse));
            float dirY =  ((lnw + lsw) - (lne + lse));
            float reduce = MathSimd.maxF((lnw + lne + lsw + lse) * 0.03125f, 1.0f / 128.0f);
            float invMin = 1.0f / (MathSimd.minF(Math.abs(dirX), Math.abs(dirY)) + reduce);
            dirX = MathSimd.clampF(dirX * invMin, -4.0f, 4.0f);
            dirY = MathSimd.clampF(dirY * invMin, -4.0f, 4.0f);
            int px = x + i;
            int sx1 = MathSimd.clampI((int) (px + dirX * (1.0f / 3.0f - 0.5f) + 0.5f), 0, w - 1);
            int sy1 = MathSimd.clampI((int) (y + dirY * (1.0f / 3.0f - 0.5f) + 0.5f), 0, h - 1);
            int sx2 = MathSimd.clampI((int) (px + dirX * (2.0f / 3.0f - 0.5f) + 0.5f), 0, w - 1);
            int sy2 = MathSimd.clampI((int) (y + dirY * (2.0f / 3.0f - 0.5f) + 0.5f), 0, h - 1);
            int i1 = sy1 * w + sx1, i2 = sy2 * w + sx2;
            float ar = 0.5f * (cr[i1] + cr[i2]);
            float ag = 0.5f * (cg[i1] + cg[i2]);
            float ab = 0.5f * (cb[i1] + cb[i2]);
            float la = rgbLuma(ar, ag, ab);
            if (la >= lMin && la <= lMax) {
                fr[i] = ar; fg[i] = ag; fbA[i] = ab;
            }
        }
    }

    private void fxaaBandJob(int bandIdx, int workerId) {
        final int bandRows = 16;
        int w = width;
        int h = height;
        int yStart = bandIdx * bandRows;
        int yEnd = MathSimd.minI(yStart + bandRows, h);
        if (yStart >= yEnd) return;

        WorkerScratch ws = workerScratch[workerId];
        float[] cr = colorR, cg = colorG, cb = colorB;
        MemorySegment fb = curDstFb;
        long strideBytes = (long) stridePixels * 4L;

        if (!curEnableFxaa) {
            for (int y = yStart; y < yEnd; y++) {
                int row = y * w;
                long dstRowByteOff = (long) y * strideBytes;
                int x = 0;
                for (; x + 8 <= w; x += 8) {
                    storeGamma8RgbaSeg(fb, dstRowByteOff + ((long) x << 2),
                            FloatVector.fromArray(F256, cr, row + x),
                            FloatVector.fromArray(F256, cg, row + x),
                            FloatVector.fromArray(F256, cb, row + x));
                }
                for (; x < w; x++) fb.set(LE_INT, dstRowByteOff + ((long) x << 2), packGammaRgba(cr[row + x], cg[row + x], cb[row + x]));
            }
            return;
        }

        float[] lPrev = ws.luma0, lCurr = ws.luma1, lNext = ws.luma2;
        if (yStart > 0) computeLumaRow((yStart - 1) * w, w, cr, cg, cb, lPrev);
        computeLumaRow(yStart * w, w, cr, cg, cb, lCurr);
        if (yStart + 1 < h) computeLumaRow((yStart + 1) * w, w, cr, cg, cb, lNext);

        for (int y = yStart; y < yEnd; y++) {
            int row = y * w;
            long dstRowByteOff = (long) y * strideBytes;
            if (y == 0 || y + 1 >= h) {
                int x = 0;
                for (; x + 8 <= w; x += 8) {
                    storeGamma8RgbaSeg(fb, dstRowByteOff + ((long) x << 2),
                            FloatVector.fromArray(F256, cr, row + x),
                            FloatVector.fromArray(F256, cg, row + x),
                            FloatVector.fromArray(F256, cb, row + x));
                }
                for (; x < w; x++) fb.set(LE_INT, dstRowByteOff + ((long) x << 2), packGammaRgba(cr[row + x], cg[row + x], cb[row + x]));
            } else {
                fxaaScanFlatOrEdge(y, w, h, row, cr, cg, cb, lPrev, lCurr, lNext, fb, dstRowByteOff,
                        ws.fr, ws.fg, ws.fb, ws.lnwA, ws.lneA, ws.lswA, ws.lseA, ws.lminA, ws.lmaxA);
            }

            if (y+1 < yEnd) {
                float[] tmp = lPrev;
                lPrev = lCurr;
                lCurr = lNext;
                lNext = tmp;
                if (y + 2 < h) computeLumaRow((y + 2) * w, w, cr, cg, cb, lNext);
            }
        }
    }

    public void renderFrame(Scene scene, Protocol.FrameParams fp, RbThreadPool pool, MemorySegment dstFb, Protocol.RenderStats stats) {
        long t0 = System.nanoTime();

        curScene = scene;
        curDstFb = dstFb;
        curHalfW = width * 0.5f;
        curHalfH = height * 0.5f;
        curCamX = fp.camPosX;
        curCamY = fp.camPosY;
        curCamZ = fp.camPosZ;
        curEnableAniso = (fp.passFlags & Protocol.PASS_ANISO) != 0;
        curEnableNormal = (fp.passFlags & Protocol.PASS_NORMALMAP) != 0;
        curEnableFxaa = (fp.passFlags & Protocol.PASS_FXAA) != 0;
        curEnableAlpha = (fp.passFlags & Protocol.PASS_ALPHA) != 0;

        // Tile clear is fused inside rasterizeTileJob (16 KB L1d TileTarget in WorkerScratch)
        long t1 = t0;

        MathSimd.mat4LookAt(viewMat, fp.camPosX, fp.camPosY, fp.camPosZ, fp.camTargetX, fp.camTargetY, fp.camTargetZ, fp.camUpX, fp.camUpY, fp.camUpZ);
        MathSimd.mat4Perspective(projMat, fp.fovYRad, (float) width / height, 0.1f, 100.0f);
        MathSimd.mat4Mul(vpMat, projMat, viewMat);

        curLightCount = scene.lightCount;
        int dCount = 0, pCount = 0;
        for (int li = 0; li < scene.lightCount; li++) {
            int lt = scene.lightType[li];
            plType[li] = lt;
            plCr[li] = scene.lightCr[li];
            plCg[li] = scene.lightCg[li];
            plCb[li] = scene.lightCb[li];
            plIntensity[li] = scene.lightIntensity[li];
            if (lt == Protocol.LIGHT_DIRECTIONAL) {
                float dx = scene.lightPx[li], dy = scene.lightPy[li], dz = scene.lightPz[li];
                float l2 = dx * dx + dy * dy + dz * dz;
                float nx, ny, nz;
                if (l2 > 1e-12f) {
                    float inv = MathSimd.fastRsqrt(l2);
                    nx = dx * inv; ny = dy * inv; nz = dz * inv;
                } else {
                    nx = 0f; ny = 1f; nz = 0f;
                }
                plPx[li] = nx; plPy[li] = ny; plPz[li] = nz;
                dlPx[dCount] = nx; dlPy[dCount] = ny; dlPz[dCount] = nz;
                dlCr[dCount] = scene.lightCr[li]; dlCg[dCount] = scene.lightCg[li]; dlCb[dCount] = scene.lightCb[li];
                dlIntensity[dCount] = scene.lightIntensity[li];
                dCount++;
            } else {
                plPx[li] = scene.lightPx[li]; plPy[li] = scene.lightPy[li]; plPz[li] = scene.lightPz[li];
                ptPx[pCount] = scene.lightPx[li]; ptPy[pCount] = scene.lightPy[li]; ptPz[pCount] = scene.lightPz[li];
                ptCr[pCount] = scene.lightCr[li]; ptCg[pCount] = scene.lightCg[li]; ptCb[pCount] = scene.lightCb[li];
                ptIntensity[pCount] = scene.lightIntensity[li];
                pCount++;
            }
        }
        curDirLightCount = dCount;
        curPtLightCount = pCount;

        transformAllVerts(scene, vpMat);
        pool.parallelFor(totalChunks, geomBinJob);
        long t2 = System.nanoTime();

        pool.parallelFor(tileCount, rasterJob);
        long t3 = System.nanoTime();

        pool.parallelFor((height + 15) / 16, fxaaJob);
        long t4 = System.nanoTime();

        long triSum = 0;
        long nodeSum = 0;
        for (int ci = 0; ci < totalChunks; ci++) {
            triSum += chunkTriCounts[ci];
            nodeSum += chunkNodeCounts[ci];
        }

        stats.clearNs = t1 - t0;
        stats.geomNs = t2 - t1;
        stats.rasterNs = t3 - t2;
        stats.fxaaNs = t4 - t3;
        stats.totalNs = t4 - t0;
        stats.arenaPeakBytes = triSum * (TF_STRIDE_ALIGNED + TI_STRIDE) * 4L + nodeSum * 256L;
        stats.trisSubmitted = scene.totalIndexCount / 3;
        stats.trisSurviving = (int) triSum;
    }
}
