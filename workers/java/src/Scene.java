import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;

/*
 * Runtime scene representation unpacked once at startup into pure primitive
 * float[] / int[] SoA arrays so HotSpot C2 emits direct array loads with BCE
 * and zero byte-slice / ByteBuffer overhead in hot loops.
 */
public final class Scene {
    public static final int MAX_MIPS = 16;

    public int meshCount;
    public int materialCount;
    public int textureCount;
    public int lightCount;
    public int totalVertexCount;
    public int totalIndexCount;

    // Flat SoA mesh metadata
    public int[] meshVertexCount;
    public int[] meshIndexCount;
    public int[] meshMaterialIndex;
    public int[] meshVertexOffset;
    public int[] meshIndexOffset;

    // Concatenated SoA vertex & index arrays across ALL meshes
    public float[] posX, posY, posZ;
    public float[] normX, normY, normZ;
    public float[] tanX, tanY, tanZ, tanW;
    public float[] uvU, uvV;
    public int[] indices;

    // Flat SoA materials
    public int[] matAlbedoTex;
    public int[] matNormalTex;
    public int[] matEmissiveTex;
    public int[] matFlags;
    public float[] matBaseR, matBaseG, matBaseB, matBaseA;

    // Flat SoA textures + mip chains (packed RGBA8 int[])
    public int[] texWidth;
    public int[] texHeight;
    public int[] texMipCount;
    public int[][] mipPixels;      // [texIdx][mipIdx] -> flat int[] (L1/L2 friendly, zero offset math)
    public int[] mipBaseOffset;    // [texIdx * MAX_MIPS + mipIdx]
    public int[] mipW, mipH;
    public int[] mipWMask, mipHMask, mipWShift;
    public int[] allTexPixels;     // optional contiguous fallback

    // Per-texture-per-mip pixel arrays indexed as texMipPixels[texIdx * MAX_MIPS + mipIdx]
    public int[][] texMipPixels;

    // Flat SoA lights
    public int[] lightType;
    public float[] lightIntensity;
    public float[] lightPx, lightPy, lightPz;
    public float[] lightCr, lightCg, lightCb;

    private static boolean isPowerOfTwo(int v) {
        return v > 0 && (v & (v - 1)) == 0;
    }

    private static int log2Exact(int v) {
        return Integer.numberOfTrailingZeros(v);
    }

    public static Scene load(String path) throws IOException {
        byte[] raw = Files.readAllBytes(Path.of(path));
        if (raw.length < Protocol.SCENE_HEADER_SIZE) {
            throw new IOException("scene_load: file too small '" + path + "'");
        }
        ByteBuffer buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);

        int magic = buf.getInt(0);
        int version = buf.getInt(4);
        if (magic != Protocol.SCENE_MAGIC || version != Protocol.SCENE_VERSION) {
            throw new IOException("scene_load: invalid magic/version in '" + path + "'");
        }
        long fileSize = buf.getLong(32);
        if (fileSize != raw.length) {
            throw new IOException("scene_load: size mismatch (" + fileSize + " != " + raw.length + ")");
        }

        Scene s = new Scene();
        s.meshCount = buf.getInt(8);
        s.materialCount = buf.getInt(12);
        s.textureCount = buf.getInt(16);
        s.lightCount = buf.getInt(20);
        long meshesOff = buf.getLong(40);
        long matsOff = buf.getLong(48);
        long texOff = buf.getLong(56);
        long lightsOff = buf.getLong(64);

        // Materials
        s.matAlbedoTex = new int[s.materialCount];
        s.matNormalTex = new int[s.materialCount];
        s.matEmissiveTex = new int[s.materialCount];
        s.matFlags = new int[s.materialCount];
        s.matBaseR = new float[s.materialCount];
        s.matBaseG = new float[s.materialCount];
        s.matBaseB = new float[s.materialCount];
        s.matBaseA = new float[s.materialCount];
        for (int i = 0; i < s.materialCount; i++) {
            int o = (int) (matsOff + (long) i * Protocol.SCENE_MATERIAL_SIZE);
            s.matAlbedoTex[i] = buf.getInt(o);
            s.matNormalTex[i] = buf.getInt(o + 4);
            s.matEmissiveTex[i] = buf.getInt(o + 8);
            s.matFlags[i] = buf.getInt(o + 12);
            s.matBaseR[i] = buf.getFloat(o + 16);
            s.matBaseG[i] = buf.getFloat(o + 20);
            s.matBaseB[i] = buf.getFloat(o + 24);
            s.matBaseA[i] = buf.getFloat(o + 28);
        }

        // Textures & mip chains (each mip in its own exact-sized int[] so mipPx[py + px] needs zero offset add)
        s.texWidth = new int[s.textureCount];
        s.texHeight = new int[s.textureCount];
        s.texMipCount = new int[s.textureCount];
        int totalMips = s.textureCount * MAX_MIPS;
        s.texMipPixels = new int[totalMips][];
        s.mipW = new int[totalMips];
        s.mipH = new int[totalMips];
        s.mipWMask = new int[totalMips];
        s.mipHMask = new int[totalMips];
        s.mipWShift = new int[totalMips];
        for (int i = 0; i < s.textureCount; i++) {
            int o = (int) (texOff + (long) i * Protocol.SCENE_TEXTURE_SIZE);
            int tw = buf.getInt(o);
            int th = buf.getInt(o + 4);
            int mc = Math.min(buf.getInt(o + 8), MAX_MIPS);
            int dataOff = (int) buf.getLong(o + 16);
            s.texWidth[i] = tw;
            s.texHeight[i] = th;
            s.texMipCount[i] = mc;

            int cw = tw, ch = th;
            int curOff = dataOff;
            for (int m = 0; m < mc; m++) {
                int slot = i * MAX_MIPS + m;
                int count = cw * ch;
                int[] px = new int[count];
                buf.position(curOff);
                buf.asIntBuffer().get(px, 0, count);
                s.texMipPixels[slot] = px;
                s.mipW[slot] = cw;
                s.mipH[slot] = ch;
                if (isPowerOfTwo(cw) && isPowerOfTwo(ch)) {
                    s.mipWMask[slot] = cw - 1;
                    s.mipHMask[slot] = ch - 1;
                    s.mipWShift[slot] = log2Exact(cw);
                } else {
                    s.mipWMask[slot] = 0;
                    s.mipHMask[slot] = 0;
                    s.mipWShift[slot] = -1;
                }
                curOff += count * 4;
                cw = cw > 1 ? cw >>> 1 : 1;
                ch = ch > 1 ? ch >>> 1 : 1;
            }
        }

        // Meshes metadata pass to compute total vertex / index counts
        s.meshVertexCount = new int[s.meshCount];
        s.meshIndexCount = new int[s.meshCount];
        s.meshMaterialIndex = new int[s.meshCount];
        s.meshVertexOffset = new int[s.meshCount];
        s.meshIndexOffset = new int[s.meshCount];
        int totalV = 0, totalI = 0;
        for (int i = 0; i < s.meshCount; i++) {
            int o = (int) (meshesOff + (long) i * Protocol.SCENE_MESH_SIZE);
            int vc = buf.getInt(o);
            int ic = buf.getInt(o + 4);
            s.meshVertexCount[i] = vc;
            s.meshIndexCount[i] = ic;
            s.meshMaterialIndex[i] = buf.getInt(o + 8);
            s.meshVertexOffset[i] = totalV;
            s.meshIndexOffset[i] = totalI;
            totalV += vc;
            totalI += ic;
        }
        s.totalVertexCount = totalV;
        s.totalIndexCount = totalI;

        s.posX = new float[totalV]; s.posY = new float[totalV]; s.posZ = new float[totalV];
        s.normX = new float[totalV]; s.normY = new float[totalV]; s.normZ = new float[totalV];
        s.tanX = new float[totalV]; s.tanY = new float[totalV]; s.tanZ = new float[totalV]; s.tanW = new float[totalV];
        s.uvU = new float[totalV]; s.uvV = new float[totalV];
        s.indices = new int[totalI];

        for (int i = 0; i < s.meshCount; i++) {
            int o = (int) (meshesOff + (long) i * Protocol.SCENE_MESH_SIZE);
            int vc = s.meshVertexCount[i];
            int ic = s.meshIndexCount[i];
            int vo = s.meshVertexOffset[i];
            int io = s.meshIndexOffset[i];

            readFloats(buf, (int) buf.getLong(o + 16), s.posX, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 24), s.posY, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 32), s.posZ, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 40), s.normX, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 48), s.normY, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 56), s.normZ, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 64), s.tanX, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 72), s.tanY, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 80), s.tanZ, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 88), s.tanW, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 96), s.uvU, vo, vc);
            readFloats(buf, (int) buf.getLong(o + 104), s.uvV, vo, vc);
            readInts(buf, (int) buf.getLong(o + 112), s.indices, io, ic);
        }

        // Lights
        s.lightType = new int[s.lightCount];
        s.lightIntensity = new float[s.lightCount];
        s.lightPx = new float[s.lightCount];
        s.lightPy = new float[s.lightCount];
        s.lightPz = new float[s.lightCount];
        s.lightCr = new float[s.lightCount];
        s.lightCg = new float[s.lightCount];
        s.lightCb = new float[s.lightCount];
        for (int i = 0; i < s.lightCount; i++) {
            int o = (int) (lightsOff + (long) i * Protocol.SCENE_LIGHT_SIZE);
            s.lightType[i] = buf.getInt(o);
            s.lightIntensity[i] = buf.getFloat(o + 4);
            s.lightPx[i] = buf.getFloat(o + 16);
            s.lightPy[i] = buf.getFloat(o + 20);
            s.lightPz[i] = buf.getFloat(o + 24);
            s.lightCr[i] = buf.getFloat(o + 32);
            s.lightCg[i] = buf.getFloat(o + 36);
            s.lightCb[i] = buf.getFloat(o + 40);
        }

        System.out.printf(
                "Loaded '%s': %d meshes, %d tris, %d mats, %d tex, %d lights (%.2f MB)%n",
                path, s.meshCount, totalI / 3, s.materialCount, s.textureCount, s.lightCount,
                raw.length / (1024.0 * 1024.0));
        return s;
    }

    private static void readFloats(ByteBuffer buf, int off, float[] dst, int dstOff, int count) {
        buf.position(off);
        buf.asFloatBuffer().get(dst, dstOff, count);
    }

    private static void readInts(ByteBuffer buf, int off, int[] dst, int dstOff, int count) {
        buf.position(off);
        buf.asIntBuffer().get(dst, dstOff, count);
    }
}
