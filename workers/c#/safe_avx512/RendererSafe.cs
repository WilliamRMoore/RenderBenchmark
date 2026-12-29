using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using RenderBenchmark.Shared;

namespace RenderBenchmark.Safe;

/*
 * Zero-unsafe, heavily optimized SoA software renderer mirroring workers/cpp/src/renderer.cpp.
 * Compiled with <AllowUnsafeBlocks>false</AllowUnsafeBlocks> — the C# compiler itself
 * guarantees zero unsafe code anywhere in this assembly.
 *
 * Optimizations included:
 *   - Preallocated flat arrays + O(1) cursor reset (zero GC allocations per frame)
 *   - SoA render targets (depthBuf, colorR, colorG, colorB)
 *   - Vector256<float> buffer clear & SoA vertex transform
 *   - Lock-free fused geom_bin (private sub-arena slice per thread)
 *   - 32x32 tiles, 2x2 quad edge-function rasterizer
 *   - True Early-Z before 1/w divide & aniso setup
 *   - Hoisted quad aniso footprint + matched-mip bilinear normal map
 *   - Packed uint texel loads + Vector128<int> fixed-point bilinear
 *   - 4-wide Vector128<float> quad shading (TBN + hemisphere ambient + Blinn-Phong)
 *   - Generic struct shader specialization (RyuJIT monomorphization, zero inner branches)
 *   - Row-parallel 8-wide Vector256<float> FXAA + flat-region mask skip + Vector256.Sqrt gamma
 */
public sealed class RendererSafe
{
    public const int TileSize = 32;
    public const int BinBlockTris = 61;
    private const int GeomChunkTris = 512;
    private const float Inv255Fixed16 = 1.0f / (255.0f * 65536.0f);

    // ---------------------------------------------------------------------
    // Flat POD structs (zero heap objects per triangle / bin / light)
    // ---------------------------------------------------------------------
    private struct ClipVert
    {
        public float Cx, Cy, Cz, Cw;
        public float Wx, Wy, Wz;
        public float Nx, Ny, Nz;
        public float Tx, Ty, Tz, Tw;
        public float U, V;
    }

    private struct ScreenTri
    {
        public float Sx0, Sy0, Sz0, InvW0;
        public float Sx1, Sy1, Sz1, InvW1;
        public float Sx2, Sy2, Sz2, InvW2;

        public float UOw0, UOw1, UOw2;
        public float VOw0, VOw1, VOw2;

        public float WxOw0, WxOw1, WxOw2;
        public float WyOw0, WyOw1, WyOw2;
        public float WzOw0, WzOw1, WzOw2;

        public float NxOw0, NxOw1, NxOw2;
        public float NyOw0, NyOw1, NyOw2;
        public float NzOw0, NzOw1, NzOw2;

        public float TxOw0, TxOw1, TxOw2;
        public float TyOw0, TyOw1, TyOw2;
        public float TzOw0, TzOw1, TzOw2;
        public float TanW;

        public int MinX, MaxX, MinY, MaxY;
        public float InvArea;
        public float MinZ;
        public int MaterialIndex;
    }

    [InlineArray(BinBlockTris)]
    private struct BinIndices
    {
        private int _i0;
    }

    private struct TileBinNode
    {
        public int Count;
        public BinIndices Indices;
        public int Next; // -1 if end
    }

    private struct TileBin
    {
        public int Head; // -1 if empty
        public int Tail; // -1 if empty
    }

    private struct PreparedLight
    {
        public uint Type;
        public float Px, Py, Pz;
        public float Cr, Cg, Cb;
        public float Intensity;
    }

    private struct AnisoParams
    {
        public int MipIdx;
        public int Taps;
        public float InvTaps;
        public float StepU, StepV;
        public float StartOffU, StartOffV;
    }

    private struct TexSample
    {
        public float R, G, B, A;
    }

    // Zero-cost generic shader specialization markers (RyuJIT monomorphizes per struct)
    private interface IShaderFlags
    {
        static abstract bool HasAlbedo { get; }
        static abstract bool HasNormal { get; }
        static abstract bool AlphaCut { get; }
        static abstract bool HasEmiss { get; }
    }

    private readonly struct S_0000 : IShaderFlags { public static bool HasAlbedo => false; public static bool HasNormal => false; public static bool AlphaCut => false; public static bool HasEmiss => false; }
    private readonly struct S_0001 : IShaderFlags { public static bool HasAlbedo => false; public static bool HasNormal => false; public static bool AlphaCut => false; public static bool HasEmiss => true;  }
    private readonly struct S_0010 : IShaderFlags { public static bool HasAlbedo => false; public static bool HasNormal => false; public static bool AlphaCut => true;  public static bool HasEmiss => false; }
    private readonly struct S_0011 : IShaderFlags { public static bool HasAlbedo => false; public static bool HasNormal => false; public static bool AlphaCut => true;  public static bool HasEmiss => true;  }
    private readonly struct S_0100 : IShaderFlags { public static bool HasAlbedo => false; public static bool HasNormal => true;  public static bool AlphaCut => false; public static bool HasEmiss => false; }
    private readonly struct S_0101 : IShaderFlags { public static bool HasAlbedo => false; public static bool HasNormal => true;  public static bool AlphaCut => false; public static bool HasEmiss => true;  }
    private readonly struct S_0110 : IShaderFlags { public static bool HasAlbedo => false; public static bool HasNormal => true;  public static bool AlphaCut => true;  public static bool HasEmiss => false; }
    private readonly struct S_0111 : IShaderFlags { public static bool HasAlbedo => false; public static bool HasNormal => true;  public static bool AlphaCut => true;  public static bool HasEmiss => true;  }
    private readonly struct S_1000 : IShaderFlags { public static bool HasAlbedo => true;  public static bool HasNormal => false; public static bool AlphaCut => false; public static bool HasEmiss => false; }
    private readonly struct S_1001 : IShaderFlags { public static bool HasAlbedo => true;  public static bool HasNormal => false; public static bool AlphaCut => false; public static bool HasEmiss => true;  }
    private readonly struct S_1010 : IShaderFlags { public static bool HasAlbedo => true;  public static bool HasNormal => false; public static bool AlphaCut => true;  public static bool HasEmiss => false; }
    private readonly struct S_1011 : IShaderFlags { public static bool HasAlbedo => true;  public static bool HasNormal => false; public static bool AlphaCut => true;  public static bool HasEmiss => true;  }
    private readonly struct S_1100 : IShaderFlags { public static bool HasAlbedo => true;  public static bool HasNormal => true;  public static bool AlphaCut => false; public static bool HasEmiss => false; }
    private readonly struct S_1101 : IShaderFlags { public static bool HasAlbedo => true;  public static bool HasNormal => true;  public static bool AlphaCut => false; public static bool HasEmiss => true;  }
    private readonly struct S_1110 : IShaderFlags { public static bool HasAlbedo => true;  public static bool HasNormal => true;  public static bool AlphaCut => true;  public static bool HasEmiss => false; }
    private readonly struct S_1111 : IShaderFlags { public static bool HasAlbedo => true;  public static bool HasNormal => true;  public static bool AlphaCut => true;  public static bool HasEmiss => true;  }

    // ---------------------------------------------------------------------
    // Persistent state (allocated once at startup)
    // ---------------------------------------------------------------------
    private readonly int _width;
    private readonly int _height;
    private readonly int _stridePixels;
    private readonly int _tilesX;
    private readonly int _tilesY;
    private readonly int _tileCount;
    private readonly int _maxThreads;

    // SoA render targets
    private readonly float[] _depthBuf;
    private readonly float[] _colorR;
    private readonly float[] _colorG;
    private readonly float[] _colorB;

    // ScratchArena arrays (transformed vertices across ALL meshes + prepared lights)
    private readonly float[] _clipX;
    private readonly float[] _clipY;
    private readonly float[] _clipZ;
    private readonly float[] _clipW;
    private readonly int[] _meshVoff;
    private readonly PreparedLight[] _prepLights;
    private readonly PreparedLight[] _dirLights;
    private readonly PreparedLight[] _ptLights;
    private int _curDirLightCount;
    private int _curPtLightCount;

    // Chunk dispatch mapping (fused geom_bin)
    private readonly int[] _chunkMeshIdx;
    private readonly int[] _chunkTriStart;
    private readonly int[] _chunkTriEnd;
    private readonly int _totalChunks;

    private sealed class TileScratch
    {
        public readonly float[] Depth = new float[TileSize * TileSize];
        public readonly uint[] Vis = new uint[TileSize * TileSize];
        public readonly float[] Cr = new float[TileSize * TileSize];
        public readonly float[] Cg = new float[TileSize * TileSize];
        public readonly float[] Cb = new float[TileSize * TileSize];
        public readonly float[] Qz = new float[4];
        public readonly float[] Qu = new float[4];
        public readonly float[] Qv = new float[4];
        public readonly float[] Qlr = new float[4];
        public readonly float[] Qlg = new float[4];
        public readonly float[] Qlb = new float[4];
        public readonly float[] Qtnx = new float[4];
        public readonly float[] Qtny = new float[4];
        public readonly float[] Qtnz = new float[4];
        public readonly float[] OrA = new float[4];
        public readonly float[] OgA = new float[4];
        public readonly float[] ObA = new float[4];
        public readonly int[] Qpidx = new int[4];
        public readonly uint[] Ids = new uint[4];
        // 4x4 AVX-512 block scratch (zero per-block allocation!)
        public readonly float[] B16U = new float[16];
        public readonly float[] B16V = new float[16];
        public readonly float[] B16Lr = new float[16];
        public readonly float[] B16Lg = new float[16];
        public readonly float[] B16Lb = new float[16];
        public readonly float[] B16Tnx = new float[16];
        public readonly float[] B16Tny = new float[16];
        public readonly float[] B16Tnz = new float[16];
        public readonly float[] B16Tmp = new float[16];
        public readonly float[] B16OutR = new float[16];
        public readonly float[] B16OutG = new float[16];
        public readonly float[] B16OutB = new float[16];
        public readonly uint[] B16Ids = new uint[16];
    }

    private static readonly Vector512<float> V16Dx = Vector512.Create(0f,1f,2f,3f, 0f,1f,2f,3f, 0f,1f,2f,3f, 0f,1f,2f,3f);
    private static readonly Vector512<float> V16Dy = Vector512.Create(0f,0f,0f,0f, 1f,1f,1f,1f, 2f,2f,2f,2f, 3f,3f,3f,3f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Dot3_16(
        Vector512<float> ax, Vector512<float> ay, Vector512<float> az,
        Vector512<float> bx, Vector512<float> by, Vector512<float> bz) =>
        Vector512.FusedMultiplyAdd(ax, bx, Vector512.FusedMultiplyAdd(ay, by, az * bz));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Load4x4F32(ReadOnlySpan<float> src, int baseOff, int stride, float[] tmp)
    {
        if (baseOff + stride * 3 + 4 <= src.Length)
        {
            src.Slice(baseOff, 4).CopyTo(tmp.AsSpan(0, 4));
            src.Slice(baseOff + stride, 4).CopyTo(tmp.AsSpan(4, 4));
            src.Slice(baseOff + stride * 2, 4).CopyTo(tmp.AsSpan(8, 4));
            src.Slice(baseOff + stride * 3, 4).CopyTo(tmp.AsSpan(12, 4));
            return Vector512.Create(tmp);
        }
        int len = src.Length;
        for (int ry = 0; ry < 4; ry++)
        {
            int rOff = baseOff + ry * stride;
            int dst = ry * 4;
            for (int rx = 0; rx < 4; rx++)
                tmp[dst + rx] = (rOff + rx < len) ? src[rOff + rx] : 0.0f;
        }
        return Vector512.Create(tmp);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<uint> Load4x4U32(ReadOnlySpan<uint> src, int baseOff, int stride, uint[] tmp)
    {
        src.Slice(baseOff, 4).CopyTo(tmp.AsSpan(0, 4));
        src.Slice(baseOff + stride, 4).CopyTo(tmp.AsSpan(4, 4));
        src.Slice(baseOff + stride * 2, 4).CopyTo(tmp.AsSpan(8, 4));
        src.Slice(baseOff + stride * 3, 4).CopyTo(tmp.AsSpan(12, 4));
        return Vector512.Create(tmp);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store4x4F32(Span<float> dst, int baseOff, int stride, Vector512<float> v, float[] tmp)
    {
        v.CopyTo(tmp);
        tmp.AsSpan(0, 4).CopyTo(dst.Slice(baseOff, 4));
        tmp.AsSpan(4, 4).CopyTo(dst.Slice(baseOff + stride, 4));
        tmp.AsSpan(8, 4).CopyTo(dst.Slice(baseOff + stride * 2, 4));
        tmp.AsSpan(12, 4).CopyTo(dst.Slice(baseOff + stride * 3, 4));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Block4x4BoundMask(int w, int h)
    {
        if (w >= 4 && h >= 4) return 0xFFFFu;
        uint xm = w >= 4 ? 0xFu : ((1u << w) - 1u);
        uint m = 0u;
        if (h > 0) m |= xm;
        if (h > 1) m |= xm << 4;
        if (h > 2) m |= xm << 8;
        if (h > 3) m |= xm << 12;
        return m;
    }

    private sealed class FxaaScratch
    {
        public readonly float[] LumaAll;
        public readonly float[] Temp = new float[72];
        public FxaaScratch(int width) { LumaAll = new float[width * 3]; }
    }

    [ThreadStatic] private static TileScratch? _tlsTile;
    [ThreadStatic] private static FxaaScratch? _tlsFxaa;

    // FrameArena per-chunk lock-free pools
    private readonly ScreenTri[] _triPool;
    private readonly int _triPerChunkCap;
    private readonly TileBinNode[] _nodePool;
    private readonly int _nodePerChunkCap;
    private readonly TileBin[] _chunkBins;
    private readonly int[] _chunkTriCounts;
    private readonly int[] _chunkTriOffsets;
    private readonly int[] _chunkNodeCounts;

    // Per-frame dispatch state (avoids closure allocations)
    private Scene? _curScene;
    private Memory<uint> _curDstU32;
    private float _curHalfW, _curHalfH;
    private float _curCamX, _curCamY, _curCamZ;
    private int _curLightCount;
    private bool _curEnableAniso, _curEnableNormal, _curEnableFxaa, _curEnableAlpha;

    // Cached job delegates (allocated once at startup)
    private readonly Action<int> _clearBandJobDelegate;
    private readonly Action<int> _geomBinJobDelegate;
    private readonly Action<int> _rasterTileJobDelegate;
    private readonly Action<int> _fxaaRowJobDelegate;

    public RendererSafe(Scene scene, int width, int height, int stridePixels, int maxThreads)
    {
        _width = width;
        _height = height;
        _stridePixels = stridePixels;
        _tilesX = (width + TileSize - 1) / TileSize;
        _tilesY = (height + TileSize - 1) / TileSize;
        _tileCount = _tilesX * _tilesY;
        _maxThreads = Math.Max(1, maxThreads);

        int pixels = width * height;
        _depthBuf = new float[pixels];
        _colorR = new float[pixels];
        _colorG = new float[pixels];
        _colorB = new float[pixels];

        _meshVoff = new int[scene.MeshCount];
        int totalVerts = 0;
        int totalTris = 0;
        for (int mi = 0; mi < scene.MeshCount; mi++)
        {
            _meshVoff[mi] = totalVerts;
            totalVerts += scene.Meshes[mi].VertexCount;
            totalTris += scene.Meshes[mi].IndexCount / 3;
        }
        int totalChunks = _maxThreads;
        _totalChunks = totalChunks;

        _clipX = new float[totalVerts];
        _clipY = new float[totalVerts];
        _clipZ = new float[totalVerts];
        _clipW = new float[totalVerts];
        _prepLights = new PreparedLight[Math.Max(1, scene.LightCount)];
        _dirLights = new PreparedLight[Math.Max(1, scene.LightCount)];
        _ptLights = new PreparedLight[Math.Max(1, scene.LightCount)];

        _chunkMeshIdx = Array.Empty<int>();
        _chunkTriStart = Array.Empty<int>();
        _chunkTriEnd = Array.Empty<int>();

        // Per-thread private FrameArena slices (mirrors C++ & Unsafe 1:1)
        _triPerChunkCap = ((totalTris * 2) / totalChunks) + 512;
        _triPool = new ScreenTri[_totalChunks * _triPerChunkCap];
        _chunkTriCounts = new int[_totalChunks];
        _chunkTriOffsets = new int[_totalChunks];

        _nodePerChunkCap = (_tileCount * 2) + (totalTris / Math.Max(1, totalChunks * 4)) + 1024;
        _nodePool = new TileBinNode[_totalChunks * _nodePerChunkCap];
        _chunkBins = new TileBin[_totalChunks * _tileCount];
        _chunkNodeCounts = new int[_totalChunks];

        _clearBandJobDelegate = ClearBandJob;
        _geomBinJobDelegate = GeomBinChunkJob;
        _rasterTileJobDelegate = RasterizeTileJob;
        _fxaaRowJobDelegate = FxaaRowJob;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long NowTicks() => Stopwatch.GetTimestamp();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong TicksToNs(long ticks) =>
        (ulong)((double)ticks * (1_000_000_000.0 / Stopwatch.Frequency));

    // ---------------------------------------------------------------------
    // Pass 1: Parallel Clear depth & sky gradient (16-row bands, Vector256)
    // ---------------------------------------------------------------------
    private void ClearBandJob(int bandIdx)
    {
        int w = _width;
        int h = _height;
        int yStart = bandIdx * 16;
        int yEnd = Math.Min(h, yStart + 16);
        Span<float> depth = _depthBuf;
        Span<float> cr = _colorR;
        Span<float> cg = _colorG;
        Span<float> cb = _colorB;

        float invH = h > 1 ? 1.0f / (h - 1) : 0.0f;
        Vector256<float> vOne = Vector256<float>.One;

        for (int y = yStart; y < yEnd; y++)
        {
            float t = y * invH;
            float sr = MathSimd.Lerp(0.06f, 0.22f, t);
            float sg = MathSimd.Lerp(0.09f, 0.26f, t);
            float sb = MathSimd.Lerp(0.16f, 0.34f, t);

            int row = y * w;
            int x = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                Vector512<float> vOne512 = Vector512<float>.One;
                Vector512<float> vSr512 = Vector512.Create(sr);
                Vector512<float> vSg512 = Vector512.Create(sg);
                Vector512<float> vSb512 = Vector512.Create(sb);
                for (; x + 16 <= w; x += 16)
                {
                    int idx = row + x;
                    vOne512.CopyTo(depth.Slice(idx, 16));
                    vSr512.CopyTo(cr.Slice(idx, 16));
                    vSg512.CopyTo(cg.Slice(idx, 16));
                    vSb512.CopyTo(cb.Slice(idx, 16));
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<float> vSr = Vector256.Create(sr);
                Vector256<float> vSg = Vector256.Create(sg);
                Vector256<float> vSb = Vector256.Create(sb);
                for (; x + 8 <= w; x += 8)
                {
                    int idx = row + x;
                    vOne.CopyTo(depth.Slice(idx, 8));
                    vSr.CopyTo(cr.Slice(idx, 8));
                    vSg.CopyTo(cg.Slice(idx, 8));
                    vSb.CopyTo(cb.Slice(idx, 8));
                }
            }
            for (; x < w; x++)
            {
                int idx = row + x;
                depth[idx] = 1.0f;
                cr[idx] = sr;
                cg[idx] = sg;
                cb[idx] = sb;
            }
        }
    }

    // ---------------------------------------------------------------------
    // Pass 2: SoA Vertex Transform (Vector256) + Fused Lock-Free Geom & Bin
    // ---------------------------------------------------------------------
    private void TransformMeshVerts(ReadOnlySpan<byte> blob, in MeshSoA mesh, int voff, in Mat4 vp)
    {
        int n = mesh.VertexCount;
        ReadOnlySpan<float> px = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.PosXOff, n * 4));
        ReadOnlySpan<float> py = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.PosYOff, n * 4));
        ReadOnlySpan<float> pz = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.PosZOff, n * 4));

        Span<float> cx = _clipX.AsSpan(voff, n);
        Span<float> cy = _clipY.AsSpan(voff, n);
        Span<float> cz = _clipZ.AsSpan(voff, n);
        Span<float> cw = _clipW.AsSpan(voff, n);

        float m0 = vp.M[0],  m4 = vp.M[4],  m8  = vp.M[8],  m12 = vp.M[12];
        float m1 = vp.M[1],  m5 = vp.M[5],  m9  = vp.M[9],  m13 = vp.M[13];
        float m2 = vp.M[2],  m6 = vp.M[6],  m10 = vp.M[10], m14 = vp.M[14];
        float m3 = vp.M[3],  m7 = vp.M[7],  m11 = vp.M[11], m15 = vp.M[15];

        int i = 0;
        if (Vector512.IsHardwareAccelerated)
        {
            Vector512<float> vm0 = Vector512.Create(m0), vm4 = Vector512.Create(m4), vm8 = Vector512.Create(m8), vm12 = Vector512.Create(m12);
            Vector512<float> vm1 = Vector512.Create(m1), vm5 = Vector512.Create(m5), vm9 = Vector512.Create(m9), vm13 = Vector512.Create(m13);
            Vector512<float> vm2 = Vector512.Create(m2), vm6 = Vector512.Create(m6), vm10 = Vector512.Create(m10), vm14 = Vector512.Create(m14);
            Vector512<float> vm3 = Vector512.Create(m3), vm7 = Vector512.Create(m7), vm11 = Vector512.Create(m11), vm15 = Vector512.Create(m15);
            for (; i + 16 <= n; i += 16)
            {
                Vector512<float> vx = Vector512.Create(px.Slice(i, 16));
                Vector512<float> vy = Vector512.Create(py.Slice(i, 16));
                Vector512<float> vz = Vector512.Create(pz.Slice(i, 16));
                Vector512.FusedMultiplyAdd(vm0, vx, Vector512.FusedMultiplyAdd(vm4, vy, Vector512.FusedMultiplyAdd(vm8, vz, vm12))).CopyTo(cx.Slice(i, 16));
                Vector512.FusedMultiplyAdd(vm1, vx, Vector512.FusedMultiplyAdd(vm5, vy, Vector512.FusedMultiplyAdd(vm9, vz, vm13))).CopyTo(cy.Slice(i, 16));
                Vector512.FusedMultiplyAdd(vm2, vx, Vector512.FusedMultiplyAdd(vm6, vy, Vector512.FusedMultiplyAdd(vm10, vz, vm14))).CopyTo(cz.Slice(i, 16));
                Vector512.FusedMultiplyAdd(vm3, vx, Vector512.FusedMultiplyAdd(vm7, vy, Vector512.FusedMultiplyAdd(vm11, vz, vm15))).CopyTo(cw.Slice(i, 16));
            }
        }
        if (Vector256.IsHardwareAccelerated)
        {
            Vector256<float> vm0 = Vector256.Create(m0), vm4 = Vector256.Create(m4), vm8 = Vector256.Create(m8), vm12 = Vector256.Create(m12);
            Vector256<float> vm1 = Vector256.Create(m1), vm5 = Vector256.Create(m5), vm9 = Vector256.Create(m9), vm13 = Vector256.Create(m13);
            Vector256<float> vm2 = Vector256.Create(m2), vm6 = Vector256.Create(m6), vm10 = Vector256.Create(m10), vm14 = Vector256.Create(m14);
            Vector256<float> vm3 = Vector256.Create(m3), vm7 = Vector256.Create(m7), vm11 = Vector256.Create(m11), vm15 = Vector256.Create(m15);

            for (; i + 8 <= n; i += 8)
            {
                Vector256<float> vx = Vector256.Create(px.Slice(i, 8));
                Vector256<float> vy = Vector256.Create(py.Slice(i, 8));
                Vector256<float> vz = Vector256.Create(pz.Slice(i, 8));

                MathSimd.Fmadd8(vm0, vx, MathSimd.Fmadd8(vm4, vy, MathSimd.Fmadd8(vm8, vz, vm12))).CopyTo(cx.Slice(i, 8));
                MathSimd.Fmadd8(vm1, vx, MathSimd.Fmadd8(vm5, vy, MathSimd.Fmadd8(vm9, vz, vm13))).CopyTo(cy.Slice(i, 8));
                MathSimd.Fmadd8(vm2, vx, MathSimd.Fmadd8(vm6, vy, MathSimd.Fmadd8(vm10, vz, vm14))).CopyTo(cz.Slice(i, 8));
                MathSimd.Fmadd8(vm3, vx, MathSimd.Fmadd8(vm7, vy, MathSimd.Fmadd8(vm11, vz, vm15))).CopyTo(cw.Slice(i, 8));
            }
        }
        for (; i < n; i++)
        {
            float vx = px[i], vy = py[i], vz = pz[i];
            cx[i] = m0 * vx + m4 * vy + m8  * vz + m12;
            cy[i] = m1 * vx + m5 * vy + m9  * vz + m13;
            cz[i] = m2 * vx + m6 * vy + m10 * vz + m14;
            cw[i] = m3 * vx + m7 * vy + m11 * vz + m15;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ClipVert LerpClipVert(in ClipVert a, in ClipVert b, float t) => new()
    {
        Cx = a.Cx + (b.Cx - a.Cx) * t,
        Cy = a.Cy + (b.Cy - a.Cy) * t,
        Cz = a.Cz + (b.Cz - a.Cz) * t,
        Cw = a.Cw + (b.Cw - a.Cw) * t,
        Wx = a.Wx + (b.Wx - a.Wx) * t,
        Wy = a.Wy + (b.Wy - a.Wy) * t,
        Wz = a.Wz + (b.Wz - a.Wz) * t,
        Nx = a.Nx + (b.Nx - a.Nx) * t,
        Ny = a.Ny + (b.Ny - a.Ny) * t,
        Nz = a.Nz + (b.Nz - a.Nz) * t,
        Tx = a.Tx + (b.Tx - a.Tx) * t,
        Ty = a.Ty + (b.Ty - a.Ty) * t,
        Tz = a.Tz + (b.Tz - a.Tz) * t,
        Tw = a.Tw,
        U = a.U + (b.U - a.U) * t,
        V = a.V + (b.V - a.V) * t,
    };

    private static int ClipTriNearPlane(in ClipVert v0, in ClipVert v1, in ClipVert v2, Span<ClipVert> outVerts)
    {
        const float nearEps = 1e-4f;
        ReadOnlySpan<ClipVert> inV = [v0, v1, v2];
        int outCount = 0;

        ClipVert prev = inV[2];
        float prevD = prev.Cz;
        bool prevIn = prevD >= 0.0f && prev.Cw > nearEps;

        for (int i = 0; i < 3; i++)
        {
            ClipVert curr = inV[i];
            float currD = curr.Cz;
            bool currIn = currD >= 0.0f && curr.Cw > nearEps;

            if (currIn != prevIn)
            {
                float denom = prevD - currD;
                float t = MathF.Abs(denom) > 1e-7f ? MathSimd.Saturate(prevD / denom) : 0.0f;
                ClipVert mid = LerpClipVert(prev, curr, t);
                if (mid.Cw < nearEps) mid.Cw = nearEps;
                if (outCount < 4) outVerts[outCount++] = mid;
            }
            if (currIn && outCount < 4)
            {
                outVerts[outCount++] = curr;
            }
            prev = curr;
            prevD = currD;
            prevIn = currIn;
        }
        return outCount;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool SetupScreenTri(
        in ClipVert v0, in ClipVert v1, in ClipVert v2,
        int matIdx, bool doubleSided,
        int width, int height,
        float halfW, float halfH,
        out ScreenTri st)
    {
        st = default;
        float iw0 = 1.0f / v0.Cw;
        float iw1 = 1.0f / v1.Cw;
        float iw2 = 1.0f / v2.Cw;

        float sx0 = (v0.Cx * iw0 + 1.0f) * halfW;
        float sy0 = (1.0f - v0.Cy * iw0) * halfH;
        float sz0 = v0.Cz * iw0;

        float sx1 = (v1.Cx * iw1 + 1.0f) * halfW;
        float sy1 = (1.0f - v1.Cy * iw1) * halfH;
        float sz1 = v1.Cz * iw1;

        float sx2 = (v2.Cx * iw2 + 1.0f) * halfW;
        float sy2 = (1.0f - v2.Cy * iw2) * halfH;
        float sz2 = v2.Cz * iw2;

        float area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
        if (MathF.Abs(area) < 1e-4f) return false;

        ClipVert a = v0, b = v1, c = v2;
        if (area >= 0.0f)
        {
            if (!doubleSided) return false;
            (b, c) = (c, b);
            (sx1, sx2) = (sx2, sx1);
            (sy1, sy2) = (sy2, sy1);
            (sz1, sz2) = (sz2, sz1);
            (iw1, iw2) = (iw2, iw1);
            area = -area;
        }

        float minXf = MathSimd.MinF(sx0, MathSimd.MinF(sx1, sx2));
        float maxXf = MathSimd.MaxF(sx0, MathSimd.MaxF(sx1, sx2));
        float minYf = MathSimd.MinF(sy0, MathSimd.MinF(sy1, sy2));
        float maxYf = MathSimd.MaxF(sy0, MathSimd.MaxF(sy1, sy2));

        int minX = MathSimd.MaxI(0, MathSimd.FastFloorI32(minXf));
        int maxX = MathSimd.MinI(width - 1, (int)MathF.Ceiling(maxXf));
        int minY = MathSimd.MaxI(0, MathSimd.FastFloorI32(minYf));
        int maxY = MathSimd.MinI(height - 1, (int)MathF.Ceiling(maxYf));
        if (minX > maxX || minY > maxY) return false;

        st.Sx0 = sx0; st.Sy0 = sy0; st.Sz0 = sz0; st.InvW0 = iw0;
        st.Sx1 = sx1; st.Sy1 = sy1; st.Sz1 = sz1; st.InvW1 = iw1;
        st.Sx2 = sx2; st.Sy2 = sy2; st.Sz2 = sz2; st.InvW2 = iw2;

        st.UOw0 = a.U * iw0; st.UOw1 = b.U * iw1; st.UOw2 = c.U * iw2;
        st.VOw0 = a.V * iw0; st.VOw1 = b.V * iw1; st.VOw2 = c.V * iw2;

        st.WxOw0 = a.Wx * iw0; st.WxOw1 = b.Wx * iw1; st.WxOw2 = c.Wx * iw2;
        st.WyOw0 = a.Wy * iw0; st.WyOw1 = b.Wy * iw1; st.WyOw2 = c.Wy * iw2;
        st.WzOw0 = a.Wz * iw0; st.WzOw1 = b.Wz * iw1; st.WzOw2 = c.Wz * iw2;

        st.NxOw0 = a.Nx * iw0; st.NxOw1 = b.Nx * iw1; st.NxOw2 = c.Nx * iw2;
        st.NyOw0 = a.Ny * iw0; st.NyOw1 = b.Ny * iw1; st.NyOw2 = c.Ny * iw2;
        st.NzOw0 = a.Nz * iw0; st.NzOw1 = b.Nz * iw1; st.NzOw2 = c.Nz * iw2;

        st.TxOw0 = a.Tx * iw0; st.TxOw1 = b.Tx * iw1; st.TxOw2 = c.Tx * iw2;
        st.TyOw0 = a.Ty * iw0; st.TyOw1 = b.Ty * iw1; st.TyOw2 = c.Ty * iw2;
        st.TzOw0 = a.Tz * iw0; st.TzOw1 = b.Tz * iw1; st.TzOw2 = c.Tz * iw2;
        st.TanW = a.Tw;

        st.MinX = minX & ~1;
        st.MaxX = maxX;
        st.MinY = minY & ~1;
        st.MaxY = maxY;
        st.InvArea = 1.0f / area;
        st.MinZ = MathSimd.MinF(st.Sz0, MathSimd.MinF(st.Sz1, st.Sz2));
        st.MaterialIndex = matIdx;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void TileBinPush(int nodeBase, ref int nodeCount, ref TileBin bin, int triLocalIdx)
    {
        int tail = bin.Tail;
        if (tail < 0 || _nodePool[nodeBase + tail].Count >= BinBlockTris)
        {
            if (nodeCount >= _nodePerChunkCap) return;
            int nIdx = nodeCount++;
            ref TileBinNode node = ref _nodePool[nodeBase + nIdx];
            node.Count = 0;
            node.Next = -1;
            if (tail >= 0) _nodePool[nodeBase + tail].Next = nIdx;
            else bin.Head = nIdx;
            bin.Tail = nIdx;
            tail = nIdx;
        }
        ref TileBinNode tnode = ref _nodePool[nodeBase + tail];
        tnode.Indices[tnode.Count++] = triLocalIdx;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void BinSingleTri(int binBase, int nodeBase, ref int nodeCount, in ScreenTri st, int triLocalIdx)
    {
        int tx0 = MathSimd.ClampI(st.MinX / TileSize, 0, _tilesX - 1);
        int tx1 = MathSimd.ClampI(st.MaxX / TileSize, 0, _tilesX - 1);
        int ty0 = MathSimd.ClampI(st.MinY / TileSize, 0, _tilesY - 1);
        int ty1 = MathSimd.ClampI(st.MaxY / TileSize, 0, _tilesY - 1);

        for (int ty = ty0; ty <= ty1; ty++)
        {
            int row = binBase + ty * _tilesX;
            for (int tx = tx0; tx <= tx1; tx++)
            {
                TileBinPush(nodeBase, ref nodeCount, ref _chunkBins[row + tx], triLocalIdx);
            }
        }
    }

    private void GeomBinChunkJob(int chunkIdx)
    {
        Scene scene = _curScene!;
        ReadOnlySpan<byte> blob = scene.Blob;

        int binBase = chunkIdx * _tileCount;
        int nodeBase = chunkIdx * _nodePerChunkCap;
        int triBase = chunkIdx * _triPerChunkCap;

        for (int t = 0; t < _tileCount; t++)
        {
            _chunkBins[binBase + t].Head = -1;
            _chunkBins[binBase + t].Tail = -1;
        }

        int triCount = 0;
        int nodeCount = 0;
        float halfW = _curHalfW;
        float halfH = _curHalfH;
        int w = _width;
        int h = _height;
        int numChunks = _totalChunks;

        Span<ClipVert> clipped = stackalloc ClipVert[4];

        for (int meshIdx = 0; meshIdx < scene.MeshCount; meshIdx++)
        {
            ref readonly MeshSoA mesh = ref scene.Meshes[meshIdx];
            int meshTris = mesh.IndexCount / 3;
            int tStart = (int)(((long)meshTris * chunkIdx) / numChunks);
            int tEnd = (int)(((long)meshTris * (chunkIdx + 1)) / numChunks);
            if (tStart >= tEnd) continue;

            ref readonly Material mat = ref scene.Materials[mesh.MaterialIndex];
            bool doubleSided = (mat.Flags & RbProtocol.MatDoubleSided) != 0;
            int matIdx = mesh.MaterialIndex;

            int voff = _meshVoff[meshIdx];
            int vc = mesh.VertexCount;

            ReadOnlySpan<float> posX = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.PosXOff, vc * 4));
            ReadOnlySpan<float> posY = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.PosYOff, vc * 4));
            ReadOnlySpan<float> posZ = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.PosZOff, vc * 4));
            ReadOnlySpan<float> normX = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.NormXOff, vc * 4));
            ReadOnlySpan<float> normY = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.NormYOff, vc * 4));
            ReadOnlySpan<float> normZ = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.NormZOff, vc * 4));
            ReadOnlySpan<float> tanX = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.TanXOff, vc * 4));
            ReadOnlySpan<float> tanY = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.TanYOff, vc * 4));
            ReadOnlySpan<float> tanZ = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.TanZOff, vc * 4));
            ReadOnlySpan<float> tanW = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.TanWOff, vc * 4));
            ReadOnlySpan<float> uvU = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.UvUOff, vc * 4));
            ReadOnlySpan<float> uvV = MemoryMarshal.Cast<byte, float>(blob.Slice(mesh.UvVOff, vc * 4));
            ReadOnlySpan<uint> indices = MemoryMarshal.Cast<byte, uint>(blob.Slice(mesh.IndicesOff, mesh.IndexCount * 4));

            for (int ti = tStart; ti < tEnd; ti++)
            {
                int i0 = (int)indices[ti * 3 + 0];
                int i1 = (int)indices[ti * 3 + 1];
                int i2 = (int)indices[ti * 3 + 2];

                float cx0 = _clipX[voff + i0], cy0 = _clipY[voff + i0], cz0 = _clipZ[voff + i0], cw0 = _clipW[voff + i0];
                float cx1 = _clipX[voff + i1], cy1 = _clipY[voff + i1], cz1 = _clipZ[voff + i1], cw1 = _clipW[voff + i1];
                float cx2 = _clipX[voff + i2], cy2 = _clipY[voff + i2], cz2 = _clipZ[voff + i2], cw2 = _clipW[voff + i2];

                if (cw0 <= 0.0f && cw1 <= 0.0f && cw2 <= 0.0f) continue;
                if (cz0 < 0.0f && cz1 < 0.0f && cz2 < 0.0f) continue;
                if (cz0 > cw0 && cz1 > cw1 && cz2 > cw2) continue;
                if (cx0 < -cw0 && cx1 < -cw1 && cx2 < -cw2) continue;
                if (cx0 >  cw0 && cx1 >  cw1 && cx2 >  cw2) continue;
                if (cy0 < -cw0 && cy1 < -cw1 && cy2 < -cw2) continue;
                if (cy0 >  cw0 && cy1 >  cw1 && cy2 >  cw2) continue;

                const float nearEps = 1e-4f;
                bool in0 = cz0 >= 0.0f && cw0 > nearEps;
                bool in1 = cz1 >= 0.0f && cw1 > nearEps;
                bool in2 = cz2 >= 0.0f && cw2 > nearEps;

                if (in0 && in1 && in2)
                {
                    float iw0 = 1.0f / cw0, iw1 = 1.0f / cw1, iw2 = 1.0f / cw2;
                    float sx0 = (cx0 * iw0 + 1.0f) * halfW, sy0 = (1.0f - cy0 * iw0) * halfH;
                    float sx1 = (cx1 * iw1 + 1.0f) * halfW, sy1 = (1.0f - cy1 * iw1) * halfH;
                    float sx2 = (cx2 * iw2 + 1.0f) * halfW, sy2 = (1.0f - cy2 * iw2) * halfH;

                    float area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
                    if (MathF.Abs(area) < 1e-4f) continue;

                    int a = i0, b = i1, c = i2;
                    float sz0 = cz0 * iw0, sz1 = cz1 * iw1, sz2 = cz2 * iw2;
                    if (area >= 0.0f)
                    {
                        if (!doubleSided) continue;
                        (b, c) = (c, b);
                        (sx1, sx2) = (sx2, sx1);
                        (sy1, sy2) = (sy2, sy1);
                        (sz1, sz2) = (sz2, sz1);
                        (iw1, iw2) = (iw2, iw1);
                        area = -area;
                    }

                    int minX = MathSimd.MaxI(0, MathSimd.FastFloorI32(MathSimd.MinF(sx0, MathSimd.MinF(sx1, sx2))));
                    int maxX = MathSimd.MinI(w - 1, (int)MathF.Ceiling(MathSimd.MaxF(sx0, MathSimd.MaxF(sx1, sx2))));
                    int minY = MathSimd.MaxI(0, MathSimd.FastFloorI32(MathSimd.MinF(sy0, MathSimd.MinF(sy1, sy2))));
                    int maxY = MathSimd.MinI(h - 1, (int)MathF.Ceiling(MathSimd.MaxF(sy0, MathSimd.MaxF(sy1, sy2))));
                    if (minX > maxX || minY > maxY) continue;

                    if (triCount >= _triPerChunkCap) continue;
                    ref ScreenTri st = ref _triPool[triBase + triCount];
                    st.Sx0 = sx0; st.Sy0 = sy0; st.Sz0 = sz0; st.InvW0 = iw0;
                    st.Sx1 = sx1; st.Sy1 = sy1; st.Sz1 = sz1; st.InvW1 = iw1;
                    st.Sx2 = sx2; st.Sy2 = sy2; st.Sz2 = sz2; st.InvW2 = iw2;
                    st.UOw0 = uvU[a] * iw0; st.UOw1 = uvU[b] * iw1; st.UOw2 = uvU[c] * iw2;
                    st.VOw0 = uvV[a] * iw0; st.VOw1 = uvV[b] * iw1; st.VOw2 = uvV[c] * iw2;
                    st.WxOw0 = posX[a] * iw0; st.WxOw1 = posX[b] * iw1; st.WxOw2 = posX[c] * iw2;
                    st.WyOw0 = posY[a] * iw0; st.WyOw1 = posY[b] * iw1; st.WyOw2 = posY[c] * iw2;
                    st.WzOw0 = posZ[a] * iw0; st.WzOw1 = posZ[b] * iw1; st.WzOw2 = posZ[c] * iw2;
                    st.NxOw0 = normX[a] * iw0; st.NxOw1 = normX[b] * iw1; st.NxOw2 = normX[c] * iw2;
                    st.NyOw0 = normY[a] * iw0; st.NyOw1 = normY[b] * iw1; st.NyOw2 = normY[c] * iw2;
                    st.NzOw0 = normZ[a] * iw0; st.NzOw1 = normZ[b] * iw1; st.NzOw2 = normZ[c] * iw2;
                    st.TxOw0 = tanX[a] * iw0; st.TxOw1 = tanX[b] * iw1; st.TxOw2 = tanX[c] * iw2;
                    st.TyOw0 = tanY[a] * iw0; st.TyOw1 = tanY[b] * iw1; st.TyOw2 = tanY[c] * iw2;
                    st.TzOw0 = tanZ[a] * iw0; st.TzOw1 = tanZ[b] * iw1; st.TzOw2 = tanZ[c] * iw2;
                    st.TanW = tanW[a];
                    st.MinX = minX & ~1;
                    st.MaxX = maxX;
                    st.MinY = minY & ~1;
                    st.MaxY = maxY;
                    st.InvArea = 1.0f / area;
                    st.MinZ = MathSimd.MinF(st.Sz0, MathSimd.MinF(st.Sz1, st.Sz2));
                    st.MaterialIndex = matIdx;

                    BinSingleTri(binBase, nodeBase, ref nodeCount, in st, triCount);
                    triCount++;
                    continue;
                }

                ClipVert cv0 = new() { Cx = cx0, Cy = cy0, Cz = cz0, Cw = cw0, Wx = posX[i0], Wy = posY[i0], Wz = posZ[i0], Nx = normX[i0], Ny = normY[i0], Nz = normZ[i0], Tx = tanX[i0], Ty = tanY[i0], Tz = tanZ[i0], Tw = tanW[i0], U = uvU[i0], V = uvV[i0] };
                ClipVert cv1 = new() { Cx = cx1, Cy = cy1, Cz = cz1, Cw = cw1, Wx = posX[i1], Wy = posY[i1], Wz = posZ[i1], Nx = normX[i1], Ny = normY[i1], Nz = normZ[i1], Tx = tanX[i1], Ty = tanY[i1], Tz = tanZ[i1], Tw = tanW[i1], U = uvU[i1], V = uvV[i1] };
                ClipVert cv2 = new() { Cx = cx2, Cy = cy2, Cz = cz2, Cw = cw2, Wx = posX[i2], Wy = posY[i2], Wz = posZ[i2], Nx = normX[i2], Ny = normY[i2], Nz = normZ[i2], Tx = tanX[i2], Ty = tanY[i2], Tz = tanZ[i2], Tw = tanW[i2], U = uvU[i2], V = uvV[i2] };

                int cvCount = ClipTriNearPlane(in cv0, in cv1, in cv2, clipped);
                for (int k = 1; k + 1 < cvCount; k++)
                {
                    if (triCount >= _triPerChunkCap) break;
                    if (SetupScreenTri(in clipped[0], in clipped[k], in clipped[k + 1], matIdx, doubleSided, w, h, halfW, halfH, out ScreenTri st))
                    {
                        _triPool[triBase + triCount] = st;
                        BinSingleTri(binBase, nodeBase, ref nodeCount, in _triPool[triBase + triCount], triCount);
                        triCount++;
                    }
                }
            }
        }

        _chunkTriCounts[chunkIdx] = triCount;
        _chunkNodeCounts[chunkIdx] = nodeCount;
    }

    // ---------------------------------------------------------------------
    // Texture Sampling (Packed uint + Vector128<int> Fixed-Point Bilinear)
    // ---------------------------------------------------------------------
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static AnisoParams ComputeAnisoParams(
        in Texture tex, float duDx, float dvDx, float duDy, float dvDy, bool enableAniso)
    {
        if (!enableAniso || tex.MipCount <= 1)
        {
            return new AnisoParams { MipIdx = 0, Taps = 1, InvTaps = 1.0f };
        }

        float fw = tex.Width, fh = tex.Height;
        float dux = duDx * fw, dvx = dvDx * fh;
        float duy = duDy * fw, dvy = dvDy * fh;
        float lenXSq = dux * dux + dvx * dvx;
        float lenYSq = duy * duy + dvy * dvy;

        float majorLenSq, minorLenSq, majDu, majDv;
        if (lenXSq >= lenYSq) { majorLenSq = lenXSq; minorLenSq = lenYSq; majDu = duDx; majDv = dvDx; }
        else                  { majorLenSq = lenYSq; minorLenSq = lenXSq; majDu = duDy; majDv = dvDy; }

        float majorInv = MathSimd.FastRsqrt(MathSimd.MaxF(majorLenSq, 1e-6f));
        float majorLen = majorLenSq * majorInv;
        float minorLen = MathF.Sqrt(MathSimd.MaxF(minorLenSq, 1e-6f));

        float ratio = MathSimd.MinF(majorLen / minorLen, 8.0f);
        int taps = MathSimd.ClampI((int)(ratio + 0.9999f), 1, 8);
        float invTaps = 1.0f / taps;
        float effMinor = MathSimd.MaxF(majorLen * invTaps, minorLen);
        float lodF = MathSimd.MaxF(0.0f, MathSimd.FastLog2(MathSimd.MaxF(effMinor, 1.0f)));
        int maxMip = tex.MipCount - 1;

        float stepU = majDu * invTaps;
        float stepV = majDv * invTaps;
        return new AnisoParams
        {
            MipIdx = MathSimd.ClampI((int)lodF, 0, maxMip),
            Taps = taps,
            InvTaps = invTaps,
            StepU = stepU,
            StepV = stepV,
            StartOffU = -majDu * 0.5f + stepU * 0.5f,
            StartOffV = -majDv * 0.5f + stepV * 0.5f,
        };
    }

    private static readonly Vector128<uint> V128RgbaShifts = Vector128.Create(0u, 8u, 16u, 24u);
    private static readonly Vector128<int> V128ByteMask = Vector128.Create(0xFF);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> UnpackRgbaU32(uint c)
    {
        if (Avx2.IsSupported)
        {
            return Avx2.ShiftRightLogicalVariable(Vector128.Create(c), V128RgbaShifts).AsInt32() & V128ByteMask;
        }
        return Vector128.Create((int)(c & 0xFFu), (int)((c >> 8) & 0xFFu), (int)((c >> 16) & 0xFFu), (int)((c >> 24) & 0xFFu));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> BilinearBlend4U32Fixed(uint c00, uint c10, uint c01, uint c11, int tx, int ty)
    {
        int itx = 256 - tx;
        int ity = 256 - ty;
        Vector128<int> v00 = UnpackRgbaU32(c00);
        Vector128<int> v10 = UnpackRgbaU32(c10);
        Vector128<int> v01 = UnpackRgbaU32(c01);
        Vector128<int> v11 = UnpackRgbaU32(c11);

        Vector128<int> w00 = Vector128.Create(itx * ity);
        Vector128<int> w10 = Vector128.Create(tx * ity);
        Vector128<int> w01 = Vector128.Create(itx * ty);
        Vector128<int> w11 = Vector128.Create(tx * ty);
        return v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TexSample SampleMipBilinear(ReadOnlySpan<uint> texU32, in TextureMip mip, float u, float v)
    {
        float fu = u * mip.Width - 0.5f;
        float fv = v * mip.Height - 0.5f;
        int x0 = MathSimd.FastFloorI32(fu);
        int y0 = MathSimd.FastFloorI32(fv);
        int tx = MathSimd.ClampI((int)((fu - x0) * 256.0f), 0, 256);
        int ty = MathSimd.ClampI((int)((fv - y0) * 256.0f), 0, 256);

        int px0, px1, py0, py1;
        if (mip.WMask != 0)
        {
            px0 = x0 & mip.WMask;
            px1 = (x0 + 1) & mip.WMask;
            py0 = y0 & mip.HMask;
            py1 = (y0 + 1) & mip.HMask;
        }
        else
        {
            int w = mip.Width, h = mip.Height;
            px0 = ((x0 % w) + w) % w;
            px1 = (px0 + 1 == w) ? 0 : px0 + 1;
            py0 = ((y0 % h) + h) % h;
            py1 = (py0 + 1 == h) ? 0 : py0 + 1;
        }

        int mw = mip.Width;
        int off = mip.PixelOffset;
        Vector128<int> s = BilinearBlend4U32Fixed(
            texU32[off + py0 * mw + px0],
            texU32[off + py0 * mw + px1],
            texU32[off + py1 * mw + px0],
            texU32[off + py1 * mw + px1],
            tx, ty);

        return new TexSample
        {
            R = s.GetElement(0) * Inv255Fixed16,
            G = s.GetElement(1) * Inv255Fixed16,
            B = s.GetElement(2) * Inv255Fixed16,
            A = s.GetElement(3) * Inv255Fixed16,
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TexSample SampleTextureAnisoFast(
        ReadOnlySpan<uint> texU32, in Texture tex, in AnisoParams ap, float u, float v)
    {
        ref readonly TextureMip mip = ref tex.Mips[ap.MipIdx];
        if (ap.Taps == 1) return SampleMipBilinear(texU32, in mip, u, v);

        float mwF = mip.Width, mhF = mip.Height;
        float su = (u + ap.StartOffU) * mwF - 0.5f;
        float sv = (v + ap.StartOffV) * mhF - 0.5f;
        float dsu = ap.StepU * mwF;
        float dsv = ap.StepV * mhF;

        int mw = mip.Width;
        int mh = mip.Height;
        int wMask = mip.WMask;
        int hMask = mip.HMask;
        int wShift = mip.WShift;
        ReadOnlySpan<uint> mipPx = texU32.Slice(mip.PixelOffset, mw * mh);

        Vector128<int> acc = Vector128<int>.Zero;
        if (wMask != 0 && hMask != 0)
        {
            for (int t = 0; t < ap.Taps; t++)
            {
                int x0 = MathSimd.FastFloorI32(su);
                int y0 = MathSimd.FastFloorI32(sv);
                int tx = (int)((su - x0) * 256.0f);
                int ty = (int)((sv - y0) * 256.0f);
                int px0 = x0 & wMask;
                int px1 = (x0 + 1) & wMask;
                int py0 = (y0 & hMask) << wShift;
                int py1 = ((y0 + 1) & hMask) << wShift;
                acc += BilinearBlend4U32Fixed(
                    mipPx[py0 + px0],
                    mipPx[py0 + px1],
                    mipPx[py1 + px0],
                    mipPx[py1 + px1],
                    tx, ty);
                su += dsu;
                sv += dsv;
            }
        }
        else
        {
            for (int t = 0; t < ap.Taps; t++)
            {
                int x0 = MathSimd.FastFloorI32(su);
                int y0 = MathSimd.FastFloorI32(sv);
                int tx = (int)((su - x0) * 256.0f);
                int ty = (int)((sv - y0) * 256.0f);
                int px0 = ((x0 % mw) + mw) % mw;
                int px1 = (px0 + 1 == mw) ? 0 : px0 + 1;
                int ry0 = ((y0 % mh) + mh) % mh;
                int ry1 = (ry0 + 1 == mh) ? 0 : ry0 + 1;
                int py0 = ry0 * mw;
                int py1 = ry1 * mw;
                acc += BilinearBlend4U32Fixed(
                    mipPx[py0 + px0],
                    mipPx[py0 + px1],
                    mipPx[py1 + px0],
                    mipPx[py1 + px1],
                    tx, ty);
                su += dsu;
                sv += dsv;
            }
        }

        float scale = Inv255Fixed16 * ap.InvTaps;
        return new TexSample
        {
            R = acc.GetElement(0) * scale,
            G = acc.GetElement(1) * scale,
            B = acc.GetElement(2) * scale,
            A = acc.GetElement(3) * scale,
        };
    }

    // ---------------------------------------------------------------------
    // Pass 3: 2x2 Quad Rasterizer (Generic Struct Permutations, Vector128)
    // ---------------------------------------------------------------------
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float EdgeFn(float ax, float ay, float bx, float by, float px, float py) =>
        (bx - ax) * (py - ay) - (by - ay) * (px - ax);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void RasterizeTri<TShader>(
        Scene scene,
        ReadOnlySpan<uint> blobU32,
        in ScreenTri st,
        in Material mat,
        Span<float> depth,
        Span<float> cr,
        Span<float> cg,
        Span<float> cb,
        int tMinX, int tMaxX, int tMinY, int tMaxY)
        where TShader : struct, IShaderFlags
    {
        int x0 = MathSimd.MaxI(st.MinX, tMinX) & ~1;
        int x1 = MathSimd.MinI(st.MaxX, tMaxX);
        int y0 = MathSimd.MaxI(st.MinY, tMinY) & ~1;
        int y1 = MathSimd.MinI(st.MaxY, tMaxY);
        if (x0 > x1 || y0 > y1) return;

        float invArea = st.InvArea;
        float step0X = (st.Sy1 - st.Sy2) * invArea;
        float step0Y = (st.Sx2 - st.Sx1) * invArea;
        float step1X = (st.Sy2 - st.Sy0) * invArea;
        float step1Y = (st.Sx0 - st.Sx2) * invArea;

        float startPx = x0 + 0.5f;
        float startPy = y0 + 0.5f;
        float rowB0 = EdgeFn(st.Sx1, st.Sy1, st.Sx2, st.Sy2, startPx, startPy) * invArea;
        float rowB1 = EdgeFn(st.Sx2, st.Sy2, st.Sx0, st.Sy0, startPx, startPy) * invArea;

        Vector128<float> qOff0X = Vector128.Create(0.0f, step0X, step0Y, step0X + step0Y);
        Vector128<float> qOff1X = Vector128.Create(0.0f, step1X, step1Y, step1X + step1Y);
        Vector128<float> vZero = Vector128<float>.Zero;
        Vector128<float> vOne = Vector128<float>.One;
        Vector128<float> vHalf = Vector128.Create(0.5f);
        Vector128<float> vEpsN = Vector128.Create(1e-12f);
        Vector128<float> vTwo = Vector128.Create(2.0f);
        Vector128<float> vNegOne = Vector128.Create(-1.0f);
        Vector128<float> vTanW = Vector128.Create(st.TanW);
        Vector128<float> vCamX = Vector128.Create(_curCamX);
        Vector128<float> vCamY = Vector128.Create(_curCamY);
        Vector128<float> vCamZ = Vector128.Create(_curCamZ);
        Vector128<float> vSpecS = Vector128.Create(0.22f);
        Vector128<float> vD2Off = Vector128.Create(0.25f);

        bool enableAniso = _curEnableAniso;
        int lightCount = _curLightCount;

        Span<float> qz = stackalloc float[4];
        Span<float> qu = stackalloc float[4];
        Span<float> qv = stackalloc float[4];
        Span<float> qlr = stackalloc float[4];
        Span<float> qlg = stackalloc float[4];
        Span<float> qlb = stackalloc float[4];
        Span<float> qtnx = stackalloc float[4];
        Span<float> qtny = stackalloc float[4];
        Span<float> qtnz = stackalloc float[4];
        Span<float> orA = stackalloc float[4];
        Span<float> ogA = stackalloc float[4];
        Span<float> obA = stackalloc float[4];
        Span<int> qpidx = stackalloc int[4];

        for (int qy = y0; qy <= y1; qy += 2)
        {
            float b0Cur = rowB0;
            float b1Cur = rowB1;
            int row0 = (qy - tMinY) << 5;
            int row1 = row0 + TileSize;

            for (int qx = x0; qx <= x1; qx += 2)
            {
                Vector128<float> vB0 = Vector128.Create(b0Cur) + qOff0X;
                Vector128<float> vB1 = Vector128.Create(b1Cur) + qOff1X;
                Vector128<float> vB2 = vOne - vB0 - vB1;

                Vector128<float> vCov =
                    Vector128.GreaterThanOrEqual(vB0, vZero) &
                    Vector128.GreaterThanOrEqual(vB1, vZero) &
                    Vector128.GreaterThanOrEqual(vB2, vZero);
                uint mask = vCov.ExtractMostSignificantBits();
                if (mask != 0)
                {
                    if (qx + 1 > tMaxX) mask &= ~0xAu;
                    if (qy + 1 > tMaxY) mask &= ~0xCu;

                    if (mask != 0)
                    {
                        // True Early-Z BEFORE 1/w divide & aniso setup
                        Vector128<float> vZ = MathSimd.Fmadd4(vB0, Vector128.Create(st.Sz0),
                                              MathSimd.Fmadd4(vB1, Vector128.Create(st.Sz1), vB2 * Vector128.Create(st.Sz2)));
                        vZ.CopyTo(qz);

                        qpidx[0] = row0 + (qx - tMinX);
                        qpidx[1] = row0 + (qx - tMinX) + 1;
                        qpidx[2] = row1 + (qx - tMinX);
                        qpidx[3] = row1 + (qx - tMinX) + 1;

                        for (int p = 0; p < 4; p++)
                        {
                            uint bit = 1u << p;
                            if ((mask & bit) == 0) continue;
                            float z = qz[p];
                            if (z < 0.0f || z > 1.0f || z >= depth[qpidx[p]])
                            {
                                mask &= ~bit;
                            }
                        }

                        if (mask != 0)
                        {
                            Vector128<float> vInvW = MathSimd.Fmadd4(vB0, Vector128.Create(st.InvW0),
                                                     MathSimd.Fmadd4(vB1, Vector128.Create(st.InvW1), vB2 * Vector128.Create(st.InvW2)));
                            Vector128<float> vW;
                            if (Sse.IsSupported)
                            {
                                Vector128<float> rcp = Sse.Reciprocal(vInvW);
                                vW = rcp * (Vector128.Create(2.0f) - vInvW * rcp);
                            }
                            else
                            {
                                vW = vOne / vInvW;
                            }

                            Vector128<float> vU = MathSimd.Fmadd4(vB0, Vector128.Create(st.UOw0),
                                                  MathSimd.Fmadd4(vB1, Vector128.Create(st.UOw1), vB2 * Vector128.Create(st.UOw2))) * vW;
                            Vector128<float> vV = MathSimd.Fmadd4(vB0, Vector128.Create(st.VOw0),
                                                  MathSimd.Fmadd4(vB1, Vector128.Create(st.VOw1), vB2 * Vector128.Create(st.VOw2))) * vW;
                            vU.CopyTo(qu);
                            vV.CopyTo(qv);

                            AnisoParams ap = default;
                            int normMip = 0;
                            if (TShader.HasAlbedo)
                            {
                                float duDx = qu[1] - qu[0];
                                float dvDx = qv[1] - qv[0];
                                float duDy = qu[2] - qu[0];
                                float dvDy = qv[2] - qv[0];
                                ref readonly Texture atex = ref scene.Textures[mat.AlbedoTex];
                                ap = ComputeAnisoParams(in atex, duDx, dvDx, duDy, dvDy, enableAniso);
                                if (TShader.HasNormal)
                                {
                                    int nmax = scene.Textures[mat.NormalTex].MipCount - 1;
                                    normMip = ap.MipIdx > nmax ? nmax : ap.MipIdx;
                                }
                            }

                            for (int p = 0; p < 4; p++)
                            {
                                uint bit = 1u << p;
                                if ((mask & bit) == 0)
                                {
                                    qlr[p] = qtnx[p] = qtny[p] = 0.0f;
                                    qlg[p] = qlb[p] = 0.0f;
                                    qtnz[p] = 1.0f;
                                    continue;
                                }

                                if (TShader.HasAlbedo)
                                {
                                    ref readonly Texture atex = ref scene.Textures[mat.AlbedoTex];
                                    TexSample s = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[p], qv[p]);
                                    if (TShader.AlphaCut && s.A * mat.BaseColor3 < 0.5f)
                                    {
                                        mask &= ~bit;
                                        continue;
                                    }
                                    float r = s.R * mat.BaseColor0;
                                    float g = s.G * mat.BaseColor1;
                                    float b = s.B * mat.BaseColor2;
                                    qlr[p] = r * r;
                                    qlg[p] = g * g;
                                    qlb[p] = b * b;
                                }
                                else
                                {
                                    qlr[p] = mat.BaseColor0 * mat.BaseColor0;
                                    qlg[p] = mat.BaseColor1 * mat.BaseColor1;
                                    qlb[p] = mat.BaseColor2 * mat.BaseColor2;
                                }

                                if (TShader.HasNormal)
                                {
                                    ref readonly TextureMip nmip = ref scene.Textures[mat.NormalTex].Mips[normMip];
                                    TexSample ns = SampleMipBilinear(blobU32, in nmip, qu[p], qv[p]);
                                    qtnx[p] = ns.R * 2.0f - 1.0f;
                                    qtny[p] = ns.G * 2.0f - 1.0f;
                                    qtnz[p] = ns.B * 2.0f - 1.0f;
                                }
                            }

                            if (mask == 0) continue;

                            Vector128<float> vLr = Vector128.Create(qlr);
                            Vector128<float> vLg = Vector128.Create(qlg);
                            Vector128<float> vLb = Vector128.Create(qlb);

                            Vector128<float> vWpx = MathSimd.Fmadd4(vB0, Vector128.Create(st.WxOw0),
                                                    MathSimd.Fmadd4(vB1, Vector128.Create(st.WxOw1), vB2 * Vector128.Create(st.WxOw2))) * vW;
                            Vector128<float> vWpy = MathSimd.Fmadd4(vB0, Vector128.Create(st.WyOw0),
                                                    MathSimd.Fmadd4(vB1, Vector128.Create(st.WyOw1), vB2 * Vector128.Create(st.WyOw2))) * vW;
                            Vector128<float> vWpz = MathSimd.Fmadd4(vB0, Vector128.Create(st.WzOw0),
                                                    MathSimd.Fmadd4(vB1, Vector128.Create(st.WzOw1), vB2 * Vector128.Create(st.WzOw2))) * vW;

                            Vector128<float> vNx = MathSimd.Fmadd4(vB0, Vector128.Create(st.NxOw0),
                                                   MathSimd.Fmadd4(vB1, Vector128.Create(st.NxOw1), vB2 * Vector128.Create(st.NxOw2))) * vW;
                            Vector128<float> vNy = MathSimd.Fmadd4(vB0, Vector128.Create(st.NyOw0),
                                                   MathSimd.Fmadd4(vB1, Vector128.Create(st.NyOw1), vB2 * Vector128.Create(st.NyOw2))) * vW;
                            Vector128<float> vNz = MathSimd.Fmadd4(vB0, Vector128.Create(st.NzOw0),
                                                   MathSimd.Fmadd4(vB1, Vector128.Create(st.NzOw1), vB2 * Vector128.Create(st.NzOw2))) * vW;
                            {
                                Vector128<float> len2 = MathSimd.Dot3_4(vNx, vNy, vNz, vNx, vNy, vNz);
                                Vector128<float> ok = Vector128.GreaterThan(len2, vEpsN);
                                Vector128<float> inv = MathSimd.Rsqrt4(Vector128.Max(len2, vEpsN));
                                vNx = MathSimd.Select4(ok, vNx * inv, vZero);
                                vNy = MathSimd.Select4(ok, vNy * inv, vOne);
                                vNz = MathSimd.Select4(ok, vNz * inv, vZero);
                            }

                            if (TShader.HasNormal)
                            {
                                Vector128<float> vTnx = Vector128.Create(qtnx);
                                Vector128<float> vTny = Vector128.Create(qtny);
                                Vector128<float> vTnz = Vector128.Create(qtnz);

                                Vector128<float> vTx = MathSimd.Fmadd4(vB0, Vector128.Create(st.TxOw0),
                                                       MathSimd.Fmadd4(vB1, Vector128.Create(st.TxOw1), vB2 * Vector128.Create(st.TxOw2))) * vW;
                                Vector128<float> vTy = MathSimd.Fmadd4(vB0, Vector128.Create(st.TyOw0),
                                                       MathSimd.Fmadd4(vB1, Vector128.Create(st.TyOw1), vB2 * Vector128.Create(st.TyOw2))) * vW;
                                Vector128<float> vTz = MathSimd.Fmadd4(vB0, Vector128.Create(st.TzOw0),
                                                       MathSimd.Fmadd4(vB1, Vector128.Create(st.TzOw1), vB2 * Vector128.Create(st.TzOw2))) * vW;

                                Vector128<float> ndt = MathSimd.Dot3_4(vNx, vNy, vNz, vTx, vTy, vTz);
                                Vector128<float> negNdt = vNegOne * ndt;
                                vTx = MathSimd.Fmadd4(negNdt, vNx, vTx);
                                vTy = MathSimd.Fmadd4(negNdt, vNy, vTy);
                                vTz = MathSimd.Fmadd4(negNdt, vNz, vTz);
                                {
                                    Vector128<float> len2 = MathSimd.Dot3_4(vTx, vTy, vTz, vTx, vTy, vTz);
                                    Vector128<float> ok = Vector128.GreaterThan(len2, vEpsN);
                                    Vector128<float> inv = MathSimd.Rsqrt4(Vector128.Max(len2, vEpsN));
                                    vTx = MathSimd.Select4(ok, vTx * inv, vZero);
                                    vTy = MathSimd.Select4(ok, vTy * inv, vOne);
                                    vTz = MathSimd.Select4(ok, vTz * inv, vZero);
                                }

                                Vector128<float> vBx = (vNy * vTz - vNz * vTy) * vTanW;
                                Vector128<float> vBy = (vNz * vTx - vNx * vTz) * vTanW;
                                Vector128<float> vBz = (vNx * vTy - vNy * vTx) * vTanW;

                                Vector128<float> pnx = MathSimd.Fmadd4(vTx, vTnx, MathSimd.Fmadd4(vBx, vTny, vNx * vTnz));
                                Vector128<float> pny = MathSimd.Fmadd4(vTy, vTnx, MathSimd.Fmadd4(vBy, vTny, vNy * vTnz));
                                Vector128<float> pnz = MathSimd.Fmadd4(vTz, vTnx, MathSimd.Fmadd4(vBz, vTny, vNz * vTnz));
                                {
                                    Vector128<float> len2 = MathSimd.Dot3_4(pnx, pny, pnz, pnx, pny, pnz);
                                    Vector128<float> ok = Vector128.GreaterThan(len2, vEpsN);
                                    Vector128<float> inv = MathSimd.Rsqrt4(Vector128.Max(len2, vEpsN));
                                    vNx = MathSimd.Select4(ok, pnx * inv, vZero);
                                    vNy = MathSimd.Select4(ok, pny * inv, vOne);
                                    vNz = MathSimd.Select4(ok, pnz * inv, vZero);
                                }
                            }

                            // 4-wide hemisphere ambient
                            Vector128<float> vHemi = MathSimd.Fmadd4(vNy, vHalf, vHalf);
                            Vector128<float> vOutR = vLr * MathSimd.Fmadd4(Vector128.Create(0.14f), vHemi, Vector128.Create(0.10f));
                            Vector128<float> vOutG = vLg * MathSimd.Fmadd4(Vector128.Create(0.15f), vHemi, Vector128.Create(0.11f));
                            Vector128<float> vOutB = vLb * MathSimd.Fmadd4(Vector128.Create(0.16f), vHemi, Vector128.Create(0.14f));

                            // 4-wide view vector V = normalize(camPos - wp)
                            Vector128<float> vVx = vCamX - vWpx;
                            Vector128<float> vVy = vCamY - vWpy;
                            Vector128<float> vVz = vCamZ - vWpz;
                            {
                                Vector128<float> len2 = MathSimd.Dot3_4(vVx, vVy, vVz, vVx, vVy, vVz);
                                Vector128<float> ok = Vector128.GreaterThan(len2, vEpsN);
                                Vector128<float> inv = MathSimd.Rsqrt4(Vector128.Max(len2, vEpsN));
                                vVx = MathSimd.Select4(ok, vVx * inv, vZero);
                                vVy = MathSimd.Select4(ok, vVy * inv, vOne);
                                vVz = MathSimd.Select4(ok, vVz * inv, vZero);
                            }

                            // 4-wide Blinn-Phong lighting (pre-partitioned directional & point loops)
                            int dirCount = _curDirLightCount;
                            for (int li = 0; li < dirCount; li++)
                            {
                                ref readonly PreparedLight lgt = ref _dirLights[li];
                                Vector128<float> vLx = Vector128.Create(lgt.Px);
                                Vector128<float> vLy = Vector128.Create(lgt.Py);
                                Vector128<float> vLz = Vector128.Create(lgt.Pz);
                                Vector128<float> vAtten = Vector128.Create(lgt.Intensity);

                                Vector128<float> vNdl = Vector128.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vLx, vLy, vLz));
                                Vector128<float> vLit = Vector128.GreaterThan(vNdl, vZero);
                                if (vLit.ExtractMostSignificantBits() != 0)
                                {
                                    Vector128<float> vHx = vLx + vVx;
                                    Vector128<float> vHy = vLy + vVy;
                                    Vector128<float> vHz = vLz + vVz;
                                    Vector128<float> hlen2 = MathSimd.Dot3_4(vHx, vHy, vHz, vHx, vHy, vHz);
                                    Vector128<float> hok = Vector128.GreaterThan(hlen2, vEpsN);
                                    Vector128<float> hinv = MathSimd.Rsqrt4(Vector128.Max(hlen2, vEpsN));
                                    vHx = MathSimd.Select4(hok, vHx * hinv, vZero);
                                    vHy = MathSimd.Select4(hok, vHy * hinv, vOne);
                                    vHz = MathSimd.Select4(hok, vHz * hinv, vZero);

                                    Vector128<float> vNdh = Vector128.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vHx, vHy, vHz));
                                    Vector128<float> vSpec = vNdh * vNdh;
                                    vSpec *= vSpec;
                                    vSpec *= vSpec;
                                    vSpec *= vSpec;
                                    vSpec *= vSpec;
                                    vSpec *= vSpecS;

                                    Vector128<float> vDiff = vNdl * vAtten;
                                    Vector128<float> vSp = vLit & (vSpec * vAtten);

                                    vOutR = MathSimd.Fmadd4(MathSimd.Fmadd4(vLr, vDiff, vSp), Vector128.Create(lgt.Cr), vOutR);
                                    vOutG = MathSimd.Fmadd4(MathSimd.Fmadd4(vLg, vDiff, vSp), Vector128.Create(lgt.Cg), vOutG);
                                    vOutB = MathSimd.Fmadd4(MathSimd.Fmadd4(vLb, vDiff, vSp), Vector128.Create(lgt.Cb), vOutB);
                                }
                            }

                            int ptCount = _curPtLightCount;
                            for (int li = 0; li < ptCount; li++)
                            {
                                ref readonly PreparedLight lgt = ref _ptLights[li];
                                Vector128<float> tlx = Vector128.Create(lgt.Px) - vWpx;
                                Vector128<float> tly = Vector128.Create(lgt.Py) - vWpy;
                                Vector128<float> tlz = Vector128.Create(lgt.Pz) - vWpz;
                                Vector128<float> d2 = MathSimd.Dot3_4(tlx, tly, tlz, tlx, tly, tlz) + vD2Off;
                                Vector128<float> inv = MathSimd.Rsqrt4(d2);
                                Vector128<float> vLx = tlx * inv;
                                Vector128<float> vLy = tly * inv;
                                Vector128<float> vLz = tlz * inv;
                                Vector128<float> vAtten = Vector128.Create(lgt.Intensity) / d2;

                                Vector128<float> vNdl = Vector128.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vLx, vLy, vLz));
                                Vector128<float> vLit = Vector128.GreaterThan(vNdl, vZero);
                                if (vLit.ExtractMostSignificantBits() != 0)
                                {
                                    Vector128<float> vHx = vLx + vVx;
                                    Vector128<float> vHy = vLy + vVy;
                                    Vector128<float> vHz = vLz + vVz;
                                    Vector128<float> hlen2 = MathSimd.Dot3_4(vHx, vHy, vHz, vHx, vHy, vHz);
                                    Vector128<float> hok = Vector128.GreaterThan(hlen2, vEpsN);
                                    Vector128<float> hinv = MathSimd.Rsqrt4(Vector128.Max(hlen2, vEpsN));
                                    vHx = MathSimd.Select4(hok, vHx * hinv, vZero);
                                    vHy = MathSimd.Select4(hok, vHy * hinv, vOne);
                                    vHz = MathSimd.Select4(hok, vHz * hinv, vZero);

                                    Vector128<float> vNdh = Vector128.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vHx, vHy, vHz));
                                    Vector128<float> vSpec = vNdh * vNdh;
                                    vSpec *= vSpec;
                                    vSpec *= vSpec;
                                    vSpec *= vSpec;
                                    vSpec *= vSpec;
                                    vSpec *= vSpecS;

                                    Vector128<float> vDiff = vNdl * vAtten;
                                    Vector128<float> vSp = vLit & (vSpec * vAtten);

                                    vOutR = MathSimd.Fmadd4(MathSimd.Fmadd4(vLr, vDiff, vSp), Vector128.Create(lgt.Cr), vOutR);
                                    vOutG = MathSimd.Fmadd4(MathSimd.Fmadd4(vLg, vDiff, vSp), Vector128.Create(lgt.Cg), vOutG);
                                    vOutB = MathSimd.Fmadd4(MathSimd.Fmadd4(vLb, vDiff, vSp), Vector128.Create(lgt.Cb), vOutB);
                                }
                            }

                            vOutR.CopyTo(orA);
                            vOutG.CopyTo(ogA);
                            vOutB.CopyTo(obA);

                            for (int p = 0; p < 4; p++)
                            {
                                if ((mask & (1u << p)) == 0) continue;
                                float outR = orA[p], outG = ogA[p], outB = obA[p];
                                if (TShader.HasEmiss)
                                {
                                    ref readonly TextureMip emip = ref scene.Textures[mat.EmissiveTex].Mips[0];
                                    TexSample es = SampleMipBilinear(blobU32, in emip, qu[p], qv[p]);
                                    outR += es.R * es.R;
                                    outG += es.G * es.G;
                                    outB += es.B * es.B;
                                }
                                int pidx = qpidx[p];
                                depth[pidx] = qz[p];
                                cr[pidx] = outR;
                                cg[pidx] = outG;
                                cb[pidx] = outB;
                            }
                        }
                    }
                }

                b0Cur += step0X * 2.0f;
                b1Cur += step1X * 2.0f;
            }
            rowB0 += step0Y * 2.0f;
            rowB1 += step1Y * 2.0f;
        }
    }

    private const uint VisEmpty = 0xFFFFFFFFu;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ComputeTileMaxZ(ReadOnlySpan<float> depth, int tw, int th)
    {
        float maxZ = 0.0f;
        if (Vector512.IsHardwareAccelerated && tw == TileSize)
        {
            Vector512<float> vMax = Vector512<float>.Zero;
            for (int ly = 0; ly < th; ly++)
            {
                int row = ly << 5;
                vMax = Vector512.Max(vMax, Vector512.Create<float>(depth.Slice(row, 16)));
                vMax = Vector512.Max(vMax, Vector512.Create<float>(depth.Slice(row + 16, 16)));
            }
            Span<float> tmp = stackalloc float[16];
            vMax.CopyTo(tmp);
            for (int i = 0; i < 16; i++)
                if (tmp[i] > maxZ) maxZ = tmp[i];
            return maxZ;
        }
        if (Vector256.IsHardwareAccelerated && tw == TileSize)
        {
            Vector256<float> vMax = Vector256<float>.Zero;
            for (int ly = 0; ly < th; ly++)
            {
                int row = ly << 5;
                vMax = Vector256.Max(vMax, Vector256.Create<float>(depth.Slice(row, 8)));
                vMax = Vector256.Max(vMax, Vector256.Create<float>(depth.Slice(row + 8, 8)));
                vMax = Vector256.Max(vMax, Vector256.Create<float>(depth.Slice(row + 16, 8)));
                vMax = Vector256.Max(vMax, Vector256.Create<float>(depth.Slice(row + 24, 8)));
            }
            Span<float> tmp = stackalloc float[8];
            vMax.CopyTo(tmp);
            for (int i = 0; i < 8; i++)
                if (tmp[i] > maxZ) maxZ = tmp[i];
            return maxZ;
        }
        for (int ly = 0; ly < th; ly++)
        {
            int row = ly << 5;
            for (int lx = 0; lx < tw; lx++)
                if (depth[row + lx] > maxZ) maxZ = depth[row + lx];
        }
        return maxZ;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void VisWriteTri<TShader>(
        Scene scene,
        ReadOnlySpan<uint> blobU32,
        in ScreenTri st,
        in Material mat,
        uint visId,
        TileScratch ts,
        Span<float> depth,
        Span<uint> vis,
        int tMinX, int tMaxX, int tMinY, int tMaxY,
        ref int unfilled)
        where TShader : struct, IShaderFlags
    {
        if (TShader.AlphaCut && !TShader.HasAlbedo && mat.BaseColor3 < 0.5f) return;

        int x0 = MathSimd.MaxI(st.MinX, tMinX) & ~1;
        int x1 = MathSimd.MinI(st.MaxX, tMaxX);
        int y0 = MathSimd.MaxI(st.MinY, tMinY) & ~1;
        int y1 = MathSimd.MinI(st.MaxY, tMaxY);
        if (x0 > x1 || y0 > y1) return;

        float invArea = st.InvArea;
        float step0X = (st.Sy1 - st.Sy2) * invArea;
        float step0Y = (st.Sx2 - st.Sx1) * invArea;
        float step1X = (st.Sy2 - st.Sy0) * invArea;
        float step1Y = (st.Sx0 - st.Sx2) * invArea;
        float startPx = x0 + 0.5f, startPy = y0 + 0.5f;
        float rowB0 = EdgeFn(st.Sx1, st.Sy1, st.Sx2, st.Sy2, startPx, startPy) * invArea;
        float rowB1 = EdgeFn(st.Sx2, st.Sy2, st.Sx0, st.Sy0, startPx, startPy) * invArea;

        Vector128<float> qOff0 = Vector128.Create(0.0f, step0X, step0Y, step0X + step0Y);
        Vector128<float> qOff1 = Vector128.Create(0.0f, step1X, step1Y, step1X + step1Y);
        Vector128<float> vZero = Vector128<float>.Zero;
        Vector128<float> vOne = Vector128<float>.One;
        Vector128<float> vSz0 = Vector128.Create(st.Sz0);
        Vector128<float> vSz1 = Vector128.Create(st.Sz1);
        Vector128<float> vSz2 = Vector128.Create(st.Sz2);
        bool enableAniso = _curEnableAniso;

        void ProcessQuad(
            int qx, int qy, float b0Cur, float b1Cur, uint boundMask, bool trivialIn,
            in ScreenTri triRef, int matAlbedoTex, float matBaseA,
            ReadOnlySpan<uint> blob, TileScratch scratch, Span<float> dSpan, Span<uint> vSpan, ref int unf)
        {
            float[] qz = scratch.Qz;
            float[] qu = scratch.Qu;
            float[] qv = scratch.Qv;
            int[] qpidx = scratch.Qpidx;
            Vector128<float> vB0 = Vector128.Create(b0Cur) + qOff0;
            Vector128<float> vB1 = Vector128.Create(b1Cur) + qOff1;
            Vector128<float> vB2 = vOne - vB0 - vB1;
            uint mask = boundMask;
            if (!trivialIn)
            {
                Vector128<float> vCov =
                    Vector128.GreaterThanOrEqual(vB0, vZero) &
                    Vector128.GreaterThanOrEqual(vB1, vZero) &
                    Vector128.GreaterThanOrEqual(vB2, vZero);
                mask &= vCov.ExtractMostSignificantBits();
                if (mask == 0) return;
            }
            Vector128<float> vZ = MathSimd.Fmadd4(vB0, vSz0, MathSimd.Fmadd4(vB1, vSz1, vB2 * vSz2));
            vZ.CopyTo(qz);
            int row0 = (qy - tMinY) << 5;
            int row1 = row0 + TileSize;
            qpidx[0] = row0 + (qx - tMinX);
            qpidx[1] = qpidx[0] + 1;
            qpidx[2] = row1 + (qx - tMinX);
            qpidx[3] = qpidx[2] + 1;

            if (TShader.AlphaCut && TShader.HasAlbedo)
            {
                uint survive = 0;
                for (int p = 0; p < 4; p++)
                {
                    if ((mask & (1u << p)) == 0) continue;
                    float z = qz[p];
                    if (z >= 0.0f && z <= 1.0f && z < dSpan[qpidx[p]]) survive |= 1u << p;
                }
                if (survive == 0) return;
                Vector128<float> vInvW = MathSimd.Fmadd4(vB0, Vector128.Create(triRef.InvW0),
                                         MathSimd.Fmadd4(vB1, Vector128.Create(triRef.InvW1), vB2 * Vector128.Create(triRef.InvW2)));
                Vector128<float> vW = Sse.IsSupported
                    ? Sse.Reciprocal(vInvW) * (Vector128.Create(2.0f) - vInvW * Sse.Reciprocal(vInvW))
                    : vOne / vInvW;
                Vector128<float> vU = MathSimd.Fmadd4(vB0, Vector128.Create(triRef.UOw0),
                                      MathSimd.Fmadd4(vB1, Vector128.Create(triRef.UOw1), vB2 * Vector128.Create(triRef.UOw2))) * vW;
                Vector128<float> vV = MathSimd.Fmadd4(vB0, Vector128.Create(triRef.VOw0),
                                      MathSimd.Fmadd4(vB1, Vector128.Create(triRef.VOw1), vB2 * Vector128.Create(triRef.VOw2))) * vW;
                vU.CopyTo(qu); vV.CopyTo(qv);
                ref readonly Texture atex = ref scene.Textures[matAlbedoTex];
                AnisoParams ap = ComputeAnisoParams(in atex, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], enableAniso);
                while (survive != 0)
                {
                    int p = BitOperations.TrailingZeroCount(survive);
                    survive &= survive - 1u;
                    TexSample s = SampleTextureAnisoFast(blob, in atex, in ap, qu[p], qv[p]);
                    if (s.A * matBaseA < 0.5f) continue;
                    int pidx = qpidx[p];
                    if (unf != 0 && dSpan[pidx] == 1.0f) unf--;
                    dSpan[pidx] = qz[p];
                    vSpan[pidx] = visId;
                }
            }
            else
            {
                while (mask != 0)
                {
                    int p = BitOperations.TrailingZeroCount(mask);
                    mask &= mask - 1u;
                    float z = qz[p];
                    int pidx = qpidx[p];
                    if (z >= 0.0f && z <= 1.0f && z < dSpan[pidx])
                    {
                        if (unf != 0 && dSpan[pidx] == 1.0f) unf--;
                        dSpan[pidx] = z;
                        vSpan[pidx] = visId;
                    }
                }
            }
        }

        int mAlbedo = mat.AlbedoTex;
        float mBaseA = mat.BaseColor3;
        Vector512<float> vStep0_4x4 = Vector512.FusedMultiplyAdd(Vector512.Create(step0X), V16Dx, Vector512.Create(step0Y) * V16Dy);
        Vector512<float> vStep1_4x4 = Vector512.FusedMultiplyAdd(Vector512.Create(step1X), V16Dx, Vector512.Create(step1Y) * V16Dy);
        Vector512<float> vOne16 = Vector512<float>.One;
        Vector512<float> vZero16 = Vector512<float>.Zero;
        Vector512<float> vSz0_16 = Vector512.Create(st.Sz0);
        Vector512<float> vSz1_16 = Vector512.Create(st.Sz1);
        Vector512<float> vSz2_16 = Vector512.Create(st.Sz2);

        void ProcessBlock4x4Opaque(int bx, int by, int bxEnd, int byEnd, float b0Cur, float b1Cur, bool trivialIn, Span<float> dSpan, Span<uint> vSpan, ref int unf)
        {
            Vector512<float> vb0 = Vector512.Create(b0Cur) + vStep0_4x4;
            Vector512<float> vb1 = Vector512.Create(b1Cur) + vStep1_4x4;
            Vector512<float> vb2 = vOne16 - vb0 - vb1;
            uint mask = Block4x4BoundMask(bxEnd - bx + 1, byEnd - by + 1);
            if (!trivialIn)
            {
                Vector512<float> vIn = Vector512.GreaterThanOrEqual(vb0, vZero16)
                                     & Vector512.GreaterThanOrEqual(vb1, vZero16)
                                     & Vector512.GreaterThanOrEqual(vb2, vZero16);
                mask &= (uint)vIn.ExtractMostSignificantBits();
                if (mask == 0u) return;
            }
            Vector512<float> vz = Vector512.FusedMultiplyAdd(vb0, vSz0_16, Vector512.FusedMultiplyAdd(vb1, vSz1_16, vb2 * vSz2_16));
            int lx = bx - tMinX;
            int ly = by - tMinY;
            int baseOff = (ly << 5) + lx;
            Vector512<float> vOldZ = Load4x4F32(dSpan, baseOff, TileSize, ts.B16Tmp);
            Vector512<float> vPass = Vector512.LessThan(vz, vOldZ)
                                   & Vector512.GreaterThanOrEqual(vz, vZero16)
                                   & Vector512.LessThanOrEqual(vz, vOne16);
            uint pass = mask & (uint)vPass.ExtractMostSignificantBits();
            if (pass == 0u) return;
            if (unf != 0)
            {
                uint wasEmpty = pass & (uint)Vector512.Equals(vOldZ, vOne16).ExtractMostSignificantBits();
                unf -= BitOperations.PopCount(wasEmpty);
            }
            vz.CopyTo(ts.B16Tmp);
            while (pass != 0u)
            {
                int p = BitOperations.TrailingZeroCount(pass);
                pass &= pass - 1u;
                int pidx = baseOff + ((p >> 2) << 5) + (p & 3);
                dSpan[pidx] = ts.B16Tmp[p];
                vSpan[pidx] = visId;
            }
        }

        bool useOpaque16 = !(TShader.AlphaCut && TShader.HasAlbedo) && Vector512.IsHardwareAccelerated;

        if ((x1 - x0) >= 7 && (y1 - y0) >= 7)
        {
            float blockRowB0 = rowB0, blockRowB1 = rowB1;
            for (int by = y0; by <= y1; by += 8)
            {
                int byEnd = MathSimd.MinI(by + 7, y1);
                float dy = byEnd - by;
                float blkB0 = blockRowB0, blkB1 = blockRowB1;
                for (int bx = x0; bx <= x1; bx += 8)
                {
                    int bxEnd = MathSimd.MinI(bx + 7, x1);
                    float dx = bxEnd - bx;
                    float c00_0 = blkB0, c00_1 = blkB1, c00_2 = 1.0f - c00_0 - c00_1;
                    float c10_0 = blkB0 + step0X * dx, c10_1 = blkB1 + step1X * dx, c10_2 = 1.0f - c10_0 - c10_1;
                    float c01_0 = blkB0 + step0Y * dy, c01_1 = blkB1 + step1Y * dy, c01_2 = 1.0f - c01_0 - c01_1;
                    float c11_0 = c10_0 + step0Y * dy, c11_1 = c10_1 + step1Y * dy, c11_2 = 1.0f - c11_0 - c11_1;
                    if ((c00_0 < 0.0f && c10_0 < 0.0f && c01_0 < 0.0f && c11_0 < 0.0f) ||
                        (c00_1 < 0.0f && c10_1 < 0.0f && c01_1 < 0.0f && c11_1 < 0.0f) ||
                        (c00_2 < 0.0f && c10_2 < 0.0f && c01_2 < 0.0f && c11_2 < 0.0f))
                    {
                        blkB0 += step0X * 8.0f; blkB1 += step1X * 8.0f; continue;
                    }
                    bool trivialIn =
                        (c00_0 >= 0.0f && c10_0 >= 0.0f && c01_0 >= 0.0f && c11_0 >= 0.0f) &&
                        (c00_1 >= 0.0f && c10_1 >= 0.0f && c01_1 >= 0.0f && c11_1 >= 0.0f) &&
                        (c00_2 >= 0.0f && c10_2 >= 0.0f && c01_2 >= 0.0f && c11_2 >= 0.0f);
                    if (useOpaque16)
                    {
                        float rb0 = blkB0, rb1 = blkB1;
                        for (int qy = by; qy <= byEnd; qy += 4)
                        {
                            float b0Cur = rb0, b1Cur = rb1;
                            for (int qx = bx; qx <= bxEnd; qx += 4)
                            {
                                ProcessBlock4x4Opaque(qx, qy, bxEnd, byEnd, b0Cur, b1Cur, trivialIn, depth, vis, ref unfilled);
                                b0Cur += step0X * 4.0f; b1Cur += step1X * 4.0f;
                            }
                            rb0 += step0Y * 4.0f; rb1 += step1Y * 4.0f;
                        }
                    }
                    else
                    {
                        float rb0 = blkB0, rb1 = blkB1;
                        for (int qy = by; qy <= byEnd; qy += 2)
                        {
                            uint yMask = qy + 1 <= byEnd ? 0xFu : 0x3u;
                            float b0Cur = rb0, b1Cur = rb1;
                            for (int qx = bx; qx <= bxEnd; qx += 2)
                            {
                                uint xMask = qx + 1 <= bxEnd ? 0xFu : 0x5u;
                                ProcessQuad(qx, qy, b0Cur, b1Cur, xMask & yMask, trivialIn, in st, mAlbedo, mBaseA, blobU32, ts, depth, vis, ref unfilled);
                                b0Cur += step0X * 2.0f; b1Cur += step1X * 2.0f;
                            }
                            rb0 += step0Y * 2.0f; rb1 += step1Y * 2.0f;
                        }
                    }
                    blkB0 += step0X * 8.0f; blkB1 += step1X * 8.0f;
                }
                blockRowB0 += step0Y * 8.0f; blockRowB1 += step1Y * 8.0f;
            }
            return;
        }

        if (useOpaque16 && ((x1 - x0) >= 2 || (y1 - y0) >= 2))
        {
            float rb0 = rowB0, rb1 = rowB1;
            for (int qy = y0; qy <= y1; qy += 4)
            {
                float b0Cur = rb0, b1Cur = rb1;
                for (int qx = x0; qx <= x1; qx += 4)
                {
                    ProcessBlock4x4Opaque(qx, qy, x1, y1, b0Cur, b1Cur, false, depth, vis, ref unfilled);
                    b0Cur += step0X * 4.0f; b1Cur += step1X * 4.0f;
                }
                rb0 += step0Y * 4.0f; rb1 += step1Y * 4.0f;
            }
            return;
        }

        for (int qy = y0; qy <= y1; qy += 2)
        {
            uint yMask = qy + 1 <= y1 ? 0xFu : 0x3u;
            float b0Cur = rowB0, b1Cur = rowB1;
            for (int qx = x0; qx <= x1; qx += 2)
            {
                uint xMask = qx + 1 <= x1 ? 0xFu : 0x5u;
                ProcessQuad(qx, qy, b0Cur, b1Cur, xMask & yMask, false, in st, mAlbedo, mBaseA, blobU32, ts, depth, vis, ref unfilled);
                b0Cur += step0X * 2.0f; b1Cur += step1X * 2.0f;
            }
            rowB0 += step0Y * 2.0f; rowB1 += step1Y * 2.0f;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ShadeVisQuad<TShader>(
        Scene scene,
        ReadOnlySpan<uint> blobU32,
        in ScreenTri st,
        in Material mat,
        TileScratch ts,
        int qx, int qy, int tMinX, int tMinY, uint mask,
        Span<float> dstR, Span<float> dstG, Span<float> dstB)
        where TShader : struct, IShaderFlags
    {
        float invArea = st.InvArea;
        float step0X = (st.Sy1 - st.Sy2) * invArea;
        float step0Y = (st.Sx2 - st.Sx1) * invArea;
        float step1X = (st.Sy2 - st.Sy0) * invArea;
        float step1Y = (st.Sx0 - st.Sx2) * invArea;
        float px0 = qx + 0.5f, py0 = qy + 0.5f;
        float b0_0 = EdgeFn(st.Sx1, st.Sy1, st.Sx2, st.Sy2, px0, py0) * invArea;
        float b1_0 = EdgeFn(st.Sx2, st.Sy2, st.Sx0, st.Sy0, px0, py0) * invArea;

        Vector128<float> vB0 = Vector128.Create(b0_0) + Vector128.Create(0.0f, step0X, step0Y, step0X + step0Y);
        Vector128<float> vB1 = Vector128.Create(b1_0) + Vector128.Create(0.0f, step1X, step1Y, step1X + step1Y);
        Vector128<float> vOne = Vector128<float>.One;
        Vector128<float> vZero = Vector128<float>.Zero;
        Vector128<float> vHalf = Vector128.Create(0.5f);
        Vector128<float> vEpsN = Vector128.Create(1e-12f);
        Vector128<float> vNegOne = Vector128.Create(-1.0f);
        Vector128<float> vSpecS = Vector128.Create(0.22f);
        Vector128<float> vD2Off = Vector128.Create(0.25f);
        Vector128<float> vB2 = vOne - vB0 - vB1;

        Vector128<float> vInvW = MathSimd.Fmadd4(vB0, Vector128.Create(st.InvW0),
                                 MathSimd.Fmadd4(vB1, Vector128.Create(st.InvW1), vB2 * Vector128.Create(st.InvW2)));
        Vector128<float> vW = Sse.IsSupported
            ? Sse.Reciprocal(vInvW) * (Vector128.Create(2.0f) - vInvW * Sse.Reciprocal(vInvW))
            : vOne / vInvW;

        float[] qu = ts.Qu;
        float[] qv = ts.Qv;
        float[] qlr = ts.Qlr;
        float[] qlg = ts.Qlg;
        float[] qlb = ts.Qlb;
        float[] qtnx = ts.Qtnx;
        float[] qtny = ts.Qtny;
        float[] qtnz = ts.Qtnz;
        float[] orA = ts.OrA;
        float[] ogA = ts.OgA;
        float[] obA = ts.ObA;

        Vector128<float> vU = MathSimd.Fmadd4(vB0, Vector128.Create(st.UOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.UOw1), vB2 * Vector128.Create(st.UOw2))) * vW;
        Vector128<float> vV = MathSimd.Fmadd4(vB0, Vector128.Create(st.VOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.VOw1), vB2 * Vector128.Create(st.VOw2))) * vW;
        vU.CopyTo(qu); vV.CopyTo(qv);

        AnisoParams ap = default;
        int normMip = 0;
        if (TShader.HasAlbedo)
        {
            ref readonly Texture atex = ref scene.Textures[mat.AlbedoTex];
            ap = ComputeAnisoParams(in atex, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], _curEnableAniso);
            if (TShader.HasNormal)
            {
                int nmax = scene.Textures[mat.NormalTex].MipCount - 1;
                normMip = ap.MipIdx > nmax ? nmax : ap.MipIdx;
            }
        }
        else if (TShader.HasNormal)
        {
            ref readonly Texture ntex = ref scene.Textures[mat.NormalTex];
            ap = ComputeAnisoParams(in ntex, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], _curEnableAniso);
            int nmax = ntex.MipCount - 1;
            normMip = ap.MipIdx > nmax ? nmax : ap.MipIdx;
        }

        for (int p = 0; p < 4; p++)
        {
            if ((mask & (1u << p)) == 0)
            {
                qlr[p] = qlg[p] = qlb[p] = qtnx[p] = qtny[p] = 0.0f;
                qtnz[p] = 1.0f;
                continue;
            }
            if (TShader.HasAlbedo)
            {
                ref readonly Texture atex = ref scene.Textures[mat.AlbedoTex];
                TexSample s = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[p], qv[p]);
                float r = s.R * mat.BaseColor0, g = s.G * mat.BaseColor1, b = s.B * mat.BaseColor2;
                qlr[p] = r * r; qlg[p] = g * g; qlb[p] = b * b;
            }
            else
            {
                qlr[p] = mat.BaseColor0 * mat.BaseColor0;
                qlg[p] = mat.BaseColor1 * mat.BaseColor1;
                qlb[p] = mat.BaseColor2 * mat.BaseColor2;
            }
            if (TShader.HasNormal)
            {
                ref readonly TextureMip nmip = ref scene.Textures[mat.NormalTex].Mips[normMip];
                TexSample ns = SampleMipBilinear(blobU32, in nmip, qu[p], qv[p]);
                qtnx[p] = ns.R * 2.0f - 1.0f; qtny[p] = ns.G * 2.0f - 1.0f; qtnz[p] = ns.B * 2.0f - 1.0f;
            }
        }

        Vector128<float> vLr = Vector128.Create(qlr);
        Vector128<float> vLg = Vector128.Create(qlg);
        Vector128<float> vLb = Vector128.Create(qlb);

        Vector128<float> vWpx = MathSimd.Fmadd4(vB0, Vector128.Create(st.WxOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.WxOw1), vB2 * Vector128.Create(st.WxOw2))) * vW;
        Vector128<float> vWpy = MathSimd.Fmadd4(vB0, Vector128.Create(st.WyOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.WyOw1), vB2 * Vector128.Create(st.WyOw2))) * vW;
        Vector128<float> vWpz = MathSimd.Fmadd4(vB0, Vector128.Create(st.WzOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.WzOw1), vB2 * Vector128.Create(st.WzOw2))) * vW;

        Vector128<float> vNx = MathSimd.Fmadd4(vB0, Vector128.Create(st.NxOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.NxOw1), vB2 * Vector128.Create(st.NxOw2))) * vW;
        Vector128<float> vNy = MathSimd.Fmadd4(vB0, Vector128.Create(st.NyOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.NyOw1), vB2 * Vector128.Create(st.NyOw2))) * vW;
        Vector128<float> vNz = MathSimd.Fmadd4(vB0, Vector128.Create(st.NzOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.NzOw1), vB2 * Vector128.Create(st.NzOw2))) * vW;
        {
            Vector128<float> len2 = MathSimd.Dot3_4(vNx, vNy, vNz, vNx, vNy, vNz);
            Vector128<float> ok = Vector128.GreaterThan(len2, vEpsN);
            Vector128<float> inv = MathSimd.Rsqrt4(Vector128.Max(len2, vEpsN));
            vNx = MathSimd.Select4(ok, vNx * inv, vZero); vNy = MathSimd.Select4(ok, vNy * inv, vOne); vNz = MathSimd.Select4(ok, vNz * inv, vZero);
        }

        if (TShader.HasNormal)
        {
            Vector128<float> vTnx = Vector128.Create(qtnx), vTny = Vector128.Create(qtny), vTnz = Vector128.Create(qtnz);
            Vector128<float> vTx = MathSimd.Fmadd4(vB0, Vector128.Create(st.TxOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.TxOw1), vB2 * Vector128.Create(st.TxOw2))) * vW;
            Vector128<float> vTy = MathSimd.Fmadd4(vB0, Vector128.Create(st.TyOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.TyOw1), vB2 * Vector128.Create(st.TyOw2))) * vW;
            Vector128<float> vTz = MathSimd.Fmadd4(vB0, Vector128.Create(st.TzOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st.TzOw1), vB2 * Vector128.Create(st.TzOw2))) * vW;
            Vector128<float> negNdt = vNegOne * MathSimd.Dot3_4(vNx, vNy, vNz, vTx, vTy, vTz);
            vTx = MathSimd.Fmadd4(negNdt, vNx, vTx); vTy = MathSimd.Fmadd4(negNdt, vNy, vTy); vTz = MathSimd.Fmadd4(negNdt, vNz, vTz);
            {
                Vector128<float> len2 = MathSimd.Dot3_4(vTx, vTy, vTz, vTx, vTy, vTz);
                Vector128<float> ok = Vector128.GreaterThan(len2, vEpsN);
                Vector128<float> inv = MathSimd.Rsqrt4(Vector128.Max(len2, vEpsN));
                vTx = MathSimd.Select4(ok, vTx * inv, vZero); vTy = MathSimd.Select4(ok, vTy * inv, vOne); vTz = MathSimd.Select4(ok, vTz * inv, vZero);
            }
            Vector128<float> vTanW = Vector128.Create(st.TanW);
            Vector128<float> vBx = (vNy * vTz - vNz * vTy) * vTanW;
            Vector128<float> vBy = (vNz * vTx - vNx * vTz) * vTanW;
            Vector128<float> vBz = (vNx * vTy - vNy * vTx) * vTanW;
            Vector128<float> pnx = MathSimd.Fmadd4(vTx, vTnx, MathSimd.Fmadd4(vBx, vTny, vNx * vTnz));
            Vector128<float> pny = MathSimd.Fmadd4(vTy, vTnx, MathSimd.Fmadd4(vBy, vTny, vNy * vTnz));
            Vector128<float> pnz = MathSimd.Fmadd4(vTz, vTnx, MathSimd.Fmadd4(vBz, vTny, vNz * vTnz));
            {
                Vector128<float> len2 = MathSimd.Dot3_4(pnx, pny, pnz, pnx, pny, pnz);
                Vector128<float> ok = Vector128.GreaterThan(len2, vEpsN);
                Vector128<float> inv = MathSimd.Rsqrt4(Vector128.Max(len2, vEpsN));
                vNx = MathSimd.Select4(ok, pnx * inv, vZero); vNy = MathSimd.Select4(ok, pny * inv, vOne); vNz = MathSimd.Select4(ok, pnz * inv, vZero);
            }
        }

        Vector128<float> vHemi = MathSimd.Fmadd4(vNy, vHalf, vHalf);
        Vector128<float> vOutR = vLr * MathSimd.Fmadd4(Vector128.Create(0.14f), vHemi, Vector128.Create(0.10f));
        Vector128<float> vOutG = vLg * MathSimd.Fmadd4(Vector128.Create(0.15f), vHemi, Vector128.Create(0.11f));
        Vector128<float> vOutB = vLb * MathSimd.Fmadd4(Vector128.Create(0.16f), vHemi, Vector128.Create(0.14f));

        Vector128<float> vVx = Vector128.Create(_curCamX) - vWpx;
        Vector128<float> vVy = Vector128.Create(_curCamY) - vWpy;
        Vector128<float> vVz = Vector128.Create(_curCamZ) - vWpz;
        {
            Vector128<float> len2 = MathSimd.Dot3_4(vVx, vVy, vVz, vVx, vVy, vVz);
            Vector128<float> ok = Vector128.GreaterThan(len2, vEpsN);
            Vector128<float> inv = MathSimd.Rsqrt4(Vector128.Max(len2, vEpsN));
            vVx = MathSimd.Select4(ok, vVx * inv, vZero); vVy = MathSimd.Select4(ok, vVy * inv, vOne); vVz = MathSimd.Select4(ok, vVz * inv, vZero);
        }

        int dirCount = _curDirLightCount;
        for (int li = 0; li < dirCount; li++)
        {
            ref readonly PreparedLight lgt = ref _dirLights[li];
            Vector128<float> vLx = Vector128.Create(lgt.Px), vLy = Vector128.Create(lgt.Py), vLz = Vector128.Create(lgt.Pz);
            Vector128<float> vAtten = Vector128.Create(lgt.Intensity);
            Vector128<float> vNdl = Vector128.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vLx, vLy, vLz));
            Vector128<float> vLit = Vector128.GreaterThan(vNdl, vZero);
            if (vLit.ExtractMostSignificantBits() != 0)
            {
                Vector128<float> vHx = vLx + vVx, vHy = vLy + vVy, vHz = vLz + vVz;
                Vector128<float> hlen2 = MathSimd.Dot3_4(vHx, vHy, vHz, vHx, vHy, vHz);
                Vector128<float> hok = Vector128.GreaterThan(hlen2, vEpsN);
                Vector128<float> hinv = MathSimd.Rsqrt4(Vector128.Max(hlen2, vEpsN));
                vHx = MathSimd.Select4(hok, vHx * hinv, vZero); vHy = MathSimd.Select4(hok, vHy * hinv, vOne); vHz = MathSimd.Select4(hok, vHz * hinv, vZero);
                Vector128<float> vNdh = Vector128.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vHx, vHy, vHz));
                Vector128<float> vSpec = vNdh * vNdh;
                vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpecS;
                Vector128<float> vDiff = vNdl * vAtten;
                Vector128<float> vSp = vLit & (vSpec * vAtten);
                vOutR = MathSimd.Fmadd4(MathSimd.Fmadd4(vLr, vDiff, vSp), Vector128.Create(lgt.Cr), vOutR);
                vOutG = MathSimd.Fmadd4(MathSimd.Fmadd4(vLg, vDiff, vSp), Vector128.Create(lgt.Cg), vOutG);
                vOutB = MathSimd.Fmadd4(MathSimd.Fmadd4(vLb, vDiff, vSp), Vector128.Create(lgt.Cb), vOutB);
            }
        }

        int ptCount = _curPtLightCount;
        for (int li = 0; li < ptCount; li++)
        {
            ref readonly PreparedLight lgt = ref _ptLights[li];
            Vector128<float> tlx = Vector128.Create(lgt.Px) - vWpx;
            Vector128<float> tly = Vector128.Create(lgt.Py) - vWpy;
            Vector128<float> tlz = Vector128.Create(lgt.Pz) - vWpz;
            Vector128<float> d2 = MathSimd.Dot3_4(tlx, tly, tlz, tlx, tly, tlz) + vD2Off;
            Vector128<float> inv = MathSimd.Rsqrt4(d2);
            Vector128<float> vLx = tlx * inv, vLy = tly * inv, vLz = tlz * inv;
            Vector128<float> vAtten = Vector128.Create(lgt.Intensity) / d2;
            Vector128<float> vNdl = Vector128.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vLx, vLy, vLz));
            Vector128<float> vLit = Vector128.GreaterThan(vNdl, vZero);
            if (vLit.ExtractMostSignificantBits() != 0)
            {
                Vector128<float> vHx = vLx + vVx, vHy = vLy + vVy, vHz = vLz + vVz;
                Vector128<float> hlen2 = MathSimd.Dot3_4(vHx, vHy, vHz, vHx, vHy, vHz);
                Vector128<float> hok = Vector128.GreaterThan(hlen2, vEpsN);
                Vector128<float> hinv = MathSimd.Rsqrt4(Vector128.Max(hlen2, vEpsN));
                vHx = MathSimd.Select4(hok, vHx * hinv, vZero); vHy = MathSimd.Select4(hok, vHy * hinv, vOne); vHz = MathSimd.Select4(hok, vHz * hinv, vZero);
                Vector128<float> vNdh = Vector128.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vHx, vHy, vHz));
                Vector128<float> vSpec = vNdh * vNdh;
                vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpecS;
                Vector128<float> vDiff = vNdl * vAtten;
                Vector128<float> vSp = vLit & (vSpec * vAtten);
                vOutR = MathSimd.Fmadd4(MathSimd.Fmadd4(vLr, vDiff, vSp), Vector128.Create(lgt.Cr), vOutR);
                vOutG = MathSimd.Fmadd4(MathSimd.Fmadd4(vLg, vDiff, vSp), Vector128.Create(lgt.Cg), vOutG);
                vOutB = MathSimd.Fmadd4(MathSimd.Fmadd4(vLb, vDiff, vSp), Vector128.Create(lgt.Cb), vOutB);
            }
        }

        vOutR.CopyTo(orA); vOutG.CopyTo(ogA); vOutB.CopyTo(obA);
        while (mask != 0)
        {
            int p = BitOperations.TrailingZeroCount(mask);
            mask &= mask - 1u;
            float outR = orA[p], outG = ogA[p], outB = obA[p];
            if (TShader.HasEmiss)
            {
                ref readonly TextureMip emip = ref scene.Textures[mat.EmissiveTex].Mips[0];
                TexSample es = SampleMipBilinear(blobU32, in emip, qu[p], qv[p]);
                outR += es.R * es.R; outG += es.G * es.G; outB += es.B * es.B;
            }
            int pidx = ((qy - tMinY + (p >> 1)) << 5) | (qx - tMinX + (p & 1));
            dstR[pidx] = outR; dstG[pidx] = outG; dstB[pidx] = outB;
        }
    }

    private void ShadeVisBlock4x4<TShader>(
        Scene scene,
        ReadOnlySpan<uint> blobU32,
        in ScreenTri st,
        in Material mat,
        TileScratch ts,
        int bx, int by, int tMinX, int tMinY,
        Span<float> dstR, Span<float> dstG, Span<float> dstB)
        where TShader : struct, IShaderFlags
    {
        float invArea = st.InvArea;
        float step0X = (st.Sy1 - st.Sy2) * invArea;
        float step0Y = (st.Sx2 - st.Sx1) * invArea;
        float step1X = (st.Sy2 - st.Sy0) * invArea;
        float step1Y = (st.Sx0 - st.Sx2) * invArea;
        float px0 = bx + 0.5f, py0 = by + 0.5f;
        float b0_0 = EdgeFn(st.Sx1, st.Sy1, st.Sx2, st.Sy2, px0, py0) * invArea;
        float b1_0 = EdgeFn(st.Sx2, st.Sy2, st.Sx0, st.Sy0, px0, py0) * invArea;

        Vector512<float> vB0 = Vector512.Create(b0_0) + Vector512.FusedMultiplyAdd(Vector512.Create(step0X), V16Dx, Vector512.Create(step0Y) * V16Dy);
        Vector512<float> vB1 = Vector512.Create(b1_0) + Vector512.FusedMultiplyAdd(Vector512.Create(step1X), V16Dx, Vector512.Create(step1Y) * V16Dy);
        Vector512<float> vOne = Vector512<float>.One;
        Vector512<float> vZero = Vector512<float>.Zero;
        Vector512<float> vHalf = Vector512.Create(0.5f);
        Vector512<float> vEpsN = Vector512.Create(1e-12f);
        Vector512<float> vNegOne = Vector512.Create(-1.0f);
        Vector512<float> vSpecS = Vector512.Create(0.22f);
        Vector512<float> vD2Off = Vector512.Create(0.25f);
        Vector512<float> vB2 = vOne - vB0 - vB1;

        Vector512<float> vInvW = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.InvW0),
                                 Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.InvW1), vB2 * Vector512.Create(st.InvW2)));
        Vector512<float> vW = vOne / vInvW;

        float[] qu = ts.B16U;
        float[] qv = ts.B16V;
        float[] qlr = ts.B16Lr;
        float[] qlg = ts.B16Lg;
        float[] qlb = ts.B16Lb;
        float[] qtnx = ts.B16Tnx;
        float[] qtny = ts.B16Tny;
        float[] qtnz = ts.B16Tnz;

        if (TShader.HasAlbedo || TShader.HasNormal || TShader.HasEmiss)
        {
            Vector512<float> vU = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.UOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.UOw1), vB2 * Vector512.Create(st.UOw2))) * vW;
            Vector512<float> vV = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.VOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.VOw1), vB2 * Vector512.Create(st.VOw2))) * vW;
            vU.CopyTo(qu); vV.CopyTo(qv);
        }

        Vector512<float> vLr, vLg, vLb;
        Vector512<float> vBcr = Vector512.Create(mat.BaseColor0);
        Vector512<float> vBcg = Vector512.Create(mat.BaseColor1);
        Vector512<float> vBcb = Vector512.Create(mat.BaseColor2);

        AnisoParams ap0 = default, ap1 = default, ap2 = default, ap3 = default;
        if (TShader.HasAlbedo)
        {
            ref readonly Texture atex = ref scene.Textures[mat.AlbedoTex];
            ap0 = ComputeAnisoParams(in atex, qu[1] - qu[0], qv[1] - qv[0], qu[4] - qu[0], qv[4] - qv[0], _curEnableAniso);
            ap1 = ComputeAnisoParams(in atex, qu[3] - qu[2], qv[3] - qv[2], qu[6] - qu[2], qv[6] - qv[2], _curEnableAniso);
            ap2 = ComputeAnisoParams(in atex, qu[9] - qu[8], qv[9] - qv[8], qu[12] - qu[8], qv[12] - qv[8], _curEnableAniso);
            ap3 = ComputeAnisoParams(in atex, qu[11] - qu[10], qv[11] - qv[10], qu[14] - qu[10], qv[14] - qv[10], _curEnableAniso);
            for (int q = 0; q < 4; q++)
            {
                ref readonly AnisoParams ap = ref (q == 0 ? ref ap0 : ref (q == 1 ? ref ap1 : ref (q == 2 ? ref ap2 : ref ap3)));
                int b = q == 0 ? 0 : q == 1 ? 2 : q == 2 ? 8 : 10;
                TexSample s0 = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[b], qv[b]);
                TexSample s1 = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[b + 1], qv[b + 1]);
                TexSample s2 = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[b + 4], qv[b + 4]);
                TexSample s3 = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[b + 5], qv[b + 5]);
                qlr[b] = s0.R; qlg[b] = s0.G; qlb[b] = s0.B;
                qlr[b + 1] = s1.R; qlg[b + 1] = s1.G; qlb[b + 1] = s1.B;
                qlr[b + 4] = s2.R; qlg[b + 4] = s2.G; qlb[b + 4] = s2.B;
                qlr[b + 5] = s3.R; qlg[b + 5] = s3.G; qlb[b + 5] = s3.B;
            }
            vLr = Vector512.Create(qlr) * vBcr; vLr *= vLr;
            vLg = Vector512.Create(qlg) * vBcg; vLg *= vLg;
            vLb = Vector512.Create(qlb) * vBcb; vLb *= vLb;
        }
        else
        {
            if (TShader.HasNormal)
            {
                ref readonly Texture ntex = ref scene.Textures[mat.NormalTex];
                ap0 = ComputeAnisoParams(in ntex, qu[1] - qu[0], qv[1] - qv[0], qu[4] - qu[0], qv[4] - qv[0], _curEnableAniso);
                ap1 = ComputeAnisoParams(in ntex, qu[3] - qu[2], qv[3] - qv[2], qu[6] - qu[2], qv[6] - qv[2], _curEnableAniso);
                ap2 = ComputeAnisoParams(in ntex, qu[9] - qu[8], qv[9] - qv[8], qu[12] - qu[8], qv[12] - qv[8], _curEnableAniso);
                ap3 = ComputeAnisoParams(in ntex, qu[11] - qu[10], qv[11] - qv[10], qu[14] - qu[10], qv[14] - qv[10], _curEnableAniso);
            }
            vLr = vBcr * vBcr;
            vLg = vBcg * vBcg;
            vLb = vBcb * vBcb;
        }

        Vector512<float> vWpx = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.WxOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.WxOw1), vB2 * Vector512.Create(st.WxOw2))) * vW;
        Vector512<float> vWpy = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.WyOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.WyOw1), vB2 * Vector512.Create(st.WyOw2))) * vW;
        Vector512<float> vWpz = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.WzOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.WzOw1), vB2 * Vector512.Create(st.WzOw2))) * vW;

        Vector512<float> vNx = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.NxOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.NxOw1), vB2 * Vector512.Create(st.NxOw2))) * vW;
        Vector512<float> vNy = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.NyOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.NyOw1), vB2 * Vector512.Create(st.NyOw2))) * vW;
        Vector512<float> vNz = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.NzOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.NzOw1), vB2 * Vector512.Create(st.NzOw2))) * vW;
        {
            Vector512<float> len2 = Dot3_16(vNx, vNy, vNz, vNx, vNy, vNz);
            Vector512<float> ok = Vector512.GreaterThan(len2, vEpsN);
            Vector512<float> inv = vOne / Vector512.Sqrt(Vector512.Max(len2, vEpsN));
            vNx = Vector512.ConditionalSelect(ok, vNx * inv, vZero);
            vNy = Vector512.ConditionalSelect(ok, vNy * inv, vOne);
            vNz = Vector512.ConditionalSelect(ok, vNz * inv, vZero);
        }

        if (TShader.HasNormal)
        {
            ref readonly Texture ntex = ref scene.Textures[mat.NormalTex];
            int nmax = ntex.MipCount - 1;
            for (int q = 0; q < 4; q++)
            {
                ref readonly AnisoParams ap = ref (q == 0 ? ref ap0 : ref (q == 1 ? ref ap1 : ref (q == 2 ? ref ap2 : ref ap3)));
                int nmipIdx = ap.MipIdx > nmax ? nmax : ap.MipIdx;
                ref readonly TextureMip nmip = ref ntex.Mips[nmipIdx];
                int b = q == 0 ? 0 : q == 1 ? 2 : q == 2 ? 8 : 10;
                TexSample n0 = SampleMipBilinear(blobU32, in nmip, qu[b], qv[b]);
                TexSample n1 = SampleMipBilinear(blobU32, in nmip, qu[b + 1], qv[b + 1]);
                TexSample n2 = SampleMipBilinear(blobU32, in nmip, qu[b + 4], qv[b + 4]);
                TexSample n3 = SampleMipBilinear(blobU32, in nmip, qu[b + 5], qv[b + 5]);
                qtnx[b] = n0.R * 2f - 1f; qtny[b] = n0.G * 2f - 1f; qtnz[b] = n0.B * 2f - 1f;
                qtnx[b + 1] = n1.R * 2f - 1f; qtny[b + 1] = n1.G * 2f - 1f; qtnz[b + 1] = n1.B * 2f - 1f;
                qtnx[b + 4] = n2.R * 2f - 1f; qtny[b + 4] = n2.G * 2f - 1f; qtnz[b + 4] = n2.B * 2f - 1f;
                qtnx[b + 5] = n3.R * 2f - 1f; qtny[b + 5] = n3.G * 2f - 1f; qtnz[b + 5] = n3.B * 2f - 1f;
            }
            Vector512<float> vTnx = Vector512.Create(qtnx), vTny = Vector512.Create(qtny), vTnz = Vector512.Create(qtnz);
            Vector512<float> vTx = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.TxOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.TxOw1), vB2 * Vector512.Create(st.TxOw2))) * vW;
            Vector512<float> vTy = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.TyOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.TyOw1), vB2 * Vector512.Create(st.TyOw2))) * vW;
            Vector512<float> vTz = Vector512.FusedMultiplyAdd(vB0, Vector512.Create(st.TzOw0), Vector512.FusedMultiplyAdd(vB1, Vector512.Create(st.TzOw1), vB2 * Vector512.Create(st.TzOw2))) * vW;
            Vector512<float> negNdt = vNegOne * Dot3_16(vNx, vNy, vNz, vTx, vTy, vTz);
            vTx = Vector512.FusedMultiplyAdd(negNdt, vNx, vTx);
            vTy = Vector512.FusedMultiplyAdd(negNdt, vNy, vTy);
            vTz = Vector512.FusedMultiplyAdd(negNdt, vNz, vTz);
            {
                Vector512<float> len2 = Dot3_16(vTx, vTy, vTz, vTx, vTy, vTz);
                Vector512<float> ok = Vector512.GreaterThan(len2, vEpsN);
                Vector512<float> inv = vOne / Vector512.Sqrt(Vector512.Max(len2, vEpsN));
                vTx = Vector512.ConditionalSelect(ok, vTx * inv, vZero);
                vTy = Vector512.ConditionalSelect(ok, vTy * inv, vOne);
                vTz = Vector512.ConditionalSelect(ok, vTz * inv, vZero);
            }
            Vector512<float> vTanW = Vector512.Create(st.TanW);
            Vector512<float> vBx = (vNy * vTz - vNz * vTy) * vTanW;
            Vector512<float> vBy = (vNz * vTx - vNx * vTz) * vTanW;
            Vector512<float> vBz = (vNx * vTy - vNy * vTx) * vTanW;
            Vector512<float> pnx = Vector512.FusedMultiplyAdd(vTx, vTnx, Vector512.FusedMultiplyAdd(vBx, vTny, vNx * vTnz));
            Vector512<float> pny = Vector512.FusedMultiplyAdd(vTy, vTnx, Vector512.FusedMultiplyAdd(vBy, vTny, vNy * vTnz));
            Vector512<float> pnz = Vector512.FusedMultiplyAdd(vTz, vTnx, Vector512.FusedMultiplyAdd(vBz, vTny, vNz * vTnz));
            {
                Vector512<float> len2 = Dot3_16(pnx, pny, pnz, pnx, pny, pnz);
                Vector512<float> ok = Vector512.GreaterThan(len2, vEpsN);
                Vector512<float> inv = vOne / Vector512.Sqrt(Vector512.Max(len2, vEpsN));
                vNx = Vector512.ConditionalSelect(ok, pnx * inv, vZero);
                vNy = Vector512.ConditionalSelect(ok, pny * inv, vOne);
                vNz = Vector512.ConditionalSelect(ok, pnz * inv, vZero);
            }
        }

        Vector512<float> vHemi = Vector512.FusedMultiplyAdd(vNy, vHalf, vHalf);
        Vector512<float> vOutR = vLr * Vector512.FusedMultiplyAdd(Vector512.Create(0.14f), vHemi, Vector512.Create(0.10f));
        Vector512<float> vOutG = vLg * Vector512.FusedMultiplyAdd(Vector512.Create(0.15f), vHemi, Vector512.Create(0.11f));
        Vector512<float> vOutB = vLb * Vector512.FusedMultiplyAdd(Vector512.Create(0.16f), vHemi, Vector512.Create(0.14f));

        Vector512<float> vVx = Vector512.Create(_curCamX) - vWpx;
        Vector512<float> vVy = Vector512.Create(_curCamY) - vWpy;
        Vector512<float> vVz = Vector512.Create(_curCamZ) - vWpz;
        {
            Vector512<float> len2 = Dot3_16(vVx, vVy, vVz, vVx, vVy, vVz);
            Vector512<float> ok = Vector512.GreaterThan(len2, vEpsN);
            Vector512<float> inv = vOne / Vector512.Sqrt(Vector512.Max(len2, vEpsN));
            vVx = Vector512.ConditionalSelect(ok, vVx * inv, vZero);
            vVy = Vector512.ConditionalSelect(ok, vVy * inv, vOne);
            vVz = Vector512.ConditionalSelect(ok, vVz * inv, vZero);
        }

        int dirCount = _curDirLightCount;
        for (int li = 0; li < dirCount; li++)
        {
            ref readonly PreparedLight lgt = ref _dirLights[li];
            Vector512<float> vLx = Vector512.Create(lgt.Px), vLy = Vector512.Create(lgt.Py), vLz = Vector512.Create(lgt.Pz);
            Vector512<float> vAtten = Vector512.Create(lgt.Intensity);
            Vector512<float> vNdl = Vector512.Max(vZero, Dot3_16(vNx, vNy, vNz, vLx, vLy, vLz));
            Vector512<float> vLit = Vector512.GreaterThan(vNdl, vZero);
            if (vLit.ExtractMostSignificantBits() != 0)
            {
                Vector512<float> vHx = vLx + vVx, vHy = vLy + vVy, vHz = vLz + vVz;
                Vector512<float> hlen2 = Dot3_16(vHx, vHy, vHz, vHx, vHy, vHz);
                Vector512<float> hok = Vector512.GreaterThan(hlen2, vEpsN);
                Vector512<float> hinv = vOne / Vector512.Sqrt(Vector512.Max(hlen2, vEpsN));
                vHx = Vector512.ConditionalSelect(hok, vHx * hinv, vZero);
                vHy = Vector512.ConditionalSelect(hok, vHy * hinv, vOne);
                vHz = Vector512.ConditionalSelect(hok, vHz * hinv, vZero);
                Vector512<float> vNdh = Vector512.Max(vZero, Dot3_16(vNx, vNy, vNz, vHx, vHy, vHz));
                Vector512<float> vSpec = vNdh * vNdh;
                vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpecS;
                Vector512<float> vDiff = vNdl * vAtten;
                Vector512<float> vSp = vLit & (vSpec * vAtten);
                vOutR = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(vLr, vDiff, vSp), Vector512.Create(lgt.Cr), vOutR);
                vOutG = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(vLg, vDiff, vSp), Vector512.Create(lgt.Cg), vOutG);
                vOutB = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(vLb, vDiff, vSp), Vector512.Create(lgt.Cb), vOutB);
            }
        }

        int ptCount = _curPtLightCount;
        for (int li = 0; li < ptCount; li++)
        {
            ref readonly PreparedLight lgt = ref _ptLights[li];
            Vector512<float> tlx = Vector512.Create(lgt.Px) - vWpx;
            Vector512<float> tly = Vector512.Create(lgt.Py) - vWpy;
            Vector512<float> tlz = Vector512.Create(lgt.Pz) - vWpz;
            Vector512<float> d2 = Dot3_16(tlx, tly, tlz, tlx, tly, tlz) + vD2Off;
            Vector512<float> inv = vOne / Vector512.Sqrt(d2);
            Vector512<float> vLx = tlx * inv, vLy = tly * inv, vLz = tlz * inv;
            Vector512<float> vAtten = Vector512.Create(lgt.Intensity) / d2;
            Vector512<float> vNdl = Vector512.Max(vZero, Dot3_16(vNx, vNy, vNz, vLx, vLy, vLz));
            Vector512<float> vLit = Vector512.GreaterThan(vNdl, vZero);
            if (vLit.ExtractMostSignificantBits() != 0)
            {
                Vector512<float> vHx = vLx + vVx, vHy = vLy + vVy, vHz = vLz + vVz;
                Vector512<float> hlen2 = Dot3_16(vHx, vHy, vHz, vHx, vHy, vHz);
                Vector512<float> hok = Vector512.GreaterThan(hlen2, vEpsN);
                Vector512<float> hinv = vOne / Vector512.Sqrt(Vector512.Max(hlen2, vEpsN));
                vHx = Vector512.ConditionalSelect(hok, vHx * hinv, vZero);
                vHy = Vector512.ConditionalSelect(hok, vHy * hinv, vOne);
                vHz = Vector512.ConditionalSelect(hok, vHz * hinv, vZero);
                Vector512<float> vNdh = Vector512.Max(vZero, Dot3_16(vNx, vNy, vNz, vHx, vHy, vHz));
                Vector512<float> vSpec = vNdh * vNdh;
                vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpecS;
                Vector512<float> vDiff = vNdl * vAtten;
                Vector512<float> vSp = vLit & (vSpec * vAtten);
                vOutR = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(vLr, vDiff, vSp), Vector512.Create(lgt.Cr), vOutR);
                vOutG = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(vLg, vDiff, vSp), Vector512.Create(lgt.Cg), vOutG);
                vOutB = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(vLb, vDiff, vSp), Vector512.Create(lgt.Cb), vOutB);
            }
        }

        if (TShader.HasEmiss)
        {
            ref readonly TextureMip emip = ref scene.Textures[mat.EmissiveTex].Mips[0];
            for (int p = 0; p < 16; p++)
            {
                TexSample es = SampleMipBilinear(blobU32, in emip, qu[p], qv[p]);
                ts.B16OutR[p] = es.R * es.R; ts.B16OutG[p] = es.G * es.G; ts.B16OutB[p] = es.B * es.B;
            }
            vOutR += Vector512.Create(ts.B16OutR);
            vOutG += Vector512.Create(ts.B16OutG);
            vOutB += Vector512.Create(ts.B16OutB);
        }

        int baseOff = ((by - tMinY) << 5) + (bx - tMinX);
        Store4x4F32(dstR, baseOff, TileSize, vOutR, ts.B16OutR);
        Store4x4F32(dstG, baseOff, TileSize, vOutG, ts.B16OutG);
        Store4x4F32(dstB, baseOff, TileSize, vOutB, ts.B16OutB);
    }

    private void RasterizeTileJob(int tileIdx)
    {
        Scene scene = _curScene!;
        ReadOnlySpan<uint> blobU32 = MemoryMarshal.Cast<byte, uint>(scene.Blob);

        int tx = tileIdx % _tilesX;
        int ty = tileIdx / _tilesX;
        int tMinX = tx * TileSize;
        int tMinY = ty * TileSize;
        int tMaxX = MathSimd.MinI(tMinX + TileSize - 1, _width - 1);
        int tMaxY = MathSimd.MinI(tMinY + TileSize - 1, _height - 1);
        int tw = tMaxX - tMinX + 1;
        int th = tMaxY - tMinY + 1;

        TileScratch ts = _tlsTile ??= new TileScratch();
        Span<float> tDepth = ts.Depth;
        Span<uint> tVis = ts.Vis;
        Span<float> tCr = ts.Cr;
        Span<float> tCg = ts.Cg;
        Span<float> tCb = ts.Cb;
        float invH = _height > 1 ? 1.0f / (_height - 1) : 0.0f;
        for (int ly = 0; ly < th; ly++)
        {
            float t = (tMinY + ly) * invH;
            int row = ly << 5;
            tDepth.Slice(row, tw).Fill(1.0f);
            tVis.Slice(row, tw).Fill(VisEmpty);
            tCr.Slice(row, tw).Fill(0.06f + 0.16f * t);
            tCg.Slice(row, tw).Fill(0.09f + 0.17f * t);
            tCb.Slice(row, tw).Fill(0.16f + 0.18f * t);
        }

        bool enableNormal = _curEnableNormal;
        bool enableAlpha = _curEnableAlpha;
        int unfilled = tw * th;
        float tileMaxZ = 1.0f;
        int trisSinceHiZ = 0;

        for (int ci = 0; ci < _totalChunks; ci++)
        {
            int binHead = _chunkBins[ci * _tileCount + tileIdx].Head;
            if (binHead < 0) continue;
            int triBase = ci * _triPerChunkCap;
            int nodeBase = ci * _nodePerChunkCap;
            int nodeIdx = binHead;
            while (nodeIdx >= 0)
            {
                ref readonly TileBinNode node = ref _nodePool[nodeBase + nodeIdx];
                for (int i = 0; i < node.Count; i++)
                {
                    int localIdx = (int)node.Indices[i];
                    ref readonly ScreenTri st = ref _triPool[triBase + localIdx];
                    if (tileMaxZ < 1.0f && st.MinZ >= tileMaxZ) continue;
                    ref readonly Material mat = ref scene.Materials[st.MaterialIndex];
                    bool alphaCut = enableAlpha && (mat.Flags & RbProtocol.MatAlphaCutout) != 0;
                    bool hasAlbedo = mat.AlbedoTex >= 0;
                    uint visId = ((uint)ci << 24) | (uint)localIdx;

                    if (!alphaCut)
                        VisWriteTri<S_0000>(scene, blobU32, in st, in mat, visId, ts, tDepth, tVis, tMinX, tMaxX, tMinY, tMaxY, ref unfilled);
                    else if (hasAlbedo)
                        VisWriteTri<S_1010>(scene, blobU32, in st, in mat, visId, ts, tDepth, tVis, tMinX, tMaxX, tMinY, tMaxY, ref unfilled);
                    else
                        VisWriteTri<S_0010>(scene, blobU32, in st, in mat, visId, ts, tDepth, tVis, tMinX, tMaxX, tMinY, tMaxY, ref unfilled);

                    if (unfilled == 0 && (tileMaxZ >= 1.0f || ++trisSinceHiZ >= 64))
                    {
                        tileMaxZ = ComputeTileMaxZ(tDepth, tw, th);
                        trisSinceHiZ = 0;
                    }
                }
                nodeIdx = node.Next;
            }
        }

        Span<float> dstR = _colorR;
        Span<float> dstG = _colorG;
        Span<float> dstB = _colorB;
        int fbW = _width;

        void DispatchShade(uint visId, int qx, int qy, uint mask, ReadOnlySpan<uint> blob, TileScratch scratch, Span<float> dR, Span<float> dG, Span<float> dB)
        {
            int ci = (int)(visId >> 24);
            int li = (int)(visId & 0x00FFFFFFu);
            ref readonly ScreenTri st = ref _triPool[ci * _triPerChunkCap + li];
            ref readonly Material mat = ref scene.Materials[st.MaterialIndex];
            int perm =
                (mat.AlbedoTex >= 0 ? 4 : 0) |
                (enableNormal && mat.NormalTex >= 0 ? 2 : 0) |
                (mat.EmissiveTex >= 0 ? 1 : 0);
            switch (perm)
            {
                case 0: ShadeVisQuad<S_0000>(scene, blob, in st, in mat, scratch, qx, qy, tMinX, tMinY, mask, dR, dG, dB); break;
                case 1: ShadeVisQuad<S_0001>(scene, blob, in st, in mat, scratch, qx, qy, tMinX, tMinY, mask, dR, dG, dB); break;
                case 2: ShadeVisQuad<S_0100>(scene, blob, in st, in mat, scratch, qx, qy, tMinX, tMinY, mask, dR, dG, dB); break;
                case 3: ShadeVisQuad<S_0101>(scene, blob, in st, in mat, scratch, qx, qy, tMinX, tMinY, mask, dR, dG, dB); break;
                case 4: ShadeVisQuad<S_1000>(scene, blob, in st, in mat, scratch, qx, qy, tMinX, tMinY, mask, dR, dG, dB); break;
                case 5: ShadeVisQuad<S_1001>(scene, blob, in st, in mat, scratch, qx, qy, tMinX, tMinY, mask, dR, dG, dB); break;
                case 6: ShadeVisQuad<S_1100>(scene, blob, in st, in mat, scratch, qx, qy, tMinX, tMinY, mask, dR, dG, dB); break;
                default: ShadeVisQuad<S_1101>(scene, blob, in st, in mat, scratch, qx, qy, tMinX, tMinY, mask, dR, dG, dB); break;
            }
        }

        void DispatchShade4x4(uint visId, int bx, int by, ReadOnlySpan<uint> blob, TileScratch scratch, Span<float> dR, Span<float> dG, Span<float> dB)
        {
            int ci = (int)(visId >> 24);
            int li = (int)(visId & 0x00FFFFFFu);
            ref readonly ScreenTri st = ref _triPool[ci * _triPerChunkCap + li];
            ref readonly Material mat = ref scene.Materials[st.MaterialIndex];
            int perm =
                (mat.AlbedoTex >= 0 ? 4 : 0) |
                (enableNormal && mat.NormalTex >= 0 ? 2 : 0) |
                (mat.EmissiveTex >= 0 ? 1 : 0);
            switch (perm)
            {
                case 0: ShadeVisBlock4x4<S_0000>(scene, blob, in st, in mat, scratch, bx, by, tMinX, tMinY, dR, dG, dB); break;
                case 1: ShadeVisBlock4x4<S_0001>(scene, blob, in st, in mat, scratch, bx, by, tMinX, tMinY, dR, dG, dB); break;
                case 2: ShadeVisBlock4x4<S_0100>(scene, blob, in st, in mat, scratch, bx, by, tMinX, tMinY, dR, dG, dB); break;
                case 3: ShadeVisBlock4x4<S_0101>(scene, blob, in st, in mat, scratch, bx, by, tMinX, tMinY, dR, dG, dB); break;
                case 4: ShadeVisBlock4x4<S_1000>(scene, blob, in st, in mat, scratch, bx, by, tMinX, tMinY, dR, dG, dB); break;
                case 5: ShadeVisBlock4x4<S_1001>(scene, blob, in st, in mat, scratch, bx, by, tMinX, tMinY, dR, dG, dB); break;
                case 6: ShadeVisBlock4x4<S_1100>(scene, blob, in st, in mat, scratch, bx, by, tMinX, tMinY, dR, dG, dB); break;
                default: ShadeVisBlock4x4<S_1101>(scene, blob, in st, in mat, scratch, bx, by, tMinX, tMinY, dR, dG, dB); break;
            }
        }

        uint[] ids = ts.Ids;
        bool has512 = Vector512.IsHardwareAccelerated;
        for (int by = 0; by < th; by += 4)
        {
            bool fullY = by + 3 < th;
            for (int bx = 0; bx < tw; bx += 4)
            {
                if (has512 && fullY && bx + 3 < tw)
                {
                    int voff = (by << 5) + bx;
                    Vector512<uint> vIds = Load4x4U32(tVis, voff, TileSize, ts.B16Ids);
                    uint id0 = tVis[voff];
                    if (Vector512.Equals(vIds, Vector512.Create(id0)).ExtractMostSignificantBits() == 0xFFFFu)
                    {
                        if (id0 != VisEmpty)
                            DispatchShade4x4(id0, tMinX + bx, tMinY + by, blobU32, ts, tCr, tCg, tCb);
                        continue;
                    }
                }
                for (int dy = 0; dy < 4 && (by + dy) < th; dy += 2)
                {
                    int ly = by + dy;
                    uint yMask = ly + 1 < th ? 0xFu : 0x3u;
                    int qy = tMinY + ly;
                    int visRow0 = ly << 5;
                    int visRow1 = (ly + 1) << 5;
                    for (int dx = 0; dx < 4 && (bx + dx) < tw; dx += 2)
                    {
                        int lx = bx + dx;
                        uint xMask = lx + 1 < tw ? 0xFu : 0x5u;
                        uint valid = xMask & yMask;
                        int qx = tMinX + lx;
                        uint id0 = tVis[visRow0 + lx];
                        uint id1 = (valid & 2u) != 0 ? tVis[visRow0 + lx + 1] : VisEmpty;
                        uint id2 = (valid & 4u) != 0 ? tVis[visRow1 + lx] : VisEmpty;
                        uint id3 = (valid & 8u) != 0 ? tVis[visRow1 + lx + 1] : VisEmpty;

                        if ((id0 & id1 & id2 & id3) == VisEmpty) continue;
                        if (id0 != VisEmpty &&
                            ((valid & 2u) == 0 || id1 == id0) &&
                            ((valid & 4u) == 0 || id2 == id0) &&
                            ((valid & 8u) == 0 || id3 == id0))
                        {
                            DispatchShade(id0, qx, qy, valid, blobU32, ts, tCr, tCg, tCb);
                            continue;
                        }
                        ids[0] = id0; ids[1] = id1; ids[2] = id2; ids[3] = id3;
                        uint rem = valid;
                        while (rem != 0)
                        {
                            int first = BitOperations.TrailingZeroCount(rem);
                            uint tid = ids[first];
                            if (tid == VisEmpty) { rem &= ~(1u << first); continue; }
                            uint sub = 0;
                            for (int p = first; p < 4; p++)
                                if ((rem & (1u << p)) != 0 && ids[p] == tid) sub |= 1u << p;
                            rem &= ~sub;
                            DispatchShade(tid, qx, qy, sub, blobU32, ts, tCr, tCg, tCb);
                        }
                    }
                }
            }
        }

        // Flush completed L1d tile color buffers into row-major linear buffers for FXAA
        for (int ly = 0; ly < th; ly++)
        {
            int srcRow = ly << 5;
            int dstRow = (tMinY + ly) * fbW + tMinX;
            tCr.Slice(srcRow, tw).CopyTo(dstR.Slice(dstRow, tw));
            tCg.Slice(srcRow, tw).CopyTo(dstG.Slice(dstRow, tw));
            tCb.Slice(srcRow, tw).CopyTo(dstB.Slice(dstRow, tw));
        }
    }

    // ---------------------------------------------------------------------
    // Pass 4: Row-Parallel 8-Wide Vector256 FXAA + Vector256.Sqrt Gamma
    // ---------------------------------------------------------------------
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float RgbLuma(float r, float g, float b) => 0.299f * r + 0.587f * g + 0.114f * b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> RgbLuma8(Vector256<float> r, Vector256<float> g, Vector256<float> b) =>
        MathSimd.Fmadd8(Vector256.Create(0.299f), r,
        MathSimd.Fmadd8(Vector256.Create(0.587f), g, Vector256.Create(0.114f) * b));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint PackGammaRgba(float r, float g, float b)
    {
        uint ir = (uint)(MathF.Sqrt(MathSimd.Saturate(r)) * 255.0f + 0.5f);
        uint ig = (uint)(MathF.Sqrt(MathSimd.Saturate(g)) * 255.0f + 0.5f);
        uint ib = (uint)(MathF.Sqrt(MathSimd.Saturate(b)) * 255.0f + 0.5f);
        return ir | (ig << 8) | (ib << 16) | 0xFF000000u;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreGamma8Rgba(Span<uint> dst, Vector256<float> fr, Vector256<float> fg, Vector256<float> fb)
    {
        Vector256<float> v255 = Vector256.Create(255.0f);
        Vector256<float> vHalf = Vector256.Create(0.5f);
        Vector256<int> ir = Vector256.ConvertToInt32(MathSimd.Fmadd8(Vector256.Sqrt(MathSimd.Clamp01_8(fr)), v255, vHalf));
        Vector256<int> ig = Vector256.ConvertToInt32(MathSimd.Fmadd8(Vector256.Sqrt(MathSimd.Clamp01_8(fg)), v255, vHalf));
        Vector256<int> ib = Vector256.ConvertToInt32(MathSimd.Fmadd8(Vector256.Sqrt(MathSimd.Clamp01_8(fb)), v255, vHalf));
        Vector256<uint> packed =
            Vector256.AsUInt32(ir) |
            (Vector256.AsUInt32(ig) << 8) |
            (Vector256.AsUInt32(ib) << 16) |
            Vector256.Create(0xFF000000u);
        packed.CopyTo(dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreGamma16Rgba(Span<uint> dst, Vector512<float> fr, Vector512<float> fg, Vector512<float> fb)
    {
        Vector512<float> vZero = Vector512<float>.Zero;
        Vector512<float> vOne = Vector512<float>.One;
        Vector512<float> v255 = Vector512.Create(255.0f);
        Vector512<float> vHalf = Vector512.Create(0.5f);
        Vector512<int> ir = Vector512.ConvertToInt32(Vector512.FusedMultiplyAdd(Vector512.Sqrt(Vector512.Min(Vector512.Max(fr, vZero), vOne)), v255, vHalf));
        Vector512<int> ig = Vector512.ConvertToInt32(Vector512.FusedMultiplyAdd(Vector512.Sqrt(Vector512.Min(Vector512.Max(fg, vZero), vOne)), v255, vHalf));
        Vector512<int> ib = Vector512.ConvertToInt32(Vector512.FusedMultiplyAdd(Vector512.Sqrt(Vector512.Min(Vector512.Max(fb, vZero), vOne)), v255, vHalf));
        Vector512<uint> packed =
            Vector512.AsUInt32(ir) |
            (Vector512.AsUInt32(ig) << 8) |
            (Vector512.AsUInt32(ib) << 16) |
            Vector512.Create(0xFF000000u);
        packed.CopyTo(dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FxaaResolveEdgePixel(
        int x, int y, int w, int h,
        ReadOnlySpan<float> cr, ReadOnlySpan<float> cg, ReadOnlySpan<float> cb,
        float lnw, float lne, float lsw, float lse,
        float lMin, float lMax,
        ref float fr, ref float fg, ref float fb)
    {
        float dirX = -((lnw + lne) - (lsw + lse));
        float dirY =  ((lnw + lsw) - (lne + lse));
        float reduce = MathSimd.MaxF((lnw + lne + lsw + lse) * 0.03125f, 1.0f / 128.0f);
        float invMin = 1.0f / (MathSimd.MinF(MathF.Abs(dirX), MathF.Abs(dirY)) + reduce);
        dirX = MathSimd.ClampF(dirX * invMin, -4.0f, 4.0f);
        dirY = MathSimd.ClampF(dirY * invMin, -4.0f, 4.0f);

        int sx1 = MathSimd.ClampI((int)(x + dirX * (1.0f / 3.0f - 0.5f) + 0.5f), 0, w - 1);
        int sy1 = MathSimd.ClampI((int)(y + dirY * (1.0f / 3.0f - 0.5f) + 0.5f), 0, h - 1);
        int sx2 = MathSimd.ClampI((int)(x + dirX * (2.0f / 3.0f - 0.5f) + 0.5f), 0, w - 1);
        int sy2 = MathSimd.ClampI((int)(y + dirY * (2.0f / 3.0f - 0.5f) + 0.5f), 0, h - 1);

        int i1 = sy1 * w + sx1;
        int i2 = sy2 * w + sx2;
        float ar = 0.5f * (cr[i1] + cr[i2]);
        float ag = 0.5f * (cg[i1] + cg[i2]);
        float ab = 0.5f * (cb[i1] + cb[i2]);
        float la = RgbLuma(ar, ag, ab);
        if (la >= lMin && la <= lMax)
        {
            fr = ar; fg = ag; fb = ab;
        }
    }

    private void FxaaRowJob(int bandIdx)
    {
        const int BandRows = 16;
        int w = _width;
        int h = _height;
        int yStart = bandIdx * BandRows;
        int yEnd = MathSimd.MinI(yStart + BandRows, h);
        if (yStart >= yEnd) return;

        ReadOnlySpan<float> cr = _colorR;
        ReadOnlySpan<float> cg = _colorG;
        ReadOnlySpan<float> cb = _colorB;

        if (!_curEnableFxaa)
        {
            for (int y = yStart; y < yEnd; y++)
            {
                Span<uint> outRow = _curDstU32.Span.Slice(y * _stridePixels, w);
                int row = y * w;
                int x0 = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    for (; x0 + 8 <= w; x0 += 8)
                    {
                        StoreGamma8Rgba(
                            outRow.Slice(x0, 8),
                            Vector256.Create(cr.Slice(row + x0, 8)),
                            Vector256.Create(cg.Slice(row + x0, 8)),
                            Vector256.Create(cb.Slice(row + x0, 8)));
                    }
                }
                for (; x0 < w; x0++) outRow[x0] = PackGammaRgba(cr[row + x0], cg[row + x0], cb[row + x0]);
            }
            return;
        }

        // L1d-resident 3-row rolling luma buffer reused per worker (zero per-band zero-init, zero GC!)
        FxaaScratch? fx = _tlsFxaa;
        if (fx is null || fx.LumaAll.Length < w * 3) _tlsFxaa = fx = new FxaaScratch(w);
        Span<float> lumaAll = fx.LumaAll;
        Span<float> lPrev = lumaAll.Slice(0, w);
        Span<float> lCurr = lumaAll.Slice(w, w);
        Span<float> lNext = lumaAll.Slice(w * 2, w);

        Span<float> scratch = fx.Temp;
        Span<float> fr = scratch.Slice(0, 8);
        Span<float> fg = scratch.Slice(8, 8);
        Span<float> fb = scratch.Slice(16, 8);
        Span<float> lnwA = scratch.Slice(24, 8);
        Span<float> lneA = scratch.Slice(32, 8);
        Span<float> lswA = scratch.Slice(40, 8);
        Span<float> lseA = scratch.Slice(48, 8);
        Span<float> lminA = scratch.Slice(56, 8);
        Span<float> lmaxA = scratch.Slice(64, 8);
        Span<float> s512 = stackalloc float[16 * 9];
        Span<float> fr16 = s512.Slice(0, 16);
        Span<float> fg16 = s512.Slice(16, 16);
        Span<float> fb16 = s512.Slice(32, 16);
        Span<float> lnw16 = s512.Slice(48, 16);
        Span<float> lne16 = s512.Slice(64, 16);
        Span<float> lsw16 = s512.Slice(80, 16);
        Span<float> lse16 = s512.Slice(96, 16);
        Span<float> lmin16 = s512.Slice(112, 16);
        Span<float> lmax16 = s512.Slice(128, 16);
        Vector512<float> vEdgeAbs512 = Vector512.Create(0.0312f);
        Vector512<float> vEdgeRel512 = Vector512.Create(0.125f);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void ComputeLumaRow(int rowOff, int width, ReadOnlySpan<float> r, ReadOnlySpan<float> g, ReadOnlySpan<float> b, Span<float> dst)
        {
            int x = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                Vector512<float> vLr512 = Vector512.Create(0.299f);
                Vector512<float> vLg512 = Vector512.Create(0.587f);
                Vector512<float> vLb512 = Vector512.Create(0.114f);
                for (; x + 16 <= width; x += 16)
                {
                    int idx = rowOff + x;
                    Vector512<float> l = Vector512.FusedMultiplyAdd(vLr512, Vector512.Create(r.Slice(idx, 16)),
                                         Vector512.FusedMultiplyAdd(vLg512, Vector512.Create(g.Slice(idx, 16)),
                                                                    vLb512 * Vector512.Create(b.Slice(idx, 16))));
                    l.CopyTo(dst.Slice(x, 16));
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<float> vLr = Vector256.Create(0.299f);
                Vector256<float> vLg = Vector256.Create(0.587f);
                Vector256<float> vLb = Vector256.Create(0.114f);
                for (; x + 8 <= width; x += 8)
                {
                    int idx = rowOff + x;
                    Vector256<float> l = MathSimd.Fmadd8(vLr, Vector256.Create(r.Slice(idx, 8)),
                                         MathSimd.Fmadd8(vLg, Vector256.Create(g.Slice(idx, 8)),
                                                         vLb * Vector256.Create(b.Slice(idx, 8))));
                    l.CopyTo(dst.Slice(x, 8));
                }
            }
            for (; x < width; x++)
            {
                int idx = rowOff + x;
                dst[x] = 0.299f * r[idx] + 0.587f * g[idx] + 0.114f * b[idx];
            }
        }

        if (yStart > 0) ComputeLumaRow((yStart - 1) * w, w, cr, cg, cb, lPrev);
        ComputeLumaRow(yStart * w, w, cr, cg, cb, lCurr);
        if (yStart + 1 < h) ComputeLumaRow((yStart + 1) * w, w, cr, cg, cb, lNext);

        Vector256<float> vEdgeAbs = Vector256.Create(0.0312f);
        Vector256<float> vEdgeRel = Vector256.Create(0.125f);

        for (int y = yStart; y < yEnd; y++)
        {
            Span<uint> outRow = _curDstU32.Span.Slice(y * _stridePixels, w);
            int row = y * w;

            if (y == 0 || y + 1 >= h)
            {
                int x0 = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    for (; x0 + 8 <= w; x0 += 8)
                    {
                        StoreGamma8Rgba(
                            outRow.Slice(x0, 8),
                            Vector256.Create(cr.Slice(row + x0, 8)),
                            Vector256.Create(cg.Slice(row + x0, 8)),
                            Vector256.Create(cb.Slice(row + x0, 8)));
                    }
                }
                for (; x0 < w; x0++) outRow[x0] = PackGammaRgba(cr[row + x0], cg[row + x0], cb[row + x0]);
            }
            else
            {
                outRow[0] = PackGammaRgba(cr[row], cg[row], cb[row]);

                int x = 1;
                if (Vector512.IsHardwareAccelerated)
                {
                    for (; x + 16 < w; x += 16)
                    {
                        Vector512<float> vLc  = Vector512.Create(lCurr.Slice(x, 16));
                        Vector512<float> vLnw = Vector512.Create(lPrev.Slice(x - 1, 16));
                        Vector512<float> vLne = Vector512.Create(lPrev.Slice(x + 1, 16));
                        Vector512<float> vLsw = Vector512.Create(lNext.Slice(x - 1, 16));
                        Vector512<float> vLse = Vector512.Create(lNext.Slice(x + 1, 16));

                        Vector512<float> vLmin = Vector512.Min(vLc, Vector512.Min(Vector512.Min(vLnw, vLne), Vector512.Min(vLsw, vLse)));
                        Vector512<float> vLmax = Vector512.Max(vLc, Vector512.Max(Vector512.Max(vLnw, vLne), Vector512.Max(vLsw, vLse)));
                        uint edgeMask = (uint)Vector512.GreaterThan(vLmax - vLmin, Vector512.Max(vEdgeAbs512, vLmax * vEdgeRel512)).ExtractMostSignificantBits();

                        int c = row + x;
                        Vector512<float> vRc = Vector512.Create(cr.Slice(c, 16));
                        Vector512<float> vGc = Vector512.Create(cg.Slice(c, 16));
                        Vector512<float> vBc = Vector512.Create(cb.Slice(c, 16));

                        if (edgeMask == 0)
                        {
                            StoreGamma16Rgba(outRow.Slice(x, 16), vRc, vGc, vBc);
                        }
                        else
                        {
                            vRc.CopyTo(fr16); vGc.CopyTo(fg16); vBc.CopyTo(fb16);
                            vLnw.CopyTo(lnw16); vLne.CopyTo(lne16); vLsw.CopyTo(lsw16); vLse.CopyTo(lse16);
                            vLmin.CopyTo(lmin16); vLmax.CopyTo(lmax16);
                            while (edgeMask != 0)
                            {
                                int i = BitOperations.TrailingZeroCount(edgeMask);
                                edgeMask &= edgeMask - 1;
                                FxaaResolveEdgePixel(
                                    x + i, y, w, h, cr, cg, cb,
                                    lnw16[i], lne16[i], lsw16[i], lse16[i],
                                    lmin16[i], lmax16[i],
                                    ref fr16[i], ref fg16[i], ref fb16[i]);
                            }
                            StoreGamma16Rgba(outRow.Slice(x, 16), Vector512.Create(fr16), Vector512.Create(fg16), Vector512.Create(fb16));
                        }
                    }
                }
                if (Vector256.IsHardwareAccelerated)
                {
                    for (; x + 8 < w; x += 8)
                    {
                        Vector256<float> vLc  = Vector256.Create(lCurr.Slice(x, 8));
                        Vector256<float> vLnw = Vector256.Create(lPrev.Slice(x - 1, 8));
                        Vector256<float> vLne = Vector256.Create(lPrev.Slice(x + 1, 8));
                        Vector256<float> vLsw = Vector256.Create(lNext.Slice(x - 1, 8));
                        Vector256<float> vLse = Vector256.Create(lNext.Slice(x + 1, 8));

                        Vector256<float> vLmin = Vector256.Min(vLc, Vector256.Min(Vector256.Min(vLnw, vLne), Vector256.Min(vLsw, vLse)));
                        Vector256<float> vLmax = Vector256.Max(vLc, Vector256.Max(Vector256.Max(vLnw, vLne), Vector256.Max(vLsw, vLse)));
                        uint edgeMask = Vector256.GreaterThan(vLmax - vLmin, Vector256.Max(vEdgeAbs, vLmax * vEdgeRel)).ExtractMostSignificantBits();

                        int c = row + x;
                        Vector256<float> vRc = Vector256.Create(cr.Slice(c, 8));
                        Vector256<float> vGc = Vector256.Create(cg.Slice(c, 8));
                        Vector256<float> vBc = Vector256.Create(cb.Slice(c, 8));

                        if (edgeMask == 0)
                        {
                            StoreGamma8Rgba(outRow.Slice(x, 8), vRc, vGc, vBc);
                        }
                        else
                        {
                            vRc.CopyTo(fr); vGc.CopyTo(fg); vBc.CopyTo(fb);
                            vLnw.CopyTo(lnwA); vLne.CopyTo(lneA); vLsw.CopyTo(lswA); vLse.CopyTo(lseA);
                            vLmin.CopyTo(lminA); vLmax.CopyTo(lmaxA);

                            while (edgeMask != 0)
                            {
                                int i = BitOperations.TrailingZeroCount(edgeMask);
                                edgeMask &= edgeMask - 1;
                                FxaaResolveEdgePixel(
                                    x + i, y, w, h, cr, cg, cb,
                                    lnwA[i], lneA[i], lswA[i], lseA[i],
                                    lminA[i], lmaxA[i],
                                    ref fr[i], ref fg[i], ref fb[i]);
                            }
                            StoreGamma8Rgba(outRow.Slice(x, 8), Vector256.Create(fr), Vector256.Create(fg), Vector256.Create(fb));
                        }
                    }
                }

                for (; x + 1 < w; x++)
                {
                    int c = row + x;
                    float rc = cr[c], gc = cg[c], bc = cb[c];
                    float lc = lCurr[x];
                    float lnw = lPrev[x - 1];
                    float lne = lPrev[x + 1];
                    float lsw = lNext[x - 1];
                    float lse = lNext[x + 1];

                    float lMin = MathSimd.MinF(lc, MathSimd.MinF(MathSimd.MinF(lnw, lne), MathSimd.MinF(lsw, lse)));
                    float lMax = MathSimd.MaxF(lc, MathSimd.MaxF(MathSimd.MaxF(lnw, lne), MathSimd.MaxF(lsw, lse)));
                    float frS = rc, fgS = gc, fbS = bc;
                    if (lMax - lMin > MathSimd.MaxF(0.0312f, lMax * 0.125f))
                    {
                        FxaaResolveEdgePixel(x, y, w, h, cr, cg, cb, lnw, lne, lsw, lse, lMin, lMax, ref frS, ref fgS, ref fbS);
                    }
                    outRow[x] = PackGammaRgba(frS, fgS, fbS);
                }

                int rx = w - 1;
                outRow[rx] = PackGammaRgba(cr[row + rx], cg[row + rx], cb[row + rx]);
            }

            if (y + 1 < yEnd)
            {
                Span<float> tmp = lPrev;
                lPrev = lCurr;
                lCurr = lNext;
                lNext = tmp;
                if (y + 2 < h) ComputeLumaRow((y + 2) * w, w, cr, cg, cb, lNext);
            }
        }
    }

    // ---------------------------------------------------------------------
    // Top-level Frame Entry Point
    // ---------------------------------------------------------------------
    public void RenderFrame(Scene scene, in FrameParams fp, RbThreadPool pool, Memory<uint> dstU32, out RenderStats stats)
    {
        stats = default;
        long t0 = NowTicks();

        _curDstU32 = dstU32;

        _curScene = scene;
        _curHalfW = _width * 0.5f;
        _curHalfH = _height * 0.5f;
        _curCamX = fp.CamPosX;
        _curCamY = fp.CamPosY;
        _curCamZ = fp.CamPosZ;
        _curEnableAniso = (fp.PassFlags & RbProtocol.PassAniso) != 0;
        _curEnableNormal = (fp.PassFlags & RbProtocol.PassNormalMap) != 0;
        _curEnableFxaa = (fp.PassFlags & RbProtocol.PassFxaa) != 0;
        _curEnableAlpha = (fp.PassFlags & RbProtocol.PassAlpha) != 0;

        // Pass 1: Clear is fused into L1d-resident stack TileTarget inside RasterizeTileJob
        long t1 = t0;

        // Pass 2: Prepare lights + transform all meshes + fused geom_bin
        Vec3 camPos = new(fp.CamPosX, fp.CamPosY, fp.CamPosZ);
        Vec3 camTarget = new(fp.CamTargetX, fp.CamTargetY, fp.CamTargetZ);
        Vec3 camUp = new(fp.CamUpX, fp.CamUpY, fp.CamUpZ);
        Mat4 view = MathSimd.Mat4LookAt(camPos, camTarget, camUp);
        Mat4 proj = MathSimd.Mat4Perspective(fp.FovYRad, (float)_width / _height, 0.1f, 100.0f);
        Mat4 vp = MathSimd.Mat4Mul(in proj, in view);

        _curLightCount = scene.LightCount;
        int dCount = 0, pCount = 0;
        for (int li = 0; li < scene.LightCount; li++)
        {
            ref readonly Light src = ref scene.Lights[li];
            if (src.Type == RbProtocol.LightDirectional)
            {
                Vec3 dir = MathSimd.Vec3Normalize(new Vec3(src.PosOrDirX, src.PosOrDirY, src.PosOrDirZ));
                PreparedLight pl = new() { Type = src.Type, Px = dir.X, Py = dir.Y, Pz = dir.Z, Cr = src.ColorX, Cg = src.ColorY, Cb = src.ColorZ, Intensity = src.Intensity };
                _prepLights[li] = pl;
                _dirLights[dCount++] = pl;
            }
            else
            {
                PreparedLight pl = new() { Type = src.Type, Px = src.PosOrDirX, Py = src.PosOrDirY, Pz = src.PosOrDirZ, Cr = src.ColorX, Cg = src.ColorY, Cb = src.ColorZ, Intensity = src.Intensity };
                _prepLights[li] = pl;
                _ptLights[pCount++] = pl;
            }
        }
        _curDirLightCount = dCount;
        _curPtLightCount = pCount;

        ReadOnlySpan<byte> blob = scene.Blob;
        for (int mi = 0; mi < scene.MeshCount; mi++)
        {
            TransformMeshVerts(blob, in scene.Meshes[mi], _meshVoff[mi], in vp);
        }

        pool.ParallelFor(_totalChunks, _geomBinJobDelegate);
        long t2 = NowTicks();

        // Pass 3: Tile-parallel 2x2 quad rasterization
        pool.ParallelFor(_tileCount, _rasterTileJobDelegate);
        long t3 = NowTicks();

        // Pass 4: Row-band-parallel FXAA directly into POSIX SHM Memory<uint> (zero copy!)
        pool.ParallelFor((_height + 15) / 16, _fxaaRowJobDelegate);
        long t4 = NowTicks();

        ulong triSum = 0;
        ulong nodeSum = 0;
        for (int ci = 0; ci < _totalChunks; ci++)
        {
            triSum += (ulong)_chunkTriCounts[ci];
            nodeSum += (ulong)_chunkNodeCounts[ci];
        }

        stats.ClearNs = TicksToNs(t1 - t0);
        stats.GeomNs = TicksToNs(t2 - t1);
        stats.RasterNs = TicksToNs(t3 - t2);
        stats.FxaaNs = TicksToNs(t4 - t3);
        stats.TotalNs = TicksToNs(t4 - t0);
        stats.ArenaPeakBytes =
            triSum * (ulong)Unsafe.SizeOf<ScreenTri>() +
            nodeSum * (ulong)Unsafe.SizeOf<TileBinNode>();
        stats.TrisSubmitted = (uint)(scene.TotalIndexCount / 3);
        stats.TrisSurviving = (uint)triSum;
    }
}
