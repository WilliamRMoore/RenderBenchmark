using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using RenderBenchmark.Shared;

[module: SkipLocalsInit]

namespace RenderBenchmark.Unsafe;

/*
 * Peak unsafe C# SoA software renderer mirroring workers/cpp/src/renderer.cpp 1:1.
 *
 * Uses:
 *   - 64B-aligned NativeMemory arenas (completely outside the GC heap)
 *   - Raw float* / uint* / byte* pointers (zero bounds checks, zero GC barriers)
 *   - Explicit SSE / SSE4.1 / AVX / AVX2 / FMA intrinsics
 *   - Hybrid AVX2 Gather anisotropic sampler (taps >= 5) + fixed-point SSE (taps <= 4)
 *   - Generic struct shader specialization (RyuJIT monomorphization)
 *   - Direct row-parallel 8-wide AVX2 FXAA write into POSIX SHM framebuffer (zero staging copy)
 */
public sealed unsafe class RendererUnsafe : IDisposable
{
    public const int TileSize = 32;
    public const int BinBlockTris = 61; // 4 (count) + 244 (indices) + 8 (next ptr) = 256B exact
    private const int GeomChunkTris = 512;
    private const float Inv255Fixed16 = 1.0f / (255.0f * 65536.0f);

    [StructLayout(LayoutKind.Sequential)]
    private struct ClipVert
    {
        public float Cx, Cy, Cz, Cw;
        public float Wx, Wy, Wz;
        public float Nx, Ny, Nz;
        public float Tx, Ty, Tz, Tw;
        public float U, V;
    }

    [StructLayout(LayoutKind.Sequential)]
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

    [StructLayout(LayoutKind.Sequential)]
    private struct TileBinNode
    {
        public int Count;
        public fixed uint Indices[BinBlockTris];
        public TileBinNode* Next;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct TileBin
    {
        public TileBinNode* Head;
        public TileBinNode* Tail;
    }

    [StructLayout(LayoutKind.Sequential)]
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
    // Persistent native state (allocated once via NativeMemory.AlignedAlloc)
    // ---------------------------------------------------------------------
    private readonly int _width;
    private readonly int _height;
    private readonly int _stridePixels;
    private readonly int _tilesX;
    private readonly int _tilesY;
    private readonly int _tileCount;
    private readonly int _maxThreads;

    private NativeArena _targetArena;
    private NativeArena _scratchArena;
    private NativeArena _frameArena;

    private readonly float* _depthBuf;
    private readonly float* _colorR;
    private readonly float* _colorG;
    private readonly float* _colorB;

    private readonly float* _clipX;
    private readonly float* _clipY;
    private readonly float* _clipZ;
    private readonly float* _clipW;
    private readonly int* _meshVoff;
    private readonly PreparedLight* _prepLights;

    private readonly int* _chunkMeshIdx;
    private readonly int* _chunkTriStart;
    private readonly int* _chunkTriEnd;
    private readonly int _totalChunks;

    private readonly byte* _sceneBlob; // Points into POH-pinned Scene.Blob
    private readonly ScreenTri* _triPool;
    private readonly int _triPerChunkCap;
    private readonly TileBinNode* _nodePool;
    private readonly int _nodePerChunkCap;
    private readonly TileBin* _chunkBins;
    private readonly int* _chunkTriCounts;
    private readonly int* _chunkNodeCounts;

    // Pre-extracted per-frame dispatch state
    private Scene? _curScene;
    private uint* _curDstU32;
    private float _curHalfW, _curHalfH;
    private float _curCamX, _curCamY, _curCamZ;
    private int _curLightCount;
    private bool _curEnableAniso, _curEnableNormal, _curEnableFxaa, _curEnableAlpha;

    private readonly Action<int> _clearBandJobDelegate;
    private readonly Action<int> _geomBinJobDelegate;
    private readonly Action<int> _rasterTileJobDelegate;
    private readonly Action<int> _fxaaRowJobDelegate;

    private static readonly Vector256<int> GatherTapIdx = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7);

    public RendererUnsafe(Scene scene, int width, int height, int stridePixels, int maxThreads)
    {
        if (sizeof(TileBinNode) != 256)
        {
            throw new InvalidOperationException($"TileBinNode must be 256 bytes (got {sizeof(TileBinNode)})");
        }

        _width = width;
        _height = height;
        _stridePixels = stridePixels;
        _tilesX = (width + TileSize - 1) / TileSize;
        _tilesY = (height + TileSize - 1) / TileSize;
        _tileCount = _tilesX * _tilesY;
        _maxThreads = Math.Max(1, maxThreads);

        // Scene.Blob was allocated with GC.AllocateArray<byte>(..., pinned: true)
        _sceneBlob = (byte*)System.Runtime.CompilerServices.Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(scene.Blob));

        nuint pixels = (nuint)(width * height);
        _targetArena = NativeArena.Create(pixels * 4 * sizeof(float) + 4096);
        _depthBuf = _targetArena.PushArray<float>(pixels);
        _colorR = _targetArena.PushArray<float>(pixels);
        _colorG = _targetArena.PushArray<float>(pixels);
        _colorB = _targetArena.PushArray<float>(pixels);

        int totalVerts = 0;
        int totalTris = 0;
        for (int mi = 0; mi < scene.MeshCount; mi++)
        {
            totalVerts += scene.Meshes[mi].VertexCount;
            totalTris += scene.Meshes[mi].IndexCount / 3;
        }
        int totalChunks = _maxThreads;
        _totalChunks = totalChunks;

        nuint scratchCap =
            (nuint)totalVerts * 4 * sizeof(float) +
            (nuint)scene.MeshCount * sizeof(int) +
            (nuint)Math.Max(1, scene.LightCount) * (nuint)sizeof(PreparedLight) +
            65536;
        _scratchArena = NativeArena.Create(scratchCap);

        _meshVoff = _scratchArena.PushArray<int>((nuint)Math.Max(1, scene.MeshCount));
        _clipX = _scratchArena.PushArray<float>((nuint)Math.Max(1, totalVerts));
        _clipY = _scratchArena.PushArray<float>((nuint)Math.Max(1, totalVerts));
        _clipZ = _scratchArena.PushArray<float>((nuint)Math.Max(1, totalVerts));
        _clipW = _scratchArena.PushArray<float>((nuint)Math.Max(1, totalVerts));
        _prepLights = _scratchArena.PushArray<PreparedLight>((nuint)Math.Max(1, scene.LightCount));

        _chunkMeshIdx = null;
        _chunkTriStart = null;
        _chunkTriEnd = null;

        int vOff = 0;
        for (int mi = 0; mi < scene.MeshCount; mi++)
        {
            _meshVoff[mi] = vOff;
            vOff += scene.Meshes[mi].VertexCount;
        }

        // Per-thread private FrameArena slices (mirrors C++ geom_bin_chunk_job 1:1)
        _triPerChunkCap = ((totalTris * 2) / totalChunks) + 512;
        _nodePerChunkCap = (_tileCount * 2) + (totalTris / Math.Max(1, totalChunks * 4)) + 1024;

        nuint frameCap =
            (nuint)totalChunks * (nuint)_triPerChunkCap * (nuint)sizeof(ScreenTri) +
            (nuint)totalChunks * (nuint)_nodePerChunkCap * (nuint)sizeof(TileBinNode) +
            (nuint)totalChunks * (nuint)_tileCount * (nuint)sizeof(TileBin) +
            (nuint)totalChunks * 2 * sizeof(int) + 65536;
        _frameArena = NativeArena.Create(frameCap);

        _triPool = _frameArena.PushArray<ScreenTri>((nuint)totalChunks * (nuint)_triPerChunkCap);
        _nodePool = _frameArena.PushArray<TileBinNode>((nuint)totalChunks * (nuint)_nodePerChunkCap);
        _chunkBins = _frameArena.PushArray<TileBin>((nuint)totalChunks * (nuint)_tileCount);
        _chunkTriCounts = _frameArena.PushArray<int>((nuint)totalChunks);
        _chunkNodeCounts = _frameArena.PushArray<int>((nuint)totalChunks);

        _clearBandJobDelegate = ClearBandJob;
        _geomBinJobDelegate = GeomBinChunkJob;
        _rasterTileJobDelegate = RasterizeTileJob;
        _fxaaRowJobDelegate = FxaaRowJob;
    }

    public void Dispose()
    {
        _frameArena.Destroy();
        _scratchArena.Destroy();
        _targetArena.Destroy();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long NowTicks() => Stopwatch.GetTimestamp();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong TicksToNs(long ticks) =>
        (ulong)((double)ticks * (1_000_000_000.0 / Stopwatch.Frequency));

    // ---------------------------------------------------------------------
    // Pass 1: Parallel Clear depth & sky gradient (16-row bands, AVX 8-wide)
    // ---------------------------------------------------------------------
    private void ClearBandJob(int bandIdx)
    {
        int w = _width;
        int h = _height;
        int yStart = bandIdx * 16;
        int yEnd = Math.Min(h, yStart + 16);
        float* depth = _depthBuf;
        float* cr = _colorR;
        float* cg = _colorG;
        float* cb = _colorB;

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
            if (Avx512F.IsSupported)
            {
                Vector512<float> vOne512 = Vector512<float>.One;
                Vector512<float> vSr512 = Vector512.Create(sr);
                Vector512<float> vSg512 = Vector512.Create(sg);
                Vector512<float> vSb512 = Vector512.Create(sb);
                for (; x + 16 <= w; x += 16)
                {
                    int idx = row + x;
                    Avx512F.Store(depth + idx, vOne512);
                    Avx512F.Store(cr + idx, vSr512);
                    Avx512F.Store(cg + idx, vSg512);
                    Avx512F.Store(cb + idx, vSb512);
                }
            }
            if (Avx.IsSupported)
            {
                Vector256<float> vSr = Vector256.Create(sr);
                Vector256<float> vSg = Vector256.Create(sg);
                Vector256<float> vSb = Vector256.Create(sb);
                for (; x + 8 <= w; x += 8)
                {
                    int idx = row + x;
                    Avx.Store(depth + idx, vOne);
                    Avx.Store(cr + idx, vSr);
                    Avx.Store(cg + idx, vSg);
                    Avx.Store(cb + idx, vSb);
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
    // Pass 2: SoA Vertex Transform (AVX2) + Lock-Free Fused Geom & Bin
    // ---------------------------------------------------------------------
    private void TransformMeshVerts(in MeshSoA mesh, int voff, in Mat4 vp)
    {
        int n = mesh.VertexCount;
        float* px = (float*)(_sceneBlob + mesh.PosXOff);
        float* py = (float*)(_sceneBlob + mesh.PosYOff);
        float* pz = (float*)(_sceneBlob + mesh.PosZOff);
        float* cx = _clipX + voff;
        float* cy = _clipY + voff;
        float* cz = _clipZ + voff;
        float* cw = _clipW + voff;

        float m0 = vp.M[0],  m4 = vp.M[4],  m8  = vp.M[8],  m12 = vp.M[12];
        float m1 = vp.M[1],  m5 = vp.M[5],  m9  = vp.M[9],  m13 = vp.M[13];
        float m2 = vp.M[2],  m6 = vp.M[6],  m10 = vp.M[10], m14 = vp.M[14];
        float m3 = vp.M[3],  m7 = vp.M[7],  m11 = vp.M[11], m15 = vp.M[15];

        int i = 0;
        if (Avx512F.IsSupported)
        {
            Vector512<float> vm0 = Vector512.Create(m0), vm4 = Vector512.Create(m4), vm8 = Vector512.Create(m8), vm12 = Vector512.Create(m12);
            Vector512<float> vm1 = Vector512.Create(m1), vm5 = Vector512.Create(m5), vm9 = Vector512.Create(m9), vm13 = Vector512.Create(m13);
            Vector512<float> vm2 = Vector512.Create(m2), vm6 = Vector512.Create(m6), vm10 = Vector512.Create(m10), vm14 = Vector512.Create(m14);
            Vector512<float> vm3 = Vector512.Create(m3), vm7 = Vector512.Create(m7), vm11 = Vector512.Create(m11), vm15 = Vector512.Create(m15);
            for (; i + 16 <= n; i += 16)
            {
                Vector512<float> vx = Avx512F.LoadVector512(px + i);
                Vector512<float> vy = Avx512F.LoadVector512(py + i);
                Vector512<float> vz = Avx512F.LoadVector512(pz + i);
                Avx512F.Store(cx + i, Avx512F.FusedMultiplyAdd(vm0, vx, Avx512F.FusedMultiplyAdd(vm4, vy, Avx512F.FusedMultiplyAdd(vm8, vz, vm12))));
                Avx512F.Store(cy + i, Avx512F.FusedMultiplyAdd(vm1, vx, Avx512F.FusedMultiplyAdd(vm5, vy, Avx512F.FusedMultiplyAdd(vm9, vz, vm13))));
                Avx512F.Store(cz + i, Avx512F.FusedMultiplyAdd(vm2, vx, Avx512F.FusedMultiplyAdd(vm6, vy, Avx512F.FusedMultiplyAdd(vm10, vz, vm14))));
                Avx512F.Store(cw + i, Avx512F.FusedMultiplyAdd(vm3, vx, Avx512F.FusedMultiplyAdd(vm7, vy, Avx512F.FusedMultiplyAdd(vm11, vz, vm15))));
            }
        }
        if (Avx.IsSupported)
        {
            Vector256<float> vm0 = Vector256.Create(m0), vm4 = Vector256.Create(m4), vm8 = Vector256.Create(m8), vm12 = Vector256.Create(m12);
            Vector256<float> vm1 = Vector256.Create(m1), vm5 = Vector256.Create(m5), vm9 = Vector256.Create(m9), vm13 = Vector256.Create(m13);
            Vector256<float> vm2 = Vector256.Create(m2), vm6 = Vector256.Create(m6), vm10 = Vector256.Create(m10), vm14 = Vector256.Create(m14);
            Vector256<float> vm3 = Vector256.Create(m3), vm7 = Vector256.Create(m7), vm11 = Vector256.Create(m11), vm15 = Vector256.Create(m15);

            for (; i + 8 <= n; i += 8)
            {
                Vector256<float> vx = Avx.LoadVector256(px + i);
                Vector256<float> vy = Avx.LoadVector256(py + i);
                Vector256<float> vz = Avx.LoadVector256(pz + i);

                Avx.Store(cx + i, MathSimd.Fmadd8(vm0, vx, MathSimd.Fmadd8(vm4, vy, MathSimd.Fmadd8(vm8, vz, vm12))));
                Avx.Store(cy + i, MathSimd.Fmadd8(vm1, vx, MathSimd.Fmadd8(vm5, vy, MathSimd.Fmadd8(vm9, vz, vm13))));
                Avx.Store(cz + i, MathSimd.Fmadd8(vm2, vx, MathSimd.Fmadd8(vm6, vy, MathSimd.Fmadd8(vm10, vz, vm14))));
                Avx.Store(cw + i, MathSimd.Fmadd8(vm3, vx, MathSimd.Fmadd8(vm7, vy, MathSimd.Fmadd8(vm11, vz, vm15))));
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

    private static int ClipTriNearPlane(in ClipVert v0, in ClipVert v1, in ClipVert v2, ClipVert* outVerts)
    {
        const float nearEps = 1e-4f;
        ClipVert* inV = stackalloc ClipVert[3];
        inV[0] = v0; inV[1] = v1; inV[2] = v2;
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
            if (currIn && outCount < 4) outVerts[outCount++] = curr;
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
        ScreenTri* st)
    {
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

        int minX = MathSimd.MaxI(0, MathSimd.FastFloorI32(MathSimd.MinF(sx0, MathSimd.MinF(sx1, sx2))));
        int maxX = MathSimd.MinI(width - 1, (int)MathF.Ceiling(MathSimd.MaxF(sx0, MathSimd.MaxF(sx1, sx2))));
        int minY = MathSimd.MaxI(0, MathSimd.FastFloorI32(MathSimd.MinF(sy0, MathSimd.MinF(sy1, sy2))));
        int maxY = MathSimd.MinI(height - 1, (int)MathF.Ceiling(MathSimd.MaxF(sy0, MathSimd.MaxF(sy1, sy2))));
        if (minX > maxX || minY > maxY) return false;

        st->Sx0 = sx0; st->Sy0 = sy0; st->Sz0 = sz0; st->InvW0 = iw0;
        st->Sx1 = sx1; st->Sy1 = sy1; st->Sz1 = sz1; st->InvW1 = iw1;
        st->Sx2 = sx2; st->Sy2 = sy2; st->Sz2 = sz2; st->InvW2 = iw2;
        st->UOw0 = a.U * iw0; st->UOw1 = b.U * iw1; st->UOw2 = c.U * iw2;
        st->VOw0 = a.V * iw0; st->VOw1 = b.V * iw1; st->VOw2 = c.V * iw2;
        st->WxOw0 = a.Wx * iw0; st->WxOw1 = b.Wx * iw1; st->WxOw2 = c.Wx * iw2;
        st->WyOw0 = a.Wy * iw0; st->WyOw1 = b.Wy * iw1; st->WyOw2 = c.Wy * iw2;
        st->WzOw0 = a.Wz * iw0; st->WzOw1 = b.Wz * iw1; st->WzOw2 = c.Wz * iw2;
        st->NxOw0 = a.Nx * iw0; st->NxOw1 = b.Nx * iw1; st->NxOw2 = c.Nx * iw2;
        st->NyOw0 = a.Ny * iw0; st->NyOw1 = b.Ny * iw1; st->NyOw2 = c.Ny * iw2;
        st->NzOw0 = a.Nz * iw0; st->NzOw1 = b.Nz * iw1; st->NzOw2 = c.Nz * iw2;
        st->TxOw0 = a.Tx * iw0; st->TxOw1 = b.Tx * iw1; st->TxOw2 = c.Tx * iw2;
        st->TyOw0 = a.Ty * iw0; st->TyOw1 = b.Ty * iw1; st->TyOw2 = c.Ty * iw2;
        st->TzOw0 = a.Tz * iw0; st->TzOw1 = b.Tz * iw1; st->TzOw2 = c.Tz * iw2;
        st->TanW = a.Tw;
        st->MinX = minX & ~1;
        st->MaxX = maxX;
        st->MinY = minY & ~1;
        st->MaxY = maxY;
        st->InvArea = 1.0f / area;
        st->MinZ = MathSimd.MinF(st->Sz0, MathSimd.MinF(st->Sz1, st->Sz2));
        st->MaterialIndex = matIdx;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void TileBinPush(TileBinNode* nodeBase, ref int nodeCount, TileBin* bin, uint triLocalIdx)
    {
        TileBinNode* tail = bin->Tail;
        if (tail == null || tail->Count >= BinBlockTris)
        {
            if (nodeCount >= _nodePerChunkCap) return;
            TileBinNode* node = nodeBase + nodeCount++;
            node->Count = 0;
            node->Next = null;
            if (tail != null) tail->Next = node;
            else bin->Head = node;
            bin->Tail = node;
            tail = node;
        }
        tail->Indices[tail->Count++] = triLocalIdx;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void BinSingleTri(TileBin* bins, TileBinNode* nodeBase, ref int nodeCount, ScreenTri* st, uint triLocalIdx)
    {
        int tx0 = MathSimd.ClampI(st->MinX / TileSize, 0, _tilesX - 1);
        int tx1 = MathSimd.ClampI(st->MaxX / TileSize, 0, _tilesX - 1);
        int ty0 = MathSimd.ClampI(st->MinY / TileSize, 0, _tilesY - 1);
        int ty1 = MathSimd.ClampI(st->MaxY / TileSize, 0, _tilesY - 1);

        for (int ty = ty0; ty <= ty1; ty++)
        {
            TileBin* row = bins + ty * _tilesX;
            for (int tx = tx0; tx <= tx1; tx++)
            {
                TileBinPush(nodeBase, ref nodeCount, row + tx, triLocalIdx);
            }
        }
    }

    private void GeomBinChunkJob(int chunkIdx)
    {
        Scene scene = _curScene!;
        byte* blob = _sceneBlob;

        TileBin* bins = _chunkBins + chunkIdx * _tileCount;
        TileBinNode* nodeBase = _nodePool + chunkIdx * _nodePerChunkCap;
        ScreenTri* triBase = _triPool + chunkIdx * _triPerChunkCap;

        NativeMemory.Clear(bins, (nuint)_tileCount * (nuint)sizeof(TileBin));

        int triCount = 0;
        int nodeCount = 0;
        float halfW = _curHalfW;
        float halfH = _curHalfH;
        int w = _width;
        int h = _height;
        int numChunks = _totalChunks;

        ClipVert* clipped = stackalloc ClipVert[4];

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
            float* cpx = _clipX + voff;
            float* cpy = _clipY + voff;
            float* cpz = _clipZ + voff;
            float* cpw = _clipW + voff;

            float* posX = (float*)(blob + mesh.PosXOff);
            float* posY = (float*)(blob + mesh.PosYOff);
            float* posZ = (float*)(blob + mesh.PosZOff);
            float* normX = (float*)(blob + mesh.NormXOff);
            float* normY = (float*)(blob + mesh.NormYOff);
            float* normZ = (float*)(blob + mesh.NormZOff);
            float* tanX = (float*)(blob + mesh.TanXOff);
            float* tanY = (float*)(blob + mesh.TanYOff);
            float* tanZ = (float*)(blob + mesh.TanZOff);
            float* tanW = (float*)(blob + mesh.TanWOff);
            float* uvU = (float*)(blob + mesh.UvUOff);
            float* uvV = (float*)(blob + mesh.UvVOff);
            uint* indices = (uint*)(blob + mesh.IndicesOff);

            for (int ti = tStart; ti < tEnd; ti++)
            {
                uint i0 = indices[ti * 3 + 0];
                uint i1 = indices[ti * 3 + 1];
                uint i2 = indices[ti * 3 + 2];

                float cx0 = cpx[i0], cy0 = cpy[i0], cz0 = cpz[i0], cw0 = cpw[i0];
                float cx1 = cpx[i1], cy1 = cpy[i1], cz1 = cpz[i1], cw1 = cpw[i1];
                float cx2 = cpx[i2], cy2 = cpy[i2], cz2 = cpz[i2], cw2 = cpw[i2];

                if (cw0 <= 0.0f && cw1 <= 0.0f && cw2 <= 0.0f) continue;
                if (cz0 < 0.0f && cz1 < 0.0f && cz2 < 0.0f) continue;
                if (cz0 > cw0 && cz1 > cw1 && cz2 > cw2) continue;
                if (cx0 < -cw0 && cx1 < -cw1 && cx2 < -cw2) continue;
                if (cx0 >  cw0 && cx1 >  cw1 && cx2 >  cw2) continue;
                if (cy0 < -cw0 && cy1 < -cw1 && cy2 < -cw2) continue;
                if (cy0 >  cw0 && cy1 >  cw1 && cy2 >  cw2) continue;

                const float nearEps = 1e-4f;
                if (cz0 >= 0.0f && cw0 > nearEps && cz1 >= 0.0f && cw1 > nearEps && cz2 >= 0.0f && cw2 > nearEps)
                {
                    float iw0 = 1.0f / cw0, iw1 = 1.0f / cw1, iw2 = 1.0f / cw2;
                    float sx0 = (cx0 * iw0 + 1.0f) * halfW, sy0 = (1.0f - cy0 * iw0) * halfH;
                    float sx1 = (cx1 * iw1 + 1.0f) * halfW, sy1 = (1.0f - cy1 * iw1) * halfH;
                    float sx2 = (cx2 * iw2 + 1.0f) * halfW, sy2 = (1.0f - cy2 * iw2) * halfH;

                    float area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
                    if (MathF.Abs(area) < 1e-4f) continue;

                    uint a = i0, b = i1, c = i2;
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
                    ScreenTri* st = triBase + triCount;
                    st->Sx0 = sx0; st->Sy0 = sy0; st->Sz0 = sz0; st->InvW0 = iw0;
                    st->Sx1 = sx1; st->Sy1 = sy1; st->Sz1 = sz1; st->InvW1 = iw1;
                    st->Sx2 = sx2; st->Sy2 = sy2; st->Sz2 = sz2; st->InvW2 = iw2;
                    st->UOw0 = uvU[a] * iw0; st->UOw1 = uvU[b] * iw1; st->UOw2 = uvU[c] * iw2;
                    st->VOw0 = uvV[a] * iw0; st->VOw1 = uvV[b] * iw1; st->VOw2 = uvV[c] * iw2;
                    st->WxOw0 = posX[a] * iw0; st->WxOw1 = posX[b] * iw1; st->WxOw2 = posX[c] * iw2;
                    st->WyOw0 = posY[a] * iw0; st->WyOw1 = posY[b] * iw1; st->WyOw2 = posY[c] * iw2;
                    st->WzOw0 = posZ[a] * iw0; st->WzOw1 = posZ[b] * iw1; st->WzOw2 = posZ[c] * iw2;
                    st->NxOw0 = normX[a] * iw0; st->NxOw1 = normX[b] * iw1; st->NxOw2 = normX[c] * iw2;
                    st->NyOw0 = normY[a] * iw0; st->NyOw1 = normY[b] * iw1; st->NyOw2 = normY[c] * iw2;
                    st->NzOw0 = normZ[a] * iw0; st->NzOw1 = normZ[b] * iw1; st->NzOw2 = normZ[c] * iw2;
                    st->TxOw0 = tanX[a] * iw0; st->TxOw1 = tanX[b] * iw1; st->TxOw2 = tanX[c] * iw2;
                    st->TyOw0 = tanY[a] * iw0; st->TyOw1 = tanY[b] * iw1; st->TyOw2 = tanY[c] * iw2;
                    st->TzOw0 = tanZ[a] * iw0; st->TzOw1 = tanZ[b] * iw1; st->TzOw2 = tanZ[c] * iw2;
                    st->TanW = tanW[a];
                    st->MinX = minX & ~1;
                    st->MaxX = maxX;
                    st->MinY = minY & ~1;
                    st->MaxY = maxY;
                    st->InvArea = 1.0f / area;
                    st->MinZ = MathSimd.MinF(st->Sz0, MathSimd.MinF(st->Sz1, st->Sz2));
                    st->MaterialIndex = matIdx;

                    BinSingleTri(bins, nodeBase, ref nodeCount, st, (uint)triCount);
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
                    ScreenTri* st = triBase + triCount;
                    if (SetupScreenTri(in clipped[0], in clipped[k], in clipped[k + 1], matIdx, doubleSided, w, h, halfW, halfH, st))
                    {
                        BinSingleTri(bins, nodeBase, ref nodeCount, st, (uint)triCount);
                        triCount++;
                    }
                }
            }
        }

        _chunkTriCounts[chunkIdx] = triCount;
        _chunkNodeCounts[chunkIdx] = nodeCount;
    }

    // ---------------------------------------------------------------------
    // Texture Sampling (Fixed-Point SSE4.1 + Hybrid AVX2 Gather taps >= 5)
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> BilinearBlend4U32Fixed(uint c00, uint c10, uint c01, uint c11, int tx, int ty)
    {
        int itx = 256 - tx;
        int ity = 256 - ty;
        Vector128<int> v00 = Sse41.ConvertToVector128Int32(Vector128.CreateScalar(c00).AsByte());
        Vector128<int> v10 = Sse41.ConvertToVector128Int32(Vector128.CreateScalar(c10).AsByte());
        Vector128<int> v01 = Sse41.ConvertToVector128Int32(Vector128.CreateScalar(c01).AsByte());
        Vector128<int> v11 = Sse41.ConvertToVector128Int32(Vector128.CreateScalar(c11).AsByte());

        Vector128<int> w00 = Vector128.Create(itx * ity);
        Vector128<int> w10 = Vector128.Create(tx * ity);
        Vector128<int> w01 = Vector128.Create(itx * ty);
        Vector128<int> w11 = Vector128.Create(tx * ty);
        Vector128<int> top = Sse41.MultiplyLow(v00, w00) + Sse41.MultiplyLow(v10, w10);
        Vector128<int> bot = Sse41.MultiplyLow(v01, w01) + Sse41.MultiplyLow(v11, w11);
        return top + bot;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TexSample FixedRgbaToSample(Vector128<int> sumI, float scale)
    {
        Vector128<float> f = Sse2.ConvertToVector128Single(sumI) * Vector128.Create(scale);
        return new TexSample
        {
            R = f.GetElement(0),
            G = f.GetElement(1),
            B = f.GetElement(2),
            A = f.GetElement(3),
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TexSample SampleMipBilinear(uint* texBase, in TextureMip mip, float u, float v)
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

        uint* px = texBase + mip.PixelOffset;
        int mw = mip.Width;
        Vector128<int> s = BilinearBlend4U32Fixed(
            px[py0 * mw + px0], px[py0 * mw + px1],
            px[py1 * mw + px0], px[py1 * mw + px1], tx, ty);
        return FixedRgbaToSample(s, Inv255Fixed16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HSum8(Vector256<int> v)
    {
        Vector128<int> lo = v.GetLower() + v.GetUpper();
        Vector128<int> hi = Sse2.Shuffle(lo, 0x4E);
        Vector128<int> s = lo + hi;
        return s.ToScalar() + Sse2.Shuffle(s, 0xB1).ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TexSample SampleTextureAnisoFast(
        uint* texBase, in Texture tex, in AnisoParams ap, float u, float v)
    {
        ref readonly TextureMip mip = ref tex.Mips[ap.MipIdx];
        if (ap.Taps == 1) return SampleMipBilinear(texBase, in mip, u, v);

        int mw = mip.Width;
        int wMask = mip.WMask;
        int hMask = mip.HMask;
        bool isPow2 = wMask != 0 && hMask != 0;
        uint* px = texBase + mip.PixelOffset;

        // Hybrid AVX2 Gather path (taps >= 5 on power-of-2 mips — matches C++ Step 11!)
        if (Avx2.IsSupported && isPow2 && ap.Taps >= 5)
        {
            float mwF = mw, mhF = mip.Height;
            Vector256<float> vt = Vector256.Create(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f);
            Vector256<float> fu = MathSimd.Fmadd8(Vector256.Create(ap.StepU * mwF), vt, Vector256.Create((u + ap.StartOffU) * mwF - 0.5f));
            Vector256<float> fv = MathSimd.Fmadd8(Vector256.Create(ap.StepV * mhF), vt, Vector256.Create((v + ap.StartOffV) * mhF - 0.5f));

            Vector256<float> flU = Avx.Floor(fu);
            Vector256<float> flV = Avx.Floor(fv);
            Vector256<int> x0 = Avx.ConvertToVector256Int32(flU);
            Vector256<int> y0 = Avx.ConvertToVector256Int32(flV);

            Vector256<int> tx = Avx.ConvertToVector256Int32WithTruncation((fu - flU) * Vector256.Create(256.0f));
            Vector256<int> ty = Avx.ConvertToVector256Int32WithTruncation((fv - flV) * Vector256.Create(256.0f));
            Vector256<int> itx = Vector256.Create(256) - tx;
            Vector256<int> ity = Vector256.Create(256) - ty;

            Vector256<int> vWMask = Vector256.Create(wMask);
            Vector256<int> vHMask = Vector256.Create(hMask);
            Vector256<int> vOne = Vector256<int>.One;
            Vector128<int> vWShift = Vector128.CreateScalar(mip.WShift);
            Vector256<int> px0 = x0 & vWMask;
            Vector256<int> px1 = (x0 + vOne) & vWMask;
            Vector256<int> py0 = Avx2.ShiftLeftLogical(y0 & vHMask, vWShift);
            Vector256<int> py1 = Avx2.ShiftLeftLogical((y0 + vOne) & vHMask, vWShift);

            Vector256<int> mask = Avx2.CompareGreaterThan(Vector256.Create(ap.Taps), GatherTapIdx);
            Vector256<int> zero = Vector256<int>.Zero;

            Vector256<int> c00 = Avx2.GatherMaskVector256(zero, (int*)px, py0 + px0, mask, 4);
            Vector256<int> c10 = Avx2.GatherMaskVector256(zero, (int*)px, py0 + px1, mask, 4);
            Vector256<int> c01 = Avx2.GatherMaskVector256(zero, (int*)px, py1 + px0, mask, 4);
            Vector256<int> c11 = Avx2.GatherMaskVector256(zero, (int*)px, py1 + px1, mask, 4);

            Vector256<int> ff = Vector256.Create(0xFF);
            Vector256<int> w00 = Avx2.MultiplyLow(itx, ity);
            Vector256<int> w10 = Avx2.MultiplyLow(tx, ity);
            Vector256<int> w01 = Avx2.MultiplyLow(itx, ty);
            Vector256<int> w11 = Avx2.MultiplyLow(tx, ty);

            Vector256<int> r =
                Avx2.MultiplyLow(c00 & ff, w00) + Avx2.MultiplyLow(c10 & ff, w10) +
                Avx2.MultiplyLow(c01 & ff, w01) + Avx2.MultiplyLow(c11 & ff, w11);
            Vector256<int> g =
                Avx2.MultiplyLow(Avx2.ShiftRightLogical(c00, 8) & ff, w00) + Avx2.MultiplyLow(Avx2.ShiftRightLogical(c10, 8) & ff, w10) +
                Avx2.MultiplyLow(Avx2.ShiftRightLogical(c01, 8) & ff, w01) + Avx2.MultiplyLow(Avx2.ShiftRightLogical(c11, 8) & ff, w11);
            Vector256<int> b =
                Avx2.MultiplyLow(Avx2.ShiftRightLogical(c00, 16) & ff, w00) + Avx2.MultiplyLow(Avx2.ShiftRightLogical(c10, 16) & ff, w10) +
                Avx2.MultiplyLow(Avx2.ShiftRightLogical(c01, 16) & ff, w01) + Avx2.MultiplyLow(Avx2.ShiftRightLogical(c11, 16) & ff, w11);
            Vector256<int> a =
                Avx2.MultiplyLow(Avx2.ShiftRightLogical(c00, 24), w00) + Avx2.MultiplyLow(Avx2.ShiftRightLogical(c10, 24), w10) +
                Avx2.MultiplyLow(Avx2.ShiftRightLogical(c01, 24), w01) + Avx2.MultiplyLow(Avx2.ShiftRightLogical(c11, 24), w11);

            float gScale = Inv255Fixed16 * ap.InvTaps;
            return new TexSample
            {
                R = HSum8(r) * gScale,
                G = HSum8(g) * gScale,
                B = HSum8(b) * gScale,
                A = HSum8(a) * gScale,
            };
        }

        // Fast fixed-point SSE4.1 loop (taps <= 4)
        float smw = mw, smh = mip.Height;
        float su = (u + ap.StartOffU) * smw - 0.5f;
        float sv = (v + ap.StartOffV) * smh - 0.5f;
        float dsu = ap.StepU * smw;
        float dsv = ap.StepV * smh;

        Vector128<int> acc = Vector128<int>.Zero;
        for (int t = 0; t < ap.Taps; t++)
        {
            int x0 = MathSimd.FastFloorI32(su);
            int y0 = MathSimd.FastFloorI32(sv);
            int tx = (int)((su - x0) * 256.0f);
            int ty = (int)((sv - y0) * 256.0f);

            int px0, px1, py0, py1;
            if (isPow2)
            {
                int wShift = mip.WShift;
                px0 = x0 & wMask;
                px1 = (x0 + 1) & wMask;
                py0 = (y0 & hMask) << wShift;
                py1 = ((y0 + 1) & hMask) << wShift;
            }
            else
            {
                int mh = mip.Height;
                px0 = ((x0 % mw) + mw) % mw;
                px1 = (px0 + 1 == mw) ? 0 : px0 + 1;
                int ry0 = ((y0 % mh) + mh) % mh;
                int ry1 = (ry0 + 1 == mh) ? 0 : ry0 + 1;
                py0 = ry0 * mw;
                py1 = ry1 * mw;
            }

            acc += BilinearBlend4U32Fixed(px[py0 + px0], px[py0 + px1], px[py1 + px0], px[py1 + px1], tx, ty);
            su += dsu;
            sv += dsv;
        }
        return FixedRgbaToSample(acc, Inv255Fixed16 * ap.InvTaps);
    }

    // ---------------------------------------------------------------------
    // Pass 3: 2x2 Quad Rasterizer (Raw Pointers + SSE/FMA + Generic Shader)
    // ---------------------------------------------------------------------
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float EdgeFn(float ax, float ay, float bx, float by, float px, float py) =>
        (bx - ax) * (py - ay) - (by - ay) * (px - ax);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void RasterizeTri<TShader>(
        Scene scene,
        uint* blobU32,
        ScreenTri* st,
        in Material mat,
        float* depth,
        float* cr,
        float* cg,
        float* cb,
        int tMinX, int tMaxX, int tMinY, int tMaxY)
        where TShader : struct, IShaderFlags
    {
        int x0 = MathSimd.MaxI(st->MinX, tMinX) & ~1;
        int x1 = MathSimd.MinI(st->MaxX, tMaxX);
        int y0 = MathSimd.MaxI(st->MinY, tMinY) & ~1;
        int y1 = MathSimd.MinI(st->MaxY, tMaxY);
        if (x0 > x1 || y0 > y1) return;

        float invArea = st->InvArea;
        float step0X = (st->Sy1 - st->Sy2) * invArea;
        float step0Y = (st->Sx2 - st->Sx1) * invArea;
        float step1X = (st->Sy2 - st->Sy0) * invArea;
        float step1Y = (st->Sx0 - st->Sx2) * invArea;

        float startPx = x0 + 0.5f;
        float startPy = y0 + 0.5f;
        float rowB0 = EdgeFn(st->Sx1, st->Sy1, st->Sx2, st->Sy2, startPx, startPy) * invArea;
        float rowB1 = EdgeFn(st->Sx2, st->Sy2, st->Sx0, st->Sy0, startPx, startPy) * invArea;

        Vector128<float> qOff0 = Vector128.Create(0.0f, step0X, step0Y, step0X + step0Y);
        Vector128<float> qOff1 = Vector128.Create(0.0f, step1X, step1Y, step1X + step1Y);
        Vector128<float> vZero = Vector128<float>.Zero;
        Vector128<float> vOne = Vector128<float>.One;
        Vector128<float> vHalf = Vector128.Create(0.5f);
        Vector128<float> vEpsN = Vector128.Create(1e-12f);
        Vector128<float> vNegOne = Vector128.Create(-1.0f);
        Vector128<float> vTanW = Vector128.Create(st->TanW);
        Vector128<float> vCamX = Vector128.Create(_curCamX);
        Vector128<float> vCamY = Vector128.Create(_curCamY);
        Vector128<float> vCamZ = Vector128.Create(_curCamZ);
        Vector128<float> vSpecS = Vector128.Create(0.22f);
        Vector128<float> vD2Off = Vector128.Create(0.25f);

        PreparedLight* lights = _prepLights;
        int lightCount = _curLightCount;
        bool enableAniso = _curEnableAniso;

        float* qz = stackalloc float[4];
        float* qu = stackalloc float[4];
        float* qv = stackalloc float[4];
        float* qlr = stackalloc float[4];
        float* qlg = stackalloc float[4];
        float* qlb = stackalloc float[4];
        float* qtnx = stackalloc float[4];
        float* qtny = stackalloc float[4];
        float* qtnz = stackalloc float[4];
        float* orA = stackalloc float[4];
        float* ogA = stackalloc float[4];
        float* obA = stackalloc float[4];
        int* qpidx = stackalloc int[4];

        for (int qy = y0; qy <= y1; qy += 2)
        {
            float b0Cur = rowB0;
            float b1Cur = rowB1;
            int row0 = (qy - tMinY) << 5;
            int row1 = row0 + TileSize;

            for (int qx = x0; qx <= x1; qx += 2)
            {
                Vector128<float> vB0 = Vector128.Create(b0Cur) + qOff0;
                Vector128<float> vB1 = Vector128.Create(b1Cur) + qOff1;
                Vector128<float> vB2 = vOne - vB0 - vB1;

                Vector128<float> vCov =
                    Sse.CompareGreaterThanOrEqual(vB0, vZero) &
                    Sse.CompareGreaterThanOrEqual(vB1, vZero) &
                    Sse.CompareGreaterThanOrEqual(vB2, vZero);
                uint mask = (uint)Sse.MoveMask(vCov);
                if (mask != 0)
                {
                    if (qx + 1 > tMaxX) mask &= ~0xAu;
                    if (qy + 1 > tMaxY) mask &= ~0xCu;

                    if (mask != 0)
                    {
                        Vector128<float> vZ = MathSimd.Fmadd4(vB0, Vector128.Create(st->Sz0),
                                              MathSimd.Fmadd4(vB1, Vector128.Create(st->Sz1), vB2 * Vector128.Create(st->Sz2)));
                        Sse.Store(qz, vZ);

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
                            Vector128<float> vInvW = MathSimd.Fmadd4(vB0, Vector128.Create(st->InvW0),
                                                     MathSimd.Fmadd4(vB1, Vector128.Create(st->InvW1), vB2 * Vector128.Create(st->InvW2)));
                            Vector128<float> rcpW = Sse.Reciprocal(vInvW);
                            Vector128<float> vW = rcpW * (Vector128.Create(2.0f) - vInvW * rcpW);

                            Vector128<float> vU = MathSimd.Fmadd4(vB0, Vector128.Create(st->UOw0),
                                                  MathSimd.Fmadd4(vB1, Vector128.Create(st->UOw1), vB2 * Vector128.Create(st->UOw2))) * vW;
                            Vector128<float> vV = MathSimd.Fmadd4(vB0, Vector128.Create(st->VOw0),
                                                  MathSimd.Fmadd4(vB1, Vector128.Create(st->VOw1), vB2 * Vector128.Create(st->VOw2))) * vW;
                            Sse.Store(qu, vU);
                            Sse.Store(qv, vV);

                            AnisoParams ap = default;
                            int normMip = 0;
                            if (TShader.HasAlbedo)
                            {
                                ref readonly Texture atex = ref scene.Textures[mat.AlbedoTex];
                                ap = ComputeAnisoParams(in atex, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], enableAniso);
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
                                    qlr[p] = qlg[p] = qlb[p] = qtnx[p] = qtny[p] = 0.0f;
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

                            Vector128<float> vLr = Sse.LoadVector128(qlr);
                            Vector128<float> vLg = Sse.LoadVector128(qlg);
                            Vector128<float> vLb = Sse.LoadVector128(qlb);

                            Vector128<float> vWpx = MathSimd.Fmadd4(vB0, Vector128.Create(st->WxOw0),
                                                    MathSimd.Fmadd4(vB1, Vector128.Create(st->WxOw1), vB2 * Vector128.Create(st->WxOw2))) * vW;
                            Vector128<float> vWpy = MathSimd.Fmadd4(vB0, Vector128.Create(st->WyOw0),
                                                    MathSimd.Fmadd4(vB1, Vector128.Create(st->WyOw1), vB2 * Vector128.Create(st->WyOw2))) * vW;
                            Vector128<float> vWpz = MathSimd.Fmadd4(vB0, Vector128.Create(st->WzOw0),
                                                    MathSimd.Fmadd4(vB1, Vector128.Create(st->WzOw1), vB2 * Vector128.Create(st->WzOw2))) * vW;

                            Vector128<float> vNx = MathSimd.Fmadd4(vB0, Vector128.Create(st->NxOw0),
                                                   MathSimd.Fmadd4(vB1, Vector128.Create(st->NxOw1), vB2 * Vector128.Create(st->NxOw2))) * vW;
                            Vector128<float> vNy = MathSimd.Fmadd4(vB0, Vector128.Create(st->NyOw0),
                                                   MathSimd.Fmadd4(vB1, Vector128.Create(st->NyOw1), vB2 * Vector128.Create(st->NyOw2))) * vW;
                            Vector128<float> vNz = MathSimd.Fmadd4(vB0, Vector128.Create(st->NzOw0),
                                                   MathSimd.Fmadd4(vB1, Vector128.Create(st->NzOw1), vB2 * Vector128.Create(st->NzOw2))) * vW;
                            {
                                Vector128<float> len2 = MathSimd.Dot3_4(vNx, vNy, vNz, vNx, vNy, vNz);
                                Vector128<float> ok = Sse.CompareGreaterThan(len2, vEpsN);
                                Vector128<float> inv = MathSimd.Rsqrt4(Sse.Max(len2, vEpsN));
                                vNx = MathSimd.Select4(ok, vNx * inv, vZero);
                                vNy = MathSimd.Select4(ok, vNy * inv, vOne);
                                vNz = MathSimd.Select4(ok, vNz * inv, vZero);
                            }

                            if (TShader.HasNormal)
                            {
                                Vector128<float> vTnx = Sse.LoadVector128(qtnx);
                                Vector128<float> vTny = Sse.LoadVector128(qtny);
                                Vector128<float> vTnz = Sse.LoadVector128(qtnz);

                                Vector128<float> vTx = MathSimd.Fmadd4(vB0, Vector128.Create(st->TxOw0),
                                                       MathSimd.Fmadd4(vB1, Vector128.Create(st->TxOw1), vB2 * Vector128.Create(st->TxOw2))) * vW;
                                Vector128<float> vTy = MathSimd.Fmadd4(vB0, Vector128.Create(st->TyOw0),
                                                       MathSimd.Fmadd4(vB1, Vector128.Create(st->TyOw1), vB2 * Vector128.Create(st->TyOw2))) * vW;
                                Vector128<float> vTz = MathSimd.Fmadd4(vB0, Vector128.Create(st->TzOw0),
                                                       MathSimd.Fmadd4(vB1, Vector128.Create(st->TzOw1), vB2 * Vector128.Create(st->TzOw2))) * vW;

                                Vector128<float> ndt = MathSimd.Dot3_4(vNx, vNy, vNz, vTx, vTy, vTz);
                                Vector128<float> negNdt = vNegOne * ndt;
                                vTx = MathSimd.Fmadd4(negNdt, vNx, vTx);
                                vTy = MathSimd.Fmadd4(negNdt, vNy, vTy);
                                vTz = MathSimd.Fmadd4(negNdt, vNz, vTz);
                                {
                                    Vector128<float> len2 = MathSimd.Dot3_4(vTx, vTy, vTz, vTx, vTy, vTz);
                                    Vector128<float> ok = Sse.CompareGreaterThan(len2, vEpsN);
                                    Vector128<float> inv = MathSimd.Rsqrt4(Sse.Max(len2, vEpsN));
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
                                    Vector128<float> ok = Sse.CompareGreaterThan(len2, vEpsN);
                                    Vector128<float> inv = MathSimd.Rsqrt4(Sse.Max(len2, vEpsN));
                                    vNx = MathSimd.Select4(ok, pnx * inv, vZero);
                                    vNy = MathSimd.Select4(ok, pny * inv, vOne);
                                    vNz = MathSimd.Select4(ok, pnz * inv, vZero);
                                }
                            }

                            Vector128<float> vHemi = MathSimd.Fmadd4(vNy, vHalf, vHalf);
                            Vector128<float> vOutR = vLr * MathSimd.Fmadd4(Vector128.Create(0.14f), vHemi, Vector128.Create(0.10f));
                            Vector128<float> vOutG = vLg * MathSimd.Fmadd4(Vector128.Create(0.15f), vHemi, Vector128.Create(0.11f));
                            Vector128<float> vOutB = vLb * MathSimd.Fmadd4(Vector128.Create(0.16f), vHemi, Vector128.Create(0.14f));

                            Vector128<float> vVx = vCamX - vWpx;
                            Vector128<float> vVy = vCamY - vWpy;
                            Vector128<float> vVz = vCamZ - vWpz;
                            {
                                Vector128<float> len2 = MathSimd.Dot3_4(vVx, vVy, vVz, vVx, vVy, vVz);
                                Vector128<float> ok = Sse.CompareGreaterThan(len2, vEpsN);
                                Vector128<float> inv = MathSimd.Rsqrt4(Sse.Max(len2, vEpsN));
                                vVx = MathSimd.Select4(ok, vVx * inv, vZero);
                                vVy = MathSimd.Select4(ok, vVy * inv, vOne);
                                vVz = MathSimd.Select4(ok, vVz * inv, vZero);
                            }

                            for (int li = 0; li < lightCount; li++)
                            {
                                PreparedLight* lgt = lights + li;
                                Vector128<float> vLx, vLy, vLz, vAtten;
                                if (lgt->Type == RbProtocol.LightDirectional)
                                {
                                    vLx = Vector128.Create(lgt->Px);
                                    vLy = Vector128.Create(lgt->Py);
                                    vLz = Vector128.Create(lgt->Pz);
                                    vAtten = Vector128.Create(lgt->Intensity);
                                }
                                else
                                {
                                    Vector128<float> tlx = Vector128.Create(lgt->Px) - vWpx;
                                    Vector128<float> tly = Vector128.Create(lgt->Py) - vWpy;
                                    Vector128<float> tlz = Vector128.Create(lgt->Pz) - vWpz;
                                    Vector128<float> d2 = MathSimd.Dot3_4(tlx, tly, tlz, tlx, tly, tlz) + vD2Off;
                                    Vector128<float> inv = MathSimd.Rsqrt4(d2);
                                    vLx = tlx * inv;
                                    vLy = tly * inv;
                                    vLz = tlz * inv;
                                    vAtten = Vector128.Create(lgt->Intensity) * (inv * inv);
                                }

                                Vector128<float> vNdl = Sse.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vLx, vLy, vLz));
                                Vector128<float> vLit = Sse.CompareGreaterThan(vNdl, vZero);
                                if (Sse.MoveMask(vLit) != 0)
                                {
                                    Vector128<float> vHx = vLx + vVx;
                                    Vector128<float> vHy = vLy + vVy;
                                    Vector128<float> vHz = vLz + vVz;
                                    Vector128<float> hlen2 = MathSimd.Dot3_4(vHx, vHy, vHz, vHx, vHy, vHz);
                                    Vector128<float> hok = Sse.CompareGreaterThan(hlen2, vEpsN);
                                    Vector128<float> hinv = MathSimd.Rsqrt4(Sse.Max(hlen2, vEpsN));
                                    vHx = MathSimd.Select4(hok, vHx * hinv, vZero);
                                    vHy = MathSimd.Select4(hok, vHy * hinv, vOne);
                                    vHz = MathSimd.Select4(hok, vHz * hinv, vZero);

                                    Vector128<float> vNdh = Sse.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vHx, vHy, vHz));
                                    Vector128<float> vSpec = vNdh * vNdh;
                                    vSpec *= vSpec;
                                    vSpec *= vSpec;
                                    vSpec *= vSpec;
                                    vSpec *= vSpec;
                                    vSpec *= vSpecS;

                                    Vector128<float> vDiff = vNdl * vAtten;
                                    Vector128<float> vSp = Sse.And(vLit, vSpec * vAtten);

                                    vOutR = MathSimd.Fmadd4(MathSimd.Fmadd4(vLr, vDiff, vSp), Vector128.Create(lgt->Cr), vOutR);
                                    vOutG = MathSimd.Fmadd4(MathSimd.Fmadd4(vLg, vDiff, vSp), Vector128.Create(lgt->Cg), vOutG);
                                    vOutB = MathSimd.Fmadd4(MathSimd.Fmadd4(vLb, vDiff, vSp), Vector128.Create(lgt->Cb), vOutB);
                                }
                            }

                            Sse.Store(orA, vOutR);
                            Sse.Store(ogA, vOutG);
                            Sse.Store(obA, vOutB);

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
    private static float ComputeTileMaxZ(float* depth, int tw, int th)
    {
        float maxZ = 0.0f;
        if (Avx512F.IsSupported && tw == TileSize)
        {
            Vector512<float> vMax = Vector512<float>.Zero;
            for (int ly = 0; ly < th; ly++)
            {
                float* row = depth + (ly << 5);
                vMax = Avx512F.Max(vMax, Avx512F.LoadVector512(row));
                vMax = Avx512F.Max(vMax, Avx512F.LoadVector512(row + 16));
            }
            float* tmp = stackalloc float[16];
            Avx512F.Store(tmp, vMax);
            for (int i = 0; i < 16; i++)
                if (tmp[i] > maxZ) maxZ = tmp[i];
            return maxZ;
        }
        if (Avx.IsSupported && tw == TileSize)
        {
            Vector256<float> vMax = Vector256<float>.Zero;
            for (int ly = 0; ly < th; ly++)
            {
                float* row = depth + (ly << 5);
                vMax = Avx.Max(vMax, Avx.LoadVector256(row));
                vMax = Avx.Max(vMax, Avx.LoadVector256(row + 8));
                vMax = Avx.Max(vMax, Avx.LoadVector256(row + 16));
                vMax = Avx.Max(vMax, Avx.LoadVector256(row + 24));
            }
            float* tmp = stackalloc float[8];
            Avx.Store(tmp, vMax);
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

    private static readonly Vector512<float> V16Dx = Vector512.Create(0f,1f,2f,3f, 0f,1f,2f,3f, 0f,1f,2f,3f, 0f,1f,2f,3f);
    private static readonly Vector512<float> V16Dy = Vector512.Create(0f,0f,0f,0f, 1f,1f,1f,1f, 2f,2f,2f,2f, 3f,3f,3f,3f);
    private static readonly Vector512<float> V16Tap = Vector512.Create(0f,1f,2f,3f, 0f,1f,2f,3f, 0f,1f,2f,3f, 0f,1f,2f,3f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Dot3_16(
        Vector512<float> ax, Vector512<float> ay, Vector512<float> az,
        Vector512<float> bx, Vector512<float> by, Vector512<float> bz) =>
        Avx512F.FusedMultiplyAdd(ax, bx, Avx512F.FusedMultiplyAdd(ay, by, az * bz));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Rsqrt16(Vector512<float> x) =>
        Vector512<float>.One / Avx512F.Sqrt(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Rcp16(Vector512<float> x) =>
        Vector512<float>.One / x;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Load4x4F32(float* basePtr, int stride)
    {
        Vector512<float> v = Avx512F.InsertVector128(Vector512<float>.Zero, Vector128.Load(basePtr), 0);
        v = Avx512F.InsertVector128(v, Vector128.Load(basePtr + stride), 1);
        v = Avx512F.InsertVector128(v, Vector128.Load(basePtr + stride * 2), 2);
        v = Avx512F.InsertVector128(v, Vector128.Load(basePtr + stride * 3), 3);
        return v;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<uint> Load4x4U32(uint* basePtr, int stride)
    {
        Vector512<uint> v = Avx512F.InsertVector128(Vector512<uint>.Zero, Vector128.Load(basePtr), 0);
        v = Avx512F.InsertVector128(v, Vector128.Load(basePtr + stride), 1);
        v = Avx512F.InsertVector128(v, Vector128.Load(basePtr + stride * 2), 2);
        v = Avx512F.InsertVector128(v, Vector128.Load(basePtr + stride * 3), 3);
        return v;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store4x4F32(float* basePtr, int stride, Vector512<float> v)
    {
        Vector128.Store(Avx512F.ExtractVector128(v, 0), basePtr);
        Vector128.Store(Avx512F.ExtractVector128(v, 1), basePtr + stride);
        Vector128.Store(Avx512F.ExtractVector128(v, 2), basePtr + stride * 2);
        Vector128.Store(Avx512F.ExtractVector128(v, 3), basePtr + stride * 3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store4x4U32(uint* basePtr, int stride, Vector512<uint> v)
    {
        Vector128.Store(Avx512F.ExtractVector128(v, 0), basePtr);
        Vector128.Store(Avx512F.ExtractVector128(v, 1), basePtr + stride);
        Vector128.Store(Avx512F.ExtractVector128(v, 2), basePtr + stride * 2);
        Vector128.Store(Avx512F.ExtractVector128(v, 3), basePtr + stride * 3);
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SampleMipBilinearPow2_16Avx512(
        uint* blobU32, in TextureMip mip,
        Vector512<float> vu, Vector512<float> vv,
        out Vector512<float> outR, out Vector512<float> outG, out Vector512<float> outB)
    {
        Vector512<float> vNegHalf = Vector512.Create(-0.5f);
        Vector512<float> vFx = Avx512F.FusedMultiplyAdd(vu, Vector512.Create((float)mip.Width), vNegHalf);
        Vector512<float> vFy = Avx512F.FusedMultiplyAdd(vv, Vector512.Create((float)mip.Height), vNegHalf);
        Vector512<float> vFlx = Avx512F.RoundScale(vFx, 0x09); // floor
        Vector512<float> vFly = Avx512F.RoundScale(vFy, 0x09);
        Vector512<int> vIx = Avx512F.ConvertToVector512Int32WithTruncation(vFlx);
        Vector512<int> vIy = Avx512F.ConvertToVector512Int32WithTruncation(vFly);

        Vector512<float> v256 = Vector512.Create(256.0f);
        Vector512<int> vTx = Avx512F.ConvertToVector512Int32WithTruncation((vFx - vFlx) * v256);
        Vector512<int> vTy = Avx512F.ConvertToVector512Int32WithTruncation((vFy - vFly) * v256);
        Vector512<int> vOmx = Vector512.Create(256) - vTx;
        Vector512<int> vOmy = Vector512.Create(256) - vTy;

        Vector512<int> vWMask = Vector512.Create(mip.WMask);
        Vector512<int> vHMask = Vector512.Create(mip.HMask);
        Vector512<int> vOneI = Vector512<int>.One;
        Vector512<int> vX0 = vIx & vWMask;
        Vector512<int> vX1 = (vIx + vOneI) & vWMask;
        Vector512<int> vR0 = Avx512F.ShiftLeftLogical(vIy & vHMask, (byte)mip.WShift);
        Vector512<int> vR1 = Avx512F.ShiftLeftLogical((vIy + vOneI) & vHMask, (byte)mip.WShift);

        int* basePtr = (int*)(blobU32 + mip.PixelOffset);
        Vector512<int> idx00 = vR0 + vX0;
        Vector512<int> idx10 = vR0 + vX1;
        Vector512<int> idx01 = vR1 + vX0;
        Vector512<int> idx11 = vR1 + vX1;
        Vector512<int> c00 = Vector512.Create(Avx2.GatherVector256(basePtr, idx00.GetLower(), 4), Avx2.GatherVector256(basePtr, idx00.GetUpper(), 4));
        Vector512<int> c10 = Vector512.Create(Avx2.GatherVector256(basePtr, idx10.GetLower(), 4), Avx2.GatherVector256(basePtr, idx10.GetUpper(), 4));
        Vector512<int> c01 = Vector512.Create(Avx2.GatherVector256(basePtr, idx01.GetLower(), 4), Avx2.GatherVector256(basePtr, idx01.GetUpper(), 4));
        Vector512<int> c11 = Vector512.Create(Avx2.GatherVector256(basePtr, idx11.GetLower(), 4), Avx2.GatherVector256(basePtr, idx11.GetUpper(), 4));

        Vector512<int> w00 = vOmx * vOmy;
        Vector512<int> w10 = vTx * vOmy;
        Vector512<int> w01 = vOmx * vTy;
        Vector512<int> w11 = vTx * vTy;
        Vector512<int> ff = Vector512.Create(0xFF);
        Vector512<float> vInv = Vector512.Create(1.0f / (255.0f * 65536.0f));

        Vector512<int> rAcc = ((c00 & ff) * w00 + (c10 & ff) * w10) + ((c01 & ff) * w01 + (c11 & ff) * w11);
        Vector512<int> gAcc = ((Avx512F.ShiftRightLogical(c00, 8) & ff) * w00 + (Avx512F.ShiftRightLogical(c10, 8) & ff) * w10)
                            + ((Avx512F.ShiftRightLogical(c01, 8) & ff) * w01 + (Avx512F.ShiftRightLogical(c11, 8) & ff) * w11);
        Vector512<int> bAcc = ((Avx512F.ShiftRightLogical(c00, 16) & ff) * w00 + (Avx512F.ShiftRightLogical(c10, 16) & ff) * w10)
                            + ((Avx512F.ShiftRightLogical(c01, 16) & ff) * w01 + (Avx512F.ShiftRightLogical(c11, 16) & ff) * w11);

        outR = Avx512F.ConvertToVector512Single(rAcc) * vInv;
        outG = Avx512F.ConvertToVector512Single(gAcc) * vInv;
        outB = Avx512F.ConvertToVector512Single(bAcc) * vInv;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HSum4(Vector128<int> v)
    {
        Vector128<int> s = v + Sse2.Shuffle(v, 0x4E);
        s += Sse2.Shuffle(s, 0xB1);
        return s.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SampleQuadAnisoTaps4Avx512(
        uint* blobU32, in TextureMip mip, in AnisoParams ap,
        float u0, float u1, float u2, float u3,
        float v0, float v1, float v2, float v3,
        out float r0, out float r1, out float r2, out float r3,
        out float g0, out float g1, out float g2, out float g3,
        out float b0, out float b1, out float b2, out float b3)
    {
        Vector512<float> vBu = Vector512.Create(u0,u0,u0,u0, u1,u1,u1,u1, u2,u2,u2,u2, u3,u3,u3,u3);
        Vector512<float> vBv = Vector512.Create(v0,v0,v0,v0, v1,v1,v1,v1, v2,v2,v2,v2, v3,v3,v3,v3);
        Vector512<float> vSu = Avx512F.FusedMultiplyAdd(Vector512.Create(ap.StepU), V16Tap, vBu + Vector512.Create(ap.StartOffU));
        Vector512<float> vSv = Avx512F.FusedMultiplyAdd(Vector512.Create(ap.StepV), V16Tap, vBv + Vector512.Create(ap.StartOffV));

        Vector512<float> vNegHalf = Vector512.Create(-0.5f);
        Vector512<float> vFx = Avx512F.FusedMultiplyAdd(vSu, Vector512.Create((float)mip.Width), vNegHalf);
        Vector512<float> vFy = Avx512F.FusedMultiplyAdd(vSv, Vector512.Create((float)mip.Height), vNegHalf);
        Vector512<float> vFlx = Avx512F.RoundScale(vFx, 0x09);
        Vector512<float> vFly = Avx512F.RoundScale(vFy, 0x09);
        Vector512<int> vIx = Avx512F.ConvertToVector512Int32WithTruncation(vFlx);
        Vector512<int> vIy = Avx512F.ConvertToVector512Int32WithTruncation(vFly);

        Vector512<float> v256 = Vector512.Create(256.0f);
        Vector512<int> vTx = Avx512F.ConvertToVector512Int32WithTruncation((vFx - vFlx) * v256);
        Vector512<int> vTy = Avx512F.ConvertToVector512Int32WithTruncation((vFy - vFly) * v256);
        Vector512<int> vOmx = Vector512.Create(256) - vTx;
        Vector512<int> vOmy = Vector512.Create(256) - vTy;

        Vector512<int> vWMask = Vector512.Create(mip.WMask);
        Vector512<int> vHMask = Vector512.Create(mip.HMask);
        Vector512<int> vOneI = Vector512<int>.One;
        Vector512<int> vX0 = vIx & vWMask;
        Vector512<int> vX1 = (vIx + vOneI) & vWMask;
        Vector512<int> vR0 = Avx512F.ShiftLeftLogical(vIy & vHMask, (byte)mip.WShift);
        Vector512<int> vR1 = Avx512F.ShiftLeftLogical((vIy + vOneI) & vHMask, (byte)mip.WShift);

        Vector512<int> vMask = Vector512.LessThan(Vector512.Create(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3), Vector512.Create(ap.Taps));
        Vector256<int> zero256 = Vector256<int>.Zero;
        Vector256<int> mLo = vMask.GetLower();
        Vector256<int> mHi = vMask.GetUpper();
        int* basePtr = (int*)(blobU32 + mip.PixelOffset);

        Vector512<int> idx00 = vR0 + vX0;
        Vector512<int> idx10 = vR0 + vX1;
        Vector512<int> idx01 = vR1 + vX0;
        Vector512<int> idx11 = vR1 + vX1;
        Vector512<int> c00 = Vector512.Create(Avx2.GatherMaskVector256(zero256, basePtr, idx00.GetLower(), mLo, 4), Avx2.GatherMaskVector256(zero256, basePtr, idx00.GetUpper(), mHi, 4));
        Vector512<int> c10 = Vector512.Create(Avx2.GatherMaskVector256(zero256, basePtr, idx10.GetLower(), mLo, 4), Avx2.GatherMaskVector256(zero256, basePtr, idx10.GetUpper(), mHi, 4));
        Vector512<int> c01 = Vector512.Create(Avx2.GatherMaskVector256(zero256, basePtr, idx01.GetLower(), mLo, 4), Avx2.GatherMaskVector256(zero256, basePtr, idx01.GetUpper(), mHi, 4));
        Vector512<int> c11 = Vector512.Create(Avx2.GatherMaskVector256(zero256, basePtr, idx11.GetLower(), mLo, 4), Avx2.GatherMaskVector256(zero256, basePtr, idx11.GetUpper(), mHi, 4));

        Vector512<int> w00 = (vOmx * vOmy) & vMask;
        Vector512<int> w10 = (vTx * vOmy) & vMask;
        Vector512<int> w01 = (vOmx * vTy) & vMask;
        Vector512<int> w11 = (vTx * vTy) & vMask;
        Vector512<int> ff = Vector512.Create(0xFF);
        float inv = ap.InvTaps / (255.0f * 65536.0f);

        Vector512<int> rAcc = ((c00 & ff) * w00 + (c10 & ff) * w10) + ((c01 & ff) * w01 + (c11 & ff) * w11);
        Vector512<int> gAcc = ((Avx512F.ShiftRightLogical(c00, 8) & ff) * w00 + (Avx512F.ShiftRightLogical(c10, 8) & ff) * w10)
                            + ((Avx512F.ShiftRightLogical(c01, 8) & ff) * w01 + (Avx512F.ShiftRightLogical(c11, 8) & ff) * w11);
        Vector512<int> bAcc = ((Avx512F.ShiftRightLogical(c00, 16) & ff) * w00 + (Avx512F.ShiftRightLogical(c10, 16) & ff) * w10)
                            + ((Avx512F.ShiftRightLogical(c01, 16) & ff) * w01 + (Avx512F.ShiftRightLogical(c11, 16) & ff) * w11);

        r0 = HSum4(Avx512F.ExtractVector128(rAcc, 0)) * inv;
        r1 = HSum4(Avx512F.ExtractVector128(rAcc, 1)) * inv;
        r2 = HSum4(Avx512F.ExtractVector128(rAcc, 2)) * inv;
        r3 = HSum4(Avx512F.ExtractVector128(rAcc, 3)) * inv;
        g0 = HSum4(Avx512F.ExtractVector128(gAcc, 0)) * inv;
        g1 = HSum4(Avx512F.ExtractVector128(gAcc, 1)) * inv;
        g2 = HSum4(Avx512F.ExtractVector128(gAcc, 2)) * inv;
        g3 = HSum4(Avx512F.ExtractVector128(gAcc, 3)) * inv;
        b0 = HSum4(Avx512F.ExtractVector128(bAcc, 0)) * inv;
        b1 = HSum4(Avx512F.ExtractVector128(bAcc, 1)) * inv;
        b2 = HSum4(Avx512F.ExtractVector128(bAcc, 2)) * inv;
        b3 = HSum4(Avx512F.ExtractVector128(bAcc, 3)) * inv;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void VisWriteTri<TShader>(
        Scene scene,
        uint* blobU32,
        ScreenTri* st,
        in Material mat,
        uint visId,
        float* depth,
        uint* vis,
        float* qScratch,
        int* qpidx,
        int tMinX, int tMaxX, int tMinY, int tMaxY,
        ref int unfilled)
        where TShader : struct, IShaderFlags
    {
        if (TShader.AlphaCut && !TShader.HasAlbedo && mat.BaseColor3 < 0.5f) return;

        int x0 = MathSimd.MaxI(st->MinX, tMinX) & ~1;
        int x1 = MathSimd.MinI(st->MaxX, tMaxX);
        int y0 = MathSimd.MaxI(st->MinY, tMinY) & ~1;
        int y1 = MathSimd.MinI(st->MaxY, tMaxY);
        if (x0 > x1 || y0 > y1) return;

        float invArea = st->InvArea;
        float step0X = (st->Sy1 - st->Sy2) * invArea;
        float step0Y = (st->Sx2 - st->Sx1) * invArea;
        float step1X = (st->Sy2 - st->Sy0) * invArea;
        float step1Y = (st->Sx0 - st->Sx2) * invArea;

        float startPx = x0 + 0.5f;
        float startPy = y0 + 0.5f;
        float rowB0 = EdgeFn(st->Sx1, st->Sy1, st->Sx2, st->Sy2, startPx, startPy) * invArea;
        float rowB1 = EdgeFn(st->Sx2, st->Sy2, st->Sx0, st->Sy0, startPx, startPy) * invArea;

        Vector128<float> qOff0 = Vector128.Create(0.0f, step0X, step0Y, step0X + step0Y);
        Vector128<float> qOff1 = Vector128.Create(0.0f, step1X, step1Y, step1X + step1Y);
        Vector128<float> vZero = Vector128<float>.Zero;
        Vector128<float> vOne = Vector128<float>.One;
        Vector128<float> vSz0 = Vector128.Create(st->Sz0);
        Vector128<float> vSz1 = Vector128.Create(st->Sz1);
        Vector128<float> vSz2 = Vector128.Create(st->Sz2);
        bool enableAniso = _curEnableAniso;

        float* qz = qScratch;
        float* qu = qScratch + 4;
        float* qv = qScratch + 8;
        int matAlbedoTex = mat.AlbedoTex;
        float matBaseA = mat.BaseColor3;
        int unfilledLocal = unfilled;

        void ProcessQuad(int qx, int qy, float b0Cur, float b1Cur, uint boundMask, bool trivialIn)
        {
            Vector128<float> vB0 = Vector128.Create(b0Cur) + qOff0;
            Vector128<float> vB1 = Vector128.Create(b1Cur) + qOff1;
            Vector128<float> vB2 = vOne - vB0 - vB1;
            uint mask = boundMask;
            if (!trivialIn)
            {
                Vector128<float> vCov =
                    Sse.CompareGreaterThanOrEqual(vB0, vZero) &
                    Sse.CompareGreaterThanOrEqual(vB1, vZero) &
                    Sse.CompareGreaterThanOrEqual(vB2, vZero);
                mask &= (uint)Sse.MoveMask(vCov);
                if (mask == 0) return;
            }
            Vector128<float> vZ = MathSimd.Fmadd4(vB0, vSz0, MathSimd.Fmadd4(vB1, vSz1, vB2 * vSz2));
            Sse.Store(qz, vZ);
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
                    if (z >= 0.0f && z <= 1.0f && z < depth[qpidx[p]]) survive |= 1u << p;
                }
                if (survive == 0) return;
                Vector128<float> vInvW = MathSimd.Fmadd4(vB0, Vector128.Create(st->InvW0),
                                         MathSimd.Fmadd4(vB1, Vector128.Create(st->InvW1), vB2 * Vector128.Create(st->InvW2)));
                Vector128<float> rcpW = Sse.Reciprocal(vInvW);
                Vector128<float> vW = rcpW * (Vector128.Create(2.0f) - vInvW * rcpW);
                Vector128<float> vU = MathSimd.Fmadd4(vB0, Vector128.Create(st->UOw0),
                                      MathSimd.Fmadd4(vB1, Vector128.Create(st->UOw1), vB2 * Vector128.Create(st->UOw2))) * vW;
                Vector128<float> vV = MathSimd.Fmadd4(vB0, Vector128.Create(st->VOw0),
                                      MathSimd.Fmadd4(vB1, Vector128.Create(st->VOw1), vB2 * Vector128.Create(st->VOw2))) * vW;
                Sse.Store(qu, vU);
                Sse.Store(qv, vV);
                ref readonly Texture atex = ref scene.Textures[matAlbedoTex];
                AnisoParams ap = ComputeAnisoParams(in atex, qu[1] - qu[0], qv[1] - qv[0], qu[2] - qu[0], qv[2] - qv[0], enableAniso);
                while (survive != 0)
                {
                    int p = BitOperations.TrailingZeroCount(survive);
                    survive &= survive - 1u;
                    TexSample s = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[p], qv[p]);
                    if (s.A * matBaseA < 0.5f) continue;
                    int pidx = qpidx[p];
                    if (unfilledLocal != 0 && depth[pidx] == 1.0f) unfilledLocal--;
                    depth[pidx] = qz[p];
                    vis[pidx] = visId;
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
                    if (z >= 0.0f && z <= 1.0f && z < depth[pidx])
                    {
                        if (unfilledLocal != 0 && depth[pidx] == 1.0f) unfilledLocal--;
                        depth[pidx] = z;
                        vis[pidx] = visId;
                    }
                }
            }
        }

        bool useOpaque16 = !(TShader.AlphaCut && TShader.HasAlbedo) && Avx512F.IsSupported;
        Vector512<float> vStep0_4x4 = Avx512F.FusedMultiplyAdd(Vector512.Create(step0X), V16Dx, Vector512.Create(step0Y) * V16Dy);
        Vector512<float> vStep1_4x4 = Avx512F.FusedMultiplyAdd(Vector512.Create(step1X), V16Dx, Vector512.Create(step1Y) * V16Dy);
        Vector512<float> vOne16 = Vector512<float>.One;
        Vector512<float> vZero16 = Vector512<float>.Zero;
        Vector512<float> vSz0_16 = Vector512.Create(st->Sz0);
        Vector512<float> vSz1_16 = Vector512.Create(st->Sz1);
        Vector512<float> vSz2_16 = Vector512.Create(st->Sz2);
        Vector512<uint> vVis16 = Vector512.Create(visId);

        void ProcessBlock4x4Opaque(int bx, int by, int bxEnd, int byEnd, float b0Cur, float b1Cur, bool trivialIn)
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
            Vector512<float> vz = Avx512F.FusedMultiplyAdd(vb0, vSz0_16, Avx512F.FusedMultiplyAdd(vb1, vSz1_16, vb2 * vSz2_16));
            int lx = bx - tMinX;
            int ly = by - tMinY;
            int baseOff = (ly << 5) + lx;
            if (lx <= 28 && ly <= 28)
            {
                Vector512<float> vOldZ = Load4x4F32(depth + baseOff, TileSize);
                Vector512<float> vPass = Vector512.LessThan(vz, vOldZ)
                                       & Vector512.GreaterThanOrEqual(vz, vZero16)
                                       & Vector512.LessThanOrEqual(vz, vOne16);
                uint pass = mask & (uint)vPass.ExtractMostSignificantBits();
                if (pass == 0u) return;
                if (unfilledLocal != 0)
                {
                    uint wasEmpty = pass & (uint)Vector512.Equals(vOldZ, vOne16).ExtractMostSignificantBits();
                    unfilledLocal -= BitOperations.PopCount(wasEmpty);
                }
                Vector512<uint> vPassU = Vector512.Create(
                    (pass & 1u) != 0 ? ~0u : 0u, (pass & 2u) != 0 ? ~0u : 0u, (pass & 4u) != 0 ? ~0u : 0u, (pass & 8u) != 0 ? ~0u : 0u,
                    (pass & 16u) != 0 ? ~0u : 0u, (pass & 32u) != 0 ? ~0u : 0u, (pass & 64u) != 0 ? ~0u : 0u, (pass & 128u) != 0 ? ~0u : 0u,
                    (pass & 256u) != 0 ? ~0u : 0u, (pass & 512u) != 0 ? ~0u : 0u, (pass & 1024u) != 0 ? ~0u : 0u, (pass & 2048u) != 0 ? ~0u : 0u,
                    (pass & 4096u) != 0 ? ~0u : 0u, (pass & 8192u) != 0 ? ~0u : 0u, (pass & 16384u) != 0 ? ~0u : 0u, (pass & 32768u) != 0 ? ~0u : 0u);
                Vector512<float> vPassF = Vector512.AsSingle(vPassU);
                Store4x4F32(depth + baseOff, TileSize, Vector512.ConditionalSelect(vPassF, vz, vOldZ));
                Store4x4U32(vis + baseOff, TileSize, Vector512.ConditionalSelect(vPassU, vVis16, Load4x4U32(vis + baseOff, TileSize)));
            }
            else
            {
                float* zTmp = stackalloc float[16];
                Avx512F.Store(zTmp, vz);
                while (mask != 0u)
                {
                    int p = BitOperations.TrailingZeroCount(mask);
                    mask &= mask - 1u;
                    int pidx = baseOff + ((p >> 2) << 5) + (p & 3);
                    float z = zTmp[p];
                    if (z >= 0.0f && z <= 1.0f && z < depth[pidx])
                    {
                        if (unfilledLocal != 0 && depth[pidx] == 1.0f) unfilledLocal--;
                        depth[pidx] = z;
                        vis[pidx] = visId;
                    }
                }
            }
        }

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
                                ProcessBlock4x4Opaque(qx, qy, bxEnd, byEnd, b0Cur, b1Cur, trivialIn);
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
                                ProcessQuad(qx, qy, b0Cur, b1Cur, xMask & yMask, trivialIn);
                                b0Cur += step0X * 2.0f; b1Cur += step1X * 2.0f;
                            }
                            rb0 += step0Y * 2.0f; rb1 += step1Y * 2.0f;
                        }
                    }
                    blkB0 += step0X * 8.0f; blkB1 += step1X * 8.0f;
                }
                blockRowB0 += step0Y * 8.0f; blockRowB1 += step1Y * 8.0f;
            }
            unfilled = unfilledLocal;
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
                    ProcessBlock4x4Opaque(qx, qy, x1, y1, b0Cur, b1Cur, false);
                    b0Cur += step0X * 4.0f; b1Cur += step1X * 4.0f;
                }
                rb0 += step0Y * 4.0f; rb1 += step1Y * 4.0f;
            }
            unfilled = unfilledLocal;
            return;
        }

        for (int qy = y0; qy <= y1; qy += 2)
        {
            uint yMask = qy + 1 <= y1 ? 0xFu : 0x3u;
            float b0Cur = rowB0, b1Cur = rowB1;
            for (int qx = x0; qx <= x1; qx += 2)
            {
                uint xMask = qx + 1 <= x1 ? 0xFu : 0x5u;
                ProcessQuad(qx, qy, b0Cur, b1Cur, xMask & yMask, false);
                b0Cur += step0X * 2.0f; b1Cur += step1X * 2.0f;
            }
            rowB0 += step0Y * 2.0f; rowB1 += step1Y * 2.0f;
        }
        unfilled = unfilledLocal;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ShadeVisQuad<TShader>(
        Scene scene,
        uint* blobU32,
        ScreenTri* st,
        in Material mat,
        int qx, int qy, int tMinX, int tMinY,
        uint mask,
        float* qScratch,
        float* dstR, float* dstG, float* dstB)
        where TShader : struct, IShaderFlags
    {
        float invArea = st->InvArea;
        float step0X = (st->Sy1 - st->Sy2) * invArea;
        float step0Y = (st->Sx2 - st->Sx1) * invArea;
        float step1X = (st->Sy2 - st->Sy0) * invArea;
        float step1Y = (st->Sx0 - st->Sx2) * invArea;
        float px0 = qx + 0.5f, py0 = qy + 0.5f;
        float b0_0 = EdgeFn(st->Sx1, st->Sy1, st->Sx2, st->Sy2, px0, py0) * invArea;
        float b1_0 = EdgeFn(st->Sx2, st->Sy2, st->Sx0, st->Sy0, px0, py0) * invArea;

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

        Vector128<float> vInvW = MathSimd.Fmadd4(vB0, Vector128.Create(st->InvW0),
                                 MathSimd.Fmadd4(vB1, Vector128.Create(st->InvW1), vB2 * Vector128.Create(st->InvW2)));
        Vector128<float> rcpW = Sse.Reciprocal(vInvW);
        Vector128<float> vW = rcpW * (Vector128.Create(2.0f) - vInvW * rcpW);

        float* qu = qScratch;
        float* qv = qScratch + 4;
        float* qlr = qScratch + 8;
        float* qlg = qScratch + 12;
        float* qlb = qScratch + 16;
        float* qtnx = qScratch + 20;
        float* qtny = qScratch + 24;
        float* qtnz = qScratch + 28;
        float* orA = qScratch + 32;
        float* ogA = qScratch + 36;
        float* obA = qScratch + 40;

        Vector128<float> vU = MathSimd.Fmadd4(vB0, Vector128.Create(st->UOw0),
                              MathSimd.Fmadd4(vB1, Vector128.Create(st->UOw1), vB2 * Vector128.Create(st->UOw2))) * vW;
        Vector128<float> vV = MathSimd.Fmadd4(vB0, Vector128.Create(st->VOw0),
                              MathSimd.Fmadd4(vB1, Vector128.Create(st->VOw1), vB2 * Vector128.Create(st->VOw2))) * vW;
        Sse.Store(qu, vU);
        Sse.Store(qv, vV);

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
                float r = s.R * mat.BaseColor0;
                float g = s.G * mat.BaseColor1;
                float b = s.B * mat.BaseColor2;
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
                qtnx[p] = ns.R * 2.0f - 1.0f;
                qtny[p] = ns.G * 2.0f - 1.0f;
                qtnz[p] = ns.B * 2.0f - 1.0f;
            }
        }

        Vector128<float> vLr = Sse.LoadVector128(qlr);
        Vector128<float> vLg = Sse.LoadVector128(qlg);
        Vector128<float> vLb = Sse.LoadVector128(qlb);

        Vector128<float> vWpx = MathSimd.Fmadd4(vB0, Vector128.Create(st->WxOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st->WxOw1), vB2 * Vector128.Create(st->WxOw2))) * vW;
        Vector128<float> vWpy = MathSimd.Fmadd4(vB0, Vector128.Create(st->WyOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st->WyOw1), vB2 * Vector128.Create(st->WyOw2))) * vW;
        Vector128<float> vWpz = MathSimd.Fmadd4(vB0, Vector128.Create(st->WzOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st->WzOw1), vB2 * Vector128.Create(st->WzOw2))) * vW;

        Vector128<float> vNx = MathSimd.Fmadd4(vB0, Vector128.Create(st->NxOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st->NxOw1), vB2 * Vector128.Create(st->NxOw2))) * vW;
        Vector128<float> vNy = MathSimd.Fmadd4(vB0, Vector128.Create(st->NyOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st->NyOw1), vB2 * Vector128.Create(st->NyOw2))) * vW;
        Vector128<float> vNz = MathSimd.Fmadd4(vB0, Vector128.Create(st->NzOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st->NzOw1), vB2 * Vector128.Create(st->NzOw2))) * vW;
        {
            Vector128<float> len2 = MathSimd.Dot3_4(vNx, vNy, vNz, vNx, vNy, vNz);
            Vector128<float> ok = Sse.CompareGreaterThan(len2, vEpsN);
            Vector128<float> inv = MathSimd.Rsqrt4(Sse.Max(len2, vEpsN));
            vNx = MathSimd.Select4(ok, vNx * inv, vZero);
            vNy = MathSimd.Select4(ok, vNy * inv, vOne);
            vNz = MathSimd.Select4(ok, vNz * inv, vZero);
        }

        if (TShader.HasNormal)
        {
            Vector128<float> vTnx = Sse.LoadVector128(qtnx), vTny = Sse.LoadVector128(qtny), vTnz = Sse.LoadVector128(qtnz);
            Vector128<float> vTx = MathSimd.Fmadd4(vB0, Vector128.Create(st->TxOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st->TxOw1), vB2 * Vector128.Create(st->TxOw2))) * vW;
            Vector128<float> vTy = MathSimd.Fmadd4(vB0, Vector128.Create(st->TyOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st->TyOw1), vB2 * Vector128.Create(st->TyOw2))) * vW;
            Vector128<float> vTz = MathSimd.Fmadd4(vB0, Vector128.Create(st->TzOw0), MathSimd.Fmadd4(vB1, Vector128.Create(st->TzOw1), vB2 * Vector128.Create(st->TzOw2))) * vW;
            Vector128<float> ndt = MathSimd.Dot3_4(vNx, vNy, vNz, vTx, vTy, vTz);
            Vector128<float> negNdt = vNegOne * ndt;
            vTx = MathSimd.Fmadd4(negNdt, vNx, vTx); vTy = MathSimd.Fmadd4(negNdt, vNy, vTy); vTz = MathSimd.Fmadd4(negNdt, vNz, vTz);
            {
                Vector128<float> len2 = MathSimd.Dot3_4(vTx, vTy, vTz, vTx, vTy, vTz);
                Vector128<float> ok = Sse.CompareGreaterThan(len2, vEpsN);
                Vector128<float> inv = MathSimd.Rsqrt4(Sse.Max(len2, vEpsN));
                vTx = MathSimd.Select4(ok, vTx * inv, vZero); vTy = MathSimd.Select4(ok, vTy * inv, vOne); vTz = MathSimd.Select4(ok, vTz * inv, vZero);
            }
            Vector128<float> vTanW = Vector128.Create(st->TanW);
            Vector128<float> vBx = (vNy * vTz - vNz * vTy) * vTanW;
            Vector128<float> vBy = (vNz * vTx - vNx * vTz) * vTanW;
            Vector128<float> vBz = (vNx * vTy - vNy * vTx) * vTanW;
            Vector128<float> pnx = MathSimd.Fmadd4(vTx, vTnx, MathSimd.Fmadd4(vBx, vTny, vNx * vTnz));
            Vector128<float> pny = MathSimd.Fmadd4(vTy, vTnx, MathSimd.Fmadd4(vBy, vTny, vNy * vTnz));
            Vector128<float> pnz = MathSimd.Fmadd4(vTz, vTnx, MathSimd.Fmadd4(vBz, vTny, vNz * vTnz));
            {
                Vector128<float> len2 = MathSimd.Dot3_4(pnx, pny, pnz, pnx, pny, pnz);
                Vector128<float> ok = Sse.CompareGreaterThan(len2, vEpsN);
                Vector128<float> inv = MathSimd.Rsqrt4(Sse.Max(len2, vEpsN));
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
            Vector128<float> ok = Sse.CompareGreaterThan(len2, vEpsN);
            Vector128<float> inv = MathSimd.Rsqrt4(Sse.Max(len2, vEpsN));
            vVx = MathSimd.Select4(ok, vVx * inv, vZero); vVy = MathSimd.Select4(ok, vVy * inv, vOne); vVz = MathSimd.Select4(ok, vVz * inv, vZero);
        }

        PreparedLight* lights = _prepLights;
        int lightCount = _curLightCount;
        for (int li = 0; li < lightCount; li++)
        {
            PreparedLight* lgt = lights + li;
            Vector128<float> vLx, vLy, vLz, vAtten;
            if (lgt->Type == RbProtocol.LightDirectional)
            {
                vLx = Vector128.Create(lgt->Px); vLy = Vector128.Create(lgt->Py); vLz = Vector128.Create(lgt->Pz);
                vAtten = Vector128.Create(lgt->Intensity);
            }
            else
            {
                Vector128<float> tlx = Vector128.Create(lgt->Px) - vWpx;
                Vector128<float> tly = Vector128.Create(lgt->Py) - vWpy;
                Vector128<float> tlz = Vector128.Create(lgt->Pz) - vWpz;
                Vector128<float> d2 = MathSimd.Dot3_4(tlx, tly, tlz, tlx, tly, tlz) + vD2Off;
                Vector128<float> inv = MathSimd.Rsqrt4(d2);
                vLx = tlx * inv; vLy = tly * inv; vLz = tlz * inv;
                vAtten = Vector128.Create(lgt->Intensity) * (inv * inv);
            }
            Vector128<float> vNdl = Sse.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vLx, vLy, vLz));
            Vector128<float> vLit = Sse.CompareGreaterThan(vNdl, vZero);
            if (Sse.MoveMask(vLit) != 0)
            {
                Vector128<float> vHx = vLx + vVx, vHy = vLy + vVy, vHz = vLz + vVz;
                Vector128<float> hlen2 = MathSimd.Dot3_4(vHx, vHy, vHz, vHx, vHy, vHz);
                Vector128<float> hok = Sse.CompareGreaterThan(hlen2, vEpsN);
                Vector128<float> hinv = MathSimd.Rsqrt4(Sse.Max(hlen2, vEpsN));
                vHx = MathSimd.Select4(hok, vHx * hinv, vZero); vHy = MathSimd.Select4(hok, vHy * hinv, vOne); vHz = MathSimd.Select4(hok, vHz * hinv, vZero);
                Vector128<float> vNdh = Sse.Max(vZero, MathSimd.Dot3_4(vNx, vNy, vNz, vHx, vHy, vHz));
                Vector128<float> vSpec = vNdh * vNdh;
                vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpecS;
                Vector128<float> vDiff = vNdl * vAtten;
                Vector128<float> vSp = Sse.And(vLit, vSpec * vAtten);
                vOutR = MathSimd.Fmadd4(MathSimd.Fmadd4(vLr, vDiff, vSp), Vector128.Create(lgt->Cr), vOutR);
                vOutG = MathSimd.Fmadd4(MathSimd.Fmadd4(vLg, vDiff, vSp), Vector128.Create(lgt->Cg), vOutG);
                vOutB = MathSimd.Fmadd4(MathSimd.Fmadd4(vLb, vDiff, vSp), Vector128.Create(lgt->Cb), vOutB);
            }
        }

        Sse.Store(orA, vOutR); Sse.Store(ogA, vOutG); Sse.Store(obA, vOutB);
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
        uint* blobU32,
        ScreenTri* st,
        in Material mat,
        int bx, int by, int tMinX, int tMinY,
        float* s16,
        float* dstR, float* dstG, float* dstB)
        where TShader : struct, IShaderFlags
    {
        float invArea = st->InvArea;
        float step0X = (st->Sy1 - st->Sy2) * invArea;
        float step0Y = (st->Sx2 - st->Sx1) * invArea;
        float step1X = (st->Sy2 - st->Sy0) * invArea;
        float step1Y = (st->Sx0 - st->Sx2) * invArea;
        float px0 = bx + 0.5f, py0 = by + 0.5f;
        float b0_0 = EdgeFn(st->Sx1, st->Sy1, st->Sx2, st->Sy2, px0, py0) * invArea;
        float b1_0 = EdgeFn(st->Sx2, st->Sy2, st->Sx0, st->Sy0, px0, py0) * invArea;

        Vector512<float> vB0 = Vector512.Create(b0_0) + Avx512F.FusedMultiplyAdd(Vector512.Create(step0X), V16Dx, Vector512.Create(step0Y) * V16Dy);
        Vector512<float> vB1 = Vector512.Create(b1_0) + Avx512F.FusedMultiplyAdd(Vector512.Create(step1X), V16Dx, Vector512.Create(step1Y) * V16Dy);
        Vector512<float> vOne = Vector512<float>.One;
        Vector512<float> vZero = Vector512<float>.Zero;
        Vector512<float> vHalf = Vector512.Create(0.5f);
        Vector512<float> vEpsW = Vector512.Create(1e-8f);
        Vector512<float> vEpsN = Vector512.Create(1e-12f);
        Vector512<float> vNegOne = Vector512.Create(-1.0f);
        Vector512<float> vSpecS = Vector512.Create(0.22f);
        Vector512<float> vD2Off = Vector512.Create(0.25f);
        Vector512<float> vB2 = vOne - vB0 - vB1;

        Vector512<float> vInvW = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->InvW0),
                                 Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->InvW1), vB2 * Vector512.Create(st->InvW2)));
        Vector512<float> vValidW = Vector512.GreaterThan(vInvW, vEpsW);
        Vector512<float> vW = Vector512.ConditionalSelect(vValidW, Rcp16(Avx512F.Max(vInvW, vEpsW)), vZero);

        float* qu = s16;
        float* qv = s16 + 16;
        float* ar = s16 + 32;
        float* ag = s16 + 48;
        float* ab = s16 + 64;
        float* tnxA = s16 + 80;
        float* tnyA = s16 + 96;
        float* tnzA = s16 + 112;

        if (TShader.HasAlbedo || TShader.HasNormal || TShader.HasEmiss)
        {
            Vector512<float> vU = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->UOw0),
                                  Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->UOw1), vB2 * Vector512.Create(st->UOw2))) * vW;
            Vector512<float> vV = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->VOw0),
                                  Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->VOw1), vB2 * Vector512.Create(st->VOw2))) * vW;
            Avx512F.Store(qu, vU);
            Avx512F.Store(qv, vV);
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
            ap2 = ComputeAnisoParams(in atex, qu[9] - qu[8], qv[9] - qv[8], qu[12] - qu[8], qv[12] - qu[8], _curEnableAniso);
            ap3 = ComputeAnisoParams(in atex, qu[11] - qu[10], qv[11] - qv[10], qu[14] - qu[10], qv[14] - qu[10], _curEnableAniso);
            for (int q = 0; q < 4; q++)
            {
                ref readonly AnisoParams ap = ref (q == 0 ? ref ap0 : ref (q == 1 ? ref ap1 : ref (q == 2 ? ref ap2 : ref ap3)));
                int b = q == 0 ? 0 : q == 1 ? 2 : q == 2 ? 8 : 10;
                int mipIdx = ap.MipIdx < atex.MipCount ? ap.MipIdx : (atex.MipCount - 1);
                ref readonly TextureMip mip = ref atex.Mips[mipIdx];
                if (mip.WMask != 0 && mip.HMask != 0 && ap.Taps >= 2 && ap.Taps <= 4)
                {
                    SampleQuadAnisoTaps4Avx512(
                        blobU32, in mip, in ap,
                        qu[b], qu[b + 1], qu[b + 4], qu[b + 5],
                        qv[b], qv[b + 1], qv[b + 4], qv[b + 5],
                        out ar[b], out ar[b + 1], out ar[b + 4], out ar[b + 5],
                        out ag[b], out ag[b + 1], out ag[b + 4], out ag[b + 5],
                        out ab[b], out ab[b + 1], out ab[b + 4], out ab[b + 5]);
                }
                else
                {
                    TexSample s0 = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[b], qv[b]);
                    TexSample s1 = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[b + 1], qv[b + 1]);
                    TexSample s2 = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[b + 4], qv[b + 4]);
                    TexSample s3 = SampleTextureAnisoFast(blobU32, in atex, in ap, qu[b + 5], qv[b + 5]);
                    ar[b] = s0.R; ag[b] = s0.G; ab[b] = s0.B;
                    ar[b + 1] = s1.R; ag[b + 1] = s1.G; ab[b + 1] = s1.B;
                    ar[b + 4] = s2.R; ag[b + 4] = s2.G; ab[b + 4] = s2.B;
                    ar[b + 5] = s3.R; ag[b + 5] = s3.G; ab[b + 5] = s3.B;
                }
            }
            vLr = vBcr * Avx512F.LoadVector512(ar); vLr *= vLr;
            vLg = vBcg * Avx512F.LoadVector512(ag); vLg *= vLg;
            vLb = vBcb * Avx512F.LoadVector512(ab); vLb *= vLb;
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

        Vector512<float> vWpx = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->WxOw0), Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->WxOw1), vB2 * Vector512.Create(st->WxOw2))) * vW;
        Vector512<float> vWpy = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->WyOw0), Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->WyOw1), vB2 * Vector512.Create(st->WyOw2))) * vW;
        Vector512<float> vWpz = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->WzOw0), Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->WzOw1), vB2 * Vector512.Create(st->WzOw2))) * vW;

        Vector512<float> vNx = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->NxOw0), Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->NxOw1), vB2 * Vector512.Create(st->NxOw2))) * vW;
        Vector512<float> vNy = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->NyOw0), Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->NyOw1), vB2 * Vector512.Create(st->NyOw2))) * vW;
        Vector512<float> vNz = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->NzOw0), Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->NzOw1), vB2 * Vector512.Create(st->NzOw2))) * vW;
        {
            Vector512<float> len2 = Dot3_16(vNx, vNy, vNz, vNx, vNy, vNz);
            Vector512<float> ok = Vector512.GreaterThan(len2, vEpsN);
            Vector512<float> inv = Rsqrt16(Avx512F.Max(len2, vEpsN));
            vNx = Vector512.ConditionalSelect(ok, vNx * inv, vZero);
            vNy = Vector512.ConditionalSelect(ok, vNy * inv, vOne);
            vNz = Vector512.ConditionalSelect(ok, vNz * inv, vZero);
        }

        if (TShader.HasNormal)
        {
            ref readonly Texture ntex = ref scene.Textures[mat.NormalTex];
            int nmax = ntex.MipCount - 1;
            int m0 = ap0.MipIdx > nmax ? nmax : ap0.MipIdx;
            int m1 = ap1.MipIdx > nmax ? nmax : ap1.MipIdx;
            int m2 = ap2.MipIdx > nmax ? nmax : ap2.MipIdx;
            int m3 = ap3.MipIdx > nmax ? nmax : ap3.MipIdx;
            Vector512<float> vTnx, vTny, vTnz;
            if (false && m0 == m1 && m0 == m2 && m0 == m3 && ntex.Mips[m0].WMask != 0 && ntex.Mips[m0].HMask != 0)
            {
                SampleMipBilinearPow2_16Avx512(blobU32, in ntex.Mips[m0], Avx512F.LoadVector512(qu), Avx512F.LoadVector512(qv), out Vector512<float> nr, out Vector512<float> ng, out Vector512<float> nb);
                Vector512<float> vTwo = Vector512.Create(2.0f);
                Vector512<float> vNegOneF = Vector512.Create(-1.0f);
                vTnx = Avx512F.FusedMultiplyAdd(nr, vTwo, vNegOneF);
                vTny = Avx512F.FusedMultiplyAdd(ng, vTwo, vNegOneF);
                vTnz = Avx512F.FusedMultiplyAdd(nb, vTwo, vNegOneF);
            }
            else
            {
                for (int q = 0; q < 4; q++)
                {
                    int nmipIdx = q == 0 ? m0 : q == 1 ? m1 : q == 2 ? m2 : m3;
                    ref readonly TextureMip nmip = ref ntex.Mips[nmipIdx];
                    int b = q == 0 ? 0 : q == 1 ? 2 : q == 2 ? 8 : 10;
                    TexSample n0 = SampleMipBilinear(blobU32, in nmip, qu[b], qv[b]);
                    TexSample n1 = SampleMipBilinear(blobU32, in nmip, qu[b + 1], qv[b + 1]);
                    TexSample n2 = SampleMipBilinear(blobU32, in nmip, qu[b + 4], qv[b + 4]);
                    TexSample n3 = SampleMipBilinear(blobU32, in nmip, qu[b + 5], qv[b + 5]);
                    tnxA[b] = n0.R * 2f - 1f; tnyA[b] = n0.G * 2f - 1f; tnzA[b] = n0.B * 2f - 1f;
                    tnxA[b + 1] = n1.R * 2f - 1f; tnyA[b + 1] = n1.G * 2f - 1f; tnzA[b + 1] = n1.B * 2f - 1f;
                    tnxA[b + 4] = n2.R * 2f - 1f; tnyA[b + 4] = n2.G * 2f - 1f; tnzA[b + 4] = n2.B * 2f - 1f;
                    tnxA[b + 5] = n3.R * 2f - 1f; tnyA[b + 5] = n3.G * 2f - 1f; tnzA[b + 5] = n3.B * 2f - 1f;
                }
                vTnx = Avx512F.LoadVector512(tnxA); vTny = Avx512F.LoadVector512(tnyA); vTnz = Avx512F.LoadVector512(tnzA);
            }
            Vector512<float> vTx = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->TxOw0), Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->TxOw1), vB2 * Vector512.Create(st->TxOw2))) * vW;
            Vector512<float> vTy = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->TyOw0), Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->TyOw1), vB2 * Vector512.Create(st->TyOw2))) * vW;
            Vector512<float> vTz = Avx512F.FusedMultiplyAdd(vB0, Vector512.Create(st->TzOw0), Avx512F.FusedMultiplyAdd(vB1, Vector512.Create(st->TzOw1), vB2 * Vector512.Create(st->TzOw2))) * vW;
            Vector512<float> ndt = Dot3_16(vNx, vNy, vNz, vTx, vTy, vTz);
            vTx = Avx512F.FusedMultiplyAddNegated(ndt, vNx, vTx);
            vTy = Avx512F.FusedMultiplyAddNegated(ndt, vNy, vTy);
            vTz = Avx512F.FusedMultiplyAddNegated(ndt, vNz, vTz);
            {
                Vector512<float> len2 = Dot3_16(vTx, vTy, vTz, vTx, vTy, vTz);
                Vector512<float> ok = Vector512.GreaterThan(len2, vEpsN);
                Vector512<float> inv = Rsqrt16(Avx512F.Max(len2, vEpsN));
                vTx = Vector512.ConditionalSelect(ok, vTx * inv, vZero);
                vTy = Vector512.ConditionalSelect(ok, vTy * inv, vOne);
                vTz = Vector512.ConditionalSelect(ok, vTz * inv, vZero);
            }
            Vector512<float> vTanW = Vector512.Create(st->TanW);
            Vector512<float> vBx = (vNy * vTz - vNz * vTy) * vTanW;
            Vector512<float> vBy = (vNz * vTx - vNx * vTz) * vTanW;
            Vector512<float> vBz = (vNx * vTy - vNy * vTx) * vTanW;
            Vector512<float> pnx = Avx512F.FusedMultiplyAdd(vTx, vTnx, Avx512F.FusedMultiplyAdd(vBx, vTny, vNx * vTnz));
            Vector512<float> pny = Avx512F.FusedMultiplyAdd(vTy, vTnx, Avx512F.FusedMultiplyAdd(vBy, vTny, vNy * vTnz));
            Vector512<float> pnz = Avx512F.FusedMultiplyAdd(vTz, vTnx, Avx512F.FusedMultiplyAdd(vBz, vTny, vNz * vTnz));
            {
                Vector512<float> len2 = Dot3_16(pnx, pny, pnz, pnx, pny, pnz);
                Vector512<float> ok = Vector512.GreaterThan(len2, vEpsN);
                Vector512<float> inv = Rsqrt16(Avx512F.Max(len2, vEpsN));
                vNx = Vector512.ConditionalSelect(ok, pnx * inv, vZero);
                vNy = Vector512.ConditionalSelect(ok, pny * inv, vOne);
                vNz = Vector512.ConditionalSelect(ok, pnz * inv, vZero);
            }
        }

        Vector512<float> vHemi = Avx512F.FusedMultiplyAdd(vNy, vHalf, vHalf);
        Vector512<float> vOutR = vLr * Avx512F.FusedMultiplyAdd(Vector512.Create(0.14f), vHemi, Vector512.Create(0.10f));
        Vector512<float> vOutG = vLg * Avx512F.FusedMultiplyAdd(Vector512.Create(0.15f), vHemi, Vector512.Create(0.11f));
        Vector512<float> vOutB = vLb * Avx512F.FusedMultiplyAdd(Vector512.Create(0.16f), vHemi, Vector512.Create(0.14f));

        Vector512<float> vVx = Vector512.Create(_curCamX) - vWpx;
        Vector512<float> vVy = Vector512.Create(_curCamY) - vWpy;
        Vector512<float> vVz = Vector512.Create(_curCamZ) - vWpz;
        {
            Vector512<float> len2 = Dot3_16(vVx, vVy, vVz, vVx, vVy, vVz);
            Vector512<float> ok = Vector512.GreaterThan(len2, vEpsN);
            Vector512<float> inv = Rsqrt16(Avx512F.Max(len2, vEpsN));
            vVx = Vector512.ConditionalSelect(ok, vVx * inv, vZero);
            vVy = Vector512.ConditionalSelect(ok, vVy * inv, vOne);
            vVz = Vector512.ConditionalSelect(ok, vVz * inv, vZero);
        }

        for (int li = 0; li < _curLightCount; li++)
        {
            PreparedLight* lgt = _prepLights + li;
            Vector512<float> vLx, vLy, vLz, vAtten;
            if (lgt->Type == RbProtocol.LightDirectional)
            {
                vLx = Vector512.Create(lgt->Px); vLy = Vector512.Create(lgt->Py); vLz = Vector512.Create(lgt->Pz);
                vAtten = Vector512.Create(lgt->Intensity);
            }
            else
            {
                Vector512<float> tlx = Vector512.Create(lgt->Px) - vWpx;
                Vector512<float> tly = Vector512.Create(lgt->Py) - vWpy;
                Vector512<float> tlz = Vector512.Create(lgt->Pz) - vWpz;
                Vector512<float> d2 = Dot3_16(tlx, tly, tlz, tlx, tly, tlz) + vD2Off;
                Vector512<float> inv = Rsqrt16(d2);
                vLx = tlx * inv; vLy = tly * inv; vLz = tlz * inv;
                vAtten = Vector512.Create(lgt->Intensity) * (inv * inv);
            }
            Vector512<float> vNdl = Avx512F.Max(vZero, Dot3_16(vNx, vNy, vNz, vLx, vLy, vLz));
            Vector512<float> vLit = Vector512.GreaterThan(vNdl, vZero);
            if (vLit.ExtractMostSignificantBits() != 0)
            {
                Vector512<float> vHx = vLx + vVx, vHy = vLy + vVy, vHz = vLz + vVz;
                Vector512<float> hlen2 = Dot3_16(vHx, vHy, vHz, vHx, vHy, vHz);
                Vector512<float> hok = Vector512.GreaterThan(hlen2, vEpsN);
                Vector512<float> hinv = Rsqrt16(Avx512F.Max(hlen2, vEpsN));
                vHx = Vector512.ConditionalSelect(hok, vHx * hinv, vZero);
                vHy = Vector512.ConditionalSelect(hok, vHy * hinv, vOne);
                vHz = Vector512.ConditionalSelect(hok, vHz * hinv, vZero);
                Vector512<float> vNdh = Avx512F.Max(vZero, Dot3_16(vNx, vNy, vNz, vHx, vHy, vHz));
                Vector512<float> vSpec = vNdh * vNdh;
                vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpec; vSpec *= vSpecS;
                Vector512<float> vDiff = vNdl * vAtten;
                Vector512<float> vSp = vLit & (vSpec * vAtten);
                vOutR = Avx512F.FusedMultiplyAdd(Avx512F.FusedMultiplyAdd(vLr, vDiff, vSp), Vector512.Create(lgt->Cr), vOutR);
                vOutG = Avx512F.FusedMultiplyAdd(Avx512F.FusedMultiplyAdd(vLg, vDiff, vSp), Vector512.Create(lgt->Cg), vOutG);
                vOutB = Avx512F.FusedMultiplyAdd(Avx512F.FusedMultiplyAdd(vLb, vDiff, vSp), Vector512.Create(lgt->Cb), vOutB);
            }
        }

        if (TShader.HasEmiss)
        {
            ref readonly TextureMip emip = ref scene.Textures[mat.EmissiveTex].Mips[0];
            for (int p = 0; p < 16; p++)
            {
                TexSample es = SampleMipBilinear(blobU32, in emip, qu[p], qv[p]);
                ar[p] = es.R * es.R; ag[p] = es.G * es.G; ab[p] = es.B * es.B;
            }
            vOutR += Avx512F.LoadVector512(ar);
            vOutG += Avx512F.LoadVector512(ag);
            vOutB += Avx512F.LoadVector512(ab);
        }

        int baseOff = ((by - tMinY) << 5) + (bx - tMinX);
        Store4x4F32(dstR + baseOff, TileSize, vOutR);
        Store4x4F32(dstG + baseOff, TileSize, vOutG);
        Store4x4F32(dstB + baseOff, TileSize, vOutB);
    }

    private void RasterizeTileJob(int tileIdx)
    {
        Scene scene = _curScene!;
        uint* blobU32 = (uint*)_sceneBlob;

        int tx = tileIdx % _tilesX;
        int ty = tileIdx / _tilesX;
        int tMinX = tx * TileSize;
        int tMinY = ty * TileSize;
        int tMaxX = MathSimd.MinI(tMinX + TileSize - 1, _width - 1);
        int tMaxY = MathSimd.MinI(tMinY + TileSize - 1, _height - 1);
        int tw = tMaxX - tMinX + 1;
        int th = tMaxY - tMinY + 1;

        // L1d-resident stack Visibility Buffer (8 KB) + Color tile (12 KB) + hoisted quad scratch
        float* tDepth = stackalloc float[TileSize * TileSize];
        uint* tVis = stackalloc uint[TileSize * TileSize];
        float* tCr = stackalloc float[TileSize * TileSize];
        float* tCg = stackalloc float[TileSize * TileSize];
        float* tCb = stackalloc float[TileSize * TileSize];
        float* qScratch = stackalloc float[44];
        int* qpidx = stackalloc int[4];

        float invH = _height > 1 ? 1.0f / (_height - 1) : 0.0f;
        Vector256<float> vOne8 = Vector256.Create(1.0f);
        Vector256<uint> vEmpty8 = Vector256.Create(VisEmpty);
        for (int ly = 0; ly < th; ly++)
        {
            float t = (tMinY + ly) * invH;
            Vector256<float> vSr = Vector256.Create(0.06f + 0.16f * t);
            Vector256<float> vSg = Vector256.Create(0.09f + 0.17f * t);
            Vector256<float> vSb = Vector256.Create(0.16f + 0.18f * t);
            int row = ly << 5;
            for (int lx = 0; lx < TileSize; lx += 8)
            {
                Avx.Store(tDepth + row + lx, vOne8);
                Avx.Store(tVis + row + lx, vEmpty8);
                Avx.Store(tCr + row + lx, vSr);
                Avx.Store(tCg + row + lx, vSg);
                Avx.Store(tCb + row + lx, vSb);
            }
        }

        bool enableNormal = _curEnableNormal;
        bool enableAlpha = _curEnableAlpha;
        int unfilled = tw * th;
        float tileMaxZ = 1.0f;
        int trisSinceHiZ = 0;

        for (int ci = 0; ci < _totalChunks; ci++)
        {
            TileBinNode* node = _chunkBins[ci * _tileCount + tileIdx].Head;
            if (node == null) continue;
            ScreenTri* triBase = _triPool + ci * _triPerChunkCap;
            while (node != null)
            {
                int count = node->Count;
                for (int i = 0; i < count; i++)
                {
                    int localIdx = (int)node->Indices[i];
                    ScreenTri* st = triBase + localIdx;
                    if (tileMaxZ < 1.0f && st->MinZ >= tileMaxZ) continue;
                    ref readonly Material mat = ref scene.Materials[st->MaterialIndex];
                    bool alphaCut = enableAlpha && (mat.Flags & RbProtocol.MatAlphaCutout) != 0;
                    bool hasAlbedo = mat.AlbedoTex >= 0;
                    uint visId = ((uint)ci << 24) | (uint)localIdx;

                    if (!alphaCut)
                        VisWriteTri<S_0000>(scene, blobU32, st, in mat, visId, tDepth, tVis, qScratch, qpidx, tMinX, tMaxX, tMinY, tMaxY, ref unfilled);
                    else if (hasAlbedo)
                        VisWriteTri<S_1010>(scene, blobU32, st, in mat, visId, tDepth, tVis, qScratch, qpidx, tMinX, tMaxX, tMinY, tMaxY, ref unfilled);
                    else
                        VisWriteTri<S_0010>(scene, blobU32, st, in mat, visId, tDepth, tVis, qScratch, qpidx, tMinX, tMaxX, tMinY, tMaxY, ref unfilled);

                    if (unfilled == 0 && (tileMaxZ >= 1.0f || ++trisSinceHiZ >= 64))
                    {
                        tileMaxZ = ComputeTileMaxZ(tDepth, tw, th);
                        trisSinceHiZ = 0;
                    }
                }
                node = node->Next;
            }
        }

        float* dstR = _colorR;
        float* dstG = _colorG;
        float* dstB = _colorB;
        int fbW = _width;

        void DispatchShade(uint visId, int qx, int qy, uint mask)
        {
            int ci = (int)(visId >> 24);
            int li = (int)(visId & 0x00FFFFFFu);
            ScreenTri* st = _triPool + ci * _triPerChunkCap + li;
            ref readonly Material mat = ref scene.Materials[st->MaterialIndex];
            int perm =
                (mat.AlbedoTex >= 0 ? 4 : 0) |
                (enableNormal && mat.NormalTex >= 0 ? 2 : 0) |
                (mat.EmissiveTex >= 0 ? 1 : 0);
            switch (perm)
            {
                case 0: ShadeVisQuad<S_0000>(scene, blobU32, st, in mat, qx, qy, tMinX, tMinY, mask, qScratch, tCr, tCg, tCb); break;
                case 1: ShadeVisQuad<S_0001>(scene, blobU32, st, in mat, qx, qy, tMinX, tMinY, mask, qScratch, tCr, tCg, tCb); break;
                case 2: ShadeVisQuad<S_0100>(scene, blobU32, st, in mat, qx, qy, tMinX, tMinY, mask, qScratch, tCr, tCg, tCb); break;
                case 3: ShadeVisQuad<S_0101>(scene, blobU32, st, in mat, qx, qy, tMinX, tMinY, mask, qScratch, tCr, tCg, tCb); break;
                case 4: ShadeVisQuad<S_1000>(scene, blobU32, st, in mat, qx, qy, tMinX, tMinY, mask, qScratch, tCr, tCg, tCb); break;
                case 5: ShadeVisQuad<S_1001>(scene, blobU32, st, in mat, qx, qy, tMinX, tMinY, mask, qScratch, tCr, tCg, tCb); break;
                case 6: ShadeVisQuad<S_1100>(scene, blobU32, st, in mat, qx, qy, tMinX, tMinY, mask, qScratch, tCr, tCg, tCb); break;
                default: ShadeVisQuad<S_1101>(scene, blobU32, st, in mat, qx, qy, tMinX, tMinY, mask, qScratch, tCr, tCg, tCb); break;
            }
        }

        uint* ids = stackalloc uint[4];
        float* s16 = stackalloc float[128];
        void DispatchShade4x4(uint visId, int bx, int by)
        {
            int ci = (int)(visId >> 24);
            int li = (int)(visId & 0x00FFFFFFu);
            ScreenTri* st = _triPool + ci * _triPerChunkCap + li;
            ref readonly Material mat = ref scene.Materials[st->MaterialIndex];
            int perm =
                (mat.AlbedoTex >= 0 ? 4 : 0) |
                (enableNormal && mat.NormalTex >= 0 ? 2 : 0) |
                (mat.EmissiveTex >= 0 ? 1 : 0);
            switch (perm)
            {
                case 0: ShadeVisBlock4x4<S_0000>(scene, blobU32, st, in mat, bx, by, tMinX, tMinY, s16, tCr, tCg, tCb); break;
                case 1: ShadeVisBlock4x4<S_0001>(scene, blobU32, st, in mat, bx, by, tMinX, tMinY, s16, tCr, tCg, tCb); break;
                case 2: ShadeVisBlock4x4<S_0100>(scene, blobU32, st, in mat, bx, by, tMinX, tMinY, s16, tCr, tCg, tCb); break;
                case 3: ShadeVisBlock4x4<S_0101>(scene, blobU32, st, in mat, bx, by, tMinX, tMinY, s16, tCr, tCg, tCb); break;
                case 4: ShadeVisBlock4x4<S_1000>(scene, blobU32, st, in mat, bx, by, tMinX, tMinY, s16, tCr, tCg, tCb); break;
                case 5: ShadeVisBlock4x4<S_1001>(scene, blobU32, st, in mat, bx, by, tMinX, tMinY, s16, tCr, tCg, tCb); break;
                case 6: ShadeVisBlock4x4<S_1100>(scene, blobU32, st, in mat, bx, by, tMinX, tMinY, s16, tCr, tCg, tCb); break;
                default: ShadeVisBlock4x4<S_1101>(scene, blobU32, st, in mat, bx, by, tMinX, tMinY, s16, tCr, tCg, tCb); break;
            }
        }

        bool has512 = Avx512F.IsSupported;
        for (int by = 0; by < th; by += 4)
        {
            bool fullY = by + 3 < th;
            for (int bx = 0; bx < tw; bx += 4)
            {
                if (has512 && fullY && bx + 3 < tw)
                {
                    int voff = (by << 5) + bx;
                    Vector512<uint> vIds = Load4x4U32(tVis + voff, TileSize);
                    uint id0 = tVis[voff];
                    if (Vector512.Equals(vIds, Vector512.Create(id0)).ExtractMostSignificantBits() == 0xFFFFu)
                    {
                        if (id0 != VisEmpty)
                            DispatchShade4x4(id0, tMinX + bx, tMinY + by);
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
                            DispatchShade(id0, qx, qy, valid);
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
                            DispatchShade(tid, qx, qy, sub);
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
            int lx = 0;
            if (has512)
            {
                for (; lx + 16 <= tw; lx += 16)
                {
                    Avx512F.Store(dstR + dstRow + lx, Avx512F.LoadVector512(tCr + srcRow + lx));
                    Avx512F.Store(dstG + dstRow + lx, Avx512F.LoadVector512(tCg + srcRow + lx));
                    Avx512F.Store(dstB + dstRow + lx, Avx512F.LoadVector512(tCb + srcRow + lx));
                }
            }
            for (; lx + 8 <= tw; lx += 8)
            {
                Avx.Store(dstR + dstRow + lx, Avx.LoadVector256(tCr + srcRow + lx));
                Avx.Store(dstG + dstRow + lx, Avx.LoadVector256(tCg + srcRow + lx));
                Avx.Store(dstB + dstRow + lx, Avx.LoadVector256(tCb + srcRow + lx));
            }
            for (; lx < tw; lx++)
            {
                dstR[dstRow + lx] = tCr[srcRow + lx];
                dstG[dstRow + lx] = tCg[srcRow + lx];
                dstB[dstRow + lx] = tCb[srcRow + lx];
            }
        }
    }

    // ---------------------------------------------------------------------
    // Pass 4: Row-Parallel 8-Wide AVX2 FXAA Directly Into SHM uint*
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
    private static void StoreGamma8Rgba(
        uint* dst,
        Vector256<float> fr, Vector256<float> fg, Vector256<float> fb,
        Vector256<float> v255, Vector256<float> vHalf, Vector256<int> vAlpha)
    {
        Vector256<int> ir = Avx.ConvertToVector256Int32WithTruncation(MathSimd.Fmadd8(Avx.Sqrt(MathSimd.Clamp01_8(fr)), v255, vHalf));
        Vector256<int> ig = Avx.ConvertToVector256Int32WithTruncation(MathSimd.Fmadd8(Avx.Sqrt(MathSimd.Clamp01_8(fg)), v255, vHalf));
        Vector256<int> ib = Avx.ConvertToVector256Int32WithTruncation(MathSimd.Fmadd8(Avx.Sqrt(MathSimd.Clamp01_8(fb)), v255, vHalf));
        Vector256<int> packed =
            ir |
            Avx2.ShiftLeftLogical(ig, 8) |
            Avx2.ShiftLeftLogical(ib, 16) |
            vAlpha;
        Avx.Store((int*)dst, packed);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreGamma16Rgba(
        uint* dst,
        Vector512<float> fr, Vector512<float> fg, Vector512<float> fb,
        Vector512<float> vZero, Vector512<float> vOne,
        Vector512<float> v255, Vector512<float> vHalf, Vector512<int> vAlpha)
    {
        Vector512<float> cr = Avx512F.Min(Avx512F.Max(fr, vZero), vOne);
        Vector512<float> cg = Avx512F.Min(Avx512F.Max(fg, vZero), vOne);
        Vector512<float> cb = Avx512F.Min(Avx512F.Max(fb, vZero), vOne);
        Vector512<int> ir = Avx512F.ConvertToVector512Int32WithTruncation(Avx512F.FusedMultiplyAdd(Avx512F.Sqrt(cr), v255, vHalf));
        Vector512<int> ig = Avx512F.ConvertToVector512Int32WithTruncation(Avx512F.FusedMultiplyAdd(Avx512F.Sqrt(cg), v255, vHalf));
        Vector512<int> ib = Avx512F.ConvertToVector512Int32WithTruncation(Avx512F.FusedMultiplyAdd(Avx512F.Sqrt(cb), v255, vHalf));
        Vector512<int> packed =
            ir |
            Avx512F.ShiftLeftLogical(ig, 8) |
            Avx512F.ShiftLeftLogical(ib, 16) |
            vAlpha;
        Avx512F.Store((int*)dst, packed);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FxaaResolveEdgePixel(
        int x, int y, int w, int h,
        float* cr, float* cg, float* cb,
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

        float* cr = _colorR;
        float* cg = _colorG;
        float* cb = _colorB;

        if (!_curEnableFxaa)
        {
            for (int y = yStart; y < yEnd; y++)
            {
                uint* outRow = _curDstU32 + y * _stridePixels;
                int row = y * w;
                int x0 = 0;
                if (Avx2.IsSupported)
                {
                    Vector256<float> v255 = Vector256.Create(255.0f);
                    Vector256<float> vHalf = Vector256.Create(0.5f);
                    Vector256<int> vAlpha = Vector256.Create(unchecked((int)0xFF000000u));
                    for (; x0 + 8 <= w; x0 += 8)
                    {
                        StoreGamma8Rgba(outRow + x0,
                            Avx.LoadVector256(cr + row + x0),
                            Avx.LoadVector256(cg + row + x0),
                            Avx.LoadVector256(cb + row + x0),
                            v255, vHalf, vAlpha);
                    }
                }
                for (; x0 < w; x0++) outRow[x0] = PackGammaRgba(cr[row + x0], cg[row + x0], cb[row + x0]);
            }
            return;
        }

        // L1d-resident 3-row rolling luma buffer (15 KB @ 1280px):
        // computes luma 1x per pixel instead of 5x per pixel!
        float* lumaAll = stackalloc float[w * 3];
        float* lPrev = lumaAll;
        float* lCurr = lumaAll + w;
        float* lNext = lumaAll + w * 2;
        float* scratch = stackalloc float[72];
        float* fr = scratch;
        float* fg = scratch + 8;
        float* fb = scratch + 16;
        float* lnwA = scratch + 24;
        float* lneA = scratch + 32;
        float* lswA = scratch + 40;
        float* lseA = scratch + 48;
        float* lminA = scratch + 56;
        float* lmaxA = scratch + 64;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void ComputeLumaRow(int rowOff, int width, float* r, float* g, float* b, float* dst)
        {
            int x = 0;
            if (Avx2.IsSupported)
            {
                Vector256<float> vLr = Vector256.Create(0.299f);
                Vector256<float> vLg = Vector256.Create(0.587f);
                Vector256<float> vLb = Vector256.Create(0.114f);
                for (; x + 8 <= width; x += 8)
                {
                    int idx = rowOff + x;
                    Vector256<float> l = MathSimd.Fmadd8(vLr, Avx.LoadVector256(r + idx),
                                         MathSimd.Fmadd8(vLg, Avx.LoadVector256(g + idx),
                                                         vLb * Avx.LoadVector256(b + idx)));
                    Avx.Store(dst + x, l);
                }
            }
            for (; x < width; x++)
            {
                int idx = rowOff + x;
                dst[x] = 0.299f * r[idx] + 0.587f * g[idx] + 0.114f * b[idx];
            }
        }

        // Prime rolling window for yStart
        if (yStart > 0) ComputeLumaRow((yStart - 1) * w, w, cr, cg, cb, lPrev);
        ComputeLumaRow(yStart * w, w, cr, cg, cb, lCurr);
        if (yStart + 1 < h) ComputeLumaRow((yStart + 1) * w, w, cr, cg, cb, lNext);

        for (int y = yStart; y < yEnd; y++)
        {
            uint* outRow = _curDstU32 + y * _stridePixels;
            int row = y * w;

            if (y == 0 || y + 1 >= h)
            {
                int x0 = 0;
                if (Avx2.IsSupported)
                {
                    Vector256<float> v255 = Vector256.Create(255.0f);
                    Vector256<float> vHalf = Vector256.Create(0.5f);
                    Vector256<int> vAlpha = Vector256.Create(unchecked((int)0xFF000000u));
                    for (; x0 + 8 <= w; x0 += 8)
                    {
                        StoreGamma8Rgba(outRow + x0,
                            Avx.LoadVector256(cr + row + x0),
                            Avx.LoadVector256(cg + row + x0),
                            Avx.LoadVector256(cb + row + x0),
                            v255, vHalf, vAlpha);
                    }
                }
                for (; x0 < w; x0++) outRow[x0] = PackGammaRgba(cr[row + x0], cg[row + x0], cb[row + x0]);
            }
            else
            {
                outRow[0] = PackGammaRgba(cr[row], cg[row], cb[row]);

                int x = 1;
                if (Avx2.IsSupported)
                {
                    Vector256<float> vEdgeAbs = Vector256.Create(0.0312f);
                    Vector256<float> vEdgeRel = Vector256.Create(0.125f);
                    Vector256<float> v255 = Vector256.Create(255.0f);
                    Vector256<float> vHalf = Vector256.Create(0.5f);
                    Vector256<int> vAlpha = Vector256.Create(unchecked((int)0xFF000000u));

                    for (; x + 8 < w; x += 8)
                    {
                        Vector256<float> vLc  = Avx.LoadVector256(lCurr + x);
                        Vector256<float> vLnw = Avx.LoadVector256(lPrev + x - 1);
                        Vector256<float> vLne = Avx.LoadVector256(lPrev + x + 1);
                        Vector256<float> vLsw = Avx.LoadVector256(lNext + x - 1);
                        Vector256<float> vLse = Avx.LoadVector256(lNext + x + 1);

                        Vector256<float> vLmin = Avx.Min(vLc, Avx.Min(Avx.Min(vLnw, vLne), Avx.Min(vLsw, vLse)));
                        Vector256<float> vLmax = Avx.Max(vLc, Avx.Max(Avx.Max(vLnw, vLne), Avx.Max(vLsw, vLse)));
                        int edgeMask = Avx.MoveMask(Avx.CompareGreaterThan(vLmax - vLmin, Avx.Max(vEdgeAbs, vLmax * vEdgeRel)));

                        int c = row + x;
                        Vector256<float> vRc = Avx.LoadVector256(cr + c);
                        Vector256<float> vGc = Avx.LoadVector256(cg + c);
                        Vector256<float> vBc = Avx.LoadVector256(cb + c);

                        if (edgeMask == 0)
                        {
                            StoreGamma8Rgba(outRow + x, vRc, vGc, vBc, v255, vHalf, vAlpha);
                        }
                        else
                        {
                            Avx.Store(fr, vRc); Avx.Store(fg, vGc); Avx.Store(fb, vBc);
                            Avx.Store(lnwA, vLnw); Avx.Store(lneA, vLne); Avx.Store(lswA, vLsw); Avx.Store(lseA, vLse);
                            Avx.Store(lminA, vLmin); Avx.Store(lmaxA, vLmax);

                            while (edgeMask != 0)
                            {
                                int i = BitOperations.TrailingZeroCount((uint)edgeMask);
                                edgeMask &= edgeMask - 1;
                                FxaaResolveEdgePixel(
                                    x + i, y, w, h, cr, cg, cb,
                                    lnwA[i], lneA[i], lswA[i], lseA[i],
                                    lminA[i], lmaxA[i],
                                    ref fr[i], ref fg[i], ref fb[i]);
                            }
                            StoreGamma8Rgba(outRow + x, Avx.LoadVector256(fr), Avx.LoadVector256(fg), Avx.LoadVector256(fb), v255, vHalf, vAlpha);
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

            // Rotate rolling luma window for next row
            if (y + 1 < yEnd)
            {
                float* tmp = lPrev;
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
    public void RenderFrame(Scene scene, in FrameParams fp, RbThreadPool pool, uint* dstU32, out RenderStats stats)
    {
        stats = default;
        long t0 = NowTicks();

        _curScene = scene;
        _curDstU32 = dstU32;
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
        for (int li = 0; li < scene.LightCount; li++)
        {
            ref readonly Light src = ref scene.Lights[li];
            if (src.Type == RbProtocol.LightDirectional)
            {
                Vec3 dir = MathSimd.Vec3Normalize(new Vec3(src.PosOrDirX, src.PosOrDirY, src.PosOrDirZ));
                _prepLights[li] = new PreparedLight { Type = src.Type, Px = dir.X, Py = dir.Y, Pz = dir.Z, Cr = src.ColorX, Cg = src.ColorY, Cb = src.ColorZ, Intensity = src.Intensity };
            }
            else
            {
                _prepLights[li] = new PreparedLight { Type = src.Type, Px = src.PosOrDirX, Py = src.PosOrDirY, Pz = src.PosOrDirZ, Cr = src.ColorX, Cg = src.ColorY, Cb = src.ColorZ, Intensity = src.Intensity };
            }
        }

        for (int mi = 0; mi < scene.MeshCount; mi++)
        {
            TransformMeshVerts(in scene.Meshes[mi], _meshVoff[mi], in vp);
        }

        pool.ParallelFor(_totalChunks, _geomBinJobDelegate);
        long t2 = NowTicks();

        // Pass 3: Tile-parallel 2x2 quad rasterization
        pool.ParallelFor(_tileCount, _rasterTileJobDelegate);
        long t3 = NowTicks();

        // Pass 4: Row-band-parallel 8-wide AVX2 FXAA (16-row bands, 3-row L1d luma rolling window)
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
            triSum * (ulong)sizeof(ScreenTri) +
            nodeSum * (ulong)sizeof(TileBinNode);
        stats.TrisSubmitted = (uint)(scene.TotalIndexCount / 3);
        stats.TrisSurviving = (uint)triSum;
    }
}
