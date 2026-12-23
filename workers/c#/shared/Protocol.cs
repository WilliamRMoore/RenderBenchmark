using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace RenderBenchmark.Shared;

/*
 * Single-source-of-truth protocol definitions mirroring protocol/rb_protocol.h.
 * All multi-byte integers are little-endian.
 */
public static class RbProtocol
{
    public const uint ShmMagic = 0x4B4D4252u; // "RBMK"
    public const uint ShmVersion = 1u;
    public const uint AlignBytes = 64u;

    public const uint FlagRun = 1u << 0;
    public const uint FlagHeadless = 1u << 1;
    public const uint FlagReset = 1u << 2;
    public const uint FlagQuit = 1u << 3;

    public const uint CmdRender = 1u;
    public const uint CmdQuit = 2u;

    public const uint AckDone = 1u;
    public const uint AckError = 2u;

    // Debug pass toggles (RbShmHeader.PassFlags)
    public const uint PassAniso = 1u << 0;
    public const uint PassNormalMap = 1u << 1;
    public const uint PassFxaa = 1u << 2;
    public const uint PassAlpha = 1u << 3;
    public const uint PassDefault = PassAniso | PassNormalMap | PassFxaa | PassAlpha;

    // .rbscene binary asset format
    public const uint SceneMagic = 0x43534252u; // "RBSC"
    public const uint SceneVersion = 1u;

    public const uint MatAlphaCutout = 1u << 0;
    public const uint MatDoubleSided = 1u << 1;

    public const uint LightDirectional = 0u;
    public const uint LightPoint = 1u;

    public const int ShmHeaderSize = 256;
    public const int CmdSize = 32;
    public const int AckSize = 64;

    public const int SceneHeaderSize = 80;
    public const int SceneMaterialSize = 32;
    public const int SceneTextureSize = 32;
    public const int SceneMeshSize = 152;
    public const int SceneLightSize = 48;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ulong AlignUp(ulong value, ulong align) =>
        (value + (align - 1UL)) & ~(align - 1UL);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int AlignUp(int value, int align) =>
        (value + (align - 1)) & ~(align - 1);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static nuint AlignUp(nuint value, nuint align) =>
        (value + (align - 1)) & ~(align - 1);
}

[StructLayout(LayoutKind.Explicit, Size = 256)]
public struct RbShmHeader
{
    [FieldOffset(0)] public uint Magic;
    [FieldOffset(4)] public uint Version;
    [FieldOffset(8)] public uint Width;
    [FieldOffset(12)] public uint Height;

    [FieldOffset(16)] public uint Stride;
    [FieldOffset(20)] public uint ActiveBuffer;
    [FieldOffset(24)] public uint Flags;
    [FieldOffset(28)] public uint PassFlags;

    [FieldOffset(32)] public ulong FrameIndex;
    [FieldOffset(40)] public ulong Fb0Offset;
    [FieldOffset(48)] public ulong Fb1Offset;
    [FieldOffset(56)] public ulong TotalSize;

    [FieldOffset(64)] public float SimTimeSec;
    [FieldOffset(68)] public float FovYRad;

    [FieldOffset(72)] public float CamPosX;
    [FieldOffset(76)] public float CamPosY;
    [FieldOffset(80)] public float CamPosZ;

    [FieldOffset(84)] public float CamTargetX;
    [FieldOffset(88)] public float CamTargetY;
    [FieldOffset(92)] public float CamTargetZ;

    [FieldOffset(96)] public float CamUpX;
    [FieldOffset(100)] public float CamUpY;
    [FieldOffset(104)] public float CamUpZ;

    [FieldOffset(108)] public uint Threads;
    [FieldOffset(112)] public uint WorkerPid;
    [FieldOffset(116)] public uint Pad0;
    [FieldOffset(120)] public ulong WorkerRenderNs;
    [FieldOffset(128)] public ulong WorkerArenaPeakBytes;
}

[StructLayout(LayoutKind.Sequential, Size = 32)]
public struct RbCmd
{
    public uint Type;
    public uint WriteBufIdx;
    public ulong FrameIndex;
    public ulong Reserved0;
    public ulong Reserved1;
}

[StructLayout(LayoutKind.Sequential, Size = 64)]
public struct RbAck
{
    public uint Type;
    public uint WriteBufIdx;
    public ulong FrameIndex;
    public ulong TotalNs;
    public ulong ClearNs;
    public ulong GeomNs;
    public ulong RasterNs;
    public ulong FxaaNs;
    public ulong ArenaPeakBytes;
}

[StructLayout(LayoutKind.Sequential, Size = 80)]
public struct RbSceneHeader
{
    public uint Magic;
    public uint Version;
    public uint MeshCount;
    public uint MaterialCount;
    public uint TextureCount;
    public uint LightCount;
    public uint CameraKeyCount;
    public uint Pad0;
    public ulong FileSize;
    public ulong MeshesOffset;
    public ulong MaterialsOffset;
    public ulong TexturesOffset;
    public ulong LightsOffset;
    public ulong CameraOffset;
}

[StructLayout(LayoutKind.Sequential, Size = 32)]
public struct RbSceneMaterial
{
    public int AlbedoTex;
    public int NormalTex;
    public int EmissiveTex;
    public uint Flags;
    public float BaseColor0;
    public float BaseColor1;
    public float BaseColor2;
    public float BaseColor3;
}

[StructLayout(LayoutKind.Sequential, Size = 32)]
public struct RbSceneTexture
{
    public uint Width;
    public uint Height;
    public uint MipCount;
    public uint Flags;
    public ulong DataOffset;
    public ulong DataSize;
}

[StructLayout(LayoutKind.Sequential, Size = 152)]
public struct RbSceneMesh
{
    public uint VertexCount;
    public uint IndexCount;
    public uint MaterialIndex;
    public uint Pad0;

    public ulong PosXOff;
    public ulong PosYOff;
    public ulong PosZOff;
    public ulong NormXOff;
    public ulong NormYOff;
    public ulong NormZOff;
    public ulong TanXOff;
    public ulong TanYOff;
    public ulong TanZOff;
    public ulong TanWOff;
    public ulong UvUOff;
    public ulong UvVOff;
    public ulong IndicesOff;

    public float AabbMinX;
    public float AabbMinY;
    public float AabbMinZ;
    public float AabbMaxX;
    public float AabbMaxY;
    public float AabbMaxZ;
    public ulong Pad1;
}

[StructLayout(LayoutKind.Sequential, Size = 48)]
public struct RbSceneLight
{
    public uint Type;
    public float Intensity;
    public float Radius;
    public uint Pad0;
    public float PosOrDirX;
    public float PosOrDirY;
    public float PosOrDirZ;
    public float Pad1;
    public float ColorX;
    public float ColorY;
    public float ColorZ;
    public float Pad2;
}

public struct RenderStats
{
    public ulong ClearNs;
    public ulong GeomNs;
    public ulong RasterNs;
    public ulong FxaaNs;
    public ulong TotalNs;
    public ulong ArenaPeakBytes;
    public uint TrisSubmitted;
    public uint TrisSurviving;
}

public struct FrameParams
{
    public float SimTimeSec;
    public float FovYRad;
    public float CamPosX, CamPosY, CamPosZ;
    public float CamTargetX, CamTargetY, CamTargetZ;
    public float CamUpX, CamUpY, CamUpZ;
    public uint PassFlags;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FrameParams FromHeader(in RbShmHeader hdr) => new()
    {
        SimTimeSec = hdr.SimTimeSec,
        FovYRad = hdr.FovYRad,
        CamPosX = hdr.CamPosX,
        CamPosY = hdr.CamPosY,
        CamPosZ = hdr.CamPosZ,
        CamTargetX = hdr.CamTargetX,
        CamTargetY = hdr.CamTargetY,
        CamTargetZ = hdr.CamTargetZ,
        CamUpX = hdr.CamUpX,
        CamUpY = hdr.CamUpY,
        CamUpZ = hdr.CamUpZ,
        PassFlags = hdr.PassFlags,
    };
}
