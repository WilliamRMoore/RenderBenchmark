using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace RenderBenchmark.Shared;

/*
 * Runtime scene structs mirroring workers/cpp/src/scene.h (pure POD SoA layout).
 *
 * The .rbscene binary is read once into a pinned byte[] (zero extra copies).
 * Both Safe (Span<T>/byte offset slicing) and Unsafe (raw pointer views)
 * read from the exact same flat SoA memory layout.
 */
public struct MeshSoA
{
    public int VertexCount;
    public int IndexCount;
    public int MaterialIndex;

    public int PosXOff, PosYOff, PosZOff;
    public int NormXOff, NormYOff, NormZOff;
    public int TanXOff, TanYOff, TanZOff, TanWOff;
    public int UvUOff, UvVOff;
    public int IndicesOff;

    public float AabbMinX, AabbMinY, AabbMinZ;
    public float AabbMaxX, AabbMaxY, AabbMaxZ;
}

public struct TextureMip
{
    public int ByteOffset;   // byte offset into Scene.Blob
    public int PixelOffset;  // uint offset into Scene.BlobU32
    public int Width;
    public int Height;
    public int WMask;        // width - 1 when power-of-2, else 0
    public int HMask;        // height - 1 when power-of-2, else 0
    public int WShift;       // log2(width) when power-of-2, else -1
}

[InlineArray(Scene.MaxMips)]
public struct TextureMipArray
{
    private TextureMip _mip0;
}

public struct Texture
{
    public int Width;
    public int Height;
    public int MipCount;
    public int IsPow2;
    public TextureMipArray Mips;
}

public struct Material
{
    public int AlbedoTex;    // -1 if none
    public int NormalTex;    // -1 if none
    public int EmissiveTex;  // -1 if none
    public uint Flags;       // RbProtocol.Mat*
    public float BaseColor0;
    public float BaseColor1;
    public float BaseColor2;
    public float BaseColor3;
}

public struct Light
{
    public uint Type;        // RbProtocol.Light*
    public float Intensity;
    public float Radius;
    public float PosOrDirX, PosOrDirY, PosOrDirZ;
    public float ColorX, ColorY, ColorZ;
}

public sealed class Scene
{
    public const int MaxMips = 16;

    public byte[] Blob = Array.Empty<byte>();
    public int FileSize;

    public int MeshCount;
    public int MaterialCount;
    public int TextureCount;
    public int LightCount;

    public MeshSoA[] Meshes = Array.Empty<MeshSoA>();
    public Material[] Materials = Array.Empty<Material>();
    public Texture[] Textures = Array.Empty<Texture>();
    public Light[] Lights = Array.Empty<Light>();

    public int MaxVertexCount;
    public int TotalVertexCount;
    public int TotalIndexCount;

    public float AabbMinX, AabbMinY, AabbMinZ;
    public float AabbMaxX, AabbMaxY, AabbMaxZ;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsPowerOfTwo(int v) => v > 0 && (v & (v - 1)) == 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Log2Exact(int v)
    {
        int s = 0;
        while ((v >> s) > 1) s++;
        return s;
    }

    public static Scene Load(string path)
    {
        using FileStream fs = new(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        long fsizeLong = fs.Length;
        if (fsizeLong < RbProtocol.SceneHeaderSize)
        {
            throw new InvalidDataException($"scene_load: file too small '{path}'");
        }

        int fileSize = checked((int)fsizeLong);
        // Pinned so Unsafe variant can take stable raw pointers without GC movement.
        byte[] blob = GC.AllocateArray<byte>(fileSize, pinned: true);
        fs.ReadExactly(blob, 0, fileSize);

        ReadOnlySpan<byte> span = blob;
        RbSceneHeader hdr = MemoryMarshal.Read<RbSceneHeader>(span);
        if (hdr.Magic != RbProtocol.SceneMagic || hdr.Version != RbProtocol.SceneVersion)
        {
            throw new InvalidDataException($"scene_load: invalid magic/version in '{path}'");
        }
        if (hdr.FileSize != (ulong)fileSize)
        {
            throw new InvalidDataException($"scene_load: size mismatch ({hdr.FileSize} != {fileSize})");
        }

        Scene scene = new()
        {
            Blob = blob,
            FileSize = fileSize,
            MeshCount = checked((int)hdr.MeshCount),
            MaterialCount = checked((int)hdr.MaterialCount),
            TextureCount = checked((int)hdr.TextureCount),
            LightCount = checked((int)hdr.LightCount),
            AabbMinX = float.MaxValue,
            AabbMinY = float.MaxValue,
            AabbMinZ = float.MaxValue,
            AabbMaxX = float.MinValue,
            AabbMaxY = float.MinValue,
            AabbMaxZ = float.MinValue,
        };

        scene.Meshes = new MeshSoA[scene.MeshCount];
        scene.Materials = new Material[scene.MaterialCount];
        scene.Textures = new Texture[scene.TextureCount];
        scene.Lights = new Light[scene.LightCount];

        // Materials
        int matOff = checked((int)hdr.MaterialsOffset);
        ReadOnlySpan<RbSceneMaterial> srcMats = MemoryMarshal.Cast<byte, RbSceneMaterial>(
            span.Slice(matOff, scene.MaterialCount * RbProtocol.SceneMaterialSize));
        for (int i = 0; i < scene.MaterialCount; i++)
        {
            ref readonly RbSceneMaterial s = ref srcMats[i];
            scene.Materials[i] = new Material
            {
                AlbedoTex = s.AlbedoTex,
                NormalTex = s.NormalTex,
                EmissiveTex = s.EmissiveTex,
                Flags = s.Flags,
                BaseColor0 = s.BaseColor0,
                BaseColor1 = s.BaseColor1,
                BaseColor2 = s.BaseColor2,
                BaseColor3 = s.BaseColor3,
            };
        }

        // Textures + precomputed mip tables
        int texOff = checked((int)hdr.TexturesOffset);
        ReadOnlySpan<RbSceneTexture> srcTex = MemoryMarshal.Cast<byte, RbSceneTexture>(
            span.Slice(texOff, scene.TextureCount * RbProtocol.SceneTextureSize));
        for (int i = 0; i < scene.TextureCount; i++)
        {
            ref readonly RbSceneTexture s = ref srcTex[i];
            Texture t = new()
            {
                Width = checked((int)s.Width),
                Height = checked((int)s.Height),
                MipCount = s.MipCount > MaxMips ? MaxMips : checked((int)s.MipCount),
            };
            t.IsPow2 = (IsPowerOfTwo(t.Width) && IsPowerOfTwo(t.Height)) ? 1 : 0;

            int mipByteOff = checked((int)s.DataOffset);
            int cw = t.Width;
            int ch = t.Height;
            for (int m = 0; m < t.MipCount; m++)
            {
                bool pow2 = IsPowerOfTwo(cw) && IsPowerOfTwo(ch);
                t.Mips[m] = new TextureMip
                {
                    ByteOffset = mipByteOff,
                    PixelOffset = mipByteOff >> 2,
                    Width = cw,
                    Height = ch,
                    WMask = pow2 ? (cw - 1) : 0,
                    HMask = pow2 ? (ch - 1) : 0,
                    WShift = pow2 ? Log2Exact(cw) : -1,
                };
                mipByteOff += cw * ch * 4;
                cw = cw > 1 ? cw >> 1 : 1;
                ch = ch > 1 ? ch >> 1 : 1;
            }
            scene.Textures[i] = t;
        }

        // Meshes (zero-copy byte offsets straight into pinned blob)
        int meshOff = checked((int)hdr.MeshesOffset);
        ReadOnlySpan<RbSceneMesh> srcMeshes = MemoryMarshal.Cast<byte, RbSceneMesh>(
            span.Slice(meshOff, scene.MeshCount * RbProtocol.SceneMeshSize));
        for (int i = 0; i < scene.MeshCount; i++)
        {
            ref readonly RbSceneMesh s = ref srcMeshes[i];
            MeshSoA m = new()
            {
                VertexCount = checked((int)s.VertexCount),
                IndexCount = checked((int)s.IndexCount),
                MaterialIndex = checked((int)s.MaterialIndex),
                PosXOff = checked((int)s.PosXOff),
                PosYOff = checked((int)s.PosYOff),
                PosZOff = checked((int)s.PosZOff),
                NormXOff = checked((int)s.NormXOff),
                NormYOff = checked((int)s.NormYOff),
                NormZOff = checked((int)s.NormZOff),
                TanXOff = checked((int)s.TanXOff),
                TanYOff = checked((int)s.TanYOff),
                TanZOff = checked((int)s.TanZOff),
                TanWOff = checked((int)s.TanWOff),
                UvUOff = checked((int)s.UvUOff),
                UvVOff = checked((int)s.UvVOff),
                IndicesOff = checked((int)s.IndicesOff),
                AabbMinX = s.AabbMinX,
                AabbMinY = s.AabbMinY,
                AabbMinZ = s.AabbMinZ,
                AabbMaxX = s.AabbMaxX,
                AabbMaxY = s.AabbMaxY,
                AabbMaxZ = s.AabbMaxZ,
            };
            scene.Meshes[i] = m;

            if (s.AabbMinX < scene.AabbMinX) scene.AabbMinX = s.AabbMinX;
            if (s.AabbMinY < scene.AabbMinY) scene.AabbMinY = s.AabbMinY;
            if (s.AabbMinZ < scene.AabbMinZ) scene.AabbMinZ = s.AabbMinZ;
            if (s.AabbMaxX > scene.AabbMaxX) scene.AabbMaxX = s.AabbMaxX;
            if (s.AabbMaxY > scene.AabbMaxY) scene.AabbMaxY = s.AabbMaxY;
            if (s.AabbMaxZ > scene.AabbMaxZ) scene.AabbMaxZ = s.AabbMaxZ;

            if (m.VertexCount > scene.MaxVertexCount) scene.MaxVertexCount = m.VertexCount;
            scene.TotalVertexCount += m.VertexCount;
            scene.TotalIndexCount += m.IndexCount;
        }

        // Lights
        int lightOff = checked((int)hdr.LightsOffset);
        ReadOnlySpan<RbSceneLight> srcLights = MemoryMarshal.Cast<byte, RbSceneLight>(
            span.Slice(lightOff, scene.LightCount * RbProtocol.SceneLightSize));
        for (int i = 0; i < scene.LightCount; i++)
        {
            ref readonly RbSceneLight s = ref srcLights[i];
            scene.Lights[i] = new Light
            {
                Type = s.Type,
                Intensity = s.Intensity,
                Radius = s.Radius,
                PosOrDirX = s.PosOrDirX,
                PosOrDirY = s.PosOrDirY,
                PosOrDirZ = s.PosOrDirZ,
                ColorX = s.ColorX,
                ColorY = s.ColorY,
                ColorZ = s.ColorZ,
            };
        }

        Console.WriteLine(
            $"Loaded '{path}': {scene.MeshCount} meshes, {scene.TotalIndexCount / 3} tris, " +
            $"{scene.MaterialCount} mats, {scene.TextureCount} tex, {scene.LightCount} lights " +
            $"({fileSize / (1024.0 * 1024.0):F2} MB)");
        return scene;
    }
}
