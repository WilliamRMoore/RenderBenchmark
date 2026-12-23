using System;
using System.IO;
using RenderBenchmark.Shared;

namespace RenderBenchmark.Unsafe;

internal static unsafe class Program
{
    private static int Main(string[] args)
    {
        string shmName = string.Empty;
        string scenePath = "assets/test_scene.rbscene";
        int cmdFd = -1;
        int ackFd = -1;
        int threads = 1;

        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            if (a == "--shm" && i + 1 < args.Length) shmName = args[++i];
            else if (a == "--cmd-fd" && i + 1 < args.Length) cmdFd = int.Parse(args[++i]);
            else if (a == "--ack-fd" && i + 1 < args.Length) ackFd = int.Parse(args[++i]);
            else if (a == "--threads" && i + 1 < args.Length) threads = int.Parse(args[++i]);
            else if (a == "--scene" && i + 1 < args.Length) scenePath = args[++i];
        }

        if (string.IsNullOrEmpty(shmName) || cmdFd < 0 || ackFd < 0)
        {
            Console.Error.WriteLine("worker: missing --shm/--cmd-fd/--ack-fd");
            return 1;
        }

        if (threads == 0) threads = Environment.ProcessorCount;
        if (threads < 1) threads = 1;

        if (!File.Exists(scenePath))
        {
            Console.Error.WriteLine($"worker: cannot find scene '{scenePath}'");
            return 1;
        }

        using ShmClient shm = new(shmName, cmdFd, ackFd);
        Scene scene = Scene.Load(scenePath);
        using RbThreadPool pool = new(threads);
        using RendererUnsafe renderer = new(scene, (int)shm.Width, (int)shm.Height, shm.StridePixels, pool.ThreadCount);

        Console.WriteLine(
            $"C# Unsafe worker ready: {shm.Width}x{shm.Height}, threads={pool.ThreadCount}, pid={shm.Pid}");

        while (shm.ReadCmd(out RbCmd cmd))
        {
            if (cmd.Type == RbProtocol.CmdQuit) break;
            if (cmd.Type != RbProtocol.CmdRender) continue;

            uint bufIdx = cmd.WriteBufIdx & 1u;
            RbShmHeader* hdr = shm.HeaderPtr;
            FrameParams fp = FrameParams.FromHeader(in *hdr);
            uint* dstU32 = (uint*)shm.GetFramebufferPtr(bufIdx);

            renderer.RenderFrame(scene, in fp, pool, dstU32, out RenderStats stats);

            hdr->WorkerRenderNs = stats.TotalNs;
            hdr->WorkerArenaPeakBytes = stats.ArenaPeakBytes;

            RbAck ack = new()
            {
                Type = RbProtocol.AckDone,
                WriteBufIdx = bufIdx,
                FrameIndex = cmd.FrameIndex,
                TotalNs = stats.TotalNs,
                ClearNs = stats.ClearNs,
                GeomNs = stats.GeomNs,
                RasterNs = stats.RasterNs,
                FxaaNs = stats.FxaaNs,
                ArenaPeakBytes = stats.ArenaPeakBytes,
            };

            if (!shm.WriteAck(in ack)) break;
        }

        return 0;
    }
}
