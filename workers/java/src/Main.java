import java.io.File;
import java.lang.foreign.MemorySegment;

public final class Main {
    public static void main(String[] args) throws Exception {
        String shmName = "";
        String scenePath = "assets/test_scene.rbscene";
        int cmdFd = -1;
        int ackFd = -1;
        int threads = 1;

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if (a.equals("--shm") && i + 1 < args.length) shmName = args[++i];
            else if (a.equals("--cmd-fd") && i + 1 < args.length) cmdFd = Integer.parseInt(args[++i]);
            else if (a.equals("--ack-fd") && i + 1 < args.length) ackFd = Integer.parseInt(args[++i]);
            else if (a.equals("--threads") && i + 1 < args.length) threads = Integer.parseInt(args[++i]);
            else if (a.equals("--scene") && i + 1 < args.length) scenePath = args[++i];
        }

        if (shmName.isEmpty() || cmdFd < 0 || ackFd < 0) {
            System.err.println("worker: missing --shm/--cmd-fd/--ack-fd");
            System.exit(1);
        }

        if (threads == 0) threads = Runtime.getRuntime().availableProcessors();
        if (threads < 1) threads = 1;

        if (!new File(scenePath).exists()) {
            System.err.println("worker: cannot find scene '" + scenePath + "'");
            System.exit(1);
        }

        try (ShmClient shm = new ShmClient(shmName, cmdFd, ackFd);
             RbThreadPool pool = new RbThreadPool(threads)) {
            Scene scene = Scene.load(scenePath);
            RendererSafe renderer = new RendererSafe(scene, shm.width, shm.height, shm.stridePixels, pool.threadCount);

            Protocol.FrameParams fp = new Protocol.FrameParams();
            Protocol.RenderStats stats = new Protocol.RenderStats();

            System.out.printf("Java Safe worker ready: %dx%d, threads=%d, pid=%d%n",
                    shm.width, shm.height, pool.threadCount, shm.pid);
            System.out.flush();

            while (shm.readCmd()) {
                if (shm.cmdType == Protocol.CMD_QUIT) break;
                if (shm.cmdType != Protocol.CMD_RENDER) continue;

                int bufIdx = shm.cmdWriteBufIdx & 1;
                shm.readFrameParams(fp);
                MemorySegment dstFb = shm.framebuffer(bufIdx);

                renderer.renderFrame(scene, fp, pool, dstFb, stats);
                shm.writeHeaderTimings(stats.totalNs, stats.arenaPeakBytes);

                if (!shm.writeAck(Protocol.ACK_DONE, bufIdx, shm.cmdFrameIndex, stats)) {
                    break;
                }
            }
        }
    }
}
