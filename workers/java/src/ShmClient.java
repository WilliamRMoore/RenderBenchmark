import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.ByteOrder;

/*
 * POSIX shared-memory & control-pipe client using Java 25 FFM API.
 * Mirrors workers/cpp/src/shm_client.cpp and workers/c#/shared/ShmClient.cs.
 * Strictly IPC — zero rendering logic here.
 */
public final class ShmClient implements AutoCloseable {
    private static final int O_RDWR = 2;
    private static final int PROT_READ = 0x1;
    private static final int PROT_WRITE = 0x2;
    private static final int MAP_SHARED = 0x01;
    private static final long MAP_FAILED = -1L;

    // Linux x86_64 struct stat is 144 bytes; st_size is at offset 48 (long).
    private static final int STAT_BUF_SIZE = 144;
    private static final long STAT_SIZE_OFFSET = 48;

    private static final ValueLayout.OfInt LE_INT = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfLong LE_LONG = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfFloat LE_FLOAT = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup STDLIB = LINKER.defaultLookup();

    private static final MethodHandle SHM_OPEN = LINKER.downcallHandle(
            STDLIB.find("shm_open").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
    private static final MethodHandle FSTAT = LINKER.downcallHandle(
            STDLIB.find("fstat").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle MMAP = LINKER.downcallHandle(
            STDLIB.find("mmap").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG));
    private static final MethodHandle MUNMAP = LINKER.downcallHandle(
            STDLIB.find("munmap").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    private static final MethodHandle CLOSE_FD = LINKER.downcallHandle(
            STDLIB.find("close").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
    private static final MethodHandle GETPID = LINKER.downcallHandle(
            STDLIB.find("getpid").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.JAVA_INT));
    private static final MethodHandle READ_FD = LINKER.downcallHandle(
            STDLIB.find("read").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    private static final MethodHandle WRITE_FD = LINKER.downcallHandle(
            STDLIB.find("write").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

    private final Arena arena = Arena.ofShared();
    private final int shmFd;
    private final MemorySegment base;
    private final long totalSize;
    private final MemorySegment fb0;
    private final MemorySegment fb1;
    private final MemorySegment cmdBuf;
    private final MemorySegment ackBuf;

    public final int cmdFd;
    public final int ackFd;
    public final int width;
    public final int height;
    public final int stride;
    public final int stridePixels;
    public final int pid;

    public int cmdType;
    public int cmdWriteBufIdx;
    public long cmdFrameIndex;

    public ShmClient(String shmName, int cmdFd, int ackFd) {
        this.cmdFd = cmdFd;
        this.ackFd = ackFd;
        this.cmdBuf = arena.allocate(Protocol.CMD_SIZE, 8);
        this.ackBuf = arena.allocate(Protocol.ACK_SIZE, 8);

        try {
            MemorySegment cName = arena.allocateFrom(shmName);
            this.shmFd = (int) SHM_OPEN.invokeExact(cName, O_RDWR, 0);
            if (shmFd < 0) {
                throw new RuntimeException("worker shm_open('" + shmName + "') failed");
            }

            MemorySegment statBuf = arena.allocate(STAT_BUF_SIZE, 8);
            if ((int) FSTAT.invokeExact(shmFd, statBuf) != 0) {
                throw new RuntimeException("worker fstat failed");
            }
            this.totalSize = statBuf.get(LE_LONG, STAT_SIZE_OFFSET);

            MemorySegment mapped = (MemorySegment) MMAP.invokeExact(
                    MemorySegment.NULL, totalSize, PROT_READ | PROT_WRITE, MAP_SHARED, shmFd, 0L);
            if (mapped.address() == MAP_FAILED) {
                throw new RuntimeException("worker mmap failed");
            }
            this.base = mapped.reinterpret(totalSize);

            int magic = base.get(LE_INT, Protocol.HDR_MAGIC);
            int ver = base.get(LE_INT, Protocol.HDR_VERSION);
            if (magic != Protocol.SHM_MAGIC || ver != Protocol.SHM_VERSION) {
                throw new RuntimeException("worker invalid SHM header magic/version");
            }

            this.width = base.get(LE_INT, Protocol.HDR_WIDTH);
            this.height = base.get(LE_INT, Protocol.HDR_HEIGHT);
            this.stride = base.get(LE_INT, Protocol.HDR_STRIDE);
            this.stridePixels = this.stride >>> 2;

            long fb0Off = base.get(LE_LONG, Protocol.HDR_FB0_OFFSET);
            long fb1Off = base.get(LE_LONG, Protocol.HDR_FB1_OFFSET);
            long fbBytes = (long) this.stride * (long) this.height;
            this.fb0 = base.asSlice(fb0Off, fbBytes);
            this.fb1 = base.asSlice(fb1Off, fbBytes);

            this.pid = (int) GETPID.invokeExact();
            base.set(LE_INT, Protocol.HDR_WORKER_PID, this.pid);
        } catch (Throwable t) {
            throw new RuntimeException("ShmClient init failed", t);
        }
    }

    public MemorySegment framebuffer(int bufIdx) {
        return (bufIdx & 1) == 0 ? fb0 : fb1;
    }

    public void readFrameParams(Protocol.FrameParams fp) {
        fp.simTimeSec = base.get(LE_FLOAT, Protocol.HDR_SIM_TIME_SEC);
        fp.fovYRad = base.get(LE_FLOAT, Protocol.HDR_FOV_Y_RAD);
        fp.camPosX = base.get(LE_FLOAT, Protocol.HDR_CAM_POS_X);
        fp.camPosY = base.get(LE_FLOAT, Protocol.HDR_CAM_POS_Y);
        fp.camPosZ = base.get(LE_FLOAT, Protocol.HDR_CAM_POS_Z);
        fp.camTargetX = base.get(LE_FLOAT, Protocol.HDR_CAM_TARGET_X);
        fp.camTargetY = base.get(LE_FLOAT, Protocol.HDR_CAM_TARGET_Y);
        fp.camTargetZ = base.get(LE_FLOAT, Protocol.HDR_CAM_TARGET_Z);
        fp.camUpX = base.get(LE_FLOAT, Protocol.HDR_CAM_UP_X);
        fp.camUpY = base.get(LE_FLOAT, Protocol.HDR_CAM_UP_Y);
        fp.camUpZ = base.get(LE_FLOAT, Protocol.HDR_CAM_UP_Z);
        fp.passFlags = base.get(LE_INT, Protocol.HDR_PASS_FLAGS);
    }

    public void writeHeaderTimings(long totalNs, long arenaPeakBytes) {
        base.set(LE_LONG, Protocol.HDR_WORKER_RENDER_NS, totalNs);
        base.set(LE_LONG, Protocol.HDR_WORKER_ARENA_PEAK_BYTES, arenaPeakBytes);
    }

    public boolean readCmd() {
        long got = 0;
        while (got < Protocol.CMD_SIZE) {
            try {
                MemorySegment dst = got == 0 ? cmdBuf : cmdBuf.asSlice(got, Protocol.CMD_SIZE - got);
                long n = (long) READ_FD.invokeExact(cmdFd, dst, (long) Protocol.CMD_SIZE - got);
                if (n <= 0) return false;
                got += n;
            } catch (Throwable t) {
                return false;
            }
        }
        cmdType = cmdBuf.get(LE_INT, 0);
        cmdWriteBufIdx = cmdBuf.get(LE_INT, 4);
        cmdFrameIndex = cmdBuf.get(LE_LONG, 8);
        return true;
    }

    public boolean writeAck(int type, int writeBufIdx, long frameIndex, Protocol.RenderStats stats) {
        ackBuf.set(LE_INT, 0, type);
        ackBuf.set(LE_INT, 4, writeBufIdx);
        ackBuf.set(LE_LONG, 8, frameIndex);
        ackBuf.set(LE_LONG, 16, stats.totalNs);
        ackBuf.set(LE_LONG, 24, stats.clearNs);
        ackBuf.set(LE_LONG, 32, stats.geomNs);
        ackBuf.set(LE_LONG, 40, stats.rasterNs);
        ackBuf.set(LE_LONG, 48, stats.fxaaNs);
        ackBuf.set(LE_LONG, 56, stats.arenaPeakBytes);

        long sent = 0;
        while (sent < Protocol.ACK_SIZE) {
            try {
                MemorySegment src = sent == 0 ? ackBuf : ackBuf.asSlice(sent, Protocol.ACK_SIZE - sent);
                long n = (long) WRITE_FD.invokeExact(ackFd, src, (long) Protocol.ACK_SIZE - sent);
                if (n <= 0) return false;
                sent += n;
            } catch (Throwable t) {
                return false;
            }
        }
        return true;
    }

    @Override
    public void close() {
        try {
            if (base != null && base.address() != 0 && base.address() != MAP_FAILED) {
                int ignored = (int) MUNMAP.invokeExact(base, totalSize);
            }
            if (shmFd >= 0) {
                int ignored = (int) CLOSE_FD.invokeExact(shmFd);
            }
        } catch (Throwable ignored) {
        }
        arena.close();
    }
}
