using System;
using System.Buffers;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace RenderBenchmark.Shared;

/*
 * POSIX shared-memory & control-pipe client mirroring workers/cpp/src/shm_client.cpp.
 * Zero rendering logic here — strictly shm_open/mmap/read/write IPC.
 *
 * Exposes both safe Span<T> views (used by RendererSafe) and raw pointers
 * (used by RendererUnsafe) over the exact same zero-copy mapped memory.
 */
public sealed unsafe class ShmClient : IDisposable
{
    private const int O_RDWR = 2;
    private const int PROT_READ = 0x1;
    private const int PROT_WRITE = 0x2;
    private const int MAP_SHARED = 0x01;
    private const int EINTR = 4;

    private static readonly nint MAP_FAILED = -1;

    // Linux x86_64 struct stat is 144 bytes; st_size is at offset 48 (long).
    private const int StatBufSize = 144;
    private const int StatSizeOffset = 48;

    [DllImport("libc", EntryPoint = "shm_open", SetLastError = true, CharSet = CharSet.Ansi)]
    private static extern int ShmOpen(string name, int oflag, uint mode);

    [DllImport("libc", EntryPoint = "fstat", SetLastError = true)]
    private static extern int FStat(int fd, byte* statBuf);

    [DllImport("libc", EntryPoint = "mmap", SetLastError = true)]
    private static extern void* MMap(void* addr, nuint length, int prot, int flags, int fd, long offset);

    [DllImport("libc", EntryPoint = "munmap", SetLastError = true)]
    private static extern int MUnmap(void* addr, nuint length);

    [DllImport("libc", EntryPoint = "close", SetLastError = true)]
    private static extern int CloseFd(int fd);

    [DllImport("libc", EntryPoint = "getpid")]
    private static extern int GetPid();

    [DllImport("libc", EntryPoint = "read", SetLastError = true)]
    private static extern nint ReadFd(int fd, void* buf, nuint count);

    [DllImport("libc", EntryPoint = "write", SetLastError = true)]
    private static extern nint WriteFd(int fd, void* buf, nuint count);

    private int _fd = -1;
    private byte* _base;
    private nuint _totalSize;

    public int CmdFd { get; }
    public int AckFd { get; }
    public uint Width { get; private set; }
    public uint Height { get; private set; }
    public uint Stride { get; private set; }
    public int StridePixels => (int)(Stride >> 2);
    public uint Pid { get; private set; }

    public byte* RawBase => _base;
    public RbShmHeader* HeaderPtr => (RbShmHeader*)_base;
    public byte* Fb0Ptr { get; private set; }
    public byte* Fb1Ptr { get; private set; }

    private int _fbBytes;
    private ShmU32MemoryManager? _fb0MemMgr;
    private ShmU32MemoryManager? _fb1MemMgr;

    private sealed class ShmU32MemoryManager : MemoryManager<uint>
    {
        private readonly uint* _ptr;
        private readonly int _length;
        public ShmU32MemoryManager(uint* ptr, int length) { _ptr = ptr; _length = length; }
        public override Span<uint> GetSpan() => new(_ptr, _length);
        public override MemoryHandle Pin(int elementIndex = 0) => new(_ptr + elementIndex);
        public override void Unpin() { }
        protected override void Dispose(bool disposing) { }
    }

    public ShmClient(string shmName, int cmdFd, int ackFd)
    {
        CmdFd = cmdFd;
        AckFd = ackFd;

        _fd = ShmOpen(shmName, O_RDWR, 0);
        if (_fd < 0)
        {
            throw new InvalidOperationException($"worker shm_open('{shmName}') failed (errno={Marshal.GetLastPInvokeError()})");
        }

        byte* statBuf = stackalloc byte[StatBufSize];
        if (FStat(_fd, statBuf) != 0)
        {
            int err = Marshal.GetLastPInvokeError();
            Dispose();
            throw new InvalidOperationException($"worker fstat failed (errno={err})");
        }

        long size = *(long*)(statBuf + StatSizeOffset);
        _totalSize = checked((nuint)size);
        void* mapped = MMap(null, _totalSize, PROT_READ | PROT_WRITE, MAP_SHARED, _fd, 0);
        if ((nint)mapped == MAP_FAILED || mapped == null)
        {
            int err = Marshal.GetLastPInvokeError();
            Dispose();
            throw new InvalidOperationException($"worker mmap failed (errno={err})");
        }

        _base = (byte*)mapped;
        RbShmHeader* hdr = (RbShmHeader*)_base;
        if (hdr->Magic != RbProtocol.ShmMagic || hdr->Version != RbProtocol.ShmVersion)
        {
            Dispose();
            throw new InvalidDataException("worker: invalid SHM header magic/version");
        }

        Pid = (uint)GetPid();
        hdr->WorkerPid = Pid;
        Width = hdr->Width;
        Height = hdr->Height;
        Stride = hdr->Stride;
        Fb0Ptr = _base + hdr->Fb0Offset;
        Fb1Ptr = _base + hdr->Fb1Offset;
        _fbBytes = checked((int)(Stride * Height));
        _fb0MemMgr = new ShmU32MemoryManager((uint*)Fb0Ptr, _fbBytes >> 2);
        _fb1MemMgr = new ShmU32MemoryManager((uint*)Fb1Ptr, _fbBytes >> 2);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Memory<uint> GetFramebufferMemoryU32(uint bufIdx) =>
        ((bufIdx & 1u) == 0u ? _fb0MemMgr! : _fb1MemMgr!).Memory;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ref RbShmHeader HeaderRef() => ref Unsafe.AsRef<RbShmHeader>(_base);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<byte> GetFramebufferBytes(uint bufIdx) =>
        new((bufIdx & 1u) == 0u ? Fb0Ptr : Fb1Ptr, _fbBytes);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<uint> GetFramebufferU32(uint bufIdx) =>
        new((uint*)((bufIdx & 1u) == 0u ? Fb0Ptr : Fb1Ptr), _fbBytes >> 2);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public byte* GetFramebufferPtr(uint bufIdx) =>
        (bufIdx & 1u) == 0u ? Fb0Ptr : Fb1Ptr;

    public bool ReadCmd(out RbCmd cmd)
    {
        RbCmd local = default;
        byte* p = (byte*)&local;
        nuint got = 0;
        nuint need = (nuint)RbProtocol.CmdSize;
        while (got < need)
        {
            nint r = ReadFd(CmdFd, p + got, need - got);
            if (r > 0) got += (nuint)r;
            else if (r < 0 && Marshal.GetLastPInvokeError() == EINTR) continue;
            else { cmd = default; return false; }
        }
        cmd = local;
        return true;
    }

    public bool WriteAck(in RbAck ack)
    {
        RbAck local = ack;
        byte* p = (byte*)&local;
        nuint sent = 0;
        nuint need = (nuint)RbProtocol.AckSize;
        while (sent < need)
        {
            nint r = WriteFd(AckFd, p + sent, need - sent);
            if (r > 0) sent += (nuint)r;
            else if (r < 0 && Marshal.GetLastPInvokeError() == EINTR) continue;
            else return false;
        }
        return true;
    }

    public void Dispose()
    {
        if (_base != null)
        {
            MUnmap(_base, _totalSize);
            _base = null;
        }
        if (_fd >= 0)
        {
            CloseFd(_fd);
            _fd = -1;
        }
        Fb0Ptr = null;
        Fb1Ptr = null;
        _totalSize = 0;
    }
}
