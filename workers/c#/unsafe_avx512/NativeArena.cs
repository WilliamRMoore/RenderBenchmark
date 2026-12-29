using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace RenderBenchmark.Unsafe;

/*
 * 64-byte-aligned linear/bump arena mirroring workers/cpp/src/arena.h.
 * Backed by NativeMemory.AlignedAlloc — completely outside the GC heap.
 */
public unsafe struct NativeArena
{
    public byte* Base;
    public nuint Capacity;
    public nuint Offset;
    public nuint Peak;

    public readonly struct Mark
    {
        public readonly nuint SavedOffset;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Mark(nuint saved) => SavedOffset = saved;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static nuint AlignUp(nuint value, nuint align) =>
        (value + (align - 1)) & ~(align - 1);

    public static NativeArena Create(nuint capacity)
    {
        nuint cap = AlignUp(capacity, 64);
        void* mem = NativeMemory.AlignedAlloc(cap, 64);
        NativeMemory.Clear(mem, cap);
        return new NativeArena
        {
            Base = (byte*)mem,
            Capacity = cap,
            Offset = 0,
            Peak = 0,
        };
    }

    public void Destroy()
    {
        if (Base != null)
        {
            NativeMemory.AlignedFree(Base);
            Base = null;
        }
        Capacity = 0;
        Offset = 0;
        Peak = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Reset() => Offset = 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly Mark SaveMark() => new(Offset);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Rewind(Mark mark) => Offset = mark.SavedOffset;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public byte* PushRaw(nuint size, nuint align = 64)
    {
        nuint alignedOff = AlignUp(Offset, align);
        if (alignedOff > Capacity || size > Capacity - alignedOff)
        {
            ThrowOom(size, align, Offset, Capacity);
        }
        byte* ptr = Base + alignedOff;
        Offset = alignedOff + size;
        if (Offset > Peak) Peak = Offset;
        return ptr;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public T* PushArray<T>(nuint count, nuint align = 64) where T : unmanaged =>
        (T*)PushRaw((nuint)sizeof(T) * count, align);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public byte* PushZero(nuint size, nuint align = 64)
    {
        byte* ptr = PushRaw(size, align);
        NativeMemory.Clear(ptr, size);
        return ptr;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowOom(nuint size, nuint align, nuint used, nuint cap) =>
        throw new OutOfMemoryException(
            $"NativeArena OOM (requested {size} B, align {align} B, used {used} / {cap} B)");
}
