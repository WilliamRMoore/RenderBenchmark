using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace RenderBenchmark.Shared;

/*
 * Persistent thread pool mirroring workers/cpp/src/thread_pool.h.
 *
 * - --threads 1: spawns ZERO threads and executes strictly inline with
 *   zero atomics, locks, or waits.
 * - --threads N (N >= 2): spawns (N - 1) persistent OS threads using
 *   cache-line-padded atomic counters, spinning briefly before sleeping
 *   on a Monitor lock to eliminate kernel wake jitter between passes.
 */
[StructLayout(LayoutKind.Explicit, Size = 64)]
internal struct PaddedInt
{
    [FieldOffset(0)] public int Value;
}

[StructLayout(LayoutKind.Explicit, Size = 64)]
internal struct PaddedLong
{
    [FieldOffset(0)] public long Value;
}

public sealed class RbThreadPool : IDisposable
{
    public const int MaxThreads = 64;
    private const int SpinIters = 4096;

    public int ThreadCount { get; }
    public int HelperCount { get; }

    private readonly Thread[] _helpers;
    private readonly object _wakeLock = new();
    private readonly object _doneLock = new();

    private PaddedInt _nextItem;
    private PaddedInt _helpersDone;
    private PaddedLong _generation;
    private PaddedInt _sleepingHelpers;
    private volatile bool _quit;

    private int _itemCount;
    private Action<int>? _job;

    public RbThreadPool(int requestedThreads)
    {
        if (requestedThreads <= 0) requestedThreads = Environment.ProcessorCount;
        if (requestedThreads < 1) requestedThreads = 1;
        if (requestedThreads > MaxThreads) requestedThreads = MaxThreads;

        ThreadCount = requestedThreads;
        HelperCount = requestedThreads - 1;
        _helpers = HelperCount > 0 ? new Thread[HelperCount] : Array.Empty<Thread>();

        for (int i = 0; i < HelperCount; i++)
        {
            Thread t = new(WorkerMain)
            {
                IsBackground = true,
                Name = $"rb_worker_{i + 1}",
            };
            _helpers[i] = t;
            t.Start();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void DrainItems()
    {
        Action<int> job = _job!;
        int n = _itemCount;
        while (true)
        {
            int idx = Interlocked.Increment(ref _nextItem.Value) - 1;
            if ((uint)idx >= (uint)n) break;
            job(idx);
        }
    }

    private void WorkerMain()
    {
        long seenGen = 0;
        while (true)
        {
            long gen = Volatile.Read(ref _generation.Value);
            if (gen == seenGen)
            {
                for (int s = 0; s < SpinIters; s++)
                {
                    Thread.SpinWait(1);
                    gen = Volatile.Read(ref _generation.Value);
                    if (gen != seenGen) break;
                }
            }

            if (gen == seenGen)
            {
                lock (_wakeLock)
                {
                    Interlocked.Increment(ref _sleepingHelpers.Value);
                    while (!_quit && Interlocked.Read(ref _generation.Value) == seenGen)
                    {
                        Monitor.Wait(_wakeLock);
                    }
                    Interlocked.Decrement(ref _sleepingHelpers.Value);
                    if (_quit) break;
                    seenGen = Volatile.Read(ref _generation.Value);
                }
            }
            else
            {
                seenGen = gen;
                if (_quit) break;
            }

            DrainItems();

            int done = Interlocked.Increment(ref _helpersDone.Value);
            if (done == HelperCount)
            {
                lock (_doneLock)
                {
                    Monitor.Pulse(_doneLock);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void ParallelFor(int count, Action<int> job)
    {
        if (count <= 0) return;

        // Pure single-threaded fast path: zero atomics, zero locks, zero wake cost.
        if (HelperCount == 0 || count == 1)
        {
            for (int i = 0; i < count; i++)
            {
                job(i);
            }
            return;
        }

        _job = job;
        _itemCount = count;
        Volatile.Write(ref _nextItem.Value, 0);
        Volatile.Write(ref _helpersDone.Value, 0);

        Interlocked.Increment(ref _generation.Value);

        if (Interlocked.CompareExchange(ref _sleepingHelpers.Value, 0, 0) != 0)
        {
            lock (_wakeLock)
            {
                Monitor.PulseAll(_wakeLock);
            }
        }

        // Calling thread participates as worker #0.
        DrainItems();

        if (Volatile.Read(ref _helpersDone.Value) < HelperCount)
        {
            for (int s = 0; s < SpinIters; s++)
            {
                Thread.SpinWait(1);
                if (Volatile.Read(ref _helpersDone.Value) >= HelperCount) return;
            }
            lock (_doneLock)
            {
                while (Volatile.Read(ref _helpersDone.Value) < HelperCount)
                {
                    Monitor.Wait(_doneLock);
                }
            }
        }
    }

    public void Dispose()
    {
        if (HelperCount == 0) return;

        lock (_wakeLock)
        {
            _quit = true;
            Interlocked.Increment(ref _generation.Value);
            Monitor.PulseAll(_wakeLock);
        }

        for (int i = 0; i < _helpers.Length; i++)
        {
            _helpers[i].Join();
        }
    }
}
