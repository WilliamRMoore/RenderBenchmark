import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.LockSupport;

/*
 * Persistent worker pool optimized for low-latency frame barriers.
 * - --threads 1 runs strictly inline with zero atomics/waits.
 * - --threads N uses N-1 daemon threads with dynamic AtomicInteger work-stealing,
 *   Thread.onSpinWait() spin phase (zero syscall overhead within a frame),
 *   and LockSupport.park/unpark fallback if idle between frames.
 */
public final class RbThreadPool implements AutoCloseable {
    @FunctionalInterface
    public interface IntJob {
        void run(int idx, int workerId);
    }

    // Cache-line-padded atomic counters (zero Unsafe, eliminates false sharing across cores)
    private static final class PaddedAtomicInt extends AtomicInteger {
        @SuppressWarnings("unused")
        long p0, p1, p2, p3, p4, p5, p6, p7;
    }

    public final int threadCount;
    private final Thread[] workers;

    private volatile boolean shutdown;
    private volatile IntJob curJob;
    private volatile int curCount;
    private final PaddedAtomicInt generation = new PaddedAtomicInt();
    private final PaddedAtomicInt nextIdx = new PaddedAtomicInt();
    private final PaddedAtomicInt remaining = new PaddedAtomicInt();
    private final PaddedAtomicInt sleepingWorkers = new PaddedAtomicInt();
    private volatile boolean mainSleeping;
    private volatile Thread mainThread;

    public RbThreadPool(int threads) {
        this.threadCount = Math.max(1, threads);
        if (this.threadCount == 1) {
            this.workers = new Thread[0];
            return;
        }
        this.workers = new Thread[this.threadCount - 1];
        for (int i = 0; i < workers.length; i++) {
            final int workerId = i + 1;
            Thread t = new Thread(() -> workerLoop(workerId), "rb-worker-" + workerId);
            t.setDaemon(true);
            workers[i] = t;
            t.start();
        }
    }

    private void workerLoop(int workerId) {
        int seenGen = 0;
        while (!shutdown) {
            int g = generation.get();
            if (g == seenGen) {
                int spins = 0;
                while ((g = generation.get()) == seenGen && !shutdown) {
                    if (spins < 4096) {
                        Thread.onSpinWait();
                        spins++;
                    } else {
                        sleepingWorkers.incrementAndGet();
                        if ((g = generation.get()) == seenGen && !shutdown) {
                            LockSupport.parkNanos(25_000L);
                        }
                        sleepingWorkers.decrementAndGet();
                    }
                }
                if (shutdown) return;
            }
            seenGen = g;
            runWork(curJob, curCount, workerId);
        }
    }

    private void runWork(IntJob job, int count, int workerId) {
        for (;;) {
            int idx = nextIdx.getAndIncrement();
            if (idx >= count) break;
            job.run(idx, workerId);
        }
        if (remaining.decrementAndGet() == 0 && mainSleeping) {
            LockSupport.unpark(mainThread);
        }
    }

    public void parallelFor(int count, IntJob job) {
        if (count <= 0) return;
        if (threadCount == 1 || count == 1) {
            for (int i = 0; i < count; i++) {
                job.run(i, 0);
            }
            return;
        }
        mainThread = Thread.currentThread();
        mainSleeping = false;
        curJob = job;
        curCount = count;
        nextIdx.set(0);
        remaining.set(threadCount);
        generation.incrementAndGet();
        if (sleepingWorkers.get() > 0) {
            for (Thread w : workers) {
                LockSupport.unpark(w);
            }
        }

        // Main thread participates as worker 0
        runWork(job, count, 0);

        // Wait for all workers to finish
        int spins = 0;
        while (remaining.get() > 0) {
            if (spins < 8192) {
                Thread.onSpinWait();
                spins++;
            } else {
                mainSleeping = true;
                if (remaining.get() > 0) {
                    LockSupport.parkNanos(10_000L);
                }
                mainSleeping = false;
            }
        }
    }

    @Override
    public void close() {
        shutdown = true;
        for (Thread w : workers) {
            LockSupport.unpark(w);
        }
    }
}
