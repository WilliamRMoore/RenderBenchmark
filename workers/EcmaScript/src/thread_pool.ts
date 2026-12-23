// Persistent worker_threads pool backed by SharedArrayBuffer + Atomics.
//
// Optimal V8 design:
// - When threads === 1: spawns ZERO worker_threads and executes inline with
//   ZERO Atomics calls on the dispatch path.
// - When threads >= 2: spawns (threads - 1) persistent workers communicating
//   exclusively via a cache-line-separated Int32Array control block (NO
//   postMessage inside the frame loop).
// - Helpers spin briefly with Atomics.load before falling back to Atomics.wait.
//   The main thread skips Atomics.notify when no helpers are asleep, avoiding
//   kernel futex syscalls during steady-state rendering.

import * as path from "path";
import { Worker } from "worker_threads";

// Cache-line-separated Int32 indices (16 ints = 64 bytes per hot atomic).
export const CTRL_GENERATION = 0;
export const CTRL_NEXT_ITEM = 16;
export const CTRL_HELPERS_DONE = 32;
export const CTRL_SLEEPING = 48;

// Read-only per-dispatch parameters (written once before bumping generation).
export const CTRL_JOB_KIND = 64;
export const CTRL_ITEM_COUNT = 65;
export const CTRL_PASS_FLAGS = 66;
export const CTRL_WRITE_BUF_IDX = 67;
export const CTRL_QUIT = 68;

// Startup barrier counter.
export const CTRL_READY_COUNT = 80;
export const CTRL_TOTAL_INT32 = 96; // 384 bytes

// Job kinds dispatched inside renderFrame().
export const JOB_GEOM_BIN = 1;
export const JOB_RASTER = 2;
export const JOB_FXAA = 3;

// Spin iterations before Atomics.wait fallback.
export const WORKER_SPIN_ITERS = 4096;

export interface ThreadPoolInitData {
  sab: SharedArrayBuffer;
  ctrlOffset: number;
  shmName: string;
  sceneBlobOffset: number;
  sceneFileSize: number;
  rendererLayoutOffset: number;
  threadCount: number;
}

export interface ThreadPool {
  threadCount: number;
  helperCount: number;
  ctrl: Int32Array;
  workers: Worker[];
  generation: number;
}

export function createThreadPool(
  threadCount: number,
  ctrl: Int32Array,
): ThreadPool {
  const count = threadCount < 1 ? 1 : threadCount | 0;
  ctrl.fill(0);
  return {
    threadCount: count,
    helperCount: (count - 1) | 0,
    ctrl,
    workers: [],
    generation: 0,
  };
}

export function startThreadPool(
  pool: ThreadPool,
  baseInit: Omit<ThreadPoolInitData, "threadCount"> & { threadCount: number },
): void {
  if (pool.helperCount <= 0) {
    return;
  }

  const workerScript = path.join(__dirname, "worker_entry.js");
  pool.workers = new Array(pool.helperCount);

  for (let i = 0; i < pool.helperCount; i = (i + 1) | 0) {
    const worker = new Worker(workerScript, {
      workerData: {
        threadIdx: (i + 1) | 0,
        threadCount: baseInit.threadCount,
        sab: baseInit.sab,
        ctrlOffset: baseInit.ctrlOffset,
        shmName: baseInit.shmName,
        sceneBlobOffset: baseInit.sceneBlobOffset,
        sceneFileSize: baseInit.sceneFileSize,
        rendererLayoutOffset: baseInit.rendererLayoutOffset,
      },
    });
    worker.on("error", (err: Error) => {
      console.error(`worker_thread #${i + 1} error:`, err);
      process.exit(1);
    });
    pool.workers[i] = worker;
  }

  // Wait for all helpers to finish attaching SharedArrayBuffer & SHM views.
  while (Atomics.load(pool.ctrl, CTRL_READY_COUNT) < pool.helperCount) {
    Atomics.wait(pool.ctrl, CTRL_READY_COUNT, Atomics.load(pool.ctrl, CTRL_READY_COUNT), 10);
  }
}

/**
 * Dispatches `itemCount` work items across `pool.threadCount` threads.
 * - Single-threaded (--threads 1): calls `mainJob(0, itemCount, true)` directly
 *   with ZERO Atomics calls.
 * - Multi-threaded: wakes helpers, runs `mainJob(0, itemCount, false)` on the
 *   calling thread as thread 0, then waits for all helpers to complete.
 */
export function poolDispatch(
  pool: ThreadPool,
  jobKind: number,
  itemCount: number,
  passFlags: number,
  writeBufIdx: number,
  mainRun: (itemCount: number) => void,
): void {
  if (itemCount <= 0) {
    return;
  }
  if (pool.helperCount <= 0) {
    mainRun(itemCount);
    return;
  }

  const ctrl = pool.ctrl;
  ctrl[CTRL_JOB_KIND] = jobKind | 0;
  ctrl[CTRL_ITEM_COUNT] = itemCount | 0;
  ctrl[CTRL_PASS_FLAGS] = passFlags | 0;
  ctrl[CTRL_WRITE_BUF_IDX] = writeBufIdx | 0;

  Atomics.store(ctrl, CTRL_NEXT_ITEM, 0);
  Atomics.store(ctrl, CTRL_HELPERS_DONE, 0);

  const nextGen = (pool.generation + 1) | 0;
  pool.generation = nextGen;
  Atomics.store(ctrl, CTRL_GENERATION, nextGen);

  // Only invoke kernel futex wake if at least one helper actually fell asleep.
  if (Atomics.load(ctrl, CTRL_SLEEPING) > 0) {
    Atomics.notify(ctrl, CTRL_GENERATION);
  }

  // Main thread participates as threadIdx = 0.
  mainRun(itemCount);

  // Wait for all helper threads to report completion.
  while (Atomics.load(ctrl, CTRL_HELPERS_DONE) < pool.helperCount) {
    // Brief busy-wait keeps frame-to-frame latency tight without OS sleep jitter.
  }
}

export function shutdownThreadPool(pool: ThreadPool): void {
  if (pool.helperCount <= 0 || pool.workers.length === 0) {
    return;
  }
  const ctrl = pool.ctrl;
  Atomics.store(ctrl, CTRL_QUIT, 1);
  const nextGen = (pool.generation + 1) | 0;
  pool.generation = nextGen;
  Atomics.store(ctrl, CTRL_GENERATION, nextGen);
  Atomics.notify(ctrl, CTRL_GENERATION);

  for (let i = 0; i < pool.workers.length; i++) {
    pool.workers[i].unref();
  }
}
