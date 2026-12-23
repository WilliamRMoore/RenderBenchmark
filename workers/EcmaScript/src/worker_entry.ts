// Worker thread entry point for --threads N (N >= 2).
//
// Startup (once):
//   - Attaches zero-copy scene views over SharedArrayBuffer.
//   - Maps POSIX shared memory directly via rb_shm.node so FXAA writes
//     straight to fb0/fb1 with zero cross-thread copying.
//   - Attaches zero-copy renderer TypedArray views over SharedArrayBuffer.
//
// Hot loop (zero allocations, zero postMessage):
//   - Spins briefly checking CTRL_GENERATION before falling back to Atomics.wait.
//   - Drains dynamic work items via Atomics.add on CTRL_NEXT_ITEM.
//   - Signals completion via Atomics.add on CTRL_HELPERS_DONE.

import { workerData } from "worker_threads";
import { attachScene } from "./scene";
import { openShmRegion } from "./shm_client";
import {
  CTRL_GENERATION,
  CTRL_HELPERS_DONE,
  CTRL_ITEM_COUNT,
  CTRL_JOB_KIND,
  CTRL_NEXT_ITEM,
  CTRL_PASS_FLAGS,
  CTRL_QUIT,
  CTRL_READY_COUNT,
  CTRL_SLEEPING,
  CTRL_TOTAL_INT32,
  CTRL_WRITE_BUF_IDX,
  JOB_FXAA,
  JOB_GEOM_BIN,
  JOB_RASTER,
  WORKER_SPIN_ITERS,
} from "./thread_pool";
import {
  attachRenderer,
  fxaaDrainJob,
  geomBinDrainJob,
  rasterDrainJob,
} from "./renderer";

interface WorkerInitPayload {
  threadIdx: number;
  threadCount: number;
  sab: SharedArrayBuffer;
  ctrlOffset: number;
  shmName: string;
  sceneBlobOffset: number;
  sceneFileSize: number;
  rendererLayoutOffset: number;
}

const init = workerData as WorkerInitPayload;
const threadIdx = init.threadIdx | 0;
const sab = init.sab;
const ctrl = new Int32Array(sab, init.ctrlOffset, CTRL_TOTAL_INT32);

const scene = attachScene(sab, init.sceneBlobOffset, init.sceneFileSize);
const shm = openShmRegion(init.shmName);
const renderer = attachRenderer(
  sab,
  init.rendererLayoutOffset,
  scene,
  shm.width,
  shm.height,
  shm.stridePixels,
  init.threadCount,
);

// Signal main thread that this helper is attached and ready.
Atomics.add(ctrl, CTRL_READY_COUNT, 1);
Atomics.notify(ctrl, CTRL_READY_COUNT);

let lastGen = 0;

for (;;) {
  // Brief spin-wait avoids kernel futex sleep/wake latency between dispatches.
  let gen = Atomics.load(ctrl, CTRL_GENERATION);
  if (gen === lastGen) {
    let spins = 0;
    while (spins < WORKER_SPIN_ITERS) {
      gen = Atomics.load(ctrl, CTRL_GENERATION);
      if (gen !== lastGen) break;
      spins = (spins + 1) | 0;
    }
  }

  // Still idle -> sleep until main thread wakes us.
  while (gen === lastGen) {
    Atomics.add(ctrl, CTRL_SLEEPING, 1);
    Atomics.wait(ctrl, CTRL_GENERATION, lastGen);
    Atomics.sub(ctrl, CTRL_SLEEPING, 1);
    gen = Atomics.load(ctrl, CTRL_GENERATION);
  }

  lastGen = gen;

  if (Atomics.load(ctrl, CTRL_QUIT) !== 0) {
    break;
  }

  const jobKind = ctrl[CTRL_JOB_KIND] | 0;
  const itemCount = ctrl[CTRL_ITEM_COUNT] | 0;
  const passFlags = ctrl[CTRL_PASS_FLAGS] | 0;
  const writeBufIdx = ctrl[CTRL_WRITE_BUF_IDX] | 0;

  if (jobKind === JOB_GEOM_BIN) {
    geomBinDrainJob(renderer, scene, threadIdx, itemCount, passFlags, ctrl, CTRL_NEXT_ITEM);
  } else if (jobKind === JOB_RASTER) {
    rasterDrainJob(renderer, scene, itemCount, passFlags, ctrl, CTRL_NEXT_ITEM);
  } else if (jobKind === JOB_FXAA) {
    const outFb = writeBufIdx === 0 ? shm.fb0 : shm.fb1;
    fxaaDrainJob(renderer, outFb, itemCount, passFlags, ctrl, CTRL_NEXT_ITEM);
  }

  Atomics.add(ctrl, CTRL_HELPERS_DONE, 1);
}
