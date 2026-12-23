// RenderBenchmark ECMAScript (Node.js / V8) Worker Entry Point.
//
// Parses CLI flags matching rb_host, allocates a single SharedArrayBuffer
// holding ThreadPool control block + Scene blob + Renderer arenas/targets,
// spawns N-1 persistent worker_threads (0 when --threads 1), and runs the
// zero-allocation RENDER/QUIT IPC loop.

import * as fs from "fs";
import * as os from "os";
import { arenaAllocBytes, arenaAllocInt32, createArena } from "./arena";
import {
  RB_ACK_DONE,
  RB_ALIGN_BYTES,
  RB_CMD_QUIT,
  RB_CMD_RENDER,
  alignUp,
} from "./protocol";
import {
  RenderStats,
  createRenderer,
  estimateRendererBytes,
  renderFrame,
} from "./renderer";
import { attachScene } from "./scene";
import {
  FrameParams,
  ShmCmd,
  createShmClient,
  readCmd,
  readFrameParams,
  sendAck,
} from "./shm_client";
import {
  CTRL_TOTAL_INT32,
  createThreadPool,
  shutdownThreadPool,
  startThreadPool,
} from "./thread_pool";

function parseArgs(argv: string[]): {
  shmName: string;
  scenePath: string;
  cmdFd: number;
  ackFd: number;
  threads: number;
} {
  let shmName = "";
  let scenePath = "assets/test_scene.rbscene";
  let cmdFd = -1;
  let ackFd = -1;
  let threads = 1;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--shm" && i + 1 < argv.length) {
      shmName = argv[++i];
    } else if (arg === "--cmd-fd" && i + 1 < argv.length) {
      cmdFd = parseInt(argv[++i], 10);
    } else if (arg === "--ack-fd" && i + 1 < argv.length) {
      ackFd = parseInt(argv[++i], 10);
    } else if (arg === "--threads" && i + 1 < argv.length) {
      threads = parseInt(argv[++i], 10);
    } else if (arg === "--scene" && i + 1 < argv.length) {
      scenePath = argv[++i];
    }
  }

  return { shmName, scenePath, cmdFd, ackFd, threads };
}

function main(): number {
  const args = parseArgs(process.argv.slice(2));
  if (!args.shmName || args.cmdFd < 0 || args.ackFd < 0) {
    console.error("worker: missing --shm/--cmd-fd/--ack-fd");
    return 1;
  }

  const threads =
    args.threads === 0 ? Math.max(1, os.cpus().length) : Math.max(1, args.threads | 0);

  const client = createShmClient(args.shmName, args.cmdFd, args.ackFd);

  // Read scene binary once so we can size the single SharedArrayBuffer accurately.
  const sceneFileBuf = fs.readFileSync(args.scenePath);
  const sceneFileSize = sceneFileBuf.byteLength;
  if (sceneFileSize < 80) {
    console.error(`worker: scene file too small '${args.scenePath}'`);
    return 1;
  }

  // Probe scene counts using a temporary attach over a minimal SAB copy,
  // or compute upper bound from the file size + header.
  const tempSceneSab = new SharedArrayBuffer(alignUp(sceneFileSize, RB_ALIGN_BYTES));
  new Uint8Array(tempSceneSab, 0, sceneFileSize).set(sceneFileBuf);
  const probedScene = attachScene(tempSceneSab, 0, sceneFileSize);

  const ctrlBytes = alignUp(CTRL_TOTAL_INT32 * 4, RB_ALIGN_BYTES);
  const sceneBytes = alignUp(sceneFileSize, RB_ALIGN_BYTES);
  const rendererBytes = alignUp(
    estimateRendererBytes(probedScene, client.width, client.height, threads),
    RB_ALIGN_BYTES,
  );
  const totalSabBytes = ctrlBytes + sceneBytes + rendererBytes + 65536;

  // Single unified SharedArrayBuffer shared across main thread & all worker_threads.
  const sab = new SharedArrayBuffer(totalSabBytes);
  const masterArena = createArena(sab, 0, totalSabBytes);

  const ctrl = arenaAllocInt32(masterArena, CTRL_TOTAL_INT32, RB_ALIGN_BYTES);
  const sceneBlobOffset = arenaAllocBytes(masterArena, sceneFileSize, RB_ALIGN_BYTES);
  new Uint8Array(sab, sceneBlobOffset, sceneFileSize).set(sceneFileBuf);
  const scene = attachScene(sab, sceneBlobOffset, sceneFileSize);

  console.log(
    `Loaded '${args.scenePath}': ${scene.meshCount} meshes, ${(scene.totalIndexCount / 3) | 0} tris, ` +
      `${scene.materialCount} mats, ${scene.textureCount} tex, ${scene.lightCount} lights ` +
      `(${(sceneFileSize / (1024 * 1024)).toFixed(2)} MB)`,
  );

  const renderer = createRenderer(
    masterArena,
    scene,
    client.width,
    client.height,
    client.stridePixels,
    threads,
  );

  const pool = createThreadPool(threads, ctrl);
  startThreadPool(pool, {
    sab,
    ctrlOffset: ctrl.byteOffset,
    shmName: args.shmName,
    sceneBlobOffset,
    sceneFileSize,
    rendererLayoutOffset: renderer.layoutOffset,
    threadCount: threads,
  });

  console.log(
    `ECMAScript worker ready: ${client.width}x${client.height}, threads=${pool.threadCount}, ` +
      `pid=${client.pid}, SAB=${(totalSabBytes / (1024 * 1024)).toFixed(2)} MB`,
  );

  // Reusable per-frame structs (zero allocations inside IPC loop).
  const cmd: ShmCmd = { type: 0, writeBufIdx: 0, frameIndex: 0n };
  const params: FrameParams = {
    simTimeSec: 0.0,
    fovYRad: 0.0,
    camPosX: 0.0,
    camPosY: 0.0,
    camPosZ: 0.0,
    camTargetX: 0.0,
    camTargetY: 0.0,
    camTargetZ: 0.0,
    camUpX: 0.0,
    camUpY: 1.0,
    camUpZ: 0.0,
    passFlags: 0,
  };
  const stats: RenderStats = {
    clearNs: 0n,
    geomNs: 0n,
    rasterNs: 0n,
    fxaaNs: 0n,
    totalNs: 0n,
    arenaPeakBytes: 0n,
    trisSubmitted: 0,
    trisSurviving: 0,
  };

  while (readCmd(client, cmd)) {
    if (cmd.type === RB_CMD_QUIT) {
      break;
    }
    if (cmd.type !== RB_CMD_RENDER) {
      continue;
    }

    readFrameParams(client.header, params);
    const outFb = cmd.writeBufIdx === 0 ? client.fb0 : client.fb1;

    renderFrame(renderer, scene, params, pool, outFb, cmd.writeBufIdx, stats);

    sendAck(
      client,
      RB_ACK_DONE,
      cmd.writeBufIdx,
      cmd.frameIndex,
      stats.totalNs,
      stats.clearNs,
      stats.geomNs,
      stats.rasterNs,
      stats.fxaaNs,
      stats.arenaPeakBytes,
    );
  }

  shutdownThreadPool(pool);
  return 0;
}

process.exit(main());
