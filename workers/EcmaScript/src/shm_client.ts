// Shared-memory & synchronous control-pipe client for rb_host.
// Loads the tiny native/rb_shm.node addon to map POSIX shm as a zero-copy
// ArrayBuffer, then wraps fb0/fb1 as packed Uint32Array views (1 store/pixel).
//
// Preallocates cmdBuf (32B) and ackBuf (64B) so the IPC loop does zero
// allocations per frame.

import * as fs from "fs";
import * as path from "path";
import {
  CMD_OFF_FRAME_INDEX,
  CMD_OFF_TYPE,
  CMD_OFF_WRITE_BUF_IDX,
  RB_ACK_SIZE,
  RB_CMD_SIZE,
  RB_SHM_HEADER_SIZE,
  RB_SHM_MAGIC,
  RB_SHM_VERSION,
  SHM_OFF_CAM_POS,
  SHM_OFF_CAM_TARGET,
  SHM_OFF_CAM_UP,
  SHM_OFF_FB0_OFFSET,
  SHM_OFF_FB1_OFFSET,
  SHM_OFF_FOV_Y_RAD,
  SHM_OFF_HEIGHT,
  SHM_OFF_MAGIC,
  SHM_OFF_PASS_FLAGS,
  SHM_OFF_SIM_TIME_SEC,
  SHM_OFF_STRIDE,
  SHM_OFF_VERSION,
  SHM_OFF_WIDTH,
  SHM_OFF_WORKER_ARENA_PEAK_BYTES,
  SHM_OFF_WORKER_PID,
  SHM_OFF_WORKER_RENDER_NS,
  writeAck,
} from "./protocol";

interface NativeShmResult {
  buffer: ArrayBuffer;
  size: number;
  pid: number;
}

interface NativeShmAddon {
  openShm(name: string): NativeShmResult;
}

// eslint-disable-next-line @typescript-eslint/no-require-imports
const nativeShm = require(path.join(__dirname, "../native/rb_shm.node")) as NativeShmAddon;

export interface FrameParams {
  simTimeSec: number;
  fovYRad: number;
  camPosX: number;
  camPosY: number;
  camPosZ: number;
  camTargetX: number;
  camTargetY: number;
  camTargetZ: number;
  camUpX: number;
  camUpY: number;
  camUpZ: number;
  passFlags: number;
}

export interface ShmCmd {
  type: number;
  writeBufIdx: number;
  frameIndex: bigint;
}

export interface ShmClient {
  shmName: string;
  buffer: ArrayBuffer;
  header: DataView;
  fb0: Uint32Array;
  fb1: Uint32Array;
  width: number;
  height: number;
  stride: number;
  stridePixels: number;
  pid: number;
  cmdFd: number;
  ackFd: number;
  cmdBuf: Uint8Array;
  cmdView: DataView;
  ackBuf: Uint8Array;
  ackView: DataView;
}

export function openShmRegion(shmName: string): {
  buffer: ArrayBuffer;
  header: DataView;
  fb0: Uint32Array;
  fb1: Uint32Array;
  width: number;
  height: number;
  stride: number;
  stridePixels: number;
  pid: number;
} {
  const mapped = nativeShm.openShm(shmName);
  const { buffer, pid } = mapped;
  const header = new DataView(buffer, 0, RB_SHM_HEADER_SIZE);

  const magic = header.getUint32(SHM_OFF_MAGIC, true);
  const version = header.getUint32(SHM_OFF_VERSION, true);
  if (magic !== RB_SHM_MAGIC || version !== RB_SHM_VERSION) {
    throw new Error(
      `shm_client: invalid header (magic=0x${magic.toString(16)}, ver=${version})`,
    );
  }

  const width = header.getUint32(SHM_OFF_WIDTH, true);
  const height = header.getUint32(SHM_OFF_HEIGHT, true);
  const stride = header.getUint32(SHM_OFF_STRIDE, true);
  const stridePixels = stride >>> 2;
  const fb0Offset = Number(header.getBigUint64(SHM_OFF_FB0_OFFSET, true));
  const fb1Offset = Number(header.getBigUint64(SHM_OFF_FB1_OFFSET, true));
  const fbPixels = Math.imul(stridePixels, height);

  const fb0 = new Uint32Array(buffer, fb0Offset, fbPixels);
  const fb1 = new Uint32Array(buffer, fb1Offset, fbPixels);

  return { buffer, header, fb0, fb1, width, height, stride, stridePixels, pid };
}

export function createShmClient(
  shmName: string,
  cmdFd: number,
  ackFd: number,
): ShmClient {
  const region = openShmRegion(shmName);
  region.header.setUint32(SHM_OFF_WORKER_PID, region.pid >>> 0, true);

  const cmdRaw = new ArrayBuffer(RB_CMD_SIZE);
  const ackRaw = new ArrayBuffer(RB_ACK_SIZE);

  return {
    shmName,
    buffer: region.buffer,
    header: region.header,
    fb0: region.fb0,
    fb1: region.fb1,
    width: region.width,
    height: region.height,
    stride: region.stride,
    stridePixels: region.stridePixels,
    pid: region.pid,
    cmdFd,
    ackFd,
    cmdBuf: new Uint8Array(cmdRaw),
    cmdView: new DataView(cmdRaw),
    ackBuf: new Uint8Array(ackRaw),
    ackView: new DataView(ackRaw),
  };
}

export function readFrameParams(header: DataView, out: FrameParams): void {
  out.passFlags = header.getUint32(SHM_OFF_PASS_FLAGS, true);
  out.simTimeSec = header.getFloat32(SHM_OFF_SIM_TIME_SEC, true);
  out.fovYRad = header.getFloat32(SHM_OFF_FOV_Y_RAD, true);
  out.camPosX = header.getFloat32(SHM_OFF_CAM_POS + 0, true);
  out.camPosY = header.getFloat32(SHM_OFF_CAM_POS + 4, true);
  out.camPosZ = header.getFloat32(SHM_OFF_CAM_POS + 8, true);
  out.camTargetX = header.getFloat32(SHM_OFF_CAM_TARGET + 0, true);
  out.camTargetY = header.getFloat32(SHM_OFF_CAM_TARGET + 4, true);
  out.camTargetZ = header.getFloat32(SHM_OFF_CAM_TARGET + 8, true);
  out.camUpX = header.getFloat32(SHM_OFF_CAM_UP + 0, true);
  out.camUpY = header.getFloat32(SHM_OFF_CAM_UP + 4, true);
  out.camUpZ = header.getFloat32(SHM_OFF_CAM_UP + 8, true);
}

// Blocking exact-length read from cmdFd into preallocated cmdBuf.
// Returns false on EOF (host closed pipe).
export function readCmd(client: ShmClient, out: ShmCmd): boolean {
  let received = 0;
  while (received < RB_CMD_SIZE) {
    let n = 0;
    try {
      n = fs.readSync(client.cmdFd, client.cmdBuf, received, RB_CMD_SIZE - received, null);
    } catch (err: unknown) {
      const code = (err as NodeJS.ErrnoException).code;
      if (code === "EINTR" || code === "EAGAIN") {
        continue;
      }
      return false;
    }
    if (n <= 0) {
      return false;
    }
    received += n;
  }

  out.type = client.cmdView.getUint32(CMD_OFF_TYPE, true);
  out.writeBufIdx = client.cmdView.getUint32(CMD_OFF_WRITE_BUF_IDX, true);
  out.frameIndex = client.cmdView.getBigUint64(CMD_OFF_FRAME_INDEX, true);
  return true;
}

// Writes timing fields to SHM header and sends exact 64-byte RbAck over ackFd.
export function sendAck(
  client: ShmClient,
  type: number,
  writeBufIdx: number,
  frameIndex: bigint,
  totalNs: bigint,
  clearNs: bigint,
  geomNs: bigint,
  rasterNs: bigint,
  fxaaNs: bigint,
  arenaPeakBytes: bigint,
): void {
  client.header.setBigUint64(SHM_OFF_WORKER_RENDER_NS, totalNs, true);
  client.header.setBigUint64(SHM_OFF_WORKER_ARENA_PEAK_BYTES, arenaPeakBytes, true);

  writeAck(
    client.ackView,
    type,
    writeBufIdx,
    frameIndex,
    totalNs,
    clearNs,
    geomNs,
    rasterNs,
    fxaaNs,
    arenaPeakBytes,
  );

  let sent = 0;
  while (sent < RB_ACK_SIZE) {
    let n = 0;
    try {
      n = fs.writeSync(client.ackFd, client.ackBuf, sent, RB_ACK_SIZE - sent);
    } catch (err: unknown) {
      const code = (err as NodeJS.ErrnoException).code;
      if (code === "EINTR" || code === "EAGAIN") {
        continue;
      }
      throw err;
    }
    sent += n;
  }
}
