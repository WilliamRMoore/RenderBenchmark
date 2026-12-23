// Linear/bump arena allocator over SharedArrayBuffer.
// Standardized on SharedArrayBuffer for both --threads 1 and --threads N
// so all downstream TypedArray views stay strictly monomorphic in V8.
//
// Used at startup to carve out Permanent, Target, Frame, and Scratch regions.
// Frame resets are O(1) cursor rewinds (zero allocations inside renderFrame).

import { RB_ALIGN_BYTES, alignUp } from "./protocol";

export interface Arena {
  buffer: SharedArrayBuffer;
  baseOffset: number;
  capacity: number;
  offset: number;
  peak: number;
}

export function createArena(
  buffer: SharedArrayBuffer,
  baseOffset: number,
  capacity: number,
): Arena {
  const alignedBase = alignUp(baseOffset, RB_ALIGN_BYTES);
  const adjustedCap = capacity - (alignedBase - baseOffset);
  if (adjustedCap < 0 || alignedBase + adjustedCap > buffer.byteLength) {
    throw new Error(
      `Arena out of bounds: base=${alignedBase}, cap=${adjustedCap}, bufLen=${buffer.byteLength}`,
    );
  }
  return {
    buffer,
    baseOffset: alignedBase,
    capacity: adjustedCap,
    offset: 0,
    peak: 0,
  };
}

export function arenaReset(arena: Arena): void {
  arena.offset = 0;
}

export function arenaMark(arena: Arena): number {
  return arena.offset;
}

export function arenaRewind(arena: Arena, mark: number): void {
  arena.offset = mark;
}

export function arenaAllocBytes(
  arena: Arena,
  size: number,
  align: number = RB_ALIGN_BYTES,
): number {
  const aligned = alignUp(arena.offset, align);
  const next = aligned + size;
  if (next > arena.capacity) {
    throw new Error(
      `Arena overflow: need=${next} bytes, capacity=${arena.capacity} bytes`,
    );
  }
  arena.offset = next;
  if (next > arena.peak) {
    arena.peak = next;
  }
  return arena.baseOffset + aligned;
}

export function arenaSubArena(
  parent: Arena,
  capacity: number,
  align: number = RB_ALIGN_BYTES,
): Arena {
  const byteOffset = arenaAllocBytes(parent, capacity, align);
  return {
    buffer: parent.buffer,
    baseOffset: byteOffset,
    capacity,
    offset: 0,
    peak: 0,
  };
}

export function arenaAllocFloat32(
  arena: Arena,
  count: number,
  align: number = RB_ALIGN_BYTES,
): Float32Array {
  const byteOffset = arenaAllocBytes(arena, count * 4, align);
  return new Float32Array(arena.buffer, byteOffset, count);
}

export function arenaAllocInt32(
  arena: Arena,
  count: number,
  align: number = RB_ALIGN_BYTES,
): Int32Array {
  const byteOffset = arenaAllocBytes(arena, count * 4, align);
  return new Int32Array(arena.buffer, byteOffset, count);
}

export function arenaAllocUint32(
  arena: Arena,
  count: number,
  align: number = RB_ALIGN_BYTES,
): Uint32Array {
  const byteOffset = arenaAllocBytes(arena, count * 4, align);
  return new Uint32Array(arena.buffer, byteOffset, count);
}

export function arenaAllocUint8(
  arena: Arena,
  count: number,
  align: number = RB_ALIGN_BYTES,
): Uint8Array {
  const byteOffset = arenaAllocBytes(arena, count, align);
  return new Uint8Array(arena.buffer, byteOffset, count);
}
