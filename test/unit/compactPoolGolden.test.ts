// The compact paged path's CPU side, TypeScript against Rust (thread DG):
// CompactBandStreamer over a CompactPagePool (a fake GPUDevice that keeps
// what is written) on small fixtures, with every page resident, and its
// traversal through a worker-like LodCall (src/worker.ts's arguments: the
// frustum, the stack). What it writes and draws goes to
// test/fixtures/athc/compact_pool.golden.json:
//   - the pool's tables blob (FNV-1a 64 of its bytes) and layout;
//   - each landed page's slot bytes (FNV-1a 64) and its slot;
//   - the last traversal's arguments and the draw list.
// spark-lib's tests/compact_pool.rs builds the same with
// spark_lib::compact_pool and compares, so the two cannot drift. This test
// checks the TypeScript against the file; UPDATE_GOLDEN=1 rewrites it (then
// npx biome format --write test/fixtures/athc/compact_pool.golden.json).

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";
import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { AthcV3Layout } from "../../src/athc";
import {
  CompactBandStreamer,
  CompactPagePool,
  type CompactPiece,
  type LodCall,
  parseCompactAsset,
} from "../../src/webgpu/athenea/compactPages";
import { makeLodCall } from "./compactLod";

/**
 * A compact .athc v3's refractive index (its constants: "CNST" at header
 * byte 208 when the section table starts at 224 or later; rust athc_v3.rs
 * v3_constants), or 0.
 */
function compactIorOf(prefix: Uint8Array | null | undefined): number {
  if (!prefix || prefix.byteLength < 224) return 0;
  const v = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength);
  if (v.getUint32(0, true) !== 0x33485441) return 0; // "ATH3"
  const table = Number(v.getBigUint64(112, true));
  if (table < 224 || v.getUint32(208, true) !== 0x54534e43) return 0; // "CNST"
  const ior = v.getFloat32(212, true);
  return Number.isFinite(ior) && ior > 0 ? ior : 0;
}

vi.mock("spark-rs", async () => {
  const { readFileSync } = await import("node:fs");
  const actual = await vi.importActual<Record<string, unknown>>("spark-rs");
  (actual.initSync as (o: { module: Buffer }) => void)({
    module: readFileSync(
      new URL("../../rust/spark-rs/pkg/spark_rs_bg.wasm", import.meta.url),
    ),
  });
  return { ...actual, default: async () => ({}) };
});

// biome-ignore lint/suspicious/noExplicitAny: the WASM bindings
const wasm = (await import("spark-rs")) as unknown as Record<string, any>;

const DIR = fileURLToPath(new URL("../fixtures/athc/", import.meta.url));
const GOLDEN = `${DIR}compact_pool.golden.json`;

const g = globalThis as { GPUBufferUsage?: Record<string, number> };
g.GPUBufferUsage ??= { STORAGE: 0x80, COPY_DST: 0x8, COPY_SRC: 0x4 };

function fnv(bytes: Uint8Array) {
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < bytes.length; i++) {
    h ^= BigInt(bytes[i]);
    h = (h * 0x100000001b3n) & 0xffffffffffffffffn;
  }
  return h.toString(16).padStart(16, "0");
}

/** A GPUDevice that keeps the pool's writes (offset, bytes). */
function fakeDevice() {
  const writes: { offset: number; bytes: Uint8Array }[] = [];
  const device = {
    createBuffer: ({ size }: { size: number }) => ({ size, destroy() {} }),
    queue: {
      writeBuffer(_b: unknown, offset: number, data: ArrayBufferView) {
        writes.push({
          offset,
          bytes: new Uint8Array(
            data.buffer.slice(
              data.byteOffset,
              data.byteOffset + data.byteLength,
            ),
          ),
        });
      },
    },
  };
  return { device: device as unknown as GPUDevice, writes };
}

/** src/worker.ts's traverseLodTrees (every argument), the rest in-process. */
function workerLike(rec: { last?: Record<string, unknown> }): LodCall {
  const base = makeLodCall(wasm);
  return async (name, a) => {
    if (name !== "traverseLodTrees") return base(name, a);
    rec.last = JSON.parse(JSON.stringify(a));
    type I = {
      lodId: number;
      rootPage?: number;
      viewToObjectCols: number[];
      lodScale: number;
      behindFoveate: number;
      coneFov0: number;
      coneFov: number;
      coneFoveate: number;
      frustum?: number[];
    };
    const inst = Object.entries(a.instances as Record<string, I>);
    const f = (k: (i: I) => number) =>
      new Float32Array(inst.map(([, i]) => k(i)));
    const frustums = inst.some(([, i]) => i.frustum)
      ? new Float32Array(inst.flatMap(([, i]) => i.frustum ?? [0, 0, 1]))
      : undefined;
    const r = wasm.traverse_lod_trees(
      a.maxSplats,
      a.pixelScaleLimit,
      undefined,
      new Uint32Array(inst.map(([, i]) => i.lodId)),
      new Uint32Array(inst.map(([, i]) => i.rootPage ?? 0xffffffff)),
      new Float32Array(inst.flatMap(([, i]) => i.viewToObjectCols)),
      f((i) => i.lodScale),
      f((i) => i.behindFoveate),
      f((i) => i.coneFoveate),
      f((i) => i.coneFov0),
      f((i) => i.coneFov),
      a.errorLimit,
      a.backCullMin,
      a.occlusionCull,
      undefined,
      a.neighbours,
      a.unordered,
      a.stream,
      frustums,
    );
    const keyIndices: Record<string, unknown> = {};
    inst.forEach(([key], k) => {
      keyIndices[key] = r.instanceIndices[k];
    });
    return {
      keyIndices,
      chunks: r.chunks,
      culledCount: r.culledCount,
      occludedCount: r.occludedCount,
    };
  };
}

function pieceOf(file: string, name: string): CompactPiece {
  const bytes = new Uint8Array(readFileSync(DIR + file));
  const prefix = bytes.slice(0, wasm.athc_prefix_bytes(bytes.slice(0, 256)));
  return {
    name,
    layout: wasm.athc_layout(prefix, bytes.length) as AthcV3Layout,
    prefix,
    read: async (offset, n) => bytes.slice(offset, offset + n),
  };
}

interface Case {
  name: string;
  files: string[];
  asset?: string;
  slotNodes: number;
  tau: number;
  occlusion?: boolean;
  quant: number[];
  camera: {
    fov: number;
    width: number;
    height: number;
    position: number[];
    target: number[];
  };
}

const CASES: Case[] = [
  {
    name: "own tables",
    files: ["compact_pages.athc"],
    slotNodes: 3072,
    tau: 0.5,
    // Every case sets it: the WASM's quantization is global (one module).
    quant: [0, 0, 0, 0, 0],
    camera: {
      fov: 50,
      width: 320,
      height: 200,
      position: [9, -6, 1.5],
      target: [14, 0, 0],
    },
  },
  {
    name: "runs, small slots, packed records",
    files: ["compact_pages.runs.athc"],
    slotNodes: 512,
    tau: 1,
    quant: [9, 8, 7, 6, 5],
    camera: {
      fov: 40,
      width: 393,
      height: 852,
      position: [3, -4, 0.8],
      target: [10, 0, 0],
    },
  },
  {
    name: "an asset's pieces",
    files: ["compact_asset_piece.athc", "compact_asset_piece.athc"],
    asset: "compact_asset.cmpa",
    slotNodes: 3072,
    tau: 0.25,
    occlusion: true,
    quant: [0, 0, 0, 0, 0],
    camera: {
      fov: 50,
      width: 640,
      height: 360,
      position: [20, -9, 2],
      target: [18, 0, 0],
    },
  },
  {
    name: "two pieces of their own",
    files: ["compact_pages.athc", "compact_pages.runs.athc"],
    slotNodes: 3072,
    tau: 2,
    quant: [10, 8, 7, 6, 5],
    camera: {
      fov: 30,
      width: 800,
      height: 600,
      position: [-3, -2, 1],
      target: [8, 0, 0],
    },
  },
  {
    name: "an asset's pieces from behind and below",
    files: ["compact_asset_piece.athc", "compact_asset_piece.athc"],
    asset: "compact_asset.cmpa",
    slotNodes: 3072,
    tau: 0.5,
    occlusion: true,
    quant: [9, 8, 7, 6, 5],
    camera: {
      fov: 60,
      width: 393,
      height: 852,
      position: [16, 3, -1.2],
      target: [12, 0, 0],
    },
  },
  {
    name: "constants (CNST, ior 1.5)",
    files: ["compact_pages.ior.athc"],
    slotNodes: 3072,
    tau: 0.5,
    quant: [0, 0, 0, 0, 0],
    camera: {
      fov: 50,
      width: 320,
      height: 200,
      position: [9, -6, 1.5],
      target: [14, 0, 0],
    },
  },
];

async function run(c: Case) {
  const pieces = c.files.map((f, k) => pieceOf(f, `piece${k}`));
  const asset = c.asset
    ? parseCompactAsset(new Uint8Array(readFileSync(DIR + c.asset)))
    : undefined;
  const pages = pieces.reduce((n, p) => n + (p.layout.pages?.length ?? 0), 0);
  const { device, writes } = fakeDevice();
  const rec: { last?: Record<string, unknown> } = {};
  const s = new CompactBandStreamer(device, pieces, {
    slots: pages,
    slotNodes: c.slotNodes,
    tau: c.tau,
    occlusion: c.occlusion,
    quant: c.quant,
    asset,
    gunzip: async (b) => new Uint8Array(gunzipSync(b)),
    lod: workerLike(rec),
  });
  await s.init();
  const k = c.camera;
  const cam = new THREE.PerspectiveCamera(k.fov, k.width / k.height, 0.05, 100);
  cam.up.set(0, 0, 1);
  cam.position.fromArray(k.position);
  cam.lookAt(new THREE.Vector3().fromArray(k.target));
  cam.updateProjectionMatrix();
  cam.updateMatrixWorld();
  await s.update(cam, k.height);
  await s.loadAll();
  await s.update(cam, k.height);
  await s.update(cam, k.height);
  const pool = s.pool as CompactPagePool;
  expect(pool).toBeInstanceOf(CompactPagePool);
  expect(s.stats.residentPages).toBe(pages);
  const tables = writes.find((w) => w.offset === 0);
  const slotWrites = writes
    .filter((w) => w.offset >= pool.slotsBase * 4)
    .map((w) => ({
      slot: (w.offset / 4 - pool.slotsBase) / pool.slotWords,
      bytes: w.bytes.length,
      fnv: fnv(w.bytes),
    }));
  const layoutWords = (
    pool.cloud.layout as unknown as { words: Record<string, number> }
  ).words;
  return {
    name: c.name,
    files: c.files,
    // Each file's refractive index as the site's player reads it (0: none).
    ior: pieces.map((p) => compactIorOf(p.prefix)),
    asset: c.asset ?? null,
    slots: pages,
    slotNodes: c.slotNodes,
    tau: s.tau,
    occlusion: c.occlusion ?? false,
    quant: c.quant,
    camera: { ...k, aspect: cam.aspect },
    tables: {
      bytes: tables?.bytes.length,
      fnv: tables ? fnv(tables.bytes) : "",
    },
    tableWords: pool.tableWords,
    slotWords: pool.slotWords,
    slotsBase: pool.slotsBase,
    pieceBase: pool.pieceBase,
    layout: {
      words: layoutWords,
      clusters: pool.cloud.layout.clusters,
      materials: pool.cloud.layout.materials,
      codebookEntries: pool.cloud.layout.codebookEntries,
    },
    pages: s.pieces.flatMap((p) =>
      [...p.slotOf.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([page, slot]) => ({ piece: p.index, page, slot })),
    ),
    slotWrites,
    traversal: rec.last,
    drawList: [...s.drawList],
    wanted: (s as unknown as { wanted: Map<number, Set<number>> | null }).wanted
      ? s.pieces.map((p) => [
          ...((s as unknown as { wanted: Map<number, Set<number>> }).wanted.get(
            p.lodId,
          ) ?? []),
        ])
      : null,
  };
}

describe("the compact pool's CPU side (the Rust port's golden)", () => {
  it("writes and draws what the golden holds", async () => {
    const got = [];
    for (const c of CASES) got.push(await run(c));
    for (const r of got) {
      expect(r.drawList.length).toBeGreaterThan(0);
      expect(r.slotWrites.length).toBe(r.slots);
    }
    const json = `${JSON.stringify({ cases: got }, null, 1)}\n`;
    if (process.env.UPDATE_GOLDEN === "1") {
      writeFileSync(GOLDEN, json);
    }
    expect(JSON.parse(json)).toEqual(JSON.parse(readFileSync(GOLDEN, "utf8")));
  });
});
