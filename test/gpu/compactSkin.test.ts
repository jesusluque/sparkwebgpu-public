// Skinning and the zonal transfer in the compact relit path (thread DD):
// a synthetic skinned cloud (three joints bending a bar of discs, athenea's
// zonal lobes and 64 shadow bits a splat) encoded compact (encodeCompact
// with transferZonal and skin), posed by CompactRelitPath.setSkin, against
// today's skinned relit path (atheneaSkinPlugin, jacobian off, then
// atheneaRelightPlugin) on the values the compact cloud holds (its
// quantization put back): per-splat colours and float images at three
// poses, and the bind pose (setSkin(null)) against the bind pose.
//
// COMPACT_SPARROW=<a skinned zonal .athc> (the published sparrow) runs the
// same on its leaves, posed at its own clip's samples.

import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { AthcSkeleton } from "../../src/athc";
import { encodeExtSplat } from "../../src/utils";
import { GpuSplatSource } from "../../src/webgpu/GpuSplatSource";
import { WgpuSplatRenderer } from "../../src/webgpu/WgpuSplatRenderer";
import {
  type CompactCloud,
  CompactRelitPath,
  compactSkinRows,
  compactToSource,
  decodeSkin,
  decodeZonal,
  encodeCompact,
  packNormal16,
} from "../../src/webgpu/athenea/compact";
import { atheneaRelightPlugin } from "../../src/webgpu/athenea/relightPlugin";
import {
  atheneaSkinPlugin,
  atheneaSkinPose,
} from "../../src/webgpu/athenea/skinPlugin";
import {
  AttribPool,
  type AttributeSpec,
  attribWords,
} from "../../src/webgpu/attributes/schema";
import { createReadback, readAndDestroy } from "../../src/webgpu/gpuBuffers";
import { PluginHost } from "../../src/webgpu/plugins";
import { compare, readImage } from "./compactHarness";
import { wideDevice } from "./device";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

const toHalfBits = (v: number) => THREE.DataUtils.toHalfFloat(v);

interface Cloud {
  count: number;
  ext0: Uint32Array;
  ext1: Uint32Array;
  normalOct: Uint32Array;
  pbr: Uint32Array;
  lobes: Uint32Array;
  shadowBits: Uint32Array; // 2 words a splat
  transferZonal: Uint32Array; // 5 words a splat
  skin: Uint32Array; // 7 words a splat: 4 influences, 3 gradient words
}

/** A bar of discs along x, carried by three joints (blended across 0 and 0.25). */
function syntheticCloud(N: number): Cloud {
  const r = rng(7);
  const c: Cloud = {
    count: N,
    ext0: new Uint32Array(4 * N),
    ext1: new Uint32Array(4 * N),
    normalOct: new Uint32Array(N),
    pbr: new Uint32Array(N),
    lobes: new Uint32Array(3 * N),
    shadowBits: new Uint32Array(2 * N),
    transferZonal: new Uint32Array(5 * N),
    skin: new Uint32Array(7 * N),
  };
  const masks = [
    [0xffffffff, 0xffffffff],
    [0x0f0f0f0f, 0xffff0000],
    [0xffffff00, 0x00ffffff],
  ];
  for (let i = 0; i < N; i++) {
    const x = -0.5 + r();
    const phi = 2 * Math.PI * r();
    const n = new THREE.Vector3(0, Math.cos(phi), Math.sin(phi));
    const p = [x, 0.08 * n.y, 0.08 * n.z];
    const q = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 0, 1),
      n,
    );
    encodeExtSplat(
      [c.ext0, c.ext1],
      i,
      p[0],
      p[1],
      p[2],
      0.01 + 0.01 * r(),
      0.006 + 0.006 * r(),
      0.001,
      q.x,
      q.y,
      q.z,
      q.w,
      i % 5 === 0 ? 0.3 : 0.9,
      0.2 + 0.6 * r(),
      0.2 + 0.6 * r(),
      0.2 + 0.6 * r(),
    );
    c.normalOct[i] = packNormal16([n.x, n.y, n.z]);
    c.pbr[i] = i % 3 === 0 ? 0 | (90 << 8) : 0 | (200 << 8);
    c.lobes.set([0xffffffff, 0x40200000, 0], 3 * i);
    const m = masks[i % masks.length];
    c.shadowBits[2 * i] = m[0];
    c.shadowBits[2 * i + 1] = m[1];
    // Two lobes: square coordinates and z0 >= 0, z1, z2.
    const z = [
      r(),
      r(),
      0.05 + 0.25 * r(),
      0.2 * (r() - 0.5),
      0.1 * (r() - 0.5),
      r(),
      r(),
      0.1 * r(),
      0.1 * (r() - 0.5),
      0.05 * (r() - 0.5),
    ];
    for (let w = 0; w < 5; w++)
      c.transferZonal[5 * i + w] =
        toHalfBits(z[2 * w]) | (toHalfBits(z[2 * w + 1]) << 16);
    // Joint 0 left of 0, 1 between, 2 past 0.25, blended over 0.1 at each.
    const t1 = Math.min(Math.max((x + 0.05) / 0.1, 0), 1);
    const t2 = Math.min(Math.max((x - 0.2) / 0.1, 0), 1);
    const w0 = 1 - t1;
    const w2 = t1 * t2;
    const w1 = t1 * (1 - t2);
    const pairs: [number, number][] = [
      [0, w0],
      [1, w1],
      [2, w2],
    ].filter((p) => p[1] > 0) as [number, number][];
    pairs.forEach(([j, w], k) => {
      c.skin[7 * i + k] = (j | (Math.round(w * 65535) << 16)) >>> 0;
    });
    // The weights' gradients where they blend (d w / d u, d w / d v).
    if (pairs.length > 1)
      for (let k = 0; k < 2; k++)
        c.skin[7 * i + 4 + k] =
          toHalfBits(20 * (r() - 0.5)) | (toHalfBits(10 * (r() - 0.5)) << 16);
  }
  return c;
}

/** Three joints: 0 still, 1 turning about +y at the origin, 2 about +y at x 0.25 and lifting. */
function syntheticSkeleton(): AthcSkeleton {
  const times = [0, 1, 2, 3];
  const xforms: number[] = [];
  for (const t of times) {
    const m1 = new THREE.Matrix4().makeRotationY(0.35 * t);
    const m2 = new THREE.Matrix4()
      .makeTranslation(0, 0.05 * t, 0)
      .multiply(m1)
      .multiply(new THREE.Matrix4().makeTranslation(0.25, 0, 0))
      .multiply(new THREE.Matrix4().makeRotationZ(0.4 * t))
      .multiply(new THREE.Matrix4().makeTranslation(-0.25, 0, 0));
    // THREE's column-major elements are USD's rows (p' = p M).
    for (const m of [new THREE.Matrix4(), m1, m2]) xforms.push(...m.elements);
  }
  return {
    influences: 4,
    gradientWords: 0,
    joints: ["root", "mid", "tip"],
    skeleton: "/Synthetic",
    geomBind: new THREE.Matrix4().elements,
    clips: [
      {
        name: "bend",
        timeCodesPerSecond: 1,
        times,
        xforms: new Float32Array(xforms),
      },
    ],
  } as unknown as AthcSkeleton;
}

function sky() {
  const W = 64;
  const H = 32;
  const data = new Float32Array(W * H * 4);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const k = 4 * (y * W + x);
      const up = 1 - y / H;
      data[k] = 0.3 + up;
      data[k + 1] = 0.4 + 0.8 * up;
      data[k + 2] = 0.6 + 0.5 * up;
      data[k + 3] = 1;
      if (Math.abs(x - 20) < 2 && Math.abs(y - 8) < 2) data.fill(200, k, k + 3);
    }
  return { width: W, height: H, data };
}

const SPEC = (
  name: string,
  format: string,
  components: number,
  packed = false,
): AttributeSpec =>
  ({ name, format, components, lodMerge: "first", packed }) as AttributeSpec;

/** The compact cloud's own values, for today's path: geometry, lobes, bits, skin. */
function sourceOf(cloud: CompactCloud) {
  const n = cloud.layout.count;
  const geo = compactToSource(cloud, new Uint32Array(7 * n));
  const { data, layout } = cloud;
  const W = layout.words;
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const transfer = new Uint32Array(5 * n);
  const skin = new Uint32Array(4 * n);
  const gradients = new Uint32Array(3 * n);
  const shadow = new Uint32Array(2 * n);
  const scale = layout.zonal as [number, number, number];
  for (let i = 0; i < n; i++) {
    const v = decodeZonal(
      [0, 1, 2].map((b) => data[W.weights + b * W.weightsStride + i]),
      scale,
    );
    for (let w = 0; w < 5; w++)
      transfer[5 * i + w] =
        toHalfBits(v[2 * w]) | (toHalfBits(v[2 * w + 1]) << 16);
    if (layout.skinned) {
      const d = decodeSkin(data.subarray(W.skin + 4 * i, W.skin + 4 * i + 4));
      skin.set(d.influences, 4 * i);
      gradients.set(d.gradients, 3 * i);
    }
    shadow[2 * i] = geo.shadowBits[8 * i];
    shadow[2 * i + 1] = geo.shadowBits[8 * i + 1];
  }
  void bytes;
  return { ...geo, transfer, skin, gradients, shadow };
}

function poolOf(s: ReturnType<typeof sourceOf>, n: number) {
  const pool = new AttribPool(n);
  pool.setColumn({ spec: SPEC("normalOct", "u32", 1), words: s.normalOct });
  pool.setColumn({ spec: SPEC("pbr", "u32", 1), words: s.pbr });
  pool.setColumn({ spec: SPEC("lobes", "u32", 3), words: s.lobes });
  pool.setColumn({ spec: SPEC("shadowBits", "u32", 2), words: s.shadow });
  pool.setColumn({
    spec: SPEC("transfer", "f16", 10, true),
    words: s.transfer,
  });
  pool.setColumn({ spec: SPEC("skinInfluences", "u32", 4), words: s.skin });
  pool.setColumn({ spec: SPEC("skinGradients", "u32", 3), words: s.gradients });
  return pool;
}

function makeCamera(
  W: number,
  H: number,
  target: THREE.Vector3,
  eye: THREE.Vector3,
) {
  const camera = new THREE.PerspectiveCamera(40, W / H, 0.01, 100);
  camera.coordinateSystem = THREE.WebGPUCoordinateSystem;
  camera.up.set(0, 0, 1);
  camera.position.copy(eye);
  camera.lookAt(target);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  return camera;
}

function texture(d: GPUDevice, W: number, H: number) {
  return d.createTexture({
    size: [W, H],
    format: "rgba16float",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
}

function clear(d: GPUDevice, tex: GPUTexture) {
  const enc = d.createCommandEncoder();
  enc
    .beginRenderPass({
      colorAttachments: [
        {
          view: tex.createView(),
          loadOp: "clear",
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          storeOp: "store",
        },
      ],
    })
    .end();
  d.queue.submit([enc.finish()]);
}

/**
 * Today's path and the compact one at `times` (null: the bind pose) on the
 * same cloud: per-splat colour relMSE and image relMSE at each.
 */
async function both(
  d: GPUDevice,
  cloud: CompactCloud,
  source: ReturnType<typeof sourceOf>,
  pool: AttribPool,
  skeleton: AthcSkeleton,
  times: (number | null)[],
  camera: THREE.PerspectiveCamera,
  W: number,
  H: number,
  skyImage: ReturnType<typeof sky>,
) {
  const n = cloud.layout.count;
  // Today's.
  const color = texture(d, W, H);
  const tgt = {
    texture: { colorSpace: THREE.LinearSRGBColorSpace },
    samples: 0,
    width: W,
    height: H,
  } as unknown as THREE.RenderTarget;
  const fakeRenderer = {
    backend: {
      isWebGPUBackend: true,
      device: d,
      context: {} as GPUCanvasContext,
      get: (r: object) => (r === tgt.texture ? { texture: color } : undefined),
    },
  };
  const src = GpuSplatSource.fromExt(d, source.ext0, source.ext1, n);
  src.attribs = pool;
  const splats = new WgpuSplatRenderer(fakeRenderer as never, {
    depthTest: false,
    alwaysGenerate: true,
  });
  const host = new PluginHost({ capabilities: splats.capabilities, tier: 2 });
  const relight = atheneaRelightPlugin({ hdri: skyImage });
  const skin = atheneaSkinPlugin({
    skeleton,
    playing: false,
    time: 0,
    // COMPACT_JACOBIAN=0: the blend of the joints' linear parts alone
    // (what the compact path draws without gradients) -- how far that moves.
    jacobian: process.env.COMPACT_JACOBIAN !== "0",
  });
  host.register(skin).register(relight).attach(splats);
  const mesh = splats.add(src);
  await host.ready();
  // The compact one.
  const ctex = texture(d, W, H);
  const path = new CompactRelitPath(d, { hdri: skyImage, stableOrder: true });
  path.setCloud(cloud);
  const rows: Record<string, unknown>[] = [];
  let bindImage: Float32Array | null = null;
  for (const t of times) {
    skin.set(t === null ? { bindPose: true } : { bindPose: false, time: t });
    for (let k = 0; k < 3; k++) {
      splats.render(camera, tgt);
      await d.queue.onSubmittedWorkDone();
    }
    const relit = relight.relitBufferOf(mesh) as GPUBuffer;
    const staging = createReadback(d, relit.size, "relit");
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(relit, 0, staging, 0, relit.size);
    d.queue.submit([enc.finish()]);
    const all = new Float32Array(await readAndDestroy(staging));
    const stride = 4 * relight.relitStrideOf(mesh);
    const refColours = new Float32Array(4 * n);
    for (let i = 0; i < n; i++)
      for (let c = 0; c < 4; c++) refColours[4 * i + c] = all[i * stride + c];
    clear(d, color);
    splats.render(camera, tgt);
    await d.queue.onSubmittedWorkDone();
    const refImage = await readImage(d, color);

    path.setSkin(
      t === null
        ? null
        : compactSkinRows(
            atheneaSkinPose(skeleton, 0, t),
            skeleton.geomBind as unknown as number[],
          ),
    );
    for (let k = 0; k < 2; k++) {
      const e = d.createCommandEncoder();
      path.render(e, camera, ctex.createView(), "rgba16float", W, H, {
        clear: { r: 0, g: 0, b: 0, a: 0 },
      });
      path.registry.submit(e.finish());
      await d.queue.onSubmittedWorkDone();
    }
    const got = await path.colours(camera, W, H);
    const image = await readImage(d, ctex);
    const colours = compare(got.colours as Float32Array, refColours);
    const img = compare(image, refImage);
    if (t === null) bindImage = refImage;
    // A control: the posed image against today's bind pose.
    const againstBind =
      bindImage && t !== null ? compare(image, bindImage) : null;
    rows.push({ t, colours, image: img, againstBind });
  }
  host.detach();
  splats.dispose();
  src.dispose?.();
  path.dispose();
  color.destroy();
  ctex.destroy();
  return rows;
}

describe.skipIf(!wideDevice)("the compact path, skinned and zonal", () => {
  const d = wideDevice as GPUDevice;
  it("poses and relights as today's skinned path", async () => {
    const N = 20000;
    const c = syntheticCloud(N);
    const skeleton = syntheticSkeleton();
    const cloud = encodeCompact({
      count: N,
      ext0: c.ext0,
      ext1: c.ext1,
      normalOct: c.normalOct,
      pbr: c.pbr,
      lobes: c.lobes,
      shadowBits: c.shadowBits,
      q8: new Uint32Array(0),
      basis: new Float32Array(0),
      clusters: 0,
      transferZonal: c.transferZonal,
      skin: c.skin,
      skinStride: 7,
    });
    expect(cloud.layout.zonal).not.toBeNull();
    expect(cloud.layout.skinned).toBe(true);
    const source = sourceOf(cloud);
    const pool = poolOf(source, N);
    const W = 320;
    const H = 240;
    const camera = makeCamera(
      W,
      H,
      new THREE.Vector3(0.05, 0, 0.05),
      new THREE.Vector3(0.3, -1.1, 0.5),
    );
    const rows = await both(
      d,
      cloud,
      source,
      pool,
      skeleton,
      [null, 0, 1.5, 3],
      camera,
      W,
      H,
      sky(),
    );
    process.stderr.write(`COMPACT_SKIN ${JSON.stringify(rows)}\n`);
    for (const r of rows as {
      colours: { relMSE: number };
      image: { relMSE: number };
    }[]) {
      // Today's path packs the posed frame into ext again (the quaternion's
      // 10/10/12 bits, ln scales in halves) and the turned normal in 16 + 16
      // bits; the compact path keeps them in floats.
      expect(r.colours.relMSE).toBeLessThan(5e-4);
      expect(r.image.relMSE).toBeLessThan(1e-3);
    }
  }, 300_000);
});

const SPARROW = process.env.COMPACT_SPARROW;

describe.skipIf(!wideDevice || !SPARROW || !existsSync(SPARROW ?? ""))(
  "the compact path on a skinned zonal .athc (COMPACT_SPARROW)",
  () => {
    const d = wideDevice as GPUDevice;
    it("poses and relights its leaves as today's skinned path", async () => {
      const wasm = await vi.importActual<typeof import("spark-rs")>("spark-rs");
      wasm.initSync({
        module: readFileSync(
          new URL("../../rust/spark-rs/pkg/spark_rs_bg.wasm", import.meta.url),
        ),
      });
      const bytes = new Uint8Array(readFileSync(SPARROW as string));
      const count = new DataView(bytes.buffer, bytes.byteOffset).getUint32(
        12,
        true,
      );
      const decoder = wasm.decode_to_extsplats(undefined, "sparrow.athc");
      decoder.push(bytes);
      const dec = decoder.finish() as {
        numSplats: number;
        ext0: Uint32Array;
        ext1: Uint32Array;
        attribSpecs: {
          name: string;
          format: string;
          components: number;
          packed?: boolean;
        }[];
        attribColumns: (Float64Array | Uint32Array)[];
      };
      const skeleton = wasm.athc_skeleton(bytes) as AthcSkeleton;
      const first = dec.numSplats - count;
      const col = (name: string) => {
        const k = dec.attribSpecs.findIndex((s) => s.name === name);
        if (k < 0) throw new Error(`no ${name}`);
        const s = dec.attribSpecs[k];
        const per = s.packed ? attribWords(s as never) : s.components;
        return Uint32Array.from(
          dec.attribColumns[k].subarray(first * per, (first + count) * per),
        );
      };
      const pbr = col("pbr");
      const c = {
        count,
        ext0: dec.ext0.slice(first * 4, (first + count) * 4),
        ext1: dec.ext1.slice(first * 4, (first + count) * 4),
        normalOct: col("normalOct"),
        pbr,
        lobes: (() => {
          const l = new Uint32Array(3 * count);
          for (let i = 0; i < count; i++)
            l.set([0xffffffff, 0x40200000, 0], 3 * i);
          return l;
        })(),
        shadowBits: col("shadowBits"),
        transferZonal: col("transfer"),
        skin: (() => {
          const inf = col("skinInfluences");
          const gr = (() => {
            try {
              return col("skinGradients");
            } catch {
              return new Uint32Array(3 * count);
            }
          })();
          const out = new Uint32Array(7 * count);
          for (let i = 0; i < count; i++) {
            out.set(inf.subarray(4 * i, 4 * i + 4), 7 * i);
            out.set(gr.subarray(3 * i, 3 * i + 3), 7 * i + 4);
          }
          return out;
        })(),
      };
      const cloud = encodeCompact({
        ...c,
        q8: new Uint32Array(0),
        basis: new Float32Array(0),
        clusters: 0,
        skinStride: 7,
      });
      const source = sourceOf(cloud);
      const pool = poolOf(source, count);
      const W = 640;
      const H = 480;
      const camera = makeCamera(
        W,
        H,
        new THREE.Vector3(0, 0.02, 0.03),
        new THREE.Vector3(0.38, -0.48, 0.2),
      );
      const clip = skeleton.clips[0];
      const ts = [
        null,
        clip.times[0],
        clip.times[Math.floor(clip.times.length / 2)],
        clip.times[clip.times.length - 1],
      ];
      const rows = await both(
        d,
        cloud,
        source,
        pool,
        skeleton,
        ts,
        camera,
        W,
        H,
        sky(),
      );
      process.stderr.write(
        `COMPACT_SPARROW ${JSON.stringify({ count, joints: skeleton.joints.length, clip: clip.name, rows })}\n`,
      );
      for (const r of rows as {
        colours: { relMSE: number };
        image: { relMSE: number };
      }[]) {
        expect(r.colours.relMSE).toBeLessThan(2e-3);
        expect(r.image.relMSE).toBeLessThan(1e-2);
      }
    }, 900_000);
  },
);
