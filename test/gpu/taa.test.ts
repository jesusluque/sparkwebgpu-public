// TemporalAA (src/webgpu/fx/effects/TemporalAA.ts, slang/fx/taa.slang): a
// jittered hard edge, still or moving with known motion, folds into its
// pixels' coverage; the history follows the aofx temporal contract (its own
// answer only for the frame after, the frame before otherwise, nothing
// after a reset).
//
// The "renderer" is the CPU: each pixel takes the value at its centre moved
// by the frame's jitter (centredJitter over 16), the edge at x = edge(t).

import { describe, expect, it } from "vitest";
import {
  type FxBuffer,
  FxChain,
  TemporalAA,
  centredJitter,
  rect,
} from "../../src/webgpu/fx";
import {
  createReadback,
  createStorage,
  readAndDestroy,
} from "../../src/webgpu/gpuBuffers";
import { device } from "./device";

const W = 32; // 32 x 16 B = 512 B rows: no copy padding
const H = 8;

function makeTexture(d: GPUDevice) {
  return d.createTexture({
    size: { width: W, height: H },
    format: "rgba32float",
    usage:
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.TEXTURE_BINDING,
  });
}

// The edge seen through jitter (dx, dy) px: 1 left of it, 0.1 right.
function draw(d: GPUDevice, texture: GPUTexture, edge: number, dx: number) {
  const data = new Float32Array(W * H * 4);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const v = x + 0.5 + dx < edge ? 1 : 0.1;
      data.set([v, v, v, 1], (y * W + x) * 4);
    }
  d.queue.writeTexture({ texture }, data, { bytesPerRow: W * 16 }, [W, H]);
}

// The pixel's coverage of the edge: what a box-filtered render gives.
const coverage = (x: number, edge: number) =>
  0.1 + 0.9 * Math.min(1, Math.max(0, edge - x));

function motionPlane(d: GPUDevice, u: number, v: number): FxBuffer {
  const data = new Float32Array(W * H * 4);
  for (let i = 0; i < W * H; i++) data.set([u, v, 1, 0], i * 4);
  const buffer = createStorage(d, data.byteLength, "test motion");
  d.queue.writeBuffer(buffer, 0, data);
  return { buffer, width: W, height: H, stride: W, rect: rect(0, 0, W, H) };
}

async function read(d: GPUDevice, texture: GPUTexture) {
  const staging = createReadback(d, W * H * 16, "test read");
  const enc = d.createCommandEncoder();
  enc.copyTextureToBuffer(
    { texture },
    { buffer: staging, bytesPerRow: W * 16 },
    [W, H],
  );
  d.queue.submit([enc.finish()]);
  return new Float32Array(await readAndDestroy(staging));
}

// Row 3's red channel minus the coverage, RMS over the columns near the edge.
function edgeError(px: Float32Array, edge: number) {
  let e = 0;
  let n = 0;
  for (let x = Math.floor(edge) - 3; x <= Math.floor(edge) + 3; x++) {
    if (x < 0 || x >= W) continue;
    const got = px[(3 * W + x) * 4];
    e += (got - coverage(x, edge)) ** 2;
    n++;
  }
  return Math.sqrt(e / n);
}

describe.skipIf(!device)("TemporalAA", () => {
  it("a still jittered edge converges to its coverage", async () => {
    const d = device as GPUDevice;
    const texture = makeTexture(d);
    const chain = new FxChain(d);
    const taa = new TemporalAA();
    chain.add(taa, {});
    const still = motionPlane(d, 0, 0);
    const edge = 9.3;
    let first = 0;
    for (let k = 0; k < 32; k++) {
      const [dx] = centredJitter(k % 16, 16);
      draw(d, texture, edge, dx);
      chain.apply(texture, {}, { planes: { Backward: still } });
      if (k === 0) first = edgeError(await read(d, texture), edge);
    }
    const last = edgeError(await read(d, texture), edge);
    expect(first).toBeGreaterThan(0.1);
    expect(last).toBeLessThan(0.05);
    expect(taa.used.get(chain.steps[0].instance as string)).toBe("own");
    still.buffer.destroy();
    chain.dispose();
    texture.destroy();
  });

  it("a moving edge with its motion stays nearer its coverage", async () => {
    // Sub-pixel motion is TAA's hard case: each frame's resampling of the
    // history blurs it a little, so the gain is less than at rest.
    const d = device as GPUDevice;
    const texture = makeTexture(d);
    const chain = new FxChain(d);
    chain.add(new TemporalAA(), {});
    const speed = 0.37; // px a frame, rightwards
    // prev = p + motion: the surface was speed px to the left.
    const moving = motionPlane(d, -speed, 0);
    const errors: number[] = [];
    const plain: number[] = [];
    const wrong: number[] = [];
    for (let k = 0; k < 40; k++) {
      const edge = 6.2 + speed * k;
      const [dx] = centredJitter(k % 16, 16);
      draw(d, texture, edge, dx);
      const raw = edgeError(await read(d, texture), edge);
      chain.apply(texture, {}, { planes: { Backward: moving } });
      if (k >= 20) {
        errors.push(edgeError(await read(d, texture), edge));
        plain.push(raw);
      }
    }
    // Without its motion the history trails the edge.
    const chain2 = new FxChain(d);
    chain2.add(new TemporalAA(), {});
    const none = motionPlane(d, 0, 0);
    for (let k = 0; k < 40; k++) {
      const edge = 6.2 + speed * k;
      draw(d, texture, edge, centredJitter(k % 16, 16)[0]);
      chain2.apply(texture, {}, { planes: { Backward: none } });
      if (k >= 20) wrong.push(edgeError(await read(d, texture), edge));
    }
    const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
    expect(mean(errors)).toBeLessThan(0.75 * mean(plain));
    expect(mean(wrong)).toBeGreaterThan(2 * mean(errors));
    moving.buffer.destroy();
    none.buffer.destroy();
    chain.dispose();
    chain2.dispose();
    texture.destroy();
  });

  it("uses its own answer only for the next frame, else the frame before", async () => {
    const d = device as GPUDevice;
    const texture = makeTexture(d);
    const chain = new FxChain(d);
    const taa = new TemporalAA();
    const step = chain.add(taa, {});
    const still = motionPlane(d, 0, 0);
    const used = () => taa.used.get(step.instance as string);
    const frame = (time: number) => {
      draw(d, texture, 9.3, 0);
      chain.apply(texture, {}, { time, planes: { Backward: still } });
    };
    frame(0);
    expect(used()).toBe("none"); // nothing before the first
    frame(1);
    expect(used()).toBe("own");
    frame(5); // a gap: neither our answer nor the host's frame 4
    expect(used()).toBe("none");
    frame(6);
    expect(used()).toBe("own");
    chain.resetTemporal();
    frame(7);
    expect(used()).toBe("none");
    frame(8);
    expect(used()).toBe("own");
    // Our answer lost (a worker restarted): the host's frame 8 instead.
    taa.forget(step.instance as string);
    frame(9);
    expect(used()).toBe("previous");
    // Out of order: frame 4 again, after 8 (the host prefetching).
    frame(4);
    expect(used()).toBe("none");
    await read(d, texture);
    still.buffer.destroy();
    chain.dispose();
    texture.destroy();
  });
});
