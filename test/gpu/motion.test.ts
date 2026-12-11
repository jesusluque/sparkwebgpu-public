// MotionVectors (src/webgpu/MotionVectors.ts): the splats draw their own
// motion (splat_draw.slang splatVertexMotion / splatFragmentMotion), and
// compose() makes aofx's Backward plane (px, y up, previous = p + RG) from it
// and the scene's depth. Checked against three's own projection of the
// splat's centre in both frames: a camera move, a mesh move (objectMotion,
// motion_prev.slang), and the far plane's turn where no splat is.

import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { encodeExtSplat } from "../../src/utils";
import { MotionVectors } from "../../src/webgpu/MotionVectors";
import {
  GpuSplatSource,
  WgpuSplatRenderer,
} from "../../src/webgpu/WgpuSplatRenderer";
import {
  CompactRelitPath,
  encodeCompact,
  packNormal16,
} from "../../src/webgpu/athenea/compact";
import {
  packJointBasis,
  syntheticJointBasis,
  syntheticJointRecords,
} from "../../src/webgpu/athenea/cpcaJoint";
import { Gpu } from "../../src/webgpu/fx";
import { device, wideDevice } from "./device";

const W = 96;
const H = 64;

// Where `p` lands in px (y up) through `camera`.
function pixelOf(camera: THREE.PerspectiveCamera, p: THREE.Vector3) {
  camera.updateMatrixWorld();
  const q = p.clone().project(camera);
  return [((q.x + 1) / 2) * W, ((q.y + 1) / 2) * H];
}

const at = (px: Float32Array, x: number, y: number) => {
  const i = (Math.floor(y) * W + Math.floor(x)) * 4;
  return [px[i], px[i + 1], px[i + 2]];
};

describe.skipIf(!device)("MotionVectors", () => {
  const d = device as GPUDevice;
  const canvas = d.createTexture({
    size: [W, H],
    format: "bgra8unorm",
    usage:
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.COPY_DST,
  });
  const fakeRenderer = {
    backend: {
      isWebGPUBackend: true,
      device: d,
      context: {
        getCurrentTexture: () => canvas,
      } as unknown as GPUCanvasContext,
      get: () => undefined,
    },
  };

  // One opaque round splat at the origin, 0.3 across.
  function oneSplat() {
    const a = new Uint32Array(4);
    const b = new Uint32Array(4);
    encodeExtSplat([a, b], 0, 0, 0, 0, 0.3, 0.3, 0.3, 0, 0, 0, 1, 1, 1, 1, 1);
    return GpuSplatSource.fromExt(d, a, b, 1);
  }

  async function frame(
    splats: WgpuSplatRenderer,
    motion: MotionVectors,
    gpu: Gpu,
    camera: THREE.PerspectiveCamera,
  ) {
    motion.begin(camera, W, H);
    splats.render(camera);
    motion.end();
    const plane = motion.compose(gpu, null);
    const read = gpu.read(plane.buffer, W * H * 16);
    gpu.flush();
    return new Float32Array(await read);
  }

  it.each([false, true])(
    "a camera move: the splat's motion and the far plane's (jitter %s)",
    async (jitter) => {
      const gpu = Gpu.forDevice(d);
      const splats = new WgpuSplatRenderer(fakeRenderer as never, {
        depthTest: false,
      });
      splats.add(oneSplat());
      const motion = new MotionVectors(d, { jitter });
      splats.motion = motion;
      const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 100);
      camera.position.set(0, 0, 4);
      await frame(splats, motion, gpu, camera);
      const before = pixelOf(camera, new THREE.Vector3());
      camera.position.set(0.2, 0.1, 4);
      const after = pixelOf(camera, new THREE.Vector3());
      const px = await frame(splats, motion, gpu, camera);
      const [u, v, cover] = at(px, after[0], after[1]);
      expect(cover).toBeGreaterThan(0.9);
      expect(u).toBeCloseTo(before[0] - after[0], 1);
      expect(v).toBeCloseTo(before[1] - after[1], 1);
      // A corner: no splat, the far plane (100 away: a translation of 0.2
      // moves it a fraction of a pixel).
      const [cu, cv, cc] = at(px, 2, 2);
      expect(cc).toBe(0);
      expect(Math.abs(cu) + Math.abs(cv)).toBeLessThan(0.5);
      splats.dispose();
      motion.dispose();
      gpu.destroy();
    },
  );

  it("a turn of the camera moves the far plane", async () => {
    const gpu = Gpu.forDevice(d);
    const splats = new WgpuSplatRenderer(fakeRenderer as never, {
      depthTest: false,
    });
    splats.add(oneSplat());
    const motion = new MotionVectors(d, { jitter: false });
    splats.motion = motion;
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 100);
    camera.position.set(0, 0, 4);
    await frame(splats, motion, gpu, camera);
    // A direction far away, seen in the first frame at pixel (10, 10).
    const far = new THREE.Vector3(
      (10.5 / W) * 2 - 1,
      (10.5 / H) * 2 - 1,
      1,
    ).unproject(camera);
    camera.rotation.y = 0.05;
    const after = pixelOf(camera, far);
    const px = await frame(splats, motion, gpu, camera);
    const [u, v] = at(px, after[0], after[1]);
    expect(u).toBeCloseTo(10.5 - after[0], 0);
    expect(v).toBeCloseTo(10.5 - after[1], 0);
    splats.dispose();
    motion.dispose();
    gpu.destroy();
  });

  it("a moved mesh: its splats' own motion (objectMotion)", async () => {
    const gpu = Gpu.forDevice(d);
    const splats = new WgpuSplatRenderer(fakeRenderer as never, {
      depthTest: false,
    });
    const mesh = splats.add(oneSplat());
    const motion = new MotionVectors(d, { jitter: false });
    splats.motion = motion;
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 100);
    camera.position.set(0, 0, 4);
    await frame(splats, motion, gpu, camera);
    const before = pixelOf(camera, new THREE.Vector3());
    mesh.object.position.set(-0.3, 0.2, 0);
    mesh.object.updateMatrixWorld();
    const after = pixelOf(camera, mesh.object.position.clone());
    const px = await frame(splats, motion, gpu, camera);
    // The splat's motion, weighted by its coverage (the still background's
    // is 0).
    const [u, v, cover] = at(px, after[0], after[1]);
    expect(cover).toBeGreaterThan(0.9);
    expect(u / cover).toBeCloseTo(before[0] - after[0], 1);
    expect(v / cover).toBeCloseTo(before[1] - after[1], 1);
    // The next frame, nothing moves: no motion.
    const still = await frame(splats, motion, gpu, camera);
    const [su, sv] = at(still, after[0], after[1]);
    expect(Math.abs(su) + Math.abs(sv)).toBeLessThan(0.01);
    splats.dispose();
    motion.dispose();
    gpu.destroy();
  });
});

// The compact path's motion (compact.slang atheneaCompactMotion): a shell of
// opaque splats facing out, the camera moved sideways; the motion at the
// middle is the front surface's, and a still frame (the shade skipped) has
// none.
describe.skipIf(!wideDevice)("MotionVectors on the compact path", () => {
  const d = wideDevice as GPUDevice;
  it("a camera move: the front surface's motion; still, none", async () => {
    const N = 6000;
    const ext0 = new Uint32Array(4 * N);
    const ext1 = new Uint32Array(4 * N);
    const normalOct = new Uint32Array(N);
    const pbr = new Uint32Array(N).fill(0 | (128 << 8));
    const lobes = new Uint32Array(3 * N);
    const shadowBits = new Uint32Array(8 * N).fill(0xffffffff);
    for (let i = 0; i < N; i++) {
      const z = 1 - (2 * (i + 0.5)) / N;
      const phi = i * Math.PI * (3 - Math.sqrt(5));
      const rad = Math.sqrt(1 - z * z);
      const n: [number, number, number] = [
        rad * Math.cos(phi),
        rad * Math.sin(phi),
        z,
      ];
      const q = new THREE.Quaternion().setFromUnitVectors(
        new THREE.Vector3(0, 0, 1),
        new THREE.Vector3(...n),
      );
      encodeExtSplat(
        [ext0, ext1],
        i,
        0.5 * n[0],
        0.5 * n[1],
        0.5 * n[2],
        0.03,
        0.03,
        0.002,
        q.x,
        q.y,
        q.z,
        q.w,
        1,
        0.5,
        0.5,
        0.5,
      );
      normalOct[i] = packNormal16(n);
      lobes.set([0xffffffff, 0x3aa60000, 0], 3 * i);
    }
    const cloud = encodeCompact({
      count: N,
      ext0,
      ext1,
      normalOct,
      pbr,
      lobes,
      curvature: null,
      shadowBits,
      q8: syntheticJointRecords(N, 256),
      basis: packJointBasis(syntheticJointBasis(256, 5)),
      clusters: 256,
    });
    const sky = {
      width: 16,
      height: 8,
      data: new Float32Array(16 * 8 * 4).fill(0.5),
    };
    const color = d.createTexture({
      size: [W, H],
      format: "rgba16float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const path = new CompactRelitPath(d, { hdri: sky });
    path.setCloud(cloud);
    const gpu = Gpu.forDevice(d);
    const motion = new MotionVectors(d, { jitter: false });
    path.motion = motion;
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 100);
    camera.position.set(0, 0, 3);
    const run = async () => {
      motion.begin(camera, W, H);
      motion.end();
      const enc = d.createCommandEncoder();
      path.render(enc, camera, color.createView(), "rgba16float", W, H, {
        clear: { r: 0, g: 0, b: 0, a: 0 },
      });
      path.registry.submit(enc.finish());
      const plane = motion.compose(gpu, null);
      const read = gpu.read(plane.buffer, W * H * 16);
      gpu.flush();
      return new Float32Array(await read);
    };
    await run();
    const front = new THREE.Vector3(0, 0, 0.5);
    const before = pixelOf(camera, front);
    camera.position.set(0.15, 0, 3);
    const after = pixelOf(camera, front);
    const px = await run();
    const [u, v, cover] = at(px, after[0], after[1]);
    expect(cover).toBeGreaterThan(0.9);
    const want = before[0] - after[0];
    expect(Math.abs(u / cover - want)).toBeLessThan(0.15 * Math.abs(want));
    expect(Math.abs(v)).toBeLessThan(0.2);
    // The same view again: the shade is skipped, and nothing moved.
    const still = await run();
    const [su, sv] = at(still, after[0], after[1]);
    expect(Math.abs(su) + Math.abs(sv)).toBeLessThan(1e-3);
    path.dispose();
    color.destroy();
    motion.dispose();
    gpu.destroy();
  });
});
