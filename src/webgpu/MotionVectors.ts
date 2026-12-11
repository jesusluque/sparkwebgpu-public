// Motion vectors and camera jitter for temporal anti-aliasing (the aofx
// TemporalAA effect, src/webgpu/fx/effects/TemporalAA.ts).
//
// Each frame the camera's projection is moved by a sub-pixel Halton (2, 3)
// offset, and the frame's motion -- where each pixel's surface was in the
// previous frame, px, y up: aofx's "Backward" plane -- is made from what drew
// it:
//
//  - the splats draw it themselves, into `texture`, a second colour target
//    of their pass (splat_draw.slang splatVertexMotion/splatFragmentMotion;
//    the compact path's own, compact.ts): each splat's motion blended as its
//    light is, so the layer holds the coverage-weighted motion of the splats
//    through each pixel and their coverage. A splat has no single depth and
//    an animated one moves on its own: a depth reprojection is wrong for
//    both.
//  - everything else (three's meshes, the dome), static, from the scene's
//    depth (compose()).
//
//   const motion = new MotionVectors(device);
//   splats.motion = motion;                     // WgpuSplatRenderer
//   renderer.setAnimationLoop(() => {
//     motion.begin(camera, target.width, target.height); // jitters camera
//     renderer.setRenderTarget(target);
//     renderer.render(scene, camera);            // splats draw their motion
//     motion.end();                              // the camera as it was
//     const plane = motion.compose(chain.gpu, depthTexture);
//     chain.apply(texture, {}, { planes: { Backward: plane } });
//   });
//
// The previous frame's camera is the one the last compose() saw. A cut (a
// new scene, a jump) is reset(): the next frame has no motion, and the
// chain's resetTemporal() starts its history over.

import * as THREE from "three";
import type { Gpu } from "./fx/Gpu";
import { centredJitter } from "./fx/ProgressiveAccumulator";
import { type FxBuffer, PIXEL_BYTES, rect } from "./fx/types";
import composeModule from "./generated/kernels/motion_compose";
import { UniformWriter } from "./uniforms";

/** The splats' motion layer's format: RG motion x coverage, A coverage. */
export const MOTION_FORMAT: GPUTextureFormat = "rgba16float";

/** Premultiplied "over", as the splats' light blends. */
export const MOTION_BLEND: GPUBlendState = {
  color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
  alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
};

/**
 * The shape behind everything, for the pixels nothing wrote depth into (a
 * dome drawn without depth): a sphere around the eye, with a floor disc
 * where three's GroundedSkybox flattens it.
 */
export interface MotionBackdrop {
  center: [number, number, number];
  radius: number;
  /** The floor: the plane y = floorY within floorRadius of the centre. */
  floorY?: number;
  floorRadius?: number;
}

export interface MotionOptions {
  /** Jitter the projection (default true); false keeps it, motion only. */
  jitter?: boolean;
  /** Halton samples a cycle (16). */
  cycle?: number;
}

export class MotionVectors {
  jitterOn: boolean;
  cycle: number;
  /** Frames begun. */
  frame = 0;
  /** This frame's jitter in px (x right, y up), [0, 0] off. */
  jitterPx: [number, number] = [0, 0];
  width = 0;
  height = 0;
  /** This frame's world-to-clip, without the jitter. */
  readonly viewProj = new THREE.Matrix4();
  /** The previous frame's (this frame's own on the first, or after reset). */
  readonly prevViewProj = new THREE.Matrix4();
  /** This frame's camera to world (draws: view space to world). */
  readonly cameraWorld = new THREE.Matrix4();
  /** Draws of the motion layer this frame (the first clears it). */
  draws = 0;
  /** Behind everything where no depth was written (else the far plane). */
  backdrop: MotionBackdrop | null = null;

  private tex: GPUTexture | null = null;
  private hasPrev = false;
  private camera: THREE.Camera | null = null;
  private saved: THREE.Matrix4 | null = null;
  private noDepth: GPUTexture;
  private uniform: GPUBuffer | null = null;

  constructor(
    readonly device: GPUDevice,
    options: MotionOptions = {},
  ) {
    this.jitterOn = options.jitter ?? true;
    this.cycle = Math.max(1, Math.floor(options.cycle ?? 16));
    this.noDepth = device.createTexture({
      label: "motion no depth",
      size: [1, 1],
      format: "r32float",
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
  }

  /** The splats' motion layer at this frame's size. */
  get texture(): GPUTexture {
    const t = this.tex;
    if (t && t.width === this.width && t.height === this.height) return t;
    t?.destroy();
    this.tex = this.device.createTexture({
      label: "splat motion",
      size: [Math.max(1, this.width), Math.max(1, this.height)],
      format: MOTION_FORMAT,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });
    return this.tex;
  }

  /** The motion layer as a pass's colour attachment: the frame's first clears. */
  attachment(): GPURenderPassColorAttachment {
    const first = this.draws === 0;
    this.draws += 1;
    return {
      view: this.texture.createView(),
      loadOp: first ? "clear" : "load",
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
      storeOp: "store",
    };
  }

  /** The jitter in NDC (clip.xy / w) this frame. */
  get jitterNdc(): [number, number] {
    if (!this.width || !this.height) return [0, 0];
    return [
      (2 * this.jitterPx[0]) / this.width,
      (2 * this.jitterPx[1]) / this.height,
    ];
  }

  /** Starts over: the next frame has no motion. */
  reset() {
    this.hasPrev = false;
  }

  /**
   * Before rendering: this frame's matrices and the camera's jittered
   * projection (until end()).
   */
  begin(camera: THREE.Camera, width: number, height: number) {
    this.camera = camera;
    this.width = width;
    this.height = height;
    this.draws = 0;
    camera.updateMatrixWorld();
    // Already jittered by someone else (ProgressiveAccumulator): their
    // unjittered projection, and no jitter of ours on top.
    const other = camera.userData.unjitteredProjectionMatrix as
      | THREE.Matrix4
      | undefined;
    const projection = (
      other ?? (camera as THREE.PerspectiveCamera).projectionMatrix
    ).clone();
    this.viewProj.multiplyMatrices(projection, camera.matrixWorldInverse);
    this.cameraWorld.copy(camera.matrixWorld);
    if (!this.hasPrev) this.prevViewProj.copy(this.viewProj);
    const jitter = this.jitterOn && !other;
    this.jitterPx = jitter
      ? centredJitter(this.frame % this.cycle, this.cycle)
      : [0, 0];
    this.frame += 1;
    if (!jitter) return;
    this.saved = projection;
    const [nx, ny] = this.jitterNdc;
    const p = camera.projectionMatrix;
    const e = p.elements;
    for (let c = 0; c < 4; c++) {
      e[c * 4] += nx * e[c * 4 + 3];
      e[c * 4 + 1] += ny * e[c * 4 + 3];
    }
    camera.projectionMatrixInverse.copy(p).invert();
    camera.userData.unjitteredProjectionMatrix = projection;
  }

  /** After rendering: the camera's own projection back. */
  end() {
    const camera = this.camera;
    if (camera && this.saved) {
      const p = (camera as THREE.PerspectiveCamera).projectionMatrix;
      p.copy(this.saved);
      camera.projectionMatrixInverse.copy(p).invert();
      camera.userData.unjitteredProjectionMatrix = undefined;
    }
    this.saved = null;
  }

  /**
   * The frame's Backward plane, a picture of `gpu`'s frame (recycled at its
   * flush), from the splats' layer and the scene's depth (null: the far
   * plane everywhere); recorded into gpu's frame. The previous camera then
   * becomes this one.
   */
  compose(gpu: Gpu, depth: GPUTexture | null): FxBuffer {
    const w = this.width;
    const h = this.height;
    const plane = gpu.scratch(w, h);
    // Clip (this frame's jittered projection) to world.
    const jittered = new THREE.Matrix4();
    const [nx, ny] = this.jitterNdc;
    jittered.makeTranslation(nx, ny, 0).multiply(this.viewProj);
    const unproject = jittered.clone().invert().elements;
    const prev = this.prevViewProj.elements;
    const u = UniformWriter.for(composeModule).setAll({
      unproject0: unproject.slice(0, 4),
      unproject1: unproject.slice(4, 8),
      unproject2: unproject.slice(8, 12),
      unproject3: unproject.slice(12, 16),
      previous0: prev.slice(0, 4),
      previous1: prev.slice(4, 8),
      previous2: prev.slice(8, 12),
      previous3: prev.slice(12, 16),
      jitterNdc: [nx, ny],
      width: w,
      height: h,
      stride: plane.stride,
      hasSplats: this.draws > 0 ? 1 : 0,
      hasDepth: depth ? 1 : 0,
      hasBackdrop: this.backdrop ? 1 : 0,
      eye: [
        ...new THREE.Vector3()
          .setFromMatrixPosition(this.cameraWorld)
          .toArray(),
        1,
      ],
      backdrop: this.backdrop
        ? [...this.backdrop.center, this.backdrop.radius]
        : [0, 0, 0, 0],
      floor:
        this.backdrop?.floorY !== undefined
          ? [this.backdrop.floorY, this.backdrop.floorRadius ?? 1e9, 1, 0]
          : [0, 0, 0, 0],
    });
    const encoder = gpu.commandEncoder();
    const pass = encoder.beginComputePass({ label: "motion compose" });
    gpu.registry.get(composeModule, "composeMotion").dispatch(pass, {
      grid: [w, h, 1],
      buffers: { plane: plane.buffer },
      uniforms: u.data,
      bindings: {
        depthTex: (depth
          ? depth.createView({ aspect: "depth-only" })
          : this.noDepth.createView()) as GPUBindingResource,
        splatMotion: (this.draws > 0
          ? this.texture
          : this.noDepth
        ).createView() as GPUBindingResource,
      },
    });
    pass.end();
    this.prevViewProj.copy(this.viewProj);
    this.hasPrev = true;
    return { ...plane, rect: rect(0, 0, w, h) };
  }

  /**
   * The draw's MotionParams (splat_draw.slang), for a target `width` x
   * `height` whose render space is world less `origin`.
   */
  drawParams(
    module: Parameters<typeof UniformWriter.for>[0],
    origin: THREE.Vector3,
    objectMotion: boolean,
  ): ArrayBuffer {
    const fromView = new THREE.Matrix4().multiplyMatrices(
      this.prevViewProj,
      this.cameraWorld,
    ).elements;
    const fromRender = new THREE.Matrix4().multiplyMatrices(
      this.prevViewProj,
      new THREE.Matrix4().makeTranslation(origin.x, origin.y, origin.z),
    ).elements;
    return UniformWriter.for(module, "motionParams").setAll({
      fromView0: fromView.slice(0, 4),
      fromView1: fromView.slice(4, 8),
      fromView2: fromView.slice(8, 12),
      fromView3: fromView.slice(12, 16),
      fromRender0: fromRender.slice(0, 4),
      fromRender1: fromRender.slice(4, 8),
      fromRender2: fromRender.slice(8, 12),
      fromRender3: fromRender.slice(12, 16),
      jitterNdc: this.jitterNdc,
      halfSize: [this.width / 2, this.height / 2],
      objectMotion: objectMotion ? 1 : 0,
    }).data;
  }

  /** A uniform buffer for drawParams, made once. */
  uniformBuffer(bytes: number): GPUBuffer {
    if (!this.uniform || this.uniform.size < bytes) {
      this.uniform?.destroy();
      this.uniform = this.device.createBuffer({
        label: "motion params",
        size: Math.max(256, bytes),
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    return this.uniform;
  }

  dispose() {
    this.tex?.destroy();
    this.tex = null;
    this.noDepth.destroy();
    this.uniform?.destroy();
  }
}

/** Bytes of a Backward plane of `width` x `height` (an FxBuffer). */
export const motionPlaneBytes = (width: number, height: number) =>
  width * height * PIXEL_BYTES;
