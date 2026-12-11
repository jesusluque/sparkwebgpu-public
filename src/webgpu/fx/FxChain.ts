// An ordered list of aofx effects applied to a rendered frame.
//
//   const chain = new FxChain(splats.device);
//   chain.add(new Grade(), { gamma: [1.2, 1.2, 1.2, 1] });
//   chain.add(new Blur(), { size: [6, 6] });
//   renderer.setAnimationLoop(() => {
//     renderer.setRenderTarget(target);
//     renderer.render(scene, camera);
//     splats.render(camera, target);
//     chain.applyToRenderTarget(renderer, target);   // in place
//     renderer.setRenderTarget(null);
//     output.render(renderer);
//   });
//
// Each step's pass-through input is the step before it (the first sees the
// frame); its other clips can be wired to any FxNode, such as a generator
// for Merge's A. A step with no inputs replaces the picture.

import type * as THREE from "three";
import { type ThreeWebGPURenderer, gpuTexture } from "../threeInternals";
import type { Effect } from "./Effect";
import {
  type FxContext,
  FxGraph,
  type FxInput,
  type FxNode,
  type FxSource,
} from "./FxGraph";
import { Gpu } from "./Gpu";
import { type BridgeOptions, TextureBridge } from "./TextureBridge";
import {
  type FxBuffer,
  PIXEL_BYTES,
  type ParamValues,
  clipFrames,
  defaultParams,
  passThroughClip,
} from "./types";

export interface FxStep extends FxNode {
  /** For a UI; the effect's label when left out. */
  name?: string;
}

interface RenderTargetLike {
  texture: THREE.Texture;
  samples?: number;
}

/**
 * What a frame carries besides its picture: planes the renderer made with
 * it ("Backward", BACKWARD_PLANE: its motion), and its time. Without a time
 * the chain counts its frames: frame k is time k.
 */
export interface FxFrame {
  planes?: ReadonlyMap<string, FxBuffer> | Record<string, FxBuffer>;
  time?: number;
}

// The frame the chain last ran, kept for steps whose first clip asks for
// the frame before (alsoFrames [-1]): its picture and planes, copied.
interface KeptFrame {
  time: number;
  epoch: number;
  source: FxSource;
  keys: string[];
}

export class FxChain {
  readonly gpu: Gpu;
  readonly bridge: TextureBridge;
  readonly graph: FxGraph;
  steps: FxStep[] = [];
  /**
   * Scale and project size for every frame. Parameters in pixels are
   * canonical (say CSS pixels) and the frame renders at `scaleX` of them
   * (the device pixel ratio), as an aofx host renders a proxy.
   */
  context: FxContext = {};
  /** Values the last frame's effects attached, by id (ImageStatistics). */
  values = new Map<string, readonly number[]>();
  /** The time of the frame last run (FxFrame.time, or a count). */
  time = -1;
  private kept: KeptFrame | null = null;

  constructor(device: GPUDevice | Gpu) {
    this.gpu = device instanceof Gpu ? device : Gpu.forDevice(device);
    this.bridge = new TextureBridge(this.gpu);
    this.graph = new FxGraph(this.gpu);
  }

  /** Appends a step with the effect's defaults, overridden by `params`. */
  add(
    effect: Effect,
    params: ParamValues = {},
    options: Omit<FxStep, "effect" | "params"> = {},
  ): FxStep {
    const step: FxStep = {
      ...options,
      effect,
      params: { ...params },
      instance:
        options.instance ??
        `${effect.describe().label}${this.steps.length + 1}`,
    };
    this.steps.push(step);
    return step;
  }

  /** Every parameter at its default (normalised ones against `width` x `height`). */
  static defaults(effect: Effect, width = 0, height = 0) {
    return defaultParams(effect.describe(), width, height);
  }

  get active() {
    return this.steps.some((s) => s.enabled !== false);
  }

  /** The steps linked into one graph over `source`. */
  link(source: FxInput): FxInput {
    let prev = source;
    for (const step of this.steps) {
      const desc = step.effect.describe();
      const main = passThroughClip(desc);
      const node: FxNode = {
        ...step,
        inputs: main ? { ...step.inputs, [main.name]: prev } : step.inputs,
      };
      prev = node;
    }
    return prev;
  }

  /**
   * The host's temporal reset (aofx RenderRequest::resetEpoch): effects
   * keeping state between frames start over, and the frame kept for
   * alsoFrames is forgotten. For a cut: a new scene, a jump of the camera.
   */
  resetTemporal() {
    this.context = {
      ...this.context,
      resetEpoch: (this.context.resetEpoch ?? 0) + 1,
    };
    this.forget();
  }

  // A step whose pass-through clip (the chain's picture) asks for the frame
  // before: the chain keeps each frame's source for the next.
  private wantsPrevious(): boolean {
    let first = true;
    for (const step of this.steps) {
      if (step.enabled === false) continue;
      const clip = passThroughClip(step.effect.describe());
      // Only the first enabled step sees the chain's own source.
      if (first && clip && clipFrames(clip).includes(-1)) return true;
      first = false;
    }
    return false;
  }

  private forget() {
    if (!this.kept) return;
    for (const k of this.kept.keys) this.gpu.drop(k);
    this.kept = null;
  }

  // Copies the frame's picture and planes into buffers that outlive it.
  private keepFrame(source: FxSource, time: number, epoch: number) {
    const k = this.kept;
    const p = source.picture;
    const planes = new Map(source.planes ?? []);
    const sizeOk =
      k &&
      k.source.picture.width === p.width &&
      k.source.picture.height === p.height &&
      k.keys.length === planes.size + 1;
    if (!sizeOk) this.forget();
    const encoder = this.gpu.commandEncoder();
    const copy = (name: string, b: FxBuffer): FxBuffer => {
      const key = `chain.frame.${name}.${b.width}x${b.height}`;
      const bytes = b.stride * b.height * PIXEL_BYTES;
      const buffer = this.gpu.keep(key, null, bytes) as GPUBuffer;
      encoder.copyBufferToBuffer(b.buffer, 0, buffer, 0, bytes);
      return { ...b, buffer };
    };
    const keys = [`chain.frame.Color.${p.width}x${p.height}`];
    const kept = new Map<string, FxBuffer>();
    for (const [id, b] of planes) {
      kept.set(id, copy(id, b));
      keys.push(`chain.frame.${id}.${b.width}x${b.height}`);
    }
    this.kept = {
      time,
      epoch,
      keys,
      source: { picture: copy("Color", p), planes: kept },
    };
  }

  /** Runs the chain over a picture; recorded into the Gpu's frame, not flushed. */
  render(
    picture: FxBuffer,
    ctx: FxContext = {},
    window = picture.rect,
    consumable = false,
    frame: FxFrame = {},
  ): FxBuffer | null {
    const time = frame.time ?? ctx.time ?? this.time + 1;
    this.time = time;
    const epoch = ctx.resetEpoch ?? this.context.resetEpoch ?? 0;
    const planes =
      frame.planes instanceof Map
        ? frame.planes
        : new Map(Object.entries(frame.planes ?? {}));
    const temporal = this.wantsPrevious();
    const k = this.kept;
    const previous =
      temporal && k && k.time === time - 1 && k.epoch === epoch
        ? k.source
        : null;
    const source: FxSource = {
      picture,
      planes,
      ...(previous ? { frames: new Map([[-1, previous]]) } : {}),
    };
    const top = this.link(source);
    const out = this.graph.render(
      top,
      window,
      {
        projectWidth: picture.width,
        projectHeight: picture.height,
        ...this.context,
        ...ctx,
        time,
        resetEpoch: epoch,
      },
      // Kept for the next frame: not handed back or written in place.
      consumable && !temporal ? [picture, ...planes.values()] : [],
    );
    if (temporal) this.keepFrame(source, time, epoch);
    else this.forget();
    for (const [k, v] of out.values) this.values.set(k, v);
    for (const [k, p] of out.pending) {
      p.then((v) => this.values.set(k, v));
    }
    return out.picture;
  }

  /** Applies the chain to a texture in place and submits. */
  apply(texture: GPUTexture, opts: BridgeOptions = {}, frame: FxFrame = {}) {
    if (!this.active) return;
    const picture = this.bridge.read(texture, opts);
    // The texture's picture is ours: back to the pool once the first effect read it.
    const out = this.render(picture, {}, picture.rect, true, frame);
    // All identities: the texture already holds the answer.
    if (out !== picture) {
      this.bridge.write(out, texture, opts);
    }
    this.gpu.flush();
  }

  /**
   * Runs the chain over `picture` (rather than the texture's own pixels)
   * and writes the result into `texture`, then submits: a picture made
   * earlier in this Gpu's frame, such as ProgressiveAccumulator's mean.
   */
  applyPicture(
    picture: FxBuffer,
    texture: GPUTexture,
    opts: BridgeOptions = {},
    frame: FxFrame = {},
  ) {
    const out = this.active
      ? this.render(picture, {}, picture.rect, false, frame)
      : picture;
    this.bridge.write(out, texture, opts);
    this.gpu.flush();
  }

  /** `apply` on a three.js RenderTarget's colour texture (WebGPURenderer). */
  applyToRenderTarget(
    renderer: ThreeWebGPURenderer,
    target: RenderTargetLike,
    frame: FxFrame = {},
  ) {
    const texture = gpuTexture(renderer, target.texture);
    if (!texture) {
      throw new Error(
        "FxChain: render into the target before applying effects",
      );
    }
    this.apply(
      texture,
      { srgb: target.texture.colorSpace === "srgb" ? true : undefined },
      frame,
    );
  }

  dispose() {
    this.gpu.destroy();
  }
}
