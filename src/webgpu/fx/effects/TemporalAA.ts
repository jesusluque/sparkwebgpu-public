// Temporal anti-aliasing (slang/fx/taa.slang): each frame, rendered with a
// sub-pixel jitter, folded into a history that follows the renderer's
// motion vectors, so the picture integrates each pixel's box over time.
// Karis 2014 with SteadySplats' soft history rejection (2610.05576) and a
// validation by motion (2609.25604). Scene-referred: first in the chain,
// before the display transform.
//
// What it reads, all through the aofx contract:
//   - Source's picture and its "Backward" plane (BACKWARD_PLANE: where each
//     pixel's surface was in the previous frame, px, y up). A renderer that
//     makes no motion leaves it out: the history is then taken in place,
//     right for a still view and wrong for anything moving.
//   - Source at the frame before (alsoFrames [-1]): its motion validates the
//     history; its picture is the history when ours is not for that frame.
//   - Its own answer to the previous frame, kept (aofx `keep`) as a cache
//     with the frame it was for: used only when this request is for the
//     frame after it, under the same resetEpoch, at the same size. Out of
//     order, after a reset or a gap, the answer starts again from the
//     frame before, so it stays a function of the frames, not of the order
//     the host asked in (aofx Descriptor.h, "why an effect should ask for
//     the previous frame rather than keep it").
//
// The jitter is the host's: a camera moved by a sub-pixel Halton offset each
// frame (fx.TemporalJitter), its motion taken without the jitter.

import taaModule from "../../generated/fx/taa";
import { UniformWriter } from "../../uniforms";
import { Effect, type RegionQuery, type RenderRequest } from "../Effect";
import {
  COLOR_PLANE,
  type EffectDesc,
  type FxBuffer,
  PIXEL_BYTES,
  type Rect,
  equalRects,
  isValidBuffer,
  paramNumber,
  unionRects,
} from "../types";

interface HistoryTag {
  time: number;
  epoch: number;
  width: number;
  height: number;
  /** Which of the two count buffers holds the history's counts. */
  parity: number;
}

/** What the last process() used as history, for tests and pages. */
export type TaaHistory = "none" | "own" | "previous";

export class TemporalAA extends Effect {
  // The kept answers' frames, by node (a cache's labels, not state the
  // answer depends on: see above).
  private tags = new Map<string, HistoryTag>();
  /** By node: what the last frame used as its history. */
  readonly used = new Map<string, TaaHistory>();

  protected describeEffect(): EffectDesc {
    return {
      identifier: "org.aopenfx.taa",
      label: "Temporal AA",
      grouping: "Filter",
      description:
        "Temporal anti-aliasing: a jittered render's frames folded into a history that follows the picture's motion (its Backward plane), with soft history rejection in YCoCg. Scene-referred: apply first, before the display transform.",
      inputs: [
        {
          name: "Source",
          label: "Source",
          passThrough: true,
          wantsPlanes: true,
          temporal: true,
          alsoFrames: [-1],
        },
      ],
      outputs: [COLOR_PLANE],
      params: [
        {
          name: "samples",
          label: "Samples",
          hint: "How many frames a still pixel averages (its history's weight at rest).",
          type: "double",
          defaults: [16],
          hardMin: [0],
          displayMax: [64],
        },
        {
          name: "movingSamples",
          label: "Moving samples",
          hint: "The history's weight, in frames, at full speed.",
          type: "double",
          defaults: [8],
          hardMin: [0],
          displayMax: [32],
        },
        {
          name: "speed",
          label: "Full speed",
          hint: "The motion, in pixels a frame, from which a pixel counts as moving at full speed.",
          type: "double",
          defaults: [2],
          hardMin: [0.01],
          displayMax: [16],
        },
        {
          name: "gammaStill",
          label: "Box at rest",
          hint: "Half-width of the neighbourhood's colour box at rest, in deviations.",
          type: "double",
          defaults: [2.5],
          hardMin: [0],
          displayMax: [8],
        },
        {
          name: "gammaMoving",
          label: "Box moving",
          hint: "Half-width of the colour box at full speed, in deviations.",
          type: "double",
          defaults: [1.25],
          hardMin: [0],
          displayMax: [8],
        },
        {
          name: "rejection",
          label: "Rejection",
          hint: "Soft: the history's weight falls past the box (SteadySplats). Clip: the history is clipped onto the box (Karis).",
          type: "choice",
          choices: [
            { value: "soft", label: "Soft" },
            { value: "clip", label: "Clip" },
          ],
          defaults: [0],
        },
        {
          name: "softness",
          label: "Softness",
          hint: "How fast the history's weight falls past the box (soft rejection).",
          type: "double",
          defaults: [4],
          hardMin: [0],
          displayMax: [32],
        },
        {
          name: "motionTolerance",
          label: "Motion tolerance",
          hint: "Pixels the previous frame's motion may differ from this one's (plus a quarter of the speed) before the history is doubted. Zero turns the validation off.",
          type: "double",
          defaults: [1],
          hardMin: [0],
          displayMax: [8],
        },
        {
          name: "sharpen",
          label: "Sharpen",
          hint: "A light sharpen of the answer shown (not of the history kept), against TAA's softness in motion. Zero: none.",
          type: "double",
          defaults: [0],
          hardMin: [0],
          displayMax: [1],
        },
        {
          name: "resampleBlur",
          label: "Resample blur",
          hint: "The blur (px squared) the history may gather from being resampled at fractions of a pixel as it moves: its weight is capped accordingly. Zero: no cap.",
          type: "double",
          defaults: [0],
          hardMin: [0],
          displayMax: [4],
        },
      ],
    };
  }

  regionOfDefinition(q: RegionQuery): Rect {
    return unionRects(q.inputRods);
  }

  /** The neighbourhood and the reprojection reach anywhere: all of it. */
  regionOfInterest(q: RegionQuery): Rect[] {
    const all = unionRects(q.inputRods);
    return q.inputRods.map(() => all);
  }

  isIdentity(request: RenderRequest) {
    return request.number("samples", 16) <= 0;
  }

  /** Forgets the node's history (the host's reset does it by epoch). */
  forget(instance: string) {
    this.tags.delete(instance);
  }

  process(request: RenderRequest): boolean {
    const gpu = request.gpu;
    const target = request.output()?.buffer;
    const source = request.input("Source")?.buffer;
    if (!isValidBuffer(source) || !isValidBuffer(target)) return false;
    const w = target.width;
    const h = target.height;
    const same = (b: FxBuffer | undefined): b is FxBuffer =>
      !!b &&
      equalRects(b.rect, target.rect) &&
      b.stride === target.stride &&
      b.stride === w;
    if (!same(source)) {
      request.complaint =
        "every plane must cover the output's rectangle, unpadded";
      return false;
    }
    const time = request.time;
    const epoch = request.resetEpoch;
    const advancing =
      Number.isNaN(request.playheadTime) || request.playheadTime === time;
    const keyBase = `${request.instance}.taa.${w}x${h}`;
    const zero = gpu.keep(
      `${keyBase}.zero`,
      null,
      w * h * PIXEL_BYTES,
    ) as GPUBuffer;
    const zeroPicture = { ...target, buffer: zero };
    const motionIn = request.input("Source", "Backward")?.buffer;
    const motion = same(motionIn) ? motionIn : zeroPicture;

    // The frame before, when the host had it (not clamped to this one).
    const prevColour = request.inputAt("Source", time - 1);
    const real = !!prevColour && prevColour.asked === undefined;
    const prevMotionPlane = real
      ? request.inputAt("Source", time - 1, "Backward")?.buffer
      : undefined;
    const prevMotion = same(prevMotionPlane) ? prevMotionPlane : null;

    const historyBuffer = gpu.keep(
      `${keyBase}.history`,
      null,
      w * h * PIXEL_BYTES,
    ) as GPUBuffer;
    const counts = [0, 1].map(
      (k) => gpu.keep(`${keyBase}.count${k}`, null, w * h * 4) as GPUBuffer,
    );
    const tag = this.tags.get(request.instance);
    const own =
      !!tag &&
      tag.time === time - 1 &&
      tag.epoch === epoch &&
      tag.width === w &&
      tag.height === h;
    let mode = 0;
    let history: FxBuffer = zeroPicture;
    if (own) {
      mode = 1;
      history = { ...target, buffer: historyBuffer };
    } else if (real && same(prevColour?.buffer)) {
      mode = 2;
      history = prevColour.buffer;
    }
    this.used.set(
      request.instance,
      mode === 1 ? "own" : mode === 2 ? "previous" : "none",
    );
    const parity = own ? (tag as HistoryTag).parity : 0;
    const p = request.params;
    const speed = Math.max(paramNumber(p, "speed", 2), 0.01);
    const u = UniformWriter.for(taaModule).setAll({
      width: w,
      height: h,
      stride: target.stride,
      historyMode: mode,
      prevMotionValid: prevMotion ? 1 : 0,
      clipMode: paramNumber(p, "rejection", 0) === 1 ? 1 : 0,
      maxSamples: Math.max(paramNumber(p, "samples", 16), 0),
      movingSamples: Math.max(paramNumber(p, "movingSamples", 8), 0),
      gammaStill: Math.max(paramNumber(p, "gammaStill", 2.5), 0),
      gammaMoving: Math.max(paramNumber(p, "gammaMoving", 1.25), 0),
      velocityScale: 1 / speed,
      softness: Math.max(paramNumber(p, "softness", 4), 0),
      motionTolerance: Math.max(paramNumber(p, "motionTolerance", 1), 0),
      resampleBlur: Math.max(paramNumber(p, "resampleBlur", 0), 0),
    });
    const ok = gpu.run(
      gpu.load(taaModule, "taaMain"),
      [w, h, 1],
      {
        src: source,
        motion,
        history,
        prevMotion: prevMotion ?? motion,
        countIn: counts[parity],
        countOut: counts[1 - parity],
        dst: target,
      },
      u,
    );
    if (!ok) return false;
    const sharpen = Math.max(paramNumber(p, "sharpen", 0), 0);
    if (advancing) {
      // The answer kept for the next frame (in order, the usual case).
      gpu
        .commandEncoder()
        .copyBufferToBuffer(
          target.buffer,
          0,
          historyBuffer,
          0,
          w * h * PIXEL_BYTES,
        );
      this.tags.set(request.instance, {
        time,
        epoch,
        width: w,
        height: h,
        parity: 1 - parity,
      });
    }
    if (sharpen > 0) {
      // The answer kept above; the picture shown sharpened from a copy.
      const answer = gpu.scratch(w, h);
      gpu
        .commandEncoder()
        .copyBufferToBuffer(
          target.buffer,
          0,
          answer.buffer,
          0,
          w * h * PIXEL_BYTES,
        );
      const ok2 = gpu.run(
        gpu.load(taaModule, "taaSharpen"),
        [w, h, 1],
        { src: answer, dst: target },
        UniformWriter.for(taaModule).setAll({
          width: w,
          height: h,
          stride: target.stride,
          softness: Math.min(sharpen, 2),
        }),
      );
      gpu.release(answer);
      if (!ok2) return false;
    }
    return true;
  }
}
