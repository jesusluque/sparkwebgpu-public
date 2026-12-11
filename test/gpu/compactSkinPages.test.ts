// A skinned zonal paged tree on the compact path (thread DD), opt-in:
//
//   COMPACT_SKIN_PAGES=<file.athc> (usd-athc --tree ... --pages
//     --compact-zonal, athenea's sparrow tree) COMPACT_SKIN_CLIPS=<dir of
//     ATCL clips> npx vitest run test/gpu/compactSkinPages.test.ts
//
// The streamer reads only tier 4 (CMPC) into its page pool; the cut, every
// page resident at a fine tau, is posed by CompactRelitPath.setSkin at a few
// times of a clip and drawn, against today's skinned relit path
// (WgpuSplatRenderer + atheneaSkinPlugin + atheneaRelightPlugin) on the
// same nodes decoded from tiers 1-3 of the same file (float images), and
// the bind pose against the bind pose.

import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import {
  type AthcSkeleton,
  type AthcV3Layout,
  decodeAthcClip,
} from "../../src/athc";
import { GpuSplatSource } from "../../src/webgpu/GpuSplatSource";
import { WgpuSplatRenderer } from "../../src/webgpu/WgpuSplatRenderer";
import {
  CompactRelitPath,
  compactSkinRows,
  encodeCompact,
} from "../../src/webgpu/athenea/compact";
import {
  CompactBandStreamer,
  type CompactPiece,
  type LodCall,
} from "../../src/webgpu/athenea/compactPages";
import { atheneaRelightPlugin } from "../../src/webgpu/athenea/relightPlugin";
import {
  atheneaSkinPlugin,
  atheneaSkinPose,
} from "../../src/webgpu/athenea/skinPlugin";
import { AttribPool, attribWords } from "../../src/webgpu/attributes/schema";
import { PluginHost } from "../../src/webgpu/plugins";
import { makeLodCall } from "../unit/compactLod";
import { compare, readImage } from "./compactHarness";
import { wideDevice } from "./device";

const FILE = process.env.COMPACT_SKIN_PAGES ?? "";
const CLIPS = process.env.COMPACT_SKIN_CLIPS ?? "";
const available = Boolean(FILE) && existsSync(FILE);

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

describe.skipIf(!wideDevice || !available)(
  "a skinned zonal paged tree on the compact path (COMPACT_SKIN_PAGES)",
  () => {
    const d = wideDevice as GPUDevice;
    it("draws its posed cut as today's skinned path draws those nodes", async () => {
      const wasm = (await vi.importActual(
        "../../rust/spark-rs/pkg/spark_rs.js",
      )) as typeof import("spark-rs");
      wasm.initSync({
        module: readFileSync(
          new URL("../../rust/spark-rs/pkg/spark_rs_bg.wasm", import.meta.url),
        ),
      });
      const lod: LodCall = makeLodCall(wasm);
      const bytes = new Uint8Array(readFileSync(FILE));
      const prefix = bytes.slice(
        0,
        wasm.athc_prefix_bytes(bytes.slice(0, 256)),
      );
      const io = { ranges: 0, bytes: 0 };
      const piece: CompactPiece = {
        name: "sparrow",
        layout: wasm.athc_layout(prefix, bytes.length) as AthcV3Layout,
        prefix,
        read: async (offset, n) => {
          io.ranges += 1;
          io.bytes += n;
          return bytes.slice(offset, offset + n);
        },
      };
      const skeleton = wasm.athc_skeleton(bytes) as AthcSkeleton;
      // The clip: COMPACT_SKIN_CLIPS' first ATCL (else the file's own).
      let clip = skeleton.clips[0];
      if (CLIPS && existsSync(CLIPS)) {
        const f = readdirSync(CLIPS)
          .filter((x) => x.includes(".atcl"))
          .sort();
        const want = process.env.COMPACT_SKIN_CLIP;
        const name = f.find((x) => want && x.startsWith(want)) ?? f[0];
        clip = (
          await decodeAthcClip(new Uint8Array(readFileSync(join(CLIPS, name))))
        ).clip;
        skeleton.clips = [clip, ...skeleton.clips];
      }
      const pages = piece.layout.pages?.length ?? 0;
      const W = 640;
      const H = 480;
      const cam = new THREE.PerspectiveCamera(40, W / H, 0.005, 60);
      cam.coordinateSystem = THREE.WebGPUCoordinateSystem;
      cam.up.set(0, 0, 1);
      cam.position.set(0.38, -0.48, 0.2);
      cam.lookAt(new THREE.Vector3(0, 0.02, 0.03));
      cam.updateProjectionMatrix();
      cam.updateMatrixWorld();
      const tau = Number(process.env.COMPACT_SKIN_TAU) || 0.25;
      const s = new CompactBandStreamer(d, [piece], {
        slots: pages + 2,
        tau,
        tauToFit: false,
        gunzip: async (b: Uint8Array) => new Uint8Array(gunzipSync(b)),
        lod,
        foveation: null,
        // COMPACT_SKIN_NODES=1: the node pool (CMPC v4 runs: athc-convert
        // --compact-runs), the drawn cut's records only.
        ...(process.env.COMPACT_SKIN_NODES === "1"
          ? {
              nodePool: {
                capacity: 65536,
                decodedPages: 64,
                inflatedRuns: 4096,
              },
            }
          : {}),
      });
      await s.init();
      expect(s.skinned).toBe(true);
      const image = sky();
      const path = new CompactRelitPath(d, { hdri: image, stableOrder: true });
      path.setPagedCloud(s.pool);
      for (let k = 0; k < 200; k++) {
        const asked = s.stats.pagesRequested;
        await s.update(cam, H, path);
        if (!s.busy && s.stats.pagesRequested === asked) break;
        await s.idle();
      }
      // The node pool's records may land an update after their pages.
      for (let k = 0; k < 20 && (s.stats.missing > 0 || s.busy); k++) {
        await s.update(cam, H, path);
        await s.idle();
      }
      process.stderr.write(
        `COMPACT_SKIN_STATS ${JSON.stringify({ missing: s.stats.missing, noSlot: s.stats.noSlot, substituted: s.stats.substituted, inFlight: s.stats.inFlight, cut: s.stats.cut })}\n`,
      );
      // The sort's slots for the cut (compact-car.js does this each update).
      path.fitCapacity(Math.max(s.stats.cut, 1024), 0.15);
      const cut = [...s.drawList];
      const nodes = cut.map(
        (i) => s.nodeOf(i) as { page: number; node: number },
      );
      const n = nodes.length;
      const rows = piece.layout.pages ?? [];
      // The same nodes from tiers 1-3 (the whole tree decoded).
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
      const pick = (src: ArrayLike<number>, per: number) => {
        const out = new Uint32Array(n * per);
        nodes.forEach(({ page, node }, k) => {
          const i = rows[page].first + node;
          for (let c = 0; c < per; c++) out[per * k + c] = src[per * i + c];
        });
        return out;
      };
      const pool = new AttribPool(n);
      for (const [k, spec] of dec.attribSpecs.entries()) {
        if (
          ![
            "normalOct",
            "pbr",
            "lobes",
            "shadowBits",
            "transfer",
            "skinInfluences",
            "skinGradients",
          ].includes(spec.name)
        )
          continue;
        const per = spec.packed ? attribWords(spec as never) : spec.components;
        pool.setColumn({
          spec: spec as never,
          words: pick(dec.attribColumns[k], per),
        });
      }
      const ext0 = pick(dec.ext0, 4);
      const ext1 = pick(dec.ext1, 4);
      // The same nodes as a resident compact cloud (debug: paged against resident).
      let resident: CompactRelitPath | null = null;
      if (process.env.COMPACT_SKIN_DEBUG) {
        const colOf = (name: string) => {
          const k = dec.attribSpecs.findIndex((x) => x.name === name);
          const spec = dec.attribSpecs[k];
          return pick(
            dec.attribColumns[k],
            spec.packed ? attribWords(spec as never) : spec.components,
          );
        };
        const inf = colOf("skinInfluences");
        const gr = colOf("skinGradients");
        const skinW = new Uint32Array(7 * n);
        for (let i = 0; i < n; i++) {
          skinW.set(inf.subarray(4 * i, 4 * i + 4), 7 * i);
          skinW.set(gr.subarray(3 * i, 3 * i + 3), 7 * i + 4);
        }
        const lobes = new Uint32Array(3 * n);
        for (let i = 0; i < n; i++)
          lobes.set([0xffffffff, 0x40200000, 0], 3 * i);
        const cloudR = encodeCompact({
          count: n,
          ext0,
          ext1,
          normalOct: colOf("normalOct"),
          pbr: colOf("pbr"),
          lobes,
          shadowBits: colOf("shadowBits"),
          q8: new Uint32Array(0),
          basis: new Float32Array(0),
          clusters: 0,
          transferZonal: colOf("transfer"),
          skin: skinW,
          skinStride: 7,
        });
        resident = new CompactRelitPath(d, { hdri: sky(), stableOrder: true });
        resident.setCloud(cloudR);
      }
      // Today's path on them.
      const color = d.createTexture({
        size: [W, H],
        format: "rgba16float",
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const ctex = d.createTexture({
        size: [W, H],
        format: "rgba16float",
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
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
          get: (r: object) =>
            r === tgt.texture ? { texture: color } : undefined,
        },
      };
      const src = GpuSplatSource.fromExt(d, ext0, ext1, n, {
        lodOpacity: true,
      });
      src.attribs = pool;
      const splats = new WgpuSplatRenderer(fakeRenderer as never, {
        depthTest: false,
        alwaysGenerate: true,
        ...(process.env.COMPACT_SKIN_DEBUG ? { projectOnce: true } : {}),
      });
      const host = new PluginHost({
        capabilities: splats.capabilities,
        tier: 2,
      });
      const relight = atheneaRelightPlugin({ hdri: image });
      const skin = atheneaSkinPlugin({
        skeleton,
        playing: false,
        time: clip.times[0],
      });
      host.register(skin).register(relight).attach(splats);
      splats.add(src);
      await host.ready();
      const clear = (tex: GPUTexture) => {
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
      };
      const m = clip.times.length;
      const times: (number | null)[] = [
        null,
        clip.times[0],
        clip.times[Math.floor(m / 3)],
        clip.times[Math.floor((2 * m) / 3)],
      ];
      const out: Record<string, unknown>[] = [];
      let bindRef: Float32Array | null = null;
      for (const t of times) {
        skin.set(
          t === null ? { bindPose: true } : { bindPose: false, time: t },
        );
        for (let k = 0; k < 3; k++) {
          splats.render(cam, tgt);
          await d.queue.onSubmittedWorkDone();
        }
        clear(color);
        splats.render(cam, tgt);
        await d.queue.onSubmittedWorkDone();
        const ref = await readImage(d, color);
        if (t === null) bindRef = ref;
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
          path.render(e, cam, ctex.createView(), "rgba16float", W, H, {
            clear: { r: 0, g: 0, b: 0, a: 0 },
          });
          path.registry.submit(e.finish());
          await d.queue.onSubmittedWorkDone();
        }
        const got = await readImage(d, ctex);
        let residentVs: unknown = null;
        if (resident) {
          resident.setSkin(
            t === null
              ? null
              : compactSkinRows(
                  atheneaSkinPose(skeleton, 0, t),
                  skeleton.geomBind as unknown as number[],
                ),
          );
          for (let k = 0; k < 2; k++) {
            const e = d.createCommandEncoder();
            resident.render(e, cam, ctex.createView(), "rgba16float", W, H, {
              clear: { r: 0, g: 0, b: 0, a: 0 },
            });
            resident.registry.submit(e.finish());
            await d.queue.onSubmittedWorkDone();
          }
          const r = await readImage(d, ctex);
          residentVs = { ref: compare(r, ref), paged: compare(got, r) };
        }
        if (process.env.COMPACT_SKIN_DEBUG) {
          // The posed centres: today's (the source, posed in place) and the
          // compact path's (colours' places), on screen.
          const staging = d.createBuffer({
            size: src.src.size,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
          const e = d.createCommandEncoder();
          e.copyBufferToBuffer(src.src, 0, staging, 0, src.src.size);
          d.queue.submit([e.finish()]);
          await staging.mapAsync(GPUMapMode.READ);
          const f = new Float32Array(staging.getMappedRange().slice(0));
          staging.unmap();
          staging.destroy();
          path.setDrawList(null);
          const pc = await path.colours(cam, W, H);
          path.setDrawList(s.drawList);
          const v = new THREE.Vector3();
          let worst = 0;
          let sum = 0;
          let cnt = 0;
          const ex: unknown[] = [];
          for (let k = 0; k < n; k += 13) {
            v.set(f[8 * k], f[8 * k + 1], f[8 * k + 2]).project(cam);
            const x = ((v.x + 1) / 2) * W;
            const y = ((1 - v.y) / 2) * H;
            const i = cut[k];
            if (pc.shapes[4 * i + 3] === 0) continue;
            const dd = Math.hypot(
              pc.places[4 * i] - x,
              pc.places[4 * i + 1] - y,
            );
            sum += dd;
            cnt++;
            if (dd > worst) worst = dd;
            if (dd > 5 && ex.length < 5)
              ex.push({
                k,
                node: nodes[k],
                ref: [x, y],
                got: [pc.places[4 * i], pc.places[4 * i + 1]],
              });
          }
          {
            const relit = relight.relitBufferOf(splats.meshes[0]) as GPUBuffer;
            const st = d.createBuffer({
              size: relit.size,
              usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            const e2 = d.createCommandEncoder();
            e2.copyBufferToBuffer(relit, 0, st, 0, relit.size);
            d.queue.submit([e2.finish()]);
            await st.mapAsync(GPUMapMode.READ);
            const all = new Float32Array(st.getMappedRange().slice(0));
            st.unmap();
            st.destroy();
            const stride = 4 * relight.relitStrideOf(splats.meshes[0]);
            const by = { lod: [0, 0, 0, 0], leaf: [0, 0, 0, 0] };
            const half = (h: number) => THREE.DataUtils.fromHalfFloat(h);
            for (let k = 0; k < n; k++) {
              const i = cut[k];
              const a0 = half(ext0[4 * k + 3] & 0xffff);
              const key = a0 > 1 ? "lod" : "leaf";
              for (let c = 0; c < 3; c++) {
                const g = pc.colours[4 * i + c];
                const r = all[k * stride + c];
                by[key][0] += (g - r) ** 2;
                by[key][1] += r * r;
                by[key][2] += g;
                by[key][3] += r;
              }
            }
            process.stderr.write(
              `COMPACT_SKIN_DEBUG colours ${JSON.stringify(Object.fromEntries(Object.entries(by).map(([k, v]) => [k, { relMSE: v[0] / v[1], ratio: v[2] / v[3] }])))}\n`,
            );
          }
          {
            const internals = splats as unknown as {
              projected: GPUBuffer;
              sorter: { drawArgs: GPUBuffer };
            };
            const pr = internals.projected;
            const st = d.createBuffer({
              size: pr.size,
              usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            const ar = d.createBuffer({
              size: 16,
              usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            const e3 = d.createCommandEncoder();
            e3.copyBufferToBuffer(pr, 0, st, 0, pr.size);
            e3.copyBufferToBuffer(internals.sorter.drawArgs, 0, ar, 0, 16);
            d.queue.submit([e3.finish()]);
            await st.mapAsync(GPUMapMode.READ);
            await ar.mapAsync(GPUMapMode.READ);
            const rec = st.getMappedRange().slice(0);
            const count = new Uint32Array(ar.getMappedRange().slice(0))[1];
            st.unmap();
            ar.unmap();
            st.destroy();
            ar.destroy();
            const ff = new Float32Array(rec);
            const uu = new Uint32Array(rec);
            const shp = new Float32Array(4 * n);
            for (let slot = 0; slot < count; slot++) {
              const b0 = 16 * slot;
              if (uu[b0 + 12] === 0) continue;
              const j = uu[b0 + 13];
              if (j >= n) continue;
              shp[4 * j] = Math.hypot(ff[b0 + 8], ff[b0 + 9]);
              shp[4 * j + 1] = Math.hypot(ff[b0 + 10], ff[b0 + 11]);
              shp[4 * j + 2] = ff[b0 + 7];
              shp[4 * j + 3] = ff[b0 + 12];
            }
            const agg = [0, 0, 0, 0, 0, 0];
            let onlyR = 0;
            let onlyG = 0;
            const ex2: unknown[] = [];
            for (let k = 0; k < n; k++) {
              const i = cut[k];
              const gz = pc.shapes[4 * i + 3] === 0;
              const rz = shp[4 * k + 3] === 0;
              if (gz !== rz) {
                if (gz) onlyR++;
                else onlyG++;
                continue;
              }
              if (gz) continue;
              agg[0] += pc.shapes[4 * i] * pc.shapes[4 * i + 1];
              agg[1] += shp[4 * k] * shp[4 * k + 1];
              agg[2] += pc.shapes[4 * i + 2];
              agg[3] += shp[4 * k + 3];
              agg[4] += 1;
              if (
                ex2.length < 4 &&
                Math.abs(
                  (pc.shapes[4 * i] * pc.shapes[4 * i + 1]) /
                    Math.max(shp[4 * k] * shp[4 * k + 1], 1e-9) -
                    1,
                ) > 0.3
              )
                ex2.push({
                  k,
                  got: [...pc.shapes.subarray(4 * i, 4 * i + 4)],
                  ref: [...shp.subarray(4 * k, 4 * k + 4)],
                });
            }
            process.stderr.write(
              `COMPACT_SKIN_DEBUG shapes area ratio ${(agg[0] / agg[1]).toFixed(4)} alpha ${(agg[2] / agg[4]).toFixed(4)} vs ${(agg[3] / agg[4]).toFixed(4)} onlyRef ${onlyR} onlyGot ${onlyG} ${JSON.stringify(ex2)}\n`,
            );
          }
          for (const k of [36, 37, 38]) {
            const hf = (h: number) => THREE.DataUtils.fromHalfFloat(h);
            const w = ext1.subarray(4 * k, 4 * k + 4);
            process.stderr.write(
              `COMPACT_SKIN_DEBUG node ${JSON.stringify(nodes[k])} ref ln ${[hf(w[1] >>> 16), hf(w[2] & 0xffff), hf(w[2] >>> 16)]} quat ${w[3]}\n`,
            );
          }
          process.stderr.write(
            `COMPACT_SKIN_DEBUG t ${t} centres px mean ${(sum / cnt).toFixed(3)} worst ${worst.toFixed(2)} ${JSON.stringify(ex)}\n`,
          );
        }
        out.push({
          t,
          image: compare(got, ref),
          againstBind: t !== null && bindRef ? compare(got, bindRef) : null,
          residentVs,
        });
      }
      process.stderr.write(
        `COMPACT_SKIN_PAGES ${JSON.stringify({ pages, resident: s.stats.residentPages, cut: n, tau: s.stats.tau, clip: clip.name, io, out })}\n`,
      );
      for (const r of out as { image: { relMSE: number; ratio: number } }[]) {
        expect(r.image.relMSE).toBeLessThan(5e-3);
        expect(Math.abs(r.image.ratio - 1)).toBeLessThan(0.02);
      }
      host.detach();
      splats.dispose();
      path.dispose();
      s.dispose();
      color.destroy();
      ctex.destroy();
    }, 1_200_000);
  },
);
