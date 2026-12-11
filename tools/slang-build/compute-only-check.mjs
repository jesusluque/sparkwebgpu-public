// Compiles the compact path's modules as a compute-only host builds them
// (openFXplayer for Argonaut, thread DH): slangc with -DCOMPACT_COMPUTE_ONLY
// to WGSL and to Metal, every compute entry left in the file, and checks what
// such a host needs of the result:
//   - no texture, sampler or storage texture among the parameters;
//   - one ConstantBuffer, laid out after every buffer (in Metal its
//     [[buffer(n)]] is the highest index: the host binds the buffers in order
//     and the cbuffer at index = their count);
// and compiles compact_draw.slang on its own (a probe kernel with its own
// cbuffer and buffers, as a tile rasterizer would import it).
//
//   node tools/slang-build/compute-only-check.mjs           check, print each entry's buffers
//   node tools/slang-build/compute-only-check.mjs --quiet   check only
//
// Exits non-zero on a failure. Skipped (exit 0) when slangc is not found.

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { findEntries, findSlangc } from "./index.mjs";

const ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
const SLANG_DIR = path.join(ROOT, "slang");
export const DEFINE = "COMPACT_COMPUTE_ONLY";
export const MODULES = [
  "athenea_adapter/compact.slang",
  "athenea_adapter/env.slang",
];

/** The source as the preprocessor sees it with `defines` set (#ifdef,
 * #ifndef, #else and #endif only: what these files use). */
export function preprocess(source, defines) {
  const out = [];
  const stack = [];
  for (const line of source.split("\n")) {
    const m = /^\s*#\s*(ifdef|ifndef|else|endif)\b\s*(\w*)/.exec(line);
    if (m) {
      const [, d, name] = m;
      if (d === "ifdef" || d === "ifndef") {
        const on = defines.has(name) === (d === "ifdef");
        stack.push({ on, parent: stack.every((s) => s.on) });
      } else if (d === "else") {
        const top = stack[stack.length - 1];
        top.on = !top.on;
      } else {
        stack.pop();
      }
      out.push("");
      continue;
    }
    out.push(stack.every((s) => s.on) ? line : "");
  }
  return out.join("\n");
}

function slangc(exe, file, entries, target, out, json) {
  const args = [file, "-target", target, "-I", SLANG_DIR, "-D", DEFINE];
  for (const e of entries) args.push("-entry", e.name, "-stage", e.stage);
  args.push("-o", out);
  if (json) args.push("-reflection-json", json);
  try {
    execFileSync(exe, args, { stdio: ["ignore", "pipe", "pipe"] });
  } catch (err) {
    const msg = `${err.stderr ?? ""}${err.stdout ?? ""}`;
    throw new Error(`slangc -target ${target} failed on ${file}:\n${msg}`);
  }
}

/** Each [[kernel]]'s parameters in Metal: name -> [{name, kind, index}]. */
export function metalKernels(metal) {
  const kernels = {};
  for (const m of metal.matchAll(
    /\[\[kernel\]\]\s+void\s+(\w+)\(([^{]*)\)\s*\{/g,
  )) {
    const params = [];
    for (const p of m[2].matchAll(
      /(\w+)\s*\[\[(buffer|texture|sampler)\((\d+)\)\]\]/g,
    )) {
      params.push({
        name: p[1].replace(/_\d+$/, ""),
        kind: p[2],
        index: +p[3],
      });
    }
    kernels[m[1]] = params.sort((a, b) => a.index - b.index);
  }
  return kernels;
}

const PROBE = `
import athenea_adapter.compact_draw;

struct ProbeParams { float maxStdDev; float falloff; float minAlpha; float maxPixelRadius;
                     float blurAmount; uint envBaseSide; uint sharpBase; uint pad0; };
StructuredBuffer<uint>   draw;
StructuredBuffer<uint>   sharpIn;
StructuredBuffer<uint>   envTexels;
RWStructuredBuffer<float4> out;
ConstantBuffer<ProbeParams> probe;

[shader("compute")]
[numthreads(64, 1, 1)]
void probeCompactDraw(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    const CompactDrawSplat s = compactDrawDecode(draw[4u * i], draw[4u * i + 1u], draw[4u * i + 2u],
                                                 draw[4u * i + 3u], probe.maxStdDev, probe.falloff,
                                                 probe.minAlpha, probe.maxPixelRadius, probe.blurAmount);
    const float a = compactDrawAlpha(s.alpha, 0.25, probe.falloff);
    const float3 sharp = compactDrawSharp(sharpIn, i, probe.sharpBase, s.extent * 0.5, envTexels,
                                          probe.envBaseSide);
    out[i] = s.visible ? float4(s.rgb + sharp, a) : float4(s.centre, s.axis1);
}
`;

export function check({ quiet = false } = {}) {
  const exe = findSlangc();
  if (!exe) {
    if (!quiet) console.log("compute-only-check: slangc not found, skipped");
    return { skipped: true };
  }
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "slang-compute-only-"));
  const report = {};
  try {
    for (const rel of MODULES) {
      const file = path.join(SLANG_DIR, rel);
      const source = preprocess(
        fs.readFileSync(file, "utf8"),
        new Set([DEFINE]),
      );
      const entries = findEntries(source);
      const stages = new Set(entries.map((e) => e.stage));
      if (stages.size !== 1 || !stages.has("compute")) {
        throw new Error(
          `${rel}: entries other than compute under ${DEFINE}: ${[...stages]}`,
        );
      }
      const wgsl = path.join(tmp, "out.wgsl");
      slangc(exe, file, entries, "wgsl", wgsl);
      const metal = path.join(tmp, "out.metal");
      const json = path.join(tmp, "out.json");
      slangc(exe, file, entries, "metal", metal, json);
      const params = JSON.parse(fs.readFileSync(json, "utf8")).parameters ?? [];
      const bad = params.filter(
        (p) =>
          p.type?.kind === "samplerState" || p.type?.baseShape === "texture2D",
      );
      if (bad.length) {
        throw new Error(
          `${rel}: textures/samplers under ${DEFINE}: ${bad.map((p) => p.name)}`,
        );
      }
      const cbuffers = params.filter((p) => p.type?.kind === "constantBuffer");
      if (cbuffers.length !== 1) {
        throw new Error(
          `${rel}: ${cbuffers.length} cbuffers under ${DEFINE}: ${cbuffers.map((p) => p.name)}`,
        );
      }
      const cb = cbuffers[0];
      const buffers = params.filter((p) => p !== cb);
      const cbIndex = cb.binding?.index ?? 0;
      const late = buffers.filter((p) => (p.binding?.index ?? 0) >= cbIndex);
      if (late.length || cbIndex !== buffers.length) {
        throw new Error(
          `${rel}: ${cb.name} at buffer(${cbIndex}) with ${buffers.length} buffers; after it: ${late.map((p) => p.name)}`,
        );
      }
      // Each entry alone: its signature then lists the buffers it uses (at
      // the indices the whole file's layout gives them).
      const kernels = {};
      for (const e of entries) {
        const one = path.join(tmp, `${e.name}.metal`);
        slangc(exe, file, [e], "metal", one);
        Object.assign(kernels, metalKernels(fs.readFileSync(one, "utf8")));
      }
      for (const [name, ps] of Object.entries(kernels)) {
        const last = ps[ps.length - 1];
        if (ps.some((p) => p.kind !== "buffer")) {
          throw new Error(`${rel}: ${name} binds a texture or sampler`);
        }
        if (ps.some((p) => p.name === cb.name) && last.name !== cb.name) {
          throw new Error(`${rel}: ${name}: ${cb.name} is not the last buffer`);
        }
      }
      report[rel] = {
        cbuffer: `${cb.name}@${cbIndex}`,
        buffers: buffers.map((p) => `${p.name}@${p.binding?.index}`),
        kernels: Object.fromEntries(
          Object.entries(kernels).map(([k, ps]) => [
            k,
            ps.map((p) => `${p.name}@${p.index}`),
          ]),
        ),
      };
    }
    const probe = path.join(tmp, "probe.slang");
    fs.writeFileSync(probe, PROBE);
    const entry = [{ name: "probeCompactDraw", stage: "compute" }];
    for (const target of ["wgsl", "metal"]) {
      slangc(exe, probe, entry, target, path.join(tmp, `probe.${target}`));
    }
    report["athenea_adapter/compact_draw.slang"] =
      "compiles alone (wgsl, metal)";
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
  if (!quiet) console.log(JSON.stringify(report, null, 2));
  return { skipped: false, report };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  try {
    check({ quiet: process.argv.includes("--quiet") });
  } catch (err) {
    console.error(err.message);
    process.exit(1);
  }
}
