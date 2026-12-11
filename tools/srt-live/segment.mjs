// Copyright (c) 2026 jesus luque.
//
// VOD segmenter for an .athv ladder (FORMAT.md, athenea-renders/web-sparrow):
// cuts every rendition at its geometry key frames into segments of about a
// second and writes them, with an index, for plain HTTP from static hosting
// (an adaptive stream as HLS does it, the player's ?ladder= mode).
//
//   node tools/srt-live/segment.mjs --out <dir> [--target 1] r0.athv r1.athv ...
//
// Renditions are given best first (r0 the best), as athenea numbers them.
// Each segment starts at a frame whose every picture is an IDR (flags bit 0)
// and, with a geometry layer (§8c), a geometry key (flags bit 1), so it decodes
// from its start; a cut is made only where every rendition has such a frame,
// so all renditions share the same segment boundaries and a player switches
// between any two at any boundary. A tail shorter than half the target joins
// the segment before it.
//
// Output:
//   <out>/index.json            the ladder (below)
//   <out>/r<id>/s<NNN>.athvs    a segment: its records back to back, as in the
//                               file after the 128-byte header (no header)
//
// index.json: { format: "athv-ladder", version: 1, fps: {num, den}, frames,
// duration, maxGaussians, segments: [{ start, frames, duration }], renditions:
// [{ id, label, gaussians, maxGaussians, bandwidth (peak segment bit/s),
// averageBandwidth (bit/s), header (the file's 128 bytes, base64), segments:
// [{ url, bytes }] }] } -- renditions best first, segment k of every
// rendition covering the same frames (segments[k]).
import fs from "node:fs";
import path from "node:path";
import { readPicture, splitFile } from "../../examples/webgpu/athv-player.js";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const k = args.indexOf(`--${name}`);
  if (k < 0) return fallback;
  const v = args[k + 1];
  args.splice(k, 2);
  return v;
};
const out = opt("out");
const target = Number(opt("target", 1));
const files = args;
if (!out || files.length === 0) {
  console.error(
    "usage: node segment.mjs --out <dir> [--target seconds] r0.athv r1.athv ...",
  );
  process.exit(1);
}

const renditions = files.map((file) => {
  const bytes = new Uint8Array(fs.readFileSync(file));
  const { header, records } = splitFile(bytes);
  if (header.magic !== "ATHV" || header.version !== 2)
    throw new Error(`${file}: not an .athv version 2`);
  // Frames by source index, in file order.
  const frames = new Map();
  for (const rec of records) {
    const r = readPicture(rec);
    if (r.type !== 0) continue;
    if (!frames.has(r.source))
      frames.set(r.source, {
        records: [],
        bytes: 0,
        start: true,
        gaussians: r.sourceSplats,
      });
    const f = frames.get(r.source);
    f.records.push(rec);
    f.bytes += rec.byteLength;
    // A frame starts a segment when all its pictures decode alone.
    const idr = (r.flags & 1) !== 0 && r.parameterSets >= 3;
    const geometryKey = !header.geometry || (r.flags & 2) !== 0;
    if (!idr || !geometryKey) f.start = false;
  }
  return { file, bytes, header, frames };
});

const first = renditions[0].header;
const fps = first.rateNum / first.rateDen;
const count = first.frames;
for (const r of renditions) {
  const h = r.header;
  if (
    h.rateNum !== first.rateNum ||
    h.rateDen !== first.rateDen ||
    h.frames !== count
  )
    throw new Error(
      `${r.file}: rate or length differs from ${renditions[0].file}`,
    );
  for (let k = 0; k < count; k++)
    if (!r.frames.has(k)) throw new Error(`${r.file}: frame ${k} missing`);
}

// Boundaries: frames where every rendition can start, cut about every `target` s.
const startable = (k) => renditions.every((r) => r.frames.get(k).start);
if (!startable(0)) throw new Error("frame 0 is not a key in every rendition");
const each = Math.max(1, Math.round(target * fps));
const cuts = [0];
for (let k = 1; k < count; k++)
  if (startable(k) && k - cuts[cuts.length - 1] >= each) cuts.push(k);
// A short tail joins the segment before it.
if (cuts.length > 1 && count - cuts[cuts.length - 1] < each / 2) cuts.pop();
const segments = cuts.map((start, i) => {
  const frames = (cuts[i + 1] ?? count) - start;
  return { start, frames, duration: frames / fps };
});

fs.mkdirSync(out, { recursive: true });
const index = {
  format: "athv-ladder",
  version: 1,
  fps: { num: first.rateNum, den: first.rateDen },
  frames: count,
  duration: count / fps,
  maxGaussians: 0,
  segments,
  renditions: [],
};
for (const r of renditions) {
  const id = r.header.rendition;
  const dir = `r${id}`;
  fs.mkdirSync(path.join(out, dir), { recursive: true });
  let maxGaussians = 0;
  let total = 0;
  let peak = 0;
  const list = segments.map((s, i) => {
    const parts = [];
    for (let k = s.start; k < s.start + s.frames; k++) {
      const f = r.frames.get(k);
      maxGaussians = Math.max(maxGaussians, f.gaussians);
      parts.push(...f.records);
    }
    const size = parts.reduce((a, p) => a + p.byteLength, 0);
    const data = new Uint8Array(size);
    let at = 0;
    for (const p of parts) {
      data.set(p, at);
      at += p.byteLength;
    }
    const url = `${dir}/s${String(i).padStart(3, "0")}.athvs`;
    fs.writeFileSync(path.join(out, url), data);
    total += size;
    peak = Math.max(peak, (size * 8) / s.duration);
    return { url, bytes: size };
  });
  // The label: the file's name says the rung (r0_150k_... -> 150k), else the count.
  const named = path.basename(r.file).match(/^r\d+_(\d+k)_/);
  index.renditions.push({
    id,
    label: named ? named[1] : `${Math.round(maxGaussians / 1000)}k`,
    gaussians: maxGaussians,
    maxGaussians,
    bandwidth: Math.round(peak),
    averageBandwidth: Math.round((total * 8) / index.duration),
    header: Buffer.from(r.bytes.subarray(0, 128)).toString("base64"),
    segments: list,
  });
  index.maxGaussians = Math.max(index.maxGaussians, maxGaussians);
  console.log(
    `r${id}: ${list.length} segments, ${(total / 1e6).toFixed(1)} MB, ` +
      `${((total * 8) / index.duration / 1e6).toFixed(1)} Mbit/s average, ${(peak / 1e6).toFixed(1)} peak, ` +
      `${maxGaussians} gaussians`,
  );
}
fs.writeFileSync(
  path.join(out, "index.json"),
  `${JSON.stringify(index, null, 1)}\n`,
);
console.log(
  `${segments.length} segments: ${segments.map((s) => `${s.start}+${s.frames}`).join(" ")} -> ${out}/index.json`,
);
