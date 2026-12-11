// Player of athenea's .athv streams (FORMAT.md in athenea-renders/web-sparrow):
// gaussians carried as planes of HEVC pictures. Each picture record is
// decoded by WebCodecs (Annex B, parameter sets in band), its luma copied out
// exactly (VideoFrame.copyTo; full range is bit-exact on Safari), its side
// payload (block boxes, position high parts) inflated, and a compute kernel
// turns the planes into ext splats (slang/core/ext.slang's layout) that
// WgpuSplatRenderer draws. A frame is drawn once all its pictures are in.

const PREFIX = 28;
const TYPE_PICTURE = 0;
const TYPE_MANIFEST = 1;
const TILE_W = 512;
const MAX_ATTRIBS = 64;

/** The fixed prefix of every message (FORMAT.md §0). */
export function readPrefix(view) {
  const magic = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3),
  );
  return {
    magic,
    type: view.getUint16(4, true),
    rendition: view.getUint16(6, true),
    frame: view.getUint32(8, true),
    ptpNs: view.getBigUint64(12, true),
    bytes: view.getUint32(20, true),
    version: view.getUint16(24, true),
    flags: view.getUint16(26, true),
  };
}

/** The 128-byte file header (FORMAT.md §2). */
export function readFileHeader(view) {
  return {
    magic: String.fromCharCode(
      ...new Uint8Array(view.buffer, view.byteOffset, 4),
    ),
    version: view.getUint32(4, true),
    bits: view.getUint32(12, true),
    restPerColour: view.getUint32(16, true),
    chunkSplats: view.getUint32(20, true),
    columns: view.getUint32(24, true),
    maxSplats: view.getUint32(28, true),
    hiInVideo: (view.getUint32(32, true) & 1) !== 0,
    antialiased: (view.getUint32(32, true) & 2) !== 0,
    chroma: (view.getUint32(32, true) & 4) !== 0,
    stableOrder: (view.getUint32(32, true) & 8) !== 0,
    geometry: (view.getUint32(32, true) & 16) !== 0,
    geometryStagger: (view.getUint32(32, true) & 32) !== 0,
    // FORMAT.md §9c: the colour is the albedo and an occlusion plane follows.
    relightable: (view.getUint32(32, true) & 64) !== 0,
    // §8e: position, scale and rotation as luma planes (coarse + folded fine).
    geometryVideo: (view.getUint32(32, true) & 128) !== 0,
    geometryFold: view.getUint32(84, true) & 0xffffff,
    // §8f: a medium -- ln sigma in red's first rest coefficient, drawn with
    // the alpha of its optical depth; the density scale at 88.
    volume: (view.getUint32(32, true) & 256) !== 0,
    volumeDensityScale: view.getFloat32(88, true),
    geometryInterval: view.getUint32(76, true),
    geometryPositionBits: view.getUint32(80, true) & 255,
    geometryScaleBits: (view.getUint32(80, true) >> 8) & 255,
    geometryOrder: (view.getUint32(80, true) >> 16) & 255,
    geometryRotationBits: view.getUint32(80, true) >>> 24 || 10,
    rendition: view.getUint32(36, true),
    rateNum: view.getUint32(48, true),
    rateDen: view.getUint32(52, true),
    frames: view.getUint32(56, true),
    positionBlock: view.getUint32(64, true),
    positionHighBits: view.getUint32(68, true),
    // > 0: each position block carries its own count of high bits (metres).
    positionTarget: view.getFloat32(72, true),
    flags: view.getUint32(32, true),
  };
}

const pad4 = (n) => (n + 3) & ~3;

/** A picture record (FORMAT.md §3), its parts as views into `bytes`. */
export function readPicture(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const prefix = readPrefix(view);
  const r = {
    ...prefix,
    key: (prefix.flags & 1) !== 0,
    index: view.getUint32(28, true),
    source: view.getUint32(32, true),
    slice: view.getUint32(36, true),
    slices: view.getUint32(40, true),
    firstSplat: view.getUint32(44, true),
    splats: view.getUint32(48, true),
    sourceSplats: view.getUint32(52, true),
    rangeCount: view.getUint32(80, true),
    highRaw: view.getUint32(84, true),
    highStored: view.getUint32(88, true),
    parameterSets: view.getUint32(92, true),
    unitBytes: view.getUint32(96, true),
    geometryStored: view.getUint32(100, true),
  };
  let at = 104;
  r.ranges = new Float32Array(r.rangeCount);
  for (let k = 0; k < r.rangeCount; k++)
    r.ranges[k] = view.getFloat32(at + 4 * k, true);
  at += 4 * r.rangeCount;
  r.high = bytes.subarray(at, at + r.highStored);
  at = pad4(at + r.highStored);
  r.geometry = bytes.subarray(at, at + r.geometryStored);
  at = pad4(at + r.geometryStored);
  r.sets = [];
  for (let k = 0; k < r.parameterSets; k++) {
    const n = view.getUint32(at, true);
    r.sets.push(bytes.subarray(at + 4, at + 4 + n));
    at = pad4(at + 4 + n);
  }
  r.unit = bytes.subarray(at, at + r.unitBytes);
  return r;
}

/** The manifest record's JSON (FORMAT.md §8). */
export function readManifest(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const n = view.getUint32(28, true);
  return JSON.parse(new TextDecoder().decode(bytes.subarray(32, 32 + n)));
}

/** Annex B access unit: the parameter sets, then the unit's NALs, each after a start code. */
export function annexB(sets, unit) {
  const view = new DataView(unit.buffer, unit.byteOffset, unit.byteLength);
  const nals = [...sets];
  for (let at = 0; at + 4 <= unit.length; ) {
    const n = view.getUint32(at, false);
    nals.push(unit.subarray(at + 4, at + 4 + n));
    at += 4 + n;
  }
  const out = new Uint8Array(nals.reduce((s, n) => s + 4 + n.length, 0));
  let at = 0;
  for (const n of nals) {
    out.set([0, 0, 0, 1], at);
    out.set(n, at + 4);
    at += 4 + n.length;
  }
  return out;
}

/** The SPS's level_idc (emulation prevention removed), for the codec string. */
export function spsLevel(sps) {
  const raw = [];
  for (let i = 0, zeros = 0; i < sps.length && raw.length < 16; i++) {
    const b = sps[i];
    if (zeros >= 2 && b === 3) {
      zeros = 0;
      continue;
    }
    raw.push(b);
    zeros = b === 0 ? zeros + 1 : 0;
  }
  // NAL header 2, then vps id / sub layers 1, profile 1, compat 4, constraints 6.
  return raw[14];
}

async function inflate(bytes) {
  const stream = new Blob([bytes])
    .stream()
    .pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * The inverse of a video-range map s' = ((s * k + 128) >> 8) + 16: for each
 * s', the rounded middle of the s that land on it (below and above the map's
 * range: its ends).
 */
function inverseTable(k) {
  const lo = new Array(256).fill(-1);
  const hi = new Array(256).fill(-1);
  for (let s = 0; s < 256; s++) {
    const v = ((s * k + 128) >> 8) + 16;
    if (lo[v] < 0) lo[v] = s;
    hi[v] = s;
  }
  const first = lo.findIndex((x) => x >= 0);
  const last = 255 - [...hi].reverse().findIndex((x) => x >= 0);
  const out = [];
  for (let v = 0; v < 256; v++) {
    if (v < first) out.push(0);
    else if (v > last) out.push(255);
    else if (lo[v] < 0) out.push(out[v - 1]);
    else out.push(Math.round((lo[v] + hi[v]) / 2));
  }
  return out.map((x) => `${x}u`).join(", ");
}

/**
 * FORMAT.md §4, §6 and §9, one thread a splat; writes ext splats
 * (ext.slang packSplatExt) and, with SH, the degree-1 coefficients as
 * ExtRgb words (one uint4 a splat: the source's shStride 1).
 */
const KERNEL = /* wgsl */ `
struct Params {
  width: u32, tileHeight: u32, columns: u32, splats: u32,
  firstSplat: u32, chunkSplats: u32, positionBlock: u32, highBits: u32,
  highChunkBytes: u32, blockBytes: u32, hiInVideo: u32, restPerColour: u32,
  bits: u32, chroma: u32, numSh: u32, height: u32,
  limited: u32, emaKeep: f32, geoGain: f32, geoVelocity: f32,
  // 0: no geometry filter; 1: start it (state = this frame); 2: filter.
  // relit: a relightable stream (FORMAT.md §9c), the occlusion's plane and
  // attribute.
  geoMode: u32, relit: u32, occPlane: u32, occAttr: u32,
  // The exact geometry layer (FORMAT.md §8c): on, position and log-scale
  // bits, prediction order; key interval, staggered keys, the source frame.
  geoOn: u32, geoP: u32, geoS: u32, geoOrder: u32,
  geoInterval: u32, geoStagger: u32, geoFrame: u32, geoRotBits: u32,
  // geoVid: geometry in the video (FORMAT.md §8e), geoFold its three folds.
  // volume: a medium (FORMAT.md §8f), volumeScale its density scale x sqrt(2 pi).
  geoVid: u32, geoFold: u32, volume: u32, volumeScale: f32,
  // The side payload's chunk (athenea docs/formats.md 5.6): adaptive, each
  // position block's own count of high bits, a byte a block at bitsAt;
  // highWide, a high part of two bytes (10-bit planes).
  adaptive: u32, bitsAt: u32, highWide: u32, _side: u32,
  ranges: array<vec4<f32>, ${MAX_ATTRIBS / 2}>,
}
@group(0) @binding(0) var<storage, read> luma: array<u32>;
@group(0) @binding(1) var<storage, read> high: array<u32>;
@group(0) @binding(2) var<storage, read_write> splatsOut: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read_write> shOut: array<vec4<u32>>;
// Per stable index: filtered position + 1 (state valid), its velocity a
// frame, filtered log scales, filtered rotation.
@group(0) @binding(5) var<storage, read_write> geo: array<vec4<f32>>;
// The geometry layer of this picture (16 byte planes a chunk), and each
// stable index's decoded words now and a frame before (order 2).
@group(0) @binding(6) var<storage, read> geoBytes: array<u32>;
@group(0) @binding(7) var<storage, read_write> geoState: array<vec4<u32>>;
// Relightable streams, per stable index: albedo rg, albedo b + occlusion,
// the normal (the shortest axis, stream space) xy, z (halves). AthvRelight
// lights the splats from it.
@group(0) @binding(8) var<storage, read_write> aux: array<vec4<u32>>;

const PI = 3.14159265358979;

fn compact2(v0: u32) -> u32 {
  var v = v0 & 0x5555u;
  v = (v | (v >> 1u)) & 0x3333u;
  v = (v | (v >> 2u)) & 0x0F0Fu;
  v = (v | (v >> 4u)) & 0x00FFu;
  return v;
}
fn byteAt(buf: u32, at: u32) -> u32 {
  var w: u32;
  if (buf == 0u) { w = luma[at >> 2u]; } else { w = high[at >> 2u]; }
  return (w >> (8u * (at & 3u))) & 255u;
}
fn pixel(plane: u32, i: u32) -> vec2<u32> {
  let tileX = plane % P.columns;
  let tileY = plane / P.columns;
  let block = i >> 12u;
  let j = i & 4095u;
  return vec2<u32>(
    tileX * ${TILE_W}u + (block % 8u) * 64u + compact2(j),
    tileY * P.tileHeight + (block / 8u) * 64u + compact2(j >> 1u));
}
// The decoded bytes as coded. A browser that hands the planes back in video
// range (Chrome on macOS: colorSpace.fullRange false) is undone here with
// the inverse of its map, s' = ((s * k + 128) >> 8) + 16 (k 219 for luma,
// 224 for chroma; 99.8% of the luma bytes of athenea's samples): each s'
// back to the middle of the levels it merged, so no bias, at most a level
// off where two levels merged.
const LUMA_INV = array<u32, 256>(${inverseTable(219)});
const CHROMA_INV = array<u32, 256>(${inverseTable(224)});
fn lumaAt(at: u32) -> u32 {
  let s = byteAt(0u, at);
  if (P.limited == 0u) { return s; }
  return LUMA_INV[s];
}
fn chromaAt(at: u32) -> u32 {
  let s = byteAt(0u, at);
  if (P.limited == 0u) { return s; }
  return CHROMA_INV[s];
}
fn sample(plane: u32, i: u32) -> u32 {
  let p = pixel(plane, i);
  return lumaAt(p.y * P.width + p.x);
}
fn rangeOf(a: u32) -> vec2<f32> {
  let v = P.ranges[a / 2u];
  if ((a & 1u) == 0u) { return v.xy; }
  return v.zw;
}
fn dequantise(q: u32, r: vec2<f32>, n: u32) -> f32 {
  if (r.y > r.x) { return r.x + (r.y - r.x) * (f32(min(q, n)) / f32(n)); }
  return r.x;
}
// --- geometry in the video (FORMAT.md §8e) ---
// Geometry attribute k (0-8) is attribute 0-2 or 4-9 (the rotation's
// canonical x, y, z); each has a coarse plane k, and a folded one two fine
// planes (waves A and B, a quarter period apart) after the nine coarse ones.
fn foldOf(a: u32) -> u32 {
  let shift = select(select(16u, 8u, a < 7u), 0u, a < 3u);
  return (P.geoFold >> shift) & 255u;
}
fn foldedBefore(g: u32) -> u32 {
  var n = 0u;
  for (var k = 0u; k < g; k++) {
    if (foldOf(select(k + 1u, k, k < 3u)) != 0u) { n++; }
  }
  return n;
}
fn opacityPlane() -> u32 { return 9u + 2u * foldedBefore(9u); }
// The wave on a slope (A in 64..191, else B = A a quarter period on) gives
// the fine level up to its period; the coarse estimate picks the period.
fn unfold(c: u32, waveA: u32, waveB: u32, fold: u32) -> u32 {
  let n = (255u * 255u) / max(fold, 1u);
  let useA = waveA >= 64u && waveA <= 191u;
  let shift = select(128, 0, useA);
  let f = i32(min(select(waveB, waveA, useA), 255u));
  let estimate = f32(c) * f32(n) / 255.0 + f32(shift);
  let j0 = i32(floor(estimate / 510.0));
  var best = 3.4e38;
  var found = 0;
  for (var j = j0 - 1; j <= j0 + 1; j++) {
    let a = j * 510 + f;
    let b = j * 510 + 510 - f;
    if (abs(f32(a) - estimate) < best) { best = abs(f32(a) - estimate); found = a; }
    if (abs(f32(b) - estimate) < best) { best = abs(f32(b) - estimate); found = b; }
  }
  return u32(clamp(found - shift, 0, i32(n)));
}
fn geometryAttr(a: u32, i: u32) -> f32 {
  let g = select(a - 1u, a, a < 3u);
  let fold = foldOf(a);
  let c = sample(g, i);
  if (fold == 0u) { return dequantise(c, rangeOf(a), 255u); }
  let fine = 9u + 2u * foldedBefore(g);
  let u = unfold(c, sample(fine, i), sample(fine + 1u, i), fold);
  return dequantise(u, rangeOf(a), (255u * 255u) / fold);
}
fn plane(a: u32) -> u32 {
  if (P.geoVid != 0u) { return select(opacityPlane() + 1u + (a - 11u), opacityPlane(), a == 3u); }
  // With the geometry layer the video holds the opacity (plane 0) and the
  // colours (§8c); position, scale and rotation have no plane.
  if (P.geoOn != 0u) { return select(1u + (a - 11u), 0u, a == 3u); }
  return select(a, a + 3u, P.hiInVideo != 0u);
}
fn attr(a: u32, i: u32) -> f32 {
  return dequantise(sample(plane(a), i), rangeOf(a), (1u << P.bits) - 1u);
}
// Colour quantity q (0 the base colour, 1 + b harmonic basis b). With
// chroma (§9): Y in luma plane 11 + q, Co/Cg in the chroma pair over it
// (NV12's second plane follows the luma, width x height / 2 bytes), and
// YCoCg-R's lifting inverted.
fn colour(q: u32, i: u32) -> vec3<f32> {
  let a = 11u + 3u * q;
  if (P.chroma == 0u) { return vec3<f32>(attr(a, i), attr(a + 1u, i), attr(a + 2u, i)); }
  var cp = select(select(11u + q, 14u + q, P.hiInVideo != 0u), 1u + q, P.geoOn != 0u);
  if (P.geoVid != 0u) { cp = opacityPlane() + 1u + q; }
  let p = pixel(cp, i);
  let uv = P.width * P.height + (p.y / 2u) * P.width + 2u * (p.x / 2u);
  let Y = dequantise(lumaAt(p.y * P.width + p.x), rangeOf(a), 255u);
  let Co = dequantise(chromaAt(uv), rangeOf(a + 1u), 255u);
  let Cg = dequantise(chromaAt(uv + 1u), rangeOf(a + 2u), 255u);
  let t = Y - Cg / 2.0;
  let G = Cg + t;
  let B = t - Co / 2.0;
  return vec3<f32>(B + Co, G, B);
}
// ext.slang encodeExtRgb.
fn encodeExtRgb(rgb: vec3<f32>) -> u32 {
  let absRgb = abs(rgb);
  let maxAbs = max(absRgb.r, max(absRgb.g, absRgb.b));
  let base = clamp(i32(ceil(log2(maxAbs))) + 15, 0, 31);
  let divisor = exp2(f32(base - 15)) / 255.0;
  let u = vec3<u32>(round(clamp(absRgb / divisor, vec3<f32>(0.0), vec3<f32>(255.0))));
  let signs = select(0u, 1u, rgb.r < 0.0) | select(0u, 2u, rgb.g < 0.0) | select(0u, 4u, rgb.b < 0.0);
  return u.r | (u.g << 8u) | (u.b << 16u) | (((u32(base) << 3u) | signs) << 24u);
}

// slang/core/quat_codec.slang: octAxisAngle + encodeQuatOctXy1010R12.
fn encodeQuat(q0: vec4<f32>) -> u32 {
  var q = q0;
  if (q.w < 0.0) { q = -q; }
  let halfTheta = acos(clamp(q.w, -1.0, 1.0));
  let s = sin(halfTheta);
  var axis = vec3<f32>(1.0, 0.0, 0.0);
  if (abs(s) >= 1e-6) { axis = q.xyz / s; }
  let sum = abs(axis.x) + abs(axis.y) + abs(axis.z);
  var p = axis.xy / sum;
  if (axis.z < 0.0) {
    let oldPx = p.x;
    p.x = (1.0 - abs(p.y)) * select(-1.0, 1.0, p.x >= 0.0);
    p.y = (1.0 - abs(oldPx)) * select(-1.0, 1.0, p.y >= 0.0);
  }
  let uv = p * 0.5 + 0.5;
  let u = u32(clamp(round(uv.x * 1023.0), 0.0, 1023.0));
  let v = u32(clamp(round(uv.y * 1023.0), 0.0, 1023.0));
  let t = u32(clamp(round((2.0 * halfTheta / PI) * 4095.0), 0.0, 4095.0));
  return (t << 20u) | (v << 10u) | u;
}

// --- the geometry layer (athenea's video_planes_common.slang) ---
fn geoKey(j: u32, frame: u32) -> bool {
  if (P.geoInterval <= 1u) { return true; }
  if (P.geoStagger != 0u) { return (j / 256u) % P.geoInterval == frame % P.geoInterval; }
  return frame % P.geoInterval == 0u;
}
fn geoOrderOf(j: u32, frame: u32) -> u32 {
  if (geoKey(j, frame)) { return 0u; }
  let before = select(frame - 1u, 0u, frame == 0u);
  if (frame == 0u || geoKey(j, before)) { return 1u; }
  return min(P.geoOrder, 2u);   // order 3 (§8d) is decoded apart (motionApply)
}
fn unzigzag16(z: u32) -> u32 { return ((z >> 1u) ^ (0u - (z & 1u))) & 0xFFFFu; }
fn unzigzag10(z: u32) -> u32 { return ((z >> 1u) ^ (0u - (z & 1u))) & 0x3FFu; }
fn predictField(b: u32, c: u32, order: u32, m: u32) -> u32 {
  return select(b, (2u * b - c) & m, order >= 2u);
}
fn predictRotation(b: u32, c: u32, order: u32) -> u32 {
  if (order < 2u) { return b; }
  var w = b & 3u;
  for (var k = 0u; k < 3u; k++) {
    let shift = 22u - 10u * k;
    w |= predictField((b >> shift) & 0x3FFu, (c >> shift) & 0x3FFu, 2u, 0x3FFu) << shift;
  }
  return w;
}
// Components of geoRotBits (Rb <= 10) bits: the residuals zigzagged over Rb
// bits, each component rebuilt as an Rb-bit number and shifted back to 10.
fn rotationFrom(residual: u32, predicted: u32) -> u32 {
  let rb = P.geoRotBits;
  let m = (1u << rb) - 1u;
  var w = (predicted ^ (residual >> 30u)) & 3u;
  for (var c = 0u; c < 3u; c++) {
    let shift = 22u - 10u * c;
    let z = (residual >> (10u * c)) & m;
    let d = ((z >> 1u) ^ (0u - (z & 1u))) & m;
    let p = ((predicted >> shift) & 0x3FFu) >> (10u - rb);
    w |= (((p + d) & m) << (10u - rb)) << shift;
  }
  return w;
}
fn geoField(g: vec4<u32>, f: u32) -> u32 {
  if (f == 6u) { return g.w; }
  var w = g.z;
  if (f < 2u) { w = g.x; } else if (f < 4u) { w = g.y; }
  return select(w >> 16u, w & 0xFFFFu, (f & 1u) == 0u);
}
// A chunk's geometry bytes: 16 planes, then (order 3, §8d) its clusters'
// motion, 32 bytes for each 256 gaussians.
fn geoChunkBytes() -> u32 {
  return 16u * P.chunkSplats + select(0u, (P.chunkSplats / 256u) * 32u, P.geoOrder == 3u);
}
fn geoByte(plane: u32, i: u32) -> u32 {
  let at = (i / P.chunkSplats) * geoChunkBytes() + plane * P.chunkSplats + i % P.chunkSplats;
  return (geoBytes[at >> 2u] >> (8u * (at & 3u))) & 255u;
}

// --- §8d motion (order 3), as athenea's video_geometry.slang decodes it ----
// Integer positions (exact on any GPU); the rotation's float steps written in
// the engine's order of operations, so a word differs only where a 10-bit
// rounding falls the other way (then until the gaussian's next key).
const SQRT_HALF = 0.70710678;
fn roundAway(x: f32) -> f32 {
  // Metal's round (half away from zero) for x >= 0; WGSL's rounds half to even.
  let t = floor(x);
  return select(t, t + 1.0, x - t >= 0.5);
}
fn motionPosition(held: vec3<u32>, c: vec3<i32>, t: vec3<i32>, q: vec4<i32>) -> vec3<u32> {
  let d = vec3<i32>(held) * 4 - c;
  var p4: vec3<i32>;
  if (any(abs(d) >= vec3<i32>(65536))) {
    p4 = vec3<i32>(held) * 4 + (t - c);
  } else {
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let r0 = vec3<i32>(8192 - ((y * y + z * z) >> 12u), (x * y - z * w) >> 12u, (x * z + y * w) >> 12u);
    let r1 = vec3<i32>((x * y + z * w) >> 12u, 8192 - ((x * x + z * z) >> 12u), (y * z - x * w) >> 12u);
    let r2 = vec3<i32>((x * z - y * w) >> 12u, (y * z + x * w) >> 12u, 8192 - ((x * x + y * y) >> 12u));
    let rd = vec3<i32>(r0.x * d.x + r0.y * d.y + r0.z * d.z, r1.x * d.x + r1.y * d.y + r1.z * d.z,
                       r2.x * d.x + r2.y * d.y + r2.z * d.z);
    p4 = t + ((rd + vec3<i32>(4096)) >> vec3<u32>(13u));
  }
  let top = i32((1u << P.geoP) - 1u);
  return vec3<u32>(clamp((p4 + vec3<i32>(2)) >> vec3<u32>(2u), vec3<i32>(0), vec3<i32>(top)));
}
fn quatMul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
fn quatExp(v: vec3<f32>) -> vec4<f32> {
  let a = length(v);
  if (a < 1.0e-12) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
  return vec4<f32>(v / a * sin(0.5 * a), cos(0.5 * a));
}
// packing.slang's decodeQuaternion / encodeQuaternion.
fn engineDecodeQuaternion(word: u32) -> vec4<f32> {
  let largest = word & 3u;
  var small = vec3<f32>(f32((word >> 22u) & 1023u), f32((word >> 12u) & 1023u), f32((word >> 2u) & 1023u));
  small = (small / 1023.0 * 2.0 - 1.0) * SQRT_HALF;
  let rest = sqrt(max(0.0, 1.0 - dot(small, small)));
  var q = vec4<f32>(0.0);
  var next = 0u;
  for (var k = 0u; k < 4u; k++) {
    if (k == largest) { q[k] = rest; } else { q[k] = small[next]; next += 1u; }
  }
  return q;
}
fn engineEncodeQuaternion(q0: vec4<f32>) -> u32 {
  var q = normalize(q0);
  var largest = 0u;
  var best = abs(q.x);
  for (var k = 1u; k < 4u; k++) {
    if (abs(q[k]) > best) { best = abs(q[k]); largest = k; }
  }
  if (q[largest] < 0.0) { q = -q; }
  var word = largest;
  var shift = 22u;
  for (var k = 0u; k < 4u; k++) {
    if (k == largest) { continue; }
    let unit = clamp(q[k] / SQRT_HALF * 0.5 + 0.5, 0.0, 1.0);
    word |= u32(roundAway(unit * 1023.0)) << shift;
    shift -= 10u;
  }
  return word;
}
fn unzigzagSigned(z: u32) -> i32 { return i32(z >> 1u) ^ -i32(z & 1u); }
// The state after a frame between keys: the held words moved by the
// gaussian's cluster (8 words at byte m of the layer), plus what was sent
// (f16: the six zigzagged fields, rebuilt in place; the rotation's word).
fn motionApply(held: vec4<u32>, m: u32, f16: ptr<function, array<u32, 6>>, sentRot: u32) -> u32 {
  var w: array<u32, 8>;
  for (var k = 0u; k < 8u; k++) { w[k] = geoBytes[(m >> 2u) + k]; }
  let c = vec3<i32>(bitcast<i32>(w[0]), bitcast<i32>(w[1]), bitcast<i32>(w[2]));
  let t = vec3<i32>(bitcast<i32>(w[3]), bitcast<i32>(w[4]), bitcast<i32>(w[5]));
  let q = vec4<i32>(bitcast<i32>(w[6] << 16u) >> 16u, bitcast<i32>(w[6]) >> 16u,
                    bitcast<i32>(w[7] << 16u) >> 16u, bitcast<i32>(w[7]) >> 16u);
  let p = motionPosition(vec3<u32>(held.x & 0xFFFFu, held.x >> 16u, held.y & 0xFFFFu), c, t, q);
  for (var a = 0u; a < 3u; a++) {
    (*f16)[a] = (p[a] + unzigzag16((*f16)[a])) & 0xFFFFu;
    (*f16)[3u + a] = (geoField(held, 3u + a) + unzigzag16((*f16)[3u + a])) & 0xFFFFu;
  }
  // The steps (motionSteps), from the new log scales.
  let levels = (1u << P.geoS) - 1u;
  let pl = f32((1u << P.geoP) - 1u);
  var sigma: vec3<f32>;
  for (var a = 0u; a < 3u; a++) {
    let r = rangeOf(4u + a);
    sigma[a] = exp(select(r.x, r.x + (r.y - r.x) * (f32(min((*f16)[3u + a], levels)) / f32(levels)), r.y > r.x));
  }
  let r0 = rangeOf(0u);
  let r1 = rangeOf(1u);
  let r2 = rangeOf(2u);
  let positionStep = ((r0.y - r0.x) + (r1.y - r1.x) + (r2.y - r2.x)) / (3.0 * pl);
  let base = 4.0 * SQRT_HALF / f32((1u << min(P.geoRotBits, 10u)) - 1u);
  var step: vec3<f32>;
  for (var a = 0u; a < 3u; a++) {
    let lever = abs(sigma[(a + 1u) % 3u] - sigma[(a + 2u) % 3u]);
    let s = max(base, 0.5 * positionStep / max(lever, 1.0e-12));
    step[a] = select(s, 0.0, s > 3.14159265);
  }
  let n = vec3<i32>(unzigzagSigned(sentRot & 0x3FFu), unzigzagSigned((sentRot >> 10u) & 0x3FFu),
                    unzigzagSigned((sentRot >> 20u) & 0x3FFu));
  let qr = normalize(vec4<f32>(q) / 8192.0);
  let qHat = normalize(quatMul(qr, engineDecodeQuaternion(held.w)));
  return engineEncodeQuaternion(quatMul(qHat, quatExp(vec3<f32>(n) * step)));
}
// athenea's packing.slang: smallest three, x y z w, the dropped (largest)
// index in bits 0-1, the others at bits 22, 12, 2 in index order.
fn decodeSmallestThree(w: u32) -> vec4<f32> {
  let largest = w & 3u;
  var q = vec4<f32>(0.0);
  var shift = 22u;
  var sum = 0.0;
  for (var k = 0u; k < 4u; k++) {
    if (k == largest) { continue; }
    let v = (f32((w >> shift) & 0x3FFu) / 1023.0 * 2.0 - 1.0) * 0.70710678;
    q[k] = v;
    sum += v * v;
    shift -= 10u;
  }
  q[largest] = sqrt(max(0.0, 1.0 - sum));
  return q;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.splats) { return; }
  let mask = (1u << P.bits) - 1u;
  let chunk = i / P.chunkSplats;
  let inChunk = i % P.chunkSplats;
  let base = chunk * P.highChunkBytes;
  var pos: vec3<f32>;
  var lnScale: vec3<f32>;
  var q: vec4<f32>;
  if (P.geoOn != 0u) {
    // §8c: this picture's values, absolute or residuals from the same
    // gaussian's frames before; the state kept per stable index.
    let j = P.firstSplat + i;
    let order = geoOrderOf(j, P.geoFrame);
    let b = geoState[2u * j];
    let c = geoState[2u * j + 1u];
    var f16: array<u32, 6>;
    for (var f = 0u; f < 6u; f++) {
      let v = geoByte(2u * f, i) | (geoByte(2u * f + 1u, i) << 8u);
      f16[f] = select((predictField(geoField(b, f), geoField(c, f), order, 0xFFFFu) + unzigzag16(v)) & 0xFFFFu, v, order == 0u);
    }
    let rv = geoByte(12u, i) | (geoByte(13u, i) << 8u) | (geoByte(14u, i) << 16u) | (geoByte(15u, i) << 24u);
    var rot = select(rotationFrom(rv, predictRotation(b.w, c.w, order)), rv, order == 0u);
    if (P.geoOrder == 3u) {
      // §8d: a key sends the words absolute; between keys, every field
      // (frame 0 and a frame after a key too) through its cluster's motion.
      for (var f = 0u; f < 6u; f++) {
        f16[f] = geoByte(2u * f, i) | (geoByte(2u * f + 1u, i) << 8u);
      }
      rot = rv;
      if (!geoKey(j, P.geoFrame)) {
        let m = (i / P.chunkSplats) * geoChunkBytes() + 16u * P.chunkSplats + ((i % P.chunkSplats) / 256u) * 32u;
        rot = motionApply(b, m, &f16, rv);
      }
    }
    geoState[2u * j + 1u] = b;
    geoState[2u * j] = vec4<u32>(f16[0] | (f16[1] << 16u), f16[2] | (f16[3] << 16u), f16[4] | (f16[5] << 16u), rot);
    let pMax = f32((1u << P.geoP) - 1u);
    let sMax = f32((1u << P.geoS) - 1u);
    for (var a = 0u; a < 3u; a++) {
      let r = rangeOf(a);
      pos[a] = r.x + (r.y - r.x) * f32(f16[a]) / pMax;
      let rs = rangeOf(4u + a);
      lnScale[a] = rs.x + (rs.y - rs.x) * f32(f16[3u + a]) / sMax;
    }
    q = decodeSmallestThree(rot);
  } else if (P.geoVid != 0u) {
    pos = vec3<f32>(geometryAttr(0u, i), geometryAttr(1u, i), geometryAttr(2u, i));
    lnScale = vec3<f32>(geometryAttr(4u, i), geometryAttr(5u, i), geometryAttr(6u, i));
    // The canonical rotation: x, y, z sent, w >= 1/2 rebuilt.
    let r = vec3<f32>(geometryAttr(7u, i), geometryAttr(8u, i), geometryAttr(9u, i));
    q = vec4<f32>(r, sqrt(max(0.0, 1.0 - dot(r, r))));
    q = q / max(length(q), 1e-8);
  } else {
  for (var a = 0u; a < 3u; a++) {
    var r = rangeOf(a);
    if (P.positionBlock != 0u) {
      let b = inChunk / P.positionBlock;
      let at = base + (b * 3u + a) * 4u;
      r = unpack2x16float(high[at >> 2u]);
    }
    // The high bits of this axis: the stream's, or (positionTarget) the
    // block's own. The high parts keep their size either way.
    var highBits = P.highBits;
    if (P.adaptive != 0u && P.positionBlock != 0u) {
      highBits = min(byteAt(1u, base + P.bitsAt + inChunk / P.positionBlock), P.highBits);
    }
    let fullBits = P.bits + highBits;
    let posLevels = select((1u << fullBits) - 1u, 0xFFFFFFFFu, fullBits >= 32u);
    let lowPlane = select(a, 3u + a, P.hiInVideo != 0u);
    let l = min(sample(lowPlane, i), mask);
    var h = 0u;
    if (P.highBits != 0u) {
      if (P.hiInVideo != 0u) {
        h = sample(a, i);
      } else if (P.highWide != 0u) {
        let e = base + P.blockBytes + 2u * (a * P.chunkSplats + inChunk);
        h = byteAt(1u, e) | (byteAt(1u, e + 1u) << 8u);
      } else {
        h = byteAt(1u, base + P.blockBytes + a * P.chunkSplats + inChunk);
      }
    }
    var lo = l;
    if ((h & 1u) != 0u) { lo = mask - l; }
    let q = (h << P.bits) | lo;
    pos[a] = dequantise(q, r, posLevels);
  }
  // athenea's opacity D (up to 5 on merged nodes) in Spark's LoD-opacity
  // code: past 1 the draw reads a stored a as D = 4a - 3 (splat_shape.slang:
  // 1..2 -> 1..5), so D > 1 is stored as (D + 3) / 4. Its kernel then is
  // athenea's: 1 - (1 - g)^A with A = exp((D^2 - 1) / e), cut 0.7 (D - 1)
  // sigma wider.
  lnScale = vec3<f32>(attr(4u, i), attr(5u, i), attr(6u, i));
  q = vec4<f32>(attr(7u, i), attr(8u, i), attr(9u, i), attr(10u, i));
  let len = length(q);
  q = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), q / len, len > 1e-8);
  }
  let D = clamp(attr(3u, i), 0.0, 5.0);
  var opacity = select(D, (D + 3.0) / 4.0, D > 1.0);
  // §8f: a medium's splat carries sigma sqrt(2 pi) a unit of length as its
  // alpha (the renderer's volume option takes the optical depth from it).
  if (P.volume != 0u) { opacity = exp(colour(1u, i).r) * P.volumeScale; }
  // Stable order: position, scale and rotation through an alpha-beta
  // filter, motion compensated. The position is predicted from the
  // filtered one and its velocity, and only the residual is eased (gain
  // geoGain, velocity corrected by geoVelocity): a steady motion has no
  // lag, the quantisation's frame-to-frame jitter is halved. A residual
  // over 3 mm (a real jump) restarts. Scales and rotation: eased the same
  // way without velocity, restarting past 0.3 in log scale or 15 degrees.
  if (P.geoMode != 0u) {
    let g = 4u * (P.firstSplat + i);
    let prevPos = geo[g];
    let prevVel = geo[g + 1u];
    let prevLn = geo[g + 2u];
    var prevQ = geo[g + 3u];
    var vel = vec3<f32>(0.0);
    if (P.geoMode == 2u && prevPos.w > 0.0) {
      let predicted = prevPos.xyz + prevVel.xyz;
      let residual = pos - predicted;
      if (length(residual) < 0.003) {
        pos = predicted + P.geoGain * residual;
        vel = prevVel.xyz + P.geoVelocity * residual;
      } else {
        vel = pos - prevPos.xyz;
      }
      if (max(max(abs(lnScale.x - prevLn.x), abs(lnScale.y - prevLn.y)), abs(lnScale.z - prevLn.z)) < 0.3) {
        lnScale = mix(prevLn.xyz, lnScale, P.geoGain);
      }
      if (dot(prevQ, q) < 0.0) { prevQ = -prevQ; }
      if (dot(prevQ, q) > 0.99) {
        let m = mix(prevQ, q, P.geoGain);
        q = m / max(length(m), 1e-8);
      }
    }
    geo[g] = vec4<f32>(pos, 1.0);
    geo[g + 1u] = vec4<f32>(vel, 0.0);
    geo[g + 2u] = vec4<f32>(lnScale, 0.0);
    geo[g + 3u] = q;
  }
  var rgb = colour(0u, i);
  // §8f: the base colour is the radiance through Reinhard and the sRGB curve;
  // the radiance itself goes to the draw (sRGB-coded again, which the draw's
  // linear blending undoes), so the splats blend in linear light as athenea's
  // raster does, and the page applies Reinhard after.
  if (P.volume != 0u) {
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let l = select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
    // Held under 0.95 (radiance 19): past it the inverse curve turns a few
    // levels of codec error into specks many times brighter than their
    // neighbours (under 1 % of the gaussians reach it).
    let L = min(l, vec3<f32>(0.95)) / (vec3<f32>(1.0) - min(l, vec3<f32>(0.95)));
    rgb = select(1.055 * pow(L, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * L, L <= vec3<f32>(0.0031308));
  }
  let o = 2u * (P.firstSplat + i);
  if (P.relit != 0u) {
    // FORMAT.md §9c: rgb is the albedo (sRGB encoded); the occlusion has a
    // plane of its own. Eased over frames here, on what aux holds (the
    // splat's colour is the relight's), then the normal: the shortest axis.
    var occ = clamp(dequantise(sample(P.occPlane, i), rangeOf(P.occAttr), 255u), 0.0, 1.0);
    let j = P.firstSplat + i;
    if (P.emaKeep > 0.0) {
      let prev = aux[j];
      let pa = vec3<f32>(unpack2x16float(prev.x), unpack2x16float(prev.y).x);
      let po = unpack2x16float(prev.y).y;
      let jump = max(max(abs(pa.r - rgb.r), abs(pa.g - rgb.g)), max(abs(pa.b - rgb.b), abs(po - occ)));
      if (jump < 0.25) {
        rgb = mix(rgb, pa, P.emaKeep);
        occ = mix(occ, po, P.emaKeep);
      }
    }
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let c0 = vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y));
    let c1 = vec3<f32>(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x));
    let c2 = vec3<f32>(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
    var n = c2;
    if (lnScale.x <= lnScale.y && lnScale.x <= lnScale.z) { n = c0; }
    else if (lnScale.y <= lnScale.z) { n = c1; }
    aux[j] = vec4<u32>(pack2x16float(rgb.rg), pack2x16float(vec2<f32>(rgb.b, occ)),
                       pack2x16float(n.xy), pack2x16float(vec2<f32>(n.z, 0.0)));
  }
  // Stable order (the manifest's stableOrder: index i is the same gaussian
  // every frame): colour and opacity eased over frames against the video's
  // frame-to-frame quantisation flicker, from what this slot holds; a jump
  // (the gaussian really changed) starts over.
  var opacityOut = opacity;
  if (P.emaKeep > 0.0 && P.relit == 0u) {
    let prevA = splatsOut[o];
    let prevB = splatsOut[o + 1u];
    let prevOp = unpack2x16float(prevA.w).x;
    let prevRg = unpack2x16float(prevB.x);
    let prevRgb = vec3<f32>(prevRg, unpack2x16float(prevB.y).x);
    let jump = max(max(abs(prevRgb.r - rgb.r), abs(prevRgb.g - rgb.g)), max(abs(prevRgb.b - rgb.b), abs(prevOp - opacity)));
    if (jump < 0.25) {
      rgb = mix(rgb, prevRgb, P.emaKeep);
      opacityOut = mix(opacity, prevOp, P.emaKeep);
    }
  }
  // Always written: zeros for a rendition without harmonics, so a switch
  // from one with them leaves none behind.
  var sh1 = vec4<u32>(0u);
  if (P.numSh >= 1u && P.volume == 0u) {
    sh1 = vec4<u32>(encodeExtRgb(colour(1u, i)), encodeExtRgb(colour(2u, i)), encodeExtRgb(colour(3u, i)), 0u);
  }
  shOut[P.firstSplat + i] = sh1;
  // A gaussian of opacity 0 draws nothing -- with --layout uv (FORMAT.md
  // 8b) every pixel no gaussian took is one: written inactive (ext.slang's
  // -65504 log scales), so it is neither sorted nor drawn. Its colour and
  // opacity stay in the slot for the easing above.
  if (D <= 0.0 && P.volume == 0u) { lnScale = vec3<f32>(-65504.0); }
  splatsOut[o] = vec4<u32>(bitcast<vec3<u32>>(pos), pack2x16float(vec2<f32>(opacityOut, 0.0)));
  splatsOut[o + 1u] = vec4<u32>(
    pack2x16float(rgb.rg),
    pack2x16float(vec2<f32>(rgb.b, lnScale.x)),
    pack2x16float(lnScale.yz),
    encodeQuat(q));
}
`;

/**
 * Why this player cannot decode a stream with `header`, or null: a reader
 * refuses what it does not know rather than decode it as something else
 * (FORMAT.md §8d: a reader of §8c alone must refuse order 3; the same for a
 * flag or a sample depth it has no code for).
 */
export function unsupportedReason(header) {
  // Flag bits 0-8: hiInVideo, antialiased, chroma, stableOrder, geometry,
  // stagger, relightable, geometry in the video, volume.
  const unknown = (header.flags ?? 0) & ~0x1ff;
  if (unknown)
    return `header flags 0x${unknown.toString(16)} are not known to this player`;
  if (
    header.version !== undefined &&
    header.version !== 1 &&
    header.version !== 2
  )
    return `.athv version ${header.version} is not known to this player`;
  if (header.bits !== 8)
    return `${header.bits}-bit planes are not decoded by this player (8 only)`;
  if (header.geometry && header.geometryOrder > 3)
    return `geometry prediction order ${header.geometryOrder} is not known to this player (0-3)`;
  if (header.hiInVideo && header.positionBlock)
    return "hiInVideo with position blocks is not a valid stream";
  return null;
}

/**
 * Decodes .athv records into a GPU buffer of ext splats. `push(bytes)` takes
 * one record (prefix first); `onFrame(frame, info)` fires when a whole frame
 * has been written to `buffer`.
 */
export class AthvDecoder {
  constructor(device, { capacity, onFrame, onError, onManifest } = {}) {
    this.device = device;
    this.capacity = capacity;
    this.onFrame = onFrame ?? (() => {});
    this.onError = onError ?? ((e) => console.error(e));
    this.onManifest = onManifest ?? (() => {});
    this.header = null;
    this.manifest = null;
    // A medium's loop seam (?fade=N): its last N source frames drawn with
    // their extinction going down to nothing (the last one none), so the loop dissolves into
    // its first frame instead of cutting to it. 0: none.
    this.fadeFrames = 0;
    this.loopFrames = null; // the loop's length (a ladder's index.json)
    this.decoder = null;
    this.codec = null;
    this.pending = new Map();
    this.frames = new Map();
    this.stats = {
      records: 0,
      bytes: 0,
      decoded: 0,
      framesDone: 0,
      dropped: 0,
      // VideoFrames out of the decoder and not yet closed, pictures sent
      // and not yet out, and the decoder's own queue: now and the most seen.
      openFrames: 0,
      openMax: 0,
      inFlightMax: 0,
      queueMax: 0,
      // Smoothed ms: hardware decode (decode() to output, queue included),
      // copyTo of the planes, the wait for the side payload's inflate (run
      // alongside the decode), and a frame's
      // first record in to its splats written.
      decodeMs: 0,
      copyMs: 0,
      inflateMs: 0,
      frameMs: 0,
    };
    this.buffer = device.createBuffer({
      label: "athv splats",
      size: capacity * 32,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    // Degree-1 harmonics, one uint4 a splat (degrees 2 and 3 are not drawn yet).
    // The geometry layer's decoded words per stable index, now and a frame
    // before (FORMAT.md §8c order 2), 32 bytes a splat.
    this.geoState = device.createBuffer({
      label: "athv geometry state",
      size: capacity * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    // The geometry filter's state, 64 bytes a splat (stable order only).
    this.geo = device.createBuffer({
      label: "athv geometry filter",
      size: capacity * 64,
      usage: GPUBufferUsage.STORAGE,
    });
    // Relightable streams: albedo, occlusion and normal a splat (16 bytes).
    this.aux = device.createBuffer({
      label: "athv relight inputs",
      size: capacity * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.sh = device.createBuffer({
      label: "athv SH",
      size: capacity * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.params = device.createBuffer({
      size: 160 + MAX_ATTRIBS * 8,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const module = device.createShaderModule({
      label: "athv decode",
      code: KERNEL,
    });
    this.pipeline = device.createComputePipeline({
      label: "athv decode",
      layout: "auto",
      compute: { module, entryPoint: "main" },
    });
    this.luma = null;
    this.high = null;
    // How much of a stable-order slot's previous colour and opacity a new
    // frame keeps (0 off); the page sets it (?ema=).
    this.emaKeep = 0.5;
    // The geometry filter (stable order): the residual's gain (1 off) and
    // the velocity's correction (?geo= and ?geoVel=).
    this.geoGain = 0.5;
    this.geoVelocity = 0.2;
    this.lastHeader = null;
    this.lastFrame = -1;
    // Splats of the buffer written so far (the largest frame yet).
    this.drawnCount = capacity;
  }

  /** The file header (file mode) gives the layout; a stream's manifest gives it per rendition. */
  setHeader(header) {
    this.header = header;
  }

  setManifest(manifest, rendition = 0) {
    this.manifest = manifest;
    this.useRendition(rendition);
    this.onManifest(manifest);
  }

  /**
   * Decode rendition `id` from now on (the manifest's layout for it). The
   * stream switches at a frame's first picture, so frames never mix two.
   */
  useRendition(id) {
    const manifest = this.manifest;
    const r =
      manifest.renditions.find((x) => x.id === id) ?? manifest.renditions[0];
    if (this.rendition === r) return;
    this.rendition = r;
    this.frames.clear();
    this.header = {
      bits: r.bits,
      restPerColour: r.restPerColour,
      chunkSplats: r.chunkSplats,
      columns: r.columns,
      maxSplats: r.maxSplats,
      hiInVideo: r.hiInVideo,
      chroma: r.chromaPlanes === true,
      stableOrder: r.stableOrder === true,
      geometry: r.geometryLossless === true,
      geometryVideo: r.geometryVideo === true,
      geometryFold: r.geometryFold ?? 0,
      geometryStagger: r.geometryStagger === true,
      geometryInterval: r.geometryKeyInterval ?? 0,
      geometryPositionBits: r.geometryPositionBits ?? 16,
      geometryScaleBits: r.geometryScaleBits ?? 10,
      geometryOrder: r.geometryOrder ?? 2,
      geometryRotationBits: r.geometryRotationBits || 10,
      relightable: r.relightable === true,
      volume: r.volume === true,
      volumeDensityScale: r.volumeDensityScale ?? 0,
      positionBlock: r.positionBlock ?? this.header?.positionBlock ?? 0,
      positionHighBits:
        r.positionHighBits ?? this.header?.positionHighBits ?? 8,
      positionTarget: r.positionTarget ?? this.header?.positionTarget ?? 0,
      frames: manifest.frames,
      rateNum: manifest.fps.num,
      rateDen: manifest.fps.den,
      antialiased: r.antialiased !== false,
    };
  }

  /** Splats the largest frame of any rendition can hold. */
  static capacityOf(manifest) {
    return Math.max(
      ...manifest.renditions.map(
        (r) => r.maxGaussians ?? r.maxSplats * r.picturesPerFrame,
      ),
    );
  }

  /** Whether any rendition has harmonics (the source then carries SH). */
  static hasSh(manifest) {
    return manifest.renditions.some(
      (r) => r.restPerColour >= 3 && r.volume !== true,
    );
  }

  /** Harmonic degrees drawn: 1 when the stream has them (2 and 3 not yet). */
  get numSh() {
    return this.header && this.header.restPerColour >= 3 && !this.header.volume
      ? 1
      : 0;
  }

  /** The mosaic of a header (default the current rendition's). */
  layout(h = this.header) {
    // §9c: a relightable stream's occlusion is one more attribute and one
    // more plane, after the colours.
    const extra = h.relightable ? 1 : 0;
    const attributes = 14 + 3 * h.restPerColour + extra;
    // With chroma one luma plane per colour quantity (§9), not three.
    const folds = [0, 8, 16].map((s) => ((h.geometryFold ?? 0) >> s) & 255);
    const folded = (folds[0] ? 3 : 0) + (folds[1] ? 3 : 0) + (folds[2] ? 3 : 0);
    const planes = h.geometryVideo
      ? // §8e: nine coarse geometry planes, two fine ones a folded attribute, the opacity, the colours.
        10 +
        2 * folded +
        (h.chroma ? 1 + h.restPerColour : 3 + 3 * h.restPerColour)
      : h.geometry
        ? // §8c: the opacity, then the colours.
          (h.chroma ? 2 + h.restPerColour : 4 + 3 * h.restPerColour) + extra
        : (h.chroma ? 12 + h.restPerColour + extra : attributes) +
          (h.hiInVideo ? 3 : 0);
    const chunks = Math.ceil(h.maxSplats / h.chunkSplats);
    const tileHeight = chunks * 64;
    return {
      attributes,
      planes,
      // The occlusion's plane: the last.
      occPlane: planes - 1,
      tileHeight,
      width: h.columns * TILE_W,
      height: Math.ceil(planes / h.columns) * tileHeight,
    };
  }

  ensureDecoder(record) {
    const level = spsLevel(record.sets[1]);
    const codec = `hvc1.1.6.L${level}.B0`;
    const { width, height } = this.layout();
    const key = `${codec} ${width}x${height}`;
    if (
      this.decoder &&
      this.codecKey === key &&
      this.decoder.state === "configured"
    )
      return;
    this.codecKey = key;
    // A decoder that failed is closed already (closing it again throws).
    if (this.decoder && this.decoder.state !== "closed") this.decoder.close();
    // Pictures queued to the old decoder never come out.
    this.pending.clear();
    this.codec = codec;
    const decoder = new VideoDecoder({
      output: (frame) => this.onDecoded(frame),
      error: (e) => {
        if (decoder !== this.decoder) return;
        // The decoder is closed now: its queued pictures are lost, and
        // decoding starts again, on a new one, at the next key.
        this.needKey = true;
        this.pending.clear();
        this.stats.failures = (this.stats.failures ?? 0) + 1;
        this.lastFailure = {
          codec,
          width,
          height,
          header: this.header,
          message: e?.message ?? String(e),
        };
        this.onError(e, this.lastFailure);
      },
    });
    this.decoder = decoder;
    decoder.configure({
      codec,
      codedWidth: width,
      codedHeight: height,
      hardwareAcceleration: "prefer-hardware",
    });
  }

  /** One record from the stream or the file. */
  push(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const prefix = readPrefix(view);
    this.stats.records++;
    this.stats.bytes += bytes.byteLength;
    if (prefix.type === TYPE_MANIFEST) {
      if (!this.manifest) this.setManifest(readManifest(bytes));
      return;
    }
    if (prefix.type !== TYPE_PICTURE || !this.header) return;
    if (this.rendition && prefix.rendition !== this.rendition.id) {
      if (!this.manifest.renditions.some((x) => x.id === prefix.rendition))
        return;
      this.useRendition(prefix.rendition);
    }
    const why = unsupportedReason(this.header);
    if (why) {
      // Said once a header; nothing of it is decoded.
      if (this.refused !== this.header) {
        this.refused = this.header;
        this.onError(new Error(why), {
          refused: true,
          header: this.header,
          message: why,
        });
      }
      return;
    }
    const r = readPicture(bytes);
    // Predicted pictures (a group of pictures, §8e streams): decoded after
    // their key; anything lost or dropped waits for the next key.
    const key = r.key && r.sets.length >= 3;
    if (!key && (this.needKey !== false || !this.decoder)) return;
    // Behind: drop whole frames until the decoder catches up.
    // (Not for a still built from a run of frames: `noSkip`.)
    if (
      !this.noSkip &&
      this.decoder &&
      this.decoder.decodeQueueSize > 2 * r.slices &&
      r.slice === 0
    )
      this.skipFrame = r.frame;
    if (this.skipFrame === r.frame) {
      this.stats.dropped++;
      this.needKey = true;
      return;
    }
    if (key) {
      this.ensureDecoder(r);
      this.needKey = false;
    }
    if (this.decoder.state !== "configured") {
      this.needKey = true;
      return;
    }
    const timestamp = this.stats.records;
    this.pending.set(timestamp, {
      // The rendition's header when queued: a switch while it decodes
      // must not change how it is read.
      header: this.header,
      r,
      // The side payload inflates while the picture decodes.
      high: r.highStored ? inflate(r.high) : null,
      geometry: r.geometryStored ? inflate(r.geometry) : null,
      start: performance.now(),
      ptpNs: prefix.ptpNs,
      received: this.receivedAt,
    });
    this.stats.inFlightMax = Math.max(
      this.stats.inFlightMax,
      this.pending.size,
    );
    this.stats.queueMax = Math.max(
      this.stats.queueMax,
      this.decoder.decodeQueueSize + 1,
    );
    this.decoder.decode(
      new EncodedVideoChunk({
        type: key ? "key" : "delta",
        timestamp,
        data: annexB(r.sets, r.unit),
      }),
    );
  }

  async onDecoded(frame) {
    this.stats.openFrames++;
    this.stats.openMax = Math.max(this.stats.openMax, this.stats.openFrames);
    const close = frame.close.bind(frame);
    let closed = false;
    frame.close = () => {
      if (closed) return;
      closed = true;
      this.stats.openFrames--;
      close();
    };
    const meta = this.pending.get(frame.timestamp);
    this.pending.delete(frame.timestamp);
    if (!meta) {
      frame.close();
      return;
    }
    const { r, header } = meta;
    const { width, height } = this.layout(header);
    const ease = (k, v) => {
      this.stats[k] = this.stats[k] ? this.stats[k] * 0.9 + v * 0.1 : v;
    };
    const tOut = performance.now();
    ease("decodeMs", tOut - meta.start);
    // The decoded picture as is (its planes as the browser shows a video),
    // for a view of the textures; the frame is closed below either way.
    try {
      this.onPicture?.(frame);
    } catch {}
    // What the browser says of the decoded range (Safari: full, as coded).
    this.stats.fullRange = frame.colorSpace?.fullRange ?? null;
    this.stats.format = frame.format;
    let y;
    try {
      const buf = new Uint8Array(frame.allocationSize());
      const planes = await frame.copyTo(buf);
      // The luma, then (with chroma) NV12's interleaved CbCr plane: width
      // bytes a row, height / 2 rows, packed after it.
      const rows = [[planes[0], height]];
      if (header.chroma) rows.push([planes[1], height / 2]);
      const packed =
        planes[0].offset === 0 &&
        planes[0].stride === width &&
        (!header.chroma ||
          (planes[1].offset === width * height && planes[1].stride === width));
      const total = width * height * (header.chroma ? 1.5 : 1);
      if (packed) {
        y = buf.subarray(0, total);
      } else {
        y = new Uint8Array(total);
        let at = 0;
        for (const [{ offset, stride }, n] of rows)
          for (let row = 0; row < n; row++, at += width)
            y.set(
              buf.subarray(
                offset + row * stride,
                offset + row * stride + width,
              ),
              at,
            );
      }
    } finally {
      frame.close();
    }
    const tCopy = performance.now();
    ease("copyMs", tCopy - tOut);
    const high = meta.high ? await meta.high : new Uint8Array(0);
    const geometry = meta.geometry ? await meta.geometry : new Uint8Array(0);
    ease("inflateMs", performance.now() - tCopy);
    this.stats.decoded++;
    let f = this.frames.get(r.frame);
    if (!f) {
      f = {
        start: meta.start,
        slices: new Array(r.slices),
        got: 0,
        ptpNs: meta.ptpNs,
        received: meta.received,
        sourceSplats: r.sourceSplats,
      };
      this.frames.set(r.frame, f);
    }
    if (!f.slices[r.slice]) f.got++;
    // fullRange false: the browser compressed the planes to video range.
    f.header = header;
    f.slices[r.slice] = {
      r,
      y,
      high,
      geometry,
      limited: this.stats.fullRange === false,
    };
    if (f.got === r.slices) {
      this.frames.delete(r.frame);
      // Older incomplete frames never complete now.
      for (const k of this.frames.keys())
        if (k < r.frame) this.frames.delete(k);
      this.writeFrame(r.frame, f);
    }
  }

  ensureBuffers(lumaBytes, highBytes, geometryBytes = 0) {
    const need = (buf, size, label) => {
      if (buf && buf.size >= size) return buf;
      buf?.destroy();
      return this.device.createBuffer({
        label,
        size: Math.max(16, pad4(size)),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    };
    this.luma = need(this.luma, lumaBytes, "athv luma");
    this.high = need(this.high, highBytes, "athv high");
    this.geometryBytes = need(
      this.geometryBytes,
      geometryBytes,
      "athv geometry layer",
    );
    if (
      !this.bindGroup ||
      this.bound !== this.luma ||
      this.boundHigh !== this.high ||
      this.boundGeometry !== this.geometryBytes
    ) {
      this.bound = this.luma;
      this.boundHigh = this.high;
      this.boundGeometry = this.geometryBytes;
      this.bindGroup = this.device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.luma } },
          { binding: 1, resource: { buffer: this.high } },
          { binding: 2, resource: { buffer: this.buffer } },
          { binding: 3, resource: { buffer: this.params } },
          { binding: 4, resource: { buffer: this.sh } },
          { binding: 5, resource: { buffer: this.geo } },
          { binding: 6, resource: { buffer: this.geometryBytes } },
          { binding: 7, resource: { buffer: this.geoState } },
          { binding: 8, resource: { buffer: this.aux } },
        ],
      });
    }
  }

  clearTail(from, to) {
    if (!this.inactive) {
      // ext word 0..3: centre 0, alpha 0; word 5..6: log scales -65504 (half 0xFBFF).
      const one = new Uint32Array(8);
      one[5] = 0xfbff << 16;
      one[6] = 0xfbff | (0xfbff << 16);
      this.inactive = one;
    }
    const n = to - from;
    const words = new Uint32Array(n * 8);
    for (let k = 0; k < n; k++) words.set(this.inactive, k * 8);
    this.device.queue.writeBuffer(this.buffer, from * 32, words);
  }

  writeFrame(frameIndex, f) {
    const h = f.header;
    const { width, tileHeight, height, occPlane, attributes } = this.layout(h);
    // Easing over frames (stable order only): what the buffer holds is the
    // previous frame of the same rendition, at most a few frames back.
    const continues =
      h === this.lastHeader &&
      frameIndex > this.lastFrame &&
      frameIndex - this.lastFrame <= 3;
    const ease = h.stableOrder && continues ? this.emaKeep : 0;
    // The geometry layer carries residuals: only a key frame (or, with
    // staggered keys, a full interval of consecutive frames) starts a chain,
    // and a gap or a switch breaks it until the next one.
    if (h.geometry) {
      const key = f.slices.every(({ r }) => (r.flags & 2) !== 0);
      if (!continues || frameIndex !== this.lastFrame + 1) {
        this.geoChainFrom = h.geometryStagger
          ? frameIndex + Math.max(1, h.geometryInterval)
          : key
            ? frameIndex
            : Number.POSITIVE_INFINITY;
      } else if (key && !h.geometryStagger) {
        this.geoChainFrom = Math.min(this.geoChainFrom, frameIndex);
      }
      this.lastHeader = h;
      this.lastFrame = frameIndex;
      // Decoded (the state must follow every frame) but drawn only once
      // the chain holds.
      f.hidden = frameIndex < this.geoChainFrom;
    }
    this.lastHeader = h;
    this.lastFrame = frameIndex;
    const H = h.positionHighBits;
    // A chunk of the side payload (athenea docs/formats.md 5.6): the
    // blocks' boxes, their own high-bit counts (positionTarget, a byte a
    // block padded to a word), then the high parts.
    const blocks = h.positionBlock ? h.chunkSplats / h.positionBlock : 0;
    const boxBytes = blocks * 12;
    const adaptive = blocks > 0 && h.positionTarget > 0;
    const blockBytes = boxBytes + (adaptive ? Math.ceil(blocks / 4) * 4 : 0);
    const highWide = h.bits > 8;
    const highChunkBytes =
      blockBytes +
      (H > 0 && !h.hiInVideo ? 3 * h.chunkSplats * (highWide ? 2 : 1) : 0);
    const queue = this.device.queue;
    if (h.geometry && this.geoChainFrom === Number.POSITIVE_INFINITY) {
      // Residuals without a base: nothing to decode until a key frame.
      this.stats.waitingKey = (this.stats.waitingKey ?? 0) + 1;
      return;
    }
    for (const { r, y, high, geometry, limited } of f.slices) {
      if (r.firstSplat + r.splats > this.capacity) continue;
      this.ensureBuffers(y.byteLength, high.byteLength, geometry.byteLength);
      if (geometry.byteLength) {
        const padded =
          geometry.byteLength % 4
            ? new Uint8Array(pad4(geometry.byteLength))
            : geometry;
        if (padded !== geometry) padded.set(geometry);
        queue.writeBuffer(this.geometryBytes, 0, padded);
      }
      // width is a multiple of 512, so the plane is whole words.
      queue.writeBuffer(this.luma, 0, y);
      if (high.byteLength) {
        const padded =
          high.byteLength % 4 ? new Uint8Array(pad4(high.byteLength)) : high;
        if (padded !== high) padded.set(high);
        queue.writeBuffer(this.high, 0, padded);
      }
      const p = new ArrayBuffer(160 + MAX_ATTRIBS * 8);
      const u = new Uint32Array(p, 0, 40);
      u.set([
        width,
        tileHeight,
        h.columns,
        r.splats,
        r.firstSplat,
        h.chunkSplats,
        h.positionBlock,
        H,
        highChunkBytes,
        blockBytes,
        h.hiInVideo ? 1 : 0,
        h.restPerColour,
        h.bits,
        h.chroma ? 1 : 0,
        h.restPerColour >= 3 ? 1 : 0,
        height,
        limited ? 1 : 0,
        0,
        0,
        0,
      ]);
      new Float32Array(p, 68, 3).set([ease, this.geoGain, this.geoVelocity]);
      u[21] = h.relightable ? 1 : 0;
      u[22] = occPlane;
      u[23] = attributes - 1;
      // Exact geometry needs no smoothing.
      u[20] =
        h.stableOrder && !h.geometry && this.geoGain < 1
          ? continues
            ? 2
            : 1
          : 0;
      u.set(
        [
          h.geometry ? 1 : 0,
          h.geometryPositionBits,
          h.geometryScaleBits,
          h.geometryOrder,
          h.geometryInterval,
          h.geometryStagger ? 1 : 0,
          r.source,
          h.geometryRotationBits ?? 10,
        ],
        24,
      );
      u[32] = h.geometryVideo ? 1 : 0;
      u[33] = h.geometryFold ?? 0;
      u[34] = h.volume ? 1 : 0;
      u[36] = adaptive ? 1 : 0;
      u[37] = boxBytes;
      u[38] = highWide ? 1 : 0;
      const loop = this.loopFrames ?? this.manifest?.frames ?? 0;
      const fade =
        this.fadeFrames > 0 && loop > 0
          ? Math.min(
              1,
              Math.max(0, (loop - 1 - (r.source % loop)) / this.fadeFrames),
            )
          : 1;
      new Float32Array(p, 140, 1)[0] = h.volume
        ? h.volumeDensityScale * Math.sqrt(2 * Math.PI) * fade
        : 0;
      new Float32Array(p, 160, MAX_ATTRIBS * 2).set(
        r.ranges.subarray(0, MAX_ATTRIBS * 2),
      );
      queue.writeBuffer(this.params, 0, p);
      const encoder = this.device.createCommandEncoder({
        label: "athv decode",
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(Math.ceil(r.splats / 256));
      pass.end();
      queue.submit([encoder.finish()]);
    }
    // Frames hold different numbers of gaussians (the 150k cuts): the
    // buffer's tail past this frame's count is set to inactive splats (all
    // scales 0: ext.slang's -65504 log scale), not left from a larger frame.
    const count = Math.min(f.sourceSplats, this.capacity);
    if (count < this.drawnCount) this.clearTail(count, this.drawnCount);
    this.drawnCount = count;
    this.stats.framesDone++;
    this.stats.frameMs = this.stats.frameMs
      ? this.stats.frameMs * 0.9 + (performance.now() - f.start) * 0.1
      : performance.now() - f.start;
    this.onFrame(frameIndex, {
      ptpNs: f.ptpNs,
      received: f.received,
      splats: f.sourceSplats,
      // Decoded but not to be shown (a geometry chain not yet complete).
      hidden: f.hidden === true,
      relightable: h.relightable === true,
    });
  }
}

/** Records back to back from byte `at` (each sized by its prefix's record_bytes). */
export function splitRecords(bytes, from = 0) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const records = [];
  for (let at = from; at + PREFIX <= bytes.length; ) {
    const n = view.getUint32(at + 20, true);
    if (n < PREFIX || at + n > bytes.length) break;
    records.push(bytes.subarray(at, at + n));
    at += n;
  }
  return records;
}

/** Records of a whole .athv file (after its 128-byte header), with the header. */
export function splitFile(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return { header: readFileHeader(view), records: splitRecords(bytes, 128) };
}
