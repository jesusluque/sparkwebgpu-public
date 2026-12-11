// The stream's environment (an ANC record, FORMAT.md §9b): a Radiance .hdr read
// here (header and both run-length encodings) and drawn as a lat-long
// background by a WGSL pass of its own, without three's loaders or
// materials.

/**
 * Radiance RGBE (.hdr): { width, height, rgbe, rgba }, top row first: rgbe
 * the bytes as stored (4 a texel), rgba a Float32Array made when first read.
 */
export function parseRGBE(buffer) {
  const bytes = new Uint8Array(buffer);
  let at = 0;
  const line = () => {
    let s = "";
    while (at < bytes.length && bytes[at] !== 0x0a)
      s += String.fromCharCode(bytes[at++]);
    at++;
    return s;
  };
  const magic = line();
  if (!magic.startsWith("#?")) throw new Error("not a Radiance file");
  let format = "";
  for (let l = line(); l !== ""; l = line())
    if (l.startsWith("FORMAT=")) format = l.slice(7);
  if (format && format !== "32-bit_rle_rgbe")
    throw new Error(`unsupported ${format}`);
  const size = line().match(/^([-+])Y (\d+) ([-+])X (\d+)$/);
  if (!size) throw new Error("unsupported orientation");
  const height = Number(size[2]);
  const width = Number(size[4]);
  const flipY = size[1] === "+";
  const flipX = size[3] === "-";
  const rgbe = new Uint8Array(width * height * 4);
  const row = new Uint8Array(width * 4);
  for (let y = 0; y < height; y++) {
    const newRle =
      width >= 8 &&
      width < 0x8000 &&
      bytes[at] === 2 &&
      bytes[at + 1] === 2 &&
      !(bytes[at + 2] & 0x80);
    if (newRle) {
      if (((bytes[at + 2] << 8) | bytes[at + 3]) !== width)
        throw new Error("bad scanline");
      at += 4;
      // Four planes (R, G, B, E), each runs and literals.
      for (let c = 0; c < 4; c++) {
        for (let x = 0; x < width; ) {
          let n = bytes[at++];
          if (n > 128) {
            n -= 128;
            const v = bytes[at++];
            for (let k = 0; k < n; k++) row[4 * x++ + c] = v;
          } else {
            for (let k = 0; k < n; k++) row[4 * x++ + c] = bytes[at++];
          }
        }
      }
    } else {
      // Flat (or the old run-length form, runs as (1, 1, 1, count)).
      let shift = 0;
      for (let x = 0; x < width; ) {
        const r = bytes[at];
        const g = bytes[at + 1];
        const b = bytes[at + 2];
        const e = bytes[at + 3];
        at += 4;
        if (r === 1 && g === 1 && b === 1) {
          const n = e << shift;
          for (let k = 0; k < n; k++, x++)
            row.copyWithin(4 * x, 4 * (x - 1), 4 * x);
          shift += 8;
        } else {
          row.set([r, g, b, e], 4 * x++);
          shift = 0;
        }
      }
    }
    const dy = flipY ? height - 1 - y : y;
    if (!flipX) rgbe.set(row, dy * width * 4);
    else
      for (let x = 0; x < width; x++)
        rgbe.set(
          row.subarray(4 * x, 4 * x + 4),
          (dy * width + width - 1 - x) * 4,
        );
  }
  let rgba = null;
  return {
    width,
    height,
    rgbe,
    get rgba() {
      if (!rgba) {
        rgba = new Float32Array(width * height * 4);
        for (let i = 0; i < width * height; i++) {
          const e = rgbe[4 * i + 3];
          const f = e ? 2 ** (e - 136) : 0; // ldexp(1, e - 128 - 8)
          rgba[4 * i] = rgbe[4 * i] * f;
          rgba[4 * i + 1] = rgbe[4 * i + 1] * f;
          rgba[4 * i + 2] = rgbe[4 * i + 2] * f;
          rgba[4 * i + 3] = 1;
        }
      }
      return rgba;
    },
  };
}

// Half bits of every RGBE component: [e * 256 + m] = half(m * 2^(e - 136)),
// so a map converts by lookups (a 2k map in tens of ms, not seconds).
let rgbeHalves = null;
function rgbeToHalfTable() {
  if (!rgbeHalves) {
    rgbeHalves = new Uint16Array(65536);
    for (let e = 1; e < 256; e++)
      for (let m = 0; m < 256; m++)
        rgbeHalves[e * 256 + m] = toHalf(m * 2 ** (e - 136));
  }
  return rgbeHalves;
}

const halfF = new Float32Array(1);
const halfU = new Uint32Array(halfF.buffer);
/** Float32 to IEEE half bits (round to nearest even, saturating at 65504). */
function toHalf(v) {
  const f = halfF;
  const u = halfU;
  f[0] = Math.min(Math.max(v, -65504), 65504);
  const x = u[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp;
    const half = mant >> shift;
    const rest = mant & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    return sign | (half + (rest > mid || (rest === mid && half & 1) ? 1 : 0));
  }
  const half = (exp << 10) | (mant >> 13);
  const rest = mant & 0x1fff;
  return (
    sign | (half + (rest > 0x1000 || (rest === 0x1000 && half & 1) ? 1 : 0))
  );
}

const ENV_WGSL = /* wgsl */ `
struct Env {
  invViewProj: mat4x4<f32>,
  // Rows of toWorld^-1 (render space -> the map's own directions), and the
  // gain (intensity * 2^exposure) in w of the first.
  fromWorld0: vec4<f32>, fromWorld1: vec4<f32>, fromWorld2: vec4<f32>,
}
@group(0) @binding(0) var<uniform> E: Env;
@group(0) @binding(1) var map: texture_2d<f32>;
@group(0) @binding(2) var mapSampler: sampler;

struct Out { @builtin(position) pos: vec4<f32>, @location(0) ndc: vec2<f32> }
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: Out;
  o.pos = vec4<f32>(p, 1.0, 1.0);
  o.ndc = p;
  return o;
}
const PI = 3.14159265358979;
@fragment fn fs(in: Out) -> @location(0) vec4<f32> {
  let near = E.invViewProj * vec4<f32>(in.ndc, 0.0, 1.0);
  let far = E.invViewProj * vec4<f32>(in.ndc, 1.0, 1.0);
  let world = normalize(far.xyz / far.w - near.xyz / near.w);
  let d = vec3<f32>(dot(E.fromWorld0.xyz, world), dot(E.fromWorld1.xyz, world), dot(E.fromWorld2.xyz, world));
  // athenea's lat-long (FORMAT.md §9b, domeUv): +Y is the top row,
  // u = frac((atan2(z, x) + pi/2) / 2pi) from the left column (0.5 looks
  // at +Z, 0.25 at +X, 0.75 at -X), t = acos(y) / pi from the top row.
  let u = fract((atan2(d.z, d.x) + 0.5 * PI) / (2.0 * PI));
  let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
  let c = textureSampleLevel(map, mapSampler, vec2<f32>(u, v), 0.0).rgb * E.fromWorld0.w;
  return vec4<f32>(c, 1.0);
}
`;

/** Draws a lat-long environment as the background of a colour target. */
export class EnvBackground {
  constructor(device, format) {
    this.device = device;
    this.format = format;
    const module = device.createShaderModule({
      label: "athv env",
      code: ENV_WGSL,
    });
    this.pipeline = device.createRenderPipeline({
      label: "athv env",
      layout: "auto",
      vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
    this.uniforms = device.createBuffer({
      size: 112,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "repeat",
    });
    this.texture = null;
    this.enabled = false;
  }

  /** The decoded map ({ width, height, rgbe or rgba }), as a half-float texture. */
  setImage(image) {
    const { width, height } = image;
    this.texture?.destroy();
    this.texture = this.device.createTexture({
      label: "athv env map",
      size: [width, height],
      format: "rgba16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const halves = new Uint16Array(width * height * 4);
    if (image.rgbe) {
      const table = rgbeToHalfTable();
      const rgbe = image.rgbe;
      const one = toHalf(1);
      for (let i = 0; i < width * height; i++) {
        const e = rgbe[4 * i + 3] << 8;
        halves[4 * i] = table[e | rgbe[4 * i]];
        halves[4 * i + 1] = table[e | rgbe[4 * i + 1]];
        halves[4 * i + 2] = table[e | rgbe[4 * i + 2]];
        halves[4 * i + 3] = one;
      }
    } else {
      const rgba = image.rgba;
      for (let i = 0; i < rgba.length; i++) halves[i] = toHalf(rgba[i]);
    }
    this.device.queue.writeTexture(
      { texture: this.texture },
      halves,
      { bytesPerRow: width * 8 },
      [width, height],
    );
    this.bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms } },
        { binding: 1, resource: this.texture.createView() },
        { binding: 2, resource: this.sampler },
      ],
    });
    this.enabled = true;
    // A relightable stream projects the new map's light (AthvRelight).
    this.onImage?.(this.texture);
  }

  /**
   * invViewProj: 16 numbers column-major (render space). fromWorld: 9
   * numbers row-major, render space to the map's directions. gain: linear.
   */
  draw(encoder, view, invViewProj, fromWorld, gain) {
    if (!this.enabled) return;
    const u = new Float32Array(28);
    u.set(invViewProj, 0);
    u.set([fromWorld[0], fromWorld[1], fromWorld[2], gain], 16);
    u.set([fromWorld[3], fromWorld[4], fromWorld[5], 0], 20);
    u.set([fromWorld[6], fromWorld[7], fromWorld[8], 0], 24);
    this.device.queue.writeBuffer(this.uniforms, 0, u);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view, loadOp: "load", storeOp: "store" }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
  }
}

// --- Relighting (FORMAT.md §9c) ----------------------------------------------
//
// A relightable stream carries each gaussian's albedo and occlusion, not its
// light. The map's light is projected once onto nine harmonics (a reduction
// on the GPU over every texel, weighted by its solid angle), and every frame
// each splat's colour is
//   albedo * occlusion * E(n) / pi * gain
// with E the irradiance of those harmonics (Ramamoorthi and Hanrahan: band l
// scaled by pi, 2 pi / 3, pi / 4) along the gaussian's normal n -- its
// shortest axis, turned towards the eye (athenea's splatNormal: a gaussian is
// two-sided, and a feather seen from behind is lit from that side). The
// colour is written sRGB encoded, as the stream's own colours are.

const SH_WGSL = /* wgsl */ `
@group(0) @binding(0) var map: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> shOut: array<vec4<f32>, 9>;
const PI = 3.14159265358979;
const N = 64u;
var<workgroup> part: array<array<vec3<f32>, 9>, N>;
fn basis(d: vec3<f32>) -> array<f32, 9> {
  return array<f32, 9>(0.282095, 0.488603 * d.y, 0.488603 * d.z, 0.488603 * d.x,
    1.092548 * d.x * d.y, 1.092548 * d.y * d.z, 0.315392 * (3.0 * d.z * d.z - 1.0),
    1.092548 * d.x * d.z, 0.546274 * (d.x * d.x - d.y * d.y));
}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) t: u32) {
  let size = textureDimensions(map);
  let w = size.x;
  let h = size.y;
  var acc: array<vec3<f32>, 9>;
  for (var k = 0u; k < 9u; k++) { acc[k] = vec3<f32>(0.0); }
  for (var i = t; i < w * h; i += N) {
    let x = i % w;
    let y = i / w;
    // athenea's lat-long (§9b): t = acos(dy) / pi from the top row,
    // u = frac((atan2(dz, dx) + pi/2) / 2pi) from the left column.
    let theta = (f32(y) + 0.5) / f32(h) * PI;
    let phi = (f32(x) + 0.5) / f32(w) * 2.0 * PI - 0.5 * PI;
    let st = sin(theta);
    let d = vec3<f32>(st * cos(phi), cos(theta), st * sin(phi));
    let dw = (2.0 * PI / f32(w)) * (PI / f32(h)) * st;
    let c = textureLoad(map, vec2<u32>(x, y), 0).rgb * dw;
    let b = basis(d);
    for (var k = 0u; k < 9u; k++) { acc[k] += c * b[k]; }
  }
  for (var k = 0u; k < 9u; k++) { part[t][k] = acc[k]; }
  workgroupBarrier();
  for (var stride = N / 2u; stride > 0u; stride /= 2u) {
    if (t < stride) {
      for (var k = 0u; k < 9u; k++) { part[t][k] += part[t + stride][k]; }
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    for (var k = 0u; k < 9u; k++) { shOut[k] = vec4<f32>(part[0][k], 0.0); }
  }
}
`;

const RELIGHT_WGSL = /* wgsl */ `
struct R {
  // The eye in the stream's space, the splats to light.
  eye: vec3<f32>, count: u32,
  // Rows of transpose(toWorld): stream space -> the map's directions; the
  // gain (intensity * 2^exposure) in w of the first.
  m0: vec4<f32>, m1: vec4<f32>, m2: vec4<f32>,
  sh: array<vec4<f32>, 9>,
}
@group(0) @binding(0) var<uniform> U: R;
@group(0) @binding(1) var<storage, read> aux: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> splats: array<vec4<u32>>;
fn toLinear(c: vec3<f32>) -> vec3<f32> {
  return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}
fn toSrgb(c: vec3<f32>) -> vec3<f32> {
  return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= U.count) { return; }
  let a = aux[j];
  let albedo = vec3<f32>(unpack2x16float(a.x), unpack2x16float(a.y).x);
  let occ = unpack2x16float(a.y).y;
  var n = vec3<f32>(unpack2x16float(a.z), unpack2x16float(a.w).x);
  let s0 = splats[2u * j];
  let pos = bitcast<vec3<f32>>(s0.xyz);
  if (dot(n, U.eye - pos) < 0.0) { n = -n; }
  let d = normalize(vec3<f32>(dot(U.m0.xyz, n), dot(U.m1.xyz, n), dot(U.m2.xyz, n)));
  // Irradiance: sum of A_l L_lm Y_lm(d), A = (pi, 2pi/3, pi/4).
  let A0 = 3.14159265; let A1 = 2.0943951; let A2 = 0.78539816;
  var e = A0 * 0.282095 * U.sh[0].rgb
        + A1 * 0.488603 * (U.sh[1].rgb * d.y + U.sh[2].rgb * d.z + U.sh[3].rgb * d.x)
        + A2 * (1.092548 * (U.sh[4].rgb * d.x * d.y + U.sh[5].rgb * d.y * d.z + U.sh[7].rgb * d.x * d.z)
                + 0.315392 * U.sh[6].rgb * (3.0 * d.z * d.z - 1.0)
                + 0.546274 * U.sh[8].rgb * (d.x * d.x - d.y * d.y));
  e = max(e, vec3<f32>(0.0));
  let lit = toLinear(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0))) * occ * e * (U.m0.w / 3.14159265);
  let rgb = toSrgb(lit);
  var s1 = splats[2u * j + 1u];
  s1.x = pack2x16float(rgb.rg);
  s1.y = (s1.y & 0xFFFF0000u) | (pack2x16float(vec2<f32>(rgb.b, 0.0)) & 0xFFFFu);
  splats[2u * j + 1u] = s1;
}
`;

/**
 * Lights a relightable stream's splats (FORMAT.md §9c) by a lat-long map's
 * irradiance. `project(texture)` takes a map's nine harmonics on the GPU;
 * without one (`neutral()`) a soft white dome is used, brighter above
 * (L = 0.8 + 0.4 up, in the map's frame), so the bird is never black.
 */
export class AthvRelight {
  constructor(device) {
    this.device = device;
    this.shBuffer = device.createBuffer({
      label: "athv env harmonics",
      size: 9 * 16,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    this.uniforms = device.createBuffer({
      label: "athv relight",
      size: 64 + 9 * 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.project_ = device.createComputePipeline({
      label: "athv env harmonics",
      layout: "auto",
      compute: {
        module: device.createShaderModule({ code: SH_WGSL }),
        entryPoint: "main",
      },
    });
    this.relight_ = device.createComputePipeline({
      label: "athv relight",
      layout: "auto",
      compute: {
        module: device.createShaderModule({ code: RELIGHT_WGSL }),
        entryPoint: "main",
      },
    });
    this.neutral();
    this.bindings = new Map();
  }

  /** The soft white dome: L = 0.8 + 0.4 y (map frame), as harmonics. */
  neutral() {
    const sh = new Float32Array(36);
    const l00 = 0.8 * Math.sqrt(4 * Math.PI); // 0.8 * 4pi * Y00
    const l1y = (0.4 * 0.488603 * 4 * Math.PI) / 3;
    sh.set([l00, l00, l00, 0], 0);
    sh.set([l1y, l1y, l1y, 0], 4);
    this.device.queue.writeBuffer(this.shBuffer, 0, sh);
    this.source = "neutral";
    this.version = (this.version ?? 0) + 1;
  }

  /** The map's light as nine harmonics (rgba16float lat-long texture). */
  project(texture) {
    const bind = this.device.createBindGroup({
      layout: this.project_.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: texture.createView() },
        { binding: 1, resource: { buffer: this.shBuffer } },
      ],
    });
    const encoder = this.device.createCommandEncoder({
      label: "athv env harmonics",
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.project_);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(1);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.source = "map";
    this.version = (this.version ?? 0) + 1;
  }

  /** The harmonics read back (9 x rgb), for a check. */
  async read() {
    const b = this.device.createBuffer({
      size: 144,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const e = this.device.createCommandEncoder();
    e.copyBufferToBuffer(this.shBuffer, 0, b, 0, 144);
    this.device.queue.submit([e.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const out = Array.from(new Float32Array(b.getMappedRange()));
    b.destroy();
    return out;
  }

  /**
   * Lights `count` splats of `splats` (ext words, 32 bytes each) from `aux`.
   * eye: the camera in the stream's space; fromStreamToMap: 9 numbers
   * row-major (transpose of toWorld); gain: linear.
   */
  run(aux, splats, count, eye, fromStreamToMap, gain) {
    if (!count) return;
    const u = new Float32Array(16 + 36);
    u.set([eye[0], eye[1], eye[2]], 0);
    new Uint32Array(u.buffer, 12, 1)[0] = count;
    const m = fromStreamToMap;
    u.set([m[0], m[1], m[2], gain], 4);
    u.set([m[3], m[4], m[5], 0], 8);
    u.set([m[6], m[7], m[8], 0], 12);
    this.device.queue.writeBuffer(this.uniforms, 0, u.subarray(0, 16));
    let bind = this.bindings.get(splats);
    if (!bind || bind.aux !== aux) {
      bind = {
        aux,
        group: this.device.createBindGroup({
          layout: this.relight_.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.uniforms } },
            { binding: 1, resource: { buffer: aux } },
            { binding: 2, resource: { buffer: splats } },
          ],
        }),
      };
      this.bindings.set(splats, bind);
    }
    const encoder = this.device.createCommandEncoder({ label: "athv relight" });
    // The harmonics into the uniform block (sh), then the pass.
    encoder.copyBufferToBuffer(this.shBuffer, 0, this.uniforms, 64, 144);
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.relight_);
    pass.setBindGroup(0, bind.group);
    pass.dispatchWorkgroups(Math.ceil(count / 256));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
