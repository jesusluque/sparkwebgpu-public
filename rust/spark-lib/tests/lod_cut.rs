//! The core traversal (spark_lib::lod_cut) on small fixtures, through its
//! public API only (what a native player links): a compact paged tree from
//! test/fixtures/athc/compact_pages.athc, quantized three ways, with every
//! cull, the node pool's neighbours, the stack, the stream, a frustum, an
//! evicted page and a budget that binds; and a plain tree with LODE bounds
//! through `traverse`, `dynamic_traverse` and `tree_level`.
//!
//! The digests were taken from spark-rs's lod_tree.rs before the split
//! (thread DG), so the core's cut is the old one bit for bit.

use spark_lib::athc_compact::traversal_input;
use spark_lib::athc_v3::{gunzip, parse_v3, SectionId};
use spark_lib::lod_cut::{cut_field, CompactQuant, CutSink, LodCut, TraverseInput, TraverseOut, VecSink, PENDING, QUANT_RECORD_BITS};

/// FNV-1a, 64 bits, over words.
#[derive(Clone, Copy)]
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    fn word(&mut self, w: u32) {
        for b in w.to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
    fn words(&mut self, ws: &[u32]) {
        self.word(ws.len() as u32);
        for &w in ws {
            self.word(w);
        }
    }
}

fn digest_out(d: &mut Digest, out: &TraverseOut, sink: &VecSink) {
    d.words(&out.lod_ids);
    d.word(out.touched.len() as u32);
    for &(a, b) in &out.touched {
        d.word(a);
        d.word(b);
    }
    d.word(out.min_pixel_scale.to_bits());
    for v in [out.output_size, out.frontier_size, out.leaf_count as usize, out.culled_count as usize, out.occluded_count as usize] {
        d.word(v as u32);
    }
    d.word(sink.fields.len() as u32);
    for f in &sink.fields {
        for v in f {
            d.words(v);
        }
    }
}

/// The fixture: compact_pages.athc (CMPC v4; no cones nor occlusion
/// indices: the culls are the plain tree's).
const FIXTURE: &[u8] = include_bytes!("../../../test/fixtures/athc/compact_pages.athc");

/// A fixture's pages: (traversal input, box as 6 floats, node count).
fn fixture_pages(bytes: &[u8]) -> Vec<(Vec<u8>, Vec<f32>, usize)> {
    let layout = parse_v3(bytes).unwrap();
    let k4 = layout.sections.iter().position(|s| s.id == SectionId::Compact).unwrap();
    layout
        .blocks
        .iter()
        .enumerate()
        .map(|(p, b)| {
            let n = b.n as usize;
            let span = b.spans[k4];
            let raw = gunzip(&bytes[span.offset as usize..][..span.stored as usize]).unwrap();
            let head: Vec<f32> = layout.pages[p].compact[..6].iter().map(|w| f32::from_bits(*w)).collect();
            (traversal_input(&raw, n), head, n)
        })
        .collect()
}

/// A view at `eye` looking at `target`, z up: the view-to-object matrix,
/// column major.
fn view(eye: [f32; 3], target: [f32; 3]) -> Vec<f32> {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let norm = |a: [f32; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        [a[0] / l, a[1] / l, a[2] / l]
    };
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let fwd = norm(sub(target, eye));
    let right = norm(cross(fwd, [0.0, 0.0, 1.0]));
    let up = cross(right, fwd);
    vec![right[0], right[1], right[2], 0.0, up[0], up[1], up[2], 0.0, -fwd[0], -fwd[1], -fwd[2], 0.0, eye[0], eye[1], eye[2], 1.0]
}

/// A null sink that counts the cut (a check that the stream's chunks add up).
struct Count(usize);

impl CutSink for Count {
    fn start(&mut self, _: usize, _: usize, _: usize) {}
    fn put(&mut self, _: usize, field: usize, _: usize, data: &[u32]) {
        if field == cut_field::INDICES {
            self.0 += data.len();
        }
    }
}

const SLOT: u32 = 3072;

/// The compact cut's digest, every configuration of the fixture's tree.
fn compact_digest() -> (u64, usize, usize, [u32; 2]) {
    let mut d = Digest::new();
    let mut cuts = 0usize;
    let mut pendings = 0usize;
    let mut culls = [0u32; 2];
    compact_digest_of(FIXTURE, &mut d, &mut cuts, &mut pendings, &mut culls);
    (d.0, cuts, pendings, culls)
}

fn compact_digest_of(bytes: &[u8], d: &mut Digest, cuts: &mut usize, pendings: &mut usize, culls: &mut [u32; 2]) {
    let pages = fixture_pages(bytes);
    let (lo, hi) = pages.iter().fold(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |(lo, hi), (_, b, _)| {
        ([lo[0].min(b[0]), lo[1].min(b[1]), lo[2].min(b[2])], [hi[0].max(b[3]), hi[1].max(b[4]), hi[2].max(b[5])])
    });
    let c = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    let r = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt().max(1.0e-3);
    let quants = [
        CompactQuant::default(),
        CompactQuant { centre_bits: 9, ..QUANT_RECORD_BITS },
        QUANT_RECORD_BITS,
        CompactQuant { centre_bits: 12, eps_bits: 6, rho_bits: 6, theta_bits: 5, axis_bits: 4 },
    ];
    // A codebook: entry k closed but for k % 7 open cells (some entries all closed).
    let codebook: Vec<u32> = (0..512u32)
        .flat_map(|k| {
            let mut m = [0u32; 8];
            for j in 0..(k % 7) {
                let bit = ((k * 37 + j * 101) % 256) as usize;
                m[bit >> 5] |= 1 << (bit & 31);
            }
            m
        })
        .collect();
    for q in quants {
        let mut cut = LodCut::new();
        cut.set_compact_quant(q);
        let id = cut.new_tree(SLOT * pages.len() as u32, Some(SLOT), true);
        cut.set_occlusion_codebook(id, codebook.clone(), [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]).unwrap();
        // Pool slots in reverse page order (the pool is not the file's order).
        let np = pages.len() as u32;
        for (p, (input, head, n)) in pages.iter().enumerate() {
            let slot = np - 1 - p as u32;
            cut.put_compact_page(id, slot * SLOT, (p as u32) << 16, *n as u32, Some(input), head).unwrap();
        }
        let root = np - 1;
        for evict in [false, true] {
            if evict && np > 1 {
                // Pages 3 and 7 leave: their parents' cut is PENDING.
                for p in [3u32, 7] {
                    cut.put_compact_page(id, (np - 1 - p) * SLOT, p << 16, 0, None, &pages[p as usize].1).unwrap();
                }
            }
            for (ei, eye) in [[c[0], c[1] - 0.15 * r, c[2] + 0.05 * r], [lo[0] + 1.0, -1.0, 0.3], [hi[0] - 3.0, 0.5, -0.4], [c[0] + 2.0 * r, c[1] - 1.5 * r, c[2] + 0.7 * r]].iter().enumerate() {
                let v = view(*eye, c);
                for &tau in &[3.0e-4f32, 1.0e-3, 4.0e-3] {
                    for &(error, back, occl, neighbours, unordered, stream, frustum, budget) in &[
                        (true, Some(-1.0f32), true, true, true, false, true, 1u32 << 24),
                        (true, Some(-1.0), true, true, true, true, false, 1 << 24),
                        (true, Some(-1.0), false, true, false, false, true, 1 << 24),
                        (true, Some(0.01), true, false, false, false, false, 1 << 24),
                        (true, None, false, true, true, false, false, 1 << 24),
                        (false, None, false, false, false, false, false, 1 << 24),
                        (true, Some(-1.0), true, true, true, false, false, 300),
                        (true, None, false, true, true, true, true, 500),
                    ] {
                        let fr = [0.6f32, 0.45, 0.125];
                        let p = TraverseInput {
                            max_splats: budget,
                            pixel_scale_limit: tau,
                            lod_ids: &[id],
                            root_pages: &[root],
                            view_to_objects: &v,
                            lod_scales: &[1.0],
                            behind_foveates: &[0.2],
                            cone_foveates: &[0.4],
                            cone_fov0s: &[70.0],
                            cone_fovs: &[110.0],
                            frustums: if frustum { &fr } else { &[] },
                            error_limit: error.then_some(tau * 1.5),
                            back_cull_min: back,
                            occlusion_cull: Some(occl),
                            error_size_k: None,
                            neighbours: Some(neighbours),
                            unordered,
                            stream,
                            ..Default::default()
                        };
                        let mut sink = VecSink::default();
                        let out = cut.traverse(&p, &mut sink).unwrap();
                        d.word(ei as u32);
                        culls[0] += out.culled_count;
                        culls[1] += out.occluded_count;
                        digest_out(d, &out, &sink);
                        let n: usize = sink.fields.iter().map(|f| f[cut_field::INDICES].len()).sum();
                        *cuts += n;
                        *pendings += sink.fields.iter().map(|f| f[cut_field::KID_COUNTS].iter().filter(|&&k| k & PENDING != 0).count()).sum::<usize>();
                        if stream {
                            let mut count = Count(0);
                            cut.traverse(&p, &mut count).unwrap();
                            assert_eq!(count.0, n);
                        }
                    }
                }
            }
        }
    }
}

/// A plain tree: a binary tree of `levels` levels over a line of leaves,
/// with LODE bounds on every other merge; 4 words a node and 2 of LODE.
fn plain_tree(levels: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let h = |x: f32| half::f16::from_f32(x).to_bits() as u32;
    // Nodes level by level from the root: level l has 2^l nodes; node k at
    // level l has children 2k, 2k+1 at level l+1.
    let mut words = vec![];
    let mut errors = vec![];
    let mut occlusion = vec![];
    let mut first = vec![0u32; levels as usize + 1];
    for l in 0..levels {
        first[l as usize + 1] = first[l as usize] + (1 << l);
    }
    for l in 0..levels {
        let n = 1u32 << l;
        for k in 0..n {
            let width = 8.0 / n as f32;
            let x = -4.0 + width * (k as f32 + 0.5);
            let (y, z) = ((k as f32 * 0.37).sin() * 0.5, (k as f32 * 0.11).cos() * 0.3);
            let size = width * 0.6;
            let leaf = l + 1 == levels;
            words.extend_from_slice(&[h(x) | h(y) << 16, h(z) | h(size) << 16, if leaf { 0 } else { 2 }, if leaf { 0 } else { first[l as usize + 1] + 2 * k }]);
            if !leaf && k % 2 == 0 {
                errors.extend_from_slice(&[h(size * 0.3) | h(width) << 16, h(0.4) | (128u32 | 200 << 8) << 16]);
            } else {
                errors.extend_from_slice(&[0, 0]);
            }
            occlusion.push(k % 5);
        }
    }
    (words, errors, occlusion)
}

fn plain_digest() -> (u64, u64, [u32; 2]) {
    let (words, errors, occl) = plain_tree(12);
    let n = (words.len() / 4) as u32;
    let mut d = Digest::new();
    let mut e = Digest::new();
    let mut cut = LodCut::new();
    let id = cut.init_tree(n, &words[..], Some(&errors[..]), Some(&occl[..]));
    // Entries 1..4 (index k: entry k - 1): entry 0 all closed, the others a few open cells.
    let codebook: Vec<u32> = (0..4u32).flat_map(|k| {
        let mut m = [0u32; 8];
        for j in 0..(3 * k) {
            let bit = ((k * 53 + j * 29) % 256) as usize;
            m[bit >> 5] |= 1 << (bit & 31);
        }
        m
    }).collect();
    cut.set_occlusion_codebook(id, codebook, [-4.5, -0.6, -0.4, 4.5, 0.6, 0.4]).unwrap();
    let mut culls = [0u32; 2];
    for level in [0u32, 3, 9, 40] {
        e.words(&cut.tree_level(id, level).unwrap());
    }
    for eye in [[0.0f32, -6.0, 1.0], [3.5, -0.5, 0.2], [-30.0, 10.0, 4.0]] {
        let v = view(eye, [0.0, 0.0, 0.0]);
        for &tau in &[2.0e-3f32, 1.0e-2, 5.0e-2] {
            for &(error, k, back, occl, budget) in &[
                (false, None, None, false, 1u32 << 20),
                (true, None, Some(0.0f32), false, 1 << 20),
                (true, None, Some(-1.0f32), true, 1 << 20),
                (true, None, Some(0.02f32), true, 1 << 20),
                (true, Some(2.0f32), None, false, 1 << 20),
                (false, None, None, false, 100),
            ] {
                let p = TraverseInput {
                    max_splats: budget,
                    pixel_scale_limit: tau,
                    lod_ids: &[id, id],
                    root_pages: &[0, u32::MAX],
                    view_to_objects: &[v.clone(), v.clone()].concat(),
                    lod_scales: &[1.0, 0.5],
                    behind_foveates: &[0.3, 0.3],
                    cone_foveates: &[0.5, 0.5],
                    cone_fov0s: &[60.0, 60.0],
                    cone_fovs: &[120.0, 120.0],
                    error_limit: error.then_some(tau),
                    error_size_k: k,
                    back_cull_min: back,
                    occlusion_cull: Some(occl),
                    ..Default::default()
                };
                let mut sink = VecSink::default();
                let out = cut.traverse(&p, &mut sink).unwrap();
                digest_out(&mut d, &out, &sink);
                culls[0] += out.culled_count;
                culls[1] += out.occluded_count;
                let dy = cut.dynamic_traverse(&p).unwrap();
                e.word(dy.pixel_limit.to_bits());
                for (id, c) in &dy.instances {
                    e.word(*id);
                    e.words(c);
                }
                for &(a, b) in &dy.touched {
                    e.word(a);
                    e.word(b);
                }
                for v in [dy.output_size as u32, dy.leaf_count, dy.missing_count] {
                    e.word(v);
                }
            }
        }
    }
    (d.0, e.0, culls)
}

#[test]
// The digests were recorded on macOS: the scene is built with sin and cos,
// which round differently in other platforms' libm, so the cut is another.
#[cfg_attr(not(target_os = "macos"), ignore = "digests recorded on macOS (libm rounding)")]
fn compact_cut_is_the_old_cut() {
    let (digest, cuts, pendings, culls) = compact_digest();
    eprintln!("compact: digest {digest:#018x}, {cuts} cut nodes, {pendings} pending, {} back-culled, {} occluded", culls[0], culls[1]);
    assert!(cuts > 0 && pendings > 0);
    assert_eq!(digest, COMPACT_DIGEST, "the compact cut differs from spark-rs's before the split");
}

#[test]
// The digests were recorded on macOS: the scene is built with sin and cos,
// which round differently in other platforms' libm, so the cut is another.
#[cfg_attr(not(target_os = "macos"), ignore = "digests recorded on macOS (libm rounding)")]
fn plain_cut_is_the_old_cut() {
    let (digest, dynamic, culls) = plain_digest();
    eprintln!("plain: digest {digest:#018x}, dynamic and levels {dynamic:#018x}, {} back-culled, {} occluded", culls[0], culls[1]);
    assert!(culls[0] > 0 && culls[1] > 0);
    assert_eq!(digest, PLAIN_DIGEST, "the plain cut differs from spark-rs's before the split");
    assert_eq!(dynamic, DYNAMIC_DIGEST, "the dynamic cut or the levels differ");
}

/// From spark-rs lod_tree.rs at webgpu c745955 (the same calls through its
/// private functions).
const COMPACT_DIGEST: u64 = 0x952efdbf009998c7;
const PLAIN_DIGEST: u64 = 0x29d50b92499c53a2;
/// The dynamic traversal and `tree_level` return JS objects in spark-rs,
/// so no native digest of the old code: this is the core's, and the WASM
/// builds before and after the split gave the same objects (thread DG).
const DYNAMIC_DIGEST: u64 = 0xbfbbe079bbe3a829;


