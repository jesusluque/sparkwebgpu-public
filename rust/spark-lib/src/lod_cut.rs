//! The LoD cut: spark's LoD trees and their traversal (the size cut, the
//! error cut, the compact paged trees of the node pool and their packed
//! records, the back-face, occlusion and frustum culls), in plain Rust over
//! slices, so that spark-rs (WASM) and a native player link the same code.
//! spark-rs `lod_tree.rs` only wraps a thread_local `LodCut` for JS.
//!
//! The flow: `LodCut::new`, then trees by `new_tree` (compact: pages by
//! `put_compact_page`), `new_shared_tree` (pieces sharing a pool),
//! `init_tree` / `update_trees` (plain trees); `set_compact_quant` before a
//! compact tree is made; `set_occlusion_codebook`; then each frame
//! `traverse` with a `TraverseInput` and a `CutSink` (`VecSink`: the cut in
//! Vecs). `TraverseOut::touched` is the (tree, chunk) pairs the cut wanted
//! (the pager's requests); a cut node of instance `i` whose children are
//! not resident comes with `PENDING` (the load marks).

use std::{array, cell::{Ref, RefCell}, collections::BinaryHeap, rc::Rc};

use ahash::{AHashMap, AHashSet};
use glam::{Vec3, Vec3A};
use half::f16;
use ordered_float::OrderedFloat;

const MAX_SPLAT_CHUNK: usize = 65536;

/// Words a node of the LoD error cut (spark-lib athc_lod_cut): f16 eps | f16
/// rho, f16 theta | the cone's octahedral 8+8-bit axis.
pub const LOD_ERROR_WORDS: usize = 2;
/// athenea's `near` in `projectedError`.
const ERROR_NEAR: f32 = 1.0e-3;

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
struct FourHeap<T: Ord> {
    data: Vec<T>,
}

#[allow(dead_code)]
impl<T: Ord> FourHeap<T> {
    fn new() -> Self {
        Self { data: Vec::new() }
    }

    fn push(&mut self, value: T) {
        self.data.push(value);
        let mut index = self.data.len() - 1;
        while index > 0 {
            let parent = (index - 1) / 4;
            if self.data[parent] >= self.data[index] {
                break;
            }
            self.data.swap(parent, index);
            index = parent;
        }
    }

    fn peek(&self) -> Option<&T> {
        self.data.first()
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    fn pop(&mut self) -> Option<T> {
        let last = self.data.pop()?;
        if self.data.is_empty() {
            return Some(last);
        }

        let root = std::mem::replace(&mut self.data[0], last);
        let len = self.data.len();
        let mut index = 0usize;
        loop {
            let child0 = index * 4 + 1;
            if child0 >= len {
                break;
            }

            let child_end = (child0 + 4).min(len);
            let mut max_child = child0;
            for child in (child0 + 1)..child_end {
                if self.data[child] > self.data[max_child] {
                    max_child = child;
                }
            }

            if self.data[index] >= self.data[max_child] {
                break;
            }
            self.data.swap(index, max_child);
            index = max_child;
        }

        Some(root)
    }

    fn drain(&mut self) -> std::vec::Drain<'_, T> {
        self.data.drain(..)
    }

    fn clear(&mut self) {
        self.data.clear();
    }
}

/// The traversal's frontier: a max-heap by pixel scale (the budget's
/// order), or, `lifo`, a plain stack (thread CU): when the budget does not
/// bind the cut is the same set in any order, and a heap's sift was most of
/// the compact path's traversal.
#[derive(Debug, Default)]
struct Frontier<T: Ord> {
    heap: BinaryHeap<T>,
    stack: Vec<T>,
    lifo: bool,
}

impl<T: Ord> Frontier<T> {
    fn new() -> Self {
        Self { heap: BinaryHeap::new(), stack: Vec::new(), lifo: false }
    }

    fn push(&mut self, v: T) {
        if self.lifo { self.stack.push(v) } else { self.heap.push(v) }
    }

    fn peek(&self) -> Option<&T> {
        if self.lifo { self.stack.last() } else { self.heap.peek() }
    }

    fn pop(&mut self) -> Option<T> {
        if self.lifo { self.stack.pop() } else { self.heap.pop() }
    }

    fn len(&self) -> usize {
        self.heap.len() + self.stack.len()
    }

    fn drain(&mut self) -> Vec<T> {
        let mut v: Vec<T> = self.heap.drain().collect();
        v.append(&mut self.stack);
        v
    }

    fn clear(&mut self) {
        self.heap.clear();
        self.stack.clear();
    }
}

#[derive(Debug, Clone, Default)]
struct LodSplat {
    center: [f16; 3],
    size: f16,
    child_start: u32,
    child_count: u16,
    /// The error cut's bounds (0 0: none, the size cut): eps and rho in
    /// object units, theta (infinite: never culled) and its axis.
    eps: f16,
    rho: f16,
    theta: f16,
    cone_axis: u16,
    /// athenea's occlusion mask: its tree's codebook entry + 1, 0 none.
    occlusion: u16,
    /// A quantized compact tree (thread CT): the largest centre error of the
    /// node's page, added to its sphere wherever the cut and the cull read
    /// it, so the quantized cut only refines more and culls less.
    margin: f32,
}

impl LodSplat {
    fn new_f16(center: [f16; 3], size: f16, child_start: u32, child_count: u16) -> Self {
        Self { center, size, child_start, child_count, ..Default::default() }
    }

    fn set_error(&mut self, words: [u32; 2]) {
        self.eps = f16::from_bits((words[0] & 0xffff) as u16);
        self.rho = f16::from_bits((words[0] >> 16) as u16);
        self.theta = f16::from_bits((words[1] & 0xffff) as u16);
        self.cone_axis = (words[1] >> 16) as u16;
    }

    fn has_error(&self) -> bool {
        self.rho.to_bits() != 0 || self.eps.to_bits() != 0
    }

    /// Wholly back-facing from `eye` (athc_lod_cut::back_facing): n . v <
    /// -sin(theta + asin(rho / d)).
    fn back_facing(&self, eye: Vec3A) -> bool {
        let theta = self.theta.to_f32();
        // A leaf (no error) culls with its own cone when it has one (a
        // compact v3 tree's closed parts, thread CS): its sphere 0.
        // ([0, 0] LODE words, theta's bits 0: no cone.)
        if !theta.is_finite() || (!self.has_error() && (self.child_count > 0 || self.theta.to_bits() == 0)) {
            return false;
        }
        let v = eye - self.center();
        let d = v.length();
        let rho = self.rho.to_f32() + self.margin;
        if d <= rho {
            return false;
        }
        let spread = theta + (rho / d).asin();
        if spread >= std::f32::consts::FRAC_PI_2 {
            return false;
        }
        let bits = self.cone_axis;
        let f = [(bits & 255) as f32 / 255.0 * 2.0 - 1.0, (bits >> 8) as f32 / 255.0 * 2.0 - 1.0];
        let mut n = [f[0], f[1], 1.0 - f[0].abs() - f[1].abs()];
        let t = (-n[2]).clamp(0.0, 1.0);
        n[0] += if n[0] >= 0.0 { -t } else { t };
        n[1] += if n[1] >= 0.0 { -t } else { t };
        let n = Vec3A::from_array(n).normalize();
        n.dot(v) / d < -spread.sin()
    }

    #[allow(dead_code)]
    fn new(center: Vec3, size: f32, child_start: u32, child_count: u16) -> Self {
        let center = center.to_array().map(f16::from_f32);
        let size = f16::from_f32(size);
        Self::new_f16(center, size, child_start, child_count)
    }

    fn center(&self) -> Vec3A {
        Vec3A::from_array(self.center.map(|x| x.to_f32()))
    }

    fn size(&self) -> f32 {
        self.size.to_f32()
    }
}

// #[derive(Debug, Clone, Default)]
// struct LodSplat {
//     center: Vec3,
//     size: f32,
//     child_start: u32,
//     child_count: u16,
// }

// impl LodSplat {
//     fn new_f16(center: [f16; 3], size: f16, child_start: u32, child_count: u16) -> Self {
//         let center = Vec3::from_array(center.map(|x| x.to_f32()));
//         let size = size.to_f32();
//         Self::new(center, size, child_start, child_count)
//     }

//     fn new(center: Vec3, size: f32, child_start: u32, child_count: u16) -> Self {
//         Self { center, size, child_start, child_count }
//     }

//     fn center(&self) -> Vec3A {
//         self.center.to_vec3a()
//     }

//     fn size(&self) -> f32 {
//         self.size
//     }
// }

/// A node of a compact tree (thread CQ, spark-lib athc_compact
/// `TraversalNode`): 14 bytes where `LodSplat` takes 24, what the error cut
/// reads and no more -- the centre (f16 x 3), LODE's eps and rho (f16; a
/// merge without LODE: its size in eps, rho's sign bit set), the children's
/// chunk (u16) and their place (12 bits) and count (4 bits, 15: in the
/// tree's `wide` map; 0 a leaf). No back-face cone, no occlusion, no size
/// for a merge with LODE (so no `errorSizeK` guard): a compact traversal
/// draws exactly the nodes of the plain error cut.
///
/// v3 (thread CS) adds 6 bytes: LODE's cone word (lo, hi; a closed part's
/// leaf its own, theta 0) and athenea's occlusion index -- the back-face
/// cull of closed parts and the occlusion cull. v2 trees: NO_CONE, 0.
#[derive(Debug, Clone, Copy, Default)]
struct CompactLodNode([u16; 10]);

const COMPACT_WIDE: u16 = 15;
const COMPACT_SIZE_MODE: u16 = 0x8000;

#[derive(Debug, Clone)]
enum LodNodes {
    Full(Vec<LodSplat>),
    Compact { nodes: Vec<CompactLodNode>, wide: AHashMap<u32, u16>, margins: Vec<f32>, slot: u32 },
    /// 12-byte records (thread CT, QUANT_RECORD_BITS): each pool page's
    /// quantization, and the nodes that do not fit kept whole.
    /// A pool page's records in a block of its own (a page's landing never
    /// moves the others: no copy of the whole tree, no doubled peak).
    /// thread CU round 3: a page's records by class, ~8 bytes a node (5, 7,
    /// 9 or 11 with 9-bit centres; `PackedPage`).
    Quant { nodes: Vec<PackedPage>, pages: Vec<PageQuant>, full: AHashMap<u32, CompactLodNode>, wide: AHashMap<u32, u16>, slot: u32, centre_bits: u32 },
}

/// A compact node's LodSplat from its 10 words (and its wide count).
fn compact_splat(w: [u16; 10], wide: &AHashMap<u32, u16>, i: usize) -> LodSplat {
    let code = w[6] >> 12;
    let count = if code == COMPACT_WIDE { wide.get(&(i as u32)).copied().unwrap_or(0) } else { code };
    let center = [f16::from_bits(w[0]), f16::from_bits(w[1]), f16::from_bits(w[2])];
    let child_start = if count > 0 { (w[5] as u32) << 16 | (w[6] & 0xfff) as u32 } else { 0 };
    let mut s = LodSplat::new_f16(center, f16::ZERO, child_start, count);
    if w[4] & COMPACT_SIZE_MODE != 0 {
        s.size = f16::from_bits(w[3]);
        s.theta = f16::INFINITY;
    } else {
        s.eps = f16::from_bits(w[3]);
        s.rho = f16::from_bits(w[4]);
        s.theta = f16::from_bits(w[7]);
        s.cone_axis = w[8];
    }
    s.occlusion = w[9];
    s
}

impl Default for LodNodes {
    fn default() -> Self {
        LodNodes::Full(Vec::new())
    }
}

impl LodNodes {
    fn get(&self, i: usize) -> LodSplat {
        match self {
            LodNodes::Full(v) => v[i].clone(),
            LodNodes::Compact { nodes, wide, margins, slot } => {
                let mut s = compact_splat(nodes[i].0, wide, i);
                s.margin = margins.get(i / *slot as usize).copied().unwrap_or(0.0);
                s
            }
            LodNodes::Quant { nodes, pages, full, wide, slot, centre_bits } => {
                let (g, k) = (i / *slot as usize, i % *slot as usize);
                let p = &pages[g];
                let (class, bits) = nodes[g].read(k, *centre_bits);
                // The map only for a node kept whole (class 0, palette index OCCL_FULL).
                if class == 0 && ((bits >> (3 * *centre_bits)) as u32 & OCCL_MASK) == OCCL_FULL {
                    if let Some(n) = full.get(&(i as u32)) {
                        let mut s = compact_splat(n.0, wide, i);
                        s.margin = p.margin;
                        return s;
                    }
                }
                unpack_node(class, bits, p, *centre_bits)
            }
        }
    }

    #[allow(dead_code)]
    fn len(&self) -> usize {
        match self {
            LodNodes::Full(v) => v.len(),
            LodNodes::Compact { nodes, .. } => nodes.len(),
            LodNodes::Quant { nodes, slot, .. } => nodes.len() * *slot as usize,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct LodTree {
    splats: Rc<RefCell<LodNodes>>,
    page_to_chunk: Vec<u32>,
    chunk_to_page: Vec<u32>,
    /// athenea's occlusion codebook (8 words an entry) and the asset's box.
    occlusion: Option<Rc<(Vec<u32>, [f32; 6])>>,
    /// Splats a physical page (pool slot) holds: 65 536, or fewer for a
    /// pager of small pages (athenea's error-band pages, thread CK). The
    /// virtual index space keeps 65 536 a chunk (`child >> 16`); a resident
    /// chunk's nodes sit at `page * slot + (child & 0xffff)`.
    slot: u32,
}

/// Whether node `s` is hidden from `eye` by athenea's occlusion mask
/// (`decimate --occlusion-mask`): the eye outside the asset's box, and the
/// four cells toward it on the 16 x 16 octahedral grid (splatCellsOpen's:
/// octEncode(dir) x 16 - 0.5, the cells clamped, those of weight 0 left out)
/// all closed in its entry. `dir` from the node toward the eye, in the
/// asset's own frame (the tree's object space).
///
/// A quantized node (`margin` > 0, thread CU): its exact centre is anywhere
/// within `margin` of the stored one, so it is hidden only if it is hidden
/// from every such centre: every cell any direction from that box toward the
/// eye reads is closed (`occluded_box`). It never culls a node the exact
/// centre keeps.
fn occluded(s: &LodSplat, eye: Vec3A, occlusion: &(Vec<u32>, [f32; 6])) -> bool {
    let (codebook, b) = occlusion;
    if s.occlusion == 0 {
        return false;
    }
    let entry = (s.occlusion - 1) as usize * 8;
    if entry + 8 > codebook.len() {
        return false;
    }
    let inside = eye.x >= b[0] && eye.y >= b[1] && eye.z >= b[2] && eye.x <= b[3] && eye.y <= b[4] && eye.z <= b[5];
    if inside {
        return false;
    }
    let mask = &codebook[entry..entry + 8];
    if s.margin > 0.0 {
        // The stored centre's own cells are within the box's: one open, kept.
        let d = eye - s.center();
        return occluded_dir(mask, d) && occluded_box(mask, d, s.margin);
    }
    occluded_dir(mask, eye - s.center())
}

/// Whether cell `bit` of an entry is open.
fn cell_open(mask: &[u32], cx: i32, cy: i32) -> bool {
    let bit = cy as usize * 16 + cx as usize;
    (mask[bit >> 5] >> (bit & 31)) & 1 != 0
}

/// The exact rule for the direction `d` (node toward eye).
fn occluded_dir(mask: &[u32], d: Vec3A) -> bool {
    let l1 = d.x.abs() + d.y.abs() + d.z.abs();
    if l1 <= 1.0e-20 {
        return false;
    }
    let n = d / l1;
    let p = if n.z >= 0.0 {
        [n.x, n.y]
    } else {
        [(1.0 - n.y.abs()) * if n.x >= 0.0 { 1.0 } else { -1.0 }, (1.0 - n.x.abs()) * if n.y >= 0.0 { 1.0 } else { -1.0 }]
    };
    let at = [(p[0] * 0.5 + 0.5) * 16.0 - 0.5, (p[1] * 0.5 + 0.5) * 16.0 - 0.5];
    let lo = [at[0].floor(), at[1].floor()];
    let f = [at[0] - lo[0], at[1] - lo[1]];
    for k in 0..4u32 {
        let (kx, ky) = ((k & 1) as f32, (k >> 1) as f32);
        let w = (if kx > 0.0 { f[0] } else { 1.0 - f[0] }) * (if ky > 0.0 { f[1] } else { 1.0 - f[1] });
        if w <= 0.0 {
            continue;
        }
        let cx = ((lo[0] + kx) as i32).clamp(0, 15);
        let cy = ((lo[1] + ky) as i32).clamp(0, 15);
        if cell_open(mask, cx, cy) {
            return false;
        }
    }
    true
}

/// The conservative rule for a centre known within `margin` of the stored
/// one: `d` (stored centre toward eye) anywhere in the box d +- margin. The
/// box is split at the coordinate planes; in each closed orthant both
/// octahedral coordinates are monotone in every component of d, so their
/// range over the sub-box is that of its 8 corners, and every cell the exact
/// rule may read from it lies in floor(min) ..= ceil(max) of the grid's
/// coordinate (both bilinear cells, clamped). All those cells closed, in
/// every sub-box: hidden. A box holding the eye's own point: never hidden.
fn occluded_box(mask: &[u32], d: Vec3A, margin: f32) -> bool {
    // A hair over the margin (f32 rounding of the exact rule's d).
    let m = margin * 1.001 + 1.0e-6;
    let lo = [d.x - m, d.y - m, d.z - m];
    let hi = [d.x + m, d.y + m, d.z + m];
    if (0..3).all(|k| lo[k] <= 0.0 && hi[k] >= 0.0) {
        return false;
    }
    // Each axis's sub-intervals by sign: + takes [max(lo, 0), hi] (the exact
    // rule's sign of 0 is +), - takes [lo, min(hi, 0)].
    let parts = |k: usize| -> [(f32, f32, f32); 2] {
        [
            if hi[k] >= 0.0 { (1.0, lo[k].max(0.0), hi[k]) } else { (0.0, 0.0, 0.0) },
            if lo[k] < 0.0 { (-1.0, lo[k], hi[k].min(0.0)) } else { (0.0, 0.0, 0.0) },
        ]
    };
    let (px, py, pz) = (parts(0), parts(1), parts(2));
    for &(sx, x0, x1) in &px {
        if sx == 0.0 {
            continue;
        }
        for &(sy, y0, y1) in &py {
            if sy == 0.0 {
                continue;
            }
            for &(sz, z0, z1) in &pz {
                if sz == 0.0 {
                    continue;
                }
                let (mut u0, mut u1, mut v0, mut v1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
                for c in 0..8u32 {
                    let a = if c & 1 == 0 { x0 } else { x1 }.abs();
                    let b = if c & 2 == 0 { y0 } else { y1 }.abs();
                    let z = if c & 4 == 0 { z0 } else { z1 }.abs();
                    let l = a + b + z;
                    if l <= 1.0e-20 {
                        return false;
                    }
                    let (u, v) = if sz > 0.0 { (sx * a / l, sy * b / l) } else { (sx * (1.0 - b / l), sy * (1.0 - a / l)) };
                    u0 = u0.min(u);
                    u1 = u1.max(u);
                    v0 = v0.min(v);
                    v1 = v1.max(v);
                }
                // Grid coordinates, a hair wider for rounding.
                let g = |p: f32| (p * 0.5 + 0.5) * 16.0 - 0.5;
                let (gx0, gx1, gy0, gy1) = (g(u0) - 1.0e-3, g(u1) + 1.0e-3, g(v0) - 1.0e-3, g(v1) + 1.0e-3);
                let (cx0, cx1) = ((gx0.floor() as i32).clamp(0, 15), (gx1.ceil() as i32).clamp(0, 15));
                let (cy0, cy1) = ((gy0.floor() as i32).clamp(0, 15), (gy1.ceil() as i32).clamp(0, 15));
                for cy in cy0..=cy1 {
                    for cx in cx0..=cx1 {
                        if cell_open(mask, cx, cy) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}
/// An output node waiting for its children's page (the load grid, thread
/// DC): the top bit of its instance; with `neighbours` its kidCounts' top
/// bit (`CutField::KidCounts`).
pub const PENDING: u32 = 0x8000_0000;

/// A missing page / chunk in a tree's maps.
pub const NO_PAGE: u32 = 0xFFFF_FFFF;

/// Where a tree's words come from (`init_tree`, `update_trees`): a plain
/// slice, or (spark-rs) a JS typed array copied in chunks, so a whole tree
/// is never copied into the heap at once.
pub trait WordSource {
    fn len(&self) -> usize;
    /// Words `start..start + out.len()` into `out`.
    fn copy_to(&self, start: usize, out: &mut [u32]);
}

impl WordSource for [u32] {
    fn len(&self) -> usize {
        <[u32]>::len(self)
    }
    fn copy_to(&self, start: usize, out: &mut [u32]) {
        out.copy_from_slice(&self[start..start + out.len()]);
    }
}

/// One range of `update_trees`: `count` nodes at pool index `page_base`, at
/// `chunk_base` (`>> 16`: its chunk) of the tree's virtual space; `data`
/// None evicts it, else the tree's 4 words a node (spark-lib's LoD tree
/// words: f16 centre xyz, f16 size, child count, child start) with LODE's
/// 2 words a node and the occlusion indices (1 a node), when present.
pub struct TreeRange<'a, S: WordSource + ?Sized> {
    pub lod_id: u32,
    pub page_base: u32,
    pub chunk_base: u32,
    pub count: u32,
    pub data: Option<(&'a S, Option<&'a S>, Option<&'a S>)>,
}

/// The LoD trees and the traversal's buffers (spark-rs keeps one in a
/// thread_local; a native player keeps one per thread). Trees are named by
/// id (from 1000 up); trees made by `new_shared_tree` share one node store
/// (a pool of pages) with their own page maps.
pub struct LodCut {
    next_id: u32,
    lod_trees: AHashMap<u32, LodTree>,
    /// (pixel scale, instance, node, its parent: u32::MAX a root).
    frontier: Frontier<(OrderedFloat<f32>, u32, u32, u32)>,
    /// (instance, node, its parent); the instance's top bit (PENDING) a node
    /// the cut wanted finer whose children's page is not resident.
    output: Vec<(u32, u32, u32)>,
    /// The nodes culled (instance, node): pruned subtrees' roots and cut nodes left out.
    culled: Vec<(u32, u32)>,
    touched: Vec<(u32, u32)>,
    touched_set: AHashSet<(u32, u32)>,
    buffer: Vec<u32>,
    /// The quantization of the compact pages that land from now on
    /// (`set_compact_quant`), and of the compact trees made from now on.
    quant: CompactQuant,
}

impl Default for LodCut {
    fn default() -> Self {
        Self::new()
    }
}

impl LodCut {
    pub fn new() -> Self {
        Self {
            next_id: 1000,
            lod_trees: AHashMap::new(),
            frontier: Frontier::new(),
            output: Vec::new(),
            culled: Vec::new(),
            touched: Vec::new(),
            touched_set: AHashSet::new(),
            buffer: Vec::new(),
            quant: CompactQuant::default(),
        }
    }

    /// Whether tree `lod_id` exists.
    pub fn has_tree(&self, lod_id: u32) -> bool {
        self.lod_trees.contains_key(&lod_id)
    }

    /// A tree's pool slot (nodes a physical page holds).
    pub fn tree_slot(&self, lod_id: u32) -> Option<u32> {
        self.lod_trees.get(&lod_id).map(|t| t.slot)
    }

    /// Sets the quantization of the compact pages that land from now on (all
    /// 0: exact, 20-byte nodes; QUANT_RECORD_BITS, or its centre 8 to 10
    /// bits: packed records) and of the compact trees made from now on.
    pub fn set_compact_quant(&mut self, q: CompactQuant) {
        self.quant = q;
    }

    pub fn compact_quant(&self) -> CompactQuant {
        self.quant
    }

    /// A tree's occlusion codebook (athenea's, 8 words an entry) and the
    /// asset's box (min xyz, max xyz) in the tree's object space.
    pub fn set_occlusion_codebook(&mut self, lod_id: u32, codebook: Vec<u32>, bounds: [f32; 6]) -> Result<(), String> {
        // One copy for the trees that share it (thread CU: an asset's pieces
        // all set the same codebook; 9 copies were 2.4 MB of the WASM heap).
        let shared = self
            .lod_trees
            .values()
            .filter_map(|t| t.occlusion.as_ref())
            .find(|o| o.0 == codebook && o.1 == bounds)
            .cloned();
        let tree = self.lod_trees.get_mut(&lod_id).ok_or_else(|| "no such LoD tree".to_string())?;
        tree.occlusion = Some(shared.unwrap_or_else(|| Rc::new((codebook, bounds))));
        Ok(())
    }

    fn set_tree_data<S: WordSource + ?Sized>(&mut self, lod_id: u32, page_base: u32, _chunk_base: u32, count: u32, lod_tree_data: &S, lod_error: Option<&S>, lod_occlusion: Option<&S>) {
        let LodCut { lod_trees, buffer, .. } = self;
        let lod_tree = lod_trees.get(&lod_id).unwrap();
        let mut nodes = lod_tree.splats.borrow_mut();
        let LodNodes::Full(splats) = &mut *nodes else {
            panic!("a compact LoD tree takes update_compact_lod_trees");
        };

        if buffer.is_empty() {
            buffer.resize(MAX_SPLAT_CHUNK * 4, 0);
        }

        if page_base + count > splats.len() as u32 {
            let new_size = (splats.len() * 2).max((page_base + count) as usize);
            splats.resize_with(new_size, Default::default);
        }

        let mut index = 0;
        while index < count {
            let chunk = (count - index).min(MAX_SPLAT_CHUNK as u32);
            let buffer = &mut buffer[0..(chunk * 4) as usize];
            lod_tree_data.copy_to((index * 4) as usize, buffer);

            for i in 0..chunk {
                let i4 = i * 4;
                let words: [u32; 4] = array::from_fn(|j| buffer[i4 as usize + j]);
                let center = [
                    f16::from_bits((words[0] & 0xffff) as u16),
                    f16::from_bits((words[0] >> 16) as u16),
                    f16::from_bits((words[1] & 0xffff) as u16),
                ];
                let size = f16::from_bits((words[1] >> 16) as u16);
                let child_count = (words[2] & 0xffff) as u16;
                let child_start = words[3];

                splats[(page_base + index + i) as usize] = LodSplat::new_f16(center, size, child_start, child_count);
            }
            if let Some(errors) = lod_error {
                let w = LOD_ERROR_WORDS as u32;
                let mut words = vec![0u32; (chunk * w) as usize];
                errors.copy_to((index * w) as usize, &mut words);
                for i in 0..chunk as usize {
                    splats[page_base as usize + index as usize + i].set_error([words[2 * i], words[2 * i + 1]]);
                }
            }
            if let Some(occlusion) = lod_occlusion {
                let mut words = vec![0u32; chunk as usize];
                occlusion.copy_to(index as usize, &mut words);
                for i in 0..chunk as usize {
                    splats[page_base as usize + index as usize + i].occlusion = words[i].min(u16::MAX as u32) as u16;
                }
            }
            index += chunk;
        }
    }

    /// A new, empty tree for `capacity` nodes in pool pages of `slot` nodes
    /// (None or 0: 65 536); `compact`: a compact tree (pages by
    /// `put_compact_page`), quantized by the current `set_compact_quant`.
    /// Returns its id.
    pub fn new_tree(&mut self, capacity: u32, slot: Option<u32>, compact: bool) -> u32 {
        let slot = slot.filter(|&s| s > 0 && s <= MAX_SPLAT_CHUNK as u32).unwrap_or(MAX_SPLAT_CHUNK as u32);
        let lod_id = self.next_id;
        let splats = if compact {
            // Grown with the pages that land (not reserved by the budget).
            if let Some(centre_bits) = self.quant.packed() {
                LodNodes::Quant { nodes: Vec::new(), pages: Vec::new(), full: AHashMap::new(), wide: AHashMap::new(), slot, centre_bits }
            } else {
                LodNodes::Compact { nodes: Vec::new(), wide: AHashMap::new(), margins: Vec::new(), slot }
            }
        } else {
            LodNodes::Full(Vec::with_capacity(capacity as usize))
        };
        let splats = Rc::new(RefCell::new(splats));
        let page_capacity = capacity.div_ceil(slot);
        let page_to_chunk = Vec::with_capacity(page_capacity as usize);
        let chunk_to_page: Vec<u32> = Vec::with_capacity(page_capacity as usize);
        self.lod_trees.insert(lod_id, LodTree { splats, page_to_chunk, chunk_to_page, occlusion: None, slot });
        self.next_id += 1;
        lod_id
    }

    /// A tree sharing `orig_lod_id`'s node store (an asset's pieces over one
    /// pool), with its own page maps and no occlusion. Returns its id.
    pub fn new_shared_tree(&mut self, orig_lod_id: u32) -> Result<u32, String> {
        let lod_tree = self.lod_trees.get(&orig_lod_id).ok_or_else(|| "no such LoD tree".to_string())?;
        let splats = lod_tree.splats.clone();
        let page_to_chunk = Vec::with_capacity(lod_tree.page_to_chunk.capacity());
        let chunk_to_page = Vec::with_capacity(lod_tree.chunk_to_page.capacity());
        let slot = lod_tree.slot;

        let new_lod_id = self.next_id;
        self.next_id += 1;
        self.lod_trees.insert(new_lod_id, LodTree { splats, page_to_chunk, chunk_to_page, occlusion: None, slot });
        Ok(new_lod_id)
    }

    /// A whole resident tree of `num_splats` nodes (4 words a node; LODE's
    /// 2 and the occlusion indices' 1, when present). Returns its id.
    pub fn init_tree<S: WordSource + ?Sized>(&mut self, num_splats: u32, lod_tree: &S, lod_error: Option<&S>, lod_occlusion: Option<&S>) -> u32 {
        let lod_id = self.next_id;
        let pages = num_splats.div_ceil(65536);
        let splats = Rc::new(RefCell::new(LodNodes::Full(Vec::with_capacity(num_splats as usize))));
        let page_to_chunk = (0..pages).collect();
        let chunk_to_page: Vec<u32> = (0..pages).collect();
        self.lod_trees.insert(lod_id, LodTree { splats, page_to_chunk, chunk_to_page, occlusion: None, slot: MAX_SPLAT_CHUNK as u32 });
        self.next_id += 1;

        self.set_tree_data(lod_id, 0, 0, num_splats, lod_tree, lod_error, lod_occlusion);
        lod_id
    }

    pub fn dispose_tree(&mut self, lod_id: u32) {
        self.lod_trees.remove(&lod_id);
    }

    /// Pages of a plain (non-compact) paged tree landing or leaving.
    pub fn update_trees<'a, S: WordSource + ?Sized + 'a>(&mut self, ranges: impl IntoIterator<Item = TreeRange<'a, S>>) {
        for TreeRange { lod_id, page_base, chunk_base, count, data } in ranges {
            let lod_tree = self.lod_trees.get_mut(&lod_id).unwrap();
            let slot = lod_tree.slot;
            // A range of `count` splats from a page: whole pages of the pool,
            // whole chunks of the virtual space (one each for small pages).
            let pages = count.div_ceil(slot).max(1);
            let base_page = page_base / slot;
            let base_chunk = chunk_base >> 16;

            if (base_page + pages) > lod_tree.page_to_chunk.len() as u32 {
                lod_tree.page_to_chunk.resize((base_page + pages) as usize, 0xFFFFFFFF);
            }
            if (base_chunk + pages) > lod_tree.chunk_to_page.len() as u32 {
                lod_tree.chunk_to_page.resize((base_chunk + pages) as usize, 0xFFFFFFFF);
            }

            match data {
                None => {
                    for page in 0..pages {
                        lod_tree.page_to_chunk[(base_page + page) as usize] = 0xFFFFFFFF;
                        lod_tree.chunk_to_page[(base_chunk + page) as usize] = 0xFFFFFFFF;
                    }
                }
                Some((tree, error, occlusion)) => {
                    for page in 0..pages {
                        lod_tree.page_to_chunk[(base_page + page) as usize] = base_chunk + page;
                        lod_tree.chunk_to_page[(base_chunk + page) as usize] = base_page + page;
                    }
                    self.set_tree_data(lod_id, page_base, chunk_base, count, tree, error, occlusion);
                }
            }
        }
    }

    /// One page of a compact tree (`new_tree(.., compact = true)`, thread
    /// CQ) landing (`input`: the page's traversal input, spark-lib
    /// `athc_compact::traversal_input`: its position planes then the
    /// traversal's, 22 bytes a node (v2: 20)) or leaving (None), with its box
    /// (lo xyz, hi xyz). `chunk_base >> 16` is its page in the tree's
    /// virtual space, `page_base` its pool slot's first node.
    pub fn put_compact_page(&mut self, lod_id: u32, page_base: u32, chunk_base: u32, count: u32, input: Option<&[u8]>, boxes: &[f32]) -> Result<(), String> {
        let quant = self.quant;
        let lod_tree = self.lod_trees.get_mut(&lod_id).ok_or_else(|| "no such LoD tree".to_string())?;
        let slot = lod_tree.slot;
        if count > slot {
            return Err("update_compact_lod_trees: a page past its slot".to_string());
        }
        let (pool_page, chunk) = ((page_base / slot) as usize, (chunk_base >> 16) as usize);
        if pool_page >= lod_tree.page_to_chunk.len() {
            lod_tree.page_to_chunk.resize(pool_page + 1, 0xFFFFFFFF);
        }
        if chunk >= lod_tree.chunk_to_page.len() {
            lod_tree.chunk_to_page.resize(chunk + 1, 0xFFFFFFFF);
        }
        let Some(input) = input else {
            lod_tree.page_to_chunk[pool_page] = 0xFFFFFFFF;
            lod_tree.chunk_to_page[chunk] = 0xFFFFFFFF;
            // A quantized tree frees the page's block.
            if let LodNodes::Quant { nodes, .. } = &mut *lod_tree.splats.borrow_mut() {
                if let Some(b) = nodes.get_mut(pool_page) {
                    *b = PackedPage::default();
                }
            }
            return Ok(());
        };
        lod_tree.page_to_chunk[pool_page] = chunk as u32;
        lod_tree.chunk_to_page[chunk] = pool_page as u32;
        let n = count as usize;
        if input.len() != n * crate::athc_compact::TRAVERSAL_INPUT_BYTES
            && input.len() != n * crate::athc_compact::TRAVERSAL_INPUT_BYTES_V2
        {
            return Err("update_compact_lod_trees: a page's input of the wrong size".to_string());
        }
        let head: Vec<u32> = boxes.iter().map(|v| v.to_bits()).collect();
        let mut store = lod_tree.splats.borrow_mut();
        let base = page_base as usize;
        let mut page: Vec<_> = (0..n).map(|i| crate::athc_compact::traversal_node_input(input, n, &head, chunk as u32, i)).collect();
        let (mut pq, codes) = quant.apply(&mut page);
        pq.chunk = chunk as u32;
        let compact_node = |t: &crate::athc_compact::TraversalNode| {
            let code = if t.count >= COMPACT_WIDE as u32 { COMPACT_WIDE } else { t.count as u16 };
            CompactLodNode([
                t.centre[0],
                t.centre[1],
                t.centre[2],
                t.eps,
                t.rho | if t.size_mode { COMPACT_SIZE_MODE } else { 0 },
                t.child_page as u16,
                (t.place as u16 & 0xfff) | code << 12,
                t.cone as u16,
                (t.cone >> 16) as u16,
                t.occlusion,
            ])
        };
        match &mut *store {
            LodNodes::Compact { nodes, wide, margins, .. } => {
                if base + n > nodes.len() {
                    // Exactly the pages' extent (a slot more at a time): the
                    // pool's budget is not reserved up front (thread CT).
                    // Steps of an eighth: a copy every few pages, at most 1/8 spare.
                    if base + n > nodes.capacity() {
                        nodes.reserve_exact((base + n - nodes.len()).max(nodes.len() / 8));
                    }
                    nodes.resize(base + n, CompactLodNode::default());
                }
                if pool_page >= margins.len() {
                    margins.resize(pool_page + 1, 0.0);
                }
                margins[pool_page] = pq.margin;
                for (i, t) in page.iter().enumerate() {
                    let key = (base + i) as u32;
                    if t.count >= COMPACT_WIDE as u32 {
                        wide.insert(key, t.count as u16);
                    } else {
                        wide.remove(&key);
                    }
                    nodes[base + i] = compact_node(t);
                }
            }
            LodNodes::Quant { nodes, pages, full, wide, centre_bits, .. } => {
                if pool_page >= nodes.len() {
                    nodes.resize_with(pool_page + 1, PackedPage::default);
                }
                if pool_page >= pages.len() {
                    pages.resize(pool_page + 1, PageQuant::default());
                }
                let mut w = PackedWriter::new(n, *centre_bits);
                for (i, (t, c)) in page.iter().zip(&codes).enumerate() {
                    let key = (base + i) as u32;
                    let packed = if t.count == 0 && (t.eps != 0 || t.rho != 0) { None } else { pack_node(t, c, &pq, *centre_bits) };
                    match packed {
                        Some((class, bits)) => {
                            w.push(i, class, bits);
                            full.remove(&key);
                            wide.remove(&key);
                        }
                        None => {
                            // Class 0 with the palette's last index: kept whole, in `full`.
                            w.push(i, 0, (OCCL_FULL as u128) << (3 * *centre_bits));
                            full.insert(key, compact_node(t));
                            if t.count >= COMPACT_WIDE as u32 {
                                wide.insert(key, t.count as u16);
                            } else {
                                wide.remove(&key);
                            }
                        }
                    }
                }
                nodes[pool_page] = w.finish();
                pages[pool_page] = pq;
            }
            LodNodes::Full(_) => return Err("update_compact_lod_trees: not a compact tree".to_string()),
        }
        Ok(())
    }
}

#[allow(dead_code)]
struct LodInstance<'a> {
    lod_id: u32,
    splats: Ref<'a, LodNodes>,
    page_to_chunk: &'a [u32],
    chunk_to_page: &'a [u32],
    origin: Vec3A,
    forward: Vec3A,
    right: Vec3A,
    up: Vec3A,
    output: Vec<u32>,
    lod_scale: f32,
    outside_foveate: f32,
    behind_foveate: f32,
    cone_dot0: f32,
    cone_dot: f32,
    cone_foveate: f32,
}

#[allow(dead_code)]
fn children_resident(child_count: u16, child_start: u32, instance: &LodInstance) -> bool {
    // Check endpoints, okay since child_count <= 65535
    for child in [child_start, child_start + child_count as u32 - 1] {
        if !is_resident(child, instance) {
            return false;
        }
    }
    true
}

#[allow(dead_code)]
fn is_resident(index: u32, instance: &LodInstance) -> bool {
    let chunk = (index >> 16) as usize;
    if chunk >= instance.chunk_to_page.len() {
        false
    } else {
        instance.chunk_to_page[chunk] != 0xFFFFFFFF
    }
}
impl LodCut {
    /// The nodes of tree `lod_id` at `level` (sizes down from the root's by
    /// 1.25 a level): spark-rs `get_lod_tree_level`.
    pub fn tree_level(&self, lod_id: u32, level: u32) -> Result<Vec<u32>, String> {
        let lod_tree = self.lod_trees.get(&lod_id).ok_or_else(|| "no such LoD tree".to_string())?;
        let splats = lod_tree.splats.borrow();

        let root_size = splats.get(0).size();
        let level_size = root_size / (1.25f32.powi(level as i32));

        let mut nodes = vec![0];
        let mut output_nodes = Vec::new();

        while !nodes.is_empty() {
            let mut new_nodes = Vec::new();
            for node in nodes {
                let splat = &splats.get(node as usize);
                let &LodSplat { child_count, child_start, .. } = splat;
                if splat.size() <= level_size {
                    output_nodes.push(node);
                } else {
                    for child in child_start..child_start + child_count as u32 {
                        new_nodes.push(child);
                    }
                }
            }
            nodes = new_nodes;
        }
        Ok(output_nodes)
    }
}

/// The traversal's inputs, by instance (a tree drawn with a view): `lod_ids`
/// and `root_pages` (the pool page of its root; NO_PAGE: 0) one each,
/// `view_to_objects` 16 floats each (column major, the view's camera in the
/// tree's object space), `lod_scales`, `behind_foveates`, `cone_foveates`,
/// `cone_fov0s`, `cone_fovs` (degrees) one each, `frustums` [tanX, tanY,
/// outside] each or empty (thread CU round 11: the tangents with their
/// margin; outside < 1 weighs a node wholly outside the frustum).
///
/// `pixel_scale_limit` is the size cut's limit (a node's size over its
/// distance, times lod_scale and the foveation); `error_limit` (Some > 0)
/// switches nodes with LODE bounds to the error cut, P = eps / max(d - rho,
/// near), compared as P <= error_limit; `error_size_k` the combined cut.
/// `back_cull_min`: None no back-face cull, >= 0 the cut's coarse nodes
/// wider than it on screen, < 0 (the compact path) any node and its subtree.
/// `occlusion_cull`: athenea's occlusion masks. `neighbours`: each cut node's
/// parent, first resident child, child count (| PENDING) and screen angle,
/// and the culled nodes (the node pool). `unordered`: a stack, not the
/// heap (the same cut while `max_splats` does not bind; run again in order
/// when it does). `stream`: the cut to the sink in chunks as it grows.
#[derive(Clone, Copy, Debug, Default)]
pub struct TraverseInput<'a> {
    pub max_splats: u32,
    pub pixel_scale_limit: f32,
    pub last_pixel_limit: Option<f32>,
    pub lod_ids: &'a [u32],
    pub root_pages: &'a [u32],
    pub view_to_objects: &'a [f32],
    pub lod_scales: &'a [f32],
    pub behind_foveates: &'a [f32],
    pub cone_foveates: &'a [f32],
    pub cone_fov0s: &'a [f32],
    pub cone_fovs: &'a [f32],
    pub frustums: &'a [f32],
    pub error_limit: Option<f32>,
    pub back_cull_min: Option<f32>,
    pub occlusion_cull: Option<bool>,
    pub error_size_k: Option<f32>,
    pub neighbours: Option<bool>,
    pub unordered: bool,
    pub stream: bool,
    /// Unordered, not streamed: the instances walked on up to this many
    /// threads (the same cut; 0 or 1: one walk).
    pub threads: usize,
}

/// What `traverse` returns besides the cut (which goes to the sink).
/// `touched`: the (tree id, chunk) pairs the cut refined into, in order (the
/// pager's requests: a chunk >> 16 of the virtual space is a page); a root's
/// chunk 0 first. `lod_ids` the instances' trees.
#[derive(Debug, Default, Clone)]
pub struct TraverseOut {
    pub lod_ids: Vec<u32>,
    pub touched: Vec<(u32, u32)>,
    pub min_pixel_scale: f32,
    pub output_size: usize,
    pub frontier_size: usize,
    pub leaf_count: u32,
    pub culled_count: u32,
    pub occluded_count: u32,
}

impl LodCut {
    /// The traversal (spark-rs `traverse_lod_trees`): the cut of every
    /// instance to `sink` (by instance, or streamed: in chunks of any
    /// instance), the rest in the result.
    pub fn traverse(&mut self, p: &TraverseInput, sink: &mut dyn CutSink) -> Result<TraverseOut, String> {
        // Unordered (a stack): the same cut unless the budget binds, then again in order.
        let (out, budget_hit) = traverse_once(self, p, p.unordered, sink)?;
        if p.unordered && budget_hit {
            sink.reset();
            return traverse_once(self, p, false, sink).map(|r| r.0);
        }
        Ok(out)
    }
}

#[inline(always)]
fn traverse_once(state: &mut LodCut, p: &TraverseInput, unordered: bool, sink: &mut dyn CutSink) -> Result<(TraverseOut, bool), String> {
    let TraverseInput {
        max_splats, pixel_scale_limit, lod_ids, root_pages, view_to_objects, lod_scales, behind_foveates, cone_foveates, cone_fov0s, cone_fovs, frustums,
        error_limit, back_cull_min, occlusion_cull, error_size_k, neighbours, stream, ..
    } = *p;
    // With `neighbours` (the node pool, thread CT): each cut node's parent and
    // its children (when resident), and the culled nodes, by instance.
    let neighbours = neighbours.unwrap_or(false);
    // The error cut (spark-lib athc_lod_cut): a node with bounds is measured
    // by its projected error, P = eps / max(d - rho, near), scaled so that
    // P <= error_limit compares as the size cut's pixel_scale_limit.
    let err_ratio = error_limit.filter(|&e| e > 0.0).map_or(0.0, |e| pixel_scale_limit / e);
    // The combined cut (`error_size_k` k > 0): P = max(P_err, P_size / k), so
    // the error cut never keeps a node more than k tau pixels wide.
    let size_guard = error_size_k.filter(|&k| k > 0.0 && err_ratio > 0.0).map_or(0.0, |k| err_ratio / k);
    // Back-face culling of the cut's coarse nodes: a node the cut draws (not
    // one it refines) whose whole normal cone faces away, when it is wider
    // than `back_cull_min` on screen (the same angle units as the limit: a
    // node at full detail is never culled). None: off.
    // Negative (the compact path, thread CS): any size, and a node wholly
    // facing away is pruned with its subtree (its cone bounds its leaves).
    let prune_backs = back_cull_min.is_some_and(|m| m < 0.0);
    let back_cull_min = back_cull_min.map(|m| m.max(0.0)).filter(|m| m.is_finite());
    let max_splats = max_splats as usize;
    let num_instances = lod_ids.len();
    if view_to_objects.len() != num_instances * 16 {
        return Err(String::from("Invalid view_to_objects length"));
    }
    if lod_scales.len() != num_instances {
        return Err(String::from("Invalid lod_scales length"));
    }
    if behind_foveates.len() != num_instances {
        return Err(String::from("Invalid behind_foveates length"));
    }
    if cone_foveates.len() != num_instances {
        return Err(String::from("Invalid cone_foveates length"));
    }
    if cone_fov0s.len() != num_instances {
        return Err(String::from("Invalid cone_fov0s length"));
    }
    if cone_fovs.len() != num_instances {
        return Err(String::from("Invalid cone_fovs length"));
    }

    {
        let LodCut { lod_trees, frontier, output, culled: culled_out, touched, touched_set, .. } = state;
        culled_out.clear();
        let slots: Vec<u32> = lod_ids.iter().map(|id| lod_trees.get(id).map_or(MAX_SPLAT_CHUNK as u32, |t| t.slot)).collect();
        // The trees' nodes borrowed for the walk (plain references in the
        // instances, so parallel walks can share them).
        let borrows: Vec<Ref<LodNodes>> = lod_ids.iter().map(|id| lod_trees.get(id).unwrap().splats.borrow()).collect();
        let instances: Vec<_> = lod_ids.iter().enumerate().map(|(index, &lod_id)| {
            let lod_tree = lod_trees.get(&lod_id).unwrap();
            let LodTree { page_to_chunk, chunk_to_page, .. } = &lod_tree;
            let i16 = index * 16;
            let forward = Vec3A::from_slice(&view_to_objects[(i16 + 8)..(i16 + 11)]).normalize().map(|x| -x);
            let origin = Vec3A::from_slice(&view_to_objects[(i16 + 12)..(i16 + 15)]);
            let lod_scale = lod_scales[index];
            let behind_foveate = behind_foveates[index];
            let cone_foveate = cone_foveates[index];
            let cone_dot0 = if cone_fov0s[index] > 0.0 { (0.5 * cone_fov0s[index].clamp(0.0, 180.0)).to_radians().cos() } else { 1.0 };
            let cone_dot = if cone_fovs[index] > 0.0 { (0.5 * cone_fovs[index].clamp(0.0, 180.0)).to_radians().cos() } else { 1.0 };
            let cone_dot = cone_dot.min(cone_dot0);
            let frustum = frustums.get(index * 3..index * 3 + 3).and_then(|f| Frustum::of(&view_to_objects[i16..i16 + 16], f));
            (lod_id, &*borrows[index], page_to_chunk, chunk_to_page, origin, forward, lod_scale, behind_foveate, cone_foveate, cone_dot0, cone_dot, err_ratio, size_guard, frustum)
        }).collect();
        // Each instance's occlusion codebook, when culling by it.
        let occlusions: Vec<Option<&(Vec<u32>, [f32; 6])>> = lod_ids
            .iter()
            .map(|id| if occlusion_cull.unwrap_or(false) { lod_trees.get(id).and_then(|t| t.occlusion.as_deref()) } else { None })
            .collect();
        frontier.clear();
        frontier.lifo = unordered;
        output.clear();
        // Not the budget (the node pool's is millions, 12 bytes each and kept
        // by the heap): the vector grows with the cut (thread CT).
        output.reserve(max_splats.min(1 << 16));
        touched.clear();
        touched_set.clear();

        let ctx = WalkCtx { instances: &instances, slots: &slots, occlusions: &occlusions, back_cull_min, prune_backs, pixel_scale_limit, max_splats, neighbours, stream };
        let threads = p.threads.min(num_instances);
        let walks = if frontier.lifo && !stream && threads > 1 { walk_parallel(&ctx, root_pages, threads) } else { None };
        let mut w = Walk {
            frontier: std::mem::take(frontier),
            output: std::mem::take(output),
            culled_out: std::mem::take(culled_out),
            touched: std::mem::take(touched),
            touched_set: std::mem::take(touched_set),
            min_pixel_scale: f32::INFINITY,
            ..Default::default()
        };
        if let Some(walks) = walks {
            // The one stack's order: the roots' chunk 0 first, then each
            // instance's walk from the last.
            for p in &walks {
                for &t in &p.touched[..p.seeded] {
                    if w.touched_set.insert(t) {
                        w.touched.push(t);
                    }
                }
            }
            for p in walks.into_iter().rev() {
                for &t in &p.touched[p.seeded..] {
                    if w.touched_set.insert(t) {
                        w.touched.push(t);
                    }
                }
                w.output.extend_from_slice(&p.output);
                w.culled_out.extend_from_slice(&p.culled_out);
                w.culled_count += p.culled_count;
                w.occluded_count += p.occluded_count;
                w.leaf_count += p.leaf_count;
                w.min_pixel_scale = w.min_pixel_scale.min(p.min_pixel_scale);
            }
        } else {
            seed(&mut w, &ctx, root_pages, 0..num_instances);
            walk(&mut w, &ctx, sink);
        }
        let Walk { frontier: f, output: o, culled_out: co, touched: t, touched_set: ts, mut culled_count, occluded_count, leaf_count, min_pixel_scale, budget_hit, streamed, .. } = w;
        (*frontier, *output, *culled_out, *touched, *touched_set) = (f, o, co, t, ts);
        let culled = |inst: u32, index: u32| -> bool { ctx.culled(inst, index) };

        let output_size = output.len() + streamed;
        let frontier_size = frontier.len();

        for (_, inst_index, paged_index, parent) in frontier.drain() {
            if culled(inst_index, paged_index) {
                culled_count += 1;
                if neighbours {
                    culled_out.push((inst_index, paged_index));
                }
            } else {
                output.push((inst_index, paged_index, parent));
            }
        }

        // A stack whose budget bound: run again in order, nothing emitted.
        let lod_ids_out: Vec<u32> = instances.iter().map(|i| i.0).collect();
        if stream && !(budget_hit && frontier.lifo) {
            stream_out(output, &instances, &slots, neighbours, sink);
            if neighbours {
                for c in culled_out.chunks(STREAM_CHUNK) {
                    let ids: Vec<u32> = c.iter().map(|o| o.1).collect();
                    sink.put(0, 4, 0, &ids);
                }
            }
        } else if !(budget_hit && frontier.lifo) {
            // The cut and its neighbours to the sink, instance by instance, in
            // chunks (thread CU: no whole copies in the heap, whose high-water
            // the WASM memory keeps).
            const CHUNK: usize = 16384;
            let mut bufs: [Vec<u32>; 6] = Default::default();
            let flush = |sink: &mut dyn CutSink, inst: usize, bufs: &mut [Vec<u32>; 6], at: usize| {
                for (f, b) in bufs.iter_mut().enumerate() {
                    if !b.is_empty() {
                        sink.put(inst, f, at, b);
                        b.clear();
                    }
                }
            };
            // The cut and the culled bucketed by instance in one pass each
            // (a scan of the whole cut per instance was pieces x cut: ~0.9 s
            // for 2M over 85 pieces); the order within an instance is kept.
            let bucket = |n: usize, inst_of: &dyn Fn(usize) -> usize| -> (Vec<usize>, Vec<u32>) {
                let mut starts = vec![0usize; instances.len() + 1];
                for k in 0..n {
                    starts[inst_of(k) + 1] += 1;
                }
                for i in 0..instances.len() {
                    starts[i + 1] += starts[i];
                }
                let mut fill = starts.clone();
                let mut order = vec![0u32; n];
                for k in 0..n {
                    let i = inst_of(k);
                    order[fill[i]] = k as u32;
                    fill[i] += 1;
                }
                (starts, order)
            };
            let (cut_starts, cut_order) = bucket(output.len(), &|k| (output[k].0 & !PENDING) as usize);
            let (culled_starts, culled_order) = if neighbours { bucket(culled_out.len(), &|k| culled_out[k].0 as usize) } else { (vec![0; instances.len() + 1], Vec::new()) };
            for (inst, instance) in instances.iter().enumerate() {
                let cut = cut_starts[inst + 1] - cut_starts[inst];
                let culled = culled_starts[inst + 1] - culled_starts[inst];
                sink.start(inst, cut, culled);
                let mut at = 0;
                for &k in &cut_order[cut_starts[inst]..cut_starts[inst + 1]] {
                    let (inst_flags, paged_index, parent) = output[k as usize];
                    bufs[0].push(paged_index);
                    if neighbours {
                        // Each cut node's parent, its first child and their
                        // count (resident children only; u32::MAX none).
                        bufs[1].push(parent);
                        let node = instance.1.get(paged_index as usize);
                        let (first, count) = if node.child_count > 0 {
                            let chunk = (node.child_start >> 16) as usize;
                            match instance.3.get(chunk) {
                                Some(&page) if page != 0xFFFFFFFF => (page * slots[inst] + (node.child_start & 0xffff), node.child_count as u32),
                                _ => (u32::MAX, 0),
                            }
                        } else {
                            (u32::MAX, 0)
                        };
                        bufs[2].push(first);
                        bufs[3].push(count | (inst_flags & PENDING));
                        // Its size on screen (thread CU: the order its payload is
                        // decoded in): its sphere's angle (a leaf: half its parent's),
                        // foveated as the cut is; f32 bits.
                        let r = if node.child_count > 0 || parent == u32::MAX {
                            node.rho.to_f32()
                        } else {
                            0.5 * instance.1.get(parent as usize).rho.to_f32()
                        };
                        let delta = node.center() - instance.4;
                        let d = delta.length().max(1.0e-6);
                        bufs[5].push((r / d * foveate_of(delta, 1.0 / d, bound_of(&node), instance)).to_bits());
                    }
                    if bufs[0].len() == CHUNK {
                        flush(sink, inst, &mut bufs, at);
                        at += CHUNK;
                    }
                }
                flush(sink, inst, &mut bufs, at);
                if neighbours {
                    let mut at = 0;
                    for &k in &culled_order[culled_starts[inst]..culled_starts[inst + 1]] {
                        bufs[4].push(culled_out[k as usize].1);
                        if bufs[4].len() == CHUNK {
                            flush(sink, inst, &mut bufs, at);
                            at += CHUNK;
                        }
                    }
                    flush(sink, inst, &mut bufs, at);
                }
            }
        }
        Ok((TraverseOut {
            lod_ids: lod_ids_out,
            touched: touched.clone(),
            min_pixel_scale,
            output_size,
            frontier_size,
            leaf_count,
            culled_count,
            occluded_count,
        }, budget_hit))
    }
}

/// Nodes a streamed chunk of the cut.
const STREAM_CHUNK: usize = 16384;

/// The cut so far (any instance) to the sink as one chunk of each field
/// (streamed: indices are pool indices, the instance does not matter), and
/// cleared.
/// One walk's state (thread DG): the whole traversal's, or one instance's
/// when the instances walk in parallel.
#[derive(Default)]
struct Walk {
    frontier: Frontier<(OrderedFloat<f32>, u32, u32, u32)>,
    output: Vec<(u32, u32, u32)>,
    culled_out: Vec<(u32, u32)>,
    touched: Vec<(u32, u32)>,
    touched_set: AHashSet<(u32, u32)>,
    /// The roots' chunk 0 entries at the head of `touched`.
    seeded: usize,
    num_splats: usize,
    /// The largest count the budget test saw (a bound for any interleaving).
    peak: usize,
    culled_count: u32,
    occluded_count: u32,
    leaf_count: u32,
    min_pixel_scale: f32,
    budget_hit: bool,
    streamed: usize,
}

/// What a walk reads (shared by the parallel walks).
#[derive(Clone, Copy)]
struct WalkCtx<'c, 'a> {
    instances: &'c [Inst<'a>],
    slots: &'c [u32],
    occlusions: &'c [Option<&'a (Vec<u32>, [f32; 6])>],
    back_cull_min: Option<f32>,
    prune_backs: bool,
    pixel_scale_limit: f32,
    max_splats: usize,
    neighbours: bool,
    stream: bool,
}

impl WalkCtx<'_, '_> {
    fn culled_s(&self, inst: u32, s: &LodSplat) -> bool {
        self.back_cull_min.is_some_and(|min| {
            let i = &self.instances[inst as usize];
            (min <= 0.0 || s.size() / (s.center() - i.4).length().max(1.0e-6) > min) && s.back_facing(i.4)
        })
    }

    fn culled(&self, inst: u32, index: u32) -> bool {
        self.back_cull_min.is_some() && self.culled_s(inst, &self.instances[inst as usize].1.get(index as usize))
    }

    /// Occluded from the eye (athenea's mask); each node read once a visit
    /// (thread CU): the cull tests take it.
    fn hidden(&self, inst: u32, s: &LodSplat) -> bool {
        self.occlusions[inst as usize].is_some_and(|o| occluded(s, self.instances[inst as usize].4, o))
    }
}

/// The roots of `insts` onto a walk's frontier (their chunk 0 asked for).
fn seed(w: &mut Walk, c: &WalkCtx, root_pages: &[u32], insts: std::ops::Range<usize>) {
    for inst_index in insts {
        let instance = &c.instances[inst_index];
        let (lod_id, splats, ..) = instance;
        let root_page = root_pages[inst_index];
        let root_page = if root_page == 0xFFFFFFFF { 0 } else { root_page };
        let root_index = root_page * c.slots[inst_index];
        let root = splats.get(root_index as usize);
        if c.hidden(inst_index as u32, &root) {
            w.occluded_count += 1;
            continue;
        }
        let pixel_scale = compute_pixel_scale(&root, instance);
        w.frontier.push((OrderedFloat(pixel_scale), inst_index as u32, root_index, u32::MAX));
        w.num_splats += 1;

        if w.touched_set.insert((*lod_id, 0)) {
            w.touched.push((*lod_id, 0));
        }
    }
    w.seeded = w.touched.len();
    w.peak = w.peak.max(w.num_splats);
}

/// The traversal's loop over a walk's frontier.
fn walk(w: &mut Walk, c: &WalkCtx, sink: &mut dyn CutSink) {
    while let Some(&(OrderedFloat(pixel_scale), inst_index, paged_index, parent)) = w.frontier.peek() {
        if c.stream && w.output.len() >= STREAM_CHUNK {
            w.streamed += w.output.len();
            stream_out(&mut w.output, c.instances, c.slots, c.neighbours, sink);
        }
        w.min_pixel_scale = w.min_pixel_scale.min(pixel_scale);
        if pixel_scale <= c.pixel_scale_limit {
            if !w.frontier.lifo {
                break;
            }
            // A stack: a root already in the cut, the rest still to go.
            _ = w.frontier.pop();
            if c.culled(inst_index, paged_index) {
                w.culled_count += 1;
                if c.neighbours {
                    w.culled_out.push((inst_index, paged_index));
                }
            } else {
                w.output.push((inst_index, paged_index, parent));
            }
            continue;
        }

        let instance = &c.instances[inst_index as usize];
        let (lod_id, splats, _page_to_chunk, chunk_to_page, ..) = instance;
        let node = splats.get(paged_index as usize);
        let (child_count, child_start) = (node.child_count, node.child_start);

        // A node wholly facing away (its cone bounds every leaf under it:
        // a closed part's) is gone with its subtree: not refined, its
        // children's pages not asked for (thread CS).
        if c.prune_backs && c.culled_s(inst_index, &node) {
            _ = w.frontier.pop();
            w.culled_count += 1;
            if c.neighbours {
                w.culled_out.push((inst_index, paged_index));
            }
            continue;
        }

        if child_count == 0 {
            _ = w.frontier.pop();
            w.output.push((inst_index, paged_index, parent));
            w.leaf_count += 1;
            continue;
        }

        let new_num_splats = w.num_splats - 1 + child_count as usize;
        w.peak = w.peak.max(new_num_splats);
        if new_num_splats > c.max_splats {
            w.budget_hit = true;
            break;
        }

        _ = w.frontier.pop();

        let first_chunk = child_start >> 16;
        if w.touched_set.insert((*lod_id, first_chunk)) {
            w.touched.push((*lod_id, first_chunk));
        }

        let last_chunk = (child_start + child_count as u32 - 1) >> 16;
        if last_chunk != first_chunk && w.touched_set.insert((*lod_id, last_chunk)) {
            w.touched.push((*lod_id, last_chunk));
        }

        if last_chunk as usize >= chunk_to_page.len() {
            if c.culled_s(inst_index, &node) {
                w.culled_count += 1;
                if c.neighbours {
                    w.culled_out.push((inst_index, paged_index));
                }
            } else {
                w.output.push((inst_index | PENDING, paged_index, parent));
            }
            continue;
        }
        let first_page = chunk_to_page[first_chunk as usize];
        let last_page = chunk_to_page[last_chunk as usize];

        if first_page == 0xFFFFFFFF || last_page == 0xFFFFFFFF {
            if c.culled_s(inst_index, &node) {
                w.culled_count += 1;
                if c.neighbours {
                    w.culled_out.push((inst_index, paged_index));
                }
            } else {
                w.output.push((inst_index | PENDING, paged_index, parent));
            }
            continue;
        }
        let refined = paged_index;

        let mut hidden_here = 0;
        for child in child_start..child_start + child_count as u32 {
            let child_chunk = (child >> 16) as usize;
            let child_page = chunk_to_page[child_chunk];
            let paged_index = child_page * c.slots[inst_index as usize] + (child & 0xffff);
            // Occluded from the eye (athenea's mask): gone with its subtree.
            let child = splats.get(paged_index as usize);
            if c.hidden(inst_index, &child) {
                hidden_here += 1;
                continue;
            }
            let pixel_scale = compute_pixel_scale(&child, instance);
            if pixel_scale <= c.pixel_scale_limit {
                // In the cut: drawn, unless a coarse node facing away.
                if c.culled_s(inst_index, &child) {
                    w.culled_count += 1;
                    if c.neighbours {
                        w.culled_out.push((inst_index, paged_index));
                    }
                } else {
                    w.output.push((inst_index, paged_index, refined));
                }
            } else {
                w.frontier.push((OrderedFloat(pixel_scale), inst_index, paged_index, refined));
            }
        }

        w.occluded_count += hidden_here;
        w.num_splats = new_num_splats - hidden_here as usize;
    }
}

/// The instances walked in parallel (thread DG): each on its own stack,
/// which is the order the one stack takes them in (its last root's subtree
/// first, whole), so the cut, each instance's order, the counts and the
/// pages asked for come out as one walk's. None: the budget could bind in
/// some interleaving (the walks' peaks sum over it): walk as one.
fn walk_parallel(c: &WalkCtx, root_pages: &[u32], threads: usize) -> Option<Vec<Walk>> {
    struct Null;
    impl CutSink for Null {
        fn start(&mut self, _: usize, _: usize, _: usize) {}
        fn put(&mut self, _: usize, _: usize, _: usize, _: &[u32]) {}
    }
    let n = c.instances.len();
    let free = WalkCtx { max_splats: usize::MAX, ..*c };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut walks: Vec<Option<Walk>> = (0..n).map(|_| None).collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = vec![];
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            break done;
                        }
                        let mut w = Walk { min_pixel_scale: f32::INFINITY, ..Default::default() };
                        w.frontier.lifo = true;
                        seed(&mut w, &free, root_pages, i..i + 1);
                        walk(&mut w, &free, &mut Null);
                        done.push((i, w));
                    }
                })
            })
            .collect();
        for h in handles {
            for (i, w) in h.join().unwrap() {
                walks[i] = Some(w);
            }
        }
    });
    let walks: Vec<Walk> = walks.into_iter().map(|w| w.unwrap()).collect();
    if walks.iter().map(|w| w.peak).sum::<usize>() > c.max_splats {
        return None;
    }
    Some(walks)
}

fn stream_out(output: &mut Vec<(u32, u32, u32)>, instances: &[Inst<'_>], slots: &[u32], neighbours: bool, sink: &mut dyn CutSink) {
    if output.is_empty() {
        return;
    }
    let n = output.len();
    let mut f: [Vec<u32>; 6] = Default::default();
    f[0].reserve(n);
    for &(inst_flags, paged_index, parent) in output.iter() {
        let inst = inst_flags & !PENDING;
        f[0].push(paged_index);
        if neighbours {
            let instance = &instances[inst as usize];
            f[1].push(parent);
            let node = instance.1.get(paged_index as usize);
            let (first, count) = if node.child_count > 0 {
                let chunk = (node.child_start >> 16) as usize;
                match instance.3.get(chunk) {
                    Some(&page) if page != 0xFFFFFFFF => (page * slots[inst as usize] + (node.child_start & 0xffff), node.child_count as u32),
                    _ => (u32::MAX, 0),
                }
            } else {
                (u32::MAX, 0)
            };
            f[2].push(first);
            f[3].push(count | (inst_flags & PENDING));
            let r = if node.child_count > 0 || parent == u32::MAX { node.rho.to_f32() } else { 0.5 * instance.1.get(parent as usize).rho.to_f32() };
            let delta = node.center() - instance.4;
            let d = delta.length().max(1.0e-6);
            f[5].push((r / d * foveate_of(delta, 1.0 / d, bound_of(&node), instance)).to_bits());
        }
    }
    for (k, b) in f.iter().enumerate() {
        if !b.is_empty() {
            sink.put(0, k, 0, b);
        }
    }
    output.clear();
}

/// Where the traversal's cut goes (thread CU): `start` an instance with its
/// cut's and culled nodes' counts, then `put` chunks of a field (0 the
/// indices, 1 parents, 2 first children, 3 their counts, 4 the culled
/// nodes, 5 screen angles as f32 bits) at an offset.
pub trait CutSink {
    fn start(&mut self, inst: usize, cut: usize, culled: usize);
    fn put(&mut self, inst: usize, field: usize, at: usize, data: &[u32]);
    /// Forget what was put (a streamed traversal that runs again).
    fn reset(&mut self) {}
}

/// The fields a `CutSink` is handed.
pub mod cut_field {
    /// The cut's nodes: pool indices (slot page * slot + place).
    pub const INDICES: usize = 0;
    /// With `neighbours`: each cut node's parent (u32::MAX a root).
    pub const PARENTS: usize = 1;
    /// With `neighbours`: its first resident child (u32::MAX none).
    pub const FIRST_KIDS: usize = 2;
    /// With `neighbours`: its resident children's count, | PENDING when the
    /// cut wanted it finer and its children's page is not resident.
    pub const KID_COUNTS: usize = 3;
    /// With `neighbours`: the culled nodes (pruned subtrees' roots and cut
    /// nodes left out).
    pub const CULLED: usize = 4;
    /// With `neighbours`: each cut node's foveated screen angle, f32 bits.
    pub const SCREENS: usize = 5;
}

/// The cut in Vecs: `fields[instance][field]` (`cut_field`); streamed, all
/// in instance 0.
#[derive(Default, Debug, Clone)]
pub struct VecSink {
    pub fields: Vec<[Vec<u32>; 6]>,
}

impl CutSink for VecSink {
    fn start(&mut self, inst: usize, _cut: usize, _culled: usize) {
        if self.fields.len() <= inst {
            self.fields.resize_with(inst + 1, Default::default);
        }
    }

    fn put(&mut self, inst: usize, field: usize, _at: usize, data: &[u32]) {
        if self.fields.len() <= inst {
            self.fields.resize_with(inst + 1, Default::default);
        }
        self.fields[inst][field].extend_from_slice(data);
    }
}
type Inst<'a> = (u32, &'a LodNodes, &'a Vec<u32>, &'a Vec<u32>, Vec3A, Vec3A, f32, f32, f32, f32, f32, f32, f32, Option<Frustum>);

/// The view's frustum in an instance's object space (thread CU round 11):
/// a node whose bounding sphere lies wholly outside it (its sides widened by
/// a margin, or behind the eye) is weighed by `outside` instead of the
/// cone's foveation, so the cut refines it no finer than a coarse tau and
/// asks for no pages under it.
#[derive(Clone, Copy, Debug)]
struct Frustum {
    right: Vec3A,
    up: Vec3A,
    forward: Vec3A,
    tx: f32,
    ty: f32,
    /// sqrt(1 + t^2): a side plane's distance from (x, z) is (|x| - t z) / it.
    nx: f32,
    ny: f32,
    outside: f32,
}

impl Frustum {
    /// From the view-to-object matrix (column major) and [tanX, tanY,
    /// outside] (tanX <= 0 or outside >= 1: none).
    fn of(view: &[f32], f: &[f32]) -> Option<Self> {
        let (tx, ty, outside) = (f[0], f[1], f[2]);
        if tx.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || ty.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || outside.partial_cmp(&1.0) != Some(std::cmp::Ordering::Less) {
            return None;
        }
        let right = Vec3A::from_slice(&view[0..3]).normalize();
        let up = Vec3A::from_slice(&view[4..7]).normalize();
        let forward = Vec3A::from_slice(&view[8..11]).normalize().map(|x| -x);
        Some(Self { right, up, forward, tx, ty, nx: (1.0 + tx * tx).sqrt(), ny: (1.0 + ty * ty).sqrt(), outside: outside.max(0.0) })
    }

    /// The sphere at `delta` from the eye, radius `r`, is wholly outside.
    fn outside(&self, delta: Vec3A, r: f32) -> bool {
        let z = delta.dot(self.forward);
        if z < -r {
            return true;
        }
        let x = delta.dot(self.right);
        let y = delta.dot(self.up);
        (x.abs() - self.tx * z) > r * self.nx || (y.abs() - self.ty * z) > r * self.ny
    }
}

/// A node's bounding sphere (its subtree's): rho with the error bounds, else its size.
fn bound_of(splat: &LodSplat) -> f32 {
    (if splat.has_error() { splat.rho.to_f32() } else { splat.size() }) + splat.margin
}

fn compute_pixel_scale<'a>(splat: &LodSplat, instance: &Inst<'a>) -> f32 {
    let &(_, _, _, _, origin, _, lod_scale, _, _, _, _, err_ratio, size_guard, _) = instance;
    let center = splat.center();
    let delta = center - origin;
    // A quantized node's distance less its page's centre error (thread CT).
    let distance = (delta.length() - splat.margin).max(1.0e-6);
    let inv_distance = 1.0 / distance;
    let pixel_scale = if err_ratio > 0.0 && splat.has_error() {
        // athenea's projectedError, at the sphere's nearest point.
        let p = splat.eps.to_f32() / (distance - splat.rho.to_f32()).max(ERROR_NEAR) * err_ratio;
        if size_guard > 0.0 { p.max(splat.size() * inv_distance * size_guard) } else { p }
    } else {
        splat.size() * inv_distance
    };
    let pixel_scale = pixel_scale * lod_scale;
    foveate_of(delta, inv_distance, bound_of(splat), instance) * pixel_scale
}

/// The foveation weight of a node at `delta` from the eye (1 in the view's cone).
fn foveate_of(delta: Vec3A, inv_distance: f32, radius: f32, instance: &Inst<'_>) -> f32 {
    let &(_, _, _, _, _, forward, _, behind_foveate, cone_foveate, cone_dot0, cone_dot, _, _, frustum) = instance;
    if let Some(f) = frustum {
        if f.outside(delta, radius) {
            return f.outside;
        }
    }
    let forward_dot = delta.dot(forward);
    let foveate = if forward_dot <= 0.0 {
        behind_foveate
    } else {
        let dot = forward_dot * inv_distance;
        if dot >= cone_dot0 {
            1.0
        } else if dot >= cone_dot {
            let t = (dot - cone_dot) / (cone_dot0 - cone_dot);
            cone_foveate + (1.0 - cone_foveate) * t
        } else {
            let t = dot / cone_dot;
            behind_foveate + (cone_foveate - behind_foveate) * t
        }
    };
    foveate
}

/// What `dynamic_traverse` returns: each instance's cut (pool indices), the
/// chunks it touched (tree id, chunk) by their largest pixel scale, first
/// the largest, and the counts.
#[derive(Debug, Default)]
pub struct DynamicOut {
    pub pixel_limit: f32,
    /// (lod id, its cut).
    pub instances: Vec<(u32, Vec<u32>)>,
    pub touched: Vec<(u32, u32)>,
    pub output_size: usize,
    pub leaf_count: u32,
    pub missing_count: u32,
}

impl LodCut {
    /// The dynamic traversal (spark-rs `dynamic_traverse_lod_trees`): the
    /// cut by a scale that falls toward `pixel_scale_limit` until the budget
    /// fills. No culls, no frustum; `neighbours`, `unordered`, `stream`,
    /// `frustums`, `back_cull_min` and `occlusion_cull` are not read.
    pub fn dynamic_traverse(&mut self, p: &TraverseInput) -> Result<DynamicOut, String> {
        let TraverseInput { max_splats, pixel_scale_limit, lod_ids, root_pages, view_to_objects, lod_scales, behind_foveates, cone_foveates, cone_fov0s, cone_fovs, error_limit, error_size_k, .. } = *p;
    // (The dynamic traversal does not cull.)
    let err_ratio = error_limit.filter(|&e| e > 0.0).map_or(0.0, |e| pixel_scale_limit / e);
    // The combined cut (`error_size_k` k > 0): P = max(P_err, P_size / k), so
    // the error cut never keeps a node more than k tau pixels wide.
    let size_guard = error_size_k.filter(|&k| k > 0.0 && err_ratio > 0.0).map_or(0.0, |k| err_ratio / k);

    let max_splats = max_splats as usize;
    let num_instances = lod_ids.len();
    if view_to_objects.len() != num_instances * 16 {
        return Err(String::from("Invalid view_to_objects length"));
    }
    if lod_scales.len() != num_instances {
        return Err(String::from("Invalid lod_scales length"));
    }
    if behind_foveates.len() != num_instances {
        return Err(String::from("Invalid behind_foveates length"));
    }
    if cone_foveates.len() != num_instances {
        return Err(String::from("Invalid cone_foveates length"));
    }
    if cone_fov0s.len() != num_instances {
        return Err(String::from("Invalid cone_fov0s length"));
    }
    if cone_fovs.len() != num_instances {
        return Err(String::from("Invalid cone_fovs length"));
    }

    {
        let LodCut { lod_trees, .. } = self;
        let slots: Vec<u32> = lod_ids.iter().map(|id| lod_trees.get(id).map_or(MAX_SPLAT_CHUNK as u32, |t| t.slot)).collect();
        // The trees' nodes borrowed for the walk (plain references in the
        // instances, so parallel walks can share them).
        let borrows: Vec<Ref<LodNodes>> = lod_ids.iter().map(|id| lod_trees.get(id).unwrap().splats.borrow()).collect();
        let instances: Vec<_> = lod_ids.iter().enumerate().map(|(index, &lod_id)| {
            let lod_tree = lod_trees.get(&lod_id).unwrap();
            let LodTree { page_to_chunk, chunk_to_page, .. } = &lod_tree;
            let i16 = index * 16;
            let forward = Vec3A::from_slice(&view_to_objects[(i16 + 8)..(i16 + 11)]).normalize().map(|x| -x);
            let origin = Vec3A::from_slice(&view_to_objects[(i16 + 12)..(i16 + 15)]);
            let lod_scale = lod_scales[index];
            let behind_foveate = behind_foveates[index];
            let cone_foveate = cone_foveates[index];
            let cone_dot0 = if cone_fov0s[index] > 0.0 { (0.5 * cone_fov0s[index]).to_radians().cos() } else { 1.0 };
            let cone_dot = if cone_fovs[index] > 0.0 { (0.5 * cone_fovs[index]).to_radians().cos() } else { 1.0 };
            (lod_id, &*borrows[index], page_to_chunk, chunk_to_page, origin, forward, lod_scale, behind_foveate, cone_foveate, cone_dot0, cone_dot, err_ratio, size_guard, None)
        }).collect();

        let mut lod_chunk_max: AHashMap<u32, Vec<f32>> = AHashMap::new();

        let mut outputs = Vec::with_capacity(num_instances);
        for (inst_index, instance) in instances.iter().enumerate() {
            let (lod_id, splats, ..) = instance;
            let root_page = root_pages[inst_index];
            let root_page = if root_page == 0xFFFFFFFF { 0 } else { root_page };
            let root_index = root_page * slots[inst_index];
            let root_scale = compute_pixel_scale(&splats.get(root_index as usize), instance);
            let frontier = vec![(root_index, root_scale)];
            let instance_output = Vec::with_capacity(1000);
            outputs.push((instance_output, frontier));

            let chunk_max = lod_chunk_max.entry(*lod_id).or_default();
            if chunk_max.is_empty() {
                chunk_max.resize(1, 0.0);
            }
            chunk_max[0] = f32::INFINITY;
        }


        let mut leaf_count = 0;
        let mut missing_count = 0;
        let mut min_pixel_scale = f32::INFINITY;

        let mut current_scale = pixel_scale_limit * 100.0;

        loop {
            let iterator = instances.iter().zip(outputs);
            outputs = Vec::with_capacity(num_instances);

            let mut output_count = 0;

            for (inst_index, (instance, (mut instance_output, mut stack))) in iterator.enumerate() {
                let (lod_id, splats, _, chunk_to_page, ..) = instance;
                let chunk_max = lod_chunk_max.entry(*lod_id).or_default();
                let mut frontier = Vec::with_capacity(stack.len());

                while let Some((paged_index, pixel_scale)) = stack.pop() {
                    min_pixel_scale = min_pixel_scale.min(pixel_scale);
                    if pixel_scale <= current_scale {
                        frontier.push((paged_index, pixel_scale));
                        continue;
                    }

                    let LodSplat { child_count, child_start, .. } = splats.get(paged_index as usize);
                    if child_count == 0 {
                        instance_output.push((paged_index, pixel_scale));
                        leaf_count += 1;
                        continue;
                    }

                    let first_chunk = child_start >> 16;
                    let last_chunk = (child_start + child_count as u32 - 1) >> 16;

                    if last_chunk as usize >= chunk_max.len() {
                        chunk_max.resize(last_chunk as usize + 1, 0.0);
                    }
                    chunk_max[first_chunk as usize] = chunk_max[first_chunk as usize].max(pixel_scale);
                    chunk_max[last_chunk as usize] = chunk_max[last_chunk as usize].max(pixel_scale);
        
                    if last_chunk as usize >= chunk_to_page.len() {
                        instance_output.push((paged_index, pixel_scale));
                        missing_count += 1;
                        continue;
                    }
                    let first_page = chunk_to_page[first_chunk as usize];
                    let last_page = chunk_to_page[last_chunk as usize];
        
                    if first_page == 0xFFFFFFFF || last_page == 0xFFFFFFFF {
                        instance_output.push((paged_index, pixel_scale));
                        missing_count += 1;
                        continue;
                    }
        
                    for child in child_start..child_start + child_count as u32 {
                        let child_chunk = (child >> 16) as usize;
                        let child_page = chunk_to_page[child_chunk];
                        let paged_index = child_page * slots[inst_index] + (child & 0xffff);
                        let pixel_scale = compute_pixel_scale(&splats.get(paged_index as usize), instance);
                        if pixel_scale <= current_scale {
                            if pixel_scale <= pixel_scale_limit {
                                instance_output.push((paged_index, pixel_scale));
                            } else {
                                frontier.push((paged_index, pixel_scale));
                            }
                        } else {
                            stack.push((paged_index, pixel_scale));
                        }
                    }
                }

                output_count += instance_output.len() + frontier.len();
                outputs.push((instance_output, frontier));
            }

            let ratio = output_count as f32 / max_splats as f32;
            // let next_scale = (0.9 * current_scale * ratio.powf(1.0 / 1.5)).max(pixel_scale_limit);
            let next_scale = 0.99 * current_scale * ratio.powf(1.0 / 2.0);
            // let next_scale = (0.9 * current_scale).max(pixel_scale_limit);
            let next_scale = next_scale.max(0.5 * current_scale);
            let next_scale = next_scale.max(pixel_scale_limit);

            let no_frontier = outputs.iter().all(|(_, frontier)| frontier.is_empty());

            if no_frontier || (next_scale == current_scale) || output_count >= max_splats {
                break;
            }

            current_scale = next_scale;
            // loop
        };

        let mut touched: Vec<_> = lod_chunk_max.into_iter().flat_map(|x| {
            let (lod_id, chunk_max) = x;
            chunk_max.into_iter().enumerate().filter_map(move |(chunk, max)| {
                if max == 0.0 {
                    None
                } else {
                    Some((OrderedFloat(-max), lod_id, chunk as u32))
                }
            })
        }).collect();
        touched.sort_unstable();

        let mut output_size = 0;
        let mut out_instances = Vec::with_capacity(outputs.len());
        for (inst_index, (mut instance_output, frontier)) in outputs.into_iter().enumerate() {
            output_size += frontier.len();
            instance_output.extend(frontier);
            let output_u32: Vec<u32> = instance_output.into_iter().map(|(paged_index, _)| paged_index).collect();
            out_instances.push((instances[inst_index].0, output_u32));
        }
        Ok(DynamicOut {
            pixel_limit: min_pixel_scale,
            instances: out_instances,
            touched: touched.iter().map(|&(_, lod_id, chunk)| (lod_id, chunk)).collect(),
            output_size,
            leaf_count,
            missing_count,
        })
    }
}
}

// ------------------------------------------------- quantized compact nodes

/// The compact traversal's quantization (thread CT): bits for the centre (an
/// axis, in the page's box of centres), LODE's eps and rho (log codes over
/// the page's range, rounded up), the cone's theta (a log code, rounded up)
/// and a merge's octahedral axis (a component); 0 leaves a field exact.
/// Rounding only refines more and culls less: eps, rho and theta up, a
/// merge's axis error added to its theta, the centres' largest error (the
/// page's margin) added to every node's sphere. With the record's widths
/// (QUANT_RECORD_BITS) the nodes are kept as 12-byte records (`QuantNode`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompactQuant {
    pub centre_bits: u32,
    pub eps_bits: u32,
    pub rho_bits: u32,
    pub theta_bits: u32,
    pub axis_bits: u32,
}

/// The widths of a 12-byte record (QuantNode).
pub const QUANT_RECORD_BITS: CompactQuant = CompactQuant { centre_bits: 10, eps_bits: 8, rho_bits: 7, theta_bits: 6, axis_bits: 5 };

/// The smallest f16 not below x (x >= 0).
fn f16_up(x: f32) -> u16 {
    let h = f16::from_f32(x);
    if h.to_f32() >= x || !h.is_finite() { h.to_bits() } else { h.to_bits() + 1 }
}

/// A log code's range over a page: (lo, step), codes 1..=2^bits-1 (0: zero).
#[derive(Clone, Copy, Debug, Default)]
struct LogRange {
    lo: f32,
    step: f32,
    top: u32,
}

impl LogRange {
    fn over(values: impl Iterator<Item = f32>, bits: u32) -> Self {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for x in values.filter(|&x| x > 0.0 && x.is_finite()) {
            lo = lo.min(x.log2());
            hi = hi.max(x.log2());
        }
        let top = (1u32 << bits) - 1;
        if !lo.is_finite() {
            return Self { lo: 0.0, step: 0.0, top };
        }
        let steps = (top - 1) as f32;
        Self { lo, step: if hi > lo { (hi - lo) / steps } else { 0.0 }, top }
    }

    /// Code `c` (>= 1) as f16 bits.
    fn decode(&self, c: u32) -> u16 {
        f16_up((self.lo + (c - 1) as f32 * self.step).exp2())
    }

    /// The smallest code whose decode is not below x (None: past the top).
    fn encode_up(&self, x: f32) -> Option<u32> {
        let first = if self.step > 0.0 { ((x.log2() - self.lo) / self.step - 1.0e-4).ceil().max(0.0) as u32 + 1 } else { 1 };
        let mut c = first.min(self.top).max(1);
        // Down while the code below still covers x, up until it does.
        while c > 1 && f16::from_bits(self.decode(c - 1)).to_f32() >= x {
            c -= 1;
        }
        while f16::from_bits(self.decode(c)).to_f32() < x {
            if c == self.top {
                return None;
            }
            c += 1;
        }
        Some(c)
    }
}

/// A page's quantization: the centres' box, the log ranges, the margin,
/// and the log codes' decodes (eps 256, rho 128, theta 64: a table lookup a
/// node read, not an exp2 and an f16 rounding; thread CU).
#[derive(Clone, Debug, Default)]
struct PageQuant {
    dec: Vec<u16>,
    /// The page's distinct occlusion indices (a node keeps its place, 9 bits).
    palette: Vec<u16>,
    /// The pages its merges' children are in, sorted (a merge keeps its
    /// index, 9 bits; thread CU round 10: the 1280 car's children were
    /// often 511+ pages on, 181k nodes kept whole in `full`).
    kids: Vec<u16>,
    lo: [f32; 3],
    span: [f32; 3],
    ctop: f32,
    eps: LogRange,
    rho: LogRange,
    theta: LogRange,
    margin: f32,
    chunk: u32,
}

impl PageQuant {
    const RHO_AT: usize = 256;
    const THETA_AT: usize = 384;

    fn fill_tables(&mut self) {
        let mut dec = vec![0u16; 448];
        for (at, range, top) in [(0, self.eps, 255u32), (Self::RHO_AT, self.rho, 127), (Self::THETA_AT, self.theta, 63)] {
            for c in 1..=top.min(range.top) {
                dec[at + c as usize] = range.decode(c);
            }
        }
        self.dec = dec;
    }

    fn eps(&self, c: u32) -> u16 {
        self.dec[c as usize]
    }

    fn rho(&self, c: u32) -> u16 {
        self.dec[Self::RHO_AT + c as usize]
    }

    fn theta(&self, c: u32) -> u16 {
        self.dec[Self::THETA_AT + c as usize]
    }

    fn centre(&self, q: [u32; 3]) -> [u16; 3] {
        [0, 1, 2].map(|k| f16::from_f32(self.lo[k] + q[k] as f32 / self.ctop * self.span[k]).to_bits())
    }
}

/// A node's codes (QUANT_RECORD_BITS) or None: kept whole (`full`).
#[derive(Clone, Copy, Debug, Default)]
struct NodeCodes {
    centre: [u32; 3],
    eps: u32,
    rho: u32,
    /// Merges: 0 no cone, else the code; leaves: theta's class (0 none, 1 +0, 2 -0, 3 coded) and code.
    theta: u32,
    theta_class: u32,
    /// The axis at axis_bits a component (merges and leaves with a cone).
    axis: u32,
    /// The occlusion index's place in the page's palette (OCCL_FULL: none fits).
    occl: u32,
}

fn oct_axis(bits: u16) -> Vec3A {
    let f = [(bits & 255) as f32 / 255.0 * 2.0 - 1.0, (bits >> 8) as f32 / 255.0 * 2.0 - 1.0];
    let mut n = [f[0], f[1], 1.0 - f[0].abs() - f[1].abs()];
    let t = (-n[2]).clamp(0.0, 1.0);
    n[0] += if n[0] >= 0.0 { -t } else { t };
    n[1] += if n[1] >= 0.0 { -t } else { t };
    Vec3A::from_array(n).normalize()
}

const NO_THETA: u16 = 0x7c00;

fn cone_present(cone: u32) -> bool {
    let th = (cone & 0xffff) as u16;
    th != 0 && th != 0x8000 && f16::from_bits(th).to_f32().is_finite()
}

impl CompactQuant {
    fn on(&self) -> bool {
        self.centre_bits + self.eps_bits + self.rho_bits + self.theta_bits + self.axis_bits > 0
    }

    fn requant_axis(&self, q8: u16) -> (u32, u16) {
        let top = ((1u32 << self.axis_bits) - 1) as f32;
        let qa = ((q8 as f32) * top / 255.0).round() as u32;
        (qa, ((qa as f32) * 255.0 / top).round() as u16)
    }

    /// A page's nodes quantized in place (their values the codes' decodes),
    /// its quantization and each node's codes.
    fn apply(&self, page: &mut [crate::athc_compact::TraversalNode]) -> (PageQuant, Vec<NodeCodes>) {
        let mut pq = PageQuant::default();
        let mut codes = vec![NodeCodes::default(); page.len()];
        if !self.on() || page.is_empty() {
            return (pq, codes);
        }
        if self.centre_bits > 0 && self.centre_bits < 16 {
            let exact: Vec<Vec3A> = page.iter().map(|t| Vec3A::from_array(t.centre.map(|c| f16::from_bits(c).to_f32()))).collect();
            let lo = exact.iter().fold(Vec3A::splat(f32::INFINITY), |a, c| a.min(*c));
            let hi = exact.iter().fold(Vec3A::splat(f32::NEG_INFINITY), |a, c| a.max(*c));
            pq.lo = lo.to_array();
            pq.span = (hi - lo).to_array();
            pq.ctop = ((1u32 << self.centre_bits) - 1) as f32;
            let mut margin = 0.0f32;
            for ((t, c), code) in page.iter_mut().zip(&exact).zip(codes.iter_mut()) {
                let q = [0, 1, 2].map(|k| if pq.span[k] > 0.0 { ((c[k] - pq.lo[k]) / pq.span[k] * pq.ctop).round().clamp(0.0, pq.ctop) as u32 } else { 0 });
                code.centre = q;
                t.centre = pq.centre(q);
                let stored = Vec3A::from_array(t.centre.map(|v| f16::from_bits(v).to_f32()));
                margin = margin.max((stored - *c).length());
            }
            pq.margin = margin * (1.0 + 1.0e-4) + 1.0e-7;
        }
        let merge = |t: &crate::athc_compact::TraversalNode| t.count > 0 && !t.size_mode;
        if self.eps_bits > 0 {
            pq.eps = LogRange::over(page.iter().filter(|t| merge(t)).map(|t| f16::from_bits(t.eps).to_f32()), self.eps_bits);
        }
        if self.rho_bits > 0 {
            pq.rho = LogRange::over(page.iter().filter(|t| merge(t)).map(|t| f16::from_bits(t.rho).to_f32()), self.rho_bits);
        }
        for (t, code) in page.iter_mut().zip(codes.iter_mut()) {
            if !merge(t) {
                continue;
            }
            for (bits, range, v, c) in [(self.eps_bits, pq.eps, &mut t.eps, &mut code.eps), (self.rho_bits, pq.rho, &mut t.rho, &mut code.rho)] {
                let x = f16::from_bits(*v).to_f32();
                if bits == 0 || !(x > 0.0 && x.is_finite()) {
                    continue;
                }
                if let Some(k) = range.encode_up(x) {
                    *c = k;
                    *v = range.decode(k);
                }
            }
        }
        // A merge's axis requantized, its error added to its theta.
        if self.axis_bits > 0 && self.axis_bits < 8 {
            // Leaves too (thread CU round 3: their axis in 5 + 5 bits as a
            // merge's), a leaf's -0 (a cone of no width) widened the same way.
            for (t, code) in page.iter_mut().zip(codes.iter_mut()).filter(|(t, _)| cone_present(t.cone) || (t.count == 0 && (t.cone & 0xffff) == 0x8000)) {
                let axis = (t.cone >> 16) as u16;
                let (qx, ax) = self.requant_axis(axis & 255);
                let (qy, ay) = self.requant_axis(axis >> 8);
                let a2 = ax | ay << 8;
                code.axis = qx | qy << self.axis_bits;
                let err = oct_axis(axis).dot(oct_axis(a2)).clamp(-1.0, 1.0).acos();
                let theta = f16::from_bits((t.cone & 0xffff) as u16).to_f32() + err * (1.0 + 1.0e-4) + 1.0e-6;
                t.cone = f16_up(theta) as u32 | (a2 as u32) << 16;
            }
        }
        if self.theta_bits > 0 {
            pq.theta = LogRange::over(page.iter().filter(|t| cone_present(t.cone)).map(|t| f16::from_bits((t.cone & 0xffff) as u16).to_f32()), self.theta_bits);
            for (t, code) in page.iter_mut().zip(codes.iter_mut()) {
                let th = (t.cone & 0xffff) as u16;
                code.theta_class = match th {
                    NO_THETA => 0,
                    0 => 1,
                    0x8000 => 2,
                    _ => 3,
                };
                if !cone_present(t.cone) {
                    continue;
                }
                if let Some(k) = pq.theta.encode_up(f16::from_bits(th).to_f32()) {
                    code.theta = k;
                    t.cone = (t.cone & 0xffff0000) | pq.theta.decode(k) as u32;
                }
            }
        }
        // The page's occlusion indices as a palette (9 bits a node).
        let mut at: AHashMap<u16, u32> = AHashMap::new();
        for (t, code) in page.iter().zip(codes.iter_mut()) {
            let n = at.len() as u32;
            let k = *at.entry(t.occlusion).or_insert(n);
            code.occl = if k < OCCL_FULL { k } else { OCCL_FULL };
        }
        pq.palette = vec![0u16; at.len().min(OCCL_FULL as usize)];
        for (&v, &k) in &at {
            if k < OCCL_FULL {
                pq.palette[k as usize] = v;
            }
        }
        let mut kids: Vec<u16> = page
            .iter()
            .filter(|t| t.count == 2 && !t.size_mode)
            .map(|t| (t.child_page & 0xffff) as u16)
            .collect();
        kids.sort_unstable();
        kids.dedup();
        kids.truncate(511);
        kids.shrink_to_fit();
        pq.kids = kids;
        pq.fill_tables();
        (pq, codes)
    }

    /// The packed records' centre bits, when the other widths are the
    /// records' (QUANT_RECORD_BITS but the centre, 8 to 10 bits).
    fn packed(&self) -> Option<u32> {
        let r = QUANT_RECORD_BITS;
        (self.eps_bits == r.eps_bits && self.rho_bits == r.rho_bits && self.theta_bits == r.theta_bits && self.axis_bits == r.axis_bits && (8..=10).contains(&self.centre_bits)).then_some(self.centre_bits)
    }
}

/// Occlusion palette bits a node, and the index that says "kept whole".
const OCCL_BITS: u32 = 9;
const OCCL_MASK: u32 = (1 << OCCL_BITS) - 1;
const OCCL_FULL: u32 = OCCL_MASK;

/// The bits of each class's record (thread CU round 3), after the centre
/// (3 x cb) and the occlusion palette index (9):
/// 0 a leaf without a cone: theta's class (0 none, 1 +0), 1 bit;
/// 1 a leaf with a cone: theta 6, axis 5 + 5;
/// 2 a merge without a cone: eps 8, rho 7, place 12, page delta 9;
/// 3 a merge with a cone: class 2's, theta 6, axis 5 + 5.
fn class_bytes(cb: u32) -> [u32; 4] {
    let base = 3 * cb + OCCL_BITS;
    [base + 1, base + 16, base + 36, base + 52].map(|b| b.div_ceil(8))
}

/// A pool page's records in node order, a class a node (2 bits in `lo`
/// and `hi`), each word of 32 nodes' first byte in `pre`.
#[derive(Clone, Debug, Default)]
struct PackedPage {
    bytes: Box<[u8]>,
    lo: Box<[u32]>,
    hi: Box<[u32]>,
    pre: Box<[u32]>,
}

impl PackedPage {
    /// Node k's class and record bits.
    fn read(&self, k: usize, cb: u32) -> (u32, u128) {
        let sz = class_bytes(cb);
        let w = k >> 5;
        let bit = (k & 31) as u32;
        let (lo, hi) = (self.lo[w], self.hi[w]);
        let class = ((lo >> bit) & 1) | (((hi >> bit) & 1) << 1);
        let below = if bit == 0 { 0 } else { u32::MAX >> (32 - bit) };
        let (l, h) = (lo & below, hi & below);
        let n3 = (l & h).count_ones();
        let n2 = (!l & h).count_ones();
        let n1 = (l & !h).count_ones();
        let n0 = bit - n1 - n2 - n3;
        let at = (self.pre[w] + n0 * sz[0] + n1 * sz[1] + n2 * sz[2] + n3 * sz[3]) as usize;
        let len = sz[class as usize] as usize;
        // 16 bytes read at once (the page's bytes end with 16 of padding).
        let v = u128::from_le_bytes(self.bytes[at..at + 16].try_into().unwrap());
        (class, v & (u128::MAX >> (128 - 8 * len)))
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.bytes.len() + 4 * (self.lo.len() + self.hi.len() + self.pre.len())
    }
}

/// A page's records written in node order.
struct PackedWriter {
    bytes: Vec<u8>,
    lo: Vec<u32>,
    hi: Vec<u32>,
    pre: Vec<u32>,
    sz: [u32; 4],
}

impl PackedWriter {
    fn new(n: usize, cb: u32) -> Self {
        let words = n.div_ceil(32);
        Self { bytes: Vec::with_capacity(n * 8), lo: vec![0; words], hi: vec![0; words], pre: vec![0; words], sz: class_bytes(cb) }
    }

    /// Node k (in order) of `class`, its bits.
    fn push(&mut self, k: usize, class: u32, bits: u128) {
        let w = k >> 5;
        if k & 31 == 0 {
            self.pre[w] = self.bytes.len() as u32;
        }
        self.lo[w] |= (class & 1) << (k & 31);
        self.hi[w] |= (class >> 1) << (k & 31);
        for j in 0..self.sz[class as usize] {
            self.bytes.push((bits >> (8 * j)) as u8);
        }
    }

    fn finish(mut self) -> PackedPage {
        self.bytes.extend_from_slice(&[0; 16]);
        PackedPage { bytes: self.bytes.into_boxed_slice(), lo: self.lo.into_boxed_slice(), hi: self.hi.into_boxed_slice(), pre: self.pre.into_boxed_slice() }
    }
}

/// Bits `v` (width `n`) at `at` of a record.
fn put(r: &mut u128, at: &mut u32, n: u32, v: u32) {
    debug_assert!(n == 32 || v < 1 << n);
    *r |= (v as u128) << *at;
    *at += n;
}

fn take(r: u128, at: &mut u32, n: u32) -> u32 {
    let v = ((r >> *at) & ((1u128 << n) - 1)) as u32;
    *at += n;
    v
}

/// Node `t`'s class and record (already quantized by `apply`, its codes
/// `c`), or None: kept whole.
fn pack_node(t: &crate::athc_compact::TraversalNode, c: &NodeCodes, pq: &PageQuant, cb: u32) -> Option<(u32, u128)> {
    if t.size_mode || c.occl >= OCCL_FULL {
        return None;
    }
    let mut r = 0u128;
    let mut at = 0u32;
    for k in 0..3 {
        put(&mut r, &mut at, cb, c.centre[k]);
    }
    put(&mut r, &mut at, OCCL_BITS, c.occl);
    if t.count == 0 {
        return match c.theta_class {
            0 | 1 => {
                put(&mut r, &mut at, 1, c.theta_class);
                Some((0, r))
            }
            3 if c.theta > 0 => {
                put(&mut r, &mut at, 6, c.theta);
                put(&mut r, &mut at, 10, c.axis);
                Some((1, r))
            }
            _ => None,
        };
    }
    if t.count != 2 || c.eps == 0 || c.rho == 0 && t.rho != 0 {
        return None;
    }
    let Ok(kid) = pq.kids.binary_search(&((t.child_page & 0xffff) as u16)) else {
        return None;
    };
    let delta = kid as u32;
    put(&mut r, &mut at, 8, c.eps);
    put(&mut r, &mut at, 7, c.rho);
    put(&mut r, &mut at, 12, t.place);
    put(&mut r, &mut at, 9, delta);
    let th = (t.cone & 0xffff) as u16;
    if th == NO_THETA {
        return Some((2, r));
    }
    if !cone_present(t.cone) || c.theta == 0 {
        return None;
    }
    put(&mut r, &mut at, 6, c.theta);
    put(&mut r, &mut at, 10, c.axis);
    Some((3, r))
}

/// A record back to its node's LodSplat (what `apply` wrote back, bit for bit).
fn unpack_node(class: u32, r: u128, p: &PageQuant, cb: u32) -> LodSplat {
    let mut at = 0u32;
    let q = [take(r, &mut at, cb), take(r, &mut at, cb), take(r, &mut at, cb)];
    let centre = p.centre(q);
    let occl = take(r, &mut at, OCCL_BITS);
    let axis_of = |a: u32| {
        let ax = ((a & 31) as f32 * 255.0 / 31.0).round() as u16;
        let ay = ((a >> 5) as f32 * 255.0 / 31.0).round() as u16;
        ax | ay << 8
    };
    let mut s;
    if class < 2 {
        s = LodSplat::new_f16(centre.map(f16::from_bits), f16::ZERO, 0, 0);
        if class == 0 {
            s.theta = f16::from_bits(if take(r, &mut at, 1) == 0 { NO_THETA } else { 0 });
        } else {
            s.theta = f16::from_bits(p.theta(take(r, &mut at, 6)));
            s.cone_axis = axis_of(take(r, &mut at, 10));
        }
    } else {
        let eps = take(r, &mut at, 8);
        let rho = take(r, &mut at, 7);
        let place = take(r, &mut at, 12);
        let kid = take(r, &mut at, 9);
        let child_page = p.kids[kid as usize] as u32;
        s = LodSplat::new_f16(centre.map(f16::from_bits), f16::ZERO, child_page << 16 | place, 2);
        s.eps = f16::from_bits(p.eps(eps));
        s.rho = f16::from_bits(if rho == 0 { 0 } else { p.rho(rho) });
        if class == 2 {
            s.theta = f16::from_bits(NO_THETA);
        } else {
            s.theta = f16::from_bits(p.theta(take(r, &mut at, 6)));
            s.cone_axis = axis_of(take(r, &mut at, 10));
        }
    }
    s.occlusion = p.palette.get(occl as usize).copied().unwrap_or(0);
    s.margin = p.margin;
    s
}
#[cfg(test)]
mod counting {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};
    /// Bytes allocated now and at most (thread CU: the WASM heap's high-water).
    pub static NOW: AtomicUsize = AtomicUsize::new(0);
    pub static PEAK: AtomicUsize = AtomicUsize::new(0);
    pub struct Counting;
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let n = NOW.fetch_add(l.size(), Ordering::Relaxed) + l.size();
            PEAK.fetch_max(n, Ordering::Relaxed);
            unsafe { System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            NOW.fetch_sub(l.size(), Ordering::Relaxed);
            unsafe { System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
            if size > l.size() {
                let n = NOW.fetch_add(size - l.size(), Ordering::Relaxed) + size - l.size();
                PEAK.fetch_max(n, Ordering::Relaxed);
            } else {
                NOW.fetch_sub(l.size() - size, Ordering::Relaxed);
            }
            unsafe { System.realloc(p, l, size) }
        }
    }
    #[global_allocator]
    static A: Counting = Counting;
}

#[cfg(test)]
mod quant_tests {
    use super::*;

    #[test]
    fn frustum_outside_is_the_sphere_wholly_beyond_a_side() {
        // The identity view: the eye at the origin looking down -z, 45
        // degrees a side (tan 1), the outside weight 0.25.
        let view = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let f = Frustum::of(&view, &[1.0, 0.5, 0.25]).unwrap();
        assert!(!f.outside(Vec3A::new(0.0, 0.0, -10.0), 0.1));
        assert!(!f.outside(Vec3A::new(9.9, 0.0, -10.0), 0.1));
        assert!(f.outside(Vec3A::new(12.0, 0.0, -10.0), 0.1));
        // Its sphere reaches back in.
        assert!(!f.outside(Vec3A::new(12.0, 0.0, -10.0), 2.0));
        // tanY 0.5: y 6 at z -10 is out, 4 in.
        assert!(f.outside(Vec3A::new(0.0, 6.0, -10.0), 0.1));
        assert!(!f.outside(Vec3A::new(0.0, -4.0, -10.0), 0.1));
        // Behind the eye, unless the sphere holds it.
        assert!(f.outside(Vec3A::new(0.0, 0.0, 3.0), 1.0));
        assert!(!f.outside(Vec3A::new(0.0, 0.0, 0.5), 1.0));
        // No frustum: a tangent 0, or a weight of 1.
        assert!(Frustum::of(&view, &[0.0, 0.5, 0.25]).is_none());
        assert!(Frustum::of(&view, &[1.0, 0.5, 1.0]).is_none());
    }
    use crate::athc_compact::{traversal_input, TraversalNode};
    use crate::athc_v3::{gunzip, parse_v3, SectionId};

    fn pages() -> Vec<(u32, Vec<TraversalNode>)> {
        let bytes = include_bytes!("../../../test/fixtures/athc/compact_pages.athc");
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
                let input = traversal_input(&raw, n);
                let head = layout.pages[p].compact;
                (p as u32, (0..n).map(|i| crate::athc_compact::traversal_node_input(&input, n, &head, p as u32, i)).collect())
            })
            .collect()
    }

    /// The packed records (9- and 10-bit centres) decode to what `apply`
    /// wrote back, through a page written and read back, and the codes only
    /// round up: eps, rho, theta not below the exact values, the centres
    /// within the margin.
    #[test]
    fn records_decode_to_the_quantized_nodes_and_round_up() {
        for cb in [9u32, 10] {
            let bits = CompactQuant { centre_bits: cb, ..QUANT_RECORD_BITS };
            let mut packed = 0;
            let mut total = 0;
            let mut bytes = 0;
            for (chunk, exact) in pages() {
                let mut page = exact.clone();
                let (mut pq, codes) = bits.apply(&mut page);
                pq.chunk = chunk;
                let mut w = PackedWriter::new(page.len(), cb);
                let mut want = vec![];
                for (i, ((t, e), c)) in page.iter().zip(&exact).zip(&codes).enumerate() {
                    total += 1;
                    let up = |q: u16, x: u16| f16::from_bits(q).to_f32() >= f16::from_bits(x).to_f32();
                    assert!(up(t.eps, e.eps) && up(t.rho, e.rho));
                    if cone_present(e.cone) {
                        assert!(up(t.cone as u16, e.cone as u16));
                    }
                    let d = Vec3A::from_array(t.centre.map(|v| f16::from_bits(v).to_f32())) - Vec3A::from_array(e.centre.map(|v| f16::from_bits(v).to_f32()));
                    assert!(d.length() <= pq.margin);
                    let p = if t.count == 0 && (t.eps != 0 || t.rho != 0) { None } else { pack_node(t, c, &pq, cb) };
                    match p {
                        Some((class, r)) => {
                            w.push(i, class, r);
                            want.push(Some(i));
                            packed += 1;
                        }
                        None => {
                            w.push(i, 0, (OCCL_FULL as u128) << (3 * cb));
                            want.push(None);
                        }
                    }
                }
                let page_out = w.finish();
                bytes += page_out.bytes();
                for (i, t) in page.iter().enumerate() {
                    let (class, r) = page_out.read(i, cb);
                    if want[i].is_none() {
                        assert_eq!((class, (r >> (3 * cb)) as u32 & OCCL_MASK), (0, OCCL_FULL));
                        continue;
                    }
                    let s = unpack_node(class, r, &pq, cb);
                    let wide = AHashMap::new();
                    let code = t.count as u16;
                    let e = compact_splat(
                        [t.centre[0], t.centre[1], t.centre[2], t.eps, t.rho, t.child_page as u16, (t.place as u16 & 0xfff) | code << 12, t.cone as u16, (t.cone >> 16) as u16, t.occlusion],
                        &wide,
                        0,
                    );
                    assert_eq!((s.center, s.child_start, s.child_count, s.occlusion), (e.center, e.child_start, e.child_count, e.occlusion));
                    assert_eq!((s.eps.to_bits(), s.rho.to_bits(), s.theta.to_bits()), (e.eps.to_bits(), e.rho.to_bits(), e.theta.to_bits()), "node {t:?}");
                    if cone_present(t.cone) {
                        assert_eq!(s.cone_axis, e.cone_axis);
                    }
                    assert_eq!(s.margin, pq.margin);
                }
            }
            assert!(packed * 10 >= total * 9, "{packed} of {total} in records");
            eprintln!("centre {cb} bits: {:.2} bytes a node", bytes as f64 / total as f64);
        }
    }

    /// The conservative occlusion against the exact rule on random nodes,
    /// eyes and masks: the quantized rule never hides what the exact one
    /// keeps, and with no margin it is the exact rule.
    #[test]
    fn quantized_occlusion_is_conservative() {
        let mut seed = 0x12345678u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        let (mut hidden, mut extra) = (0, 0);
        for _ in 0..200_000 {
            // Masks mostly closed (a few open cells), so occlusion happens.
            let mut mask = [0u32; 8];
            for _ in 0..(rnd() * 6.0) as usize {
                let bit = (rnd() * 256.0) as usize % 256;
                mask[bit >> 5] |= 1 << (bit & 31);
            }
            let c = Vec3A::new(rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0);
            let eye = Vec3A::new(rnd() * 8.0 - 4.0, rnd() * 8.0 - 4.0, rnd() * 8.0 - 4.0);
            let margin = rnd() * 0.05;
            let off = Vec3A::new(rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0) * margin / 3f32.sqrt();
            let exact = occluded_dir(&mask, eye - (c + off));
            let quant = occluded_box(&mask, eye - c, margin);
            assert!(!quant || exact, "culled only by the quantized rule: c {c:?} eye {eye:?} margin {margin}");
            hidden += exact as u32;
            extra += (exact && !quant) as u32;
        }
        assert!(hidden > 1000, "{hidden} hidden");
        eprintln!("hidden {hidden}, kept by the margin {extra}");
    }

    /// thread CU: the whole car's nodes (CU_CAR_DIR: car-compact-tx-v5) at
    /// athenea's Camera, CameraFar, the close-up and random eyes: the nodes
    /// the quantized rule hides that the exact centre keeps (must be 0), CT's
    /// rule (the stored centre, no margin) for comparison, and those the
    /// margin keeps. `cargo test --release -- --ignored car_occlusion --nocapture`
    #[test]
    #[ignore]
    fn car_occlusion() {
        use crate::athc_compact::{decode_runs, CompactAsset};
        let Ok(dir) = std::env::var("CU_CAR_DIR") else { return };
        let asset = CompactAsset::from_bytes(&std::fs::read(format!("{dir}/car.cmpa")).unwrap()).unwrap();
        let occ = (asset.occlusion.clone(), asset.occlusion_box);
        // Y-up world (three) to the Z-up stage: (x, -z, y).
        let st = |p: [f32; 3]| Vec3A::new(p[0], -p[2], p[1]);
        let (cam, tgt, far) = ([4.378f32, 1.676, 5.854], [0.0f32, 0.553, 0.252], [13.4994f32, 4.0228, 17.5284]);
        let close = [0, 1, 2].map(|k| cam[k] + 0.55 * (tgt[k] - cam[k]));
        let mut eyes = vec![("cam".to_string(), st(cam)), ("far".to_string(), st(far)), ("close".to_string(), st(close))];
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        for k in 0..24 {
            let (az, el, r) = (rnd() * std::f32::consts::TAU, rnd() * 1.2 - 0.1, 2.0 + rnd() * 18.0);
            eyes.push((format!("rand{k}"), Vec3A::new(r * el.cos() * az.cos(), r * el.cos() * az.sin(), 0.5 + r * el.sin())));
        }
        // [exact, ct, cu, ct-only, cu-only, kept by the margin] an eye
        let mut counts = vec![[0u64; 6]; eyes.len()];
        let mut nodes = 0u64;
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "athc")).collect();
        files.sort();
        for f in files {
            let bytes = std::fs::read(&f).unwrap();
            let layout = parse_v3(&bytes).unwrap();
            let k4 = layout.sections.iter().position(|s| s.id == SectionId::Compact).unwrap();
            for (p, b) in layout.blocks.iter().enumerate() {
                let span = b.spans[k4];
                let (n, raw) = decode_runs(&bytes[span.offset as usize..][..span.stored as usize]).unwrap();
                let input = traversal_input(&raw, n);
                let head = layout.pages[p].compact;
                let exact: Vec<TraversalNode> = (0..n).map(|i| crate::athc_compact::traversal_node_input(&input, n, &head, p as u32, i)).collect();
                let mut page = exact.clone();
                let (pq, _) = CompactQuant { centre_bits: 9, ..QUANT_RECORD_BITS }.apply(&mut page);
                for (e, q) in exact.iter().zip(&page) {
                    nodes += 1;
                    if e.occlusion == 0 {
                        continue;
                    }
                    let mut se = LodSplat::new_f16(e.centre.map(f16::from_bits), f16::ZERO, 0, 0);
                    se.occlusion = e.occlusion;
                    let mut sq = LodSplat::new_f16(q.centre.map(f16::from_bits), f16::ZERO, 0, 0);
                    sq.occlusion = q.occlusion;
                    let mut sm = sq.clone();
                    sm.margin = pq.margin;
                    for (k, (_, eye)) in eyes.iter().enumerate() {
                        let a = occluded(&se, *eye, &occ);
                        let b = occluded(&sq, *eye, &occ);
                        let c = occluded(&sm, *eye, &occ);
                        let row = &mut counts[k];
                        row[0] += a as u64;
                        row[1] += b as u64;
                        row[2] += c as u64;
                        row[3] += (b && !a) as u64;
                        row[4] += (c && !a) as u64;
                        row[5] += (a && !c) as u64;
                    }
                }
            }
        }
        eprintln!("{nodes} nodes");
        eprintln!("eye: exact-hidden ct-hidden cu-hidden | ct-only cu-only | kept-by-margin");
        for ((name, _), r) in eyes.iter().zip(&counts) {
            eprintln!("{name}: {} {} {} | {} {} | {}", r[0], r[1], r[2], r[3], r[4], r[5]);
        }
        assert!(counts.iter().all(|r| r[4] == 0), "nodes culled only by the quantized rule");
    }

    /// thread CU: the traversal's time on the whole car (CU_CAR_DIR), every
    /// page resident, at athenea's Camera, CameraFar and the close-up (a
    /// phone's pixel, tau 3). `cargo test --release -- --ignored car_traversal --nocapture`
    #[test]
    #[ignore]
    fn car_traversal() {
        use crate::athc_compact::{decode_runs, CompactAsset};
        let Ok(dir) = std::env::var("CU_CAR_DIR") else { return };
        let asset = CompactAsset::from_bytes(&std::fs::read(format!("{dir}/car.cmpa")).unwrap()).unwrap();
        let cb: u32 = std::env::var("CU_CB").ok().and_then(|v| v.parse().ok()).unwrap_or(9);
        let mut cut = LodCut::new();
        cut.set_compact_quant(CompactQuant { centre_bits: cb, ..QUANT_RECORD_BITS });
        let slot = 3072u32;
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "athc")).collect();
        files.sort();
        let (pool, pieces) = {
            let state = &mut cut;
            let pool = state.next_id;
            state.next_id += 1;
            let splats = Rc::new(RefCell::new(LodNodes::Quant { nodes: Vec::new(), pages: Vec::new(), full: AHashMap::new(), wide: AHashMap::new(), slot, centre_bits: state.quant.packed().unwrap() }));
            state.lod_trees.insert(pool, LodTree { splats: splats.clone(), page_to_chunk: vec![], chunk_to_page: vec![], occlusion: None, slot });
            let mut pieces = vec![];
            let mut next_slot = 0u32;
            for f in &files {
                let id = state.next_id;
                state.next_id += 1;
                state.lod_trees.insert(id, LodTree { splats: splats.clone(), page_to_chunk: vec![], chunk_to_page: vec![], occlusion: Some(Rc::new((asset.occlusion.clone(), asset.occlusion_box))), slot });
                let bytes = std::fs::read(f).unwrap();
                let layout = parse_v3(&bytes).unwrap();
                let k4 = layout.sections.iter().position(|s| s.id == SectionId::Compact).unwrap();
                let mut root = 0;
                let limit: usize = std::env::var("CU_PAGES").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
                for (p, b) in layout.blocks.iter().enumerate() {
                    if p >= limit {
                        break;
                    }
                    let span = b.spans[k4];
                    let (n, raw) = decode_runs(&bytes[span.offset as usize..][..span.stored as usize]).unwrap();
                    let input = traversal_input(&raw, n);
                    let head: Vec<f32> = layout.pages[p].compact[..6].iter().map(|w| f32::from_bits(*w)).collect();
                    if p == 0 {
                        root = next_slot;
                    }
                    state.put_compact_page(id, next_slot * slot, (p as u32) << 16, n as u32, Some(&input), &head).unwrap();
                    next_slot += 1;
                }
                pieces.push((id, root));
            }
            (pool, pieces)
        };
        use std::sync::atomic::Ordering::Relaxed;
        let mb = |b: usize| b as f64 / 1048576.0;
        let landed = super::counting::NOW.load(Relaxed);
        let nodes: usize = match &*cut.lod_trees.get(&pool).unwrap().splats.borrow() {
            LodNodes::Quant { nodes, full, wide, pages, .. } => {
                eprintln!("full {} wide {} pages {} (cap {})", full.len(), wide.len(), pages.len(), full.capacity());
                nodes.iter().map(|b| b.bytes()).sum::<usize>()
            }
            _ => 0,
        };
        eprintln!("landed: {:.1} MB now ({:.1} MB of packed records), {:.1} MB peak", mb(landed), mb(nodes), mb(super::counting::PEAK.load(Relaxed)));
        super::counting::PEAK.store(landed, Relaxed);
        let st = |p: [f32; 3]| Vec3A::new(p[0], -p[2], p[1]);
        let (cam, tgt, far) = ([4.378f32, 1.676, 5.854], [0.0f32, 0.553, 0.252], [13.4994f32, 4.0228, 17.5284]);
        let close = [0, 1, 2].map(|k| cam[k] + 0.55 * (tgt[k] - cam[k]));
        let tan_y = (19.8f32).to_radians().tan() * 852.0 / 393.0;
        let pixel = 2.0 * tan_y / 852.0;
        for (name, eye) in [("cam", cam), ("far", far), ("close", close)] {
            let (o, t) = (st(eye), st(tgt));
            let fwd = (t - o).normalize();
            let right = fwd.cross(Vec3A::Z).normalize();
            let up = right.cross(fwd);
            let m: Vec<f32> = [right, up, -fwd].iter().flat_map(|v| [v.x, v.y, v.z, 0.0]).chain([o.x, o.y, o.z, 1.0]).collect();
            let n = pieces.len();
            let ids: Vec<u32> = pieces.iter().map(|p| p.0).collect();
            let roots: Vec<u32> = pieces.iter().map(|p| p.1).collect();
            let views: Vec<f32> = (0..n).flat_map(|_| m.clone()).collect();
            let ones = vec![1.0f32; n];
            for tau in [3.0f32, 2.5] {
                let mut sets = vec![];
                let _ = landed;
                for unordered in [false, true] {
                    let mut times = vec![];
                    let mut out = TraverseOut::default();
                    let mut sink = VecSink::default();
                    for _ in 0..5 {
                        let t0 = std::time::Instant::now();
                        sink = VecSink::default();
                        out = {
                            let p = TraverseInput { max_splats: 1 << 24, pixel_scale_limit: pixel, lod_ids: &ids, root_pages: &roots, view_to_objects: &views, lod_scales: &ones, behind_foveates: &vec![0.2; n], cone_foveates: &vec![0.4; n], cone_fov0s: &vec![89.3; n], cone_fovs: &vec![119.3; n], error_limit: Some(pixel * tau), back_cull_min: Some(-1.0), occlusion_cull: Some(true), neighbours: Some(true), unordered, stream: false, ..Default::default() };
                            cut.traverse(&p, &mut sink)
                        }
                        .unwrap();
                        times.push(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let cut: usize = sink.fields.iter().map(|o| o[0].len()).sum();
                    eprintln!("{name} tau {tau} unordered {unordered}: cut {cut} occluded {} culled {} | {:.1} ms (min {:.1})", out.occluded_count, out.culled_count, times[2], times[0]);
                    // The cut, with each node's parent and children, as a set.
                    let mut set: Vec<(usize, u32, u32, u32, u32, u32)> = vec![];
                    for (k, o) in sink.fields.iter().enumerate() {
                        for (j, &i) in o[0].iter().enumerate() {
                            set.push((k, i, o[1][j], o[2][j], o[3][j], o[5][j]));
                        }
                    }
                    set.sort();
                    let mut culled: Vec<u32> = sink.fields.iter().flat_map(|e| e[4].clone()).collect();
                    culled.sort();
                    sets.push((set, culled, out.occluded_count));
                }
                assert!(sets[0] == sets[1], "the stack's cut is not the heap's");
                // Streamed: the same entries (the instance aside), the same culled.
                {
                    let mut vs = VecSink::default();
                    {
                        let p = TraverseInput { max_splats: 1 << 24, pixel_scale_limit: pixel, lod_ids: &ids, root_pages: &roots, view_to_objects: &views, lod_scales: &ones, behind_foveates: &vec![0.2; n], cone_foveates: &vec![0.4; n], cone_fov0s: &vec![89.3; n], cone_fovs: &vec![119.3; n], error_limit: Some(pixel * tau), back_cull_min: Some(-1.0), occlusion_cull: Some(true), neighbours: Some(true), unordered: true, stream: true, ..Default::default() };
                        cut.traverse(&p, &mut vs)
                    }
                    .unwrap();
                    let f = &vs.fields[0];
                    let mut got: Vec<(u32, u32, u32, u32, u32)> = (0..f[0].len()).map(|j| (f[0][j], f[1][j], f[2][j], f[3][j], f[5][j])).collect();
                    got.sort();
                    let mut want: Vec<(u32, u32, u32, u32, u32)> = sets[1].0.iter().map(|e| (e.1, e.2, e.3, e.4, e.5)).collect();
                    want.sort();
                    let mut culled = f[4].clone();
                    culled.sort();
                    assert!(got == want && culled == sets[1].1, "the streamed cut differs");
                }
                // The traversal's own heap (a sink that keeps nothing).
                struct Null;
                impl CutSink for Null {
                    fn start(&mut self, _: usize, _: usize, _: usize) {}
                    fn put(&mut self, _: usize, _: usize, _: usize, _: &[u32]) {}
                }
                drop(sets);
                let before = super::counting::NOW.load(Relaxed);
                super::counting::PEAK.store(before, Relaxed);
                {
                    let p = TraverseInput { max_splats: 1 << 24, pixel_scale_limit: pixel, lod_ids: &ids, root_pages: &roots, view_to_objects: &views, lod_scales: &ones, behind_foveates: &vec![0.2; n], cone_foveates: &vec![0.4; n], cone_fov0s: &vec![89.3; n], cone_fovs: &vec![119.3; n], error_limit: Some(pixel * tau), back_cull_min: Some(-1.0), occlusion_cull: Some(true), neighbours: Some(true), unordered: true, stream: true, ..Default::default() };
                    cut.traverse(&p, &mut Null)
                }
                .unwrap();
                eprintln!("  traversal: kept {:.1} MB over the tree, peak {:.1} MB over its start", mb(super::counting::NOW.load(Relaxed) - landed), mb(super::counting::PEAK.load(Relaxed) - before));
            }
        }
    }

    /// thread CU: why nodes are kept whole (not 12-byte records), on the car.
    #[test]
    #[ignore]
    fn car_full_reasons() {
        use crate::athc_compact::decode_runs;
        let Ok(dir) = std::env::var("CU_CAR_DIR") else { return };
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "athc")).collect();
        files.sort();
        let mut r = std::collections::BTreeMap::<&str, u64>::new();
        let mut total = 0u64;
        for f in files {
            let bytes = std::fs::read(&f).unwrap();
            let layout = parse_v3(&bytes).unwrap();
            let k4 = layout.sections.iter().position(|s| s.id == SectionId::Compact).unwrap();
            for (p, b) in layout.blocks.iter().enumerate() {
                let span = b.spans[k4];
                let (n, raw) = decode_runs(&bytes[span.offset as usize..][..span.stored as usize]).unwrap();
                let input = traversal_input(&raw, n);
                let head = layout.pages[p].compact;
                let mut page: Vec<TraversalNode> = (0..n).map(|i| crate::athc_compact::traversal_node_input(&input, n, &head, p as u32, i)).collect();
                let (pq, codes) = CompactQuant { centre_bits: 9, ..QUANT_RECORD_BITS }.apply(&mut page);
                for (t, c) in page.iter().zip(&codes) {
                    total += 1;
                    let why = if t.count == 0 && (t.eps != 0 || t.rho != 0) { "leaf with error" }
                    else if pack_node(t, c, &pq, 9).is_some() { continue }
                    else if c.occl >= OCCL_FULL { "occlusion palette" }
                    else if t.size_mode { "size mode" }
                    else if t.count == 0 { if c.theta_class == 2 { "leaf -0" } else { "leaf theta code" } }
                    else if t.count != 2 { "children" }
                    else if pq.kids.binary_search(&((t.child_page & 0xffff) as u16)).is_err() { "child page palette" }
                    else if c.eps == 0 { "eps code" }
                    else if c.rho == 0 { "rho code" }
                    else { "theta/cone" };
                    *r.entry(why).or_default() += 1;
                }
            }
        }
        eprintln!("{total} nodes: {r:?}");
    }

    /// thread CU round 3: what an 8-byte record must hold, over the car.
    #[test]
    #[ignore]
    fn car_record_stats() {
        use crate::athc_compact::decode_runs;
        let Ok(dir) = std::env::var("CU_CAR_DIR") else { return };
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "athc")).collect();
        files.sort();
        let (mut leaves, mut merges, mut same, mut d1, mut d16, mut wide, mut cone_m, mut cone_l, mut occl, mut pages) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut distinct_max = 0usize;
        let mut distinct_hist = [0u64; 6];
        for f in files {
            let bytes = std::fs::read(&f).unwrap();
            let layout = parse_v3(&bytes).unwrap();
            let k4 = layout.sections.iter().position(|s| s.id == SectionId::Compact).unwrap();
            for (p, b) in layout.blocks.iter().enumerate() {
                let span = b.spans[k4];
                let (n, raw) = decode_runs(&bytes[span.offset as usize..][..span.stored as usize]).unwrap();
                let input = traversal_input(&raw, n);
                let head = layout.pages[p].compact;
                let mut set = std::collections::HashSet::new();
                pages += 1;
                for i in 0..n {
                    let t = crate::athc_compact::traversal_node_input(&input, n, &head, p as u32, i);
                    if t.occlusion != 0 { occl += 1; set.insert(t.occlusion); }
                    if t.count == 0 { leaves += 1; if cone_present(t.cone) { cone_l += 1; } continue; }
                    merges += 1;
                    if cone_present(t.cone) { cone_m += 1; }
                    if t.count != 2 { wide += 1; }
                    let d = t.child_page.wrapping_sub(p as u32) & 0xffff;
                    if d == 0 { same += 1 } else if d == 1 { d1 += 1 } else if d < 16 { d16 += 1 }
                }
                distinct_max = distinct_max.max(set.len());
                let b = match set.len() { 0..=15 => 0, 16..=63 => 1, 64..=255 => 2, 256..=1023 => 3, 1024..=4095 => 4, _ => 5 };
                distinct_hist[b] += 1;
            }
        }
        eprintln!("pages {pages} leaves {leaves} merges {merges} (wide {wide}) children same page {same} next {d1} <16 {d16}; cones merges {cone_m} leaves {cone_l}; occluded {occl}; distinct occlusion a page max {distinct_max} hist(<16,<64,<256,<1k,<4k,more) {distinct_hist:?}");
    }
}

impl LodCut {
    /// What the LoD trees hold, in bytes (thread CU round 10: the WASM
    /// heap's breakdown), as (name, value) in spark-rs `lod_memory_report`'s
    /// order: each shared node store's records, page tables and maps, and
    /// the traversal's buffers.
    pub fn memory_report(&self) -> Vec<(&'static str, f64)> {
        let mut seen: Vec<*const RefCell<LodNodes>> = Vec::new();
        let (mut records, mut index, mut tables, mut full, mut wide, mut quant_pages, mut slots_total) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let mut pages_alloc = 0usize;
        let mut maps = 0usize;
        for t in self.lod_trees.values() {
            maps += 4 * (t.page_to_chunk.capacity() + t.chunk_to_page.capacity());
            let ptr = Rc::as_ptr(&t.splats);
            if seen.contains(&ptr) {
                continue;
            }
            seen.push(ptr);
            match &*t.splats.borrow() {
                LodNodes::Full(v) => records += v.capacity() * std::mem::size_of::<LodSplat>(),
                LodNodes::Compact { nodes, wide: w, margins, .. } => {
                    records += nodes.capacity() * std::mem::size_of::<CompactLodNode>();
                    wide += w.capacity() * 8;
                    tables += margins.capacity() * 4;
                }
                LodNodes::Quant { nodes, pages, full: f, wide: w, slot, .. } => {
                    slots_total += nodes.len() * *slot as usize;
                    pages_alloc += nodes.capacity() * std::mem::size_of::<PackedPage>()
                        + pages.capacity() * std::mem::size_of::<PageQuant>();
                    for n in nodes {
                        if !n.bytes.is_empty() {
                            quant_pages += 1;
                        }
                        records += n.bytes.len();
                        index += 4 * (n.lo.len() + n.hi.len() + n.pre.len());
                    }
                    for p in pages {
                        tables += 2 * (p.dec.capacity() + p.palette.capacity() + p.kids.capacity());
                    }
                    full += f.capacity() * (4 + std::mem::size_of::<CompactLodNode>());
                    wide += w.capacity() * 8;
                }
            }
        }
        let occl: usize = {
            let mut s: Vec<*const (Vec<u32>, [f32; 6])> = Vec::new();
            let mut b = 0;
            for t in self.lod_trees.values() {
                if let Some(oc) = &t.occlusion {
                    let p = Rc::as_ptr(oc);
                    if !s.contains(&p) {
                        s.push(p);
                        b += 4 * oc.0.capacity();
                    }
                }
            }
            b
        };
        vec![
            ("trees", self.lod_trees.len() as f64),
            ("stores", seen.len() as f64),
            ("residentPages", quant_pages as f64),
            ("slotsNodes", slots_total as f64),
            ("records", records as f64),
            ("recordIndex", index as f64),
            ("pageTables", tables as f64),
            ("pageStructs", pages_alloc as f64),
            ("fullMap", full as f64),
            ("wideMap", wide as f64),
            ("chunkMaps", maps as f64),
            ("occlusion", occl as f64),
            ("frontier", ((self.frontier.heap.capacity() + self.frontier.stack.capacity()) * 16) as f64),
            ("output", (self.output.capacity() * 12) as f64),
            ("culled", (self.culled.capacity() * 8) as f64),
            ("touched", (self.touched.capacity() * 8 + self.touched_set.capacity() * 8) as f64),
            ("buffer", (self.buffer.capacity() * 4) as f64),
        ]
    }
}

