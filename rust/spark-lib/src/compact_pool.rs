//! The compact paged path's CPU side in plain Rust (thread DG): what
//! src/webgpu/athenea/compactPages.ts does around the traversal, ported so a
//! native player (Argonaut, openFXplayer) builds the same GPU buffer and the
//! same cut without the browser.
//!
//! - `CompactPieceFile`: an .athc paged piece's layout from its prefix (the
//!   page table, its CMPC section, the compact tables resolved against the
//!   asset's `.cmpa`), and a page's raw CMPC section from its stored bytes
//!   (gunzipped, or a CMPC v4 runs container decoded).
//! - `PoolTables`: CompactPagePool's tables blob (the bases once, each
//!   piece's shadow dictionary and materials, once when shared) and its
//!   slot layout (`compactSlotLayout`).
//! - `PoolTables::write_slot`: a page's slot as `CompactPagePool.writePage`
//!   writes it (the 16-word head, words 9-11 filled, then the 15 GPU planes
//!   at 16-word boundaries).
//! - `CompactPagedCut`: one pool LoD tree, a shared tree a piece
//!   (`lod_cut::LodCut`), pages landing and leaving by slot, and the
//!   traversal `CompactBandStreamer.update` runs: the draw list
//!   (slot * slot_nodes + place, by piece) and the pages it wanted.
//!
//! The bytes and the cut are checked against the TypeScript in
//! spark-lib/tests/compact_pool.rs (its golden written by
//! test/unit/compactPoolGolden.test.ts).

use anyhow::{anyhow, bail, Result};

use crate::athc_compact::{
    decode_runs, plane_offset, traversal_input, CompactAsset, CompactTables, GPU_PLANES, HEAD_WORDS, NODE_BYTES, NODE_BYTES_SKINNED, NODE_BYTES_V2,
    PLANE_WIDTHS, P_CHILD_PAGE, P_KIDS, P_SKIN, SKIN_PLANE_BYTES, TABLE_ASSET_BASIS, TABLE_ASSET_CODEBOOK, TABLE_ASSET_MATERIALS,
};
use crate::athc_pages::PageRow;
use crate::athc_v3::{gunzip, parse_v3, tables_bytes, v3_constants, SectionId, V3Layout, COMPRESSION_GZIP, ENCODING_COMPACT_RUNS};
use crate::lod_cut::{CompactQuant, LodCut, TraverseInput, VecSink};

/// Words a slot's head (compact.slang kCompactChunkWords, rounded to 16).
pub const SLOT_HEAD_WORDS: usize = 16;
/// Clusters a pool's bases may hold together (compact.slang kCompactBins).
pub const MAX_POOL_CLUSTERS: u32 = 2048;
/// The slot size the browser uses.
pub const DEFAULT_SLOT_NODES: u32 = 3072;

/// Bytes of a file's prefix (header, sections, block index and tables:
/// everything `CompactPieceFile::open` reads) from its first 256 bytes.
pub fn prefix_bytes(first: &[u8]) -> Result<u64> {
    tables_bytes(first)
}

/// A paged .athc piece with a compact tier, from its prefix.
#[derive(Clone, Debug)]
pub struct CompactPieceFile {
    pub layout: V3Layout,
    /// The tables as stored in the piece (their asset flags as written).
    pub own: CompactTables,
    /// The tables resolved against the asset (`CompactTables::resolve`;
    /// `own.asset_flags` says which arrays are the asset's).
    pub tables: CompactTables,
    /// The asset table's id when an array is the asset's (the pool keeps it once).
    pub asset_id: Option<u64>,
    /// CMPC's index in the section table.
    pub section: usize,
    pub compressed: bool,
    /// CMPC v4: each page a runs container.
    pub runs: bool,
    /// The header's constants (CNST at byte 208, thread DF): the cloud's
    /// refractive index as stored, None without them. The site's player
    /// (scene.js compactIorOf) takes a finite index > 0 and none else.
    pub ior: Option<f32>,
}

impl CompactPieceFile {
    /// From the file's prefix (`prefix_bytes` of it, or the whole file) and
    /// the asset table, when the piece names one.
    pub fn open(prefix: &[u8], asset: Option<&CompactAsset>) -> Result<Self> {
        let layout = parse_v3(prefix)?;
        let [at, bytes] = layout.compact_table;
        if at == 0 {
            bail!("no compact tier");
        }
        let blob = prefix.get(at as usize..(at + bytes) as usize).ok_or_else(|| anyhow!("compact tables past the prefix"))?;
        let own = CompactTables::from_bytes(blob)?;
        let tables = own.resolve(asset)?;
        let section = layout.sections.iter().position(|s| s.id == SectionId::Compact).ok_or_else(|| anyhow!("no CMPC section"))?;
        let s = &layout.sections[section];
        let shares = own.asset_flags & (TABLE_ASSET_BASIS | TABLE_ASSET_CODEBOOK | TABLE_ASSET_MATERIALS) != 0;
        Ok(Self {
            ior: v3_constants(prefix).map(|c| c.ior),
            compressed: s.compression == COMPRESSION_GZIP,
            runs: s.encoding == ENCODING_COMPACT_RUNS,
            asset_id: shares.then_some(own.asset_id),
            layout,
            own,
            tables,
            section,
        })
    }

    pub fn pages(&self) -> usize {
        self.layout.pages.len()
    }

    pub fn row(&self, page: usize) -> &PageRow {
        &self.layout.pages[page]
    }

    /// The page's compact head (its quantization box, HEAD_WORDS words).
    pub fn head(&self, page: usize) -> [u32; HEAD_WORDS] {
        self.layout.pages[page].compact
    }

    /// Its box (lo xyz, hi xyz): the head's first 6 words as f32.
    pub fn page_box(&self, page: usize) -> [f32; 6] {
        let h = self.head(page);
        [0, 1, 2, 3, 4, 5].map(|k| f32::from_bits(h[k]))
    }

    /// The page's CMPC span in the file: (offset, stored bytes).
    pub fn page_span(&self, page: usize) -> (u64, u32) {
        let s = self.layout.blocks[page].spans[self.section];
        (s.offset, s.stored)
    }

    /// A page's raw CMPC section (NODE_BYTES a node, by plane) from its
    /// stored bytes: gunzipped, or (CMPC v4) the runs container decoded.
    pub fn page_raw(&self, page: usize, stored: &[u8]) -> Result<Vec<u8>> {
        let n = self.row(page).count as usize;
        let raw = if self.runs {
            let (m, raw) = decode_runs(stored)?;
            if m != n {
                bail!("page {page}: a container of {m} nodes, the row says {n}");
            }
            raw
        } else if self.compressed {
            gunzip(stored)?
        } else {
            stored.to_vec()
        };
        Ok(raw)
    }

    /// The pages a page's nodes have children in, other than itself
    /// (compactChildPages: the pager's dependencies), from its raw section.
    pub fn child_pages(raw: &[u8], n: usize, page: u32) -> Vec<u32> {
        let page_at = plane_offset(P_CHILD_PAGE, n);
        let kids_at = plane_offset(P_KIDS, n);
        let mut out: Vec<u32> = Vec::new();
        for i in 0..n {
            let count = (raw[kids_at + n + i] >> 4) as u32 | (raw[kids_at + 2 * n + i] as u32) << 4;
            if count == 0 {
                continue;
            }
            let c = (page + (raw[page_at + i] as u32 | (raw[page_at + n + i] as u32) << 8)) & 0xffff;
            if c != page && !out.contains(&c) {
                out.push(c);
            }
        }
        out
    }
}

/// Where each GPU plane sits in a slot (words from the slot's start), and
/// the slot's words (compactSlotLayout).
#[derive(Clone, Debug, PartialEq)]
pub struct SlotLayout {
    pub slot_nodes: u32,
    /// GPU planes 0..15 (posX posY posZ albedo opacity scale rotation normal
    /// curvature material cluster weights weights1 weights2 shadow).
    pub planes: [u32; GPU_PLANES],
    /// A skinned pool's skin plane, after them.
    pub skin: Option<u32>,
    pub slot_words: u32,
}

impl SlotLayout {
    pub fn new(slot_nodes: u32, skinned: bool) -> Self {
        // compactSlotLayout's arithmetic, in doubles (a width times nodes / 4
        // may not be whole).
        let up = |at: u32, bytes: f64| ((at as f64 + bytes / 4.0) / 16.0).ceil() as u32 * 16;
        let mut planes = [0u32; GPU_PLANES];
        let mut at = SLOT_HEAD_WORDS as u32;
        for k in 0..GPU_PLANES {
            planes[k] = at;
            at = up(at, PLANE_WIDTHS[k] as f64 * slot_nodes as f64);
        }
        let skin = skinned.then(|| {
            let s = at;
            at = up(at, SKIN_PLANE_BYTES as f64 * slot_nodes as f64);
            s
        });
        Self { slot_nodes, planes, skin, slot_words: at }
    }
}

/// A piece's place in the pool's tables (words): its shadow dictionary, its
/// materials and its basis's first cluster.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieceBase {
    pub codebook: u32,
    pub materials: u32,
    pub cluster_base: u32,
}

impl PieceBase {
    /// A page head's word 10 (headWord10): the materials and, in the top 8
    /// bits, the basis's first cluster / 256.
    pub fn head_word10(&self) -> Result<u32> {
        if self.materials >= 1 << 24 {
            bail!("compact: materials past 2^24 words");
        }
        Ok(self.materials | (self.cluster_base / 256) << 24)
    }
}

/// CompactPagePool's tables and layout (the GPU buffer: `words` then
/// `slots` slots of `layout.slot_words` from `slots_base`).
#[derive(Clone, Debug)]
pub struct PoolTables {
    /// The tables as written at word 0 of the buffer (the slots start at
    /// `table_words`, its 16-word round-up; the words between are 0).
    pub words: Vec<u32>,
    pub table_words: u32,
    pub pieces: Vec<PieceBase>,
    /// The bases' table (words).
    pub basis: u32,
    /// The bases' clusters together, and how many distinct bases.
    pub clusters: u32,
    pub bases: u32,
    pub layout: SlotLayout,
    pub slots_base: u32,
    /// The shader's layout facts (CompactLayout): distinct materials (4
    /// words each) and dictionary entries (8 words each) over the pieces,
    /// and the codes every piece shares.
    pub materials: u32,
    pub codebook_entries: u32,
    pub linear: bool,
    pub curvature: bool,
    pub normal_bits: u32,
    pub weight_bits: u32,
    pub zonal: Option<[f32; 3]>,
    pub skinned: bool,
}

/// What a pushed array is (CompactPagePool's `placed` map keys arrays by
/// identity: the asset's arrays are the same objects for every piece, a
/// piece's own are its own).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    Bases,
    Codebook(Owner),
    Materials(Owner),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    Asset(u64),
    Piece(usize),
}

impl PoolTables {
    /// The pool's tables for `pieces` (in the pool's order).
    pub fn new(pieces: &[&CompactPieceFile], slot_nodes: u32) -> Result<Self> {
        let first = pieces.first().ok_or_else(|| anyhow!("CompactPagePool: no piece"))?;
        let f = &first.tables;
        for p in pieces {
            let t = &p.tables;
            if t.normal_bits != f.normal_bits || t.weight_bits != f.weight_bits || t.linear != f.linear || t.skinned != f.skinned || t.zonal != f.zonal {
                bail!("CompactPagePool: the pieces' codes differ");
            }
        }
        // compactBases: each distinct basis once, in the pieces' order.
        let mut distinct: Vec<(usize, u32, u32)> = Vec::new(); // (piece holding it, clusters, base)
        let mut clusters = 0u32;
        let mut cluster_base = Vec::with_capacity(pieces.len());
        for (k, p) in pieces.iter().enumerate() {
            let t = &p.tables;
            let found = distinct.iter().find(|(j, c, _)| *c == t.clusters && pieces[*j].tables.basis == t.basis);
            let base = match found {
                Some(&(_, _, b)) => b,
                None => {
                    distinct.push((k, t.clusters, clusters));
                    let b = clusters;
                    clusters += t.clusters;
                    b
                }
            };
            cluster_base.push(base);
        }
        if distinct.len() > 1 {
            if distinct.iter().any(|d| d.1 % 256 != 0) {
                bail!("compact bases: several, each of a multiple of 256 clusters");
            }
            if clusters > MAX_POOL_CLUSTERS {
                bail!("compact bases: {clusters} clusters ({MAX_POOL_CLUSTERS} at most)");
            }
        }
        let mut words: Vec<u32> = Vec::new();
        let mut placed: Vec<(Origin, u32)> = Vec::new();
        let mut push = |words: &mut Vec<u32>, origin: Origin, w: &[u32]| -> u32 {
            if let Some(&(_, at)) = placed.iter().find(|(o, _)| *o == origin) {
                return at;
            }
            let at = words.len().div_ceil(16) * 16;
            words.resize(at, 0);
            words.extend_from_slice(w);
            placed.push((origin, at as u32));
            at as u32
        };
        let table: Vec<u32> = distinct.iter().flat_map(|d| pieces[d.0].tables.basis.iter().copied()).collect();
        let basis = push(&mut words, Origin::Bases, &table);
        let owner = |k: usize, flag: u32| match pieces[k].asset_id {
            Some(id) if pieces[k].own.asset_flags & flag != 0 => Owner::Asset(id),
            _ => Owner::Piece(k),
        };
        let mut bases = Vec::with_capacity(pieces.len());
        let mut materials_seen: Vec<Owner> = Vec::new();
        let mut codebooks_seen: Vec<Owner> = Vec::new();
        let (mut materials, mut codebook_entries) = (0u32, 0u32);
        for (k, p) in pieces.iter().enumerate() {
            let (oc, om) = (owner(k, TABLE_ASSET_CODEBOOK), owner(k, TABLE_ASSET_MATERIALS));
            let codebook = push(&mut words, Origin::Codebook(oc), &p.tables.codebook);
            let mats = push(&mut words, Origin::Materials(om), &p.tables.materials);
            bases.push(PieceBase { codebook, materials: mats, cluster_base: cluster_base[k] });
            if !materials_seen.contains(&om) {
                materials_seen.push(om);
                materials += (p.tables.materials.len() / 4) as u32;
            }
            if !codebooks_seen.contains(&oc) {
                codebooks_seen.push(oc);
                codebook_entries += (p.tables.codebook.len() / 8) as u32;
            }
        }
        // The blob as CompactPagePool writes it (unpadded); the slots start
        // at its 16-word round-up, the words between are the buffer's zeros.
        let table_words = words.len().div_ceil(16) * 16;
        let layout = SlotLayout::new(slot_nodes, f.skinned);
        Ok(Self {
            words,
            table_words: table_words as u32,
            pieces: bases,
            basis,
            clusters,
            bases: distinct.len() as u32,
            layout,
            slots_base: table_words as u32,
            materials,
            codebook_entries,
            linear: f.linear,
            curvature: pieces.iter().all(|p| p.tables.curvature),
            normal_bits: f.normal_bits,
            weight_bits: f.weight_bits,
            zonal: f.zonal,
            skinned: f.skinned,
        })
    }

    /// Bytes of a slot.
    pub fn slot_bytes(&self) -> usize {
        self.layout.slot_words as usize * 4
    }

    /// The pool buffer's word offset of `slot`.
    pub fn slot_word(&self, slot: u32) -> u64 {
        self.slots_base as u64 + slot as u64 * self.layout.slot_words as u64
    }

    /// Page `page` (`n` nodes, its raw CMPC section, its head) of piece
    /// `piece` into `out` (a slot's bytes, `slot_bytes()` long), as
    /// CompactPagePool.writePage: zeros, the head's 12 words with word 9 the
    /// piece's dictionary, 10 its materials and basis (head_word10), 11 the
    /// faint dither's seed ((piece << 26) + page * 4096), then the GPU planes.
    pub fn write_slot(&self, out: &mut [u8], piece: usize, page: u32, n: usize, raw: &[u8], head: &[u32]) -> Result<()> {
        if n > self.layout.slot_nodes as usize {
            bail!("CompactPagePool: a page of {n} in slots of {}", self.layout.slot_nodes);
        }
        if out.len() != self.slot_bytes() {
            bail!("CompactPagePool: a slot of {} bytes, not {}", out.len(), self.slot_bytes());
        }
        let ok = if self.skinned { raw.len() == n * NODE_BYTES_SKINNED } else { raw.len() == n * NODE_BYTES || raw.len() == n * NODE_BYTES_V2 };
        if !ok {
            bail!("CompactPagePool: {} bytes for {n} nodes", raw.len());
        }
        let b = self.pieces.get(piece).ok_or_else(|| anyhow!("CompactPagePool: no piece {piece}"))?;
        out.fill(0);
        let mut w = [0u32; HEAD_WORDS];
        for k in 0..HEAD_WORDS {
            w[k] = head.get(k).copied().unwrap_or(0);
        }
        w[9] = b.codebook;
        w[10] = b.head_word10()?;
        w[11] = ((piece as u32) << 26).wrapping_add(page.wrapping_mul(4096));
        for (k, v) in w.iter().enumerate() {
            out[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        for k in 0..GPU_PLANES {
            let from = plane_offset(k, n);
            let len = PLANE_WIDTHS[k] as usize * n;
            let at = self.layout.planes[k] as usize * 4;
            out[at..at + len].copy_from_slice(&raw[from..from + len]);
        }
        if let Some(skin) = self.layout.skin {
            let from = plane_offset(P_SKIN, n);
            let len = SKIN_PLANE_BYTES * n;
            let at = skin as usize * 4;
            out[at..at + len].copy_from_slice(&raw[from..from + len]);
        }
        Ok(())
    }
}

/// The foveation of a view (CompactBandStreamer.foveationFor): cones in
/// degrees, weights. None: no foveation (1 everywhere).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foveation {
    pub cone_fov0: f64,
    pub cone_fov: f64,
    pub cone_foveate: f64,
    pub behind_foveate: f64,
}

impl Foveation {
    /// The browser's default for a camera of vertical field `fov_y_deg` and
    /// `aspect`: full detail in the diagonal field + 8 degrees, 0.4 at 30
    /// more, 0.2 behind.
    pub fn default_for(fov_y_deg: f64, aspect: f64) -> Self {
        let tan_y = (fov_y_deg * std::f64::consts::PI / 360.0).tan();
        let diag = 2.0 * (tan_y * (1.0 + aspect * aspect).sqrt()).atan() * 180.0 / std::f64::consts::PI;
        let cone_fov0 = (diag + 8.0).min(179.0);
        Self { cone_fov0, cone_fov: (cone_fov0 + 30.0).min(180.0), cone_foveate: 0.4, behind_foveate: 0.2 }
    }
}

/// A view's frustum for the traversal (CompactBandStreamer.frustumFor): the
/// half-field tangents widened by `margin` of the half angle (at least
/// `min_deg`), and the coarsest tau a node outside is cut at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewFrustum {
    pub tan_x: f64,
    pub tan_y: f64,
    pub out_tau: f64,
}

impl ViewFrustum {
    /// The browser's: margin 0.25, min 0.5 degrees, out tau 8 by default.
    pub fn for_camera(fov_y_deg: f64, aspect: f64, margin: f64, min_deg: f64, out_tau: f64) -> Self {
        let half_y = fov_y_deg * std::f64::consts::PI / 360.0;
        let half_x = (half_y.tan() * aspect).atan();
        let lim = 89.0 * std::f64::consts::PI / 180.0;
        let min_rad = min_deg * std::f64::consts::PI / 180.0;
        let widen = |h: f64| (h + (margin * h).max(min_rad)).min(lim).tan();
        Self { tan_x: widen(half_x), tan_y: widen(half_y), out_tau }
    }
}

/// One traversal of the pool (CompactBandStreamer.update's step 2), in
/// doubles as the browser computes them (cast to f32 where it hands them
/// to the WASM, so the cut is the browser's bit for bit).
#[derive(Clone, Copy, Debug)]
pub struct CompactView {
    /// The camera's matrixWorld in the trees' space (column major).
    pub view_to_object: [f64; 16],
    /// A pixel's angle: 2 tan(fovY / 2) / height (the size cut's limit).
    pub pixel: f64,
    /// The error cut, pixels (error limit = pixel * tau).
    pub tau: f64,
    pub foveation: Option<Foveation>,
    pub frustum: Option<ViewFrustum>,
    /// athenea's occlusion masks (the browser's default: false).
    pub occlusion: bool,
    /// The back-face cull of closed parts (default: true).
    pub back_cull: bool,
}

/// What a traversal gives: the draw list (slot * slot_nodes + place, by
/// piece in the pool's order), the (piece, page) pairs it refined into
/// (the pager's wanted pages; page 0 of each drawn piece first), counts.
#[derive(Clone, Debug, Default)]
pub struct CompactCut {
    pub draw: Vec<u32>,
    pub wanted: Vec<(u32, u32)>,
    pub culled: u32,
    pub occluded: u32,
    pub leaves: u32,
}

/// The pool's LoD trees: one pool tree, a shared tree a piece, pages by
/// slot (CompactBandStreamer.init and update).
pub struct CompactPagedCut {
    cut: LodCut,
    pool_id: u32,
    piece_ids: Vec<u32>,
    slot_nodes: u32,
    slots: u32,
    /// Each piece's page 0's slot, when resident.
    roots: Vec<Option<u32>>,
    skinned: bool,
    /// The pieces walked on up to this many threads (the same cut; 1: one
    /// walk, the browser's).
    threads: usize,
}

impl CompactPagedCut {
    /// `pieces` trees over `slots` slots of `slot_nodes`; `quant` the
    /// traversal records' quantization (the browser's `quant` option; None:
    /// exact); `occlusion` the asset's codebook and box (CompactAsset's,
    /// when it has one); `skinned`: no bind-pose culls (an animated asset).
    pub fn new(pieces: usize, slots: u32, slot_nodes: u32, quant: Option<CompactQuant>, occlusion: Option<(&[u32], [f32; 6])>, skinned: bool) -> Result<Self> {
        let mut cut = LodCut::new();
        if let Some(q) = quant {
            cut.set_compact_quant(q);
        }
        let pool_id = cut.new_tree(slots * slot_nodes, Some(slot_nodes), true);
        let mut piece_ids = Vec::with_capacity(pieces);
        for _ in 0..pieces {
            let id = cut.new_shared_tree(pool_id).map_err(|e| anyhow!(e))?;
            if let Some((codebook, bounds)) = occlusion.filter(|o| !o.0.is_empty()) {
                cut.set_occlusion_codebook(id, codebook.to_vec(), bounds).map_err(|e| anyhow!(e))?;
            }
            piece_ids.push(id);
        }
        Ok(Self { cut, pool_id, piece_ids, slot_nodes, slots, roots: vec![None; pieces], skinned, threads: 1 })
    }

    /// The traversal's threads (0: the machine's parallelism; 1: one walk).
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { threads };
    }

    /// The core (for its memory report, or calls of its own).
    pub fn lod_cut(&mut self) -> &mut LodCut {
        &mut self.cut
    }

    pub fn pool_tree(&self) -> u32 {
        self.pool_id
    }

    /// Page `page` of `piece` (`n` nodes) landed in `slot`: its traversal
    /// input (athc_compact::traversal_input of its raw section) and box.
    pub fn land(&mut self, piece: usize, page: u32, slot: u32, n: u32, input: &[u8], page_box: &[f32; 6]) -> Result<()> {
        if slot >= self.slots {
            bail!("slot {slot} of {}", self.slots);
        }
        let id = *self.piece_ids.get(piece).ok_or_else(|| anyhow!("no piece {piece}"))?;
        self.cut.put_compact_page(id, slot * self.slot_nodes, page << 16, n, Some(input), page_box).map_err(|e| anyhow!(e))?;
        if page == 0 {
            self.roots[piece] = Some(slot);
        }
        Ok(())
    }

    /// `land` from the raw CMPC section.
    pub fn land_raw(&mut self, piece: usize, page: u32, slot: u32, n: u32, raw: &[u8], page_box: &[f32; 6]) -> Result<()> {
        let input = traversal_input(raw, n as usize);
        self.land(piece, page, slot, n, &input, page_box)
    }

    /// Page `page` of `piece` left `slot`.
    pub fn evict(&mut self, piece: usize, page: u32, slot: u32) -> Result<()> {
        let id = *self.piece_ids.get(piece).ok_or_else(|| anyhow!("no piece {piece}"))?;
        self.cut.put_compact_page(id, slot * self.slot_nodes, page << 16, 0, None, &[0.0; 6]).map_err(|e| anyhow!(e))?;
        if page == 0 && self.roots[piece] == Some(slot) {
            self.roots[piece] = None;
        }
        Ok(())
    }

    /// The traversal over the resident pages, as the browser runs it: the
    /// size limit a pixel, the error limit pixel * tau, lod scale 1, any
    /// order (the budget, every slot, never binds), back cull -1 (any node
    /// facing away, pruned with its subtree), the frustum's outside weight
    /// min(1, tau / out_tau); a skinned pool culls nothing by its bind pose.
    pub fn traverse(&mut self, v: &CompactView) -> Result<CompactCut> {
        let mut lod_ids = Vec::new();
        let mut roots = Vec::new();
        for (k, r) in self.roots.iter().enumerate() {
            if let Some(slot) = r {
                lod_ids.push(self.piece_ids[k]);
                roots.push(*slot);
            }
        }
        let n = lod_ids.len();
        let mut out = CompactCut::default();
        if n == 0 {
            return Ok(out);
        }
        let (frustum, back_cull, occlusion) = if self.skinned { (None, false, false) } else { (v.frustum, v.back_cull, v.occlusion) };
        let views: Vec<f32> = (0..n).flat_map(|_| v.view_to_object.map(|x| x as f32)).collect();
        let rep = |x: f64| vec![x as f32; n];
        let (behind, cone0, cone, conef) = match v.foveation {
            Some(f) => (rep(f.behind_foveate), rep(f.cone_fov0), rep(f.cone_fov), rep(f.cone_foveate)),
            None => (rep(1.0), rep(0.0), rep(0.0), rep(1.0)),
        };
        // The browser's numbers are doubles cast to f32 at the WASM call.
        let fr: Vec<f32> = match frustum {
            Some(f) => (0..n).flat_map(|_| [f.tan_x as f32, f.tan_y as f32, (v.tau / f.out_tau).min(1.0) as f32]).collect(),
            None => Vec::new(),
        };
        let p = TraverseInput {
            max_splats: self.slots * self.slot_nodes,
            pixel_scale_limit: v.pixel as f32,
            lod_ids: &lod_ids,
            root_pages: &roots,
            view_to_objects: &views,
            lod_scales: &rep(1.0),
            behind_foveates: &behind,
            cone_foveates: &conef,
            cone_fov0s: &cone0,
            cone_fovs: &cone,
            frustums: &fr,
            error_limit: Some((v.pixel * v.tau) as f32),
            back_cull_min: back_cull.then_some(-1.0),
            occlusion_cull: Some(occlusion),
            neighbours: Some(false),
            unordered: true,
            stream: false,
            threads: self.threads,
            ..Default::default()
        };
        let mut sink = VecSink::default();
        let t = self.cut.traverse(&p, &mut sink).map_err(|e| anyhow!(e))?;
        for f in &sink.fields {
            out.draw.extend_from_slice(&f[0]);
        }
        for &(id, chunk) in &t.touched {
            if let Some(k) = self.piece_ids.iter().position(|&x| x == id) {
                out.wanted.push((k as u32, chunk));
            }
        }
        out.culled = t.culled_count;
        out.occluded = t.occluded_count;
        out.leaves = t.leaf_count;
        Ok(out)
    }
}
