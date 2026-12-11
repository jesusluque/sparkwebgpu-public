//! `.athc` version 3: a v2 cloud rearranged by sections, so that what a tier
//! needs of a block (a level or a chunk) is one prefix of it, read with one
//! HTTP Range request (athenea's proposal 083). docs/docs/athc-v3.md is the
//! design; this is its reader and writer, and the v2 <-> v3 converter.
//!
//! Version 3 changes where the bytes are, not what they are: every section
//! here is encoding 0, the v2 words as they are, so v2 -> v3 -> v2 gives the
//! same file byte for byte. Quantized encodings (083's 20-byte S0) and
//! per-section gzip are the format's room to grow: gzip is implemented
//! (`compression` 1, what a browser's DecompressionStream reads), and so are
//! lossless byte-plane encodings (1, 2) and one lossy encoding of the
//! transfer sections, clustered PCA (3, `athc_cpca`, written on request).

use anyhow::{anyhow, bail, Result};
use miniz_oxide::deflate::compress_to_vec;
use serde::{Serialize, Serializer};
use miniz_oxide::inflate::decompress_to_vec;

use crate::athc::{
    aligned, AthcBlock, AthcFile, AthcHeader, ExtraHeader, FLAG_EMISSION, FLAG_MATERIAL, FLAG_NORMALS, FLAG_TRANSFER,
    PAGE,
};

pub const ATH3_MAGIC: u32 = u32::from_le_bytes(*b"ATH3");
pub const V3_VERSION: u32 = 3;
pub const V3_HEADER_BYTES: usize = 160;
/// A compact file's constants (thread DF), 16 bytes at header byte 208 when
/// the section table starts at 224 or later: "CNST", the cloud's refractive
/// index (f32, 0: none), 2 x 0. Older readers find the section table where
/// the header says and skip them.
pub const CONSTANTS_MAGIC: u32 = u32::from_le_bytes(*b"CNST");
pub const CONSTANTS_AT: usize = V3_HEADER_BYTES + 48;

/// A v3 file's constants (`CONSTANTS_MAGIC`), from its first bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3Constants {
    pub ior: f32,
}

/// The constants of a v3 file (`bytes`: at least its header), or None.
pub fn v3_constants(bytes: &[u8]) -> Option<V3Constants> {
    if u32_at(bytes, 0).ok()? != ATH3_MAGIC || (u64_at(bytes, 112).ok()? as usize) < CONSTANTS_AT + 16 {
        return None;
    }
    if u32_at(bytes, CONSTANTS_AT).ok()? != CONSTANTS_MAGIC {
        return None;
    }
    Some(V3Constants { ior: f32::from_bits(u32_at(bytes, CONSTANTS_AT + 4).ok()?) })
}
pub const SECTION_ENTRY_BYTES: usize = 32;
pub const BLOCK_ENTRY_HEAD: usize = 32;
pub const BLOCK_ENTRY_PER_SECTION: usize = 16;
/// A block's kind in the block index: a level's groups, a chunk of splats,
/// or a paged tree's page (`athc_pages`).
pub const BLOCK_LEVEL: u32 = 0;
pub const BLOCK_CHUNK: u32 = 1;
pub const BLOCK_PAGE: u32 = 2;

pub const COMPRESSION_NONE: u32 = 0;
pub const COMPRESSION_GZIP: u32 = 1;
pub const ENCODING_V2_WORDS: u32 = 0;
/// The section's bytes as byte planes: each of its arrays (`section_arrays`)
/// is a matrix of n rows of 4 x words bytes, stored transposed (byte 0 of
/// every element, then byte 1, ...), so the high bytes of each f16 / f32
/// column, which barely change from a splat to the next, sit together for
/// gzip. Lossless; undone after the gunzip (`decode_section`).
pub const ENCODING_BYTE_PLANES: u32 = 1;
/// Byte planes of the 16-bit lanes' differences: each u16 lane of each
/// array's row is replaced by its difference (wrapping) from the previous
/// element's, then split as `ENCODING_BYTE_PLANES`. Lossless.
pub const ENCODING_DELTA_PLANES: u32 = 2;
/// Clustered PCA of a transfer section (`athc_cpca`): lossy, the transfer
/// sections only, written on request (`write_v3_cpca`, athc-convert --cpca).
pub use crate::athc_cpca::ENCODING_CPCA;
/// The lossless encodings are 0 ..= this.
pub const MAX_LOSSLESS_ENCODING: u32 = ENCODING_DELTA_PLANES;
pub const MAX_ENCODING: u32 = ENCODING_CPCA;
/// The compact tier's own encoding (CMPC v4, thread CT): each page a
/// container (`athc_compact::encode_runs`), the traversal's planes gzipped
/// and the GPU's in deflate runs; stored as it is (the section uncompressed).
pub const ENCODING_COMPACT_RUNS: u32 = 16;

/// Sections, in the order they sit in every block (tier order). Within the
/// relight tier the shadow bits come first and the transfer in the order of
/// its layouts (transfer_layout.slang), so every reduced form a reader may
/// want (`Want`) is one contiguous run: shadow and the direct half, then
/// the indirect half, then the reflected field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectionId {
    /// positions (f32 x4), shape (u32 x4), tail (u32): 36 bytes.
    Core,
    /// The rest harmonics, `shWords` words.
    Sh,
    /// sparkwebGPU's LoD sizes by error (`athc_lod_error`), one f32 an
    /// element (0 in a chunk: a splat keeps its geometric size). What the
    /// traversal reads, so tier 1, right after the harmonics.
    LodSize,
    /// sparkwebGPU's LoD error cut (`athc_lod_cut`): two words an element,
    /// f16 eps | f16 rho, f16 theta | 8+8-bit octahedral cone axis (0 in a
    /// chunk). Read by the traversal, so tier 1.
    LodError,
    /// athenea's occlusion masks (`decimate --occlusion-mask`): an
    /// element's codebook entry + 1 (0: none), one word (a byte of it used
    /// with 256 entries). Read by the traversal, so tier 1.
    Occlusion,
    /// A merged node's second opacity (FLAG_LOD_MASS): its mass ratio held
    /// at 0.99, f32, beside the stored one (the producer's coverage); 0 in a
    /// chunk. Read where the splats are, so tier 1.
    LodMass,
    /// A paged tree's children (`athc_pages`, FLAG_PAGED): two words an
    /// element, the page its children are in, the first one's place in it
    /// (low 16 bits) and their count (high 16). Read by the traversal, so
    /// tier 1.
    Tree,
    /// sparkwebGPU's skin (`athc_skin`): influences then weight gradients,
    /// what a skeleton needs to carry the splats -- geometry, so tier 1.
    Skin,
    /// normals, emission, pbr, lobes: those the flags say, in that order.
    Material,
    /// The open-direction bits.
    Shadow,
    /// sparkwebGPU's curvature (athenea's shape operator, three f16 in two
    /// words): read with the relight streams, so it sits right after the
    /// shadow bits.
    Curvature,
    /// The transfer's first ceil(direct / 2) words.
    TransferDirect,
    /// The transfer's words through the indirect half (2 * direct words).
    TransferIndirect,
    /// The rest: the reflected field.
    TransferField,
    /// The compact relit path's planes of a paged tree's page
    /// (`athc_compact`, thread CN): tier 4, `NODE_BYTES` a node, read on
    /// its own by a reader that draws only the compact path.
    Compact,
}

impl SectionId {
    pub fn code(self) -> u32 {
        u32::from_le_bytes(*match self {
            Self::Core => b"CORE",
            Self::Sh => b"SHRS",
            Self::LodSize => b"LODS",
            Self::LodError => b"LODE",
            Self::Occlusion => b"OCCL",
            Self::LodMass => b"LODM",
            Self::Tree => b"TREE",
            Self::Skin => b"SKIN",
            Self::TransferDirect => b"TXDI",
            Self::TransferIndirect => b"TXIN",
            Self::TransferField => b"TXFD",
            Self::Shadow => b"SHAD",
            Self::Curvature => b"CURV",
            Self::Material => b"MATL",
            Self::Compact => b"CMPC",
        })
    }

    pub const ALL: [SectionId; 15] = [
        Self::Core,
        Self::Sh,
        Self::LodSize,
        Self::LodError,
        Self::Occlusion,
        Self::LodMass,
        Self::Tree,
        Self::Skin,
        Self::Material,
        Self::Shadow,
        Self::Curvature,
        Self::TransferDirect,
        Self::TransferIndirect,
        Self::TransferField,
        Self::Compact,
    ];

    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.code() == code)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Core => "CORE",
            Self::Sh => "SHRS",
            Self::LodSize => "LODS",
            Self::LodError => "LODE",
            Self::Occlusion => "OCCL",
            Self::LodMass => "LODM",
            Self::Tree => "TREE",
            Self::Skin => "SKIN",
            Self::Material => "MATL",
            Self::Shadow => "SHAD",
            Self::Curvature => "CURV",
            Self::TransferDirect => "TXDI",
            Self::TransferIndirect => "TXIN",
            Self::TransferField => "TXFD",
            Self::Compact => "CMPC",
        }
    }

    /// The data tier that first needs it: 1 the splats as captured, 2 their
    /// materials, 3 relit (shadow bits and transfer).
    pub fn tier(self) -> u32 {
        match self {
            Self::Core | Self::Sh | Self::LodSize | Self::LodError | Self::Occlusion | Self::LodMass | Self::Tree | Self::Skin => 1,
            Self::Material => 2,
            Self::Compact => 4,
            _ => 3,
        }
    }

    pub fn is_transfer(self) -> bool {
        matches!(self, Self::TransferDirect | Self::TransferIndirect | Self::TransferField)
    }
}

impl Serialize for SectionId {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

/// The transfer's direct half in values (transfer_layout.slang), the zonal
/// transfer (10 values) whole.
pub fn transfer_direct_values(count: u32) -> u32 {
    match count {
        10 => 10,
        16 | 64 | 112 => 16,
        _ => 9,
    }
}

/// Where a transfer of `count` values splits into its three sections, in
/// words of a splat's row: [0, direct) [direct, indirect) [indirect, words).
/// A half the layout does not keep is empty.
pub fn transfer_split_words(count: u32) -> [u32; 3] {
    let words = count.div_ceil(2);
    let d = transfer_direct_values(count);
    let direct = d.div_ceil(2).min(words);
    let indirect = if count >= 4 * d { (2 * d).min(words) } else { direct };
    [direct, indirect, words]
}

/// The shorter transfers a reader may keep of one of `count` values:
/// prefixes that are layouts of their own (transfer_layout.slang), shortest
/// first, `count` itself last (a TX transfer of 112: 16 direct, 64 with
/// the indirect half, 112 with the reflected field).
pub fn transfer_forms(count: u32) -> Vec<u32> {
    let d = transfer_direct_values(count);
    if count == 10 || count == d {
        return vec![count];
    }
    let mut out = vec![d, 4 * d];
    if count > 4 * d {
        out.push(count);
    }
    out
}

/// What a reader keeps of a cloud's optional streams: the material streams
/// (normals, emission, pbr, lobes) or not, and the relight streams (shadow
/// bits and a transfer of `transfer_values`, one of `transfer_forms`) or not
/// (0). The splats themselves (`CORE`, `SHRS`) are always kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Want {
    pub material: bool,
    pub transfer_values: u32,
}

impl Want {
    /// Everything the cloud has.
    pub fn all(x: &ExtraHeader) -> Self {
        Self { material: true, transfer_values: x.transfer_count }
    }

    /// Whether section `id` is needed for this.
    pub fn needs(&self, id: SectionId, x: &ExtraHeader) -> bool {
        let [direct, indirect, _] = transfer_split_words(x.transfer_count);
        let words = self.transfer_values.div_ceil(2);
        match id {
            SectionId::Core
            | SectionId::Sh
            | SectionId::LodSize
            | SectionId::LodError
            | SectionId::Occlusion
            | SectionId::LodMass
            | SectionId::Tree
            | SectionId::Skin => true,
            SectionId::Material => self.material,
            SectionId::Shadow | SectionId::Curvature => self.transfer_values > 0,
            SectionId::TransferDirect => words > 0,
            SectionId::TransferIndirect => words > direct,
            SectionId::TransferField => words > indirect,
            // The compact tier is read on its own (athc_compact).
            SectionId::Compact => false,
        }
    }

    /// Checks the transfer form against the cloud's.
    pub fn check(&self, x: &ExtraHeader) -> Result<()> {
        if self.transfer_values != 0 && !transfer_forms(x.transfer_count).contains(&self.transfer_values) {
            bail!(
                ".athc: a transfer of {} values keeps no form of {} (forms: {:?})",
                x.transfer_count,
                self.transfer_values,
                transfer_forms(x.transfer_count)
            );
        }
        Ok(())
    }
}

/// The v2 headers of what `want` keeps of a cloud: the streams left out are
/// gone from the flags and the extra header, the transfer is the form kept.
pub fn reduced_headers(h: &AthcHeader, x: &ExtraHeader, want: Want) -> (AthcHeader, ExtraHeader) {
    let mut h = *h;
    let mut x = *x;
    if !want.material {
        h.flags &= !(FLAG_NORMALS | FLAG_EMISSION | FLAG_MATERIAL);
        x.pbr_words = 0;
        x.lobes_words = 0;
    }
    let values = want.transfer_values.min(x.transfer_count);
    if values == 0 {
        h.flags &= !FLAG_TRANSFER;
        x.transfer_count = 0;
        x.transfer_words = 0;
        x.shadow_words = 0;
        x.curvature_words = 0;
    } else {
        x.transfer_count = values;
        x.transfer_words = values.div_ceil(2);
    }
    h.version = if h.flags != 0 { 2 } else { 1 };
    (h, x)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Section {
    pub id: SectionId,
    pub tier: u32,
    pub encoding: u32,
    pub compression: u32,
    pub words: u32,
}

/// The sections of a file written before the three tiers (the first v3:
/// `TXIN` holding the field too, then `SHAD` and `MATL`, all tier 2). Still
/// read, and paged by the browser: a reader takes what a block's table says.
pub fn legacy_sections_of(h: &AthcHeader, x: &ExtraHeader, compression: u32) -> Vec<Section> {
    let direct = transfer_direct_values(x.transfer_count).div_ceil(2).min(x.transfer_words);
    let material = (if h.has(FLAG_NORMALS) { 1 } else { 0 })
        + (if h.has(FLAG_EMISSION) { 1 } else { 0 })
        + x.pbr_words
        + x.lobes_words;
    [
        (SectionId::Core, 9, 1),
        (SectionId::Sh, h.sh_words, 1),
        (SectionId::TransferDirect, direct, 2),
        (SectionId::TransferIndirect, x.transfer_words - direct, 2),
        (SectionId::Shadow, x.shadow_words, 2),
        (SectionId::Material, material, 2),
    ]
    .into_iter()
    .filter(|&(_, words, _)| words > 0)
    .map(|(id, words, tier)| Section { id, tier, encoding: ENCODING_V2_WORDS, compression, words })
    .collect()
}

/// The sections a cloud with these headers has, in block order.
pub fn sections_of(h: &AthcHeader, x: &ExtraHeader, compression: u32) -> Vec<Section> {
    let [direct, indirect, words] =
        if x.transfer_words > 0 { transfer_split_words(x.transfer_count) } else { [0, 0, 0] };
    let material = (if h.has(FLAG_NORMALS) { 1 } else { 0 })
        + (if h.has(FLAG_EMISSION) { 1 } else { 0 })
        + x.pbr_words
        + x.lobes_words;
    [
        (SectionId::Core, 9),
        (SectionId::Sh, h.sh_words),
        (SectionId::LodSize, if h.has(crate::athc::FLAG_LOD_SIZE) { 1 } else { 0 }),
        (
            SectionId::LodError,
            if h.has(crate::athc::FLAG_LOD_ERROR) { crate::athc_lod_cut::LOD_ERROR_WORDS as u32 } else { 0 },
        ),
        (SectionId::Occlusion, if h.has(crate::athc::FLAG_OCCLUSION) { 1 } else { 0 }),
        (SectionId::LodMass, if h.has(crate::athc::FLAG_LOD_MASS) { 1 } else { 0 }),
        (SectionId::Tree, if h.has(crate::athc::FLAG_PAGED) { crate::athc_pages::TREE_WORDS as u32 } else { 0 }),
        (SectionId::Skin, x.skin_words()),
        (SectionId::Material, material),
        (SectionId::Shadow, x.shadow_words),
        (SectionId::Curvature, x.curvature_words),
        (SectionId::TransferDirect, direct),
        (SectionId::TransferIndirect, indirect - direct),
        (SectionId::TransferField, words - indirect),
    ]
    .into_iter()
    .filter(|&(_, words)| words > 0)
    .map(|(id, words)| Section { id, tier: id.tier(), encoding: ENCODING_V2_WORDS, compression, words })
    .collect()
}

fn put_words(out: &mut Vec<u8>, words: &[u32]) {
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

/// Words `from .. to` of each element of an array of `per` words.
fn columns(v: &[u32], n: usize, per: usize, from: usize, to: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(n * (to - from));
    for i in 0..n {
        out.extend_from_slice(&v[i * per + from..i * per + to]);
    }
    out
}

/// One section of a block, uncompressed: its arrays one after the other.
/// `tx_from`: the first transfer word of section `s` (the words of the
/// transfer sections before it).
fn section_bytes(block: &AthcBlock, s: &Section, x: &ExtraHeader, tx_from: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(block.n * s.words as usize * 4);
    match s.id {
        SectionId::Core => {
            for p in &block.positions {
                out.extend_from_slice(&p.to_le_bytes());
            }
            put_words(&mut out, &block.shape);
            put_words(&mut out, &block.tail);
        }
        SectionId::Sh => put_words(&mut out, &block.sh),
        SectionId::LodSize => {
            if block.lod_size.len() == block.n {
                for v in &block.lod_size {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                out.resize(4 * block.n, 0);
            }
        }
        SectionId::Occlusion => {
            if block.occlusion.len() == block.n {
                put_words(&mut out, &block.occlusion);
            } else {
                out.resize(4 * block.n, 0);
            }
        }
        SectionId::LodMass => {
            if block.lod_mass.len() == block.n {
                put_words(&mut out, &block.lod_mass);
            } else {
                out.resize(4 * block.n, 0);
            }
        }
        SectionId::LodError => {
            if block.lod_error.len() == block.n * s.words as usize {
                put_words(&mut out, &block.lod_error);
            } else {
                out.resize(4 * block.n * s.words as usize, 0);
            }
        }
        SectionId::TransferDirect | SectionId::TransferIndirect | SectionId::TransferField => {
            let w = x.transfer_words as usize;
            let from = tx_from as usize;
            put_words(&mut out, &columns(&block.transfer, block.n, w, from, from + s.words as usize));
        }
        SectionId::Tree => {
            if block.tree.len() == block.n * s.words as usize {
                put_words(&mut out, &block.tree);
            } else {
                out.resize(4 * block.n * s.words as usize, 0);
            }
        }
        SectionId::Shadow => put_words(&mut out, &block.shadow_bits),
        SectionId::Curvature => put_words(&mut out, &block.curvature),
        SectionId::Skin => put_words(&mut out, &block.skin),
        SectionId::Material => {
            for v in [&block.normals, &block.emission, &block.pbr, &block.lobes] {
                put_words(&mut out, v);
            }
        }
        // Built per page by athc_compact, handed to the writer as bytes.
        SectionId::Compact => out.resize(block.n * s.words as usize * 4, 0),
    }
    out
}

/// The arrays a section of `words` words a element is made of, in words a
/// element, in the order they are stored (they sum to `words`).
pub fn section_arrays(id: SectionId, words: u32, h: &AthcHeader, x: &ExtraHeader) -> Vec<u32> {
    let arrays: Vec<u32> = match id {
        SectionId::Core => vec![4, 4, 1],
        SectionId::Tree => vec![1, 1],
        SectionId::Material => [
            if h.has(FLAG_NORMALS) { 1 } else { 0 },
            if h.has(FLAG_EMISSION) { 1 } else { 0 },
            x.pbr_words,
            x.lobes_words,
        ]
        .into_iter()
        .filter(|&w| w > 0)
        .collect(),
        _ => vec![words],
    };
    if arrays.iter().sum::<u32>() == words {
        arrays
    } else {
        vec![words]
    }
}

/// A section's raw bytes (n elements, `arrays` as `section_arrays`) in
/// encoding `encoding`.
pub fn encode_section(raw: &[u8], n: usize, arrays: &[u32], encoding: u32) -> Vec<u8> {
    if encoding == ENCODING_V2_WORDS {
        return raw.to_vec();
    }
    if encoding == ENCODING_CPCA {
        let words = arrays.iter().sum::<u32>() as usize;
        return crate::athc_cpca::encode_cpca(raw, n, words, &crate::athc_cpca::CpcaOptions::default()).0;
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut at = 0;
    for &w in arrays {
        let row = 4 * w as usize;
        let block = &raw[at..at + n * row];
        at += n * row;
        if encoding == ENCODING_DELTA_PLANES {
            let lane = |e: usize, b: usize| u16::from_le_bytes([block[e * row + b], block[e * row + b + 1]]);
            for b in (0..row).step_by(2) {
                let (mut lo, mut hi) = (Vec::with_capacity(n), Vec::with_capacity(n));
                let mut prev = 0u16;
                for e in 0..n {
                    let v = lane(e, b);
                    let d = v.wrapping_sub(prev).to_le_bytes();
                    prev = v;
                    lo.push(d[0]);
                    hi.push(d[1]);
                }
                out.extend_from_slice(&lo);
                out.extend_from_slice(&hi);
            }
        } else {
            for b in 0..row {
                out.extend((0..n).map(|e| block[e * row + b]));
            }
        }
    }
    out.extend_from_slice(&raw[at..]);
    out
}

/// `encode_section` undone.
pub fn decode_section(stored: &[u8], n: usize, arrays: &[u32], encoding: u32) -> Result<Vec<u8>> {
    if encoding == ENCODING_V2_WORDS {
        return Ok(stored.to_vec());
    }
    if encoding > MAX_ENCODING {
        bail!(".athc v3: section encoding {}", encoding);
    }
    if encoding == ENCODING_CPCA {
        return crate::athc_cpca::decode_cpca(stored, n, arrays.iter().sum::<u32>() as usize);
    }
    let total: usize = arrays.iter().map(|&w| 4 * w as usize * n).sum();
    if stored.len() != total {
        bail!(".athc v3: an encoded section of {} bytes for {} elements of {:?} words", stored.len(), n, arrays);
    }
    let mut out = vec![0u8; total];
    let mut at = 0;
    for &w in arrays {
        let row = 4 * w as usize;
        let src = &stored[at..at + n * row];
        let dst = &mut out[at..at + n * row];
        at += n * row;
        if encoding == ENCODING_DELTA_PLANES {
            for b in (0..row).step_by(2) {
                let lo = &src[b * n..(b + 1) * n];
                let hi = &src[(b + 1) * n..(b + 2) * n];
                let mut prev = 0u16;
                for e in 0..n {
                    prev = prev.wrapping_add(u16::from_le_bytes([lo[e], hi[e]]));
                    dst[e * row + b..e * row + b + 2].copy_from_slice(&prev.to_le_bytes());
                }
            }
        } else {
            for b in 0..row {
                for e in 0..n {
                    dst[e * row + b] = src[b * n + e];
                }
            }
        }
    }
    Ok(out)
}

// --- gzip (RFC 1952), what DecompressionStream("gzip") reads ---------------

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    let mut crc = !0u32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

pub fn gzip(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
    out.extend_from_slice(&compress_to_vec(data, 6));
    out.extend_from_slice(&crc32(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

pub fn gunzip(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 18 || data[0] != 0x1f || data[1] != 0x8b || data[2] != 8 {
        bail!("not a gzip member");
    }
    let flags = data[3];
    let mut at = 10;
    if flags & 4 != 0 {
        at += 2 + u16::from_le_bytes([data[at], data[at + 1]]) as usize;
    }
    for bit in [8, 16] {
        if flags & bit != 0 {
            at += data[at..].iter().position(|&b| b == 0).ok_or_else(|| anyhow!("gzip name"))? + 1;
        }
    }
    if flags & 2 != 0 {
        at += 2;
    }
    let out = decompress_to_vec(&data[at..data.len() - 8]).map_err(|e| anyhow!("gzip: {:?}", e))?;
    let crc = u32::from_le_bytes(data[data.len() - 8..data.len() - 4].try_into().unwrap());
    if crc != crc32(&out) {
        bail!("gzip: crc mismatch");
    }
    Ok(out)
}

// --- the file ---------------------------------------------------------------

/// Where one section of one block is in the file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SectionSpan {
    pub offset: u64,
    pub stored: u32,
    pub raw: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct BlockEntry {
    /// 0 a level's groups, 1 a chunk of splats.
    pub kind: u32,
    /// The level's number (1 the coarsest); 0 for a chunk.
    pub level: u32,
    /// Its first element: group within the level, or splat.
    pub first: u32,
    pub n: u32,
    /// Centre and radius of a sphere holding every element's centre.
    pub sphere: [f32; 4],
    pub spans: Vec<SectionSpan>,
}

impl BlockEntry {
    /// The one byte range a reader of tier `tier` fetches for this block.
    pub fn tier_range(&self, sections: &[Section], tier: u32) -> (u64, u64) {
        let start = self.spans[0].offset;
        let end = sections
            .iter()
            .zip(&self.spans)
            .filter(|(s, _)| s.tier <= tier)
            .map(|(_, span)| span.offset + span.stored as u64)
            .max()
            .unwrap_or(start);
        (start, end - start)
    }

    /// The one byte range holding the sections `picks` (indices into the
    /// section table): from the first one's start to the last one's end,
    /// with whatever sits between. Empty when `picks` is.
    pub fn range_of(&self, picks: &[usize]) -> (u64, u64) {
        let (Some(&lo), Some(&hi)) = (picks.iter().min(), picks.iter().max()) else {
            return (self.spans[0].offset, 0);
        };
        let start = self.spans[lo].offset;
        (start, self.spans[hi].offset + self.spans[hi].stored as u64 - start)
    }
}

/// The section table's indices `want` needs, in block order.
pub fn wanted_sections(sections: &[Section], x: &ExtraHeader, want: Want) -> Vec<usize> {
    sections.iter().enumerate().filter(|(_, s)| want.needs(s.id, x)).map(|(k, _)| k).collect()
}

fn sphere_of(block: &AthcBlock) -> [f32; 4] {
    if block.n == 0 {
        return [0.0; 4];
    }
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for i in 0..block.n {
        for d in 0..3 {
            lo[d] = lo[d].min(block.positions[i * 4 + d]);
            hi[d] = hi[d].max(block.positions[i * 4 + d]);
        }
    }
    let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let mut r2 = 0.0f32;
    for i in 0..block.n {
        let p = &block.positions[i * 4..i * 4 + 3];
        r2 = r2.max((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2));
    }
    [c[0], c[1], c[2], r2.sqrt()]
}

/// A v3 file's tables (everything but the data).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct V3Layout {
    pub header: AthcHeader,
    pub extra: ExtraHeader,
    pub sections: Vec<Section>,
    pub blocks: Vec<BlockEntry>,
    pub starts_offset: u64,
    /// Where the skeleton (`athc_skin::AthcSkeleton`, an ATSK blob) sits; 0: none.
    pub skeleton_offset: u64,
    /// athenea's occlusion codebook (8 words an entry; empty: none), read
    /// from the tables (it sits before the data).
    pub occlusion_codebook: Vec<u32>,
    /// A paged tree's page table (FLAG_PAGED, `athc_pages`), one row a page
    /// (block), read from the tables; empty otherwise.
    pub pages: Vec<crate::athc_pages::PageRow>,
    /// The compact tier's tables (`athc_compact::CompactTables`): offset and
    /// bytes, among the tables; [0, 0] without.
    pub compact_table: [u64; 2],
}

/// v2 (in memory) to v3 bytes.
pub fn write_v3(file: &AthcFile, compression: u32) -> Result<Vec<u8>> {
    write_v3_as(file, compression, false, &|_| ENCODING_V2_WORDS)
}

/// `write_v3` with each section in the encoding `encoding` gives its id.
pub fn write_v3_encoded(file: &AthcFile, compression: u32, encoding: &dyn Fn(SectionId) -> u32) -> Result<Vec<u8>> {
    write_v3_as(file, compression, false, encoding)
}

/// `write_v3` with each section in whichever encoding stores it in the
/// fewest bytes over the whole file (each tried; gzip makes the choice
/// matter: byte planes take 11-25 % off the transfer, the material, the
/// curvature and CORE, and make the shadow bits larger). Returns the file
/// and the encoding chosen for each section.
pub fn write_v3_smallest(file: &AthcFile, compression: u32) -> Result<(Vec<u8>, Vec<(SectionId, u32)>)> {
    write_v3_smallest_with(file, compression, None)
}

/// `write_v3_smallest` of a skinned cloud (`write_v3_skinned`).
pub fn write_v3_smallest_with(
    file: &AthcFile,
    compression: u32,
    skeleton: Option<&crate::athc_skin::AthcSkeleton>,
) -> Result<(Vec<u8>, Vec<(SectionId, u32)>)> {
    let mut best: Vec<(SectionId, u32, u64)> = Vec::new();
    for encoding in [ENCODING_V2_WORDS, ENCODING_BYTE_PLANES, ENCODING_DELTA_PLANES] {
        let layout = parse_v3(&write_v3_full(file, compression, false, &|_| encoding, skeleton)?)?;
        for (k, s) in layout.sections.iter().enumerate() {
            let stored: u64 = layout.blocks.iter().map(|b| b.spans[k].stored as u64).sum();
            match best.iter_mut().find(|(id, _, _)| *id == s.id) {
                Some(b) if stored < b.2 => *b = (s.id, encoding, stored),
                Some(_) => {}
                None => best.push((s.id, encoding, stored)),
            }
        }
    }
    let chosen: Vec<(SectionId, u32)> = best.iter().map(|&(id, e, _)| (id, e)).collect();
    let pick = |id: SectionId| chosen.iter().find(|(s, _)| *s == id).map_or(ENCODING_V2_WORDS, |&(_, e)| e);
    Ok((write_v3_full(file, compression, false, &pick, skeleton)?, chosen))
}

/// `write_v3` of a skinned cloud: its blocks carry the skin stream
/// (`AthcBlock::skin`, the layout `skeleton` says) and the skeleton goes
/// between the starts and the first block.
pub fn write_v3_skinned(
    file: &AthcFile,
    compression: u32,
    skeleton: Option<&crate::athc_skin::AthcSkeleton>,
) -> Result<Vec<u8>> {
    write_v3_full(file, compression, false, &|_| ENCODING_V2_WORDS, skeleton)
}

/// `write_v3`, or with `legacy` the layout before the three tiers
/// (`legacy_sections_of`), as files written then are (for tests).
pub fn write_v3_as(
    file: &AthcFile,
    compression: u32,
    legacy: bool,
    encoding: &dyn Fn(SectionId) -> u32,
) -> Result<Vec<u8>> {
    write_v3_full(file, compression, legacy, encoding, None)
}

/// Everything: the layout, each section's encoding and a skinned cloud's
/// skeleton.
pub fn write_v3_full(
    file: &AthcFile,
    compression: u32,
    legacy: bool,
    encoding: &dyn Fn(SectionId) -> u32,
    skeleton: Option<&crate::athc_skin::AthcSkeleton>,
) -> Result<Vec<u8>> {
    write_v3_impl(file, compression, legacy, encoding, skeleton, None, None, None).map(|(out, _)| out)
}

/// A paged tree (`athc_pages`: FLAG_PAGED, its pages as `file.chunks`, each
/// with its TREE words, no levels) as v3, with the page table `pages` (their
/// byte ranges filled in here) among the tables, each section in the
/// encoding `encoding` gives it (CPCA with `cpca` for the transfer).
pub fn write_v3_paged(
    file: &AthcFile,
    pages: &[crate::athc_pages::PageRow],
    compression: u32,
    encoding: &dyn Fn(SectionId) -> u32,
    cpca: Option<&crate::athc_cpca::CpcaOptions>,
    skeleton: Option<&crate::athc_skin::AthcSkeleton>,
) -> Result<(Vec<u8>, Vec<CpcaSectionStats>)> {
    let pick = |id: SectionId| if cpca.is_some() && id.is_transfer() { ENCODING_CPCA } else { encoding(id) };
    let o = cpca.map(|c| crate::athc_cpca::CpcaOptions { gzip: compression == COMPRESSION_GZIP, ..*c });
    write_v3_impl(file, compression, false, &pick, skeleton, o.as_ref(), Some(pages), None)
}

/// `write_v3_paged` with the compact tier (`athc_compact`, thread CN): each
/// page's `CMPC` section (tier 4, laid out after tier 3), its head in the
/// page table's rows (`PAGE_ROW_WORDS_COMPACT`), the piece's tables after
/// the page table (their offset and bytes at header byte 192).
pub fn write_v3_paged_compact(
    file: &AthcFile,
    pages: &[crate::athc_pages::PageRow],
    compression: u32,
    encoding: &dyn Fn(SectionId) -> u32,
    cpca: Option<&crate::athc_cpca::CpcaOptions>,
    skeleton: Option<&crate::athc_skin::AthcSkeleton>,
    compact: &crate::athc_compact::CompactPages,
) -> Result<(Vec<u8>, Vec<CpcaSectionStats>)> {
    let pick = |id: SectionId| if cpca.is_some() && id.is_transfer() { ENCODING_CPCA } else { encoding(id) };
    let o = cpca.map(|c| crate::athc_cpca::CpcaOptions { gzip: compression == COMPRESSION_GZIP, ..*c });
    write_v3_impl(file, compression, false, &pick, skeleton, o.as_ref(), Some(pages), Some(compact))
}

/// A paged tree's headers settled from its blocks, as `AthcFile::write`
/// settles a v2 file's (which needs levels, and a paged tree has none).
fn paged_settled(file: &AthcFile) -> Result<AthcFile> {
    let first = file.chunks.first().ok_or_else(|| anyhow!("a paged .athc holds at least one page"))?;
    if !file.levels.is_empty() {
        bail!("a paged .athc holds no levels");
    }
    if file.chunks.iter().any(|b| b.tree.len() != b.n * crate::athc_pages::TREE_WORDS) {
        bail!("a paged .athc: every page carries its TREE words");
    }
    let per = |v: &[u32]| v.len().checked_div(first.n).unwrap_or(0) as u32;
    let mut h = file.header;
    let mut x = ExtraHeader::default();
    if !first.pbr.is_empty() {
        x.pbr_words = 1;
        x.lobes_words = per(&first.lobes);
    }
    if !first.transfer.is_empty() {
        x.transfer_count = file.extra.transfer_count;
        x.transfer_words = per(&first.transfer);
        x.shadow_words = per(&first.shadow_bits);
    }
    x.curvature_words = per(&first.curvature);
    let any = |f: &dyn Fn(&AthcBlock) -> bool| file.chunks.iter().any(f);
    h.flags = (if first.normals.is_empty() { 0 } else { FLAG_NORMALS })
        | (h.flags & (crate::athc::FLAG_LINEAR | crate::athc::FLAG_NODE_COVERAGE))
        | (if first.emission.is_empty() { 0 } else { FLAG_EMISSION })
        | (if x.pbr_words > 0 { FLAG_MATERIAL } else { 0 })
        | (if x.transfer_words > 0 { FLAG_TRANSFER } else { 0 })
        | (if any(&|b| !b.lod_error.is_empty()) { crate::athc::FLAG_LOD_ERROR } else { 0 })
        | (if any(&|b| !b.lod_size.is_empty()) { crate::athc::FLAG_LOD_SIZE } else { 0 })
        | (if any(&|b| !b.occlusion.is_empty()) { crate::athc::FLAG_OCCLUSION } else { 0 })
        | (if any(&|b| !b.lod_mass.is_empty()) { crate::athc::FLAG_LOD_MASS } else { 0 })
        | crate::athc::FLAG_PAGED;
    h.version = 2;
    h.count = file.chunks.iter().map(|c| c.n as u32).sum();
    h.sh_words = per(&first.sh);
    h.levels = 0;
    h.chunks = file.chunks.len() as u32;
    h.chunk_splats = file.chunks.iter().map(|c| c.n as u32).max().unwrap_or(0);
    h.finest_groups = 0;
    let mut out = file.clone();
    out.header = h;
    out.extra = x;
    out.starts.clear();
    let w = crate::athc_lod_cut::LOD_ERROR_WORDS;
    for b in out.chunks.iter_mut() {
        if h.has(crate::athc::FLAG_LOD_ERROR) && b.lod_error.is_empty() {
            b.lod_error = vec![0; b.n * w];
        }
        if h.has(crate::athc::FLAG_LOD_SIZE) && b.lod_size.is_empty() {
            b.lod_size = vec![0.0; b.n];
        }
        if h.has(crate::athc::FLAG_OCCLUSION) && b.occlusion.is_empty() {
            b.occlusion = vec![0; b.n];
        }
        if h.has(crate::athc::FLAG_LOD_MASS) && b.lod_mass.is_empty() {
            b.lod_mass = vec![0; b.n];
        }
    }
    Ok(out)
}

/// What CPCA did to one transfer section over the file (`write_v3_cpca`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct CpcaSectionStats {
    pub id: SectionId,
    /// Blocks in CPCA, and kept exactly.
    pub blocks: usize,
    pub exact_blocks: usize,
    /// Elements in CPCA blocks; the largest clusters and directions of a block.
    pub elements: usize,
    pub max_clusters: usize,
    pub max_coeffs: usize,
    /// Sums of squared error and of squared values over every block.
    pub err2: f64,
    pub ref2: f64,
}

impl CpcaSectionStats {
    pub fn rel_mse(&self) -> f64 {
        if self.ref2 > 0.0 { self.err2 / self.ref2 } else { 0.0 }
    }
}

/// `write_v3_full` with the transfer sections in CPCA (`athc_cpca`,
/// encoding 3, lossy within `cpca.rel_mse` a block) and every other section
/// in the encoding `encoding` gives it. Returns the file and, a transfer
/// section, what CPCA did.
pub fn write_v3_cpca(
    file: &AthcFile,
    compression: u32,
    encoding: &dyn Fn(SectionId) -> u32,
    cpca: &crate::athc_cpca::CpcaOptions,
    skeleton: Option<&crate::athc_skin::AthcSkeleton>,
) -> Result<(Vec<u8>, Vec<CpcaSectionStats>)> {
    let pick = |id: SectionId| if id.is_transfer() { ENCODING_CPCA } else { encoding(id) };
    let o = crate::athc_cpca::CpcaOptions { gzip: compression == COMPRESSION_GZIP, ..*cpca };
    write_v3_impl(file, compression, false, &pick, skeleton, Some(&o), None, None)
}

fn write_v3_impl(
    file: &AthcFile,
    compression: u32,
    legacy: bool,
    encoding: &dyn Fn(SectionId) -> u32,
    skeleton: Option<&crate::athc_skin::AthcSkeleton>,
    cpca: Option<&crate::athc_cpca::CpcaOptions>,
    pages: Option<&[crate::athc_pages::PageRow]>,
    compact: Option<&crate::athc_compact::CompactPages>,
) -> Result<(Vec<u8>, Vec<CpcaSectionStats>)> {
    let mut cpca_stats: Vec<CpcaSectionStats> = Vec::new();
    if let Some(c) = compact {
        if pages.is_none() {
            bail!(".athc v3: the compact tier is a paged tree's");
        }
        if c.pages.len() != file.chunks.len() || c.pages.iter().zip(&file.chunks).any(|(p, b)| !c.runs && p.len() != b.n * crate::athc_compact::node_bytes(c.tables.skinned)) {
            bail!(".athc v3: the compact tier's pages do not match the tree's");
        }
    }
    if pages.is_some() != file.header.has(crate::athc::FLAG_PAGED) {
        bail!(".athc v3: a paged tree is written with its page table (write_v3_paged), and only it");
    }
    if let Some(p) = pages {
        if p.len() != file.chunks.len() {
            bail!(".athc v3: {} page rows for {} pages", p.len(), file.chunks.len());
        }
    }
    let paged = pages.is_some();
    // The v2 writer settles flags, counts and the extra header; the
    // curvature (no v2 holds it) comes back from the cloud as it was. A
    // paged tree has no v2 form: its headers are settled here.
    let mut v2 = if paged { paged_settled(file)? } else { AthcFile::read(&file.write()?)? };
    if file.has_curvature() && !paged {
        let per = |b: &AthcBlock| b.curvature.len().checked_div(b.n).unwrap_or(0);
        if file.chunks.iter().chain(file.levels.iter().map(|(_, b)| b)).any(|b| per(b) != 2) {
            bail!(".athc v3: curvature must be two words for every element of every block");
        }
        v2.extra.curvature_words = 2;
        for (to, from) in v2.chunks.iter_mut().zip(&file.chunks) {
            to.curvature = from.curvature.clone();
        }
        for ((_, to), (_, from)) in v2.levels.iter_mut().zip(&file.levels) {
            to.curvature = from.curvature.clone();
        }
    }
    // So does the skin (athc_skin), with the layout the skeleton says.
    if file.has_skin() || skeleton.is_some() {
        let s = skeleton.ok_or_else(|| anyhow!(".athc v3: a skin stream needs its skeleton"))?;
        s.check()?;
        let words = (s.influences + s.gradient_words) as usize;
        if file.chunks.iter().chain(file.levels.iter().map(|(_, b)| b)).any(|b| b.skin.len() != b.n * words) {
            bail!(".athc v3: the skin must be {words} words for every element of every block");
        }
        v2.extra.skin_influences = s.influences;
        v2.extra.skin_gradient_words = s.gradient_words;
        for (to, from) in v2.chunks.iter_mut().zip(&file.chunks).filter(|_| !paged) {
            to.skin = from.skin.clone();
        }
        for ((_, to), (_, from)) in v2.levels.iter_mut().zip(&file.levels) {
            to.skin = from.skin.clone();
        }
    }
    // So do the LoD sizes (athc_lod_error), the levels' alone.
    if file.levels.iter().any(|(_, b)| !b.lod_size.is_empty()) {
        if file.levels.iter().any(|(_, b)| !b.lod_size.is_empty() && b.lod_size.len() != b.n) {
            bail!(".athc v3: LoD sizes must be one for every group of a level");
        }
        v2.header.flags |= crate::athc::FLAG_LOD_SIZE;
        for ((_, to), (_, from)) in v2.levels.iter_mut().zip(&file.levels) {
            to.lod_size = if from.lod_size.is_empty() { vec![0.0; from.n] } else { from.lod_size.clone() };
        }
    }
    // So do the LoD errors (athc_lod_cut), the levels' alone.
    if file.levels.iter().any(|(_, b)| !b.lod_error.is_empty()) {
        let w = crate::athc_lod_cut::LOD_ERROR_WORDS;
        if file.levels.iter().any(|(_, b)| !b.lod_error.is_empty() && b.lod_error.len() != b.n * w) {
            bail!(".athc v3: LoD errors must be {w} words for every group of a level");
        }
        v2.header.flags |= crate::athc::FLAG_LOD_ERROR;
        for ((_, to), (_, from)) in v2.levels.iter_mut().zip(&file.levels) {
            to.lod_error = if from.lod_error.is_empty() { vec![0; from.n * w] } else { from.lod_error.clone() };
        }
    }
    // So do athenea's occlusion masks (every block: levels and chunks).
    if !paged && file.levels.iter().map(|(_, b)| b).chain(&file.chunks).any(|b| !b.occlusion.is_empty()) {
        v2.header.flags |= crate::athc::FLAG_OCCLUSION;
        for ((_, to), (_, from)) in v2.levels.iter_mut().zip(&file.levels) {
            to.occlusion = if from.occlusion.is_empty() { vec![0; from.n] } else { from.occlusion.clone() };
        }
        for (to, from) in v2.chunks.iter_mut().zip(&file.chunks) {
            to.occlusion = if from.occlusion.is_empty() { vec![0; from.n] } else { from.occlusion.clone() };
        }
    }
    // So do the merged nodes' second opacities (FLAG_LOD_MASS), the levels'.
    if file.levels.iter().any(|(_, b)| !b.lod_mass.is_empty()) {
        if file.levels.iter().any(|(_, b)| !b.lod_mass.is_empty() && b.lod_mass.len() != b.n) {
            bail!(".athc v3: second opacities must be one for every group of a level");
        }
        v2.header.flags |= crate::athc::FLAG_LOD_MASS;
        for ((_, to), (_, from)) in v2.levels.iter_mut().zip(&file.levels) {
            to.lod_mass = if from.lod_mass.is_empty() { vec![0; from.n] } else { from.lod_mass.clone() };
        }
    }
    // So does a producer's own coverage (FLAG_NODE_COVERAGE): the levels'
    // opacities as they are, never capped.
    if file.header.has(crate::athc::FLAG_NODE_COVERAGE) {
        v2.header.flags |= crate::athc::FLAG_NODE_COVERAGE;
        for ((_, to), (_, from)) in v2.levels.iter_mut().zip(&file.levels) {
            to.positions = from.positions.clone();
        }
    }
    // So do merged opacities past 0.99 (athc::coverage_ratios), which the
    // v2 writer caps as athenea's files hold them.
    if file.over_capped() && !paged {
        for (to, from) in v2.chunks.iter_mut().zip(&file.chunks) {
            to.positions = from.positions.clone();
        }
        for ((_, to), (_, from)) in v2.levels.iter_mut().zip(&file.levels) {
            to.positions = from.positions.clone();
        }
    }
    let v2 = v2;
    let (h, x) = (v2.header, v2.extra);
    let mut sections =
        if legacy { legacy_sections_of(&h, &x, compression) } else { sections_of(&h, &x, compression) };
    for s in sections.iter_mut() {
        s.encoding = encoding(s.id);
        if s.encoding > MAX_ENCODING {
            bail!(".athc v3: no section encoding {}", s.encoding);
        }
        if s.encoding == ENCODING_CPCA && !s.id.is_transfer() {
            bail!(".athc v3: CPCA is for the transfer's sections, not {}", s.id.name());
        }
    }
    // The compact tier: its own byte planes already, stored as they are.
    if let Some(c) = compact {
        sections.push(Section {
            id: SectionId::Compact,
            tier: 4,
            encoding: if c.runs { ENCODING_COMPACT_RUNS } else { ENCODING_V2_WORDS },
            compression: if c.runs { COMPRESSION_NONE } else { compression },
            words: (crate::athc_compact::node_bytes(c.tables.skinned) / 4) as u32,
        });
    }
    let blocks: Vec<(u32, u32, u32, &AthcBlock)> = v2
        .levels
        .iter()
        .map(|(level, b)| (0, *level, 0, b))
        .chain(v2.chunks.iter().enumerate().map(|(c, b)| (1, 0, c as u32 * h.chunk_splats, b)))
        .collect();
    // A paged tree's blocks are its pages (kind 2), each starting at its
    // first node in page order.
    let blocks: Vec<(u32, u32, u32, &AthcBlock)> = if paged {
        let mut first = 0u32;
        v2.chunks
            .iter()
            .map(|b| {
                let at = first;
                first += b.n as u32;
                (BLOCK_PAGE, 0, at, b)
            })
            .collect()
    } else {
        blocks
    };
    // The occlusion codebook (athenea's masks) widens the header by 16 bytes:
    // its offset and entries at 160 (a reader finds the section table where
    // the header says, so an older one skips them).
    let codebook = &file.occlusion_codebook;
    // A paged tree's page table widens it by 16 more: its offset, pages and
    // words a row at 176 (the codebook's 16 bytes then present, 0 without).
    let constants = compact.is_some_and(|c| c.ior > 0.0);
    let header_bytes = if constants {
        CONSTANTS_AT + 16
    } else if compact.is_some() {
        V3_HEADER_BYTES + 48
    } else if paged {
        V3_HEADER_BYTES + 32
    } else if codebook.is_empty() {
        V3_HEADER_BYTES
    } else {
        V3_HEADER_BYTES + 16
    };
    let section_table = header_bytes as u64;
    let block_index = section_table + (SECTION_ENTRY_BYTES * sections.len()) as u64;
    let entry = BLOCK_ENTRY_HEAD + BLOCK_ENTRY_PER_SECTION * sections.len();
    let starts = aligned(block_index + (entry * blocks.len()) as u64);
    let blob = skeleton.map(|s| s.to_bytes()).unwrap_or_default();
    let skeleton_offset = if blob.is_empty() { 0 } else { (starts + 4 * v2.starts.len() as u64).div_ceil(16) * 16 };
    let after_skeleton = if blob.is_empty() { starts + 4 * v2.starts.len() as u64 } else { skeleton_offset + blob.len() as u64 };
    let codebook_offset = if codebook.is_empty() { 0 } else { after_skeleton.div_ceil(16) * 16 };
    let after_codebook = if codebook.is_empty() { after_skeleton } else { codebook_offset + 4 * codebook.len() as u64 };
    let page_table = if paged { after_codebook.div_ceil(16) * 16 } else { 0 };
    let row_words = if compact.is_some() {
        crate::athc_pages::PAGE_ROW_WORDS_COMPACT as u64
    } else {
        crate::athc_pages::PAGE_ROW_WORDS as u64
    };
    let after_pages = if paged { page_table + 4 * row_words * blocks.len() as u64 } else { after_codebook };
    let compact_blob = compact.map(|c| c.tables.to_bytes()).unwrap_or_default();
    let compact_table = if compact_blob.is_empty() { 0 } else { after_pages.div_ceil(16) * 16 };
    let data_start = aligned(if compact_blob.is_empty() { after_pages } else { compact_table + compact_blob.len() as u64 });

    let mut data = Vec::new();
    let mut entries = Vec::new();
    let mut at = data_start;
    // A paged tree's sections, held back to be laid out by tier (below).
    let mut held: Vec<Vec<Vec<u8>>> = Vec::new();
    for (b_at, &(kind, level, first, block)) in blocks.iter().enumerate() {
        let mut spans = Vec::new();
        let begin = data.len();
        let mut tx_from = 0;
        for s in &sections {
            let raw = match (s.id, compact) {
                (SectionId::Compact, Some(c)) => c.pages[b_at].clone(),
                _ => section_bytes(block, s, &x, tx_from),
            };
            if s.id.is_transfer() {
                tx_from += s.words;
            }
            if s.encoding == ENCODING_COMPACT_RUNS {
                // CMPC v4: the page's container, stored as it is.
                spans.push(SectionSpan { offset: at + (data.len() - begin) as u64, stored: raw.len() as u32, raw: raw.len() as u32 });
                if paged {
                    if held.len() < entries.len() + 1 {
                        held.push(Vec::new());
                    }
                    held[entries.len()].push(raw);
                    continue;
                }
                data.extend_from_slice(&raw);
                continue;
            }
            let encoded = if s.encoding == ENCODING_CPCA {
                let o = cpca.copied().unwrap_or(crate::athc_cpca::CpcaOptions {
                    gzip: compression == COMPRESSION_GZIP,
                    ..Default::default()
                });
                let (payload, st) = crate::athc_cpca::encode_cpca(&raw, block.n, s.words as usize, &o);
                let k = match cpca_stats.iter().position(|c| c.id == s.id) {
                    Some(k) => k,
                    None => {
                        cpca_stats.push(CpcaSectionStats { id: s.id, blocks: 0, exact_blocks: 0, elements: 0, max_clusters: 0, max_coeffs: 0, err2: 0.0, ref2: 0.0 });
                        cpca_stats.len() - 1
                    }
                };
                let c = &mut cpca_stats[k];
                if st.cpca {
                    c.blocks += 1;
                    c.elements += st.n;
                    c.max_clusters = c.max_clusters.max(st.clusters);
                    c.max_coeffs = c.max_coeffs.max(st.coeffs);
                } else {
                    c.exact_blocks += 1;
                }
                c.err2 += st.err2;
                c.ref2 += st.ref2;
                payload
            } else {
                encode_section(&raw, block.n, &section_arrays(s.id, s.words, &h, &x), s.encoding)
            };
            let stored = if compression == COMPRESSION_GZIP { gzip(&encoded) } else { encoded };
            spans.push(SectionSpan { offset: at + (data.len() - begin) as u64, stored: stored.len() as u32, raw: raw.len() as u32 });
            if paged {
                if held.len() < entries.len() + 1 {
                    held.push(Vec::new());
                }
                held[entries.len()].push(stored);
                continue;
            }
            data.extend_from_slice(&stored);
        }
        if paged {
            entries.push(BlockEntry { kind, level, first, n: block.n as u32, sphere: sphere_of(block), spans });
            continue;
        }
        let end = aligned((data.len() - begin) as u64) as usize + begin;
        data.resize(end, 0);
        at = data_start + data.len() as u64;
        entries.push(BlockEntry { kind, level, first, n: block.n as u32, sphere: sphere_of(block), spans });
    }
    // A paged tree's data by tier: every page's tier-1 sections, page after
    // page, then every page's tier 2, then tier 3. A run of consecutive
    // pages is then one Range request a tier (a page's own sections of a
    // tier stay contiguous), and a reader of tier 1 never reads the rest.
    if paged {
        for tier in 1..=4 {
            for (b, e) in entries.iter_mut().enumerate() {
                for (k, s) in sections.iter().enumerate() {
                    if s.tier.clamp(1, 4) != tier {
                        continue;
                    }
                    let stored = std::mem::take(&mut held[b][k]);
                    e.spans[k].offset = data_start + data.len() as u64;
                    data.extend_from_slice(&stored);
                }
            }
        }
        let end = aligned(data.len() as u64) as usize;
        data.resize(end, 0);
    }

    let mut out = Vec::with_capacity(data_start as usize + data.len());
    let words = [
        ATH3_MAGIC,
        V3_VERSION,
        h.flags,
        h.count,
        h.chunk_splats,
        h.chunks,
        h.levels,
        h.finest_groups,
        h.rest_per_colour,
        h.sh_words,
        x.transfer_count,
        x.shadow_words,
        x.pbr_words,
        x.lobes_words,
        x.transfer_words,
        sections.len() as u32,
    ];
    put_words(&mut out, &words);
    for f in h.bounds_lo.iter().chain([h.extent].iter()).chain(&h.bounds_min).chain(&h.bounds_max) {
        out.extend_from_slice(&f.to_le_bytes());
    }
    put_words(&mut out, &[blocks.len() as u32, x.curvature_words]);
    for v in [section_table, block_index, starts, data_start] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    put_words(&mut out, &[x.skin_influences, x.skin_gradient_words]);
    out.extend_from_slice(&skeleton_offset.to_le_bytes());
    if !codebook.is_empty() || paged {
        out.extend_from_slice(&codebook_offset.to_le_bytes());
        put_words(&mut out, &[(codebook.len() / crate::athc::OCCLUSION_WORDS) as u32, 0]);
    }
    if paged {
        out.extend_from_slice(&page_table.to_le_bytes());
        put_words(&mut out, &[blocks.len() as u32, row_words as u32]);
    }
    if !compact_blob.is_empty() {
        out.extend_from_slice(&compact_table.to_le_bytes());
        put_words(&mut out, &[compact_blob.len() as u32, crate::athc_compact::TABLE_VERSION]);
    }
    if let Some(c) = compact.filter(|_| constants) {
        out.resize(CONSTANTS_AT, 0);
        put_words(&mut out, &[CONSTANTS_MAGIC, c.ior.to_bits(), 0, 0]);
    }
    out.resize(header_bytes, 0);
    for s in &sections {
        // OCCL: the bytes an index needs (entry + 1, 0 none: two with 256
        // entries), in the entry's sixth word; the stored word keeps any.
        let width = if s.id == SectionId::Occlusion {
            let top = (codebook.len() / crate::athc::OCCLUSION_WORDS) as u32;
            if top < 0x100 { 1 } else if top < 0x10000 { 2 } else { 4 }
        } else {
            0
        };
        put_words(&mut out, &[s.id.code(), s.tier, s.encoding, s.compression, s.words, width, 0, 0]);
    }
    for e in &entries {
        put_words(&mut out, &[e.kind, e.level, e.first, e.n]);
        for f in e.sphere {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for span in &e.spans {
            out.extend_from_slice(&span.offset.to_le_bytes());
            put_words(&mut out, &[span.stored, span.raw]);
        }
    }
    out.resize(starts as usize, 0);
    put_words(&mut out, &v2.starts);
    if !blob.is_empty() {
        out.resize(skeleton_offset as usize, 0);
        out.extend_from_slice(&blob);
    }
    if !codebook.is_empty() {
        out.resize(codebook_offset as usize, 0);
        put_words(&mut out, codebook);
    }
    if let Some(pages) = pages {
        out.resize(page_table as usize, 0);
        for (r, (row, e)) in pages.iter().zip(&entries).enumerate() {
            let mut row = *row;
            row.fill_ranges(e, &sections);
            match compact {
                Some(c) => {
                    row.compact = c.heads[r];
                    put_words(&mut out, &row.to_words_compact());
                }
                None => put_words(&mut out, &row.to_words()),
            }
        }
    }
    if !compact_blob.is_empty() {
        out.resize(compact_table as usize, 0);
        out.extend_from_slice(&compact_blob);
    }
    out.resize(data_start as usize, 0);
    out.extend_from_slice(&data);
    debug_assert_eq!(out.len() as u64 % PAGE, 0);
    Ok((out, cpca_stats))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(b.get(at..at + 4).ok_or_else(|| anyhow!(".athc v3 too short"))?.try_into().unwrap()))
}
fn u64_at(b: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(b.get(at..at + 8).ok_or_else(|| anyhow!(".athc v3 too short"))?.try_into().unwrap()))
}
fn f32_at(b: &[u8], at: usize) -> Result<f32> {
    Ok(f32::from_bits(u32_at(b, at)?))
}

/// A v3 file's tables, from its first bytes (through the block index).
pub fn parse_v3(bytes: &[u8]) -> Result<V3Layout> {
    if u32_at(bytes, 0)? != ATH3_MAGIC {
        bail!("not an .athc v3 (no ATH3 magic)");
    }
    if u32_at(bytes, 4)? != V3_VERSION {
        bail!("not an .athc v3 (version {})", u32_at(bytes, 4)?);
    }
    let w = |k: usize| u32_at(bytes, 4 * k);
    let f3 = |at: usize| -> Result<[f32; 3]> { Ok([f32_at(bytes, at)?, f32_at(bytes, at + 4)?, f32_at(bytes, at + 8)?]) };
    let header = AthcHeader {
        version: 2,
        flags: w(2)?,
        count: w(3)?,
        chunk_splats: w(4)?,
        chunks: w(5)?,
        levels: w(6)?,
        finest_groups: w(7)?,
        rest_per_colour: w(8)?,
        sh_words: w(9)?,
        bounds_lo: f3(64)?,
        extent: f32_at(bytes, 76)?,
        bounds_min: f3(80)?,
        bounds_max: f3(92)?,
        ..Default::default()
    };
    let extra = ExtraHeader {
        transfer_count: w(10)?,
        shadow_words: w(11)?,
        pbr_words: w(12)?,
        lobes_words: w(13)?,
        transfer_words: w(14)?,
        curvature_words: u32_at(bytes, 108)?,
        skin_influences: u32_at(bytes, 144)?,
        skin_gradient_words: u32_at(bytes, 148)?,
    };
    if extra.skin_influences > 16
        || extra.skin_gradient_words != 0 && extra.skin_gradient_words + 1 != extra.skin_influences
    {
        bail!(".athc v3: skin of {} influences and {} gradient words", extra.skin_influences, extra.skin_gradient_words);
    }
    let skeleton_offset = u64_at(bytes, 152)?;
    if extra.curvature_words != 0 && extra.curvature_words != 2 {
        bail!(".athc v3: curvature of {} words a splat", extra.curvature_words);
    }
    let section_count = w(15)? as usize;
    let block_count = u32_at(bytes, 104)? as usize;
    let section_table = u64_at(bytes, 112)? as usize;
    let block_index = u64_at(bytes, 120)? as usize;
    let starts_offset = u64_at(bytes, 128)?;
    if header.flags & !crate::athc::KNOWN_FLAGS != 0 {
        bail!(".athc v3: unknown flag bits {:#x}", header.flags & !crate::athc::KNOWN_FLAGS);
    }
    if block_count != (header.levels + header.chunks) as usize {
        bail!(".athc v3: {} blocks for {} levels and {} chunks", block_count, header.levels, header.chunks);
    }
    let mut sections = Vec::with_capacity(section_count);
    for k in 0..section_count {
        let at = section_table + SECTION_ENTRY_BYTES * k;
        let code = u32_at(bytes, at)?;
        let id = SectionId::from_code(code)
            .ok_or_else(|| anyhow!(".athc v3: unknown section {:?}", code.to_le_bytes().map(|b| b as char)))?;
        sections.push(Section {
            id,
            tier: u32_at(bytes, at + 4)?,
            encoding: u32_at(bytes, at + 8)?,
            compression: u32_at(bytes, at + 12)?,
            words: u32_at(bytes, at + 16)?,
        });
    }
    // The compact tier (athc_compact) is not implied by the header: it is
    // checked on its own, after the rest.
    let compact_section = sections.iter().position(|s| s.id == SectionId::Compact);
    if let Some(k) = compact_section {
        let s = &sections[k];
        if k + 1 != sections.len() || s.tier != 4 || !(s.words as usize * 4 == crate::athc_compact::NODE_BYTES || s.words as usize * 4 == crate::athc_compact::NODE_BYTES_SKINNED || s.words as usize * 4 == crate::athc_compact::NODE_BYTES_V2 || s.words as usize * 4 == crate::athc_compact::V1_NODE_BYTES) || !(s.encoding == 0 || s.encoding == ENCODING_COMPACT_RUNS) {
            bail!(".athc v3: a compact section of {} words, tier {}, encoding {}, not last", s.words, s.tier, s.encoding);
        }
    }
    let implied = &sections[..compact_section.unwrap_or(sections.len())];
    let same = |expected: Vec<Section>| {
        expected.len() == implied.len()
            && expected.iter().zip(implied).all(|(e, s)| e.id == s.id && e.words == s.words && e.tier == s.tier)
    };
    if !same(sections_of(&header, &extra, COMPRESSION_NONE))
        && !same(legacy_sections_of(&header, &extra, COMPRESSION_NONE))
    {
        bail!(".athc v3: its sections are not those its header implies");
    }
    if let Some(s) = sections.iter().find(|s| (s.encoding > MAX_ENCODING && s.id != SectionId::Compact) || s.compression > COMPRESSION_GZIP) {
        bail!(".athc v3: section {:?} has encoding {} / compression {} this reader does not know", s.id, s.encoding, s.compression);
    }
    let entry = BLOCK_ENTRY_HEAD + BLOCK_ENTRY_PER_SECTION * section_count;
    let mut blocks = Vec::with_capacity(block_count);
    for b in 0..block_count {
        let at = block_index + entry * b;
        let mut spans = Vec::with_capacity(section_count);
        for k in 0..section_count {
            let s = at + BLOCK_ENTRY_HEAD + BLOCK_ENTRY_PER_SECTION * k;
            spans.push(SectionSpan { offset: u64_at(bytes, s)?, stored: u32_at(bytes, s + 8)?, raw: u32_at(bytes, s + 12)? });
        }
        blocks.push(BlockEntry {
            kind: u32_at(bytes, at)?,
            level: u32_at(bytes, at + 4)?,
            first: u32_at(bytes, at + 8)?,
            n: u32_at(bytes, at + 12)?,
            sphere: [f32_at(bytes, at + 16)?, f32_at(bytes, at + 20)?, f32_at(bytes, at + 24)?, f32_at(bytes, at + 28)?],
            spans,
        });
    }
    // A header of 176 bytes or more carries the occlusion codebook's offset
    // and entries at 160.
    let mut occlusion_codebook = Vec::new();
    if section_table >= V3_HEADER_BYTES + 16 {
        let (at, entries) = (u64_at(bytes, 160)? as usize, u32_at(bytes, 168)? as usize);
        if at != 0 {
            occlusion_codebook = (0..entries * crate::athc::OCCLUSION_WORDS)
                .map(|k| u32_at(bytes, at + 4 * k))
                .collect::<Result<Vec<_>>>()?;
        }
    }
    // A paged tree's page table: its offset, rows and words a row at 176.
    let mut pages = Vec::new();
    if header.flags & crate::athc::FLAG_PAGED != 0 {
        if section_table < V3_HEADER_BYTES + 32 {
            bail!(".athc v3: a paged tree's header has no page table");
        }
        let (at, rows, words) = (u64_at(bytes, 176)? as usize, u32_at(bytes, 184)? as usize, u32_at(bytes, 188)? as usize);
        if rows != block_count || words < crate::athc_pages::PAGE_ROW_WORDS || header.levels != 0 {
            bail!(".athc v3: a page table of {rows} rows of {words} words for {block_count} blocks");
        }
        let read = words.min(crate::athc_pages::PAGE_ROW_WORDS_COMPACT);
        for r in 0..rows {
            let row: Vec<u32> = (0..read).map(|k| u32_at(bytes, at + 4 * (r * words + k))).collect::<Result<_>>()?;
            pages.push(crate::athc_pages::PageRow::from_words(&row));
        }
        if compact_section.is_some() && words < crate::athc_pages::PAGE_ROW_WORDS_COMPACT {
            bail!(".athc v3: a compact tier with page rows of {words} words");
        }
        if blocks.iter().any(|b| b.kind != BLOCK_PAGE) {
            bail!(".athc v3: a paged tree's blocks are all pages");
        }
    }
    // The compact tier's tables: offset and bytes at 192.
    let mut compact_table = [0u64; 2];
    if compact_section.is_some() {
        if section_table < V3_HEADER_BYTES + 48 {
            bail!(".athc v3: a compact tier without its tables");
        }
        compact_table = [u64_at(bytes, 192)?, u32_at(bytes, 200)? as u64];
    }
    Ok(V3Layout { header, extra, sections, blocks, starts_offset, skeleton_offset, occlusion_codebook, pages, compact_table })
}

/// One block's elements from its sections' bytes (`raw[k]`: section k,
/// uncompressed; sections of a higher tier may be missing, and are then
/// left empty in the block).
pub fn block_from_sections(layout: &V3Layout, n: usize, raw: &[Option<Vec<u8>>]) -> Result<AthcBlock> {
    let (h, x) = (&layout.header, &layout.extra);
    let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect() };
    let mut block = AthcBlock { n, ..Default::default() };
    // The transfer's sections, as rows of their words.
    let mut parts: Vec<(usize, Vec<u32>)> = Vec::new();
    for (s, bytes) in layout.sections.iter().zip(raw) {
        let Some(bytes) = bytes else { continue };
        if bytes.len() != n * s.words as usize * 4 {
            bail!(".athc v3: section {:?} holds {} bytes for {} elements", s.id, bytes.len(), n);
        }
        let v = words(bytes);
        match s.id {
            SectionId::Core => {
                block.positions = v[..4 * n].iter().map(|&w| f32::from_bits(w)).collect();
                block.shape = v[4 * n..8 * n].to_vec();
                block.tail = v[8 * n..9 * n].to_vec();
            }
            SectionId::Sh => block.sh = v,
            // All 0 (a chunk's): none.
            SectionId::LodSize => {
                if v.iter().any(|&w| w != 0) {
                    block.lod_size = v.into_iter().map(f32::from_bits).collect();
                }
            }
            SectionId::LodError => {
                if v.iter().any(|&w| w != 0) {
                    block.lod_error = v;
                }
            }
            SectionId::Occlusion => {
                if v.iter().any(|&w| w != 0) {
                    block.occlusion = v;
                }
            }
            SectionId::LodMass => {
                if v.iter().any(|&w| w != 0) {
                    block.lod_mass = v;
                }
            }
            SectionId::TransferDirect | SectionId::TransferIndirect | SectionId::TransferField => {
                parts.push((s.words as usize, v))
            }
            SectionId::Tree => block.tree = v,
            SectionId::Shadow => block.shadow_bits = v,
            SectionId::Curvature => block.curvature = v,
            SectionId::Skin => block.skin = v,
            // The compact tier is not a stream of the cloud.
            SectionId::Compact => {}
            SectionId::Material => {
                let mut at = 0;
                let mut take = |on: bool, per: u32| -> Vec<u32> {
                    if !on {
                        return Vec::new();
                    }
                    let out = v[at..at + n * per as usize].to_vec();
                    at += n * per as usize;
                    out
                };
                block.normals = take(h.has(FLAG_NORMALS), 1);
                block.emission = take(h.has(FLAG_EMISSION), 1);
                block.pbr = take(x.pbr_words > 0, x.pbr_words);
                block.lobes = take(x.lobes_words > 0, x.lobes_words);
            }
        }
    }
    // Joined per element; the sections present are a prefix of the three
    // (`Want`), so the row is a prefix of the transfer's.
    if !parts.is_empty() {
        let per: usize = parts.iter().map(|(w, _)| w).sum();
        let mut transfer = Vec::with_capacity(n * per);
        for e in 0..n {
            for (w, v) in &parts {
                transfer.extend_from_slice(&v[e * w..(e + 1) * w]);
            }
        }
        block.transfer = transfer;
    }
    Ok(block)
}

// --- ATHV pages of sections: what the browser pages a v3 file with --------

/// An ATHV page (athc.rs `athv_head`) of kind 2: one block's sections as
/// they are stored, for the decoder to put together.
///
/// ```text
/// 0    "ATHV"   4 kind 2   8 base   12 n
/// 16   the cloud's v2 FileHeader and ExtraHeader (136 bytes; `V3Layout::v2_headers`)
/// 152  decode flags (ATHV_KEEP_LINEAR)
/// 156  transfer values kept (`Want::transfer_values`)
/// 160  m, then m entries: section code, compression (low 16 bits) and
///      encoding (high 16 bits), stored bytes, raw bytes
///      the m sections' stored bytes, one after the other
/// ```
///
/// Sections may be any of the block's; the decoder keeps what `Want` they
/// make (material with `MATL`, the relight streams with `SHAD`) and reads the
/// transfer as the form at 156.
pub const ATHV_SECTIONS: u32 = 2;

impl V3Layout {
    /// The 136 bytes of v2 headers (FileHeader, ExtraHeader) of this cloud,
    /// as an ATHV head carries them. Table offsets are 0: a page has none.
    pub fn v2_headers(&self) -> Vec<u8> {
        let mut h = self.header;
        h.version = if h.flags != 0 { 2 } else { 1 };
        let mut out = h.to_bytes().to_vec();
        out.extend_from_slice(&self.extra.to_bytes());
        out
    }
}

/// A kind-2 ATHV page of `n` elements at virtual `base` from stored sections
/// (`(section, stored bytes, raw bytes)`), as the browser builds one.
pub fn athv_sections_page(
    headers: &[u8],
    base: u32,
    n: u32,
    flags: u32,
    transfer_values: u32,
    parts: &[(&Section, &[u8], u32)],
) -> Vec<u8> {
    let mut out = crate::athc::athv_head(ATHV_SECTIONS, base, n, headers);
    out[152..156].copy_from_slice(&flags.to_le_bytes());
    out[156..160].copy_from_slice(&transfer_values.to_le_bytes());
    put_words(&mut out, &[parts.len() as u32]);
    for (s, stored, raw) in parts {
        put_words(&mut out, &[s.id.code(), s.compression | s.encoding << 16, stored.len() as u32, *raw]);
    }
    for (_, stored, _) in parts {
        out.extend_from_slice(stored);
    }
    out
}

/// A kind-2 page's block, with the v2 headers of what it keeps.
pub fn read_sections_page(b: &[u8]) -> Result<(AthcHeader, ExtraHeader, AthcBlock, u32)> {
    let n = u32_at(b, 12)? as usize;
    let (h, x) = crate::athc::parse_headers(b.get(16..152).ok_or_else(|| anyhow!("ATHV page too short"))?)?;
    let flags = u32_at(b, 152)?;
    let transfer_values = u32_at(b, 156)?;
    let m = u32_at(b, 160)? as usize;
    // The page's own sections, words a element from their sizes: either
    // layout of the transfer's sections (sections_of, legacy_sections_of).
    let mut sections = Vec::with_capacity(m);
    let mut raw: Vec<Option<Vec<u8>>> = Vec::with_capacity(m);
    let mut at = 164 + 16 * m;
    let mut present = Vec::new();
    for k in 0..m {
        let e = 164 + 16 * k;
        let code = u32_at(b, e)?;
        let coding = u32_at(b, e + 4)?;
        let (compression, encoding) = (coding & 0xffff, coding >> 16);
        let stored = u32_at(b, e + 8)? as usize;
        let raw_bytes = u32_at(b, e + 12)? as usize;
        let id = SectionId::from_code(code).ok_or_else(|| anyhow!("ATHV page: unknown section {:#x}", code))?;
        if present.contains(&id) || n == 0 || raw_bytes % (4 * n) != 0 {
            bail!("ATHV page: section {} twice, or not whole words of {} elements", id.name(), n);
        }
        sections.push(Section {
            id,
            tier: id.tier(),
            encoding: ENCODING_V2_WORDS,
            compression: COMPRESSION_NONE,
            words: (raw_bytes / (4 * n)) as u32,
        });
        let data = b.get(at..at + stored).ok_or_else(|| anyhow!("ATHV page shorter than its sections"))?;
        at += stored;
        let bytes = match compression {
            COMPRESSION_NONE => data.to_vec(),
            COMPRESSION_GZIP => gunzip(data)?,
            c => bail!("ATHV page: compression {}", c),
        };
        let words = (raw_bytes / (4 * n)) as u32;
        let bytes = decode_section(&bytes, n, &section_arrays(id, words, &h, &x), encoding)?;
        if bytes.len() != raw_bytes {
            bail!("ATHV page: section {} unpacks to {} bytes, not {}", id.name(), bytes.len(), raw_bytes);
        }
        raw.push(Some(bytes));
        present.push(id);
    }
    for id in [SectionId::Core, SectionId::Sh] {
        if !present.contains(&id) {
            bail!("ATHV page without its {} section", id.name());
        }
    }
    let want = Want {
        material: present.contains(&SectionId::Material),
        transfer_values: if present.contains(&SectionId::Shadow) || x.shadow_words == 0 && present.iter().any(|s| s.is_transfer()) {
            transfer_values
        } else {
            0
        },
    };
    want.check(&x)?;
    let layout = V3Layout { header: h, extra: x, sections, ..Default::default() };
    let mut block = block_from_sections(&layout, n, &raw)?;
    let (rh, mut rx) = reduced_headers(&h, &x, want);
    // A page whose sections leave the curvature out reads without it.
    if block.curvature.is_empty() {
        rx.curvature_words = 0;
    }
    // The transfer as the form kept: the prefix of each row.
    if rx.transfer_words > 0 {
        let have = block.transfer.len() / n.max(1);
        let keep = rx.transfer_words as usize;
        if have < keep {
            bail!("ATHV page: transfer rows of {} words for a form of {}", have, keep);
        }
        if have != keep {
            block.transfer = (0..n).flat_map(|e| block.transfer[e * have..e * have + keep].to_vec()).collect();
        }
    } else {
        block.transfer.clear();
        block.shadow_bits.clear();
        block.curvature.clear();
    }
    if !want.material {
        block.normals.clear();
        block.emission.clear();
        block.pbr.clear();
        block.lobes.clear();
    }
    Ok((rh, rx, block, flags))
}

/// The paged virtual tree of a v3 cloud and its merged pages (kind 0, as
/// `athv_merged_pages` makes them for v2), from its tables (through the
/// starts) and its levels' blocks as kind-2 pages (coarsest first). The
/// pages carry the v2 headers of what those level pages keep, also returned.
pub fn athv_merged_pages_v3(
    tables: &[u8],
    levels: &[&[u8]],
) -> Result<(crate::athc::VirtualTree, Vec<Vec<u8>>, Vec<u8>)> {
    let layout = parse_v3(tables)?;
    let level_blocks: Vec<&BlockEntry> = layout.blocks.iter().filter(|b| b.kind == 0).collect();
    if levels.len() != level_blocks.len() {
        bail!(".athc v3: {} level pages for {} levels", levels.len(), level_blocks.len());
    }
    let mut header = None;
    let mut blocks = Vec::new();
    for (page, entry) in levels.iter().zip(&level_blocks) {
        if u32_at(page, 0)? != crate::athc::ATHV_MAGIC || u32_at(page, 4)? != ATHV_SECTIONS {
            bail!(".athc v3: a level page is not an ATHV page of sections");
        }
        let (h, x, block, _) = read_sections_page(page)?;
        if block.n != entry.n as usize {
            bail!(".athc v3: level {} page of {} groups, not {}", entry.level, block.n, entry.n);
        }
        if header.is_some_and(|hx| hx != (h, x)) {
            bail!(".athc v3: level pages keep different streams");
        }
        header = Some((h, x));
        blocks.push((entry.level, block));
    }
    let (h, x) = header.unwrap_or((layout.header, layout.extra));
    let at = layout.starts_offset as usize;
    let starts = (0..layout.header.finest_groups as usize)
        .map(|g| u32_at(tables, at + 4 * g))
        .collect::<Result<Vec<_>>>()?;
    let file = AthcFile { header: h, extra: x, levels: blocks, starts, chunks: Vec::new(), occlusion_codebook: Vec::new() };
    let mut headers = h.to_bytes().to_vec();
    headers.extend_from_slice(&x.to_bytes());
    let (tree, pages) = crate::athc::merged_pages_of(&file, &headers)?;
    Ok((tree, pages, headers))
}

/// The bytes of a v3 file a pager reads before any block: the header, the
/// section table, the block index and the starts.
pub fn tables_bytes(bytes: &[u8]) -> Result<u64> {
    if u32_at(bytes, 0)? != ATH3_MAGIC {
        bail!("not an .athc v3 (no ATH3 magic)");
    }
    u64_at(bytes, 136)
}

/// The skeleton of a skinned v3 file (`bytes` through its tables suffice:
/// `tables_bytes`), or None.
pub fn read_v3_skeleton(bytes: &[u8]) -> Result<Option<crate::athc_skin::AthcSkeleton>> {
    if u32_at(bytes, 0)? != ATH3_MAGIC {
        return Ok(None);
    }
    let at = u64_at(bytes, 152)? as usize;
    if at == 0 {
        return Ok(None);
    }
    let blob = bytes.get(at..).ok_or_else(|| anyhow!(".athc v3: the skeleton is past the end"))?;
    let n = crate::athc_skin::AthcSkeleton::blob_bytes(blob)?;
    let blob = blob.get(..n).ok_or_else(|| anyhow!(".athc v3: the skeleton is past the end"))?;
    Ok(Some(crate::athc_skin::AthcSkeleton::from_bytes(blob)?))
}

/// The bytes of the whole v3 file whose first `tables_bytes` (or more) are
/// `prefix`: the end of its last section, or of the finest groups' starts.
/// A whole-file decoder reserves this once instead of doubling its buffer
/// as the file streams in (a wasm32 heap keeps its peak).
pub fn file_bytes(prefix: &[u8]) -> Result<u64> {
    let layout = parse_v3(prefix)?;
    let mut end = layout.starts_offset + 4 * layout.header.finest_groups as u64;
    for b in &layout.blocks {
        for span in &b.spans {
            end = end.max(span.offset + span.stored as u64);
        }
    }
    // A skinned cloud's skeleton sits after the starts (athc_skin).
    if layout.skeleton_offset != 0 {
        let at = layout.skeleton_offset as usize;
        let blob = prefix.get(at..).ok_or_else(|| anyhow!(".athc v3: the skeleton is past the prefix"))?;
        end = end.max(layout.skeleton_offset + crate::athc_skin::AthcSkeleton::blob_bytes(blob)? as u64);
    }
    Ok(end)
}

/// v3 bytes (the whole file) back to the v2 cloud.
pub fn read_v3(bytes: &[u8]) -> Result<AthcFile> {
    let layout = parse_v3(bytes)?;
    let mut levels = Vec::new();
    let mut chunks = Vec::new();
    for b in &layout.blocks {
        let raw = layout
            .sections
            .iter()
            .zip(&b.spans)
            .map(|(s, span)| {
                // The compact tier is no stream of the cloud (athc_compact).
                if s.id == SectionId::Compact {
                    return Ok(None);
                }
                let stored = bytes
                    .get(span.offset as usize..span.offset as usize + span.stored as usize)
                    .ok_or_else(|| anyhow!(".athc v3: a section past the end"))?;
                let raw = if s.compression == COMPRESSION_GZIP { gunzip(stored)? } else { stored.to_vec() };
                let raw = decode_section(&raw, b.n as usize, &section_arrays(s.id, s.words, &layout.header, &layout.extra), s.encoding)?;
                if raw.len() != span.raw as usize {
                    bail!(".athc v3: section {:?} unpacks to {} bytes, not {}", s.id, raw.len(), span.raw);
                }
                Ok(Some(raw))
            })
            .collect::<Result<Vec<_>>>()?;
        let block = block_from_sections(&layout, b.n as usize, &raw)?;
        if b.kind == BLOCK_LEVEL {
            levels.push((b.level, block));
        } else {
            chunks.push(block);
        }
    }
    let at = layout.starts_offset as usize;
    let starts = (0..layout.header.finest_groups as usize)
        .map(|g| u32_at(bytes, at + 4 * g))
        .collect::<Result<Vec<_>>>()?;
    Ok(AthcFile { header: layout.header, extra: layout.extra, levels, starts, chunks, occlusion_codebook: layout.occlusion_codebook })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_CARDS: &[u8] = include_bytes!("../../../test/fixtures/athc/two_cards.athc");
    const EVERY: &[u8] = include_bytes!("../../../test/fixtures/athc/every_stream.athc");

    #[test]
    fn v2_to_v3_and_back_is_the_same_file() {
        for (name, v2) in [("two_cards", TWO_CARDS), ("every_stream", EVERY)] {
            for compression in [COMPRESSION_NONE, COMPRESSION_GZIP] {
                for encoding in 0..=MAX_LOSSLESS_ENCODING {
                    let file = AthcFile::read(v2).unwrap();
                    let v3 = write_v3_encoded(&file, compression, &|_| encoding).unwrap();
                    assert_eq!(&v3[..4], b"ATH3");
                    assert_eq!(v3.len() as u64 % PAGE, 0);
                    assert!(parse_v3(&v3).unwrap().sections.iter().all(|s| s.encoding == encoding));
                    let back = read_v3(&v3).unwrap().write().unwrap();
                    assert!(back == v2, "{name} (compression {compression}, encoding {encoding}) did not come back byte for byte");
                }
            }
        }
    }

    #[test]
    fn file_bytes_reads_the_size_from_the_tables() {
        for v2 in [TWO_CARDS, EVERY] {
            let file = AthcFile::read(v2).unwrap();
            for compression in [COMPRESSION_NONE, COMPRESSION_GZIP] {
                let v3 = write_v3(&file, compression).unwrap();
                let tables = tables_bytes(&v3).unwrap() as usize;
                let end = file_bytes(&v3[..tables]).unwrap();
                // The file is padded to whole pages after its last bytes.
                assert!(end <= v3.len() as u64 && v3.len() as u64 - end < PAGE, "{end} vs {}", v3.len());
            }
        }
    }

    #[test]
    fn a_tier_is_one_range_of_a_block() {
        let file = AthcFile::read(EVERY).unwrap();
        let v3 = write_v3(&file, COMPRESSION_NONE).unwrap();
        let layout = parse_v3(&v3).unwrap();
        let ids: Vec<SectionId> = layout.sections.iter().map(|s| s.id).collect();
        use SectionId::*;
        assert_eq!(ids, [Core, Sh, Material, Shadow, TransferDirect, TransferIndirect, TransferField]);
        // 112 values: 16 direct (8 words), 48 indirect (24), 48 of field (24).
        assert_eq!(layout.sections.iter().map(|s| s.words).collect::<Vec<_>>(), [9, 23, 6, 8, 8, 24, 24]);
        assert_eq!(layout.sections.iter().map(|s| s.tier).collect::<Vec<_>>(), [1, 1, 2, 3, 3, 3, 3]);
        for b in &layout.blocks {
            assert_eq!(b.spans[0].offset % PAGE, 0, "every block on its own page");
            let (start, len) = b.tier_range(&layout.sections, 1);
            assert_eq!(start, b.spans[0].offset);
            assert_eq!(len, (b.n as u64) * (9 + 23) * 4, "tier 1: core and harmonics only");
            let (_, material) = b.tier_range(&layout.sections, 2);
            assert_eq!(material, (b.n as u64) * (9 + 23 + 6) * 4);
            let (_, all) = b.tier_range(&layout.sections, 3);
            assert_eq!(all, (b.n as u64) * (9 + 23 + 6 + 8 + 8 + 24 + 24) * 4);
            // A tier-1 reader decodes the block from its prefix alone.
            let prefix = &v3[start as usize..(start + len) as usize];
            let mut raw: Vec<Option<Vec<u8>>> = vec![None; layout.sections.len()];
            let mut at = 0;
            for k in 0..2 {
                let n = b.spans[k].raw as usize;
                raw[k] = Some(prefix[at..at + n].to_vec());
                at += n;
            }
            let block = block_from_sections(&layout, b.n as usize, &raw).unwrap();
            assert_eq!(block.positions.len(), 4 * b.n as usize);
            assert!(block.transfer.is_empty() && block.pbr.is_empty());
            // The relight streams of any form are one range after the material.
            for form in transfer_forms(112) {
                let picks = wanted_sections(&layout.sections, &layout.extra, Want { material: false, transfer_values: form });
                let relight: Vec<usize> = picks.into_iter().filter(|&k| layout.sections[k].tier == 3).collect();
                let (from, bytes) = b.range_of(&relight);
                assert_eq!(from, b.spans[3].offset);
                assert_eq!(bytes, (b.n as u64) * (8 + form.div_ceil(2) as u64) * 4, "form {form}");
            }
        }
        // Chunks know where they are.
        let chunk = layout.blocks.iter().find(|b| b.kind == 1).unwrap();
        assert!(chunk.sphere[3] > 0.0);
    }

    #[test]
    fn transfer_forms_are_layout_prefixes() {
        assert_eq!(transfer_forms(112), [16, 64, 112]);
        assert_eq!(transfer_forms(84), [9, 36, 84]);
        assert_eq!(transfer_forms(64), [16, 64]);
        assert_eq!(transfer_forms(36), [9, 36]);
        assert_eq!(transfer_forms(16), [16]);
        assert_eq!(transfer_forms(10), [10]);
        assert_eq!(transfer_split_words(112), [8, 32, 56]);
        assert_eq!(transfer_split_words(84), [5, 18, 42]);
        assert_eq!(transfer_split_words(36), [5, 18, 18]);
        assert_eq!(transfer_split_words(10), [5, 5, 5]);
    }

    /// Each stored section of block `b`, as a kind-2 page part.
    fn parts<'a>(v3: &'a [u8], layout: &'a V3Layout, b: &BlockEntry, picks: &[usize]) -> Vec<(&'a Section, &'a [u8], u32)> {
        picks
            .iter()
            .map(|&k| {
                let span = b.spans[k];
                (&layout.sections[k], &v3[span.offset as usize..span.offset as usize + span.stored as usize], span.raw)
            })
            .collect()
    }

    #[test]
    fn cpca_changes_the_transfer_alone_and_pages_like_the_rest() {
        const TX: &[u8] = include_bytes!("../../../test/fixtures/athc/pawn_top_tx.cpca.athc");
        const TX_REF: &[u8] = include_bytes!("../../../test/fixtures/athc/pawn_top_tx.cpca.ref.athc");
        // The fixture reads as its losslessly written decode.
        let (cpca, reference) = (read_v3(TX).unwrap(), read_v3(TX_REF).unwrap());
        assert_eq!(cpca.write().unwrap(), reference.write().unwrap());
        assert!(parse_v3(TX).unwrap().sections.iter().all(|s| s.encoding == ENCODING_CPCA || !s.id.is_transfer()));
        // Written again: only the transfer moves, within the budget.
        let o = crate::athc_cpca::CpcaOptions { clusters: 8, coeffs: 48, rel_mse: 1e-4, force: true, gzip: true };
        let (v3, stats) = write_v3_cpca(&reference, COMPRESSION_GZIP, &|_| ENCODING_BYTE_PLANES, &o, None).unwrap();
        assert_eq!(stats.iter().map(|s| s.id).collect::<Vec<_>>(), [SectionId::TransferDirect, SectionId::TransferIndirect, SectionId::TransferField]);
        assert!(stats.iter().all(|s| s.blocks > 0 && s.rel_mse() <= 1e-4), "{stats:?}");
        let back = read_v3(&v3).unwrap();
        let blocks = |f: &AthcFile| f.levels.iter().map(|(_, b)| b.clone()).chain(f.chunks.iter().cloned()).collect::<Vec<_>>();
        for (a, b) in blocks(&reference).iter().zip(blocks(&back).iter()) {
            assert_eq!(a.transfer.len(), b.transfer.len());
            let strip = |x: &AthcBlock| AthcBlock { transfer: Vec::new(), ..x.clone() };
            assert_eq!(strip(a), strip(b));
        }
        // A kind-2 page of a CPCA block, every transfer form: the prefix.
        let layout = parse_v3(&v3).unwrap();
        let headers = layout.v2_headers();
        let b = layout.blocks.iter().find(|b| b.kind == 1).unwrap();
        let chunk = &back.chunks[0];
        for values in transfer_forms(layout.extra.transfer_count) {
            let want = Want { material: true, transfer_values: values };
            let picks = wanted_sections(&layout.sections, &layout.extra, want);
            let page = athv_sections_page(&headers, 65536, b.n, 0, values, &parts(&v3, &layout, b, &picks));
            let (_, _, block, _) = read_sections_page(&page).unwrap();
            let (keep, tw) = (values.div_ceil(2) as usize, layout.extra.transfer_words as usize);
            let expect: Vec<u32> = (0..chunk.n).flat_map(|e| chunk.transfer[e * tw..e * tw + keep].to_vec()).collect();
            assert_eq!(block.transfer, expect, "{values}");
        }
        // CPCA is for the transfer only.
        assert!(write_v3_encoded(&reference, COMPRESSION_NONE, &|_| ENCODING_CPCA).is_err());
    }

    #[test]
    fn a_page_of_sections_is_the_chunk_it_keeps() {
        let file = AthcFile::read(EVERY).unwrap();
        for (compression, encoding) in
            [COMPRESSION_NONE, COMPRESSION_GZIP].into_iter().flat_map(|c| (0..=MAX_LOSSLESS_ENCODING).map(move |e| (c, e)))
        {
            let v3 = write_v3_encoded(&file, compression, &|_| encoding).unwrap();
            let layout = parse_v3(&v3).unwrap();
            let headers = layout.v2_headers();
            let (b, chunk) = (layout.blocks.iter().find(|b| b.kind == 1).unwrap(), &file.chunks[0]);
            for want in [
                Want::default(),
                Want { material: true, transfer_values: 0 },
                Want { material: false, transfer_values: 16 },
                Want { material: true, transfer_values: 64 },
                Want::all(&layout.extra),
            ] {
                let picks = wanted_sections(&layout.sections, &layout.extra, want);
                let page = athv_sections_page(&headers, 65536, b.n, 0, want.transfer_values, &parts(&v3, &layout, b, &picks));
                let (h, x, block, _) = read_sections_page(&page).unwrap();
                assert_eq!((h, x), reduced_headers(&layout.header, &layout.extra, want), "{want:?}");
                assert_eq!(block.positions, chunk.positions);
                assert_eq!(block.sh, chunk.sh);
                assert_eq!(block.tail, chunk.tail);
                assert_eq!(!block.pbr.is_empty(), want.material);
                if want.material {
                    assert_eq!((&block.normals, &block.lobes), (&chunk.normals, &chunk.lobes));
                }
                let keep = want.transfer_values.div_ceil(2) as usize;
                let tw = layout.extra.transfer_words as usize;
                let expect: Vec<u32> = (0..chunk.n).flat_map(|e| chunk.transfer[e * tw..e * tw + keep].to_vec()).collect();
                assert_eq!(block.transfer, expect, "{want:?}");
                assert_eq!(block.shadow_bits.is_empty(), want.transfer_values == 0);
                // The decoder's v2 reading of the same block agrees.
                let mut v2 = Vec::new();
                block.write(&mut v2);
                assert_eq!(crate::athc::AthcBlock::read(&v2, block.n, &h, &x).unwrap(), block);
            }
            // Without its core it is not a page.
            let page = athv_sections_page(&headers, 0, b.n, 0, 0, &parts(&v3, &layout, b, &[1]));
            assert!(read_sections_page(&page).is_err());
        }
    }

    #[test]
    fn files_of_the_first_layout_still_read_and_page() {
        let file = AthcFile::read(EVERY).unwrap();
        let v3 = write_v3_as(&file, COMPRESSION_GZIP, true, &|_| ENCODING_V2_WORDS).unwrap();
        let layout = parse_v3(&v3).unwrap();
        use SectionId::*;
        let ids: Vec<SectionId> = layout.sections.iter().map(|s| s.id).collect();
        assert_eq!(ids, [Core, Sh, TransferDirect, TransferIndirect, Shadow, Material]);
        assert!(read_v3(&v3).unwrap().write().unwrap() == EVERY);
        let headers = layout.v2_headers();
        let (b, chunk) = (layout.blocks.iter().find(|b| b.kind == 1).unwrap(), &file.chunks[0]);
        for values in [16, 64, 112] {
            let want = Want { material: true, transfer_values: values };
            let picks = wanted_sections(&layout.sections, &layout.extra, want);
            let page = athv_sections_page(&headers, 0, b.n, 0, values, &parts(&v3, &layout, b, &picks));
            let (_, x, block, _) = read_sections_page(&page).unwrap();
            assert_eq!(x.transfer_count, values);
            let keep = values.div_ceil(2) as usize;
            let expect: Vec<u32> = (0..chunk.n).flat_map(|e| chunk.transfer[e * 56..e * 56 + keep].to_vec()).collect();
            assert_eq!(block.transfer, expect);
            assert_eq!(block.pbr, chunk.pbr);
        }
    }

    #[test]
    fn merged_pages_from_levels_match_v2() {
        for v2 in [TWO_CARDS, EVERY] {
            let file = AthcFile::read(v2).unwrap();
            let layout2 = crate::athc::AthcLayout::parse(v2, v2.len() as u64).unwrap();
            let (tree2, pages2) = crate::athc::athv_merged_pages(&v2[..layout2.levels_end() as usize], v2.len() as u64).unwrap();
            let v3 = write_v3(&file, COMPRESSION_GZIP).unwrap();
            let layout = parse_v3(&v3).unwrap();
            let tables = &v3[..tables_bytes(&v3).unwrap() as usize];
            let headers = layout.v2_headers();
            let all = Want::all(&layout.extra);
            let picks = wanted_sections(&layout.sections, &layout.extra, all);
            let levels: Vec<Vec<u8>> = layout
                .blocks
                .iter()
                .filter(|b| b.kind == 0)
                .map(|b| athv_sections_page(&headers, 0, b.n, 0, all.transfer_values, &parts(&v3, &layout, b, &picks)))
                .collect();
            let refs: Vec<&[u8]> = levels.iter().map(|v| &v[..]).collect();
            let (tree, pages, _) = athv_merged_pages_v3(tables, &refs).unwrap();
            assert_eq!((tree.merged, tree.splat_base), (tree2.merged, tree2.splat_base));
            assert_eq!(pages.len(), pages2.len());
            for (a, b) in pages.iter().zip(&pages2) {
                // The same page but for the head's table offsets.
                assert_eq!(a[..16], b[..16]);
                assert_eq!(a[ATHV_HEAD_END..], b[ATHV_HEAD_END..]);
            }
            // Tier 1 levels: merged pages of the splats alone.
            let core = Want::default();
            let picks = wanted_sections(&layout.sections, &layout.extra, core);
            let levels: Vec<Vec<u8>> = layout
                .blocks
                .iter()
                .filter(|b| b.kind == 0)
                .map(|b| athv_sections_page(&headers, 0, b.n, 0, 0, &parts(&v3, &layout, b, &picks)))
                .collect();
            let refs: Vec<&[u8]> = levels.iter().map(|v| &v[..]).collect();
            let (_, pages, headers) = athv_merged_pages_v3(tables, &refs).unwrap();
            let (h, x) = crate::athc::parse_headers(&headers).unwrap();
            assert_eq!(h.flags & !crate::athc::FLAG_LINEAR, 0);
            assert_eq!(x, ExtraHeader::default());
            assert!(pages[0].len() < pages2[0].len() || layout.sections.len() == 2);
        }
    }

    const ATHV_HEAD_END: usize = crate::athc::ATHV_HEAD;

    #[test]
    fn gzip_is_what_a_browser_reads() {
        let data: Vec<u8> = (0..10_000u32).flat_map(|v| (v % 251).to_le_bytes()).collect();
        let packed = gzip(&data);
        assert_eq!(&packed[..3], &[0x1f, 0x8b, 8]);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(gunzip(&packed).unwrap(), data);
    }

    #[test]
    fn byte_planes_decode_bit_identically() {
        // Odd lengths, every byte value, several arrays.
        let mut state = 0x1234_5678u32;
        for (n, arrays) in [(1usize, vec![1u32]), (7, vec![4, 4, 1]), (300, vec![1, 1, 1, 3]), (1000, vec![8]), (65, vec![2])] {
            let words: u32 = arrays.iter().sum();
            let raw: Vec<u8> = (0..n * 4 * words as usize)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state as u8
                })
                .collect();
            for encoding in 0..=MAX_LOSSLESS_ENCODING {
                let stored = encode_section(&raw, n, &arrays, encoding);
                assert_eq!(stored.len(), raw.len());
                assert_eq!(decode_section(&stored, n, &arrays, encoding).unwrap(), raw, "{n} {arrays:?} {encoding}");
            }
        }
        assert!(decode_section(&[0; 8], 1, &[1], 1).is_err());
        assert!(decode_section(&[0; 4], 1, &[1], 3).is_err());
        assert!(decode_section(&[0; 4], 1, &[1], MAX_ENCODING + 1).is_err());
    }

    #[test]
    fn the_smallest_encodings_read_back_the_same_cloud() {
        const HOOD: &[u8] = include_bytes!("../../../test/fixtures/athc/hood_t16.athc");
        for bytes in [EVERY, HOOD] {
            let file = if &bytes[..4] == b"ATH3" { read_v3(bytes).unwrap() } else { AthcFile::read(bytes).unwrap() };
            let plain = write_v3(&file, COMPRESSION_GZIP).unwrap();
            let (v3, chosen) = write_v3_smallest(&file, COMPRESSION_GZIP).unwrap();
            assert!(v3.len() <= plain.len() + PAGE as usize * (file.levels.len() + file.chunks.len()));
            let layout = parse_v3(&v3).unwrap();
            for (s, (id, e)) in layout.sections.iter().zip(&chosen) {
                assert_eq!((s.id, s.encoding), (*id, *e));
            }
            // Bit for bit: the cloud read back writes the same plain file.
            assert!(write_v3(&read_v3(&v3).unwrap(), COMPRESSION_GZIP).unwrap() == plain);
        }
    }
}
