//! A C ABI over spark-lib's compact paged LoD cut (thread DG, for
//! openFXplayer's Argonaut port): the same reader, packer and traversal as
//! the browser (spark_lib::compact_pool, spark_lib::lod_cut), bit for bit.
//! The header is include/spark_lodcut.h (written by hand: keep the two in
//! step).
//!
//! Conventions: functions returning `int` give 0 on success and -1 on
//! failure, with the message in `lc_last_error()` (this thread's, valid
//! until its next failing call). Handles are opaque; a pool keeps what it
//! needs of its pieces (they may be freed after `lc_pool_new`). A pool is
//! not thread-safe: one thread at a time. Pointers a call hands out (a
//! page's raw bytes, a cut's arrays) stay valid until the next call on the
//! same handle, or its free.

#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::io::{Read, Seek, SeekFrom};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use spark_lib::athc_compact::{traversal_input, CompactAsset, HEAD_WORDS};
use spark_lib::compact_pool::{prefix_bytes, CompactCut, CompactPagedCut, CompactPieceFile, CompactView, Foveation, PoolTables, ViewFrustum};
use spark_lib::lod_cut::CompactQuant;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(e: impl std::fmt::Display) {
    let s = CString::new(e.to_string().replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with_borrow_mut(|l| *l = s);
}

/// Runs `f`, a panic or an error to -1 and `lc_last_error`.
fn guard(f: impl FnOnce() -> anyhow_like::Result<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_error(e);
            -1
        }
        Err(_) => {
            set_error("panic");
            -1
        }
    }
}

/// `guard` for a call returning a handle (null on failure).
fn guard_ptr<T>(f: impl FnOnce() -> anyhow_like::Result<T>) -> *mut T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => Box::into_raw(Box::new(v)),
        Ok(Err(e)) => {
            set_error(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_error("panic");
            std::ptr::null_mut()
        }
    }
}

mod anyhow_like {
    pub type Result<T> = std::result::Result<T, String>;
}

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

unsafe fn path_of(p: *const c_char) -> anyhow_like::Result<String> {
    if p.is_null() {
        return Err("null path".into());
    }
    Ok(unsafe { CStr::from_ptr(p) }.to_str().map_err(err)?.to_owned())
}

unsafe fn slice<'a, T>(p: *const T, n: usize) -> anyhow_like::Result<&'a [T]> {
    if n == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err("null pointer".into());
    }
    Ok(unsafe { std::slice::from_raw_parts(p, n) })
}

unsafe fn slice_mut<'a, T>(p: *mut T, n: usize) -> anyhow_like::Result<&'a mut [T]> {
    if p.is_null() {
        return Err("null pointer".into());
    }
    Ok(unsafe { std::slice::from_raw_parts_mut(p, n) })
}

unsafe fn get<'a, T>(p: *const T) -> anyhow_like::Result<&'a T> {
    unsafe { p.as_ref() }.ok_or_else(|| "null handle".to_string())
}

unsafe fn get_mut<'a, T>(p: *mut T) -> anyhow_like::Result<&'a mut T> {
    unsafe { p.as_mut() }.ok_or_else(|| "null handle".to_string())
}

/// This thread's last error message ("" none).
#[no_mangle]
pub extern "C" fn lc_last_error() -> *const c_char {
    LAST_ERROR.with_borrow(|l| l.as_ptr())
}

// ------------------------------------------------------------------ assets

/// An asset table (`.cmpa`).
pub struct LcAsset(Arc<CompactAsset>);

#[no_mangle]
pub unsafe extern "C" fn lc_asset_from_bytes(bytes: *const u8, len: usize) -> *mut LcAsset {
    guard_ptr(|| Ok(LcAsset(Arc::new(CompactAsset::from_bytes(unsafe { slice(bytes, len) }?).map_err(err)?))))
}

#[no_mangle]
pub unsafe extern "C" fn lc_asset_open(path: *const c_char) -> *mut LcAsset {
    guard_ptr(|| {
        let b = std::fs::read(unsafe { path_of(path) }?).map_err(err)?;
        Ok(LcAsset(Arc::new(CompactAsset::from_bytes(&b).map_err(err)?)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lc_asset_free(a: *mut LcAsset) {
    if !a.is_null() {
        drop(unsafe { Box::from_raw(a) });
    }
}

/// The asset's occlusion codebook (8 words an entry; *words 0: none) and
/// its box (min xyz, max xyz).
#[no_mangle]
pub unsafe extern "C" fn lc_asset_occlusion(a: *const LcAsset, words: *mut usize, bounds: *mut f32) -> *const u32 {
    match unsafe { a.as_ref() } {
        Some(a) => {
            if let Some(w) = unsafe { words.as_mut() } {
                *w = a.0.occlusion.len();
            }
            if !bounds.is_null() {
                unsafe { std::ptr::copy_nonoverlapping(a.0.occlusion_box.as_ptr(), bounds, 6) };
            }
            a.0.occlusion.as_ptr()
        }
        None => std::ptr::null(),
    }
}

// ------------------------------------------------------------------ pieces

/// A paged .athc piece: its layout and tables, the file it reads pages from.
pub struct LcPiece {
    file: Arc<CompactPieceFile>,
    path: Option<String>,
    raw: Vec<u8>,
    /// CMPT's version word, the prefix's bytes.
    version: u32,
    prefix: u64,
}

/// What a piece's tables say (CMPT, resolved against the asset).
#[repr(C)]
pub struct LcPieceInfo {
    pub pages: u32,
    /// CMPT's version (2, or 3: cones and occlusion indices).
    pub version: u32,
    pub clusters: u32,
    pub normal_bits: u32,
    pub weight_bits: u32,
    pub linear: u32,
    pub curvature: u32,
    pub skinned: u32,
    pub has_zonal: u32,
    pub zonal: [f32; 3],
    /// The asset's basis the piece uses, and the arrays it takes from the
    /// asset (TABLE_ASSET_*: 4 basis, 8 dictionary, 16 materials, 32 occlusion).
    pub basis_index: u32,
    pub asset_flags: u32,
    pub asset_id: u64,
    /// Dictionary entries (8 words), materials (4 words), basis words.
    pub codebook_entries: u32,
    pub materials: u32,
    pub basis_words: u32,
    /// The CMPC section: gzipped, CMPC v4 runs.
    pub compressed: u32,
    pub runs: u32,
    /// The bytes of the file's prefix (what open reads).
    pub prefix_bytes: u64,
    /// The header's constants (CNST): present, and the refractive index as
    /// stored (NaN when absent; lc_piece_ior).
    pub has_constants: u32,
    pub ior: f32,
}

/// A row of the page table (athc_pages PageRow) with its compact head.
#[repr(C)]
pub struct LcPageRow {
    pub band: u32,
    pub count: u32,
    pub first: u32,
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub eps_max: f32,
    pub eps_min: f32,
    pub offset: u64,
    pub tier_bytes: [u32; 3],
    pub tier4_bytes: u32,
    /// The page's compact head (its quantization box first).
    pub head: [u32; 12],
    /// Its CMPC span in the file.
    pub cmpc_offset: u64,
    pub cmpc_stored: u32,
}

fn open_piece(prefix: &[u8], asset: *const LcAsset, path: Option<String>) -> anyhow_like::Result<LcPiece> {
    let asset = unsafe { asset.as_ref() }.map(|a| a.0.clone());
    let file = CompactPieceFile::open(prefix, asset.as_deref()).map_err(err)?;
    let at = file.layout.compact_table[0] as usize + 4;
    let version = u32::from_le_bytes(prefix[at..at + 4].try_into().map_err(err)?);
    Ok(LcPiece { file: Arc::new(file), path, raw: Vec::new(), version, prefix: prefix.len() as u64 })
}

/// Opens a piece from its path (reads only its prefix; pages are read by
/// `lc_piece_read_page`). `asset` may be null when the piece needs none.
#[no_mangle]
pub unsafe extern "C" fn lc_piece_open(path: *const c_char, asset: *const LcAsset) -> *mut LcPiece {
    guard_ptr(|| {
        let path = unsafe { path_of(path) }?;
        let mut f = std::fs::File::open(&path).map_err(err)?;
        let mut first = vec![0u8; 256];
        f.read_exact(&mut first).map_err(err)?;
        let n = prefix_bytes(&first).map_err(err)? as usize;
        let mut prefix = vec![0u8; n];
        f.seek(SeekFrom::Start(0)).map_err(err)?;
        f.read_exact(&mut prefix).map_err(err)?;
        open_piece(&prefix, asset, Some(path))
    })
}

/// A piece from its prefix's bytes (`lc_prefix_bytes` of its first 256);
/// its pages then come by `lc_piece_decode_page`.
#[no_mangle]
pub unsafe extern "C" fn lc_piece_from_prefix(prefix: *const u8, len: usize, asset: *const LcAsset) -> *mut LcPiece {
    guard_ptr(|| open_piece(unsafe { slice(prefix, len) }?, asset, None))
}

/// The bytes of a file's prefix from its first 256 bytes (0: not an .athc v3).
#[no_mangle]
pub unsafe extern "C" fn lc_prefix_bytes(first: *const u8, len: usize) -> u64 {
    match unsafe { slice(first, len) } {
        Ok(b) => prefix_bytes(b).unwrap_or_else(|e| {
            set_error(e);
            0
        }),
        Err(e) => {
            set_error(e);
            0
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn lc_piece_free(p: *mut LcPiece) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn lc_piece_info(p: *const LcPiece, out: *mut LcPieceInfo) -> i32 {
    guard(|| {
        let p = unsafe { get(p) }?;
        let (f, t, o) = (&p.file, &p.file.tables, &p.file.own);
        let out = unsafe { get_mut(out) }?;
        *out = LcPieceInfo {
            pages: f.pages() as u32,
            version: p.version,
            clusters: t.clusters,
            normal_bits: t.normal_bits,
            weight_bits: t.weight_bits,
            linear: t.linear as u32,
            curvature: t.curvature as u32,
            skinned: t.skinned as u32,
            has_zonal: t.zonal.is_some() as u32,
            zonal: t.zonal.unwrap_or([0.0; 3]),
            basis_index: o.basis_index,
            asset_flags: o.asset_flags,
            asset_id: o.asset_id,
            codebook_entries: (t.codebook.len() / 8) as u32,
            materials: (t.materials.len() / 4) as u32,
            basis_words: t.basis.len() as u32,
            compressed: f.compressed as u32,
            runs: f.runs as u32,
            prefix_bytes: p.prefix,
            has_constants: f.ior.is_some() as u32,
            ior: f.ior.unwrap_or(f32::NAN),
        };
        Ok(())
    })
}

/// The piece's refractive index from its header's constants (CNST at
/// byte 208, when the section table starts at 224 or later): 1 and *ior
/// the stored value; 0 and NaN without constants; -1 on error. The site's
/// player takes a finite index > 0 as a solid glass's, anything else as none.
#[no_mangle]
pub unsafe extern "C" fn lc_piece_ior(p: *const LcPiece, ior: *mut f32) -> i32 {
    let mut found = 0;
    let r = guard(|| {
        let v = unsafe { get(p) }?.file.ior;
        found = v.is_some() as i32;
        if let Some(o) = unsafe { ior.as_mut() } {
            *o = v.unwrap_or(f32::NAN);
        }
        Ok(())
    });
    if r < 0 {
        -1
    } else {
        found
    }
}

#[no_mangle]
pub unsafe extern "C" fn lc_piece_page_row(p: *const LcPiece, page: u32, out: *mut LcPageRow) -> i32 {
    guard(|| {
        let p = unsafe { get(p) }?;
        let f = &p.file;
        if page as usize >= f.pages() {
            return Err(format!("page {page} of {}", f.pages()));
        }
        let r = f.row(page as usize);
        let (cmpc_offset, cmpc_stored) = f.page_span(page as usize);
        let mut head = [0u32; 12];
        head[..HEAD_WORDS].copy_from_slice(&r.compact);
        *unsafe { get_mut(out) }? = LcPageRow {
            band: r.band,
            count: r.count,
            first: r.first,
            lo: r.lo,
            hi: r.hi,
            eps_max: r.eps_max,
            eps_min: r.eps_min,
            offset: r.offset,
            tier_bytes: r.tier_bytes,
            tier4_bytes: r.tier4_bytes,
            head,
            cmpc_offset,
            cmpc_stored,
        };
        Ok(())
    })
}

/// A page's raw CMPC section (NODE_BYTES a node, by plane) from its stored
/// bytes (the span `lc_piece_page_row` gives): gunzipped or decoded.
#[no_mangle]
pub unsafe extern "C" fn lc_piece_decode_page(p: *mut LcPiece, page: u32, stored: *const u8, stored_len: usize, raw: *mut *const u8, raw_len: *mut usize) -> i32 {
    guard(|| {
        let p = unsafe { get_mut(p) }?;
        if page as usize >= p.file.pages() {
            return Err(format!("page {page} of {}", p.file.pages()));
        }
        p.raw = p.file.page_raw(page as usize, unsafe { slice(stored, stored_len) }?).map_err(err)?;
        unsafe { put_raw(&p.raw, raw, raw_len) };
        Ok(())
    })
}

/// A page's raw CMPC section read from the piece's file (`lc_piece_open`).
#[no_mangle]
pub unsafe extern "C" fn lc_piece_read_page(p: *mut LcPiece, page: u32, raw: *mut *const u8, raw_len: *mut usize) -> i32 {
    guard(|| {
        let p = unsafe { get_mut(p) }?;
        if page as usize >= p.file.pages() {
            return Err(format!("page {page} of {}", p.file.pages()));
        }
        let path = p.path.clone().ok_or("a piece from its prefix: lc_piece_decode_page")?;
        let (offset, stored) = p.file.page_span(page as usize);
        let mut f = std::fs::File::open(path).map_err(err)?;
        f.seek(SeekFrom::Start(offset)).map_err(err)?;
        let mut b = vec![0u8; stored as usize];
        f.read_exact(&mut b).map_err(err)?;
        p.raw = p.file.page_raw(page as usize, &b).map_err(err)?;
        unsafe { put_raw(&p.raw, raw, raw_len) };
        Ok(())
    })
}

unsafe fn put_raw(v: &[u8], raw: *mut *const u8, raw_len: *mut usize) {
    if let Some(r) = unsafe { raw.as_mut() } {
        *r = v.as_ptr();
    }
    if let Some(l) = unsafe { raw_len.as_mut() } {
        *l = v.len();
    }
}

/// The pages a page's nodes have children in (other than itself; the
/// pager's dependencies), from its raw section: up to `cap` into `out`,
/// their count returned (-1 on error).
#[no_mangle]
pub unsafe extern "C" fn lc_piece_child_pages(p: *const LcPiece, page: u32, raw: *const u8, raw_len: usize, out: *mut u32, cap: usize) -> i64 {
    let mut n = 0i64;
    let r = guard(|| {
        let p = unsafe { get(p) }?;
        let count = p.file.row(page as usize).count as usize;
        let kids = CompactPieceFile::child_pages(unsafe { slice(raw, raw_len) }?, count, page);
        n = kids.len() as i64;
        if cap > 0 {
            let o = unsafe { slice_mut(out, cap) }?;
            for (d, s) in o.iter_mut().zip(&kids) {
                *d = *s;
            }
        }
        Ok(())
    });
    if r < 0 {
        -1
    } else {
        n
    }
}

// -------------------------------------------------------------------- pool

/// A pool: its tables and layout (CompactPagePool) and its LoD trees.
pub struct LcPool {
    pieces: Vec<Arc<CompactPieceFile>>,
    slots: u32,
    tables: PoolTables,
    cut: CompactPagedCut,
    last: CompactCut,
    wanted: Vec<u32>,
}

/// The pool's GPU buffer: `tables` (`lc_pool_tables`) at word 0, then
/// `slots` slots of `slot_words` from `slots_base` (= table_words).
#[repr(C)]
pub struct LcPoolLayout {
    pub table_words: u32,
    pub slots_base: u32,
    pub slot_words: u32,
    pub slot_nodes: u32,
    pub slots: u32,
    /// The bases' table (words), their clusters together, how many bases.
    pub basis: u32,
    pub clusters: u32,
    pub bases: u32,
    /// Each GPU plane's first word in a slot (posX posY posZ albedo opacity
    /// scale rotation normal curvature material cluster weights weights1
    /// weights2 shadow), and the skin plane's (UINT32_MAX: not skinned).
    pub planes: [u32; 15],
    pub skin: u32,
    /// The weights' stride (weights1 - weights), as the shader takes it.
    pub weights_stride: u32,
    pub materials: u32,
    pub codebook_entries: u32,
    pub linear: u32,
    pub curvature: u32,
    pub normal_bits: u32,
    pub weight_bits: u32,
    pub skinned: u32,
    pub has_zonal: u32,
    pub zonal: [f32; 3],
}

/// A piece's place in the tables (words).
#[repr(C)]
pub struct LcPieceBase {
    pub codebook: u32,
    pub materials: u32,
    pub cluster_base: u32,
    /// A page head's word 10 (materials | cluster_base / 256 << 24).
    pub head_word10: u32,
}

/// A pool of `slots` slots of `slot_nodes` (3072 the browser's) over
/// `count` pieces (in this order: the draw list's and `piece` indices).
/// `quant`: 5 bits (centre, eps, rho, theta, axis; the browser's 9 8 7 6 5
/// packed records) or null exact. `occlusion`: the asset whose occlusion
/// codebook the traversal reads (null: none).
#[no_mangle]
pub unsafe extern "C" fn lc_pool_new(pieces: *const *const LcPiece, count: u32, slots: u32, slot_nodes: u32, quant: *const u32, occlusion: *const LcAsset) -> *mut LcPool {
    guard_ptr(|| {
        let ps: Vec<Arc<CompactPieceFile>> = unsafe { slice(pieces, count as usize) }?.iter().map(|&p| unsafe { get(p) }.map(|p| p.file.clone())).collect::<anyhow_like::Result<_>>()?;
        let refs: Vec<&CompactPieceFile> = ps.iter().map(|p| p.as_ref()).collect();
        let tables = PoolTables::new(&refs, slot_nodes).map_err(err)?;
        let quant = if quant.is_null() {
            None
        } else {
            let b = unsafe { slice(quant, 5) }?;
            Some(CompactQuant { centre_bits: b[0], eps_bits: b[1], rho_bits: b[2], theta_bits: b[3], axis_bits: b[4] })
        };
        let occl = unsafe { occlusion.as_ref() }.map(|a| a.0.clone());
        let occl_ref = occl.as_ref().filter(|a| !a.occlusion.is_empty()).map(|a| (a.occlusion.as_slice(), a.occlusion_box));
        let skinned = ps.iter().any(|p| p.tables.skinned);
        let mut cut = CompactPagedCut::new(ps.len(), slots, slot_nodes, quant, occl_ref, skinned).map_err(err)?;
        cut.set_threads(0);
        Ok(LcPool { pieces: ps, slots, tables, cut, last: CompactCut::default(), wanted: Vec::new() })
    })
}

/// The traversal's threads: the pieces walk in parallel, the cut the
/// same (0, lc_pool_new's: the machine's parallelism; 1: one walk).
#[no_mangle]
pub unsafe extern "C" fn lc_pool_set_threads(p: *mut LcPool, threads: u32) -> i32 {
    guard(|| {
        unsafe { get_mut(p) }?.cut.set_threads(threads as usize);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lc_pool_free(p: *mut LcPool) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn lc_pool_layout(p: *const LcPool, out: *mut LcPoolLayout) -> i32 {
    guard(|| {
        let p = unsafe { get(p) }?;
        let t = &p.tables;
        *unsafe { get_mut(out) }? = LcPoolLayout {
            table_words: t.table_words,
            slots_base: t.slots_base,
            slot_words: t.layout.slot_words,
            slot_nodes: t.layout.slot_nodes,
            slots: p.slots,
            basis: t.basis,
            clusters: t.clusters,
            bases: t.bases,
            planes: t.layout.planes,
            skin: t.layout.skin.unwrap_or(u32::MAX),
            weights_stride: t.layout.planes[12] - t.layout.planes[11],
            materials: t.materials,
            codebook_entries: t.codebook_entries,
            linear: t.linear as u32,
            curvature: t.curvature as u32,
            normal_bits: t.normal_bits,
            weight_bits: t.weight_bits,
            skinned: t.skinned as u32,
            has_zonal: t.zonal.is_some() as u32,
            zonal: t.zonal.unwrap_or([0.0; 3]),
        };
        Ok(())
    })
}

/// The tables blob (words; CompactPagePool writes exactly these at word 0).
#[no_mangle]
pub unsafe extern "C" fn lc_pool_tables(p: *const LcPool, words: *mut usize) -> *const u32 {
    match unsafe { p.as_ref() } {
        Some(p) => {
            if let Some(w) = unsafe { words.as_mut() } {
                *w = p.tables.words.len();
            }
            p.tables.words.as_ptr()
        }
        None => std::ptr::null(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn lc_pool_piece_base(p: *const LcPool, piece: u32, out: *mut LcPieceBase) -> i32 {
    guard(|| {
        let p = unsafe { get(p) }?;
        let b = *p.tables.pieces.get(piece as usize).ok_or("no such piece")?;
        *unsafe { get_mut(out) }? = LcPieceBase { codebook: b.codebook, materials: b.materials, cluster_base: b.cluster_base, head_word10: b.head_word10().map_err(err)? };
        Ok(())
    })
}

/// Bytes of a slot (slot_words * 4).
#[no_mangle]
pub unsafe extern "C" fn lc_pool_slot_bytes(p: *const LcPool) -> usize {
    unsafe { p.as_ref() }.map_or(0, |p| p.tables.slot_bytes())
}

/// Page `page` of `piece` (its raw section) packed as CompactPagePool.writePage
/// would write it into a slot: `out`, `out_len` = lc_pool_slot_bytes. The
/// GPU buffer's slot `s` is at byte (slots_base + s * slot_words) * 4.
#[no_mangle]
pub unsafe extern "C" fn lc_pool_write_slot(p: *const LcPool, piece: u32, page: u32, raw: *const u8, raw_len: usize, out: *mut u8, out_len: usize) -> i32 {
    guard(|| {
        let p = unsafe { get(p) }?;
        write_slot(p, piece, page, unsafe { slice(raw, raw_len) }?, unsafe { slice_mut(out, out_len) }?)
    })
}

fn write_slot(p: &LcPool, piece: u32, page: u32, raw: &[u8], out: &mut [u8]) -> anyhow_like::Result<()> {
    let f = p.pieces.get(piece as usize).ok_or("no such piece")?;
    if page as usize >= f.pages() {
        return Err(format!("page {page} of {}", f.pages()));
    }
    let n = f.row(page as usize).count as usize;
    p.tables.write_slot(out, piece as usize, page, n, raw, &f.head(page as usize)).map_err(err)
}

/// Page `page` of `piece` landed in `slot`: its traversal input to the
/// trees (the core's put_compact_page) and, when `out` is not null, its
/// slot bytes packed into `out` (as lc_pool_write_slot).
#[no_mangle]
pub unsafe extern "C" fn lc_pool_land(p: *mut LcPool, piece: u32, page: u32, slot: u32, raw: *const u8, raw_len: usize, out: *mut u8, out_len: usize) -> i32 {
    guard(|| {
        let p = unsafe { get_mut(p) }?;
        let raw = unsafe { slice(raw, raw_len) }?;
        if !out.is_null() {
            write_slot(p, piece, page, raw, unsafe { slice_mut(out, out_len) }?)?;
        }
        let f = p.pieces.get(piece as usize).ok_or("no such piece")?.clone();
        if page as usize >= f.pages() {
            return Err(format!("page {page} of {}", f.pages()));
        }
        let n = f.row(page as usize).count;
        let input = traversal_input(raw, n as usize);
        p.cut.land(piece as usize, page, slot, n, &input, &f.page_box(page as usize)).map_err(err)
    })
}

/// Page `page` of `piece` left `slot`.
#[no_mangle]
pub unsafe extern "C" fn lc_pool_evict(p: *mut LcPool, piece: u32, page: u32, slot: u32) -> i32 {
    guard(|| unsafe { get_mut(p) }?.cut.evict(piece as usize, page, slot).map_err(err))
}

/// A view's foveation (cones in degrees).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LcFoveation {
    pub cone_fov0: f64,
    pub cone_fov: f64,
    pub cone_foveate: f64,
    pub behind_foveate: f64,
}

/// A view's frustum: half-field tangents (widened) and the coarsest tau a
/// node wholly outside is cut at.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LcFrustum {
    pub tan_x: f64,
    pub tan_y: f64,
    pub out_tau: f64,
}

/// One traversal (doubles, as the browser computes them).
#[repr(C)]
pub struct LcView {
    /// The camera's world matrix in the trees' space (column major).
    pub view_to_object: [f64; 16],
    /// A pixel's angle, 2 tan(fovY / 2) / height (lc_view_pixel).
    pub pixel: f64,
    /// The error cut, pixels.
    pub tau: f64,
    /// Null: none.
    pub foveation: *const LcFoveation,
    pub frustum: *const LcFrustum,
    /// athenea's occlusion masks (browser default 0), the closed parts'
    /// back-face cull (default 1). A skinned pool does neither.
    pub occlusion: u32,
    pub back_cull: u32,
}

/// A traversal's result; its arrays live in the pool until its next
/// traversal or free.
#[repr(C)]
pub struct LcCut {
    /// The draw list: slot * slot_nodes + place, by piece.
    pub draw: *const u32,
    pub draw_len: usize,
    /// The pages the cut wanted: (piece, page) pairs, 2 words each.
    pub wanted: *const u32,
    pub wanted_len: usize,
    pub culled: u32,
    pub occluded: u32,
    pub leaves: u32,
}

#[no_mangle]
pub unsafe extern "C" fn lc_pool_traverse(p: *mut LcPool, view: *const LcView, out: *mut LcCut) -> i32 {
    guard(|| {
        let p = unsafe { get_mut(p) }?;
        let v = unsafe { get(view) }?;
        let foveation = unsafe { v.foveation.as_ref() }.map(|f| Foveation { cone_fov0: f.cone_fov0, cone_fov: f.cone_fov, cone_foveate: f.cone_foveate, behind_foveate: f.behind_foveate });
        let frustum = unsafe { v.frustum.as_ref() }.map(|f| ViewFrustum { tan_x: f.tan_x, tan_y: f.tan_y, out_tau: f.out_tau });
        let cv = CompactView { view_to_object: v.view_to_object, pixel: v.pixel, tau: v.tau, foveation, frustum, occlusion: v.occlusion != 0, back_cull: v.back_cull != 0 };
        p.last = p.cut.traverse(&cv).map_err(err)?;
        p.wanted = p.last.wanted.iter().flat_map(|&(a, b)| [a, b]).collect();
        *unsafe { get_mut(out) }? = LcCut {
            draw: p.last.draw.as_ptr(),
            draw_len: p.last.draw.len(),
            wanted: p.wanted.as_ptr(),
            wanted_len: p.last.wanted.len(),
            culled: p.last.culled,
            occluded: p.last.occluded,
            leaves: p.last.leaves,
        };
        Ok(())
    })
}

// ------------------------------------------------------------------- views

/// A pixel's angle for a vertical field of `fov_y_deg` over `height` pixels.
#[no_mangle]
pub extern "C" fn lc_view_pixel(fov_y_deg: f64, height: f64) -> f64 {
    2.0 * (fov_y_deg * std::f64::consts::PI / 360.0).tan() / height
}

/// The browser's default foveation for a camera.
#[no_mangle]
pub extern "C" fn lc_default_foveation(fov_y_deg: f64, aspect: f64) -> LcFoveation {
    let f = Foveation::default_for(fov_y_deg, aspect);
    LcFoveation { cone_fov0: f.cone_fov0, cone_fov: f.cone_fov, cone_foveate: f.cone_foveate, behind_foveate: f.behind_foveate }
}

/// The browser's frustum for a camera (its defaults: margin 0.25, min_deg
/// 0.5, out_tau 8).
#[no_mangle]
pub extern "C" fn lc_view_frustum(fov_y_deg: f64, aspect: f64, margin: f64, min_deg: f64, out_tau: f64) -> LcFrustum {
    let f = ViewFrustum::for_camera(fov_y_deg, aspect, margin, min_deg, out_tau);
    LcFrustum { tan_x: f.tan_x, tan_y: f.tan_y, out_tau: f.out_tau }
}
