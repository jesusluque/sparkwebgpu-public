/*
 * spark_lodcut.h: a C ABI over spark-lib's compact paged LoD cut (the
 * browser's CompactBandStreamer + CompactPagePool + spark-rs traversal),
 * bit for bit. Written by hand: rust/spark-lodcut-capi/src/lib.rs is the
 * truth; keep the two in step.
 *
 * Build: cargo build --release -p spark-lodcut-capi (in rust/) gives
 * target/release/libspark_lodcut.a. Link it with, on macOS, nothing else
 * (libSystem); on Linux -lpthread -ldl -lm; on Windows ws2_32 userenv
 * bcrypt ntdll.
 *
 * Errors: an int return of 0 is success, -1 failure (lc_last_error(): this
 * thread's message). Handle constructors return NULL on failure.
 * A pool is single-threaded. Pointers the library hands out live until the
 * next call on the same handle, or its free.
 *
 * The flow (what compactPages.ts does each update):
 *   asset = lc_asset_open("car.cmpa")            (NULL when the pieces need none)
 *   piece[i] = lc_piece_open("x.athc", asset)    (reads the prefix only)
 *   pool = lc_pool_new(piece, n, slots, 3072, quant, asset_or_NULL)
 *   GPU buffer: lc_pool_tables at word 0; slot s at (slots_base + s * slot_words) * 4
 *   a page lands: lc_piece_read_page (or your own Range + lc_piece_decode_page),
 *                 lc_pool_land(pool, i, page, slot, raw, slot_bytes_out)
 *                 then upload slot_bytes_out to slot s
 *   a page leaves: lc_pool_evict
 *   each frame:   lc_pool_traverse(pool, &view, &cut): cut.draw (slot*slot_nodes+place),
 *                 cut.wanted (piece, page) pairs: what the pager should fetch
 * Page 0 of a piece is its root: a piece draws once its page 0 has landed.
 */
#ifndef SPARK_LODCUT_H
#define SPARK_LODCUT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LcAsset LcAsset;
typedef struct LcPiece LcPiece;
typedef struct LcPool LcPool;

const char *lc_last_error(void);

/* ---- asset tables (.cmpa) ---- */
LcAsset *lc_asset_open(const char *path);
LcAsset *lc_asset_from_bytes(const uint8_t *bytes, size_t len);
void lc_asset_free(LcAsset *asset);
/* athenea's occlusion codebook (8 words an entry; *words = 0: none) and the
 * asset's box (min xyz, max xyz) into bounds[6] (may be NULL). */
const uint32_t *lc_asset_occlusion(const LcAsset *asset, size_t *words, float *bounds);

/* ---- pieces (paged .athc with a compact tier) ---- */
typedef struct LcPieceInfo {
  uint32_t pages;
  uint32_t version;         /* CMPT 2, or 3 (cones, occlusion indices) */
  uint32_t clusters;
  uint32_t normal_bits;
  uint32_t weight_bits;
  uint32_t linear;
  uint32_t curvature;
  uint32_t skinned;
  uint32_t has_zonal;
  float zonal[3];
  uint32_t basis_index;
  uint32_t asset_flags;     /* as stored: 4 basis, 8 dictionary, 16 materials, 32 occlusion */
  uint64_t asset_id;
  uint32_t codebook_entries;
  uint32_t materials;
  uint32_t basis_words;
  uint32_t compressed;      /* CMPC gzipped */
  uint32_t runs;            /* CMPC v4 runs containers */
  uint64_t prefix_bytes;
  uint32_t has_constants;   /* the header's CNST constants */
  float ior;                /* as stored; NaN without constants */
} LcPieceInfo;

typedef struct LcPageRow {
  uint32_t band, count, first;
  float lo[3], hi[3];
  float eps_max, eps_min;
  uint64_t offset;
  uint32_t tier_bytes[3];
  uint32_t tier4_bytes;
  uint32_t head[12];        /* the compact head; its box is head[0..6] as floats */
  uint64_t cmpc_offset;     /* the page's CMPC span in the file */
  uint32_t cmpc_stored;
} LcPageRow;

/* Bytes of a file's prefix (header .. tables) from its first 256; 0: not an .athc v3. */
uint64_t lc_prefix_bytes(const uint8_t *first, size_t len);
LcPiece *lc_piece_open(const char *path, const LcAsset *asset);
LcPiece *lc_piece_from_prefix(const uint8_t *prefix, size_t len, const LcAsset *asset);
void lc_piece_free(LcPiece *piece);
int lc_piece_info(const LcPiece *piece, LcPieceInfo *out);
int lc_piece_page_row(const LcPiece *piece, uint32_t page, LcPageRow *out);
/* The refractive index in the header's constants (CNST at byte 208, when
 * the section table starts at 224 or later): returns 1 with *ior the stored
 * value, 0 with NaN when the file has none, -1 on error. The site's player
 * takes a finite index > 0 as a solid glass's, anything else as none. */
int lc_piece_ior(const LcPiece *piece, float *ior);
/* A page's raw CMPC section (NODE_BYTES a node, by plane): read from the
 * piece's file, or decoded from its stored bytes (the row's cmpc span).
 * *raw lives until the next call on the piece. */
int lc_piece_read_page(LcPiece *piece, uint32_t page, const uint8_t **raw, size_t *raw_len);
int lc_piece_decode_page(LcPiece *piece, uint32_t page, const uint8_t *stored, size_t stored_len,
                         const uint8_t **raw, size_t *raw_len);
/* The pages a page's nodes have children in (not itself): up to cap into
 * out; returns their count, -1 on error. */
int64_t lc_piece_child_pages(const LcPiece *piece, uint32_t page, const uint8_t *raw, size_t raw_len,
                             uint32_t *out, size_t cap);

/* ---- the pool ---- */
typedef struct LcPoolLayout {
  uint32_t table_words;     /* = slots_base: the slots start here (words) */
  uint32_t slots_base;
  uint32_t slot_words;
  uint32_t slot_nodes;
  uint32_t slots;
  uint32_t basis;           /* the bases' table (words) */
  uint32_t clusters;
  uint32_t bases;
  uint32_t planes[15];      /* posX posY posZ albedo opacity scale rotation normal curvature
                               material cluster weights weights1 weights2 shadow: words in a slot */
  uint32_t skin;            /* UINT32_MAX: not skinned */
  uint32_t weights_stride;
  uint32_t materials;
  uint32_t codebook_entries;
  uint32_t linear;
  uint32_t curvature;
  uint32_t normal_bits;
  uint32_t weight_bits;
  uint32_t skinned;
  uint32_t has_zonal;
  float zonal[3];
} LcPoolLayout;

typedef struct LcPieceBase {
  uint32_t codebook;        /* a page head's word 9 */
  uint32_t materials;
  uint32_t cluster_base;
  uint32_t head_word10;     /* materials | (cluster_base / 256) << 24 */
} LcPieceBase;

/* quant: 5 values (centre, eps, rho, theta, axis bits; the browser's site uses
 * 9 8 7 6 5) or NULL exact. occlusion: the asset whose occlusion codebook the
 * traversal reads, or NULL. */
LcPool *lc_pool_new(const LcPiece *const *pieces, uint32_t count, uint32_t slots, uint32_t slot_nodes,
                    const uint32_t *quant, const LcAsset *occlusion);
void lc_pool_free(LcPool *pool);
/* The traversal's threads: the pieces walk in parallel with the same cut
 * (0, lc_pool_new's default: the machine's parallelism; 1: one walk). */
int lc_pool_set_threads(LcPool *pool, uint32_t threads);
int lc_pool_layout(const LcPool *pool, LcPoolLayout *out);
/* The tables blob CompactPagePool writes at word 0 (its length may be less
 * than table_words: the words between are 0). */
const uint32_t *lc_pool_tables(const LcPool *pool, size_t *words);
int lc_pool_piece_base(const LcPool *pool, uint32_t piece, LcPieceBase *out);
size_t lc_pool_slot_bytes(const LcPool *pool);
/* A page's slot bytes (writePage's: zeros, the 16-word head with words 9-11
 * filled, the 15 planes at 16-word boundaries); out_len = lc_pool_slot_bytes. */
int lc_pool_write_slot(const LcPool *pool, uint32_t piece, uint32_t page, const uint8_t *raw, size_t raw_len,
                       uint8_t *out, size_t out_len);
/* A page landed in `slot`: fed to the trees, and packed into out (if not NULL). */
int lc_pool_land(LcPool *pool, uint32_t piece, uint32_t page, uint32_t slot, const uint8_t *raw, size_t raw_len,
                 uint8_t *out, size_t out_len);
int lc_pool_evict(LcPool *pool, uint32_t piece, uint32_t page, uint32_t slot);

typedef struct LcFoveation {
  double cone_fov0, cone_fov;   /* degrees */
  double cone_foveate, behind_foveate;
} LcFoveation;

typedef struct LcFrustum {
  double tan_x, tan_y;          /* widened half-field tangents */
  double out_tau;               /* the coarsest tau a node outside is cut at */
} LcFrustum;

typedef struct LcView {
  double view_to_object[16];    /* the camera's world matrix in the trees' space, column major */
  double pixel;                 /* 2 tan(fovY / 2) / height (lc_view_pixel) */
  double tau;                   /* the error cut, pixels */
  const LcFoveation *foveation; /* NULL: none (the browser: lc_default_foveation) */
  const LcFrustum *frustum;     /* NULL: none (the browser: lc_view_frustum(.., 0.25, 0.5, 8)) */
  uint32_t occlusion;           /* the browser's default 0 */
  uint32_t back_cull;           /* the browser's default 1 */
} LcView;

typedef struct LcCut {
  const uint32_t *draw;         /* slot * slot_nodes + place, by piece */
  size_t draw_len;
  const uint32_t *wanted;       /* (piece, page) pairs */
  size_t wanted_len;            /* pairs */
  uint32_t culled, occluded, leaves;
} LcCut;

int lc_pool_traverse(LcPool *pool, const LcView *view, LcCut *out);

/* The browser's view parameters from a camera. */
double lc_view_pixel(double fov_y_deg, double height);
LcFoveation lc_default_foveation(double fov_y_deg, double aspect);
LcFrustum lc_view_frustum(double fov_y_deg, double aspect, double margin, double min_deg, double out_tau);

#ifdef __cplusplus
}
#endif

#endif
