/* A smoke run of spark_lodcut.h from C: every page of one piece resident,
 * one traversal. Build (in rust/):
 *   cargo build --release -p spark-lodcut-capi
 *   cc -O2 -I spark-lodcut-capi/include spark-lodcut-capi/examples/smoke.c \
 *      target/release/libspark_lodcut.a -o /tmp/lc-smoke
 *   /tmp/lc-smoke ../test/fixtures/athc/compact_pages.athc
 * (the golden's "own tables" case: 57 drawn, the first 107). */
#include <stdio.h>
#include <stdlib.h>
#include "spark_lodcut.h"

int main(int argc, char **argv) {
  if (argc < 2) return 2;
  LcPiece *piece = lc_piece_open(argv[1], NULL);
  if (!piece) { fprintf(stderr, "%s\n", lc_last_error()); return 1; }
  LcPieceInfo info;
  lc_piece_info(piece, &info);
  const LcPiece *pieces[1] = {piece};
  LcPool *pool = lc_pool_new(pieces, 1, info.pages, 3072, NULL, NULL);
  if (!pool) { fprintf(stderr, "%s\n", lc_last_error()); return 1; }
  LcPoolLayout layout;
  lc_pool_layout(pool, &layout);
  size_t slot_bytes = lc_pool_slot_bytes(pool);
  uint8_t *slot = malloc(slot_bytes);
  for (uint32_t page = 0; page < info.pages; page++) {
    const uint8_t *raw; size_t len;
    if (lc_piece_read_page(piece, page, &raw, &len) ||
        lc_pool_land(pool, 0, page, page, raw, len, slot, slot_bytes)) {
      fprintf(stderr, "%s\n", lc_last_error()); return 1;
    }
  }
  /* three's lookAt from (9, -6, 1.5) to (14, 0, 0), z up: the golden's matrix. */
  LcView v = {
    {0.7682212795973759, -0.6401843996644798, 5.551115123125783e-17, 0, 0.12074414510742554, 0.14489297412891067,
     0.982052380207062, 0, -0.6286946134619316, -0.7544335361543177, 0.18860838403857938, 0, 9, -6, 1.5, 1},
    lc_view_pixel(50, 200), 0.5, NULL, NULL, 0, 1};
  LcFoveation fov = lc_default_foveation(50, 320.0 / 200.0);
  LcFrustum fr = lc_view_frustum(50, 320.0 / 200.0, 0.25, 0.5, 8);
  v.foveation = &fov;
  v.frustum = &fr;
  LcCut cut;
  if (lc_pool_traverse(pool, &v, &cut)) { fprintf(stderr, "%s\n", lc_last_error()); return 1; }
  float ior;
  int has = lc_piece_ior(piece, &ior);
  printf("ior: %s %g (info %u %g)\n", has == 1 ? "present" : "absent", ior, info.has_constants, info.ior);
  printf("pages %u, slot words %u, tables %u words: %zu drawn, %zu pages wanted, first %u\n",
         info.pages, layout.slot_words, layout.table_words, cut.draw_len, cut.wanted_len, cut.draw_len ? cut.draw[0] : 0);
  free(slot);
  lc_pool_free(pool);
  lc_piece_free(piece);
  return 0;
}
