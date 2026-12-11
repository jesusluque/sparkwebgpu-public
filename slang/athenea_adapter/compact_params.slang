// compact.slang's uniforms (CompactParams), in a module of their own so
// that, under COMPACT_COMPUTE_ONLY, the cbuffer is declared here and laid out
// after every buffer of compact.slang and of what it imports: a compute-only
// host (openFXplayer for Argonaut, thread DH) binds the buffers in order and
// the cbuffer at index = their count. Without the define compact.slang
// declares compactParams itself, as before.
module compact_params;

public struct CompactParams {
    public uint  count;
    public uint  flags;
    public uint  slotNodes;    ///< paged: gaussians a slot (0: one resident cloud)
    public uint  slotWords;    ///< paged: words a slot
    public uint  slotsBase;    ///< paged: the first slot, words
    public uint  chunkTable;   ///< words, kCompactChunkWords a chunk
    public uint  pieceTable;   ///< words, a piece's codebook start (words)
    public uint  posX;         ///< plane starts, words
    public uint  posY;
    public uint  posZ;
    public uint  albedo;
    public uint  opacity;
    public uint  scale;
    public uint  rotation;
    public uint  normal;
    public uint  curvature;
    public uint  material;
    public uint  cluster;
    public uint  weights;      ///< three planes, weightsStride words apart
    public uint  weightsStride;
    public uint  shadow;
    public uint  materials;    ///< the material table, words
    public uint  basis;        ///< athenea's basis, f16, words
    public uint  clusters;
    public uint  tableBase;    ///< the projections in compactFrame, words
    public uint  envBaseSide;
    public uint  capacity;     ///< sort slots
    public uint  normalBits;   ///< bits an axis of the octahedral normal (8, 12, 16)
    public uint  weightBits;   ///< bits a CPCA weight: 8, or 4 (a word a block: q8 = round(q4 x 127 / 7))
    public float ior;
    public float footprint;
    public float footprintClamp;
    public float glassCover;
    public float minAlpha;
    public float blurAmount;
    public float maxStdDev;
    public float maxPixelRadius;
    public float minPixelRadius;
    public float clipXY;
    public float near;
    public float far;
    public float falloff;
    public float keyScale;     ///< (2^24 - 1) / the farthest distance sorted
    public float cullFacing;   ///< kCompactCullBacks: the cosine below which a back is culled
    public float sheetFade;    ///< a thin sheet's floor after the AA blur, faded under A0 px^2 (0: unfaded); < 0: floored before the blur (CN's)
    public uint  drawList;     ///< kCompactDrawList: the list's start in compactFrame, words (count entries)
    public uint  nodeWords;    ///< node pool (thread CT): words a node record (0: planes); the plane uniforms are then bytes in the record
    public uint  headTable;    ///< node pool: the pages' heads, words (kCompactHeadWords a page)
    public float sharpMinPx;   ///< kCompactSharp: the smallest footprint (major deviation, px) shaded per pixel
    public float sharpFlatTexels; ///< kCompactSharp: a lobe whose mirror turns less than this many sky texels over the footprint is read once
    public float reflectMinPx; ///< a footprint under it (major deviation, px) reads its reflected field band-limited
    public uint  reflectSubTerms; ///< ...to this many of its 16 coefficients (1: the mean, 4: degree 1, 9: degree 2)
    public uint  skin;         ///< kCompactSkinned: the skin plane (words; node pool: its byte in the record)
    public uint  skinXforms;   ///< kCompactSkinned: the joints' rows in compactFrame, words (12 a joint)
    public uint  joints;
    public uint  skinPad;
    public float4 row0;        ///< the cloud to athenea's stage, rows of a 3x4
    public float4 row1;
    public float4 row2;
    public float4 eyeObject;   ///< the eye in the cloud's space
    public float4 eyeWorld;    ///< the eye in the stage
    public float4 eyeField;    ///< the eye the reflected field is read for (eyeWorld; another for staleness checks)
    public float4 view0;       ///< the cloud to the eye's (x right, y up, z depth ahead), rows
    public float4 view1;
    public float4 view2;
    public float4 focal;       ///< pixels: focal x, focal y (negative: rows go down), centre x, centre y
    public float4 viewport;    ///< width, height; checks: z coatFloor, w debugBits
    public float4 loadFx;      ///< kCompactLoadFx: the largest block (px), its scale (0..1), the tint (0..1, its progress in), now (ticks, mod 64)
    public float4 zonalScale;  ///< kCompactZonal: the lobes' z0, z1, z2 scales
    public float4 domeRow0;    ///< kCompactDomeTurn: the stage to the dome's own frame, rows (xyz); domeRow0.w the intensity
    public float4 domeRow1;
    public float4 domeRow2;
};

#ifdef COMPACT_COMPUTE_ONLY
public ConstantBuffer<CompactParams> compactParams;
#endif
