// Each accumulator slot's centre as it was in the previous frame, for the
// splats' motion (splat_draw.slang splatMotion, objectMotion): the frame's
// generate wrote where a splat is; this writes, for the same slots, where it
// was -- its source's previous centre (a skinned pose before this frame's:
// the copy the skinning plugin kept, WgpuSplatMesh.motionPrevSource; else
// the source itself) through the mesh's previous object-to-world transform,
// in the accumulator's render space (world less outOrigin).
//
// Dispatched per mesh after generate, only on frames where something moves
// on its own (a pose, a mesh's transform); the draw otherwise takes the
// camera's motion alone. Dyno modifiers are not replayed: a splat a dyno
// animates moves with its mesh only (the TAA's rejection catches the rest).

import core.math;
import core.splat_types;
import core.packed;
import core.ext;

static const uint MOTION_SRC_EXT = 1u; // the previous source is ext (else packed)
static const uint MOTION_USE_LOD = 4u; // slots remap through lodIndices
static const uint MOTION_LOD_FADE = 65536u; // lodIndices carry a fade in their top byte
static const uint MOTION_LOD_INDEX_MASK = 0x00FFFFFFu;

struct MotionPrevParams {
    uint numSplats; // slots of this mesh
    uint outBase;   // its first accumulator slot
    uint flags;
    uint srcCount;  // splats in the source
    float4 rotate;         // the previous object-to-world quaternion
    float4 translateScale; // and translation, uniform scale
    float4 encoding;       // packed source ranges
    float4 outOrigin;      // the accumulator's origin, this frame
};

StructuredBuffer<uint4> src;
StructuredBuffer<uint> lodIndices;
RWStructuredBuffer<float4> motionPrev;
ConstantBuffer<MotionPrevParams> params;

[shader("compute")]
[numthreads(256, 1, 1)]
void motionPrevMain(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i >= params.numSplats) {
        return;
    }
    uint index = (params.flags & MOTION_USE_LOD) != 0u ? lodIndices[i] : i;
    if ((params.flags & MOTION_LOD_FADE) != 0u) {
        index &= MOTION_LOD_INDEX_MASK;
    }
    float3 center = float3(0.0);
    if (index < params.srcCount) {
        if ((params.flags & MOTION_SRC_EXT) != 0u) {
            center = readExtSplat(src[2u * index], src[2u * index + 1u], int(index)).center;
        } else {
            center = readPackedSplat(src[index], int(index), params.encoding).center;
        }
    }
    const float3 world = quatVec(params.rotate, center * params.translateScale.w) + params.translateScale.xyz;
    motionPrev[params.outBase + i] = float4(world - params.outOrigin.xyz, 1.0);
}
