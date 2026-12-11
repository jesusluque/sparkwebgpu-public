// The frame's motion plane (aofx "Backward": where each pixel's surface was
// in the previous frame, px, y up) from what drew it:
//
//  - the splats' motion layer (MotionVectors.texture): each drawn splat's
//    own motion, blended as its light is (premultiplied "over", back to
//    front), so RG is the coverage-weighted motion of the splats seen
//    through the pixel and A their coverage. Splats are alpha-blended and
//    have no single depth, and an animated one (a skinned wing) moves on
//    its own: their motion comes from the splats, not from a depth.
//  - everything else (three's meshes, the dome), static, through the scene's
//    depth: the pixel unprojected with this frame's jittered projection and
//    projected with the previous frame's unjittered one. Where nothing wrote
//    depth (1: a dome drawn without depth), the backdrop's shape when the
//    page gives it (a sphere, with a floor disc as three's GroundedSkybox
//    flattens it), else the far plane.
//
// motion = splats.rg + (1 - splats.a) * scene; B carries splats.a.

struct MotionComposeParams {
    float4 unproject0; // this frame's clip (jittered) to world, columns
    float4 unproject1;
    float4 unproject2;
    float4 unproject3;
    float4 previous0;  // world to the previous frame's clip (unjittered), columns
    float4 previous1;
    float4 previous2;
    float4 previous3;
    float2 jitterNdc;  // this frame's jitter in NDC (clip.xy / w)
    uint width;
    uint height;
    uint stride;       // the plane's row, in pixels
    uint hasSplats;    // the motion layer was drawn this frame
    uint hasDepth;     // depthTex is the scene's depth
    uint hasBackdrop;  // backdrop: the shape behind everything
    float4 eye;        // this frame's camera, world
    float4 backdrop;   // a sphere around the eye: centre xyz, radius w
    float4 floor;      // its floor: plane y = x, a disc of radius y around the centre; z 1 when there is one
};

Texture2D<float> depthTex;
Texture2D<float4> splatMotion;
RWStructuredBuffer<float4> plane;
ConstantBuffer<MotionComposeParams> params;

// Where the ray from the eye along `d` meets the backdrop: the floor disc,
// else the sphere (the eye inside it: its far root).
float3 backdropPoint(float3 d) {
    const float3 eye = params.eye.xyz;
    const float3 c = params.backdrop.xyz;
    if (params.floor.z > 0.5 && d.y < -1.0e-5) {
        const float t = (params.floor.x - eye.y) / d.y;
        const float3 q = eye + t * d;
        if (t > 0.0 && length(q.xz - c.xz) <= params.floor.y) {
            return q;
        }
    }
    const float3 oc = eye - c;
    const float b = dot(oc, d);
    const float k = dot(oc, oc) - params.backdrop.w * params.backdrop.w;
    const float t = -b + sqrt(max(b * b - k, 0.0));
    return eye + max(t, 0.0) * d;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void composeMotion(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= params.width || tid.y >= params.height) {
        return;
    }
    // The plane's row y (y up) is the texture's row height - 1 - y.
    const int2 texel = int2(int(tid.x), int(params.height - 1u - tid.y));
    const float2 size = float2(float(params.width), float(params.height));
    const float2 ndc = (float2(tid.xy) + 0.5) / size * 2.0 - 1.0;
    const float depth = params.hasDepth != 0u ? depthTex.Load(int3(texel, 0)) : 1.0;
    const float4 clip = float4(ndc, depth, 1.0);
    const float4 world = params.unproject0 * clip.x + params.unproject1 * clip.y + params.unproject2 * clip.z + params.unproject3;
    float3 p = world.xyz / world.w;
    if (depth >= 1.0 && params.hasBackdrop != 0u) {
        p = backdropPoint(normalize(p - params.eye.xyz));
    }
    const float4 prev = params.previous0 * p.x + params.previous1 * p.y + params.previous2 * p.z + params.previous3;
    float2 scene = float2(0.0);
    if (prev.w > 1.0e-6) {
        scene = (prev.xy / prev.w - (ndc - params.jitterNdc)) * 0.5 * size;
    } else {
        scene = float2(1.0e5); // behind the previous eye: no history
    }
    float4 s = float4(0.0);
    if (params.hasSplats != 0u) {
        s = splatMotion.Load(int3(texel, 0));
    }
    const float cover = saturate(s.a);
    plane[tid.y * params.stride + tid.x] = float4(s.xy + (1.0 - cover) * scene, cover, 0.0);
}
