// THE COMPACT DRAW'S PER-SPLAT AND PER-PIXEL WORK, with no globals (thread
// DH): what compact.slang's vertex and fragment entries do to a sorted
// slot's draw record (draw0..3, the shade's rec0..3) and its sharp record,
// as free functions of their inputs, so a rasterizer elsewhere (openFXplayer's
// compute tile rasterizer for Argonaut, its own cbuffer and buffers) calls
// the same code the browser's draw does. compact.slang's entries call these;
// importing this module brings in no buffer, texture or cbuffer.
//
// Everything compactParams gives the draw comes in as an argument
// (maxStdDev, falloff, minAlpha, maxPixelRadius, blurAmount, envBaseSide),
// and the dome's radiance as an ICompactDrawRadiance: the browser passes its
// filtered atlas (compact.slang's CompactAtlasRadiance), a compute host the
// prefiltered texels (CompactDrawTexels: environment.slang's envRadiance,
// bilinear by hand over the same texels the atlas holds).
//
// The draw record (four words a slot, compact.slang's header):
//   w0  centre x, y in px (u16 each, 1/16 px from -1024; y down)
//   w1  sigma1 (half), the major axis' angle (u16 of pi)
//   w2  sigma2 (half), alpha (half; negative: Spark's LoD opacity)
//   w3  colour, linear RGB9E5 (premultiply by the pixel's alpha)
// with bit 15 of w1 and w2 kCompactLoadFx's marks, which the browser's
// vertex clears before decoding; a host without the load effect never sets
// them. The sharp record (five words a slot, from word sharpBase + 5 x slot,
// sharpBase = 2 x kCompactBins + capacity in the shade's shadeAux): see
// compact.slang's packSharp.
module compact_draw;

import athenea.common.packing;
import athenea.common.octahedral;
import athenea.light.environment;

public static const float kCompactCentreOffset = 1024.0;
public static const float kCompactCentreScale = 16.0;

public float2 unpackHalves(uint w) { return float2(lowHalf(w), highHalf(w)); }

/// The dome's radiance along `dir` at `roughness` (environment.slang's
/// envRadiance, from wherever the host keeps the prefiltered levels).
public interface ICompactDrawRadiance {
    float3 radiance(float3 dir, float roughness);
}

/// envRadiance over the prefiltered texels (dome 0), as the shade reads them.
public struct CompactDrawTexels : ICompactDrawRadiance {
    public StructuredBuffer<uint> texels;
    public uint baseSide;
    public float3 radiance(float3 dir, float roughness) {
        return envRadiance(texels, 0u, dir, roughness, baseSide);
    }
};

/// A splat's footprint scale (in standard deviations): Spark's maxStdDev,
/// widened for LoD opacity, and cut where a faint splat falls under minAlpha.
public float compactDrawAdjusted(float alpha, bool lod, float2 sigma, float preBlurAlpha, float maxStdDev,
                                 float falloff, float minAlpha, float maxPixelRadius) {
    float adjusted = maxStdDev;
    if (lod) {
        adjusted = maxStdDev + 0.7 * (preBlurAlpha - 1.0);
    }
    const float f = falloff;
    const float floorAlpha = (1.0 - f) * alpha;
    if (alpha <= 1.0 && f > 0.0 && floorAlpha < minAlpha && adjusted * sigma.x <= maxPixelRadius) {
        const float cut = sqrt(max(0.0, 2.0 * log(f * alpha / (minAlpha - floorAlpha))));
        adjusted = min(adjusted, cut);
    }
    return adjusted;
}

/// A decoded draw record.
public struct CompactDrawSplat {
    public float2 centre;   ///< px, y down (the viewport's own pixels, as compactVertexOf)
    public float2 axis1;    ///< the major axis, unit (the minor is (axis1.y, -axis1.x))
    public float2 extent;   ///< (s1, s2): the quad's half sizes along the axes, px, clamped by maxPixelRadius
    public float  adjusted; ///< the footprint in standard deviations: the quad's uv runs over +-adjusted
    public float  alpha;    ///< the record's alpha (> 1: Spark's LoD opacity)
    public float3 rgb;      ///< linear light, not premultiplied
    public bool   visible;  ///< the slot holds a splat (w1 | w2 != 0)
};

/// Decodes slot's draw record (kCompactLoadFx's bits cleared).
public CompactDrawSplat compactDrawDecode(uint w0, uint w1, uint w2, uint w3, float maxStdDev, float falloff,
                                          float minAlpha, float maxPixelRadius, float blurAmount) {
    CompactDrawSplat s;
    s.visible = w1 != 0u || w2 != 0u;
    const float2 centre = float2(float(w0 & 0xFFFFu), float(w0 >> 16u)) / kCompactCentreScale - kCompactCentreOffset;
    const float2 sigma = float2(f16tof32(w1 & 0xFFFFu), f16tof32(w2 & 0xFFFFu));
    const float angle = float(w1 >> 16u) / 65535.0 * 3.14159265358979;
    const float marked = f16tof32(w2 >> 16u);
    const bool lod = marked < 0.0;
    const float alpha = abs(marked);
    // LoD opacity's own width: the opacity before the blur took its share.
    float pre = alpha;
    if (lod) {
        const float blur = blurAmount;
        const float e1 = sigma.x * sigma.x;
        const float e2 = sigma.y * sigma.y;
        const float detOrig = max((e1 - blur) * (e2 - blur), 0.0);
        pre = alpha / max(sqrt(detOrig / max(e1 * e2, 1.0e-30)), 1.0e-30);
    }
    const float adjusted = compactDrawAdjusted(alpha, lod, sigma, pre, maxStdDev, falloff, minAlpha, maxPixelRadius);
    s.centre = centre;
    s.axis1 = float2(cos(angle), sin(angle));
    s.extent = float2(min(maxPixelRadius, adjusted * sigma.x), min(maxPixelRadius, adjusted * sigma.y));
    s.adjusted = adjusted;
    s.alpha = alpha;
    s.rgb = unpackRgb9e5(w3);
    return s;
}

/// The splat's opacity at z2 = |uv|^2 (uv in standard deviations), Spark's
/// falloff and LoD opacity (alpha > 1).
public float compactDrawAlpha(float a, float z2, float falloff) {
    if (a <= 1.0) {
        return lerp(a, a * exp(-0.5 * z2), falloff);
    }
    const float e = exp((a * a - 1.0) / 2.718281828459045);
    const float alpha = 1.0 - pow(1.0 - exp(-0.5 * z2), e);
    return lerp(1.0, alpha, falloff);
}

/// kCompactSharp: a slot's sharp lobes (the coat and the polish) at the
/// pixel `offset` px from its centre (the shade's rows: y down), added to
/// `rgb` (the coat, then the polish). `head` is the record's first four
/// words, `polishWord` its fifth.
public void compactDrawAddSharp<R : ICompactDrawRadiance>(inout float3 rgb, uint4 head, uint polishWord,
                                                          float2 offset, R radiance) {
    const uint4 r = uint4(head.x, head.y, head.w, polishWord);
    if (r.z != 0u || r.w != 0u) {
        const float2 d = offset;
        const float2 a0 = float2(float(r.x & 0xFFFFu), float(r.x >> 16u)) / 65535.0;
        const float2 sx = unpackHalves(head.y);
        const float2 sy = unpackHalves(head.z);
        const float2 at = a0 + sx * d.x + sy * d.y;
        const float3 mirror = octDecode(saturate(at));
        const float cr = float((r.z >> 10u) & 0x7FFu) / 2047.0;
        const float2 coat = float2(float(r.z & 0x3FFu) / 1023.0, cr * cr);
        if (coat.x > 0.0) {
            rgb += coat.x * radiance.radiance(mirror, coat.y);
        }
        const float3 polish = unpackRgb9e5(r.w);
        if (any(polish > float3(0.0))) {
            const float pr = float(r.z >> 21u) / 2047.0;
            rgb += polish * radiance.radiance(mirror, pr * pr);
        }
    }
}

/// The same from the prefiltered texels, read from `sharpIn` (the shade's
/// shadeAux): the coat plus the polish, to add to the splat's colour.
/// sharpBase = 2 x kCompactBins + capacity (compact.slang's sharpAt).
public float3 compactDrawSharp(StructuredBuffer<uint> sharpIn, uint slot, uint sharpBase, float2 offset,
                               StructuredBuffer<uint> envTexels, uint envBaseSide) {
    const uint at = sharpBase + 5u * slot;
    const uint4 head = uint4(sharpIn[at], sharpIn[at + 1u], sharpIn[at + 2u], sharpIn[at + 3u]);
    CompactDrawTexels texels;
    texels.texels = envTexels;
    texels.baseSide = envBaseSide;
    float3 rgb = float3(0.0);
    compactDrawAddSharp(rgb, head, sharpIn[at + 4u], offset, texels);
    return rgb;
}
