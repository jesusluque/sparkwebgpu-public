// env.slang's uniforms (AtheneaEnvParams), in a module of their own so that,
// under COMPACT_COMPUTE_ONLY, the cbuffer is declared here and laid out after
// every buffer of env.slang and of what it imports (lights.slang's
// iesRecords/iesValues): a compute-only host (openFXplayer for Argonaut,
// thread DH) binds the buffers in order and the cbuffer at index = their
// count. Without the define env.slang declares envParams itself, as before.
module env_params;

public struct AtheneaEnvParams {
    public uint  domes;          ///< 1
    public uint  level;          ///< sun: the search level; prefilter: the roughness level written
    public uint  projectLevel;   ///< the level env_project sums over
    public uint  samples;        ///< prefilter: directions a texel takes
    public uint  sourceLevel;    ///< prefilter: the coarsest level a sample may read (projectLevel)
    public uint  baseSide;       ///< the octahedral side of level 0
    public float roughness;      ///< prefilter: of this level
    public uint  residualLevel;  ///< the source level the residual copies (the sun's level)
    public uint  sourceWidth;    ///< the lat-long at level 0
    public uint  sourceHeight;
    public uint  residualLevels; ///< mips of the residual
    public uint  width;          ///< residual / mips: the level written
    public uint  height;
    public uint  sourceMipWidth; ///< mips: the level read
    public uint  sourceMipHeight;
    public uint  rowThreads;     ///< prefilter: threads a grid row (a level past 65535 groups takes rows)
    public uint  sourceBase;     ///< the level `skySource`'s level 0 is (AtheneaSky keeps no finer level
                                 ///< than the sun's: a 4k dome's 170 MB of float mips down to 11)
#ifdef COMPACT_COMPUTE_ONLY
    public uint  mipSourceOffset; ///< mips: the level read, in mipTarget (float4s; env.slang's buffer layout)
    public uint  mipTargetOffset; ///< mips: the level written, in mipTarget
#endif
};

#ifdef COMPACT_COMPUTE_ONLY
public ConstantBuffer<AtheneaEnvParams> envParams;
#endif
