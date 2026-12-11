import { describe, expect, it } from "vitest";
// @ts-expect-error: a plain .mjs build script, untyped
import {
  check,
  preprocess,
} from "../../tools/slang-build/compute-only-check.mjs";
// @ts-expect-error: a plain .mjs build script, untyped
import { findSlangc } from "../../tools/slang-build/index.mjs";

// COMPACT_COMPUTE_ONLY (thread DH): compact.slang and env.slang as a
// compute-only Metal/CUDA host compiles them (openFXplayer for Argonaut).
describe("slang COMPACT_COMPUTE_ONLY", () => {
  it("preprocesses #ifdef / #ifndef / #else", () => {
    const src = [
      "a",
      "#ifndef X",
      "b",
      "#else",
      "c",
      "#endif",
      "#ifdef X",
      "d",
      "#endif",
      "e",
    ].join("\n");
    const on = preprocess(src, new Set(["X"]))
      .split("\n")
      .filter(Boolean);
    const off = preprocess(src, new Set()).split("\n").filter(Boolean);
    expect(on).toEqual(["a", "c", "d", "e"]);
    expect(off).toEqual(["a", "b", "e"]);
  });

  it.skipIf(!findSlangc())(
    "compiles to WGSL and Metal with buffers only, the cbuffer last",
    () => {
      const { report } = check({ quiet: true });
      const compact = report["athenea_adapter/compact.slang"];
      const env = report["athenea_adapter/env.slang"];
      expect(compact.cbuffer).toBe(`compactParams@${compact.buffers.length}`);
      expect(env.cbuffer).toBe(`envParams@${env.buffers.length}`);
      expect(Object.keys(compact.kernels)).not.toContain(
        "atheneaCompactMotion",
      );
      expect(Object.keys(compact.kernels)).not.toContain(
        "atheneaCompactEnvAtlas",
      );
      expect(Object.keys(env.kernels)).toHaveLength(5);
    },
    120_000,
  );
});
