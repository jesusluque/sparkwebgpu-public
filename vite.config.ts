import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";
import arraybuffer from "vite-plugin-arraybuffer";
import glsl from "vite-plugin-glsl";
import { slangBuild } from "./tools/slang-build/index.mjs";

const sparkRsDirectory = "rust/spark-rs/pkg";
if (!fs.existsSync(sparkRsDirectory) && !process.env.VITEST) {
  console.error(
    "\x1b[31m************************************************************************\x1b[0m",
  );
  console.error(
    "\x1b[31m Rust Wasm component not found, make sure to build them first.\x1b[0m",
  );
  console.error(
    "\x1b[31m Install Rust and run:\x1b[1m npm run build:wasm\x1b[0m",
  );
  console.error(
    "\x1b[31m************************************************************************\x1b[0m",
  );
  process.exit(1);
}

const assetsDirectory = "examples/assets";
const localAssetsDirectoryExist = fs.existsSync(assetsDirectory);
if (!localAssetsDirectoryExist) {
  console.log(
    "************************************************************************",
  );
  console.log(" Examples assets will be fetched from an external server.");
  console.log(
    " To work offline you can download them: npm run assets:download",
  );
  console.log(
    "************************************************************************",
  );
}

/**
 * SPARK_WASM=external (`npm run build:site`, the demo site's build): the
 * WASM as a file beside the bundle (spark_rs_bg.wasm, fetched relative to
 * it) instead of a base64 literal in it. A page then holds neither the
 * ~2.4 MB literal in the bundle's source nor its decoded string (thread
 * CU). The default build (the npm package's) keeps it inline.
 */
function sparkWasmExternal() {
  const external = process.env.SPARK_WASM === "external";
  const source = path.resolve(import.meta.dirname, "src/wasmSource.ts");
  return {
    name: "spark-wasm-external",
    load(id: string) {
      if (!external || path.resolve(id) !== source) return null;
      return [
        'const NAME = "spark_rs_bg.wasm";',
        "export function wasmBytes() {",
        "  return fetch(new URL(NAME, import.meta.url)).then((r) => {",
        "    if (!r.ok) throw new Error(`${NAME}: ${r.status}`);",
        "    return r.arrayBuffer();",
        "  });",
        "}",
      ].join("\n");
    },
    generateBundle(this: {
      emitFile: (f: {
        type: "asset";
        fileName: string;
        source: Uint8Array;
      }) => void;
    }) {
      if (!external) return;
      this.emitFile({
        type: "asset",
        fileName: "spark_rs_bg.wasm",
        source: fs.readFileSync(
          path.resolve(
            import.meta.dirname,
            sparkRsDirectory,
            "spark_rs_bg.wasm",
          ),
        ),
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  const isMinify = mode === "production";
  const isFirstPass = mode === "production";

  return {
    appType: "mpa",

    plugins: [
      arraybuffer(),
      sparkWasmExternal(),
      glsl({
        include: ["**/*.glsl"],
      }),
      slangBuild(),

      {
        // The WebGPU backend (src/webgpu/index.ts) is a chunk SparkRenderer
        // import()s (src/webgpuLoader.ts), so WebGL apps don't download it,
        // and the "@sparkjsdev/spark/webgpu" export: a stable name per format.
        name: "spark-chunk-names",
        outputOptions(output) {
          const base = output.format === "es" ? "module" : output.format;
          const suffix = isMinify ? ".min.js" : ".js";
          return {
            ...output,
            chunkFileNames: (chunk) =>
              chunk.facadeModuleId?.endsWith("src/webgpu/index.ts")
                ? `spark.webgpu.${base}${suffix}`
                : `[name]-[hash].${base}${suffix}`,
          };
        },
      },

      {
        name: "serve-node-modules-alias",
        configureServer(server) {
          const baseUrlPath = "/examples/js/vendor/";

          server.middlewares.use((req, res, next) => {
            if (!req.url?.startsWith(baseUrlPath)) return next();

            const relModulePath = req.url.slice(baseUrlPath.length); // safe substring
            const absPath = path.resolve("node_modules", relModulePath);

            if (fs.existsSync(absPath) && fs.statSync(absPath).isFile()) {
              const ext = path.extname(absPath);
              const contentType =
                {
                  ".js": "application/javascript",
                  ".mjs": "application/javascript",
                  ".css": "text/css",
                  ".json": "application/json",
                }[ext] || "application/octet-stream";

              res.setHeader("Content-Type", contentType);
              fs.createReadStream(absPath).pipe(res);
            } else {
              res.statusCode = 404;
              res.end(`Not found: ${relModulePath}`);
            }
          });

          console.log(`📦 Dev alias active: ${baseUrlPath} → node_modules/*`);
        },
      },
    ],

    resolve: {
      // This checkout's own WASM, also where node_modules is shared with
      // another checkout (a git worktree with its own Rust).
      alias: {
        "spark-rs": path.resolve(import.meta.dirname, sparkRsDirectory),
      },
    },

    build: {
      minify: isMinify,
      lib: {
        entry: path.resolve(import.meta.dirname, "src/index.ts"),
        name: "spark",
        formats: ["es", "cjs"],
        fileName: (format) => {
          const base = format === "es" ? "spark.module" : `spark.${format}`;
          return isMinify ? `${base}.min.js` : `${base}.js`;
        },
      },
      sourcemap: true,
      rollupOptions: {
        external: ["three", /^three\/addons/],
        // Lets the main entry export what the WebGPU chunk imports from it,
        // rather than both importing a third, shared chunk.
        preserveEntrySignatures: "allow-extension",
        output: {
          globals: {
            three: "THREE",
          },
        },
      },
      emptyOutDir: isFirstPass,
    },

    worker: {
      rollupOptions: {
        treeshake: true,
      },
      plugins: () => [
        glsl({
          include: ["**/*.glsl"],
        }),
      ],
    },

    server: {
      watch: {
        usePolling: true,
      },
      port: 8080,
    },

    optimizeDeps: {
      force: true,
      exclude: ["three"], // prevent Vite pre-bundling
    },

    // Expose SPARK_* env vars on import.meta.env (e.g. SPARK_ENABLE_HOOKS for
    // the test-only await points in src/hooks.ts). Unset vars are absent, so
    // checks against them fold to false in normal builds.
    envPrefix: ["VITE_", "SPARK_"],

    define: {
      sparkLocalAssets: localAssetsDirectoryExist,
    },

    test: {
      setupFiles: ["test/unit/setup.ts"],
      coverage: {
        provider: "v8",
      },
      restoreMocks: true,
    },
  };
});
