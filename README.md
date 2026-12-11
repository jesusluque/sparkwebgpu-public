# sparkwebgpu

**sparkwebgpu** is an unofficial fork of World Labs' [Spark](https://github.com/sparkjsdev/spark), the 3D Gaussian splatting renderer for three.js, with a WebGPU backend added. It is not affiliated with or endorsed by World Labs; for the original project, its documentation and its npm package (`@sparkjsdev/spark`), go to [sparkjs.dev](https://sparkjs.dev/).

The GPU code of the fork is written in [Slang](https://shader-slang.org) and compiled offline to WGSL (`slang/`, `tools/slang-build`, generated WGSL in `src/webgpu/generated/`). WebGL2 stays the default and behaves as in Spark; `new SparkRenderer({ backend: "webgpu" })`, or handing it three's `WebGPURenderer`, turns WebGPU on.

aofx is a git submodule (`aopenfx/`): `npm run build:slang` builds its effect kernels from it (`slang/fx/aofx.json`), so clone with `git clone --recursive` (or `git submodule update --init`) to rebuild the shaders. `npm run build` alone uses the committed WGSL.

- Version: **2.4.0-webgpu.1** (Spark 2.4.0 plus its `main` up to 9e7ecaff, 8 Dec 2026)
- Demos: [sparkwebgpu.lucab.co.uk](https://sparkwebgpu.lucab.co.uk)
- License: MIT, the same as Spark (`LICENSE`)

## What's new in 2.4.0-webgpu.1

From Spark (upstream 2.4.0 and the commits after it):

- SPZ v4 files (zstd), SOG v3 and chunked SOG decoding
- `PagedSplatsFetcher`: paged splats read through a `FetchSource` (a file in memory, a URL or your own)
- RAD and SPZ compression on `flate2`: faster to write and to read
- A worker that traps in WASM is replaced instead of hanging the queue
- Renderer, LoD and dispose fixes: no needless re-sorts while LoD levels change or splats move, splat size from the viewport being drawn, the LoD pixel limit from the camera's projection, the LoD raycast's packed encoding, empty boxes of LoD-only meshes
- The 2D covariance's eigenvectors without cancellation (long thin splats keep their footprint); ported to the WebGPU draw and to the compact path

In the WebGPU backend:

- **Compact relit path**: relighting inside the draw from a clustered-PCA transfer (about 42 B per resident Gaussian), paged by error bands and streamed with HTTP Range requests; back-face and occlusion culling in the traversal, a still-camera fine frame, per-pixel sharp lobes from a filterable environment atlas. It is what streams a whole car baked at 5120 to a phone
- **Skinning in the compact path**: 16 B of skin per node (4 joints, weights and weight gradients), zonal transfer, bounds widened over every pose of the clips
- **LoD cut as pure Rust** (`spark_lib::lod_cut`, `compact_pool`) with an optional C ABI (`rust/spark-lodcut-capi`, `libspark_lodcut.a` + `spark_lodcut.h`), and a traversal that runs the pieces of an asset in parallel with the same cut, bit for bit
- **Compute-only build of the compact shaders** (`COMPACT_COMPUTE_ONLY`, `npm run check:slang:compute`) for hosts with their own rasteriser, with `kCompactThroughOut` (the sky seen through glass handed out per splat, for screen-space refraction) and `kCompactDomeTurn` (the dome prepared once; its turn and intensity are uniforms)
- **`.athv` player** (`examples/webgpu/athv-player.js`, `athv-live.html`): athenea's Gaussian video streams (HEVC all-intra with the data in the planes) decoded with WebCodecs and a WGSL kernel into the renderer. Luma and YCoCg chroma layouts, SH up to degree 1, a lossless geometry layer with keyframes and residuals, motion prediction up to order 3, geometry in the video, volumes, relightable streams, adaptive position bits per block, an HDR dome sent in band, temporal smoothing with a stable order, and an adaptive-bitrate ladder with manual steps. Streams it cannot decode are refused with a message
- **Local streaming server** (`tools/srt-live/`): WebSocket over HTTPS on the LAN with a clock, whole-frame drops for slow clients and per-client renditions; a VOD segmenter; probe pages for WebGPU, HEVC decode limits and bit exactness
- **`kernel: "athenea"`** draw option: the alpha and cut-off of athenea's rasteriser, for comparing against its renders
- **TAA** as an aofx effect (`org.aopenfx.taa`) with per-splat motion vectors, also for skinned splats; experimental and off by default
- **Prefetch** of LoD pages along the camera's motion
- **Loading effect** in the compact path: nodes still waiting for their pages are drawn pixelated and tinted, and fade as the pages land
- `floor_shadow --up y` for contact-shadow catchers baked in a Y-up stage; refraction of solid glass in the compact path; the IOR carried in the compact files

Earlier work is in [CHANGELOG.md](CHANGELOG.md) and in `docs/docs/webgpu*.md`.

## Features

The fork adds, on WebGPU:

- Generate, sort and draw as compute and render pipelines: a GPU radix sort in the same frame, drawn with an indirect count
- LoD and paged `.rad` streaming on storage buffers; an optional tile rasteriser in compute
- A generic per-Gaussian attribute schema, read in Slang, carried through LoD building and paging ([docs](docs/docs/webgpu-attributes.md))
- A WGSL backend for dyno, and automatic GLSL to WGSL translation of user dynos
- Post effects from [aofx](https://github.com/jesusluque/aopenfx) ([docs](docs/docs/webgpu-fx.md))
- athenea's relighting: `.athc` clouds with transfer, dome relighting, glass, skinning and light groups ([docs](docs/docs/webgpu-athenea-relight.md))
- Exact surfels per splat, splats that keep their mass below a pixel, progressive accumulation for a still view

And everything Spark does:

- Integrates with THREE.js rendering pipeline to fuse splat and mesh-based objects
- Portable: Works across almost all devices, targeting 98%+ WebGL2 support
- Renders fast even on low-powered mobile devices
- Render multiple splat objects together with correct sorting
- Most major splat file formats supported including: [.PLY](https://github.com/graphdeco-inria/gaussian-splatting) (also [compressed](https://blog.playcanvas.com/compressing-gaussian-splats/#compressed-ply-format)), [.SPZ](https://github.com/nianticlabs/spz), [.SPLAT](https://github.com/antimatter15/splat), [.KSPLAT](https://github.com/mkkellogg/GaussianSplats3D), [.SOG](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/)
- Render multiple viewpoints simultaneously
- Fully dynamic: each splat can be transformed and edited for animation
- Real-time splat color editing, displacement, and skeletal animation
- Shader graph system to dynamically create/edit splats on the GPU

Spark's own examples are at [sparkjs.dev/examples](https://sparkjs.dev/examples/); their WebGPU ports are in `examples/webgpu/`.

## Getting Started

sparkwebgpu is not on npm. Install the built package from a release, or build it from source (below):

```shell
npm install https://github.com/jesusluque/sparkwebgpu-public/releases/download/v2.4.0-webgpu.1/sparkwebgpu-2.4.0-webgpu.1.tgz
```

```js
import * as THREE from "three/webgpu";
import { SparkRenderer, SplatMesh } from "sparkwebgpu";

const renderer = new THREE.WebGPURenderer();
const spark = new SparkRenderer({ renderer });
scene.add(spark);
scene.add(new SplatMesh({ url: "https://sparkjs.dev/assets/splats/butterfly.spz" }));
```

With three's `WebGLRenderer` it runs as Spark does. WebGL apps don't download the WebGPU backend: it is a separate file, `spark.webgpu.module.js`, which `SparkRenderer` loads on demand. The WebGPU-only API (`WgpuSplatRenderer`, `WgpuLod`, `fx`, `SplatAttributes`, ...) is imported from `sparkwebgpu/webgpu`.

The examples and tests in this repository still import the library as `@sparkjsdev/spark`, through an import map or an alias, so that code written for Spark runs unchanged.

See the [WebGPU backend docs](docs/docs/webgpu.md) and the migration guide with the ported examples, [examples/webgpu/README.md](examples/webgpu/README.md).

## Run Examples locally

Install [Rust](https://www.rust-lang.org/tools/install) if it's not already installed in your machine.

Next, build the library by running:
```
npm install
npm run build:wasm
npm run build
```
This will first build the Rust Wasm component (`npm run build:wasm`), then the library itself (`npm run build`).

The examples fetch assets from a remote URL. This step is optional, but offline development and faster loading times are possible if you download and cache the assets files locally with the following command:
```
npm run assets:download
```

Once you've built it and optionally downloaded the assets, you can now run the examples:
```
npm start
```
This will run a dev server by default at [http://localhost:8080/](http://localhost:8080/). Check the console log output to see if yours is served on a different port.

## Develop and contribute to the project

### Build troubleshooting

First try cleaning all the build files and re-building everything:
```
npm run clean
npm install
npm run build:wasm
npm run build
```

There's no versioning system for assets. If you need to re-download a specific file you can delete that asset file individually or download all assets from scratch:

```
 npm run assets:clean
 npm run assets:download
```

### Ignore dist directory during development

To ignore the dist directory and prevent accidental commits and merge conflicts

```
git update-index --assume-unchanged dist/*
```

To revert and be able to commit into to the dist directory again:

```
git update-index --no-assume-unchanged dist/*
```

To list ignored files in case of need to troubleshoot

```
git ls-files -v | grep '^[a-z]' | cut -c3-
```

### Build docs and site

Install [Mkdocs Material](https://squidfunk.github.io/mkdocs-material/)

```
pip install mkdocs-material
```

If you hit an `externally managed environment` error on macOS and if you installed python via `brew` try:

```
brew install mkdocs-material
```

Edit markdown in `/docs` directory

```
npm run docs
```

### Build Spark website

Build the static site and docs in a `site` directory.

```
npm run site:build
```

You can run any static server in the `site` directory but for convenience you can run

```
npm run site:serve
```

### Deploy Spark website

The following command will generate a static site from the `docs` directory and push it to the [repo](https://github.com/sparkjsdev/sparkjsdev.github.io) that hosts the site via `gh-pages`

```
npm run site:deploy
```

### Compress splats

To compress a splat to [spz](https://scaniverse.com/spz) run

`npm run assets:compress <file or URL to ply>`
