# XE Imagen

Run **Ideogram 4.6 Dev**, **FLUX.3 Image Klein** and **Anima Turbo 1.2b** locally on the **Intel Arc Pro B70**. One C++20 executable includes a Vue web studio, an HTTP API and a command-line renderer. The engine runs OpenCL kernels through Level Zero and uses Intel XMX for the image transformer and text encoder.

[Quick start](docs/QUICKSTART.md) · [Studio tour](#what-you-can-do) · [Install FLUX.3](docs/QUICKSTART.md#optional-flux3-image-klein) · [Install Anima](docs/ANIMA.md#install) · [Benchmarks](#performance-on-the-b70) · [Image pairs](#seven-scenes-in-two-models) · [Architecture](docs/ARCHITECTURE.md) · [Build](#build-from-source) · [HTTP API](#http-example)

| Ideogram 4.6 Dev | FLUX.3 Image Klein |
| :---: | :---: |
| ![Ideogram watercolor of a Venetian canal with a green boat and an ochre bridge](docs/assets/canal-ideogram.webp) | ![FLUX watercolor of the same Venetian canal with a green boat and an ochre bridge](docs/assets/canal-flux3.webp) |

*Venice after rain* · Watercolor · 1920 × 1280 · Seed 25167 · [Exact prompt](benchmarks/SHOWCASE.md#canal)

## Choose a model

Choose a model in the upper-right corner of **Generate**, next to **GPU**. Studio remembers the sampling settings for each model and restores the original model when you open a past job. The server keeps one image model resident and releases it when you switch.

| | Ideogram 4.6 Dev | FLUX.3 Image Klein | Anima Turbo 1.2b |
| --- | --- | --- | --- |
| Setup | [Base model](docs/QUICKSTART.md#2-supply-the-model-files) | [Two more checkpoints](docs/QUICKSTART.md#optional-flux3-image-klein) | [Three more checkpoints](docs/ANIMA.md#install) |
| Prompt controls | Natural language, structured text, palettes and boxes | Captions, reference instructions and layouts as text | Positive text with optional weights |
| Default sampling | 12 steps · Euler · Ideogram4 | 16 steps · Euler · Simple | 10 steps · Euler · Simple |
| Editing and references | Up to 16 images | Up to 10 images | Text to image only |
| Maximum square size | 4096 × 4096 | 4096 × 4096 | 1920 × 1920 |
| Speed optimizations | INT8 projections, staged Q/K and optional transformer cache | INT8 Q/K with BF16 values and reference reuse | Late INT8 projections and final-step block prediction |
| CLI and HTTP model ID | `ideogram` (default) | `flux3` | `anima` |

All three models offer **Quality** and **Speed** using one checkpoint per model. Ideogram and FLUX.3 use INT8 ConvRot checkpoints with BF16 diffusion projections in Quality. Anima loads BF16 weights and prepares additional INT8 copies when entering Speed. Studio hides Layout, Edit and reference controls for Anima.

Check each image's `profile`, `precision`, `approximations` and `full_network` fields to see which optimizations actually ran. See [Speed diagnostics](benchmarks/ABLATIONS.md) for individual opt-outs and paired tests.

### Anima Turbo examples

| The observatory | Orange radio |
| :---: | :---: |
| ![Anima screen print of a gold telescope, an observatory and a fox under an indigo sky](docs/assets/anima-observatory.png) | ![Anima rendering of an orange portable radio with a braided strap on a wooden table](docs/assets/anima-radio.png) |
| 1152 × 768 · Seed 76253 | 960 × 640 · Seed 810 |

Both images are original **Quality** PNGs from the [Anima benchmark](docs/ANIMA.md#profile-timings), rendered with 12 Euler steps and the Simple scheduler. [Reproduce the observatory](#add-anima-turbo-12b).

## Performance on the B70

### Warm paired benchmark

On the [validated source build](docs/VALIDATION.md), the median time to a 1152 × 768 PNG was **2.44 s** for Anima Quality, **6.83 s** for FLUX.3 Quality and **10.32 s** for Ideogram Quality. Each bar covers five images after warmup with a repeated prompt. The chart uses stock ComfyUI for timing. Separate deterministic runs supplied the reference images for scoring.

![B70 median seconds to PNG and interquartile ranges](benchmarks/paired-b70.svg)

[Reproduce the measurements](benchmarks/PAIRED.md). Timing version 2 includes preflight, tokenization and reading references. Do not add the legacy setup fields to the reported total.

### Historical native timings · 15 December 2026

Mean seconds per image through PNG output with the model already loaded. **Compare within each row.** The suites use different prompts, resolutions and step counts.

| Model | Workload | Previous Speed | Updated Speed |
| --- | --- | ---: | ---: |
| Ideogram 4.6 Dev | 3 scenes · 12 steps | 11.896 s | 11.772 s |
| FLUX.3 Image Klein | 3 scenes · 16 steps | 8.228 s | 7.990 s |

Each run rendered the radio, mountaineer and Venice after one warm-up image. The small differences in these [two-run measurements](benchmarks/shared-speed-b70.json) need more repetitions to establish a speedup.

**Why did editing take 17.476 s in one report and 14.85 s in another?** The [shared Speed report](benchmarks/SHARED-SPEED.md) averaged two Fullcoat runs. The [staged QK report](benchmarks/STAGED-QK.md) averaged Fullcoat, Snow and Portrait and included preflight. Compare Fullcoat alone at 1280 × 1920, seed 952881. Both produced identical RGB. The staged run took 14.772 s plus 0.086 s preflight. The later runs averaged 17.476 s before preflight. Model loading rose from 0.742 to 3.780 s while denoising fell from 13.014 to 12.661 s. The historical reports do not establish which pages were resident. [Phase data and controlled replay](benchmarks/PAIRED.md#historical-edit).

### Anima Turbo vs. ComfyUI

| Profile | Warm time | Throughput vs. ComfyUI | Mean RGB SSIM | Lowest RGB SSIM |
| --- | ---: | ---: | ---: | ---: |
| ComfyUI · default node cache | 2.017 s | 1.00× | Reference | Reference |
| XE Imagen Quality | **1.642 s** | 1.23× | 0.997718 | 0.996867 |
| XE Imagen Speed | **1.442 s** | 1.40× | 0.976125 | 0.954143 |

Each engine ran the same eleven scenes twice at 960 × 640 or 1152 × 768 in both orientations, with 8, 10 or 12 steps. Timings exclude the first image of each run. RGB SSIM measures all eleven scenes against deterministic ComfyUI. Speed switches large projections to INT8 late in sampling and predicts three blocks on the final evaluation of eligible 8–12 step Simple Euler jobs. [Method and reproduction](docs/ANIMA.md#b70-validation) · [Raw results](benchmarks/anima-profiles-b70.json)

### Ideogram and FLUX.3 vs. ComfyUI · earlier seven-scene study

The charts below use the [seven-scene Speed build](benchmarks/STAGED-QK.md) from before the latest shared kernel changes. They include model loading. **Ideogram** averaged **22.19 s** in Speed against 51.18 s in ComfyUI (2.31×). **FLUX.3** averaged **15.81 s** against 35.82 s in ComfyUI (2.26×). Quality and ComfyUI timings are from 14 December. The latest native comparison above used a smaller workload and did not rerun ComfyUI.

![Mean time through PNG, percentage of time saved and mean RGB SSIM by model and profile](docs/assets/speed-kernels-time.svg)

Each prompt ran once per configuration in a fresh process, from model loading through PNG output. The weights were in the operating system’s file cache and had to be loaded onto the GPU for every run. All seven scenes use 1920 × 1280 or 1280 × 1920 pixels. Both models use Euler with CFG 1, each at its own default step count and schedule. A resident Studio session can be faster.

![Individual RGB SSIM scores for both models in Quality and Speed across seven subjects](docs/assets/speed-kernels-ssim.svg)

Each score compares the original PNG with **ComfyUI running the same model**. A score of 1 means identical pixel structure. SSIM does not tell you which picture looks better or whether a model followed the prompt. Three Ideogram scenes remain below 0.95 in Speed. The lowest Speed score for Ideogram was **0.7939** on the mountaineer. The lowest Speed score for FLUX.3 was **0.9744** on the radio. See how the [climbing rope changes sides](benchmarks/SHOWCASE.md#a-closer-look-at-the-climbing-rope).

**A note on the watercolor.** Two Ideogram runs in ComfyUI with the same caption, seed, noise and schedule scored **0.8605** against each other. Each XE Imagen profile reproduced its own pixels exactly in that check. See the [repeat measurements](benchmarks/SHOWCASE.md#repeat-measurements).

[Seven-scene Speed timings](benchmarks/STAGED-QK.md) · [Original comparison and prompts](benchmarks/SHOWCASE.md) · [Speed data](benchmarks/staged-qk-b70.json) · [Original data](benchmarks/showcase-b70.json) · [Reproduce the benchmark](benchmarks/SHOWCASE.md#reproduce-the-benchmark)

### Editing and caching

- **FLUX.3** averaged **14.85 s** in Speed against **77.04 s** in ComfyUI for three [full-resolution reference edits](benchmarks/STAGED-QK.md#all-scenes), with mean RGB SSIM **0.9593**. All five edits, including two multi-reference cases, matched the previous Speed output pixel for pixel.
- **Ideogram** averaged **6.24 s** with the optional Balanced cache and **7.88 s** with caching off in a separate [five-image warm run](benchmarks/README.md#shared-speed-attention-update) at smaller sizes. Mean SSIM against ComfyUI was **0.9546** and **0.9613**, respectively. The cache defaults to off.

See the [earlier warm benchmarks](benchmarks/README.md), [4096 × 4096 tests](benchmarks/README.md#speed-with-int8-attention) and [experimental INT8 V measurements](docs/IMAGEGEN-EXPERIMENT.md#experimental-int8-values) for other workloads.

## Seven scenes in two models

The Venice watercolor above and the six pairs below use the same prompt, seed and dimensions on both sides. All previews show **Quality** renders. Select an image to inspect the full-size WebP. The [benchmark notes](benchmarks/SHOWCASE.md) include every prompt and the settings used for each picture.

| Ideogram 4.6 Dev | FLUX.3 Image Klein |
| :---: | :---: |
| ![Ideogram 3D rendering of an orange FM radio on a powder blue sweep](docs/assets/radio-ideogram.webp) | ![FLUX 3D rendering of an orange FM radio on a powder blue sweep](docs/assets/radio-flux3.webp) |
| **[FM 87.5](benchmarks/SHOWCASE.md#radio)** · 3D product render | Seed 140703 |
| ![Ideogram landscape of a waterfall and a red-roofed house on the Faroe Islands](docs/assets/cliffs-ideogram.webp) | ![FLUX landscape of a waterfall and a red-roofed house on the Faroe Islands](docs/assets/cliffs-flux3.webp) |
| **[Faroe Islands](benchmarks/SHOWCASE.md#cliffs)** · Landscape | Seed 702988 |
| ![Ideogram portrait of a passenger in a red windbreaker looking back on a ferry](docs/assets/ferry-ideogram.webp) | ![FLUX portrait of a passenger in a red windbreaker looking back on a ferry](docs/assets/ferry-flux3.webp) |
| **[Aegean crossing](benchmarks/SHOWCASE.md#ferry)** · Film portrait | Seed 284192 |

<details>
<summary>Three more pairs · Rice terraces, forest in oils and a mountaineer at dawn</summary>

| Ideogram 4.6 Dev | FLUX.3 Image Klein |
| :---: | :---: |
| ![Ideogram landscape of water-filled terraces in northern Vietnam](docs/assets/terraces-ideogram.webp) | ![FLUX landscape of water-filled terraces in northern Vietnam](docs/assets/terraces-flux3.webp) |
| **[Monsoon light](benchmarks/SHOWCASE.md#terraces)** · Landscape | Seed 410593 |
| ![Ideogram oil painting of a red fox crossing a log in a forest](docs/assets/forest-ideogram.webp) | ![FLUX oil painting of a red fox crossing a log in a forest](docs/assets/forest-flux3.webp) |
| **[Forest crossing](benchmarks/SHOWCASE.md#forest)** · Oil on canvas | Seed 215302 |
| ![Ideogram portrait of a mountaineer in an orange hat at sunrise](docs/assets/summit-ideogram.webp) | ![FLUX portrait of a mountaineer in an orange hat at sunrise](docs/assets/summit-flux3.webp) |
| **[First light](benchmarks/SHOWCASE.md#summit)** · Alpine portrait | Seed 781923 |

</details>

## What you can do

Studio has two tabs. **Generate** keeps the prompt, references and settings on the left and the result or layout on the right. **Gallery** lets you find past renders and open them in the viewer. Select a model to see the tools it supports.

![XE Imagen Studio showing the FLUX.3 watercolor, its prompt and model selector](docs/assets/studio.jpg)

| Tool | Features |
| --- | --- |
| Generate | Text prompts, optional local Qwen3-VL enhancement, unsigned 64-bit seeds, batches, sampler and scheduler selection, custom sigma schedules |
| Layout | Drag and resize text and object boxes, link related objects, edit palettes and import or export structured prompts |
| Edit | Detect regions, move or copy crops, regenerate masked areas from the original image, restore nearly unchanged pixels with Snapback |
| Gallery | Share results, references, recipes and star ratings across devices. Search prompts, tags and image content in one field |
| Server | Serial GPU queue, cancellation and live progress. Keep weights resident across jobs or put the GPU to sleep |

[Edit a layout](#edit-a-layout) · [Browse jobs](#results-and-jobs) · [Search the gallery](#shared-gallery-and-semantic-search)

## Get started

XE Imagen targets Linux x86-64. Run `xe-imagen devices` for the detected architecture, device memory, maximum allocation size and support level. Studio reports `support_tier`, `support_reason` and `gpu_arch` for the first Level Zero GPU in `GET /health`.

| Support level | Hardware |
| --- | --- |
| `verified` | Intel Arc Pro B70 (0xe223, G31), tested on hardware |
| `experimental` | Other Intel Battlemage G21 and G31 devices with reported memory limits. Both compiler targets pass the spill gate. Generation and persistent sessions still need testing on each physical card. |
| `unsupported` | No accessible GPU, a different vendor or architecture, or missing memory limits |

The status describes hardware support. Each job also has to fit the device memory and single-allocation limits. A smaller card may fit Anima and reject a larger model. Use `xe-imagen plan MANIFEST` to inspect the model estimates. `XE_VRAM_CAP_GIB` can lower the runtime budget for testing. A simulated cap does not validate another GPU.

During the [earlier Ideogram CLI batch](benchmarks/README.md) the highest tracked allocations were 24.65 GiB in Quality and 16.66 GiB in Speed, rounded up. These figures include live engine buffers for this workload. They are not minimum VRAM requirements. Resolution, reference images, input length, persistent sessions, driver allocations and other workloads affect the actual requirement.

**Model files are separate.** Follow the [quick start](docs/QUICKSTART.md) for runtime packages, the base model and tokenizer preparation. Read the [Ideogram model agreement](https://ideogram.ai/legal/ideogram-4-6-non-commercial-model-agreement/) and, for FLUX.3, the [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md) before obtaining weights. For Anima, review the [CircleStone license](https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/LICENSE.md).

For a ready-made binary, see [Releases](https://github.com/Danmoreng/xe-imagen/releases) or the artifacts of a successful [Linux build](https://github.com/Danmoreng/xe-imagen/actions/workflows/linux.yml). Both archives include Studio. For all three models, choose an archive containing both `tools/imagegen/flux3-int8.json` and `tools/imagegen/anima-turbo.json`, or build the current source. Choose **core** for the generator or **search** for additional visual search support. No models are bundled.

## Build from source

Use Node.js 24 and npm to build Studio. Only the compiled executable, system libraries, GPU runtime and external model files are needed to run it. Install a working Intel Level Zero driver before rendering. The source build can compile and test without a GPU.

### Ubuntu 24.04

```sh
sudo apt-get update
sudo apt-get install build-essential cmake pkg-config git curl libpng-dev libjpeg-dev \
  libicu-dev libsqlite3-dev libssl-dev nlohmann-json3-dev libze1 libtbb12
# Install Node.js 24 with npm, then run from the project root.
scripts/intel-sdk.sh
scripts/build.sh --sdk --test
build/xe-imagen options
```

The first script downloads six pinned Intel packages from upstream GitHub releases, checks each SHA-256 digest and extracts a local build toolchain into `.cache/`. It leaves the host driver alone. See [the package lock](scripts/intel-ubuntu.lock).

### Arch Linux

```sh
sudo pacman -S --needed base-devel cmake git nodejs npm libpng libjpeg-turbo icu sqlite \
  openssl nlohmann-json level-zero-headers level-zero-loader intel-compute-runtime intel-graphics-compiler
scripts/build.sh --test
build/xe-imagen options
```

Use a recent Battlemage-capable `ocloc`. The tested compiler was 26.35.39758.10 with IGC 2.41.5. Override `OCLOC` if the executable is outside PATH. The build checks all [kernel entry points](kernels/build.mjs) on each of bmg_g21 and bmg_g31 for register spills, then embeds both sets of binaries and SPIR-V.

### Optional visual search build

On Ubuntu install `libvulkan-dev glslc spirv-headers`. On Arch install `vulkan-headers vulkan-icd-loader shaderc spirv-headers`. GPU indexing also requires an Intel Vulkan driver. The following commands fetch the pinned llama.cpp source and build the optional backend. No weights are downloaded.

```sh
scripts/search-source.sh
BUILD_DIR=build-search scripts/build.sh --sdk --test --gemma .cache/llama.cpp
```

Omit `--sdk` when using a system compiler and Level Zero development files. Use the resulting `build-search/xe-imagen` executable in place of `build/xe-imagen` below.

## Prepare the model once

Follow the [quick start](docs/QUICKSTART.md#2-supply-the-model-files) for the model files and pinned ComfyUI checkout. The commands below use the same data directory.

Review the [Ideogram model agreement](https://ideogram.ai/legal/ideogram-4-6-non-commercial-model-agreement/) before obtaining the model. Place authorized local copies of the diffusion transformer, Qwen3-VL encoder and Flux.2 VAE in the paths specified by the [manifest](tools/imagegen/ideogram46-int8.json), relative to a model directory outside Git. Set `M` below to a manifest in that directory.

Use a local copy of the [pinned ComfyUI source](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd) to prepare the tokenizer, templates and normalization data offline. The native prepare command checks the assets by SHA-256. The planner verifies the model files.

```sh
ROOT="$HOME/.local/share/xe-imagen"
M="$ROOT/models/ideogram46-int8.json"
mkdir -p "$ROOT/models" "$ROOT/outputs"
test -e "$M" || cp tools/imagegen/ideogram46-int8.json "$M"
build/xe-imagen prepare "$M" "$ROOT/ComfyUI"
build/xe-imagen plan "$M"
build/xe-imagen inspect "$M" --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114
```

### Add FLUX.3 Image Klein

Place the [FLUX.3 transformer and Qwen3-VL-4B encoder](docs/QUICKSTART.md#optional-flux3-image-klein) in the same model tree. Both models share the VAE and the prepared tokenizer. Keep the Ideogram manifest as the entry point.

```sh
test -e "$ROOT/models/flux3-int8.json" || cp tools/imagegen/flux3-int8.json "$ROOT/models/"
build/xe-imagen verify "$ROOT/models/flux3-int8.json"
build/xe-imagen generate "$M" @embedded "$ROOT/outputs/first-flux" --model flux3 \
  --mode speed --width 1536 --height 1024 --seed 140703 \
  --prompt 'A compact orange radio with a silver antenna on a powder blue studio sweep, 3D product rendering.'
```

See the [FLUX.3 guide](docs/FLUX3.md) for multi-reference editing, sampler options and the reference cache.

### Add Anima Turbo 1.2b

Follow the [Anima installation guide](docs/ANIMA.md#install) for the Turbo checkpoint with its conditioning adapter, Qwen3-0.6B Base and the Qwen Image VAE. Repeat `prepare` when upgrading an existing installation to add the T5 tokenizer. Keep the base manifest as the entry point.

```sh
test -e "$ROOT/models/anima-turbo.json" || cp tools/imagegen/anima-turbo.json "$ROOT/models/"
build/xe-imagen prepare "$M" "$ROOT/ComfyUI"
build/xe-imagen verify "$ROOT/models/anima-turbo.json"
build/xe-imagen generate "$M" @embedded "$ROOT/outputs/first-anima" --model anima \
  --mode quality --width 1152 --height 768 --steps 12 --seed 76253 \
  --prompt 'An old observatory in a meadow, blue hour, white wildflowers, gold stars. A fox sits on a low stone wall looking up at the telescope. Screen print, indigo and gold, ink texture, layered silhouettes.'
```

## Run Studio

Start the native HTTP server on a dedicated GPU. The same executable works from an empty directory when you supply absolute model and output paths.

```sh
build/xe-imagen serve --manifest "$M" --output "$ROOT/outputs" --port 8147
```

Open [Generate](http://127.0.0.1:8147/) or [Gallery](http://127.0.0.1:8147/gallery) on the same machine. The [layout shortcut](http://127.0.0.1:8147/layout) opens the editor inside Generate on supported models. The server binds to loopback, checks the host and browser origin and has no authentication. Keep it private. By default, the HTTP server and inference engine run in one process. It runs one GPU job at a time and holds up to 16 active and waiting jobs combined.

Add `--verified-cache "$HOME/.cache/xe-imagen/verified"` to verify configured checkpoints at startup and remember successful SHA-256 checks across restarts. On trusted local storage only unchanged files qualify for reuse. By default the server loads weights on demand and keeps them until memory pressure, an error, a host policy check or an explicit release ends the session.

For a warm start on a shared workstation, reserve the GPU first and add `--preload speed --isolate`. Choose `--preload quality` for BF16 image weights or `--preload none` to defer loading. The default `--session-idle forever` keeps the session warm. A positive number sets an idle timeout in seconds. Use `--session-idle 0` without preloading to release after every job. See [persistent weights and verification](docs/IMAGEGEN-EXPERIMENT.md#persistent-weights-and-verification) for memory measurements and guard integration.

The **GPU** menu at the top right shows memory held by XE Imagen in GiB. This excludes other applications and driver overhead. Open the menu for a breakdown and use **Load** to prepare the selected mode immediately. Changing the mode alone applies it to the next job. **Unload** releases memory until the next GPU request. **Sleep** also blocks GPU work until **Wake**. Studio, job results and Gallery remain accessible.

### Using the workspace

Start with a text prompt in **Generate**. Drag the handle below the prompt to resize it. The two arrows above the field step through prompt edits independently of layout undo and redo. Each history holds up to 80 edits. Visiting Gallery preserves both histories. Reloading the page restores your draft with empty histories. The arrows beside **Generate** at the bottom browse images.

- **Parameters** lets you choose Quality or Speed, a sampler, a scheduler and an unsigned 64-bit seed. Set **Batch** to submit several images at once. Each image increments the seed, wrapping at 64 bits.
- **Resolution** scales both dimensions together. Anima accepts multiples of 16 from 256 to 1920 pixels per side, with a maximum aspect ratio of 6:1. For Ideogram and FLUX.3, the same controls set the size of the result and the layout. These two models support up to 16,777,216 pixels (4096 × 4096 square) and use overlapping VAE tiles above 4,194,304 pixels. Choose another ratio or enter dimensions manually if only one size fits.
- **Picture references** appear as thumbnails in your prompt. Type **@** or click a thumbnail to insert a picture. Click a picture in the prompt to replace it. Reordering pictures keeps each mention linked to the same image. Studio uses the model's reference syntax when sending the request.
- **Enhance** (the sparkle icon) lets you review the result before changing your draft. **Apply layout** imports objects, text, style and boxes. For captions without coordinates, Studio suggests positions using placement hints and a grid. **Use description only** updates the prompt and keeps existing objects. **Use original JSON** retains the unmodified caption or edit instructions in a separate JSON editor. Paste a layout into the prompt to review it, or use **JSON** below the generation parameters.

#### Edit a layout

On Ideogram and FLUX.3, the **Objects** section appears below the generation settings. Leave it empty to work with text alone. Anima hides the layout tools.

![The selected radio box and its object settings beside the shared prompt, parameters and object list](docs/assets/layout.jpg)

1. Choose **+ Object** or **+ Text** and drag on the canvas. To try the scene above, open **Layout tools**, then **Layout → Import JSON** and choose the [radio layout](tools/imagegen/radio.json). A [poster layout](tools/imagegen/poster.json) is also available.
2. Select a box or its row in **Objects**. The settings open beside the selected box. Edit its description, colors, relationships or pixel bounds. Choose **Done** to keep changes or press Escape to cancel.
3. Drag a box to move it or use its handles to resize it. **Scene & style** controls the background and visual style. **Layout → Overlay** lets you trace the [radio image](docs/assets/radio-flux3.webp). This layout was traced after rendering. The benchmark used the plain caption.
4. Choose **Generate**. Use the picture and layout icons beside the full-screen button to switch views. **Set layout aside** keeps the description for text generation. **Resume layout** restores the scene.

The [offline HTML editor](tools/imagegen/layout.html) is also available.

#### Results and jobs

Open the full-size viewer for **Reuse**, **Edit**, layout actions and **Download**. **Reuse** restores the original settings. The tab remembers up to 30 working copies. Selecting a result keeps it in view as other jobs finish.

![Jobs sidebar showing recent renders, their settings and actions to reopen a result or its layout](docs/assets/jobs.jpg)

- Open **Jobs** at the bottom right to see the active job, waiting jobs and recent results. The button shows the pending count when jobs are waiting.
- During a render, change your settings and choose **Queue**. Each request gets its own settings. **Stop** cancels the active job at the next safe point. Remove individual waiting jobs or use **Clear pending** to leave the active job running. The Enhance dialog has its own stop button.
- **Job history** also includes older results from the shared gallery, even after a restart. Choose **View** to load the original prompt, seed, sampler, size, mode and available references. Choose **Layout** to open a working copy of the saved scene, boxes and object links. Older jobs can recover only what was saved. Captions without coordinates get suggested positions.
- You can close Studio after submission. The server saves completed renders to the shared gallery. The queue and recent job status live in memory until restart. The browser keeps draft settings, preferences and pending job bookmarks.

#### Model-specific settings

- **Edit** accepts up to 16 ordered references for Ideogram and ten for FLUX.3 within the upload budget. JPEG and WebP files are converted to PNG in the browser. **Start from Picture 1** uses the first upload for img2img. Denoise is adjustable with a starting image and a standard schedule. Without a starting image, Studio and the HTTP server use denoise 1. Custom schedules use their explicit sigmas. Snapback uses the first reference, or the starting image if there are no other references. Match output dimensions to the source for pixel restoration.
- **FLUX.3 Speed** uses INT8 queries and keys with BF16 values on long sequences. It automatically reuses reference features and, for eligible 16-step edits, an estimate of the change across 26 joint blocks. Fine details can vary. Quality evaluates every block. See [eligibility and measurements](docs/FLUX3.md#reference-cache).
- **Enhance** is optional. FLUX.3 uses the base Qwen3-VL-8B model without an adapter. For Ideogram, start the server with `--magic-lora /path/to/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` to enable it. This runs the native Qwen3-VL encoder with the Ideogram adapter at temperature zero. Greedy decoding uses speculative prompt lookup by default. Add `--magic-dflash /path/to/model.safetensors` to the server command for [hybrid DFlash and lookup](docs/IMAGEGEN-EXPERIMENT.md#speculative-magic-prompt-decoding) for both modes with zero or one reference image. Enhance produces an editable caption or edit instructions. Quality uses BF16 weights after adapter merging. Speed packs the merged weights to INT8. Both paths use BF16 activation inputs and a BF16 KV cache for XMX decoding. This can change the wording, subject details and length. See [Magic Prompt performance](docs/IMAGEGEN-EXPERIMENT.md#magic-prompt-performance) for measurements and the CLI reference mode. Review the result before using it. Enhancement runs separately from image generation and uses the current description. It needs no external LLM server.

Use `--isolate` to run GPU work in a separate instance of the same executable. Its exit also releases the driver context. To coordinate multiple engines, use the [GPU guard options](docs/IMAGEGEN-EXPERIMENT.md#persistent-weights-and-verification). Isolation alone does not reserve a shared device.

### Shared gallery and semantic search

Gallery search immediately matches prompts, titles, seeds, render modes and keywords. When EmbeddingGemma 2 is enabled, it also searches the rendered images for visual matches in your own language. **Best matches** lists direct text matches first, then up to 24 close visual matches. Filters and sorting apply to both. Text search remains available while indexing or if image search fails.

![Gallery with a single search field, filters and fourteen benchmark renders with sample star ratings](docs/assets/gallery.jpg)

Tap an image to open its full-size viewer. Rate it from one to five stars, pin it to the top, use it as a reference or remove it. Tap the selected star again to clear the rating. The gallery shows stars only on rated images. The ratings shown above illustrate the controls.

Browsers can reuse finished PNGs and thumbnails from their private HTTP cache for seven days. Each render has its own URL. Servers send `no-store` for uploaded references, gallery metadata and job status. Removing a result hides it from the gallery but cannot erase copies already cached on a device. Clear the browser cache to remove those copies on shared devices.

Every client of the same server sees the same gallery. The output directory holds the SQLite catalog (`gallery.sqlite`), uploaded PNGs and cached thumbnails (`gallery-files/`), plus the original per-job directories. Studio sends a recipe with each job. The server saves it as `studio.json` beside the completed image and registers it even if the submitting tab has closed. Existing server renders with a 32-character job ID, `0-image.png` and `0-image.json` are discovered on startup. The server recovers their prompt and settings from the report. Old edits may lack their input pictures.

- From the original browser and origin, choose **Gallery → Import browser data** to share previous uploads and recover recipes, keywords, ratings and detections for matching renders. This opt-in import leaves browser copies intact and preserves changes already made on the server. It cannot recover missing server results. New images are never saved in IndexedDB.
- Anyone with access to this server can see images, prompts and uploads, change annotations and remove entries. **Remove** hides a result across clients, including after restarts. The PNG and report remain on disk. Deleting an unused upload removes the file. Keep a single server per output directory. Stop it before copying the whole directory for backup, including SQLite files.

The standard build includes SQLite and keyword search. For local semantic search, use a checkout of [llama.cpp at the tested revision](https://github.com/ggml-org/llama.cpp/tree/ac8e1694d837b11ed0aab944a6a2eee34b9c4d80) and OpenSSL development files. The optional Vulkan build also needs Vulkan development files, glslc and the SPIRV-Headers CMake package. Use your own authorized EmbeddingGemma 2 BF16 GGUF pair. The server checks both SHA-256 digests in [gallery.cpp](src/imagegen/gallery.cpp) before enabling search. No downloads or external inference services are involved.

```sh
cmake -S . -B build-search -DCMAKE_BUILD_TYPE=Release \
  -DXE_GEMMA_SOURCE=/path/to/llama.cpp -DGGML_VULKAN=ON
cmake --build build-search -j6
build-search/xe-imagen serve --manifest "$M" --output "$ROOT/outputs" --preload speed \
  --gallery-models "$ROOT/models/search" --gallery-device b70
```

The model directory must contain `embeddinggemma-2-BF16.gguf` and `mmproj-embeddinggemma-2-BF16.gguf`. Omit the Vulkan option and choose `--gallery-device cpu` for CPU indexing. The `--gallery-device gpu` option (legacy alias `b70`) uses Vulkan on a compatible Battlemage GPU with enough free memory between jobs during an eligible resident Speed session. It falls back to CPU without a suitable lease, in Quality mode or if Vulkan fails. An indexing worker running the same binary releases the indexing context before new generation or GPU release. Sleep pauses pending indexing. Query encoding stays on CPU, so existing images remain searchable during sleep. Each indexed image has one normalized 768-dimensional vector in SQLite. Ranking uses an exact dot product scan, with no separate vector database. Search startup and transient embedding allocations are outside the generator's memory counter.

### Link objects in Layout

1. Give each object a description and set its palette. Select the item you want to place, for example a party hat.
2. In **Object settings**, set **Attached to** to the person. Choose **Worn on head** under **Relationship**. This automatically queues a local Qwen3-VL request. Other choices include **Held by**, **Inside** and **Next to**. Each object can point to one other object. Several objects can point to the same target. Text regions and circular links are excluded.
3. Review the new sentences in the scene and both region descriptions. Their original wording stays editable. The model uses approximate color names from the object's palette. Linking leaves exact text, hex values, boxes and masks unchanged. A tall cone needs a tall box above the hair, even when its description is correct.
4. **Refresh with Qwen** updates the link after you change a description or palette. **Unlink** removes the generated lines you have left intact. **Undo** and **Redo** treat a completed link as one change. **Stop** cancels a queued or running request. Edits made while waiting take priority over a late result.
5. Choose **Done**, then **Generate** or **Edit from original**. The current tab and saved Gallery recipes keep editable links. JSON export includes the resulting descriptions only, so the file also works with the CLI.

Relationship requests use the same local INT8 Qwen3-VL weights as region detection. They need no extra checkpoint or external text server. Only the two object descriptions, subject palette, relationship and scene description go to the server for this step.

### Rearrange a generated image

1. Open a result in the full-size viewer from **Generate** or **Gallery** and choose **Design layout**. For results with saved boxes, **Open layout** restores those boxes immediately. Choose **Detect regions** in the editor to locate objects in the rendered pixels instead.
2. Studio sends the saved PNG to local Qwen3-VL. The model estimates boxes from the actual pixels. With an enhanced caption or a structured layout it looks for the first 32 elements in prompt order. With plain text it looks for prominent objects and text blocks. Detection runs in the regular job queue and can be stopped. Studio saves matches with the shared gallery entry.
3. Review the boxes. **Adjust crops** shows the original image. Drag an edge to correct a crop or draw a new region. A question mark indicates a region without a match. It has no pixels attached until you adjust its box. Each crop is rectangular and may include other objects or background.
4. Choose **Move pixels** to repaint the old and new locations, or **Copy pixels** to repaint only the destinations. Drag or resize a box. **Mask preview** highlights the affected areas in teal on the original. It turns on automatically for overlapping moves. **Save PNG** downloads the rough cutout preview, including its temporary background fill. JSON export contains the layout without any pixels or masks.
5. Review the inputs and generation settings before starting the job.

| Action | What Studio sends |
| --- | --- |
| **Clear inputs** (if present) → **Generate** | The updated structured layout with denoise 1. No starting image, references or masks. The seed stays the same unless you change it. |
| **Generate** with inputs | The updated layout with the current reference pictures and edit settings. Available for drafts with inputs and no active cutout preview. |
| **Edit from original** → **Generate edit** | The original image and the updated layout. For moved regions, Studio builds a soft noise mask and a pixel restoration mask with a feathered edge. Denoise starts at 1. With no moved boxes, the edit covers the whole image and starts at 0.6 on a standard schedule. |

**Keep moved details** places the original crops at the destinations and reduces the noise in their centers. It starts off when moved crops or destinations overlap, so the model can redraw connected objects together. Clear it to work directly from the original. Neither option uses the stretched fill from the cutout preview. Areas beyond the soft mask edge are restored from the starting image. Resizing the canvas also scales that image.

**Layout only** disconnects the source inside the editor and keeps the new box positions. You can also use **Clear inputs** and keep the source available in the editor for another pass. Switching from **Edit** to **Create** clears the selected images without deleting them from the gallery.

Grounding uses the existing INT8 Qwen3-VL checkpoint without the Magic Prompt adapter. Switching between detection and Enhance replaces the prepared language weights. No additional segmentation model or remote inference service is required. Estimates can miss or misidentify objects. A large box can include faces and background, which may change when the model redraws the region. Check the preview and refine the crops before rendering.

## HTTP example

```sh
curl -sS http://127.0.0.1:8147/v1/images \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A navy book cover with the title ORBIT 42","mode":"speed","seed":"42","width":768,"height":1024}'
```

Use `"model":"flux3"` to select FLUX.3 Image Klein. Use `"model":"anima"` for Anima Turbo text to image. Omitting `model` selects Ideogram. A successful submission returns HTTP 202 and a job ID. Add `"batch": 3` to an image request for three consecutive seeds. Batches larger than one return a `jobs` array with one ID per image. The server accepts or rejects the whole batch. If the queue is full, HTTP 429 indicates that no jobs were added.

| Method | Path | Result |
| --- | --- | --- |
| GET | `/health` | Busy and sleep flags, loading and resident modes, native allocation counts, isolation and last error |
| POST | `/v1/load` | Prepare a model and profile while awake, for example `{"model":"flux3","mode":"speed"}` |
| POST | `/v1/unload` | Release an idle session with `{}`. Preserve the current sleep state |
| POST | `/v1/sleep` | Release and block GPU work with `{}` |
| POST | `/v1/wake` | Allow on-demand work with `{}` or preload with a `mode` as above |
| GET | `/v1/options` | Available models, per-model defaults and limits in `model_profiles`, modes, samplers, schedulers and relationships |
| GET | `/v1/gallery` | Shared image and reference metadata, revision and index status |
| GET | `/v1/gallery/media/{id}.png`, `/v1/gallery/thumb/{id}.png`, `/v1/gallery/references/{id}.png` | Original, thumbnail or shared upload |
| POST | `/v1/gallery/search` | Send `{"query":"a red umbrella"}` to rank indexed images by cosine similarity |
| POST | `/v1/gallery/update`, `/v1/gallery/remove` | Send `id` and, for updates, `changes` containing annotation fields |
| POST | `/v1/gallery/reference`, `/v1/gallery/remove-reference` | Send `id` and, for uploads, `name` and base64 `png` |
| GET | `/v1/queue` | Gallery revision and index status, capacity, GPU wait status, running job, pending jobs and 16 recent results |
| POST | `/v1/queue/clear` | Send `{}` to cancel all waiting jobs across clients |
| POST | `/v1/images/{id}/cancel` | Send `{}` to cancel one image, Enhance, grounding or relationship request |
| POST | `/v1/images` | One JSON request with either `prompt` or a `structured` layout and optional `batch` (1–16) |
| POST | `/v1/relate` | Send `{"scene":"A rainy street","subject":"a party hat","target":"a man","palette":["#CC00CC"],"relationship":"Worn on head"}`. Choose a relationship from `/v1/options`. Use up to five subject colors. Poll the returned ID for `descriptions.scene`, `descriptions.subject` and `descriptions.target`. |
| POST | `/v1/ground` | Send one base64 `reference_png` and an optional `targets` array of up to 32 short descriptions (512 bytes each). Poll the returned ID for `regions`. Each has a normalized `bbox` in [top, left, bottom, right] order from 0 to 1000 and a zero-based target `index`, or a `label` for untargeted detection. |
| POST | `/v1/expand` | Optional Magic Prompt request with `prompt` and optional `mode` (quality or speed), dimensions, seed and reference PNGs. Poll the returned ID for `caption`. |
| GET | `/v1/images/{id}` | State, seed, mode and an `image` URL when available |
| GET | `/v1/images/{id}.png` | Generated PNG |

- Poll `/v1/queue` or `/v1/images/{id}` for `queued`, `running`, `cancelling`, `finalizing`, `complete`, `cancelled` or `failed`. A queued job has a one-based `position`. While running, `elapsed_s` excludes time in the queue. The `progress` object reports `phase`, `step`, `total` and `pass`. Sampling counts completed solver evaluations. A zero total indicates an unknown length, including adaptive sampling and Enhance decoding.
- Cancellation returns 200 for a removed or already cancelled job and 202 for a running job. Wait for `cancelled` before considering it stopped. Finalizing or finished results reject cancellation with 409. Sleeping, loading or conflicting GPU controls can also return 409. The [technical guide](docs/IMAGEGEN-EXPERIMENT.md#server-queue) covers shared GPU behavior.
- Omit the seed for a random unsigned 64-bit value. Use decimal strings to preserve large seeds in JavaScript. For image inputs use raw base64 PNG strings in `reference_png`, `init_png`, `noise_mask_png` or `mask_png`. `reference_png` also accepts an ordered array of up to 16 strings. The request limit is 16 MiB. Uploaded images are limited to 4,194,304 pixels each, even when generating larger outputs. The server accepts no input file paths.
- Large renders report tile progress during decoding. Completed image jobs include `vae_tiles`, `vae_workspace_pixels`, `encoder_cached_bytes`, `encoder_evicted_bytes` and `peak_device_bytes`. The peak counts allocations tracked by the engine.
- Status URLs cover all active jobs and the latest 128 terminal jobs until restart. Rendered files and reports stay in the output directory. Reports can include prompts and local paths. Temporary uploads are removed after the job.

## Native CLI and tests

Use a fresh destination for each render. Batch jobs can reuse loaded weights. Use `@embedded` for the built-in kernels or supply a directory to test a separate kernel build.

```sh
R=$(mktemp -d "$ROOT/outputs/imagen.XXXXXXXX")
build/xe-imagen generate "$M" @embedded "$R/cover" --structured tools/imagegen/poster.json --seed 1977
build/xe-imagen generate "$M" @embedded "$R/batch" --jobs tools/imagegen/workloads.json --mode speed
```

Paths inside a jobs file must be relative to its directory and stay inside
it after resolving symlinks. For trusted workloads that reference external
files, append `--allow-external-paths` to the `--jobs` command.

For [short sampling benchmarks](docs/IMAGEGEN-EXPERIMENT.md#short-sampling-benchmarks), use `bench-sampling` to time a few Euler steps with the full schedule and skip image decoding.

See the [technical guide](docs/IMAGEGEN-EXPERIMENT.md) for image editing, masks, pixel snapback, Magic Prompt, sampler controls, comparison tools and historical B70 measurements.

Use CTest for GPU-free engine and HTTP tests. The browser tests use Chromium. Reserve the GPU before running the optional kernel tests.

```sh
cmake -S . -B build -DXE_TESTS=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
(cd web && npx playwright-core install chromium && npm test)

# Optional GPU checks
cmake --build build --target test_imagegen_layout_gpu -j4
build/test_imagegen_layout_gpu kernels --qkv-w8a8
# Frozen B70 inputs, allocation plans and simulated capacity limits
node tests/b70.mjs build/xe-imagen "$M" /tmp/new-replay
node tests/b70_memory.mjs build/xe-imagen "$M" /tmp/new-replay --caps
node tests/residency.mjs build/xe-imagen "$M"
# Include a 4096 × 4096 render and check GPU cache eviction and refill
node tests/residency.mjs build/xe-imagen "$M" --highres
```

## License

XE Imagen is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for upstream credits and third-party licenses. Model weights and tokenizer assets are distributed separately under their own terms.
