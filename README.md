# XE Imagen

**Native Ideogram 4.6 Dev and FLUX.3 Image Klein inference for the Intel Arc Pro B70.** A single C++20 executable serves Vue Studio, runs both models and exposes a local HTTP API. The engine dispatches OpenCL kernels through Level Zero and uses Intel XMX matrix operations for the image transformer and text encoder.

[Quick start](docs/QUICKSTART.md) · [Build from source](#build-from-source) · [B70 results](#performance-on-the-b70) · [HTTP API](#http-example) · [Technical notes](docs/IMAGEGEN-EXPERIMENT.md)

![XE Imagen Studio showing the potter portrait, its prompt, seed and generation controls](docs/assets/studio.jpg)

## What you can do

| Workspace | Features |
| --- | --- |
| Generate | Text prompts, optional local Qwen3-VL enhancement, unsigned 64-bit seeds, batches, sampler and scheduler selection, custom sigma schedules |
| Layout | Drag and resize text and object boxes, link related objects, edit palettes and import or export structured prompts |
| Edit | Detect regions, move or copy crops, regenerate masked areas from the original image, restore nearly unchanged pixels with Snapback |
| Gallery | Share results, references, recipes, ratings and favorites across devices. Search prompts and tags or opt into visual search with EmbeddingGemma 2 |
| Server | Serial GPU queue, cancellation and live progress. Keep weights resident across jobs or put the GPU to sleep |

[Layout editor](docs/assets/layout.jpg) · [Shared gallery](docs/assets/gallery.jpg) · [Sample layout](tools/imagegen/poster.json)

## Performance on the B70

**FLUX.3 Image Klein** supports generation up to 4096 × 4096, image editing, up to ten references, layout control and local caption enhancement in both modes. See the [setup and comparison](docs/FLUX3.md) for the optional model files, supported samplers and per-image SSIM. Adaptive transformer caching is available for Ideogram.

### Ideogram 4.6 Dev

![ComfyUI averaged 18.45 s. XE Imagen Quality averaged 8.97 s at 0.9591 SSIM and Speed averaged 5.94 s at 0.9587 SSIM.](docs/assets/performance.svg)

One warm pass per configuration on the same B70, excluding one separate warm-up image. Both XE Imagen modes finished faster than the pinned ComfyUI reference in every measured case. Mean RGB SSIM was similar, but the lettering and composition of individual renders can differ. The lowest scores were **0.8234** in Quality and **0.8452** in Speed on the multilingual tea house prompt. SSIM compares pixels to a reference. It does not evaluate prompt accuracy.

[Per-image measurements, settings and limitations](benchmarks/README.md) · [Raw results](benchmarks/b70.json) · [Workload](benchmarks/jobs.json)

**4096 × 4096** · In a separate [high-resolution comparison](benchmarks/README.md#speed-with-int8-attention), a 12-step portrait took 637.97 s in ComfyUI, 640.43 s in Quality (SSIM 0.9386) and 449.72 s in Speed (SSIM 0.9209). These timings cover one image per mode.

| Mode | Diffusion projections | Typical use |
| --- | --- | --- |
| Quality (default) | BF16 | Final renders and comparisons |
| Speed | INT8 projections and INT8 Q/K attention at 16,384+ positions | Exploring prompts and layouts |

Ideogram Speed offers an optional [adaptive transformer cache](docs/IMAGEGEN-EXPERIMENT.md#experimental-transformer-cache). In [12 matched cases](benchmarks/README.md#adaptive-transformer-cache), Balanced saved 18.2% of generation time with mean SSIM 0.9855 against uncached Speed. Conservative saved 13.9% with mean SSIM 0.9914. Both kept BF16 V and all 12 Euler updates. The cache is off by default.

The [experimental INT8 V path](docs/IMAGEGEN-EXPERIMENT.md#experimental-int8-values) trades additional speed for visible changes at a fixed seed. It is off by default.

Both modes use the same INT8 ConvRot checkpoint. Switching modes does not require the BF16 model download.

## Get started

This is an experimental **v0.1.0-alpha** for Linux x86-64. The generation path currently checks for the **Intel Arc Pro B70** (PCI device 0xe223). Building kernels for another target does not establish support for that GPU. During the measured CLI batch the highest tracked allocations were 24.65 GiB in Quality and 16.66 GiB in Speed, rounded up. These figures include live engine buffers for this workload. They are not minimum VRAM requirements. Resolution, reference images, input length, persistent sessions, driver allocations and other workloads affect the actual requirement.

**Model files are separate.** Read the [model agreement](https://ideogram.ai/legal/ideogram-4-6-non-commercial-model-agreement/) before obtaining weights. The [quick start](docs/QUICKSTART.md) links each required file and covers runtime packages, offline preparation and the first render.

For a ready-made binary, see [Releases](https://github.com/Danmoreng/xe-imagen/releases) or the artifacts of a successful [Linux build](https://github.com/Danmoreng/xe-imagen/actions/workflows/linux.yml). Both archives include Studio. Choose **core** for the generator or **search** for additional visual search support. No models are bundled.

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

Use a recent Battlemage-capable `ocloc`. The tested compiler was 26.35.39758.10 with IGC 2.41.5. Override `OCLOC` if the executable is outside PATH. The build checks 91 kernel entry points on each of bmg_g21 and bmg_g31 for register spills, then embeds both sets of binaries and SPIR-V.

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

## Run Studio

Start the native HTTP server on a dedicated GPU. The same executable works from an empty directory when you supply absolute model and output paths.

```sh
build/xe-imagen serve --manifest "$M" --output "$ROOT/outputs" --port 8147
```

Open [Studio](http://127.0.0.1:8147/), [Layout](http://127.0.0.1:8147/layout) or [Gallery](http://127.0.0.1:8147/gallery) on the same machine. The server binds to loopback, checks the host and browser origin and has no authentication. Keep it private. By default, the HTTP server and inference engine run in one process. It runs one GPU job at a time and holds up to 16 active and waiting jobs combined.

Add `--verified-cache "$HOME/.cache/xe-imagen/verified"` to verify configured checkpoints at startup and remember successful SHA-256 checks across restarts. On trusted local storage only unchanged files qualify for reuse. By default the server loads weights on demand and keeps them until memory pressure, an error, a host policy check or an explicit release ends the session.

For a warm start on a shared workstation, reserve the GPU first and add `--preload speed --isolate`. Choose `--preload quality` for BF16 image weights or `--preload none` to defer loading. The default `--session-idle forever` keeps the session warm. A positive number sets an idle timeout in seconds. Use `--session-idle 0` without preloading to release after every job. See [persistent weights and verification](docs/IMAGEGEN-EXPERIMENT.md#persistent-weights-and-verification) for memory measurements and guard integration.

The **GPU** menu at the top right shows memory held by XE Imagen in GiB. This excludes other applications and driver overhead. Open the menu for a breakdown and use **Load** to prepare the selected mode immediately. Changing the mode alone applies it to the next job. **Unload** releases memory until the next GPU request. **Sleep** also blocks GPU work until **Wake**. Studio, job results and Gallery remain accessible.

### Using the workspace

![Layout editor with text and object regions on the example concert poster](docs/assets/layout.jpg)

- **Generate** accepts plain text or an applied layout. Choose Quality or Speed, a sampler, a scheduler and an unsigned seed. A batch increments the seed for each job and wraps at 64 bits. Set **Batch** to send the entire batch in one request. During a render, change your settings and select **Queue** to add another job. The server keeps a separate copy of each request.
- **Resolution** scales both dimensions together in Generate and Layout. The slider keeps the current aspect ratio exact and uses valid multiples of 16 up to 16,777,216 pixels (4096 × 4096 square). Above 4,194,304 pixels, the VAE automatically uses overlapping tiles. Choose another ratio or enter dimensions manually if only one size fits.
- **Jobs** shows the current operation, pending positions and recent results across all tabs. The button shows the pending count when jobs are waiting. **Stop** cancels the active job at the next safe point. Remove individual waiting jobs or use **Clear pending** to leave the active job running. The Enhance dialog has its own stop button.
- **Job history** also includes older results from the shared gallery, even after a restart. Choose **View** to load the original prompt, seed, sampler, size, mode and available references. Choose **Layout** to open a working copy of the saved scene, boxes and object links. Older jobs can recover only what was saved. Captions without coordinates get suggested positions.
- The arrows and thumbnails switch between results and remember up to 30 working copies in the open tab. **Reuse** restores the original settings. Selecting a result stops the queue from changing your selection when another job finishes. **Generate** or **Queue** submits a new job and leaves the original unchanged.
- You can close Studio after submission. The server saves completed renders to the shared gallery. The queue and recent job status live in memory until restart. The browser keeps draft settings, preferences and pending job bookmarks.
- Choose **Design layout** when reviewing an enhanced caption, or choose **Use prompt**, edit the JSON and open **Layout** later. Studio preserves the scene, text, objects and any supplied boxes. Magic Prompt normally omits coordinates, so Studio suggests positions using English placement hints and a grid. Drag the regions to refine them. Reopening the same caption keeps your edits. For image edits, the layout is a scene interpretation of the instructions. Use **Return to text** to restore the original instructions.
- **Layout** lets you drag text and object boxes, adjust pixel bounds, reorder regions, choose colors and export JSON. Use **Overlay** for a local guide or **Trace result** for the selected image. Guides and object placeholders stay in the browser. **Generate from layout** applies the structured prompt and removes all image inputs from the draft. **Return to text** switches back to the separate text draft. The [offline HTML editor](tools/imagegen/layout.html) is still available.
- **Gallery** shares renders, recipes, uploads, ratings and keywords across devices. Reuse an image, edit it or choose it as a reference. See [Shared gallery and semantic search](#shared-gallery-and-semantic-search) for storage, import and EmbeddingGemma 2 setup.
- **Edit** accepts up to 16 ordered references for Ideogram and ten for FLUX.3 within the upload budget. JPEG and WebP files are converted to PNG in the browser. **Start from Picture 1** uses the first upload for img2img. Denoise is adjustable with a starting image and a standard schedule. Without a starting image, Studio and the HTTP server use denoise 1. Custom schedules use their explicit sigmas. Snapback uses the first reference, or the starting image if there are no other references. Match output dimensions to the source for pixel restoration.
- **FLUX.3 Speed** uses INT8 queries and keys with BF16 values on long sequences. It automatically reuses reference features and, for eligible 16-step edits, an estimate of the change across 26 joint blocks. Fine details can vary. Quality evaluates every block. See [eligibility and measurements](docs/FLUX3.md#reference-cache).
- **Enhance** is optional. FLUX.3 uses the base Qwen3-VL-8B model without an adapter. For Ideogram, start the server with `--magic-lora /path/to/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` to enable it. This runs the native Qwen3-VL encoder with the Ideogram adapter at temperature zero. Greedy decoding uses speculative prompt lookup by default. Add `--magic-dflash /path/to/model.safetensors` to the server command for [hybrid DFlash and lookup](docs/IMAGEGEN-EXPERIMENT.md#speculative-magic-prompt-decoding) for both modes with zero or one reference image. Enhance produces an editable caption or edit instructions. Quality uses BF16 weights after adapter merging. Speed packs the merged weights to INT8. Both paths use BF16 activation inputs and a BF16 KV cache for XMX decoding. This can change the wording, subject details and length. See [Magic Prompt performance](docs/IMAGEGEN-EXPERIMENT.md#magic-prompt-performance) for measurements and the CLI reference mode. Review the result before using it. Enhancement runs separately from image generation and is available for plain prompts only. It needs no external LLM server.

Use `--isolate` to run GPU work in a separate instance of the same executable. Its exit also releases the driver context. To coordinate multiple engines, use the [GPU guard options](docs/IMAGEGEN-EXPERIMENT.md#persistent-weights-and-verification). Isolation alone does not reserve a shared device.

### Shared gallery and semantic search

![Nine benchmark renders in the shared gallery](docs/assets/gallery.jpg)

Browsers can reuse finished PNGs and thumbnails from their private HTTP cache for seven days. Each render has its own URL. Servers send `no-store` for uploaded references, gallery metadata and job status. Removing a result hides it from the gallery but cannot erase copies already cached on a device. Clear the browser cache to remove those copies on shared devices.

Every client of the same server sees the same gallery. The output directory holds the SQLite catalog (`gallery.sqlite`), uploaded PNGs and cached thumbnails (`gallery-files/`), plus the original per-job directories. Studio sends a recipe with each job. The server saves it as `studio.json` beside the completed image and registers it even if the submitting tab has closed. Existing server renders with a 32-character job ID, `0-image.png` and `0-image.json` are discovered on startup. The server recovers their prompt and settings from the report. Old edits may lack their input pictures.

- From the original browser and origin, choose **Gallery → Import browser data** to share previous uploads and recover recipes, keywords, ratings and detections for matching renders. This opt-in import leaves browser copies intact and preserves changes already made on the server. It cannot recover missing server results. New images are never saved in IndexedDB.
- Anyone with access to this server can see images, prompts and uploads, change annotations and remove entries. **Remove** hides a result across clients, including after restarts. The PNG and report remain on disk. Deleting an unused upload removes the file. Keep a single server per output directory. Stop it before copying the whole directory for backup, including SQLite files.
- Search normally matches prompts, titles, seeds, render modes and keywords. Enable **Semantic** to rank indexed images by visual similarity to a description in your own language. Search uses the rendered pixels, so the results can differ from what the original prompt requested. Filters continue to apply. The header shows indexing progress.

The standard build includes SQLite and keyword search. For local semantic search, use a checkout of [llama.cpp at the tested revision](https://github.com/ggml-org/llama.cpp/tree/ac8e1694d837b11ed0aab944a6a2eee34b9c4d80) and OpenSSL development files. The optional Vulkan build also needs Vulkan development files, glslc and the SPIRV-Headers CMake package. Use your own authorized EmbeddingGemma 2 BF16 GGUF pair. The server checks both SHA-256 digests in [gallery.cpp](src/imagegen/gallery.cpp) before enabling search. No downloads or external inference services are involved.

```sh
cmake -S . -B build-search -DCMAKE_BUILD_TYPE=Release \
  -DXE_GEMMA_SOURCE=/path/to/llama.cpp -DGGML_VULKAN=ON
cmake --build build-search -j6
build-search/xe-imagen serve --manifest "$M" --output "$ROOT/outputs" --preload speed \
  --gallery-models "$ROOT/models/search" --gallery-device b70
```

The model directory must contain `embeddinggemma-2-BF16.gguf` and `mmproj-embeddinggemma-2-BF16.gguf`. Omit the Vulkan option and choose `--gallery-device cpu` for CPU indexing. The B70 option uses Vulkan between jobs during an eligible resident Speed session. It falls back to CPU without a suitable lease, in Quality mode or if Vulkan fails. An indexing worker running the same binary releases the indexing context before new generation or GPU release. Sleep pauses pending indexing. Query encoding stays on CPU, so existing images remain searchable during sleep. Each indexed image has one normalized 768-dimensional vector in SQLite. Ranking uses an exact dot product scan, with no separate vector database. Search startup and transient embedding allocations are outside the generator's memory counter.

### Link objects in Layout

1. Give each object a description and set its palette. Select the item you want to place, for example a party hat.
2. In **Region details**, set **Attached to** to the person. Choose **Worn on head** under **Relationship**. This automatically queues a local Qwen3-VL request. Other choices include **Held by**, **Inside** and **Next to**. Each object can point to one other object. Several objects can point to the same target. Text regions and circular links are excluded.
3. Review the new sentences in the scene and both region descriptions. Their original wording stays editable. The model uses approximate color names from the object's palette. Linking leaves exact text, hex values, boxes and masks unchanged. A tall cone needs a tall box above the hair, even when its description is correct.
4. **Refresh with Qwen** updates the link after you change a description or palette. **Unlink** removes the generated lines you have left intact. **Undo** and **Redo** treat a completed link as one change. **Stop** cancels a queued or running request. Edits made while waiting take priority over a late result.
5. Choose **Generate from layout** or **Edit from original** as usual. The current tab and saved Gallery recipes keep editable links. JSON export includes the resulting descriptions only, so the file also works with the CLI.

Relationship requests use the same local INT8 Qwen3-VL weights as region detection. They need no extra checkpoint or external text server. Only the two object descriptions, subject palette, relationship and scene description go to the server for this step.

### Rearrange a generated image

1. Select **Design layout** on a result, in Gallery or in the image viewer. For results with saved boxes, **Open layout** restores those boxes immediately. Choose **Detect regions** in the editor to locate objects in the rendered pixels instead.
2. Studio sends the saved PNG to local Qwen3-VL. The model estimates boxes from the actual pixels. With an enhanced caption or a structured layout it looks for the first 32 elements in prompt order. With plain text it looks for prominent objects and text blocks. Detection runs in the regular job queue and can be stopped. Studio saves matches with the shared gallery entry.
3. Review the boxes. **Adjust crops** shows the original image. Drag an edge to correct a crop or draw a new region. A question mark indicates a region without a match. It has no pixels attached until you adjust its box. Each crop is rectangular and may include other objects or background.
4. Choose **Move pixels** to repaint the old and new locations, or **Copy pixels** to repaint only the destinations. Drag or resize a box. **Mask preview** highlights the affected areas in teal on the original. It turns on automatically for overlapping moves. **Save PNG** downloads the rough cutout preview, including its temporary background fill. JSON export contains the layout without any pixels or masks.
5. Choose how to return to Studio. Review the settings there before starting the job.

| Action | What Studio sends |
| --- | --- |
| **Generate from layout** → **Generate** | The updated structured layout with denoise 1. No starting image, references or masks. The seed stays the same unless you change it. |
| **Keep inputs** | The updated layout with the current reference pictures and edit settings. Available for drafts with inputs and no active cutout preview. |
| **Edit from original** → **Generate edit** | The original image and the updated layout. For moved regions, Studio builds a soft noise mask and a pixel restoration mask with a feathered edge. Denoise starts at 1. With no moved boxes, the edit covers the whole image and starts at 0.6 on a standard schedule. |

**Keep moved details** places the original crops at the destinations and reduces the noise in their centers. It starts off when moved crops or destinations overlap, so the model can redraw connected objects together. Clear it to work directly from the original. Neither option uses the stretched fill from the cutout preview. Areas beyond the soft mask edge are restored from the starting image. Resizing the canvas also scales that image.

**Layout only** disconnects the source inside the editor and keeps the new box positions. You can also go straight to **Generate from layout** and keep the source available in the editor for another pass. Switching from **Edit** to **Create** clears the selected images without deleting them from the gallery.

Grounding uses the existing INT8 Qwen3-VL checkpoint without the Magic Prompt adapter. Switching between detection and Enhance replaces the prepared language weights. No additional segmentation model or remote inference service is required. Estimates can miss or misidentify objects. A large box can include faces and background, which may change when the model redraws the region. Check the preview and refine the crops before rendering.

## HTTP example

```sh
curl -sS http://127.0.0.1:8147/v1/images \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A navy book cover with the title ORBIT 42","mode":"speed","seed":"42","width":768,"height":1024}'
```

A successful submission returns HTTP 202 and a job ID. Add `"batch": 3` to an image request for three consecutive seeds. Batches larger than one return a `jobs` array with one ID per image. The server accepts or rejects the whole batch. If the queue is full, HTTP 429 indicates that no jobs were added.

| Method | Path | Result |
| --- | --- | --- |
| GET | `/health` | Busy and sleep flags, loading and resident modes, native allocation counts, isolation and last error |
| POST | `/v1/load` | Prepare `{"mode":"speed"}` or `{"mode":"quality"}` while awake |
| POST | `/v1/unload` | Release an idle session with `{}`. Preserve the current sleep state |
| POST | `/v1/sleep` | Release and block GPU work with `{}` |
| POST | `/v1/wake` | Allow on-demand work with `{}` or preload with a `mode` as above |
| GET | `/v1/options` | Available modes, samplers, schedulers and supported relationship names |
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
node tests/residency.mjs build/xe-imagen "$M"
# Include a 4096 × 4096 render and check GPU cache eviction and refill
node tests/residency.mjs build/xe-imagen "$M" --highres
```

## License

XE Imagen is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for upstream credits and third-party licenses. Model weights and tokenizer assets are distributed separately under their own terms.
