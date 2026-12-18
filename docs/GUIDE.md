# XE Imagen guide

[Overview](../README.md) · [Linux quick start](QUICKSTART.md) · [Build](#build-from-source) · [Model setup](#prepare-the-model-once) · [Studio](#run-studio) · [Gallery](#shared-gallery-and-semantic-search) · [HTTP API](#http-example) · [CLI and tests](#native-cli-and-tests)

## Build from source

Use Node.js 24 and npm to build Studio. The native CPU encoder requires a C++20 compiler with OpenMP and _Float16 support, such as GCC 13. Only the compiled executable, system libraries, GPU runtime and external model files are needed to run it. Install a working Intel Level Zero driver before rendering. The source build can compile and test without a GPU.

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

The first script downloads six pinned Intel packages from upstream GitHub releases, checks each SHA-256 digest and extracts a local build toolchain into `.cache/`. It leaves the host driver alone. See [the package lock](../scripts/intel-ubuntu.lock).

### Arch Linux

```sh
sudo pacman -S --needed base-devel cmake git nodejs npm libpng libjpeg-turbo icu sqlite \
  openssl nlohmann-json level-zero-headers level-zero-loader intel-compute-runtime intel-graphics-compiler
scripts/build.sh --test
build/xe-imagen options
```

Use a recent Battlemage-capable `ocloc`. The tested compiler was 26.35.39758.10 with IGC 2.41.5. Override `OCLOC` if the executable is outside PATH. The build checks all [kernel entry points](../kernels/build.mjs) on each of bmg_g21 and bmg_g31 for register spills, then embeds both sets of binaries and SPIR-V.

## Prepare the model once

Follow the [quick start](QUICKSTART.md#2-supply-the-model-files) for the model files and pinned ComfyUI checkout. The commands below use the same data directory.

Review the [Ideogram model agreement](https://ideogram.ai/legal/ideogram-4-6-non-commercial-model-agreement/) before obtaining the model. Place authorized local copies of the diffusion transformer, Qwen3-VL encoder and Flux.2 VAE in the paths specified by the [manifest](../tools/imagegen/ideogram46-int8.json), relative to a model directory outside Git. Set `M` below to a manifest in that directory.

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

Place the [FLUX.3 transformer and Qwen3-VL-4B encoder](QUICKSTART.md#optional-flux3-image-klein) in the same model tree. Both models share the VAE and the prepared tokenizer. Keep the Ideogram manifest as the entry point.

```sh
test -e "$ROOT/models/flux3-int8.json" || cp tools/imagegen/flux3-int8.json "$ROOT/models/"
build/xe-imagen verify "$ROOT/models/flux3-int8.json"
build/xe-imagen generate "$M" @embedded "$ROOT/outputs/first-flux" --model flux3 \
  --mode speed --width 1536 --height 1024 --seed 140703 \
  --prompt 'A compact orange radio with a silver antenna on a powder blue studio sweep, 3D product rendering.'
```

See the [FLUX.3 guide](FLUX3.md) for multi-reference editing, sampler options and the reference cache.

### Add Anima Turbo 1.2b

Follow the [Anima installation guide](ANIMA.md#install) for the Turbo checkpoint with its conditioning adapter, Qwen3-0.6B Base and the Qwen Image VAE. Repeat `prepare` when upgrading an existing installation to add the T5 tokenizer. Keep the base manifest as the entry point.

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

For a warm start on a shared workstation, reserve the GPU first and add `--preload speed --isolate`. Choose `--preload quality` for BF16 image weights or `--preload none` to defer loading. The default `--session-idle forever` keeps the session warm. A positive number sets an idle timeout in seconds. Use `--session-idle 0` without preloading to release after every job. See [persistent weights and verification](IMAGEGEN-EXPERIMENT.md#persistent-weights-and-verification) for memory measurements and guard integration.

The **GPU** menu at the top right shows memory held by XE Imagen in GiB. This excludes other applications and driver overhead. Open the menu for a breakdown and use **Load** to prepare the selected mode immediately. Changing the mode alone applies it to the next job. **Unload** releases memory until the next GPU request. **Sleep** also blocks GPU work until **Wake**. Studio, job results and Gallery remain accessible.

### Using the workspace

Start with a text prompt in **Generate**. Drag the handle below the prompt to resize it. The two arrows above the field step through prompt edits independently of layout undo and redo. Each history holds up to 80 edits. Visiting Gallery preserves both histories. Reloading the page restores your draft with empty histories. The arrows beside **Generate** at the bottom browse images.

- **Parameters** lets you choose Quality or Speed, a sampler, a scheduler and an unsigned 64-bit seed. Set **Batch** to submit several images at once. Each image increments the seed, wrapping at 64 bits.
- **Resolution** scales both dimensions together. Anima accepts multiples of 16 from 256 to 1920 pixels per side, with a maximum aspect ratio of 6:1. For Ideogram and FLUX.3, the same controls set the size of the result and the layout. These two models support up to 16,777,216 pixels (4096 × 4096 square) and use overlapping VAE tiles above 4,194,304 pixels. Choose another ratio or enter dimensions manually if only one size fits.
- **Match size** uses the nearest valid width and height for Picture 1 on the active model’s 16-pixel grid. It respects side, area and aspect limits without forcing a preset. The stored picture stays unchanged. If a reference is too small or too narrow to encode, Studio fits it into a valid padded request copy.
- **Picture references** appear as thumbnails in your prompt. Type **@** or click a thumbnail to insert a picture. Click a picture in the prompt to replace it. Reordering pictures keeps each mention linked to the same image. Studio uses the model's reference syntax when sending the request.
- **Enhance** (the sparkle icon) lets you review the result before changing your draft. **Apply layout** imports objects, text, style and boxes. For captions without coordinates, Studio suggests positions using placement hints and a grid. **Use description only** updates the prompt and keeps existing objects. **Use original JSON** retains the unmodified caption or edit instructions in a separate JSON editor. Paste a layout into the prompt to review it, or use **JSON** below the generation parameters.

#### Place boxes over a reference

Choose or upload a picture to see it in the preview and behind the layout boxes. For multiple inputs, use the reference selector in the preview or the **Layout** menu. This changes only the backdrop and the picture used for matching. **Layout → Show reference** hides or reveals it. Studio fits the image without stretching it or changing output dimensions.

With **Enhance → Apply layout**, leave **Match boxes to the reference image** checked to run an extra local Qwen3-VL detection pass. Studio looks for up to 32 targets in the selected picture. Unmatched boxes keep their positions. Check the result, drag the boxes or use **Undo** to revert the match. You can run **Layout → Match boxes to reference** again. Editing the layout while detection runs discards its result. Matching adjusts placement only and leaves pixel crops and masks alone.

#### Edit a layout

On Ideogram and FLUX.3, the **Objects** section appears below the generation settings. Leave it empty to work with text alone. Anima hides the layout tools.

![The selected radio box and its object settings beside the shared prompt, parameters and object list](assets/layout.jpg)

1. Choose **+ Object** or **+ Text** and drag on the canvas. To try the scene above, open **Layout tools**, then **Layout → Import JSON** and choose the [radio layout](../tools/imagegen/radio.json). A [poster layout](../tools/imagegen/poster.json) is also available.
2. Select a box or its row in **Objects**. The settings open beside the selected box. Edit its description, colors, relationships or pixel bounds. Click another box or row to keep your edits and switch directly. Escape cancels edits to the current object. Where boxes overlap, the smallest is selected first. Tap the same spot again to cycle through the others.
3. Drag a box to move it or use its handles to resize it. **Scene & style** controls the background and visual style. **Layout → Overlay** lets you trace the [radio image](assets/radio-flux3.webp). This layout was traced after rendering. The benchmark used the plain caption.
4. Choose **Generate**. Use the picture and layout icons beside the full-screen button to switch views. **Set layout aside** keeps the description for text generation. **Resume layout** restores the scene.

The [offline HTML editor](../tools/imagegen/layout.html) is also available.

#### Results and jobs

Open the full-size viewer for **Reuse**, **Edit**, layout actions and **Download**. **Reuse** restores the original settings. The tab remembers up to 30 working copies. Selecting a result keeps it in view as other jobs finish.

![Jobs sidebar showing recent renders, their settings and actions to reopen a result or its layout](assets/jobs.jpg)

- Open **Jobs** at the bottom right to see the active job, waiting jobs and recent results. The button shows the pending count when jobs are waiting.
- During a render, change your settings and choose **Queue**. Each request gets its own settings. **Stop** cancels the active job at the next safe point. Remove individual waiting jobs or use **Clear pending** to leave the active job running. The Enhance dialog has its own stop button.
- **Job history** also includes older results from the shared gallery, even after a restart. Choose **View** to load the original prompt, seed, sampler, size, mode and available references. Choose **Layout** to open a working copy of the saved scene, boxes and object links. Older jobs can recover only what was saved. Captions without coordinates get suggested positions.
- You can close Studio after submission. The server saves completed renders to the shared gallery. The queue and recent job status live in memory until restart. The browser keeps draft settings, preferences and pending job bookmarks.

#### Model-specific settings

- **Edit** accepts up to 16 ordered references for Ideogram and ten for FLUX.3 within the upload budget. JPEG and WebP files are converted to PNG in the browser. **Start from Picture 1** uses the first upload for img2img. Denoise is adjustable with a starting image and a standard schedule. Without a starting image, Studio and the HTTP server use denoise 1. Custom schedules use their explicit sigmas. Snapback uses the first reference, or the starting image if there are no other references. Match output dimensions to the source for pixel restoration.
- **FLUX.3 Speed** uses INT8 queries and keys with BF16 values on long sequences. It automatically reuses reference features and, for eligible 16-step edits, an estimate of the change across 26 joint blocks. Fine details can vary. Quality evaluates every block. See [eligibility and measurements](FLUX3.md#reference-cache).
- **Enhance** is optional. FLUX.3 uses the base Qwen3-VL-8B model without an adapter. For Ideogram, start the server with `--magic-lora /path/to/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` to enable it. This runs the native Qwen3-VL encoder with the Ideogram adapter at temperature zero. Greedy decoding uses speculative prompt lookup by default. Add `--magic-dflash /path/to/model.safetensors` to the server command for [hybrid DFlash and lookup](IMAGEGEN-EXPERIMENT.md#speculative-magic-prompt-decoding) for both modes with zero or one reference image. Enhance produces an editable caption or edit instructions. Quality uses BF16 weights after adapter merging. Speed packs the merged weights to INT8. Both paths use BF16 activation inputs and a BF16 KV cache for XMX decoding. This can change the wording, subject details and length. See [Magic Prompt performance](IMAGEGEN-EXPERIMENT.md#magic-prompt-performance) for measurements and the CLI reference mode. Review the result before using it. Enhancement runs separately from image generation and uses the current description. It needs no external LLM server.

Use `--isolate` to run GPU work in a separate instance of the same executable. Its exit also releases the driver context. To coordinate multiple engines, use the [GPU guard options](IMAGEGEN-EXPERIMENT.md#persistent-weights-and-verification). Isolation alone does not reserve a shared device.

### Shared gallery and semantic search

Gallery search immediately matches prompts, titles, seeds, render modes and keywords. When EmbeddingGemma 2 is enabled, it also searches the rendered images for visual matches in your own language. **Best matches** lists direct text matches first, then up to 24 close visual matches. Filters and sorting apply to both. Text search remains available while indexing or if image search fails.

![Gallery with a single search field, filters and fourteen benchmark renders with sample star ratings](assets/gallery.jpg)

Tap an image to open its full-size viewer. Rate it from one to five stars, pin it to the top, use it as a reference or permanently delete it. Tap the selected star again to clear the rating. The gallery shows stars only on rated images. The ratings shown above illustrate the controls.

Browsers can reuse finished PNGs and thumbnails from their private HTTP cache for seven days. Each render has its own URL. Servers send `no-store` for uploaded references, gallery metadata and job status. Deleting a result on the server cannot erase copies already cached on a device. Clear the browser cache to remove those copies on shared devices.

Every client of the same server sees the same gallery. The output directory holds the SQLite catalog (`gallery.sqlite`), uploaded PNGs and cached thumbnails (`gallery-files/`), plus the original per-job directories. Studio sends a recipe with each job. The server saves it as `studio.json` beside the completed image and registers it even if the submitting tab has closed. Existing server renders with a 32-character job ID, `0-image.png` and `0-image.json` are discovered on startup. The server recovers their prompt and settings from the report. Old edits may lack their input pictures.

- From the original browser and origin, choose **Gallery → Import browser data** to share previous uploads and recover recipes, keywords, ratings and detections for matching renders. This opt-in import leaves browser copies intact and preserves changes already made on the server. It cannot recover missing server results. New images are never saved in IndexedDB.
- Anyone with access to this server can see images, prompts and uploads, change annotations and remove entries. **Delete permanently** removes the server PNG, per-image JSON including the prompt, Studio recipe, generation report, thumbnail, annotations and search embedding. The report records generation settings, timings and device information. Uploaded references, separate Magic Prompt jobs and copies saved by other applications are independent. Results hidden with older versions stay on disk. Deleting an unused upload removes the file. Keep a single server per output directory. Stop it before copying the whole directory for backup, including SQLite files.

The executable includes native EmbeddingGemma 2 text and image encoders. Supply the authorized BF16 GGUF pair from the quick start. XE Imagen checks the SHA-256 digests in [pins.hpp](../src/imagegen/pins.hpp). It never downloads weights. See the [implementation and validation notes](NATIVE-EMBEDDING-PLAN.md).

```sh
build/xe-imagen serve --manifest "$M" --output "$ROOT/outputs" --preload speed \
  --gallery-models "$ROOT/models/search" --gallery-device b70
```

The model directory must contain `embeddinggemma-2-BF16.gguf` and `mmproj-embeddinggemma-2-BF16.gguf`. Choose `--gallery-device cpu` for CPU indexing. The `--gallery-device gpu` option (legacy alias `b70`) uses Level Zero on a compatible Battlemage GPU with enough free memory between jobs during an eligible resident Speed session. It falls back to CPU without a suitable lease, in Quality mode or if Level Zero fails. An indexing worker running the same binary releases the indexing context before new generation or GPU release. Sleep pauses pending indexing. Query encoding stays on CPU, so existing images remain searchable during sleep. Each indexed image has one normalized 768-dimensional vector in SQLite. Ranking uses an exact dot product scan, with no separate vector database. Search startup and transient embedding allocations are outside the generator's memory counter.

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
| POST | `/v1/gallery/update`, `/v1/gallery/remove` | Send `id` and, for updates, `changes` containing annotation fields. Deletion requires `{"id":"…","permanent":true}` |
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
- Cancellation returns 200 for a removed or already cancelled job and 202 for a running job. Wait for `cancelled` before considering it stopped. Finalizing or finished results reject cancellation with 409. Sleeping, loading or conflicting GPU controls can also return 409. The [technical guide](IMAGEGEN-EXPERIMENT.md#server-queue) covers shared GPU behavior.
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

For [short sampling benchmarks](IMAGEGEN-EXPERIMENT.md#short-sampling-benchmarks), use `bench-sampling` to time a few Euler steps with the full schedule and skip image decoding.

See the [technical guide](IMAGEGEN-EXPERIMENT.md) for image editing, masks, pixel snapback, Magic Prompt, sampler controls, comparison tools and historical B70 measurements.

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
