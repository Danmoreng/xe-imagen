# Ideogram 4.6 Dev on one Arc Pro B70

The `xe-imagen` executable generates PNGs from UTF-8 prompts and unsigned seeds. C++20 handles tokenization, noise, orchestration, solver state and postprocessing. OpenCL C kernels dispatched through Level Zero run Qwen3-VL, all 34 transformer blocks and the Flux.2 VAE. Euler keeps the complete trajectory on device. Other solvers evaluate the same denoiser and move packed velocities and latent state through host memory.

The historical measurements in this guide come from the original xe-serve image experiment at `ff24fb5`. For current XE Imagen results, see the [B70 benchmarks](../benchmarks/README.md). See the [quick start](QUICKSTART.md) for Studio and the [HTTP example](../README.md#http-example) for API usage.

## Reproduce the experiment

Use a dedicated B70 with no competing GPU workloads. The native planner checks total capacity and a safety reserve. It cannot reserve the GPU or discover all competing allocations. Keep weights, input packs, captures and renders outside Git. Each output path must be new.

The [INT8 manifest](../tools/imagegen/ideogram46-int8.json) contains the expected relative filenames, byte counts and SHA-256 digests of the diffusion transformer, matching Qwen3-VL-8B and Flux.2 VAE. Use authorized local copies matching the [pinned Ideogram release](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/d93b2476272e07ca999f8931ed950b7d8691c2ac) and review the [model agreement](https://ideogram.ai/legal/ideogram-4-6-non-commercial-model-agreement/). The runner makes no network requests.

### Build and inspect

Follow the [Linux build requirements](../README.md#build-from-source). CMake packages the production Vue bundle and compiled kernels into the same executable. The examples use the [quick start data directory](QUICKSTART.md#3-prepare-the-tokenizer-and-inspect-memory). Use `@embedded` for the bundled kernels or a separate kernel directory for development.

```bash
(cd web && npm ci)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target xe-imagen -j4
ROOT="$HOME/.local/share/xe-imagen"
M="$ROOT/models/ideogram46-int8.json"
mkdir -p "$ROOT/models" "$ROOT/outputs"
test -e "$M" || cp tools/imagegen/ideogram46-int8.json "$M"
build/xe-imagen plan "$M"
```

The planner hashes the full files and checks headers, ranges, shapes, component markers, ConvRot descriptors, allocation limits and phase budgets. It can inspect BF16 inventories. The tested renderer requires the single-file INT8 ConvRot components and room for the expanded DiT alongside the decoder. Quality uses three AOT modules. Speed and the legacy INT8 QKV experiment also require `qwen4_i8_tiers`. All four modules must pass zero-spill checks on both Battlemage targets.

### Generate from a prompt

Copy the three Qwen tokenizer files, Ideogram scale and shift, and the Magic Prompt templates once from the [pinned ComfyUI checkout](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd). The native preparation command reads data literals without executing the source modules. It verifies all five assets by digest before writing and refuses to replace differing files. Keep the resulting `tokenizer/` beside the manifest.

```bash
T=tools/imagegen
C="$ROOT/ComfyUI"
R=$(mktemp -d "$ROOT/outputs/ideogram.XXXXXXXX")
build/xe-imagen prepare "$M" "$C"
build/xe-imagen options
build/xe-imagen inspect "$M" --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114
build/xe-imagen generate "$M" @embedded "$R/tea" \
    --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114 --width 768 --height 1024
build/xe-imagen generate "$M" @embedded "$R/layout" --structured "$T/poster.json" --seed 1977
build/xe-imagen generate "$M" @embedded "$R/batch" --jobs "$T/workloads.json"
```

`inspect` prints one JSON record per job without opening a device or hashing the weights. It checks prompt assets and input shapes. `generate` additionally validates all checkpoints, checks the session memory budget and creates a new output directory. Each row has an individual JSON record and a PNG. A complete run also has `report.json`. The inputs, captions and seeds are recorded locally. Do not share reports containing private prompts or reference paths.

Use exactly one of `--prompt`, `--prompt-file` (verbatim UTF-8 including newlines), and `--structured`. Text starting with `<|im_start|>` supplies its own chat template. The normal prompt uses the Ideogram user and assistant wrapper with weighting disabled. A structured specification uses [the example schema](../tools/imagegen/poster.json) with boxes in `[ymin,xmin,ymax,xmax]` on a 0–1000 grid. Alternatively supply `boxes` with pixel `x,y,width,height`, the canvas width and height, and per-element descriptions, text and colors. `xe-imagen structured SPEC.json` prints the exact constructed caption. To use an already formatted model caption, use `--prompt-file`.

Open [the layout editor](../tools/imagegen/layout.html) directly in a modern browser. Draw and resize text and object areas, edit the exact lettering, change their order, and optionally trace a local guide image. Only the JSON scene description, colors and bounds are exported. The guide and graphic placeholders stay in the browser. Use the exported filename with `--structured` and pass the chosen dimensions with `--width` and `--height`. When using the HTTP server, select **Generate from layout** to send the layout directly to the generator.

| Control | Behavior |
|---|---|
| `--mode` | [Quality and Speed](#quality-and-speed) select BF16 (default) or INT8 projections in the diffusion blocks. Both load the same INT8 checkpoint. |
| `--seed` | Unsigned 64-bit decimal, default 0. Jobs accept numeric literals and quoted decimal strings. Use strings above 2^53 when passing through JavaScript. Initial FP32 noise reproduces PyTorch CPU MT19937 in NCHW order. As in Torch, seeds differing only in the upper 32 bits can give the same initial noise. |
| `--width`, `--height` | Default 1024 × 1024. Multiples of 16, 256–8192 per side, up to 6:1 and 16,777,216 pixels. The device profile can restrict this further. |
| `--sampler`, `--steps` | Euler, 12 steps by default. Choose 1–200 intervals. `options` lists all 46 names in the pinned KSampler menu plus midpoint. Multi-stage solvers can make more calls per step. DPM adaptive recomputes three timesteps per trial and stops after 600 evaluations. |
| `--scheduler` | `ideogram4` uses the 4.6 defaults `--mu 1.25 --std 2.25 --alpha 0.25`. Choose any of the nine BasicScheduler grids, or `--scheduler custom --sigmas '[0.99,0.8,0.35,0]'`. Some solvers need strictly decreasing times or at least two intervals. Invalid grids are rejected. |
| `--cfg`, `--negative` | CFG 1 uses the positive text only. Other values run the negative branch as well. Most CFG++ samplers use both predictions even at 1. At unit guidance `cfgpp_ud10_ab` substitutes the positive prediction for the missing unconditional branch, following the reference history solver. The default negative prompt is empty. |
| `--eta`, `--s-noise` | Both default to 1. Stochastic updates use host FP32 noise. The B70 Philox implementation follows XPU draws. DPM++ SDE uses CPU Brownian increments, with Philox for `*_gpu` variants. Transcendental rounding can differ from Torch. |
| `--encoder-mode` | Quality uses `tiled`. Speed selects `xmx` for positive prompts of 128 or more tokens and `tiled` for shorter prompts. An explicit choice takes precedence. The `tiled` path shares inputs across eight columns while preserving the original FP32 sum order. `reference` runs the original single-column kernel. `xmx` splits each activation into two BF16 terms and uses two FP32 accumulators. It is faster for long prompts and can change image details at the same seed. This option applies to the diffusion text features only. |
| `--jobs FILE` | Ordered JSON array of up to 1024 requests, one image at a time. Use underscore keys such as `prompt_file` and `s_noise`. Paths are relative to the list. Use `reference` for a path or array of paths. `structured` takes an object. `name` is an optional filename label. |

### Experimental transformer cache

The transformer cache is off by default. Both variants require Speed text-to-image generation, Euler, the standard `ideogram4` scheduler, CFG 1 and full denoise. The cache preserves all requested Euler updates and sigma values. It approximates the middle of the transformer, which can change the image. Step positions are one-based.

**One image at a time.** Both variants can accelerate the first render of a new prompt. During a full evaluation the engine can save a single BF16 residual, the difference between the outputs of blocks 33 and 1. On a hit it runs block 1 on the current state, adds that saved difference and runs block 34. The buffer is released at the end of sampling. Even a repeat with the same seed starts with an empty transformer cache.

Separate caches can help across jobs. A warm session can retain model weights and reuse timestep projections for identical evaluation sigmas. A new seed alone does not invalidate text conditioning. A change to the prompt tokens, encoder mode or reference features does.

**Adaptive reuse.** Set `--cache-threshold 0.081` on the CLI or send `"cache_threshold": 0.081` in a jobs file or a `POST /v1/images` request. Use 0 to disable the cache. A smaller positive threshold such as 0.073 makes reuse less likely. The threshold measures change in the first block. The resulting SSIM depends on the image. In Studio, select Speed and choose Adaptive cache. Conservative uses 0.073 and Balanced uses 0.081. The default is Off. Incompatible recipes always run uncached in Studio.

The engine observes the first block's residual over 256 image patches, sampling 1,024 channels per patch and excluding the text prefix. It computes the relative L1 change from the previous full evaluation at each patch, then multiplies the 90th percentile by `max(sigma, 0.5)`. A score at or below the threshold permits reuse. Invalid measurements force a full evaluation. The first third of the schedule (rounded down, at least one evaluation), the final step and the step after every hit run in full. An adaptive render needs about 2 MiB of probe memory in addition to the residual buffer. Each comparison reads back 2 KiB. Results include `cache_probes`, `cache_scores` and `cache_reused` for inspection.

**Fixed reuse.** For a controlled comparison, the standalone Speed CLI accepts `--reuse-steps '[8,10]'` or a `reuse_steps` array in a jobs file. Use only one variant per render.

Select increasing, nonadjacent positions strictly between the first and last steps. Every hit needs a full evaluation immediately before it. Both cache variants use 9,216 bytes per joint token for the residual. Reports include actual `transformer_blocks` and `cache_hits` alongside the original schedule.

See the [adaptive](../benchmarks/README.md#adaptive-transformer-cache) and [fixed](../benchmarks/README.md#transformer-cache-at-fixed-settings) comparisons for timing and pixel differences.

### Short sampling benchmarks

`bench-sampling` times the first **COUNT** Euler updates on the original schedule. For example, the following command runs two of twelve steps. It keeps all twelve timesteps for conditioning and uses the same starting noise as a full render.

```sh
build/xe-imagen bench-sampling "$M" @embedded 2 --mode speed \
    --prompt 'A blue ceramic bowl on a table' --seed 71253 \
    --width 4096 --height 4096 --sampler euler --steps 12
```

- Supply one text-to-image job, CFG 1, without image inputs or Magic Prompt. Use a single-entry `--jobs` file for an exact replay. The requested count cannot exceed the number of Euler evaluations.
- The last line of stdout is JSON. The result includes the complete schedule, actual attention length (`rows`), `samples_ms` in execution order, the active `int8_attention` (Q/K) and `int8_value` paths and a SHA-256 digest of the final FP32 latent. Check token IDs, schedule and initial noise before comparing runs. The latent digest tests exact equality only at the same stopping point.
- Each interval starts before the denoiser and ends after the synchronized Euler update. Model setup, prompt conditioning and latent transfer are outside those intervals. The first step can include lazy initialization. The command skips VAE decoding and PNG output. Use a full render for visual comparisons and end-to-end timing.
- Set `XE_SERVE_TS_PROFILE=1` to print per-kernel GPU statistics for each measured step on stderr. Profiling adds overhead. Use matching settings for both runs. A private, trusted `XE_IMAGEGEN_VERIFIED_CACHE` directory can reduce repeated checkpoint verification time.
- For a Speed control run set `XE_IMAGEGEN_NO_I8_ATTN=1`. This keeps the original BF16 attention products alongside the existing INT8 projection kernels. Run each comparison in a fresh process with exclusive GPU access.

#### Staged attention in Ideogram Speed

At 8,192–16,383 joint positions, Speed can switch Q and K precision during text-to-image sampling. This applies to Euler with the Ideogram4 schedule, at least 12 steps, CFG 1, full denoise and no transformer reuse. Edits, references and other sampling settings retain BF16 attention in this range.

When the evaluation sigma falls to 0.95 or below, the packer applies the same normalized eight-point Hadamard transform to Q and K after rotary embedding. It rounds each vector to INT8 and fits its scale to the rounded codes. V remains BF16. The default 12-step schedule uses four BF16 evaluations and eight packed evaluations. The switch leaves the noise, sigma sequence and number of denoiser calls unchanged. It can change the pixels for a given seed.

The report counts packed evaluations in this range as `staged_qk_steps`. The `int8_attention` flag is true if staged packing ran or if the long-sequence path was active. For example, a two-step sampling probe on the default schedule ends before the switch. Use six evaluations to profile both paths. See the [paired measurements](../benchmarks/STAGED-QK.md).

#### Long sequences in Speed

Starting at 16,384 joint positions (text, image and any references), Speed quantizes the rotated Q and K vectors independently per head and token. Each 256-channel vector has one FP32 scale. XMX computes the integer dot products, then the kernel restores both scales before online softmax. By default, V and the probability products remain BF16 with FP32 accumulation. The kernel attends to the entire sequence.

Speed combines Q/K normalization, rotary embedding and packing in one kernel when the blocked rotation path is active. Each subgroup preserves the BF16 rounding points before computing the scale. V stays in its original buffer. Set `XE_IMAGEGEN_NO_ROPE_PACK=1` in a fresh process for a two-pass control. The report field `fused_rope_pack` identifies the path used by the final denoiser call. See [measurements with BF16 V](../benchmarks/README.md#speed-with-bf16-values).

The packed planes and scales use the existing FFN activation buffer between the QKV and output projections. They require 9,360 bytes per row including scales, rounded up to groups of 16 rows. The allocation already reserves 12,288 bytes per row. The threshold is conservative and the crossover can depend on the input. Quality keeps BF16 attention throughout. Results can change at the same seed when Speed crosses the threshold.

#### Experimental INT8 values

Set `XE_IMAGEGEN_I8_V=1` before starting a Speed process to test INT8 V at the same 16,384-position threshold on G31. Quality, shorter inputs and runs with `XE_IMAGEGEN_NO_I8_ATTN` or `XE_IMAGEGEN_NO_FAST_ATTN` use the existing paths. Leave the variable unset to restore BF16 V. The option can change lighting and composition even at a fixed seed. See the [B70 comparison](../benchmarks/README.md#experimental-int8-values).

The kernel reduces a peak per V channel across the sequence, then packs 32 rows at a time for XMX. The scan starts at the image end so a large text score cannot suppress small image weights early in the scan. The packer carries each channel’s rounding error to the next value within the same panel. The attention kernel carries the residual of each probability pair to the next panel and rescales it with the running maximum. It rounds centered exponential weights to unsigned bytes and applies the same weights to the normalization sum. Signed INT32 accumulators are rescaled when the running maximum increases. The weight range is limited for long sequences to keep the sum within the signed range. All positions participate. The V panels, partial peaks and scales reuse the attention output arena. Once the input panels are packed, the original QKV arena holds the attention result until the INT8 output projection consumes it.

### High-resolution memory use

The transformer processes the full image in one pass per solver evaluation. A 4096 × 4096 output has 65,536 spatial positions. Attention cost grows quadratically with sequence length. Additional references, long schedules or guidance can still exceed the device budget or the single-allocation limit.

The VAE processes up to 4,194,304 pixels in one frame. Above that threshold, encoding and decoding use a balanced grid with a 1536-pixel tile limit and 128-pixel overlaps. Tile edges align to 16 pixels. The host blends overlapping values in FP32, tapering to zero at internal borders. A 4096 × 4096 output uses nine tiles and a maximum frame of 1456 × 1456. Each of the three main buffers then needs about 1.01 GiB. A CLI batch normally reserves the maximum frame across jobs. If combining that frame with the longest attention sequence exceeds available memory, the engine sizes these two workspaces per job and admits the batch against the largest individual requirement.

Before resizing the workspace, the server releases cached text-encoder tensors until they fit the remaining budget. Missing tensors stream from the mapped checkpoint during text encoding. A smaller request can refill the cache. Diffusion weights stay on the GPU during sampling. The inventory plan estimates phase sizes. Runtime admission also accounts for mode, batch geometry, solver evaluations and other retained weights.

The image encoder accepts 1–2048 real rendered text tokens. Raw padding markers are rejected. The runner independently reuses the most recent matching text and reference projection and matching timestep grid. With sufficient headroom, multi-job runs also retain the 36 INT8 language blocks, independently of the expanded BF16 DiT. Set `XE_IMAGEGEN_STREAM_ENCODER=1` for the lower-memory streaming path. The default memory profile reserves 3 GiB. Allocation counters measure the engine's own device buffers and exclude driver overhead.

Changing `encoder_mode` between jobs invalidates the caption projection. The INT8 weight cache can stay in use. The sampler grid has a separate cache. One VAE input and latent are cached in host memory within a job list, keyed by size and the exact cropped or resized RGB floats. Replacing an input under the same filename cannot reuse an obsolete latent. `vae_cache_hits` records this reuse per row.

### Edit, inpaint and restore pixels

```bash
build/xe-imagen generate "$M" @embedded "$R/edit" --seed 720 \
    --prompt 'Change the orange circle to green. Preserve the rest.' \
    --reference "$R/batch/0-orbit.png" --snapback --save-raw
build/xe-imagen generate "$M" @embedded "$R/texture" --seed 137 \
    --init "$R/batch/0-orbit.png" --steps 6 --denoise 0.45 \
    --prompt 'A navy book cover, ORBIT 42 in white and a copper planet, worn linen texture'
build/xe-imagen snapback "$R/edit/0-image-raw.png" "$R/batch/0-orbit.png" "$R/restored.png" \
    --change-threshold 15 --blur 8 --feather 60
```

- Repeat `--reference` in order. The first image is the edit target. The VAE center-crops to a multiple of 16, takes the posterior mean, applies Flux.2 batch normalization and the Ideogram affine, then packs /32 reference tokens with circular padding. The model omits the final three assistant tokens for edits. Each reference grid gets its own rotary position range. The runner limits the sum to 20,480 reference tokens and 50 images. Without explicit dimensions it uses the first reference rounded down to a multiple of 32.
- `--init` supplies the starting latent for img2img. With no explicit size, its center crop sets the dimensions. With a different requested size, the image is resized. `--denoise` selects the tail of a longer schedule in (0,1]. `--noise-mask FILE` controls the region to denoise in latent space. The mask is resized to the /16 grid.
- `--snapback` compares the decoded image to the first reference or the initial image. It restores lightly changed pixels before quantization to PNG. `--mask FILE` preserves edited pixels above 0.5. Both mask inputs use `--mask-channel alpha|red|green|blue`, with transparency (1 minus alpha) by default. Use red for a grayscale mask. `--change-threshold` ranges from 0 to 255, `--blur` from 0 to 64 and `--feather` from 0 to 512. Add `--no-shade-match` to disable color adjustment, or `"shade_match": false` in JSON.
- Snapback supports exact source dimensions or the corresponding /32 size. Other output sizes pass through unchanged, as in ComfyUI. The standalone command reads an already quantized image, so it can differ slightly from the integrated path. Inputs are single PNG, BMP or optional JPEG frames without EXIF autorotation.

### Expand prompts with Qwen3-VL

The [optional adapter](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/d93b2476272e07ca999f8931ed950b7d8691c2ac) has SHA-256 `6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0`. Store the authorized file outside the checkout. The adapter applies to the generator only. Magic Prompt uses a separate device lifetime so that the original encoder supplies the 13 taps for diffusion.

```bash
L="$ROOT/models/loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
build/xe-imagen magic "$M" @embedded "$L" "$R/brief" \
    --prompt 'An illustrated cover for ORBIT 42' --width 1024 --height 1024 --temperature 0
build/xe-imagen generate "$M" @embedded "$R/from-brief" --prompt-file "$R/brief/caption.json" --seed 42
build/xe-imagen generate "$M" @embedded "$R/auto" --magic-lora "$L" --magic-temperature 0 \
    --prompt 'Change the circle to green' --reference "$R/batch/0-orbit.png" --snapback
```

The standalone command accepts repeated `--image`, optional paired dimensions, `--max-length`, `--temperature`, `--top-k`, `--top-p` and `--seed`. In `generate` prefix the sampling controls with `magic-`. The image seed defaults to 0 and also seeds Magic Prompt unless overridden. The native generator merges the 252 language adapters into BF16 weights. With references it also applies 116 vision adapters and injects three DeepStack features. Text requests run a brief pass and a caption pass. Edits use one instruction pass. The context limit is 32,768 slots including visual patches. A caption must fit the image encoder's 2048 tokens. Unparseable output fails the command and leaves raw replies for inspection.

The implementation uses direct BF16 adapter merging and a native sampling stream. ComfyUI can repack patched weights to INT8. Even greedy output may differ.


#### Server queue

Studio and other loopback clients share one FIFO with up to 16 jobs, including the running job. A batch reserves contiguous positions and increments the unsigned 64-bit seed with wraparound. It uploads reference PNGs once and uses hard links within the private output filesystem so cancelling an earlier batch member leaves later inputs available. A server restart clears the active queue and recent job statuses. Studio restores completed jobs from the shared gallery, including saved prompts and layouts.

Studio polls `/v1/queue` every 300 ms during work and every two seconds while idle. The summary includes short prompt previews. All clients with local access can view or cancel work. The server registers completed renders in the [shared gallery](../README.md#shared-gallery-and-semantic-search) independently of the submitting tab. Job status expires after 128 terminal jobs or a restart. Gallery entries and search vectors persist in the output directory.

The sampler reports a completed evaluation after synchronizing the GPU. Multi-stage solvers can perform more evaluations than the configured step count. Adaptive sampling and text decoding report counts without an estimated end. The isolated worker uses the same progress callback over its private socket. Cancellation is cooperative. A kernel, model load or decode already in progress may need to finish before the next checkpoint. Cancelled jobs discard private output. A completed render enters `finalizing` before its result is published, closing the cancellation window.

When a shared host denies the session check, jobs stay queued and `waiting_for_gpu` is true. The worker releases the GPU and retries admission every five seconds. During this wait `/health` reports `busy: false` and the pending count. GPU controls still require an empty queue. Clear waiting jobs if you want to stop retries. An inference error fails that job, releases the affected session and leaves the rest of the queue intact.

#### Persistent weights and verification

Studio can verify the checkpoints at startup and retain image and text weights on the GPU between requests. A dedicated GPU example follows. Set `M`, `L` and `DRAFT` to the manifest, adapter and VelaDraft paths.

```sh
build/xe-imagen serve --manifest "$M" --magic-lora "$L" --magic-dflash "$DRAFT" \
    --verified-cache "$HOME/.cache/xe-imagen/verified" --preload speed --session-idle forever --isolate
```

**Restart behavior.** The first startup verifies the SHA-256 of every configured checkpoint before serving requests. Studio writes one 64-byte receipt per canonical path under the operator's private directory. The receipt binds the pinned digest to the path, device, inode, size, mtime and ctime with nanosecond timestamps. Subsequent processes still inspect the safetensors headers and configuration. Files missing a matching receipt get a full hash check. Invalid files fail verification. No prompt, embedding or tensor data goes into this directory. Receipts are replaced atomically.

Use the cache on trusted local storage with reliable change timestamps. Protect it like the model files. A metadata match cannot detect silent storage corruption or a forged receipt from an operator with access to the cache. To audit every byte again, run `env -u XE_IMAGEGEN_VERIFIED_CACHE build/xe-imagen verify "$M" "$L" "$DRAFT"`. For independent CLI invocations opt into the same receipts by exporting `XE_IMAGEGEN_VERIFIED_CACHE` with the directory path. A missing, unsafe or unwritable cache cannot turn a verification failure into a pass.

**GPU lifetime.** With `--preload speed`, the server prepares the INT8 image transformer, VAE, conditioning projections and, when space permits, the base prompt encoder at startup. When configured, it also prepares the separate INT8 LoRA-adapted Enhance model and optional drafter. `--preload quality` prepares the BF16 image path. The default `--preload none` waits for a request. The server accepts status queries during startup. Check `busy`, `loading`, `mode` and `last_error` before relying on a successful preload.

The engine keeps one image transformer layout at a time. Changing image modes replaces its packed blocks and reuses compatible VAE and encoder weights. The unmodified prompt encoder and the LoRA-adapted text generator have separate lifetimes. Quality rendering releases the adapted generator. Quality Enhance releases the image session before loading the larger text generator. Each enhancement starts a fresh token history.

The memory plan includes the image and reference dimensions, prompt length, workspaces, profile reserve, text allocations and KV pages. The Speed admission check for retaining Enhance uses a 29 GiB ceiling and an extra 512 MiB allowance. The optional base encoder has a separate 7,000,000,000-byte budget within the device profile. If necessary the engine streams its weights and can cache them again for a smaller job. The session can retain previous token IDs, conditioning and reference data for reuse. End it to clear these caches. Reports and generated images on disk have separate lifetimes.

**Controls.** The default `--session-idle forever` has no idle deadline. Set a timeout of 1–86400 seconds, or use 0 without preloading for a per-job session. A GPU error closes the session. Post JSON `{}` to `/v1/unload` to free an idle session or `/v1/sleep` to also block GPU work until `/v1/wake`. Wake accepts `{}` or an explicit mode. Send `{"mode":"speed"}` or `{"mode":"quality"}` to `/v1/load` to prepare a mode while awake. These operations wait for completion. An active job returns HTTP 409 to conflicting controls. Sleep lasts until wake or a server restart.

`GET /health` reports the last completed native allocation snapshot. `resident_bytes` is the sum of `image_resident_bytes` and `magic_resident_bytes`. The base `encoder_resident_bytes` count is already included in the image total. Driver memory and other processes are outside these counters. Completed jobs expose `image_weights_reused`, `encoder_weights_reused`, `mode_switched`, `conditioning_reused`, `dit_load_ms` and `h2d_bytes`. Enhance reports `weights_reused`, `preflight_ms` and `load_ms`.

**Shared GPU.** By default the HTTP server owns an inference thread. Add `--isolate` to end the entire Level Zero context on release. The worker runs the same executable, uses a private socket for control and allocation reports, and reads requests from a private temporary directory. Each worker operation has a 20-minute deadline. HTTP continues when the worker exits. On the B70 test host an in-process unload could leave about 2.7 GiB of driver memory allocated.

For exclusive access add `--guard /path/to/guard`. This implies isolation. The guard receives the executable and worker arguments. It must acquire ownership, preserve standard input and run the worker with that ownership until exit. For persistent guarded sessions, `--session-check /path/to/check` is required. The check must succeed within ten seconds. It runs before GPU operations and every five seconds while idle. Failed checks release the session. Coordinate both engines with the same host policy. Block new admissions before requesting release, wait for an idle response, then transfer ownership. XE Imagen never stops a text engine.

**Resident B70 measurements.** Single observations with warm filesystem caches and verified checkpoints. The ORBIT cover used 1024 × 1024, Euler, 12 steps, CFG 1 and seed 42. Times use the HTTP job's `elapsed_s`, excluding separate preload and browser time. Each tested PNG matched the earlier native output for its own mode byte for byte.

| Image request | Previous session policy (s) | Persistent session (s) |
| --- | ---: | ---: |
| Speed after preload | 9.17 | 7.85 |
| Speed repeat | 9.17 | 7.79 |
| Quality after switching from Speed | 13.16 | 12.61 |
| Quality repeat | 13.16 | 11.88 |

With the Enhance adapter and drafter, a Speed wake took 2.74 s. Whole-card usage settled at 25.90 GiB. Sampling Xe DRM every 25 ms across image, edit, resizing and Enhance tests observed up to 27.47 GiB. Shorter peaks may be missed. A 1536 × 1536 Speed job streamed the base encoder, and the next 1024 × 1024 job cached it again without replacing the image weights. Sleep took 66 ms and returned the card to 55.9 MiB. Timing and allocation figures depend on workload and driver.

**Historical measurements before native HTTP integration.** Verification of all five files took 5.588 s on first use and 0.013 s in a fresh process with matching receipts. The following single runs used seed 42, 1024 × 1024, the 200K drafter and greedy decoding. Image runs used the same ORBIT cover prompt and 12 steps. The new column measures elapsed time across the native session pipe. The earlier baseline uses native total time including verification. The file cache was not flushed. The GPU column samples the whole card via the Xe DRM memory query every 25 ms. It includes driver overhead and workspaces, and can miss shorter peaks.

| Request | Earlier seconds | New seconds | GPU peak GiB |
| --- | ---: | ---: | ---: |
| Speed dragon, first load | 15.62 | 9.42 | 9.16 |
| Speed cover edit prompt, warm | 10.04 | 3.18 | 10.41 |
| Speed image, text still resident | 16.21 | 9.20 | 19.81 |
| Speed dragon after image, warm | 15.62 | 8.14 | 11.36 |
| Quality dragon, mode switch | 19.93 | 14.78 | 16.91 |
| Quality dragon, warm | 19.93 | 13.65 | 16.91 |
| Quality image, text released | 17.71 | 13.14 | 19.93 |
| Quality dragon after image, reload | 19.93 | 14.82 | 16.49 |

The standalone image peaks were 10.50 GiB in Speed and 18.43 GiB in Quality. The Xe driver reported 31.89 GiB total, with Level Zero exposing 30.30 GiB to the application. Retaining both Quality workloads would exceed that capacity. Both PNGs, all raw expansion passes and the final captions matched the previous native results byte for byte. These comparisons do not measure changes relative to ComfyUI.

#### Magic Prompt performance

The native `magic` command, Studio's **Enhance**, and `generate --magic-lora` use the same local Qwen3-VL-8B INT8 ConvRot checkpoint and BF16 LoRA. The engine first merges the adapter into BF16 weights. Text precision is independent of the diffusion kernels. No separate text service is required.

| Text path | Target weights | Decode inputs | CLI selection |
| --- | --- | --- | --- |
| Quality | BF16 | BF16 | `--mode quality` or `--text-precision bf16` |
| Speed | grouped INT8 | BF16 | `--mode speed` or `--text-precision w8a16` |
| Experimental | grouped INT8 | grouped INT8 | `--text-precision w8a8` |
| Previous decoder | BF16 or grouped INT8 by mode | FP32 | `--text-precision legacy` |
| Reference | BF16 | FP32 | `--mode reference` |

The `--text-precision` override is available on `magic`. With the default `auto`, the mode selects the path. Reference uses the original sequential attention. Legacy retains the previous short-block FP32 arithmetic and a maximum of three proposals. Precision changes can affect generated wording, length and composition even at temperature zero.

The new paths use XMX for one to eight decode rows. The packed layout interleaves 16 output channels and groups of 128 weights, with one FP32 scale per channel and group. W8A16 expands integer codes to BF16 and applies the group scale after each partial dot product. W8A8 uses INT32 dot products and independent activation scales per row and group. Prefill expands packed weights in bounded panels for BF16 XMX. Q, K and V share one input tile, as do the gate and up projections.

Attention uses a BF16 KV cache and 16-key tiles. Decode distributes these tiles across 32 partitions. A key stays in the same partition regardless of how many future guesses are verified. Softmax, residuals, normalization, BF16 accumulation and the final reduction of scaled partials retain FP32 precision. The drafter uses packed INT8 weights and scores the first 49,152 vocabulary IDs. This can reduce proposal coverage, especially in other languages. The target still scores all 151,936 IDs.

B70 measurements with a local 200K VelaDraft checkpoint, hybrid drafting, a seven-token cap, 1024 × 1024, seed 42 and temperature zero. Each row is a single run. Times include file verification, model setup, vision if used, prefill, decoding and writing the expanded caption. Image synthesis is separate. Throughput divides the number of committed tokens by total decode time over both passes.

| Prompt | Quality tokens/s | Quality total | Speed tokens/s | Speed total |
| --- | ---: | ---: | ---: | ---: |
| ORBIT cover | 61.9 | 32.16 s | 110.6 | 20.83 s |
| Jade dragon | 63.1 | 19.93 s | 110.2 | 15.62 s |
| Harbor poster | 63.0 | 22.64 s | 116.4 | 15.72 s |
| Combined decode rate | 62.5 | | 112.2 | |

The cover edit added a single Speed pass at 138.8 tokens/s and 10.04 seconds total. The poster prompt was “Minimalist Bauhaus exhibition poster with the words HAFEN NACHT in cream, geometric ships and a red sun above Hamburg harbor”. The cover and dragon prompts appear below. The ORBIT Speed caption and edit matched the previous release. Both Quality captions and the Speed dragon caption changed. Throughput alone does not measure image quality.

With the same XMX precision and `--draft off`, the dragon produced 34.4 tokens/s in Quality and 62.3 in Speed. Both raw passes and the final JSON matched their respective hybrid runs byte for byte. The cover edit also matched with and without speculation. These checks cover text expansion only. They do not measure rendered image similarity.

##### Earlier scalar benchmark

The following table predates XMX decode. Use the legacy override to reproduce the original arithmetic.

```sh
for mode in reference quality speed; do
    build/xe-imagen magic "$M" @embedded "$L" "$R/magic-$mode" --mode "$mode" --draft off --text-precision legacy \
        --prompt 'An illustrated cover for ORBIT 42' --width 1024 --height 1024 --seed 42 --temperature 0
done
```

B70 spot check using the command above, one run per mode. Rates combine both text passes by dividing total decode steps by total decode time.

| Mode | Output tokens | Decode tokens/s | Total seconds | Time saved | Peak device GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 1538 | 21.1 | 78.87 | 0.0% | 15.08 |
| Quality | 1538 | 30.9 | 56.67 | 28.2% | 15.08 |
| Speed | 1528 | 54.8 | 34.27 | 56.5% | 8.36 |

Quality produced byte-identical text in both passes and in the final caption for this prompt. Speed produced a different caption. This is a timing comparison for one example. Other prompts can change the number of tokens and the speedup.

#### Speculative Magic Prompt decoding

Studio uses greedy decoding. By default, Quality and Speed look for a matching suffix in the current request, a sample of the relevant JSON syntax and previously generated tokens. The model checks up to seven candidate tokens alongside the last confirmed token. Each verification projection reads its weights once for the block. The causal attention mask hides future guesses. After a mismatch the next block overwrites the rejected KV entries. Lookup has no model download and no cross-request state.

`magic --temperature 0` supports these controls.

| Option | Behavior |
| --- | --- |
| `--draft auto` | Default. Use lookup for greedy Quality and Speed, or DFlash when a local checkpoint is supplied. Sampling and Reference use scalar decoding. |
| `--draft off` | Disable speculation for comparison. |
| `--draft lookup` | Use only the local suffix table. |
| `--draft dflash --dflash FILE` | Use the experimental VelaDraft model. |
| `--draft hybrid --dflash FILE` | Use lookup when it can propose at least two tokens and DFlash otherwise. |
| `--draft-tokens N` | Cap proposals per verification round at 1–7, default 7. |

The per-pass controller tracks lookup and neural guesses separately. Two consecutive misses shorten a window by one, down to four if the user cap permits. Two accepted tokens or a fully accepted proposal widen it by two up to the cap. A short match or the remaining context can further reduce the width. The histogram in each pass counts verification calls by proposal count, from zero to seven.

Explicit drafting requires temperature zero and Quality or Speed. DFlash supports text and single-reference experiments. It processes an eight-slot block with mask ID 151669, bidirectional draft attention, the target embedding and head, and separate context keys and values from layers 1, 17 and 33. Only the leading candidates requested by the verification window are scored. The target model retains the final decision. The drafter was trained for Qwen3-VL-8B-Instruct. The merged Magic Prompt adapter and weight quantization can affect acceptance.

The native loader checks both size and SHA-256. Keep all model files outside Git. Two external checkpoints are supported.

- [VelaDraft zoo-v0.3.1](https://github.com/LUOseu/VelaDraft/releases/tag/zoo-v0.3.1). Check `qwen3vl-8b-dflash.tar.gz` against the release checksums and use its extracted `model.safetensors`.
- [VelaDraft Qwen3-VL-8B 200K DFlash](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dflash/tree/37a5eb63b12d851fe6114f3aeb87dbc7174dec3d/ckpt). Supply the already converted safetensors file with SHA-256 `574e565acb99fd65c090ed488c716cfafb578b46184d2d1b4e63b139ce7b0b85`. The engine does not load training checkpoints. Use the zoo release above for a prebuilt model.

```bash
for draft in off lookup dflash hybrid; do
    args=()
    if [[ $draft == dflash || $draft == hybrid ]]; then args=(--dflash "$DRAFT"); fi
    build/xe-imagen magic "$M" @embedded "$L" "$R/check-$draft" --mode quality \
        --prompt 'An illustrated cover for ORBIT 42' --width 1024 --height 1024 --seed 42 \
        --temperature 0 --draft "$draft" "${args[@]}"
    for file in pass-0.txt pass-1.txt caption.json; do
        cmp "$R/check-off/$file" "$R/check-$draft/$file" || exit 1
    done
done
```

With the optional server argument `--magic-dflash FILE`, both modes use hybrid drafting for text and single-reference enhancement. Multi-reference edits use lookup. The server operator supplies the checkpoint path. The expansion response reports the selected `drafter`, `draft_model` and `text_precision`.

##### Previous generation of speculative kernels

These historical results used the legacy path with up to three candidates. B70 single-run comparisons at 1024 × 1024 and seed 42. Each row compares the same precision with drafting disabled and with lookup enabled. Both raw passes and the normalized JSON matched byte for byte within each pair. The edit has one pass. Rates count committed decode steps, summed across passes, divided by summed decode time. Total time includes SHA-256 preflight, model setup, vision when used, prefill, decoding and caption output. It excludes image generation and service transitions.

| Prompt and mode | Tokens/s off | Tokens/s lookup | Seconds off | Seconds lookup | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| ORBIT cover, Quality | 30.9 | 45.4 | 55.88 | 40.00 | 28.4% |
| ORBIT cover, Speed | 54.5 | 73.7 | 34.38 | 27.11 | 21.2% |
| Jade dragon, Quality | 31.3 | 43.9 | 30.59 | 23.57 | 22.9% |
| Jade dragon, Speed | 55.4 | 68.5 | 21.32 | 18.44 | 13.5% |
| Cover edit, Speed | 54.2 | 74.6 | 11.82 | 10.94 | 7.5% |


The following runs used the 200K model. DFlash alone used two candidates, hybrid used three. The different window sizes and lookup policy both affect the results. On the cover, DFlash increased peak explicit device memory by 1.26 GiB. All compared outputs matched their respective scalar runs.

| Prompt and mode | DFlash tokens/s | DFlash seconds | Hybrid tokens/s | Hybrid seconds |
| --- | ---: | ---: | ---: | ---: |
| ORBIT cover, Quality | 42.5 | 42.91 | 48.4 | 38.57 |
| ORBIT cover, Speed | 59.5 | 32.76 | 68.9 | 29.23 |
| Jade dragon, Quality | — | — | 49.7 | 22.13 |
| Cover edit, Speed | 53.5 | 12.49 | — | — |

The second prompt was “A small jade dragon on a rainy windowsill, macro photography, soft light”. The edit used a local ORBIT cover and “Change the orange circle to green. Keep all other details unchanged.” Results depend on the prompt, reference image and repetition. The second ORBIT Speed pass reused 379 tokens from 659 suggestions, compared with 132 from 384 in the first pass.

`report.json` records the selected drafter, checkpoint, verification window and per-pass counters. `decode_steps` equals `target_forwards + accepted`. `drafted` counts all offered candidates, including the tail after a mismatch. `draft_ms` measures neural proposal generation and can include pending context work. Use `decode_ms` for the overall decode cost.

### Compare free prompts on one GPU

The historical comparisons used an external ComfyUI benchmark harness. Keep both runs on the same GPU, use identical jobs and input pixels, then compare the saved images and per-job metadata. The native workloads below are included. Reference execution, data capture and report assembly are separate from this distribution.

- `all` includes [11 generation rows](../tools/imagegen/workloads.json) plus [four editing and guidance rows](../tools/imagegen/edits.json). It varies prompt, seed, resolution, script, rendering style and model controls.
- `warm` starts with one cover to load the models. It repeats the same portrait, structured poster, reference edit and Snapback edit three times in that order.
- `extended` includes [12 more cases](../tools/imagegen/variants.json) plus the structured poster. Across both workloads all nine BasicScheduler modes and the model-specific scheduler are covered.
- [`advanced`](../tools/imagegen/advanced.json) adds an unsigned 64-bit seed, a custom sigma grid, two different reference images, two mask uses in the same graph, stochastic replay, a log-SNR boundary and two scheduler controls. Use the same two PNGs on both sides.
- `samplers` fixes the same scene, initial noise and eight-step 384 × 384 grid for 45 KSampler entries. DPM adaptive picks different intervals depending on denoiser outputs, so it is tested independently. Midpoint is a native extension.

For every row record wall time from graph execution through synchronized PNG output. Both sides include tokenization and noise generation. Both retain model state across rows. The first row includes model loading. Both exclude executable or interpreter startup, file verification and setup. The native timer also excludes input validation, tokenizer construction and Level Zero initialization. The reference includes CLIP tokenizer construction, observation hooks and per-node synchronization. Filesystem caches were not purged. Use `session_s` and the separate startup and Magic Prompt fields for process-level estimates. A one-shot CLI invocation can spend longer on preflight than the generation itself. SSIM is averaged across RGB channels using an 11 × 11 Gaussian window with sigma 1.5. MAE is in 8-bit levels. Neither metric checks lettering, counts or instruction following.

#### Quality and Speed

Both modes use the same verified INT8 ConvRot files. **Quality** expands the large diffusion transformer (DiT) matrices into BF16 once when loading. This is the default render path. It cannot recover information lost when the checkpoint was quantized. **Speed** keeps the signed INT8 weights in XMX-friendly VNNI order and also quantizes the input to each large projection. These W8A8 projections change the pixels and sometimes the composition. Use Speed to explore ideas, then run Quality with the same prompt and seed for a fresh render. Save both outputs.

```bash
build/xe-imagen generate "$M" @embedded "$R/ideas" --jobs "$T/workloads.json" --mode speed
build/xe-imagen generate "$M" @embedded "$R/finals" --mode quality --jobs "$T/workloads.json"
build/xe-imagen generate "$M" @embedded "$R/quick" --mode speed \
    --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114 --steps 8
```

A session holds one set of weights. The CLI accepts `--mode` on either side of `--jobs FILE`. Native JSON jobs can also set `"mode":"speed"` or `"mode":"quality"` consistently across the file. Conflicting modes are rejected. For paired tests, keep the same jobs file for both engines and select the native mode on the command line. An explicit mode overrides the older `XE_IMAGEGEN_QKV_INT8` control. Neither mode changes step count, sampler, guidance or schedule. Fewer steps are a separate tradeoff.

Each output row has a [denoiser execution summary](../benchmarks/ABLATIONS.md) covering all calls and both CFG branches. The report records `render_mode`, `precision`, `encoder_mode`, `qkv_int8`, `ffn_int8` and `norm_quant`. The `shared_attention` and `fast_attention` fields refer to the final denoiser call. When guidance runs both branches, their row counts can differ. Check `fast_attention_positive` and `fast_attention_negative` for the individual paths. The `silu_table` field indicates that the GPU built the BF16 SiLU table. The `packed_dit` flag describes the BF16 layout policy. Speed always packs its INT8 codes into VNNI order. The gallery labels each mode and verifies the precision against the native run. The same conservative BF16 memory admission checks apply in both modes.

**What changed on the B70**

1. **Precision selection.** Trials kept selected layers or initial denoiser evaluations in BF16. On the 384 × 384 lighthouse with DPM++ SDE GPU, two initial BF16 evaluations raised SSIM against the previous native BF16 output from 0.611 to 0.854. On a portrait, that policy took 9.66 s versus 8.69 s with all large projections in INT8 in the same experiment. Speed uses INT8 in all 34 blocks and all evaluations. Quality retains BF16 throughout those projections.
2. **Feed-forward network (FFN).** Each block expands a token from 4,608 to 12,288 channels, gates the result and projects it back. A fused kernel computes gate, up and SwiGLU from the same input tiles. A second H256 rotation and per-token quantization supplies the down projection. QKV, attention output and FFN down reuse the [Qwen4 W8A8 prefill kernel](../kernels/qwen4_i8_tiers.cl). Increasing the down projection tile from 128 to 256 rows at 4,096 positions saved about 11% of that kernel's time at 4,125 and 5,149 positions.
3. **Attention.** Quality shares key and value tiles in local memory starting at 768 positions. Speed switches at 598 and uses a faster exponential in the online softmax. On the two long shapes this saved about 17% of attention time. Set `XE_IMAGEGEN_NO_FAST_ATTN=1` for the regular softmax in Speed.
4. **Residual and normalization.** Speed combines post-normalization, the residual, the next input normalization and the H256 quantizer. On 4,125 rows the combined stage took 0.465 ms versus 0.614 ms separately. Set `XE_IMAGEGEN_NO_QUANT_FUSION=1` to separate the quantizer. A trial that included the output projection itself took 8.25 ms versus 1.69 ms in the BF16 control, so that projection remains separate.
5. **Startup.** Speed repacks on the GPU by default. For local cache experiments, point `XE_IMAGEGEN_PACKED_CACHE` at a private directory (0700) outside the repository. Treat these 170 files as model weights. The loader still verifies the source files, binds each panel to its checkpoint and layout, checks its digest and records hits and misses on the first row. The cache occupied 8.07 GiB. Populating it took 8.92 s in the DiT load stage. Two full hits took 2.05 and 3.03 s versus a median of 1.13 s across three runs without it. Use a multi-image session to amortize startup.

**Shared optimizations**

The gate has already been rounded to BF16 when SwiGLU applies SiLU. A single GPU kernel evaluates the same expression for every possible 16-bit input once, using the same rounding and division settings. Each fused gate/up projection reads the result using the gate bits as an index. The table costs 128 KiB for the session. A GPU test checks every finite BF16 encoding against the original SwiGLU operation with a unit up projection. No extra host transfer is needed.

At 4,125 and 5,149 positions, the Speed gate/up kernel with cooperative scale loads, vector conversion and table lookup saved 13.2% and 13.4% respectively. The Quality kernel with narrower panels and table lookup saved 5.7% and 5.9%. Quality also uses a 256 × 256 BF16 tile and prefetches weight panels in attention output and FFN down for at least 4,096 positions. This saved 2.2–4.6% on those projections in isolation. These are individual kernel timings. The table below measures complete renders.

**Measurements on one Arc Pro B70 at 180 W**

One warm-up and three interleaved repetitions of each case per mode. The table shows medians through PNG for 1024 × 1024, Euler, 12 steps, CFG 1, `ideogram4`. ComfyUI entries come from the earlier saved reference. The earlier W8A8 prototype quantized QKV and FFN gate/up only. Speed also used the split-BF16 XMX text encoder on the structured poster. The other three prompts used the tiled FP32 encoder in both modes.

| Scene | Quality (s) | Earlier prototype (s) | Speed (s) | ComfyUI (s) | Time saved vs. Quality | Throughput gain vs. Quality | SSIM vs. ComfyUI, Quality / Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Portrait | 12.29 | 9.79 | 8.03 | 22.48 | 34.7% | 53.0% | 0.98216 / 0.98381 |
| Structured poster | 14.03 | 11.38 | 9.00 | 24.22 | 35.8% | 55.9% | 0.97390 / 0.92672 |
| Reference edit | 15.37 | 12.35 | 10.33 | 26.29 | 32.8% | 48.7% | 0.99856 / 0.99840 |
| Snapback edit | 15.30 | 12.28 | 10.22 | 25.89 | 33.2% | 49.7% | 0.99996 / 0.99996 |

For a fixed workload, the time saving is `1 − Speed time / Quality time`. The throughput gain is `Quality time / Speed time − 1`. Against the earlier prototype, Speed increased throughput by 19.5–26.4%. The highest tracked device allocation in the warm suite fell from 24.87 GiB to 16.89 GiB. Each native mode produced the same RGB hash in all three trials of each case.

| Fixed-grid suite | Cases | Quality (s) | Speed (s) | ComfyUI (s) | Speed faster than Quality | Median SSIM vs. ComfyUI, Quality / Speed |
|---|---:|---:|---:|---:|---:|---:|
| Prompts and edits | 15 | 141.22 | 94.89 | 287.64 | 15/15 | 0.98895 / 0.98208 |
| Schedulers and structure | 13 | 37.67 | 25.10 | 127.36 | 13/13 | 0.97867 / 0.97192 |
| Advanced inputs | 9 | 22.64 | 15.54 | 78.45 | 9/9 | 0.99370 / 0.98892 |
| Samplers | 45 | 80.71 | 50.45 | 434.46 | 45/45 | 0.95304 / 0.92885 |

Each suite total includes model loading on the first row. These are single runs per case with the same initial noise, solver evaluation grids and denoiser call counts. DPM adaptive is separate. Quality matched the previous native BF16 RGB hashes in all 82 cases. Speed beat the recorded ComfyUI time in 82 of 82, with 0 exact RGB matches to Quality. SSIM against ComfyUI on the lighthouse print with `dpmpp_sde_gpu` at seed 1965 fell from 0.96924 to 0.61478. Inspect text, object placement and stochastic sampler outputs before choosing a final image.

Compared with the immediately preceding build, the shared optimizations saved 2.9–4.7% in Quality and 1.8–3.1% in Speed on the four warm medians. All 218 native renders in the new build matched their respective pre-optimization RGB digests, including the independent adaptive jobs and the reduced-step previews. The extra table increased tracked peak memory by 128 KiB.

**Optional previews**

The same four scenes were also timed in Speed with `--steps 8` or `--steps 6`. These settings change the sampling grid. The time ratios against Quality at 12 steps were 2.16–2.20× and 2.77–2.82× respectively. They are separate from the 12-step performance comparison.

| Scene | Speed 8 (s) | Speed 6 (s) | SSIM vs. Quality 12 at 8 / 6 steps |
|---|---:|---:|---:|
| Portrait | 5.65 | 4.43 | 0.80582 / 0.75727 |
| Structured poster | 6.37 | 5.00 | 0.75744 / 0.78127 |
| Reference edit | 7.12 | 5.51 | 0.99783 / 0.99741 |
| Snapback edit | 7.06 | 5.44 | 0.99989 / 0.99984 |

#### XMX fusion and input reuse

On BMG-G31 the image path borrows four techniques from the text kernels. The model files, prompt processing, sampler and numerical precision stay the same. The table lists the original text kernels and how XE Imagen uses their techniques.

| Text kernel | Adaptation for images |
|---|---|
| [Qwen4 BF16 XMX v2](../kernels/qwen4_ops.cl) | The DiT keeps the 32-channel BF16 weight layout. The text encoder visits all token rows in a 256-channel panel and moves tail handling out of the inner loop. Its default INT8 projections retain FP32 FMA and reduction order. |
| Qwen4 fused gate and up (`qwen4_moe_kernels.cl`) | Each subgroup computes 64 rows and 16 channels from both dense matrices. It rounds both projections and SiLU at the original BF16 boundaries. Only the SwiGLU product reaches the QKV workspace. The down projection can then reuse the normalized input buffer. |
| Qwen3 residual RMSNorm (`qwen3_gdn.cl`) | The post-norm, gated residual update and next pre-norm share the rounded residual in registers. The final block ends at the residual. Each new prediction starts with an independent pre-norm. |
| Xe2 256-wide attention (`xe2_ops.cl`) | Read and rotate adjacent Q/K heads in blocks. For at least 4,096 positions, issue aligned workgroup-local reads and prefetch K and V two tiles ahead. Each query still attends to the entire sequence. The attention scores and online softmax retain their arithmetic order. |

At 4,125 joint positions the two intermediate projection matrices would each hold 4,125 × 12,288 BF16 values. Removing their separate stores and reads avoids about 405.5 MB of logical memory traffic per block. Actual DRAM traffic depends on cache hits. With 34 blocks and 12 model evaluations the block loop issues 3,276 launches, down from 6,936. This count excludes the rest of the pipeline. A timestamp trace of the original standalone block showed only 0.006 ms of idle gaps in 24.469 ms, so launch count alone explains little of the improvement.

For independent controls, set one of `XE_IMAGEGEN_NO_ENC_PANEL=1`, `XE_IMAGEGEN_NO_FUSED_FFN=1`, `XE_IMAGEGEN_NO_FUSED_NORM=1` or `XE_IMAGEGEN_NO_BLOCK_ROPE=1` and start a fresh process. The JSON fields `encoder_panels`, `fused_ffn`, `fused_norm` and `block_rope` describe the selected paths. A reused caption skips encoder computation. The existing `XE_IMAGEGEN_NO_SLM=1` selects the direct attention kernel. Use the previous revision for a complete packed-build comparison. G21 retains the earlier dispatch and has only been checked by offline compilation for this experiment.

#### Optional INT8 QKV

To use the [Qwen4 W8A8 prefill kernel](../kernels/qwen4_i8_tiers.cl) in the 34 diffusion blocks, build the additional module and enable the switch for one `generate` process. The optional GPU test compares rotation, packing and scaled integer products with an independent CPU calculation. Run it on an idle device.

```bash
ONLY_STEMS=qwen4_i8_tiers ./kernels/build_all.sh
cmake --build build --target test_imagegen_layout_gpu -j4
build/test_imagegen_layout_gpu kernels --qkv-w8a8
XE_IMAGEGEN_QKV_INT8=1 build/xe-imagen generate "$M" kernels "$R/qkv" --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114
```

Without an explicit mode, the legacy environment variable selects a QKV-only experiment. By default (unset or `0`), ConvRot QKV weights are expanded once into packed BF16. With `1`, the loader repacks the original signed bytes into VNNI order and retains the output scales. Each layer applies the 256-element Hadamard transform to its input, quantizes each token row, computes integer dot products on XMX and rescales to BF16. Other projections, fixed-input fixtures and text serving remain unchanged. Reports identify this mode by `precision=int8_convrot_qkv_w8a8_other_bf16` and `qkv_int8=true`.

On 4,125 captured input rows, the first QKV projection took 3.18 ms including 0.29 ms of input conversion, down from 5.52 ms with packed BF16. Relative L2 error against BF16 was 0.00664. The peak device allocation counter in the warm suite fell by 1.98 GiB. The planner still checks the full BF16 budget. This experiment makes no claim about larger resolutions.

The following medians use the same B70, warm-up, 12-step 1024 × 1024 workload and saved ComfyUI reference as the fused measurements below. Each mode reproduced its own RGB hashes across three timed renders per scene. Switching precision changes the pixels. Inspect fine text, faces and edit boundaries alongside SSIM.

| Case | Fused (s) | INT8 QKV (s) | ComfyUI (s) | Time saved vs. fused | Time saved vs. ComfyUI | INT8 QKV SSIM vs. ComfyUI |
|---|---:|---:|---:|---:|---:|---:|
| Portrait | 12.81 | 11.80 | 22.48 | 7.9% | 47.5% | 0.98256 |
| Structured poster | 14.42 | 13.32 | 24.22 | 7.7% | 45.0% | 0.97239 |
| Reference edit | 16.05 | 14.74 | 26.29 | 8.2% | 43.9% | 0.99850 |
| Snapback edit | 15.91 | 14.72 | 25.89 | 7.5% | 43.2% | 0.99995 |

Across the 82 fixed-grid cases below, INT8 QKV reduced time by 42.9–83.5% relative to the recorded ComfyUI runs. All 82 beat the fused BF16 time in this single pass. None of their RGB hashes matched BF16. For the 15 mixed prompts and edits, totals were 137.27 s with INT8 QKV, 148.98 s with fused BF16 and 287.64 s with ComfyUI. Median SSIM against ComfyUI decreased from 0.98895 to 0.98107. In the 45 sampler cases it decreased from 0.95304 to 0.94187. The largest drop came from the 384 × 384 lighthouse print with `dpmpp_sde_gpu` at seed 1965. SSIM fell from 0.96924 to 0.65442 as the clouds and waves changed. This measures agreement with a specific render. It does not establish a general quality ranking. Keep the default for regression comparisons.

#### Fused build measurements

Intel Arc Pro B70 at 180 W, INT8 ConvRot, 1024 × 1024, batch 1, CFG 1, 12 Euler steps on the Ideogram schedule. Each entry is a median of three timed runs after one warm-up. Times include PNG output and exclude startup, verification and prompt expansion. Both native builds use the same recorded ComfyUI runs.

| Case | Packed (s) | Fused (s) | ComfyUI (s) | Time saved vs. packed | Time saved vs. ComfyUI | Median SSIM vs. ComfyUI |
|---|---:|---:|---:|---:|---:|---:|
| Portrait | 14.18 | 12.81 | 22.48 | 9.6% | 43.0% | 0.98216 |
| Structured poster | 17.31 | 14.42 | 24.22 | 16.6% | 40.4% | 0.97390 |
| Reference edit | 17.41 | 16.05 | 26.29 | 7.8% | 38.9% | 0.99856 |
| Snapback edit | 17.22 | 15.91 | 25.89 | 7.6% | 38.5% | 0.99996 |

All 12 timed renders retained the previous native RGB hashes. ComfyUI produces different pixels. The poster has 386 text tokens. Its median encoder time fell from 2.33 s to 0.74 s, while denoising fell from 14.32 s to 13.00 s. The edits process additional reference positions in every dense block and attention pass. Snapback restores small changes after decoding.

On the four matched-grid suites, the fused build reproduced all 82 packed RGB hashes, token sequences, noise digests, evaluation grids, peak allocation counters and transfer counts. It saved at least 40% against ComfyUI on 79 of 82 cases. Each case ran once per version and the first case includes model loading. The 45 sampler cases share a scene. DPM Adaptive uses a different evaluation grid and is excluded.

| Suite | Images | Packed (s) | Fused (s) | ComfyUI (s) | Time saved vs. ComfyUI |
|---|---:|---:|---:|---:|---:|
| Prompts and edits | 15 | 162.30 | 148.98 | 287.64 | 48.2% |
| Schedulers | 13 | 44.88 | 39.13 | 127.36 | 69.3% |
| Advanced inputs | 9 | 25.37 | 23.36 | 78.45 | 70.2% |
| Samplers | 45 | 89.37 | 83.79 | 434.46 | 80.7% |

#### Packed weight comparison

The checkpoint stays in the published INT8 ConvRot format. On BMG-G31 the loader reconstructs the same BF16 values and writes them once in `[N/32, K/16, 2, 8, 16, 2]` order. Each subgroup reads adjacent pairs of BF16 weights directly from a 32-channel panel. This removes transposing reads from all five projection matrices in each diffusion block. The encoder, VAE and prompt rewriter retain their separate layouts. The device holds one expanded copy. No files are repacked on disk.

For 4,096 or more joint positions the G31 attention kernel shares two banks of keys and values across 16 subgroups in 32 KiB of workgroup memory. Inactive query lanes still participate in the barriers. Small requests and BMG-G21 use the previous attention path. Softmax, the BF16 matrix product sequence and the FP32 reductions keep their original order.

After SHA-256 verification, the image loader checks whether each large transfer is already in the file cache. A buffered read copies a resident range into the same pinned staging banks used by direct I/O. Cold ranges and unsupported probes follow the existing path. Keep checkpoint files immutable throughout a run. As before, preflight verifies a file at read time and does not lock it against later changes. The text service does not enable this cache path.

For a control run set `XE_IMAGEGEN_ROW_MAJOR=1`, `XE_IMAGEGEN_NO_SLM=1` or `XE_IMAGEGEN_DIRECT_UPLOAD=1` independently. Unset the variables to restore defaults. Each result records `packed_dit`, `shared_attention` for the final denoiser call and `cached_upload_bytes` staged from resident pages. To verify the kernels independently on a free Xe2 device, use the same build and kernel directory as above.

```bash
cmake --build build --target test_imagegen_layout_gpu -j4
build/test_imagegen_layout_gpu kernels
```

The test needs no model files. It compares H256 conversion, matrix products, Q/K rotation, attention, fused SwiGLU, both normalization outputs and text projections against their controls, including partial tiles and two random seeds. For image-level validation, run the `warm` workload above and compare its RGB hashes with the same jobs from the earlier build.

Intel Arc Pro B70, 180 W, INT8 ConvRot, 1024 × 1024, batch 1, Euler, Ideogram scheduler, 12 steps, CFG 1. The table shows medians in seconds for three runs per case in the same order after a warm-up. Both native builds use the same saved ComfyUI reference runs. Times cover processing through PNG output and exclude process startup, preflight and Magic Prompt.

| Case | Previous native | Packed native | ComfyUI | Time saved vs. ComfyUI | Median SSIM vs. ComfyUI |
|---|---:|---:|---:|---:|---:|
| Portrait | 18.04 | 14.18 | 22.48 | 36.9% | 0.98216 |
| Structured poster | 21.56 | 17.31 | 24.22 | 28.6% | 0.97390 |
| Reference edit | 22.55 | 17.41 | 26.29 | 33.8% | 0.99856 |
| Snapback edit | 22.27 | 17.22 | 25.89 | 33.5% | 0.99996 |

All 12 timed images matched their previous native RGB hashes. The native and ComfyUI images differ.

For the four matched-grid suites, the packed build reproduced all 82 previous native RGB hashes, evaluation grids, peak allocation counters and transfer counts. Each case was measured once per version against the saved ComfyUI results. The range was 29.5% to 80.6% less time than ComfyUI. The 45 sampler cases reuse one small scene. Use the mixed suite for a broader estimate.

| Suite | Images | Previous native (s) | Packed native (s) | ComfyUI (s) | Time saved vs. ComfyUI |
|---|---:|---:|---:|---:|---:|
| Prompts and edits | 15 | 211.29 | 162.30 | 287.64 | 43.6% |
| Schedulers and layout | 13 | 61.06 | 44.88 | 127.36 | 64.8% |
| Advanced inputs | 9 | 35.94 | 25.37 | 78.45 | 67.7% |
| Sampler sweep | 45 | 118.04 | 89.37 | 434.46 | 79.4% |

To isolate upload time, launch a fresh process for each trial, after the checkpoint pages are warm. Use the packed build for both paths. Run direct, cached, cached, direct, direct, cached in that order. Reproduce the input with this command using a new output directory each time.

```bash
build/xe-imagen generate "$M" kernels "$R/upload-1" --prompt Sunflower --width 256 --height 256 --steps 2 --seed 187
```

Prefix the direct trials with `XE_IMAGEGEN_DIRECT_UPLOAD=1`. Median DiT loading went from 2.713 to 0.720 s and text encoding including loading went from 2.217 to 0.596 s. Median session time including preflight went from 10.31 to 6.47 s. All six RGB hashes matched. These results depend on file cache residency. They do not predict cold storage latency.

The measurements below describe the earlier implementations.

#### Timing the optimized kernels

The live runner evaluates each time-dependent scale and gate once per step, block and channel. Recorded fixtures still accept raw modulators. Both paths use the same BF16 rounding points. The denoiser uses 128 × 512 XMX workgroup tiles and 16 attention subgroups. The online softmax skips rescaling only when a subgroup vote confirms that all eight maxima stayed fixed. The previous scaling factor in that case was exactly one. The feed-forward output reuses the expired up-projection buffer. The PNG writer uses Paeth and run-length compression. It trades a small increase in file size for faster lossless output.

To recheck numerical consistency, compare `rgb_sha256` for every job with the corresponding earlier native row. PNG file hashes can differ with compression settings. Use a separate output directory for each run. Include fresh calls to both engines for repeatability tests. Keep the four warm cases in identical order to preserve conditioning reuse. Report medians and ranges for each case separately. An exact pixel count complements SSIM, especially for masked edits and small lettering.

#### Optimized fixed-grid results

On the same B70 at 180 W, the default tiled encoder and the updated denoiser retained every earlier native RGB digest across 82 rows and 32 prompts. The comparison reused the original ComfyUI outputs and graph timings. The same pinned inputs, rendered tokens, seeds, initial noise and evaluation schedules were checked. Each case is timed once per version. Distinct from this comparison, the warm repeat experiment runs both engines again.

| Workload | Rows | Original native (s) | Optimized native (s) | ComfyUI (s) | Time saved vs ComfyUI | Median SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Prompts and edits | 15 | 241.54 | 211.29 | 287.64 | 26.5% | 0.989 |
| Schedulers and typography | 13 | 70.91 | 61.06 | 127.36 | 52.1% | 0.979 |
| 384 × 384 sampler sweep | 45 | 125.48 | 118.04 | 434.46 | 72.8% | 0.953 |
| Advanced controls | 9 | 39.61 | 35.94 | 78.45 | 54.2% | 0.994 |

All 82 native rows were faster by 12.3% to 75.4% on the graph-through-PNG timer. None matched every ComfyUI pixel. More than half the rows use the same short prompt at 384 × 384. For the varied 15-row set, native preflight took another 4.75 s, Level Zero setup 0.023 s, and the total session 216.21 s. Individual launches pay the file checks again. These measurements do not guarantee lower latency under other settings or when starting a fresh process for each image.

Per-call cost changes with geometry. In warm Euler cases, the small watch uses 598 text and image positions. The 1024-square cover has 4,125 and the reference edit 5,149, counting the omitted assistant suffix. Self-attention work grows quadratically with that length. The fixed work of model dispatch and weight conversion matters more at small sizes. The reference reports no direct INT8 compute on this setup. The benchmark includes per-node synchronization on the reference side. It does not isolate a causal percentage for any one source of overhead.

The 386-token layout went from 27.01 to 21.71 s versus 24.74 s for the original reference. Text encoding fell from 5.31 to 2.35 s. A separate split-BF16 XMX experiment on an intermediate denoiser took 0.30 s to encode it, changing RGB values. On the 13 scheduler and layout cases that experiment had median SSIM 0.991 versus 0.979 for tiled. The herons fell from 0.962 to 0.934. The exact FP32 sum order remains the default. The lossless PNG path took about 34 ms versus 303 ms for the previous writer on five 1024-square images with 5.4% more bytes in total.

#### Fresh repetitions with warm models

Both engines ran the same `warm.json` workload. The table excludes the first cold cover and gives the median and range of three runs of each 1024-square case with 12 Euler steps, CFG 1 and the model-specific scheduler. The final two columns give median SSIM for corresponding cross-engine pairs and for the three possible pairs of ComfyUI repetitions per case.

| Case | Native seconds | ComfyUI seconds | Time saved | Native vs ComfyUI | ComfyUI vs itself |
|---|---:|---:|---:|---:|---:|
| Portrait | 18.04 [18.02–18.05] | 22.48 [22.37–22.50] | 19.7% | 0.98216 | 0.97910 |
| Structured poster | 21.56 [21.55–21.56] | 24.22 [24.19–24.36] | 11.0% | 0.97390 | 0.95881 |
| Reference edit | 22.55 [22.53–22.81] | 26.29 [26.28–26.66] | 14.2% | 0.99856 | 0.99916 |
| Edit with Snapback | 22.27 [22.26–22.27] | 25.89 [25.89–26.11] | 14.0% | 0.99996 | 0.99997 |

All three native outputs were byte-identical in RGB for each case. ComfyUI produced three distinct RGB digests per case despite matching seeds, initial noise and evaluation schedules. These are measurements of one pinned setup. They do not identify the cause of the variation. The reference image was freshly encoded for the first native edit. The remaining edits reused its VAE latent after an exact check of the input pixels. Both engines could reuse caption conditioning for the Snapback case.

#### Original mixed workload observations

On the B70 at 180 W the original paired mixed run used the same three INT8 ConvRot release components. The native session retained the INT8 text blocks and the BF16-expanded DiT when memory allowed. One timing per case follows. The median of individual speed ratios was 1.083×.

| Case | ComfyUI (s) | Native (s) |
|---|---:|---:|
| Cold models, ORBIT 42 | 26.54 | 24.82 |
| Warm models, new seed | 20.96 | 19.34 |
| New portrait caption | 22.20 | 20.88 |
| Reference edit | 26.42 | 26.38 |
| Reference edit with Snapback | 25.91 | 25.74 |
| **Total for all 15 rows** | **287.64** | **241.54** |

The 16.0% shorter total is specific to this mix of resolutions and solvers. Both edit timings are effectively ties. The native preflight took 10.27 s plus 0.024 s for device setup. Native peak allocation was 24.76 GiB and ComfyUI reported 19.58 GiB allocated. A second native run streaming the encoder used 18.29 GiB and 265.03 s, with identical RGB bytes for every row. The timings predate independent reuse of caption and time projections.

Median SSIM was 0.989 and median pixel MAE 1.09. The lowest SSIM was 0.827 for a Japanese teahouse with a German prompt. Both signs read お茶, with differences in roof and lantern detail. The plain concert-poster prompt produced a duplicated NACHTZUG heading in the native run. Both backends rendered BERLIN 22:15. Both changed the orange circle to green. The native edit preserved 97.08% of complete source RGB pixels with Snapback, compared with about 0.017% before it. This preservation measure alone would also reward an edit that did nothing, so inspect the target region.

#### Scheduler and layout observations

The 13 extra pairs took 127.36 s in ComfyUI and 70.91 s natively. Twelve of the native cases were faster, with a large share of the difference from the smaller 384 × 384 images. Median SSIM was 0.979 and median MAE was 2.24. At 1024 × 1024, the 386-token structured poster took 27.01 s natively versus 24.74 s in ComfyUI. Both posters displayed NACHTZUG and BERLIN 22:15 once each. The separate ticket also showed NACHTZUG correctly. Both engines produced multiple bicycles in the SGM case. The Karras pocket watch and exponential cat at 384 × 384 and eight Euler steps were unusable in both engines, despite SSIM values above 0.99. Keep them in the comparison. Start with `ideogram4` for general use.

#### Sampler observations

The 45-row fixed-grid sweep took 434.46 s in the reference and 125.48 s natively (3.46×). The small 384 × 384 images, eight intervals and 44 consecutive caption cache hits make this a distinct workload. Extrapolating the ratio to a single 1024 × 1024 request would overstate the improvement. The final native preflight took 4.83 s with the encoder and DiT file hashes verified concurrently. The sweep had median SSIM 0.953 and median MAE 5.46. Euler and Heun both exceeded 0.99 SSIM. On SA Solver PECE the boat moved, and on exponential Heun SDE the wave and sky details changed substantially (SSIM 0.750). DPM++ 2S ancestral CFG++ did not render a recognizable lighthouse in either implementation. DEIS, LMS and IPNDM-V also gave visibly degraded results at this setting.

The first sweep exposed a unit-guidance difference in `cfgpp_ud10_ab`. The pinned history solver allows the reference to skip the negative forward call and uses the positive prediction for the missing branch. After the correction, the native run used eight calls instead of 16 and SSIM rose from 0.771 to 0.990. The other 44 native RGB digests stayed identical across the two sweeps. Use [the separate adaptive job](../tools/imagegen/adaptive.json) to check DPM adaptive. Compare its initial grid, token IDs and noise digest, then inspect the resulting call counts and PNGs independently. The fixed-grid comparator deliberately refuses diverging evaluation grids. On the separate 256 × 256 teacup test both solvers made 30 calls. The initial conditions matched. Intermediate sigmas differed, with 0.998 final RGB SSIM. A cold graph took 10.49 s natively and 27.31 s in the reference.

#### Advanced inputs

The additional nine pairs took 78.45 s in ComfyUI and 39.61 s natively, at median SSIM 0.994. The first generated a non-square 528 × 400 image with seed 18446744073709551615. The two-reference input retained both distinct books (SSIM 0.994). The DDIM test used the red channel of the original cover for both latent masking and the Snapback exception region with shade matching disabled (8.19 s reference, 8.05 s native, SSIM 0.999). Two consecutive invocations of DPM++ 2M SDE GPU reproduced RGB bytes within each implementation. With the Ideogram scheduler and matching seeds, the previously failed pocket watch and cat were recognizable in both outputs. These were nine individual observations, including a deliberate repeat.

#### Prompt expansion and editing

The first hardware test of Magic Prompt repeated a phrase until the token limit. The language model now uses 64 rotary frequency pairs per head in both Qwen paths, with the three visual coordinates interleaved as in Qwen3-VL. A greedy native rerun at 1024 × 1024 produced two 361-token passes in 37.87 s including verification and load. The expanded cover included the unrequested subtitle A NOVEL. The one-image edit produced 248 tokens in 22.76 s and successfully changed the orange circle to green. These times cover expansion only. The reference node measured 435.80 s and 161.91 s for the same two requests after a 440 s external timeout cut the first attempt short during generation. These reference times exclude process and model setup. The node also added A NOVEL and generated a different caption (355 text tokens versus 362). Direct structured prompts are preferable for fixed lettering. Test the final image even if the intermediate caption parsed successfully.

### Fixed regression inputs and capture

The historical reference used an unmodified [ComfyUI checkout at 35415aed](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd). Supply an existing input pack and capture to run these optional diagnostics.

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0
build/xe-imagen block "$R/capture/block0.safetensors" kernels 10
build/xe-imagen validate "$M" "$R/inputs" kernels "$R/check" "$R/capture"
```

The CPU input pack is model-free. The capture contains restricted model-derived arrays. It records text features, first-block weights, positions, rotary tables, all timestep modulations, noise, velocities, intermediate latents, decoder input, pre-clamp RGB and PNG. Keep capture overhead out of timing runs.

The block command warms up once, synchronizes each sample and writes JSON on the final line. It requires relative L2 ≤ 0.02 and cosine ≥ 0.9998. Append `--replay` for a recorded list. The standalone `denoise MANIFEST CAPTURE_DIR KERNEL_DIR NEW_DIR` diagnostic imports projected text, rotary values and modulations. Those partial runs do not establish end-to-end performance.

The `validate` command runs the native path and compares against the capture. It also decodes the frozen reference latent separately into `decoder-only.png`. Regression limits for this fixture are relative L2 below 0.01 for the tapped encoder tensor and sampled dequantized rows, 0.02 for caption and timestep projections, 0.25 for final latent and 0.05 for the isolated pre-clamp decoder. The final latent limit is a coarse local guard calibrated during bring-up. Inspect lettering and objects separately.

### Historical fixed-input runs

With the original input pack, run the two commands sequentially under the same power profile.

```bash
build/xe-imagen render "$M" "$R/inputs" kernels "$R/one"
build/xe-imagen bench "$M" "$R/inputs" kernels "$R/native"
```

Both benches use orange 42, orange 43, green 43, green 44 and orange 44 in order. Only the immediately preceding caption qualifies for conditioning reuse. Retaining ComfyUI model handles lets its memory manager choose residency. Without `--keep-models` the reference frees the encoder after each caption and unloads all models on a caption change. That staged mode is useful on smaller hosts and has a substantially different cost.

The reports include individual wall times through PNG and device placements. Cold means no live model handles. Both timers exclude interpreter or device startup, the preflight hashes and OS cache purges. Native input preparation is outside timing. ComfyUI tokenizes when the caption changes and builds noise in the sampler. This is a fixed-input comparison. The free-prompt comparison above includes native tokenization and noise generation.

## Fixed-input execution and memory

- The text-only encoder streams Qwen3-VL matrices through shared scratch. It rotates FP32 activations against H256 INT8 codes and saves 13 unnormalized hidden states in token, hidden, tap order. It reads no vision tower or LM head.
- The caption projection, sinusoidal timestep MLP and all modulation vectors run once on a caption change. The 170 large block matrices are expanded to BF16 at load time. The 34 blocks then stay resident for 12 steps. Noncausal 256-wide attention uses online softmax and XMX. QKV storage doubles as the SwiGLU workspace.
- The decoder uses BF16 convolutions, full-frame GroupNorm statistics, bounded convolution tiles and query batches for the 128² attention. The CPU handles latent layout and inverse normalization, clamps RGB and writes a lossless PNG.
- The runner counts explicit Level Zero transfers. A warm seed must upload exactly 3 MiB, comprising FP32 initial latent and BF16 decoder input. Any host upload in the 12-step loop fails the run. The native peak counts requested device allocation bytes, excluding driver overhead. PyTorch reports its own allocator's allocated and reserved peaks.

## Historical fixed-input measurements

One Arc Pro B70, 180 W profile, driver 1.17.39758, ocloc 26.35.39758. The first paired run used the same INT8 ConvRot storage on both sides. ComfyUI reported FP32 encoder activations, BF16 DiT and decoder outputs, and PyTorch attention on XPU. It reported no INT8 compute support. These results do not compare against an original BF16 checkpoint.

| Through PNG | Cases | ComfyUI, median [range] in seconds | Native, median [range] in seconds | Median reduction |
|---|---:|---:|---:|---:|
| Cold models | 1 | 26.44 | 22.34 | 15.5% |
| Same caption, new seed | 2 | 21.20 [21.02–21.38] | 19.25 [19.09–19.42] | 9.2% |
| Changed caption | 2 | 21.80 [21.72–21.87] | 20.92 [20.71–21.13] | 4.0% |

The cold native case took another 8.85 s for preflight and 0.028 s for Level Zero setup. Native peak allocations were 18.08 GiB. ComfyUI peaked at 19.58 GiB allocated. A staged ComfyUI run took 40.40 s cold and 39.02 s on a caption change, showing how much cache policy can affect this measurement.

All five pairs showed the requested title and circle color. Differences in font weight, edges and texture remain. RGB8 mean absolute error ranged from 0.19 to 1.06 levels and PSNR from 29.57 to 54.18 dB. The native decoder alone scored 56.09 dB on the captured latent. The first block's relative L2 was 0.000581 and the complete native seed-42 latent's was 0.06296 against the instrumented capture. Different ComfyUI runs also gave different RGB hashes for the same graph. The small test set supports a local performance observation only.

### GPU-free regression checks

Build the native regression suites and test the HTTP API in a temporary directory with no external assets.

```bash
cmake -S . -B build -DXE_TESTS=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
```
