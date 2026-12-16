# FLUX.3 Image Klein

The experimental inference path targets the distilled INT8 ConvRot checkpoint on Intel Arc Pro B70. Follow the [quick start](QUICKSTART.md#optional-flux3-image-klein) to install the two additional files and the [manifest](../tools/imagegen/flux3-int8.json). Model files are separate downloads under the provider's terms.

See the [Speed kernel comparison](../benchmarks/STAGED-QK.md) for the latest results and [seven shared scenes](../benchmarks/SHOWCASE.md) for full prompts and matching Ideogram renders.

## Memory and schedule

The memory planner counts native INT8 codes and scales for Speed and expanded BF16 matrices for Quality. It includes the full diffusion context, padded text scratch and the largest VAE tile. Input images can exceed the requested output size, so edits reserve a full 2048-square VAE tile. The optional reference cache uses remaining headroom. The replay at 1152 × 768 peaked at 23,015,550,534 bytes in Quality and 17,745,976,902 bytes in Speed, saving 5,109,972,992 bytes in each profile. The CLI budget includes the manifest reserve in addition to those allocations.

The schedule uses a fixed shift of 1.93586 across resolutions, matching [ComfyUI's pinned model definition](https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy/supported_models.py#L849-L855).

## Generate

Select **Generate → Parameters → Model**. The first FLUX job defaults to Euler, 16 steps, Simple and CFG 1. Studio remembers sampler settings separately for each model while switching. Selecting a past job restores its saved model. Existing recipes default to Ideogram.

Use a descriptive plain caption. FLUX supports Euler and ER SDE with Simple or explicit descending sigmas ending in zero. Each side must be 256–4096 pixels in multiples of 16, with an aspect ratio of at most 6 to 1. The input limit is 2,000 rendered tokens including the conversation template. The model supports text-to-image, editing, multi-reference composition and layout tables. Adaptive transformer caching is specific to Ideogram.

The CLI resolves the sibling file named `flux3-int8.json` in the model directory. Use one model and precision per batch.

```sh
./build/xe-imagen generate "$M" @embedded output-flux --model flux3 --mode speed \
  --prompt 'A red lighthouse above dark basalt cliffs at sunrise' --seed 42
./build/xe-imagen bench-sampling "$M" @embedded 3 --model flux3 --mode speed \
  --prompt 'A red lighthouse above dark basalt cliffs at sunrise' --seed 42
```

`GET /v1/options` lists installed models. Use `"model":"flux3"` in the JSON body for `POST /v1/images`, or with `"mode":"speed"` or `"mode":"quality"` for `POST /v1/load` and `POST /v1/wake`. The default model is `ideogram`. The server verifies checkpoints on first use and keeps one active image model. Switching releases the previous model before allocating the next. GPU → Unload releases both the image and text weights.

## Editing and layouts

Select **FLUX.3 Image Klein → Edit**. Upload or choose up to ten pictures. A single input can guide a change to an existing image. For a new composition, specify the subject, background, style and lettering to take from each input. A reference supplies its own attention tokens, so adding pictures increases runtime even at a fixed output size.

- **Enhance** proposes a plain caption or editing instruction for review. XE Imagen uses its local Qwen3-VL-8B base model for this step. This is an alternative to the [dedicated BFL 9B upsampler](https://github.com/black-forest-labs/flux-3-image-klein#prompt-upsampling). The [model card](https://huggingface.co/black-forest-labs/flux-3-image-klein) recommends full scene captions. Direct prompts go to the renderer exactly as submitted.
- **Design layout** on a result uses local visual analysis or the saved layout. Adjust boxes as needed. **Edit from original** sends the original picture with source and target coordinates. **Remove from image on edit** requests deletion. Draw a new target box to add an object. Copy mode requests both the original and a second instance. Cutouts are previews. The model redraws the scene and may change unmarked pixels.
- In a draft with reference pictures, open **Layout**, choose a **Source** in the layout view and draw a box. Return to **Target layout** to move or resize it. **Keep inputs** keeps the pictures. **Generate from layout** starts a fresh image at denoise 1 without reference images, source boxes, masks or an initial latent.
- **Start from Picture 1** instead consumes the first picture as an initial latent. Remaining references are renumbered from zero. Partial denoise requires Simple and an initial latent. Masks use the shared noise-mask path. Pixel snapback works with matching dimensions.
- Studio scales oversized input copies for the HTTP upload budget. The original Gallery image keeps its full dimensions. Each uploaded PNG is limited to 4,194,304 pixels. The native reference stream accepts 40,960 tokens in total, equivalent to ten 1024 × 1024 images. Larger reference sets share that budget, with dimensions snapped to the 16-pixel grid. Specify output dimensions explicitly to separate them from input size.

### Reference cache

**Speed** automatically reuses features inside eligible edits. **Quality** recomputes all transformer blocks at every step. Choose the profile in Studio, pass `--mode speed` on the CLI or set `"mode": "speed"` in an HTTP or batch request. The old experimental `--reference-cache` flag and `reference_cache` request field have been removed.

```sh
./build/xe-imagen generate "$M" @embedded edited --model flux3 --mode speed \
  --width 1920 --height 1280 --reference input.png \
  --prompt 'Change the yellow coat to cobalt blue. Preserve the face and background.'
```

Speed uses the cache for reference edits with Euler, Simple, at least eight steps and no starting image. It preserves the reference grid after normal input limits, BF16 values, seed, sampler, schedule and step count. The cache is private to one render and is released before decoding or on cancellation. If it would exceed the device budget, or the padded caption is longer than the reference sequence, the full computation runs.

The default 16-step schedule supports an additional optimization for two references or a single reference with the same token count as the output.

- The first and last joint blocks cache rotated keys and BF16 values. At 4,096 keys or more, the cache stores the packed INT8 keys and per-head FP32 scales used for attention. Shorter sequences store BF16 keys. Both blocks still run on every step with all reference tokens.
- The 26 interior blocks produce a combined change to the image and caption, called a residual. Speed stores the last two residuals in BF16. On a hit, it estimates the new residual and adds it to the current output of the first joint block. With one available residual it uses that value directly. With two, it adds 80% of the observed change per step multiplied by the number of steps since the latest refresh. The estimate uses FP32 arithmetic and rounds the result to BF16.
- Single inputs refresh on steps 1, 2, 6, 11 and 16. Pairs refresh on steps 1, 2, 3, 5, 7, 10, 13 and 16. If only one residual fits, Speed falls back to the earlier schedule with six or nine full evaluations, respectively. Other eligible configurations reuse only reference keys and values across all 28 joint blocks.

The report counts steps with reused reference features in `reference_cache_hits`. The subset that also reused the interior blocks appears in `residual_cache_hits`. The number of estimates using two residuals appears in `residual_predictions`. Temporary storage is reported in `reference_cache_bytes`. For 9,600 image tokens, 9,600 reference tokens and 160 padded text tokens, this takes about 0.33 GiB, up from 0.28 GiB with one residual. Studio history shows the number of hits.

### Full-resolution Speed edits

The [15 December kernel tests](../benchmarks/SPEED-KERNELS.md) repeat all five edits with the new cache layout. The table below records the earlier 14 December comparison.

One fresh process per image on an Intel Arc Pro B70. Times include loading through PNG output. All runs used FLUX.3 Image Klein INT8 ConvRot, CFG 1, 16 Euler steps, Simple and identical input files, token IDs, seed noise and FP32 sigma values. Prior Speed (4c38ffe) used two separate subgroup votes in the sparse attention kernel. The new Speed kernel uses a shared maximum and checks borderline scores in the original comparison order. Each timing is one observation. Both SSIM columns compare against ComfyUI at full resolution using RGB, an 11 × 11 Gaussian window and σ = 1.5.

| Edit | Seed | Reference tokens | ComfyUI | Prior Speed | Speed | Prior SSIM | Speed SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cobalt coat | 952881 | 9600 | 77.10 s | 18.63 s | 18.05 s | 0.9647 | 0.9647 |
| Winter canal | 321096 | 9600 | 77.23 s | 18.69 s | 18.08 s | 0.9527 | 0.9527 |
| Green headband | 602912 | 9600 | 76.78 s | 18.45 s | 17.90 s | 0.9604 | 0.9604 |
| Radio on a beach | 116258 | 6496 | 63.21 s | 20.53 s | 19.91 s | 0.9670 | 0.9670 |
| Watercolor portrait | 93171 | 4800 | 55.83 s | 18.12 s | 17.64 s | 0.9634 | 0.9634 |

With one full-size reference (1280 × 1920 or 1920 × 1280), mean time fell from 18.59 to 18.01 s. With two smaller references (960–1024 px on the long edge), mean time fell from 19.33 to 18.77 s. Across all five edits, Speed took 3.0% less time. All decoded RGB hashes and device allocation peaks matched the prior build.

These five studies guided tuning. Each exceeded 0.95 SSIM in this benchmark. Individual renders can fall below this threshold. Local detail, color and subject appearance can change. Choose Quality for closer agreement.

Two additional edits with a single 960 px reference fell from 21.43 to 20.95 s at 0.9664 mean SSIM. Three text-only controls went from 18.93 to 18.90 s at 0.9795 mean SSIM. All five RGB hashes matched the prior build.

In the previous build, seven text-only cases (fashion, watercolor, radio, lantern workshop, violin maker, sketch and forest) averaged 18.94 s and 0.9784 SSIM at the same output sizes. They kept every attention tile. In a separate radio test, skipping weak tiles cut only 0.11 s and reduced SSIM from 0.9716 to 0.9456.

#### Five experiments on the winter canal

The following runs used the same reference file, prompt, seed 321096, 1920 × 1280 output, 16 Euler updates and Simple scheduler. The cold timings include a fresh load for each run. Each prototype changed a single part of the prior Speed build. Small timing differences can reflect normal run-to-run variation.

| Test | Time through PNG | RGB SSIM vs ComfyUI |
| --- | ---: | ---: |
| Prior Speed | 18.69 s | 0.9527 |
| 1. Sigma-based residual forecast, five refreshes | 18.34 s | 0.9574 |
| 1. Sigma-based forecast, four refreshes | 16.14 s | 0.9009 |
| 2. First image block drift budget | 18.45 s | 0.9478 |
| 3. Reuse 22.6% of image query groups at step 11 | 18.46 s | 0.9336 |
| 3. Reuse 67.5% at step 11 | 18.32 s | 0.9126 |
| 4. Shared attention peak with cutoff check | 18.08 s | 0.9527 |
| 5. Forecast attention outputs | 17.91 s | 0.9044 |
| 5. Forecast feed-forward outputs | 18.53 s | 0.6951 |
| 5. Alternate the two branches | 18.16 s | 0.8918 |

Only the shared attention peak was enabled. The sigma forecast used the ratio of successive noise intervals, damped by 0.6 and capped at 0.85. It changed the result without reducing the number of evaluations. The four-refresh trial used damping 0.35. The adaptive test accumulated the 90th percentile of relative changes in the first image block across 256 sampled positions, with a budget of 0.85. Spatial reuse ranked groups of 256 image queries per head by the change in sampled Q values from step 6. The branch forecasts extrapolated outputs from steps 2 and 6 at step 11, using a factor of 0.4 in the last 12 interior blocks. Those approximations did not meet the 0.95 threshold.

#### Earlier cache and precision experiments

The following timings predate the shared attention peak.

On the winter canal edit, fusing normalization with quantization alone left RGB pixels unchanged. Using INT8 queries and keys with BF16 values took 19.36 s at 0.9578 SSIM. Combining both changes with selective value updates took 18.91 s at 0.9527 SSIM. Packing during rotary embedding saved another memory pass without changing those pixels. These are separate runs and the savings are not additive.

Skipping half of the keys by distance alone took 15.86 s at 0.5987 SSIM. Predicting three low-drift blocks during a refresh took 20.89 s at 0.9122 SSIM. Neither shortcut is enabled. Keeping 16 Euler steps but varying the number of full evaluations gave the following results on the same edit.

| Full evaluations (one-based steps) | Time through PNG | RGB SSIM |
| --- | ---: | ---: |
| 1 | 9.48 s | 0.6011 |
| 1, 10 | 11.74 s | 0.7287 |
| 1, 9, 16 | 14.00 s | 0.8091 |
| 1, 2, 8, 16 | 16.44 s | 0.9013 |
| 1, 2, 6, 11, 16 (Speed) | 18.69 s | 0.9527 |

For kernel timings, run a short prefix of a 16-step job without changing its schedule. The first two evaluations refresh the single-image cache. The third is a hit.

```sh
XE_SERVE_TS_PROFILE=1 ./build/xe-imagen bench-sampling "$M" @embedded 3 \
  --jobs edit.json --mode speed
```

With the updated kernel, the first two steps of the coat edit took 2.38 and 2.42 s, followed by a 0.22 s hit. Packed attention accounted for 61.9% of active GPU time on the second step and 51.4% on the hit. These step timings exclude loading, reference encoding and decoding.

In a separate two-job batch excluding preflight, the coat edit took 17.82 s on the first job and 15.88 s on an identical repeat with resident weights, prompt conditioning and encoded reference. The previous build took 18.39 and 16.39 s respectively. The RGB hashes matched. Sampling alone took 14.41 s on the updated repeat.

### CLI and HTTP

Use the main manifest as `$M`. The two JSON entries below use the same normalized box coordinates as Studio, in top, left, bottom, right order on a 0–1000 grid. Source coordinates refer to the indexed input. Target coordinates refer to the output canvas.

```sh
./build/xe-imagen magic "$M" @embedded - caption --model flux3 --mode speed \
  --image coast.png --prompt 'Change the lighthouse to cobalt blue'
./build/xe-imagen generate "$M" @embedded blue --model flux3 --mode speed \
  --reference coast.png --prompt-file caption/caption.json --seed 42
./build/xe-imagen generate "$M" @embedded poster --model flux3 --mode speed \
  --reference coast.png --reference poster.png --structured layout.json
```

```json
{
  "width": 1024, "height": 1024,
  "high_level_description": "Place the lighthouse <obj_1> from <ref_image_0> on a poster in the style of <ref_image_1>. Put the title <obj_2> at the top.",
  "elements": [
    {"desc":"Lighthouse", "crop":[165,720,640,833], "reference_index":0, "bbox":[270,395,854,622]},
    {"type":"text", "text":"COAST 42", "desc":"Bold white lettering", "bbox":[52,60,220,940]}
  ]
}
```

With references, a region without `crop` creates a new object. A region with `crop` can set `remove: true` or `copy: true`. Matching source and target boxes request preservation. XE Imagen serializes these to the [FLUX layout table](https://docs.bfl.ai/flux_3/flux3_image_bounding_boxes). A plain prompt can also include a hand-written table.

Send `model: "flux3"`, `prompt` and optional ordered `reference_png` strings to `POST /v1/expand` to obtain a caption, or to `POST /v1/images` to render. For a layout, replace `prompt` with the `structured` object above. For masked generation, supply `init_png` and `noise_mask_png`. For a grayscale mask, set `mask_channel` to `red` so white selects the area to regenerate. The default uses alpha. The server reports `reference_rows`, `references_scaled`, `vae_cache_hits` and `vae_tiles`. The scaling flag covers native preprocessing after upload.

## Historical reference-edit comparison

These results predate automatic Speed caching. Each edit ran once on the B70 at 1024 × 1024 with 16 Euler steps, Simple and CFG 1. The source PNGs are the ComfyUI outputs from the text-to-image batch below, in the order listed in the [edit batch](../benchmarks/flux3-edits.json). Save those PNGs alongside the batch as `coast.png`, `orbit.png` and `rain.png`. For ComfyUI, insert ReferenceMultiLatent in keep-resolution mode before BasicGuider. Token IDs, seed noise hashes and FP32 sigma values matched. Timings include reference encoding, sampling, VAE decode and PNG saving. ComfyUI used a separate warm-up of the first case and reused its caption. Native times exclude the one-time model load (1.38 s Quality, 1.37 s Speed). These are single measurements.

| Edit | Seed | ComfyUI | Quality | Speed | Quality RGB SSIM | Speed RGB SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blue lighthouse | 42 | 27.54 s | 18.92 s | 14.58 s | 0.9984 | 0.9983 |
| Two-reference poster | 734 | 42.10 s | 32.00 s | 25.77 s | 0.9979 | 0.9976 |
| Cowboy hat | 12345 | 27.87 s | 18.90 s | 14.49 s | 0.9875 | 0.9871 |
| Mean | | 32.50 s | 23.27 s | 18.28 s | 0.9946 | 0.9943 |

SSIM compares decoded output pixels against ComfyUI. All three poster renders reproduced the requested lettering but omitted the lighthouse. Assess instruction following separately from numerical agreement.

### Full-resolution check

Before the INT8 attention change, a complete 4096 × 4096 Speed render of the lighthouse prompt at seed 42, 16 Euler steps and Simple took **497.03 s** through PNG, including 1.20 s for model setup. Sampling took 473.40 s. Peak tracked device allocations were 21.29 GiB. This is native sampling over 65,536 spatial positions. It does not upscale a smaller result.

The decoder uses nine overlapping 2048 × 2048 windows at this size. In an earlier pass, narrower tiles with a 128-pixel overlap left noticeable brightness bands in the sky. Increasing the overlap to 1024 pixels raised decode time from 9.87 s to 21.51 s. The largest channel difference between two 32-pixel-wide strips 160 pixels apart in the upper-right sky fell from 20.0 to 4.2 on the 0–255 scale. This is a local seam check on one image. The ComfyUI comparisons on this page are at 1024 × 1024.


## Implementation

- Qwen3-VL 4B reuses the native tokenizer and encoder kernels. Right padding extends the sequence to a multiple of 80. The encoder masks padding keys and assigns their rotary position to 1. The image transformer consumes all rows from eight hidden-state taps.
- The output image, references and text each use five early blocks, followed by 28 joint blocks. The reference branch runs only when pictures are attached. Each reference has its own negative index in the fourth rotary axis. The distilled flow map uses both the current and target times. The uncached path reuses the caption projection and reruns the text and active reference blocks at each evaluation. The final joint block only emits image outputs because the prediction head discards the other rows. A single-entry VAE cache compares the exact preprocessed input pixels.
- Each FLUX.3 attention workgroup uses 512 threads for up to 512 packed queries or 256 BF16 queries. Each subgroup processes two independent groups of eight queries in the packed path. It stages 64 keys and values per head in double-buffered local memory. Quality uses BF16. Speed switches to per-row, per-head INT8 queries and keys for sequences with at least 4096 keys. Values stay BF16. The reference cache uses the same precision as attention. The FFN workspace holds packed queries, keys and FP32 scales after SwiGLU finishes.
- In Speed edits, a packed attention tile skips the softmax and value update only if every score in the 8 × 16 tile is at least six below its query's running maximum. This bounds individual contributions but many small terms can add up. Text-only jobs keep all tiles.
- Quality expands the quantized transformer matrices to BF16. Speed fuses normalization, modulation, Hadamard rotation and quantization for the shared QKV and SwiGLU input. Adjacent joint blocks can also combine a residual update with input preparation for the next block. This path stops at a residual prediction. Reports count packed attention and fused input blocks in `int8_attention_blocks` and `fused_norm_blocks`. Both modes use the Flux.2 VAE. Euler keeps the FP32 latent on the GPU. ER SDE uses the host integrator.

## B70 comparison

One warm pass on 14 December 2026, before INT8 attention. All three paths ran the same ordered [batch](../benchmarks/flux3.json) at 1024 × 1024 with 16 Euler steps, Simple and CFG 1. The first entry warms the model and is excluded. Its repeated caption reuses prompt conditioning on every backend. Each subsequent prompt requires a new encoding. The token IDs, initial noise SHA-256 and FP32 sigma grids matched for every case.

| Prompt | Seed | ComfyUI | Quality | Speed | Quality SSIM | Speed SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lighthouse | 42 | 14.78 s | 8.32 s | 6.08 s | 0.9981 | 0.9975 |
| Orbit poster | 734 | 15.20 s | 8.41 s | 6.11 s | 0.9978 | 0.9973 |
| Rain portrait | 12345 | 15.20 s | 8.42 s | 6.13 s | 0.9946 | 0.9938 |
| Mean | | 15.06 s | 8.38 s | 6.11 s | 0.9968 | 0.9962 |

Time through PNG fell by **44.3%** in Quality and **59.4%** in Speed. In a separate lighthouse test at 15 ER SDE steps, Speed took 5.79 s versus 14.06 s with SSIM 0.9942. The sample is small. SSIM measures pixel similarity to the reference and cannot establish prompt adherence.

For reproduction, run the following commands in separate processes with exclusive access to the GPU.

```sh
./build/xe-imagen generate "$M" @embedded flux-quality --jobs benchmarks/flux3.json --mode quality
./build/xe-imagen generate "$M" @embedded flux-speed --jobs benchmarks/flux3.json --mode speed
```

Use the [ComfyUI graph](../benchmarks/flux3-comfy-api.json) at [the pinned revision](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd), replacing node 2 text and node 6 seed for each case. The reference ran ComfyUI nodes directly on XPU with BF16 compute and PyTorch attention. ComfyUI reported INT8 compute unavailable on this device. Retain the three loaders and last conditioning, rerun sampling through SaveImage, and synchronize XPU before starting and stopping the timer. Compare the RGB PNGs with the [SSIM utility](../benchmarks/ssim.cpp). See [measurements and flags](../benchmarks/flux3-b70.json). The optional integration test runs with `node tests/residency.mjs build/xe-imagen "$M" --flux3`.
