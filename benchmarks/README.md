# Intel Arc Pro B70 comparison

See [Anima Turbo on the B70](../docs/ANIMA.md#b70-validation) for the three-scene BF16 comparison, two ComfyUI reference runs and isolated VAE checks.

See the [shared Speed kernel comparison](SHARED-SPEED.md) for updated FLUX.3 and Ideogram timings.

See the [Speed kernel measurements](STAGED-QK.md) for text and reference edits, and [seven scenes in Ideogram and FLUX.3](SHOWCASE.md) for the full comparison with Quality. The original warm Ideogram batch follows.

## Ideogram 4.6 Dev · Warm batch

On 13 December 2026 we ran the same ordered batch on one Intel Arc Pro B70. The three configurations used the same Ideogram 4.6 Dev INT8 ConvRot files. Quality expands the diffusion projections to BF16. Speed uses INT8 QKV and feed-forward projections. The baseline uses ComfyUI's BF16 path with PyTorch attention on XPU.

![Time through PNG and structural similarity by mode](../docs/assets/performance.svg)

## Per-image results

Times are seconds through PNG output. Each SSIM column compares the native result with the ComfyUI output for that same row.

| Case | Pixels | ComfyUI | Quality | Speed | Quality SSIM | Speed SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| orbit | 1024 × 1024 | 21.56 | 12.05 | 8.00 | 0.9887 | 0.9938 |
| orbit-seed | 1024 × 1024 | 21.04 | 11.88 | 7.90 | 0.9986 | 0.9984 |
| portrait | 1024 × 1024 | 22.24 | 12.30 | 8.15 | 0.9778 | 0.9696 |
| type | 1024 × 1024 | 21.68 | 12.15 | 8.13 | 0.8906 | 0.8899 |
| mountains | 1344 × 768 | 21.88 | 11.69 | 7.94 | 0.9948 | 0.9924 |
| motion | 768 × 1024 | 18.34 | 8.96 | 5.90 | 0.9856 | 0.9784 |
| objects | 1024 × 1024 | 21.93 | 12.17 | 8.17 | 0.9890 | 0.9762 |
| unicode | 768 × 768 | 16.10 | 6.71 | 4.36 | 0.8234 | 0.8452 |
| json | 512 × 768 | 13.43 | 4.46 | 2.84 | 0.9893 | 0.9821 |
| heun | 512 × 512 | 12.98 | 3.26 | 2.06 | 0.9537 | 0.9442 |
| dpmpp | 512 × 512 | 11.81 | 3.03 | 1.91 | 0.9592 | 0.9750 |
| **Mean** | | 18.45 | 8.97 | 5.94 | 0.9591 | 0.9587 |

Time saved is one minus the ratio of mean times, with each image weighted equally. Across all eleven images, Quality saved **51.4%** and Speed saved **67.8%**. The first job, a yellow mug, warmed up each process. Its separate measurements in [b70.json](b70.json) are excluded from all means.

## Measurement boundaries

- One warm pass per configuration on a single system. No other inference workload used the GPU. Some CPU compilation overlapped the experiment. No error bars can be inferred from this run. The chart dots show variation across prompts.
- Timing includes prompt processing, sampling, VAE decoding and PNG output. It excludes process startup, preflight, queueing, browser rendering and optional prompt enhancement. The second Orbit case reuses the previous text conditioning.
- The reference ran built-in ComfyUI nodes directly with loader caching, synchronization after each node and hooks to check device placement and numerical inputs. Those checks add overhead. Other graphs, offload settings and ComfyUI versions can produce different timings.
- Input checks included token IDs, initial noise and the sampling schedule. The [data file](b70.json) records per-case seeds, dimensions, solver settings, noise and RGB hashes, tracked native allocations, driver, runtime versions and reference launch flags. Memory figures exclude allocations outside the engine's accounting.
- RGB SSIM measures local structural similarity. A high score can still hide a spelling error. Differences in composition can reduce the score even when both images match the prompt. Individual results matter, especially for the multilingual tea house.

## Repeat the comparison

Follow the [quick start](../docs/QUICKSTART.md) and prepare the same manifest. Run from the source directory with a free GPU. Use a fresh output directory for each run.

```sh
build/xe-imagen generate "$M" @embedded "$ROOT/quality" --jobs benchmarks/jobs.json --mode quality
build/xe-imagen generate "$M" @embedded "$ROOT/speed" --jobs benchmarks/jobs.json --mode speed
```

For the reference, use [ComfyUI at the measured revision](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd) and the [Orbit API graph](comfy-api.json). The instrumented reference runner is external. Running the graph through the UI is useful for image comparisons but has different timing boundaries.

Apply [jobs.json](jobs.json) in order, updating the text, seed, latent dimensions, sampler and scheduler inputs. Defaults are 1024 × 1024, batch 1, CFG 1, full denoise, Euler and 12 Ideogram steps. Match the scheduler dimensions to the latent image size in pixels. The final job uses BasicScheduler with the loaded model, simple schedule and denoise 1. Keep the loader outputs resident across jobs where possible.

To check a pair of equal-sized PNGs, compile the standalone metric with libpng. It computes SSIM on RGB bytes with an 11 × 11 Gaussian window, sigma 1.5, data range 255, population moments and valid windows only. It averages over all channels and window positions.

```sh
c++ -O3 -std=c++20 benchmarks/ssim.cpp -lpng -o build/ssim
build/ssim /path/to/comfy-orbit.png "$ROOT/quality/1-orbit.png"
node benchmarks/chart.mjs
```

The chart script validates the ordered workload and its digest, then regenerates the SVG from the recorded measurements. It does not run inference.

## Speed with BF16 values

The default Speed path combines Q/K rotation and packing for long sequences. In one profiled 4096 × 4096 Euler update, the two passes took 172.0 and 267.0 ms across 34 blocks. The combined pass took 344.6 ms. That saves 21.5% of preparation time, about 0.26% of the entire update. The total step times were 36.46 and 36.04 s. Variation in attention time accounts for most of that gap. The partial latent hashes matched after one step on the portrait and three on the lake. The full 12-step lake PNG matched the earlier Speed output byte for byte.

### Shared Speed attention update

On 14 December 2026, a follow-up test used the warmup, portrait, type, mountains, motion and objects entries from [jobs.json](jobs.json), in that order. Each policy ran in a fresh process. The table excludes the warmup and includes encoding, all 12 Euler steps, decoding and PNG output. These runs used the Ideogram scheduler, CFG 1, BF16 attention and the same seeds as the existing ComfyUI references. The previous Speed build was 4c38ffe. See also the [FLUX.3 experiments](../docs/FLUX3.md#five-experiments-on-the-winter-canal).

| Speed policy | Mean time | Mean SSIM vs ComfyUI | Lowest SSIM vs ComfyUI | Mean SSIM vs native cache off |
| --- | ---: | ---: | ---: | ---: |
| Previous, cache off | 7.932 s | 0.9613 | 0.8899 | 1.0000 |
| Previous, Balanced | 6.258 s | 0.9546 | 0.8922 | 0.9856 |
| Experimental sigma forecast | 6.263 s | 0.9574 | 0.8917 | 0.9888 |
| Updated, cache off | 7.883 s | 0.9613 | 0.8899 | 1.0000 |
| Updated, Balanced | 6.235 s | 0.9546 | 0.8922 | 0.9856 |

The updated Speed kernel uses one subgroup maximum to decide whether to rescale online attention. It keeps all Ideogram attention tiles. RGB hashes matched the previous build in all ten measured pairs. The time differences between builds were below 1% in these single passes. Most of the saving comes from the existing Balanced cache. The concert poster was below 0.95 against ComfyUI even with caching disabled.

Balanced used a 0.081 threshold and reused steps 7, 9 and 11 in all five cases. The separate forecast prototype kept two residuals and extrapolated their change using the ratio of sigma intervals, damped by 0.6 and capped at 0.85. It added no cache hits and remains disabled.

To run the two supported policies, use a fresh output directory and the same manifest as above.

```sh
jq '[.[0], .[3], .[4], .[5], .[6], .[7]]' benchmarks/jobs.json > "$ROOT/subset.json"
jq '[.[0]] + [.[1:][] | .cache_threshold = 0.081]' "$ROOT/subset.json" > "$ROOT/subset-balanced.json"
build/xe-imagen generate "$M" @embedded "$ROOT/subset-off" --jobs "$ROOT/subset.json" --mode speed
build/xe-imagen generate "$M" @embedded "$ROOT/subset-balanced" --jobs "$ROOT/subset-balanced.json" --mode speed
```

### Adaptive transformer cache

The [workload](adaptive-cache.json) covers a potter, a concert poster, a running fox, a product photo and an illustrated greenhouse. Each has two seeds at 1024 × 1024. The poster and fox also have a third seed at 2048 × 2048. All 12 comparisons use the same noise, prompt tokens, 12 Euler updates, Ideogram scheduler, CFG 1 and BF16 V within each case. Speed uses INT8 Q/K at the larger size.

| Policy | Mean time through PNG | Time saved | Sampling saved | Mean SSIM | Lowest SSIM | Mean MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 14.15 s | — | — | 1.0000 | 1.0000 | 0.00 |
| Fixed 7, 9, 11 | 10.98 s | 22.40% | 23.51% | 0.9811 | 0.9549 | 2.44 |
| Adaptive 0.073 | 12.19 s | 13.88% | 15.00% | 0.9914 | 0.9803 | 1.59 |
| Adaptive 0.081 | 11.57 s | 18.24% | 19.71% | 0.9855 | 0.9773 | 2.17 |

One warmed render per case and policy. Time saved uses the ratio of total seconds across the 12 renders. RGB SSIM and 8-bit MAE are arithmetic means against the corresponding uncached Speed images. The fixed control follows its uncached counterpart and reuses prompt conditioning. Both adaptive batches match the uncached batch's conditioning reuse pattern. Use the sampling column for a direct comparison across all policies. [Per-image measurements](adaptive-cache-b70.json) include the decision scores, selected steps, actual block counts and pixel hashes.

Threshold 0.081 chose three hits on eight images and two on four. On the first greenhouse it deferred reuse from step 7 to 8. SSIM rose from 0.9549 with fixed reuse to 0.9786. On the second greenhouse it rose from 0.9652 to 0.9842. A more aggressive four-hit probe on the first greenhouse fell to 0.8414. These are exploratory results. The first seed of each subject informed calibration. The second seeds and larger images were evaluated with the same thresholds. Inspect fine text and local detail before relying on any similarity score.

To repeat the three batches, use a fresh output directory under `$ROOT`, the same manifest as the high-resolution run and leave `XE_IMAGEGEN_I8_V` unset.

```sh
J=benchmarks/adaptive-cache.json
jq '.[0:1]+[.[1:][] as $x|$x,($x|.name+="-fixed"|.reuse_steps=[7,9,11])]' "$J" > "$ROOT/controls.json"
jq '.[0:1]+[.[1:][]|.cache_threshold=0.081]' "$J" > "$ROOT/adaptive.json"
jq '.[0:1]+[.[1:][]|.cache_threshold=0.073]' "$J" > "$ROOT/careful.json"
for batch in controls adaptive careful
do
  build/xe-imagen generate "$M" @embedded "$ROOT/$batch" --mode speed --jobs "$ROOT/$batch.json"
done
```

### Balanced at 4096 × 4096

We rendered the [potter portrait](highres.json) with seed 71253 twice on the B70 using the same build. Both Speed runs used INT8 Q/K, BF16 V, 12 Euler steps, the Ideogram scheduler and CFG 1. Each followed a 1024 × 1024 warm-up with a different prompt. Neither reused text conditioning. We checked the prompt tokens, initial noise hash and float32 evaluation sigmas against the [earlier ComfyUI run](highres-b70.json). Times include tiled VAE decoding and PNG output.

| Mode | Sampling | Total | Time saved vs ComfyUI | RGB SSIM vs ComfyUI | MAE vs ComfyUI |
| --- | ---: | ---: | ---: | ---: | ---: |
| ComfyUI | 621.90 s | 637.97 s | — | 1.0000 | 0.00 |
| Speed, cache off | 438.34 s | 449.19 s | 29.6% | 0.9209 | 7.59 |
| Speed, Balanced | 368.19 s | 379.03 s | 40.6% | 0.9167 | 7.71 |

Balanced saved **70.16 s (15.6%)** over uncached Speed. Its output scored **0.9883 SSIM** against Speed with a mean absolute difference of 1.73 per 8-bit channel. The score at step 7 was 0.0867, above the 0.081 threshold. Steps 8 and 10 qualified for reuse. The engine evaluated 344 of 408 transformer blocks and completed all 12 Euler updates.

The apron seam sits lower in both Speed images than in ComfyUI. In that sample SSIM against ComfyUI was 0.6170 with the cache off and 0.6201 with Balanced. The two native images were much closer to each other in the same area (0.9831).

The [measurements](balanced-4k-b70.json) include RGB hashes, probe scores and four 512 × 512 samples. Sample coordinates are zero-based from the top left. This is one warmed render per setting for a single scene and seed. SSIM measures agreement with a reference image.

To reproduce the native pair, leave `XE_IMAGEGEN_I8_V` unset and use the manifest and output root from the [high-resolution run](#reproduce-the-high-resolution-run).

```sh
jq '[.[0], (.[2] | .name="balanced" | .cache_threshold=0.081), (.[0] | .name="reset"), (.[2] | .name="uncached")]' benchmarks/highres.json > "$ROOT/pair.json"
build/xe-imagen generate "$M" @embedded "$ROOT/pair" --jobs "$ROOT/pair.json" --mode speed
build/ssim "$ROOT/pair/3-uncached.png" "$ROOT/pair/1-balanced.png" --json
for image in 1-balanced 3-uncached
do
  build/ssim "$ROOT/comfy-large/02-portrait/render_00001_.png" "$ROOT/pair/$image.png" --json
done
```

### Transformer cache at fixed settings

Speed uses INT8 Q/K and BF16 V for all measured images. The [main batch](transformer-cache.json) and [three-hit batch](transformer-cache-three.json) use 2048 × 2048, 12 Euler updates, CFG 1 and the same Ideogram schedule. For each subject the prompt tokens, initial noise and all evaluation sigmas matched across runs. Each batch starts with a separate warm-up. These are exploratory measurements with one run per subject and setting.

The cache captures the BF16 difference between the outputs of blocks 33 and 1. At each listed evaluation it adds that difference to the new output of block 1, then runs block 34 with fresh normalization. The next evaluation runs in full. At this resolution the cache adds about 145 MiB per render and no host uploads during sampling. With reuse disabled, both PNGs matched the previous uncached run byte for byte.

| Reuse at steps | Blocks | Mean seconds | Saved | Lake SSIM | Potter SSIM | Mean MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 408 | 45.44 | — | 1.0000 | 1.0000 | 0.00 |
| 4, 6 | 344 | 38.71 | 14.8% | 0.9590 | 0.9166 | 7.68 |
| 8, 10 | 344 | 38.73 | 14.8% | 0.9891 | 0.9910 | 1.53 |
| 7, 9, 11 | 312 | 35.45 | 22.0% | 0.9811 | 0.9775 | 2.35 |
| 4, 6, 8, 10 | 280 | 32.05 | 29.5% | 0.9577 | 0.9103 | 7.90 |

Times cover generation through PNG output and exclude setup and model verification. RGB SSIM and 8-bit MAE compare each image to its uncached Speed reference. Similarity describes drift from that reference. It does not measure prompt adherence. [Individual results](transformer-cache-b70.json) include an additional comparison to the existing 2048 × 2048 ComfyUI lake render. The ComfyUI portrait used a different resolution.

For the same two hits, reusing blocks later in the trajectory preserved more detail on both prompts. This cache is experimental and disabled by default. To reproduce the results, leave `XE_IMAGEGEN_I8_V` unset.

```sh
build/xe-imagen generate "$M" @embedded "$ROOT/cache-main" --mode speed --jobs benchmarks/transformer-cache.json
build/xe-imagen generate "$M" @embedded "$ROOT/cache-three" --mode speed --jobs benchmarks/transformer-cache-three.json
```

A separate 4096 × 4096 probe of the potter used `bench-sampling` with `--reuse-steps '[2]'`. The first full evaluation took 36.40 s and the following cache hit took 2.14 s. The buffer held 65,603 joint tokens (576.6 MiB). A one-step probe confirmed that capturing the residual preserved the earlier uncached latent hash. The two-step probe ran 36 blocks and made no host uploads during sampling. These timings exclude decode and give no evidence about final image quality at 4096 × 4096.

### Changing the number of Euler steps

The [step sweep](bf16-steps.json) keeps BF16 V and INT8 Q/K throughout the six timed renders. Each uses a complete Ideogram schedule at 2048 × 2048. Within each subject, the initial noise, seed and prompt tokens match. The [measurements](bf16-steps-b70.json) use the native 12-step image for each subject as the reference for time saved, RGB SSIM and MAE. One timed render per setting follows a separate warm-up. Timings include PNG output and exclude setup. A smaller step count can change the image. These two examples do not predict similarity on other prompts.

| Subject | Steps | Seconds | Saved | SSIM | MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lake | 12 | 45.36 | — | 1.0000 | 0.00 |
| Lake | 10 | 38.28 | 15.6% | 0.9648 | 4.72 |
| Lake | 8 | 31.17 | 31.3% | 0.8886 | 12.66 |
| Potter | 12 | 45.41 | — | 1.0000 | 0.00 |
| Potter | 10 | 38.32 | 15.6% | 0.7846 | 22.60 |
| Potter | 8 | 31.21 | 31.3% | 0.7294 | 28.65 |

To repeat the sweep, leave `XE_IMAGEGEN_I8_V` unset and use the same manifest as the [high-resolution run](#reproduce-the-high-resolution-run).

```sh
build/xe-imagen generate "$M" @embedded "$ROOT/bf16-steps" --jobs benchmarks/bf16-steps.json --mode speed
```

## Experimental INT8 values

The default Speed path uses INT8 Q/K and BF16 V for these two jobs. The experimental path also quantizes V and the softmax weights. Both attend to every position. [Recorded measurements](value-b70.json) include the initial noise hashes, partial latent hashes and decoded RGB hashes.

| Image | Speed (s) | INT8 V (s) | Saved | Speed SSIM | INT8 V SSIM | INT8 V MAE | SSIM vs Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 2048 lake | 45.55 | 41.25 | 9.4% | 0.9952 | 0.9498 | 5.31 | 0.9499 |
| 4096 × 4096 portrait | 449.72 | 343.89 | 23.5% | 0.9209 | 0.8342 | 10.81 | 0.8226 |

One timed render per subject and configuration with the same 12 Euler steps, including PNG output after a separate warm-up. The Speed and ComfyUI baselines come from the earlier runs. Savings use default Speed. RGB SSIM and MAE use ComfyUI except for the final column, which compares both Speed images directly. These examples measure agreement at a fixed seed. They cannot establish a general quality score. The warm-up at 1024 × 1024 kept the same RGB hash and tracked peak device allocations matched the previous run at both larger sizes.

The first three lake updates took 10.64 s with BF16 V and 9.58 s with INT8 V. For the portrait, the first profiled update took 36.01 s and 27.73 s respectively. The attention kernel fell from 29.22 s to 20.64 s across 34 blocks. Preparing V took an additional 0.63 s, included in the 27.73 s. Both short runs used the original schedule and skipped VAE and PNG output.

A first version scanned from the text end and rounded each value independently. It took 40.11 s and 331.60 s, with SSIM of 0.8735 and 0.5841. The final implementation scans from the image end and compensates for rounding in both V and the softmax weights. A separate lake run with just the reversed traversal reached 0.9112. Adding error feedback for V reached 0.9405. With feedback for both, a repeat run reproduced the final lake PNG byte for byte. In a separate diagnostic, quantizing V then converting it back to BF16 for the original probability product reached 0.8962 and took 46.73 s. These diagnostics used a warm-up and the lake only.

To repeat, use the [full workload](#reproduce-the-high-resolution-run) with separate Speed output directories. Run once with `XE_IMAGEGEN_I8_V` unset and once with `XE_IMAGEGEN_I8_V=1`. The [short benchmark](../docs/IMAGEGEN-EXPERIMENT.md#short-sampling-benchmarks) accepts one job at a time. Extract the lake with `jq '[.[1]]' benchmarks/highres.json > lake.json` and the portrait with `jq '[.[2]]' benchmarks/highres.json > portrait.json`.

## Speed with INT8 attention

We reran the [high-resolution workload](highres.json) on the same B70 after enabling INT8 Q/K attention for long sequences. The reference PNGs, Quality results and previous Speed run come from the [original comparison](highres-b70.json) below. Times include PNG output. Both SSIM columns and the new MAE column use ComfyUI as the reference.

| Output | Previous Speed (s) | New Speed (s) | Saved vs previous | Saved vs ComfyUI | Previous SSIM | New SSIM | New MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 2048 | 51.74 | 45.55 | 12.0% | 43.8% | 0.9930 | 0.9952 | 0.86 |
| 4096 × 4096 | 560.44 | 449.72 | 19.8% | 29.5% | 0.9219 | 0.9209 | 7.59 |

Each row uses one timed run following a separate warm-up. These two examples do not predict similarity on other prompts. The warm-up at 1024 × 1024 takes the existing path. Its RGB hash matched the previous run. The same 2048 × 2048 image was also rendered in a separate two-job check and produced the same PNG bytes.

We first [timed one Euler step](../docs/IMAGEGEN-EXPERIMENT.md#short-sampling-benchmarks) of the portrait with the original 12-step schedule. The GPU profile recorded 38.63 s in attention across 34 blocks. With INT8 Q/K this fell to 29.22 s plus 0.26 s for packing. The synchronized step took 45.41 s before and 36.02 s after. The full timings above are independent renders without profiling.

Comparing the two Speed outputs directly gives 0.9913 SSIM at 2048 × 2048 and 0.9425 at 4096 × 4096. A separate Quality regression check reproduced both the 1024 × 1024 warm-up PNG and the 2048 × 2048 lake PNG byte for byte. The 4096 × 4096 Quality result is from the earlier run.

The first three Euler updates of the lake took 12.13 s with the control and 10.63 s with INT8 Q/K, a 12.3% reduction. Both used the same executable and all twelve scheduled timesteps. The full render saved 12.0%. The first-step and three-step probes exclude model setup, decoding and PNG output.

[Measurements and first-step hashes](speed-b70.json) use the same checks as the original comparison. To repeat the control on the current build, set `XE_IMAGEGEN_NO_I8_ATTN=1` for the Speed process, then repeat with the variable unset. For both runs, follow the [high-resolution instructions](#reproduce-the-high-resolution-run) and use separate output directories.

## High resolution

The original run before INT8 Q/K attention on 13 December 2026 used a 1024 × 1024 mug for warm-up, a 2048 × 2048 lake and a 4096 × 4096 portrait. Each mode generated each image once. Times are seconds through PNG output. Savings and RGB similarity use the matching ComfyUI image. MAE is the mean absolute difference per channel on a 0–255 scale.

| Output | ComfyUI | Quality | Saved | SSIM | MAE | Speed | Saved | SSIM | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 2048 | 81.01 | 69.41 | 14.3% | 0.9940 | 0.83 | 51.74 | 36.1% | 0.9930 | 0.99 |
| 4096 × 4096 | 637.97 | 640.43 | -0.4% | 0.9386 | 6.27 | 560.44 | 12.2% | 0.9219 | 7.79 |

The following breakdown covers the **4096 × 4096 portrait** in seconds.

| Mode | Sampling | VAE decode | Other |
| --- | ---: | ---: | ---: |
| ComfyUI | 621.90 | 13.08 | 2.99 |
| Quality | 629.28 | 9.90 | 1.24 |
| Speed | 549.57 | 9.90 | 0.96 |

The reference uses synchronized ComfyUI node timings. The native sampler and VAE timers have slightly different boundaries. Other time includes text conditioning and PNG output. Use total time for comparisons. The subjects differ across sizes, so this run cannot establish a typical scaling factor or a general quality ranking.

At 2048 × 2048 all three paths decode the full frame. At 4096 × 4096 ComfyUI averages three tile layouts with `VAEDecodeTiled` (tile size 1536, overlap 128). XE Imagen uses one grid of nine overlapping tiles. Differences in the VAE can affect both scores. The high-resolution cases are excluded from the eleven-image mean above.

### Reproduce the high-resolution run

Use the [ordered workload](highres.json) with the same model files and solver defaults as above. The [4096 ComfyUI API graph](comfy-highres.json) contains the measured portrait settings. For the other two images use the full-frame graph, changing prompt, seed and both dimension pairs. Use the same pinned revision and warm-up order.

```sh
build/xe-imagen generate "$M" @embedded "$ROOT/quality-large" --jobs benchmarks/highres.json --mode quality
build/xe-imagen generate "$M" @embedded "$ROOT/speed-large" --jobs benchmarks/highres.json --mode speed
build/ssim /path/to/comfy-portrait.png "$ROOT/quality-large/2-portrait.png" --json
```

[Recorded results](highres-b70.json) include RGB hashes, noise hashes, timing and tracked allocations. Speed used a shared maximum workspace. The initial Quality batch exceeded the runtime memory budget before sampling. We added a fallback that resizes buffers for batches that fail the shared allocation check, then measured Quality. The Speed run predates this fallback and fits the shared budget. Quality resized the VAE and attention buffers between jobs to respect the same device limit. The ComfyUI counter uses the PyTorch XPU allocator. These counters have different scopes. Neither measures whole-card memory use.

In a separate HTTP test, the resident Quality session moved from 768 × 768 to a single-step 4096 × 4096 render and back. It released 4,248,423,424 bytes of cached text weights and retained 2,740,897,792 bytes. The next small render restored the full 6,951,979,008-byte cache and reproduced the original PNG. This memory check is excluded from the timing table.

With an instrumented ComfyUI report and the matching PNGs, run the following check. The external runner writes `report.json` with per-job timings, token IDs, sigmas, noise and image hashes. A regular ComfyUI image export supports the pairwise comparison above.

```sh
node benchmarks/highres.mjs build/ssim "$ROOT/comfy-large" "$ROOT/quality-large" "$ROOT/speed-large"
```

The check verifies the workload and model manifest digests, prompt tokens, initial noise, FP32 evaluation schedules and saved RGB bytes. It also checks that no device uploads occurred during native sampling.
