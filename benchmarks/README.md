# Intel Arc Pro B70 comparison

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

## High resolution

This separate run on 13 December 2026 used a 1024 × 1024 mug for warm-up, a 2048 × 2048 lake and a 4096 × 4096 portrait. Each mode generated each image once. Times are seconds through PNG output. Savings and RGB similarity use the matching ComfyUI image. MAE is the mean absolute difference per channel on a 0–255 scale.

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
