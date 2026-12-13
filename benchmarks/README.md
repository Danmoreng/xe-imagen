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
