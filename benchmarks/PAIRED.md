# Paired B70 benchmarks

Use a dedicated Linux machine and an idle B70. Finish builds before measuring. The runner needs Node 22 or later, Git, OpenSSL, util-linux with fincore and fadvise, a built XE Imagen binary, the three stock manifests together with their weights and tokenizers, and a local ComfyUI checkout with its Python dependencies and XPU support. Use a private output directory on local storage.

## End to end

Set `M` to the Ideogram manifest, `XE` to the release binary, `COMFY` to the checkout, `PYTHON` to its Python executable and `R` to a new absolute output path. Use the same verified-weight cache setting throughout. Run the following from the repository root.

```bash
export PYTHON PAGE_CACHE=cold
mkdir "$R"
for model in anima flux3 ideogram
do
  for run in quality speed default deterministic
  do
    source_path=$XE
    case "$run" in default|deterministic) source_path=$COMFY ;; esac
    node benchmarks/run_comfy.mjs "$run" "$model" "$source_path" "$M" "$R/$model-$run"
  done
done
node benchmarks/paired.mjs "$R" "$R/paired"
```

- The workload uses the [frozen prompts](../tests/fixtures/b70.json) at 1152 × 768. One warmup uses the preceding seed. The next five images use consecutive seeds beginning at the fixture seed. Keep the prompt constant so both engines can reuse conditioning. The first render includes model loading and stays in the raw data. The optional final argument increases the measured count.
- SHA-256 verification precedes cache preparation. The default `cold` requests eviction of clean pages for only the specific weight files. The optional `warm` reads those files in full. The runner rejects incomplete cache preparation using fincore. This is the initial state before warmup. No cache eviction occurs between measured images.
- Default ComfyUI uses the stock memory, attention and execution policies. It runs locally on loopback with metadata, custom nodes and network access disabled. There are no per-node GPU synchronizations. The deterministic run adds `--deterministic` and supplies reference PNGs only. The optional `compile` run adds the experimental TorchCompileModel node with Inductor. Keep it separate from default results.
- ComfyUI timing runs from execution start to success including SaveImage. It excludes HTTP polling, PNG retrieval and server startup. Cached sampling, decoding or output invalidates the run. XE timing version 2 measures through the successful PNG close and excludes report formatting. Per-job tokenization and input inspection belong to their job. The first job bears shared setup. The component fields overlap legacy diagnostics and do not exhaust total time. Both writers use compression level 4, with possibly different filters. XE also reports `through_decode_s`.
- On the CLI, put `--png-compression 4` or `--no-mod-cache` before `--jobs` or `--prompt`. The latter disables Anima sigma modulation caching. The default retains fast RLE PNG output and caching.
- Report median, linearly interpolated quartiles, IQR and range. Treat differences below twice the larger observed relative IQR as inconclusive, with a minimum 1% noise floor. The assembler rejects mixed revisions, dates, input graphs, devices, seed lists, caches and binaries. Timings describe these scenes and hardware only.

## Perceptual checks

Build the scorer and install the optional CPU evaluation dependencies in a dedicated environment. Use Tesseract with English trained data for OCR. LPIPS uses the calibrated SqueezeNet v0.1 weights and may download its backbone on first use.

```bash
c++ -O3 -std=c++20 benchmarks/ssim.cpp -lpng -o "$R/ssim"
"$PYTHON" -m pip install torch torchvision lpips==0.1.4 pillow numpy scipy tqdm
node benchmarks/perceptual.mjs "$R/ssim" "$R/pairs.json" "$R/quality.json"
node benchmarks/holdout.mjs "$R/holdout"
```

Plain SSIM retains the full-resolution valid-window RGB score. The optional `--multiscale` first box-filters and subsamples by max(1, round(shorter side / 256)). Five scales use standard exponents, averaging per-channel scores. Incomplete boxes are dropped. With `--json` the scorer reports both scores and decoded RGB digests. LPIPS runs at original resolution on CPU. Higher SSIM and lower LPIPS mean closer to reference. Inspect the worst cases visually.

The [frozen holdout](holdout.json) has ten text jobs per model and five additional reference edits for both FLUX.3 and Ideogram. Never tune heuristics on these jobs. The generator writes the job lists, original CC0 geometric PNGs and SHA-256 digests of their filter-zero scanlines outside the checkout. For holdout evaluation pass an array of objects with `name`, `reference`, `candidate` and optional `ocr` (expected phrase) to perceptual.mjs. Paths resolve relative to the pair list. Normalization folds case and consecutive whitespace. OCR can miss stylized text, so inspect mismatches on both sides.

## Observatory

```bash
cmake --build build --target test_imagegen_fault_gpu
node benchmarks/observatory.mjs build "$M" "$R/observatory"
```

The Linux fault test wraps Level Zero calls only in the test binary. It measures the first successful same-session retry after cancellation and injected allocation failure, verifies its RGB and checks all 50 subsequent jobs against the same allocated byte count. The Studio test runs both profiles and three models at 768 and 1024 square, with the fixture step count and a different prompt for each image. Each group measures first image after switch and five warm images, including HTTP polling and PNG retrieval. The first group starts unloaded. The card energy counter supplies board Wh, average W and peak sampled interval W at roughly 100 ms. This peak cannot resolve shorter transients. The [raw observations](observatory-b70.json) include per-job tracked peak VRAM.

## Historical edit

Use `node benchmarks/replay_edit.mjs STAGED_BINARY SHARED_BINARY MANIFEST ORIGINAL_PNG NEW_DIR` with the archived executables and original Fullcoat PNG. The script checks all three digests, alternates build order, verifies cold weight files and compares complete RGB and noise hashes. It excludes the first pair and includes preflight on both sides. The legacy photograph is not redistributed. The CC0 cases above support fresh edit comparisons without that photograph.

[Archived phase breakdown](fullcoat-phases.json) from the three matching reports. The staged timer added preflight outside the engine. The shared timer used the engine field alone. At a consistent boundary the staged total is 14.858 s and the shared mean is 17.562 s. The archived reports show where the time went but contain no page residency measurement.

The [controlled rerun](fullcoat-replay-b70.json) used one warmup and five timed fresh processes per build. Staged QK measured 18.695 s median (18.693–18.698 s quartiles, 18.690–18.705 s range) and Shared Speed measured 18.346 s (18.344–18.352 s quartiles, 18.333–18.359 s range). All twelve decoded RGB hashes matched. The large historical gap did not recur under matched cold starts.

## Held-out profile evaluation

Freeze both binaries and all heuristics before evaluating. A paired run for a single model uses the generated job files and checks prompt, seed, geometry and noise before scoring.

```bash
model=flux3
for mode in quality speed
do
  "$XE" generate "$M" @embedded "$R/$model-holdout-$mode" --jobs "$R/holdout/$model.json" --mode "$mode"
done
node benchmarks/holdout_pairs.mjs "$model" "$R/$model-holdout-quality" "$R/$model-holdout-speed" "$R/$model-pairs.json"
node benchmarks/perceptual.mjs "$R/ssim" "$R/$model-pairs.json" "$R/$model-metrics.json"
```

## Historical four-step B70 operational measurements · 16 December 2026

Warm columns show medians of five images. First includes the model switch, except for the first row which starts unloaded. Power covers the board during the complete request. The peak columns use maxima across all six images.

| Model | Side | Profile | First s | Warm s | Warm Wh | Warm W | Peak W | Peak GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| anima | 768 | quality | 1.33 | 0.57 | 0.0275 | 174.8 | 267.9 | 9.49 |
| flux3 | 768 | quality | 5.53 | 1.13 | 0.0563 | 178.5 | 255.4 | 26.19 |
| ideogram | 768 | quality | 9.30 | 2.16 | 0.1070 | 178.5 | 292.3 | 24.75 |
| anima | 768 | speed | 1.17 | 0.56 | 0.0276 | 175.7 | 242.2 | 9.49 |
| flux3 | 768 | speed | 4.58 | 0.77 | 0.0373 | 175.1 | 261.5 | 21.29 |
| ideogram | 768 | speed | 8.26 | 1.35 | 0.0661 | 176.5 | 270.4 | 16.73 |
| anima | 1024 | quality | 1.63 | 1.07 | 0.0516 | 173.7 | 261.5 | 9.49 |
| flux3 | 1024 | quality | 6.00 | 2.14 | 0.1053 | 178.0 | 292.8 | 26.19 |
| ideogram | 1024 | quality | 11.01 | 4.02 | 0.1996 | 178.7 | 257.5 | 25.49 |
| anima | 1024 | speed | 1.66 | 1.07 | 0.0517 | 173.8 | 268.2 | 9.49 |
| flux3 | 1024 | speed | 5.19 | 1.40 | 0.0676 | 173.1 | 257.1 | 21.29 |
| ideogram | 1024 | speed | 9.58 | 2.57 | 0.1270 | 177.6 | 246.0 | 17.49 |

The warm Ideogram fault fixture retained 17,442,204,742 bytes with zero drift. The 512 × 512 two-step retry completed in 277.386 ms after cancellation and 305.053 ms after allocation failure. Each recovery value is a single diagnostic observation.

## Paired results · 2026-12-16

[All timings](paired-b70.json) · [Per-image scores](paired-quality-b70.json)

| Model | Runner | Median s | p25–p75 s | Min–max s | Mean RGB SSIM | Mean MS-SSIM | Mean LPIPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| anima | ComfyUI default | 2.787 | 2.761–2.796 | 2.741–2.822 | — | — | — |
| anima | quality | 2.444 | 2.442–2.444 | 2.432–2.455 | 0.99698 | 0.99993 | 0.00035 |
| anima | speed | 2.155 | 2.151–2.159 | 2.131–2.165 | 0.96964 | 0.99415 | 0.01028 |
| flux3 | ComfyUI default | 13.581 | 13.545–13.597 | 13.473–13.597 | — | — | — |
| flux3 | quality | 6.831 | 6.828–6.832 | 6.813–6.842 | 0.99219 | 0.99716 | 0.00237 |
| flux3 | speed | 4.612 | 4.611–4.612 | 4.601–4.613 | 0.98610 | 0.99545 | 0.00338 |
| ideogram | ComfyUI default | 19.853 | 19.832–19.887 | 19.708–19.887 | — | — | — |
| ideogram | quality | 10.320 | 10.288–10.332 | 10.161–10.337 | 0.98976 | 0.99368 | 0.00412 |
| ideogram | speed | 6.407 | 6.376–6.415 | 6.314–6.420 | 0.98717 | 0.99569 | 0.00382 |

The deterministic reference ran separately. Each quality mean compares five PNGs against those references. It does not measure adherence to the prompt.

The [validated build](../docs/VALIDATION.md) at `cd35ecb` ran all twelve groups with cold file cache preparation before warmup. Deterministic ComfyUI medians were 2.808 s for Anima, 14.095 s for FLUX.3 and 20.450 s for Ideogram. All 30 XE images and their deterministic references reproduced their respective decoded RGB hashes from the earlier run at `cd5e8d6`.

Visual review of the largest differences found a changed cord knot and center grille pattern on the Ideogram Quality radio at seed 140705 (highest LPIPS). The display still reads “FM 87.5”. The lowest RGB SSIM was Anima Speed at seed 76254. The fox, observatory and two telescopes are in the same positions, but the linework between the dome and the right telescope changes visibly and the flowers have different outlines.

### Production steps with varying prompts

The [72 requests](observatory-release-b70.json) at `cd35ecb` used 12 steps for Anima and Ideogram and 16 for FLUX.3. Each row begins with a load or switch, followed by five warm requests. Each request recomputed conditioning. Warm time and GPU energy are medians. Peak memory is the largest tracked allocation total across all six requests.

| Model | Profile | Square side | Start | Initial s | Warm s | Warm Wh/image | Peak GiB |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| anima | quality | 768 | first | 2.281 | 1.566 | 0.0769 | 6.39 |
| flux3 | quality | 768 | switch | 8.031 | 4.310 | 0.2144 | 21.01 |
| ideogram | quality | 768 | switch | 12.650 | 6.321 | 0.3158 | 24.76 |
| anima | speed | 768 | switch | 2.167 | 1.351 | 0.0668 | 7.93 |
| flux3 | speed | 768 | switch | 6.486 | 2.780 | 0.1377 | 16.10 |
| ideogram | speed | 768 | switch | 11.091 | 3.871 | 0.1927 | 16.74 |
| anima | quality | 1024 | switch | 3.441 | 2.880 | 0.1427 | 6.39 |
| flux3 | quality | 1024 | switch | 11.714 | 8.001 | 0.3976 | 21.67 |
| ideogram | quality | 1024 | switch | 18.463 | 11.704 | 0.5851 | 25.50 |
| anima | speed | 1024 | switch | 3.387 | 2.573 | 0.1273 | 7.93 |
| flux3 | speed | 1024 | switch | 9.046 | 4.909 | 0.2441 | 16.76 |
| ideogram | speed | 1024 | switch | 14.255 | 7.337 | 0.3655 | 17.50 |

A separate 50-job test retained 17,442,204,742 tracked bytes before and after the run. Retries succeeded in 292 ms after cancellation and 307 ms after injected allocation failure.

### Optional compilation probe

On this B70 with PyTorch 2.15.0+xpu, the Anima TorchCompileModel probe did not finish its first image within a 460-second process budget. After providing the matching intel-sycl-rt 2026.1.2 headers and ocloc 26.35.39758 to Inductor, compilation was still running at the first sampling step. No compiled latency is reported. The stock and deterministic runs completed without this node.

## Additional controls after review

The original paired run repeats one prompt, so the warm numbers include conditioning reuse. For a second workload set `WORKLOAD=vary` on all runs to add the same changing scene number in both engines. Set `NO_MOD_CACHE=1` to disable Anima modulation reuse in XE. Do not mix the workloads. The OCR results now include character error rate (normalized edit distance, which can exceed one for extra text).

The historical four-step operational data used a constant prompt and missed the Anima residual prediction window. Current Observatory runs take the production step counts from the frozen fixture, change the vase material between requests and check that conditioning was recomputed. The harness verifies that Anima Speed actually predicted blocks.

[Production-step B70 samples](observatory-production-b70.json) at 6ab7e6b include 72 requests at 768 and 1024 pixels square. Each model and profile has one initial load or switch and five warm requests per resolution. None reused conditioning. The separate 50-job recovery run retained 17,442,204,742 bytes before and after, with successful retries in 289 ms after cancellation and 305 ms after injected allocation failure.
