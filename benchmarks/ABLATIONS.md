# Speed profile checks on B70

The per-image JSON in a generation directory, the rows in `report.json`, completed HTTP jobs and sampling probes expose the same execution fields. Studio keeps the existing recipe selector so old gallery items still open with their saved mode.

| Field | Meaning |
| --- | --- |
| `profile` | Selected `quality` or `speed`, or the legacy Ideogram `qkv_only` experiment |
| `precision` | `bf16` or `bf16+int8` for the denoiser projections actually used. This excludes the checkpoint's own quantization, encoder and FP32 accumulation. |
| `approximations` | Additional paths used during this job. An empty array indicates none. Exact reuse of conditioning and modulation tables is excluded. |
| `int8_steps` | Number of denoiser evaluations with additional INT8 projections. Positive and negative CFG calls count separately. |
| `skipped_blocks` | Total number of transformer block evaluations bypassed through prediction or reuse |
| `predicted_blocks` | Subset of skipped blocks estimated by extrapolation |
| `full_network` | All transformer blocks were evaluated. This can coexist with reduced arithmetic precision or selective attention. |

`w8a8` indicates additional quantized projections. Other names identify QKV-only projection, packed queries and keys, quantized values, fast attention, selective attention tiles, reference caching, residual reuse and residual prediction. `tile_skip` means a kernel with the probability cutoff ran. It does not count how many individual tiles fell below the cutoff.

## Diagnostic controls

Place switches before the workload, for example `xe-imagen generate "$M" @embedded "$OUT" --no-block-skip --jobs "$JOBS" --mode speed`.

- `--no-block-skip` disables the Anima residual prediction independently of low-sigma INT8. It clears fixed and adaptive reuse in Ideogram and disables the FLUX.3 cache that bypasses reference blocks.
- `--no-ref-cache` disables FLUX.3 approximate reference reuse and its dependent residual prediction. Exact VAE input reuse stays enabled.
- `--no-tile-skip` selects dense packed FLUX.3 attention without changing reference reuse.
- `--anima-int8 original` reproduces the previous 8–12 step Simple policy. `--anima-int8 trial` allows INT8 on any Anima Speed Euler schedule, always at sigma ≤ 0.75. `--anima-int8 off` disables the additional projections. Combine with `--no-block-skip` to remove residual prediction independently. The default `validated` policy adds 6 and 16 steps on Simple only.
- `--no-mod-cache` disables the exact Anima modulation cache.

## Reproduction

Use an idle B70, a Release binary, the three stock manifests and the [perceptual scoring dependencies](PAIRED.md). Set `XE` to the binary path, `M` to the Ideogram manifest, `R` to a new directory and `SSIM` to the compiled SSIM executable.

```bash
node benchmarks/ablate.mjs "$XE" "$M" "$R"
node benchmarks/repeat_ablations.mjs "$XE" "$M" "$R/repeat"
node benchmarks/perceptual.mjs "$SSIM" "$R/pairs.json" "$R/scores.json"
node benchmarks/ablation_summary.mjs "$R" "$R/summary.json"
```

All holdout runs use 1024 × 1024 pixels. Each process starts with one excluded warmup. Anima uses all ten text prompts per schedule. The custom Euler grid includes both 0.751 and 0.75. The baseline uses Quality, the other two arms use the original Speed policy and INT8 without block prediction. Each FLUX.3 arm uses all five edits at 16 steps with the same cache policy. The dense arm disables tile skipping. Scores compare the same noise, prompt, sampler and sigma sequence. Differences in RGB alone do not measure instruction adherence.

Through-PNG ratios are paired by scene. The summary reports the median and median absolute deviation of the ratios across different scenes. For timing noise, the separate repeat test fixes the Anima scene and seed at the 1152 × 768 baseline. Each arm and schedule has one excluded run and five measured runs with conditioning reuse. Check the per-arm hashes before comparing timings.

The five original edit prompts occupy 31–37 non-padding tokens. A second check places the same instructions at the end of a shared neutral preamble, giving 123–129 non-padding tokens. The harness verifies the actual token IDs against CPU inspection.

```bash
node benchmarks/late_caption.mjs "$XE" "$M" "$R/late"
node benchmarks/perceptual.mjs "$SSIM" "$R/late/pairs.json" "$R/late/scores.json"
```

## B70 results, 16 December 2026

[Scene timings and perceptual scores](ablation-b70.json) cover 125 paired comparisons. [Fixed-scene repeats](ablation-repeat-b70.json) include every measured time and the repeatable RGB hashes. These are native-to-native comparisons against Quality. The table shows median seconds through PNG for ten distinct prompts per row. Similarity columns show the worst value for INT8 without block prediction against Quality.

| Euler steps | Quality | Original Speed | INT8 only | Min RGB SSIM | Min MS-SSIM | Max LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 1.486 | 1.501 | 1.357 | 0.9640 | 0.9985 | 0.0080 |
| 8 | 1.945 | 1.749 | 1.767 | 0.9789 | 0.9963 | 0.0095 |
| 10 | 2.400 | 2.154 | 2.176 | 0.9810 | 0.9967 | 0.0072 |
| 12 | 2.871 | 2.558 | 2.576 | 0.9874 | 0.9979 | 0.0048 |
| 16 | 3.790 | 3.775 | 3.391 | 0.9911 | 0.9988 | 0.0035 |
| Custom grid | 2.415 | 2.418 | 2.125 | 0.9921 | 0.9978 | 0.0052 |

On the fixed scene the 6-step median fell from 1.25349 to 1.12893 seconds (1.110×). At 16 steps it fell from 3.17890 to 2.81943 seconds (1.127×). Median absolute deviations were at most 0.0031 seconds across those four arms. The default adds only these two Simple schedules. The custom grid is a single example, so custom schedules still require an explicit trial. For 8–12 steps the original predictor saved 23–27 ms on the fixed scene relative to INT8 alone, above the largest 4.7 ms median absolute deviation.

Visual inspection of the lowest SSIM and highest LPIPS cases found differences in the fine strands of braided wire at six steps and in the checkered cloth and cup highlights at eight steps. The number, order and colors of the cups were preserved. The jellyfish, rabbit and arch scenes retained the main shapes and placement. The lightbox is a poor OCR control. All three ten-step variants visibly read “LUNNA” with a small 24 even though OCR returned different strings. The custom schedule omitted the number in all three images. Similarity to Quality does not guarantee correct spelling.

### FLUX.3 edit review

On the original edits selective attention took a median 4.293 s versus 4.360 s dense. The paired median factor was 1.016× with a ratio MAD of 0.00075. The worst RGB SSIM was 0.9978. Both paths made the crescent, green checks, reflection and starry window. Both added a highlight to the fruit but missed its second leaf.

On the [longer captions](ablation-late-b70.json), both paths drew stars only in the top two panes and gave the fruit three leaves. The water and sky shades changed between kernels in the sail and window cases. Both kept the reflection, crescent and green checks. The worst RGB SSIM was 0.9895 for the window. In these five matched pairs there was no additional instruction failure unique to the selective kernel. The default stays unchanged. These cases cannot establish equivalence for arbitrary edits.

Verify the selected policy against both measured arms using the same build.

```bash
"$XE" generate "$M" @embedded "$R/validated" --jobs "$R/anima-matrix.json" --mode speed
node benchmarks/check_ablation_policy.mjs "$R" "$R/validated"
```
