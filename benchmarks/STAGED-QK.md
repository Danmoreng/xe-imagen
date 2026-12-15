# Staged Q/K in Ideogram Speed

15 December 2026 · Intel Arc Pro B70 · [Timings and RGB hashes](staged-qk-b70.json) · [Earlier XMX experiments](XMX-PROJECTIONS.md)

## Time through PNG

The target was a further 10% reduction in mean elapsed time relative to `806447d` for each workload. The comparison includes the [changes in `5e8a861`](XMX-PROJECTIONS.md) and the additional changes described below. Each row uses the same three inputs in both binaries. Savings are computed from the unrounded means.

| Speed workload | 806447d | Current | Time saved | ComfyUI | SSIM vs ComfyUI | SSIM vs 806447d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ideogram | 25.15 s | 22.21 s | 11.71% | 51.21 s | 0.8807 | 0.9906 |
| FLUX.3 | 17.76 s | 15.81 s | 10.97% | 35.85 s | 0.9851 | 1.0000 |
| FLUX.3 edit | 16.83 s | 14.85 s | 11.79% | 77.04 s | 0.9593 | 1.0000 |

Across **all seven** prompts per model, Ideogram averaged **22.19 s** and FLUX.3 averaged **15.81 s**. Two further FLUX.3 edits with two references averaged **15.87 s**. The longer-term targets of 15 s for Ideogram, 10 s for FLUX.3 and 10 s for single-reference edits would require saving another **7.19 s**, **5.81 s** and **4.85 s**, respectively. These gaps use all seven text cases and all three single-reference edits.

For context, the [intermediate study](XMX-PROJECTIONS.md) measured 24.02 s, 15.83 s and 14.89 s on the same three groups. The new attention policy affects Ideogram. Most of the FLUX.3 gain over `806447d` came from the earlier work on shared K/V reads, VAE convolutions and transfers. The intermediate measurements came from a separate run.

## What changed

### Attention

The new [matrix multiplication prototypes](XMX-PROJECTIONS.md#large-projection-experiments) failed to beat the existing W8A8 projection. Attention still took about half of an Ideogram evaluation. The new path reduces its cost **after the early high-noise evaluations**. It runs all 34 transformer blocks and attends to the entire sequence on every evaluation.

At 8,192–16,383 joint positions, Speed uses BF16 Q/K while the evaluation sigma is above 0.95. At or below that threshold it applies a normalized eight-point Walsh–Hadamard transform to Q and K after rotary embedding. Each lane combines channels in registers. Applying the same orthogonal transform to both vectors preserves their dot product before quantization. It can spread a large channel value across several channels, reducing the effect of rounding.

For each token and head, the packer rounds a 256-channel vector `x` to signed INT8 codes `c` using its absolute maximum. It then fits the scale as `dot(x,c) / dot(c,c)`, retaining the original positive scale for all-zero codes. XMX computes the Q/K dot products. The attention kernel restores the fitted scales before softmax. **V stays BF16.** The packer uses the existing FFN workspace. Neither the sampled noise nor the schedule changes.

Only uncached Ideogram text-to-image jobs with Euler, Ideogram4, at least 12 steps, CFG 1 and full denoise use this switch. The default 12-step schedule runs four BF16 evaluations followed by eight with INT8 Q/K. Shorter sequences, other sampling settings, references, edits and Quality keep their previous policy. At 16,384 positions and above, the existing long-sequence Speed path still packs Q/K without this transform.

A six-evaluation radio probe at 9,804 positions measured **939 ms** in BF16 attention on evaluation four and **648 ms** in INT8 attention plus **53 ms** for the fused rotation and packing on evaluation five. The full steps took 1,853 and 1,626 ms respectively. The fused and separate packers returned identical latent hashes after six evaluations. Both GPU builds compiled without register spills. These within-run timings illustrate the switch. The full paired runs above measure the net effect.

On evaluation six, W8A8 projections took 428 ms, the gate/up projection 344 ms and attention 654 ms out of 1,640 ms. With 9,804 rows, 34 blocks, hidden width 4,608 and FFN width 12,288, the three linear products (QKV, attention output and FFN down) do 94.37 trillion integer operations per evaluation. Gate and up add 75.50 trillion. Counting one multiply-add as two operations and excluding padded rows gives **220.4 and 219.6 effective TOPS**, respectively, with the epilogues included in elapsed time. These rates describe this workload. Hardware peak throughput can differ.

At that rate the two groups account for roughly 9.3 s across twelve evaluations. Even doubling both rates in isolation would save only about 4.6 s. To close the full gap to 15 s through projections alone would take around a 4.5× rate increase. This estimate assumes constant costs elsewhere and extrapolates one evaluation. It motivates further work on both attention and projections.

### Tokenizer

The loader verifies the same pinned files and builds the byte vocabulary directly from the ordered merge rules. This avoids parsing a second large JSON tree. We checked the decoded bytes of all 151,643 base tokens against a digest derived from the vocabulary and compared 2,048 tokenization probes with the previous implementation. All outputs matched. In the paired Ideogram runs, mean tokenizer initialization fell from 133 ms to 48 ms. A resident process pays this cost only when it initializes the tokenizer.

### Calibration and limits

We used the three known Ideogram outliers and the radio for calibration. We screened 18 variants with five initial BF16 evaluations and four more with four initial BF16 evaluations, stopping a trial on its first failed case. Examples below show the change in RGB SSIM against ComfyUI relative to the old Speed image. A dash means that the trial stopped before that case.

| Transform | Initial BF16 evaluations | Canal | Summit | Terraces |
| --- | ---: | ---: | ---: | ---: |
| 256 channels | 5 | +0.000191 | -0.000147 | +0.001352 |
| 16 channels, fitted scale | 5 | +0.000591 | -0.000042 | +0.001287 |
| 8 channels, fitted scale | 5 | +0.000063 | -0.000040 | +0.000162 |
| 16 channels | 4 | -0.001950 | +0.000990 | +0.000726 |
| 4 channels | 4 | — | +0.000317 | -0.000568 |
| 8 channels, fitted scale | 4 | +0.002742 | +0.000186 | +0.000976 |

We selected one policy for the whole eligible range. The selection used these particular images, so small positive changes on them should be interpreted cautiously. The cliffs, forest and ferry were held out of this tuning round. Their minimum SSIM was **0.9962** against the old Speed images and **0.9649** against ComfyUI.

## All scenes

The acceptance rule requires at least 0.95 RGB SSIM against the previous native output. Against ComfyUI it requires at least 0.95 for cases previously at or above 0.95, with no further drop on existing outliers. **The canal, summit and terraces still fall below 0.95 against ComfyUI.** All twelve FLUX.3 images retained their original native RGB hashes. SSIM measures pixel structure and cannot establish aesthetic quality or prompt adherence.

| Case | 806447d (s) | Current (s) | ComfyUI (s) | Previous SSIM vs ComfyUI | Current SSIM vs ComfyUI | SSIM vs 806447d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ideogram · canal | 25.29 | 22.20 | 51.16 | 0.859801 | 0.862543 | 0.979279 |
| Ideogram · radio | 25.08 | 22.25 | 51.40 | 0.985685 | 0.985577 | 0.997020 |
| Ideogram · cliffs | — | 22.15 | 51.11 | 0.982921 | 0.983262 | 0.997628 |
| Ideogram · terraces | — | 22.22 | 51.13 | 0.933064 | 0.934040 | 0.989281 |
| Ideogram · forest | — | 22.17 | 51.10 | 0.984727 | 0.985496 | 0.996195 |
| Ideogram · ferry | — | 22.18 | 51.26 | 0.965469 | 0.964868 | 0.997491 |
| Ideogram · summit | 25.10 | 22.18 | 51.08 | 0.793681 | 0.793867 | 0.995407 |
| FLUX.3 · canal | 17.80 | 15.84 | 35.87 | 0.986370 | 0.986370 | 1.000000 |
| FLUX.3 · radio | 17.70 | 15.79 | 35.88 | 0.974440 | 0.974440 | 1.000000 |
| FLUX.3 · cliffs | — | 15.80 | 35.82 | 0.991601 | 0.991601 | 1.000000 |
| FLUX.3 · terraces | — | 15.80 | 35.77 | 0.982987 | 0.982987 | 1.000000 |
| FLUX.3 · forest | — | 15.85 | 35.80 | 0.993441 | 0.993441 | 1.000000 |
| FLUX.3 · ferry | — | 15.81 | 35.76 | 0.981001 | 0.981001 | 1.000000 |
| FLUX.3 · summit | 17.77 | 15.80 | 35.81 | 0.994617 | 0.994617 | 1.000000 |
| FLUX.3 edit · fullcoat | 16.83 | 14.86 | 77.10 | 0.964703 | 0.964703 | 1.000000 |
| FLUX.3 edit · snow | 16.93 | 14.92 | 77.23 | 0.952740 | 0.952740 | 1.000000 |
| FLUX.3 edit · portrait | 16.74 | 14.76 | 76.78 | 0.960372 | 0.960372 | 1.000000 |
| FLUX.3 two references · travel | — | 16.83 | 63.21 | 0.967044 | 0.967044 | 1.000000 |
| FLUX.3 two references · wash | — | 14.91 | 55.83 | 0.963354 | 0.963354 | 1.000000 |

## Reproduction

Use the [showcase procedure](SHOWCASE.md#reproduce-the-benchmark), [text jobs](showcase.json) and [edit input descriptions and digests](speed-kernels-b70.json). Exact reproduction of the edits requires the original reference PNGs. Each job runs in a fresh process with verified weights in the OS file cache. Sum `results[0].through_png_s` and `(preflight_ms + device_setup_ms) / 1000`. FLUX.3 already includes device setup in its load time, so use zero for the missing field. Timing ends at PNG output and excludes SSIM measurement. We used one run per case per binary. Radio, canal, snow and portrait ran the control first. Summit and fullcoat ran the candidate first. A dash marks an untimed control. Power, driver and host variability can affect small differences.

We checked matching prompts, token IDs, noise, dimensions, seeds, schedules, model settings and reference usage. Both models used 1920 × 1280 or 1280 × 1920, Euler, CFG 1 and denoise 1. Ideogram used 12 Ideogram4 steps with reuse off. FLUX.3 used 16 Simple steps with the existing Speed cache policy and full-size references. We recomputed [RGB SSIM](ssim.cpp) using the original full-resolution native and matched ComfyUI PNGs. ComfyUI timings and images are from 14 December.

For the short probe, point `M` at the verified manifest and run these commands from the repository root. Compare `staged_qk_steps`, `int8_value` and `latent_sha256` in the output. The probe preserves the full schedule and stops after the sixth evaluation.

```sh
jq '[.[] | select(.name == "radio") | . + {steps: 12, sampler: "euler", scheduler: "ideogram4"}]' benchmarks/showcase.json > radio.json
XE_SERVE_TS_PROFILE=1 build/xe-imagen bench-sampling "$M" @embedded 6 --jobs radio.json --mode speed
XE_IMAGEGEN_NO_ROPE_PACK=1 build/xe-imagen bench-sampling "$M" @embedded 6 --jobs radio.json --mode speed
```

Set `XE_IMAGEGEN_NO_I8_ATTN=1` in a fresh process to isolate the BF16 attention control. Use the actual `806447d` binary to reproduce the full baseline. Rebuild the comparison charts with `node benchmarks/showcase.mjs`.
