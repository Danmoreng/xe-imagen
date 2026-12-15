# XMX projections and Speed performance on the Intel Arc Pro B70

15 December 2026 · [Raw timings and RGB hashes](xmx-projections-b70.json) · [Previous kernel study](SPEED-KERNELS.md) · [Image pairs and prompts](SHOWCASE.md)

For the next round of measurements against the same baseline, see [staged Q/K in Ideogram Speed](STAGED-QK.md).

## Time through PNG

We targeted a further 10% time reduction over `806447d`. FLUX.3 reached that target for both text and single-reference editing. Ideogram still needs about 1.5 s per image to reach it. Each row compares the same three cases in both binaries at 1920 × 1280 or 1280 × 1920. Savings use the ratio of mean times.

| Speed workload | Previous | Current | Time saved | ComfyUI | RGB SSIM vs ComfyUI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ideogram | 25.06 s | 24.02 s | 4.2% | 51.21 s | 0.8797 |
| FLUX.3 | 17.64 s | 15.83 s | 10.3% | 35.85 s | 0.9851 |
| FLUX.3 edit | 16.83 s | 14.89 s | 11.5% | 77.04 s | 0.9593 |

Across **all seven** text cases, the means are 24.04 s for Ideogram and 15.85 s for FLUX.3. The two additional edits with two references average 15.97 s. The long-term targets of 15 s, 10 s and 10 s still require savings of 9.04 s, 5.85 s and 4.89 s respectively, using seven text cases per model and three single-reference edits.

### Where time changed

Times in milliseconds are means for the paired cases, previous → current. Setup, PNG output and other overhead are outside these columns. The edit encoder column can include reference processing.

| Speed workload | DiT load | Encoder | Sampling | VAE decode |
| --- | ---: | ---: | ---: | ---: |
| Ideogram | 544 → 420 | 558 → 485 | 22264 → 22256 | 1330 → 495 |
| FLUX.3 | 866 → 736 | 94 → 94 | 15069 → 14232 | 1347 → 504 |
| FLUX.3 edit | 883 → 738 | 810 → 425 | 13538 → 12970 | 1305 → 464 |

- **FLUX.3 attention.** Two groups of eight queries now share each local K **and** V read. The groups maintain independent online softmax state and independent edit masks. If only one half needs the value product, the other supplies zero probabilities. V remains BF16. The second profiled text evaluation spent about 406 ms in this kernel, down from 446 ms.
- **VAE.** The new BF16 XMX convolution reads spatial neighborhoods directly, including nearest-neighbor upsampling and stride-two cases. It projects 64 pixels into 32 output channels and folds bias and residual addition into the store. This avoids materializing a full matrix of overlapping patches. A separate path handles RGB output. Eight-row group normalization reuses parameters. In a radio probe, GPU decode went from about 1,258 ms and 3,532 launches to 432 ms and 394 launches during tuning.
- **Weight transfer.** The page-cache path uses 4 MiB transfer slices. The backing banks and direct I/O path retain their original sizes. This helps most when loading models into a new process. A resident session should not expect the same saving.

### Large projection experiments

We tested new INT8 matrix products for the transformer, including 32 × 64 and 64 × 32 subgroup tiles, different register budgets, K32/K64 staging, 2D and linear reads, workgroup ordering and prefetch distance. The [32 × 64 prototype](xmx-32x64.cl) reuses each activation panel across four independent 16-channel DPAS chains. It accepts the production packed weights. The benchmark directory keeps it out of the shipped kernel set.

| Time in the W8A8 projection kernel during the second evaluation | Existing | 32 × 64 prototype |
| --- | ---: | ---: |
| Ideogram radio | 405.5 ms | 412.7 ms |
| FLUX.3 radio | 194.7 ms | 198.0 ms |
| FLUX.3 full-reference edit | 347.9 ms | 358.1 ms |

In a synthetic sweep with 9,688 rows, the sum of mean times for four projections was 13.824 ms for the existing kernel and 13.938 ms for one 32 × 64 variant. The (output, input) dimensions were (9216, 3072), (4608, 12288), (13824, 4608) and (3072, 4608). A diagnostic that repeated register operands instead of fetching the correct next operands took 14.111 ms. That deliberately invalid calculation only tests the effect of removing loads in that loop. It cannot establish a hardware throughput limit. The current transformer projection kernel stays in production.

In the second Ideogram evaluation, attention took 933 ms, the W8A8 projections 406 ms and the fused gate/up projection 324 ms out of 1,839 ms. At 12 evaluations, saving an additional 1.5 s through projections alone would require removing roughly 17% of their combined time. Achieving it through attention alone would require about 13%. These estimates assume representative step cost. The previous [INT8 Q/K experiments](SPEED-KERNELS.md) changed existing outliers, so this run retained the attention precision policy.

### Ideogram precision and long sequences

The existing crossover is 16,384 joint positions. Below it, Speed uses BF16 Q/K. Forcing INT8 Q/K at the radio size allowed an isolated kernel comparison. The second probe evaluation took 709 ms in INT8 attention with the previous workgroup and 643 ms with two panels per bank and a subgroup peak reduction. The two INT8 paths produced the same latent digest. Wider local reads, bypassing local K or V staging and other prefetch distances failed to improve the BF16 path.

We also tried switching from BF16 to INT8 Q/K after the first five of twelve steps. V stayed BF16. These exploratory measurements use the three known outliers as calibration cases.

| Case | Time through PNG | SSIM vs previous Speed | Previous SSIM vs ComfyUI | Trial SSIM vs ComfyUI |
| --- | ---: | ---: | ---: | ---: |
| Canal | 22.35 s | 0.9900 | 0.859801 | 0.860837 |
| Summit | 22.31 s | 0.9978 | 0.793681 | 0.793752 |
| Terraces | 22.34 s | 0.9942 | 0.933064 | 0.931007 |

The terraces score dropped even when keeping the first and last blocks in BF16 (0.930881). Fitting the INT8 scale by least squares after rounding improved terraces to 0.934126 but dropped canal to 0.859081. Both tests used the same initial noise as their controls. We kept the crossover unchanged. A lower SSIM on a single case does not establish a perceptible loss, but the acceptance rule excluded further drift on existing outliers.

The final build uses the wider INT8 Q/K kernel at and above the existing crossover. A separate 1920 × 1280 Ideogram test used the snow prompt with the native canal, ferry and forest PNGs as references (7,200 reference positions) to exercise this branch. Sampling took 44.44 s with the gallery build and 42.49 s with the final build. Decoded RGB matched exactly. This is a native-only stress test, excluded from the three comparisons above.

The 19-scene table uses the gallery build (listed as `candidate` in the data). The long-sequence change affects none of those cases. We checked the final build again on the radio for each model and the single-reference coat edit. The data includes both binary digests.

## All scenes

All 19 images retained the previous native RGB hash and had zero mean absolute pixel error. The ComfyUI comparison still has three Ideogram cases below 0.95 SSIM (canal, terraces and summit). Their scores are unchanged. SSIM measures pixel structure, not artistic quality. A dash means the previous binary was not timed again for that case.

| Case | Previous (s) | Current (s) | ComfyUI (s) | SSIM vs ComfyUI | SSIM vs native |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ideogram · canal | 25.12 | 24.09 | 51.16 | 0.8598 | 1.0000 |
| Ideogram · radio | 25.01 | 23.99 | 51.40 | 0.9857 | 1.0000 |
| Ideogram · cliffs | — | 24.04 | 51.11 | 0.9829 | 1.0000 |
| Ideogram · terraces | — | 24.02 | 51.13 | 0.9331 | 1.0000 |
| Ideogram · forest | — | 24.05 | 51.10 | 0.9847 | 1.0000 |
| Ideogram · ferry | — | 24.10 | 51.26 | 0.9655 | 1.0000 |
| Ideogram · summit | 25.05 | 23.97 | 51.08 | 0.7937 | 1.0000 |
| FLUX.3 · canal | 17.72 | 15.85 | 35.87 | 0.9864 | 1.0000 |
| FLUX.3 · radio | 17.56 | 15.79 | 35.88 | 0.9744 | 1.0000 |
| FLUX.3 · cliffs | — | 15.85 | 35.82 | 0.9916 | 1.0000 |
| FLUX.3 · terraces | — | 15.86 | 35.77 | 0.9830 | 1.0000 |
| FLUX.3 · forest | — | 15.90 | 35.80 | 0.9934 | 1.0000 |
| FLUX.3 · ferry | — | 15.88 | 35.76 | 0.9810 | 1.0000 |
| FLUX.3 · summit | 17.63 | 15.83 | 35.81 | 0.9946 | 1.0000 |
| FLUX.3 edit · fullcoat | 16.81 | 14.81 | 77.10 | 0.9647 | 1.0000 |
| FLUX.3 edit · snow | 16.91 | 14.99 | 77.23 | 0.9527 | 1.0000 |
| FLUX.3 edit · portrait | 16.76 | 14.87 | 76.78 | 0.9604 | 1.0000 |
| FLUX.3 two references · travel | — | 16.96 | 63.21 | 0.9670 | 1.0000 |
| FLUX.3 two references · wash | — | 14.98 | 55.83 | 0.9634 | 1.0000 |

## Reproduction

Follow the [showcase procedure](SHOWCASE.md#reproduce-the-benchmark) with the [text jobs](showcase.json) and the [edit inputs and digests](speed-kernels-b70.json). Exact edit reproduction requires the original source PNGs. Each native run uses a fresh process, verified weights in the OS file cache, and elapsed time from setup through PNG. Each paired case ran once per binary. Radio, canal, snow and portrait ran the control first. Summit and fullcoat ran the candidate first. Small differences can reflect power, driver or host variation. ComfyUI timings and reference images are archived from 14 December. We recomputed [RGB SSIM](ssim.cpp) from the original PNGs.

Both models use Euler, CFG 1, denoise 1 and BF16 V. Ideogram uses 12 Ideogram4 steps with adaptive caching off. FLUX.3 uses 16 Simple steps with the existing Speed cache policy and full-size references. The comparisons check prompt tokens, noise hashes, schedules, model settings and reference usage. Short profiles time only the first evaluations on the original schedule. They exclude loading and final decoding.

To reproduce the experimental projection on G31 after a native build, use a separate kernel directory on an idle GPU. Check the kernel against the GPU test first. Set `M` to the verified manifest and use a single radio job as described in the [previous study](SPEED-KERNELS.md). Repeat the probe with `@embedded` for the production control.

```sh
tmp=$(mktemp -d)
cp kernels/*_g31.bin "$tmp/"
ocloc compile -file benchmarks/xmx-32x64.cl -device bmg_g31 -64 --format zebin \
  -output qwen4_i8_tiers_bmg_g31 -output_no_suffix -out_dir "$tmp" \
  -options '-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -ze-opt-large-register-file'
cmake --build build --target test_imagegen_layout_gpu
build/test_imagegen_layout_gpu "$tmp" --qkv-w8a8
XE_SERVE_TS_PROFILE=1 build/xe-imagen bench-sampling "$M" "$tmp" 2 \
  --jobs radio.json --mode speed
```
