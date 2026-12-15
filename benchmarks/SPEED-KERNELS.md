# Speed kernel measurements on the Intel Arc Pro B70

15 December 2026 · [Timings and decoded RGB hashes](speed-kernels-b70.json) · [Text prompts](showcase.json) · [Earlier image pairs](SHOWCASE.md)

See the [subsequent XMX and VAE study](XMX-PROJECTIONS.md) for updated Speed measurements.

## End-to-end results

The table uses fresh processes with verified model files in the OS cache. Times include device setup, model transfer, sampling, VAE decoding and writing the PNG. The same-day controls use the previous Speed binary from `75bf338`. Its engine and kernels are unchanged in `c2eae56`. The ComfyUI column uses the matching archived outputs and timing reports. Each image is 1920 × 1280 or 1280 × 1920.

| Three matched cases per row | Previous Speed | New Speed | Time saved | ComfyUI | ComfyUI SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ideogram | 26.04 s | 25.03 s | 3.9% | 51.21 s | 0.8797 |
| FLUX.3 | 18.58 s | 17.77 s | 4.4% | 35.85 s | 0.9851 |
| FLUX.3 · full reference | 17.67 s | 16.82 s | 4.8% | 77.04 s | 0.9593 |

All 19 Speed renders matched the previous native RGB pixels exactly. That also preserves three Ideogram differences from ComfyUI. The canal, terraces and summit remain below 0.95 RGB SSIM. An identical native image establishes stability relative to the old engine. It does not establish agreement between different implementations.

Across all seven text prompts, Ideogram averaged 25.05 s and FLUX.3 averaged 17.78 s. The three full-reference edits averaged 16.82 s. Reaching the 15 s, 10 s and 10 s goals would require another 10.05 s, 7.78 s and 6.82 s respectively. Sampling alone still takes longer than each target.

## All scenes

Only nine of these cases have a same-day control. Each model uses its own ComfyUI reference. SSIM below compares the original, unscaled PNGs using [the RGB metric](ssim.cpp).

| Case | Control (s) | Speed (s) | ComfyUI (s) | SSIM vs ComfyUI | SSIM vs native |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ideogram · canal | 26.16 | 25.14 | 51.16 | 0.8598 | 1.0000 |
| Ideogram · radio | 25.83 | 24.97 | 51.40 | 0.9857 | 1.0000 |
| Ideogram · cliffs | — | 25.03 | 51.11 | 0.9829 | 1.0000 |
| Ideogram · terraces | — | 25.05 | 51.13 | 0.9331 | 1.0000 |
| Ideogram · forest | — | 25.11 | 51.10 | 0.9847 | 1.0000 |
| Ideogram · ferry | — | 25.08 | 51.26 | 0.9655 | 1.0000 |
| Ideogram · summit | 26.13 | 24.97 | 51.08 | 0.7937 | 1.0000 |
| **Ideogram mean** | — | **25.05** | 51.18 | 0.9293 | 1.0000 |
| FLUX.3 · canal | 18.60 | 17.78 | 35.87 | 0.9864 | 1.0000 |
| FLUX.3 · radio | 18.54 | 17.76 | 35.88 | 0.9744 | 1.0000 |
| FLUX.3 · cliffs | — | 17.77 | 35.82 | 0.9916 | 1.0000 |
| FLUX.3 · terraces | — | 17.80 | 35.77 | 0.9830 | 1.0000 |
| FLUX.3 · forest | — | 17.78 | 35.80 | 0.9934 | 1.0000 |
| FLUX.3 · ferry | — | 17.77 | 35.76 | 0.9810 | 1.0000 |
| FLUX.3 · summit | 18.59 | 17.77 | 35.81 | 0.9946 | 1.0000 |
| **FLUX.3 mean** | — | **17.78** | 35.82 | 0.9864 | 1.0000 |
| FLUX.3 · full reference · fullcoat | 17.69 | 16.83 | 77.10 | 0.9647 | 1.0000 |
| FLUX.3 · full reference · snow | 17.72 | 16.90 | 77.23 | 0.9527 | 1.0000 |
| FLUX.3 · full reference · portrait | 17.60 | 16.74 | 76.78 | 0.9604 | 1.0000 |
| **FLUX.3 · full reference mean** | — | **16.82** | 77.04 | 0.9593 | 1.0000 |
| FLUX.3 · two references · travel | — | 18.71 | 63.21 | 0.9670 | 1.0000 |
| FLUX.3 · two references · wash | — | 16.67 | 55.83 | 0.9634 | 1.0000 |
| **FLUX.3 · two references mean** | — | **17.69** | 59.52 | 0.9652 | 1.0000 |

The three single-image edits keep all 9,600 reference tokens. The beach and portrait composites use two smaller references each. Neither the number of reference tokens nor the refresh schedule changed.

## What changed

### 1. XMX attention

The packed FLUX path now uses both halves of a 16-query subgroup. Two independent eight-row softmax accumulators share the same K/V panels. Each workgroup handles up to 512 queries, and the 16-key accumulation order stays intact. The packed edit kernel reads a whole subgroup of key scales at once. The existing guarded tile cutoff is unchanged. For Ideogram BF16 Speed, 32 subgroups now stage two panels for 256 queries. Quality and long-context Ideogram INT8 keep their original group sizes. V stays BF16 throughout the benchmark.

The second radio step took about 500 ms in FLUX attention before the change and 447 ms in the combined prototype. Full-size coat attention took 1,485 ms and 1,362 ms. An earlier two-query-group prototype with half as many subgroups had little effect on edit time. Removing K/V prefetch made Ideogram attention slower, from about 962 to 1,110 ms. Unrolling the panel loop two or four times produced no clear win.

### 2. INT8 matrix multiplication

The starting projection matched the local xe-serve `qwen4_i8_row_w8a8_prefill` at `7690b24`. We tested 64, 128 and 256 activation rows per workgroup, L2 panels of 2 to 64 workgroups and prefetch distances from two to eight K32 blocks. The selected kernel keeps each subgroup at 64 × 32, prefetches the next K64 once and uses 256 rows on long sequences. It broadcasts row scales from four SIMD16 loads, converts to BF16 with Xe2 round-to-nearest-even instructions and clips partial rows with 2D stores. The gate/up kernel uses the same shorter prefetch distance.

With the original attention code, the new stores and shorter prefetch cut projection time on the second radio step from 431 to 416 ms for Ideogram and from 198 to 187 ms for FLUX. The 64-row trial took 654 and 254 ms. A 64-workgroup panel hurt both models. The eight-workgroup panel was retained. Both Battlemage targets passed the kernel metadata check for register spills.

### 3. Fewer reads and writes between blocks

A FLUX joint block can update the BF16 residual, compute the next LayerNorm statistics and quantize the modulated input in one launch. The workgroup retains the rounded residual in local memory. This removes 27 launches on a full evaluation. A predicted residual interrupts the chain and the final block has no successor. The isolated fused prototype took 989 ms on the second radio step versus 996 ms for a nearby control. The incremental gain in the combined kernel was small and within timing variation. Eliminating a barrier alone or vectorizing the modulation loads alone did not materially improve elapsed time.

### 4. Prepared weights

The VNNI format stays byte-identical. An Intel 2D transpose reads 16 output channels at a time, then a subgroup writes a contiguous block. A checkpoint-free test compared every packed dword with the CPU permutation and timed 80 launches per shape. Across two runs, the 13,824 × 4,608 projection took 550–598 µs using scalar stores and 238 µs with the tiled transpose. The 18,432 × 3,072 projection fell from 483–484 to 210–211 µs. Packing is only part of startup and does not recur on each sampling step.

The optional Ideogram file cache needed about 8.1 GiB of extra storage. A one-step process took 3.48–3.63 s without it, 7.83 s when populating it and 4.15–5.05 s on hits. These are elapsed probe times, separate from the PNG results. The default continues to prepare weights on the GPU. The packer has a new entry point and a required workgroup size so stale launch geometry cannot silently bind to it.

### 5. Full-resolution FLUX references

For packed joint attention, a refresh stores the exact INT8 key bytes consumed by XMX, the per-head FP32 scales and the BF16 values. Hits restore them during packing. Caption queries retain their original rotary positions even though they now follow the image directly. Short BF16 contexts still use the original cache. The key/value storage per reference token per cached block fell from 12,288 to 9,312 bytes. On the coat case the total cache including residuals fell from 355,860,480 to 298,721,280 bytes. The third step went from approximately 218 to 206 ms in the combined probe. The packed cache alone saved about 1 ms on that hit. Most of the speedup came from attention on full evaluations.

## Precision experiments kept out of the default

At this resolution, forcing INT8 Q/K for all Ideogram steps reduced end-to-end time to roughly 23.3 s. SSIM against the original native output fell to 0.8880 on the summit and 0.8951 on the canal. Using BF16 for the first six steps and INT8 thereafter gave 0.9961 native SSIM on the canal, but ComfyUI SSIM slipped from 0.859801 to 0.859353. Switching after three or four steps also lost ground on the canal. After seven steps the summit slipped from 0.793681 to 0.793646. These small changes are not evidence of a perceptible loss. They failed the conservative rule against regressing existing outliers. No new quantization threshold or sampler setting was shipped.

## Reproduction and limits

Use the [seven-scene procedure](SHOWCASE.md#reproduce-the-benchmark) with Speed in both builds. Use a single-job JSON file per process, the same verified model manifests and a warm OS file cache for the active model. The nine controls were interleaved by case. Radio, canal, winter canal and headband ran the control first. Summit and coat ran the candidate first. Each configuration has one observation per case. Driver, power and host cache variation can affect the measurements.

The [raw results](speed-kernels-b70.json) distinguish the archived native run, same-day control and candidate. For each edit they include the prompt, seed and digests of the required source images. Source PNGs and model weights are not bundled. Exact edit reproduction requires matching input bytes. Runs used CFG 1, denoise 1 and Euler with the full schedule, 12 Ideogram4 steps for Ideogram or 16 Simple steps for FLUX. The Ideogram adaptive cache was off. The FLUX edit cache followed the existing Speed policy.

For a short probe with an existing radio job, run the following command. The count limits the number of evaluations measured and preserves the original schedule. For a cached FLUX edit, pass its job file and a count of three to include the first hit on a single full-size reference.

```sh
XE_SERVE_TS_PROFILE=1 build/xe-imagen bench-sampling "$M" @embedded 2 \
  --jobs radio.json --mode speed
```

Compare `latent_sha256` for like-for-like probes. These measurements omit setup and image decoding. Independent kernel timings cannot be added to predict the final wall time. To check the packed weights, fused updates and attention without model files, build and run the GPU test on an idle supported device.

```sh
cmake --build build --target test_imagegen_layout_gpu
build/test_imagegen_layout_gpu kernels --qkv-w8a8
```

## Remaining performance gap

For FLUX text-to-image, 16 repetitions of a representative 447 ms attention pass would account for about 7.15 s of a 17.78 s render. Even removing that entire cost in this estimate leaves about 10.63 s. The actual work varies by step, but a ten-second target calls for faster projections and decoder or loading improvements as well. A cache hit is much faster than a refresh, so future work on edits should measure both. Relaxing refresh criteria changes pixels and needs separate validation.
