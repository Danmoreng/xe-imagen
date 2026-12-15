# Shared Speed kernels on the Intel Arc Pro B70

15 December 2026 · [Individual timings and RGB hashes](shared-speed-b70.json) · [Earlier seven-scene study](STAGED-QK.md)

| Workload | Previous (s) | Updated (s) | Time saved |
| --- | ---: | ---: | ---: |
| Ideogram 4.6 Dev | 11.896 | 11.772 | 1.05% |
| FLUX.3 Klein | 8.228 | 7.990 | 2.88% |
| FLUX.3 Klein reference edit | 17.854 | 17.476 | 2.12% |

Every decoded RGB image matched the previous native Speed build byte for byte, including the warm-up images. This comparison checks for changes relative to the installed version. It does not measure agreement with ComfyUI. The profile, seeds, initial noise, evaluation schedules, block counts and reference resolution were held fixed. No change was made to Quality or Anima sampling.

## Measurement

Each text suite used two runs per build. A fresh process generated the [showcase prompts](showcase.json) in this order.

1. Cliffs at 768 × 512 loaded the model. This image was excluded from the warm average.
2. Radio at 1152 × 768 and Summit at 768 × 1152 exercised the shorter sequences.
3. Canal at 1920 × 1280 exercised the packed attention paths.

Ideogram used 12 Euler steps with Ideogram4. FLUX used 16 Euler steps with Simple. Each mean covers six warm images through PNG output. The reference edit used the [fullcoat input](speed-kernels-b70.json) at 1280 × 1920 with all 9,600 reference positions and 11 reference cache hits. Each of the two edit runs per build included process-local setup and model loading. Times come from the engine's `through_png_s` field. Percentages use the unrounded means.

For the first text comparison the process order was previous, grouped, grouped, previous. The grouped build changed only the standalone H256 quantizer. We then measured two runs with the FLUX update and two more with the Ideogram update included. The edit order was previous, FLUX update twice, previous, final twice. These are small samples. Sub-percent changes in end-to-end timing are sensitive to run order and device clocks.

## What carried over

Both models rotate three 256-channel Hadamard panels per 16-lane subgroup before computing the shared row maximum. This uses one synchronization across the row and reduces the number of subgroup maxima. The engine reuses the same kernel for projection widths of 3072, 4608, 9216 and 12288. The checkpoint format and rounding rules are unchanged.

FLUX also updates the residual and prepares the next block with 2D reads and writes. The kernel views 3072 channels as 12 rows of 256 BF16 values. Pairing adjacent rows in local memory lets the quantizer fetch its input in blocks while retaining the original FP32 sum and sum-of-squares order.

Ideogram keeps its original 16-subgroup RMS reduction. Two of those subgroups each handle a second H256 panel in the following quantization, removing two subgroups that would otherwise wait during normalization.

In separate GPU profiles of Canal, the standalone quantization kernels took 45.3 → 27.9 ms per evaluation on FLUX and 54.5 → 35.5 ms on Ideogram. The fused FLUX update took 54.9 → 19.4 ms. The corresponding Ideogram normalization and quantization step took 96.5 → 65.2 ms. These are means over evaluations 2–3 of FLUX and 2–6 of Ideogram. Profiling was disabled for the full images.

We also tried prepacking BF16 values for attention. The extra pass slowed longer sequences in the isolated test. Both models retain their existing attention order, reference handling and prediction policy.
