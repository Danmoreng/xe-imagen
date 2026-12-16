# B70 numerical regression checks

The reference inputs and original RGB digests live in [the frozen fixture](../tests/fixtures/b70.json).
The new kernels change the reduction order in two places.

- The VAE computes centered second moments for each strip and merges them about the group mean. A single BF16 step on a 4096 background now gives a nonzero variance even with a partial final strip.
- FLUX.3 accumulates squared deviations from the row mean in FP32, including in the fused residual update. This affects the diffusion trajectory as well as the final pixels.

All other individual changes were checked separately with the layout suite and affected B70 renders. The compiler reported zero spills for both Battlemage targets. Only the B70 ran these kernels. Anima's largest frame has 471,859,200 elements. Its compile-time bound protects signed element indices. At 4096 square the VAE can reach 2,147,483,648 elements and uses widened address calculations.

## Conversion probe

The B70 test used 1024 × 2048 × 2048 BF16 GEMM, zero-filled operands, three warmups and 15 rotating batches of 100 launches. The median time per launch was 93.539 µs with the original conversion, 98.937 µs with explicit NaN handling and 92.474 µs with the native conversion. All three builds used 256 GRFs. This measures one GEMM and does not establish an end-to-end speedup.

The native instruction matched the host for 393,216 inputs, including NaN payloads. The GPU layout test repeats the comparison via `id46_magic_cast` with every high word and low words 0, 1, 0x7fff, 0x8000, 0x8001 and 0xffff.

## Reduction cost

B70 medians in µs for 15 alternating batches of 20 dispatches after three warmups. The VAE uses 1152 × 768 × 128, FLUX.3 uses 4096 rows of 3072 elements, and the inputs start at zero. These timings compare the complete kernel sets.

| Kernel | Original | Updated |
| --- | ---: | ---: |
| id46_spatial | 148.438 | 214.142 |
| id46_statistics | 12.485 | 25.767 |
| flux3_norm | 202.629 | 112.934 |
| flux3_update_quant | 140.479 | 146.926 |

The VAE spends an extra 79 µs per pair at this shape computing tile deviations and rereading partials around the group mean. The fused FLUX.3 quantizer requires a second reduction and synchronization. The standalone norm keeps twelve values per thread in registers and uses native BF16 conversion. The combined experiment cannot isolate their individual contributions.

## Quality against the original fixture

RGB SSIM uses the repository scorer, MS-SSIM uses pytorch-msssim 1.0.0 with five scales, and LPIPS uses 0.1.4 with SqueezeNet v0.1. Both learned and multiscale comparisons use the full RGB images, normalized to the ranges expected by each model.

| Render | SSIM | MS-SSIM | LPIPS |
| --- | ---: | ---: | ---: |
| anima-quality | 1.000000 | 1.000000 | 0.000000 |
| anima-speed | 1.000000 | 1.000000 | 0.000000 |
| flux3-quality | 0.998375 | 0.999603 | 0.000594 |
| flux3-speed | 0.995575 | 0.998259 | 0.001619 |
| ideogram-quality | 0.999281 | 0.999900 | 0.000291 |
| ideogram-speed | 0.999281 | 0.999901 | 0.000306 |

Two independent B70 runs agreed on every decoded RGB digest and noise digest. The largest changes in both profiles were in the FLUX.3 radio. At full resolution the strap attachment and grille texture differ slightly, particularly in Speed. The display still reads “FM 87.5”. The silhouette, framing and lighting are preserved. This comparison covers only the six frozen renders.
