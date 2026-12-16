# Anima contraction order on the B70

**Keep split-K.** The uniform implementation did not demonstrate a repeatable speedup outside run-to-run variation. Its image differences can affect requested objects. The production dispatcher retains the original contraction order. The temporary experiment is archived at commit `229496d`.

## Paired timings

Each of five rounds launched fresh processes in alternating order. Cold measures the first image, including loading, with the system page cache left intact. Warm measures mean time through PNG for the 11 benchmark scenes and 10 held-out prompts per process. The table shows medians across the five rounds in seconds per image. All 440 outputs completed, with matching noise between arms and stable RGB hashes across repeats within each arm. The split-K observatory scene matched both frozen RGB hashes.

| Profile | Cold split-K | Cold uniform | Warm split-K | Warm uniform |
| --- | ---: | ---: | ---: | ---: |
| Quality | 2.64069 | 2.63516 | 2.03325 | 2.03276 |
| Speed | 2.64253 | 2.64187 | 1.80063 | 1.79848 |

Warm Speed paired latency changes ranged from −0.167% to +0.020%. The 2.16 ms difference between medians is smaller than the 3.27 ms range of the control rounds. Quality changes also crossed zero.

## Image checks

The [results](anima-gemm-b70.json) include per-round timings, per-scene RGB metrics and the text checks. Each of the 42 distinct warm pairs was scored once. Median SSIM / MS-SSIM / LPIPS (SqueezeNet) was 0.970 / 0.992 / 0.013 for Quality and 0.966 / 0.992 / 0.013 for Speed.

The worst pair in both modes was the cloister (`arches`). Window positions, the roof line and foreground openings changed, with MS-SSIM as low as 0.886. The Quality watch mechanism changed shape and size. In the Speed café scene, the large passing tram outside the window became a small distant vehicle. This changes a requested detail even though the cat and cup remain recognizable.

## Reproduction

Build the comparison commit and run `node benchmarks/anima_gemm.mjs BINARY MANIFEST NEW_DIRECTORY` with that binary. Use the [paired benchmark](PAIRED.md) scoring environment and run `node benchmarks/perceptual.mjs SSIM NEW_DIRECTORY/pairs.json NEW_DIRECTORY/scores.json`. From the current checkout run `node benchmarks/anima_gemm_summary.mjs NEW_DIRECTORY` to validate and aggregate the results.
