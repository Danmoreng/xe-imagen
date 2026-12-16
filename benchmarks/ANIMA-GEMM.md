# Anima contraction order on the B70

**Keep split-K.** The uniform implementation did not demonstrate a repeatable speedup outside run-to-run variation. Visual inspection showed composition changes in individual scenes. The production dispatcher retains the original contraction order. The temporary experiment is archived at commit `229496d`.

## Paired timings

Each of five rounds launched fresh processes in alternating order. Cold measures the first image, including loading, with the system page cache left intact. Warm measures mean time through PNG for the 11 benchmark scenes and 10 held-out prompts per process. The table shows medians across the five rounds in seconds per image. All 440 outputs completed, with matching noise between arms and stable RGB hashes across repeats within each arm. The split-K observatory scene matched both frozen RGB hashes.

| Profile | Cold split-K | Cold uniform | Warm split-K | Warm uniform |
| --- | ---: | ---: | ---: | ---: |
| Quality | 2.64069 | 2.63516 | 2.03325 | 2.03276 |
| Speed | 2.64253 | 2.64187 | 1.80063 | 1.79848 |

Warm Speed paired latency changes ranged from −0.167% to +0.020%. The 2.16 ms difference between medians is smaller than the 3.27 ms range of the control rounds. Quality changes also crossed zero.

## Image checks

The [results](anima-gemm-b70.json) include per-round timings, per-scene RGB metrics and the text checks. Each of the 42 distinct warm pairs was scored once. Median SSIM / MS-SSIM / LPIPS (SqueezeNet) was 0.970 / 0.992 / 0.013 for Quality and 0.966 / 0.992 / 0.013 for Speed.

The worst pair in both modes was the cloister (`arches`). Window positions, the roof line and foreground openings changed, with MS-SSIM as low as 0.886. The Quality watch mechanism changed shape and size. In the Speed café scene, the large passing tram outside the window became a small distant vehicle. The cat and cup remain recognizable. This single observation cannot establish an overall change in prompt adherence.

## Reproduction

Build the comparison commit and run `node benchmarks/anima_gemm.mjs BINARY MANIFEST NEW_DIRECTORY` with that binary. Use the [paired benchmark](PAIRED.md) scoring environment and run `node benchmarks/perceptual.mjs SSIM NEW_DIRECTORY/pairs.json NEW_DIRECTORY/scores.json`. From the current checkout run `node benchmarks/anima_gemm_summary.mjs NEW_DIRECTORY` to validate and aggregate the results.

## Stage 8b · Isolated BF16 MLP output projection

The earlier switch also changed small projections. Only five of its 21 warm scenes exercised split-K on the wide MLP output. This follow-up isolates that decision. **Keep the production dispatch.** The uniform path saves time at some resolutions, but the improvement varies by shape and reference fidelity sometimes drops.

On 16 December 2026 the B70 ran a separate build of `7bbe8b3` with [this measurement patch](anima-mlp.patch). Only the BF16 contraction in `mlp.layer2` changes. Each active image had 280 eligible launches in Quality and 140 in Speed. The two control sizes had zero and produced identical RGB hashes across arms. All repeated renders matched within each arm and the initial noise matched across arms.

The [report](anima-mlp-b70.json) includes the binary digest, jobs, ComfyUI revision, round means and all 56 reference comparisons. Two warmup batches took over 60 seconds. Five alternating paired rounds then ran one fresh process per arm and profile. Each rendered a loading image followed by two held-out scenes per shape (arches and watch, seeds 810305 and 810303, Euler Simple, ten steps). These 300 renders exclude the two warmup batches. Each cell reports the median of the five percentage changes in the two-scene mean. Negative values favor uniform. Controls are marked with an asterisk.

| Size | Row tiles | Quality denoise | Quality to PNG | Speed denoise | Speed to PNG |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 768 | 6 | −3.39% | −3.15% | −2.34% | −2.14% |
| 640 × 640 | 7 | −4.34% | −4.10% | −2.71% | −2.49% |
| 960 × 640* | 10 | +0.08% | +0.10% | +0.19% | +0.14% |
| 1152 × 768 | 14 | −0.01% | −0.02% | −0.18% | −0.14% |
| 1280 × 768 | 15 | −2.44% | −2.28% | −1.41% | −1.30% |
| 1024 × 1024* | 16 | −0.09% | −0.08% | −0.14% | −0.12% |
| 1408 × 1408 | 31 | −0.71% | −0.68% | −0.37% | −0.36% |

For a general switch we required consistent denoising gains on active shapes. The Quality target was at least 1.5% and more than twice the paired IQR, with RGB SSIM at least 0.990 and LPIPS at most 0.010 against deterministic ComfyUI. Speed needed at least 2% and preserved image fidelity. Neither arm establishes universal parity. Across the ten active cases, mean Quality SSIM was 0.99259 with split-K and 0.98546 with uniform. Among these active cases, worst Speed LPIPS rose from 0.01326 to 0.03309. In the 1152 × 768 watch scene, the uniform image shows a long additional metal tip at the lower right. This measures departure from the reference. The prompt itself mentions tweezers.

At 1280 × 768 the uniform path was both faster and closer to the reference for both prompts. Quality SSIM rose from 0.98335 to 0.99886 on arches and from 0.98586 to 0.99716 on watch. The largest LPIPS across all sizes was actually on the 1024 × 1024 watch control (0.04543 Quality and 0.04811 Speed). The two arms produced identical pixels there, isolating that difference from the MLP change.

A separate Speed policy for small sizes would need wider testing. At 512 × 768 the arches lost RGB SSIM from 0.96307 to 0.93658. At 640 × 640 the two scenes moved in opposite directions. Two prompts per size do not establish a safe new default.

### Reproduce the isolated test

Build the measurement binary in a disposable copy of `7bbe8b3` after applying the patch with `git apply`. From the current checkout use the [paired environment](PAIRED.md), including the ComfyUI Python interpreter, and the same absolute run directory for both commands. The first call creates the directory. Finish all builds before starting either run.

```bash
node benchmarks/anima_mlp.mjs "$BINARY" "$M" "$R"
node benchmarks/anima_mlp.mjs "$BINARY" "$M" "$R" "$COMFY"
node benchmarks/perceptual.mjs "$SSIM" "$R/pairs.json" "$R/scores.json"
node benchmarks/anima_mlp_summary.mjs "$R" > "$R/report.json"
```
