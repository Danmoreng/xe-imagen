# Anima Turbo 1.2b

The experimental `anima` backend generates one still image per job. It uses Qwen3-0.6B Base, two token streams, the conditioning adapter inside the Anima checkpoint, a Cosmos-derived diffusion transformer and the Qwen Image VAE. XE Imagen runs them locally through Level Zero. ComfyUI is needed for the reference run only.

## B70 validation

**Quality** is the default profile. Both profiles use the original BF16 checkpoint. Quality loads only BF16 weights. Speed prepares rotated INT8 copies from the verified mapping on entry. Switching back to Quality frees the copies, so the next Speed request pays the preparation cost again. Both profiles keep the same conditioning and BF16 weights. The two profiles share BF16 attention with packed query and value panels, fused residual addition and normalization, and a BF16 GELU table. The packed MLP expansion applies this table directly to the rounded projection results in both BF16 and INT8 kernels, eliminating a separate pass over 8,192 channels per token. In attention, each subgroup reads the maxima and BF16 probabilities for its own 16 queries in contiguous blocks. The denominator keeps the original addition order. Only the final wave and its tail split the MLP projection. Two workgroups accumulate separate FP32 sums in the attention workspace. Their sum is rounded to BF16 once. The VAE normalizes each 96- or 192-channel pixel within one subgroup. At 1152 × 768 the B70 replay peaked at 6.39 GiB in Quality and 7.93 GiB in Speed, down from 9.49 GiB in both. The INT8 weights and scales account for 1,646,747,904 bytes. Each of three shared frames holds the larger of seven full-width diffusion tensors and a 128-channel VAE output. Frames resize on demand. The CLI memory plan adds the manifest reserve to each profile budget. A positive fit estimate does not certify a particular GPU.

The B70 keeps the self-attention Q, K and V weights in row order. For both BF16 and INT8 projections, a lane computes one complete 128-channel head per token. This lets the kernel apply RMSNorm and rotary embeddings to Q and K and store Q and V in their final attention panels without another pass over memory.

On the B70, self-attention processes groups of 16, 8, 4 or 2 heads depending on the image token count. This limits the working set of keys and values. For captions of up to 128 T5 tokens, one subgroup handles 16 queries in cross-attention. The softmax denominator still includes all 512 keys in the original order, including zero padding.

**Speed** selects two optimizations independently on Simple Euler jobs.

- At 6, 8–12 and 16 evaluations, large image transformer projections use INT8 weights and activations at sigma ≤ 0.75. Self-attention reuses the query activation codes for the key and value projections. The text encoder, adapter, attention calculation and VAE retain Quality precision.
- At 8–12 evaluations only, the final step estimates the combined residual of blocks 13–15 (one-based). Given the previous two measured updates `a` and `b`, it uses `b + 0.4 × (b − a)`. The two measurements use spare frame storage and never cross job boundaries.

Other step counts and custom schedules retain the full BF16 path by default. See the [Speed controls](../benchmarks/ABLATIONS.md) for the opt-in INT8 experiment and the switch to disable prediction independently. The report includes `int8_steps`, `transformer_blocks` and `predicted_blocks`. Both modes retain the selected sampler, scheduler, step count, seed and output size.

The resident model caches the adaptive normalization parameters for up to 32 exact sigma values in FIFO order (31.875 MiB for 28 blocks). A different prompt, resolution, seed or profile can reuse them. Only the checkpoint and sigma determine these parameters. Unloading the model clears the table. The CLI and job API report the number of hits per image in `modulation_hits`.

### Profile timings

The [eleven-scene benchmark](../benchmarks/anima-profiles-b70.json) covers 960 × 640 and 1152 × 768 in both orientations, with 8, 10 or 12 steps. Each engine ran the same ordered jobs twice in fresh processes. Times include PNG output and exclude process startup, queueing and HTTP transfer. ComfyUI times use execution start and success events. XE Imagen uses `through_png_s`, which excludes manifest preflight. The first job in each process includes model loading. Subsequent ComfyUI jobs still execute loader nodes with `--cache-none`.

| Profile | Mean seconds | First job | Remaining ten | Mean RGB SSIM | Lowest RGB SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| ComfyUI deterministic, default node cache | 2.300 | 5.130 | 2.017 | 1 | 1 |
| ComfyUI deterministic, node cache off | 3.578 | 5.448 | 3.391 | 1 | 1 |
| Quality | 1.723 | 2.533 | 1.642 | 0.997718 | 0.996867 |
| Speed | 1.521 | 2.307 | 1.442 | 0.976125 | 0.954143 |

**Warm throughput** uses the total time for the ten jobs after the first image, summed over two runs. With the default ComfyUI node cache, Quality achieved **1.23×** and Speed **1.40×** ComfyUI throughput. Both profiles were faster on each of the ten scenes averaged over both runs. Speed needs to reach 1.00845 s per image to meet the 2× target. The ten warm jobs reused 88 of 102 modulation entries in each run. Sampling alone averaged 1.324 s. Disabling ComfyUI node caching gave a separate ratio of 2.35× for Speed. All reference images were pixel-identical across cache settings.

Quality reproduced the RGB hashes of `53f1a45` across all eleven scenes. Both profiles were individually repeatable. SSIM measures agreement with the reference on these specific inputs. It does not guarantee a minimum for arbitrary prompts. Enabling INT8 projections from the first evaluation reduced warm time to 1.472 s in a separate trial but dropped the lowest SSIM to 0.675. That variant is excluded.

### Fidelity baseline (53f1a45)

On the Intel Arc Pro B70, the unweighted mean RGB SSIM against deterministic ComfyUI was **0.997718 across eleven scenes**. The previous native build scored 0.940571 against those same images. The lowest new score was 0.996867. Mean absolute error averaged 0.388 levels per 8-bit RGB channel. All comparisons use original PNG dimensions, identical prompts, seeds, token streams, initial noise and schedules.

The [three-scene suite](../benchmarks/anima.json) used two fresh ComfyUI processes with `--deterministic` and two independent XE Imagen runs. The two captures from each engine were pixel-identical to one another. The mean RGB SSIM between engines rose from 0.908801 to **0.998127**.

| Scene | Pixels | Steps | Native seconds | Previous RGB SSIM | Current RGB SSIM | Mean RGB error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Island train | 1152 × 768 | 10 | 5.42 | 0.96309 | 0.997959 | 0.605 |
| Botanical illustrator | 768 × 1152 | 8 | 4.00 | 0.97626 | 0.998401 | 0.432 |
| Observatory | 1152 × 768 | 12 | 5.84 | 0.78705 | 0.998022 | 0.347 |

Native seconds include PNG output and average the two runs. Only the first job includes model loading. This change prioritizes numerical fidelity. The previous build took 4.84, 3.55 and 5.15 seconds respectively.

### Additional prompts and intermediate checks

Eight more prompts used the same deterministic ComfyUI nodes directly on the B70. The first four bring the seven-scene mean to 0.997814. The last four check additional prompts and seeds, including a short prompt that exposed a different matrix reduction order. These examples informed development. They do not predict similarity for all prompt lengths, resolutions, drivers or devices.

| Scene | Pixels | Steps | Previous RGB SSIM | Current RGB SSIM |
| --- | --- | ---: | ---: | ---: |
| Winter harbor | 960 × 640 | 10 | 0.93353 | 0.997204 |
| Astronomer portrait | 640 × 960 | 8 | 0.98956 | 0.998119 |
| Orange radio | 960 × 640 | 12 | 0.97086 | 0.998125 |
| Foxes at night | 960 × 640 | 12 | 0.96383 | 0.996867 |
| Desert dunes | 960 × 640 | 10 | 0.99467 | 0.997374 |
| Falconer | 768 × 1152 | 8 | 0.94621 | 0.997515 |
| Submarine | 1152 × 768 | 12 | 0.91417 | 0.997800 |
| Rainy café | 960 × 640 | 10 | 0.90705 | 0.997509 |

A separate diagnostic run compared the full conditioning tensor and the inputs and predictions at all 112 denoiser calls. They matched the deterministic ComfyUI captures byte for byte. The diagnostic renderer also produced the same PNGs as the CLI. The remaining RGB differences occur downstream of the denoiser. On the three primary scenes, decoding the reference latents with the native VAE yielded the same SSIM scores.

Qwen3 uses BF16 weights with FP32 activations through the final normalization. The adapter and image transformer use BF16 with FP32 accumulation. The OpenCL kernels reproduce shape-dependent partial sums, normalization reductions, rotary frequencies, attention panels and rounding boundaries. The native executable uses Level Zero and has no LibTorch or Python dependency.

The [measurement record](../benchmarks/anima-b70.json) includes raw scores, RGB hashes, reference flags and extra jobs. Keep the older nondeterministic captures separate. With the same seeds but without `--deterministic`, the two original ComfyUI runs scored 0.9731, 0.9522 and 0.8383 against one another. Against those six original comparisons, the native mean changed from 0.9347 to 0.9033. These values are retained under `original_references`.

## Install

Review the [model card](https://huggingface.co/circlestone-labs/Anima) and [CircleStone license](https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/LICENSE.md) before downloading or using the weights. The license restricts use to noncommercial purposes. Model files are separate from the Apache-2.0 code.

Start with the paths and pinned ComfyUI source from the [quick start](QUICKSTART.md#2-supply-the-model-files). Obtain these three files from [the pinned release](https://huggingface.co/circlestone-labs/Anima/tree/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/split_files). Keep the following paths under `$ROOT/models`.

| Path | Role |
| --- | --- |
| `text_encoders/qwen_3_06b_base.safetensors` | Qwen3-0.6B Base |
| `diffusion_models/anima-turbo-v1.2b.safetensors` | Transformer and text adapter |
| `vae/qwen_image_vae.safetensors` | Single-frame decoder |

The [manifest](../tools/imagegen/anima-turbo.json) pins sizes and SHA-256 digests. The tokenizer preparation step also installs `tokenizer/t5.json`. Repeat it if the directory was prepared by an older build. T5 supplies token IDs only. There is no separate T5 encoder to download.

```sh
test -e "$ROOT/models/anima-turbo.json" || cp tools/imagegen/anima-turbo.json "$ROOT/models/"
"$XE" prepare "$M" "$C"
"$XE" verify "$ROOT/models/anima-turbo.json"
"$XE" inspect "$M" --model anima --prompt 'A red train over blue water, (sunset:1.1), watercolor'
```

Keep the original manifest as the Studio entry point. Reload Studio and choose **Generate → Parameters → Model → Anima Turbo 1.2b**. If the option is missing, check the sibling manifest, component paths and T5 tokenizer. New HTTP jobs select the family with `"model":"anima"`.

## Controls

- The default is 10 Euler steps with the Simple scheduler and CFG 1. The [model card](https://huggingface.co/circlestone-labs/Anima) recommends 8–12 steps for Turbo. The API also supports an explicit sigma sequence.
- Each side must be a multiple of 16 between 256 and 1920 pixels, within a 6:1 aspect ratio. This is the current backend limit. Each token stream can contain up to 2048 tokens.
- Select Quality or Speed in Studio. Switching profiles reuses the loaded weights. Repeated prompts can reuse the previous conditioning within the resident session.
- The backend accepts positive text prompts, including weighted groups such as `(orchids:1.15)`. It rejects layout boxes, reference images, edits, negative prompts and adaptive transformer caching. Other Anima variants, regional prompting and LoRA loading are outside this release.

## Reproduce the comparison

Use [ComfyUI 35415aed](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd) with the same three files. The [API graph](../benchmarks/anima-comfy-api.json) matches the first job in the [three-scene suite](../benchmarks/anima.json). It uses the auto-detected Qwen encoder, BasicGuider, one empty Cosmos frame, seed 42, Euler and Simple with full denoise. No custom nodes or external adapters are needed.

Run each engine separately on an idle GPU. Use a fresh output directory for each run. Run the following commands from the XE Imagen source root with Node.js 24. The first two commands use the CPU and need only the prepared tokenizers and manifests.

```sh
node tests/anima.mjs "$XE" "$M"
node benchmarks/anima.mjs inspect "$XE" "$M"
```

The [input digests](../benchmarks/anima-inputs.json) come from the pinned ComfyUI checkout. For each prompt, use `AnimaTokenizer.tokenize_with_weights` and take the first sequence of `qwen3_06b` and `t5xxl`. Hash token IDs as little-endian int32 and T5 strengths as little-endian float32. Hash the raw float32 values from `simple_scheduler(ModelSamplingDiscreteFlow(Anima), steps)` and `Noise_RandomNoise(seed).generate_noise` on a one-frame EmptyCosmosLatentVideo. These checks cover all three scenes before inference.

Start the pinned ComfyUI server with the same model files on loopback. Verify the checkpoint hashes and checkout revision locally. The HTTP API reports the graph and filenames, but cannot establish which weight bytes the server loaded. The B70 reference uses the following flags in addition to the local path settings.

```sh
--deterministic --offline --disable-all-custom-nodes --disable-metadata --cache-none \
--disable-async-offload --disable-pinned-memory --disable-dynamic-vram \
--bf16-text-enc --bf16-unet --bf16-vae --use-pytorch-cross-attention --reserve-vram 2
```

Capture the three original PNGs. The script submits one job at a time, verifies the completed graph in ComfyUI history and records each prompt ID and PNG checksum. The last argument is the optional local port.

```sh
REF="$ROOT/outputs/anima-comfy-1"
node benchmarks/anima.mjs capture "$REF" 8188
```

Release ComfyUI's GPU memory before running XE Imagen. Keep the shipped manifest and jobs file byte-for-byte unchanged for this comparison.

```sh
OUT="$ROOT/outputs/anima-run-1"
"$XE" generate "$M" @embedded "$OUT" --jobs benchmarks/anima.json --mode quality
c++ -O3 -std=c++20 benchmarks/ssim.cpp -lpng -o "$ROOT/ssim"
node benchmarks/anima.mjs compare "$ROOT/ssim" "$REF" "$OUT"
```

The comparison checks the model manifest, job list, native inputs, evaluated and predicted block counts, ComfyUI graph and image hashes. It reports RGB SSIM and mean absolute error per scene at original resolution. The first native job includes weight loading. Subsequent jobs reuse the model. Keep cold and warm timings separate.

To check repeatability, restart ComfyUI with the same flags and capture into a second directory. The following command checks both RGB hashes against the pinned B70 reference before reporting mean SSIM. Use `compare` for other hardware or software configurations.

```sh
REF2="$ROOT/outputs/anima-comfy-2"
node benchmarks/anima.mjs capture "$REF2" 8188
node benchmarks/anima.mjs verify "$ROOT/ssim" "$REF" "$REF2" "$OUT"
```

### Reproduce the eleven-scene benchmark

For the primary warm comparison, omit `--cache-none` from the ComfyUI command above in both runs. To measure the effect of disabling node caching, repeat with that flag and separate capture paths. Run the capture commands in separate sessions, then release the GPU before running the native jobs.

```sh
REF="$ROOT/outputs/anima-extended-comfy-1"
REF2="$ROOT/outputs/anima-extended-comfy-2"
node benchmarks/anima.mjs --extended jobs > "$ROOT/anima-suite.json"
node benchmarks/anima.mjs --extended inspect "$XE" "$M"
node benchmarks/anima.mjs --extended capture "$REF" 8188
# Restart ComfyUI with the same flags.
node benchmarks/anima.mjs --extended capture "$REF2" 8188
# Stop ComfyUI.
for mode in quality speed; do
  dir="$ROOT/outputs/anima-extended-$mode"
  for run in 1 2; do
    "$XE" generate "$M" @embedded "$dir-$run" --jobs "$ROOT/anima-suite.json" --mode "$mode"
  done
  node benchmarks/anima.mjs --extended verify "$ROOT/ssim" "$REF" "$REF2" "$dir-1" "$dir-2"
done
```

With two native directories, verification also checks repeatability and reports the warm throughput ratio and whether it meets the target. Timing assumes the declared reference launch flags. The images alone cannot identify the cache setting. The extended jobs come from the same three primary prompts plus the eight recorded checks. Verification enforces RGB SSIM of at least 0.99 for each Quality image and 0.95 for each Speed image.

The optional `node tests/residency.mjs "$XE" "$M" --anima` integration test requires both Ideogram and Anima. It checks repeatability, a model round trip, gallery metadata and explicit unloading.
