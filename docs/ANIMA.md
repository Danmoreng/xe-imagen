# Anima Turbo 1.2b

The experimental `anima` backend generates one still image per job. It uses Qwen3-0.6B Base, two token streams, the conditioning adapter inside the Anima checkpoint, a Cosmos-derived diffusion transformer and the Qwen Image VAE. XE Imagen runs them locally through Level Zero. ComfyUI is needed for the reference run only.

## B70 validation

Two independent runs of the [three-scene suite](../benchmarks/anima.json) used the published BF16 files, with separate ComfyUI and XE Imagen processes on the same Intel Arc Pro B70. Native PNGs were byte-identical across repeats. ComfyUI produced different pixels in its two runs with the same prompts, seeds and schedules. The [measurement record](../benchmarks/anima-b70.json) includes RGB hashes and unrounded results.

| Scene | Pixels | Steps | Native seconds | SSIM vs ComfyUI A | SSIM vs ComfyUI B | ComfyUI A vs B | Mean RGB error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Island train | 1152 × 768 | 10 | 4.28 | 0.905 | 0.914 | 0.973 | 8.31 |
| Botanical illustrator | 768 × 1152 | 8 | 3.10 | 0.933 | 0.932 | 0.952 | 5.60 |
| Observatory | 1152 × 768 | 12 | 4.49 | 0.725 | 0.781 | 0.838 | 19.35 |

Native seconds average two runs through PNG output. The first job includes loading onto the GPU. Later jobs reuse the model. The mean session time including preflight was 11.96 seconds. Peak engine allocations were 7.92 GiB, excluding driver and other process memory. A separate 1920 × 1280 island render at 10 steps took 17.00 seconds including loading, outside the table.

RGB SSIM averaged **0.865** across all six native-to-reference comparisons. ComfyUI repeat SSIM averaged 0.921. Mean RGB error is the average absolute channel difference in 8-bit values against both references. The observatory showed the largest differences in the dome, telescope and fox. The sample is too small to establish general quality or speed parity.

To isolate decoding, a separate ComfyUI run exported the final one-frame sampler tensors before VAE decoding. We reversed the Wan21 output scaling once before passing the data to the native decoder, which applies that scaling internally. With the same latents, decoder SSIM was 0.9979, 0.9984 and 0.9980 respectively. Most of the end-to-end difference arose upstream of decoding.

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
- Studio displays BF16. API modes `quality` and `speed` use the same BF16 weights and computation. Repeated prompts can reuse the previous conditioning within the resident session.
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
--offline --disable-all-custom-nodes --disable-metadata --cache-none \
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

The comparison checks the model manifest, job list, native inputs, full block count, ComfyUI graph and image hashes. It reports RGB SSIM and mean absolute error per scene at original resolution. The first native job includes weight loading. Subsequent jobs reuse the model. Keep cold and warm timings separate.

The optional `node tests/residency.mjs "$XE" "$M" --anima` integration test requires both Ideogram and Anima. It checks repeatability, a model round trip, gallery metadata and explicit unloading.
