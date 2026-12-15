# Anima Turbo 1.2b

The experimental `anima` backend generates one still image per job. It uses Qwen3-0.6B Base, two token streams, the conditioning adapter inside the Anima checkpoint, a Cosmos-derived diffusion transformer and the Qwen Image VAE. XE Imagen runs them locally through Level Zero. ComfyUI is needed for the reference run only.

**Validation status.** The token streams were checked against ComfyUI. The full pipeline was exercised with synthetic parameters at the full 28-block depth. Verification with the published weights is pending. No image quality or speed result is claimed for the published model.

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

Run each engine separately on an idle GPU. With ComfyUI running locally, submit the graph using its API. Run the following commands from the XE Imagen source root.

```sh
jq '{prompt: .}' benchmarks/anima-comfy-api.json | \
  curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8188/prompt
```

For the other scenes replace nodes 2 (text), 5 (width and height), 6 (noise seed) and 8 (step count) with the corresponding job values. Save the original PNGs. Release ComfyUI's GPU memory before running XE Imagen.

```sh
node tests/anima.mjs "$XE" "$M"
OUT="$ROOT/outputs/anima-run-1"
"$XE" generate "$M" @embedded "$OUT" --jobs benchmarks/anima.json --mode quality
c++ -O3 -std=c++20 benchmarks/ssim.cpp -lpng -o "$ROOT/ssim"
"$ROOT/ssim" /path/to/comfy-island.png "$OUT/0-island.png" --json
```

Use a new output directory for each run. Check both token streams, token weights, seeds, initial noise and sigma sequences before interpreting RGB SSIM. Compare full-size RGB pixels, without resizing or color correction. The first job includes weight loading. Subsequent jobs reuse the model. Keep cold and warm timings separate.

The optional `node tests/residency.mjs "$XE" "$M" --anima` integration test requires both Ideogram and Anima. It checks repeatability, a model round trip, gallery metadata and explicit unloading.
