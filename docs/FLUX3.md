# FLUX.3 Image Klein

The experimental text-to-image path targets the distilled INT8 ConvRot checkpoint on Intel Arc Pro B70. Follow the [quick start](QUICKSTART.md#optional-flux3-image-klein) to install the two additional files and the [manifest](../tools/imagegen/flux3-int8.json). Model files are separate downloads under the provider's terms.

## Generate

Select **Generate → Parameters → Model**. The first FLUX job defaults to Euler, 16 steps, Simple and CFG 1. Studio remembers sampler settings separately for each model while switching. Selecting a past job restores its saved model. Existing recipes default to Ideogram.

Use a descriptive plain caption. FLUX supports Euler and ER SDE with Simple or explicit descending sigmas ending in zero. Each side must be 256–2048 pixels in multiples of 16, with an aspect ratio of at most 6 to 1. The input limit is 2,000 rendered tokens including the conversation template. Ideogram handles structured layouts, reference images, editing, prompt enhancement and adaptive caching.

The CLI resolves the sibling file named `flux3-int8.json` in the model directory. Use one model and precision per batch.

```sh
./build/xe-imagen generate "$M" @embedded output-flux --model flux3 --mode speed \
  --prompt 'A red lighthouse above dark basalt cliffs at sunrise' --seed 42
./build/xe-imagen bench-sampling "$M" @embedded 3 --model flux3 --mode speed \
  --prompt 'A red lighthouse above dark basalt cliffs at sunrise' --seed 42
```

`GET /v1/options` lists installed models. Use `"model":"flux3"` in the JSON body for `POST /v1/images`, or with `"mode":"speed"` or `"mode":"quality"` for `POST /v1/load` and `POST /v1/wake`. The default model is `ideogram`. The server verifies checkpoints on first use and keeps one active image model. Switching releases the previous model before allocating the next. GPU → Unload releases both the image and text weights.

## Implementation

- Qwen3-VL 4B reuses the native tokenizer and encoder kernels. Right padding extends the sequence to a multiple of 80. The encoder masks padding keys and assigns their rotary position to 1. The image transformer consumes all rows from eight hidden-state taps.
- Five image blocks and five text blocks precede 28 joint blocks. The distilled flow map uses both the current and target times. Only the caption projection can be reused across steps. Each evaluation reruns the text blocks.
- Quality expands the quantized transformer matrices to BF16. Speed uses INT8 activation and weight projections with a shared input quantization for QKV and SwiGLU. Both modes use BF16 attention with 128 channels per head and the shared Flux.2 VAE. Euler keeps the FP32 latent on the GPU. ER SDE uses the host integrator.

## B70 comparison

One warm pass on 14 December 2026. All three paths ran the same ordered [batch](../benchmarks/flux3.json) at 1024 × 1024 with 16 Euler steps, Simple and CFG 1. The first entry warms the model and is excluded. Its repeated caption reuses prompt conditioning on every backend. Each subsequent prompt requires a new encoding. The token IDs, initial noise SHA-256 and FP32 sigma grids matched for every case.

| Prompt | Seed | ComfyUI | Quality | Speed | Quality SSIM | Speed SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lighthouse | 42 | 14.78 s | 8.32 s | 6.08 s | 0.9981 | 0.9975 |
| Orbit poster | 734 | 15.20 s | 8.41 s | 6.11 s | 0.9978 | 0.9973 |
| Rain portrait | 12345 | 15.20 s | 8.42 s | 6.13 s | 0.9946 | 0.9938 |
| Mean | | 15.06 s | 8.38 s | 6.11 s | 0.9968 | 0.9962 |

Time through PNG fell by **44.3%** in Quality and **59.4%** in Speed. In a separate lighthouse test at 15 ER SDE steps, Speed took 5.79 s versus 14.06 s with SSIM 0.9942. The sample is small. SSIM measures pixel similarity to the reference and cannot establish prompt adherence.

For reproduction, run the following commands in separate processes with exclusive access to the GPU.

```sh
./build/xe-imagen generate "$M" @embedded flux-quality --jobs benchmarks/flux3.json --mode quality
./build/xe-imagen generate "$M" @embedded flux-speed --jobs benchmarks/flux3.json --mode speed
```

Use the [ComfyUI graph](../benchmarks/flux3-comfy-api.json) at [the pinned revision](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd), replacing node 2 text and node 6 seed for each case. The reference ran ComfyUI nodes directly on XPU with BF16 compute and PyTorch attention. ComfyUI reported INT8 compute unavailable on this device. Retain the three loaders and last conditioning, rerun sampling through SaveImage, and synchronize XPU before starting and stopping the timer. Compare the RGB PNGs with the [SSIM utility](../benchmarks/ssim.cpp). See [measurements and flags](../benchmarks/flux3-b70.json). The optional integration test runs with `node tests/residency.mjs build/xe-imagen "$M" --flux3`.
