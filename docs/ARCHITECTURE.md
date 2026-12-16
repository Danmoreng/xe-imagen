# Image model backends

XE Imagen builds one native executable. The registry contains Ideogram 4.6 Dev, FLUX.3 Image Klein and experimental Anima Turbo. The CLI and Studio use the same registry, request rules and renderer. The registry works without a GPU, including in the HTTP options endpoint and CPU tests.

## How a request reaches the GPU

1. [Studio](../web/src/studio/desk.ts) reads `GET /v1/options`. The ordered `models` array lists available IDs. Each entry in `model_profiles` provides the label, sampling defaults, supported samplers and schedulers, side and reference limits, guidance, adaptive cache support and caption and layout capabilities. Older clients can still use the top-level lists. The primary model uses the configured manifest. Optional families are discovered from sibling manifests and their component files. Discovery is a presence check. Full validation runs before inference.
2. [Request parsing](../src/imagegen/request.cpp) checks common fields and applies the selected profile. The backend interprets layout data, validates model-specific combinations and creates its sampling plan. The native HTTP server owns uploads, queueing, cancellation, progress and the gallery.
3. [Generation dispatch](../src/imagegen/generate.cpp) checks batch consistency, output safety and sampling probes. Each backend receives a borrowed [Generation](../src/imagegen/generation.hpp) for one call. A preview must finish without touching the GPU. A preload prepares persistent state without writing an image.
4. [Manifest verification](../src/imagegen/plan.cpp) resolves local components, checks file identities, verifies digests and reads tensor metadata. The backend checks the checkpoint pins and computes its memory plan. The renderer rechecks file identities before publishing results.
5. [ImageCache](../src/imagegen/residency.hpp) owns at most one image backend. The old model is destroyed before the next allocation starts. If construction fails the slot stays empty. Retaining image weights during prompt enhancement requires explicit backend support. The inference thread owns all live GPU objects. Worker preload messages carry the model ID, and health reports the resident family independently of the selected Studio draft.

## Runtime ownership and input lifetime

[GpuContext](../src/imagegen/device.hpp) owns one Level Zero runtime, the upload stream and a per-context module cache. Buffers release their allocations before the runtime is destroyed. Ideogram, FLUX.3 and Anima group their own kernels and arena views. The two Qwen towers borrow idle row storage and check the actual capacities of the three buffers. Anima uses its own frame storage throughout. Studio preload follows the same request configuration as rendering.

The [entry table](../kernels/entries.def) routes image operations to five modules. The offline compiler checks the exported names on both Battlemage targets and the asset generator embeds the same module list. A missing native binary falls back to SPIR-V with the [shared build flags](../kernels/flags.def). The default W8A8 path uses Intel subgroup 2D reads. To compare the compiler-specific builtin, build with `XE_IB_BLOCK_READ=1 bash kernels/build_all.sh` and run the layout test with the external kernel directory.

CLI input geometry, the VAE and snapback use a single decoded snapshot per distinct path in a batch. The digest covers the original bytes. Decoded planes beyond the 512 MiB cache budget use an anonymous temporary file. This bounds retained decoded data in RAM, though a codec and the current operation still require working memory. Studio validates uploaded PNGs during admission and spools the original digest and unfiltered 8- or 16-bit samples in the private job directory. This avoids decompressing the same input again in an isolated worker. The temporary samples can occupy more space than the compressed upload. Batch members share them through hard links where available.

The Studio [store](../web/src/studio/store/) separates model settings, draft edits, gallery state and queue operations. The public exports remain in `desk.ts`. Model discovery caches secondary manifest results until the manifest, model directory, tokenizer directory or relevant component directories change. Loading a model still performs the full identity and budget checks.

## What belongs where

| Component | Shared implementation | Backend responsibility |
| --- | --- | --- |
| Requests | [Registry](../src/imagegen/models.hpp), CLI and HTTP parsing, job history | Layout semantics, unsupported combinations, model-specific defaults |
| Model files | Path confinement, SHA-256, safetensors inspection, cache identity | Tensor names, shape checks, checkpoint pins, device budgets |
| Compute | [Level Zero](../src/l0_runtime.cpp), [device](../src/imagegen/device.cpp), [XMX projection launches](../src/imagegen/projection.hpp) | Packing eligibility, fusion boundaries, attention masks, RoPE geometry, precision policy |
| Text | [Qwen3-VL towers](../src/imagegen/encoder.cpp), [tokenizer](../src/imagegen/prompt.cpp) | Prompt formatting, padding, encoder choice, conditioning adapter |
| Image inputs and output | [Flux2 latent geometry](../src/imagegen/flux2_vae_geometry.hpp), [VAE and input preparation](../src/imagegen/rendering.cpp), [decoder](../src/imagegen/decoder.cpp), tiling, masks, snapback, RGB hashes | Latent format, reference layout, scaling policy |
| Sampling | [Integrators and schedules](../src/imagegen/sampling.cpp), noise generation | Model time mapping, velocity prediction, optional reuse, device Euler path |

The [Ideogram backend](../src/imagegen/backends/ideogram/) owns the 34-block transformer and staged Q/K policy. The [FLUX.3 backend](../src/imagegen/backends/flux3/) owns the image, caption and reference streams. Both call the same W8A8 and packed BF16 projection launchers. The OpenCL modules retain their existing entry points and binary names, including the historical `ideogram46` name for the module containing shared and specialized kernels. A backend can reuse a compatible component without adopting the other model's geometry or precision choices.

## Adding a family

- Add a stable ID and profile to [models.hpp](../src/imagegen/models.hpp) and include the backend in `ImageModels`. Registration drives both CPU and GPU dispatch. The enum is internal to the executable. Persist the string ID in recipes.
- Implement `configure`, `validate_manifest`, `memory_plan` and `render` in the backend directory. Add sources to [CMake](../CMakeLists.txt). Keep validation and planning available to CPU-only builds.
- Derive the session state from `ResidentModel`. Validate before replacing a live session. Define when prior weights can be reused and report measured residency. Keep session pointers out of queued jobs and serialized recipes.
- Reuse the common kernel launchers where the weight layout, dimensions and arithmetic agree. A different latent codec or tokenizer can bypass the existing helpers. The current manifest format assumes encoder, DiT and VAE roles.
- Add request, plan, discovery and model-switch tests. Test both a fresh process and the persistent server. Check seeded outputs against the prior build and the same model in ComfyUI. Extend Studio explicitly for any new editing semantics.

Run the [test suite](../README.md#native-cli-and-tests) and, with Ideogram and FLUX.3 installed on an idle B70, run `node tests/residency.mjs build/xe-imagen "$M" --flux3` to exercise the isolated worker.

## Anima Turbo

The [Anima backend](../src/imagegen/backends/anima/) shares the Qwen BPE tokenizer, XMX BF16 matrix multiplication, tiled VAE attention, convolution helpers, noise generator and Euler integrator. Its [OpenCL module](../kernels/anima.cl) handles the model's normalization, rotary positions, grouped causal and bidirectional attention, activation functions, residual gates and QKV split. The single-frame Qwen Image VAE has its own channel statistics and spatial upsampling path.

The [two token streams](https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy/text_encoders/anima.py) feed Qwen3-0.6B and the [built-in conditioning adapter](https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy/ldm/anima/model.py). Prompt weights apply to the adapted T5 positions. The session caches conditioning for the last matching token and weight vectors. A model change discards the session.

The `layout` capability distinguishes native structured conditioning (`native`, Ideogram), a textual description of the layout (`prompt`, FLUX.3) and text alone (`none`, Anima). Studio filters navigation and image actions accordingly. The native request validator enforces each backend's input contract for direct API and CLI clients. See the [Anima guide](ANIMA.md) for the scope, reference workflow and validation status.
