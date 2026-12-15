# Image model backends

XE Imagen builds one native executable. Ideogram 4.6 Dev and FLUX.3 Image Klein are the two supported families. The CLI and Studio use the same registry, request rules and renderer. The registry works without a GPU, including in the HTTP options endpoint and CPU tests.

## How a request reaches the GPU

1. [Studio](../web/src/studio/desk.ts) reads `GET /v1/options`. The ordered `models` array lists available IDs. Each entry in `model_profiles` provides the label, sampling defaults, supported samplers and schedulers, side and reference limits, guidance, adaptive cache support and caption style. Older clients can still use the top-level lists. The primary model uses the configured manifest. Optional families are discovered from sibling manifests and their component files. Discovery is a presence check. Full validation runs before inference.
2. [Request parsing](../src/imagegen/request.cpp) checks common fields and applies the selected profile. The backend interprets layout data, validates model-specific combinations and creates its sampling plan. The native HTTP server owns uploads, queueing, cancellation, progress and the gallery.
3. [Generation dispatch](../src/imagegen/generate.cpp) checks batch consistency, output safety and sampling probes. Each backend receives a borrowed [Generation](../src/imagegen/generation.hpp) for one call. A preview must finish without touching the GPU. A preload prepares persistent state without writing an image.
4. [Manifest verification](../src/imagegen/plan.cpp) resolves local components, checks file identities, verifies digests and reads tensor metadata. The backend checks the checkpoint pins and computes its memory plan. The renderer rechecks file identities before publishing results.
5. [ImageCache](../src/imagegen/residency.hpp) owns at most one image backend. The old model is destroyed before the next allocation starts. If construction fails the slot stays empty. Retaining image weights during prompt enhancement requires explicit backend support. The inference thread owns all live GPU objects. Worker preload messages carry the model ID, and health reports the resident family independently of the selected Studio draft.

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

Run the [test suite](../README.md#native-cli-and-tests) and, with both models installed on an idle B70, run `node tests/residency.mjs build/xe-imagen "$M" --flux3` to exercise the isolated worker.

## Proposed third family · Anima

Anima is a planned integration. It is absent from the registry and cannot generate images in this build. No Anima files or adapters are bundled.

The [CircleStone Labs model card](https://huggingface.co/circlestone-labs/Anima) describes Base, Aesthetic and Turbo variants. Start with one reproducible Turbo text-to-image job using Euler, CFG 1 and a fixed step count within the recommended 8–12 range. Establish a separate guided baseline for Base and Aesthetic. Keep the checkpoint choice independent of the engine's Quality and Speed modes.

| Item | Implementation work |
| --- | --- |
| Conditioning | Use Qwen3-0.6B Base and the [two token streams in ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/dc9ffe6adde25671bf535e99556ca9f8085c7d0f/comfy/text_encoders/anima.py). T5 token IDs and prompt weights feed the [built-in text adapter](https://github.com/Comfy-Org/ComfyUI/blob/dc9ffe6adde25671bf535e99556ca9f8085c7d0f/comfy/ldm/anima/model.py). This path does not require a separate T5 encoder checkpoint. Compare IDs and intermediate embeddings first. |
| Transformer and VAE | Validate the [Cosmos-derived transformer and adapter tensors](https://github.com/Comfy-Org/ComfyUI/blob/dc9ffe6adde25671bf535e99556ca9f8085c7d0f/comfy/model_detection.py#L877-L901). Implement the Qwen-Image VAE path. Check latent packing, normalization, time mapping and position encoding against a pinned reference before any quantization. |
| Fine-tunes | Treat a compatible full checkpoint as a variant of the family. Resolve a local ID to a trusted manifest, verify hashes and tensor shapes, and record the exact revision in the gallery recipe. Preserve the existing Ideogram and FLUX.3 pins. |
| LoRAs | Begin with standard low-rank updates to supported transformer linear layers. Validate tensor names, ranks, shapes and scaling. Reject unsupported targets explicitly. Keep these separate from the Ideogram Magic Prompt adapter. Validate a zero-strength run, a nonzero run against ComfyUI and a clean return to the base model. |
| Reuse | Include the checkpoint digest, ordered adapter digests, strengths and precision in the identity of affected resident and prepared weights. Invalidate affected conditioning when the text path changes. Verify repeated switches without loading two image backends at once. |

Checkpoint and adapter selection require additional API, gallery and Studio work. A profile alone does not provide inference support. Review the terms for each model and derivative before obtaining weights.
