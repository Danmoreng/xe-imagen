# Changelog

## Unreleased

- Keep FLUX.3 text queries separate from the attention output. Test the GPU layout with short and long padded sequences.
- Release FLUX.3 edit buffers independently on errors and avoid duplicate vision-buffer release. Reject oversized or linked shard indexes and non-regular shards.
- Close the gallery indexer outside the Studio queue lock, retry interrupted worker replies and reject raw chat templates in negative prompts.
- Run native EmbeddingGemma 2 text and vision inference on CPU and Level Zero with the existing gallery index. Test the unified build with sanitizers. Match the energy counter to the active Level Zero device in Observatory.
- Validate memory budgets against checkpoint tensor inventories and actual GPU limits. Load Anima INT8 copies on demand and reclaim them on return to Quality.
- Report verified, experimental and unsupported GPUs in `xe-imagen devices` and `/health`. The Arc Pro B70 remains the only physically verified device.
- Check command completion before freeing device buffers or publishing cached weights. Add failure, cancellation, recovery and 50-job residency tests.
- Harden HTTP request limits, worker shutdown, gallery file handling, JSON parsing and tokenizer validation. Run CPU and HTTP tests with sanitizers.
- Stabilize VAE variance and FLUX.3 normalization. See [numerical changes](docs/B70-NUMERICS.md) for updated reference hashes.
- Expose per-image [Speed controls and counters](benchmarks/ABLATIONS.md). Retain Anima split-K after [two paired comparisons](benchmarks/ANIMA-GEMM.md), including an isolated MLP test.
- Separate the GPU context, model arenas, OpenCL modules, sampling methods and Studio stores. Reuse decoded reference images and preflight tokens.
- Refresh the [paired B70 benchmark](benchmarks/PAIRED.md) with five measured runs per profile, independent deterministic references and per-image scores.
- Add [Anima Turbo 1.2b](docs/ANIMA.md) text-to-image generation in the CLI, HTTP API and Studio with native Quality and Speed profiles.
- Share GPU residency and model capabilities across three backends. Studio shows the tools supported by the selected model.
- [Speed up Ideogram and FLUX.3](benchmarks/SHARED-SPEED.md) with shared INT8 quantization and model-specific normalization kernels.

- Accelerate long sequences in Speed with per-head INT8 Q/K attention using existing scratch storage.
- Add `bench-sampling` for timing the first Euler steps of a full schedule without decoding an image.
- Generate images up to 16,777,216 pixels, including 4096 × 4096, with automatic tiled VAE encoding and decoding.
- Adapt the text-encoder cache to the available GPU memory and report tile progress and memory use per job.
- Add a high-resolution benchmark and report RGB SSIM and mean absolute error against ComfyUI.

## 0.1.0-alpha · 2026-12-13

First standalone public source snapshot, derived from the xe-serve image experiment.

- Native C++20 Ideogram 4.6 Dev pipeline for Intel GPUs. Both modes use INT8 ConvRot storage. Quality uses BF16 projections and Speed uses INT8 QKV and feed-forward projections.
- Integrated CLI, local HTTP API and Vue Studio with a cancellable queue, progress, resident sessions and explicit GPU release.
- Reopen a completed job with its saved prompt, settings and layout. Edits create a new job and keep the original result intact.
- Allow browsers to cache completed renders and thumbnails privately for seven days.
- Structured layouts, linked objects, optional prompt expansion, Qwen3-VL region detection and masked edits from the original image.
- Shared SQLite gallery, keyword filters and optional EmbeddingGemma 2 visual search.
- Linux x86-64 packages with embedded assets. Supply all model weights separately.

The B70 is the tested device. Quality and Speed can differ in composition, lettering and detail. The server assumes trusted local clients.
