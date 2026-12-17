# Native EmbeddingGemma 2 · implementation plan

Scope is the two pinned BF16 GGUF files and all XE Imagen gallery operations, including CPU text search, CPU image indexing and native Level Zero text and image inference. Preserve the CPU default, isolated workers, model checks, GPU lease, 768-component unit vectors, existing SQLite gallery and search APIs. Audio and arbitrary GGUF variants are outside the gallery contract.

1. Freeze the pinned llama.cpp and mtmd reference at ac8e1694d837b11ed0aab944a6a2eee34b9c4d80. Keep the existing build and route until numerical acceptance. Capture token IDs, vectors and ranking fixtures for multilingual text, whitespace, punctuation, special token strings, long inputs and deterministic images covering multiple aspect ratios. Reserve unseen cases. Keep weights and private material outside the repository.
2. Build a bounded GGUF v3 reader, validate metadata, tensor shape, type, offsets, overflow and duplicates before use. Map only needed weights for computation, skip audio, support BF16 and F32. Implement Gemma 4 tokenization including prefix, BOS/EOS, byte handling, merges and 1024 token admission. Test malformed files and require identical IDs.
3. Implement a shared C++ forward graph and CPU backend. Use FP32 residuals and accumulation, match reference operand rounding. Provide portable kernels with runtime SIMD acceleration where available. Cover 24 text blocks, local/global bidirectional masks, Q/K/V normalization, RoPE, gated GELU, per-layer input projections, scales, mean pooling, 768 projection and normalization. Compare intermediate values when parity fails.
4. Implement native image input and preprocessing, resize and patch boundaries, Gemma4V positions and 2D RoPE, 16 vision blocks, spatial pooling, normalization, projection and exact multimodal token sequence. Follow the 280 image-token budget and reference image behavior. Validate CPU embeddings first.
5. Implement GPU execution with existing XE Level Zero runtime, buffer ownership and embedded OpenCL modules. Use XMX where numerically compatible, add dedicated attention and elementwise kernels, avoid host transfers between layers. Validate dimensions, device budget, teardown and fallback. Build both Battlemage targets with zero spills. Exercise both modalities on B70.
6. Gate migration on exact test token IDs, finite unit vectors, minimum cosine to the CPU reference of 0.9999 text and 0.999 image for both backends. Compare top-10 overlap and top results on the existing gallery read-only and on a fixed image corpus. Investigate rank changes and near ties, never silently mix incompatible indexes. Measure cold/warm latency, RAM and VRAM. Check repeated requests, worker exit, no persistent GPU usage and error recovery.
7. Only after passing, remove llama.cpp/mtmd and Vulkan build dependencies. Simplify packaging, CI, docs and tests. Retain the reference binary and comparison data outside the repository. Run CPU, sanitizer, browser and GPU regressions. Back up the installed executable and database, check idle state, deploy locally and verify gallery search, generation service health and rollback. No external publication.

## Revision before implementation · AGY Gemini Neon High

The independent review flagged cross-process VRAM accounting, rounding, preprocessing and CPU-only linkage. The following refinements apply to the stages above.

* Freeze pooled CPU outputs, normalized vectors, image framing and token IDs. Include literal controls with special parsing disabled, limits and held-out examples. Check GGUF Gemma4 BPE metadata. Reject unsupported layouts under sanitizers.
* Scale token lookups only. Project the combined sequence into normalized per-layer inputs. Use unit attention scale, unweighted V RMS, grouped KV, symmetric local windows and full attention every sixth layer. Check GELU, mask boundaries and scalar/SIMD agreement. Use double for final norm.
* Match RGB8, 48-pixel alignment and fixed-point bicubic filtering. Combine learned X/Y tables and split NeoX rotary positions. Pool 3×3, scale by sqrt(768), RMS then project. The pinned files have no optional clamp or standardization tensors. Keep SHA checks mandatory.
* Select a supported adapter explicitly. Check available memory including other processes and reserve before uploading. Keep FP32 outputs, validate alignment and use scoped buffers. Separate CPU tests from Level Zero linkage. Check cold start, failure fallback, co-residency and resource release.
* Check norm error ≤ 1e-6 and scalar/SIMD cosine loss ≤ 1e-5. Test all three native/reference text and image combinations against reference scores, targeting absolute delta ≤ 0.001 and ≥ 9/10 overlap with differences confined to ties within 0.001. Investigate failures before switching. Incompatible vectors require a separate index.
* Exercise gallery tests unconditionally, check hashing without OpenSSL, sanitizers and bundled kernels. Audit notices and deployment rollback.

## Implementation and local validation · 17 December 2026

The shared forward graph lives in [engine.cpp](../src/imagegen/gemma/engine.cpp). The CPU implementation uses four OpenMP threads and chooses AVX-512 BF16 at runtime when available. The B70 path uses the same [XMX tile](../kernels/xmx_tile.clh) as the generation engine with FP32 stores. It keeps projections, attention, rotary application and pooling on device. Both paths use CPU tokenization, PNG decoding, resize, token lookup, rotary table creation and final mean and L2 normalization. The worker checks the pinned model digests. Text-only workers do not open the projector.

Studio keeps queries on CPU even during sleep. GPU indexing runs within the existing Speed lease and checks free memory via the Xe DRM memory-region query. An unavailable device or insufficient budget triggers CPU fallback. The startup hardware check runs in a short-lived child because initializing Level Zero in the server retained the render node and prevented exclusive admission on this host.

### Comparisons against the frozen CPU worker

The test set included 28 gallery queries (12 held out), two longer worker-only queries, a rejected overflow, 12 deterministic PNGs and four existing renders. All 30 admissible worker cases had identical token IDs including BOS/EOS. Both native paths rejected the overflow. The valid gallery subset includes queries at the 768-byte HTTP limit.

| Metric | Ryzen 5 7600 | Arc Pro B70 |
| --- | ---: | ---: |
| Minimum cosine, 28 gallery queries | 0.999991 | 0.999991 |
| Minimum cosine, all 30 worker queries | 0.999961 | 0.999948 |
| Minimum cosine, 16 images | 0.999969 | 0.999985 |
| Largest norm error | < 2e-8 | < 2e-8 |
| Largest score change on 69 existing vectors | 0.000579 | 0.000550 |
| Same first hit on existing gallery | 28/28 | 28/28 |
| Largest absolute delta over all three native/reference combinations on the image fixture | 0.000828 | 0.000758 |

All gallery comparisons retained at least 9 of 10 hits. On the synthetic and render set a first-place swap occurred at a reference gap below 0.000059. Top-ten membership changes involved scores within 0.000146. The index was retained unchanged. A 1,120-byte repetition sent directly to the worker reached an absolute score change of 0.00286, above the gallery target. It exceeds the HTTP admission limit. Revisit this case before increasing the limit.

The following measurements describe the initial native release. See the [subsequent CPU benchmark](../benchmarks/GEMMA-CPU.md) for paired timings against both the shipped and host-tuned llama.cpp workers.

Warm short queries took roughly 23–33 ms on CPU and 3–4 ms on B70. Four existing images took 7.3–9.2 s each on native CPU, 3.1–3.3 s on the CPU reference and 0.72–0.78 s on B70. These are local observations with some concurrent tests, including fallback indexing. CPU vision throughput remains an optimization opportunity. With cached verification the first short query took 81 ms on CPU and 197 ms on B70. A sampled four-image GPU run peaked 1,097,781,248 bytes above baseline and returned to baseline within one second of exit. Worker RSS reached 775 MB. The worker closed in 62 ms. Repeated renders retained generation weights. Forcing a 256 MiB worker cap produced two successful CPU indexes and zero failures.

### Regression checks

The CPU-only suite exercises malformed GGUF input, masking, grouped attention, rotary positions, matrix tails, gating, normalization and image preprocessing. The optional smoke test compares packaged worker output against frozen normalized vectors for a search query and a generated pattern. Supply the model directory and reserve the B70 before running the GPU command.

```sh
scripts/build.sh --test
build/test_imagegen_gemma build/xe-imagen "$MODEL_DIR" cpu
build/test_imagegen_gemma build/xe-imagen "$MODEL_DIR" b70
```

Local results included 26/26 Release tests, 26/26 ASan/UBSan tests, a separate real-model ASan/UBSan CPU smoke test, 4/4 targeted TSan tests and 54/54 browser tests. The no-OpenSSL build also passed gallery and shutdown checks and encoded a real query. All 143 kernels per target compiled without register spills. All six generation RGB replays matched. Hardware tests covered the B70 only. No weights or private gallery data are stored here.

### Pre-push review

The independent implementation review identified a timeout risk on machines without AVX-512 BF16. Forcing portable CPU math on the Ryzen test host took 18.35 s for one 1024×1024 image, excluding model checksum verification. CPU indexing now allows 120 s per request. Query and GPU workers retain the 30 s limit. Invalid images are reported separately so a rejected PNG does not disable GPU indexing for subsequent images.

The reference masks distances strictly greater than 512. The 768-byte gallery ceiling can still exercise this boundary. Two held-out queries had 777 and 770 tokens, respectively. Their embeddings are included in the gallery results above.
