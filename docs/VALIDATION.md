# Release validation on the Arc Pro B70

On 16 December 2026 the local release build of `cd35ecb78f855af26011fcf33c319dff6f9018cf` passed the checks below. The SHA-256 of the tested executable was `fae9fe18cdd702188682cc432f61cc485460f0ce0702005e07bb359baad0c141`. The results apply to the source build on PCI ID `0xe223`, IP 20.2.0 with 30.30 GiB reported by Level Zero. The follow-up commit contains documentation and measurements only.

| Check | Result |
| --- | --- |
| Release CTest | 24/24 |
| ASan and UBSan in a local CI container | 24/24 |
| TSan in a separate local container | 3/3 |
| Studio and Playwright via `npm test` | 34/34 |
| Offline compilation | 135 kernels per target across nine modules, zero spills on both bmg_g21 and bmg_g31 |
| GPU layout and boundary checks | Passed with `--qkv-w8a8` |
| RGB replay | All six model/profile pairs matched the [reviewed references](B70-NUMERICS.md) |
| Memory plan | All four Anima and FLUX.3 tracked peaks matched to the byte |
| Speed controls and residency | Passed model switches, preload, repeated renders, queue cancellation, 4K tiled decode interruption and retry |
| Fault injection and soak | 50 jobs, 17,442,204,742 tracked bytes before and after. Successful retries took 292 ms after cancellation and 307 ms after simulated allocation failure |

## Interpreting the measurements

At 1152 × 768 Anima used 6.39 GiB in Quality and 7.93 GiB in Speed. FLUX.3 used 21.43 and 16.53 GiB respectively. The allocator tracks engine allocations. Driver overhead and allocations by other applications fall outside these counts. On the B70, applying a 12 GiB cap admitted both Anima profiles and a 5 GiB cap rejected the workload. Physical validation on bmg_g21 remains open. See [device checks](QUICKSTART.md).

The [paired benchmark](../benchmarks/PAIRED.md) uses five measured images per profile after warmup and repeats the prompt. It includes a separate deterministic ComfyUI reference for every scored image. The [operational run](../benchmarks/observatory-release-b70.json) changed the prompt for each of 72 requests at production step counts. No request reused conditioning. These workloads answer different questions about latency. For decisions on approximations see the [Speed ablations](../benchmarks/ABLATIONS.md) and [Anima GEMM comparison](../benchmarks/ANIMA-GEMM.md). The single-pass GEMM changed scene details without a repeatable speed gain, so the release retains split-K.

## Repeating the checks

Use a fresh build directory, the pinned manifests, the offline Intel compiler and an idle B70. Set `M` to the Ideogram manifest and `R` to a new absolute output directory. Follow the [build instructions](../README.md#build-from-source) and install the browser test dependencies before running these commands.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DXE_TESTS=ON
cmake --build build -j8
cmake --build build --target test_imagegen_layout_gpu test_imagegen_fault_gpu -j8
ctest --test-dir build --output-on-failure
(cd web && npm test)
build/test_imagegen_layout_gpu kernels/build --qkv-w8a8
node tests/b70.mjs "$PWD/build/xe-imagen" "$M" "$R/replay"
node tests/b70_memory.mjs "$PWD/build/xe-imagen" "$M" "$R/replay" --caps
node tests/speed_controls.mjs "$PWD/build/xe-imagen" "$M" "$R/controls"
node tests/residency.mjs "$PWD/build/xe-imagen" "$M" --anima --flux3 --highres
node benchmarks/observatory.mjs "$PWD/build" "$M" "$R/observatory"
```

All checks ran locally. Hosted CI and a real EmbeddingGemma GGUF search were outside this validation. The optional TorchCompileModel experiment timed out during compilation. The paired results use stock ComfyUI and its deterministic mode.
