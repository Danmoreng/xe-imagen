# Contributing to XE Imagen

Open an issue for significant design changes. Keep code, documentation and UI text in English. Use small, focused changes and preserve existing attribution. Contributions to the project code use Apache-2.0.

1. Follow the source build in the README and run `scripts/build.sh --test`.
2. Run `(cd web && npx --no-install playwright-core install chromium && npm test)` for Studio changes.
3. For GPU changes include the GPU model, driver and compiler versions, workload, seed, mode, cold versus warm state and timings. Separate image similarity from subjective quality.
4. Check `git diff --check` and inspect the staged files. Never commit model files, exported tokenizer assets, private prompts, reference images, gallery databases or local paths.

The continuous integration workflow builds both editions and runs the CPU and browser suites. Actual GPU results require a dedicated device.

## Regression checks

The Linux workflow runs ASan and UBSan together on the complete CPU suite.
Manual workflow dispatch also runs TSan separately on Studio HTTP, worker shutdown and Gallery.
For local runs with the pinned SDK, run `scripts/intel-sdk.sh` first, then use
separate build directories. The build script keeps the SDK library path active
for CTest and the Node subprocesses.

```sh
BUILD_DIR=build-asan XE_SANITIZER=address,undefined scripts/build.sh --sdk --test
BUILD_DIR=build-tsan XE_SANITIZER=thread scripts/build.sh --sdk --test
```

Known defects have executable reproducers. Normal runs check the current
behavior and flag obsolete reproducers. To demonstrate a failure before a fix,
run the affected suite with the desired contract enabled, for example
`XE_STRICT_REGRESSIONS=1 ctest --test-dir build -R host_util --output-on-failure`.
Replace the corresponding `pending()` or conditional expectation with a
permanent assertion in the same patch as the fix. Other pending cases in that
suite can still fail in strict mode.

## B70 image regression

[The frozen fixture](tests/fixtures/b70.json) records the source revision,
toolchain, model manifests, inputs and first measurements for six renders.
Use a release build, an idle B70, the three stock manifests and prepared
tokenizers. Each case starts a new process. Choose a new archive directory
outside the checkout and keep it with the original PNGs and reports.

```sh
node tests/b70.mjs build/xe-imagen "$M" "$ARCHIVE"
node tests/b70.mjs --check "$ARCHIVE"
cmake --build build --target test_imagegen_layout_gpu
build/test_imagegen_layout_gpu kernels/build --qkv-w8a8
```

Here `M` points to the Ideogram manifest as in the README. Replay checks
manifest digests before rendering. Both commands compare the reported job
parameters, noise and decoded RGB digests against the committed fixture.
The offline check reads reports only. Inspect timing and tracked peak allocation
deltas separately. File cache state can change load times substantially, and
single runs do not establish a speedup. Two independent captures of the base
revision agreed on every RGB digest. Keep reference updates separate from
changes under test.

### B70 allocation and recovery checks

On an idle B70 with the same Ideogram manifest and tokenizer, use a fresh
output directory outside the checkout. The Linux test executable uses linker
wrappers to fail selected Level Zero allocations and kernel launches. The
production CLI contains no fault injection.

```sh
cmake --build build --target test_imagegen_fault_gpu
build/test_imagegen_fault_gpu kernels/build "$M" "$RECOVERY_ARCHIVE"
```

The test retries a failed Magic Prompt load, KV growth and an interrupted
Ideogram render in the same sessions. It checks recorded work, timestamps,
resize failures, corrupt input and cancellation. It also compares 50 consecutive
RGB hashes and resident byte counts against a warm render. The independent
allocation counter tracks successful device allocations and frees through
Level Zero. Driver caches and host allocations are outside this count.

### Studio failure tests

The CPU suite runs without a GPU. It exercises more idle connections than
server threads, concurrent GPU control requests, malformed images, shutdown
of a guard that ignores SIGTERM, and allocation failure at each step of
batch admission. The shutdown test includes the real 5 s grace period and
3 s termination timeout. Run the separate residency suite only on an idle
B70 with all three model manifests installed.

```sh
ctest --test-dir build -R 'studio_|admission' --output-on-failure
node tests/residency.mjs build/xe-imagen "$M" --anima --flux3 --highres
```
