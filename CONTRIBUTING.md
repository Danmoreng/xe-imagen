# Contributing to XE Imagen

Open an issue for significant design changes. Keep code, documentation and UI text in English. Use small, focused changes and preserve existing attribution. Contributions to the project code use Apache-2.0.

1. Follow the source build in the README and run `scripts/build.sh --test`.
2. Run `(cd web && npx --no-install playwright-core install chromium && npm test)` for Studio changes.
3. For GPU changes include the GPU model, driver and compiler versions, workload, seed, mode, cold versus warm state and timings. Separate image similarity from subjective quality.
4. Check `git diff --check` and inspect the staged files. Never commit model files, exported tokenizer assets, private prompts, reference images, gallery databases or local paths.

The continuous integration workflow builds both editions and runs the CPU and browser suites. Actual GPU results require a dedicated device.
