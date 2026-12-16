#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/.."
sdk=false
tests=false
dir=${BUILD_DIR:-build}
gemma=
while (($#)); do
    case "$1" in
        --sdk) sdk=true ;;
        --test) tests=true ;;
        --gemma) gemma=${2:?Provide a local llama.cpp checkout}; shift ;;
        -h|--help) echo 'Usage: scripts/build.sh [--sdk] [--test] [--gemma /path/to/llama.cpp]'; exit 0 ;;
        *) echo "Unexpected option $1" >&2; exit 2 ;;
    esac
    shift
done
if "$sdk"; then
    root="$PWD/.cache/intel-$(sha256sum scripts/intel-ubuntu.lock | cut -c1-16)/usr"
    [[ -x "$root/bin/ocloc" ]] || { echo 'Run scripts/intel-sdk.sh first.' >&2; exit 1; }
    lib="$root/lib/x86_64-linux-gnu"
    export OCLOC="$root/bin/ocloc" CPATH="$root/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$root/local/lib:$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
for tool in cmake c++ node npm pkg-config "${OCLOC:-ocloc}"; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. See README.md, Build from source." >&2; exit 1; }
done
node -e 'if (+process.versions.node.split(".")[0] < 24) {console.error("Use Node.js 24 or newer.");process.exit(1)}'
pkg-config --print-errors --exists libpng icu-uc icu-i18n sqlite3
echo '#include <level_zero/ze_api.h>' | c++ -x c++ -fsyntax-only - || { echo "Install the Level Zero headers." >&2; exit 1; }
args=(-DXE_GEMMA_SOURCE=)
if [[ -n "$gemma" ]]; then
    test -f "$gemma/tools/mtmd/mtmd.h" || { echo "Expected the pinned llama.cpp checkout." >&2; exit 1; }
    # Instrument the CPU search path on GPU-free CI runners.
    vulkan=ON
    if [[ -n ${XE_SANITIZER:-} ]]; then vulkan=OFF; fi
    args=("-DXE_GEMMA_SOURCE=$(realpath "$gemma")" "-DGGML_VULKAN=$vulkan")
fi
cmake -DXE_SANITIZER="${XE_SANITIZER:-}" -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DXE_TESTS="$tests" "${args[@]}"
(cd web && npm ci --no-fund --no-audit)
targets=()
filter=()
if [[ ${XE_SANITIZER:-} == thread ]]; then
    targets=(--target xe-imagen)
    if "$tests"; then targets+=(test_imagegen_embedder); fi
    filter=(-R '^(test_imagegen_embedder|studio_(http|gallery|shutdown))$')
fi
cmake --build "$dir" --parallel "${JOBS:-4}" "${targets[@]}"
"$dir/xe-imagen" --version
if "$tests"; then ctest --test-dir "$dir" --no-tests=error --output-on-failure "${filter[@]}"; fi
