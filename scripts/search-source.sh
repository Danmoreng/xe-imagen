#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/.."
dest=.cache/llama.cpp
pin=ac8e1694d837b11ed0aab944a6a2eee34b9c4d80
if [[ ! -e "$dest" ]]; then
    git init -q "$dest"
    git -C "$dest" fetch --no-tags --depth=1 https://github.com/ggml-org/llama.cpp.git "$pin"
    git -C "$dest" checkout -q --detach FETCH_HEAD
fi
[[ "$(git -C "$dest" rev-parse HEAD)" == "$pin" && -z "$(git -C "$dest" status --porcelain)" ]] || {
    echo 'Expected the pinned, unmodified llama.cpp tree in .cache/llama.cpp.' >&2
    exit 1
}
