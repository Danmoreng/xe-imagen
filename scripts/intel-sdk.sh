#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Extract pinned Intel compiler and Level Zero packages locally. No GPU or root required.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -m) == x86_64 ]] || { echo "The pinned SDK requires Linux x86-64." >&2; exit 1; }
for tool in curl dpkg-deb sha256sum; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
mkdir -p .cache
stage=$(mktemp -d .cache/xe-sdk.XXXXXX)
trap 'rm -rf "$stage"' EXIT
while read -r hash url; do
    echo "Fetching ${url##*/}"
    curl -fsSL --proto '=https' --retry 3 --max-time 180 "$url" -o "$stage/package.deb"
    echo "$hash  $stage/package.deb" | sha256sum -c -
    dpkg-deb -x "$stage/package.deb" "$stage/root"
done < scripts/intel-ubuntu.lock
ln -s ocloc-26.35.1 "$stage/root/usr/bin/ocloc"
test -x "$stage/root/usr/bin/ocloc"
test -f "$stage/root/usr/include/level_zero/ze_api.h"
# Keep the pinned SDK separate from the machine's installed runtime and driver.
destination=.cache/intel-$(sha256sum scripts/intel-ubuntu.lock | cut -c1-16)
if [[ ! -e $destination ]]; then mv "$stage/root" "$destination"; fi
echo "Ready. Run scripts/build.sh --sdk"
