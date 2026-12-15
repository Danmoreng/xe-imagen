#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Explicit allowlist. Never package the checkout, output directory or model cache.
set -euo pipefail
cd "$(dirname "$0")/.."
exe="${BUILD_DIR:-build}/xe-imagen"
version=$("$exe" --version)
version=${version#XE Imagen }
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[a-z0-9.]+)?$ ]]
variant=core
if grep -q "^XE_GEMMA_SOURCE:PATH=." "${BUILD_DIR:-build}/CMakeCache.txt"; then variant=search; fi
name="xe-imagen-$version-linux-x86_64-$variant"
mkdir -p dist
tmp=$(mktemp -d dist/stage.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
dest="$tmp/$name"
mkdir -p "$dest/licenses" "$dest/tools/imagegen"
install -m 755 "$exe" "$dest/xe-imagen"
strip --strip-debug "$dest/xe-imagen"
install -m 644 LICENSE NOTICE CHANGELOG.md SECURITY.md "$dest"
install -m 644 web/src/studio/Bootstrap-LICENSE.txt third_party/*-LICENSE.txt "$dest/licenses"
install -m 644 web/dist/.vite/license.md "$dest/licenses/vue.md"
install -m 644 tools/imagegen/{anima-turbo,ideogram46-int8,flux3-int8,poster,workloads}.json "$dest/tools/imagegen"
install -m 644 docs/QUICKSTART.md docs/ANIMA.md "$dest"

"$dest/xe-imagen" options >/dev/null
tar -C "$tmp" --owner=0 --group=0 -czf "dist/$name.tar.gz" "$name"
(cd dist && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "Built dist/$name.tar.gz"
