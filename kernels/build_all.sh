#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
# Modified for XE Imagen. Check every dispatched kernel on both targets.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
exec node build.mjs
