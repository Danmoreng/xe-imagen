// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen to access tensor metadata in the owning store.
#pragma once
#include "compute.hpp"
#include "encoder.hpp"
#include "trajectory.hpp"
#include <string_view>

namespace xe2::imagegen {
constexpr int text_rows = 29;
constexpr int layers = 34, steps = 12, elements = 128*image_rows;
constexpr size_t latent_bytes = elements * sizeof(float);

struct Condition {
    uint16_t *mods, *last;
    void* caption;
    double mod_error = 0, final_error = 0, caption_error = 0;
};

// Prepare once per prompt and schedule, before the first block. The encoder
// provides [token, hidden, tap]. Optional captures are only used for checks
// unless no external encoder features were supplied. The caller retains
// either matching projection independently. Adaptive stepping overwrites
// its three existing time rows in place and preserves the caption.
Condition condition(IdeogramDevice& gpu, const SafetensorsStore& source,
                    const SafetensorsStore* refs, const BlockFixture* f,
                    std::span<const float> sigma, std::span<const float> encoded = {},
                    std::span<const uint16_t> reference = {},
                    Condition retained = {}, bool adaptive = false);
} // namespace xe2::imagegen
