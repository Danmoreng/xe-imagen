// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace xe2::imagegen {
// Qwen3-VL uses 128 channels per head (64 frequency pairs).
// For image tokens only the first 20 H/W pairs interleave.
inline std::array<float, 2> qwen_rotary(const std::array<std::int32_t, 3>& pos, int bin) {
    const int axis = bin < 60 ? bin % 3 : 0;
    const float angle = float(pos[axis]) * (1.0f / std::pow(5000000.0f, float(bin) / 64.0f));
    return {std::cos(angle), std::sin(angle)};
}

inline void check_text_rows(std::size_t rows) {
    if (rows == 0 || rows > 2048)
        throw std::invalid_argument("Qwen3-VL needs 1..2048 rendered text tokens");
}

} // namespace xe2::imagegen
