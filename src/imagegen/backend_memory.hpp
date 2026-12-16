// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "models.hpp"
#include <algorithm>
#include <cstdint>

namespace xe2::imagegen {
// Counts below are device bytes, except for dimensions and frame_words.
// Keep the full diffusion context even when a smaller VAE is selected.
struct AnimaMemory {
    static constexpr int hidden = 2048, text = 2048, slots = 32;
    static constexpr int rows = (Anima::profile.max_side / 16) * (Anima::profile.max_side / 16);
    static constexpr uint64_t scratch_words = 16384ULL * 512 * 9;
    static constexpr uint64_t frame_words(uint64_t pixels) {
        return std::max<uint64_t>(pixels * 128, uint64_t(rows) * hidden * 7);
    }
    static constexpr uint64_t workspace(uint64_t pixels) { return 3 * frame_words(pixels) * 2; }
    static constexpr uint64_t fixed(int depth) {
        // Device row buffers, scratch, text/conditioning, time modulation, GELU, rotary.
        return 2 * (5ULL * 4096 * hidden + scratch_words + 2 * text * 1024 + 5 * hidden +
                    uint64_t(slots) * (3 * depth + 1) * 3 * hidden + 65536) +
               rows * 128 * 4;
    }
    static constexpr bool packed(uint64_t n, uint64_t k) {
        return (k == hidden && (n == hidden || n == 4 * hidden)) || (k == 4 * hidden && n == hidden);
    }
};

struct FluxMemory {
    static constexpr int d = 3072, f = 9216, text = 2048, refs = 40960;
    static constexpr int rows = 65536 + refs + text;
    static constexpr uint64_t workspace(uint64_t pixels) { return 3 * pixels * 512 + (pixels + 512) * 8; }
    static constexpr uint64_t fixed() {
        // Residual + QKV, codes + scales, gate/up, latent, trajectory, rope.
        constexpr uint64_t per_row = 5 * d * 2 + f + 4 + f * 2 + 128 * (2 + 4 + 4);
        constexpr uint64_t other = 2ULL * (text * (2 * d + 20480) + 256 * 3 * 200 + 15 * d + refs * 128);
        return rows * per_row + other + 16384ULL * 9 * 512 * 2 + 32 * 8 + 65536 * 2;
    }
    static constexpr uint64_t encoder_scratch(uint64_t tokens) {
        const auto bytes = ((tokens + 79) / 80 * 80) * (2 * 4096 + 2 * 1024 + 2 * 9728) * 4;
        return bytes > 4096 * 4608 * 2 ? bytes : 0;
    }
};
} // namespace xe2::imagegen
