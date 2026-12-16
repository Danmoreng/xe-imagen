// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>

namespace xe2::imagegen {
// FP32 element offsets. Attention reads Q while writing a full 32-head
// result at x, including on the 2560-wide FLUX.3 text tower.
struct EncoderLayout {
    static constexpr int query = 4096, kv = 1024;
    size_t q, k, v, gate, up, elements;
    constexpr EncoderLayout(size_t tokens, size_t inner)
        : q(tokens * query), k(q + tokens * query), v(k + tokens * kv),
          gate(v + tokens * kv), up(gate + tokens * inner), elements(up + tokens * inner) {}
};
} // namespace xe2::imagegen
