// SPDX-License-Identifier: Apache-2.0
#include "host_util.hpp"
#include "regression.hpp"
#include <bit>
#include <cassert>

int main() {
    auto bf = [](uint32_t bits) { return xe2::f32_to_bf16_rn(std::bit_cast<float>(bits)); };
    assert(bf(0x3f808000) == 0x3f80 && bf(0x3f818000) == 0x3f82);
    assert(bf(0x7f800000) == 0x7f80 && bf(0xff800000) == 0xff80);
    assert(bf(1) == 0 && bf(0x80000000) == 0x8000);
    assert(bf(0x7fc00000) == 0x7fc0);
    for (auto bits : {0x7f800001u, 0x7fffffffu, 0xffffffffu})
        pending((bf(bits) & 0x7fff) > 0x7f80, "BF16 rounding loses NaN");
}
