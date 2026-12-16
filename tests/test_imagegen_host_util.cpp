// SPDX-License-Identifier: Apache-2.0
#include "host_util.hpp"
#include "sha256.hpp"
#include "imagegen/compute.hpp"
#include <bit>
#include <cassert>

int main() {
    auto bf = [](uint32_t bits) { return xe2::f32_to_bf16_rn(std::bit_cast<float>(bits)); };
    assert(bf(0x3f808000) == 0x3f80 && bf(0x3f818000) == 0x3f82);
    assert(bf(0x7f800000) == 0x7f80 && bf(0xff800000) == 0xff80);
    assert(bf(1) == 0 && bf(0x80000000) == 0x8000);
    assert(bf(0x7fc00000) == 0x7fc0);
    for (auto bits : {0x7f800001u, 0x7fffffffu, 0xffffffffu})
        assert((bf(bits) & 0x7fff) > 0x7f80);
    xe2::Sha256 sha;
    assert(sha.finish() == xe2::sha256_bytes({}));
    try { sha.finish(); assert(false); } catch (const std::logic_error&) {}
    try { sha.update({}); assert(false); } catch (const std::logic_error&) {}
    alignas(4) uint8_t data[8]{};
    xe2::TensorView t{};
    t.data = data;
    t.nbytes = 8;
    assert(xe2::imagegen::view<float>(t).size() == 2);
    t.data++;
    try { xe2::imagegen::view<float>(t); assert(false); } catch (const std::runtime_error&) {}
    t.data = data;
    t.nbytes = 7;
    try { xe2::imagegen::view<float>(t); assert(false); } catch (const std::runtime_error&) {}
}
