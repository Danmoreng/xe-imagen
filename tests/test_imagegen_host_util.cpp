// SPDX-License-Identifier: Apache-2.0
#include "env_num.hpp"
#include "host_util.hpp"
#include "sha256.hpp"
#include "imagegen/compute.hpp"
#include "imagegen/encoder_layout.hpp"
#include <bit>
#include <cassert>

int main() {
    for (size_t tokens : {1, 80, 160, 2000, 2048}) {
        for (size_t inner : {9728, 12288}) {
            const xe2::imagegen::EncoderLayout a(tokens, inner);
            assert(a.q == tokens * 4096 && a.k - a.q == tokens * 4096);
            assert(a.v - a.k == tokens * 1024 && a.gate - a.v == tokens * 1024);
            assert(a.up - a.gate == tokens * inner && a.elements - a.up == tokens * inner);
        }
    }
    constexpr auto knob = "XE_TEST_KNOB";
    unsetenv(knob);
    assert(xe2::env_flag(knob,true));
    setenv(knob,"oFf",1);
    assert(!xe2::env_flag(knob));
    setenv(knob,"TrUe",1);
    assert(xe2::env_flag(knob));
    setenv(knob,"+2.5e-1",1);
    assert(xe2::env_num(knob,0.,0.,1.) == .25);
    for (auto bad : {" 1","1 ","1,0","+-1","nan","inf","0x1","1e500","2",""}) {
        setenv(knob,bad,1);
        try { xe2::env_num(knob,0.,-1.,1.,xe2::EmptyIs::Error); assert(false); } catch (const std::runtime_error&) {}
        if (*bad) try { xe2::env_flag(knob); assert(false); } catch (const std::runtime_error&) {}
    }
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
