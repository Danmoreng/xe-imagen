// SPDX-License-Identifier: Apache-2.0
#include "imagegen/residency.hpp"
#include <cassert>
#include "gpu_support.hpp"
#include <string_view>
using xe2::gpu_support;
constexpr uint64_t joint_limit = 1024;
static_assert(!gpu_support(1,0xe223,0,100,10).supported());
static_assert(!gpu_support(0x8086,0xe223,19u<<22,100,10).supported());
static_assert(!gpu_support(0x8086,0xe223,0,100,0).supported());
static_assert(!gpu_support(0x8086,0xe223,0,0,1).supported());
static_assert(std::string_view(gpu_support(0x8086,0xe223,0,100,10).tier) == "verified");
static_assert(std::string_view(gpu_support(0x8086,0xe20b,0,100,10).tier) == "experimental");
static_assert(std::string_view(gpu_support(0x8086,0xe223,(20u<<22)|(1u<<14),100,10).arch) == "bmg_g21");
#include <stdexcept>

using namespace xe2::imagegen;
namespace {
int live = 0;
struct Fake : ResidentModel {
    uint64_t bytes = 100;
    Fake() { assert(!live); ++live; }
    ~Fake() override { --live; }
    Residency info() const override { return {bytes,0,bytes-80,2,Family::ideogram}; }
    bool share_with_magic() const override { return true; }
    uint64_t joint_budget() const override { return joint_limit; }
    void trim_to(uint64_t budget) override { bytes = std::max<uint64_t>(80,budget); }
};
struct Exclusive final : Fake {
    Residency info() const override { return {bytes,0,0,1,Family::flux3}; }
    bool share_with_magic() const override { return false; }
};
struct Broken final : Fake {
    Broken() { throw std::runtime_error("load failed"); }
};
}

int main() {
    ImageCache slot;
    assert(!slot.info().mode && !slot.get<Exclusive>());
    auto* a = slot.replace<Fake>();
    assert(slot.get<Fake>() == a && !slot.get<Exclusive>());
    slot.make_room(joint_limit - 85);
    assert(slot.info().image == 85 && slot.info().encoder == 5);
    slot.make_room(joint_limit - 79);
    assert(!live && !slot.info().mode);
    slot.replace<Fake>();
    slot.replace<Exclusive>();
    assert(slot.info().family == Family::flux3 && live == 1);
    slot.prepare_magic(true);
    assert(!live);
    slot.replace<Fake>();
    slot.prepare_magic(false);
    assert(!live);
    slot.replace<Exclusive>();
    try {
        slot.replace<Broken>();
        assert(false);
    } catch (const std::runtime_error&) {}
    assert(!live && !slot.info().image);
    slot.replace<Fake>();
    slot.make_room(joint_limit + 1);
    assert(!live);
}
