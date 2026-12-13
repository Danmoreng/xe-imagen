// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>

namespace xe2::imagegen {
// Bytes allocated through Level Zero, not whole-card usage. Image includes
// the base encoder and scratch space. Magic is a separate LoRA-patched model.
struct Residency {
    uint64_t image = 0, magic = 0, encoder = 0;
    uint64_t mode = 0; // 0 empty, 1 Quality, 2 Speed
};
struct ImageState;
struct ImageCache {
    std::shared_ptr<ImageState> state;
    Residency info() const;
    void make_room(uint64_t bytes);
};
constexpr uint64_t joint_limit = 29ULL << 30;
constexpr uint64_t encoder_budget = 7000000000ULL;
constexpr uint64_t available(uint64_t limit, uint64_t occupied) {
    return occupied < limit ? limit - occupied : 0;
}
} // namespace xe2::imagegen
