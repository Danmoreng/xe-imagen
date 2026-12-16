// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "models.hpp"
#include <algorithm>
#include <memory>
#include <type_traits>
#include <utility>

namespace xe2::imagegen {
// Bytes allocated through Level Zero, not whole-card usage. Image includes
// the base encoder and scratch space. Magic is a separate LoRA-patched model.
struct Residency {
    uint64_t image = 0, magic = 0, encoder = 0;
    uint64_t mode = 0; // 0 empty, 1 Quality, 2 Speed
    Family family = default_model.family;
};
static_assert(std::is_trivially_copyable_v<Residency>);

constexpr uint64_t encoder_budget = 7000000000ULL;
constexpr uint64_t available(uint64_t limit, uint64_t occupied) {
    return occupied < limit ? limit - occupied : 0;
}

struct ResidentModel {
    virtual ~ResidentModel() = default;
    virtual Residency info() const = 0;
    // Opt in only if the backend can coexist with the Magic Prompt encoder.
    virtual bool share_with_magic() const { return false; }
    virtual uint64_t joint_budget() const { return 0; }
    virtual void trim_to(uint64_t) {}
};

// One owner on the inference thread. Validate inputs before replacing a
// session. Free the old GPU allocations before constructing its successor.
class ImageCache {
    std::unique_ptr<ResidentModel> active;
public:
    Residency info() const { return active ? active->info() : Residency{}; }
    template<class T> T* get() const { return dynamic_cast<T*>(active.get()); }
    template<class T, class... Args> T* replace(Args&&... args) {
        active.reset();
        auto next = std::make_unique<T>(std::forward<Args>(args)...);
        auto* model = next.get();
        active = std::move(next);
        return model;
    }
    void prepare_magic(bool speed) {
        if (active && (!speed || !active->share_with_magic())) active.reset();
    }
    void make_room(uint64_t bytes) {
        prepare_magic(true);
        if (!active) return;
        const auto room = available(active->joint_budget(), bytes);
        if (info().image > room) active->trim_to(room);
        if (info().image > room) active.reset();
    }
};
} // namespace xe2::imagegen
