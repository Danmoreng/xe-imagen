// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>

namespace xe2::imagegen {
// Emitted only at safe stage boundaries. A zero total means that the
// sampler or language model decides the length dynamically.
enum class Phase : uint32_t { loading, encoding, sampling, decoding, saving, prefill, enhancing };
struct Progress {
    Phase phase;
    uint32_t step, total, pass;
};
struct Cancelled {};
using Observer = std::function<bool(Progress)>;

// Only the inference thread installs an observer. CLI calls and concurrent
// HTTP validation never see another job's cancellation flag.
class ObserveJob {
    inline static thread_local const Observer* current = nullptr;
    const Observer* previous = current;

  public:
    explicit ObserveJob(const Observer& observer) { current = &observer; }
    ~ObserveJob() { current = previous; }
    static void report(Phase phase, size_t step = 0, size_t total = 0, size_t pass = 0) {
        if (current && !(*current)({phase, uint32_t(step), uint32_t(total), uint32_t(pass)}))
            throw Cancelled{};
    }
};
} // namespace xe2::imagegen
