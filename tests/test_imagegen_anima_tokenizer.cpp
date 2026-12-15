// SPDX-License-Identifier: Apache-2.0
#include "imagegen/backends/anima/segments.hpp"
#include "regression.hpp"
#include <cassert>
#include <vector>

int main() {
    using xe2::imagegen::anima::segments;
    auto weights = [](std::string_view text) {
        std::vector<float> result;
        segments(text, [&](const std::string&, float w) { result.push_back(w); });
        return result;
    };
    assert(weights(R"(a\(b\))") == std::vector<float>{1.f});
    assert(weights("(a:1.2)") == std::vector<float>{1.2f});
    for (auto input : {"(a:nan)", "(a:inf)", "(a:-inf)"}) {
        try { weights(input); assert(false); }
        catch (const std::invalid_argument&) {}
    }
    const auto nested = weights("((a:1.2):1.5)");
    assert(nested.size() == 1);
    pending(std::abs(nested.front() - 1.8f) < 1e-6f, "nested weights do not multiply");
}
