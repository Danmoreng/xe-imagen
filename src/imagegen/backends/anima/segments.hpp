// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xe2::imagegen::anima {
// Match weighted prompt segments independently on both token streams.
// Only the adapter's output is multiplied by the per-token strength.
template<class Emit>
void segments(std::string_view text, const Emit& consume, float weight = 1, int depth = 0) {
    if (depth > 32 || !std::isfinite(weight))
        throw std::invalid_argument("Invalid prompt weight nesting");
    auto emit = [&](std::string_view part) {
        if (part.empty())
            return;
        std::string plain;
        for (size_t i = 0; i < part.size(); ++i) {
            if (part[i] == '\\' && i + 1 < part.size() && (part[i + 1] == '(' || part[i + 1] == ')'))
                ++i;
            plain.push_back(part[i]);
        }
        consume(plain, weight);
    };
    size_t start = 0, group = 0;
    int level = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
            ++i;
            continue;
        }
        if (text[i] == '(' && level++ == 0)
            group = i;
        if (text[i] != ')' || !level || --level)
            continue;
        emit(text.substr(start, group - start));
        auto inner = text.substr(group + 1, i - group - 1);
        auto colon = inner.rfind(':');
        float scale = weight * 1.1f;
        if (colon != inner.npos && colon > 0) {
            auto value = inner.substr(colon + 1);
            float strength;
            auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), strength);
            if (end == value.data() + value.size() && ec == std::errc::result_out_of_range)
                throw std::invalid_argument("Prompt weight out of range");
            if (ec == std::errc{} && end == value.data() + value.size()) {
                scale = weight * strength;
                inner = inner.substr(0, colon);
            }
        }
        segments(inner, consume, scale, depth + 1);
        start = i + 1;
    }
    emit(text.substr(start));
}
} // namespace xe2::imagegen::anima
