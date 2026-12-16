// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xe2 {
enum class EmptyIs { Default, Error };

// Decimal only, with no locale, leading whitespace, trailing units or clamping.
template<class T>
T env_num(const char* name, T fallback, T lo, T hi, EmptyIs empty = EmptyIs::Default) {
    const char* raw = std::getenv(name);
    if (!raw || (!*raw && empty == EmptyIs::Default)) return fallback;
    std::string_view input(raw);
    if (input.starts_with('+') && !input.starts_with("+-")) input.remove_prefix(1);
    T value{};
    auto end = input.data() + input.size();
    auto result = std::from_chars(input.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value) || value < lo || value > hi)
        throw std::runtime_error(std::string(name) + " must be a decimal number in [" +
                                 std::to_string(lo) + ", " + std::to_string(hi) + "] (got '" + raw + "')");
    return value;
}

inline bool env_flag(const char* name, bool fallback = false) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    std::string value(raw);
    for (char& c : value)
        if ('A' <= c && c <= 'Z') c = char(c - 'A' + 'a');
    if (value == "1" || value == "true" || value == "yes" || value == "on") return true;
    if (value == "0" || value == "false" || value == "no" || value == "off") return false;
    throw std::runtime_error(std::string(name) + " must be 0/1, true/false, yes/no or on/off (got '" + raw + "')");
}
} // namespace xe2
