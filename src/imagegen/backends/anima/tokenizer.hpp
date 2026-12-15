// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "imagegen/prompt.hpp"

namespace xe2::imagegen::anima {
struct Conditioning {
    std::vector<int64_t> qwen, t5;
    std::vector<float> weights;
    bool operator==(const Conditioning&) const = default;
};
Conditioning tokenize(const PromptTokenizer&, const std::filesystem::path&, const std::string&);
} // namespace xe2::imagegen::anima
