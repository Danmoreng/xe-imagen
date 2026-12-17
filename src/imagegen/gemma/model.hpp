// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <bit>
#include <filesystem>
#include <unordered_map>
#include <vector>
#include <stdexcept>
#include <cstdint>
namespace xe2::imagegen::gemma {
inline void require(bool good, const char *why) {
    if (!good)
        throw std::runtime_error(why);
}
inline float expand(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
struct Tensor {
    const void *data;
    std::vector<uint64_t> shape;
    bool bf16;
};
struct Mapping {
    const char *data;
    size_t size;
    explicit Mapping(const std::filesystem::path &);
    ~Mapping();
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
};
class Model {
    Mapping file;
    int bytes[256]{};
    std::unordered_map<std::string, Tensor> tensors;
    std::unordered_map<std::string_view, int> tokens, merges;

  public:
    Model(const std::filesystem::path &, bool vision);
    std::vector<int> tokenize(const std::string &) const;
    const Tensor &get(const std::string &, std::initializer_list<uint64_t>, bool bf16 = false) const;
};
} // namespace xe2::imagegen::gemma
