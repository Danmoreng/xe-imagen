// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <filesystem>
#include <string>

namespace xe2::imagegen {
using Vector768 = std::array<float, 768>;
void verify_gallery_models(const std::filesystem::path& models);
int gallery_worker(const std::filesystem::path&, std::string mode);

// Keep inference in a disposable instance of this executable. Closing the
// socket frees the whole Vulkan context before any change of GPU ownership.
class Embedder {
    int fd = -1, pid = -1;

  public:
    Embedder() = default;
    Embedder(const Embedder&) = delete;
    ~Embedder();
    void close();
    Vector768 encode(const std::filesystem::path& models, std::string mode, std::string input);
};
} // namespace xe2::imagegen
