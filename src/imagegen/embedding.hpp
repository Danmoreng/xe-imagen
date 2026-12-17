// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <stdexcept>

namespace xe2::imagegen {
using Vector768 = std::array<float, 768>;
struct InvalidGalleryImage : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// Portable CPU vision may take much longer than text or GPU inference.
constexpr int embedding_timeout_seconds(std::string_view mode) {
    return mode == "cpu" ? 120 : 30;
}
void verify_gallery_models(const std::filesystem::path& models, bool images = true);
int gallery_worker(const std::filesystem::path&, std::string mode);

// Keep inference in a disposable instance of this executable. Closing the
// socket frees the whole Level Zero context before any change of GPU ownership.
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
