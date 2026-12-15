// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace xe2::imagegen {
// The Flux2 VAE packs four 32-channel latent cells into one image token.
// The transformer owns its position encoding and time grid.
class Flux2VaeGeometry {
public:
    static constexpr std::size_t patch_features = 128;

    Flux2VaeGeometry(int width, int height) : width_(width), height_(height) {
        if (width < 256 || height < 256 || width > 8192 || height > 8192 ||
            width % 16 || height % 16 || width > 6 * height || height > 6 * width ||
            width * height > 4096 * 4096)
            throw std::invalid_argument("unsupported Flux2 VAE image dimensions");
    }

    std::size_t image_rows() const { return (width_ / 16) * (height_ / 16); }
    std::size_t latent_elements() const { return image_rows() * patch_features; }

    // Pure layout change from [32, H/8, W/8] to [H/16, W/16, 2, 2, 32].
    std::vector<float> pack_latent(std::span<const float> chw) const {
        if (chw.size() != latent_elements()) throw std::invalid_argument("wrong VAE latent size");
        std::vector<float> packed(chw.size());
        for_each_feature([&](std::size_t p, std::size_t c) {
            if (!std::isfinite(chw[c])) throw std::invalid_argument("non-finite VAE latent");
            packed[p] = chw[c];
        });
        return packed;
    }

    // Reverse the permutation. When preparing decoder input, supply the
    // vendor's LATENT_SCALE and LATENT_SHIFT from latent_norm.py in packed order.
    std::vector<float> unpack_latent(std::span<const float> packed, std::span<const float> scale = {},
                                     std::span<const float> shift = {}) const {
        if (packed.size() != latent_elements()) throw std::invalid_argument("wrong packed latent size");
        if (!scale.empty() || !shift.empty()) {
            if (scale.size() != patch_features || shift.size() != patch_features)
                throw std::invalid_argument("expected 128 latent scales and shifts");
            for (std::size_t i = 0; i < patch_features; ++i)
                if (!std::isfinite(scale[i]) || scale[i] <= 0 || !std::isfinite(shift[i]))
                    throw std::invalid_argument("invalid latent statistics");
        }
        std::vector<float> chw(packed.size());
        for_each_feature([&](std::size_t p, std::size_t c) {
            float value = packed[p];
            if (!scale.empty()) {
                const auto f = p % patch_features;
                const volatile float scaled = value * scale[f];
                value = scaled + shift[f];
            }
            if (!std::isfinite(value)) throw std::invalid_argument("non-finite decoder input");
            chw[c] = value;
        });
        return chw;
    }

protected:
    int width_, height_;

private:
    template <class Fn>
    void for_each_feature(Fn fn) const {
        const int h = height_ / 8, w = width_ / 8;
        std::size_t packed = 0;
        for (int y = 0; y < h; y += 2)
            for (int x = 0; x < w; x += 2)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        for (int channel = 0; channel < 32; ++channel)
                            fn(packed++, (channel * h + y + dy) * w + x + dx);
    }
};

} // namespace xe2::imagegen
