// SPDX-License-Identifier: Apache-2.0
// RGB SSIM at valid centers, Gaussian 11x11, sigma 1.5, population moments.
#include <png.h>
#include "../src/sha256.hpp"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

struct RGB {
    unsigned width, height;
    std::vector<unsigned char> data;
    explicit RGB(const char* path) {
        png_image p{};
        p.version = PNG_IMAGE_VERSION;
        if (!png_image_begin_read_from_file(&p, path))
            throw std::runtime_error(p.message);
        width = p.width;
        height = p.height;
        if (width < 11 || height < 11 || width > 8192 || height > 8192 ||
            width * height > 4096 * 4096 || p.format != PNG_FORMAT_RGB) {
            png_image_free(&p);
            throw std::runtime_error("Expected an 8-bit RGB render");
        }
        data.resize(PNG_IMAGE_SIZE(p));
        if (!png_image_finish_read(&p, nullptr, data.data(), 0, nullptr))
            throw std::runtime_error(p.message);
    }
};

int main(int argc, char** argv) try {
    const bool json = argc == 4 && std::string_view(argv[3]) == "--json";
    if (argc != 3 && !json)
        throw std::runtime_error("Usage: ssim reference.png candidate.png [--json]");
    const RGB a(argv[1]), b(argv[2]);
    if (a.width != b.width || a.height != b.height)
        throw std::runtime_error("Image dimensions differ");
    double total = 0;
    std::array<double, 11> weights{};
    double norm = 0;
    for (int i = -5; i <= 5; ++i)
        norm += weights[i + 5] = std::exp(-i * i / 4.5);
    for (auto& k : weights)
        k /= norm;
    constexpr double c1 = 2.55 * 2.55, c2 = 7.65 * 7.65;
    const unsigned w = a.width - 10;
    std::vector<std::array<double, 4>> lines(11 * w);
    for (unsigned c = 0; c < 3; ++c) {
        for (unsigned y = 0; y < a.height; ++y) {
            for (unsigned x = 0; x < w; ++x) {
                auto& row = lines[y % 11 * w + x];
                row = {};
                for (unsigned i = 0; i < 11; ++i) {
                    const auto p = (y * a.width + x + i) * 3 + c;
                    const double u = a.data[p], v = b.data[p];
                    row[0] += weights[i] * u;
                    row[1] += weights[i] * v;
                    row[2] += weights[i] * (u * u + v * v);
                    row[3] += weights[i] * u * v;
                }
                if (y < 10)
                    continue;
                std::array<double, 4> means{};
                for (unsigned j = 0; j < 11; ++j)
                    for (unsigned i = 0; i < 4; ++i)
                        means[i] += weights[j] * lines[(y - 10 + j) % 11 * w + x][i];
                const auto [u, v, energy, cross] = means;
                const double sq = u * u + v * v;
                total += (2 * u * v + c1) * (2 * (cross - u * v) + c2) /
                         ((sq + c1) * (energy - sq + c2));
            }
        }
    }
    const double ssim = total / (3.0 * w * (a.height - 10));
    std::cout << std::setprecision(12);
    if (json) {
        double absolute = 0;
        for (size_t i = 0; i < a.data.size(); ++i)
            absolute += std::abs(int(a.data[i])-int(b.data[i]));
        std::cout << "{\"width\":" << a.width << ",\"height\":" << a.height
                  << ",\"ssim\":" << ssim << ",\"mae\":" << absolute/a.data.size()
                  << ",\"reference_rgb_sha256\":\"" << xe2::sha256_hex(xe2::sha256_bytes(a.data))
                  << "\",\"candidate_rgb_sha256\":\"" << xe2::sha256_hex(xe2::sha256_bytes(b.data)) << "\"}\n";
    } else std::cout << ssim << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
