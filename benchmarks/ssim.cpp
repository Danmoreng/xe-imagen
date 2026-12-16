// SPDX-License-Identifier: Apache-2.0
// RGB SSIM at valid centers, Gaussian 11x11, sigma 1.5, population moments.
#include <png.h>
#include "../src/sha256.hpp"
#include <array>
#include <algorithm>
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

template<unsigned channels, class Image>
std::pair<double,double> similarity(const Image& a, const Image& b) {
    double total = 0, contrast = 0;
    std::array<double, 11> weights{};
    double norm = 0;
    for (int i = -5; i <= 5; ++i)
        norm += weights[i + 5] = std::exp(-i * i / 4.5);
    for (auto& k : weights)
        k /= norm;
    constexpr double c1 = 2.55 * 2.55, c2 = 7.65 * 7.65;
    const unsigned w = a.width - 10;
    std::vector<std::array<double, 4>> lines(11 * w);
    for (unsigned c = 0; c < channels; ++c) {
        for (unsigned y = 0; y < a.height; ++y) {
            for (unsigned x = 0; x < w; ++x) {
                auto& row = lines[y % 11 * w + x];
                row = {};
                for (unsigned i = 0; i < 11; ++i) {
                    const auto p = (y * a.width + x + i) * channels + c;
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
                if constexpr (channels == 1) contrast += (2 * (cross - u * v) + c2) / (energy - sq + c2);
                total += (2 * u * v + c1) * (2 * (cross - u * v) + c2) /
                         ((sq + c1) * (energy - sq + c2));
            }
        }
    }
    const double n = double(channels) * w * (a.height - 10);
    return {total/n, contrast/n};
}

struct Plane {
    unsigned width, height;
    std::vector<double> data;

    Plane reduce(unsigned factor) const {
        Plane out{width/factor, height/factor, {}};
        out.data.resize(out.width*out.height);
        for (unsigned y=0; y<out.height; ++y)
            for (unsigned x=0; x<out.width; ++x) {
                double sum = 0;
                for (unsigned j=0; j<factor; ++j)
                    for (unsigned i=0; i<factor; ++i)
                        sum += data[(y*factor+j)*width + x*factor+i];
                out.data[y*out.width+x] = sum/(factor*factor);
            }
        return out;
    }
};

// Wang's viewing-distance heuristic, then five scales with 2x2 box
// filtering. Drop incomplete boxes at the right/bottom. Combine per RGB
// channel before averaging so negative contrast cannot produce a NaN.
double multiscale(const RGB& a, const RGB& b, unsigned factor) {
    constexpr double exponents[] = {0.0448,0.2856,0.3001,0.2363,0.1333};
    if (std::min(a.width,a.height)/factor < 11*16)
        throw std::runtime_error("MS-SSIM requires at least 176 pixels per side");
    double total = 0;
    for (unsigned c=0; c<3; ++c) {
        auto channel = [&](const RGB& rgb) {
            Plane p{rgb.width,rgb.height,{}};
            p.data.reserve(rgb.data.size()/3);
            for (size_t i=c; i<rgb.data.size(); i+=3) p.data.push_back(rgb.data[i]);
            if (factor > 1) return p.reduce(factor);
            return p;
        };
        auto x = channel(a), y = channel(b);
        double value = 1;
        for (unsigned i=0; i<5; ++i) {
            if (i) { x = x.reduce(2); y = y.reduce(2); }
            const auto [ssim,cs] = similarity<1>(x,y);
            value *= std::pow(std::clamp(i == 4 ? ssim : cs,0.,1.),exponents[i]);
        }
        total += value;
    }
    return total/3;
}

int main(int argc, char** argv) try {
    bool json = false, multi = false;
    for (int i=3; i<argc; ++i) {
        if (std::string_view(argv[i]) == "--json") json = true;
        else if (std::string_view(argv[i]) == "--multiscale") multi = true;
        else throw std::runtime_error("Unknown SSIM option");
    }
    if (argc < 3)
        throw std::runtime_error("Usage: ssim reference.png candidate.png [--json] [--multiscale]");
    const RGB a(argv[1]), b(argv[2]);
    if (a.width != b.width || a.height != b.height)
        throw std::runtime_error("Image dimensions differ");
    const auto factor = std::max(1u,(std::min(a.width,a.height)+128)/256);
    const double score = multi ? multiscale(a,b,factor) : 0;
    const double ssim = similarity<3>(a,b).first;
    std::cout << std::setprecision(12);
    if (json) {
        double absolute = 0;
        for (size_t i = 0; i < a.data.size(); ++i)
            absolute += std::abs(int(a.data[i])-int(b.data[i]));
        std::cout << "{\"width\":" << a.width << ",\"height\":" << a.height
                  << ",\"ssim\":" << ssim << ",\"mae\":" << absolute/a.data.size();
        if (multi) std::cout << ",\"ms_ssim\":" << score << ",\"downsample\":" << factor;
        std::cout << ",\"reference_rgb_sha256\":\"" << xe2::sha256_hex(xe2::sha256_bytes(a.data))
                  << "\",\"candidate_rgb_sha256\":\"" << xe2::sha256_hex(xe2::sha256_bytes(b.data)) << "\"}\n";
    } else std::cout << (multi ? score : ssim) << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
