// SPDX-License-Identifier: Apache-2.0
#include "engine.hpp"
#include <png.h>
#include <algorithm>
#include <cmath>

namespace xe2::imagegen::gemma {
namespace {
using Bytes = std::vector<uint8_t>;
// A separable, antialiased Catmull-Rom filter with RGB8 rounding after each pass.
Bytes resize_axis(const Bytes &src, int in, int out, int lines, bool vertical) {
    if (in == out)
        return src;
    Bytes result(size_t(out) * lines * 3);
    const double ratio = double(in) / out, filter = std::max(1., ratio);
#pragma omp parallel for num_threads(cpu_threads()) if (out * lines > 65536)
    for (int i = 0; i < out; i++) {
        double center = (i + 0.5) * ratio;
        int begin = std::max(0, int(center - 2 * filter + .5)),
            end = std::min(in, int(center + 2 * filter + .5));
        std::vector<double> weights;
        double total = 0;
        for (int j = begin; j < end; j++) {
            double t = std::abs((j - center + .5) * (1 / filter));
            double w = t < 1 ? ((1.5 * t - 2.5) * t * t + 1) : (((-.5 * t + 2.5) * t - 4) * t + 2);
            total += w;
            weights.push_back(w);
        }
        std::vector<int> fixed;
        for (double w : weights)
            fixed.push_back(int(std::round(w / total * (1 << 22))));
        for (int line = 0; line < lines; line++)
            for (int c = 0; c < 3; c++) {
                int64_t sum = 1 << 21;
                for (int j = begin; j < end; j++)
                    sum += int64_t(fixed[j - begin]) *
                           src[(vertical ? j * lines + line : line * in + j) * 3 + c];
                result[(vertical ? i * lines + line : line * out + i) * 3 + c] =
                    uint8_t(std::clamp<int64_t>(sum >> 22, 0, 255));
            }
    }
    return result;
}
struct Png : png_image {
    Png() : png_image{} { version = PNG_IMAGE_VERSION; }
    ~Png() { png_image_free(this); }
};
} // namespace
Image preprocess(const std::filesystem::path &file) {
    auto check_image = [](bool ok, const char *message) {
        if (!ok)
            throw InvalidGalleryImage(message);
    };
    Png png;
    check_image(png_image_begin_read_from_file(&png, file.c_str()), "Cannot open gallery PNG");
    check_image(png.width && png.height && png.width <= 16384 && png.height <= 16384 &&
                    uint64_t(png.width) * png.height <= 64 * 1024 * 1024,
                "Invalid gallery PNG dimensions");
    int w = int(png.width), h = int(png.height);
    png.format = PNG_FORMAT_RGBA;
    Bytes rgba(PNG_IMAGE_SIZE(png));
    check_image(png_image_finish_read(&png, nullptr, rgba.data(), 0, nullptr), "Invalid gallery PNG");
    Bytes rgb(w * h * 3);
    for (int i = 0; i < w * h; i++)
        std::copy_n(&rgba[i * 4], 3, &rgb[i * 3]);
    // Round to the merge grid first, then apply the token limits using the
    // original aspect ratio. 70 is a lower target, rounded upwards per axis.
    int a = std::max(1, int(std::round(w / 48.f))), b = std::max(1, int(std::round(h / 48.f)));
    if (a * b > 280) {
        float scale = std::sqrt(float(h) * w / (280 * 48 * 48));
        a = std::max(1, int(w / scale / 48));
        b = std::max(1, int(h / scale / 48));
    } else if (a * b < 70) {
        float scale = std::sqrt((70 * 48 * 48) / (float(h) * w));
        a = int(std::ceil(w * scale / 48));
        b = int(std::ceil(h * scale / 48));
    }
    check_image(a * b > 0 && a * b <= 280, "Image aspect ratio exceeds Gemma budget");
    float scale = std::min(a * 48.f / w, b * 48.f / h);
    int nw = std::min(48 * a, int(std::ceil(w * scale))), nh = std::min(48 * b, int(std::ceil(h * scale)));
    auto pixels = resize_axis(resize_axis(rgb, w, nw, h, false), h, nh, nw, true);
    Image image{3 * a, 3 * b, std::vector<float>(a * b * 9 * 768)};
#pragma omp parallel for num_threads(cpu_threads())
    for (int y = 0; y < 48 * b; y++)
        for (int x = 0; x < 48 * a; x++) {
            int u = x - (48 * a - nw) / 2, v = y - (48 * b - nh) / 2;
            int patch = y / 16 * image.cols + x / 16;
            for (int c = 0; c < 3; c++) {
                float value = u >= 0 && v >= 0 && u < nw && v < nh ? pixels[(v * nw + u) * 3 + c] : 0;
                image.patches[patch * 768 + c * 256 + y % 16 * 16 + x % 16] =
                    float(static_cast<_Float16>(value / 255.f * 2 - 1));
            }
        }
    return image;
}
} // namespace xe2::imagegen::gemma
