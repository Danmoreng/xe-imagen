// SPDX-License-Identifier: Apache-2.0
#include "network.hpp"
#include "imagegen/progress.hpp"
#include "host_util.hpp"

namespace xe2::imagegen::anima {
// Qwen Image's causal VAE only sees one frame. A left-padded temporal
// convolution therefore uses its last plane. No temporal upsampling is
// performed for the initial frame.
void Network::load_vae(const SafetensorsStore& store) {
    for (const auto& [key, t] : store.tensors()) {
        if ((!key.starts_with("decoder.") && !key.starts_with("conv2.")) ||
            key.find(".time_conv.") != std::string::npos)
            continue;
        auto dims = t.shape;
        if (t.dtype != "BF16" && t.dtype != "F32")
            throw std::invalid_argument("Invalid VAE tensor " + key);
        auto at = [&](size_t i) { return t.dtype == "BF16" ? view<Word>(t)[i] : f32_to_bf16_rn(view<float>(t)[i]); };
        std::vector<Word> packed;
        // Pad the 16-channel post-quant convolution to the XMX K stride.
        if (key.ends_with(".weight")) {
            check(dims.size() == 4 || dims.size() == 5, "Invalid VAE convolution rank");
            const int n = dims[0], k = dims[1], time = dims.size() == 5 ? dims[2] : 1;
            const int edge = dims.back(), taps = edge * edge;
            const int out = n == 16 ? 32 : n, in = k == 16 ? 32 : k;
            check((edge == 1 || edge == 3) && dims[dims.size() - 2] == edge, "Invalid VAE kernel");
            packed.resize(out * in * taps);
            for (int j = 0; j < n; ++j)
                for (int c = 0; c < k; ++c)
                    for (int i = 0; i < taps; ++i)
                        packed[(j * taps + i) * in + c] = at(((j * k + c) * time + time - 1) * taps + i);
            dims = {out, in, edge, edge};
        } else {
            const int n = dims.at(0);
            check(t.nbytes == size_t(n) * (t.dtype == "BF16" ? 2 : 4), "Invalid VAE vector");
            packed.resize(n == 16 ? 32 : n);
            for (int j = 0; j < n; ++j)
                packed[j] = at(j);
            dims = {int64_t(packed.size())};
        }
        auto* dst = allocate(packed.size());
        upload(dst, packed.data(), packed.size() * 2);
        parameters["vae." + key] = {dst, dims};
    }
}

std::vector<Word> Network::decode(int w, int h, std::span<const float> z) {
    // ComfyUI Wan21 latent statistics, channel-major on the sampler side.
    constexpr float mean[]{-0.7571f, -0.7089f, -0.9113f, 0.1075f,  -0.1745f, 0.9653f,  -0.1517f, 1.5508f,
                           0.4134f,  -0.0715f, 0.5517f,  -0.3632f, -0.1922f, -0.9497f, 0.2503f,  -0.2921f};
    constexpr float stdev[]{2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
                            3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f};
    int width = w / 8, height = h / 8, rows = width * height;
    check(z.size() == size_t(rows) * 16, "Invalid Qwen Image VAE latent");
    std::vector<Word> latent(rows * 32);
    for (int j = 0; j < rows; ++j)
        for (int c = 0; c < 16; ++c)
            latent[j * 32 + c] = f32_to_bf16_rn(z[c * rows + j] * stdev[c] + mean[c]);
    Word *cur = x, *tmp = a, *aux = b;
    L0Runtime::DmaUnwindGuard drain(rt);
    upload(cur, latent.data(), latent.size() * 2);
    auto conv = [&](const std::string& path, Word* src, Word* dst, int in, int out, int edge = 3, bool up = false,
                    Word* skip = nullptr) {
        auto* matrix = weight("vae." + path + ".weight", {out, in, edge, edge});
        auto* offset = weight("vae." + path + ".bias", {out});
        check(size_t(rows) * out <= frame && in % 32 == 0, "Invalid VAE workspace");
        if (edge == 3 && (out % 32 == 0 || out == 3)) {
            const auto* name = out == 3 ? "id46_rgb_xmx" : up ? "id46_expand_xmx" : "id46_conv3_xmx";
            const int strip = out == 3 ? 1024 : 256;
            rt.launch(rt.get_kernel(gpu.image, name), out == 3 ? 1 : (out + 127) / 128, (width + strip - 1) / strip, height,
                      256, 1, 1, src, matrix, dst, offset, skip, width, height, in, out);
            return;
        }
        if (edge == 1)
            gpu.gemm(src, matrix, dst, rows, out, in);
        else {
            const int k = in * 9;
            for (int start = 0; start < rows; start += 16384) {
                int count = std::min(16384, rows - start);
                rt.launch(rt.get_kernel(gpu.image, "id46_columns"), (count * k / 8 + 255) / 256, 1, 1, 256, 1, 1, src,
                          scratch, start, width, height, in, int(up), count);
                gpu.gemm(scratch, matrix, dst + start * out, count, out, k);
            }
        }
        rt.launch(rt.get_kernel(gpu.image, "id46_bias"), (rows * out + 255) / 256, 1, 1, 256, 1, 1, dst, offset,
                  skip ? skip : dst, out, int(skip != nullptr), rows * out);
    };
    auto normalize = [&](const std::string& path, Word* src, int dim, bool silu = true) {
        if ((dim == 96 || dim == 192) && rows % 8 == 0) {
            rt.launch(kernel("an_pixel_norm"), rows / 8, 1, 1, 128, 1, 1, src, tmp,
                      weight("vae.decoder." + path + ".gamma", {dim}), dim, silu ? 3 : 2);
            return;
        }
        norm(src, tmp, weight("vae.decoder." + path + ".gamma", {dim}), rows, dim, silu ? 3 : 2);
    };
    auto residual = [&](const std::string& path, int in, int out) {
        auto stem = "decoder." + path;
        normalize(path + ".residual.0", cur, in);
        conv(stem + ".residual.2", tmp, aux, in, out);
        normalize(path + ".residual.3", aux, out);
        if (in != out) {
            conv(stem + ".shortcut", cur, aux, in, out, 1);
            conv(stem + ".residual.6", tmp, cur, out, out, 3, false, aux);
        } else {
            conv(stem + ".residual.6", tmp, aux, out, out, 3, false, cur);
            std::swap(aux, cur);
        }
    };
    const int dim = int(parameters.at("vae.decoder.head.0.gamma").shape.at(0));
    check(dim == 96 || dim == 128, "Unsupported Qwen Image VAE channel count");
    int channels = dim * 4;
    conv("conv2", cur, tmp, 32, 32, 1);
    conv("decoder.conv1", tmp, cur, 32, channels);
    residual("middle.0", channels, channels);
    normalize("middle.1.norm", cur, channels, false);
    conv("decoder.middle.1.to_qkv", tmp, aux, channels, 3 * channels, 1);
    // Keep at most 1024 rows of the single-head spatial attention matrix.
    const int stride = (rows + 31) / 32 * 32;
    Word *q = tmp, *k = q + stride * channels, *vt = k + stride * channels;
    rt.launch(kernel("an_split"), channels / 64, stride, 1, 64, 1, 1, aux, q, k, vt, rows, stride, channels);
    gpu.vae_attention(q, k, vt, aux, scratch, rows, channels, stride, 1024);
    conv("decoder.middle.1.proj", aux, tmp, channels, channels, 1, false, cur);
    std::swap(cur, tmp);
    residual("middle.2", channels, channels);
    int layer = 0;
    for (int mult : {4, 4, 2, 1}) {
        ObserveJob::report(Phase::decoding);
        for (int j = 0; j < 3; ++j) {
            residual("upsamples." + std::to_string(layer++), channels, dim * mult);
            channels = dim * mult;
        }
        if (mult != 1) {
            width *= 2;
            height *= 2;
            rows *= 4;
            conv("decoder.upsamples." + std::to_string(layer++) + ".resample.1", cur, tmp, channels, channels / 2, 3,
                 true);
            channels /= 2;
            std::swap(cur, tmp);
        }
    }
    normalize("head.0", cur, channels);
    conv("decoder.head.2", tmp, aux, channels, 3);
    std::vector<Word> rgb(rows * 3);
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.d2h(rgb.data(), aux, rgb.size() * 2);
    rt.sync();
    return rgb;
}
} // namespace xe2::imagegen::anima
