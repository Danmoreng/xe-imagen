// SPDX-License-Identifier: Apache-2.0
#include "engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace xe2::imagegen::gemma {
namespace {
uint16_t round_bf(float x) {
    auto u = std::bit_cast<uint32_t>(x);
    return uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16);
}
float half(float x) { return float(static_cast<_Float16>(x)); }
float gelu(float x) {
    if (x <= -10)
        return 0;
    if (x >= 10)
        return x;
    x = half(x);
    return half(0.5f * x * (1 + std::tanh(0.7978845608f * x * (1 + 0.044715f * x * x))));
}
void portable(float *out, const uint16_t *a, const uint16_t *b, int m, int n, int k) {
#pragma omp parallel for num_threads(4)
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float dot = 0;
#pragma omp simd reduction(+ : dot)
            for (int l = 0; l < k; l++)
                dot += expand(a[i * k + l]) * expand(b[j * k + l]);
            out[i * n + j] = dot;
        }
}
#if defined(__x86_64__)
// Each tile reuses both input rows and output channels. All pinned inner
// dimensions are multiples of 32. No global ISA flags are required.
template <int m>
__attribute__((target("avx512f,avx512bf16"))) void tile(float *out, const uint16_t *a, const uint16_t *b,
                                                        int n, int k) {
    __m512 s[4][4]{};
    for (int l = 0; l < k; l += 32) {
        __m512bh w[4];
        for (int j = 0; j < 4; j++)
            w[j] = (__m512bh)_mm512_loadu_si512(b + j * k + l);
        for (int i = 0; i < m; i++) {
            auto v = (__m512bh)_mm512_loadu_si512(a + i * k + l);
            for (int j = 0; j < 4; j++)
                s[i][j] = _mm512_dpbf16_ps(s[i][j], v, w[j]);
        }
    }
    for (int i = 0; i < m; i++)
        for (int j = 0; j < 4; j++)
            out[i * n + j] = _mm512_reduce_add_ps(s[i][j]);
}
void fast(float *out, const uint16_t *a, const uint16_t *b, int m, int n, int k) {
#pragma omp parallel for num_threads(4)
    for (int j = 0; j < n; j += 4) {
        for (int i = 0; i < m; i += 4) {
            auto y = out + i * n + j;
            auto x = a + i * k;
            auto w = b + j * k;
            switch (m - i) {
            case 1:
                tile<1>(y, x, w, n, k);
                break;
            case 2:
                tile<2>(y, x, w, n, k);
                break;
            case 3:
                tile<3>(y, x, w, n, k);
                break;
            default:
                tile<4>(y, x, w, n, k);
            }
        }
    }
}
#endif
struct Cpu final : Backend {
    std::vector<float> slots[Slots];
    std::vector<uint16_t> rounded;
    decltype(&portable) multiply = portable;
    explicit Cpu(bool simd) {
#if defined(__x86_64__)
        if (simd && __builtin_cpu_supports("avx512bf16"))
            multiply = fast;
#endif
    }
    float *buffer(Slot id, size_t n) override {
        auto &a = slots[id];
        if (a.size() < n)
            a.resize(n);
        return a.data();
    }
    void upload(float *x, std::span<const float> a) override { std::copy(a.begin(), a.end(), x); }
    void download(std::span<float> a, const float *x) override { std::copy_n(x, a.size(), a.begin()); }
    void linear(float *dst, const float *x, const Tensor &w, int rows) override {
        int k = int(w.shape[0]), n = int(w.shape[1]);
        require(k % 32 == 0 && n % 4 == 0, "Invalid Gemma CPU tile");
        rounded.resize(rows * k);
        std::transform(x, x + rows * k, rounded.begin(), round_bf);
        multiply(dst, rounded.data(), static_cast<const uint16_t *>(w.data), rows, n, k);
    }
    void norm(float *dst, const float *x, int rows, int d, const Tensor *gain, const float *residual,
              float scale, float pre) override {
        auto w = gain ? static_cast<const float *>(gain->data) : nullptr;
#pragma omp parallel for num_threads(4) if (rows * d > 65536)
        for (int i = 0; i < rows * d; i += d) {
            double ss = 0;
            for (int j = i; j < i + d; j++) {
                float f = x[j] * pre;
                ss += f * f;
            }
            float r = 1 / std::sqrt(float(ss / d) + 1e-6f);
            for (int j = i; j < i + d; j++)
                dst[j] = (x[j] * pre * r * (w ? w[j - i] : 1) + (residual ? residual[j] : 0)) * scale;
        }
    }
    struct Rope {
        int rows = 0, grid = 0;
        std::vector<float> table;
    };
    Rope tables[3];
    void rotate(float *x, int rows, int heads, int dim, int grid) override {
        auto &cache = tables[grid ? 0 : dim == 256 ? 1 : 2];
        if (cache.rows != rows || cache.grid != grid) {
            auto table = rope_table(rows, dim, grid);
            cache.table = std::move(table);
            cache.rows = rows;
            cache.grid = grid;
        }
        int d = grid ? dim / 2 : dim;
#pragma omp parallel for num_threads(4) if (rows > 128)
        for (int i = 0; i < rows; i++)
            for (int h = 0; h < heads; h++)
                for (int off = 0; off < dim; off += d)
                    for (int j = 0; j < d / 2; j++) {
                        auto cs = cache.table.data() + i * dim + off + j * 2;
                        float *p = x + (i * heads + h) * dim + off + j;
                        float a = p[0], b = p[d / 2];
                        p[0] = a * cs[0] - b * cs[1];
                        p[d / 2] = a * cs[1] + b * cs[0];
                    }
    }
    void attention(float *dst, const float *q, const float *k, const float *v, int rows, int heads, int dim,
                   int kv) override {
#pragma omp parallel num_threads(4)
        {
            std::vector<float> probs(rows);
#pragma omp for
            for (int r = 0; r < rows * heads; r++) {
                int row = r / heads, offset = (r % heads) * kv / heads * dim;
                int lo = dim == 256 ? std::max(0, row - 512) : 0,
                    hi = dim == 256 ? std::min(rows, row + 513) : rows;
                float peak = -INFINITY;
                for (int i = lo; i < hi; i++) {
                    float dot = 0;
#pragma omp simd reduction(+ : dot)
                    for (int j = 0; j < dim; j++)
                        dot += q[r * dim + j] * k[i * kv * dim + offset + j];
                    peak = std::max(peak, dot);
                    probs[i] = dot;
                }
                double sum = 0;
                for (int i = lo; i < hi; i++)
                    sum += (probs[i] = std::exp(probs[i] - peak));
                float *out = dst + r * dim;
                std::fill_n(out, dim, 0.f);
                float inv = float(1 / sum);
                for (int i = lo; i < hi; i++) {
                    float p = probs[i] * inv;
#pragma omp simd
                    for (int j = 0; j < dim; j++)
                        out[j] += p * v[i * kv * dim + offset + j];
                }
            }
        }
    }
    void gate(float *dst, const float *factor, int rows, int width, int stride) override {
#pragma omp parallel for num_threads(4) if (rows * width > 32768)
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < width; j++)
                dst[i * width + j] = gelu(dst[i * width + j]) * factor[i * stride + j];
    }
    void patches(float *dst, const float *x, const Tensor &w, const Tensor &pos, int cols,
                 int rows) override {
        auto p = static_cast<const float *>(pos.data);
        std::vector<float> weights(768 * 768);
        std::transform(static_cast<const float *>(w.data),
                       static_cast<const float *>(w.data) + weights.size(), weights.begin(), half);
#pragma omp parallel for num_threads(4)
        for (int i = 0; i < cols * rows; i++)
            for (int j = 0; j < 768; j++) {
                float sum = 0;
#pragma omp simd reduction(+ : sum)
                for (int k = 0; k < 768; k++)
                    sum += x[i * 768 + k] * weights[j * 768 + k];
                dst[i * 768 + j] = sum + p[(i % cols) * 768 + j] + p[(10240 + i / cols) * 768 + j];
            }
    }
    void pool(float *dst, const float *x, int cols, int rows) override {
        for (int i = 0; i < cols * rows / 9; i++) {
            auto start = x + ((i / (cols / 3)) * 3 * cols + (i % (cols / 3)) * 3) * 768;
            for (int j = 0; j < 768; j++) {
                float sum = 0;
                for (int a = 0; a < 9; a++)
                    sum += start[(a / 3 * cols + a % 3) * 768 + j];
                dst[i * 768 + j] = sum / 9 * std::sqrt(768.f);
            }
        }
    }
};
} // namespace
std::unique_ptr<Backend> cpu(bool simd) { return std::make_unique<Cpu>(simd); }
} // namespace xe2::imagegen::gemma
