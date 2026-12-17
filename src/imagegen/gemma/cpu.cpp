// SPDX-License-Identifier: Apache-2.0
#include "engine.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <omp.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace xe2::imagegen::gemma {
// Respect the worker's OpenMP limit and CPU affinity on smaller machines.
int cpu_threads() {
    static const int threads = std::min({6, omp_get_max_threads(), omp_get_num_procs()});
    return threads;
}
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
#if defined(__x86_64__)
// The original GELU rounds both its input and result to binary16. Evaluate
// each representable input once, including values rounding up to 10.
const auto &gelu_table() {
    static const auto table = [] {
        std::array<float, 65536> a{};
        for (unsigned i = 0; i < a.size(); ++i) {
            // Include infinities and propagate NaN in the same way as the scalar path.
            if ((i & 0x7fff) > 0x7c00) {
                a[i] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }
            float x = float(std::bit_cast<_Float16>(uint16_t(i)));
            // Values just above -10 round down to -10 only after the scalar
            // saturation check. Their GELU is negative zero.
            a[i] = x == -10.f ? -0.f : gelu(x);
        }
        return a;
    }();
    return table;
}
__attribute__((target("avx512f"))) void gate_row(float *x, const float *factor, int width,
                                                 const float *table) {
    for (int j = 0; j < width; j += 16) {
        __m512 v = _mm512_loadu_ps(x + j);
        __m512i indices = _mm512_cvtepu16_epi32(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
        __m512 g = _mm512_i32gather_ps(indices, table, 4);
        g = _mm512_mask_mov_ps(g, _mm512_cmp_ps_mask(v, _mm512_set1_ps(-10), _CMP_LE_OQ),
                               _mm512_setzero_ps());
        g = _mm512_mask_mov_ps(g, _mm512_cmp_ps_mask(v, _mm512_set1_ps(10), _CMP_GE_OQ), v);
        _mm512_storeu_ps(x + j, _mm512_mul_ps(g, _mm512_loadu_ps(factor + j)));
    }
}
#endif
void portable(float *out, const uint16_t *a, const uint16_t *b, int m, int n, int k) {
#pragma omp parallel for num_threads(cpu_threads())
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
// Expand eight BF16 operands at a time on CPUs without a BF16 dot product.
__attribute__((target("avx2"))) __m256 expand8(const uint16_t *x) {
    auto u = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u), 16));
}
__attribute__((target("avx2"))) void dot4(float *out, const uint16_t *a, const uint16_t *b, int k) {
    __m256 sum[4]{};
    for (int l = 0; l < k; l += 8) {
        auto x = expand8(a + l);
        for (int j = 0; j < 4; j++)
            sum[j] = _mm256_add_ps(sum[j], _mm256_mul_ps(x, expand8(b + j * k + l)));
    }
    for (int j = 0; j < 4; j++) {
        auto v = _mm_add_ps(_mm256_castps256_ps128(sum[j]), _mm256_extractf128_ps(sum[j], 1));
        v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        out[j] = _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55)));
    }
}
void avx2(float *out, const uint16_t *a, const uint16_t *b, int m, int n, int k) {
#pragma omp parallel for num_threads(cpu_threads())
    for (int j = 0; j < n; j += 4)
        for (int i = 0; i < m; i++)
            dot4(out + i * n + j, a + i * k, b + j * k, k);
}
// Each tile reuses both input rows and output channels. All pinned inner
// dimensions are multiples of 32. No global ISA flags are required.
template <int m>
__attribute__((target("avx512f,avx512bf16"))) void tile(float *out, const uint16_t *a, const uint16_t *b,
                                                        int n, int k) {
    __m512 s[m][4];
#pragma GCC unroll 4
    for (int i = 0; i < m; i++)
        for (int j = 0; j < 4; j++)
            s[i][j] = _mm512_setzero_ps();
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
#pragma GCC unroll 4
    for (int i = 0; i < m; i++) {
        // Reduce four dot products together in the same 8, 4, 2, 1 lane
        // order as _mm512_reduce_add_ps, then keep one lane per output.
        auto ab = _mm512_add_ps(_mm512_shuffle_f32x4(s[i][0], s[i][1], 0x44),
                                _mm512_shuffle_f32x4(s[i][0], s[i][1], 0xee));
        auto cd = _mm512_add_ps(_mm512_shuffle_f32x4(s[i][2], s[i][3], 0x44),
                                _mm512_shuffle_f32x4(s[i][2], s[i][3], 0xee));
        auto v = _mm512_add_ps(_mm512_shuffle_f32x4(ab, cd, 0x88), _mm512_shuffle_f32x4(ab, cd, 0xdd));
        auto y = _mm512_add_ps(v, _mm512_permute_ps(v, 0x4e));
        auto z = _mm512_add_ps(y, _mm512_permute_ps(y, 0xb1));
        _mm_storeu_ps(out + i * n,
                      _mm512_castps512_ps128(_mm512_permutexvar_ps(
                          _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), z)));
    }
}
__attribute__((target("avx512f,avx512bf16"))) void convert(uint16_t *dst, const float *x, int size) {
    for (int i = 0; i < size; i += 32)
        _mm512_storeu_si512(
            dst + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(x + i)));
}
void fast_panel(float *out, const uint16_t *a, const uint16_t *b, int m, int n, int k, int j0) {
    for (int i0 = 0; i0 < m; i0 += 64) {
        for (int j = j0; j < std::min(n, j0 + 16); j += 4)
            for (int i = i0; i < std::min(m, i0 + 64); i += 4) {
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

void fast(float *out, const uint16_t *a, const uint16_t *b, int m, int n, int k) {
#pragma omp parallel for num_threads(cpu_threads())
    for (int j = 0; j < n; j += 16)
        fast_panel(out, a, b, m, n, k, j);
}
// Process several queries against one head at a time. Transpose the keys in
// panels so SIMD lanes represent independent scores. Attention uses two
// FP32 FMA chains. Patch projection retains the original serial summation.
constexpr int batch = 8;
constexpr int lanes = 16;
template <int parts, int count = batch>
__attribute__((target("avx512f"))) void scores(float *dst, const float *q, const float *panel, int stride,
                                               int pitch, int dim) {
    static_assert(parts == 1 || parts == 2);
    __m512 sum[count][parts];
#pragma GCC unroll 8
    for (int i = 0; i < count; i++)
        for (int j = 0; j < parts; j++)
            sum[i][j] = _mm512_setzero_ps();
    for (int j = 0; j < dim; j += parts) {
        for (int t = 0; t < parts; ++t) {
            __m512 k = _mm512_loadu_ps(panel + (j + t) * lanes);
            for (int i = 0; i < count; ++i) {
                __m512 a = _mm512_set1_ps(q[i * stride + j + t]);
                if constexpr (parts == 2)
                    sum[i][t] = _mm512_fmadd_ps(a, k, sum[i][t]);
                else
                    sum[i][t] = _mm512_add_ps(sum[i][t], _mm512_mul_ps(a, k));
            }
        }
    }
#pragma GCC unroll 8
    for (int i = 0; i < count; ++i) {
        __m512 s = sum[i][0];
        for (int t = 1; t < parts; ++t)
            s = _mm512_add_ps(s, sum[i][t]);
        _mm512_storeu_ps(dst + i * pitch, s);
    }
}
__attribute__((target("avx512f"))) void weighted(float *out, const float *p, const float *v, int stride,
                                                 int pitch, int dim, int rows) {
    for (int j = 0; j < dim; j += 64) {
        __m512 sum[4][4]{};
        for (int r = 0; r < rows; ++r) {
            __m512 value[4];
            for (int t = 0; t < 4; ++t)
                value[t] = _mm512_loadu_ps(v + r * dim + j + t * lanes);
            for (int i = 0; i < 4; ++i) {
                __m512 a = _mm512_set1_ps(p[i * pitch + r]);
                for (int t = 0; t < 4; ++t)
                    sum[i][t] = _mm512_fmadd_ps(a, value[t], sum[i][t]);
            }
        }
        for (int i = 0; i < 4; ++i)
            for (int t = 0; t < 4; ++t)
                _mm512_storeu_ps(out + i * stride + j + t * lanes, sum[i][t]);
    }
}
// Subtract the maximum, split x into u*ln(2) + r using a high/low pair
// and evaluate exp(r) on [-ln(2)/2, ln(2)/2] with a degree-six Taylor
// polynomial. Below -104 exp rounds to zero in FP32, including masked lanes.
__attribute__((target("avx512f"))) void softmax(float *p, int n) {
    auto peak = _mm512_set1_ps(-INFINITY);
    for (int j = 0; j < n; j += 16)
        peak = _mm512_max_ps(peak, _mm512_loadu_ps(p + j));
    auto mx = _mm512_set1_ps(_mm512_reduce_max_ps(peak));
    auto sum = _mm512_setzero_ps();
    for (int j = 0; j < n; j += 16) {
        auto x = _mm512_sub_ps(_mm512_loadu_ps(p + j), mx);
        x = _mm512_max_ps(x, _mm512_set1_ps(-104.f));
        auto t = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504f));
        auto u = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT);
        auto r = _mm512_fnmadd_ps(u, _mm512_set1_ps(0.693145751953125f), x);
        r = _mm512_fnmadd_ps(u, _mm512_set1_ps(1.42860676533e-6f), r);
        auto y = _mm512_set1_ps(1.f / 720);
        for (float c : {1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f})
            y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(c));
        auto e = _mm512_scalef_ps(y, u);
        sum = _mm512_add_ps(sum, e);
        _mm512_storeu_ps(p + j, e);
    }
    auto inv = _mm512_set1_ps(1.f / _mm512_reduce_add_ps(sum));
    for (int j = 0; j < n; j += 16)
        _mm512_storeu_ps(p + j, _mm512_mul_ps(_mm512_loadu_ps(p + j), inv));
}
void tiled_attention(float *dst, const float *q, const float *k, const float *v, int rows, int heads, int dim,
                     int kv, std::vector<float> &keys, std::vector<float> &values,
                     std::vector<float> &scratch) {
    const int pitch = (rows + lanes - 1) / lanes * lanes;
    const int stride = heads * dim;
    const int batches = rows / batch;
    keys.resize(kv * pitch * dim);
    values.resize(kv * rows * dim);
    scratch.resize(cpu_threads() * batch * pitch);
#pragma omp parallel num_threads(cpu_threads())
    {
        auto prob = scratch.data() + omp_get_thread_num() * batch * pitch;
        // Parallelize over panels too, since text has only one or two KV heads.
#pragma omp for collapse(2)
        for (int h = 0; h < kv; ++h)
            for (int base = 0; base < pitch; base += lanes) {
                auto panel = keys.data() + (h * pitch + base) * dim;
                if (base + lanes > rows)
                    std::fill_n(panel, lanes * dim, 0.f);
                for (int r = base; r < std::min(rows, base + lanes); ++r) {
                    int src = (r * kv + h) * dim;
                    std::copy_n(v + src, dim, values.data() + (h * rows + r) * dim);
                    for (int j = 0; j < dim; ++j)
                        panel[j * lanes + r - base] = k[src + j];
                }
            }
#pragma omp for collapse(2)
        for (int h = 0; h < heads; h++)
            for (int block = 0; block < batches; block++) {
                int g = h * kv / heads;
                auto panel = keys.data() + g * pitch * dim;
                auto val = values.data() + g * rows * dim;
                int r = block * batch, offset = r * stride + h * dim;
                // Compute only panels intersecting the union of the local windows.
                int first = dim == 256 ? std::max(0, r - 512) : 0;
                int last = dim == 256 ? std::min(rows, r + batch + 512) : rows;
                int start = first / lanes * lanes, end = (last + lanes - 1) / lanes * lanes;
                for (int j = start; j < end; j += lanes)
                    scores<2>(prob + j, q + offset, panel + j * dim, stride, pitch, dim);
                for (int i = 0; i < batch; i++) {
                    auto p = prob + i * pitch;
                    int lo = dim == 256 ? std::max(0, r + i - 512) : 0;
                    int hi = dim == 256 ? std::min(rows, r + i + 513) : rows;
                    std::fill(p + start, p + lo, -INFINITY);
                    std::fill(p + hi, p + end, -INFINITY);
                    softmax(p + start, end - start);
                }
                for (int i = 0; i < batch; i += 4)
                    weighted(dst + offset + i * stride, prob + i * pitch + first, val + first * dim, stride,
                             pitch, dim, last - first);
            }
    }
}
#endif
struct Cpu final : Backend {
    std::vector<float> slots[Slots];
    std::vector<uint16_t> rounded;
    std::vector<float> panels, weights;
    // The backend belongs to one engine whose GGUF mappings are immutable.
    const void *filter = nullptr;
    std::vector<float> keys, values, scratch;
    decltype(&portable) multiply = portable;
    bool wide = false;
    explicit Cpu(CpuIsa ceiling) {
#if defined(__x86_64__)
        wide = ceiling >= CpuIsa::avx512 && __builtin_cpu_supports("avx512f");
        if (ceiling >= CpuIsa::avx2 && __builtin_cpu_supports("avx2"))
            multiply = avx2;
        if (wide && ceiling == CpuIsa::automatic && __builtin_cpu_supports("avx512bf16"))
            multiply = fast;
#else
        (void)ceiling;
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
    uint16_t *prepare(const float *x, int rows, int k) {
        // Align the first row. Every subsequent row has a 64-byte stride multiple.
        rounded.resize(rows * k + 32);
        auto a = rounded.data() + ((64 - (uintptr_t(rounded.data()) & 63)) & 63) / 2;
#if defined(__x86_64__)
        if (multiply == fast) {
            if (rows * k < 65536)
                convert(a, x, rows * k);
            else {
#pragma omp parallel for num_threads(cpu_threads())
                for (int i = 0; i < rows; i++)
                    convert(a + i * k, x + i * k, k);
            }
        } else
#endif
            std::transform(x, x + rows * k, a, round_bf);
        return a;
    }
    void linear(float *dst, const float *x, const Tensor &w, int rows) override {
        int k = int(w.shape[0]), n = int(w.shape[1]);
        require(k % 32 == 0 && n % 4 == 0, "Invalid Gemma CPU tile");
        multiply(dst, prepare(x, rows, k), static_cast<const uint16_t *>(w.data), rows, n, k);
    }
#if defined(__x86_64__)
    void project(const float *x, int rows, std::initializer_list<Output> outputs) override {
        if (multiply != fast || outputs.size() == 0)
            return Backend::project(x, rows, outputs);
        int k = int(outputs.begin()->weight.shape[0]), panels = 0;
        for (auto &out : outputs) {
            int n = int(out.weight.shape[1]);
            require(int(out.weight.shape[0]) == k && k % 32 == 0 && n % 4 == 0, "Invalid Gemma CPU tile");
            panels += (n + 15) / 16;
        }
        auto a = prepare(x, rows, k);
#pragma omp parallel for num_threads(cpu_threads())
        for (int i = 0; i < panels; i++) {
            int j = i;
            for (auto &out : outputs) {
                int n = int(out.weight.shape[1]);
                if (j * 16 < n) {
                    fast_panel(out.dst, a, static_cast<const uint16_t *>(out.weight.data), rows, n, k,
                               j * 16);
                    break;
                }
                j -= (n + 15) / 16;
            }
        }
    }
#endif
    void norm(float *dst, const float *x, int rows, int d, const Tensor *gain, const float *residual,
              float scale, float pre) override {
        auto w = gain ? static_cast<const float *>(gain->data) : nullptr;
#pragma omp parallel for num_threads(cpu_threads()) if (rows * d > 65536)
        for (int i = 0; i < rows * d; i += d) {
            double ss = 0;
#pragma omp simd reduction(+ : ss)
            for (int j = i; j < i + d; j++) {
                float f = x[j] * pre;
                ss += f * f;
            }
            float r = 1 / std::sqrt(float(ss / d) + 1e-6f);
#pragma omp simd
            for (int j = i; j < i + d; j++)
                dst[j] = (x[j] * pre * r * (w ? w[j - i] : 1) + (residual ? residual[j] : 0)) * scale;
        }
    }
    struct Rope {
        int rows = 0, grid = 0, dim = 0;
        std::vector<float> table;
    };
    Rope tables[3];
    void rotate(float *x, int rows, int heads, int dim, int grid) override {
        auto &cache = tables[grid ? 0 : dim == 256 ? 1 : 2];
        if (cache.rows != rows || cache.grid != grid || cache.dim != dim) {
            auto table = rope_table(rows, dim, grid);
            cache.table = std::move(table);
            cache.rows = rows;
            cache.grid = grid;
            cache.dim = dim;
        }
        int d = grid ? dim / 2 : dim;
#pragma omp parallel for num_threads(cpu_threads()) if (rows > 128)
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
        int start = 0;
#if defined(__x86_64__)
        // Leave short prompts and the final partial batch on the original path.
        // The tiled value pass shares the union of adjacent windows. For
        // nonfinite V use exact per-row bounds to avoid masked 0 * Inf.
        if (wide && rows >= 64 && dim % 64 == 0 &&
            (dim != 256 || rows <= 513 ||
             std::all_of(v, v + rows * kv * dim, [](float a) { return std::isfinite(a); }))) {
            tiled_attention(dst, q, k, v, rows, heads, dim, kv, keys, values, scratch);
            start = rows / batch * batch * heads;
            if (start == rows * heads)
                return;
        }
#endif
#pragma omp parallel num_threads(cpu_threads())
        {
            std::vector<float> probs(rows);
#pragma omp for
            for (int r = start; r < rows * heads; r++) {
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
#if defined(__x86_64__)
        if (wide && width % 16 == 0) {
            auto table = gelu_table().data();
#pragma omp parallel for num_threads(cpu_threads()) if (rows * width >= 8192)
            for (int i = 0; i < rows; i++)
                gate_row(dst + i * width, factor + i * stride, width, table);
            return;
        }
#endif
#pragma omp parallel for num_threads(cpu_threads()) if (rows * width > 32768)
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < width; j++)
                dst[i * width + j] = gelu(dst[i * width + j]) * factor[i * stride + j];
    }
    void patches(float *dst, const float *x, const Tensor &w, const Tensor &pos, int cols,
                 int rows) override {
        auto p = static_cast<const float *>(pos.data);
        if (filter != w.data) {
            weights.resize(768 * 768);
            std::transform(static_cast<const float *>(w.data),
                           static_cast<const float *>(w.data) + weights.size(), weights.begin(), half);
            filter = w.data;
            panels.clear();
        }
        int first = 0;
#if defined(__x86_64__)
        if (wide) {
            // Vectorize across filters, retaining the serial sum within each patch.
            if (panels.empty()) {
                panels.resize(weights.size());
                for (int j = 0; j < 768; j++)
                    for (int d = 0; d < 768; d++)
                        panels[(j / lanes * 768 + d) * lanes + j % lanes] = weights[j * 768 + d];
            }
            first = cols * rows / 4 * 4;
#pragma omp parallel for num_threads(cpu_threads())
            for (int i = 0; i < first; i += 4) {
                for (int j = 0; j < 768; j += lanes)
                    scores<1, 4>(dst + i * 768 + j, x + i * 768, panels.data() + j * 768, 768, 768, 768);
                for (int r = i; r < i + 4; ++r)
                    for (int j = 0; j < 768; ++j)
                        dst[r * 768 + j] =
                            dst[r * 768 + j] + p[(r % cols) * 768 + j] + p[(10240 + r / cols) * 768 + j];
            }
        }
#endif
        if (first == cols * rows)
            return;
#pragma omp parallel for num_threads(cpu_threads())
        for (int i = first; i < cols * rows; i++)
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
std::unique_ptr<Backend> cpu(CpuIsa ceiling) { return std::make_unique<Cpu>(ceiling); }
} // namespace xe2::imagegen::gemma
