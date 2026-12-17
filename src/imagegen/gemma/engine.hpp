// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "model.hpp"
#include "../embedding.hpp"
#include <memory>
#include <span>

namespace xe2::imagegen::gemma {
struct Image {
    int cols, rows;
    std::vector<float> patches;
};
Image preprocess(const std::filesystem::path &);

// All matrices are row-major FP32. Slots own independent storage for the
// duration of a request and may be recycled between transformer blocks.
enum Slot { State, Norm, Query, Key, Value, Context, Out, Gate, Up, Ple, Projection, Input, Slots };
// Both backends use the same recurrence and trigonometric rounding.
std::vector<float> rope_table(int rows, int dim, int grid);
struct Backend {
    virtual ~Backend() = default;
    virtual float *buffer(Slot, size_t elements) = 0;
    virtual void upload(float *, std::span<const float>) = 0;
    virtual void download(std::span<float>, const float *) = 0;
    virtual void linear(float *dst, const float *x, const Tensor &w, int rows) = 0;
    struct Output {
        float *dst;
        const Tensor &weight;
    };
    // These projections share one immutable input. Backends may round it once.
    virtual void project(const float *x, int rows, std::initializer_list<Output> outputs) {
        for (auto &out : outputs)
            linear(out.dst, x, out.weight, rows);
    }
    virtual void norm(float *dst, const float *x, int rows, int width, const Tensor *gain = nullptr,
                      const float *residual = nullptr, float scale = 1, float pre = 1) = 0;
    virtual void rotate(float *x, int rows, int heads, int dim, int grid) = 0;
    virtual void attention(float *dst, const float *q, const float *k, const float *v, int rows, int heads,
                           int dim, int kv) = 0;
    virtual void gate(float *dst, const float *factor, int rows, int width, int stride) = 0;
    virtual void patches(float *dst, const float *x, const Tensor &w, const Tensor &pos, int cols,
                         int rows) = 0;
    virtual void pool(float *dst, const float *x, int cols, int rows) = 0;
};
// Limit dispatch in parity tests without enabling unsupported instructions.
enum class CpuIsa { portable, avx2, avx512, automatic };
std::unique_ptr<Backend> cpu(CpuIsa ceiling = CpuIsa::automatic);
int cpu_threads();
std::unique_ptr<Backend> gpu();
class Engine {
    Model text;
    std::unique_ptr<Model> vision;
    std::unique_ptr<Backend> op;
    void blocks(float *, int, int grid);

  public:
    Engine(const std::filesystem::path &, bool images, std::unique_ptr<Backend>);
    Vector768 encode(const std::string &);
};
} // namespace xe2::imagegen::gemma
