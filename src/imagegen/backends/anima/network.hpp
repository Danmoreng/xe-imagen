// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tokenizer.hpp"
#include "imagegen/compute.hpp"
#include "imagegen/request.hpp"
#include "imagegen/rendering.hpp"

namespace xe2::imagegen::anima {
using Word = uint16_t;

// Each phase borrows the same three frame buffers. Conditioning is the
// only intermediate retained across requests and has independent storage.
struct Network final : ResidentModel {
    static constexpr int side = Anima::profile.max_side;
    static constexpr int max_text = 2048;
    static constexpr int hidden = 2048;
    static constexpr size_t frame = size_t(side) * side * 128;
    static_assert(frame >= (side / 16) * (side / 16) * hidden * 4);
    static_assert(frame * sizeof(Word) >= size_t(max_text) * 4096 * sizeof(float));
    Device gpu;
    L0Runtime& rt;
    ze_module_handle_t module;
    std::vector<std::string> identity;
    bool speed;
    uint64_t encoder_bytes = 0;
    int blocks = 0, context_rows = 0;
    struct Parameter {
        Word* data;
        Shape shape;
    };
    std::map<std::string, Parameter> parameters;
    Word *x, *a, *b, *scratch, *context, *source, *temb, *shared, *mod, *low;
    float* rotary;
    Conditioning cached;
    Network(const std::filesystem::path&, const JsonVal&, const std::string&, std::vector<std::string>, bool);
    Residency info() const override {
        return {rt.alloc_device_bytes_.load(), 0, encoder_bytes, speed ? 2ULL : 1ULL, Family::anima};
    }
    ze_kernel_handle_t kernel(const char* name) { return rt.get_kernel(module, name); }
    Word* allocate(size_t count) { return static_cast<Word*>(rt.alloc_device(count * sizeof(Word))); }
    void upload(void* dst, const void* src, size_t bytes);
    Word* weight(const std::string&, const Shape&);
    void linear(const std::string&, Word*, Word*, int, int, int, bool bias = false);
    void norm(Word*, Word*, Word*, int, int, int mode = 0);
    void act(Word*, Word*, int, int);
    void attention(const std::string&, Word*, Word*, Word*, int, int, int, int);
    void positions(int rows, int dim, float theta, int width = 0);
    bool encode(const Conditioning&);
    void velocity(int w, int h, float sigma, std::span<const float>, std::span<float>);
    void load_vae(const SafetensorsStore&);
    std::vector<Word> decode(int w, int h, std::span<const float>);
};
} // namespace xe2::imagegen::anima
