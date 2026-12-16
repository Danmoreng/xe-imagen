// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tokenizer.hpp"
#include "imagegen/backend_memory.hpp"
#include "imagegen/device_buffer.hpp"
#include "imagegen/compute.hpp"
#include "imagegen/request.hpp"
#include "imagegen/rendering.hpp"
#include <array>
#include <optional>

namespace xe2::imagegen::anima {
using Word = uint16_t;

struct AnimaKernels {
    ze_module_handle_t module;
    ze_kernel_handle_t quant = nullptr, prefill = nullptr;
    ze_kernel_handle_t expand_bf16 = nullptr, expand_int8 = nullptr;
};
struct AnimaArena {
    std::array<DeviceBuffer, 3> frames;
    std::vector<DeviceBuffer> quantized_weights;
    Word *x, *a, *b, *scratch, *context, *source, *temb, *shared, *modulation, *low, *gelu;
    float* rotary;
};
struct AnimaContext {
    GpuContext gpu;
    explicit AnimaContext(const std::string& dir) : gpu(dir) {}
};

// Each phase borrows the same three frame buffers. The prompt conditioning
// and sigma-dependent modulation tables have separate resident storage.
struct Network final : ResidentModel, AnimaContext, AnimaKernels, AnimaArena {
    static constexpr int side = Anima::profile.max_side;
    static constexpr int max_text = AnimaMemory::text;
    static constexpr int hidden = AnimaMemory::hidden;
    static constexpr size_t scratch_words = AnimaMemory::scratch_words;
    static constexpr int residual_begin = 12, residual_length = 3;
    enum class ResidualAction { none, first, second, predict };
    size_t frame = 0;
    // OpenCL element offsets within one frame use signed 32-bit indices.
    static_assert(AnimaMemory::frame_words(side * side) <= INT32_MAX);
    static_assert(AnimaMemory::frame_words(0) >= (side / 16) * (side / 16) * hidden * 4);
    static_assert(AnimaMemory::frame_words(0) * sizeof(Word) >= size_t(max_text) * 4096 * sizeof(float));
    float *scales = nullptr;
    Word *codes = nullptr;
    bool use_int8 = false;
    // FIFO of exact sigma values, scoped to this checkpoint and shared across profiles.
    static constexpr int time_slots = AnimaMemory::slots;
    static constexpr int time_stride = 3 * hidden;
    std::array<std::optional<float>, time_slots> times{};
    int next_slot = 0;
    bool mod_cache = true;
    int modulation_hits = 0;
    Word* time_parameters(float sigma);
    L0Runtime& rt;
    std::vector<std::string> identity;
    bool speed = false;
    SafetensorsStore dit;
    std::string dit_prefix;
    uint64_t base_bytes, extra_bytes, limit, max_alloc;
    void check_budget(size_t pixels, bool fast) const;
    void configure(size_t pixels, bool fast);
    void prepare_int8();
    uint64_t encoder_bytes = 0;
    int blocks = 0, context_rows = 0;
    enum class Layout { plain, packed, head };
    struct Parameter {
        Word* data;
        Shape shape;
        Layout layout = Layout::plain;
        Word* i8 = nullptr;
        float* scale = nullptr;
    };
    std::map<std::string, Parameter> parameters;
    Conditioning cached;
    Network(const std::filesystem::path&, const JsonVal&, const std::string&, std::vector<std::string>, bool,
            const JsonVal& inventory, size_t pixels);
    Residency info() const override {
        return {rt.alloc_device_bytes_.load(), 0, encoder_bytes, speed ? 2ULL : 1ULL, Family::anima};
    }
    ze_kernel_handle_t kernel(const char* name) { return rt.get_kernel(module, name); }
    Word* allocate(size_t count) { return static_cast<Word*>(rt.alloc_device(count * sizeof(Word))); }
    void upload(void* dst, const void* src, size_t bytes);
    Word* weight(const std::string&, const Shape&);
    enum class LinearOp { plain, bias, gelu };
    void linear(const std::string&, Word*, Word*, int, int, int, LinearOp = LinearOp::plain);
    void norm(Word*, Word*, Word*, int, int, int mode = 0);
    void act(Word*, Word*, int, int);
    void project_heads(const std::string&, Word*, int rows, int span);
    void attention(const std::string&, Word*, Word*, Word*, int, int, int, int);
    void positions(int rows, int dim, float theta, int width = 0);
    bool encode(const Conditioning&);
    void velocity(int w, int h, float sigma, std::span<const float>, std::span<float>,
                  ResidualAction, bool quantized);
    void load_vae(const SafetensorsStore&);
    std::vector<Word> decode(int w, int h, std::span<const float>);
};
} // namespace xe2::imagegen::anima
