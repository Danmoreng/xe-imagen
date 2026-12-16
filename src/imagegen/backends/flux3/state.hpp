// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "imagegen/compute.hpp"
#include "imagegen/encoder.hpp"
#include "imagegen/projection.hpp"
#include "imagegen/trajectory.hpp"
#include "imagegen/decoder.hpp"
#include "imagegen/edit.hpp"
#include "imagegen/progress.hpp"
#include "imagegen/request.hpp"
#include "imagegen/vae_tiles.hpp"
#include "vram_reserve.hpp"
#include "imagegen/backend_memory.hpp"
#include <optional>

namespace xe2::imagegen {
struct Flux3Kernels {
    ze_kernel_handle_t euler, quant, prefill, conv, pack, norm, qk, attention, add, silu;
    ze_kernel_handle_t norm_quant{}, pack_qk{}, attention_i8{}, attention_i8_dense{};
    ze_kernel_handle_t ref_kv{}, middle_residual{}, predict_residual{};
};
struct Flux3Arena {
    using Word = uint16_t;
    Word *projected, *x, *up = nullptr, *tmp, *a, *gu, *attn, *caption, *text, *time, *vec, *target, *mod,
                         *mods, *input;
    float *rope, *trajectory;
    void *codes, *scales;
};
struct Flux3Device : GpuContext, RowArena {
    ze_kernel_handle_t gu_w8 = nullptr;
    explicit Flux3Device(const std::string& dir) : GpuContext(dir) {
        resize(l0_, FluxMemory::rows, FluxMemory::d);
    }
};

// The image and caption streams share a 3072-wide residual. The early
// blocks have independent weights. Joint blocks use separate image, reference and caption modulation spans.
struct FluxState final : ResidentModel, Flux3Kernels, Flux3Arena {
    Residency info() const override {
        return {rt.alloc_device_bytes_.load(), 0, encoder_bytes, speed ? 2ULL : 1ULL, Flux3::profile.family};
    }
    using Word = uint16_t;
    static constexpr int d = FluxMemory::d, f = FluxMemory::f, heads = 24;
    static constexpr int packed_min_rows = 4096;
    static constexpr int max_text = FluxMemory::text, max_rows = FluxMemory::rows;
    struct Linear {
        Word *w{};
        void *scales{};
        int n{}, k{};
        bool packed{};
    };
    struct Block {
        Linear qkv, gu, attn, down;
        Word *qnorm{}, *knorm{};
    };
    std::vector<std::string> identity;
    SafetensorsStore encoder, dit, vae;
    Flux3Device gpu;
    L0Runtime &rt;
    bool speed, flow;
    bool tile_skip = true;
    int tile_skip_blocks = 0;
    Weights cache;
    uint64_t encoder_bytes = 0;
    std::optional<Decoder> decoder;
    std::vector<int64_t> previous;
    std::string encoder_mode;
    LastVaeInput vae_input;
    Linear ref_in, early_ref, joint_ref;
    Word *ref_input;
    int nr = 0;
    Linear text_in, image_in, time0, time1, target0, target1, early_img, early_txt, joint_img, joint_txt,
        final_mod, final_out;
    std::array<Block, 5> text_blocks, image_blocks, ref_blocks;
    std::array<Block, 28> joint_blocks;
    int rows = 0, nt = 0;
    int blocks = 0, int8_attention_blocks = 0, fused_norm_blocks = 0;
    uint64_t cache_limit = 0;

    // This cache belongs to one sampling trajectory. The reference stream
    // receives a different time embedding at every step, and joint blocks
    // mix in the current image. Reusing K/V is therefore approximate.
    struct ReferenceCache {
        L0Runtime &rt;
        std::array<Word *, 28> kv{};
        size_t layer_bytes = 0;
        size_t interval = 0, anchor = 0;
        // At the default step count, keep the outside joint blocks live
        // and cache the net BF16 change across the interior instead of its K/V.
        Word *delta = nullptr, *previous = nullptr;
        size_t latest_step = 0, prior_step = 0;
        size_t allocated = 0;
        size_t delta_bytes = 0;
        int hits = 0, residual_hits = 0, predictions = 0;

        explicit ReferenceCache(L0Runtime &rt) : rt(rt) {}
        ReferenceCache(const ReferenceCache &) = delete;
        ReferenceCache &operator=(const ReferenceCache &) = delete;
        size_t bytes() const { return allocated; }
        void release() {
            if (previous) rt.free_device(previous, delta_bytes);
            previous = nullptr;
            if (delta) rt.free_device(delta, delta_bytes);
            delta = nullptr;
            for (auto &p : kv) {
                if (p) rt.free_device(p, layer_bytes);
                p = nullptr;
            }
        }
        ~ReferenceCache() {
            // Cancellation can leave a persistent session alive. If the
            // device itself failed, the runtime still owns its allocations.
            try { release(); } catch (...) {}
        }
        void prepare(int rows, int nr, int nt, size_t steps, uint64_t limit, size_t references) {
            // Moving the caption behind the reference must be a disjoint copy.
            if (nr < nt || !nr) return;
            // The cache is used only in Speed. Its layout must match every
            // joint block, including hits with fewer queries than keys.
            const bool packed = rows + nr + nt >= packed_min_rows;
            const size_t layer = size_t(nr) * (packed ? 3 * d + heads * sizeof(float) : 2 * d * sizeof(Word));
            const bool multi = references > 1;
            const bool interior = steps == 16 && ((references == 1 && rows == nr) || references == 2);
            const size_t extra = interior ? size_t(rows + nt) * d * sizeof(Word) : 0;
            const size_t required = (interior ? 2 : kv.size()) * layer + extra;
            const auto used = rt.alloc_device_bytes_.load();
            if (used + required > limit) return;
            allocated = required;
            layer_bytes = layer;
            if (interior) {
                delta_bytes = extra;
                delta = static_cast<Word *>(rt.alloc_device(extra));
                // Keep the original one-buffer schedule if the second
                // residual would encroach on the decoder reserve.
                if (used + required + extra <= limit) {
                    previous = static_cast<Word *>(rt.alloc_device(extra));
                    allocated += extra;
                }
            }
            // Multiple references interact early. Refresh more often to reduce drift.
            anchor = multi ? 2 : 1;
            interval = multi ? 3 : std::min<size_t>(4, (steps + 3) / 4);
            for (size_t i = 0; i < kv.size(); ++i)
                if (!interior || !i || i + 1 == kv.size())
                    kv[i] = static_cast<Word *>(rt.alloc_device(layer));
        }
        // Rotate buffers before a refresh. The first stored residual is
        // from evaluation 1 (zero-based). Never extrapolate from initial noise.
        void refresh(size_t step) {
            if (!previous) return;
            std::swap(delta, previous);
            prior_step = latest_step;
            latest_step = step;
        }
        float trend(size_t step) const {
            if (!prior_step) return 0.f;
            // Dampen the change per step to limit overshoot between refreshes.
            return 0.8f * float(step - latest_step) / float(latest_step - prior_step);
        }
        bool reuse(size_t i, size_t count) const {
            // Always evaluate both ends and the first change in timestep.
            if (!interval || i + 1 >= count) return false;
            if (previous) {
                // At 16 evaluations, pairs also refresh at 2 and 4 before
                // entering a three-step cadence. One image uses strides of five.
                if (anchor == 2) return i == 3 || (i >= 5 && i % 3 != 0);
                return i > 1 && i % 5 != 0;
            }
            if (i <= anchor) return false;
            if (delta) {
                // Paired inputs get four initial evaluations. For one image,
                // center the three interior refreshes on the quarter points.
                if (anchor == 2) return i >= 4 && (i - anchor) % interval != 0;
                return i % interval != 0;
            }
            return (i - anchor) % interval != 0;
        }
    };

    Word *words(size_t count) { return static_cast<Word *>(rt.alloc_device(count * 2)); }
    Word *plain(const std::string &key, const Shape &dims);
    Linear matrix(const std::string &key, int n, int k, bool fast = false);
    void load(Block &b, const std::string &key);
    uint64_t base_bytes, max_alloc;
    void configure(int pixels, size_t tokens);

    FluxState(const std::filesystem::path &root, const JsonVal &doc, const std::string &kernels,
              std::vector<std::string> key, bool fast, const JsonVal& inventory, int pixels, size_t tokens);

    void quantize(const Word *in, int m, int k);
    void project(Linear w, const Word *in, Word *out, int m, bool ready = false);
    // Return true only if the next block can consume codes and scales directly.
    bool block(const Block &b, Word *state, int n, int split, const Word *mi, const Word *mt,
               const float *pos, int refs = 0, Word *kv = nullptr, bool reuse = false, bool final = false,
               bool ready = false, const Block *next = nullptr);

    bool prepare(const std::vector<int64_t> &ids, const Request &job, const ReferenceTokens &refs);

    void timesteps(const SamplingPlan &plan);

    void evaluate(size_t step, const ReferenceCache *refs = nullptr, bool reuse = false);
    void run_euler(const SamplingPlan &plan, std::span<float> z, size_t count, std::vector<double> &times,
                   ReferenceCache &refs, bool benchmark);
    void host_step(size_t step, std::span<const float> in, std::span<float> out);
};
} // namespace xe2::imagegen
