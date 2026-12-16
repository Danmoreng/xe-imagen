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
// The image and caption streams share a 3072-wide residual. The early
// blocks have independent weights. Joint blocks use separate image, reference and caption modulation spans.
struct FluxState final : ResidentModel {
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
    Device gpu;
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
    Word *projected, *x, *up = nullptr, *tmp, *a, *gu, *attn, *caption, *text, *time, *vec, *target, *mod,
                         *mods, *input;
    float *rope, *trajectory;
    void *codes, *scales;
    ze_kernel_handle_t euler, quant, prefill, conv, pack, norm, qk, attention, add, silu;
    ze_kernel_handle_t norm_quant{}, pack_qk{}, attention_i8{}, attention_i8_dense{};
    int rows = 0, nt = 0;
    int blocks = 0, int8_attention_blocks = 0, fused_norm_blocks = 0;
    ze_kernel_handle_t ref_kv{}, middle_residual{}, predict_residual{};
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
    Word *plain(const std::string &key, const Shape &dims) {
        const auto &t = dit.get(key);
        check(t.shape == dims, "FLUX.3 tensor shape mismatch");
        if (t.dtype == "BF16") return static_cast<Word *>(gpu.upload(dit, t));
        check(t.dtype == "F32", "expected BF16 or F32 FLUX.3 tensor");
        std::vector<Word> v(t.nbytes / 4);
        std::transform(view<float>(t).begin(), view<float>(t).end(), v.begin(), f32_to_bf16_rn);
        auto *p = words(v.size());
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(p, v.data(), v.size() * 2);
        rt.sync();
        return p;
    }
    Linear matrix(const std::string &key, int n, int k, bool fast = false) {
        const auto &t = dit.get(key + ".weight");
        check(t.shape == Shape{n, k}, "invalid FLUX.3 projection");
        if (t.dtype != "I8") return {plain(key + ".weight", {n, k}), nullptr, n, k, false};
        const auto scale_key = key + ".weight_scale";
        const Shape scale_shape{n, 1};
        const auto &s = tensor(dit, scale_key, "F32", scale_shape);
        const auto &cfg = dit.get(key + ".comfy_quant");
        check(cfg.dtype == "U8" &&
                  ConvRot::parse({reinterpret_cast<const char *>(cfg.data), cfg.nbytes}).group_size() ==
                      256 &&
                  k % 256 == 0 && n % 32 == 0 && t.nbytes <= size_t(max_rows) * f,
              "invalid FLUX.3 ConvRot matrix");
        for (float v : view<float>(s))
            check(std::isfinite(v) && v > 0, "invalid FLUX.3 scale");
        gpu.upload(dit, t, codes);
        if (fast && speed) {
            auto *p = words(t.nbytes / 2);
            rt.launch(pack, k / 256, n / 16, 1, 128, 1, 1, codes, p, k);
            return {p, gpu.upload(dit, s), n, k, false};
        }
        auto *p = words(t.nbytes);
        const bool panel = fast && gpu.packed_swiglu;
        gpu.upload(dit, s, scales);
        const int group = panel ? 16 : 1;
        rt.launch(conv, k / 256, n / group, 1, group * 16, 1, 1, codes, scales, p, k);
        return {p, nullptr, n, k, panel};
    }
    void load(Block &b, const std::string &key) {
        b.qkv = matrix(key + ".qkv", 3 * d, d, true);
        b.gu = matrix(key + ".mlp_in", 2 * f, d, true);
        b.attn = matrix(key + ".attn_out", d, d, true);
        b.down = matrix(key + ".mlp_out", d, f, true);
        b.qnorm = plain(key + ".norm.query_norm.scale", {128});
        b.knorm = plain(key + ".norm.key_norm.scale", {128});
    }
    uint64_t base_bytes, max_alloc;
    void configure(int pixels, size_t tokens) {
        const auto largest = std::max<uint64_t>(uint64_t(max_rows) * f * 2, uint64_t(pixels) * 512);
        const auto need = base_bytes + FluxMemory::workspace(pixels) + FluxMemory::encoder_scratch(tokens);
        check(largest <= max_alloc && need <= cache_limit, "Insufficient device memory for FLUX.3");
        if (decoder) decoder->resize(pixels);
    }

    FluxState(const std::filesystem::path &root, const JsonVal &doc, const std::string &kernels,
              std::vector<std::string> key, bool fast, const JsonVal& inventory, int pixels, size_t tokens)
        : identity(std::move(key)), gpu(max_rows, kernels, d), rt(gpu.l0_), speed(fast) {
        const auto &profile = doc.at("profile");
        check(rt.device_id_ == 0xe223, "FLUX.3 requires a B70");
        const auto capacity = std::min<uint64_t>(rt.total_vram_bytes_, profile.at("device_bytes").as_int());
        const auto reserve = std::max<uint64_t>(vram_reserve_bytes(), profile.at("reserve_bytes").as_int());
        if (capacity > reserve) cache_limit = capacity - reserve;
        max_alloc = std::min<uint64_t>(rt.max_alloc_bytes_, profile.at("max_alloc_bytes").as_int());
        base_bytes = inventory.at(speed ? "speed_budget_bytes" : "quality_budget_bytes").as_int()
                     - profile.at("reserve_bytes").as_int() - inventory.at("workspace_bytes").as_int()
                     - inventory.at("encoder_scratch_bytes").as_int();
        if (!speed && !gpu.packed_swiglu) base_bytes += uint64_t(max_rows) * f * 2;
        configure(pixels, tokens);
        auto open = [&](SafetensorsStore &w, const char *role) {
            w.open_file((root / doc.at("components").at(role).arr().at(0).at("path").as_str()).string());
        };
        open(dit, "dit");
        open(vae, "vae");
        open(encoder, "encoder");
        L0Runtime::DmaUnwindGuard guard(rt);
        auto kernel = [&](const char *n) { return rt.get_kernel(gpu.image, n); };
        euler = kernel("flux3_euler");
        quant = kernel("h256_quant3");
        conv = kernel("id46_convrot");
        pack = kernel("id46_qkv_pack16");
        norm = kernel("flux3_norm");
        qk = kernel("flux3_qk");
        attention = kernel("flux3_attention");
        if (speed) {
            norm_quant = kernel("flux3_update_quant");
            pack_qk = kernel("flux3_pack_cached");
            attention_i8 = kernel("flux3_attention_i8");
            attention_i8_dense = kernel("flux3_attention_i8_dense");
            ref_kv = kernel("flux3_ref_kv");
            middle_residual = kernel("id46_middle_residual");
            predict_residual = kernel("flux3_predict_residual");
        }
        add = kernel("flux3_add");
        silu = kernel("flux3_silu");
        if (speed) gpu.gu_w8 = kernel("id46_gu_w8");
        if (speed)
            prefill = rt.get_kernel(rt.load_module(kernels, "qwen4_i8_tiers"), "qwen4_i8_row_w8a8_prefill");
        codes = rt.alloc_device(size_t(max_rows) * f);
        scales = rt.alloc_device(max_rows * 4);
        flow = dit.has("ref_time_in.in_layer.weight");
        text_in = matrix("txt_in", d, 20480);
        ref_in = matrix("emb_in.image_cond", d, 128);
        early_ref = matrix("early_stream_modulations.image_cond.lin", 3 * d, d);
        joint_ref = matrix("single_stream_modulations.image_cond.lin", 3 * d, d);
        image_in = matrix("emb_in.image", d, 128);
        time0 = matrix("time_in.in_layer", d, 256);
        time1 = matrix("time_in.out_layer", d, d);
        if (flow) {
            target0 = matrix("ref_time_in.in_layer", d, 256);
            target1 = matrix("ref_time_in.out_layer", d, d);
        }
        early_img = matrix("early_stream_modulations.image.lin", 3 * d, d);
        early_txt = matrix("early_stream_modulations.txt.lin", 3 * d, d);
        joint_img = matrix("single_stream_modulations.image.lin", 3 * d, d);
        joint_txt = matrix("single_stream_modulations.txt.lin", 3 * d, d);
        final_mod = matrix("final_layer.image.adaLN_modulation.1", 2 * d, d);
        final_out = matrix("final_layer.image.linear", 128, d);
        for (int i = 0; i < 5; i++) {
            load(ref_blocks[i], "content_mode_blocks.image_cond." + std::to_string(i));
            load(image_blocks[i], "content_mode_blocks.image." + std::to_string(i));
            load(text_blocks[i], "txt_mode_blocks." + std::to_string(i));
        }
        for (int i = 0; i < 28; i++)
            load(joint_blocks[i], "single_blocks." + std::to_string(i));
        for (auto &[name, t] : encoder.tensors()) {
            if (!name.starts_with("model.language_model.layers.") || name.ends_with(".comfy_quant")) continue;
            if (name.ends_with(".weight") || name.ends_with(".weight_scale")) {
                cache.emplace(name, gpu.upload(encoder, t));
                encoder_bytes += t.nbytes;
            }
        }
        rt.sync();
        x = gpu.h;
        a = gpu.a;
        tmp = gpu.qkv; // Reuse after attention has finished reading QKV.
        gu = words(max_rows * f);
        attn = tmp + max_rows * d;
        input = words(max_rows * 128);
        text = words(max_text * d);
        caption = words(max_text * 20480);
        trajectory = static_cast<float *>(rt.alloc_device(max_rows * 128 * 4));
        projected = words(max_text * d);
        time = words(256 * 3 * 200);
        vec = words(d * 2);
        target = words(d);
        mod = words(3 * d);
        mods = words(9 * d);
        ref_input = words(40960 * 128);
        rope = static_cast<float *>(rt.alloc_device(max_rows * 128 * 4));
        decoder.emplace(gpu, vae, pixels);
        decoder->preload();
        rt.sync();
        check(rt.alloc_device_bytes_.load() <= base_bytes + FluxMemory::workspace(pixels), "FLUX.3 device budget exceeded");
    }

    void quantize(const Word *in, int m, int k) {
        projection::quantize_h256x3(rt, quant, in, codes, scales, m, k);
    }
    void project(Linear w, const Word *in, Word *out, int m, bool ready = false) {
        if (w.scales) {
            if (!ready) quantize(in, m, w.k);
            projection::w8a8(rt, prefill, codes, scales, w.w, w.scales, out, m, w.n, w.k);
        } else if (w.packed) {
            projection::packed_bf16(rt, gpu.packed_gemm, gpu.packed_tall, in, w.w, out, m, w.n, w.k, d);
        } else
            rt.launch(gpu.mm, w.n / 64, (m + 63) / 64, 1, 128, 1, 1, in, w.w, out, m, w.n, w.k);
    }
    // Return true only if the next block can consume codes and scales directly.
    bool block(const Block &b, Word *state, int n, int split, const Word *mi, const Word *mt,
               const float *pos, int refs = 0, Word *kv = nullptr, bool reuse = false, bool final = false,
               bool ready = false, const Block *next = nullptr) {
        // On cache hits the residual and queries are [image, caption].
        // Keys and values still use [image, reference, caption] in full.
        const int keys = n + (reuse ? nr : 0);
        const bool fused = speed && b.qkv.scales && b.gu.scales;
        if (!ready && fused)
            rt.launch(norm_quant, n, 1, 1, 256, 1, 1, state, static_cast<Word *>(nullptr),
                      static_cast<Word *>(nullptr), mi, mt, codes, scales, split, mods + 6 * d, split + refs);
        else if (!ready)
            rt.launch(norm, n, 1, 1, 256, 1, 1, state, mi, mt, a, split, mods + 6 * d, split + refs);
        project(b.qkv, a, gpu.qkv, n, fused);
        const bool packed_attention = speed && keys >= packed_min_rows;
        // The packed kernel rotates queries and keys and handles the cache
        // in one pass. Short sequences use the original BF16 K/V cache.
        if (!packed_attention)
            rt.launch(qk, 48, reuse ? split : n, 1, 16, 1, 1, gpu.qkv, b.qnorm, b.knorm, pos);
        if (kv) {
            auto *tail = gpu.qkv + size_t(split)*3*d;
            if (reuse) {
                // Keep the compact query rows and move a copy of the caption
                // behind the reference for the full K/V stream.
                if (!packed_attention)
                    rt.launch(qk, 48, nt, 1, 16, 1, 1, tail, b.qnorm, b.knorm, pos + (split + nr) * 128);
                rt.d2d(tail + size_t(nr)*3*d, tail, size_t(nt)*3*d*2);
            }
            if (!packed_attention) rt.launch(ref_kv, 3, nr, 1, 256, 1, 1, tail, kv, int(reuse));
        }
        // Only image outputs survive the last joint block. Keep all keys and values.
        if (final) n = split;
        if (b.gu.scales && b.qkv.scales) {
            rt.launch(gpu.gu_w8, f / 128, (n + 127) / 128, 1, 256, 1, 1, codes, scales, b.gu.w, b.gu.scales,
                      b.gu.w + size_t(f) * d / 2, static_cast<float *>(b.gu.scales) + f, gu, n, f, d,
                      gpu.silu_table());
        } else if (b.gu.packed) {
            rt.launch(gpu.packed_swiglu, f / 256, (n + 127) / 128, 1, 512, 1, 1, a, b.gu.w,
                      b.gu.w + size_t(f) * d, gu, n, f, d, gpu.silu_table());
        } else {
            check(!b.gu.scales, "inconsistent FLUX.3 mixed projections");
            if (!up) up = words(max_rows * f);
            project({b.gu.w, nullptr, f, d, false}, a, gu, n);
            project({b.gu.w + size_t(f) * d, nullptr, f, d, false}, a, up, n);
            rt.launch(gpu.swiglu, n * f / 256, 1, 1, 256, 1, 1, gu, up);
        }
        // Each of 32 subgroups processes 16 packed or 8 BF16 queries.
        if (packed_attention) {
            // SwiGLU is done with codes. Both INT8 planes and scales fit
            // in the existing FFN workspace, including 16-row padding.
            static_assert(max_rows % 16 == 0 && heads * (2 * 128 + 2 * sizeof(float)) <= f);
            const int pitch = (keys + 15) & ~15;
            rt.launch(pack_qk, 2 * heads, pitch, 1, 16, 1, 1, gpu.qkv, b.qnorm, b.knorm, pos,
                      codes, keys, n, kv, split, nr, int(reuse));
            // Skipping low-probability tiles caused drift on text-only jobs.
            const bool selective = nr && tile_skip;
            tile_skip_blocks += selective;
            rt.launch(selective ? attention_i8 : attention_i8_dense, (n + 511) / 512, heads, 1, 512, 1, 1,
                      gpu.qkv, a, keys, codes);
        } else {
            rt.launch(attention, (n + 255) / 256, heads, 1, 512, 1, 1, gpu.qkv, a, keys);
        }
        project(b.attn, a, attn, n);
        project(b.down, gu, tmp, n);
        const bool prepare = next && speed && next->qkv.scales && next->gu.scales;
        if (prepare)
            rt.launch(norm_quant, n, 1, 1, 256, 1, 1, state, attn, tmp, mi, mt, codes, scales, split,
                      mods + 6 * d, split + refs);
        else
            rt.launch(add, n * d / 256, 1, 1, 256, 1, 1, state, attn, tmp, mi, mt, split, mods + 6 * d, split + refs);
        int8_attention_blocks += packed_attention;
        fused_norm_blocks += fused;
        ++blocks;
        return prepare;
    }

    bool prepare(const std::vector<int64_t> &ids, const Request &job, const ReferenceTokens &refs) {
        rows = job.sampling.width * job.sampling.height / 256;
        nt = int(ids.size());
        nr = refs.rows();
        check(nt <= max_text && nr <= 40960 && rows + nr + nt <= max_rows, "FLUX.3 context exceeds device capacity");
        std::vector<float> positions((rows + nr + nt) * 128);
        std::array<double,16> frequencies;
        for (int j = 0; j < 16; ++j) frequencies[j] = std::pow(10000., -j / 16.);
        int r = 0;
        auto position = [&](int y, int x, int index) {
            float axes[]{0, y * .5f, x * .5f, float(index)};
            for (int j = 0; j < 64; j++) {
                const double angle = axes[j / 16] * frequencies[j % 16];
                positions[r * 128 + 2 * j] = std::cos(angle);
                positions[r * 128 + 2 * j + 1] = std::sin(angle);
            }
            ++r;
        };
        auto grid = [&](int h, int w, int index) {
            for (int y = 0; y < h; ++y)
                for (int col = 0; col < w; ++col) position(y, col, index);
        };
        grid(job.sampling.height / 16, job.sampling.width / 16, 0);
        int index = -1;
        for (const auto &[h,w] : refs.grids) grid(h,w,index--);
        for (int i = 0; i < nt; ++i) position(0,0,i);
        L0Runtime::DmaUnwindGuard guard(rt);
        if (nr) rt.h2d(ref_input, refs.features.data(), refs.features.size() * 2);
        rt.h2d(rope, positions.data(), positions.size() * 4);
        rt.sync();
        if (ids == previous && encoder_mode == job.encoder_mode) return true;
        previous.clear();
        auto encoded = encode_qwen3vl(QwenTower::vl4b, gpu, encoder, ids, &cache, job.encoder_mode);
        std::vector<Word> features(encoded.size());
        std::transform(encoded.begin(), encoded.end(), features.begin(), f32_to_bf16_rn);
        L0Runtime::DmaUnwindGuard transfer(rt);
        rt.h2d(caption, features.data(), features.size() * 2);
        project(text_in, caption, projected, nt);
        rt.sync();
        encoder_mode = job.encoder_mode;
        previous = ids;
        return false;
    }

    void timesteps(const SamplingPlan &plan) {
        const auto count = plan.eval_sigmas.size();
        check(count <= 200 && count + 1 == plan.sigmas.size(), "unsupported FLUX.3 schedule");
        std::vector<Word> table(count * 768);
        for (size_t step = 0; step < count; step++) {
            Word *t = table.data() + step * 768;
            float sigma = plan.eval_sigmas[step], next = plan.sigmas[step + 1];
            auto round = [](float v) { return from_bf16(f32_to_bf16_rn(v)); };
            for (int i = 0; i < 3; i++) {
                const float s = round(round(i == 0 ? sigma : i == 1 ? 0.f : next) * 1000.f);
                for (int j = 0; j < 128; j++) {
                    float angle = s * std::exp(-std::log(10000.f) * j / 128.f);
                    t[256 * i + j] = f32_to_bf16_rn(std::cos(angle));
                    t[256 * i + j + 128] = f32_to_bf16_rn(std::sin(angle));
                }
            }
        }
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(time, table.data(), table.size() * 2);
        rt.sync();
    }

    void evaluate(size_t step, const ReferenceCache *refs = nullptr, bool reuse = false) {
        auto *times = time + step * 768;
        project(time0, times, tmp, 2);
        rt.launch(silu, 2 * d / 256, 1, 1, 256, 1, 1, tmp, static_cast<Word *>(nullptr));
        project(time1, tmp, vec, 2);
        if (flow) {
            project(target0, times + 512, tmp, 1);
            rt.launch(silu, d / 256, 1, 1, 256, 1, 1, tmp, static_cast<Word *>(nullptr));
            project(target1, tmp, target, 1);
        }
        // The distilled flow map changes the early text blocks on every jump.
        rt.launch(silu, 2 * d / 256, 1, 1, 256, 1, 1, vec, flow ? target : nullptr);
        project(early_txt, vec + d, mod, 1);
        rt.d2d(text, projected, nt * d * 2);
        for (auto &b : text_blocks)
            block(b, text, nt, nt, mod, mod, rope + (rows + nr) * 128);
        if (nr && !reuse) {
            project(early_ref, vec + d, mod, 1);
            project(ref_in, ref_input, x + rows * d, nr);
            for (auto &b : ref_blocks)
                block(b, x + rows * d, nr, nr, mod, mod, rope + rows * 128);
            project(joint_ref, vec + d, mods + 6 * d, 1);
        }
        project(early_img, vec, mod, 1);
        project(image_in, input, x, rows);
        for (auto &b : image_blocks)
            block(b, x, rows, rows, mod, mod, rope);
        const int active = reuse ? 0 : nr;
        rt.d2d(x + (rows + active) * d, text, nt * d * 2);
        project(joint_img, vec, mods, 1);
        project(joint_txt, vec + d, mods + 3 * d, 1);
        auto *delta = refs ? refs->delta : nullptr;
        bool ready = false;
        auto joint = [&](size_t i) {
            // A residual prediction modifies x between the two live blocks.
            // Never reuse quantized inputs across that boundary.
            const Block *next = !(delta && reuse) && i + 1 < joint_blocks.size() ? &joint_blocks[i + 1] : nullptr;
            ready = block(joint_blocks[i], x, rows + active + nt, rows, mods, mods + 3 * d, rope, active,
                          refs ? refs->kv[i] : nullptr, reuse, i + 1 == joint_blocks.size(), ready, next);
        };
        joint(0);
        if (delta && reuse) {
            // On a hit the image and caption already occupy consecutive rows.
            if (const float scale = refs->trend(step))
                rt.launch(predict_residual, (rows + nt) * d / 256, 1, 1, 256, 1, 1, x, delta, refs->previous, scale);
            else
                rt.launch(middle_residual, (rows + nt) * d / 256, 1, 1, 256, 1, 1, x, delta, 1);
        } else {
            // On a refresh, leave the live reference between image and caption.
            auto *caption_rows = x + (rows + active) * d;
            if (delta) {
                rt.d2d(delta, x, rows * d * sizeof(Word));
                rt.d2d(delta + rows * d, caption_rows, nt * d * sizeof(Word));
            }
            for (size_t i = 1; i + 1 < joint_blocks.size(); ++i) joint(i);
            if (delta) {
                rt.launch(middle_residual, rows * d / 256, 1, 1, 256, 1, 1, x, delta, 0);
                rt.launch(middle_residual, nt * d / 256, 1, 1, 256, 1, 1, caption_rows, delta + rows * d, 0);
            }
        }
        joint(joint_blocks.size() - 1);
        project(final_mod, vec, mod, 1);
        rt.launch(norm, rows, 1, 1, 256, 1, 1, x, mod, mod, a, rows, mod, rows);
        project(final_out, a, input, rows);
    }
    void run_euler(const SamplingPlan &plan, std::span<float> z, size_t count, std::vector<double> &times,
                   ReferenceCache &refs, bool benchmark) {
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(trajectory, z.data(), z.size_bytes());
        rt.launch(euler, rows, 1, 1, 128, 1, 1, trajectory, input, 0.f, 0.f);
        rt.sync();
        for (size_t i = 0; i < count; i++) {
            auto start = Clock::now();
            if (benchmark) rt.ts_begin();
            const size_t steps = plan.eval_sigmas.size();
            const bool hit = refs.reuse(i, steps);
            // Seed the trend on step 1 even if step 2 is another refresh.
            const bool save = !hit && i + 1 < count &&
                              (refs.reuse(i + 1, steps) || (refs.previous && i == 1));
            if (save) refs.refresh(i);
            evaluate(i, hit || save ? &refs : nullptr, hit);
            refs.predictions += hit && refs.prior_step;
            refs.hits += hit;
            refs.residual_hits += hit && refs.delta;
            rt.launch(euler, rows, 1, 1, 128, 1, 1, trajectory, input, plan.sigmas[i], plan.sigmas[i + 1]);
            rt.sync();
            times.push_back(elapsed_ms(start));
            if (benchmark) rt.ts_dump(hit ? "FLUX reference hit" : "FLUX evaluation", times.back());
            ObserveJob::report(Phase::sampling, i + 1, count);
        }
        rt.d2h(z.data(), trajectory, z.size_bytes());
        rt.sync();
    }
    void host_step(size_t step, std::span<const float> in, std::span<float> out) {
        std::vector<Word> latent(in.size());
        for (size_t i = 0; i < in.size(); i++)
            latent[i] = f32_to_bf16_rn(in[(i / 128) * 128 + (i % 4) * 32 + (i % 128) / 4]);
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(input, latent.data(), latent.size() * 2);
        evaluate(step);
        rt.d2h(latent.data(), input, latent.size() * 2);
        rt.sync();
        // The shared integrator expects the opposite velocity convention.
        for (size_t i = 0; i < out.size(); i++)
            out[(i / 128) * 128 + (i % 4) * 32 + (i % 128) / 4] = -from_bf16(latent[i]);
    }
};
} // namespace xe2::imagegen
