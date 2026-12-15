// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#pragma once
#include "condition.hpp"
#include "packed_cache.hpp"
#include <algorithm>

namespace xe2::imagegen {

struct Resident {
    std::array<Weights, layers> blocks;
    void *in_w, *in_b, *image_role, *ref_role, *out_w, *out_b;
    double conversion_error = 0;
    // Drop this layout before allocating its replacement. The image encoder,
    // VAE and conditioning projections are independent of block precision.
    void release(Device& gpu, const SafetensorsStore& source) {
        auto& rt = gpu.l0_;
        for (int i=0; i<layers; ++i) {
            for (auto& [key,ptr] : blocks[i]) {
                const auto& t = source.get("layers."+std::to_string(i)+"."+key);
                const bool expanded = t.dtype=="I8" && !blocks[i].contains(key+"_scale");
                rt.free_device(ptr,t.nbytes*(expanded ? 2 : 1));
            }
        }
        rt.free_device(in_w,hidden*128*2);
        rt.free_device(in_b,hidden*2);
        rt.free_device(image_role,2*hidden*2);
        rt.free_device(ref_role,2*hidden*2);
        rt.free_device(out_w,hidden*128*2);
        rt.free_device(out_b,128*2);
    }

    Resident(Device& gpu, const SafetensorsStore& source, const BlockFixture* fixture,
             PackedCache* cache = nullptr) {
        auto& l0_ = gpu.l0_;
        auto convert = l0_.get_kernel(gpu.image, "id46_convrot");
        auto pack = gpu.qkv_prefill ? l0_.get_kernel(gpu.image, "id46_qkv_pack16") : nullptr;
        // The largest matrix is fused QKV. Reuse staging across layers.
        constexpr size_t codes_size = size_t(3)*hidden*hidden, scales_size = size_t(3)*hidden*sizeof(float);
        auto* codes = l0_.alloc_device(codes_size);
        auto* scales = l0_.alloc_device(scales_size);
        for (int i = 0; i < layers; ++i) {
            const std::string prefix = "layers." + std::to_string(i) + ".";
            for (const auto& [key, shape] : block_weights()) {
                const auto name = prefix + key;
                if (shape.size() == 1) {
                    blocks[i][key] = gpu.upload(source, tensor(source, name, "BF16", shape));
                    continue;
                }
                const int n = int(shape[0]), k = int(shape[1]);
                const auto& w = tensor(source, name, "I8", shape);
                const auto& s = tensor(source, name+"_scale", "F32", {n,1});
                const auto& meta = tensor(source, name.substr(0, name.size()-6)+"comfy_quant", "U8", {72});
                auto format = ConvRot::parse({reinterpret_cast<const char*>(meta.data), meta.nbytes});
                check(format.group_size() == 256 && k % 256 == 0 && w.nbytes <= codes_size &&
                      s.nbytes <= scales_size, "unsupported matrix layout");
                for (auto v : view<float>(s))
                    check(v > 0 && std::isfinite(v), "invalid ConvRot scale");
                if (pack && (gpu.gu_w8 || key == "attention.qkv.weight")) {
                    // Preserve the original H256 codes and per-output scales.
                    auto* packed = l0_.alloc_device(w.nbytes);
                    blocks[i][key] = packed;
                    blocks[i][key+"_scale"] = gpu.upload(source, s);
                    if (cache) {
                        // get() unmaps the preceding entry. Drain DMA while
                        // this mapping is still live, including error paths.
                        const auto bytes = cache->get(name,n,k,{w.data,w.nbytes});
                        L0Runtime::DmaUnwindGuard guard(l0_);
                        l0_.h2d(packed,bytes.data(),bytes.size());
                        l0_.sync();
                        gpu.transferred += bytes.size();
                    } else {
                        gpu.upload(source, w, codes);
                        l0_.launch(pack, k/256, n/16, 1, 128, 1, 1, codes, packed, k);
                    }
                    continue;
                }
                auto* out = l0_.alloc_device(2*w.nbytes);
                blocks[i][key] = out;
                gpu.upload(source, w, codes);
                gpu.upload(source, s, scales);
                const int group = gpu.packed ? 16 : 1;
                l0_.launch(convert, k/256, n/group, 1, group*16, 1, 1, codes, scales, out, k);
                if (i == 0 && fixture) {
                    // Inspect a complete row sample against the independently
                    // dequantized reference. Detect wrong basis or scaling early.
                    std::vector<uint16_t> first(16*k);
                    L0Runtime::DmaUnwindGuard guard(l0_);
                    if (gpu.packed) {
                        std::vector<uint16_t> panel(32*k);
                        L0Runtime::DmaUnwindGuard read_guard(l0_);
                        l0_.d2h(panel.data(), out, panel.size()*2);
                        l0_.sync();
                        for (int r = 0; r < 16; ++r)
                            for (int c = 0; c < k; ++c) first[r*k+c] = panel[packed_offset(r,c,k)];
                    } else {
                        l0_.d2h(first.data(), out, first.size()*2);
                        l0_.sync();
                    }
                    auto target = view<uint16_t>(fixture->store.get(key)).first(first.size());
                    conversion_error = std::max(conversion_error, compare(first,target).relative_l2);
                }
            }
        }
        check(conversion_error < 0.01, "mismatched ConvRot import vs captured weights");
        l0_.sync();
        l0_.free_device(codes, codes_size);
        l0_.free_device(scales, scales_size);
        auto load = [&](const char* key, Shape dims) {
            return gpu.upload(source, tensor(source, key, "BF16", dims));
        };
        in_w = load("input_proj.weight", {hidden,128});
        in_b = load("input_proj.bias", {hidden});
        image_role = load("embed_image_indicator.weight", {2,hidden});
        ref_role = load("reference_latent_indicator.weight", {2,hidden});
        out_w = load("final_layer.linear.weight", {128,hidden});
        out_b = load("final_layer.linear.bias", {128});
    }
};

// One snapshot per render. Measure relative L1 change per patch so a
// quiet background cannot completely hide a changing foreground.
struct AdaptiveReuse {
    static constexpr size_t patches = 256, scratch_floats = 2*patches*1024;
    static constexpr size_t bytes = (scratch_floats+2*patches)*sizeof(float);
    float* scratch = nullptr;
    double threshold = 0;
    std::span<const float> sigmas;
    std::vector<int> probes, reused;
    std::vector<float> scores;

    int start() const { return std::max(1,int(sigmas.size())/3); }
    bool probing(int step) const { return step >= start() && step < int(sigmas.size()); }

    void sample(Device& gpu, int prefix, int count, int phase) {
        auto& rt = gpu.l0_;
        rt.launch(rt.get_kernel(gpu.image,"id46_cache_probe"),patches,1,1,256,1,1,
                  gpu.h+size_t(prefix)*hidden,scratch,scratch+scratch_floats,count,phase);
    }

    bool decide(Device& gpu, int step) {
        std::array<float,2*patches> stats;
        auto& rt = gpu.l0_;
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.d2h(stats.data(),scratch+scratch_floats,sizeof(stats));
        rt.sync();
        std::array<float,patches> ratios;
        for (size_t j=0; j<patches; ++j) {
            const auto diff = stats[2*j], norm = stats[2*j+1];
            if (!(norm > 0) || !std::isfinite(norm) || !std::isfinite(diff) || !std::isfinite(diff/norm))
                return false;
            ratios[j] = diff/norm;
        }
        auto p90 = ratios.begin() + 9*patches/10;
        std::nth_element(ratios.begin(),p90,ratios.end());
        probes.push_back(step);
        // Early changes can affect more of the trajectory. Weight the
        // measured drift by remaining noise, retaining a late detail floor.
        const float score = *p90 * std::max(0.5f,sigmas[step-1]);
        scores.push_back(score);
        if (score > threshold) return false;
        reused.push_back(step);
        return true;
    }
};

// One raw velocity prediction. Conditioning precedes the output grid.
// Each evaluation starts with a fresh copy since joint attention updates it.
struct Predict {
    Device& gpu;
    const Resident& weights;
    ze_kernel_handle_t embed, finish, velocity, euler;
    Predict(Device& device, const Resident& w) : gpu(device), weights(w) {
        auto& l0_ = gpu.l0_;
        embed = l0_.get_kernel(gpu.image, "id46_embed");
        finish = l0_.get_kernel(gpu.image, "id46_final_norm");
        velocity = l0_.get_kernel(gpu.image, "id46_velocity");
        euler = l0_.get_kernel(gpu.image, "id46_euler");
    }
    enum class Middle { full, capture, reuse };
    size_t blocks_run = 0, hits = 0;
    void run(const Condition& cond, int i, int prefix, int patches, void* rope, void* latent, void* v,
             Middle middle = Middle::full, void* cache = nullptr, AdaptiveReuse* adaptive = nullptr,
             bool staged = false) {
        auto& l0_ = gpu.l0_;
        gpu.rows = prefix + patches;
        l0_.d2d(gpu.h, cond.caption, prefix*hidden*2);
        l0_.launch(embed, 72,(patches+31)/32,1, 64,1,1, latent, weights.in_w, weights.in_b,
                   weights.image_role, weights.ref_role, gpu.h, prefix, patches);
        bool reuse = middle == Middle::reuse;
        auto block = [&](int j, bool prepared, bool bridge) {
            gpu.block(weights.blocks[j], gpu.h, cond.mods+(i*layers+j)*4*hidden, rope,
                      prepared, bridge ? &weights.blocks[j+1] : nullptr, staged);
            ++blocks_run;
        };
        const int step = i+1;
        const bool probe = adaptive && adaptive->probing(step);
        if (probe) adaptive->sample(gpu,prefix,patches,0);
        block(0, false, !reuse);
        if (probe) {
            // After a hit the next evaluation must rebuild the residual.
            const bool ready = step > adaptive->start() &&
                (adaptive->reused.empty() || adaptive->reused.back()+1 != step);
            adaptive->sample(gpu,prefix,patches,ready ? 2 : 1);
            reuse = ready && adaptive->decide(gpu,step);
            if (reuse) middle = Middle::reuse;
            else if (adaptive->probing(step+1)) middle = Middle::capture;
        }
        const size_t count = size_t(gpu.rows)*hidden;
        if (middle == Middle::capture) l0_.d2d(cache, gpu.h, count*2);
        if (!reuse)
            for (int j = 1; j < layers-1; ++j) block(j, true, true);
        if (middle != Middle::full) {
            static_assert(hidden % 256 == 0);
            auto residual = l0_.get_kernel(gpu.image, "id46_middle_residual");
            l0_.launch(residual, count/256,1,1, 256,1,1, gpu.h, cache, int(reuse));
            if (reuse) ++hits;
        }
        // A hit bypasses the FFN that normally prepares the final QKV input.
        block(layers-1, !reuse, false);
        l0_.launch(finish, patches,1,1, 256,1,1, gpu.h, cond.last+i*hidden, gpu.a, prefix);
        l0_.launch(velocity, 2,(patches+31)/32,1, 64,1,1, gpu.a, weights.out_w, weights.out_b, v, patches);
    }
    void advance(int count, void* latent, void* v, float sigma, float next) {
        auto& l0_ = gpu.l0_;
        l0_.launch(euler, (count+255)/256,1,1, 256,1,1, latent,v,sigma,next,count);
    }
};
} // namespace xe2::imagegen
