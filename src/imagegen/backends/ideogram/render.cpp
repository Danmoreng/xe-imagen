// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/render_timing.hpp"
#include "imagegen/generation.hpp"
#include "imagegen/condition.hpp"
#include "imagegen/decoder.hpp"
#include "imagegen/edit.hpp"
#include "imagegen/plan.hpp"
#include "imagegen/progress.hpp"
#include "imagegen/prompt.hpp"
#include "imagegen/vae_tiles.hpp"
#include "imagegen/rendering.hpp"
#include <iostream>
#include "vram_reserve.hpp"
#include <optional>
#include "imagegen/magic.hpp"
#include "imagegen/predict.hpp"

namespace xe2::imagegen {
namespace fs = std::filesystem;
namespace {

void check_assistant_suffix(const Tokens& ids) {
    // <|im_start|>assistant\n in the pinned Qwen tokenizer.
    constexpr int suffix[] = {151644, 77091, 198};
    check(ids.size() > 3 && std::equal(std::begin(suffix), std::end(suffix), ids.end() - 3),
          "reference conditioning requires a text prefix and assistant suffix");
}

LatentFormat load_format(const fs::path& path) {
    LatentFormat format;
    const auto data = read_input(path/"ideogram46-format.f32");
    check(data.size() == 1024 && hash_bytes(data.data(),data.size()) ==
          "8630d5371e6931f94f21b8ca9f5e5b248fa00571354ae04f6408bfc1e32cd2fb",
          "unexpected latent normalization, run xe-imagen prepare");
    std::memcpy(format.scale.data(),data.data(),512);
    std::memcpy(format.shift.data(),data.data()+512,512);
    return format;
}

// Check the largest actual job of each kind. All rows share one model set,
// one VAE arena and at most two live conditionings (positive and negative).
struct Workspace {
    int pixels = 0, vae_pixels = 0, rows = image_rows, refs = 0, evaluations = 0, branches = 1;
    uint64_t expected = 0, largest = 0;
    bool cache_middle = false;
    bool adaptive = false;
    const Weights* encoder_cache = nullptr;
    void merge(const Workspace& job) {
        cache_middle |= job.cache_middle;
        adaptive |= job.adaptive;
        rows = std::max(rows,job.rows);
        pixels = std::max(pixels,job.pixels);
        vae_pixels = std::max(vae_pixels,job.vae_pixels);
        refs = std::max(refs,job.refs);
        evaluations = std::max(evaluations,job.evaluations);
        branches = std::max(branches,job.branches);
    }
    void include_image(int w, int h) {
        const VaeTiles tiles(w,h);
        vae_pixels = std::max(vae_pixels,tiles.capacity);
        pixels = std::max(pixels,w*h);
    }
    void include(Request& r) {
        adaptive |= r.block_skip && r.cache_threshold > 0;
        cache_middle |= (r.block_skip && !r.reuse_steps.empty()) || adaptive;
        auto& o = r.sampling;
        int ref_count = 0;
        auto inspect = [&](const fs::path& path, bool init) {
            const auto im = load_image(path);
            int w = im.width/16*16, h = im.height/16*16;
            if (r.auto_size && (init || (!ref_count && r.init.empty()))) {
                o.width = init ? w : w/32*32;
                o.height = init ? h : h/32*32;
            }
            if (!init) {
                include_image(w,h);
                ref_count += ((w+31)/32)*((h+31)/32);
            }
        };
        if (!r.init.empty()) inspect(r.init,true);
        for (const auto& path : r.reference) inspect(path,false);
        if (!r.noise_mask.empty()) (void)load_image(r.noise_mask);
        if (!r.mask.empty()) (void)load_image(r.mask);
        if (r.auto_size) r.schedule = make_sampling_plan(o);
        const auto shape = IdeogramGeometry(o.width,o.height);
        include_image(o.width,o.height);
        rows = std::max(rows,int(shape.image_rows())+ref_count+2048);
        refs = std::max(refs,ref_count);
        evaluations = std::max(evaluations,int(r.schedule.eval_sigmas.size()));
        if (r.evaluates_negative()) branches = 2;
        check(refs <= 20480 && evaluations <= 600, "image workspace too large");
    }
    void admit(const JsonVal& profile, const JsonVal& expanded, bool speed) {
        const uint64_t frame = uint64_t(vae_pixels)*512;
        const uint64_t qkv = uint64_t(rows)*hidden*6;
        const uint64_t mods = uint64_t(evaluations)*hidden*layers*8;
        const uint64_t taps = 2048ULL*53248*4;
        largest = std::max({frame,qkv,mods,taps,uint64_t(16384*9*512*2)});
        const uint64_t weights = expanded.at("retained_dit_bytes").as_int() + expanded.at("evicted_dit_bytes").as_int();
        // Allow both directions of the VAE, its im2col tile, staging, partial
        // spatial sums, long-caption and noise workspaces, and rotary tables.
        const auto reserve = std::max<uint64_t>(vram_reserve_bytes(),profile.at("reserve_bytes").as_int());
        expected = reserve + weights + silu_table_bytes + 3*frame + uint64_t(rows)*hidden*10 +
                   2*taps + 640ULL*1024*1024 + branches*(mods+uint64_t(refs+2048)*hidden*2+rows*1024ULL);
        if (speed) {
            constexpr uint64_t saved = uint64_t(layers)*(4*hidden*hidden+3*hidden*ffn
                                      -(5*hidden+2*ffn)*sizeof(float));
            expected = expected-saved+uint64_t(rows)*(ffn+sizeof(float));
        }
        if (cache_middle) expected += uint64_t(rows)*hidden*2;
        if (adaptive) expected += AdaptiveReuse::bytes;
        check(largest <= uint64_t(profile.at("max_alloc_bytes").as_int()),
              "single GPU allocation too large, reduce output size or reference pixels");
    }
};

struct Context {
    Tokens ids;
    std::string encoder_mode;
    Condition cond{};
    Latent sigmas;
    std::vector<uint16_t> ref_features;
    int prefix = 0;
    DeviceBuffer rope;
    std::vector<IdeogramGeometry::Position> previous_positions;
    double encoder_ms = 0, setup_ms = 0;

    bool time_reused = false;
    void drop_caption(Device& gpu) {
        ids.clear();
        encoder_mode.clear();
        ref_features.clear();
        prefix = 0;
        gpu.l0_.free_device(cond.caption);
        cond.caption = nullptr;
    }
    void drop_time(Device& gpu) {
        sigmas.clear();
        gpu.l0_.free_device(cond.mods);
        cond.mods = nullptr;
        gpu.l0_.free_device(cond.last);
        cond.last = nullptr;
    }
    void clear(Device& gpu) {
        drop_caption(gpu);
        drop_time(gpu);
    }
    bool prepare(Device& gpu, const Workspace& ws, const SafetensorsStore& encoder,
                 const SafetensorsStore& dit, const Tokens& tokens, const ReferenceTokens& refs,
                 const Request& r) {
        const auto& o = r.sampling;
        const auto shape = IdeogramGeometry(o.width,o.height);
        if (refs.rows()) check_assistant_suffix(tokens);
        const int length = int(tokens.size()) - (refs.rows() ? 3 : 0);
        check_text_rows(length);
        const bool reuse = cond.caption && ids == tokens && encoder_mode == r.encoder_mode &&
                           prefix == length+refs.rows() && ref_features == refs.features;
        time_reused = cond.mods && cond.last && sigmas == r.schedule.eval_sigmas;
        check(length+refs.rows()+shape.image_rows() <= size_t(ws.rows), "reference size changed during admission");
        const auto start = Clock::now();
        encoder_ms = 0;
        // A solver change can alter both the number and order of calls
        // without changing text features. A prompt change leaves the time
        // MLP independent. Only invalidate the projection that actually changed.
        if (!time_reused) drop_time(gpu);
        if (!reuse) drop_caption(gpu);
        Latent features;
        if (!reuse) {
            // The text model is causal. Dropping the assistant suffix before
            // encoding produces the same remaining features as slicing after.
            features = encode_qwen3vl(QwenTower::vl8b, gpu,encoder,std::span(tokens).first(length),
                                      ws.encoder_cache,r.encoder_mode);
            encoder_ms = elapsed_ms(start);
        }
        // condition() synchronizes the projections before returning. Publish
        // the caption length last so even a failed key copy forces a retry.
        if (!reuse || !time_reused) {
            cond = condition(gpu,dit,nullptr,nullptr,r.schedule.eval_sigmas,features,refs.features,cond);
            if (!time_reused) sigmas = r.schedule.eval_sigmas;
            if (!reuse) {
                ids = tokens;
                encoder_mode = r.encoder_mode;
                ref_features = refs.features;
                prefix = length+refs.rows();
            }
        }
        auto& runtime = gpu.l0_;
        if (!rope.get()) rope = DeviceBuffer(runtime, size_t(ws.rows)*1024);
        auto pos = positions(shape,length,refs);
        if (pos == previous_positions) {
            setup_ms = elapsed_ms(start)-encoder_ms;
            return reuse;
        }
        Latent table;
        table.reserve(pos.size()*256);
        for (const auto& p : pos)
            for (int i = 0; i < 128; ++i) {
                const auto [c,s] = rotary(p,i);
                table.push_back(c);
                table.push_back(s);
            }
        L0Runtime::DmaUnwindGuard guard(runtime);
        previous_positions.clear();
        runtime.h2d(rope.get(),table.data(),table.size()*4);
        runtime.sync();
        previous_positions = std::move(pos);
        setup_ms = elapsed_ms(start)-encoder_ms;
        return reuse;
    }
};

// Euler uses a device-side update. All other solvers consume the same raw
// velocities with FP32 host-side integration. No per-step weight streaming.
struct Solver {
    Device& gpu;
    DeviceBuffer x_storage, v_storage;
    size_t blocks_run = 0, hits = 0, staged_steps = 0;
    // CFG branches may have different caption lengths. Accumulate dispatches
    // across evaluations instead of inspecting only the last branch.
    bool packed_qk = false, int8_v = false, fast_bf16 = false;
    void record_attention(bool staged) {
        const bool packed = staged || gpu.use_i8_attention(gpu.rows);
        packed_qk |= packed;
        int8_v |= gpu.use_i8_v(gpu.rows);
        fast_bf16 |= !packed && gpu.speed_attention && gpu.use_shared_attention(gpu.rows);
    }
    AdaptiveReuse adaptive;
    Solver(Device& device, const Workspace& ws) : gpu(device) {
        resize(ws.pixels);
    }
    void resize(size_t pixels) {
        x_storage.reset();
        v_storage.reset();
        DeviceBuffer x(gpu.l0_, pixels*2), v(gpu.l0_, pixels*2);
        x_storage = std::move(x);
        v_storage = std::move(v);
    }
    Latent run(const Resident& weights, const SafetensorsStore& dit, Request& job, const EncodedImages& images,
               Context& positive, Context& negative, const Latent& draw, uint64_t& uploads,
               size_t sample_count, std::vector<double>& times) {
        auto& runtime = gpu.l0_;
        auto* x = x_storage.get();
        auto* v = v_storage.get();
        const auto& p = job.schedule;
        const auto total = p.sampler == "dpm_adaptive" ? 0 : p.eval_sigmas.size();
        ObserveJob::report(Phase::sampling,0,total);
        const size_t n = draw.size(), bytes = n*4;
        const int rows = int(n/128);
        const auto noise = pack_comfy(draw,rows);
        const auto& init = images.init;
        Latent z(n);
        for (size_t j = 0; j < n; ++j)
            z[j] = p.sigmas[0]*noise[j] + (init.empty() ? 0.f : (1-p.sigmas[0])*init[j]);
        Predict predict(gpu,weights);
        adaptive = {};
        staged_steps = 0;
        packed_qk = int8_v = fast_bf16 = false;
        auto evaluate = [&](const Context& ctx, size_t index) {
            predict.run(ctx.cond,int(index),ctx.prefix,rows,ctx.rope.get(),x,v);
            record_attention(false);
        };
        if (p.sampler == "euler" && !job.needs_negative() && images.mask.empty()) {
            L0Runtime::DmaUnwindGuard guard(runtime);
            const size_t cache_bytes = size_t(positive.prefix+rows)*hidden*2;
            // Preserve the original cache request for staged_qk eligibility.
            // Turning off reuse must not silently enable another approximation.
            const bool dynamic = job.block_skip && job.cache_threshold > 0;
            const bool fixed = job.block_skip && !job.reuse_steps.empty();
            const bool allow_staged = gpu.attention_i8 &&
                                      Device::staged_range(positive.prefix + rows);
            DeviceBuffer cache(runtime, dynamic || fixed ? cache_bytes : 0);
            DeviceBuffer scratch(runtime, dynamic ? AdaptiveReuse::bytes : 0);
            AdaptiveReuse current;
            if (dynamic) {
                current.scratch = scratch.get<float>();
                current.threshold = job.cache_threshold;
                current.sigmas = p.eval_sigmas;
            }
            size_t next_hit = 0;
            runtime.h2d(x,z.data(),bytes);
            const auto before = runtime.image_h2d_bytes_;
            // Keep the entire schedule and all precomputed conditioning intact.
            const size_t count = sample_count ? sample_count : p.eval_sigmas.size();
            if (sample_count) {
                times.reserve(count);
                runtime.sync();
            }
            for (size_t i = 0; i < count; ++i) {
                if (sample_count) runtime.ts_begin();
                const auto tick = sample_count ? Clock::now() : Clock::time_point{};
                auto action = Predict::Middle::full;
                if (fixed && next_hit < job.reuse_steps.size()) {
                    const int until = job.reuse_steps[next_hit] - int(i+1);
                    if (until == 1) action = Predict::Middle::capture;
                    if (until == 0) {
                        action = Predict::Middle::reuse;
                        ++next_hit;
                    }
                }
                const bool staged = allow_staged && Ideogram::staged_qk(job, p.eval_sigmas[i]);
                staged_steps += staged;
                predict.run(positive.cond,int(i),positive.prefix,rows,positive.rope.get(),x,v,action,cache.get(),
                            dynamic ? &current : nullptr, staged);
                record_attention(staged);
                predict.advance(int(n),x,v,p.sigmas[i],p.sigmas[i+1]);
                runtime.sync();
                if (sample_count) times.push_back(elapsed_ms(tick));
                if (sample_count) runtime.ts_dump("Euler step",times.back());
                ObserveJob::report(Phase::sampling,i+1,total);
            }
            uploads = runtime.image_h2d_bytes_-before;
            check(!uploads, "unexpected Euler loop uploads");
            runtime.d2h(z.data(),x,bytes);
            runtime.sync();
            adaptive.probes = std::move(current.probes);
            adaptive.reused = std::move(current.reused);
            adaptive.scores = std::move(current.scores);
            blocks_run = predict.blocks_run;
            hits = predict.hits;
            return z;
        }
        const auto before = runtime.image_h2d_bytes_;
        Latent masked, uncond, inpaint_noise;
        if (!images.mask.empty() && p.sampler == "ddim")
            inpaint_noise = pack_comfy(imagegen::noise(job.seed+1,n),rows);
        const auto& preserved_noise = inpaint_noise.empty() ? noise : inpaint_noise;
        if (!images.mask.empty()) masked.resize(n);
        if (job.needs_negative()) uncond.resize(n);
        auto evaluate_pair = [&](size_t i, float s, std::span<const float> input, std::span<float> out) {
            if (!masked.empty()) {
                for (size_t j = 0; j < n; ++j) {
                    const float m = images.mask[j/128];
                    masked[j] = m*input[j] + (1-m)*(s*preserved_noise[j]+(1-s)*init[j]);
                }
            }
            L0Runtime::DmaUnwindGuard guard(runtime);
            runtime.h2d(x,masked.empty() ? input.data() : masked.data(),bytes);
            runtime.sync();
            evaluate(positive,i);
            runtime.d2h(out.data(),v,bytes);
            if (job.evaluates_negative()) {
                evaluate(negative,i);
                runtime.d2h(uncond.data(),v,bytes);
            }
            runtime.sync();
            if (job.unit_cfg_fallback())
                std::copy(out.begin(),out.end(),uncond.begin());
            else if (!uncond.empty())
                for (size_t j = 0; j < n; ++j)
                    out[j] = uncond[j]+job.cfg*(out[j]-uncond[j]);
            if (!masked.empty())
                for (size_t j = 0; j < n; ++j) {
                    const float m = images.mask[j/128];
                    const float denoised = m*(masked[j]+s*out[j]) + (1-m)*init[j];
                    out[j] = (denoised-input[j])/s;
                    if (!uncond.empty())
                        uncond[j] = (masked[j]+s*uncond[j]-input[j])/s;
                }
        };
        if (p.sampler == "dpm_adaptive") {
            Latent actual;
            integrate_adaptive(p,z,[&](size_t i, std::span<const float> trial,
                                        std::span<const float> input, std::span<float> out) {
                if (i && i%3 == 0) {
                    auto update = [&](Context& ctx) {
                        check(ctx.sigmas.size() == 3,"adaptive trial needs three modulations");
                        ctx.sigmas.clear();
                        condition(gpu,dit,nullptr,nullptr,trial,{},{},ctx.cond,true);
                        ctx.sigmas.assign(trial.begin(),trial.end());
                    };
                    update(positive);
                    if (job.needs_negative()) update(negative);
                }
                actual.push_back(trial[i%3]);
                evaluate_pair(i%3,trial[i%3],input,out);
                ObserveJob::report(Phase::sampling,actual.size());
            });
            job.schedule.eval_sigmas = std::move(actual);
        } else {
            integrate(p,z,job.seed,[&](size_t i, std::span<const float> input, std::span<float> out) {
                evaluate_pair(i,p.eval_sigmas[i],input,out);
                ObserveJob::report(Phase::sampling,i+1,total);
            },{},[&](size_t, std::span<const float>, std::span<float> out) {
                check(uncond.size()==out.size(),"missing CFG++ prediction");
                std::copy(uncond.begin(),uncond.end(),out.begin());
            });
        }
        uploads = runtime.image_h2d_bytes_-before;
        blocks_run = predict.blocks_run;
        hits = predict.hits;
        return z;
    }
};


// Owned by the inference thread. Destroy the Level Zero runtime before
// unmapping sources. No cached object points into a request directory.
struct ImageState final : ResidentModel {
    Residency info() const override {
        return {gpu.l0_.alloc_device_bytes_.load(), 0, encoder_bytes,
                weights ? uint64_t(mode) : 0, Ideogram::profile.family};
    }
    uint64_t joint_budget() const override {
        return available(gpu.l0_.total_vram_bytes_, vram_reserve_bytes());
    }
    bool share_with_magic() const override { return mode == 2; }
    void trim_to(uint64_t room) override {
        trim_encoder(available(room, info().image - encoder_bytes));
    }
    std::vector<std::string> identity;
    JsonVal inventory;
    SafetensorsStore encoder,dit,vae;
    Device gpu;
    std::optional<Decoder> decoder;
    std::optional<Resident> weights;
    Weights encoder_cache;
    Context positive,negative;
    LastVaeInput vae_input;
    Solver solver;
    int rows, pixels, mode = 0;
    uint64_t encoder_bytes = 0;
    ze_module_handle_t tiers = nullptr;

    ImageState(const Workspace& ws, const std::string& kernels, std::vector<std::string> key)
        : identity(std::move(key)), gpu(ws.rows,kernels), solver(gpu,ws), rows(ws.rows), pixels(ws.pixels) {
        gpu.prepared_mods = true;
    }

    // The host mapping stays live. Only trim as many cached tensors as
    // necessary before growing a workspace. Missing tensors stream through QKV.
    void trim_encoder(uint64_t budget) {
        while (encoder_bytes > budget) {
            auto it = std::prev(encoder_cache.end());
            const auto bytes = encoder.get(it->first).nbytes;
            gpu.l0_.free_device(it->second,bytes);
            encoder_bytes -= bytes;
            encoder_cache.erase(it);
        }
    }

    bool conditioning_ready = false;
    void fill_conditioning() {
        if (conditioning_ready) return;
        decltype(gpu.conditioning) staged;
        std::vector<DeviceBuffer> pending;
        // Already included in the full DiT admission estimate. Store the
        // original ConvRot projections and use the same conversion kernel.
        for (const auto& [key,t] : dit.tensors()) {
            if (t.dtype=="U8" || gpu.conditioning.contains(t.data)) continue;
            if (key.starts_with("llm_cond_") || key.starts_with("ref_latent_proj.") ||
                key.starts_with("t_embedding.") || key.starts_with("adaln_proj.") ||
                key.find(".adaln_modulation.")!=std::string::npos ||
                key=="embed_image_indicator.weight" || key=="reference_latent_indicator.weight")
            {
                auto& entry = pending.emplace_back(gpu.l0_, t.nbytes);
                staged.emplace(t.data, gpu.upload(dit,t,entry.get()));
            }
        }
        gpu.l0_.sync();
        gpu.conditioning.merge(staged);
        for (auto& entry : pending) entry.release();
        conditioning_ready = true;
    }

    void fill_encoder(uint64_t budget) {
        Weights staged;
        std::vector<DeviceBuffer> pending;
        auto used = encoder_bytes;
        // The embedding table is indexed on the host. Only selected rows
        // travel to the device. Never apply the Magic adapter here.
        for (const auto& [name,t] : encoder.tensors()) {
            if (!name.starts_with("model.layers.") ||
                (!name.ends_with(".weight") && !name.ends_with(".weight_scale"))) continue;
            if (encoder_cache.contains(name) || t.nbytes > available(budget,used)) continue;
            auto& entry = pending.emplace_back(gpu.l0_, t.nbytes);
            staged.emplace(name,gpu.upload(encoder,t,entry.get()));
            used += t.nbytes;
        }
        gpu.l0_.sync();
        encoder_cache.merge(staged);
        for (auto& entry : pending) entry.release();
        encoder_bytes = used;
    }

    void configure(const Workspace& ws, const std::string& kernels, int next) {
        auto& rt = gpu.l0_;
        if (mode != next) weights.reset();
        if (decoder && ws.vae_pixels < decoder->workspace()) decoder->resize(ws.vae_pixels);
        if (mode != next || rows != ws.rows) {
            gpu.activation_codes = gpu.activation_scales = nullptr;
            gpu.code_storage.reset();
            gpu.scale_storage.reset();
        }
        if (rows != ws.rows) {
            rows = 0;
            for (auto* ctx : {&positive,&negative}) {
                ctx->rope.reset();
                ctx->previous_positions.clear();
            }
            gpu.resize_rows(ws.rows);
            rows = ws.rows;
        }
        if (pixels != ws.pixels) {
            pixels = 0;
            solver.resize(ws.pixels);
            pixels = ws.pixels;
        }
        if (decoder && ws.vae_pixels > decoder->workspace()) decoder->resize(ws.vae_pixels);
        if (mode == next) return;
        mode = 0;
        gpu.qkv_quant = gpu.qkv_prefill = gpu.gu_w8 = nullptr;
        gpu.norm_quant = gpu.speed_attention = nullptr;
        gpu.rotate_pack_qk = gpu.pack_qk = gpu.attention_i8 = nullptr;
        gpu.v_peaks = gpu.v_scales = gpu.pack_v = gpu.attention_qkv = nullptr;
        if (next == 1) { mode = next; return; }
        if (!tiers) tiers = rt.load_module(kernels,"qwen4_i8_tiers");
        gpu.qkv_quant = rt.get_kernel(gpu.image,"h256_quant3");
        gpu.qkv_prefill = rt.get_kernel(tiers,"qwen4_i8_row_w8a8_prefill");
        if (next == 2) {
            gpu.gu_w8 = rt.get_kernel(gpu.image,"id46_gu_w8");
            if (gpu.norm_bridge && !env_flag("XE_IMAGEGEN_NO_QUANT_FUSION"))
                gpu.norm_quant = rt.get_kernel(gpu.image,"id46_norm_quant");
            if (gpu.shared_attention && !env_flag("XE_IMAGEGEN_NO_FAST_ATTN"))
                gpu.speed_attention = rt.get_kernel(gpu.image,"id46_attention_speed");
            if (gpu.speed_attention && !env_flag("XE_IMAGEGEN_NO_I8_ATTN")) {
                if (gpu.block_rope && !env_flag("XE_IMAGEGEN_NO_ROPE_PACK"))
                    gpu.rotate_pack_qk = rt.get_kernel(gpu.image,"id46_rotate_pack_qk");
                else
                    gpu.pack_qk = rt.get_kernel(gpu.image,"id46_pack_qk");
                gpu.attention_i8 = rt.get_kernel(gpu.image,"id46_attention_i8");
                if (env_flag("XE_IMAGEGEN_I8_V")) {
                    gpu.v_peaks = rt.get_kernel(gpu.image,"id46_v_peaks");
                    gpu.v_scales = rt.get_kernel(gpu.image,"id46_v_scales");
                    gpu.pack_v = rt.get_kernel(gpu.image,"id46_pack_v");
                    gpu.attention_qkv = rt.get_kernel(gpu.image,"id46_attention_qkv");
                }
            }
        }
        mode = next;
    }

    void load(PackedCache* cache) {
        if (!weights) weights.emplace(gpu,dit,nullptr,cache);
        if (gpu.qkv_prefill && !gpu.activation_codes) {
            constexpr uint64_t saved = uint64_t(layers)*3*hidden*(hidden-sizeof(float));
            const size_t stride = mode==2 ? ffn : hidden;
            check(uint64_t(rows)*(stride+sizeof(float)) <= saved,"INT8 scratch exceeds budget");
            DeviceBuffer codes(gpu.l0_, size_t(rows)*stride), scales(gpu.l0_, size_t(rows)*sizeof(float));
            gpu.code_storage = std::move(codes);
            gpu.scale_storage = std::move(scales);
            gpu.activation_codes = gpu.code_storage.get();
            gpu.activation_scales = gpu.scale_storage.get();
        }
    }
};

} // namespace

int Ideogram::render(Generation& request) {
    auto& [manifest,kernels,output,jobs,jobs_hash,retain_magic,store,persistent,
           preview,quiet,preload,sample_count,begin] = request;
    const auto& mode = jobs.front().mode;
    const bool speed = mode == "speed";
    bool qkv_int8 = speed;
    // Explicit mode wins over the older QKV-only experiment.
    if (!preview && mode.empty()) qkv_int8 = env_flag("XE_IMAGEGEN_QKV_INT8", qkv_int8);
    const char* cache_dir = speed ? std::getenv("XE_IMAGEGEN_PACKED_CACHE") : nullptr;
    check(!cache_dir || *cache_dir, "expected a private packed cache directory");
    const auto base = fs::canonical(manifest).parent_path();
    const auto manifest_text = read_input(manifest);
    const auto doc = JsonParser::parse_document(manifest_text,true);
    check(doc.at("model_type").as_str()==profile.type,"expected an Ideogram 4.6 manifest");
    const auto format = load_format(base/"tokenizer");
    Workspace ws;
    std::vector<Workspace> individual(jobs.size());
    for (size_t i=0; i<jobs.size(); ++i) {
        individual[i].include(jobs[i]);
        ws.merge(individual[i]);
    }
    const auto input_hashes = preview ? "{}" : image_digests(jobs);
    const auto tokenizer_start = Clock::now();
    RenderTiming timing(jobs.size());
    auto tokenizer = prompt_tokenizer(base/"tokenizer");
    const double tokenizer_ms = elapsed_ms(tokenizer_start);
    auto tokens = [&](const std::string& prompt) {
        auto ids = tokenizer.tokenize(prompt);
        check(std::find(ids.begin(),ids.end(),151643) == ids.end(),"padding markers in raw templates are unsupported");
        return ids;
    };
    std::vector<Tokens> positive_ids(jobs.size()), negative_ids(jobs.size());
    bool created = false;
    double rewrite_ms = 0;
    size_t max_tokens = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto& job = jobs[i];
        const auto prep = Clock::now();
        if (!job.magic_lora.empty()) {
            check(!preview,"inspect is CPU-only. Use magic followed by inspect --prompt-file");
            if (!created) {
                check(fs::create_directories(output),"cannot create run directory");
                created = true;
            }
            job.magic.mode = speed ? "speed" : "quality";
            job.magic.width = job.sampling.width;
            job.magic.height = job.sampling.height;
            const auto start = Clock::now();
            job.prompt = expand_prompt(manifest,kernels,job.magic_lora,output/("magic-"+std::to_string(i)),job.magic);
            rewrite_ms += elapsed_ms(start);
        }
        if (preload) continue;
        const auto tokenize = Clock::now();
        auto& ids = positive_ids[i];
        ids = tokens(job.prompt);
        // Long prompts amortize the split-BF16 encoder. Preserve explicit
        // encoder selection and the FP32 reduction order in Quality.
        if (speed && !job.explicit_encoder && ids.size() >= 128) job.encoder_mode = "xmx";
        auto& negative = negative_ids[i];
        if (job.needs_negative()) negative = tokens(job.negative);
        timing.prepare(i, prep, tokenize);
        max_tokens = std::max({max_tokens,ids.size(),negative.size()});
        check(max_tokens<=2048,"prompt too long");
        if (!job.reference.empty()) {
            check_assistant_suffix(ids);
            if (!negative.empty()) check_assistant_suffix(negative);
        }
        if (preview && !quiet)
            std::cout << '{' << describe(job,ids,negative,noise(job.seed,
                IdeogramGeometry(job.sampling.width,job.sampling.height).latent_elements())) << "}\n";
    }
    if (preview) return 0;
    // Keep mappings alive across requests only while the manifest, checkpoint
    // identities and tokenizer are unchanged. Recheck before publishing.
    auto versions = [&] {
        return checkpoint_identity(manifest,manifest_text,doc,
            {"vocab.json","tokenizer_config.json","merges.txt","ideogram46-format.f32"});
    };
    auto* owner = store.get<ImageState>();
    const bool switching = !owner && store.info().mode;
    auto key = versions();
    if (owner && owner->identity != key) owner = nullptr;
    const auto inventory = owner ? owner->inventory : plan(manifest);
    check(inventory.at("manifest_sha256").as_str() == key.front(),"manifest changed during preflight");
    check(inventory.at("precision").as_str() == "int8_convrot","requires INT8 ConvRot checkpoints");
    ws.admit(doc.at("profile"), inventory.at("bf16_expanded"),speed);
    if (!created && !preload && !sample_count) check(fs::create_directories(output),"cannot create run directory");
    const double preflight_ms = elapsed_ms(begin)-rewrite_ms;
    const auto device_start = Clock::now();
    ObserveJob::report(Phase::loading);
    const auto hardware = [&]() {
        if (owner) return std::pair{owner->gpu.l0_.total_vram_bytes_,owner->gpu.l0_.max_alloc_bytes_};
        const auto devices = L0Runtime::probe_devices();
        check(!devices.empty(),"No accessible Level Zero GPU");
        const auto& dev = devices.front();
        check(dev.support.supported(),dev.support.reason);
        return std::pair{dev.vram_bytes,dev.max_alloc};
    }();
    const auto limit = std::min<uint64_t>(hardware.first,doc.at("profile").at("device_bytes").as_int());
    const auto max_alloc = hardware.second;
    uint64_t cost = ws.expected;
    // The biggest VAE frame and the longest attention sequence can occur
    // in different jobs. If the combined arena fails admission, resize those
    // two allocations between jobs. Keep all other maxima and the reserve.
    const bool resize_batch = jobs.size()>1 && (ws.expected>limit || ws.largest>max_alloc);
    if (resize_batch) {
        cost = 0;
        for (const auto& job : individual) {
            ws.rows = job.rows;
            ws.vae_pixels = job.vae_pixels;
            ws.admit(doc.at("profile"), inventory.at("bf16_expanded"),speed);
            check(ws.largest <= max_alloc, "job exceeds GPU allocation limit");
            cost = std::max(cost,ws.expected);
        }
        ws.rows = individual.front().rows;
        ws.vae_pixels = individual.front().vae_pixels;
    }
    check(ws.largest <= max_alloc, "job exceeds GPU allocation limit");
    check((resize_batch ? cost : ws.expected) <= limit,"dynamic request exceeds device memory budget");
    uint64_t retained = 0;
    if (retain_magic) {
        uint64_t room = 0;
        if (speed && jobs.size()==1 && doc.at("profile").at("reserve_bytes").as_int() >= (3LL<<30)) {
            // Only the two large encoder staging buffers scale with actual
            // token count. All other allocations retain the full margin.
            cost = ws.expected-uint64_t(2048-max_tokens)*53248*8;
            room = available(limit,cost+(512ULL<<20));
        }
        retained = retain_magic(room);
        check(retained<=room,"Magic Prompt exceeds joint budget");
    }
    const int next = speed ? 2 : qkv_int8 ? 3 : 1;
    const bool reused = owner && owner->weights && owner->mode==next;
    const bool switched = switching || (owner && owner->weights && owner->mode!=next);
    if (!owner) {
        owner = store.replace<ImageState>(ws,kernels,key);
        owner->inventory = inventory;
    }
    auto& state = *owner;
    auto& gpu = state.gpu;
    auto& runtime = gpu.l0_;
    // The full conditioning tower is optional. Stream it when a larger
    // workspace or the independent Magic Prompt context needs its space.
    const uint64_t cache_budget = (persistent || jobs.size()>1) && !env_flag("XE_IMAGEGEN_STREAM_ENCODER")
        ? std::min(encoder_budget,available(limit,cost+retained)) : 0;
    const auto previous_encoder_bytes = state.encoder_bytes;
    state.trim_encoder(cache_budget);
    const auto evicted = previous_encoder_bytes-state.encoder_bytes;
    if (cache_budget) ws.encoder_cache = &state.encoder_cache;
    state.configure(ws,kernels,next);
    auto& solver = state.solver;
    auto& encoder = state.encoder;
    auto& dit = state.dit;
    auto& vae = state.vae;
    auto& decoder = state.decoder;
    auto& weights = state.weights;
    auto& positive = state.positive;
    auto& negative = state.negative;
    auto& vae_input = state.vae_input;
    const double device_ms = elapsed_ms(device_start);
    auto open = [&](SafetensorsStore& store, const char* name) {
        if (!store.num_files()) store.open_file((base/doc.at("components").at(name).arr().at(0).at("path").as_str()).string());
    };
    std::optional<PackedCache> cache;
    if (cache_dir && !weights) cache.emplace(cache_dir,doc.at("components").at("dit").arr().at(0).at("sha256").as_str());
    const bool encoder_reused = state.encoder_bytes != 0;
    std::ostringstream report;
    const auto* render_mode = speed ? "speed" : qkv_int8 ? "qkv_only" : "quality";
    const auto* precision = speed ? "int8_convrot_dit_w8a8" : gpu.qkv_prefill ? "int8_convrot_qkv_w8a8_other_bf16" : "int8_convrot_to_bf16";
    report << std::setprecision(10) << "{\"mode\":\"generate\",\"device\":" << json_escape(runtime.device_name_)
           << ",\"render_mode\":" << json_escape(render_mode)
           << ",\"precision\":" << json_escape(precision) << ",\"manifest_sha256\":" << json_escape(inventory.at("manifest_sha256").as_str())
           << ",\"jobs_sha256\":" << json_escape(jobs_hash) << ",\"preflight_ms\":" << preflight_ms
           << ",\"magic_prompt_ms\":" << rewrite_ms << ",\"device_setup_ms\":" << device_ms << ",\"tokenizer_load_ms\":" << tokenizer_ms
           << ",\"input_image_sha256\":" << input_hashes
           << ",\"magic_resident_bytes\":" << retained
           << ",\"encoder_resident\":" << std::boolalpha << (ws.encoder_cache != nullptr)
           << ",\"image_weights_reused\":" << reused << ",\"mode_switched\":" << switched
           << ",\"encoder_weights_reused\":" << encoder_reused
           << ",\"budget_including_reserve\":" << cost+retained+cache_budget << ",\"results\":[";
    timing.begin(begin);
    for (size_t index = 0; index < jobs.size(); ++index) {
        auto& job = jobs[index];
        const auto& o = job.sampling;
        const auto stem = std::to_string(index)+"-"+job.name;
        const auto start = Clock::now();
        const auto cached_before = gpu.stream.cached_bytes();
        runtime.image_peak_bytes_ = runtime.alloc_device_bytes_.load();
        const auto up = runtime.image_h2d_bytes_, down = runtime.image_d2h_bytes_;
        if (resize_batch && index) {
            ws.rows = individual[index].rows;
            ws.vae_pixels = individual[index].vae_pixels;
            state.configure(ws,kernels,next);
        }
        const auto& ids = positive_ids[index];
        const auto& neg = negative_ids[index];
        const auto draw = preload ? Latent{} : noise(job.seed,IdeogramGeometry(o.width,o.height).latent_elements());
        const auto input_ms = elapsed_ms(start);
        const auto setup = Clock::now();
        if (!decoder) {
            open(encoder,"encoder");
            open(dit,"dit");
            open(vae,"vae");
            decoder.emplace(gpu,vae,ws.vae_pixels);
        }
        if (persistent) state.fill_conditioning();
        if (cache_budget && !index) state.fill_encoder(cache_budget);
        if (preload) {
            state.load(cache ? &*cache : nullptr);
            decoder->preload();
            runtime.sync();
            check(versions()==key,"model files changed during preload");
            return 0;
        }
        const auto setup_ms = elapsed_ms(setup);
        const auto encode_start = Clock::now();
        ObserveJob::report(Phase::encoding);
        EncodedImages images;
        const auto old_hits = vae_input.hits;
        images.prepare(job,*decoder,vae,format,vae_input,ReferenceLayout::grouped);
        const auto vae_ms = elapsed_ms(encode_start);
        const bool reuse = positive.prepare(gpu,ws,encoder,dit,ids,images.refs,job);
        if (job.evaluates_negative()) negative.prepare(gpu,ws,encoder,dit,neg,images.refs,job);
        else negative.clear(gpu);
        const auto encode_ms = elapsed_ms(encode_start);
        const auto load = Clock::now();
        if (!weights) ObserveJob::report(Phase::loading);
        state.load(cache ? &*cache : nullptr);
        const auto load_ms = elapsed_ms(load);
        const auto sample = Clock::now();
        uint64_t loop_uploads = 0;
        std::vector<double> times;
        auto z = solver.run(*weights,dit,job,images,positive,negative,draw,loop_uploads,sample_count,times);
        const auto skipped = solver.hits * (layers - 2);
        const auto calls = (solver.blocks_run + skipped) / layers;
        const ExecutionProfile execution{render_mode, gpu.qkv_prefill ? calls : 0, 0, skipped};
        std::ostringstream cache_report;
        cache_report << execution.fields({{speed, "w8a8"}, {!speed && gpu.qkv_prefill, "qkv_w8a8"},
            {solver.packed_qk, "int8_qk"}, {solver.int8_v, "int8_value"},
            {solver.fast_bf16, "fast_attention"},
            {solver.hits > 0, "residual_reuse"}});
        if (job.block_skip && job.cache_threshold)
            cache_report << ",\"cache_probes\":" << array(solver.adaptive.probes)
                         << ",\"cache_scores\":" << array(solver.adaptive.scores)
                         << ",\"cache_reused\":" << array(solver.adaptive.reused);
        if (sample_count) {
            check(versions()==key,"model files changed during benchmark");
            check(times.size()==sample_count,"missing Euler measurements");
            std::cout << '{' << describe(job,ids,neg,draw) << cache_report.str()
                      << ",\"benchmark\":\"sampling\",\"samples_ms\":" << array(times)
                      << ",\"transformer_blocks\":" << solver.blocks_run << ",\"cache_hits\":" << solver.hits
                      << ",\"int8_attention\":" << std::boolalpha << solver.packed_qk
                      << ",\"staged_qk_steps\":" << solver.staged_steps
                      << ",\"fused_rope_pack\":" << bool(gpu.rotate_pack_qk && solver.packed_qk)
                      << ",\"int8_value\":" << solver.int8_v
                      << ",\"rows\":" << gpu.rows << ",\"in_loop_upload_bytes\":" << loop_uploads
                      << ",\"latent_sha256\":\"" << hash_bytes(z.data(),z.size()*sizeof(float)) << "\"}\n";
            return 0;
        }
        const auto denoise_ms = elapsed_ms(sample);
        const auto decode = Clock::now();
        ObserveJob::report(Phase::decoding);
        auto pixels = decoder->decode(unpack_vae(z,vae,format.scale,format.shift,o.width,o.height),o.width,o.height);
        auto image = decoder_image(pixels,o.height,o.width);
        const auto decode_ms = elapsed_ms(decode);
        const auto decoded = Clock::now();
        const auto post = decoded;
        postprocess_image(job,images.first,image,output,stem);
        const auto post_ms = elapsed_ms(post);
        const auto png = Clock::now();
        ObserveJob::report(Phase::saving);
        save_png(output/(stem+".png"),image,job.png_compression);
        const auto end = Clock::now();
        const auto png_ms = elapsed_ms(png);
        std::ostringstream row;
        row << '{' << describe(job,ids,neg,draw) << cache_report.str() << std::boolalpha << std::setprecision(10)
            << ",\"png\":" << json_escape(stem+".png") << ",\"rgb_sha256\":" << json_escape(rgb_hash(image))
            << ",\"conditioning_reused\":" << reuse << ",\"timestep_reused\":" << positive.time_reused
            << ",\"vae_tiles\":" << VaeTiles(o.width,o.height).count()
            << ",\"vae_workspace_pixels\":" << ws.vae_pixels
            << ",\"encoder_cached_bytes\":" << state.encoder_bytes
            << ",\"encoder_evicted_bytes\":" << (index ? 0 : evicted)
            << ",\"reference_rows\":" << images.refs.rows() << ",\"vae_cache_hits\":" << vae_input.hits-old_hits
            << ",\"unit_cfg_fallback\":" << job.unit_cfg_fallback()
            << ",\"denoiser_calls\":" << calls
            << ",\"transformer_blocks\":" << solver.blocks_run << ",\"cache_hits\":" << solver.hits
            << ",\"input_ms\":" << input_ms << ",\"image_encoder_ms\":" << vae_ms
            << ",\"encoder_ms\":" << positive.encoder_ms+(!job.evaluates_negative() ? 0 : negative.encoder_ms)
            << ",\"conditioning_ms\":" << positive.setup_ms+(!job.evaluates_negative() ? 0 : negative.setup_ms)
            << ",\"dit_load_ms\":" << load_ms << ",\"denoise_ms\":" << denoise_ms
            << ",\"decode_ms\":" << decode_ms << ",\"post_ms\":" << post_ms << ",\"png_ms\":" << png_ms;
        timing.write(row, index, start, decoded, png, end, setup_ms + load_ms + (index ? 0 : device_ms),
                     encode_ms, job.png_compression);
        row << ",\"in_loop_upload_bytes\":" << loop_uploads
            << ",\"packed_dit\":" << gpu.packed << ",\"shared_attention\":" << gpu.use_shared_attention(gpu.rows)
            << ",\"fused_ffn\":" << bool(gpu.gu_w8 || gpu.packed_swiglu) << ",\"fused_norm\":" << bool(gpu.norm_bridge) << ",\"block_rope\":" << gpu.block_rope
            << ",\"qkv_int8\":" << bool(gpu.qkv_prefill) << ",\"ffn_int8\":" << speed
            << ",\"silu_table\":" << bool(gpu.silu_values)
            << ",\"norm_quant\":" << bool(gpu.norm_quant)
            << ",\"int8_attention\":" << solver.packed_qk
            << ",\"staged_qk_steps\":" << solver.staged_steps
            << ",\"fused_rope_pack\":" << bool(gpu.rotate_pack_qk && solver.packed_qk)
            << ",\"int8_value\":" << solver.int8_v
            << ",\"fast_attention\":" << bool(gpu.speed_attention && gpu.use_shared_attention(gpu.rows))
            << ",\"fast_attention_positive\":" << bool(gpu.speed_attention &&
                gpu.use_shared_attention(positive.prefix + int(draw.size()/128)))
            << ",\"fast_attention_negative\":" << bool(gpu.speed_attention && job.evaluates_negative() &&
                gpu.use_shared_attention(negative.prefix + int(draw.size()/128)))
            << ",\"packed_cache_hits\":" << (!index && cache ? cache->hits() : 0)
            << ",\"packed_cache_misses\":" << (!index && cache ? cache->misses() : 0)
            << ",\"encoder_panels\":" << (gpu.encoder_panels && job.encoder_mode == "tiled")
            << ",\"cached_upload_bytes\":" << gpu.stream.cached_bytes()-cached_before
            << ",\"peak_device_bytes\":" << runtime.image_peak_bytes_
            << ",\"h2d_bytes\":" << runtime.image_h2d_bytes_-up << ",\"d2h_bytes\":" << runtime.image_d2h_bytes_-down << '}';
        write(output/(stem+".json"),row.str());
        if (!quiet) std::cout << row.str() << std::endl;
        report << (index?",":"") << row.str();
    }
    report << "],\"complete\":true,\"session_s\":" << elapsed_ms(begin)/1000 << '}';
    check(versions()==key,"model files changed during rendering");
    write(output/"report.json",report.str());
    return 0;
}
} // namespace xe2::imagegen
