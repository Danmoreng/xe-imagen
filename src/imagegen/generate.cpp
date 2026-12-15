// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen Magic Prompt decode modes.
#include "progress.hpp"
#include "request.hpp"
#include "decoder.hpp"
#include "vae_tiles.hpp"
#include "magic.hpp"
#include "edit.hpp"
#include "plan.hpp"
#include "predict.hpp"
#include "prompt.hpp"
#include "sha256.hpp"
#include "verified.hpp"
#include "flux3.hpp"
#include <iostream>
#include <iomanip>
#include <optional>
#include <map>
#include <mutex>
#include <sstream>
#include <string_view>

namespace xe2::imagegen {
namespace {
namespace fs = std::filesystem;
using Tokens = std::vector<int64_t>;
using Latent = std::vector<float>;

std::string hash_bytes(const void* ptr, size_t count) {
    Sha256 sha;
    sha.update({static_cast<const uint8_t*>(ptr), count});
    return sha256_hex(sha.finish());
}

std::string input_path(const Request& r, const fs::path& p) {
    return (r.base.empty() || p.is_absolute() != r.base.is_absolute()
            ? p : p.lexically_relative(r.base)).string();
}

// Fingerprint each reference, initial image and mask during preflight.
// Jobs and paths alone do not identify images replaced in-place.
std::string image_digests(const std::vector<Request>& jobs) {
    std::map<std::string,std::string> files;
    for (const auto& job : jobs) {
        auto record = [&](const fs::path& p) {
            if (p.empty()) return;
            const auto key = input_path(job,p);
            if (files.contains(key)) return;
            std::ifstream in(p,std::ios::binary);
            Sha256 hash;
            std::array<uint8_t,65536> buf;
            while (in.read(reinterpret_cast<char*>(buf.data()),buf.size()) || in.gcount())
                hash.update({buf.data(),size_t(in.gcount())});
            check(in.eof() && !in.bad(),"cannot read input image for SHA-256");
            files.emplace(key,sha256_hex(hash.finish()));
        };
        for (const auto& image : job.reference) record(image);
        record(job.init);
        record(job.mask);
        record(job.noise_mask);
    }
    std::string result = "{";
    for (const auto& [key,hash] : files) {
        if (result.size()>1) result += ',';
        result += json_escape(key) + ":" + json_escape(hash);
    }
    return result + "}";
}

// Validation and inference each create tokenizers. Share the immutable
// vocabulary across HTTP workers without retaining prompts or token IDs.
PromptTokenizer prompt_tokenizer(const fs::path& dir) {
    static std::mutex mutex;
    static std::vector<std::string> versions;
    static std::optional<PromptTokenizer> cached;
    std::lock_guard lock(mutex);
    auto identity = [&] {
        return std::vector<std::string>{file_version(dir/"vocab.json"),file_version(dir/"merges.txt"),
                                        file_version(dir/"tokenizer_config.json")};
    };
    auto key = identity();
    if (!cached || versions!=key) {
        PromptTokenizer next(dir);
        check(key==identity(),"tokenizer changed during load");
        cached = std::move(next);
        versions = std::move(key);
    }
    return *cached;
}

struct Format {
    std::array<float,128> scale, shift;
    Format() { scale.fill(1); shift.fill(0); }
    explicit Format(const fs::path& path) {
        const auto data = read_input(path/"ideogram46-format.f32");
        check(data.size() == 1024 && hash_bytes(data.data(),data.size()) ==
              "8630d5371e6931f94f21b8ca9f5e5b248fa00571354ae04f6408bfc1e32cd2fb",
              "unexpected latent normalization, run xe-imagen prepare");
        std::memcpy(scale.data(),data.data(),512);
        std::memcpy(shift.data(),data.data()+512,512);
    }
};

// Check the largest actual job of each kind. All rows share one model set,
// one VAE arena and at most two live conditionings (positive and negative).
struct Workspace {
    int pixels = 0, vae_pixels = 0, rows = image_rows, refs = 0, evaluations = 0, branches = 1;
    uint64_t expected = 0;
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
        adaptive |= r.cache_threshold > 0;
        cache_middle |= !r.reuse_steps.empty() || adaptive;
        auto& o = r.sampling;
        const bool flux = r.model == "flux3";
        int ref_count = 0;
        auto inspect = [&](const fs::path& path, bool init) {
            const auto im = load_image(path);
            int w = im.width/16*16, h = im.height/16*16;
            if (r.auto_size && (init || (!ref_count && r.init.empty()))) {
                o.width = (init || flux) ? w : w/32*32;
                o.height = (init || flux) ? h : h/32*32;
            }
            if (!init) {
                include_image(w,h);
                if (flux) (void)IdeogramGeometry(w,h);
                ref_count += flux ? w*h/256 : ((w+31)/32)*((h+31)/32);
            }
        };
        if (!r.init.empty()) inspect(r.init,true);
        for (const auto& path : r.reference) inspect(path,false);
        if (!r.noise_mask.empty()) (void)load_image(r.noise_mask);
        if (!r.mask.empty()) (void)load_image(r.mask);
        if (flux) {
            (void)IdeogramGeometry(o.width,o.height);
            check(o.width <= 4096 && o.height <= 4096, "FLUX.3 output exceeds 4096 per side");
            r.resize_references = ref_count > 40960;
            return;
        }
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
        const uint64_t largest = std::max({frame,qkv,mods,taps,uint64_t(16384*9*512*2)});
        const uint64_t weights = expanded.at("retained_dit_bytes").i64 + expanded.at("evicted_dit_bytes").i64;
        // Allow both directions of the VAE, its im2col tile, staging, partial
        // spatial sums, long-caption and noise workspaces, and rotary tables.
        expected = profile.at("reserve_bytes").i64 + weights + silu_table_bytes + 3*frame + uint64_t(rows)*hidden*10 +
                   2*taps + 640ULL*1024*1024 + branches*(mods+uint64_t(refs+2048)*hidden*2+rows*1024ULL);
        if (speed) {
            constexpr uint64_t saved = uint64_t(layers)*(4*hidden*hidden+3*hidden*ffn
                                      -(5*hidden+2*ffn)*sizeof(float));
            expected = expected-saved+uint64_t(rows)*(ffn+sizeof(float));
        }
        if (cache_middle) expected += uint64_t(rows)*hidden*2;
        if (adaptive) expected += AdaptiveReuse::bytes;
        check(largest <= uint64_t(profile.at("max_alloc_bytes").i64),
              "single GPU allocation too large, reduce output size or reference pixels");
    }
};

struct EncodedImages {
    Image first;
    ReferenceTokens refs;
    Latent init, mask;
    void prepare(const Request& r, Decoder& decoder, SafetensorsStore& vae, const Format& fmt,
                 LastVaeInput& cache) {
        const auto& o = r.sampling;
        auto encode_one = [&](const Image& image) {
            auto mean = decoder.encode_rgb(image.rgb,image.width,image.height);
            return pack_vae(mean,vae,fmt.scale,fmt.shift,image.width,image.height);
        };
        for (const auto& file : r.reference) {
            auto im = load_image(file);
            auto crop = center_crop(im);
            if (r.resize_references) {
                auto [w,h] = flux_reference_size(crop.width,crop.height,r.reference.size());
                if (w != crop.width || h != crop.height) crop = resize_image(crop,h,w);
            }
            const auto& z = cache.get(crop,encode_one);
            refs.append(z,crop.width,crop.height,r.model=="flux3");
            if (file == r.init && crop.width == o.width && crop.height == o.height) init = z;
            if (first.rgb.empty()) first = std::move(im);
        }
        if (!r.init.empty() && init.empty()) {
            auto image = load_image(r.init);
            if (first.rgb.empty() && r.use_snapback) first = image;
            if (image.width/16*16 == o.width && image.height/16*16 == o.height)
                init = cache.get(center_crop(image),encode_one);
            else init = cache.get(resize_image(image,o.height,o.width),encode_one);
        }
        if (!r.noise_mask.empty()) {
            auto image = load_image(r.noise_mask);
            mask = image_mask(resize_image(image,o.height/16,o.width/16,Resize::Bilinear),r.channel).values;
        }
    }
};

struct Context {
    Tokens ids;
    std::string encoder_mode;
    Condition cond{};
    Latent sigmas;
    std::vector<uint16_t> ref_features;
    int prefix = 0;
    void* rope = nullptr;
    std::vector<IdeogramGeometry::Position> previous_positions;
    double encoder_ms = 0, setup_ms = 0;

    bool time_reused = false;
    void drop_caption(Device& gpu) {
        if (cond.caption) gpu.l0_.free_device(cond.caption,prefix*hidden*2);
        cond.caption = nullptr;
        ids.clear();
        ref_features.clear();
    }
    void drop_time(Device& gpu) {
        if (!cond.mods) return;
        gpu.l0_.free_device(cond.mods,sigmas.size()*layers*4*hidden*2);
        gpu.l0_.free_device(cond.last,sigmas.size()*hidden*2);
        cond.mods = cond.last = nullptr;
        sigmas.clear();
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
        const int length = int(tokens.size()) - (refs.rows() ? 3 : 0);
        check_text_rows(length);
        const bool reuse = ids == tokens && encoder_mode == r.encoder_mode &&
                           prefix == length+refs.rows() && ref_features == refs.features;
        time_reused = sigmas == r.schedule.eval_sigmas;
        check(length+refs.rows()+shape.image_rows() <= size_t(ws.rows), "reference size changed during admission");
        const auto start = Clock::now();
        encoder_ms = 0;
        // A solver change can alter both the number and order of calls
        // without changing text features. A prompt change leaves the time
        // MLP independent. Only invalidate the projection that actually changed.
        if (!time_reused) {
            drop_time(gpu);
            sigmas = r.schedule.eval_sigmas;
        }
        Latent features;
        if (!reuse) {
            drop_caption(gpu);
            ids = tokens;
            encoder_mode = r.encoder_mode;
            ref_features = refs.features;
            prefix = length+refs.rows();
            // The text model is causal. Dropping the assistant suffix before
            // encoding produces the same remaining features as slicing after.
            features = encode(gpu,encoder,std::span(ids).first(length),ws.encoder_cache,encoder_mode);
            encoder_ms = elapsed_ms(start);
        }
        if (!reuse || !time_reused)
            cond = condition(gpu,dit,nullptr,nullptr,sigmas,features,refs.features,cond);
        auto& runtime = gpu.l0_;
        if (!rope) rope = runtime.alloc_device(size_t(ws.rows)*1024);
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
        runtime.h2d(rope,table.data(),table.size()*4);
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
    void *x, *v;
    size_t blocks_run = 0, hits = 0, staged_steps = 0;
    bool packed_qk() const { return staged_steps || gpu.use_i8_attention(gpu.rows); }
    AdaptiveReuse adaptive;
    Solver(Device& device, const Workspace& ws) : gpu(device) {
        x = gpu.l0_.alloc_device(ws.pixels*2);
        v = gpu.l0_.alloc_device(ws.pixels*2);
    }
    Latent run(const Resident& weights, const SafetensorsStore& dit, Request& job, const EncodedImages& images,
               Context& positive, Context& negative, const Latent& draw, uint64_t& uploads,
               size_t sample_count, std::vector<double>& times) {
        auto& runtime = gpu.l0_;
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
        auto evaluate = [&](const Context& ctx, size_t index) {
            predict.run(ctx.cond,int(index),ctx.prefix,rows,ctx.rope,x,v);
        };
        if (p.sampler == "euler" && !job.needs_negative() && images.mask.empty()) {
            L0Runtime::DmaUnwindGuard guard(runtime);
            const size_t cache_bytes = size_t(positive.prefix+rows)*hidden*2;
            const bool dynamic = job.cache_threshold > 0;
            const bool allow_staged = gpu.attention_i8 &&
                                      Device::staged_range(positive.prefix + rows);
            void* cache = !dynamic && job.reuse_steps.empty() ? nullptr : runtime.alloc_device(cache_bytes);
            if (dynamic) {
                adaptive.scratch = static_cast<float*>(runtime.alloc_device(AdaptiveReuse::bytes));
                adaptive.threshold = job.cache_threshold;
                adaptive.sigmas = p.eval_sigmas;
            }
            // Studio keeps the device alive on cancellation. Drop this
            // job's scratch at the same synchronized boundary as on success.
            auto release_cache = [&] {
                if (cache) runtime.free_device(cache,cache_bytes);
                if (dynamic) {
                    runtime.free_device(adaptive.scratch,AdaptiveReuse::bytes);
                    adaptive.scratch = nullptr;
                    adaptive.sigmas = {};
                }
            };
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
                if (next_hit < job.reuse_steps.size()) {
                    const int until = job.reuse_steps[next_hit] - int(i+1);
                    if (until == 1) action = Predict::Middle::capture;
                    if (until == 0) {
                        action = Predict::Middle::reuse;
                        ++next_hit;
                    }
                }
                const bool staged = allow_staged && job.staged_qk(p.eval_sigmas[i]);
                staged_steps += staged;
                predict.run(positive.cond,int(i),positive.prefix,rows,positive.rope,x,v,action,cache,
                            dynamic ? &adaptive : nullptr, staged);
                predict.advance(int(n),x,v,p.sigmas[i],p.sigmas[i+1]);
                runtime.sync();
                if (sample_count) times.push_back(elapsed_ms(tick));
                if (sample_count) runtime.ts_dump("Euler step",times.back());
                try {
                    ObserveJob::report(Phase::sampling,i+1,total);
                } catch (const Cancelled&) {
                    release_cache();
                    throw;
                }
            }
            uploads = runtime.image_h2d_bytes_-before;
            check(!uploads, "unexpected Euler loop uploads");
            runtime.d2h(z.data(),x,bytes);
            runtime.sync();
            release_cache();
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

template<typename T>
std::string array(const std::vector<T>& values) {
    std::ostringstream stream;
    stream << '[' << std::setprecision(10);
    for (size_t i = 0; i < values.size(); ++i) stream << (i?",":"") << values[i];
    return stream.str()+"]";
}

std::string describe(const Request& r, const Tokens& ids, const Tokens& negative, const Latent& draw) {
    const auto& o = r.sampling;
    constexpr std::array channels{"alpha","red","green","blue"};
    auto path = [&](const fs::path& p) {
        if (p.empty()) return std::string("null");
        return json_escape(input_path(r,p));
    };
    std::ostringstream s;
    s << std::setprecision(10) << std::boolalpha
      << "\"model\":" << json_escape(r.model) << ",\"name\":" << json_escape(r.name) << ",\"prompt\":" << json_escape(r.prompt)
      << ",\"seed\":" << r.seed << ",\"negative\":" << json_escape(r.negative)
      << ",\"encoder_mode\":" << json_escape(r.encoder_mode)
      << ",\"width\":" << o.width << ",\"height\":" << o.height
      << ",\"scheduler\":" << json_escape(o.scheduler) << ",\"sampler\":" << json_escape(o.sampler)
      << ",\"steps\":" << (o.scheduler == "custom" ? o.sigmas.size()-1 : o.steps)
      << ",\"mu\":" << o.mu << ",\"std\":" << o.std << ",\"alpha\":" << o.alpha
      << ",\"cfg\":" << r.cfg << ",\"denoise\":" << o.denoise << ",\"eta\":" << o.eta
      << ",\"step_rng\":" << json_escape(o.sampler.starts_with("dpmpp_") && o.sampler.find("sde")!=std::string::npos
                ? (o.sampler.ends_with("_gpu") ? "brownian_philox_b70" : "brownian_mt19937") : "philox_b70")
      << ",\"s_noise\":" << o.s_noise << ",\"init\":" << path(r.init)
      << ",\"mask\":" << path(r.mask) << ",\"noise_mask\":" << path(r.noise_mask)
      << ",\"mask_channel\":" << json_escape(channels.at(size_t(r.channel)))
      << ",\"snapback\":" << r.use_snapback << ",\"change_threshold\":" << r.snap.change_threshold
      << ",\"blur\":" << r.snap.blur << ",\"feather\":" << r.snap.feather
      << ",\"shade_match\":" << r.snap.shade_match << ",\"reference\":[";
    for (size_t i = 0; i < r.reference.size(); ++i) s << (i?",":"") << path(r.reference[i]);
    s << "],\"token_ids\":" << array(ids)
      << ",\"negative_token_ids\":" << (negative.empty()?"null":array(negative))
      << ",\"noise_sha256\":" << json_escape(hash_bytes(draw.data(),draw.size()*4))
      << ",\"sigmas\":" << array(r.schedule.sigmas) << ",\"eval_sigmas\":" << array(r.schedule.eval_sigmas);
    if (!r.reuse_steps.empty()) s << ",\"reuse_steps\":" << array(r.reuse_steps);
    if (r.cache_threshold) s << ",\"cache_threshold\":" << r.cache_threshold;
    if (!r.mode.empty()) s << ",\"render_mode\":" << json_escape(r.mode);
    if (!r.magic_lora.empty())
        s << ",\"original_prompt\":" << json_escape(r.original_prompt)
          << ",\"magic_seed\":" << r.magic.seed;
    return s.str();
}

void write(const fs::path& path, const std::string& data) {
    std::ofstream out(path);
    out << data << '\n';
    out.close();
    check(bool(out),"failed to write report");
}

std::string rgb_hash(const Image& image) {
    std::vector<uint8_t> rgb(image.rgb.size());
    std::transform(image.rgb.begin(),image.rgb.end(),rgb.begin(),[](float x){ return uint8_t(255.f*x); });
    return hash_bytes(rgb.data(),rgb.size());
}
} // namespace


// Owned by the inference thread. Destroy the Level Zero runtime before
// unmapping sources. No cached object points into a request directory.
struct ImageState {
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

    void fill_conditioning() {
        if (!gpu.conditioning.empty()) return;
        // Already included in the full DiT admission estimate. Store the
        // original ConvRot projections and use the same conversion kernel.
        for (const auto& [key,t] : dit.tensors()) {
            if (t.dtype=="U8") continue;
            if (key.starts_with("llm_cond_") || key.starts_with("ref_latent_proj.") ||
                key.starts_with("t_embedding.") || key.starts_with("adaln_proj.") ||
                key.find(".adaln_modulation.")!=std::string::npos ||
                key=="embed_image_indicator.weight" || key=="reference_latent_indicator.weight")
                gpu.conditioning.emplace(t.data,gpu.upload(dit,t));
        }
        gpu.l0_.sync();
    }

    void fill_encoder(uint64_t budget) {
        // The embedding table is indexed on the host. Only selected rows
        // travel to the device. Never apply the Magic adapter here.
        for (const auto& [name,t] : encoder.tensors()) {
            if (!name.starts_with("model.layers.") ||
                (!name.ends_with(".weight") && !name.ends_with(".weight_scale"))) continue;
            if (encoder_cache.contains(name) || t.nbytes > budget-encoder_bytes) continue;
            encoder_cache.emplace(name,gpu.upload(encoder,t));
            encoder_bytes += t.nbytes;
        }
        gpu.l0_.sync();
    }

    void configure(const Workspace& ws, const std::string& kernels, int next) {
        auto& rt = gpu.l0_;
        if (mode != next && weights) {
            weights->release(gpu,dit);
            weights.reset();
        }
        if (decoder && ws.vae_pixels < decoder->workspace()) decoder->resize(ws.vae_pixels);
        if (mode != next || rows != ws.rows) {
            if (gpu.activation_codes) {
                rt.free_device(gpu.activation_codes,size_t(rows)*(mode==2 ? ffn : hidden));
                rt.free_device(gpu.activation_scales,size_t(rows)*sizeof(float));
                gpu.activation_codes = gpu.activation_scales = nullptr;
            }
        }
        if (rows != ws.rows) {
            for (auto* ctx : {&positive,&negative}) {
                rt.free_device(ctx->rope,size_t(rows)*1024);
                ctx->rope = nullptr;
                ctx->previous_positions.clear();
            }
            rt.free_device(gpu.a,2ULL*rows*hidden);
            rt.free_device(gpu.h,2ULL*rows*hidden);
            rt.free_device(gpu.qkv,6ULL*rows*hidden);
            gpu.a = static_cast<uint16_t*>(rt.alloc_device(2ULL*ws.rows*hidden));
            gpu.h = static_cast<uint16_t*>(rt.alloc_device(2ULL*ws.rows*hidden));
            gpu.qkv = static_cast<uint16_t*>(rt.alloc_device(6ULL*ws.rows*hidden));
            rows = ws.rows;
        }
        if (pixels != ws.pixels) {
            rt.free_device(solver.x,pixels*2);
            rt.free_device(solver.v,pixels*2);
            solver.x = rt.alloc_device(ws.pixels*2);
            solver.v = rt.alloc_device(ws.pixels*2);
            pixels = ws.pixels;
        }
        if (decoder && ws.vae_pixels > decoder->workspace()) decoder->resize(ws.vae_pixels);
        if (mode == next) return;
        mode = next;
        gpu.qkv_quant = gpu.qkv_prefill = gpu.gu_w8 = gpu.down_quant = nullptr;
        gpu.norm_quant = gpu.speed_attention = nullptr;
        gpu.rotate_pack_qk = gpu.pack_qk = gpu.attention_i8 = nullptr;
        gpu.v_peaks = gpu.v_scales = gpu.pack_v = gpu.attention_qkv = nullptr;
        if (mode == 1) return;
        if (!tiers) tiers = rt.load_module(kernels,"qwen4_i8_tiers");
        gpu.qkv_quant = rt.get_kernel(gpu.image,"id46_qkv_quant");
        gpu.qkv_prefill = rt.get_kernel(tiers,"qwen4_i8_row_w8a8_prefill");
        if (mode == 2) {
            gpu.gu_w8 = rt.get_kernel(gpu.image,"id46_gu_w8");
            gpu.down_quant = rt.get_kernel(gpu.image,"id46_down_quant");
            if (gpu.norm_bridge && !std::getenv("XE_IMAGEGEN_NO_QUANT_FUSION"))
                gpu.norm_quant = rt.get_kernel(gpu.image,"id46_norm_quant");
            if (gpu.shared_attention && !std::getenv("XE_IMAGEGEN_NO_FAST_ATTN"))
                gpu.speed_attention = rt.get_kernel(gpu.image,"id46_attention_speed");
            if (gpu.speed_attention && !std::getenv("XE_IMAGEGEN_NO_I8_ATTN")) {
                if (gpu.block_rope && !std::getenv("XE_IMAGEGEN_NO_ROPE_PACK"))
                    gpu.rotate_pack_qk = rt.get_kernel(gpu.image,"id46_rotate_pack_qk");
                else
                    gpu.pack_qk = rt.get_kernel(gpu.image,"id46_pack_qk");
                gpu.attention_i8 = rt.get_kernel(gpu.image,"id46_attention_i8");
                if (const char* v = std::getenv("XE_IMAGEGEN_I8_V"); v && std::string_view(v) == "1") {
                    gpu.v_peaks = rt.get_kernel(gpu.image,"id46_v_peaks");
                    gpu.v_scales = rt.get_kernel(gpu.image,"id46_v_scales");
                    gpu.pack_v = rt.get_kernel(gpu.image,"id46_pack_v");
                    gpu.attention_qkv = rt.get_kernel(gpu.image,"id46_attention_qkv");
                }
            }
        }
    }

    void load(PackedCache* cache) {
        if (!weights) weights.emplace(gpu,dit,nullptr,cache);
        if (gpu.qkv_prefill && !gpu.activation_codes) {
            constexpr uint64_t saved = uint64_t(layers)*3*hidden*(hidden-sizeof(float));
            const size_t stride = mode==2 ? ffn : hidden;
            check(uint64_t(rows)*(stride+sizeof(float)) <= saved,"INT8 scratch exceeds budget");
            gpu.activation_codes = gpu.l0_.alloc_device(size_t(rows)*stride);
            gpu.activation_scales = gpu.l0_.alloc_device(size_t(rows)*sizeof(float));
        }
    }
};

Residency ImageCache::info() const {
    if (flux) return {flux->rt.alloc_device_bytes_.load(),0,flux->encoder_bytes,flux->speed?2ULL:1ULL,1};
    if (!state) return {};
    return {state->gpu.l0_.alloc_device_bytes_.load(),0,state->encoder_bytes,state->weights ? uint64_t(state->mode) : 0};
}

void ImageCache::make_room(uint64_t bytes) {
    flux.reset();
    if (!state) return;
    if (state->mode != 2) { state.reset(); return; }
    const auto room = available(joint_limit,bytes);
    if (info().image > room) state->trim_encoder(available(room,info().image-state->encoder_bytes));
    if (info().image > room) state.reset();
}

static int generate_flux(const fs::path &manifest, const std::string &kernels, const fs::path &output,
                         std::vector<Request> &jobs, bool preview, bool quiet, ImageCache *persistent,
                         const std::function<uint64_t(uint64_t)> &retain_magic, size_t sample_count, bool preload) {
    auto begin = Clock::now();
    const auto base = fs::canonical(manifest).parent_path();
    const auto path = base / "flux3-int8.json";
    check(fs::canonical(path).parent_path() == base, "FLUX.3 manifest outside model directory");
    const auto contents = read_input(path);
    auto doc = JsonParser::parse_document(contents, true);
    check(doc.at("model_type").as_str() == "flux-3-image-klein", "expected a FLUX.3 Klein manifest");
    auto versions = [&] {
        std::vector<std::string> key{hash_bytes(contents.data(), contents.size()), file_version(path)};
        for (auto role : {"encoder", "dit", "vae"})
            key.push_back(file_version(base / doc.at("components").at(role).arr.at(0).at("path").as_str()));
        for (auto name : {"vocab.json", "tokenizer_config.json", "merges.txt"})
            key.push_back(file_version(base / "tokenizer" / name));
        return key;
    };
    auto key = versions();
    auto tokenizer = prompt_tokenizer(base / "tokenizer");
    std::vector<Tokens> inputs;
    bool speed = jobs.front().mode == "speed";
    for (auto &job : jobs) {
        if (preload) break;
        Workspace{}.include(job);
        auto ids = tokenizer.tokenize(job.prompt);
        check(std::find(ids.begin(), ids.end(), 151643) == ids.end(), "unexpected padding token");
        ids.resize((ids.size() + 79) / 80 * 80, 151643);
        check(ids.size() <= FluxState::max_text, "prompt too long after FLUX.3 padding");
        if (speed && !job.explicit_encoder) job.encoder_mode = "xmx";
        if (preview && !quiet)
            std::cout << '{'
                      << describe(job, ids, {}, noise(job.seed, job.sampling.width * job.sampling.height / 2))
                      << "}\n";
        inputs.emplace_back(std::move(ids));
    }
    if (preview) return 0;
    ImageCache single;
    auto &store = persistent ? *persistent : single;
    auto &owner = store.flux;
    const bool switched = store.state || (owner && owner->speed != speed);
    const bool reused = owner && owner->identity == key && owner->speed == speed;
    if (!reused) {
        auto inventory = plan(path);
        check(inventory.at(speed ? "speed_fits" : "fits").as_bool(), "FLUX.3 exceeds the manifest profile");
        check(inventory.at("model_type").as_str() == "flux-3-image-klein" &&
                  inventory.at("manifest_sha256").as_str() == key.front(),
              "invalid FLUX.3 manifest");
    }
    if (!sample_count && !preload) check(fs::create_directories(output), "cannot create run directory");
    const auto preflight = elapsed_ms(begin);
    ObserveJob::report(Phase::loading);
    if (retain_magic) check(!retain_magic(0), "release Magic Prompt before FLUX.3");
    if (!reused) {
        store.state.reset();
        owner.reset();
        owner = std::make_shared<FluxState>(base, doc, kernels, key, speed);
    }
    if (preload) {
        check(versions() == key, "model files changed during preload");
        return 0;
    }
    auto &s = *owner;
    auto load = elapsed_ms(begin) - preflight;
    std::ostringstream report;
    report << std::boolalpha << "{\"model\":\"flux3\",\"preflight_ms\":" << preflight
           << ",\"magic_resident_bytes\":0,\"image_weights_reused\":" << reused
           << ",\"mode_switched\":" << switched << ",\"encoder_weights_reused\":" << reused
           << ",\"encoder_resident\":true,\"results\":[";
    for (size_t j = 0; j < jobs.size(); j++) {
        const auto start = Clock::now();
        auto &job = jobs[j];
        const auto &o = job.sampling;
        auto &ids = inputs[j];
        if (j || reused) s.rt.image_peak_bytes_ = s.rt.alloc_device_bytes_.load();
        auto up = (j || reused) ? s.rt.image_h2d_bytes_ : 0;
        ObserveJob::report(Phase::encoding);
        EncodedImages images;
        const auto hits = s.vae_input.hits;
        images.prepare(job, *s.decoder, s.vae, Format{}, s.vae_input);
        const bool hit = s.prepare(ids, job, images.refs);
        const auto enc = elapsed_ms(start);
        auto draw = noise(job.seed, s.rows * 128);
        auto z = pack_comfy(draw, s.rows);
        const auto &plan = job.schedule;
        const float initial = plan.sigmas.front();
        Latent preserved, masked;
        if (!images.mask.empty()) {
            preserved = z;
            masked.resize(z.size());
        }
        for (size_t k = 0; k < z.size(); ++k)
            z[k] = initial * z[k] + (images.init.empty() ? 0.f : (1 - initial) * images.init[k]);
        auto sampling = Clock::now();
        s.blocks = s.int8_attention_blocks = s.fused_norm_blocks = 0;
        auto count = sample_count ? sample_count : plan.eval_sigmas.size();
        ObserveJob::report(Phase::sampling, 0, count);
        s.timesteps(plan);
        FluxState::ReferenceCache refs(s.rt);
        if (job.uses_reference_cache() && count > 2)
            refs.prepare(s.rows, s.nr, s.nt, plan.eval_sigmas.size(), s.cache_limit, job.reference.size());
        std::vector<double> times;
        if (plan.sampler == "euler" && masked.empty()) {
            s.run_euler(plan, z, count, times, refs, sample_count != 0);
        } else {
            integrate(plan, z, job.seed, [&](size_t i, std::span<const float> in, std::span<float> out) {
                if (masked.empty()) {
                    s.host_step(i, in, out);
                } else {
                    const float sigma = plan.eval_sigmas[i];
                    for (size_t k = 0; k < in.size(); ++k) {
                        const float m = images.mask[k/128];
                        masked[k] = m*in[k] + (1-m)*(sigma*preserved[k]+(1-sigma)*images.init[k]);
                    }
                    s.host_step(i, masked, out);
                    for (size_t k = 0; k < in.size(); ++k) {
                        const float m = images.mask[k/128];
                        const float clean = m*(masked[k]+sigma*out[k]) + (1-m)*images.init[k];
                        out[k] = (clean-in[k])/sigma;
                    }
                }
                ObserveJob::report(Phase::sampling, i + 1, count);
            });
        }
        refs.release();
        if (sample_count) {
            std::cout << '{' << describe(job, ids, {}, draw)
                      << ",\"reference_cache_hits\":" << refs.hits << ",\"reference_cache_bytes\":" << refs.bytes()
                      << ",\"residual_cache_hits\":" << refs.residual_hits << ",\"residual_predictions\":" << refs.predictions
                      << ",\"int8_attention_blocks\":" << s.int8_attention_blocks << ",\"fused_norm_blocks\":" << s.fused_norm_blocks
                      << ",\"benchmark\":\"sampling\",\"samples_ms\":" << array(times)
                      << ",\"denoise_ms\":" << elapsed_ms(sampling)
                      << ",\"latent_sha256\":\"" << hash_bytes(z.data(), z.size() * sizeof(float)) << "\"}\n";
            return 0;
        }
        const auto denoise = elapsed_ms(sampling);
        ObserveJob::report(Phase::decoding);
        auto decode = Clock::now();
        std::array<float, 128> scale{}, shift{};
        scale.fill(1);
        auto pixels =
            s.decoder->decode(unpack_vae(z, s.vae, scale, shift, o.width, o.height), o.width, o.height, true);
        auto image = decoder_image(pixels, o.height, o.width);
        auto decode_ms = elapsed_ms(decode);
        ObserveJob::report(Phase::saving);
        const auto stem = std::to_string(j) + "-" + job.name;
        if (job.use_snapback) {
            Mask mask;
            if (job.save_raw) save_png(output/(stem+"-raw.png"),image);
            if (!job.mask.empty()) mask = image_mask(load_image(job.mask),job.channel);
            image = snapback(image,images.first,job.snap,job.mask.empty() ? nullptr : &mask);
        }
        save_png(output / (stem + ".png"), image);
        std::ostringstream row;
        row << '{' << describe(job, ids, {}, draw) << std::boolalpha
            << ",\"png\":" << json_escape(stem + ".png")
            << ",\"through_png_s\":" << (elapsed_ms(start) + (j ? 0 : load)) / 1000
            << ",\"rgb_sha256\":" << json_escape(rgb_hash(image)) << ",\"conditioning_reused\":" << hit
            << ",\"dit_load_ms\":" << (j ? 0 : load) << ",\"encoder_ms\":" << enc
            << ",\"denoise_ms\":" << denoise << ",\"decode_ms\":" << decode_ms
            << ",\"h2d_bytes\":" << s.rt.image_h2d_bytes_ - up
            << ",\"encoder_cached_bytes\":" << s.encoder_bytes
            << ",\"reference_cache_hits\":" << refs.hits << ",\"reference_cache_bytes\":" << refs.bytes()
            << ",\"residual_cache_hits\":" << refs.residual_hits << ",\"residual_predictions\":" << refs.predictions
            << ",\"int8_attention_blocks\":" << s.int8_attention_blocks << ",\"fused_norm_blocks\":" << s.fused_norm_blocks
            << ",\"reference_rows\":" << s.nr << ",\"references_scaled\":" << job.resize_references
            << ",\"vae_cache_hits\":" << s.vae_input.hits-hits
            << ",\"encoder_evicted_bytes\":0,\"vae_tiles\":" << VaeTiles(o.width,o.height,true).count()
            << ",\"vae_workspace_pixels\":" << VaeTiles::full_pixels
            << ",\"peak_device_bytes\":" << s.rt.image_peak_bytes_ << ",\"transformer_blocks\":" << s.blocks
            << ",\"denoiser_calls\":" << count << '}';
        write(output / (stem + ".json"), row.str());
        if (!quiet) std::cout << row.str() << std::endl;
        report << (j ? "," : "") << row.str();
    }
    check(versions() == key, "model files changed during rendering");
    report << "],\"complete\":true,\"session_s\":" << elapsed_ms(begin) / 1000 << '}';
    write(output / "report.json", report.str());
    return 0;
}

int generate(const fs::path& manifest, const std::string& kernels, const fs::path& output,
             std::vector<Request> jobs, const std::string& jobs_hash, bool preview,
             const std::function<uint64_t(uint64_t)>& retain_magic, bool quiet, ImageCache* persistent, bool preload, size_t sample_count) {
    const auto begin = Clock::now();
    check(!jobs.empty(), "missing image jobs");
    if (sample_count) {
        const auto& job = jobs.front();
        check(jobs.size()==1 && !persistent && !preload && !preview && job.magic_lora.empty() &&
              (job.model=="flux3" || job.reference.empty()) && job.init.empty() && job.noise_mask.empty() &&
              job.schedule.sampler=="euler" && !job.needs_negative(),
              "bench-sampling requires one text-to-image Euler job at CFG 1");
        check(sample_count<=job.schedule.eval_sigmas.size(),"sampling count exceeds the schedule");
    }
    const auto& mode = jobs.front().mode;
    const bool speed = mode == "speed";
    for (const auto& job : jobs) {
        if (!job.reuse_steps.empty())
            check(speed && !persistent && !preload, "reuse_steps requires a standalone Speed job");
        if (job.cache_threshold)
            check(speed && !preload, "adaptive caching requires Speed mode");
    }
    bool qkv_int8 = speed;
    // Explicit mode wins over the older QKV-only experiment.
    if (!preview) {
        if (!preload && !sample_count) check_output(output);
        if (const auto* legacy = std::getenv("XE_IMAGEGEN_QKV_INT8"); legacy && mode.empty()) {
            check(std::string_view(legacy) == "0" || std::string_view(legacy) == "1",
                  "XE_IMAGEGEN_QKV_INT8 must be 0 or 1");
            qkv_int8 = *legacy == '1';
        }
    }
    for(const auto& job:jobs) check(job.model==jobs.front().model,"all jobs must use one image model");
    if(jobs.front().model=="flux3")
        return generate_flux(manifest,kernels,output,jobs,preview,quiet,persistent,retain_magic,sample_count,preload);
    const bool from_flux = persistent && persistent->flux;
    const char* cache_dir = speed ? std::getenv("XE_IMAGEGEN_PACKED_CACHE") : nullptr;
    check(!cache_dir || *cache_dir, "expected a private packed cache directory");
    const auto base = fs::canonical(manifest).parent_path();
    const auto manifest_text = read_input(manifest);
    const auto doc = JsonParser::parse_document(manifest_text,true);
    check(doc.at("model_type").as_str()=="ideogram-4.6-dev","select --model flux3 for FLUX.3");
    const Format format(base/"tokenizer");
    Workspace ws;
    std::vector<Workspace> individual(jobs.size());
    for (size_t i=0; i<jobs.size(); ++i) {
        individual[i].include(jobs[i]);
        ws.merge(individual[i]);
    }
    const auto input_hashes = preview ? "{}" : image_digests(jobs);
    const auto tokenizer_start = Clock::now();
    auto tokenizer = prompt_tokenizer(base/"tokenizer");
    const double tokenizer_ms = elapsed_ms(tokenizer_start);
    auto tokens = [&](const std::string& prompt) {
        auto ids = tokenizer.tokenize(prompt);
        check(std::find(ids.begin(),ids.end(),151643) == ids.end(),"padding markers in raw templates are unsupported");
        return ids;
    };
    bool created = false;
    double rewrite_ms = 0;
    size_t max_tokens = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto& job = jobs[i];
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
        auto ids = tokens(job.prompt);
        // Long prompts amortize the split-BF16 encoder. Preserve explicit
        // encoder selection and the FP32 reduction order in Quality.
        if (speed && !job.explicit_encoder && ids.size() >= 128) job.encoder_mode = "xmx";
        auto negative = !job.needs_negative() ? Tokens{} : tokens(job.negative);
        max_tokens = std::max({max_tokens,ids.size(),negative.size()});
        check(max_tokens<=2048,"prompt too long");
        if (!job.reference.empty())
            check(ids.size()>3 && (negative.empty() || negative.size()>3),"reference conditioning requires a text prefix");
        if (preview && !quiet)
            std::cout << '{' << describe(job,ids,negative,noise(job.seed,
                IdeogramGeometry(job.sampling.width,job.sampling.height).latent_elements())) << "}\n";
    }
    if (preview) return 0;
    // Keep mappings alive across requests only while the manifest, checkpoint
    // identities and tokenizer are unchanged. Recheck before publishing.
    auto versions = [&] {
        std::vector<std::string> key{hash_bytes(manifest_text.data(),manifest_text.size()),file_version(manifest)};
        for (auto component : {"encoder","dit","vae"}) {
            const auto& parts = doc.at("components").at(component).arr;
            check(parts.size()==1,"expected one checkpoint per component");
            key.push_back(file_version(base/parts[0].at("path").as_str()));
        }
        for (auto name : {"vocab.json","tokenizer_config.json","merges.txt","ideogram46-format.f32"})
            key.push_back(file_version(base/"tokenizer"/name));
        return key;
    };
    ImageCache single;
    auto& owner = persistent ? persistent->state : single.state;
    auto key = versions();
    if (owner && owner->identity != key) owner.reset();
    const auto inventory = owner ? owner->inventory : plan(manifest);
    check(inventory.at("manifest_sha256").as_str() == key.front(),"manifest changed during preflight");
    check(inventory.at("precision").as_str() == "int8_convrot","requires INT8 ConvRot checkpoints");
    ws.admit(doc.at("profile"), inventory.at("bf16_expanded"),speed);
    if (!created && !preload && !sample_count) check(fs::create_directories(output),"cannot create run directory");
    const double preflight_ms = elapsed_ms(begin)-rewrite_ms;
    const auto device_start = Clock::now();
    ObserveJob::report(Phase::loading);
    uint64_t retained = 0;
    uint64_t cost = ws.expected;
    if (retain_magic) {
        uint64_t room = 0;
        if (speed && jobs.size()==1 && doc.at("profile").at("reserve_bytes").i64 >= (3LL<<30)) {
            // Only the two large encoder staging buffers scale with actual
            // token count. All other allocations retain the full margin.
            cost = ws.expected-uint64_t(2048-max_tokens)*53248*8;
            room = available(std::min<uint64_t>(joint_limit,doc.at("profile").at("device_bytes").i64),
                             cost+(512ULL<<20));
        }
        retained = retain_magic(room);
        check(retained<=room,"Magic Prompt exceeds joint budget");
    }
    const int next = speed ? 2 : qkv_int8 ? 3 : 1;
    const bool reused = owner && owner->weights && owner->mode==next;
    const bool switched = from_flux || (owner && owner->weights && owner->mode!=next);
    if (from_flux) persistent->flux.reset();
    if (!owner) {
        owner = std::make_shared<ImageState>(ws,kernels,key);
        owner->inventory = inventory;
    }
    auto& state = *owner;
    auto& gpu = state.gpu;
    auto& runtime = gpu.l0_;
    check(runtime.device_id_ == 0xe223,"requires a B70");
    const auto limit = std::min<uint64_t>(runtime.total_vram_bytes_,doc.at("profile").at("device_bytes").i64);
    // The biggest VAE frame and the longest attention sequence can occur
    // in different jobs. If the combined arena fails admission, resize those
    // two allocations between jobs. Keep all other maxima and the reserve.
    const bool resize_batch = jobs.size()>1 && ws.expected>limit;
    if (resize_batch) {
        cost = 0;
        for (const auto& job : individual) {
            ws.rows = job.rows;
            ws.vae_pixels = job.vae_pixels;
            ws.admit(doc.at("profile"), inventory.at("bf16_expanded"),speed);
            cost = std::max(cost,ws.expected);
        }
        ws.rows = individual.front().rows;
        ws.vae_pixels = individual.front().vae_pixels;
    }
    check((resize_batch ? cost : ws.expected) <= limit,"dynamic request exceeds device memory budget");
    // The full conditioning tower is optional. Stream it when a larger
    // workspace or the independent Magic Prompt context needs its space.
    const uint64_t cache_budget = (persistent || jobs.size()>1) && !std::getenv("XE_IMAGEGEN_STREAM_ENCODER")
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
        store.open_file((base/doc.at("components").at(name).arr.at(0).at("path").as_str()).string());
    };
    std::optional<PackedCache> cache;
    if (cache_dir && !weights) cache.emplace(cache_dir,doc.at("components").at("dit").arr.at(0).at("sha256").as_str());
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
        auto ids = preload ? Tokens{} : tokens(job.prompt);
        auto neg = job.needs_negative() ? tokens(job.negative) : Tokens{};
        const auto draw = preload ? Latent{} : noise(job.seed,IdeogramGeometry(o.width,o.height).latent_elements());
        const auto input_ms = elapsed_ms(start);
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
        const auto encode_start = Clock::now();
        ObserveJob::report(Phase::encoding);
        EncodedImages images;
        const auto old_hits = vae_input.hits;
        images.prepare(job,*decoder,vae,format,vae_input);
        const auto vae_ms = elapsed_ms(encode_start);
        const bool reuse = positive.prepare(gpu,ws,encoder,dit,ids,images.refs,job);
        if (job.evaluates_negative()) negative.prepare(gpu,ws,encoder,dit,neg,images.refs,job);
        else negative.clear(gpu);
        const auto load = Clock::now();
        if (!weights) ObserveJob::report(Phase::loading);
        state.load(cache ? &*cache : nullptr);
        const auto load_ms = elapsed_ms(load);
        const auto sample = Clock::now();
        uint64_t loop_uploads = 0;
        std::vector<double> times;
        auto z = solver.run(*weights,dit,job,images,positive,negative,draw,loop_uploads,sample_count,times);
        std::ostringstream cache_report;
        if (job.cache_threshold)
            cache_report << ",\"cache_probes\":" << array(solver.adaptive.probes)
                         << ",\"cache_scores\":" << array(solver.adaptive.scores)
                         << ",\"cache_reused\":" << array(solver.adaptive.reused);
        if (sample_count) {
            check(versions()==key,"model files changed during benchmark");
            check(times.size()==sample_count,"missing Euler measurements");
            std::cout << '{' << describe(job,ids,neg,draw) << cache_report.str()
                      << ",\"benchmark\":\"sampling\",\"samples_ms\":" << array(times)
                      << ",\"transformer_blocks\":" << solver.blocks_run << ",\"cache_hits\":" << solver.hits
                      << ",\"int8_attention\":" << std::boolalpha << solver.packed_qk()
                      << ",\"staged_qk_steps\":" << solver.staged_steps
                      << ",\"fused_rope_pack\":" << bool(gpu.rotate_pack_qk && solver.packed_qk())
                      << ",\"int8_value\":" << gpu.use_i8_v(gpu.rows)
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
        const auto post = Clock::now();
        if (job.use_snapback) {
            Mask mask;
            if (job.save_raw) save_png(output/(stem+"-raw.png"),image);
            if (!job.mask.empty()) mask = image_mask(load_image(job.mask),job.channel);
            image = snapback(image,images.first,job.snap,job.mask.empty() ? nullptr : &mask);
        }
        const auto post_ms = elapsed_ms(post);
        const auto png = Clock::now();
        ObserveJob::report(Phase::saving);
        save_png(output/(stem+".png"),image);
        const auto through_png_s = elapsed_ms(start)/1000;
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
            << ",\"denoiser_calls\":" << job.schedule.eval_sigmas.size()*(!job.evaluates_negative() ? 1 : 2)
            << ",\"transformer_blocks\":" << solver.blocks_run << ",\"cache_hits\":" << solver.hits
            << ",\"input_ms\":" << input_ms << ",\"image_encoder_ms\":" << vae_ms
            << ",\"encoder_ms\":" << positive.encoder_ms+(!job.evaluates_negative() ? 0 : negative.encoder_ms)
            << ",\"conditioning_ms\":" << positive.setup_ms+(!job.evaluates_negative() ? 0 : negative.setup_ms)
            << ",\"dit_load_ms\":" << load_ms << ",\"denoise_ms\":" << denoise_ms
            << ",\"decode_ms\":" << decode_ms << ",\"post_ms\":" << post_ms << ",\"png_ms\":" << png_ms
            << ",\"through_png_s\":" << through_png_s << ",\"in_loop_upload_bytes\":" << loop_uploads
            << ",\"packed_dit\":" << gpu.packed << ",\"shared_attention\":" << gpu.use_shared_attention(gpu.rows)
            << ",\"fused_ffn\":" << bool(gpu.gu_w8 || gpu.packed_swiglu) << ",\"fused_norm\":" << bool(gpu.norm_bridge) << ",\"block_rope\":" << gpu.block_rope
            << ",\"qkv_int8\":" << bool(gpu.qkv_prefill) << ",\"ffn_int8\":" << speed
            << ",\"silu_table\":" << bool(gpu.silu_values)
            << ",\"norm_quant\":" << bool(gpu.norm_quant)
            << ",\"int8_attention\":" << solver.packed_qk()
            << ",\"staged_qk_steps\":" << solver.staged_steps
            << ",\"fused_rope_pack\":" << bool(gpu.rotate_pack_qk && solver.packed_qk())
            << ",\"int8_value\":" << gpu.use_i8_v(gpu.rows)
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
