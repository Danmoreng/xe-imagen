// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/render_timing.hpp"
#include "imagegen/generation.hpp"
#include "imagegen/compute.hpp"
#include "imagegen/decoder.hpp"
#include "imagegen/edit.hpp"
#include "imagegen/plan.hpp"
#include "imagegen/progress.hpp"
#include "imagegen/prompt.hpp"
#include "imagegen/vae_tiles.hpp"
#include "imagegen/rendering.hpp"
#include <iostream>
#include <optional>
#include "state.hpp"

namespace xe2::imagegen {
namespace fs = std::filesystem;
namespace {
void inspect_inputs(Request& job) {
    auto& o = job.sampling;
    size_t rows = 0;
    auto inspect = [&](const fs::path& path, bool init) {
        const auto image = load_image(path);
        const int w = image.width/16*16, h = image.height/16*16;
        if (job.auto_size && (init || (!rows && job.init.empty()))) {
            o.width = w;
            o.height = h;
        }
        if (!init) {
            rows += Flux2VaeGeometry(w,h).image_rows();
        }
    };
    if (!job.init.empty()) inspect(job.init,true);
    for (const auto& path : job.reference) inspect(path,false);
    if (!job.noise_mask.empty()) (void)load_image(job.noise_mask);
    if (!job.mask.empty()) (void)load_image(job.mask);
    (void)Flux2VaeGeometry(o.width,o.height);
    check(o.width <= Flux3::profile.max_side && o.height <= Flux3::profile.max_side,
          "FLUX.3 output exceeds 4096 per side");
    job.resize_references = rows > 40960;
}
} // namespace

int Flux3::render(Generation& request) {
    auto& [manifest,kernels,output,jobs,jobs_hash,retain_magic,store,persistent,
           preview,quiet,preload,sample_count,begin] = request;
    const auto base = fs::canonical(manifest).parent_path();
    const auto path = base / profile.manifest;
    check(fs::canonical(path).parent_path() == base, "FLUX.3 manifest outside model directory");
    const auto contents = read_input(path);
    auto doc = JsonParser::parse_document(contents, true);
    check(doc.at("model_type").as_str() == profile.type, "expected a FLUX.3 Klein manifest");
    auto versions = [&] {
        return checkpoint_identity(path, contents, doc, {"vocab.json","tokenizer_config.json","merges.txt"});
    };
    auto key = versions();
    RenderTiming timing(jobs.size());
    auto tokenizer = prompt_tokenizer(base / "tokenizer");
    std::vector<Tokens> inputs;
    bool speed = jobs.front().mode == "speed";
    for (auto &job : jobs) {
        if (preload) break;
        const auto prep = Clock::now();
        inspect_inputs(job);
        const auto tokenize = Clock::now();
        auto ids = tokenizer.tokenize(job.prompt);
        check(std::find(ids.begin(), ids.end(), 151643) == ids.end(), "unexpected padding token");
        ids.resize((ids.size() + 79) / 80 * 80, 151643);
        check(ids.size() <= FluxState::max_text, "prompt too long after FLUX.3 padding");
        timing.prepare(inputs.size(), prep, tokenize);
        if (speed && !job.explicit_encoder) job.encoder_mode = "xmx";
        if (preview && !quiet)
            std::cout << '{'
                      << describe(job, ids, {}, noise(job.seed, job.sampling.width * job.sampling.height / 2))
                      << "}\n";
        inputs.emplace_back(std::move(ids));
    }
    if (preview) return 0;
    int pixels = 256 * 256;
    size_t tokens = 0;
    for (const auto& job : jobs) {
        const auto& o = job.sampling;
        // An input VAE tile can be larger than the requested output.
        if (!job.init.empty() || !job.reference.empty()) pixels = VaeTiles::full_pixels;
        else pixels = std::max(pixels, VaeTiles(o.width, o.height, true).capacity);
    }
    for (const auto& ids : inputs) tokens = std::max(tokens, ids.size());
    JsonVal inventory;
    auto* owner = store.get<FluxState>();
    const bool switched = owner ? owner->speed != speed : store.info().mode != 0;
    const bool reused = owner && owner->identity == key && owner->speed == speed;
    if (!reused) {
        inventory = plan(path);
        check(inventory.at("model_type").as_str() == profile.type &&
                  inventory.at("manifest_sha256").as_str() == key.front(),
              "invalid FLUX.3 manifest");
    }
    if (!sample_count && !preload) check(fs::create_directories(output), "cannot create run directory");
    const auto preflight = elapsed_ms(begin);
    ObserveJob::report(Phase::loading);
    if (retain_magic) check(!retain_magic(0), "release Magic Prompt before FLUX.3");
    if (!reused) {
        owner = store.replace<FluxState>(base, doc, kernels, key, speed, inventory, pixels, tokens);
    } else {
        owner->configure(pixels, tokens);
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
    timing.begin(begin);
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
        images.prepare(job, *s.decoder, s.vae, LatentFormat{}, s.vae_input, ReferenceLayout::individual);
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
        s.tile_skip = job.tile_skip;
        s.tile_skip_blocks = 0;
        s.blocks = s.int8_attention_blocks = s.fused_norm_blocks = 0;
        auto count = sample_count ? sample_count : plan.eval_sigmas.size();
        ObserveJob::report(Phase::sampling, 0, count);
        s.timesteps(plan);
        FluxState::ReferenceCache refs(s.rt);
        if (uses_reference_cache(job) && count > 2)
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
        const ExecutionProfile execution{speed ? "speed" : "quality", speed ? count : 0,
            size_t(refs.predictions) * 26, size_t(refs.hits) * 5 + size_t(refs.residual_hits) * 26};
        const auto details = execution.fields({{speed, "w8a8"}, {s.int8_attention_blocks > 0, "int8_qk"},
            {s.tile_skip_blocks > 0, "tile_skip"}, {refs.hits > 0, "reference_cache"},
            {refs.residual_hits > refs.predictions, "residual_reuse"},
            {refs.predictions > 0, "residual_prediction"}});
        if (sample_count) {
            std::cout << '{' << describe(job, ids, {}, draw) << details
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
        const auto decoded = Clock::now();
        ObserveJob::report(Phase::saving);
        const auto stem = std::to_string(j) + "-" + job.name;
        postprocess_image(job, images.first, image, output, stem);
        const auto png = Clock::now();
        save_png(output / (stem + ".png"), image, job.png_compression);
        const auto end = Clock::now();
        std::ostringstream row;
        row << '{' << describe(job, ids, {}, draw) << details << std::boolalpha
            << ",\"png\":" << json_escape(stem + ".png");
        timing.write(row, j, start, decoded, png, end, j ? 0 : load, enc, job.png_compression);
        row << ",\"rgb_sha256\":" << json_escape(rgb_hash(image)) << ",\"conditioning_reused\":" << hit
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
            << ",\"vae_workspace_pixels\":" << s.decoder->workspace()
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

} // namespace xe2::imagegen
