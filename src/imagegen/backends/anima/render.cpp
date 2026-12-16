// SPDX-License-Identifier: Apache-2.0
#include "imagegen/render_timing.hpp"
#include "network.hpp"
#include "imagegen/generation.hpp"
#include "imagegen/plan.hpp"
#include "imagegen/progress.hpp"
#include <iostream>

namespace xe2::imagegen {
namespace fs = std::filesystem;
int Anima::render(Generation& request) {
    auto& [manifest, kernels, output, jobs, jobs_hash, retain_magic, store, persistent, preview, quiet, preload,
           sample_count, begin] = request;
    const auto base = fs::canonical(manifest).parent_path();
    const auto path = base / profile.manifest;
    check(fs::canonical(path).parent_path() == base, "Anima manifest outside model directory");
    const auto contents = read_input(path);
    auto doc = JsonParser::parse_document(contents, true);
    check(doc.at("model_type").as_str() == profile.type, "Expected an Anima Turbo manifest");
    const auto dir = base / "tokenizer";
    const auto t5 = dir / profile.extra_tokenizer;
    RenderTiming timing(jobs.size());
    auto tokenizer = prompt_tokenizer(dir);
    auto versions = [&] {
        return checkpoint_identity(path, contents, doc,
                                   {"vocab.json", "tokenizer_config.json", "merges.txt", profile.extra_tokenizer});
    };
    std::vector<anima::Conditioning> tokens;
    auto describe_prompt = [](const Request& job, const anima::Conditioning& ids, const Latent& draw) {
        return describe(job, ids.qwen, {}, draw) + ",\"encoder_activations\":\"fp32\"" +
               ",\"t5_token_ids\":" + array(ids.t5) +
               ",\"t5_weights\":" + array(ids.weights);
    };
    for (auto& job : jobs) {
        if (preload)
            break;
        job.encoder_mode = "tiled";
        const auto tokenize = Clock::now();
        tokens.push_back(anima::tokenize(tokenizer, t5, job.prompt));
        timing.prepare(tokens.size()-1, tokenize, tokenize);
        if (preview && !quiet)
            std::cout << '{'
                      << describe_prompt(job, tokens.back(),
                                         noise(job.seed, job.sampling.width * job.sampling.height / 4))
                      << "}\n";
    }
    if (preview)
        return 0;
    auto key = versions();
    const bool speed = jobs.front().mode == "speed";
    auto* net = store.get<anima::Network>();
    const bool reused = net && net->identity == key;
    const bool switched = net ? net->speed != speed : store.info().mode != 0;
    size_t pixels = 0;
    for (const auto& job : jobs)
        pixels = std::max(pixels, size_t(job.sampling.width) * job.sampling.height);
    JsonVal inventory;
    if (!reused) {
        inventory = plan(path);
        check(inventory.at("manifest_sha256").as_str() == key.front(),
              "Invalid Anima checkpoint or memory profile");
    }
    if (!sample_count && !preload)
        check(fs::create_directories(output), "Cannot create run directory");
    const double preflight = elapsed_ms(begin);
    ObserveJob::report(Phase::loading);
    if (retain_magic)
        check(!retain_magic(0), "Release Magic Prompt before Anima");
    // A warm Quality -> Speed switch uploads the row-major source matrices.
    const auto initial_uploads = reused ? net->rt.image_h2d_bytes_ : 0;
    if (!reused)
        net = store.replace<anima::Network>(base, doc, kernels, key, speed, inventory, pixels);
    else
        net->configure(pixels, speed);
    check(versions() == key, "Anima files changed during loading");
    if (preload)
        return 0;
    const double load = elapsed_ms(begin) - preflight;
    auto& rt = net->rt;
    std::ostringstream report;
    report << std::boolalpha << "{\"model\":\"anima\",\"uniform_gemm\":" << net->uniform
           << ",\"preflight_ms\":" << preflight
           << ",\"manifest_sha256\":" << json_escape(key.front()) << ",\"jobs_sha256\":" << json_escape(jobs_hash)
           << ",\"magic_resident_bytes\":0,\"image_weights_reused\":" << reused << ",\"mode_switched\":" << switched
           << ",\"encoder_weights_reused\":" << reused << ",\"encoder_resident\":true,\"results\":[";
    timing.begin(begin);
    for (size_t j = 0; j < jobs.size(); ++j) {
        auto start = Clock::now();
        auto& job = jobs[j];
        const int w = job.sampling.width, h = job.sampling.height;
        if (j || reused)
            rt.image_peak_bytes_ = rt.alloc_device_bytes_.load();
        auto up = j ? rt.image_h2d_bytes_ : initial_uploads;
        ObserveJob::report(Phase::encoding);
        bool hit = net->encode(tokens[j]);
        const auto enc = elapsed_ms(start);
        auto draw = noise(job.seed, w * h / 4);
        auto z = draw;
        auto schedule = job.schedule;
        for (auto& v : z)
            v *= schedule.sigmas.front();
        const auto count = sample_count ? sample_count : schedule.eval_sigmas.size();
        net->positions((w / 16) * (h / 16), 128, 10000.f * std::pow(4.f, 42.f / 40.f), w / 16);
        // Use the two preceding evaluations to predict one residual at
        // the final Euler evaluation. Never shorten a custom schedule or
        // move the prediction earlier for a partial sampling benchmark.
        const auto evaluations = schedule.eval_sigmas.size();
        const bool simple = speed && job.sampling.scheduler == "simple" &&
                            job.sampling.sampler == "euler" && net->blocks == 28;
        const bool original = simple && evaluations >= 8 && evaluations <= 12;
        const bool predict = original && job.block_skip;
        using Policy = Request::AnimaInt8;
        const bool extended = simple && (evaluations == 6 || evaluations == 16);
        const bool allow_int8 = speed && job.anima_int8 != Policy::off &&
            (original || job.anima_int8 == Policy::trial || (extended && job.anima_int8 == Policy::validated));
        net->mod_cache = job.mod_cache;
        net->modulation_hits = 0;
        int predicted = 0, int8_steps = 0;
        auto sampling = Clock::now();
        std::vector<double> times;
        struct EndProbe {};
        try {
            integrate(schedule, z, job.seed, [&](size_t i, std::span<const float> in, std::span<float> out) {
                if (i == count)
                    throw EndProbe{};
                auto step = Clock::now();
                using Action = anima::Network::ResidualAction;
                auto action = Action::none;
                if (predict) {
                    if (i + 3 == evaluations)
                        action = Action::first;
                    else if (i + 2 == evaluations)
                        action = Action::second;
                    else if (i + 1 == evaluations) {
                        action = Action::predict;
                        predicted = anima::Network::residual_length;
                    }
                }
                const float sigma = schedule.eval_sigmas.at(i);
                const bool mixed = allow_int8 && net->prefill && sigma <= 0.75f;
                int8_steps += mixed;
                net->velocity(w, h, sigma, in, out, action, mixed);
                times.push_back(elapsed_ms(step));
                ObserveJob::report(Phase::sampling, i + 1, count);
            });
        } catch (const EndProbe&) {
        }
        const auto denoise = elapsed_ms(sampling);
        const ExecutionProfile execution{speed ? "speed" : "quality", size_t(int8_steps), size_t(predicted),
                                         size_t(predicted)};
        const auto details = execution.fields({{int8_steps > 0, "w8a8"}, {predicted > 0, "residual_prediction"}});
        if (sample_count) {
            std::cout << '{' << describe_prompt(job, tokens[j], draw) << details
                      << ",\"benchmark\":\"sampling\",\"samples_ms\":" << array(times)
                      << ",\"denoise_ms\":" << denoise
                      << ",\"latent_sha256\":" << json_escape(hash_bytes(z.data(), z.size() * 4)) << "}\n";
            return 0;
        }
        ObserveJob::report(Phase::decoding);
        auto decode = Clock::now();
        auto image = decoder_image(net->decode(w, h, z), h, w);
        auto decode_ms = elapsed_ms(decode);
        const auto decoded = Clock::now();
        ObserveJob::report(Phase::saving);
        const auto stem = std::to_string(j) + "-" + job.name;
        const auto png = Clock::now();
        save_png(output / (stem + ".png"), image, job.png_compression);
        const auto end = Clock::now();
        std::ostringstream row;
        row << '{' << describe_prompt(job, tokens[j], draw) << std::boolalpha
            << ",\"png\":" << json_escape(stem + ".png") << details;
        timing.write(row, j, start, decoded, png, end, j ? 0 : load, enc, job.png_compression);
        row << ",\"rgb_sha256\":" << json_escape(rgb_hash(image)) << ",\"conditioning_reused\":" << hit
            << ",\"dit_load_ms\":" << (j ? 0 : load) << ",\"encoder_ms\":" << enc << ",\"denoise_ms\":" << denoise
            << ",\"decode_ms\":" << decode_ms << ",\"h2d_bytes\":" << rt.image_h2d_bytes_ - up
            << ",\"encoder_cached_bytes\":" << net->encoder_bytes
            << ",\"encoder_evicted_bytes\":0,\"vae_tiles\":1,\"vae_workspace_pixels\":" << net->frame / 128
            << ",\"peak_device_bytes\":" << rt.image_peak_bytes_ << ",\"transformer_blocks\":" << net->blocks * count - predicted
            << ",\"modulation_hits\":" << net->modulation_hits << ",\"modulation_cache\":" << net->mod_cache
            << ",\"denoiser_calls\":" << count << '}';
        write(output / (stem + ".json"), row.str());
        if (!quiet)
            std::cout << row.str() << std::endl;
        report << (j ? "," : "") << row.str();
    }
    check(versions() == key, "Anima files changed during rendering");
    report << "],\"complete\":true,\"session_s\":" << elapsed_ms(begin) / 1000 << '}';
    write(output / "report.json", report.str());
    return 0;
}
} // namespace xe2::imagegen
