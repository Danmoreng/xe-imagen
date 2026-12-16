// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/rendering.hpp"
#include "imagegen/compute.hpp"
#include "imagegen/verified.hpp"
#include "sha256.hpp"
#include <map>
#include <mutex>
#include <optional>

namespace xe2::imagegen {
namespace fs = std::filesystem;
std::string ExecutionProfile::fields(std::initializer_list<std::pair<bool, const char*>> methods) const {
    std::ostringstream out;
    out << ",\"profile\":" << json_escape(profile)
        << ",\"precision\":" << json_escape(int8_steps ? "bf16+int8" : "bf16")
        << ",\"int8_steps\":" << int8_steps << ",\"predicted_blocks\":" << predicted_blocks
        << ",\"skipped_blocks\":" << skipped_blocks
        << ",\"full_network\":" << std::boolalpha << (skipped_blocks == 0)
        << ",\"approximations\":[";
    bool first = true;
    for (auto [used, name] : methods) {
        if (!used) continue;
        if (!first) out << ',';
        out << json_escape(name);
        first = false;
    }
    out << ']';
    return out.str();
}

std::string hash_bytes(const void* ptr, size_t count) {
    Sha256 sha;
    sha.update({static_cast<const uint8_t*>(ptr), count});
    return sha256_hex(sha.finish());
}

std::string input_path(const Request& r, const fs::path& p) {
    auto path = (r.base.empty() || p.is_absolute() != r.base.is_absolute()
            ? p : p.lexically_relative(r.base));
    if (r.studio_uploads && path.extension() == ".pixels") path.replace_extension(".png");
    return path.string();
}

InputImages::InputImages(const std::vector<Request>& jobs, bool preview) {
    for (const auto& job : jobs) {
        auto add = [&](const fs::path& path) {
            if (path.empty() || files.contains(path)) return;
            auto& e = files[path];
            e.input = read_input_image(path,job.studio_uploads,preview);
            auto& image = e.input.image;
            const size_t bytes = (image.rgb.size()+image.alpha.size())*sizeof(float);
            if (!preview && resident + bytes <= (512u << 20)) {
                resident += bytes;
                return;
            }
            if (!preview) {
                if (!spill) spill.reset(std::tmpfile());
                if (!spill || (e.offset = std::ftell(spill.get())) < 0)
                    throw std::runtime_error("Cannot create image staging file");
                e.alpha = !image.alpha.empty();
                for (auto plane : {&image.rgb,&image.alpha})
                    if (!plane->empty() && std::fwrite(plane->data(),sizeof(float),plane->size(),spill.get()) != plane->size())
                        throw std::runtime_error("Cannot stage image data");
            }
            image = Image{image.height,image.width,{}};
        };
        for (const auto& path : job.reference) add(path);
        add(job.init);
        add(job.mask);
        add(job.noise_mask);
    }
}

const Image& InputImages::get(const fs::path& path) {
    const auto& e = files.at(path);
    const auto& image = e.input.image;
    if (e.offset < 0) return image;
    if (std::fseek(spill.get(),e.offset,SEEK_SET)) throw std::runtime_error("Cannot seek staged image");
    const auto pixels = size_t(image.width)*image.height;
    restored.width = image.width;
    restored.height = image.height;
    restored.rgb.resize(3*pixels);
    restored.alpha.resize(e.alpha ? pixels : 0);
    for (auto plane : {&restored.rgb,&restored.alpha})
        if (!plane->empty() && std::fread(plane->data(),sizeof(float),plane->size(),spill.get()) != plane->size())
            throw std::runtime_error("Cannot read staged image");
    return restored;
}

std::string InputImages::digests(const std::vector<Request>& jobs) const {
    std::map<std::string,std::string> hashes;
    for (const auto& job : jobs) {
        auto record = [&](const fs::path& p) {
            if (p.empty()) return;
            const auto key = input_path(job,p);
            if (hashes.contains(key)) return;
            hashes.emplace(key,files.at(p).input.digest);
        };
        for (const auto& image : job.reference) record(image);
        record(job.init);
        record(job.mask);
        record(job.noise_mask);
    }
    std::string result = "{";
    for (const auto& [key,hash] : hashes) {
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

// Pin both the manifest contents and the underlying files. Re-evaluate
// before publishing so replacements cannot silently reuse stale weights.
std::vector<std::string> checkpoint_identity(const fs::path& manifest,
    const std::string& contents, const JsonVal& doc, std::initializer_list<const char*> tokenizer_files) {
    const auto base = fs::canonical(manifest).parent_path();
    std::vector<std::string> key{hash_bytes(contents.data(),contents.size()),file_version(manifest)};
    for (auto role : {"encoder","dit","vae"}) {
        const auto& shards = doc.at("components").at(role).arr();
        check(shards.size()==1,"expected one checkpoint per component");
        key.push_back(file_version(base/shards.front().at("path").as_str()));
    }
    for (auto name : tokenizer_files) key.push_back(file_version(base/"tokenizer"/name));
    return key;
}

void EncodedImages::prepare(const Request& r, InputImages& inputs, Decoder& decoder, SafetensorsStore& vae,
                            const LatentFormat& fmt, LastVaeInput& cache, ReferenceLayout layout) {
    const auto& o = r.sampling;
    auto encode_one = [&](const Image& image) {
        auto mean = decoder.encode_rgb(image.rgb,image.width,image.height);
        return pack_vae(mean,vae,fmt.scale,fmt.shift,image.width,image.height);
    };
    for (const auto& file : r.reference) {
        const auto& im = inputs.get(file);
        auto crop = center_crop(im);
        if (r.resize_references) {
            auto [w,h] = flux_reference_size(crop.width,crop.height,r.reference.size());
            if (w != crop.width || h != crop.height) crop = resize_image(crop,h,w);
        }
        const auto& z = cache.get(crop,encode_one);
        refs.append(z,crop.width,crop.height,layout);
        if (file == r.init && crop.width == o.width && crop.height == o.height) init = z;
    }
    if (!r.init.empty() && init.empty()) {
        const auto& image = inputs.get(r.init);
        if (image.width/16*16 == o.width && image.height/16*16 == o.height)
            init = cache.get(center_crop(image),encode_one);
        else init = cache.get(resize_image(image,o.height,o.width),encode_one);
    }
    if (!r.noise_mask.empty()) {
        const auto& image = inputs.get(r.noise_mask);
        mask = image_mask(resize_image(image,o.height/16,o.width/16,Resize::Bilinear),r.channel).values;
    }
}

void postprocess_image(const Request& job, InputImages& inputs, Image& image,
                       const fs::path& output, const std::string& stem) {
    if (!job.use_snapback) return;
    if (job.save_raw) save_png(output/(stem+"-raw.png"),image);
    Mask mask;
    if (!job.mask.empty()) mask = image_mask(inputs.get(job.mask),job.channel);
    const auto& original = inputs.get(job.reference.empty() ? job.init : job.reference.front());
    image = snapback(image,original,job.snap,job.mask.empty() ? nullptr : &mask);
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
    if (!r.block_skip) s << ",\"block_skip_enabled\":false";
    if (!r.ref_cache) s << ",\"reference_cache_enabled\":false";
    if (!r.tile_skip) s << ",\"tile_skip_enabled\":false";
    if (r.model == "anima") {
        using Policy = Request::AnimaInt8;
        const auto policy = r.anima_int8;
        s << ",\"anima_int8_policy\":" << json_escape(policy == Policy::original ? "original" :
            policy == Policy::trial ? "trial" : policy == Policy::off ? "off" : "validated");
    }
    if (r.block_skip && !r.reuse_steps.empty()) s << ",\"reuse_steps\":" << array(r.reuse_steps);
    if (r.block_skip && r.cache_threshold) s << ",\"cache_threshold\":" << r.cache_threshold;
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
} // namespace xe2::imagegen
