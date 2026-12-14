// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "request.hpp"
#include "geometry.hpp"
#include "proto_common.hpp"
#include "sha256.hpp"
#include <nlohmann/json.hpp>
#include <charconv>
#include <fstream>
#include <set>

namespace xe2::imagegen {
namespace fs = std::filesystem;

namespace {
void require(bool ok, const std::string& error) {
    if (!ok) throw std::invalid_argument(error);
}
const std::string& string_value(const JsonVal& value) {
    require(value.type == JsonVal::String && value.str.find('\0') == std::string::npos, "expected string");
    return value.str;
}
double number(const JsonVal& value) {
    require(value.type == JsonVal::Number && std::isfinite(value.num), "expected finite number");
    return value.num;
}
int integer(const JsonVal& value) {
    require(value.is_int && std::abs(number(value)) <= 1000000, "integer out of range");
    return int(value.i64);
}
std::string checked_mode(std::string_view mode) {
    require(mode == "quality" || mode == "speed", "mode must be quality or speed");
    return std::string(mode);
}
bool boolean(const JsonVal& value) {
    require(value.type == JsonVal::Bool, "expected boolean");
    return value.b;
}
uint64_t seed(const JsonVal& v) {
    if (v.is_int && v.num >= 0 && v.num < 0x1p63) return uint64_t(v.i64);
    require(v.type == JsonVal::String, "use a decimal string for unsigned 64-bit JSON seeds");
    uint64_t result = 0;
    const auto* end = v.str.data() + v.str.size();
    auto [p, error] = std::from_chars(v.str.data(),end,result);
    require(p == end && error == std::errc{}, "expected unsigned 64-bit seed");
    return result;
}
void snap_fields(Request& r, const std::string& field, const JsonVal& value, const fs::path& base) {
    if (field == "mask") r.mask = base / string_value(value);
    else if (field == "mask_channel") {
        const auto& channel = string_value(value);
        if (channel == "alpha") r.channel = MaskChannel::Alpha;
        else if (channel == "red") r.channel = MaskChannel::Red;
        else if (channel == "green") r.channel = MaskChannel::Green;
        else if (channel == "blue") r.channel = MaskChannel::Blue;
        else throw std::invalid_argument("expected alpha, red, green or blue mask channel");
    } else if (field == "change_threshold") r.snap.change_threshold = number(value);
    else if (field == "blur") r.snap.blur = number(value);
    else if (field == "feather") r.snap.feather = number(value);
    else if (field == "shade_match") r.snap.shade_match = boolean(value);
    else throw std::invalid_argument("unknown option " + field);
}
} // namespace

std::string read_input(const fs::path& path) {
    const auto size = fs::file_size(path);
    require(size <= (1U<<20), "prompt or jobs file exceeds 1 MiB");
    std::string data(size, ' ');
    std::ifstream input(path, std::ios::binary);
    require(bool(input.read(data.data(),size)), "failed to read " + path.string());
    return data;
}

JsonVal cli_fields(int count, char** args) {
    auto fields = proto::jv_obj();
    static const std::set<std::string> strings{
        "seed","magic_seed","magic_lora","name","prompt","prompt_file","negative","sampler","scheduler","mask","mask_channel","noise_mask","init",
        "mode","encoder_mode","model"
    };
    for (int i = 0; i < count; ++i) {
        std::string key = args[i];
        require(key.starts_with("--"), "expected --option, received " + key);
        key.erase(0,2);
        std::replace(key.begin(),key.end(),'-','_');
        if (key == "reference_cache" || key == "snapback" || key == "no_shade_match" || key == "save_raw") {
            const bool enabled = key != "no_shade_match";
            if (!enabled) key = "shade_match";
            require(fields.obj.emplace(key,proto::jv_bool(enabled)).second, "duplicate flag " + key);
            continue;
        }
        require(++i < count, "missing value for " + key);
        const std::string value = args[i];
        if (key == "reference") {
            auto& refs = fields.obj[key];
            refs.type = JsonVal::Array;
            refs.arr.push_back(proto::jv_str(value));
            continue;
        }
        require(!fields.has(key), "duplicate option " + key);
        if (strings.contains(key)) fields.obj[key] = proto::jv_str(value);
        else if (key == "structured") fields.obj[key] = JsonParser::parse_document(read_input(value), true);
        else fields.obj[key] = JsonParser::parse_document(value, true);
    }
    return fields;
}

Request parse_request(const JsonVal& fields, const fs::path& base) {
    Request r;
    r.base = base;
    auto& o = r.sampling;
    // Initial noise is drawn on the CPU. Subsequent ancestral draws
    // use the XPU generator in the pinned B70 workflow.
    o.xpu_noise = true;
    require(fields.type == JsonVal::Object, "expected an image job object");
    require(int(fields.has("prompt")) + fields.has("prompt_file") + fields.has("structured") == 1,
            "supply one of prompt, prompt_file or structured");
    for (const auto& [key,v] : fields.obj) {
        if (key == "prompt") r.prompt = string_value(v);
        else if (key == "prompt_file") r.prompt = read_input(base / string_value(v));
        else if (key == "structured") continue; // Resolve after model and reference fields.
        else if (key == "negative") r.negative = string_value(v);
        else if (key == "model") r.model = string_value(v);
        else if (key == "mode") r.mode = checked_mode(string_value(v));
        else if (key == "encoder_mode") {
            r.explicit_encoder = true;
            r.encoder_mode = string_value(v);
            require(r.encoder_mode == "tiled" || r.encoder_mode == "reference" || r.encoder_mode == "xmx",
                    "encoder_mode must be tiled, reference or xmx");
        }
        else if (key == "name") r.name = string_value(v);
        else if (key == "seed") r.seed = seed(v);
        else if (key == "magic_lora") r.magic_lora = base / string_value(v);
        else if (key == "magic_seed") r.magic.seed = seed(v);
        else if (key == "magic_top_k") r.magic.top_k = integer(v);
        else if (key == "magic_top_p") r.magic.top_p = number(v);
        else if (key == "magic_temperature") r.magic.temperature = number(v);
        else if (key == "magic_max_length") r.magic.max_length = integer(v);
        else if (key == "width") o.width = integer(v);
        else if (key == "height") o.height = integer(v);
        else if (key == "steps") o.steps = integer(v);
        else if (key == "scheduler") o.scheduler = string_value(v);
        else if (key == "sampler") o.sampler = string_value(v);
        else if (key == "denoise") o.denoise = number(v);
        else if (key == "mu") o.mu = number(v);
        else if (key == "std") o.std = number(v);
        else if (key == "alpha") o.alpha = number(v);
        else if (key == "eta") o.eta = number(v);
        else if (key == "s_noise") o.s_noise = number(v);
        else if (key == "cfg") r.cfg = number(v);
        else if (key == "reference_cache") r.reference_cache = boolean(v);
        else if (key == "cache_threshold") {
            r.cache_threshold = number(v);
            require(r.cache_threshold >= 0 && r.cache_threshold <= 1, "cache_threshold must be in [0,1]");
        } else if (key == "reuse_steps") {
            require(v.type == JsonVal::Array, "reuse_steps must be a JSON array");
            for (const auto& entry : v.arr) {
                const int step = integer(entry);
                require(step >= 2 && (r.reuse_steps.empty() || step > r.reuse_steps.back()+1),
                        "reuse_steps must be increasing, nonadjacent and start at step 2 or later");
                r.reuse_steps.push_back(step);
            }
        } else if (key == "sigmas") {
            require(v.type == JsonVal::Array, "sigmas must be a JSON array");
            for (const auto& s : v.arr) o.sigmas.push_back(number(s));
        } else if (key == "reference") {
            if (v.type == JsonVal::Array) {
                for (const auto& path : v.arr) r.reference.push_back(base / string_value(path));
            } else r.reference.push_back(base / string_value(v));
        } else if (key == "init") r.init = base / string_value(v);
        else if (key == "noise_mask") r.noise_mask = base / string_value(v);
        else if (key == "snapback") r.use_snapback = boolean(v);
        else if (key == "save_raw") r.save_raw = boolean(v);
        else snap_fields(r,key,v,base);
    }
    for (const auto& [key,v] : fields.obj)
        if (key.starts_with("magic_")) require(!r.magic_lora.empty(), "Magic Prompt requires --magic-lora");
    if (!r.magic_lora.empty()) {
        require(r.magic.max_length >= 1 && r.magic.max_length <= 32768 && r.magic.temperature >= 0 &&
                r.magic.temperature <= 2 && r.magic.top_p >= 0 && r.magic.top_p <= 1 &&
                r.magic.top_k >= 0 && r.magic.top_k <= 1000, "Magic Prompt options out of range");
        r.magic.prompt = r.original_prompt = r.prompt;
        if (!fields.has("magic_seed")) r.magic.seed = r.seed;
        r.magic.images = r.reference;
    }
    require(!r.name.empty() && r.name.size() <= 120 && r.name.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos, "invalid image job name");
    require(r.cfg >= 0 && r.cfg <= 100 && (r.needs_negative() || r.negative.empty()), "negative requires CFG++ or cfg != 1, range 0..100");
    require(!r.use_snapback || !r.reference.empty() || !r.init.empty(), "snapback requires reference or init");
    require(r.use_snapback || (r.mask.empty() && !r.save_raw && !fields.has("blur") && !fields.has("feather") &&
            !fields.has("change_threshold") && !fields.has("shade_match")), "snapback options need --snapback");
    require(r.snap.blur >= 0 && r.snap.blur <= 64 && r.snap.feather >= 0 && r.snap.feather <= 512 &&
            r.snap.change_threshold >= 0 && r.snap.change_threshold <= 255, "invalid snapback settings");
    require(r.noise_mask.empty() || !r.init.empty(), "noise mask requires init image");
    require(r.reference.size() <= 50, "too many references");
    r.auto_size = !fields.has("width") && !fields.has("height") && (!r.init.empty() || !r.reference.empty());
    if (fields.has("structured")) {
        const auto& layout = fields.at("structured");
        if (r.model == "flux3") {
            r.prompt = flux_prompt(layout,r.reference.size());
            if (layout.has("width") && layout.has("height")) {
                if (!fields.has("width")) o.width = integer(layout.at("width"));
                if (!fields.has("height")) o.height = integer(layout.at("height"));
                r.auto_size = false;
            }
        } else r.prompt = structured_prompt(layout);
    }
    (void)IdeogramGeometry(o.width, o.height);
    require(r.model == "ideogram" || r.model == "flux3", "unknown image model");
    if (r.model == "flux3") {
        if (!fields.has("steps")) o.steps = 16;
        if (!fields.has("scheduler")) o.scheduler = "simple";
        require(r.magic_lora.empty(), "FLUX.3 does not use the Ideogram LoRA");
        require(r.reference.size() <= 10, "FLUX.3 supports up to ten references");
        require(o.denoise == 1 || (!r.init.empty() && o.scheduler == "simple" && o.denoise > 0 &&
                o.denoise < 1 && o.steps / o.denoise <= 10000), "partial denoise requires init and simple");
        require(!r.needs_negative() &&
                    !r.cache_threshold && r.reuse_steps.empty(),
                "FLUX.3 Klein requires CFG 1 without transformer caching");
        require(o.width <= 4096 && o.height <= 4096, "FLUX.3 supports up to 4096 per side");
        require(o.sampler == "euler" || o.sampler == "er_sde", "FLUX.3 supports Euler and ER SDE");
        require(o.scheduler == "simple" || o.scheduler == "custom",
                "FLUX.3 requires simple or custom sigmas");
        // ComfyUI offsets the first ER SDE evaluation in percent space.
        constexpr double shift = 1.93586;
        o.first_snr_sigma = float(std::exp(shift) / (std::exp(shift) + (1. / 0.9999 - 1.)));
        if (o.scheduler == "simple") {
            require(o.steps > 0 && o.steps <= 200 && o.sigmas.empty(), "invalid FLUX.3 schedule");
            auto flux = o;
            flux.scheduler = "custom";
            flux.denoise = 1;
            const int total = int(o.steps / o.denoise);
            const float scale = std::exp(shift);
            for (int i = total - o.steps; i < total; ++i) {
                float t = (10000 - int(i * (10000.0 / total))) / 10000.f;
                flux.sigmas.push_back((1.f / (scale + (1.f / t - 1.f))) * scale);
            }
            flux.sigmas.push_back(0.f);
            r.schedule = make_sampling_plan(flux);
        } else
            r.schedule = make_sampling_plan(o);
    } else
        r.schedule = make_sampling_plan(o);
    if (r.reference_cache)
        require(r.model == "flux3" && r.mode != "quality" && !r.reference.empty() && r.init.empty() &&
                    o.sampler == "euler" && o.scheduler == "simple" && o.steps >= 8,
                "reference_cache requires FLUX.3 Speed, reference images without init, Euler, Simple and at least 8 steps");
    if (!r.reuse_steps.empty() || r.cache_threshold > 0) {
        require(r.reuse_steps.empty() || !r.cache_threshold, "choose adaptive or fixed reuse");
        require(o.sampler == "euler" && o.scheduler == "ideogram4" && o.denoise == 1 &&
                r.cfg == 1 && r.init.empty() && r.reference.empty() && r.mode != "quality",
                "transformer caching requires Speed text-to-image with Ideogram Euler, CFG 1 and full denoise");
        if (!r.reuse_steps.empty())
            require(r.reuse_steps.back() < o.steps, "the last Euler evaluation must run in full");
    }
    return r;
}

std::vector<Request> read_requests(int count, char** args, std::string& jobs_hash) {
    // Keep --mode out of the jobs digest so the very same workload can
    // be compared in either precision. Never scan free-form prompt values.
    std::string mode;
    if (count == 4 && std::string_view(args[0]) == "--mode" && std::string_view(args[2]) == "--jobs") {
        mode = checked_mode(args[1]);
        args += 2;
        count -= 2;
    } else if (count == 4 && std::string_view(args[0]) == "--jobs" && std::string_view(args[2]) == "--mode") {
        mode = checked_mode(args[3]);
        count -= 2;
    }
    if (count != 2 || std::string_view(args[0]) != "--jobs") return {parse_request(cli_fields(count,args))};
    const fs::path file(args[1]);
    const auto data = read_input(file);
    Sha256 sha;
    sha.update({reinterpret_cast<const uint8_t*>(data.data()),data.size()});
    jobs_hash = sha256_hex(sha.finish());
    auto jobs = parse_jobs(data,file.parent_path());
    if (!mode.empty()) {
        for (auto& job : jobs) {
            require(job.mode.empty() || job.mode == mode, "conflicting mode in jobs file");
            job.mode = mode;
        }
    }
    return jobs;
}

std::vector<Request> parse_jobs(const std::string& data, const fs::path& base) {
    auto jobs = JsonParser::parse_document(data,true);
    require(jobs.type == JsonVal::Array && !jobs.arr.empty() && jobs.arr.size() <= 1024, "expected 1..1024 jobs");
    // The engine parser rejects duplicate keys, but its integer slot is
    // signed. Recover exact uint64 literals from the original document
    // when the slot may have saturated. Never round a seed via double.
    nlohmann::json original;
    std::vector<Request> result;
    for (size_t i = 0; i < jobs.arr.size(); ++i) {
        auto& fields = jobs.arr[i];
        for (const auto* key : {"seed","magic_seed"}) {
            if (!fields.has(key)) continue;
            auto& field = fields.obj.at(key);
            if (!field.is_int || field.num < 0x1p63) continue;
            if (original.is_null()) original = nlohmann::json::parse(data);
            const auto& value = original.at(i).at(key);
            require(value.is_number_unsigned(), "expected unsigned 64-bit seed");
            field = proto::jv_str(std::to_string(value.get<uint64_t>()));
        }
        result.push_back(parse_request(fields,base));
        require(result.front().mode == result.back().mode, "all jobs must use one mode");
    }
    return result;
}

int postprocess(const fs::path& image, const fs::path& reference, const fs::path& output, int count, char** args) {
    Request r;
    for (const auto& [key,value] : cli_fields(count,args).obj) snap_fields(r,key,value,{});
    require(!fs::exists(output), "use a new output file");
    Mask mask;
    if (!r.mask.empty()) mask = image_mask(load_image(r.mask),r.channel);
    save_png(output,snapback(load_image(image),load_image(reference),r.snap,r.mask.empty()?nullptr:&mask));
    return 0;
}
} // namespace xe2::imagegen
