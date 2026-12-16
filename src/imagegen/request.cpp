// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "request.hpp"
#include "file_io.hpp"
#include <algorithm>
#include "proto_common.hpp"
#include "sha256.hpp"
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
    require(value.type() == JsonVal::String && value.as_str().find('\0') == std::string::npos, "expected string");
    return value.as_str();
}
double number(const JsonVal& value) {
    require(value.type() == JsonVal::Number && std::isfinite(value.as_double()), "expected finite number");
    return value.as_double();
}
int integer(const JsonVal& value) {
    require(value.is_int() && std::abs(number(value)) <= 1000000, "integer out of range");
    return int(value.as_int());
}
std::string checked_mode(std::string_view mode) {
    require(mode == "quality" || mode == "speed", "mode must be quality or speed");
    return std::string(mode);
}
bool boolean(const JsonVal& value) {
    require(value.type() == JsonVal::Bool, "expected boolean");
    return value.as_bool();
}
uint64_t seed(const JsonVal& v) {
    if (v.is_uint()) return v.as_uint();
    if (v.is_int() && v.as_int() >= 0) return uint64_t(v.as_int());
    require(v.type() == JsonVal::String, "use a decimal string for unsigned 64-bit JSON seeds");
    uint64_t result = 0;
    const auto* end = v.as_str().data() + v.as_str().size();
    auto [p, error] = std::from_chars(v.as_str().data(),end,result);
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
        if (key == "snapback" || key == "no_shade_match" || key == "save_raw") {
            const bool enabled = key != "no_shade_match";
            if (!enabled) key = "shade_match";
            require(fields.obj().emplace(key,proto::jv_bool(enabled)).second, "duplicate flag " + key);
            continue;
        }
        require(++i < count, "missing value for " + key);
        const std::string value = args[i];
        if (key == "reference") {
            auto& refs = fields.obj()[key];
            if (refs.type() == JsonVal::Null) refs = JsonVal(JsonVal::List{});
            refs.arr().push_back(proto::jv_str(value));
            continue;
        }
        require(!fields.has(key), "duplicate option " + key);
        if (strings.contains(key)) fields.obj()[key] = proto::jv_str(value);
        else if (key == "structured") fields.obj()[key] = JsonParser::parse_document(read_input(value), true);
        else fields.obj()[key] = JsonParser::parse_document(value, true);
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
    require(fields.type() == JsonVal::Object, "expected an image job object");
    require(int(fields.has("prompt")) + fields.has("prompt_file") + fields.has("structured") == 1,
            "supply one of prompt, prompt_file or structured");
    for (const auto& [key,v] : fields.obj()) {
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
        else if (key == "cache_threshold") {
            r.cache_threshold = number(v);
            require(r.cache_threshold >= 0 && r.cache_threshold <= 1, "cache_threshold must be in [0,1]");
        } else if (key == "reuse_steps") {
            require(v.type() == JsonVal::Array, "reuse_steps must be a JSON array");
            for (const auto& entry : v.arr()) {
                const int step = integer(entry);
                require(step >= 2 && (r.reuse_steps.empty() || step > r.reuse_steps.back()+1),
                        "reuse_steps must be increasing, nonadjacent and start at step 2 or later");
                r.reuse_steps.push_back(step);
            }
        } else if (key == "sigmas") {
            require(v.type() == JsonVal::Array, "sigmas must be a JSON array");
            for (const auto& s : v.arr()) o.sigmas.push_back(number(s));
        } else if (key == "reference") {
            if (v.type() == JsonVal::Array) {
                for (const auto& path : v.arr()) r.reference.push_back(base / string_value(path));
            } else r.reference.push_back(base / string_value(v));
        } else if (key == "init") r.init = base / string_value(v);
        else if (key == "noise_mask") r.noise_mask = base / string_value(v);
        else if (key == "snapback") r.use_snapback = boolean(v);
        else if (key == "save_raw") r.save_raw = boolean(v);
        else snap_fields(r,key,v,base);
    }
    for (const auto& [key,v] : fields.obj())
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
    const auto& model = model_profile(r.model);
    if (!fields.has("cfg")) r.cfg = model.cfg;
    require(r.cfg >= 0 && r.cfg <= 100 && (r.needs_negative() || r.negative.empty()), "negative requires CFG++ or cfg != 1, range 0..100");
    require(!r.use_snapback || !r.reference.empty() || !r.init.empty(), "snapback requires reference or init");
    require(r.use_snapback || (r.mask.empty() && !r.save_raw && !fields.has("blur") && !fields.has("feather") &&
            !fields.has("change_threshold") && !fields.has("shade_match")), "snapback options need --snapback");
    require(r.snap.blur >= 0 && r.snap.blur <= 64 && r.snap.feather >= 0 && r.snap.feather <= 512 &&
            r.snap.change_threshold >= 0 && r.snap.change_threshold <= 255, "invalid snapback settings");
    require(r.noise_mask.empty() || !r.init.empty(), "noise mask requires init image");
    require(r.reference.size() <= 50, "too many references");
    r.auto_size = !fields.has("width") && !fields.has("height") && (!r.init.empty() || !r.reference.empty());
    if (!fields.has("sampler")) o.sampler = model.samplers.front();
    if (!fields.has("steps")) o.steps = model.steps;
    if (!fields.has("scheduler")) o.scheduler = model.scheduler;
    require(std::ranges::find(model.samplers, o.sampler) != model.samplers.end(), "unsupported sampler for image model");
    require(std::ranges::find(model.schedulers, o.scheduler) != model.schedulers.end(), "unsupported scheduler for image model");
    static constexpr auto configure = ImageModels::handlers([](auto backend) { return &decltype(backend)::configure; });
    configure.at(static_cast<size_t>(model.family))(r,fields);
    return r;
}

static std::vector<Request> read_workload(int count, char** args, std::string& jobs_hash) {
    // Keep --mode out of the jobs digest so the very same workload can
    // be compared in either precision. Never scan free-form prompt values.
    bool external = false;
    if ((count == 3 || count == 5) && std::string_view(args[0]) == "--allow-external-paths") {
        external = true;
        ++args;
        --count;
    } else if ((count == 3 || count == 5) && std::string_view(args[count-1]) == "--allow-external-paths" &&
               (std::string_view(args[0]) == "--jobs" || std::string_view(args[0]) == "--mode")) {
        external = true;
        --count;
    }
    std::string mode;
    if (count == 4 && std::string_view(args[0]) == "--mode" && std::string_view(args[2]) == "--jobs") {
        mode = checked_mode(args[1]);
        args += 2;
        count -= 2;
    } else if (count == 4 && std::string_view(args[0]) == "--jobs" && std::string_view(args[2]) == "--mode") {
        mode = checked_mode(args[3]);
        count -= 2;
    }
    if (count != 2 || std::string_view(args[0]) != "--jobs") {
        require(!external, "--allow-external-paths requires --jobs");
        return {parse_request(cli_fields(count,args))};
    }
    const fs::path file(args[1]);
    const auto data = read_input(file);
    Sha256 sha;
    sha.update({reinterpret_cast<const uint8_t*>(data.data()),data.size()});
    jobs_hash = sha256_hex(sha.finish());
    auto jobs = parse_jobs(data,file.parent_path(),external);
    if (!mode.empty()) {
        for (auto& job : jobs) {
            require(job.mode.empty() || job.mode == mode, "conflicting mode in jobs file");
            job.mode = mode;
        }
    }
    return jobs;
}

std::vector<Request> read_requests(int count, char** args, std::string& jobs_hash) {
    // Benchmark controls precede the workload. Never reinterpret prompt text.
    int compression = -1;
    bool cache = true, blocks = true, refs = true, tiles = true;
    using Policy = Request::AnimaInt8;
    auto policy = Policy::validated;
    while (count) {
        const std::string_view flag(args[0]);
        if (flag == "--no-mod-cache") {
            require(cache, "duplicate --no-mod-cache");
            cache = false;
        } else if (flag == "--no-block-skip") {
            require(blocks, "duplicate --no-block-skip");
            blocks = false;
        } else if (flag == "--no-ref-cache") {
            require(refs, "duplicate --no-ref-cache");
            refs = false;
        } else if (flag == "--no-tile-skip") {
            require(tiles, "duplicate --no-tile-skip");
            tiles = false;
        } else if (flag == "--anima-int8") {
            require(count >= 2 && policy == Policy::validated, "expected one --anima-int8 original|trial|off");
            const std::string_view value(args[1]);
            if (value == "original") policy = Policy::original;
            else if (value == "trial") policy = Policy::trial;
            else if (value == "off") policy = Policy::off;
            else throw std::invalid_argument("expected --anima-int8 original|trial|off");
            --count;
            ++args;
        } else if (flag == "--png-compression") {
            require(compression == -1 && count >= 2, "expected --png-compression 0..9");
            const std::string_view value(args[1]);
            require(value.size() == 1 && value[0] >= '0' && value[0] <= '9', "invalid PNG compression");
            compression = value[0] - '0';
            --count;
            ++args;
        } else break;
        --count;
        ++args;
    }
    auto jobs = read_workload(count, args, jobs_hash);
    for (auto& job : jobs) {
        require(cache || job.model == "anima", "--no-mod-cache requires Anima");
        require((refs && tiles) || job.model == "flux3", "reference and tile controls require FLUX.3");
        require(policy == Policy::validated || (job.model == "anima" && job.mode == "speed" && job.sampling.sampler == "euler"),
                "--anima-int8 requires Anima Speed Euler");
        job.block_skip = blocks;
        job.ref_cache = refs;
        job.tile_skip = tiles;
        job.anima_int8 = policy;
        job.mod_cache = cache;
        job.png_compression = compression;
    }
    return jobs;
}

std::vector<Request> parse_jobs(const std::string& data, const fs::path& base, bool external) {
    auto jobs = JsonParser::parse_document(data,true,true);
    require(jobs.type() == JsonVal::Array && !jobs.arr().empty() && jobs.arr().size() <= 1024, "expected 1..1024 jobs");
    std::vector<Request> result;
    for (auto& fields : jobs.arr()) {
        if (!external) {
            auto resolve = [&](JsonVal& v) {
                v = proto::jv_str(confined_path(base, string_value(v)).string());
            };
            for (auto key : {"prompt_file","magic_lora","init","mask","noise_mask","reference"}) {
                if (!fields.has(key)) continue;
                auto& v = fields.obj().at(key);
                if (v.type() == JsonVal::Array) {
                    for (auto& item : v.arr()) resolve(item);
                } else resolve(v);
            }
        }
        result.push_back(parse_request(fields,base));
        require(result.front().mode == result.back().mode, "all jobs must use one mode");
    }
    return result;
}

int postprocess(const fs::path& image, const fs::path& reference, const fs::path& output, int count, char** args) {
    Request r;
    auto fields = cli_fields(count,args);
    for (const auto& [key,value] : fields.obj()) snap_fields(r,key,value,{});
    require(!fs::exists(output), "use a new output file");
    Mask mask;
    if (!r.mask.empty()) mask = image_mask(load_image(r.mask),r.channel);
    save_png(output,snapback(load_image(image),load_image(reference),r.snap,r.mask.empty()?nullptr:&mask));
    return 0;
}
} // namespace xe2::imagegen
