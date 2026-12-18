// SPDX-License-Identifier: Apache-2.0
#include "server.hpp"
#include "l0_runtime.hpp"
#include "admission.hpp"
#include "output.hpp"
#include "snapback.hpp"
#include <sys/file.h>
#include "gallery.hpp"
#include "file_io.hpp"
#include "assets.hpp"
#include "progress.hpp"
#include "magic.hpp"
#include "plan.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <poll.h>
#include <set>
#include <spawn.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace xe2::imagegen {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Timer = std::chrono::steady_clock;
using namespace std::chrono_literals;

void require(bool ok, const char* reason) {
    if (!ok)
        throw std::invalid_argument(reason);
}

struct Config {
    fs::path manifest, output = "outputs", lora, draft, cache, check;
    std::string kernels = "@embedded";
    fs::path guard, gallery_models;
    bool gallery_gpu = false;
    unsigned short port = 8147;
    int idle = -1;
    std::string preload;
    bool isolate = false;
    bool uses_worker() const { return isolate || !guard.empty(); }
};

int integer(std::string_view value, int max) {
    int v{};
    auto end = value.data() + value.size();
    auto [p, ec] = std::from_chars(value.data(), end, v);
    require(ec == std::errc{} && p == end && v >= 0 && v <= max, "Invalid numeric server option");
    return v;
}

Config configure(int argc, char** argv) {
    ::umask(0077);
    Config c;
    for (int i = 0; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--isolate") {
            c.isolate = true;
            continue;
        }
        require(i + 1 < argc && *argv[i + 1], "Missing server option value");
        const std::string value = argv[++i];
        if (key == "--manifest")
            c.manifest = fs::canonical(value);
        else if (key == "--kernels")
            c.kernels = fs::canonical(value).string();
        else if (key == "--output")
            c.output = value;
        else if (key == "--gallery-models")
            c.gallery_models = fs::absolute(value);
        else if (key == "--gallery-device") {
            require(value=="cpu" || value=="gpu" || value=="b70", "Use cpu or gpu for gallery indexing");
            c.gallery_gpu = value!="cpu";
        } else if (key == "--magic-lora")
            c.lora = fs::canonical(value);
        else if (key == "--magic-dflash")
            c.draft = fs::canonical(value);
        else if (key == "--verified-cache")
            c.cache = fs::absolute(value);
        else if (key == "--session-check")
            c.check = fs::canonical(value);
        else if (key == "--guard")
            c.guard = fs::canonical(value);
        else if (key == "--port")
            c.port = integer(value, 65535);
        else if (key == "--session-idle")
            c.idle = value == "forever" ? -1 : integer(value, 86400);
        else if (key == "--preload") {
            require(value == "speed" || value == "quality" || value == "none", "Invalid preload mode");
            c.preload = value == "none" ? "" : value;
        } else
            throw std::invalid_argument("Unknown server option " + std::string(key));
    }
    require(fs::is_regular_file(c.manifest), "Provide --manifest FILE");
    require(c.check.empty() || !::access(c.check.c_str(), X_OK), "Invalid host admission check");
    require(!c.lora.empty() || c.draft.empty(), "Provide --magic-lora with --magic-dflash");
    require(c.idle || c.preload.empty(), "Preloading requires persistent sessions");
    require(c.guard.empty() || (!::access(c.guard.c_str(), X_OK) && (!c.idle || !c.check.empty())),
            "Guarded idle sessions require an executable guard and --session-check");
    check_output_directory(c.output);
    fs::create_directories(c.output);
    c.output = fs::canonical(c.output);
    if (!c.cache.empty()) {
        fs::create_directories(c.cache);
        struct stat st{};
        require(!::lstat(c.cache.c_str(), &st) && S_ISDIR(st.st_mode) && st.st_uid == ::geteuid() &&
                    (st.st_mode & 0777) == 0700,
                "Use a private verification directory (0700)");
        require(!::setenv("XE_IMAGEGEN_VERIFIED_CACHE", c.cache.c_str(), 1),
                "Cannot enable verification cache");
        JsonVal doc;
        (void)plan(c.manifest, &doc);
        if (!c.lora.empty()) {
            const auto& files = doc.at("components").at("encoder").arr();
            require(files.size() == 1, "Expected a single text encoder");
            verify_magic_weights(c.manifest.parent_path() / files[0].at("path").as_str(), c.lora, c.draft);
        }
    }
    return c;
}

void check_host(const Config& cfg) {
    if (cfg.check.empty())
        return;
    pid_t pid;
    auto name = cfg.check.string();
    char* args[] = {name.data(), nullptr};
    posix_spawn_file_actions_t actions;
    int err = ::posix_spawn_file_actions_init(&actions);
    if (!err) {
        err = ::posix_spawn_file_actions_addclosefrom_np(&actions, 3);
        if (!err)
            err = ::posix_spawn(&pid, args[0], &actions, nullptr, args, environ);
        ::posix_spawn_file_actions_destroy(&actions);
    }
    require(!err, "Cannot check GPU availability");
    int status = 0;
    const auto until = Timer::now() + 10s;
    for (;;) {
        auto rc = ::waitpid(pid, &status, WNOHANG);
        if (rc == pid)
            break;
        if (rc < 0 && errno != EINTR)
            throw std::runtime_error("Host check failed");
        if (stop_requested() || Timer::now() >= until) {
            ::kill(pid, SIGKILL);
            while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
            }
            throw std::runtime_error("Host check timed out");
        }
        std::this_thread::sleep_for(10ms);
    }
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "GPU unavailable");
}

std::string key() {
    unsigned char bytes[16];
    require(::getrandom(bytes, sizeof bytes, 0) == sizeof bytes, "Cannot allocate job ID");
    std::string result;
    for (auto b : bytes) {
        constexpr char hex[] = "0123456789abcdef";
        result += hex[b >> 4];
        result += hex[b & 15];
    }
    return result;
}

std::string upload_bytes(const Json& value) {
    require(value.is_string(), "Expected a base64 PNG");
    const auto& data = value.get_ref<const std::string&>();
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    require(!data.empty() && data.size() % 4 == 0, "Invalid base64 length");
    auto n = data.size() - (data.ends_with("==") ? 2 : data.ends_with("=") ? 1 : 0);
    uint32_t acc = 0;
    int bits = 0;
    std::string raw;
    raw.reserve(data.size() * 3 / 4);
    for (size_t i = 0; i < n; ++i) {
        auto digit = alphabet.find(data[i]);
        require(digit < 64, "Invalid base64");
        acc = (acc << 6) | digit;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            raw.push_back(char(acc >> bits));
        }
    }
    require((acc & ((1u << bits) - 1)) == 0, "Invalid base64 padding");
    require(raw.size() >= 33 && raw.starts_with("\x89PNG\r\n\x1a\n") && raw.substr(12, 4) == "IHDR",
            "Expected a PNG upload");
    auto dimension = [&](size_t i) {
        uint32_t d = 0;
        for (int j = 0; j < 4; ++j)
            d = (d << 8) | uint8_t(raw[i + j]);
        return d;
    };
    auto w = dimension(16), h = dimension(20);
    require(w && h && w <= 8192 && h <= 8192 && w * h <= 4194304, "Invalid upload dimensions");
    return raw;
}

std::pair<int, int> save_png(const Json& value, const fs::path& path) {
    const auto raw = upload_bytes(value);
    std::ofstream out(path, std::ios::binary);
    out.write(raw.data(), raw.size());
    out.close();
    require(bool(out), "Cannot save upload");
    const auto decoded = load_image(path);
    return {decoded.width, decoded.height};
}

enum class Operation : char { image = 'I', enhance = 'E', ground = 'G', relate = 'R' };

const std::array relationships{
    "Worn on head", "Worn by", "Held by", "Carried by", "Attached to", "Resting on",
    "Sitting on", "Standing on", "Inside", "In front of", "Behind", "Next to", "Above",
    "Below", "Riding", "Looking at"};

void relationship_request(Json& body) {
    require(body.size() == 5 && body.contains("palette") && body["palette"].is_array() &&
            body["palette"].size() <= 5, "Expected scene, subject, target, relationship and palette");
    for (const auto& color : body["palette"]) {
        const auto& hex = color.get_ref<const std::string&>();
        const size_t start = hex.starts_with('#') ? 1 : 0;
        require(hex.size() == start + 6 &&
                hex.find_first_not_of("0123456789abcdefABCDEF", start) == hex.npos, "Invalid subject color");
    }
    for (auto key : {"scene", "subject", "target", "relationship"}) {
        require(body.contains(key) && body[key].is_string(), "Missing relationship field");
        const auto& s = body[key].get_ref<const std::string&>();
        require(s.size() <= 4096 && s.find("<|") == s.npos &&
                (std::string_view(key) == "scene" || s.find_first_not_of(" \r\n\t") != s.npos),
                "Provide valid descriptions for both objects (up to 4096 bytes each)");
    }
    const auto& label = body["relationship"].get_ref<const std::string&>();
    require(std::find(relationships.begin(), relationships.end(), label) != relationships.end(),
            "Unknown relationship");
    body = {{"prompt", body.dump()}, {"mode", "speed"}, {"seed", "0"}};
}

struct Job {
    std::string id = key(), hash;
    fs::path dir;
    Request request;
    Operation op;
    Json studio;
    explicit Job(const Config& cfg, Operation kind) : dir(cfg.output / (".request-" + id)), op(kind) {
        require(fs::create_directory(dir), "Cannot create job directory");
    }
    ~Job() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }

    void validate(Json& body, const Config& cfg) {
        static const std::set<std::string> common{"prompt", "seed",   "mode",
                                                  "width",  "height", "reference_png", "model"};
        static const std::set<std::string> image{
            "structured", "negative",     "steps",        "cfg",
            "sampler",    "scheduler",    "sigmas",       "eta",
            "s_noise",    "mu",           "std",          "alpha",
            "denoise",    "encoder_mode", "init_png",     "noise_mask_png",
            "snapback",   "mask_png",     "mask_channel", "change_threshold",
            "blur",       "feather",      "shade_match", "cache_threshold"};
        require(body.is_object(), "Expected an object");
        if (op == Operation::relate) relationship_request(body);
        if (op == Operation::ground) {
            require(body.contains("reference_png") && body["reference_png"].is_string() &&
                        body.size() == 1 + body.count("targets"), "Supply one PNG and optional targets");
            const auto targets = body.value("targets", Json::array());
            require(targets.is_array() && targets.size() <= 32, "Use up to 32 targets");
            for (const auto& item : targets) {
                const auto& text = item.get_ref<const std::string&>();
                require(!text.empty() && text.size() <= 512 && text.find("<|") == text.npos,
                        "Invalid target description");
            }
            body.erase("targets");
            body["prompt"] = targets.dump();
            body["mode"] = "speed";
        }
        for (auto& [k, v] : body.items())
            require(common.contains(k) || (op == Operation::image && image.contains(k)), "Unsupported field");
        const auto& model = model_profile(body.value("model", std::string(default_model.id)));
        require(op == Operation::image || model.caption != Caption::none, "Prompt tools unavailable for this model");
        require(model.layout != LayoutSupport::none || !body.contains("structured"), "Layouts unavailable for this model");
        require(model.studio_references || (!body.contains("reference_png") && !body.contains("init_png") &&
                !body.contains("mask_png") && !body.contains("noise_mask_png")), "This model only supports text to image");
        require(op != Operation::enhance || model.caption == Caption::description || !cfg.lora.empty(),
                "Magic Prompt is disabled");
        require(body.contains("prompt") != body.contains("structured"), "Supply a prompt or a layout");
        if (body.contains("negative")) {
            const auto& negative = body.at("negative").get_ref<const std::string&>();
            require(negative.find("<|im_start|>") == negative.npos, "Raw chat prompts are disabled");
        }
        if (body.contains("prompt")) {
            const auto& p = body.at("prompt").get_ref<const std::string&>();
            require(op != Operation::image || p.find("<|im_start|>") == p.npos, "Raw chat prompts are disabled");
            require(p.find_first_not_of(" \n\r\t") != p.npos, "Enter a prompt");
        } else {
            auto& layout = body.at("structured");
            require(layout.is_object(), "Invalid layout");
            for (auto side : {"width", "height"})
                if (layout.contains(side)) {
                    require(!body.contains(side) || body[side] == layout[side],
                            "Layout dimensions must match");
                    body[side] = layout[side];
                }
        }
        // Older Studio clients can carry an img2img schedule into a fresh
        // render. Without an initial latent that tail starts at the wrong noise level.
        if (op == Operation::image && !body.contains("init_png") && body.contains("denoise") &&
            body["denoise"].is_number() && body["denoise"] > 0 && body["denoise"] < 1)
            body["denoise"] = 1;
        body["name"] = "image";
        if (!body.contains("mode"))
            body["mode"] = "quality";
        if (!body.contains("seed")) {
            uint64_t seed;
            require(::getrandom(&seed, sizeof seed, 0) == sizeof seed, "Cannot generate seed");
            body["seed"] = std::to_string(seed);
        }
        auto& seed = body.at("seed");
        if (seed.is_number_unsigned())
            seed = std::to_string(seed.get<uint64_t>());
        require(seed.is_string() && seed.get_ref<const std::string&>().size() <= 20, "Invalid seed");
        auto store = [&](const Json& data, const fs::path& path) {
            auto bytes = upload_bytes(data);
            spool_upload(path,bytes);
        };
        for (std::string field : {"reference", "init", "mask", "noise_mask"}) {
            auto k = field + "_png";
            if (!body.contains(k))
                continue;
            const auto& upload = body.at(k);
            if (field == "reference" && upload.is_array()) {
                require(upload.size() && upload.size() <= size_t(model.studio_references), "Invalid reference count");
                for (size_t i = 0; i < upload.size(); ++i) {
                    auto name = field + "-" + std::to_string(i) + ".pixels";
                    store(upload[i], dir / name);
                    body[field].push_back(name);
                }
            } else {
                store(upload, dir / (field + ".pixels"));
                body[field] = field + ".pixels";
            }
            body.erase(k);
        }
        prepare(body, cfg, true);
    }
    void prepare(const Json& body, const Config& cfg, bool validate_prompt) {
        auto data = "[" + body.dump() + "]";
        require(data.size() <= 1u << 20, "Job exceeds 1 MiB");
        hash = sha256_hex(sha256_bytes({reinterpret_cast<const uint8_t*>(data.data()), data.size()}));
        auto jobs = parse_jobs(data, dir);
        jobs.at(0).studio_uploads = true;
        // Base Qwen jobs have their own chat context and no DiT prompt budget.
        if (validate_prompt && op != Operation::ground && op != Operation::relate)
            generate(cfg.manifest, "", {}, jobs, hash, true, {}, true);
        if (cfg.uses_worker()) {
            std::ofstream out(dir / "job.json", std::ios::binary);
            out << data;
            out.close();
            require(bool(out), "Cannot save private request");
        }
        request = std::move(jobs.front());
    }
};

Json parse(const std::string& input) {
    using Event = Json::parse_event_t;
    std::vector<std::set<std::string>> keys;
    size_t values = 0;
    // Count containers and scalars. A single upload can be large, but its
    // JSON structure is small even with 256 detailed layout elements.
    return Json::parse(input, [&](int depth, Event event, Json& value) {
        if (event == Event::object_start || event == Event::array_start || event == Event::value)
            require(depth <= 32 && ++values <= 65536, "JSON structure exceeds limits");
        if (event == Event::object_start || event == Event::array_start)
            require(depth < 32, "JSON nesting exceeds 32 levels");
        if (event == Event::object_start)
            keys.emplace_back();
        else if (event == Event::object_end)
            keys.pop_back();
        else if (event == Event::key)
            require(keys.back().insert(value.get_ref<const std::string&>()).second, "Duplicate JSON field");
        return true;
    });
}

Response json(unsigned code, const Json& value) {
    return {code, value.dump()};
}
Response error(unsigned code, const char* message) {
    return json(code, {{"error", message}});
}

std::string read_result(const std::filesystem::path& path) {
    return read_regular_file_bounded(path, (path.extension() == ".png" ? 64u : 32u) << 20);
}

void finish(Json& status, const fs::path& dir, Operation op) {
    auto report = Json::parse(read_result(dir / "report.json"));
    require(report.at("complete") == true, "Incomplete job");
    status["preflight_ms"] = report.at("preflight_ms");
    if (op != Operation::image) {
        for (auto name : {"passes", "drafter", "draft_model", "weights_reused", "text_precision", "load_ms"})
            status[name] = report.at(name);
        auto caption = read_result(dir / "caption.json");
        if (op == Operation::ground)
            status["regions"] = Json::parse(caption);
        else if (op == Operation::relate)
            status["descriptions"] = Json::parse(caption);
        else
            status["caption"] = std::move(caption);
        status["render_s"] = report.at("total_ms").get<double>() / 1000;
    } else {
        const auto& row = report.at("results").at(0);
        require(row.at("name") == "image" && fs::is_regular_file(dir / "0-image.png"), "Incomplete PNG");
        status["image"] = "/v1/images/" + status.at("id").get<std::string>() + ".png";
        status["width"] = row.at("width");
        status["height"] = row.at("height");
        status["render_s"] = row.at("through_png_s");
        for (auto k : {"magic_resident_bytes", "image_weights_reused", "mode_switched",
                       "encoder_weights_reused", "encoder_resident"})
            status[k] = report.at(k);
        for (auto k : {"dit_load_ms", "encoder_ms", "conditioning_reused", "h2d_bytes", "vae_tiles",
                       "vae_workspace_pixels", "encoder_cached_bytes", "encoder_evicted_bytes", "peak_device_bytes"})
            status[k] = row.at(k);
        for (auto k : {"profile", "precision", "approximations", "full_network", "skipped_blocks",
                       "cache_threshold", "cache_probes", "cache_scores", "cache_reused",
                       "int8_attention_blocks", "fused_norm_blocks", "staged_qk_steps",
                       "reference_cache_hits", "residual_cache_hits", "residual_predictions", "reference_cache_bytes",
                       "reference_rows", "references_scaled", "vae_cache_hits", "cache_hits", "modulation_hits",
                       "predicted_blocks", "int8_steps", "transformer_blocks", "denoiser_calls"})
            if (row.contains(k)) status[k] = row.at(k);
    }
}

// A dedicated GPU runs directly on the server thread pool's single inference
// thread. Shared hosts may wrap a second invocation of this same executable
// in a lease. Closing its private socket ends the driver lifetime as well.
Residency execute(StudioSession& session, const Config& cfg, Request& req, const std::string& hash,
                  const fs::path& out, Operation op, const Observer& observer) {
    ObserveJob observation(observer);
    try {
        ObserveJob::report(Phase::loading);
        if (op != Operation::image) {
            MagicOptions options;
            options.grounding = op == Operation::ground;
            options.relationship = op == Operation::relate;
            options.flux_caption = op == Operation::enhance && model_profile(req.model).caption == Caption::description;
            if (options.flux_caption) options.max_length = 420;
            if (options.relationship) options.max_length = 256;
            options.prompt = req.prompt;
            options.mode = req.mode;
            options.seed = req.seed;
            options.width = req.sampling.width;
            options.height = req.sampling.height;
            options.images = req.reference;
            options.studio_uploads = req.studio_uploads;
            options.temperature = 0;
            if (!options.base_model() && !cfg.draft.empty() && options.images.size() <= 1) {
                options.dflash = cfg.draft;
                options.draft = "hybrid";
            }
            session.enhance(out, options);
        } else
            session.render(out, std::move(req), hash);
    } catch (const Cancelled&) {
        // The parent owns the cancellation state and private output cleanup.
    }
    return session.info();
}

ssize_t receive(int fd, void* data, size_t n) {
    ssize_t count;
    do {
        count = ::recv(fd, data, n, MSG_TRUNC);
    } while (count < 0 && errno == EINTR);
    return count;
}

// SOCK_SEQPACKET must send one complete record. Retry only an interrupted send.
template<class T>
bool send_worker_reply(const T& packet) {
    ssize_t count;
    do {
        count = ::send(STDIN_FILENO, &packet, sizeof packet, MSG_NOSIGNAL);
    } while (count < 0 && errno == EINTR);
    return count == ssize_t(sizeof packet);
}

int guarded_loop(const Config& cfg) {
    ::alarm(1200);
    StudioSession session(cfg.manifest, cfg.kernels, cfg.lora);
    ::alarm(0);
    for (;;) {
        char packet[33];
        auto n = receive(STDIN_FILENO, packet, sizeof packet);
        if (!n)
            return 0;
        // The worker may remain idle indefinitely. Bound each operation independently.
        ::alarm(1200);
        if (n > 1 && size_t(n) <= sizeof packet && (*packet == 'S' || *packet == 'Q')) {
            const auto& model = model_profile(std::string_view(packet + 1, n - 1));
            session.preload(*packet == 'S', cfg.draft, model.family);
            const auto info = session.info();
            ::alarm(0);
            if (!send_worker_reply(info))
                return 1;
            continue;
        }
        require(n == sizeof packet && (packet[0] == 'E' || packet[0] == 'I' || packet[0] == 'G' || packet[0] == 'R'), "Invalid session packet");
        std::string id(packet + 1, 32);
        require(id.find_first_not_of("0123456789abcdef") == id.npos, "Invalid job ID");
        const auto dir = cfg.output / (".request-" + id);
        auto data = read_input(dir / "job.json");
        auto jobs = parse_jobs(data, dir);
        jobs.at(0).studio_uploads = true;
        require(jobs.size() == 1 && jobs.front().name == "image" && jobs.front().magic_lora.empty(),
                "Expected one Studio request");
        auto hash = sha256_hex(sha256_bytes({reinterpret_cast<const uint8_t*>(data.data()), data.size()}));
        auto bytes =
            execute(session, cfg, jobs.front(), hash, dir / "result", Operation(packet[0]), [](Progress p) {
                char reply;
                require(send_worker_reply(p) &&
                            receive(STDIN_FILENO, &reply, 1) == 1 && (reply == '+' || reply == '-'),
                        "Lost GPU observer");
                return reply == '+';
            });
        ::alarm(0);
        if (!send_worker_reply(bytes))
            return 1;
    }
}

class Inference {
    const Config& cfg;
    std::optional<StudioSession> local;
    int socket = -1;
    pid_t pid = -1;

  public:
    explicit Inference(const Config& c) : cfg(c) {
        if (!cfg.uses_worker()) {
            local.emplace(cfg.manifest, cfg.kernels, cfg.lora);
            return;
        }
        std::vector<std::string> command{
            cfg.guard.string(),    "/proc/" + std::to_string(::getpid()) + "/exe",
            "studio-worker",       "--manifest",
            cfg.manifest.string(), "--output",
            cfg.output.string()};
        if (cfg.guard.empty())
            command.erase(command.begin());
        if (!cfg.lora.empty())
            command.insert(command.end(), {"--magic-lora", cfg.lora.string()});
        if (!cfg.draft.empty())
            command.insert(command.end(), {"--magic-dflash", cfg.draft.string()});
        if (cfg.kernels != "@embedded")
            command.insert(command.end(), {"--kernels", cfg.kernels});
        std::vector<char*> args;
        for (auto& s : command)
            args.push_back(s.data());
        args.push_back(nullptr);
        int pair[2];
        require(!::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair), "Session socket failed");
        posix_spawn_file_actions_t actions;
        int rc = ::posix_spawn_file_actions_init(&actions);
        if (!rc) {
            rc = ::posix_spawn_file_actions_adddup2(&actions, pair[1], STDIN_FILENO);
            if (!rc)
                rc = ::posix_spawn_file_actions_addclosefrom_np(&actions, 3);
            posix_spawnattr_t attr;
            if (!rc && !(rc = ::posix_spawnattr_init(&attr))) {
                rc = ::posix_spawnattr_setpgroup(&attr, 0);
                if (!rc)
                    rc = ::posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
                if (!rc)
                    rc = ::posix_spawn(&pid, args[0], &actions, &attr, args.data(), environ);
                ::posix_spawnattr_destroy(&attr);
            }
            ::posix_spawn_file_actions_destroy(&actions);
        }
        ::close(pair[1]);
        if (rc) {
            ::close(pair[0]);
            throw std::runtime_error("Cannot launch GPU guard");
        }
        socket = pair[0];
    }
    Inference(const Inference&) = delete;
    ~Inference() { close(); }
    bool close() {
        if (socket < 0)
            return true;
        ::close(socket);
        socket = -1;
        int status = 0;
        auto wait_for_exit = [&](auto duration) {
            const auto deadline = Timer::now() + duration;
            for (;;) {
                auto rc = ::waitpid(pid, &status, WNOHANG);
                if (rc == pid || (rc < 0 && errno != EINTR))
                    return rc;
                if (Timer::now() >= deadline)
                    return pid_t{0};
                std::this_thread::sleep_for(10ms);
            }
        };
        auto rc = wait_for_exit(5s);
        if (rc != 0)
            return rc == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
        ::kill(-pid, SIGTERM);
        if (wait_for_exit(3s) == 0) {
            ::kill(-pid, SIGKILL);
            while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        }
        return false;
    }

    // The guard itself may stall before exec. Bound the entire exchange,
    // including progress acknowledgements, independently of the worker alarm.
    void wait_socket(short events, Timer::time_point deadline) const {
        while (!stop_requested() && Timer::now() < deadline) {
            pollfd p{socket, events, 0};
            int rc = ::poll(&p, 1, 200);
            if (rc > 0) {
                if (p.revents & events) return;
                break;
            }
            if (rc < 0 && errno != EINTR) break;
        }
        throw std::runtime_error("GPU session interrupted or timed out");
    }
    // SOCK_SEQPACKET preserves message boundaries. Each progress update
    // receives one continue/cancel reply before the next GPU operation.
    Residency exchange(std::string_view packet, const Observer& observer = {}) {
        static_assert(sizeof(Progress) < sizeof(Residency));
        auto deadline = Timer::now() + 1200s;
        auto send_packet = [&](std::string_view message) {
            for (;;) {
                wait_socket(POLLOUT, deadline);
                auto n = ::send(socket, message.data(), message.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
                if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
                if (n != ssize_t(message.size())) throw std::runtime_error("GPU dispatch failed");
                return;
            }
        };
        send_packet(packet);
        for (;;) {
            Residency info;
            wait_socket(POLLIN, deadline);
            auto size = ::recv(socket, &info, sizeof info, MSG_TRUNC | MSG_DONTWAIT);
            if (size < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (size == sizeof info)
                return info;
            require(size == sizeof(Progress) && observer, "Isolated GPU session failed");
            Progress p;
            std::memcpy(&p, static_cast<const void*>(&info), sizeof p);
            const char reply = observer(p) ? '+' : '-';
            send_packet({&reply, 1});
        }
    }
    Residency run(Job& job, const Observer& observer) {
        if (local)
            return execute(*local, cfg, job.request, job.hash, job.dir / "result", job.op, observer);
        return exchange(char(job.op) + job.id, observer);
    }
    Residency preload(bool speed, Family family) {
        if (!local)
            return exchange(std::string(speed ? "S" : "Q") + model_profile(family).id);
        local->preload(speed, cfg.draft, family);
        return local->info();
    }
};

// zeInit can retain a render node until process exit, even without a context.
// Probe before the first Studio thread starts. A host lease must see an idle
// server after the probe, including while the CPU gallery worker is active.
Json probe_hardware() {
    auto describe = [](GpuSupport hw) {
        return Json{{"support_tier", hw.tier}, {"support_reason", hw.reason}, {"gpu_arch", hw.arch}};
    };
    int pair[2];
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair))
        return describe({});
    auto pid = ::fork();
    if (pid == 0) {
        ::close(pair[0]);
        try {
            Json result;
            try {
                auto devices = L0Runtime::probe_devices();
                result = describe(devices.empty() ? GpuSupport{} : devices.front().support);
            } catch (const std::exception& e) {
                result = describe({"", "unsupported", e.what()});
            }
            auto message = result.dump();
            ::send(pair[1], message.data(), message.size(), MSG_NOSIGNAL);
        } catch (...) {
            // Search and gallery access remain available without a GPU.
        }
        ::_exit(0);
    }
    ::close(pair[1]);
    if (pid < 0) {
        ::close(pair[0]);
        return describe({});
    }
    pollfd channel{pair[0], POLLIN, 0};
    char data[1024];
    const auto deadline = Timer::now() + 5s;
    ssize_t n = -1;
    while (!stop_requested()) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Timer::now()).count();
        if (ms <= 0) break;
        auto ready = ::poll(&channel, 1, int(ms));
        if (ready == 0) break;
        if (ready > 0) n = ::recv(pair[0], data, sizeof data, MSG_DONTWAIT | MSG_TRUNC);
        if (n >= 0 || errno != EINTR) break;
    }
    ::close(pair[0]);
    if (n < 0)
        ::kill(pid, SIGKILL);
    while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
    if (n <= 0 || size_t(n) > sizeof data)
        return describe({});
    return Json::parse(data, data + n);
}

// A single worker owns all Level Zero objects. It never waits for HTTP
// while running a job. Shutdown drains accepted work before exit.
class Engine {
    Config cfg;
    Gallery gallery;
    std::mutex mutex;
    std::mutex admission;
    std::condition_variable changed;
    static constexpr size_t capacity = 16;
    std::deque<std::unique_ptr<Job>> pending;
    std::string active;
    Timer::time_point started;
    // Keep only terminal jobs in the eviction list. Even a long-running
    // job survives repeated submit/cancel cycles in the waiting queue.
    std::deque<std::string> history;
    std::map<std::string, Json> jobs;
    bool stopping = false, busy = false, unload = false, control_in_flight = false;
    Residency retained;
    bool released = true, sleeping = false, waiting_for_gpu = false;
    Family load_family = default_model.family;
    std::string loading, last_error;
    const Json hardware = probe_hardware();
    std::thread worker;
    // Keep filesystem probes independent from queue and GPU state.
    std::mutex discovery_mutex;
    DiscoveryTimes discovery;
    std::set<Family> present;

    std::set<Family> installed_models() {
        std::lock_guard lock(discovery_mutex);
        if (discovery_changed(discovery)) {
            DiscoveryTimes next;
            std::set<Family> found;
            for (const auto& model : models)
                if (installed(model,cfg.manifest,&next)) found.insert(model.family);
            discovery.swap(next);
            present.swap(found);
        }
        return present;
    }

    void archive(const std::string& id) {
        history.push_front(id);
        if (history.size() > 128) {
            jobs.erase(history.back());
            history.pop_back();
        }
    }

    Json snapshot(const std::string& id) const {
        auto row = jobs.at(id);
        if (id == active)
            row["elapsed_s"] = std::chrono::duration<double>(Timer::now() - started).count();
        if (row.at("state") == "queued") {
            size_t pos = 0;
            for (const auto& job : pending) {
                ++pos;
                if (job->id == id)
                    break;
            }
            row["position"] = pos;
        }
        return row;
    }

    Json queue(Json gallery_status) const {
        Json waiting = Json::array(), recent = Json::array();
        for (const auto& job : pending)
            waiting.push_back(snapshot(job->id));
        for (const auto& id : history) {
            const auto& job = jobs.at(id);
            Json summary;
            for (auto k : {"id", "state", "mode", "model", "decode_mode", "prompt", "seed", "width", "height",
                           "elapsed_s", "image", "error"})
                if (job.contains(k))
                    summary[k] = job[k];
            recent.push_back(std::move(summary));
            if (recent.size() == 16)
                break;
        }
        return {{"capacity", capacity},
                {"gallery", std::move(gallery_status)},
                {"waiting_for_gpu", waiting_for_gpu},
                {"running", active.empty() ? Json(nullptr) : snapshot(active)},
                {"pending", std::move(waiting)},
                {"recent", std::move(recent)}};
    }

    Response cancel(std::string_view path, const Json& body) {
        require(body.is_object() && body.empty(), "Send an empty object");
        std::unique_lock lock(mutex);
        auto remove = [&](auto it) {
            auto job = std::move(*it);
            pending.erase(it);
            if (pending.empty())
                waiting_for_gpu = false;
            changed.notify_all();
            jobs.at(job->id)["state"] = "cancelled";
            archive(job->id);
            busy = !active.empty() || !pending.empty() || !loading.empty();
        };
        if (path == "/v1/queue/clear") {
            const size_t count = pending.size();
            while (!pending.empty())
                remove(pending.begin());
            return json(200, {{"cancelled", count}});
        }
        path.remove_prefix(std::string_view("/v1/images/").size());
        path.remove_suffix(std::string_view("/cancel").size());
        auto it = jobs.find(std::string(path));
        if (it == jobs.end())
            return error(404, "Unknown job");
        auto& row = it->second;
        if (row["state"] == "queued") {
            auto entry = std::find_if(pending.begin(), pending.end(),
                                      [&](const auto& job) { return job->id == path; });
            if (entry == pending.end()) return error(409, "Job no longer pending");
            remove(entry);
        } else if (row["state"] == "running" || row["state"] == "cancelling") {
            row["state"] = "cancelling";
            return json(202, row);
        } else if (row["state"] != "cancelled")
            return error(409, "Job has already finished");
        return json(200, row);
    }

    bool report(Progress p) {
        static constexpr std::array phases{"loading", "encoding", "sampling", "decoding",
                                           "saving",  "prefill",  "enhancing"};
        std::lock_guard lock(mutex);
        auto& row = jobs.at(active);
        if (row["state"] == "cancelling")
            return false;
        row["progress"] = {
            {"phase", phases.at(size_t(p.phase))}, {"step", p.step}, {"total", p.total}, {"pass", p.pass}};
        return true;
    }

    Json health() const {
        return {{"status", "ok"},
                {"support_tier",hardware.at("support_tier")},
                {"support_reason",hardware.at("support_reason")},
                {"gpu_arch",hardware.at("gpu_arch")},
                {"busy", busy && !waiting_for_gpu},
                {"waiting_for_gpu", waiting_for_gpu},
                {"pending", pending.size()},
                {"sleeping", sleeping},
                {"loading", loading},
                {"mode", retained.mode == 2   ? "speed"
                         : retained.mode == 1 ? "quality"
                                              : "none"},
                {"model", retained.mode ? model_profile(retained.family).id : "none"},
                {"image_resident_bytes", retained.image},
                {"encoder_resident_bytes", retained.encoder},
                {"magic_resident_bytes", retained.magic},
                {"resident_bytes", retained.image + retained.magic},
                {"isolated", cfg.uses_worker()},
                {"last_error", last_error}};
    }

    void run() {
        std::optional<Inference> session;
        Timer::time_point expires{};
        auto release = [&] {
            gallery.close_index();
            const bool ok = !session || session->close();
            session.reset();
            return ok;
        };
        std::unique_lock lock(mutex);
        for (;;) {
            if (unload) {
                lock.unlock();
                bool ok = release();
                lock.lock();
                released = ok;
                if (released)
                    last_error.clear();
                retained = {};
                unload = false;
                changed.notify_all();
            }
            if (pending.empty() && loading.empty()) {
                if (stopping)
                    break;
                if (!sleeping && gallery.pending() && (!session || Timer::now() < expires)) {
                    // Index one file at a time, yielding between images to renders, sleep
                    // and lease revocation. Never acquire a new GPU lease for indexing.
                    const bool gpu = session && cfg.gallery_gpu && retained.mode == 2 &&
                                     retained.image + retained.magic < (28ull << 30);
                    lock.unlock();
                    bool ok = true;
                    if (session && !cfg.check.empty()) {
                        try {
                            check_host(cfg);
                        } catch (...) {
                            ok = false;
                        }
                    }
                    if (ok)
                        gallery.index_next(gpu);
                    else
                        release();
                    lock.lock();
                    if (!ok)
                        retained = {};
                    continue;
                }
                if (gallery.index_open()) {
                    lock.unlock();
                    gallery.close_index();
                    lock.lock();
                    continue; // Recheck unload and work submitted during shutdown.
                }
                auto ready = [&] {
                    return stopping || !pending.empty() || unload || !loading.empty() ||
                           (!sleeping && gallery.pending() && !session);
                };
                if (!session || (cfg.idle < 0 && cfg.check.empty())) {
                    changed.wait(lock, ready);
                } else {
                    auto deadline = cfg.check.empty() ? expires : std::min(expires, Timer::now() + 5s);
                    if (changed.wait_until(lock, deadline, ready))
                        continue;
                    lock.unlock();
                    bool drop = Timer::now() >= expires;
                    if (!drop) {
                        try {
                            check_host(cfg);
                        } catch (...) {
                            drop = true;
                        }
                    }
                    const bool ok = !drop || release();
                    lock.lock();
                    if (drop)
                        retained = {};
                    if (!ok)
                        last_error = "GPU guard failed to release lease";
                }
                continue;
            }

            if (gallery.index_open()) {
                lock.unlock();
                gallery.close_index();
                lock.lock();
                continue; // A queued job may have been cancelled.
            }
            // Keep requests queued while another engine owns the device.
            // No GPU handle is held during the retry interval, so a text
            // service waiting for release can finish starting up.
            if (!pending.empty() && !cfg.check.empty()) {
                lock.unlock();
                bool admitted = false;
                try {
                    check_host(cfg);
                    admitted = true;
                } catch (const std::exception&) {
                    release();
                }
                lock.lock();
                if (!admitted) {
                    retained = {};
                    if (stopping)
                        break;
                    waiting_for_gpu = !pending.empty();
                    changed.wait_for(lock, 5s, [&] { return stopping || pending.empty() || unload; });
                    if (stopping)
                        break;
                    continue;
                }
                waiting_for_gpu = false;
                if (pending.empty() || unload)
                    continue;
            }

            std::unique_ptr<Job> job;
            if (!pending.empty()) {
                job = std::move(pending.front());
                pending.pop_front();
                active = job->id;
                started = Timer::now();
                jobs.at(active)["state"] = "running";
            }
            auto mode = loading;
            const auto family = load_family;
            lock.unlock();
            auto start = Timer::now();
            Residency next;
            std::string failure;
            Json status;
            bool cancelled = false, published = false;
            try {
                if (session && start >= expires)
                    require(release(), "GPU guard failed to release lease");
                if (!job)
                    check_host(cfg);
                if (!session)
                    session.emplace(cfg);
                if (job) {
                    next = session->run(*job, [this](Progress p) { return report(p); });
                    // Commit point. No result or caption is visible before a successful
                    // run, and an accepted cancellation always discards private output.
                    {
                        std::lock_guard publish(mutex);
                        auto& row = jobs.at(active);
                        cancelled = row["state"] == "cancelling";
                        if (!cancelled)
                            row["state"] = "finalizing";
                        status = row;
                    }
                    if (!cancelled) {
                        finish(status, job->dir / "result", job->op);
                        if (!job->studio.is_null()) {
                            std::ofstream out(job->dir / "result" / "studio.json");
                            out << job->studio.dump();
                            out.close();
                            require(bool(out), "Cannot save studio recipe");
                        }
                        fs::rename(job->dir / "result", cfg.output / job->id);
                        if (job->op == Operation::image) {
                            try {
                                gallery.add(job->id);
                            } catch (const std::exception& e) {
                                std::cerr << "Gallery registration failed: " << e.what() << '\n';
                            }
                        }
                        status["state"] = "complete";
                        std::lock_guard publish(mutex);
                        jobs.at(active) = std::move(status);
                        published = true;
                    }
                } else {
                    next = session->preload(mode == "speed", family);
                    require(next.image != 0, "Image preload failed");
                }
                expires =
                    cfg.idle < 0 ? Timer::time_point::max() : Timer::now() + std::chrono::seconds(cfg.idle);
                if (!cfg.idle || !(next.image || next.magic)) {
                    require(release(), "GPU guard failed to release lease");
                    next = {};
                }
            } catch (const std::exception& e) {
                release();
                next = {};
                std::cerr << "Studio GPU operation failed: " << e.what() << '\n';
                failure = "GPU operation failed. Check GPU availability and the engine log.";
            }
            job.reset();
            lock.lock();
            retained = next;
            last_error = failure;
            if (!active.empty()) {
                auto& row = jobs.at(active);
                if (row["state"] == "cancelling") {
                    row["state"] = "cancelled";
                } else if (!published && !failure.empty()) {
                    row["state"] = "failed";
                    row["error"] = failure;
                }
                row["elapsed_s"] = std::chrono::duration<double>(Timer::now() - start).count();
                archive(active);
                active.clear();
            }
            busy = !pending.empty();
            loading.clear();
            changed.notify_all();
        }
        lock.unlock();
        release();
    }

    Response control(std::string_view path, const Json& body, std::unique_lock<std::mutex>& gate) {
        const bool wake = path == "/v1/wake";
        const bool load = path == "/v1/load" || (wake && body.contains("mode"));
        require(body.is_object() && body.size() == size_t(load) + (load && body.contains("model")), "Invalid GPU control fields");
        std::string mode;
        auto family = default_model.family;
        if (load) {
            require(cfg.idle != 0, "Preloading requires persistent sessions");
            require(body.contains("mode") && (body["mode"] == "speed" || body["mode"] == "quality"),
                    "Choose speed or quality");
            family = model_profile(body.value("model", std::string(default_model.id))).family;
            mode = body["mode"];
        }
        std::unique_lock lock(mutex);
        if (busy || control_in_flight)
            return error(409, "GPU operation in progress");
        if (sleeping && load && !wake)
            return error(409, "GPU asleep. Wake the engine first.");
        control_in_flight = true;
        struct Reset {
            bool& flag;
            ~Reset() { flag = false; }
        } reset{control_in_flight};
        gate.unlock();
        if (load) {
            load_family = family;
            loading = mode;
            busy = true;
            changed.notify_all();
            changed.wait(lock, [&] { return loading.empty(); });
            if (!last_error.empty())
                return error(503, "GPU preload failed. Check availability and the engine log.");
            sleeping = false;
            return json(200, health());
        }
        if (wake) {
            sleeping = false;
            changed.notify_all();
            return json(200, health());
        }
        if (path == "/v1/sleep")
            sleeping = true;
        unload = true;
        changed.notify_all();
        changed.wait(lock, [&] { return !unload; });
        if (!released)
            return error(503, "GPU guard failed to release lease");
        return json(200, {{"status", sleeping ? "sleeping" : "released"}});
    }

    Response submit(Operation op, const std::string& data) {
        const bool language = op != Operation::image;
        auto body = parse(data);
        Json studio;
        if (!language && body.contains("studio")) {
            studio = std::move(body["studio"]);
            body.erase("studio");
            gallery.validate(studio);
        }
        size_t count = 1;
        if (body.contains("batch")) {
            require(!language && body["batch"].is_number_unsigned(), "Invalid batch");
            count = body["batch"].get<size_t>();
            require(count && count <= capacity, "Batch must contain 1 to 16 images");
            body.erase("batch");
        }
        {
            std::lock_guard lock(mutex);
            if (sleeping)
                return error(409, "GPU asleep. Wake the engine first.");
            if (control_in_flight || !loading.empty())
                return error(409, "GPU control in progress");
            if (pending.size() + !active.empty() + count > capacity)
                return error(429, "Queue full. Wait or remove a pending job.");
        }
        // Admission serializes submissions and control operations. Validate
        // the entire batch before making any part of it runnable.
        std::vector<std::unique_ptr<Job>> batch;
        for (size_t i = 0; i < count; ++i) {
            auto job = std::make_unique<Job>(cfg, op);
            if (!i) {
                job->validate(body, cfg);
            } else {
                body["seed"] = std::to_string(batch.front()->request.seed + i);
                // Only the seed changes. Give each job independent paths to the
                // same immutable uploads so cancellation can drop any job first.
                for (const auto& file : fs::directory_iterator(batch.front()->dir))
                    if (file.path().extension() == ".pixels") {
                        auto dest = job->dir / file.path().filename();
                        std::error_code ec;
                        fs::create_hard_link(file.path(), dest, ec);
                        if (ec == std::errc::cross_device_link || ec == std::errc::operation_not_permitted ||
                            ec == std::errc::operation_not_supported)
                            fs::copy_file(file.path(), dest);
                        else if (ec)
                            throw fs::filesystem_error("Cannot link input", file.path(), dest, ec);
                    }
                job->prepare(body, cfg, false);
            }
            job->studio = studio;
            batch.push_back(std::move(job));
        }
        std::lock_guard lock(mutex);
        Admission transaction(pending, jobs);
        Json accepted = Json::array();
        for (auto& job : batch) {
            const auto& r = job->request;
            auto prompt = op == Operation::relate ? std::string("Link layout objects") : r.prompt;
            if (prompt.size() > 180) {
                size_t n = 180;
                while (n && (uint8_t(prompt[n]) & 0xc0) == 0x80)
                    --n;
                prompt.resize(n);
                prompt += "…";
            }
            Json row = {{"id", job->id},
                        {"state", "queued"},
                        {"mode", op == Operation::relate ? "relate" : op == Operation::ground ? "ground" : language ? "magic" : r.mode},
                        {"seed", std::to_string(r.seed)},
                        {"prompt", prompt},
                        {"width", r.sampling.width},
                        {"height", r.sampling.height},
                        {"progress", {{"phase", "preparing"}, {"step", 0}, {"total", 0}, {"pass", 0}}}};
            if (!language) row["model"] = r.model;
            if (language)
                row["decode_mode"] = r.mode;
            transaction.append(std::move(job), std::move(row));
            accepted.push_back(snapshot(pending.back()->id));
        }
        auto reply = count == 1 ? json(202, accepted.front()) : json(202, {{"jobs", std::move(accepted)}});
        transaction.commit();
        busy = true;
        changed.notify_one();
        return reply;
    }

  public:
    explicit Engine(Config config)
        : cfg(std::move(config)), gallery(cfg.output, cfg.gallery_models, cfg.gallery_gpu, key()),
          busy(!cfg.preload.empty()), loading(cfg.preload),
          worker([this] { run(); }) {}
    ~Engine() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
            changed.notify_all();
        }
        worker.join();
    }
    Response handle(bool post, std::string_view path, const std::string& data) {
        if (path == "/v1/gallery" || path.starts_with("/v1/gallery/")) {
            try {
                auto route = path.substr(std::min(path.size(), std::string_view("/v1/gallery/").size()));
                auto body = post ? parse(data) : Json();
                std::unique_lock gate(admission, std::defer_lock);
                if (post && (route == "remove-reference" || route == "migrate")) {
                    gate.lock();
                    if (route == "migrate")
                        gallery.validate(body.at("recipe"));
                    std::lock_guard lock(mutex);
                    if (route == "remove-reference" && (!active.empty() || !pending.empty()))
                        return error(409, "Wait for the render queue to finish.");
                }
                if (post && route == "remove") {
                    auto id = body.at("id").get<std::string>();
                    std::lock_guard lock(mutex);
                    if (id == active && !active.empty())
                        return error(409, "Wait for the render to finish.");
                    auto response = gallery.handle(post, route, body, save_png);
                    if (response.code == 200) {
                        std::erase(history, id);
                        jobs.erase(id);
                    }
                    return response;
                }
                return gallery.handle(post, route, body, save_png);
            } catch (const std::invalid_argument& e) {
                return error(400, e.what());
            } catch (const Json::exception&) {
                return error(400, "Invalid gallery request");
            } catch (const std::exception&) {
                return error(400, "Gallery request failed. Check the input and server log.");
            }
        }
        if (post) {
            try {
                if (path == "/v1/queue/clear" ||
                    (path.starts_with("/v1/images/") && path.ends_with("/cancel") &&
                     path.size() ==
                         std::string_view("/v1/images/").size() + 32 + std::string_view("/cancel").size()))
                    return cancel(path, parse(data));
                // Serialize validation and GPU controls. Cancellation and
                // status polling can proceed during a large upload.
                std::unique_lock gate(admission);
                if (path == "/v1/relate") return submit(Operation::relate, data);
                if (path == "/v1/ground") return submit(Operation::ground, data);
                if (path == "/v1/expand") return submit(Operation::enhance, data);
                if (path == "/v1/images") return submit(Operation::image, data);
                if (path == "/v1/unload" || path == "/v1/sleep" || path == "/v1/load" || path == "/v1/wake")
                    return control(path, parse(data), gate);
            } catch (const fs::filesystem_error&) {
                return error(503, "Local storage unavailable");
            } catch (const std::out_of_range&) {
                return error(400, "Missing or invalid request field");
            } catch (const std::bad_alloc&) {
                return error(503, "Request memory unavailable");
            } catch (const std::exception& e) {
                std::string msg = e.what();
                if (msg.empty() || msg.size() > 220 || msg.find('/') != msg.npos || msg.starts_with("[json."))
                    return error(400, "Check the prompt, dimensions and fields");
                return error(400, e.what());
            }
            return error(404, "Not found");
        }
        if (path == "/" || path == "/layout" || path == "/gallery")
            return {200, std::string(embedded_asset("/index.html")), "text/html; charset=utf-8"};
        if (path.starts_with("/assets/") || path.starts_with("/licenses/")) {
            auto bytes = embedded_asset(path);
            if (!bytes.empty())
                return {200, std::string(bytes),
                        path.ends_with(".js")    ? "text/javascript"
                        : path.ends_with(".css") ? "text/css"
                                                 : "text/plain; charset=utf-8"};
        }
        if (path == "/v1/options") {
            Json options = {{"modes", {"quality", "speed"}}, {"magic_prompt", !cfg.lora.empty()}};
            const auto installed_set = installed_models();
            for (const auto& model : models) {
                if (!installed_set.contains(model.family)) continue;
                options["models"].push_back(model.id);
                auto& spec = options["model_profiles"][model.id];
                spec = {{"label", model.label}, {"steps", model.steps}, {"cfg", model.cfg}, {"scheduler", model.scheduler},
                        {"sampler", model.samplers.front()}, {"max_side", model.max_side},
                        {"max_references", model.studio_references}, {"guidance", model.guidance},
                        {"adaptive_cache", model.adaptive_cache},
                        {"speed_precision", model.speed_precision},
                        {"layout", model.layout == LayoutSupport::native ? "native" :
                                   model.layout == LayoutSupport::prompt ? "prompt" : "none"},
                        {"caption", model.caption == Caption::none ? "none" :
                                    model.caption == Caption::description ? "description" : "layout"}};
                for (auto v : model.samplers) spec["samplers"].push_back(v);
                for (auto v : model.schedulers) spec["schedulers"].push_back(v);
            }
            options["grounding"] = true;
            options["relationships"] = relationships;
            options["preload"] = cfg.preload;
            options["persistent"] = cfg.idle != 0;
            for (auto v : sampler_names)
                options["samplers"].push_back(v);
            for (auto v : scheduler_names)
                options["schedulers"].push_back(v);
            return json(200, options);
        }
        if (path == "/v1/queue") {
            auto status = gallery.status();
            std::lock_guard lock(mutex);
            return json(200, queue(std::move(status)));
        }
        if (path == "/health") {
            std::lock_guard lock(mutex);
            return json(200, health());
        }
        constexpr std::string_view prefix = "/v1/images/";
        if (path.starts_with(prefix)) {
            auto id = path.substr(prefix.size());
            bool png = id.ends_with(".png");
            if (png)
                id.remove_suffix(4);
            std::unique_lock lock(mutex);
            auto it = jobs.find(std::string(id));
            if (it != jobs.end()) {
                if (!png)
                    return json(200, snapshot(it->first));
                if (it->second.contains("image")) {
                    lock.unlock();
                    auto file = cfg.output / id / "0-image.png";
                    try {
                        return {200, read_result(file), "image/png", CachePolicy::PrivateRender};
                    } catch (const std::system_error& e) {
                        if (e.code() == std::errc::no_such_file_or_directory ||
                            e.code() == std::errc::too_many_symbolic_link_levels)
                            return error(410, "Image removed");
                        throw;
                    }
                }
            }
        }
        return error(404, "Not found");
    }
};
} // namespace

int serve(int argc, char** argv, bool worker) {
    auto config = configure(argc, argv);
    if (worker)
        return guarded_loop(config);
    install_server_signals();
    // A second server must not sweep live requests belonging to the first.
    struct Directory {
        int fd;
        ~Directory() { if (fd >= 0) ::close(fd); }
    } directory{::open(config.output.c_str(), O_DIRECTORY | O_CLOEXEC | O_RDONLY | O_NOFOLLOW)};
    require(directory.fd >= 0 && !::flock(directory.fd, LOCK_EX | LOCK_NB), "Studio output unavailable or in use");
    for (const auto& entry : fs::directory_iterator(config.output)) {
        const auto name = entry.path().filename().string();
        if (name.starts_with(".request-") && name.size() == 41 &&
            name.find_first_not_of("0123456789abcdef", 9) == name.npos &&
            fs::is_directory(entry.symlink_status()))
            fs::remove_all(entry.path());
    }
    auto port = config.port;
    Engine engine(std::move(config));
    return listen_local(port, [&](bool post, std::string_view path, const std::string& data) {
        return engine.handle(post, path, data);
    });
}
} // namespace xe2::imagegen
