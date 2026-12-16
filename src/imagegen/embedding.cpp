// SPDX-License-Identifier: Apache-2.0
// Retrieval protocol adapted from BetterSearch.
// See third_party/BetterSearch-LICENSE.txt and NOTICE.
#include "embedding.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include "gpu_support.hpp"
#include "vram_reserve.hpp"
#include <iostream>
#include <memory>
#include <cerrno>
#include <spawn.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <utility>
#ifdef XE_GEMMA
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#endif
namespace xe2::imagegen {
namespace fs = std::filesystem;
static void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

static constexpr size_t packet_limit = 8192;
static ssize_t send_frame(int fd, const void* data, size_t size) {
    ssize_t n;
    do {
        n = ::send(fd, data, size, MSG_NOSIGNAL);
    } while (n < 0 && errno == EINTR);
    return n;
}
static ssize_t receive_frame(int fd, void* data, size_t size) {
    ssize_t n;
    do {
        n = ::recv(fd, data, size, MSG_TRUNC);
    } while (n < 0 && errno == EINTR);
    return n;
}

#ifdef XE_GEMMA
static void pixels(llama_context* ctx, llama_model* model, mtmd_context* vision, const char* file) {
    auto input = mtmd_helper_bitmap_init_from_file(vision, file, false, mtmd_helper_init_opt_default());
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(input.bitmap, mtmd_bitmap_free);
    check(bitmap != nullptr, "Cannot load gallery image");
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(),
                                                                                 mtmd_input_chunks_free);
    mtmd_input_part part{nullptr, bitmap.get()};
    const mtmd_input_part* parts[]{&part};
    check(!mtmd_tokenize_from_parts(vision, chunks.get(), parts, 1, true), "Image preprocessing failed");
    auto* batch = llama_batch_ext_init(ctx);
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> owner(batch, llama_batch_ext_free);
    std::vector<std::vector<float>> storage;
    llama_pos pos = 0;
    auto add = [&](int i) {
        check(i >= 0 && pos < 1024, "Image token limit exceeded");
        llama_batch_ext_set_pos(batch, i, &pos);
        llama_batch_ext_set_output_embd(batch, i, true);
        ++pos;
    };
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        auto* c = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n;
            const auto* ids = mtmd_input_chunk_get_tokens_text(c, &n);
            for (size_t j = 0; j < n; ++j)
                add(llama_batch_ext_add_token(batch, 0, ids[j]));
        } else {
            check(mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE &&
                      !mtmd_encode_chunk(vision, c),
                  "Vision encoding failed");
            const auto n = mtmd_input_chunk_get_n_tokens(c);
            const size_t width = llama_model_n_embd_inp(model);
            auto* start = mtmd_get_output_embd(vision);
            storage.emplace_back(start, start + n * width);
            for (size_t j = 0; j < n; ++j)
                add(llama_batch_ext_add_embd(batch, 0, {storage.back().data() + j * width, 1, width}));
        }
    }
    check(!llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch), "Image embedding failed");
}
static void query(llama_context* ctx, llama_model* model, const std::string& input) {
    auto text = "task: search result | query: " + input;
    std::vector<llama_token> ids(1024);
    int n = llama_tokenize(llama_model_get_vocab(model), text.data(), text.size(), ids.data(), ids.size(),
                           true, false);
    check(n > 0, "Search query too long");
    auto batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        batch.token[i] = ids[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    const int rc = llama_model_has_encoder(model) ? llama_encode(ctx, batch) : llama_decode(ctx, batch);
    llama_batch_free(batch);
    check(!rc, "Text embedding failed");
}
int gallery_worker(const fs::path& dir, std::string mode) {
    const bool gpu = mode == "b70";
    check(gpu || mode == "cpu" || mode == "query", "Unknown embedding mode");
    if (!gpu)
        ::setenv("VK_DRIVER_FILES", "/dev/null", 1);
    auto log = [](ggml_log_level level, const char* text, void*) {
        if (level >= GGML_LOG_LEVEL_WARN)
            std::cerr << text;
    };
    llama_log_set(log, nullptr);
    mtmd_helper_log_set(log, nullptr);
    verify_gallery_models(dir);
    llama_backend_init();
    struct Backend {
        ~Backend() { llama_backend_free(); }
    } backend;
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (gpu) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto* d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU)
                continue;
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(d, &props);
            if (!props.device_id)
                continue;
            const auto pci = fs::path("/sys/bus/pci/devices") / props.device_id;
            unsigned vendor = 0, device = 0;
            if (!(std::ifstream(pci / "vendor") >> std::hex >> vendor) ||
                !(std::ifstream(pci / "device") >> std::hex >> device)) continue;
            const auto hw = battlemage(vendor,device);
            if (hw.supported()) {
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(d,&free,&total);
                const auto need = fs::file_size(dir / "embeddinggemma-2-BF16.gguf") +
                                  fs::file_size(dir / "mmproj-embeddinggemma-2-BF16.gguf") + vram_reserve_bytes();
                if (free < need || total < need) continue;
                std::cerr << "Gallery Vulkan: " << props.description << " PCI " << props.device_id << " "
                          << hw.arch << ' ' << hw.tier << '\n';
                devices[0] = d;
                break;
            }
        }
        check(devices[0], "No Battlemage Vulkan device with sufficient free memory");
    }
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = gpu ? 999 : 0;
    auto* model = llama_model_load_from_file((dir / "embeddinggemma-2-BF16.gguf").c_str(), mp);
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_owner(model, llama_model_free);
    check(model && llama_model_n_embd_out(model) == 768, "Expected EmbeddingGemma 2");
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 1024;
    cp.n_seq_max = 1;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    cp.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = gpu;
    cp.n_threads = cp.n_threads_batch = 4;
    auto* ctx = llama_init_from_model(model, cp);
    std::unique_ptr<llama_context, decltype(&llama_free)> context_owner(ctx, llama_free);
    check(ctx, "Cannot create embedding context");
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision(nullptr, mtmd_free);
    if (mode != "query") {
        auto vp = mtmd_context_params_default();
        vp.use_gpu = gpu;
        vp.device = devices[0];
        vp.n_threads = 4;
        vp.warmup = false;
        vp.image_max_tokens = 280;
        vision.reset(mtmd_init_from_file((dir / "mmproj-embeddinggemma-2-BF16.gguf").c_str(), model, vp));
        check(vision != nullptr, "Cannot load EmbeddingGemma 2 projector");
    }
    char data[packet_limit];
    for (;;) {
        auto n = receive_frame(0, data, sizeof data);
        if (n <= 0) break;
        Vector768 output{};
        try {
            check(size_t(n) < sizeof data, "Gallery request too large");
            data[n] = 0;
            llama_memory_clear(llama_get_memory(ctx), true);
            if (vision)
                pixels(ctx, model, vision.get(), data);
            else
                query(ctx, model, data);
            const auto* raw = llama_get_embeddings_seq(ctx, 0);
            check(raw, "No pooled embedding");
            double norm = 0;
            for (size_t i = 0; i < output.size(); ++i)
                norm += double(raw[i]) * raw[i];
            check(std::isfinite(norm) && norm > 1e-12, "Invalid embedding");
            for (size_t i = 0; i < output.size(); ++i)
                output[i] = raw[i] / std::sqrt(norm);
        } catch (const std::exception& e) {
            std::cerr << "Gallery embedding failed: " << e.what() << '\n';
            if (send_frame(0, "!", 1) != 1) break;
            continue;
        }
        if (send_frame(0, output.data(), sizeof output) != sizeof output) break;
    }
    return 0;
}
#else
int gallery_worker(const fs::path&, std::string) {
    throw std::runtime_error("Build with XE_GEMMA_SOURCE for semantic search");
}
#endif

Embedder::~Embedder() { close(); }
void Embedder::close() {
    if (fd < 0)
        return;
    ::close(fd);
    fd = -1;
    const auto child = std::exchange(pid, -1);
    if (child <= 0) return;
    for (int i = 0; i < 100; ++i) {
        auto rc = ::waitpid(child, nullptr, WNOHANG);
        if (rc == child || (rc < 0 && errno != EINTR))
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ::kill(child, SIGKILL);
    while (::waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
    }
}
Vector768 Embedder::encode(const fs::path& models, std::string mode, std::string input) {
    check(!input.empty() && input.size() < packet_limit && input.find('\0') == input.npos,
          "Invalid embedding request");
    if (fd < 0) {
        int pair[2];
        check(!::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair), "Gallery socket failed");
        std::string exe = "/proc/self/exe", cmd = "gallery-worker", dir = models.string();
        char* args[] = {exe.data(), cmd.data(), dir.data(), mode.data(), nullptr};
        posix_spawn_file_actions_t actions;
        int rc = posix_spawn_file_actions_init(&actions);
        if (!rc) {
            rc = posix_spawn_file_actions_adddup2(&actions, pair[1], 0);
            if (!rc)
                rc = posix_spawn_file_actions_addclosefrom_np(&actions, 3);
            if (!rc)
                rc = posix_spawn(&pid, exe.c_str(), &actions, nullptr, args, environ);
            posix_spawn_file_actions_destroy(&actions);
        }
        ::close(pair[1]);
        if (rc) {
            ::close(pair[0]);
            throw std::runtime_error("Cannot launch gallery worker");
        }
        fd = pair[0];
        timeval limit{30, 0};
        if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit) ||
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof limit)) {
            close();
            throw std::runtime_error("Cannot bound embedding I/O");
        }
    }
    Vector768 v{};
    auto n = send_frame(fd, input.data(), input.size()) == ssize_t(input.size())
                 ? receive_frame(fd, v.data(), sizeof v) : -1;
    if (n == 1 && *reinterpret_cast<const char*>(v.data()) == '!')
        throw std::runtime_error("Embedding request rejected");
    if (n != sizeof v) {
        close();
        throw std::runtime_error("Embedding worker failed");
    }
    return v;
}
} // namespace xe2::imagegen
