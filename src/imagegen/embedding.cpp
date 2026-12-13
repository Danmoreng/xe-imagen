// SPDX-License-Identifier: Apache-2.0
// Retrieval protocol adapted from BetterSearch.
// See third_party/BetterSearch-LICENSE.txt and NOTICE.
#include "embedding.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <spawn.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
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
    llama_backend_init();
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
            std::string vendor, device;
            std::ifstream(pci / "vendor") >> vendor;
            std::ifstream(pci / "device") >> device;
            if (vendor == "0x8086" && device == "0xe223") {
                std::cerr << "Gallery Vulkan: " << props.description << " PCI " << props.device_id << " "
                          << device << '\n';
                devices[0] = d;
                break;
            }
        }
        check(devices[0], "No B70 Vulkan device");
    }
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = gpu ? 999 : 0;
    auto* model = llama_model_load_from_file((dir / "embeddinggemma-2-BF16.gguf").c_str(), mp);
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
    check(ctx, "Cannot create embedding context");
    mtmd_context* vision = nullptr;
    if (mode != "query") {
        auto vp = mtmd_context_params_default();
        vp.use_gpu = gpu;
        vp.device = devices[0];
        vp.n_threads = 4;
        vp.warmup = false;
        vp.image_max_tokens = 280;
        vision = mtmd_init_from_file((dir / "mmproj-embeddinggemma-2-BF16.gguf").c_str(), model, vp);
        check(vision, "Cannot load EmbeddingGemma 2 projector");
    }
    char data[8192];
    for (;;) {
        auto n = ::recv(0, data, sizeof data, MSG_TRUNC);
        if (n <= 0 || size_t(n) >= sizeof data)
            break;
        data[n] = 0;
        llama_memory_clear(llama_get_memory(ctx), true);
        if (vision)
            pixels(ctx, model, vision, data);
        else
            query(ctx, model, data);
        const auto* raw = llama_get_embeddings_seq(ctx, 0);
        check(raw, "No pooled embedding");
        Vector768 output{};
        double norm = 0;
        for (size_t i = 0; i < output.size(); ++i)
            norm += double(raw[i]) * raw[i];
        check(std::isfinite(norm) && norm > 1e-12, "Invalid embedding");
        for (size_t i = 0; i < output.size(); ++i)
            output[i] = raw[i] / std::sqrt(norm);
        if (::send(0, output.data(), sizeof output, MSG_NOSIGNAL) != sizeof output)
            break;
    }
    if (vision)
        mtmd_free(vision);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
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
    for (int i = 0; i < 100; ++i) {
        if (::waitpid(pid, nullptr, WNOHANG) == pid)
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ::kill(pid, SIGKILL);
    while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
    }
}
Vector768 Embedder::encode(const fs::path& models, std::string mode, std::string input) {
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
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit);
    }
    Vector768 v{};
    if (::send(fd, input.data(), input.size(), MSG_NOSIGNAL) != ssize_t(input.size()) ||
        ::recv(fd, v.data(), sizeof v, MSG_TRUNC) != sizeof v) {
        close();
        throw std::runtime_error("Embedding worker failed");
    }
    return v;
}
} // namespace xe2::imagegen
