// SPDX-License-Identifier: Apache-2.0
#include "network.hpp"
#include "imagegen/progress.hpp"
#include "host_util.hpp"

namespace xe2::imagegen::anima {
void Network::upload(void* dst, const void* src, size_t bytes) {
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.h2d(dst, src, bytes);
    rt.sync();
}

Network::Network(const std::filesystem::path& base, const JsonVal& doc, const std::string& kernels,
                 std::vector<std::string> key, bool fast)
    : gpu(0, kernels, hidden), rt(gpu.l0_), module(rt.load_module(kernels, "anima")), identity(std::move(key)),
      speed(fast) {
    const auto& profile = doc.at("profile");
    check(rt.max_alloc_bytes_ >= frame * 2 && rt.total_vram_bytes_ >= (16ULL << 30) + profile.at("reserve_bytes").i64,
          "Insufficient device memory for Anima Turbo");
    // All three checkpoint digests are verified before constructing this session.
    SafetensorsStore encoder, dit, vae;
    auto open = [&](SafetensorsStore& store, const char* role) {
        store.open_file((base / doc.at("components").at(role).arr.front().at("path").as_str()).string());
    };
    L0Runtime::DmaUnwindGuard pending(rt);
    open(encoder, "encoder");
    open(dit, "dit");
    open(vae, "vae");
    auto load = [&](const SafetensorsStore& store, const std::string& prefix, bool text) {
        for (const auto& [key, t] : store.tensors()) {
            if (!key.starts_with(prefix))
                continue;
            auto name = key.substr(prefix.size());
            if (text)
                name = "qwen." + name;
            if (name == "x_embedder.proj.1.weight") {
                // Channel 17 is the zero padding mask, so columns 64..67
                // do not contribute. Keep a DPAS-aligned 64-wide matrix.
                auto src = view<Word>(tensor(store, key, "BF16", {hidden, 68}));
                std::vector<Word> patch(hidden * 64);
                for (int i = 0; i < hidden; ++i)
                    std::copy_n(&src[i * 68], 64, &patch[i * 64]);
                auto* dst = allocate(patch.size());
                upload(dst, patch.data(), patch.size() * 2);
                parameters[name] = {dst, {hidden, 64}};
            } else {
                if (t.dtype != "BF16")
                    throw std::invalid_argument("Expected BF16 for " + name);
                parameters[name] = {static_cast<Word*>(gpu.upload(store, t)), t.shape};
            }
        }
    };
    load(encoder, encoder.tensors().contains("model.embed_tokens.weight") ? "model." : "", true);
    encoder_bytes = rt.alloc_device_bytes_.load();
    load(dit,
         dit.tensors().contains("model.diffusion_model.x_embedder.proj.1.weight") ? "model.diffusion_model." : "",
         false);
    while (parameters.contains("blocks." + std::to_string(blocks) + ".mlp.layer1.weight"))
        ++blocks;
    check(blocks > 0 && blocks <= 48, "Invalid Anima transformer depth");
    load_vae(vae);
    x = allocate(frame);
    a = allocate(frame);
    b = allocate(frame);
    scratch = allocate(size_t(16384) * 512 * 9);
    source = allocate(max_text * 1024);
    context = allocate(max_text * 1024);
    temb = allocate(hidden);
    shared = allocate(3 * hidden);
    mod = allocate(3 * hidden);
    low = allocate(hidden);
    rotary = static_cast<float*>(rt.alloc_device(size_t(side / 16) * (side / 16) * 128 * sizeof(float)));
    rt.sync();
}

Word* Network::weight(const std::string& name, const Shape& dims) {
    const auto it = parameters.find(name);
    if (it == parameters.end() || it->second.shape != dims)
        throw std::runtime_error("Unexpected Anima tensor " + name);
    return it->second.data;
}
void Network::linear(const std::string& name, Word* in, Word* out, int rows, int k, int n, bool bias) {
    auto* weights = weight(name + ".weight", {n, k});
    auto* offset = bias ? weight(name + ".bias", {n}) : nullptr;
    // Match the B70 XPU reference's contraction order by matrix shape.
    // Unpartitioned, unbiased projections use the shared XMX kernel.
    int parts = 1, stride = 0, tiles = 0, span = 0;
    if (rows == 1 && k == hidden) {
        parts = n == 256 ? 16 : 8;
        stride = n == 256 ? 32 : 0;
    } else if (n == 1024 && (k == 1024 || k == 4096) && rows <= 32) {
        parts = k == 4096 ? 8 : 4;
    } else if ((rows > 64 && rows <= 128 && n == 1024) ||
               (rows == 512 && k == 1024 && n == hidden) || (k == hidden && n == 64)) {
        parts = 2;
    } else if (k == 4 * hidden && n == hidden) {
        // The large MLP uses 256-square tiles with 32 groups per wave.
        // On this device the ten-row-tile shape uses an unsplit kernel.
        const int row_tiles = (rows + 255) / 256;
        constexpr int wave = 32, alignment = 32;
        const int tail = (row_tiles * (hidden / 256)) % wave;
        if (tail && row_tiles >= 6 && row_tiles != 10) {
            parts = 2;
            tiles = wave + tail;
            const int work = tiles * (k + alignment);
            span = ((work + wave * alignment - 1) / (wave * alignment)) * alignment;
        }
    }
    if (parts == 1 && !bias)
        gpu.gemm(in, weights, out, rows, n, k);
    else
        rt.launch(kernel("an_project"), n / 16, (rows + 7) / 8, 1, 16, 1, 1, in, weights, offset, out,
                  rows, n, k, parts, stride, tiles, span);
}
void Network::norm(Word* in, Word* out, Word* gain, int rows, int width, int mode) {
    if (mode == 0)
        rt.launch(kernel("an_rms"), rows, 1, 1, 256, 1, 1, in, out, gain, width);
    else if (mode == 1)
        rt.launch(kernel("an_layer"), rows, 1, 1, 128, 1, 1, in, out, gain, width);
    else
        rt.launch(kernel("an_vae_norm"), rows, 1, 1, 256, 1, 1, in, out, gain, width, mode);
}
void Network::act(Word* data, Word* other, int count, int op) {
    rt.launch(kernel("an_act"), (count + 255) / 256, 1, 1, 256, 1, 1, data, other, count, op);
}
void Network::positions(int rows, int dim, float theta, int width) {
    // Cosmos reserves 22 pairs for time (zero for a still image), then
    // 21 pairs each for vertical and horizontal coordinates.
    if (dim == 128) {
        rt.launch(kernel("an_positions"), rows, 1, 1, 64, 1, 1, rotary, width, theta);
        return;
    }
    // The adapter derives its frequency vector on the host.
    std::vector<float> table(rows * dim);
    for (int j = 0; j < dim / 2; ++j) {
        float freq = 1.f / std::pow(theta, float(j) / (dim / 2));
        for (int i = 0; i < rows; ++i) {
            table[i * dim + 2 * j] = std::cos(i * freq);
            table[i * dim + 2 * j + 1] = std::sin(i * freq);
        }
    }
    upload(rotary, table.data(), table.size() * sizeof(float));
}

void Network::attention(const std::string& path, Word* input, Word* kv, Word* out, int n, int m, int width,
                        int rope) {
    const int dim = width == 1024 ? 64 : 128;
    const int qdim = dim * 16;
    Word *q = b, *k = q + n * qdim, *v = k + m * qdim;
    linear(path + "q_proj", input, q, n, width, qdim);
    linear(path + "k_proj", kv, k, m, input == kv ? width : 1024, qdim);
    linear(path + "v_proj", kv, v, m, input == kv ? width : 1024, qdim);
    auto heads = [&](Word* data, int count, int nh, const char* key) {
        rt.launch(kernel("an_heads"), count * nh, 1, 1, 32, 1, 1, data, weight(path + key, {dim}), rotary, dim, nh,
                  rope);
    };
    heads(q, n, 16, "q_norm.weight");
    heads(k, m, 16, "k_norm.weight");
    rt.launch(kernel("an_attention"), 16, (n + 7) / 8, 1, 16, 1, 1, q, k, v, scratch, n, m, dim);
    linear(path + (width == 1024 ? "o_proj" : "output_proj"), scratch, out, n, qdim, width);
}

bool Network::encode(const Conditioning& input) {
    if (cached == input)
        return true;
    cached = {};
    const int n = int(input.qwen.size()), m = int(input.t5.size());
    check(n > 0 && n <= max_text && m > 0 && m <= max_text && int(input.weights.size()) == m, "Invalid Anima tokens");
    auto embed = [&](const Tokens& ids, const std::string& name, int count, Word* dst) {
        auto* table = weight(name, {count, 1024});
        for (size_t i = 0; i < ids.size(); ++i) {
            check(ids[i] >= 0 && ids[i] < count, "Invalid token index");
            rt.d2d(dst + i * 1024, table + ids[i] * 1024, 2048);
        }
    };
    // Reuse frame storage while the image network is idle. Qwen computes
    // in FP32, even with BF16 checkpoint tensors. Only the adapter input
    // crosses the precision boundary.
    auto* residual = reinterpret_cast<float*>(x);
    auto* temp = reinterpret_cast<float*>(a);
    auto* q = reinterpret_cast<float*>(b);
    auto* k = q + n * 2048;
    auto* v = k + n * 1024;
    auto* work = reinterpret_cast<float*>(scratch);
    auto text_act = [&](float* dst, float* src, int width, int op) {
        rt.launch(kernel("an_text_act"), n * width / 256, 1, 1, 256, 1, 1, dst, src, source, op);
    };
    auto project = [&](const std::string& path, float* src, float* dst, int width, int cols) {
        rt.launch(kernel("an_text_linear"), cols / 16, (n + 7) / 8, 1, 16, 1, 1, src,
                  weight(path + ".weight", {cols, width}), dst, n, cols, width);
    };
    auto rms = [&](const std::string& path, float* src, float* dst, int heads) {
        rt.launch(kernel("an_text_norm"), n * std::max(heads, 1), 1, 1, 256, 1, 1, src, dst,
                  weight(path + ".weight", {heads > 1 ? 128 : 1024}), rotary, source, heads);
    };
    embed(input.qwen, "qwen.embed_tokens.weight", 151936, source);
    text_act(residual, temp, 1024, 0);
    positions(n, 128, 1000000.f);
    for (int i = 0; i < 28; ++i) {
        auto path = "qwen.layers." + std::to_string(i) + ".";
        rms(path + "input_layernorm", residual, temp, 1);
        project(path + "self_attn.q_proj", temp, q, 1024, 2048);
        project(path + "self_attn.k_proj", temp, k, 1024, 1024);
        project(path + "self_attn.v_proj", temp, v, 1024, 1024);
        rms(path + "self_attn.q_norm", q, q, 16);
        rms(path + "self_attn.k_norm", k, k, 8);
        rt.launch(kernel("an_text_attention"), 16, n, 1, 16, 1, 1, q, k, v, work);
        project(path + "self_attn.o_proj", work, temp, 2048, 1024);
        text_act(residual, temp, 1024, 2);
        rms(path + "post_attention_layernorm", residual, temp, 1);
        project(path + "mlp.gate_proj", temp, q, 1024, 3072);
        project(path + "mlp.up_proj", temp, work, 1024, 3072);
        text_act(q, work, 3072, 1);
        project(path + "mlp.down_proj", q, temp, 3072, 1024);
        text_act(residual, temp, 1024, 2);
    }
    rms("qwen.norm", residual, temp, 0);
    embed(input.t5, "llm_adapter.embed.weight", 32128, x);
    positions(std::max(n, m), 64, 10000.f);
    for (int i = 0; i < 6; ++i) {
        auto path = "llm_adapter.blocks." + std::to_string(i) + ".";
        for (bool cross : {false, true}) {
            std::string kind = cross ? "cross_attn" : "self_attn";
            norm(x, a, weight(path + "norm_" + kind + ".weight", {1024}), m, 1024);
            attention(path + kind + ".", a, cross ? source : a, a, m, cross ? n : m, 1024, 2);
            act(x, a, m * 1024, 3);
        }
        norm(x, a, weight(path + "norm_mlp.weight", {1024}), m, 1024);
        linear(path + "mlp.0", a, b, m, 1024, 4096, true);
        act(b, b, m * 4096, 2);
        linear(path + "mlp.2", b, a, m, 4096, 1024, true);
        act(x, a, m * 1024, 3);
    }
    context_rows = std::max(512, m);
    std::vector<Word> strengths(m);
    for (int i = 0; i < m; ++i)
        strengths[i] = f32_to_bf16_rn(input.weights[i]);
    upload(low, strengths.data(), strengths.size() * 2);
    if (m < context_rows) {
        std::vector<Word> zeros((context_rows - m) * 1024);
        upload(context + m * 1024, zeros.data(), zeros.size() * 2);
    }
    linear("llm_adapter.out_proj", x, a, m, 1024, 1024, true);
    norm(a, context, weight("llm_adapter.norm.weight", {1024}), m, 1024);
    act(context, low, m * 1024, 4);
    rt.sync();
    cached = input;
    return false;
}

void Network::velocity(int w, int h, float sigma, std::span<const float> input, std::span<float> out) {
    const int n = (w / 16) * (h / 16);
    check(input.size() == size_t(n) * 64 && input.size() == out.size(), "Invalid Anima latent");
    // Input order is C,Y,X within each patch. The output projection
    // instead emits Y,X,C. Keep sampler state in ComfyUI's NCHW order.
    std::vector<Word> patch(n * 64);
    auto index = [&](int i, int c, int p) {
        return (c * (h / 8) + (i / (w / 16)) * 2 + p / 2) * (w / 8) + (i % (w / 16)) * 2 + p % 2;
    };
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < 16; ++c)
            for (int p = 0; p < 4; ++p)
                patch[i * 64 + c * 4 + p] = f32_to_bf16_rn(input[index(i, c, p)]);
    upload(a, patch.data(), patch.size() * 2);
    linear("x_embedder.proj.1", a, x, n, 64, hidden);
    std::array<Word, hidden> time{};
    for (int i = 0; i < hidden / 2; ++i) {
        float angle = sigma * std::exp(-std::log(10000.f) * i / (hidden / 2));
        time[i] = f32_to_bf16_rn(std::cos(angle));
        time[i + hidden / 2] = f32_to_bf16_rn(std::sin(angle));
    }
    upload(temb, time.data(), time.size() * 2);
    linear("t_embedder.1.linear_1", temb, low, 1, hidden, hidden);
    act(low, low, hidden, 0);
    linear("t_embedder.1.linear_2", low, shared, 1, hidden, 3 * hidden);
    norm(temb, temb, weight("t_embedding_norm.weight", {hidden}), 1, hidden);
    act(temb, temb, hidden, 0);
    auto normalize = [&](const std::string& path, int parts = 3) {
        linear(path + ".1", temb, low, 1, hidden, 256);
        linear(path + ".2", low, mod, 1, 256, parts * hidden);
        act(mod, shared, parts * hidden, 3);
        norm(x, a, mod, n, hidden, 1);
    };
    auto skip = [&] { rt.launch(kernel("an_skip"), n * hidden / 256, 1, 1, 256, 1, 1, x, a, mod, n * hidden); };
    for (int i = 0; i < blocks; ++i) {
        auto path = "blocks." + std::to_string(i) + ".";
        normalize(path + "adaln_modulation_self_attn");
        attention(path + "self_attn.", a, a, a, n, n, hidden, 1);
        skip();
        normalize(path + "adaln_modulation_cross_attn");
        attention(path + "cross_attn.", a, context, a, n, context_rows, hidden, 0);
        skip();
        normalize(path + "adaln_modulation_mlp");
        linear(path + "mlp.layer1", a, b, n, hidden, 4 * hidden);
        act(b, b, n * 4 * hidden, 2);
        linear(path + "mlp.layer2", b, a, n, 4 * hidden, hidden);
        skip();
    }
    normalize("final_layer.adaln_modulation", 2);
    linear("final_layer.linear", a, b, n, hidden, 64);
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.d2h(patch.data(), b, patch.size() * 2);
    rt.sync();
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < 16; ++c)
            for (int p = 0; p < 4; ++p)
                out[index(i, c, p)] = -from_bf16(patch[i * 64 + p * 16 + c]);
}
} // namespace xe2::imagegen::anima
