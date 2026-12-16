// SPDX-License-Identifier: Apache-2.0
#include "network.hpp"
#include "env_num.hpp"
#include "vram_reserve.hpp"
#include "imagegen/projection.hpp"
#include "imagegen/progress.hpp"
#include "host_util.hpp"

namespace xe2::imagegen::anima {
static int quant_threads(int k) {
    const int panel = k <= 3072 ? 256 : 512;
    check(k >= 256 && k <= 9216 && k % panel == 0, "Invalid H256 quantization width");
    return (k / panel) * 16;
}

void Network::upload(void* dst, const void* src, size_t bytes) {
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.h2d(dst, src, bytes);
    rt.sync();
}

Network::Network(const std::filesystem::path& base, const JsonVal& doc, const std::string& kernels,
                 std::vector<std::string> key, bool fast, const JsonVal& inventory, size_t pixels)
    : gpu(0, kernels, hidden), rt(gpu.l0_), module(rt.load_module(kernels, "anima")), identity(std::move(key)),
      uniform(env_bool("XE_IMAGEGEN_ANIMA_UNIFORM")) {
    const auto& profile = doc.at("profile");
    const auto capacity = std::min<uint64_t>(rt.total_vram_bytes_, profile.at("device_bytes").as_int());
    const auto reserve = std::max<uint64_t>(vram_reserve_bytes(), profile.at("reserve_bytes").as_int());
    limit = capacity > reserve ? capacity - reserve : 0;
    max_alloc = std::min<uint64_t>(rt.max_alloc_bytes_, profile.at("max_alloc_bytes").as_int());
    base_bytes = inventory.at("quality_budget_bytes").as_int() - profile.at("reserve_bytes").as_int()
                 - inventory.at("workspace_bytes").as_int();
    extra_bytes = inventory.at("int8_extra_bytes").as_int();
    check_budget(pixels, fast);
    configure(pixels, false);
    SafetensorsStore encoder, vae;
    auto open = [&](SafetensorsStore& store, const char* role) {
        store.open_file((base / doc.at("components").at(role).arr().front().at("path").as_str()).string());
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
                if (!text && gpu.packed_gemm && name.starts_with("blocks.") && t.shape.size() == 2 &&
                    AnimaMemory::packed(t.shape[0], t.shape[1])) {
                    const int cols = t.shape[0], k = t.shape[1];
                    auto* dst = allocate(size_t(cols) * k);
                    // Head projections consume row-major weights in both precisions.
                    const bool head = name.ends_with(".self_attn.q_proj.weight") ||
                                      name.ends_with(".self_attn.k_proj.weight") ||
                                      name.ends_with(".self_attn.v_proj.weight");
                    gpu.upload(store, t, head ? dst : x);
                    if (!head)
                        rt.launch(kernel("an_pack"), k / 256, cols / 16, 1, 256, 1, 1, x, dst, cols, k);
                    parameters[name] = {dst, t.shape, head ? Layout::head : Layout::packed};
                } else {
                    parameters[name] = {static_cast<Word*>(gpu.upload(store, t)), t.shape};
                }
            }
        }
    };
    const auto before_encoder = rt.alloc_device_bytes_.load();
    load(encoder, encoder.tensors().contains("model.embed_tokens.weight") ? "model." : "", true);
    encoder_bytes = rt.alloc_device_bytes_.load() - before_encoder;
    // Reuse a frame as the upload destination until all block weights
    // are packed. The in-order stream completes each read before reuse.
    if (gpu.packed_gemm) {
        quant = rt.get_kernel(gpu.image, "flux3_quant");
        const auto tiers = rt.load_module(kernels, "qwen4_i8_tiers");
        prefill = rt.get_kernel(tiers, "qwen4_i8_row_w8a8_prefill");
        expand_int8 = rt.get_kernel(tiers, "qwen4_i8_row_w8a8_gelu");
        expand_bf16 = rt.get_kernel(gpu.image, "id46_packed_gelu");
    }
    if (dit.tensors().contains("model.diffusion_model.x_embedder.proj.1.weight"))
        dit_prefix = "model.diffusion_model.";
    load(dit, dit_prefix, false);
    while (parameters.contains("blocks." + std::to_string(blocks) + ".mlp.layer1.weight"))
        ++blocks;
    check(blocks > 0 && blocks <= 48, "Invalid Anima transformer depth");
    load_vae(vae);
    scratch = allocate(scratch_words);
    source = allocate(max_text * 1024);
    context = allocate(max_text * 1024);
    temb = allocate(hidden);
    shared = allocate(3 * hidden);
    modulation = allocate(size_t(time_slots) * (3 * blocks + 1) * time_stride);
    low = allocate(hidden);
    rotary = static_cast<float*>(rt.alloc_device(size_t(side / 16) * (side / 16) * 128 * sizeof(float)));
    // Tabulate the exact activation for all 65536 BF16 bit patterns.
    gelu = allocate(65536);
    std::vector<Word> inputs(65536);
    for (int i = 0; i < 65536; ++i)
        inputs[i] = Word(i);
    upload(gelu, inputs.data(), inputs.size() * sizeof(Word));
    act(gelu, gelu, 65536, 2);
    rt.sync();
    configure(pixels, fast);
}

void Network::check_budget(size_t pixels, bool fast) const {
    // The minimum frame is larger than every individual pinned weight.
    check(pixels <= size_t(side) * side && AnimaMemory::frame_words(pixels) * 2 <= max_alloc &&
              base_bytes + AnimaMemory::workspace(pixels) + (fast ? extra_bytes : 0) <= limit,
          "Insufficient device memory for Anima Turbo");
}

void Network::configure(size_t pixels, bool fast) {
    check_budget(pixels, fast);
    const auto words = AnimaMemory::frame_words(pixels);
    if (!fast && speed) {
        rt.sync_pending();
        for (auto& [name, param] : parameters) {
            param.i8 = nullptr;
            param.scale = nullptr;
        }
        scales = nullptr;
        speed = use_int8 = false;
        quantized_weights.clear();
    }
    if (frame != words) {
        rt.sync_pending();
        frame = 0;
        x = a = b = codes = nullptr;
        for (auto& buffer : frames) buffer.reset();
        std::array<DeviceBuffer, 3> next;
        for (auto& buffer : next) buffer = DeviceBuffer(rt, words * 2);
        frames.swap(next);
        x = frames[0].get<Word>();
        a = frames[1].get<Word>();
        b = frames[2].get<Word>();
        frame = words;
        codes = a + frame - size_t(AnimaMemory::rows) * hidden * 2;
    }
    if (fast && !speed && prefill) prepare_int8();
    speed = fast;
}

void Network::prepare_int8() {
    // Keep the verified mapping. Packed BF16 matrices need their original
    // row order for quantization, while heads are already row-major.
    const auto pack = rt.get_kernel(gpu.image, "id46_qkv_pack16");
    struct Pending { Parameter* param; Word* weights; float* scale; };
    std::vector<Pending> pending;
    std::vector<DeviceBuffer> storage;
    L0Runtime::DmaUnwindGuard drain(rt);
    auto* input_scale = storage.emplace_back(rt, AnimaMemory::rows * sizeof(float)).get<float>();
    for (auto& [name, param] : parameters) {
        if (param.layout == Layout::plain) continue;
        const int cols = param.shape[0], k = param.shape[1];
        const bool head = param.layout == Layout::head;
        auto* wi = storage.emplace_back(rt, size_t(cols) * k).get<Word>();
        auto* ws = storage.emplace_back(rt, cols * sizeof(float)).get<float>();
        if (!head) gpu.upload(dit, tensor(dit, dit_prefix + name, "BF16", param.shape), x);
        rt.launch(quant, cols, 1, 1, quant_threads(k), 1, 1, head ? param.data : x, head ? wi : codes, ws, k);
        if (!head) rt.launch(pack, k / 256, cols / 16, 1, 128, 1, 1, codes, wi, k);
        pending.push_back({&param, wi, ws});
    }
    rt.sync();
    quantized_weights.swap(storage);
    scales = input_scale;
    for (auto entry : pending) {
        entry.param->i8 = entry.weights;
        entry.param->scale = entry.scale;
    }
}

Word* Network::weight(const std::string& name, const Shape& dims) {
    const auto it = parameters.find(name);
    if (it == parameters.end() || it->second.shape != dims)
        throw std::runtime_error("Unexpected Anima tensor " + name);
    return it->second.data;
}
void Network::linear(const std::string& name, Word* in, Word* out, int rows, int k, int n, LinearOp op) {
    const bool bias = op == LinearOp::bias;
    const bool activate = op == LinearOp::gelu;
    auto* weights = weight(name + ".weight", {n, k});
    auto* offset = bias ? weight(name + ".bias", {n}) : nullptr;
    // Match the B70 XPU reference's contraction order by matrix shape.
    // Unpartitioned, unbiased projections use the shared XMX kernel.
    constexpr int wave = 32;
    int parts = 1, stride = 0, tiles = 0, span = 0;
    if (uniform) {
        // Keep one FP32 accumulator through the optional adapter bias.
        // Plain and packed matrices use the shared, unsplit XMX paths.
    } else if (rows == 1 && k == hidden) {
        parts = n == 256 ? 16 : 8;
        stride = n == 256 ? 32 : 0;
    } else if (n == 1024 && (k == 1024 || k == 4096) && rows <= 32) {
        parts = k == 4096 ? 8 : 4;
    } else if ((rows > 64 && rows <= 128 && n == 1024) ||
               (rows <= 512 && k == 1024 && n == hidden) || (k == hidden && n == 64)) {
        parts = 2;
    } else if (k == 4 * hidden && n == hidden) {
        // The large MLP uses 256-square tiles with 32 groups per wave.
        // On this device the ten-row-tile shape uses an unsplit kernel.
        const int row_tiles = (rows + 255) / 256;
        constexpr int alignment = 32;
        const int tail = (row_tiles * (hidden / 256)) % wave;
        if (tail && row_tiles >= 6 && row_tiles != 10) {
            parts = 2;
            tiles = wave + tail;
            const int work = tiles * (k + alignment);
            span = ((work + wave * alignment - 1) / (wave * alignment)) * alignment;
        }
    }
    const auto& param = parameters.at(name + ".weight");
    check(param.layout != Layout::head, "Head projection passed to linear");
    if (param.layout == Layout::packed) {
        check(!bias && (span || parts == 1), "Unsupported packed projection");
        if (param.i8 && use_int8) {
            rt.launch(quant, rows, 1, 1, quant_threads(k), 1, 1, in, codes, scales, k);
            projection::w8a8(rt, activate ? expand_int8 : prefill, codes, scales, param.i8, param.scale,
                             out, rows, n, k, activate ? gelu : nullptr);
            return;
        }
        if (activate) {
            // The MLP expansion always uses the wide 128 x 512 tile.
            rt.launch(expand_bf16, n / 512, (rows + 127) / 128, 1, 512, 1, 1, in, weights, out, rows, n, k, gelu);
        } else if (span) {
            // Only the final wave and its tail need reference-ordered partial sums.
            const int main_rows = ((rows + 255) / 256 - tiles / 8) * 256;
            if (main_rows)
                rt.launch(gpu.packed_tall, 8, main_rows / 256, 1, 512, 1, 1, in, weights, out, main_rows, n, k);
            const int tail = rows - main_rows;
            // The tail has fewer than two waves of eight-column tiles.
            // Reuse attention scratch for two FP32 planes, padded to 64 rows.
            constexpr size_t max_tail_rows = 2 * wave * 256 / (hidden / 256);
            static_assert(2 * max_tail_rows * hidden * sizeof(float) <= scratch_words * sizeof(Word));
            rt.launch(kernel("an_down_partial"), 8, (tail + 255) / 256, 2, 512, 1, 1,
                      in + main_rows * k, weights, scratch, tail, span);
            rt.launch(kernel("an_down_merge"), tail * 2, 1, 1, 256, 1, 1, scratch, out + main_rows * n, tail);
        } else
            projection::packed_bf16(rt, gpu.packed_gemm, gpu.packed_tall, in, weights, out, rows, n, k, hidden);
        return;
    }
    if (parts == 1 && !bias)
        gpu.gemm(in, weights, out, rows, n, k);
    else
        rt.launch(kernel("an_project"), n / 16, (rows + 7) / 8, 1, 16, 1, 1, in, weights, offset, out, rows, n, k,
                  parts, stride, tiles, span);
    if (activate) {
        check((size_t(rows) * n) % 1024 == 0, "Invalid Anima GELU tile");
        rt.launch(kernel("an_gelu"), size_t(rows) * n / 1024, 1, 1, 256, 1, 1, out, gelu);
    }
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

// Each subgroup projects 16 tokens into a complete head. Write Q and V
// in 64-token panels and K in row order, all within the MLP workspace.
void Network::project_heads(const std::string& path, Word* input, int rows, int span) {
    constexpr int max_rows = (side / 16) * (side / 16);
    static_assert(3 * ((max_rows + 63) / 64) * 64 * hidden <= 4 * max_rows * hidden);
    if (use_int8)
        rt.launch(quant, rows, 1, 1, quant_threads(hidden), 1, 1, input, codes, scales, hidden);
    auto project = [&](const char* name, int part, Word* gain) {
        const auto& p = parameters.at(path + name);
        check(p.layout == Layout::head && p.shape == Shape{hidden, hidden}, "Invalid Anima head projection");
        Word* dest = b + part * span;
        if (use_int8)
            rt.launch(kernel("an_project_head_i8"), 8, (rows + 255) / 256, 1, 512, 1, 1, codes, p.i8, dest,
                      gain, rotary, rows, part, scales, p.scale);
        else
            rt.launch(kernel("an_project_head"), 8, (rows + 255) / 256, 1, 512, 1, 1, input, p.data, dest,
                      gain, rotary, rows, part);
    };
    project("q_proj.weight", 0, weight(path + "q_norm.weight", {128}));
    project("k_proj.weight", 1, weight(path + "k_norm.weight", {128}));
    project("v_proj.weight", 2, nullptr);
}

void Network::attention(const std::string& path, Word* input, Word* kv, Word* out, int n, int m, int width,
                        int rope) {
    const int dim = width == 1024 ? 64 : 128;
    const int qdim = dim * 16;
    const bool direct = dim == 128 && input == kv && gpu.packed_gemm;
    const int tiles = (n + 63) / 64, span = tiles * 64 * hidden;
    Word *q = b, *k = q + (direct ? span : n * qdim), *v = k + (direct ? span : m * qdim);
    // The bias-free cross-attention projections and RMS normalization
    // preserve zero padding. Only materialize populated 16-key tiles.
    const int live = kv == context && width == hidden && m == 512 ? (int(cached.t5.size()) + 15) / 16 * 16 : m;
    if (direct) {
        project_heads(path, input, n, span);
    } else {
        linear(path + "q_proj", input, q, n, width, qdim);
        linear(path + "k_proj", kv, k, live, input == kv ? width : 1024, qdim);
        linear(path + "v_proj", kv, v, live, input == kv ? width : 1024, qdim);
        auto heads = [&](Word* data, int count, const char* key) {
            rt.launch(kernel("an_heads"), count * 16, 1, 1, 32, 1, 1, data, weight(path + key, {dim}), rotary, dim, 16,
                      rope);
        };
        heads(q, n, "q_norm.weight");
        heads(k, live, "k_norm.weight");
    }
    if (direct || (dim == 128 && input == kv && n >= 1024)) {
        auto* qp = direct ? q : a;
        auto* vp = direct ? v : a + span;
        if (!direct)
            rt.launch(kernel("an_qv_pack"), 16, tiles, 1, 512, 1, 1, q, v, qp, vp, n);
        // Keep the active K/V working set near 16 MiB on the B70. Splitting
        // the heads across Z lets consecutive query tiles reuse their data.
        const int group = n <= 2048 ? 16 : n <= 4096 ? 8 : n <= 8192 ? 4 : 2;
        rt.launch(kernel("an_flash"), group, tiles, 16 / group, 256, 1, 1, qp, k, vp, scratch, n, m, live);
    } else if (dim == 128 && m == 512 && live <= 128) {
        rt.launch(kernel(live <= 64 ? "an_cross_64" : "an_cross_128"), (n + 63) / 64, 16, 1, 64, 1, 1,
                  q, k, v, scratch, n, live);
    } else if (dim == 128)
        rt.launch(kernel("an_panel"), 16, (n + 63) / 64, 1, 256, 1, 1, q, k, v, scratch, n, m, live);
    else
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
        linear(path + "mlp.0", a, b, m, 1024, 4096, LinearOp::bias);
        act(b, b, m * 4096, 2);
        linear(path + "mlp.2", b, a, m, 4096, 1024, LinearOp::bias);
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
    linear("llm_adapter.out_proj", x, a, m, 1024, 1024, LinearOp::bias);
    norm(a, context, weight("llm_adapter.norm.weight", {1024}), m, 1024);
    act(context, low, m * 1024, 4);
    rt.sync();
    cached = input;
    return false;
}

// Adaptive layer normalization depends on the loaded checkpoint and sigma alone.
Word* Network::time_parameters(float sigma) {
    const size_t words = (3 * blocks + 1) * time_stride;
    for (int i = 0; i < time_slots; ++i)
        if (mod_cache && times[i] == sigma) {
            ++modulation_hits;
            return modulation + i * words;
        }
    const int slot = next_slot;
    // Invalidate before overwriting. Publish only after all dispatches have completed.
    times[slot].reset();
    auto* entry = modulation + slot * words;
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
    auto prepare = [&](int index, const std::string& path, int parts = 3) {
        auto* mod = entry + index * time_stride;
        linear(path + ".1", temb, low, 1, hidden, 256);
        linear(path + ".2", low, mod, 1, 256, parts * hidden);
        act(mod, shared, parts * hidden, 3);
    };
    for (int i = 0; i < blocks; ++i) {
        const auto path = "blocks." + std::to_string(i) + ".adaln_modulation_";
        prepare(3 * i, path + "self_attn");
        prepare(3 * i + 1, path + "cross_attn");
        prepare(3 * i + 2, path + "mlp");
    }
    prepare(3 * blocks, "final_layer.adaln_modulation", 2);
    rt.sync();
    if (mod_cache) times[slot] = sigma;
    next_slot = (slot + 1) % time_slots;
    return entry;
}

void Network::velocity(int w, int h, float sigma, std::span<const float> input, std::span<float> out,
                       ResidualAction action, bool quantized) {
    use_int8 = quantized;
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
    auto* entry = time_parameters(sigma);
    Word* mod = nullptr;
    static_assert(hidden > 0 && hidden <= 2048 && hidden % 512 == 0);
    auto normalize = [&](int index, bool residual) {
        auto* previous = mod;
        mod = entry + index * time_stride;
        if (residual)
            rt.launch(kernel("an_resnorm"), n, 1, 1, 128, 1, 1, x, a, mod, hidden, previous);
        else
            norm(x, a, mod, n, hidden, 1);
    };
    auto skip = [&] { rt.launch(kernel("an_skip"), n * hidden / 256, 1, 1, 256, 1, 1, x, a, mod, n * hidden); };
    // The MLP uses the first four hidden widths of buffer b.
    // The following three frames are free until VAE decode. A job always
    // writes both residuals before predicting, even in a resident session.
    constexpr int max_rows = (side / 16) * (side / 16);
    static_assert(size_t(max_rows) * hidden * 7 <= AnimaMemory::frame_words(0));
    Word* saved = b + max_rows * hidden * 4;
    Word* older = saved + n * hidden;
    Word* latest = older + n * hidden;
    // Keep the preceding gate alive until the next norm consumes it.
    bool pending = false;
    for (int i = 0; i < blocks; ++i) {
        if (i == residual_begin && action != ResidualAction::none) {
            if (action == ResidualAction::predict) {
                rt.launch(kernel("an_predict"), n * hidden / 256, 1, 1, 256, 1, 1, x, older, latest);
                i += residual_length - 1;
                continue;
            }
            rt.d2d(saved, x, size_t(n) * hidden * sizeof(Word));
        }
        auto path = "blocks." + std::to_string(i) + ".";
        normalize(3 * i, pending);
        attention(path + "self_attn.", a, a, a, n, n, hidden, 1);
        normalize(3 * i + 1, true);
        attention(path + "cross_attn.", a, context, a, n, context_rows, hidden, 0);
        normalize(3 * i + 2, true);
        linear(path + "mlp.layer1", a, b, n, hidden, 4 * hidden, LinearOp::gelu);
        linear(path + "mlp.layer2", b, a, n, 4 * hidden, hidden);
        // Materialize x only at the two boundaries observed by the predictor.
        pending = action == ResidualAction::none ||
                  (i + 1 != residual_begin && i + 1 != residual_begin + residual_length);
        if (!pending)
            skip();
        if (i + 1 == residual_begin + residual_length && action != ResidualAction::none)
            rt.launch(kernel("an_delta"), n * hidden / 256, 1, 1, 256, 1, 1, x, saved,
                      action == ResidualAction::first ? older : latest);
    }
    normalize(3 * blocks, pending);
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
