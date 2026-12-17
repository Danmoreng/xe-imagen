// SPDX-License-Identifier: Apache-2.0
#include "engine.hpp"
#include <cmath>

namespace xe2::imagegen::gemma {
std::vector<float> rope_table(int rows, int dim, int grid) {
    int d = grid ? dim / 2 : dim;
    float step = std::pow(grid ? 100.f : dim == 256 ? 1e4f : 1e6f, -2.f / d);
    std::vector<float> table(rows * dim);
    for (int i = 0; i < rows; i++)
        for (int off = 0; off < dim; off += d) {
            float theta = float(grid ? (off ? i / grid : i % grid) : i);
            for (int j = 0; j < d; j += 2, theta *= step) {
                table[i * dim + off + j] = std::cos(theta);
                table[i * dim + off + j + 1] = std::sin(theta);
            }
        }
    return table;
}
Engine::Engine(const std::filesystem::path &dir, bool images, std::unique_ptr<Backend> backend)
    : text(dir / "embeddinggemma-2-BF16.gguf", false), op(std::move(backend)) {
    if (images)
        vision = std::make_unique<Model>(dir / "mmproj-embeddinggemma-2-BF16.gguf", true);
}
void Engine::blocks(float *x, int n, int grid) {
    const bool image = grid != 0;
    auto &model = image ? *vision : text;
    const int width = image ? 768 : 512, heads = image ? 12 : 4;
    auto tmp = [&](Slot slot, int cols) { return op->buffer(slot, size_t(n) * cols); };
    auto z = tmp(Norm, width), out = tmp(Out, width), gate = tmp(Gate, width * 4), up = tmp(Up, width * 4);
    auto q = tmp(Query, image ? 768 : 2048), k = tmp(Key, width), v = tmp(Value, width),
         ctx = tmp(Context, image ? 768 : 2048);
    float *ple = nullptr;
    if (!image) {
        ple = tmp(Ple, 24 * 512);
        op->linear(ple, x, text.get("per_layer_model_proj.weight", {512, 12288}, true), n);
        op->norm(ple, ple, n * 24, 512, &text.get("per_layer_proj_norm.weight", {512}), nullptr, 1,
                 1 / std::sqrt(512.f));
    }
    for (int i = 0; i < (image ? 16 : 24); i++) {
        auto prefix = (image ? "v.blk." : "blk.") + std::to_string(i) + ".";
        const int dim = image ? 64 : ((i + 1) % 6 ? 256 : 512);
        auto weight = [&](const char *name, int d) {
            return &model.get(prefix + name + ".weight", {uint64_t(d)});
        };
        auto matrix = [&](const char *name, int in, int channels) -> const Tensor & {
            return model.get(prefix + name + ".weight", {uint64_t(in), uint64_t(channels)}, true);
        };
        auto mm = [&](float *dst, const float *src, const char *name, int in, int channels) {
            op->linear(dst, src, matrix(name, in, channels), n);
        };
        op->norm(z, x, n, width, weight(image ? "ln1" : "attn_norm", width));
        op->project(z, n,
                    {{q, matrix("attn_q", width, heads * dim)},
                     {k, matrix("attn_k", width, width)},
                     {v, matrix("attn_v", width, width)}});
        op->norm(q, q, n * heads, dim, weight("attn_q_norm", dim));
        op->norm(k, k, n * (width / dim), dim, weight("attn_k_norm", dim));
        op->norm(v, v, n * (width / dim), dim);
        op->rotate(q, n, heads, dim, grid);
        op->rotate(k, n, width / dim, dim, grid);
        op->attention(ctx, q, k, v, n, heads, dim, width / dim);
        mm(out, ctx, image ? "attn_out" : "attn_output", heads * dim, width);
        op->norm(x, out, n, width, weight(image ? "attn_post_norm" : "post_attention_norm", width), x);
        op->norm(z, x, n, width, weight(image ? "ln2" : "ffn_norm", width));
        op->project(z, n,
                    {{gate, matrix("ffn_gate", width, width * 4)}, {up, matrix("ffn_up", width, width * 4)}});
        op->gate(gate, up, n, width * 4, width * 4);
        mm(out, gate, "ffn_down", width * 4, width);
        op->norm(x, out, n, width, weight(image ? "ffn_post_norm" : "post_ffw_norm", width), x);
        if (!image) {
            mm(gate, x, "inp_gate", width, width);
            op->gate(gate, ple + i * width, n, width, 24 * width);
            mm(out, gate, "proj", width, width);
            op->norm(x, out, n, width, weight("post_norm", width), x,
                     *static_cast<const float *>(weight("layer_output_scale", 1)->data));
        }
    }
}
Vector768 Engine::encode(const std::string &input) {
    // Image rows are raw projections. Only the four framing tokens receive embedding scaling.
    auto ids = vision ? std::vector<int>{2, 255999, 258882, 1} : text.tokenize(input);
    auto table = static_cast<const uint16_t *>(text.get("token_embd.weight", {512, 262144}, true).data);
    std::vector<float> lookup(ids.size() * 512);
    for (size_t j = 0; j < lookup.size(); j++)
        lookup[j] = expand(table[ids[j / 512] * 512 + j % 512]) * std::sqrt(512.f);
    int n = int(ids.size());
    float *x;
    if (vision) {
        auto img = preprocess(input);
        int count = img.rows * img.cols;
        auto data = op->buffer(Input, img.patches.size());
        op->upload(data, img.patches);
        auto state = op->buffer(State, size_t(count) * 768);
        op->patches(state, data, vision->get("v.patch_embd.weight", {16, 16, 3, 768}),
                    vision->get("v.position_embd.weight", {768, 10240, 2}), img.cols, img.rows);
        blocks(state, count, img.cols);
        int pooled = count / 9;
        auto p = op->buffer(Projection, pooled * 768);
        op->pool(p, state, img.cols, img.rows);
        op->norm(p, p, pooled, 768);
        n += pooled;
        x = op->buffer(Input, n * 512);
        op->upload(x, std::span(lookup).first(1024));
        op->linear(x + 1024, p, vision->get("mm.input_projection.weight", {768, 512}, true), pooled);
        op->upload(x + (n - 2) * 512, std::span(lookup).last(1024));
    } else {
        x = op->buffer(Input, n * 512);
        op->upload(x, lookup);
    }
    blocks(x, n, 0);
    op->norm(x, x, n, 512, &text.get("output_norm.weight", {512}));
    auto result = op->buffer(Projection, n * 768);
    op->linear(result, x, text.get("output.weight", {512, 768}, true), n);
    std::vector<float> host(n * 768);
    op->download(host, result);
    Vector768 vector{};
    double norm = 0;
    for (size_t j = 0; j < vector.size(); j++) {
        double sum = 0;
        for (int i = 0; i < n; i++)
            sum += host[i * 768 + j];
        vector[j] = float(sum / n);
        norm += double(vector[j]) * vector[j];
    }
    require(std::isfinite(norm) && norm > 1e-12, "Invalid Gemma embedding");
    for (auto &f : vector)
        f = float(f / std::sqrt(norm));
    return vector;
}
} // namespace xe2::imagegen::gemma
