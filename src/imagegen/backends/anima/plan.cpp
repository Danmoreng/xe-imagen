// SPDX-License-Identifier: Apache-2.0
#include "imagegen/planning.hpp"
#include "imagegen/backend_memory.hpp"

namespace xe2::imagegen {
using namespace planning;

void Anima::validate_manifest(const JsonVal& doc) {
    const auto& request = doc.at("request");
    fields(request, {"width", "height", "text_rows"});
    auto w = number(request.at("width"), "width", 256, profile.max_side);
    auto h = number(request.at("height"), "height", 256, profile.max_side);
    require(w % 16 == 0 && h % 16 == 0 && w <= 6 * h && h <= 6 * w, "invalid Anima dimensions");
    number(request.at("text_rows"), "text_rows", 1, 2048);
    fields(doc.at("profile"), {"device_bytes", "reserve_bytes", "max_alloc_bytes"});
    require(doc.at("precision").as_str() == "bf16", "expected Anima BF16 weights");
    const auto& files = doc.at("components");
    pin(files, "encoder", 1192135096, "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba");
    pin(files, "dit", 4182230656, "15e47432107d9786008f9f0e0825b84db65f5b1a83f9cb6bdae08bd612abc25e");
    pin(files, "vae", 253806246, "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f");
}

JsonVal Anima::memory_plan(const JsonVal& doc, const Components& weights) {
    const auto& device = doc.at("profile");
    auto total = number(device.at("device_bytes"), "device_bytes");
    auto reserve = number(device.at("reserve_bytes"), "reserve_bytes", 0, total);
    auto limit = number(device.at("max_alloc_bytes"), "max_alloc_bytes", 1, total);
    require(!weights.encoder.empty() && !weights.dit.empty() && !weights.vae.empty(), "empty Anima checkpoint");
    Bytes encoder = 0, dit = 0, vae = 0, i8 = 0, largest = 0;
    auto add = [&](Bytes& group, Bytes bytes) {
        require(bytes <= max_bytes && group <= max_bytes - bytes, "device byte count overflow");
        largest = std::max(largest, bytes);
        group += bytes;
    };
    using M = AnimaMemory;
    const auto& request = doc.at("request");
    const auto pixels = number(request.at("width"), "width", 256, profile.max_side) *
                        number(request.at("height"), "height", 256, profile.max_side);
    int depth = 0;
    for (const auto& [key, t] : weights.encoder)
        add(encoder, tensor_size(key, t));
    for (const auto& [key, t] : weights.dit) {
        std::string_view name = key;
        if (name.starts_with("model.diffusion_model."))
            name.remove_prefix(sizeof("model.diffusion_model.") - 1);
        const auto bytes = tensor_size(key, t);
        add(dit, name == "x_embedder.proj.1.weight" ? M::hidden * 64 * 2 : bytes);
        if (!name.starts_with("blocks."))
            continue;
        if (name.ends_with(".mlp.layer1.weight"))
            ++depth;
        if (t.shape.size() == 2 && M::packed(t.shape[0], t.shape[1])) {
            add(i8, bytes / 2);
            add(i8, t.shape[0] * 4);
        }
    }
    require(depth > 0 && depth <= 48, "invalid Anima depth");
    add(i8, M::rows * 4);
    for (const auto& [key, t] : weights.vae) {
        if ((!key.starts_with("decoder.") && !key.starts_with("conv2.")) ||
            key.find(".time_conv.") != std::string::npos)
            continue;
        (void)tensor_size(key, t);
        const auto& shape = t.shape;
        auto pad = [](Bytes n) { return n == 16 ? 32 : n; };
        if (key.ends_with(".weight")) {
            require(shape.size() == 4 || shape.size() == 5, "invalid Anima VAE rank");
            add(vae, 2 * pad(shape[0]) * pad(shape[1]) * shape.back() * shape.at(shape.size() - 2));
        } else
            add(vae, 2 * pad(shape.at(0)));
    }
    const auto fixed = M::fixed(depth);
    const auto workspace = M::workspace(pixels);
    largest = std::max({largest, M::frame_words(pixels) * 2, M::scratch_words * 2});
    const Bytes quality = encoder + dit + vae + fixed + workspace;
    const Bytes speed = quality + i8;
    auto report = jv_obj();
    report.obj()["precision"] = jv_str(weights.precision);
    report.obj()["model_type"] = jv_str(profile.type);
    report.obj()["int8_extra_bytes"] = jv_int(i8);
    report.obj()["fits"] = jv_bool(quality + reserve <= total && largest <= limit);
    report.obj()["speed_fits"] = jv_bool(speed + reserve <= total && largest <= limit);
    report.obj()["encoder_bytes"] = jv_int(encoder);
    report.obj()["dit_bytes"] = jv_int(dit);
    report.obj()["vae_bytes"] = jv_int(vae);
    report.obj()["fixed_workspace_bytes"] = jv_int(fixed);
    report.obj()["workspace_bytes"] = jv_int(workspace);
    report.obj()["largest_allocation_bytes"] = jv_int(largest);
    report.obj()["quality_budget_bytes"] = jv_int(quality + reserve);
    report.obj()["speed_budget_bytes"] = jv_int(speed + reserve);
    return report;
}
} // namespace xe2::imagegen
