// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#include "imagegen/planning.hpp"
#include "imagegen/backend_memory.hpp"

namespace xe2::imagegen {
using namespace planning;

void Flux3::validate_manifest(const JsonVal& doc) {
    (void)parse_job(doc.at("request"), doc.at("profile"));
    require(doc.at("precision").as_str() == "int8_convrot", "unsupported FLUX.3 precision");
    const auto& files = doc.at("components");
    pin(files, "encoder", 4858559240, "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c");
    pin(files, "dit", 5827874779, "847d8933548afd93df4af2cac2498e70891bf28d9dae06d695f536992e168fe2");
    pin_flux2_vae(files);
}

JsonVal Flux3::memory_plan(const JsonVal& doc, const Components& weights) {
    const auto job = parse_job(doc.at("request"), doc.at("profile"));
    auto report = jv_obj();
    require(!weights.encoder.empty() && !weights.dit.empty() && !weights.vae.empty(), "empty FLUX.3 checkpoint");
    report.obj()["precision"] = jv_str(weights.precision);
    report.obj()["model_type"] = jv_str(profile.type);
    Bytes encoder = 0, dit = 0, vae = 0, i8 = 0, largest = 0;
    auto add = [&](Bytes& group, Bytes bytes) {
        require(bytes <= max_bytes && group <= max_bytes - bytes, "device byte count overflow");
        largest = std::max(largest, bytes);
        group += bytes;
    };
    using M = FluxMemory;
    for (const auto& [key, t] : weights.encoder)
        if (key.starts_with("model.language_model.layers.") &&
            (key.ends_with(".weight") || key.ends_with(".weight_scale")))
            add(encoder, tensor_size(key, t));
    for (const auto& [key, t] : weights.dit) {
        if (t.dtype == "U8")
            continue;
        const auto bytes = tensor_size(key, t);
        if (!key.ends_with(".weight_scale"))
            add(dit, t.dtype == "I8" ? bytes * 2 : t.dtype == "F32" ? bytes / 2 : bytes);
        add(i8, t.dtype == "F32" && !key.ends_with(".weight_scale") ? bytes / 2 : bytes);
    }
    for (const auto& [key, t] : weights.vae) {
        if (!key.starts_with("decoder.") && !key.starts_with("encoder."))
            continue;
        const auto& shape = t.shape;
        const auto bytes = tensor_size(key, t) / 2;
        add(vae, shape.size() == 4 && shape[1] == 3 && shape[2] * shape[3] == 9 ? shape[0] * 32 * 2 : bytes);
    }
    const auto& request = doc.at("request");
    const auto w = number(request.at("width"), "width"), h = number(request.at("height"), "height");
    const bool geometry = w <= Bytes(profile.max_side) && h <= Bytes(profile.max_side) && job.text <= 2000;
    const Bytes pixels = VaeTiles(int(w), int(h), true).capacity;
    const auto workspace = M::workspace(pixels);
    const auto fixed = M::fixed();
    const auto scratch = M::encoder_scratch(job.text);
    largest = std::max<Bytes>({largest, pixels * 512, Bytes(M::rows) * M::f * 2, scratch});
    const Bytes quality = encoder + dit + vae + fixed + workspace + scratch;
    const Bytes speed = encoder + i8 + vae + fixed + workspace + scratch;
    const auto reserve = job.reserve;
    report.obj()["speed_dit_bytes"] = jv_int(i8);
    report.obj()["encoder_scratch_bytes"] = jv_int(scratch);
    report.obj()["fits"] = jv_bool(geometry && quality + reserve <= job.device && largest <= job.max_alloc);
    report.obj()["speed_fits"] = jv_bool(geometry && speed + reserve <= job.device && largest <= job.max_alloc);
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
