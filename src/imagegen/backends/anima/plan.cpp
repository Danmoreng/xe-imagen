// SPDX-License-Identifier: Apache-2.0
#include "imagegen/planning.hpp"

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
    // Reserve room for the largest supported single-frame decode and diffusion buffers.
    constexpr Bytes arena = 16ULL << 30;
    auto report = jv_obj();
    report.obj()["precision"] = jv_str(weights.precision);
    report.obj()["model_type"] = jv_str(profile.type);
    report.obj()["quality_budget_bytes"] = report.obj()["speed_budget_bytes"] = jv_int(arena + reserve);
    report.obj()["fits"] = report.obj()["speed_fits"] = jv_bool(arena + reserve <= total && limit >= (2ULL << 30));
    return report;
}
} // namespace xe2::imagegen
