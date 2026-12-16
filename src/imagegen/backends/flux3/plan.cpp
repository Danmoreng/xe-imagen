// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#include "imagegen/planning.hpp"

namespace xe2::imagegen {
using namespace planning;

void Flux3::validate_manifest(const JsonVal& doc) {
    (void)parse_job(doc.at("request"),doc.at("profile"));
    require(doc.at("precision").as_str() == "int8_convrot", "unsupported FLUX.3 precision");
    const auto& files = doc.at("components");
    pin(files, "encoder",4858559240,"32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c");
    pin(files, "dit",5827874779,"847d8933548afd93df4af2cac2498e70891bf28d9dae06d695f536992e168fe2");
    pin_flux2_vae(files);
}

JsonVal Flux3::memory_plan(const JsonVal& doc, const Components& weights) {
    const auto job = parse_job(doc.at("request"),doc.at("profile"));
    auto report = jv_obj();
    require(!weights.encoder.empty() && !weights.dit.empty() && !weights.vae.empty(), "empty FLUX.3 checkpoint");
    report.obj()["precision"] = jv_str(weights.precision);
    report.obj()["model_type"] = jv_str(profile.type);
    // Conservative bounds for resident projections, encoder and the full VAE arena.
    const Bytes quality = 27ULL << 30, speed = 23ULL << 30;
    const bool geometry = number(doc.at("request").at("width"), "width") <= Bytes(profile.max_side) &&
                          number(doc.at("request").at("height"), "height") <= Bytes(profile.max_side) && job.text <= 2000;
    report.obj()["quality_budget_bytes"] = jv_int(quality + job.reserve);
    report.obj()["speed_budget_bytes"] = jv_int(speed + job.reserve);
    report.obj()["speed_fits"] =
        jv_bool(geometry && speed + job.reserve <= job.device && job.max_alloc >= (2ULL << 30));
    report.obj()["fits"] =
        jv_bool(geometry && quality + job.reserve <= job.device && job.max_alloc >= (2ULL << 30));
    return report;
}
} // namespace xe2::imagegen
