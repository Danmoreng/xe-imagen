// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/request.hpp"
#include "imagegen/flux2_vae_geometry.hpp"

namespace xe2::imagegen {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
} // namespace

bool Flux3::uses_reference_cache(const Request& job) {
    const auto& o = job.sampling;
    return job.ref_cache && job.block_skip && job.model == profile.id && job.mode == "speed" && !job.reference.empty() &&
           job.init.empty() && o.sampler == "euler" && o.scheduler == "simple" && o.steps >= 8;
}

void Flux3::configure(Request& r, const JsonVal& fields) {
    auto& o = r.sampling;
    if (fields.has("structured")) {
        const auto& layout = fields.at("structured");
        r.prompt = flux_prompt(layout,r.reference.size());
        if (layout.has("width") && layout.has("height")) {
            for (const auto* key : {"width", "height"}) {
                if (fields.has(key)) continue;
                auto value = layout.at(key).req_int(key);
                require(value >= 256 && value <= profile.max_side, "invalid FLUX.3 layout dimensions");
                (std::string_view(key) == "width" ? o.width : o.height) = int(value);
            }
            r.auto_size = false;
        }
    }
    (void)Flux2VaeGeometry(o.width, o.height);
    require(r.magic_lora.empty(), "FLUX.3 does not use the Ideogram LoRA");
    require(r.reference.size() <= size_t(profile.studio_references), "FLUX.3 supports up to ten references");
    require(o.denoise == 1 || (!r.init.empty() && o.scheduler == "simple" && o.denoise > 0 &&
            o.denoise < 1 && o.steps / o.denoise <= 10000), "partial denoise requires init and simple");
    require(!r.needs_negative() &&
                !r.cache_threshold && r.reuse_steps.empty(),
            "FLUX.3 Klein requires CFG 1 without transformer caching");
    require(o.width <= profile.max_side && o.height <= profile.max_side, "FLUX.3 supports up to 4096 per side");
    // ComfyUI offsets the first ER SDE evaluation in percent space.
    // ComfyUI 35415aed, comfy/supported_models.py:849-855 uses a
    // fixed FLUX.3 sampling shift at every output resolution.
    constexpr double shift = 1.93586;
    o.first_snr_sigma = float(std::exp(shift) / (std::exp(shift) + (1. / 0.9999 - 1.)));
    if (o.scheduler == "simple") {
        require(o.steps > 0 && o.steps <= 200 && o.sigmas.empty(), "invalid FLUX.3 schedule");
        auto flux = o;
        flux.scheduler = "custom";
        flux.denoise = 1;
        const int total = int(o.steps / o.denoise);
        const float scale = std::exp(shift);
        for (int i = total - o.steps; i < total; ++i) {
            float t = (10000 - int(i * (10000.0 / total))) / 10000.f;
            flux.sigmas.push_back((1.f / (scale + (1.f / t - 1.f))) * scale);
        }
        flux.sigmas.push_back(0.f);
        r.schedule = make_sampling_plan(flux);
    } else
        r.schedule = make_sampling_plan(o);
}
} // namespace xe2::imagegen
