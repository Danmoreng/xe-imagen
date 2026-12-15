// SPDX-License-Identifier: Apache-2.0
#include "imagegen/request.hpp"

namespace xe2::imagegen {
void Anima::configure(Request& r, const JsonVal& fields) {
    auto& o = r.sampling;
    if (fields.has("structured") || !r.reference.empty() || !r.init.empty() || !r.magic_lora.empty() ||
        r.use_snapback || o.denoise != 1 || r.explicit_encoder)
        throw std::invalid_argument("Anima Turbo requires a text prompt without image or layout inputs");
    if (r.needs_negative() || r.cache_threshold || !r.reuse_steps.empty())
        throw std::invalid_argument("Anima Turbo requires CFG 1 without transformer caching");
    if (o.width < 256 || o.height < 256 || o.width > profile.max_side || o.height > profile.max_side ||
        o.width % 16 || o.height % 16 || o.width > 6 * o.height || o.height > 6 * o.width)
        throw std::invalid_argument("Anima Turbo requires 256..1920 pixels per side in multiples of 16, up to 6:1");
    auto grid = o;
    if (o.scheduler == "simple") {
        if (o.steps < 1 || o.steps > 200 || !o.sigmas.empty())
            throw std::invalid_argument("Invalid Anima simple schedule");
        // ComfyUI ModelSamplingDiscreteFlow, shift 3, multiplier 1.
        grid.scheduler = "custom";
        const double stride = 1000.0 / o.steps;
        for (int i = 0; i < o.steps; ++i) {
            const float t = (1000 - int(i * stride)) / 1000.f;
            grid.sigmas.push_back(3 * t / (1 + 2 * t));
        }
        grid.sigmas.push_back(0);
    }
    r.schedule = make_sampling_plan(grid);
}
} // namespace xe2::imagegen
