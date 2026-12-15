// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/request.hpp"
#include "imagegen/geometry.hpp"

namespace xe2::imagegen {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
} // namespace

bool Ideogram::staged_qk(const Request& job, float sigma) {
    // Preserve the first four evaluations on the default twelve-step schedule.
    const auto& o = job.sampling;
    return sigma <= 0.95f && job.model == profile.id && job.mode == "speed" &&
           job.reference.empty() && job.init.empty() && job.cfg == 1 && o.sampler == "euler" &&
           o.scheduler == "ideogram4" && o.steps >= 12 && o.denoise == 1 &&
           job.reuse_steps.empty() && !job.cache_threshold;
}

void Ideogram::configure(Request& r, const JsonVal& fields) {
    auto& o = r.sampling;
    if (fields.has("structured")) r.prompt = structured_prompt(fields.at("structured"));
    (void)IdeogramGeometry(o.width,o.height);
    r.schedule = make_sampling_plan(o);
    if (!r.reuse_steps.empty() || r.cache_threshold > 0) {
        require(r.reuse_steps.empty() || !r.cache_threshold, "choose adaptive or fixed reuse");
        require(o.sampler == "euler" && o.scheduler == "ideogram4" && o.denoise == 1 &&
                r.cfg == 1 && r.init.empty() && r.reference.empty() && r.mode != "quality",
                "transformer caching requires Speed text-to-image with Ideogram Euler, CFG 1 and full denoise");
        if (!r.reuse_steps.empty())
            require(r.reuse_steps.back() < o.steps, "the last Euler evaluation must run in full");
    }
}
} // namespace xe2::imagegen
