// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/generation.hpp"
#include "imagegen/output.hpp"

namespace xe2::imagegen {
namespace fs = std::filesystem;
int generate(const fs::path& manifest, const std::string& kernels, const fs::path& output,
             std::vector<Request> jobs, const std::string& jobs_hash, bool preview,
             const std::function<uint64_t(uint64_t)>& retain_magic, bool quiet, ImageCache* persistent, bool preload, size_t sample_count) {
    const auto begin = std::chrono::steady_clock::now();
    auto check = [](bool ok, const char* message) {
        if (!ok) throw std::invalid_argument(message);
    };
    check(!jobs.empty(), "missing image jobs");
    const auto& model = model_profile(jobs.front().model);
    for (const auto& job : jobs)
        check(job.model == model.id && job.mode == jobs.front().mode, "all jobs must use one image model and mode");
    if (sample_count) {
        const auto& job = jobs.front();
        check(jobs.size()==1 && !persistent && !preload && !preview && job.magic_lora.empty() &&
              (model.reference_probe || job.reference.empty()) && job.init.empty() && job.noise_mask.empty() &&
              job.schedule.sampler=="euler" && !job.needs_negative(),
              "bench-sampling requires one text-to-image Euler job at CFG 1");
        check(sample_count<=job.schedule.eval_sigmas.size(),"sampling count exceeds the schedule");
    }
    const auto& mode = jobs.front().mode;
    const bool speed = mode == "speed";
    for (const auto& job : jobs) {
        if (!job.reuse_steps.empty())
            check(speed && !persistent && !preload, "reuse_steps requires a standalone Speed job");
        if (job.cache_threshold)
            check(speed && !preload, "adaptive caching requires Speed mode");
    }
    if (!preview && !preload && !sample_count) check_output(output);

    ImageCache single;
    Generation request{manifest, kernels, output, jobs, jobs_hash, retain_magic, persistent ? *persistent : single,
                       persistent != nullptr, preview, quiet, preload, sample_count, begin};
    static constexpr auto render = ImageModels::handlers([](auto backend) { return &decltype(backend)::render; });
    return render.at(static_cast<size_t>(model.family))(request);
}
} // namespace xe2::imagegen
