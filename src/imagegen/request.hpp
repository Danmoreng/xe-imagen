// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#pragma once
#include "sampling.hpp"
#include "residency.hpp"
#include "magic_prompt.hpp"
#include "snapback.hpp"
#include "structured.hpp"

namespace xe2::imagegen {

struct Request {
    std::string name = "image", prompt, negative;
    // A generation process owns a single resident DiT weight layout.
    std::string mode;
    std::string model = "ideogram";
    bool resize_references = false;
    bool explicit_encoder = false;
    std::string encoder_mode = "tiled";
    std::uint64_t seed = 0;
    SamplingOptions sampling;
    SamplingPlan schedule;
    // Experimental, one-based Euler evaluations that reuse middle blocks.
    std::vector<int> reuse_steps;
    double cache_threshold = 0;
    float cfg = 1;
    std::vector<std::filesystem::path> reference;
    std::filesystem::path base, init, mask, noise_mask;
    MaskChannel channel = MaskChannel::Alpha;
    bool use_snapback = false;
    SnapbackOptions snap;
    bool auto_size = false;
    bool save_raw = false;
    std::filesystem::path magic_lora;
    MagicOptions magic;
    std::string original_prompt;
    // Keep early layout formation in BF16. No precision switch on edits,
    // abbreviated schedules, custom integration or transformer reuse.
    bool staged_qk(float sigma) const {
        // Four BF16 evaluations on the default twelve-step schedule.
        return sigma <= 0.95f && model == "ideogram" && mode == "speed" && reference.empty() && init.empty() &&
               cfg == 1 && sampling.sampler == "euler" && sampling.scheduler == "ideogram4" &&
               sampling.steps >= 12 && sampling.denoise == 1 && reuse_steps.empty() && !cache_threshold;
    }
    bool uses_reference_cache() const {
        return model == "flux3" && mode == "speed" && !reference.empty() && init.empty() &&
               sampling.sampler == "euler" && sampling.scheduler == "simple" && sampling.steps >= 8;
    }
    bool needs_negative() const { return cfg != 1 || requires_uncond(sampling.sampler); }
    // _sample_cfgpp_history keeps Comfy's unit-guidance optimization.
    // It substitutes the positive prediction when uncond is absent.
    bool unit_cfg_fallback() const { return cfg == 1 && sampling.sampler == "cfgpp_ud10_ab"; }
    bool evaluates_negative() const { return needs_negative() && !unit_cfg_fallback(); }
};

std::string read_input(const std::filesystem::path& path);
JsonVal cli_fields(int count, char** args);
Request parse_request(const JsonVal& fields, const std::filesystem::path& base = {});
std::vector<Request> parse_jobs(const std::string& data, const std::filesystem::path& base);
std::vector<Request> read_requests(int count, char** args, std::string& jobs_hash);
int postprocess(const std::filesystem::path& image, const std::filesystem::path& reference,
                const std::filesystem::path& output, int count, char** args);
int generate(const std::filesystem::path& manifest, const std::string& kernels,
             const std::filesystem::path& output, std::vector<Request> jobs, const std::string& jobs_hash, bool preview,
             const std::function<uint64_t(uint64_t)>& retain_magic = {}, bool quiet = false,
             ImageCache* persistent = nullptr, bool preload = false, size_t sample_count = 0);

} // namespace xe2::imagegen
