// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sampling.hpp"
#include <array>
#include <cstdint>
#include <stdexcept>

struct JsonVal;

namespace xe2::imagegen {
struct Request;
struct Generation;
struct Components;

// Stable identifiers are used in recipes. The enum is private to this binary
// and its isolated GPU worker. Checkpoints and adapters are not model families.
enum class Family : uint64_t { ideogram, flux3, anima };
enum class Caption { layout, description, none };
enum class LayoutSupport { native, prompt, none };
struct ModelProfile {
    Family family;
    const char *id, *label, *type, *manifest;
    int steps;
    float cfg;
    const char* scheduler;
    int max_side, studio_references;
    std::span<const std::string_view> samplers, schedulers;
    Caption caption;
    bool guidance, adaptive_cache, reference_probe;
    LayoutSupport layout;
    const char* extra_tokenizer = nullptr;
    const char* speed_precision = "INT8";
};

struct Ideogram {
    static constexpr ModelProfile profile{
        Family::ideogram, "ideogram", "Ideogram 4.6 Dev", "ideogram-4.6-dev", "",
        12, 1, "ideogram4", 8192, 16, sampler_names, scheduler_names, Caption::layout, true, true, false, LayoutSupport::native};
    static bool staged_qk(const Request&, float sigma);
    static void configure(Request&, const JsonVal&);
    static void validate_manifest(const JsonVal&);
    static JsonVal memory_plan(const JsonVal&, const Components&);
    static int render(Generation&);
};

struct Flux3 {
    static bool uses_reference_cache(const Request&);
    static constexpr std::string_view samplers[]{"euler", "er_sde"};
    static constexpr std::string_view schedulers[]{"simple", "custom"};
    static constexpr ModelProfile profile{
        Family::flux3, "flux3", "FLUX.3 Image Klein", "flux-3-image-klein", "flux3-int8.json",
        16, 1, "simple", 4096, 10, samplers, schedulers, Caption::description, false, false, true, LayoutSupport::prompt};
    static void configure(Request&, const JsonVal&);
    static void validate_manifest(const JsonVal&);
    static JsonVal memory_plan(const JsonVal&, const Components&);
    static int render(Generation&);
};

struct Anima {
    static constexpr std::string_view samplers[]{"euler"};
    static constexpr std::string_view schedulers[]{"simple", "custom"};
    static constexpr ModelProfile profile{
        Family::anima, "anima", "Anima Turbo 1.2b", "anima-turbo-1.2b", "anima-turbo.json",
        10, 1, "simple", 1920, 0, samplers, schedulers, Caption::none, false, false, false,
        LayoutSupport::none, "t5.json", "BF16 + INT8"};
    static void configure(Request&, const JsonVal&);
    static void validate_manifest(const JsonVal&);
    static JsonVal memory_plan(const JsonVal&, const Components&);
    static int render(Generation&);
};

// Generate parallel CPU and GPU dispatch tables from one list. A CPU-only
// caller never needs to link an inference runtime or initialize Level Zero.
template<class... Backend>
struct Registry {
    static constexpr std::array profiles{Backend::profile...};
    static constexpr auto handlers(auto select) {
        return std::array{select(Backend{})...};
    }
};
using ImageModels = Registry<Ideogram, Flux3, Anima>;
inline constexpr auto& models = ImageModels::profiles;
inline constexpr auto& default_model = models.front();

constexpr const ModelProfile& model_profile(Family family) {
    return models.at(static_cast<size_t>(family));
}
constexpr const ModelProfile& model_profile(std::string_view id) {
    for (const auto& model : models)
        if (id == model.id) return model;
    throw std::invalid_argument("unknown image model");
}
constexpr const ModelProfile& manifest_profile(std::string_view type) {
    for (const auto& model : models)
        if (type == model.type) return model;
    throw std::invalid_argument("unsupported image model, layout or precision");
}
static_assert([] {
    for (size_t i = 0; i < models.size(); ++i) {
        const auto& m = models[i];
        if (static_cast<size_t>(m.family) != i || m.samplers.empty() || m.schedulers.empty() ||
             std::string_view(m.id).empty() ||
            std::string_view(m.id).size() > 32 || model_profile(m.id).family != m.family ||
            manifest_profile(m.type).family != m.family) return false;
    }
    return true;
}());
} // namespace xe2::imagegen
