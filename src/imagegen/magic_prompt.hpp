// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen Magic Prompt decode modes.
#pragma once

#include "snapback.hpp"
#include <functional>
#include <string>
#include <string_view>

namespace xe2::imagegen {

struct MagicOptions {
    std::string prompt;
    bool studio_uploads = false;
    bool grounding = false, relationship = false, flux_caption = false;
    bool base_model() const { return grounding || relationship || flux_caption; }
    std::string mode = "quality";
    std::filesystem::path dflash;
    int draft_tokens = 7;
    std::string text_precision = "auto";
    std::string draft = "auto";
    int width = 0, height = 0, max_length = 2048, top_k = 20;
    std::uint64_t seed = 0;
    double top_p = 0.8, temperature = 0.7;
    std::vector<std::filesystem::path> images;

    std::string_view precision() const {
        if (text_precision!="auto") return text_precision;
        if (mode=="reference") return "legacy";
        return mode=="speed" ? "w8a16" : "bf16";
    }

    bool compact_weights() const {
        const auto p = precision();
        return p == "w8a16" || p == "w8a8" || (p == "legacy" && mode == "speed");
    }

    uint64_t cold_device_budget() const {
        // Includes staging. Vision runs before the cold language load.
        return ((compact_weights() ? 10ULL : 18ULL) << 30) +
               (dflash.empty() ? 0 : (1296ULL << 20));
    }

    int window() const {
        return precision()=="legacy" && draft_tokens>3 ? 3 : draft_tokens;
    }

    std::string_view drafter() const {
        if (draft != "auto") return draft;
        if (!dflash.empty()) return "dflash";
        return temperature == 0 && mode != "reference" ? "lookup" : "off";
    }
};

using MagicGenerate = std::function<std::string(const std::string& raw)>;

// Keep system instructions separate from the model. The generator receives
// a complete chat for encode_raw(), with one image pad per source image.
struct MagicTemplates {
    std::string brief, caption, edit;
    std::string compose(const MagicOptions& options, std::span<const Image> images,
                        const MagicGenerate& generate) const;
};

MagicOptions magic_options(int count, char** args);
std::string magic_caption(const std::filesystem::path& tokenizer_dir, const MagicOptions& options,
                          std::span<const Image> images, const MagicGenerate& generate);

} // namespace xe2::imagegen
