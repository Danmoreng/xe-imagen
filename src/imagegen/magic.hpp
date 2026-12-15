// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#pragma once
#include "magic_prompt.hpp"
#include "request.hpp"
#include <memory>

namespace xe2::imagegen {
// Separate device lifetime: never apply a Magic Prompt adapter to the
// unpatched thirteen-tap image conditioning encoder.
std::string expand_prompt(const std::filesystem::path& manifest, const std::string& kernels,
                          const std::filesystem::path& lora, const std::filesystem::path& output,
                          const MagicOptions& options);
class StudioSession {
    struct State;
    std::unique_ptr<State> state;
public:
    StudioSession(const std::filesystem::path& manifest, const std::string& kernels,
                  const std::filesystem::path& lora);
    ~StudioSession();
    void enhance(const std::filesystem::path& output, const MagicOptions& options);
    void render(const std::filesystem::path& output, Request job, const std::string& hash);
    Residency info() const;
    void preload(bool speed, const std::filesystem::path& draft, Family family = default_model.family);
};
int magic(const std::filesystem::path& manifest, const std::string& kernels,
          const std::filesystem::path& lora, const std::filesystem::path& output, int count, char** args);
} // namespace xe2::imagegen
