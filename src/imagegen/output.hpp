// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include <filesystem>
#include <stdexcept>

namespace xe2::imagegen {
// Local outputs can contain model-derived tensors and must stay outside
// worktrees. Resolve relative paths and existing symlinks before checking.
inline void check_output_directory(const std::filesystem::path& output) {
    namespace fs = std::filesystem;
    const auto path = fs::weakly_canonical(fs::absolute(output));
    for (auto p = path; p.has_relative_path(); p = p.parent_path()) {
        const auto git = p / ".git";
        if (fs::is_regular_file(git) || fs::exists(git / "HEAD"))
            throw std::invalid_argument("output must be outside Git");
    }
}

inline void check_output(const std::filesystem::path& output) {
    if (output.empty() || std::filesystem::exists(output)) throw std::invalid_argument("use a new run directory");
    check_output_directory(output);
}
} // namespace xe2::imagegen
