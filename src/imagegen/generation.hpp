// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "request.hpp"
#include <chrono>

namespace xe2::imagegen {
// Borrowed for one synchronous invocation. Persistent state must not retain
// addresses into jobs, output paths or the caller's callback.
struct Generation {
    const std::filesystem::path& manifest;
    const std::string& kernels;
    const std::filesystem::path& output;
    std::vector<Request>& jobs;
    const std::string& jobs_hash;
    const std::function<uint64_t(uint64_t)>& retain_magic;
    ImageCache& cache;
    bool persistent, preview, quiet, preload;
    size_t sample_count;
    std::chrono::steady_clock::time_point begin;
};
} // namespace xe2::imagegen
