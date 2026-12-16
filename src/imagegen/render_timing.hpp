// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include <ostream>
#include <vector>

namespace xe2::imagegen {
// Preflight visits all jobs before the first render. Attribute per-job work
// to its owner and charge the shared setup only once, to the first image.
class RenderTiming {
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    struct Entry { double input = 0, tokens = 0; };
    std::vector<Entry> jobs;
    static double ms(Time a, Time b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
public:
    explicit RenderTiming(size_t count) : jobs(count) {}
    void prepare(size_t i, Time start, Time tokenize) {
        const auto now = Clock::now();
        jobs[i] = {ms(start, now), ms(tokenize, now)};
    }
    void begin(Time start) {
        double shared = ms(start, Clock::now());
        for (const auto& job : jobs) shared -= job.input;
        jobs.front().input += shared;
    }
    void write(std::ostream& row, size_t i, Time start, Time decoded, Time png, Time end,
               double load, double encode, int compression) const {
        const auto& job = jobs[i];
        row << ",\"timing_version\":2,\"load_ms\":" << load
            << ",\"tokenize_ms\":" << job.tokens << ",\"encode_ms\":" << encode
            << ",\"through_decode_s\":" << (job.input + ms(start, decoded)) / 1000
            << ",\"png_compression\":" << (compression < 0 ? 1 : compression)
            << ",\"png_write_ms\":" << ms(png, end)
            << ",\"through_png_s\":" << (job.input + ms(start, end)) / 1000;
    }
};
} // namespace xe2::imagegen
