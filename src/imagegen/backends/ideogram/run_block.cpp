// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/device.hpp"
#include <iostream>
#include <iomanip>

namespace xe2::imagegen {
// The immediate and recorded lists both execute in order. All inputs,
// including the original residual, survive a replay without another upload.
int run_block(BlockFixture& f, const std::string& dir, int repeats, bool replay) {
    const int n = f.rows, d = hidden;
    IdeogramDevice device(n, dir);
    auto& l0_ = device.l0_;
    Weights dev;
    const auto start = Clock::now();
    for (auto& [name, t] : f.store.tensors()) {
        if (name == "positions" || name == "block0_output") continue;
        if (device.packed && name.ends_with(".weight") && t.shape.size() == 2) {
            const int rows = int(t.shape[0]), k = int(t.shape[1]);
            const auto* src = reinterpret_cast<const uint16_t*>(t.data);
            std::vector<uint16_t> panel(t.nbytes / 2);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < k; ++c) panel[packed_offset(r,c,k)] = src[size_t(r)*k+c];
            L0Runtime::DmaUnwindGuard guard(l0_);
            dev[name] = l0_.alloc_device(t.nbytes);
            l0_.h2d(dev[name], panel.data(), t.nbytes);
            l0_.sync();
            device.transferred += t.nbytes;
        } else dev[name] = device.upload(f.store, t);
    }
    // Build the SiLU table before recording. Otherwise every graph
    // replay would repeat this one-time setup inside the timed block.
    if (device.packed_swiglu) device.silu_table();
    l0_.sync();
    const double staging = elapsed_ms(start);
    auto dispatch = [&] {
        device.block(dev, dev.at("block0_input"), dev.at("block0_mod"), dev.at("rope"));
    };
    ze_command_list_handle_t graph = nullptr;
    if (replay) {
        graph = l0_.begin_record();
        try { dispatch(); l0_.end_record(graph); }
        catch (...) { l0_.abort_record(); throw; }
    }
    auto execute = [&] {
        if (graph) { l0_.submit_recorded(graph); l0_.sync_queue(); }
        else { dispatch(); l0_.sync(); }
    };
    execute();
    if (l0_.ts_enabled_) {
        if (replay) throw std::invalid_argument("timestamp profiling requires immediate mode");
        l0_.ts_begin();
        auto t = Clock::now();
        execute();
        l0_.ts_dump("ideogram46", elapsed_ms(t));
    }
    std::vector<double> times;
    for (int i = 0; i < repeats; ++i) {
        const auto t = Clock::now();
        execute();
        times.push_back(elapsed_ms(t));
    }
    std::vector<uint16_t> result(n*d);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.d2h(result.data(), device.h, result.size()*2);
    l0_.sync();
    const auto& expected = f.store.get("block0_output");
    const auto metrics = compare(result, {reinterpret_cast<const uint16_t*>(expected.data), result.size()});
    std::cout << std::boolalpha << std::setprecision(10)
              << "{\"device\":" << json_escape(l0_.device_name_) << ",\"arch\":" << json_escape(l0_.arch_tag_)
              << ",\"rows\":" << n << ",\"synthetic\":" << f.synthetic << ",\"replay\":" << replay
              << ",\"device_allocated_bytes\":" << l0_.alloc_device_bytes_.load()
              << ",\"upload_bytes\":" << device.transferred << ",\"stage_ms\":" << staging
              << ",\"relative_l2\":" << metrics.relative_l2 << ",\"cosine\":" << metrics.cosine
              << ",\"max_abs\":" << metrics.max_abs << ",\"different\":" << metrics.different
              << ",\"pass\":" << metrics.passes() << ",\"samples_ms\":[";
    for (size_t i = 0; i < times.size(); ++i) std::cout << (i ? "," : "") << times[i];
    std::sort(times.begin(), times.end());
    std::cout << "],\"median_ms\":" << (times[repeats/2] + times[(repeats-1)/2])/2 << "}\n";
    return metrics.passes() ? 0 : 3;
}

} // namespace xe2::imagegen
