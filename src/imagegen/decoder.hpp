// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#pragma once
#include "device.hpp"

namespace xe2::imagegen {

// One live decoder per render session. GpuContext owns allocations until shutdown.
class Decoder {
    using Word = uint16_t;
    GpuContext& gpu;
    L0Runtime& l0_;
    const SafetensorsStore& source;
    struct Grid {
        int w, h;
        int size() const { return w*h; }
    };
    int capacity = 0;
    DeviceBuffer frames[3], sums_storage, tile_storage, stats_storage;
    std::string branch;
    Weights weights;
    Word *h, *a, *b, *tile;
    void *sums, *stats;
    ze_kernel_handle_t columns, spatial, statistics, normalize, bias, transpose;

    void* weight(const std::string& name, const Shape& dims);
    void conv(const std::string& name, Word* x, Word* y, Grid grid, int in, int out,
              int kernel, int mode = 0, Word* residual = nullptr);
    void norm(const std::string& name, Word* src, Word* dst, Grid grid, int channels, int silu = 1);
    void residual(const std::string& name, Grid grid, int in, int out);
    void attention(Grid grid);
    std::vector<Word> decode_tile(std::span<const Word> input, int w, int height);
    std::vector<Word> encode_tile(std::span<const float> rgb, int w, int height);

public:
    Decoder(GpuContext& device, const SafetensorsStore& vae, int max_pixels = 1024*1024);
    void preload();
    void resize(int pixels);
    int workspace() const { return capacity; }
    std::vector<Word> decode(std::span<const Word> input, int w = 1024, int height = 1024, bool wide = false);
    // Returns the posterior means. No random posterior sampling.
    std::vector<Word> encode_rgb(std::span<const float> rgb, int w, int height);
};

} // namespace xe2::imagegen
