// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#pragma once
#include "block.hpp"
#include "device_buffer.hpp"
#include <chrono>

namespace xe2::imagegen {

using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

using Weights = std::map<std::string, void*>;

// Own the runtime before any buffers or transfer banks that depend on it.
struct GpuContext {
    L0Runtime l0_;
    SafetensorsStore::H2DStream stream{l0_};
    explicit GpuContext(const std::string& dir);
    ze_module_handle_t module(const std::string& stem);
    ze_kernel_handle_t kernel(const std::string& name);
    ze_kernel_handle_t mm, wide, swiglu;
    ze_kernel_handle_t packed_gemm = nullptr, packed_tall = nullptr, packed_swiglu = nullptr;
    bool use_wide, packed, encoder_panels;
    size_t transferred = 0;
    const uint16_t* silu_table();
    // Single-head spatial attention with transposed V and a tiled score buffer.
    void vae_attention(uint16_t* q, uint16_t* k, uint16_t* vt, uint16_t* output,
                       uint16_t* tile, int count, int width, int stride, int batch);
    void gemm(uint16_t* x, void* w, uint16_t* y, int rows, int cols, int k);
    void* upload(const SafetensorsStore& store, const TensorView& t, void* dest = nullptr);

    uint16_t* silu_values = nullptr;
private:
    std::string directory;
    std::map<std::string, ze_module_handle_t> modules;
};

// Both Qwen towers can borrow the idle projection buffers. Sizes are in bytes.
struct RowArena {
    int rows = 0, capacity_rows = 0;
    DeviceBuffer a_storage, h_storage, qkv_storage;
    uint16_t *a = nullptr, *h = nullptr, *qkv = nullptr;
    void resize(L0Runtime& rt, int n, int row_width);
};

struct IdeogramArena : RowArena {
    std::map<const uint8_t*,void*> conditioning;
    DeviceBuffer code_storage, scale_storage;
    void* activation_codes = nullptr;
    void* activation_scales = nullptr;
};

struct IdeogramKernels {
    ze_kernel_handle_t norm, rotate, attention;
    bool block_rope;
    ze_kernel_handle_t shared_attention = nullptr, norm_bridge = nullptr;
    bool use_shared_attention(int n) const { return shared_attention && n >= (speed_attention ? 598 : 768); }
    // Set only by generate. Captured block and trajectory tests retain BF16.
    ze_kernel_handle_t qkv_quant = nullptr, qkv_prefill = nullptr;
    ze_kernel_handle_t gu_w8 = nullptr;
    ze_kernel_handle_t norm_quant = nullptr, speed_attention = nullptr;
    ze_kernel_handle_t rotate_pack_qk = nullptr, pack_qk = nullptr, attention_i8 = nullptr;
    ze_kernel_handle_t v_peaks = nullptr, v_scales = nullptr, pack_v = nullptr, attention_qkv = nullptr;
    static constexpr int staged_min_rows = 8192, i8_min_rows = 16384;
    static constexpr bool staged_range(int n) { return n >= staged_min_rows && n < i8_min_rows; }
    bool use_i8_attention(int n) const { return attention_i8 && n >= i8_min_rows; }
    bool use_i8_v(int n) const { return gu_w8 && attention_qkv && use_i8_attention(n); }
};

struct IdeogramDevice : GpuContext, IdeogramKernels, IdeogramArena {
    bool prepared_mods = false;
    IdeogramDevice(int n, const std::string& dir);
    void resize_rows(int n) { resize(l0_, n, hidden); }
    void block(const Weights& dev, void* x, void* modulation, void* rope,
               bool precomputed = false, const Weights* next = nullptr, bool staged = false);
};

int render(const std::filesystem::path& manifest, const std::filesystem::path& inputs,
           const std::string& kernels, const std::filesystem::path& output,
           const std::filesystem::path& capture, bool benchmark);
int denoise(const std::filesystem::path& manifest, const std::filesystem::path& capture,
            const std::string& kernels, const std::filesystem::path& output);

} // namespace xe2::imagegen
