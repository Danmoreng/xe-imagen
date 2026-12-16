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

// A single command stream owns all device allocations until the job ends.
struct Device {
    L0Runtime l0_;
    SafetensorsStore::H2DStream stream{l0_};
    ze_module_handle_t image, vision = nullptr;
    ze_module_handle_t vision_module(const std::string& kernels) {
        if (!vision) vision = l0_.load_module(kernels,"qwen4_vision");
        return vision;
    }
    ze_kernel_handle_t mm, wide, norm, rotate, attention, swiglu;
    int rows, capacity_rows = 0;
    DeviceBuffer a_storage, h_storage, qkv_storage;
    uint16_t *a = nullptr, *h = nullptr, *qkv = nullptr;
    void resize_rows(int n, int row_width = hidden);
    size_t transferred = 0;
    // Only the live Studio session owns these mapped conditioning tensors.
    std::map<const uint8_t*,void*> conditioning;
    bool use_wide;
    bool packed;
    bool encoder_panels, block_rope;
    ze_kernel_handle_t packed_gemm = nullptr, packed_tall = nullptr, shared_attention = nullptr;
    uint16_t* silu_values = nullptr;
    const uint16_t* silu_table();
    bool use_shared_attention(int n) const { return shared_attention && n >= (speed_attention ? 598 : 768); }
    ze_kernel_handle_t norm_bridge = nullptr, packed_swiglu = nullptr;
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
    DeviceBuffer code_storage, scale_storage;
    void* activation_codes = nullptr;
    void* activation_scales = nullptr;
    bool prepared_mods = false;
    Device(int n, const std::string& dir, int row_width = hidden);
    // Single-head spatial attention with transposed V and a tiled score buffer.
    void vae_attention(uint16_t* q, uint16_t* k, uint16_t* vt, uint16_t* output,
                       uint16_t* tile, int count, int width, int stride, int batch);
    void gemm(uint16_t* x, void* w, uint16_t* y, int rows, int cols, int k);
    void* upload(const SafetensorsStore& store, const TensorView& t, void* dest = nullptr);
    void block(const Weights& dev, void* x, void* modulation, void* rope,
               bool precomputed = false, const Weights* next = nullptr, bool staged = false);
};

int render(const std::filesystem::path& manifest, const std::filesystem::path& inputs,
           const std::string& kernels, const std::filesystem::path& output,
           const std::filesystem::path& capture, bool benchmark);
int denoise(const std::filesystem::path& manifest, const std::filesystem::path& capture,
            const std::string& kernels, const std::filesystem::path& output);

} // namespace xe2::imagegen
