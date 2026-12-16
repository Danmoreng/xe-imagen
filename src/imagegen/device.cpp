// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "device.hpp"
#include "plan.hpp"
#include <cstdlib>
#include <cmath>

namespace xe2::imagegen {

ze_module_handle_t GpuContext::module(const std::string& stem) {
    if (auto it = modules.find(stem); it != modules.end()) return it->second;
    auto handle = l0_.load_module(directory,stem);
    modules.emplace(stem,handle);
    return handle;
}

ze_kernel_handle_t GpuContext::kernel(const std::string& name) {
    // The offline build validates this same table against the compiled
    // entry points on each target. Only load a module on first use.
    static const std::map<std::string,std::string> stems{
#define XE_KERNEL(stem, entry) {#entry, #stem},
#include "../../kernels/entries.def"
#undef XE_KERNEL
    };
    auto it = stems.find(name);
    if (it == stems.end()) throw std::invalid_argument("Unknown image kernel " + name);
    return l0_.get_kernel(module(it->second),name);
}

GpuContext::GpuContext(const std::string& dir) : directory(dir) {
    if (l0_.allow_kernel_spills_ || !l0_.support_.supported())
        throw std::runtime_error("need a Battlemage device with the spill gate enabled");
    auto ops = module("qwen4_ops");
    mm = l0_.get_kernel(ops, "qwen4_bf16_gemm_xmx_fast");
    swiglu = kernel("id46_swiglu");

    wide = l0_.get_kernel(ops, "qwen4_bf16_gemm_xmx_v2");
    use_wide = !env_flag("XE_NO_BF16_V2");
    encoder_panels = !env_flag("XE_IMAGEGEN_NO_ENC_PANEL");
    packed = use_wide && !env_flag("XE_IMAGEGEN_ROW_MAJOR");
    if (packed) {
        packed_gemm = kernel("id46_packed_gemm");
        packed_tall = kernel("id46_packed_tall");
        if (!env_flag("XE_IMAGEGEN_NO_FUSED_FFN"))
            packed_swiglu = kernel("id46_packed_swiglu");
    }
}

IdeogramDevice::IdeogramDevice(int n, const std::string& dir) : GpuContext(dir) {
    norm = kernel("id46_norm");
    if (!env_flag("XE_IMAGEGEN_NO_FUSED_NORM"))
        norm_bridge = kernel("id46_norm_bridge");
    block_rope = !env_flag("XE_IMAGEGEN_NO_BLOCK_ROPE");
    rotate = block_rope ? kernel("id46_qk_rope_block")
                        : kernel("id46_qk_rope");
    attention = kernel("id46_attention");
    if (!env_flag("XE_IMAGEGEN_NO_SLM"))
        shared_attention = kernel("id46_attention_slm");
    resize_rows(n);
}

void RowArena::resize(L0Runtime& l0_, int n, int row_width) {
    // Drop old storage before growing to keep the peak within the plan.
    // Publish views only after all three allocations have succeeded.
    rows = capacity_rows = 0;
    a = h = qkv = nullptr;
    a_storage.reset();
    h_storage.reset();
    qkv_storage.reset();
    const int capacity = std::max(n, image_rows);
    const size_t bytes = 2ULL * capacity * row_width;
    DeviceBuffer next_a(l0_, bytes), next_h(l0_, bytes), next_qkv(l0_, 3 * bytes);
    a_storage = std::move(next_a);
    h_storage = std::move(next_h);
    qkv_storage = std::move(next_qkv);
    a = a_storage.get<uint16_t>();
    h = h_storage.get<uint16_t>();
    qkv = qkv_storage.get<uint16_t>();
    capacity_rows = capacity;
    rows = n;
}

// Enqueue once on the same in-order stream as the consumers. Generate on
// device to preserve the original exp, division and BF16 rounding.
const uint16_t* GpuContext::silu_table() {
    if (!silu_values) {
        auto init = kernel("id46_gu_table");
        DeviceBuffer owned(l0_, silu_table_bytes);
        auto* table = owned.get<uint16_t>();
        l0_.launch(init, 256, 1, 1, 256, 1, 1, table);
        silu_values = table;
        owned.release();
    }
    return silu_values;
}

void GpuContext::vae_attention(uint16_t* q, uint16_t* k, uint16_t* vt, uint16_t* output,
                           uint16_t* tile, int count, int width, int stride, int batch) {
    auto softmax = kernel("xe_vae_softmax");
    const auto scale = static_cast<float>(1.0 / std::sqrt(double(width)));
    for (int i = 0; i < count; i += batch) {
        const int rows = std::min(count-i, batch);
        gemm(q+size_t(i)*width, k, tile, rows, stride, width);
        l0_.launch(softmax, rows,1,1, 256,1,1, tile,count,stride,scale);
        gemm(tile, vt, output+size_t(i)*width, rows, width, stride);
    }
}

void GpuContext::gemm(uint16_t* x, void* w, uint16_t* y, int rows, int cols, int k) {
    if (rows <= 0 || cols <= 0 || k <= 0 || k % 32)
        throw std::invalid_argument("Invalid GEMM dimensions");
    if ((cols != 128 && cols%256 != 0) || !use_wide)
        l0_.launch(mm, (cols+63)/64, (rows+63)/64,1, 128,1,1, x,w,y,rows,cols,k);
    else {
        const int n = cols == 128 ? 4 : 8;
        l0_.launch(wide, cols/(n*32),(rows+255)/256,1, n*64,1,1, x,w,y,rows,cols,k,n);
    }
}

void* GpuContext::upload(const SafetensorsStore& store, const TensorView& t, void* dest) {
    DeviceBuffer owned(l0_, dest ? 0 : t.nbytes);
    if (!dest) dest = owned.get();
    stream.upload(store, t, dest);
    transferred += t.nbytes;
    owned.release();
    return dest;
}

} // namespace xe2::imagegen
