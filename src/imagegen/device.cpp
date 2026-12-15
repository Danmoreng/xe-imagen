// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "device.hpp"
#include "plan.hpp"
#include <cstdlib>

namespace xe2::imagegen {

Device::Device(int n, const std::string& dir, int row_width) : rows(n) {
    if (l0_.allow_kernel_spills_ || (l0_.arch_tag_ != "bmg_g21" && l0_.arch_tag_ != "bmg_g31"))
        throw std::runtime_error("need a Battlemage device with the spill gate enabled");
    auto ops = l0_.load_module(dir, "qwen4_ops");
    image = l0_.load_module(dir, "ideogram46");
    mm = l0_.get_kernel(ops, "qwen4_bf16_gemm_xmx_fast");
    norm = l0_.get_kernel(image, "id46_norm");
    if (l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_NO_FUSED_NORM"))
        norm_bridge = l0_.get_kernel(image, "id46_norm_bridge");
    block_rope = l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_NO_BLOCK_ROPE");
    rotate = block_rope ? l0_.get_kernel(image, "id46_qk_rope_block")
                        : l0_.get_kernel(image, "id46_qk_rope");
    attention = l0_.get_kernel(image, "id46_attention");
    swiglu = l0_.get_kernel(image, "id46_swiglu");

    wide = l0_.get_kernel(ops, "qwen4_bf16_gemm_xmx_v2");
    const auto* disable = std::getenv("XE_NO_BF16_V2");
    use_wide = !disable || std::atoi(disable) == 0;
    encoder_panels = l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_NO_ENC_PANEL");
    packed = use_wide && l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_ROW_MAJOR");
    if (packed) {
        packed_gemm = l0_.get_kernel(image, "id46_packed_gemm");
        packed_tall = l0_.get_kernel(image, "id46_packed_tall");
        if (!std::getenv("XE_IMAGEGEN_NO_FUSED_FFN"))
            packed_swiglu = l0_.get_kernel(image, "id46_packed_swiglu");
    }
    if (l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_NO_SLM"))
        shared_attention = l0_.get_kernel(image, "id46_attention_slm");
    n = std::max(n, image_rows); // minimum staging and tiled feed-forward workspace
    a = static_cast<uint16_t*>(l0_.alloc_device(2ULL*n*row_width));
    h = static_cast<uint16_t*>(l0_.alloc_device(2ULL*n*row_width));
    qkv = static_cast<uint16_t*>(l0_.alloc_device(6ULL*n*row_width));
}

// Enqueue once on the same in-order stream as the consumers. Generate on
// device to preserve the original exp, division and BF16 rounding.
const uint16_t* Device::silu_table() {
    if (!silu_values) {
        auto init = l0_.get_kernel(image, "id46_gu_table");
        auto* table = static_cast<uint16_t*>(l0_.alloc_device(silu_table_bytes));
        l0_.launch(init, 256, 1, 1, 256, 1, 1, table);
        silu_values = table;
    }
    return silu_values;
}

void* Device::upload(const SafetensorsStore& store, const TensorView& t, void* dest) {
    if (!dest) dest = l0_.alloc_device(t.nbytes);
    stream.upload(store, t, dest);
    transferred += t.nbytes;
    return dest;
}

} // namespace xe2::imagegen
