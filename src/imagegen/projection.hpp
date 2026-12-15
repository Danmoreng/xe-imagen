// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include "l0_runtime.hpp"

namespace xe2::imagegen::projection {
// Shared launch contracts. The backend decides which weight layout to
// prepare and whether its activation quantizer already produced the codes.
inline void w8a8(L0Runtime& rt, ze_kernel_handle_t kernel, const void* codes, const void* scales,
                 const void* weights, const void* weight_scales, void* output, int rows, int cols, int k) {
    // Long sequences amortize each weight read over twice as many rows.
    const int tile = rows >= 4096 ? 256 : 128;
    rt.launch(kernel, cols/256, (rows+tile-1)/tile, 1, 2*tile, 1, 1,
              codes, scales, weights, weight_scales, output, rows, cols, k);
}

inline void packed_bf16(L0Runtime& rt, ze_kernel_handle_t wide, ze_kernel_handle_t tall,
                        const void* input, const void* weights, void* output,
                        int rows, int cols, int k, int residual_width) {
    const bool project_back = rows >= 4096 && cols == residual_width;
    const int tile = project_back ? 256 : 128;
    rt.launch(project_back ? tall : wide, cols/(project_back ? 256 : 512),
              (rows+tile-1)/tile, 1, 512, 1, 1, input, weights, output, rows, cols, k);
}
} // namespace xe2::imagegen::projection
