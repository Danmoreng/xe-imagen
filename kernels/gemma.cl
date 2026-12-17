// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Shared 64x64 XMX tile with FP32 stores for Gemma residuals.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT OFF
#include "xmx_tile.clh"
#define SG __attribute__((intel_reqd_sub_group_size(16)))
kernel void eg_cast(global const float *src, global ushort *dst) {
    int i = get_global_id(0);
    dst[i] = intel_convert_bfloat16_as_ushort(src[i]);
}
SG kernel void eg_linear(global const ushort *A, global const ushort *W, global float *Y, int M, int N,
                         int K) {
    int sg = get_sub_group_id(), col = get_sub_group_local_id();
    int m0 = get_group_id(1) * 64 + (sg / 4) * 32, n0 = get_group_id(0) * 64 + (sg % 4) * 16;
    if (m0 >= M)
        return;
    float8 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (int k = 0; k < K; k += 32) {
        ushort a[64];
        uint w[16];
        GEMM_LOAD(k, a, w);
        GEMM_DPAS(a, w);
    }
    for (int i = 0; i < 8; i++) {
        int r = m0 + i, j = r * N + n0 + col;
        if (r < M)
            Y[j] = acc0[i];
        if (r + 8 < M)
            Y[j + 8 * N] = acc1[i];
        if (r + 16 < M)
            Y[j + 16 * N] = acc2[i];
        if (r + 24 < M)
            Y[j + 24 * N] = acc3[i];
    }
}
SG kernel void eg_norm(global float *dst, global const float *x, global const float *gain,
                       global const float *residual, int width, float scale, float pre) {
    int base = get_group_id(0) * width, t = get_local_id(0);
    float s = 0;
    for (int j = t; j < width; j += 64) {
        float f = x[base + j] * pre;
        s += f * f;
    }
    float inv = 1.0f / sqrt(work_group_reduce_add(s) / width + 1e-6f);
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int j = t; j < width; j += 64) {
        int i = base + j;
        dst[i] = (x[i] * pre * inv * (gain ? gain[j] : 1.0f) + (residual ? residual[i] : 0.f)) * scale;
    }
}
kernel void eg_rope(global float *x, int heads, int dim, int grid, global const float2 *table) {
    int i = get_global_id(0), d = grid ? dim / 2 : dim, j = i % (d / 2), row = i / (heads * dim / 2);
    int base = (i / (d / 2)) * d + j;
    float2 cs = table[row * (dim / 2) + i % (dim / 2)];
    float c = cs.x, s = cs.y, u = x[base], v = x[base + d / 2];
    x[base] = u * c - v * s;
    x[base + d / 2] = u * s + v * c;
}
// One work group per query and head. Keep scores local even for 280*9
// vision patches. Only the 256-wide text heads have a symmetric window.
SG kernel void eg_attention(global float *dst, global const float *q, global const float *k,
                            global const float *v, int rows, int heads, int dim, int kv) {
    local float prob[2520];
    int r = get_group_id(0), t = get_local_id(0), ls = get_local_size(0), row = r / heads;
    int offset = (r % heads) * kv / heads * dim;
    int lo = dim == 256 ? max(0, row - 512) : 0, hi = dim == 256 ? min(rows, row + 513) : rows;
    float peak = -INFINITY;
    for (int i = lo + t; i < hi; i += ls) {
        float4 sum = 0;
        for (int j = 0; j < dim; j += 4)
            sum = fma(vload4(0, q + r * dim + j), vload4(0, k + i * kv * dim + offset + j), sum);
        float score = dot(sum, (float4)1);
        prob[i] = score;
        peak = max(peak, score);
    }
    peak = work_group_reduce_max(peak);
    float total = 0;
    for (int i = lo + t; i < hi; i += ls) {
        prob[i] = exp(prob[i] - peak);
        total += prob[i];
    }
    float inv = 1.f / work_group_reduce_add(total);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = t; j < dim; j += ls) {
        float sum = 0;
        for (int i = lo; i < hi; i++)
            sum = fma(prob[i] * inv, v[i * kv * dim + offset + j], sum);
        dst[r * dim + j] = sum;
    }
}
kernel void eg_gate(global float *dst, global const float *factor, int width, int stride) {
    int i = get_global_id(0);
    float u = dst[i], x = convert_float(convert_half_rte(u));
    float g = 0.5f * x * (1 + tanh(0.7978845608f * x * (1 + 0.044715f * x * x)));
    dst[i] = (u <= -10  ? 0.f
              : u >= 10 ? u
                        : convert_float(convert_half_rte(g))) *
             factor[i / width * stride + i % width];
}
kernel void eg_patches(global float *dst, global const float *x, global const float *weight,
                       global const float *pos, int cols) {
    int i = get_global_id(0), r = i / 768, c = i % 768;
    float4 sum = 0;
    for (int j = 0; j < 768; j += 4) {
        float4 w = convert_float4(convert_half4_rte(vload4(0, weight + c * 768 + j)));
        sum = fma(w, vload4(0, x + r * 768 + j), sum);
    }
    dst[i] = dot(sum, (float4)1) + pos[(r % cols) * 768 + c] + pos[(10240 + r / cols) * 768 + c];
}
kernel void eg_pool(global float *dst, global const float *x, int cols) {
    int i = get_global_id(0), r = i / 768;
    int base = (r / (cols / 3) * 3 * cols + r % (cols / 3) * 3) * 768 + i % 768;
    float sum = 0;
    for (int a = 0; a < 9; a++)
        sum += x[base + (a / 3 * cols + a % 3) * 768];
    dst[i] = sum / 9.f * sqrt(768.f);
}
