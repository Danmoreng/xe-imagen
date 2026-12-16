// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "common_bf16.clh"

// Qwen3-VL-8B, one text-only caption. No padding, cache, final norm or LM head.
// In the image module SG16, expand_bf and the subgroup extensions are shared.
#define ENC_WIDTH 4096
#define ENC_KV 1024

// The reference looks up BF16 embedding rows and widens them for the residual.
kernel void id46_enc_init(global const ushort* embedding, global float* residual) {
    const int i = get_global_id(0);
    residual[i] = expand_bf(embedding[i]);
}

// Apply H256 to the FP32 activation instead of expanding an entire weight
// matrix. The regular Hadamard is symmetric. Each low radix-4 digit uses
// pair sums and shuffled differences, each high digit stays in registers.
// One SIMD16 group per 256 consecutive elements. Works in place.
SG16 kernel void id46_enc_rotate(global float* x) {
    global uint* base = (global uint*)x + get_group_id(0) * 256;
    const float16 src = (float16)(as_float8(intel_sub_group_block_read8(base)),
                                  as_float8(intel_sub_group_block_read8(base + 128)));
    float a[16], b[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float u = src[j];
        float v = sub_group_shuffle_xor(u, 1);
        u = (u + v) + sub_group_shuffle_xor(u - v, 2);
        v = sub_group_shuffle_xor(u, 4);
        a[j] = (u + v) + sub_group_shuffle_xor(u - v, 8);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        b[j] = (a[j] + a[j ^ 1]) + (a[j ^ 2] - a[j ^ 3]);
    float16 dst;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        dst[j] = ((b[j] + b[j ^ 4]) + (b[j ^ 8] - b[j ^ 12])) * (1.0f / 16.0f);
    intel_sub_group_block_write8(base, as_uint8(dst.lo));
    intel_sub_group_block_write8(base + 128, as_uint8(dst.hi));
}

// Groups (out_features,ceil(tokens/32),1), local (64,1,1). Four subgroups share one
// output column. Each subgroup reads 64 K elements per iteration and
// accumulates up to eight tokens. All projection arithmetic stays FP32.
SG16 kernel void id46_enc_linear(global const float* x, global const char* weight,
    global const float* scale, global float* out, int k, int add_residual, int tokens) {
    const int col = get_group_id(0), n = get_num_groups(0);
    const int row = get_group_id(1)*32 + get_sub_group_id()*8, lane = get_sub_group_local_id();
    float4 sums[8] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int j = lane * 4; j < k; j += 64) {
        const float4 w = convert_float4(vload4(0, weight + col*k + j));
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (row+t < tokens)
                sums[t] = fma(vload4(0, x + (row+t)*k + j), w, sums[t]);
        }
    }
    const float s = scale[col];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (row+t < tokens) {
            const float2 pair = sums[t].lo + sums[t].hi;
            const float value = sub_group_reduce_add(pair.x + pair.y) * s;
            const int index = (row+t)*n + col;
            if (!lane) out[index] = add_residual ? out[index] + value : value;
        }
    }
}

// One 256-thread group per token.
static inline void encoder_rms(global const float* residual, global const ushort* gain,
                             global float* out, int width, local float* sums) {
    const int offset = get_group_id(0) * width, tid = get_local_id(0);

    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = residual[offset+i];
        sum = fma(v, v, sum);
    }
    const float partial = sub_group_reduce_add(sum);
    if (!(tid & 15)) sums[tid >> 4] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float total = sub_group_reduce_add(sums[tid]);
        if (!tid) sums[0] = 1.0f / sqrt(total / width + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sums[0];
    for (int i = tid; i < width; i += 256)
        out[offset+i] = residual[offset+i] * inv * expand_bf(gain[i]);
}

SG16 kernel void id46_enc_rms(global const float* x, global const ushort* gain, global float* out) {
    local float sums[16];
    encoder_rms(x, gain, out, 4096, sums);
}
SG16 kernel void flux3_enc_rms(global const float* x, global const ushort* gain, global float* out) {
    local float sums[16];
    encoder_rms(x, gain, out, 2560, sums);
}
// Groups (heads,tokens,1), local (16,1,1). Text positions on all axes
// coincide. Apply per-head RMSNorm followed by split-half RoPE.
SG16 kernel void id46_enc_rope(global float* x, global const ushort* gain,
                              global const float2* angles) {
    const int row = get_group_id(1), lane = get_sub_group_local_id();
    const int offset = (row * get_num_groups(0) + get_group_id(0)) * 128;
    float sum = 0.0f;
    for (int i = lane; i < 128; i += 16) {
        const float v = x[offset+i];
        sum = fma(v, v, sum);
    }
    const float inv = 1.0f / sqrt(sub_group_reduce_add(sum) / 128.0f + 1e-6f);
    for (int i = lane; i < 64; i += 16) {
        const float2 cs = angles[row*64 + i];
        const float a = x[offset+i] * inv * expand_bf(gain[i]);
        const float b = x[offset+64+i] * inv * expand_bf(gain[64+i]);
        x[offset+i] = a*cs.x - b*cs.y;
        x[offset+64+i] = a*cs.y + b*cs.x;
    }
}

// Groups (32,tokens,1), local (16,1,1). One subgroup owns a query.
// Causal grouped-query attention, four query heads per KV head.
SG16 kernel void id46_enc_attention(global const float* q, global const float* k,
                                    global const float* v, global float* out, int past) {
    const int head = get_group_id(0), row = get_group_id(1);
    const int lane = get_sub_group_local_id();
    const int index = row * ENC_WIDTH + head * 128 + lane;
    float query[8], result[8] = {0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) query[i] = q[index + i*16];
    float maximum = -INFINITY, denom = 0.0f;
    for (int t = 0; t <= (past < 0 ? min(row,-past-1) : row+past); ++t) {
        const int base = t * ENC_KV + (head / 4) * 128 + lane;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fma(query[i], k[base+i*16], dot);
        const float score = sub_group_reduce_add(dot) * 0.08838834764831845f;
        const float next = fmax(maximum, score);
        const float rescale = exp(maximum - next), p = exp(score - next);
        #pragma unroll
        for (int i = 0; i < 8; ++i) result[i] = fma(p, v[base+i*16], result[i]*rescale);
        denom = denom*rescale + p;
        maximum = next;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[index + i*16] = result[i] / denom;
}

kernel void id46_enc_swiglu(global float* gate, global const float* up) {
    const int i = get_global_id(0);
    const float a = gate[i];
    gate[i] = (a / (1.0f + exp(-a))) * up[i];
}

// Qwen text prefill. Groups (N/32,ceil(tokens/4),1), local (64,1,1).
// Share four input rows across eight columns per subgroup. The dot for
// each individual output uses the same FP32 lanes, FMA order, reduction
// tree and single output scale as id46_enc_linear, including partial tiles.
SG16 kernel void id46_enc_linear_tiled(global const float* x, global const char* weight,
    global const float* scale, global float* out, int k, int add_residual, int tokens) {
    const int col = get_group_id(0)*32 + get_sub_group_id()*8, n = get_num_groups(0)*32;
    const int row = get_group_id(1)*4, lane = get_sub_group_local_id();
    float4 sums[8][4] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int j = lane*4; j < k; j += 64) {
        float4 a[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            a[r] = row+r < tokens ? vload4(0, x + (row+r)*k + j) : (float4)(0);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 b = convert_float4(vload4(0, weight + (col+c)*k + j));
            #pragma unroll
            for (int r = 0; r < 4; ++r) sums[c][r] = fma(a[r], b, sums[c][r]);
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float s = scale[col+c];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 pair = sums[c][r].lo + sums[c][r].hi;
            const float value = sub_group_reduce_add(pair.x + pair.y) * s;
            const int index = (row+r)*n + col+c;
            if (!lane && row+r < tokens) out[index] = add_residual ? out[index] + value : value;
        }
    }
}

// Optional XMX prefill. Groups (N/128,ceil(tokens/32),1), local (64,1,1).
// Each subgroup owns 32 rows x 32 columns. Read unmodified signed INT8
// rows as transposed dwords and widen each code exactly to BF16. Split
// the rotated FP32 activation into a BF16 value and its BF16 remainder.
// The two DPAS streams accumulate independently in FP32 before scaling.
// This retains more precision than a single BF16 pass but changes rounding
// versus id46_enc_linear. No temporary weight or activation panels.
SG16 kernel void id46_enc_linear_xmx(global const float* x, global const char* weight,
    global const float* scale, global float* out, int k, int add_residual, int tokens) {
    const int col = get_group_id(0)*128 + get_sub_group_id()*32, n = get_num_groups(0)*128;
    const int row = get_group_id(1)*32, lane = get_sub_group_local_id();
    float8 major[2][4] = {0}, minor[2][4] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int j = 0; j < k; j += 32) {
        uint codes[2][8];
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)weight,
                k, n, k, (int2)(j/4, col+16*c), codes[c]);
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            int8 w[2];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const char16 bytes = as_char16(vload4(b,codes[c]));
                const ushort8 first = intel_convert_bfloat168_as_ushort8(convert_float8(bytes.lo));
                const ushort8 second = intel_convert_bfloat168_as_ushort8(convert_float8(bytes.hi));
                w[c] = as_int8((ushort16)(first, second));
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                // Xe2 block reads zero-fill rows outside the final tile.
                uint tile[8];
                intel_sub_group_2d_block_read_32b_8r16x1c((global void*)x,
                    4*k, tokens, 4*k, (int2)(j+16*b, row+8*r), tile);
                const float8 a = as_float8(vload8(0, tile));
                const ushort8 hi = intel_convert_bfloat168_as_ushort8(a);
                const float8 diff = a - as_float8(convert_uint8(hi) << 16);
                const ushort8 lo = intel_convert_bfloat168_as_ushort8(diff);
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    major[c][r] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(hi), w[c], major[c][r]);
                    minor[c][r] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(lo), w[c], minor[c][r]);
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int channel = col + 16*c + lane;
        const float s = scale[channel];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float8 values = (major[c][r] + minor[c][r]) * s;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = row + 8*r + i;
                const int index = t*n + channel;
                if (t < tokens) out[index] = add_residual ? out[index] + values[i] : values[i];
            }
        }
    }
}

// Like qwen4_bf16_gemm_xmx_v2, visit all rows of a panel before advancing
// across N. Each 256-channel INT8 panel spans 1 MiB (K=4096) or 3 MiB
// (K=12288). Groups (8*ceil(tokens/4),N/256,1), local (64,1,1).
// Preserve the tiled FP32 FMA and reduction order, including for tails.
SG16 kernel void id46_enc_linear_panel(global const float* x, global const char* weight,
    global const float* scale, global float* out, int k, int add_residual, int tokens) {
    const int col = get_group_id(1)*256 + (get_group_id(0)&7)*32 + get_sub_group_id()*8;
    const int row = (get_group_id(0)>>3)*4, n = get_num_groups(1)*256;
    const int lane = get_sub_group_local_id();
    float4 sums[8][4] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int j = 0; j < k; j += 64) {
        float4 a[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            // Duplicate the final input row for unused slots. Only live
            // rows reach the store below, so K needs no divergent branches.
            const int off = min(row+r, tokens-1)*k + j;
            a[r] = vload4(lane, x + off);
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 b = convert_float4(vload4(lane, weight + (col+c)*k + j));
            #pragma unroll
            for (int r = 0; r < 4; ++r) sums[c][r] = fma(a[r], b, sums[c][r]);
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float s = scale[col+c];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 pair = sums[c][r].lo + sums[c][r].hi;
            const float value = sub_group_reduce_add(pair.x + pair.y) * s;
            const int index = (row+r)*n + col+c;
            if (!lane && row+r < tokens) out[index] = add_residual ? out[index] + value : value;
        }
    }
}
