// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "common_bf16.clh"

// Ideogram 4.6 Dev. One compact, noncausal [text,references,image] segment.
#define D 4608
#define PITCH (3 * D)

// Probe 256 evenly spaced image patches, excluding the caption. Rotate
// the four 256-channel panels with the patch to cover the hidden width.
// Phase 0 captures the input. Phase 1 initializes the previous residual.
// Phase 2 compares two first-block residuals and updates the snapshot.
SG16 kernel void id46_cache_probe(global const ushort* h, global float* scratch,
                                 global float2* stats, int patches, int phase) {
    const int row = get_group_id(0), tid = get_local_id(0);
    const int patch = ((2*row+1)*patches)/512;
    float diff = 0, norm = 0;
    for (int p = 0; p < 4; ++p) {
        const int col = ((row*7+p*5) % (D/256))*256 + tid;
        const int i = (row*4+p)*256 + tid;
        const float value = expand_bf(h[patch*D+col]);
        if (phase == 0) scratch[i] = value;
        else {
            const float residual = value - scratch[i];
            const int j = i + 256*1024;
            if (phase == 2) {
                diff += fabs(residual - scratch[j]);
                norm += fabs(scratch[j]);
            }
            scratch[j] = residual;
        }
    }
    if (phase != 2) return;
    local float2 sums[16];
    diff = sub_group_reduce_add(diff);
    norm = sub_group_reduce_add(norm);
    if ((tid & 15) == 0) sums[tid/16] = (float2)(diff,norm);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        diff = sub_group_reduce_add(sums[tid].x);
        norm = sub_group_reduce_add(sums[tid].y);
        if (!tid) stats[row] = (float2)(diff,norm);
    }
}

// The cache initially holds the first block's output. Replace it with
// the net change across the middle blocks, or apply that change in place.
kernel void id46_middle_residual(global ushort* state, global ushort* cache, int apply) {
    const size_t i = get_global_id(0);
    const float h = expand_bf(state[i]), c = expand_bf(cache[i]);
    if (apply) state[i] = bf(h + c);
    else cache[i] = bf(h - c);
}

// One 256-thread group per row. Modes 0/2 do pre-norm and scale, 1/3
// do post-norm, gate and residual. Bit 2 marks pre-activated modulators.
SG16 kernel void id46_norm(
    global const ushort* src, global const ushort* gain, global const ushort* mod,
    global const ushort* residual, global ushort* out, int mode
) {
    const int row = get_group_id(0), tid = get_local_id(0);
    local float sums[16];
    float sum = 0.0f;
    float values[D/256];
    #pragma unroll
    for (int r = 0; r < D/256; ++r) {
        float a = expand_bf(src[row * D + tid + r*256]);
        values[r] = a;
        sum = fma(a, a, sum);
    }
    sum = sub_group_reduce_add(sum);
    if ((tid & 15) == 0) sums[tid >> 4] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float total = sub_group_reduce_add(sums[tid]);
        if (tid == 0) sums[0] = 1.0f / sqrt(total / D + 1e-5f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sums[0];
    #pragma unroll
    for (int r = 0; r < D/256; ++r) {
        const int i = tid + r*256;
        const int j = row * D + i;
        float a = round_bf(values[r] * inv * expand_bf(gain[i]));
        float m = expand_bf(mod[(mode & 3) * D + i]);
        if (mode < 4) m = round_bf((mode & 1) ? tanh(m) : 1.0f + m);
        if (mode & 1)
            out[j] = bf(expand_bf(residual[j]) + round_bf(m * a));
        else
            out[j] = bf(m * a);
    }
}

// One subgroup owns a complete head, so in-place split-half rotation
// needs no cross-subgroup communication. Values stay in the QKV buffer.
SG16 kernel void id46_qk_rope(
    global ushort* qkv, global const ushort* qgain, global const ushort* kgain,
    global const float2* rope
) {
    const int row = get_group_id(0), head = get_group_id(1), k = get_group_id(2);
    const int lane = get_sub_group_local_id();
    global ushort* x = qkv + row * PITCH + k * D + head * 256;
    global const ushort* w = k ? kgain : qgain;
    float sum = 0.0f;
    for (int j = lane; j < 256; j += 16) {
        const float v = expand_bf(x[j]);
        sum = fma(v, v, sum);
    }
    const float inv = 1.0f / sqrt(sub_group_reduce_add(sum) / 256.0f + 1e-5f);
    for (int j = lane; j < 128; j += 16) {
        const float2 cs = rope[row * 128 + j];
        const float a = round_bf(expand_bf(x[j]) * inv * expand_bf(w[j]));
        const float b = round_bf(expand_bf(x[j+128]) * inv * expand_bf(w[j+128]));
        x[j] = bf(cs.x * a - cs.y * b);
        x[j+128] = bf(cs.y * a + cs.x * b);
    }
}

static inline void id46_rotate_head(global const ushort* x,
    global const ushort* qgain, global const ushort* kgain,
    global const float2* rope, int row, int k, ushort xval[16]
) {
    const int lane = get_sub_group_local_id();
    global const ushort* w = k ? kgain : qgain;
    ushort wval[16];
    vstore8(intel_sub_group_block_read_us8(x),0,xval);
    vstore8(intel_sub_group_block_read_us8(x+128),1,xval);
    vstore8(intel_sub_group_block_read_us8(w),0,wval);
    vstore8(intel_sub_group_block_read_us8(w+128),1,wval);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float v = expand_bf(xval[j]);
        sum = fma(v, v, sum);
    }
    const float inv = 1.0f / sqrt(sub_group_reduce_add(sum) / 256.0f + 1e-5f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 cs = rope[row*128 + lane + 16*j];
        const float a = round_bf(expand_bf(xval[j]) * inv * expand_bf(wval[j]));
        const float b = round_bf(expand_bf(xval[j+8]) * inv * expand_bf(wval[j+8]));
        xval[j] = bf(cs.x * a - cs.y * b);
        xval[j+8] = bf(cs.y * a + cs.x * b);
    }
}

// Adjacent workgroups rotate all 36 Q/K heads from the same row.
// Each lane reads both split halves once and keeps them through RMSNorm.
SG16 kernel void id46_qk_rope_block(
    global ushort* qkv, global const ushort* qgain, global const ushort* kgain,
    global const float2* rope
) {
    const int i = get_group_id(0);
    const int row = i / 36, head = i % 18, k = (i / 18) % 2;
    global ushort* x = qkv + row * PITCH + k * D + head * 256;
    ushort xval[16];
    id46_rotate_head(x,qgain,kgain,rope,row,k,xval);
    intel_sub_group_block_write_us8(x,vload8(0,xval));
    intel_sub_group_block_write_us8(x+128,vload8(1,xval));
}

kernel void id46_swiglu(global ushort* gate, global const ushort* up) {
    const int j = get_global_id(0);
    const float x = expand_bf(gate[j]);
    gate[j] = bf(round_bf(x / (1.0f + exp(-x))) * expand_bf(up[j]));
}

// 8 queries x 16 keys at a time per subgroup. Xe2 2D reads zero-fill
// the last tile. Mask invalid keys *before* the online softmax reduction.
// FP32 state, BF16 XMX products. No L x L matrix and no KV cache.
// Q and V reads each cover two adjacent 16-wide blocks. The Q view
// starts at this head with the original QKV row pitch.
SG16 kernel void id46_attention(
    global const ushort* qkv, global ushort* out, int rows
) {
    const int q0 = (get_group_id(0) * (get_local_size(0)/16) + get_sub_group_id()) * 8;
    const int h = get_group_id(1) * 256;
    const int lane = get_sub_group_local_id();
    if (q0 >= rows) return;
    short8 q[16];
    float8 result[16];
    #pragma unroll
    for (int d = 0; d < 16; d += 2) {
        ushort tile[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(qkv + h),
            2*256, rows, 2*PITCH, (int2)(d*16, q0), tile);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            q[d+i] = as_short8(vload8(i, tile));
            result[d+i] = (float8)(0);
        }
    }
    float8 maximum = (float8)(-INFINITY), sum = (float8)(0);
    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < rows; t += 16) {
        float8 score = (float8)(0);
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            uint key[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)qkv,
                2*PITCH, rows, 2*PITCH, (int2)((D+h)/2 + 8*d, t), key);
            score = intel_sub_group_bf16_bf16_matrix_mad_k16(q[d], as_int8(vload8(0, key)), score);
        }
        score = t + lane < rows ? score * 0.0625f : (float8)(-INFINITY);
        // For most tiles no query sets a new running maximum. Then
        // exp(old_max - next_max) is exactly 1 for every row. One
        // uniform vote bypasses eight reductions and the rescaling
        // of all 128 accumulator registers without changing the order
        // of the DPAS operations or the online denominator updates.
        if (sub_group_any(any(score > maximum))) {
            float8 next;
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                next[r] = fmax(maximum[r], sub_group_reduce_max(score[r]));
            const float8 scale = exp(maximum - next);
            maximum = next;
            sum *= scale;
            #pragma unroll
            for (int d = 0; d < 16; ++d) result[d] *= scale;
        }
        const float8 p = exp(score - maximum);
        sum += p;
        const short8 prob = as_short8(intel_convert_bfloat168_as_ushort8(p));
        #pragma unroll
        for (int d = 0; d < 16; d += 2) {
            uint val[16];
            intel_sub_group_2d_block_read_transform_16b_16r16x2c((global void*)qkv,
                2*PITCH, rows, 2*PITCH, (int2)(2*D+h + d*16, t), val);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                result[d+i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    prob, as_int8(vload8(i, val)), result[d+i]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float inv = 1.0f / sub_group_reduce_add(sum[r]);
        if (q0 + r < rows) {
            #pragma unroll
            for (int d = 0; d < 16; ++d)
                out[(q0+r)*D + h + 16*d + lane] = bf(result[d][r] * inv);
        }
    }
}

// H256 ConvRot import. Local size 16 reads one row per workgroup.
// Local size 256 imports 16 rows per group and packs the result for XMX.
// Row-major I8[N,K] -> BF16 with one F32 scale per output row.
// Each radix-4 digit applies the regular H4 (negative antidiagonal).
// The integer reduction is exact. Scaling at the end can round differently
// from a dense FP32 dequantize-then-multiply reference near cancellation.
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
SG16 kernel void id46_convrot(
    global const char* weight, global const float* scale, global ushort* out, int k
) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int row = get_group_id(1) * get_num_sub_groups() + sg;
    const int base = row * k + get_group_id(0) * 256;
    const float factor = scale[row] * (1.0f / 16.0f);
    global const uchar* src = (global const uchar*)weight + base;
    const char16 bytes = (char16)(as_char8(intel_sub_group_block_read_uc8(src)),
                                  as_char8(intel_sub_group_block_read_uc8(src + 128)));
    // Lane l owns bytes l + 16*j. First transform the two digits in l
    // with pair sums and shuffled differences. No workgroup barriers.
    int a[16], b[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int x = bytes[j];
        int y = sub_group_shuffle_xor(x, 1);
        x = (x + y) + sub_group_shuffle_xor(x - y, 2);
        y = sub_group_shuffle_xor(x, 4);
        a[j] = (x + y) + sub_group_shuffle_xor(x - y, 8);
    }
    // The remaining two radix-4 digits are in j, local to the lane.
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        b[j] = (a[j] + a[j ^ 1]) + (a[j ^ 2] - a[j ^ 3]);
    ushort16 result;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int sum = (b[j] + b[j ^ 4]) + (b[j ^ 8] - b[j ^ 12]);
        result[j] = bf((float)sum * factor);
    }
    if (get_num_sub_groups() == 1) {
        intel_sub_group_block_write_us8(out + base, result.lo);
        intel_sub_group_block_write_us8(out + base + 128, result.hi);
        return;
    }
    // Exchange 16 rows and 16 columns within each 16x256 group.
    // The padding shifts the bank of each row by a dword.
    local ushort tile[16][258];
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        tile[sg][16*j + lane] = result[j];
    barrier(CLK_LOCAL_MEM_FENCE);
    const int col = get_group_id(0)*256 + sg*16;
    const int dst = (row & ~31)*k + col*32 + (row & 16)*16;
    uint8 pairs;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        pairs[j] = as_uint(vload2(j, &tile[lane][16*sg]));
    intel_sub_group_block_write8((global uint*)(out+dst), pairs);
}

// Both projections use a 32-row x
// 64-column tile, four SIMD16 subgroups per workgroup. Each lane owns one
// column. Dot products and the bias addition stay FP32 until the first cast.
#define ID46_PATCH 128

SG16 kernel void id46_embed(
    global const float* latent, global const ushort* proj_w,
    global const ushort* proj_bias, global const ushort* img_roles,
    global const ushort* ref_roles, global ushort* h, int prefix, int pixels
) {
    const int row = get_group_id(1) * 32;
    const int col = get_group_id(0) * 64 + get_sub_group_id() * 16;
    const int j = col + get_sub_group_local_id();
    float8 acc[4] = {0};
    #pragma unroll
    for (int k = 0; k < ID46_PATCH; k += 16) {
        uint w[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)proj_w,
            2*ID46_PATCH, D, 2*ID46_PATCH, (int2)(k/2, col), w);
        const int8 b = as_int8(vload8(0, w));
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint x[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)latent,
                4*ID46_PATCH, pixels, 4*ID46_PATCH, (int2)(k, row + 8*r), x);
            const short8 a = as_short8(intel_convert_bfloat168_as_ushort8(as_float8(vload8(0, x))));
            acc[r] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc[r]);
        }
    }
    const float bias = expand_bf(proj_bias[j]);
    const float image = expand_bf(img_roles[D + j]);
    const float reference = expand_bf(ref_roles[j]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        ushort tile[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float projected = round_bf(acc[r][i] + bias);
            tile[i] = bf(round_bf(projected + image) + reference);
        }
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)h,
            2*D, prefix + pixels, 2*D, (int2)(col, prefix + row + 8*r), tile);
    }
}

inline float id46_row_mean(float partial, local float* sums) {
    const int tid = get_local_id(0);
    const float group_sum = sub_group_reduce_add(partial);
    if ((tid & 15) == 0) sums[tid >> 4] = group_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float total = sub_group_reduce_add(sums[tid]);
        if (tid == 0) sums[0] = total / D;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return sums[0];
}

// One group of 256 per output patch. Center before squaring for LayerNorm.
// The two reductions have separate local arrays to avoid racing readers.
SG16 kernel void id46_final_norm(
    global const ushort* h, global const ushort* scale, global ushort* norm, int prefix
) {
    const int row = get_group_id(0);
    const int tid = get_local_id(0);
    local float means[16], variances[16];
    float x[D/256];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < D/256; ++i) {
        x[i] = expand_bf(h[(prefix + row)*D + tid + i*256]);
        sum += x[i];
    }
    const float mean = id46_row_mean(sum, means);
    float squares = 0.0f;
    #pragma unroll
    for (int i = 0; i < D/256; ++i) {
        x[i] -= mean;
        squares = fma(x[i], x[i], squares);
    }
    const float inv = 1.0f / sqrt(id46_row_mean(squares, variances) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < D/256; ++i) {
        const int j = tid + i*256;
        const float gain = round_bf(1.0f + expand_bf(scale[j]));
        norm[row*D + j] = bf(round_bf(x[i] * inv) * gain);
    }
}

SG16 kernel void id46_velocity(
    global const ushort* norm, global const ushort* proj_w,
    global const ushort* proj_bias, global float* velocity, int pixels
) {
    const int row = get_group_id(1) * 32;
    const int col = get_group_id(0) * 64 + get_sub_group_id() * 16;
    const int j = col + get_sub_group_local_id();
    float8 acc[4] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < D; k += 32) {
        ushort x[64];
        uint w[16];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)norm,
            2*D, pixels, 2*D, (int2)(k, row), x);
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)proj_w,
                2*D, ID46_PATCH, 2*D, (int2)(k/2 + pair*8, col), w + pair*8);
            const int8 b = as_int8(vload8(pair, w));
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const short8 a = as_short8(vload8(pair*4 + r, x));
                acc[r] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc[r]);
            }
        }
    }
    const float bias = expand_bf(proj_bias[j]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (row + r*8 + i < pixels) velocity[(row + r*8 + i)*ID46_PATCH + j] = round_bf(acc[r][i] + bias);
    }
}

#undef ID46_PATCH

// Match the ComfyUI CONST sampler: its model wrapper negates velocity,
// then the Euler derivative is taken with respect to descending sigma.
kernel void id46_euler(global float* latent, global const float* velocity,
                      float sigma, float next_sigma, int count) {
    const int j = get_global_id(0);
    if (j >= count || !(sigma > 0.0f)) return;
    const float z = latent[j];
    const float denoised = z + velocity[j] * sigma;
    latent[j] = z + ((z - denoised) / sigma) * (next_sigma - sigma);
}

// Time is 1 - sigma for ComfyUI's flow sampler. Split sin and cos halves.
// The frequency exponent is FP32(-log(10000) / (2304 - 1)).
kernel void id46_time(global const float* sigma, global ushort* out) {
    const int bin = get_global_id(0), step = get_group_id(1);
    const float freq = exp((float)bin * -0x1.0618c6p-8f);
    const float angle = (10000.0f * (1.0f - sigma[step])) * freq;
    out[step*D + bin] = bf(sin(angle));
    out[step*D + D/2 + bin] = bf(cos(angle));
}

// One group per actual text token. The tapped Qwen features are FP32
// outside the DiT and cast to BF16 before the affine RMS normalization.
SG16 kernel void id46_caption_norm(
    global const float* taps, global const ushort* gain, global ushort* out
) {
    const int width = 13 * 4096;
    const int base = get_group_id(0) * width, tid = get_local_id(0);
    local float sums[16];
    float sum = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int i = tid; i < width; i += 256) {
        const float x = round_bf(taps[base+i]);
        sum = fma(x, x, sum);
    }
    const float subtotal = sub_group_reduce_add(sum);
    if ((tid & 15) == 0) sums[tid >> 4] = subtotal;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float total = sub_group_reduce_add(sums[tid]);
        if (tid == 0) sums[0] = 1.0f / sqrt(total / width + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sums[0];
    __attribute__((opencl_unroll_hint(1)))
    for (int i = tid; i < width; i += 256) {
        const float x = round_bf(taps[base+i]);
        out[base+i] = bf(x * inv * expand_bf(gain[i]));
    }
}

// One 16x64 tile per workgroup. Out-of-range rows of the 12-step and
// 29-token batches are masked by 2D reads, then skipped on writeback.
// Mode 1 folds a SiLU after the biased projection. Mode 2 also prepares
// a second SiLU for the final layer, which consumes that distinct input.
// Mode 3 prepares the four scale/gate vectors after the BF16 projection.
SG16 kernel void id46_cond_project(
    global const ushort* x, global const ushort* weight, global const ushort* bias,
    global ushort* out, int rows, int cols, int width, int stride, int mode
) {
    const int m = get_group_id(1)*16;
    const int n = get_group_id(0)*64 + get_sub_group_id()*16;
    const int j = n + get_sub_group_local_id();
    float8 acc[2] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < width; k += 32) {
        ushort tile[32];
        intel_sub_group_2d_block_read_16b_16r16x2c((global void*)x,
            2*width, rows, 2*width, (int2)(k, m), tile);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint w[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)weight,
                2*width, cols, 2*width, (int2)(k/2 + p*8, n), w);
            const int8 b = as_int8(vload8(0, w));
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                acc[r] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    as_short8(vload8(p*2 + r, tile)), b, acc[r]);
        }
    }
    const float add = expand_bf(bias[j]);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (m+i < rows) {
            const int index = (m+i)*stride + j;
            float y = round_bf(acc[i/8][i%8] + add);
            if (mode == 3) y = ((j/D) & 1) ? tanh(y) : 1.0f + y;
            else if (mode) y = round_bf(y / (1.0f + exp(-y)));
            out[index] = bf(y);
            if (mode == 2) out[rows*stride + index] = bf(y / (1.0f + exp(-y)));
        }
    }
}

// All text tokens use row zero of both role embeddings.
kernel void id46_caption_roles(
    global ushort* caption, global const ushort* image_role, global const ushort* ref_role
) {
    const int i = get_global_id(0), j = i % D;
    const float x = round_bf(expand_bf(caption[i]) + expand_bf(image_role[j]));
    caption[i] = bf(x + expand_bf(ref_role[j]));
}

// The input to SiLU has already been rounded to a raw BF16 word. Generate
// all possible outputs once, on the same device, with the same FP flags.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void id46_gu_table(global ushort* table) {
    const uint bits = get_global_id(0);
    const float gate = expand_bf((ushort)bits);
    table[bits] = bf(gate / (1.0f + exp(-gate)));
}

// Fixed DiT projections. Every subgroup computes 64 rows x 32 channels.
// W is [N/32,K/16,2,8,16,2] in BF16. The last two values are one DPAS
// pair. Reading a contiguous panel replaces four transposing block reads
// per K step. Keep the two 16-term products in their original order.
// The paired variant assigns both sets of accumulators to the same 16
// channels. W1 and W3 reuse A and the rounded product is the only store.
// Each entry point specializes this helper at compile time.
static inline __attribute__((always_inline)) void id46_project(
    global const ushort* restrict input, global const ushort* restrict weight,
    global const ushort* up, global ushort* restrict output, int rows, int cols, int k,
    global const ushort* table, int paired, int tall
) {
    // Paired groups read two independent matrices. Narrower panels
    // keep the total weight footprint small enough for adjacent rows.
    const int groups = get_num_groups(0), height = get_num_groups(1);
    const int index = get_group_id(1)*groups + get_group_id(0);
    const int span = paired ? 4 : 8;
    const int panel = index / (span*height);
    const int within = index - panel*span*height;
    const int width = min(span, groups - panel*span);
    const int y = within / width, x = panel*span + within - y*width;
    const int sg = get_sub_group_id();
    const int across = tall ? 8 : 16;
    const int col = (x*across + sg%across)*(paired ? 16 : 32);
    const int row = y*(tall ? 256 : 128) + (sg/across)*64;
    if (row >= rows) return;
    float8 lo[8] = {0}, hi[8] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < k; t += 32) {
        if (sg%across == 0 && t+64 < k) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)input, 2*k, rows, 2*k, (int2)(t+64,row));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)input, 2*k, rows, 2*k, (int2)(t+64,row+32));
        }
        if (tall && sg < 8 && t+64 < k) {
            // A 32-channel panel is k rows of 64 bytes. One subgroup
            // prefetches both K16 halves for four 64-row consumers.
            global const ushort* panel_w = weight + col*k;
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)panel_w,64,k,64,(int2)(0,t+64));
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)panel_w,64,k,64,(int2)(0,t+80));
        }
        ushort a[2][64];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)input, 2*k, rows, 2*k, (int2)(t,row+32*j), a[j]);
        // Packed 32-channel tiles store the upper half 256 BF16 words
        // after the lower half. In paired mode select that half for both W.
        const int offset = (col & ~31)*k + t*32 + (col & 16)*16;
        global const uint* base = (global const uint*)(weight + offset);
        global const uint* other = paired ? (global const uint*)(up + offset) : base + 128;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int8 w0 = as_int8(intel_sub_group_block_read8(base + i*256));
            const int8 w1 = as_int8(intel_sub_group_block_read8(other + i*256));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const short8 v = as_short8(vload8(i*4+j%4, a[j/4]));
                lo[j] = intel_sub_group_bf16_bf16_matrix_mad_k16(v, w0, lo[j]);
                hi[j] = intel_sub_group_bf16_bf16_matrix_mad_k16(v, w1, hi[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ushort c[8], d[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (paired) {
                // Preserve both projection roundings and the SiLU rounding.
                const ushort v = bf(lo[j][r]);
                c[r] = bf(expand_bf(table[v]) * round_bf(hi[j][r]));
            } else if (table) {
                // Preserve both roundings of the unfused projection and activation.
                c[r] = table[bf(lo[j][r])];
                d[r] = table[bf(hi[j][r])];
            } else {
                c[r] = bf(lo[j][r]);
                d[r] = bf(hi[j][r]);
            }
        }
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)output, 2*cols, rows, 2*cols, (int2)(col,row+8*j), c);
        if (!paired)
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)output, 2*cols, rows, 2*cols, (int2)(col+16,row+8*j), d);
    }
}

SG16 kernel void id46_packed_gemm(
    global const ushort* restrict input, global const ushort* restrict weight,
    global ushort* restrict output, int rows, int cols, int k
) {
    id46_project(input, weight, 0, output, rows, cols, k, 0, 0, 0);
}

SG16 kernel void id46_packed_gelu(
    global const ushort* restrict input, global const ushort* restrict weight,
    global ushort* restrict output, int rows, int cols, int k, global const ushort* gelu
) {
    id46_project(input, weight, 0, output, rows, cols, k, gelu, 0, 0);
}

// A 256 x 256 workgroup tile for attention output and FFN down on long inputs.
SG16 kernel void id46_packed_tall(
    global const ushort* restrict input, global const ushort* restrict weight,
    global ushort* restrict output, int rows, int cols, int k
) {
    id46_project(input, weight, 0, output, rows, cols, k, 0, 0, 1);
}

SG16 kernel void id46_packed_swiglu(
    global const ushort* restrict input, global const ushort* restrict gate,
    global const ushort* restrict up, global ushort* restrict output, int rows, int cols, int k,
    global const ushort* restrict silu
) {
    id46_project(input, gate, up, output, rows, cols, k, silu, 1, 0);
}

static inline void id46_write_qk(global uint* dst, int pitch, int t, int k, const ushort b[16], int staged) {
    global float* scale = (global float*)(dst+(128+k)*pitch);
    float x[16], amax = 0.f;
    #pragma unroll
    for (int j=0; j<16; ++j) x[j] = expand_bf(b[j]);
    if (staged) {
        // Apply the same orthonormal transform to both vectors. This
        // spreads peaks before rounding and preserves the dot product in exact arithmetic.
        float w[16];
        #pragma unroll
        for (int j=0; j<16; ++j)
            w[j] = ((j&8) ? -x[j] : x[j]) + x[j^8];
        #pragma unroll
        for (int j=0; j<16; ++j)
            x[j] = ((j&4) ? -w[j] : w[j]) + w[j^4];
        #pragma unroll
        for (int j=0; j<16; ++j)
            w[j] = ((j&2) ? -x[j] : x[j]) + x[j^2];
        #pragma unroll
        for (int j=0; j<16; ++j)
            x[j] = w[j] * 0.35355339059327373f; // 1 / sqrt(8)
    }
    #pragma unroll
    for (int j=0; j<16; ++j) amax = fmax(amax,fabs(x[j]));
    const float s = fmax(sub_group_reduce_max(amax),1e-12f)/127.0f;
    char c[16];
    #pragma unroll
    for (int i=0; i<16; ++i) c[i] = convert_char_sat_rte(x[i]/s);
    global uchar* out = (global uchar*)(dst+(k*pitch+t)*64);
    intel_sub_group_block_write_uc8(out,as_uchar8(vload8(0,c)));
    intel_sub_group_block_write_uc8(out+128,as_uchar8(vload8(1,c)));
    // Least-squares scale for the actual rounded codes. All-zero
    // vectors retain the positive scale used to compute the codes.
    float fitted = s;
    if (staged) {
        float dot = 0.f, norm = 0.f;
        #pragma unroll
        for (int i=0; i<16; ++i) {
            const float v = (float)c[i];
            dot = fma(x[i], v, dot);
            norm = fma(v, v, norm);
        }
        const float top = sub_group_reduce_add(dot);
        const float bottom = sub_group_reduce_add(norm);
        if (bottom > 0.f) fitted = top / bottom;
    }
    if (!get_sub_group_local_id()) scale[t] = fitted;
}

// Quantize rotated Q and K independently per token and head.
__attribute__((reqd_work_group_size(256,1,1)))
SG16 kernel void id46_pack_qk(global const ushort* qkv, global uint* kv, int rows, int staged) {
    const int sg = get_sub_group_id();
    const int head = get_group_id(1);
    const int t = get_group_id(0)*16 + sg;
    const int pitch = (rows+15)&~15;
    // 64 dwords per row for each of Q and K plus one scale for each.
    // Replicate the last row in padding. The attention mask excludes it.
    global uint* dst = kv + head*pitch*130;
    for (int k=0; k<2; ++k) {
        global const ushort* src = qkv + min(t,rows-1)*PITCH + head*256 + k*D;
        ushort b[16];
        vstore8(intel_sub_group_block_read_us8(src),0,b);
        vstore8(intel_sub_group_block_read_us8(src+128),1,b);
        id46_write_qk(dst,pitch,t,k,b,staged);
    }
}

// One subgroup owns a full Q or K vector. Preserve the BF16 rounding of
// the two-pass path, including the replicated last row in each plane.
// Only V will be read from qkv after this kernel.
SG16 kernel void id46_rotate_pack_qk(
    global const ushort* qkv, global const ushort* qgain, global const ushort* kgain,
    global const float2* rope, global uint* kv, int rows, int staged
) {
    // Adjacent subgroups fill 16 consecutive rows of the same head.
    const int i = get_group_id(0);
    const int panel = i / 16;
    const int t = (panel / 36)*16 + i%16, head = panel%18, k = (panel/18)%2;
    const int row = min(t,rows-1), pitch = (rows+15)&~15;
    ushort b[16];
    id46_rotate_head(qkv+row*PITCH+k*D+head*256,qgain,kgain,rope,row,k,b);
    id46_write_qk(kv+head*pitch*130,pitch,t,k,b,staged);
}

#include "attention_tiles.clh"
__attribute__((reqd_work_group_size(256,1,1)))
SG16 kernel void id46_attention_slm(
    global const ushort* qkv, global ushort* out, int rows
) {
    // Each subgroup writes a contiguous 16x8 dword panel in DPAS lane order.
    local uint keys[2][16][128] __attribute__((aligned(64)));
    local uint values[2][16][128] __attribute__((aligned(64)));
    id46_attention_tiles(qkv, out, rows, 0, 0, 0, D, 256, 0, keys[0], values[0]);
}

__attribute__((reqd_work_group_size(512,1,1)))
SG16 kernel void id46_attention_speed(
    global const ushort* qkv, global ushort* out, int rows
) {
    // Each subgroup writes a contiguous 16x8 dword panel in DPAS lane order.
    local uint keys[2][32][128] __attribute__((aligned(64)));
    local uint values[2][32][128] __attribute__((aligned(64)));
    id46_attention_tiles(qkv, out, rows, 1, 0, 0, D, 256, 0, keys[0], values[0]);
}

__attribute__((reqd_work_group_size(512,1,1)))
SG16 kernel void id46_attention_i8(
    global const ushort* qkv, global ushort* out, int rows, global const uint* packed
) {
    // Each subgroup writes a contiguous 16x8 dword panel in DPAS lane order.
    local uint keys[2][32][128] __attribute__((aligned(64)));
    local uint values[2][32][128] __attribute__((aligned(64)));
    id46_attention_tiles(qkv, out, rows, 1, 1, packed, D, 256, 0, keys[0], values[0]);
}

// Experimental Speed path. Per-channel V scales factor out of the
// weighted sum. Reduce peaks in two passes so the scale covers every
// token without serializing an entire head. Storage in a, in order:
// padded INT8 panels, D FP32 scales, ceil(rows/256) x D partial peaks.
inline int id46_v_offset(int rows) { return ((rows+31)&~31)*(D/4); }

SG16 kernel void id46_v_peaks(global const ushort* qkv, global uint* v, int rows) {
    const int c = get_group_id(1)*256 + get_local_id(0);
    const int t = get_group_id(0)*256;
    float peak = 0.0f;
    for (int i=t; i<min(rows,t+256); ++i)
        peak = fmax(peak,fabs(expand_bf(qkv[i*PITCH+2*D+c])));
    global float* scales = (global float*)(v+id46_v_offset(rows));
    scales[(get_group_id(0)+1)*D+c] = peak;
}

SG16 kernel void id46_v_scales(global uint* v, int rows) {
    const int c = get_group_id(1)*256 + get_local_id(0);
    global float* scales = (global float*)(v+id46_v_offset(rows));
    float peak = 1e-12f;
    for (int i=1; i<=(rows+255)/256; ++i) peak = fmax(peak,scales[i*D+c]);
    scales[c] = peak / 127.0f;
}

SG16 kernel void id46_pack_v(global const ushort* qkv, global uint* v, int rows) {
    const int head = get_group_id(1), c = head*256 + get_local_id(0);
    const int t = get_group_id(0)*32;
    global const float* scales = (global const float*)(v+id46_v_offset(rows));
    float inv = 1.0f / scales[c];
    // Each XMX lane supplies two probabilities. Arrange their V rows as
    // 0,16,1,17,...,15,31 to match the low/high bytes without shuffles.
    // Carry the rounding residual along each channel within this panel.
    float error = 0.0f;
    global uint* dst = v + (head*((rows+31)&~31)+t)*64 + get_sub_group_id()*128;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        char bytes[4];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int r = t + i*2 + j/2 + (j&1)*16;
            float u = r < rows ? expand_bf(qkv[r*PITCH+2*D+c])*inv + error : 0.0f;
            bytes[j] = convert_char_rte(clamp(u,-127.f,127.f));
            error = u - (float)bytes[j];
        }
        dst[i*16+get_sub_group_local_id()] = as_uint(vload4(0,bytes));
    }
}

__attribute__((reqd_work_group_size(256,1,1)))
SG16 kernel void id46_attention_qkv(
    global const uint* packed, global const uint* v, global ushort* out, int rows
) {
    local uint keys[2][16][128] __attribute__((aligned(64)));
    local uint values[2][16][128] __attribute__((aligned(64)));
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int q0 = (get_group_id(0)*16 + sg)*8;
    const int head = get_group_id(1), h = head*256;
    const int pitch = (rows+15)&~15, vp = (rows+31)&~31;
    global const uint* qs = packed + head*pitch*130;
    global const uint* ks = qs + pitch*64;
    global const float* scale = (global const float*)(qs + pitch*128);
    global const uint* vs = v + head*vp*64;
    global const float* sv = (global const float*)(v+id46_v_offset(rows));
    float8 sq = vload8(0,scale+min(q0,pitch-8))*0.0625f;
    short8 q[8];
    int8 result[16];
    #pragma unroll
    for (int d=0; d<8; d+=2) {
        ushort tile[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qs,
            256, rows, 256, (int2)(d*16, min(q0, rows-1)), tile);
        q[d] = as_short8(vload8(0,tile));
        q[d+1] = as_short8(vload8(1,tile));
    }
    #pragma unroll
    for (int d=0; d<16; ++d) result[d] = 0;
    float8 maximum = (float8)(-INFINITY), sum = (float8)(0);
    // Bound the signed dot product even for a uniform distribution on
    // very long sequences. V is in [-127,127]. Leave rounding headroom.
    float8 carry = 0;
    const float cap = fmin(254.0f,floor(2147000000.0f/(127.0f*rows)));
    {
        uint key[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)ks,
            256, rows, 256, (int2)(8*(sg&7), vp-32+(sg/8)*16), key);
        intel_sub_group_block_write8(keys[0][sg],vload8(0,key));
        intel_sub_group_block_write8(values[0][sg],intel_sub_group_block_read8(vs+(vp-32)*64+128*sg));
    }
    // Visit the image end first. A large text score early in the scan
    // can otherwise round many later image weights to zero.
    __attribute__((opencl_unroll_hint(1)))
    for (int t=vp-32; t>=0; t-=32) {
        const int bank = ((vp-32-t)/32)&1;
        const int ahead = max(t-32,0);
        uint key[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)ks,
            256, rows, 256, (int2)(8*(sg&7), ahead+(sg/8)*16), key);
        uint8 val = intel_sub_group_block_read8(vs+ahead*64+128*sg);
        barrier(CLK_LOCAL_MEM_FENCE);
        intel_sub_group_block_write8(keys[bank^1][sg],vload8(0,key));
        intel_sub_group_block_write8(values[bank^1][sg],val);
        const int py = max(t-64,0);
        if (sg<8) intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)ks,
            256, rows, 256, (int2)((sg&3)*32,py+(sg/4)*16));
        else intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)vs,
            64, vp*4, 64, (int2)(0,py*4+16*(sg-8)));
        // Two 16-key QK products share the same 32-key PV update.
        int8 x=0, y=0;
        #pragma unroll
        for (int d=0; d<8; ++d) {
            x = intel_sub_group_i8_i8_matrix_mad_k32(q[d],as_int8(intel_sub_group_block_read8(keys[bank][d])),x);
            y = intel_sub_group_i8_i8_matrix_mad_k32(q[d],as_int8(intel_sub_group_block_read8(keys[bank][d+8])),y);
        }
        float8 a = convert_float8(x)*(sq*scale[pitch+t+lane]);
        float8 b = convert_float8(y)*(sq*scale[pitch+min(t+16+lane,pitch-1)]);
        if (t+32>rows) {
            a = select(a,(float8)(-INFINITY),(int8)(-(t+lane>=rows)));
            b = select(b,(float8)(-INFINITY),(int8)(-(t+16+lane>=rows)));
        }
        float8 top = fmax(a,b);
        if (sub_group_ballot(any(top > maximum) != 0).x != 0u) {
            float8 next;
            #pragma unroll
            for (int r=0; r<8; ++r)
                next[r] = fmax(maximum[r],sub_group_reduce_max(top[r]));
            const float8 factor = native_exp2((maximum-next)*1.4426950408889634f);
            maximum = next;
            sum *= factor;
            carry *= factor;
            #pragma unroll
            for (int d=0; d<16; ++d)
                result[d] = convert_int8_rte(convert_float8(result[d])*factor);
        }
        // Normalize with the same rounded weights used in the numerator.
        // Carry the rounding error into the next tile. The high byte
        // is the difference of the rounded pair and its first term.
        float8 p = native_exp2((a-maximum)*1.4426950408889634f)*cap + carry;
        float8 z = native_exp2((b-maximum)*1.4426950408889634f)*cap;
        ushort8 lo = convert_ushort8_sat_rte(fmax(p, 0.0f));
        ushort8 total = convert_ushort8_sat_rte(fmax(p+z, 0.0f));
        ushort8 hi = total-lo;
        carry = (p+z)-convert_float8(total);
        sum += convert_float8(total);
        ushort8 prob = lo | (hi<<8);
        #pragma unroll
        for (int d=0; d<16; ++d)
            result[d] = intel_sub_group_u8_i8_matrix_mad_k32(prob,as_int8(intel_sub_group_block_read8(values[bank][d])),result[d]);
    }
    #pragma unroll
    for (int r=0; r<8; ++r) {
        const float inv = 1.0f/sub_group_reduce_add(sum[r]);
        if (q0+r<rows) {
            #pragma unroll
            for (int d=0; d<16; ++d) {
                int c = h+16*d+lane;
                out[(q0+r)*D+c] = bf(convert_float(result[d][r])*sv[c]*inv);
            }
        }
    }
}

// View each 4608-channel row as 18 rows of 256 BF16 elements. Subgroup
// lanes retain the same strided reduction order used by id46_norm.
static inline void id46_read_norm(global const ushort* src, int sg, private ushort* tile) {
    intel_sub_group_2d_block_read_16b_16r16x1c((global void*)src,
        512, 18, 512, (int2)(sg*16,0), tile);
    intel_sub_group_2d_block_read_16b_2r16x1c((global void*)src,
        512, 18, 512, (int2)(sg*16,16), tile+16);
}

static inline void id46_write_norm(global ushort* out, int sg, private ushort* tile) {
    intel_sub_group_2d_block_write_16b_8r16x1c((global void*)out,
        512, 18, 512, (int2)(sg*16,0), tile);
    intel_sub_group_2d_block_write_16b_8r16x1c((global void*)out,
        512, 18, 512, (int2)(sg*16,8), tile+8);
    intel_sub_group_2d_block_write_16b_2r16x1c((global void*)out,
        512, 18, 512, (int2)(sg*16,16), tile+16);
}

// Fuse a post-norm, gated residual update and the following pre-norm.
// A gate row is immediately followed by the next scale, even across blocks.
// The standalone final FFN has no successor and stays on id46_norm.
// As in qwen3_add_rmsnorm_1pw_bf16, cache the rounded residual in registers
// and let each subgroup reduce the same 16 partials after a single barrier.
// Preserve the original strided FMA order and separate BF16 roundings.
static inline void id46_residual_norm(
    global const ushort* src, global const ushort* post_gain, global const ushort* gate,
    global const ushort* residual, global ushort* out, global const ushort* pre_gain,
    private ushort* o, local float (*sums)[16], int prepared
) {
    const int row = get_group_id(0), tid = get_local_id(0);
    const int lane = tid & 15, sg = tid >> 4;
    float sum = 0.0f;
    float values[D/256];
    {
        ushort src_tile[18];
        id46_read_norm(src + row*D, sg, src_tile);
        #pragma unroll
        for (int r = 0; r < D/256; ++r) {
            const float v = expand_bf(src_tile[r]);
            values[r] = v;
            sum = fma(v, v, sum);
        }
        sum = sub_group_reduce_add(sum);
        if (!lane) sums[0][sg] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        const float inv = 1.0f / sqrt(sub_group_reduce_add(sums[0][lane]) / D + 1e-5f);

        sum = 0.0f;
        ushort residual_tile[18];
        id46_read_norm(residual + row*D, sg, residual_tile);
        ushort gate_tile[18];
        id46_read_norm(gate, sg, gate_tile);
        ushort post_gain_tile[18];
        id46_read_norm(post_gain, sg, post_gain_tile);
        #pragma unroll
        for (int r = 0; r < D/256; ++r) {
            const float a = round_bf(values[r] * inv * expand_bf(post_gain_tile[r]));
            float g = expand_bf(gate_tile[r]);
            if (!prepared) g = round_bf(tanh(g));
            const ushort h = bf(expand_bf(residual_tile[r]) + round_bf(g * a));
            o[r] = h;
            const float v = expand_bf(h);
            values[r] = v;
            sum = fma(v, v, sum);
        }
        id46_write_norm(out + row*D, sg, o);
        sum = sub_group_reduce_add(sum);
        if (!lane) sums[1][sg] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        const float inv_next = 1.0f / sqrt(sub_group_reduce_add(sums[1][lane]) / D + 1e-5f);
        ushort scale_tile[18];
        id46_read_norm(gate+D, sg, scale_tile);
        ushort pre_gain_tile[18];
        id46_read_norm(pre_gain, sg, pre_gain_tile);

        #pragma unroll
        for (int r = 0; r < D/256; ++r) {
            const float a = round_bf(values[r] * inv_next * expand_bf(pre_gain_tile[r]));
            float s = expand_bf(scale_tile[r]);
            if (!prepared) s = round_bf(1.0f + s);
            o[r] = bf(s * a);
        }
    }
}

__attribute__((reqd_work_group_size(256,1,1)))
SG16 kernel void id46_norm_bridge(
    global const ushort* src, global const ushort* post_gain, global const ushort* gate,
    global const ushort* residual, global ushort* out, global const ushort* pre_gain,
    global ushort* next, int prepared
) {
    local float sums[2][16];
    ushort o[18];
    id46_residual_norm(src,post_gain,gate,residual,out,pre_gain,o,sums,prepared);
    id46_write_norm(next + get_group_id(0)*D, get_sub_group_id(), o);
}

// FLUX and Ideogram have 4, 6, 12 or 16 groups of 768 channels per row.
// Rotate three H256 panels per SG16 before reducing the absolute maximum.
// This preserves the checkpoint basis and a single scale for the entire row.
SG16 kernel void h256_quant3(global const ushort* src, global uchar* dst, global float* scales) {
    const int row = get_group_id(0), sg = get_sub_group_id();
    const int groups = get_num_sub_groups();
    const int base = (row * groups + sg) * 768;
    local float maxima[16];
    float a[3][16], peak = 0.f;
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        global const ushort* x = src + base + p * 256;
        const ushort16 bits = (ushort16)(intel_sub_group_block_read_us8(x),
                                         intel_sub_group_block_read_us8(x + 128));
        peak = fmax(peak, h256_lane_peak(bits, a[p]));
    }
    const float inv = h256_row_inverse(peak, maxima, scales);
    #pragma unroll
    for (int p = 0; p < 3; ++p)
        id46_store_codes(dst, base + p * 256, a[p], inv);
}

// Keep the sixteen-subgroup RMS reduction order. Two subgroups each
// process one extra H256 panel so all 18 fit in the same workgroup.
__attribute__((reqd_work_group_size(256,1,1)))
SG16 kernel void id46_norm_quant(
    global const ushort* src, global const ushort* post_gain, global const ushort* gate,
    global const ushort* residual, global ushort* out, global const ushort* pre_gain,
    global uchar* dst, global float* scales
) {
    local uint tile[D/2] __attribute__((aligned(64)));
    local float sums[2][16], maxima[16];
    const int tid = get_local_id(0), sg = get_sub_group_id();
    ushort o[18];
    id46_residual_norm(src,post_gain,gate,residual,out,pre_gain,o,sums,1);
    #pragma unroll
    for (int j = 0; j < 9; ++j)
        tile[j*256+tid] = as_uint((ushort2)(o[2*j],o[2*j+1]));
    barrier(CLK_LOCAL_MEM_FENCE);

    float a[16], b[16];
    float peak = h256_lane_peak(h256_read_panel(tile, sg), a);
    if (sg < 2)
        peak = fmax(peak, h256_lane_peak(h256_read_panel(tile, sg + 16), b));
    const float inv = h256_row_inverse(peak, maxima, scales);
    const int base = get_group_id(0)*D + sg*256;
    id46_store_codes(dst, base, a, inv);
    if (sg < 2) id46_store_codes(dst, base + 16*256, b, inv);
}

// Transpose groups of four signed bytes into Qwen4 VNNI order.
// Load sixteen output channels at once. A transposed 16x8 read places
// the four-byte groups in SIMD16 lane order for a contiguous VNNI store.
// Groups (K/256, N/16, 1), local (128, 1, 1).
__attribute__((reqd_work_group_size(128,1,1)))
SG16 kernel void id46_qkv_pack16(global const uint* weight, global uint* dest, int k) {
    const int c = get_group_id(0)*64 + get_sub_group_id()*8;
    const int block = get_group_id(1);
    uint panel[8];
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)weight,
        k, get_num_groups(1)*16, k, (int2)(c, block*16), panel);
    intel_sub_group_block_write8(dest + (block*(k/4) + c)*16, vload8(0, panel));
}

#include "read_w8a8.clh"

// Derived from qwen4_i8_row_w8a8_prefill. One workgroup handles a
// 128x128 output tile. Two separate VNNI panels share the 64x16 tile
// coordinates per subgroup and each K64 activation payload.
// Groups (N/128, ceil(M/128), 1), local (256, 1, 1). K % 64 == 0.
__attribute__((reqd_work_group_size(256,1,1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void id46_gu_w8(
    global const char*   restrict activation_codes,   // [M,K] H256 INT8
    global const float*  restrict activation_scales,  // [M]
    global const uint*   restrict packed_w1,          // [N/16,K/32,128]
    global const float*  restrict scales_w1,          // [N]
    global const uint*   restrict packed_w3,          // [N/16,K/32,128]
    global const float*  restrict scales_w3,          // [N]
    global ushort*       restrict output,             // [M,N] BF16
    const int M, const int N, const int K,
    global const ushort* restrict silu
) {
    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    const int lin_wg = (int)get_group_id(1) * gx_tot + (int)get_group_id(0);
    const int panel_n = 8;
    const int wg_per_panel = panel_n * gy_tot;
    const int panel_id = lin_wg / wg_per_panel;
    const int rem      = lin_wg - panel_id * wg_per_panel;
    const int first_nx = panel_id * panel_n;
    const int pn_w     = min(panel_n, gx_tot - first_nx);
    const int wg_y     = rem / pn_w;
    const int wg_x     = first_nx + (rem - wg_y * pn_w);

    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int rm0 = wg_y * 128 + (sg >> 3) * 64;
    const int nb = wg_x * 8 + (sg & 7);
    if (rm0 >= M || nb*16 >= N) return;
    const int kb_tot = K >> 5;
    const long offset = (long)nb * kb_tot * 128;
    global const uint* wt0 = packed_w1 + offset;
    global const uint* wt1 = packed_w3 + offset;

    // Prime K64 once. The loop prefetches the following K64.
    if ((sg & 7) == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)(0, rm0));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)(0, rm0 + 32));
    }
    if ((sg >> 3) == 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, 0));
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, 0));
    }

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);   // gate, rows  0..31
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);   // gate, rows 32..63
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);   // up, rows  0..31
    int8 d4 = (int8)(0), d5 = (int8)(0), d6 = (int8)(0), d7 = (int8)(0);   // up, rows 32..63

    #define W8_LDB(WT, KB) as_int8(intel_sub_group_block_read8((WT) + (long)(KB) * 128))
    // 32 rows x k64: elements 0..31 are the k32 step KB, elements 32..63 the step KB + 1 (one row per element).
    #define W8_LDX(KB, ROW) \
        xe_read_w8a8(activation_codes, K, M, (int2)((KB) * 16, (ROW)))

    int8 ba0 = W8_LDB(wt0, 0), ba1 = W8_LDB(wt1, 0);
    for (int kb = 0; kb < kb_tot; kb += 2) {
        if (kb + 2 < kb_tot) {
            if ((sg & 7) == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)((kb + 2) * 16, rm0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)((kb + 2) * 16, rm0 + 32));
            }
            if ((sg >> 3) == 0) {
                // A column block's W is [K/32 x 512 B] contiguous: view it as 64-byte rows, 8 rows per k32 block.
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, (kb + 2) * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, (kb + 2) * 8));
            }
        }
        const xe_ushort64 x0 = W8_LDX(kb, rm0);
        const xe_ushort64 x1 = W8_LDX(kb, rm0 + 32);
        // Start x0 DPAS immediately while x1 finishes arriving; hide bb0/bb1 loads behind x1 DPAS.
        W8_GRP(x0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);
        const int8 bb0 = W8_LDB(wt0, min(kb + 1, kb_tot - 1)), bb1 = W8_LDB(wt1, min(kb + 1, kb_tot - 1));
        W8_GRP(x1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);
        const int kn = min(kb + 2, kb_tot - 1);   // stay inside this column block's W on the last step
        ba0 = W8_LDB(wt0, kn); ba1 = W8_LDB(wt1, kn);
        W8_GRP(x0, 4, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        W8_GRP(x1, 4, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }
    #undef W8_GRP
    #undef W8_MM
    #undef W8_LDX
    #undef W8_LDB

    // Match two W8A8 projections followed by the BF16 id46_swiglu.
    // 2D stores clip the bottom tile. Clamp only scale reads for dead rows.
    const int col = nb*16;
    const float s1 = scales_w1[col + lane], s3 = scales_w3[col + lane];
    // Four loads cover all 64 row scales. Broadcast each scale from
    // its source lane within this subgroup. Dead rows use the last scale.
    float stripe[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        stripe[i] = activation_scales[min(rm0 + i*16 + lane, M-1)];
    #define GU_STORE(C,D,OFF) { \
        float8 sx; \
        _Pragma("unroll") \
        for (int r = 0; r < 8; ++r) \
            sx[r] = sub_group_broadcast(stripe[(OFF)/16], ((OFF)+r)&15); \
        const ushort8 gate = intel_convert_bfloat168_as_ushort8(convert_float8(C) * sx * s1); \
        const ushort8 up = intel_convert_bfloat168_as_ushort8(convert_float8(D) * sx * s3); \
        float8 product; \
        _Pragma("unroll") \
        for (int r = 0; r < 8; ++r) \
            product[r] = expand_bf(silu[gate[r]]) * expand_bf(up[r]); \
        ushort tile[8]; \
        vstore8(intel_convert_bfloat168_as_ushort8(product), 0, tile); \
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)output, 2*N, M, 2*N, \
                                                    (int2)(col, rm0 + (OFF)), tile); \
    }
    GU_STORE(c0,d0, 0); GU_STORE(c1,d1, 8); GU_STORE(c2,d2,16); GU_STORE(c3,d3,24);
    GU_STORE(c4,d4,32); GU_STORE(c5,d5,40); GU_STORE(c6,d6,48); GU_STORE(c7,d7,56);
    #undef GU_STORE
}
