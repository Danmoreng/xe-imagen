// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen Magic Prompt decode modes.
// Ideogram 4.6 Dev. One compact, noncausal [text,references,image] segment.
#pragma OPENCL FP_CONTRACT OFF
#define D 4608
#define PITCH (3 * D)
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))

inline float expand_bf(ushort b) { return as_float(((uint)b) << 16); }
inline ushort bf(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
inline float round_bf(float f) { return expand_bf(bf(f)); }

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

// Flux.2 autoencoder. NHWC throughout, bounded 16,384-pixel im2col tiles.
// An upsampling convolution reads from the lower resolution source directly.
// Nearest-neighbor expansion happens after the zero-padding boundary test.
kernel void id46_columns(global const ushort* src, global ushort* out,
                         int start, int width, int height, int channels, int mode, int count) {
    int i = get_global_id(0);
    // RGB has 27 entries in a 3x3 patch, padded to a 32-wide DPAS row.
    if (channels == 3) {
        if (i >= count) return;
        int pos = start + i;
        for (int j = 0; j < 32; ++j) {
            int y = pos / width + j/9 - 1, x = pos % width + (j/3)%3 - 1;
            out[i*32+j] = (j < 27 && (uint)y < (uint)height && (uint)x < (uint)width)
                ? src[(y*width+x)*3+j%3] : 0;
        }
        return;
    }
    int vec = channels / 8;
    if (i >= count*9*vec) return;
    int pos = start + i / (9*vec);
    int tap = (i / vec) % 9;
    // Downsampling pads the right and bottom only. Upsampling replicates
    // the source before applying a symmetric 3x3 convolution.
    int down = mode < 0, up = mode > 0;
    int y = ((pos / width) << down) + tap/3 - 1 + down;
    int x = ((pos % width) << down) + tap%3 - 1 + down;
    width <<= down;
    height <<= down;
    ushort8 v = (ushort8)(0);
    if ((uint)y < (uint)height && (uint)x < (uint)width)
        v = vload8(((y >> up) * (width >> up) + (x >> up)) * vec + i%vec, src);
    vstore8(v, i, out);
}

// Compute a 64-pixel strip directly from NHWC. A 2D message treats
// one image scanline as a matrix with one pixel per row. Its bounds
// supply the horizontal padding and clip the last store in each strip.
static inline void vae_conv3(global const ushort* src, global const ushort* weights,
        global ushort* out, global const ushort* bias, global const ushort* skip,
        int width, int height, int channels, int outputs, int mode, int rgb) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int col = rgb ? 0 : get_group_id(0)*128+(sg%4)*32;
    const int x = rgb ? get_group_id(1)*1024+sg*64 : get_group_id(1)*256+(sg/4)*64;
    const int y = get_group_id(2);
    const int up = mode > 0, down = mode < 0;
    if (x >= width || col >= outputs) return;
    float8 sums[2][8] = {0};
    const int pitch = 2*channels;
    for (int tap = 0; tap < 9; ++tap) {
        // Stride two pads only the right and bottom edges. For nearest
        // upsampling, the two 32-row loads cover even and odd outputs.
        const int iy = (y << down) + tap/3 - 1 + down;
        if ((uint)iy >= (uint)(height << down)) continue;
        const int dx = tap%3;
        const long base = (long)(iy >> up) * ((width << down) >> up);
        global const ushort* line = src+(base + (down && dx==1))*channels;
        __attribute__((opencl_unroll_hint(1)))
        for (int i = 0; i < channels; i += 32) {
            ushort a[2][64];
            #pragma unroll
            for (int g=0; g<2; ++g) {
                int ix = x + g*32 + (down ? dx/2 : dx-1);
                if (up) ix = x/2 + (dx+g-1 < 0 ? -1 : (dx+g-1)/2);
                intel_sub_group_2d_block_read_16b_32r16x2c((global void*)line, pitch, width >> up,
                                                            pitch << down, (int2)(i,ix), a[g]);
            }
            #pragma unroll
            for (int k=0; k<2; ++k) {
                int8 w[2];
                #pragma unroll
                for (int n=0; n<(rgb ? 1 : 2); ++n) {
                    uint panel[8];
                    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)weights,
                        pitch*9, outputs, pitch*9, (int2)((tap*channels+i)/2+8*k,col+16*n), panel);
                    w[n] = as_int8(vload8(0,panel));
                }
                #pragma unroll
                for (int m=0; m<8; ++m) {
                    short8 v = as_short8(vload8(k*4+(m%4),a[m/4]));
                    #pragma unroll
                    for (int n=0; n<(rgb ? 1 : 2); ++n)
                        sums[n][m] = intel_sub_group_bf16_bf16_matrix_mad_k16(v,w[n],sums[n][m]);
                }
            }
        }
    }
    // The final RGB layer has three output channels. One subgroup
    // covers the full channel axis and stores only those three lanes.
    if (rgb) {
        if (lane < 3) {
            const float b = expand_bf(bias[lane]);
            #pragma unroll
            for (int m=0; m<8; ++m) {
                #pragma unroll
                for (int r=0; r<8; ++r) {
                    const int px = x+8*m+r;
                    if (px < width) out[((long)y*width+px)*3+lane] = bf(round_bf(sums[0][m][r])+b);
                }
            }
        }
        return;
    }
    const long pos = (long)y*width*outputs;
    #pragma unroll
    for (int n=0; n<(rgb ? 1 : 2); ++n) {
        const int c = col+n*16;
        const float b = expand_bf(bias[c+lane]);
        #pragma unroll
        for (int m=0; m<8; ++m) {
            const int2 xy = (int2)(c,x+m*8);
            ushort v[8];
            if (skip)
                intel_sub_group_2d_block_read_16b_8r16x1c((global void*)(skip+pos),outputs*2,width,outputs*2,xy,v);
            #pragma unroll
            for (int r=0; r<8; ++r) {
                // Restore pixel order and preserve both BF16 rounding points.
                const float dot = up ? sums[n][(r&1)*4+m/2][(m%2)*4+r/2] : sums[n][m][r];
                const float f = round_bf(round_bf(dot)+b);
                v[r] = bf(skip ? f+expand_bf(v[r]) : f);
            }
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(out+pos),outputs*2,width,outputs*2,xy,v);
        }
    }
}

#define VAE_CONV3(NAME, MODE, RGB) \
    __attribute__((reqd_work_group_size(256,1,1))) \
    SG16 kernel void NAME(global const ushort* src, global const ushort* weights, \
            global ushort* out, global const ushort* bias, global const ushort* skip, \
            int width, int height, int channels, int outputs) { \
        vae_conv3(src, weights, out, bias, skip, width, height, channels, outputs, MODE, RGB); \
    }
VAE_CONV3(id46_conv3_xmx,  0, 0)
VAE_CONV3(id46_expand_xmx, 1, 0)
VAE_CONV3(id46_reduce_xmx,-1, 0)
VAE_CONV3(id46_rgb_xmx,    0, 1)
#undef VAE_CONV3

// Reduce per-channel statistics over pixels in 256-row chunks. GroupNorm
// uses all spatial samples (including across convolution tile boundaries).
SG16 kernel void id46_spatial(global const ushort* src, global float2* partial, int channels, int count) {
    const int c = get_global_id(0), part = get_group_id(1);
    const int col = c-get_sub_group_local_id();
    const int end = min(256,count-part*256);
    float sum = 0, m2 = 0;
    // Merge 16-row tiles around their own means. Zero padding is not
    // part of the final partial tile's population.
    for (int i=0; i<end; i+=16) {
        ushort tile[16];
        intel_sub_group_2d_block_read_16b_16r16x1c((global void*)src,channels*2,count,channels*2,
                                                   (int2)(col,part*256+i),tile);
        const int n = min(16,end-i);
        float block = 0.f;
        #pragma unroll
        for (int j=0; j<16; ++j) block += expand_bf(tile[j]);
        const float mean = block / (float)n;
        if (i) {
            const float delta = mean - sum / (float)i;
            m2 = fma(delta*delta, (float)(i*n)/(float)(i+n), m2);
        }
        #pragma unroll
        for (int j=0; j<16; ++j) {
            const float d = j < n ? expand_bf(tile[j])-mean : 0.f;
            m2 = fma(d,d,m2);
        }
        sum += block;
    }
    partial[part * channels + c] = (float2)(sum,m2);
}

SG16 kernel void id46_statistics(global const float2* partial, global float2* stats,
                                int parts, int channels, int count) {
    int group = get_group_id(0), tid = get_local_id(0);
    int cg = channels / 32;
    float sum = 0.f;
    for (int i = tid; i < parts*cg; i += 256)
        sum += partial[(i/cg)*channels + group*cg + i%cg].x;
    local float tmp[16];
    sum = sub_group_reduce_add(sum);
    if (!(tid&15)) tmp[tid >> 4] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float mean = sub_group_reduce_add(tmp[tid&15])/(float)(count*cg);
    float m2 = 0.f;
    for (int i = tid; i < parts*cg; i += 256) {
        const float2 part = partial[(i/cg)*channels + group*cg + i%cg];
        const float n = min(256,count - (i/cg)*256);
        const float delta = part.x/n - mean;
        m2 += fma(n,delta*delta,part.y);
    }
    m2 = sub_group_reduce_add(m2);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!(tid&15)) tmp[tid >> 4] = m2;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float var = sub_group_reduce_add(tmp[tid]) / (float)(count*cg);
        if (!tid) stats[group] = (float2)(mean, rsqrt(var + 1e-6f));
    }
}

// VAE group norm uses 32 groups across 128, 256 or 512 channels.
// Apply the same statistics, gain and bias to eight consecutive pixels.
__attribute__((reqd_work_group_size(128,1,1)))
SG16 kernel void id46_group_norm8(global const ushort* src, global ushort* dst, global const float2* stats,
        global const ushort* gain, global const ushort* bias, int channels, int silu, int count) {
    const int c = get_group_id(0)*128 + get_local_id(0);
    const int2 xy = (int2)(c-get_sub_group_local_id(), get_group_id(1)*8);
    const float2 s = stats[c >> (ctz((uint)channels)-5)];
    const float g = expand_bf(gain[c]), b = expand_bf(bias[c]);
    ushort tile[8];
    intel_sub_group_2d_block_read_16b_8r16x1c((global void*)src,channels*2,count,channels*2,xy,tile);
    #pragma unroll
    for (int j=0; j<8; ++j) {
        const float v = round_bf((expand_bf(tile[j])-s.x)*s.y*g+b);
        tile[j] = bf(silu ? v/(1.0f+exp(-v)) : v);
    }
    intel_sub_group_2d_block_write_16b_8r16x1c((global void*)dst,channels*2,count,channels*2,xy,tile);
}

kernel void id46_bias(global ushort* dst, global const ushort* bias,
                      global const ushort* skip, int channels, int add, uint count) {
    size_t i = get_global_id(0);
    if (i >= count) return;
    float x = round_bf(expand_bf(dst[i]) + expand_bf(bias[i%channels]));
    dst[i] = bf(add ? x + expand_bf(skip[i]) : x);
}

kernel void id46_transpose_v(global const ushort* src, global ushort* dst, int count, int stride) {
    int c = get_global_id(0), row = get_global_id(1);
    dst[c * stride + row] = row < count ? src[row * 512 + c] : 0;
}

// One group per query. One attention head of width 512 on the /8 grid.
SG16 kernel void xe_vae_softmax(global ushort* scores, int count, int stride, float scale) {
    global ushort* row = scores + get_group_id(0) * stride;
    int tid = get_local_id(0);
    local float tmp[16], maximum, inv;
    float hi = -INFINITY;
    for (int j = tid; j < count; j += 256) hi = fmax(hi, expand_bf(row[j]));
    hi = sub_group_reduce_max(hi);
    if (!(tid & 15)) tmp[tid/16] = hi;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        hi = sub_group_reduce_max(tmp[tid]);
        if (!tid) maximum = hi;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0;
    for (int j = tid; j < count; j += 256)
        sum += exp((expand_bf(row[j]) - maximum) * scale);
    sum = sub_group_reduce_add(sum);
    if (!(tid & 15)) tmp[tid/16] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        sum = sub_group_reduce_add(tmp[tid]);
        if (!tid) inv = 1.0f/sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = tid; j < stride; j += 256)
        row[j] = j < count ? bf(exp((expand_bf(row[j])-maximum)*scale)*inv) : 0;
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

// Adapted from xe-serve's split-KV attention for Magic Prompt. Verify each
// row against its causal prefix. Negative count selects bidirectional
// attention over the drafter block. Keep the online softmax
// maximum and denominator alongside each unnormalized FP32 partial.
SG16 kernel void id46_magic_split(global const float* q, global const float* k,
                                  global const float* v, global float* partial, int count) {
    const int head = get_group_id(0), part = get_group_id(1), splits = get_num_groups(1);
    const int lane = get_sub_group_local_id();
    const int row = get_group_id(2);
    count = count < 0 ? -count : count+row;
    const int start = part*count/splits, end = (part+1)*count/splits;
    const int index = (row*32+head)*128+lane;
    float query[8], result[8] = {0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) query[i] = q[index+i*16];
    float maximum = -INFINITY, denom = 0.0f;
    for (int t = start; t < end; ++t) {
        const int base = t*ENC_KV+(head/4)*128+lane;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fma(query[i], k[base+i*16], dot);
        const float score = sub_group_reduce_add(dot)*0.08838834764831845f;
        const float next = fmax(maximum,score);
        const float scale = exp(maximum-next), p = exp(score-next);
        #pragma unroll
        for (int i = 0; i < 8; ++i) result[i] = fma(p,v[base+i*16],result[i]*scale);
        denom = denom*scale+p;
        maximum = next;
    }
    const int offset = ((row*32+head)*splits+part)*144;
    #pragma unroll
    for (int i = 0; i < 8; ++i) partial[offset+i*16+lane] = result[i];
    if (!lane) {
        partial[offset+128] = maximum;
        partial[offset+129] = denom;
    }
}

SG16 kernel void id46_magic_merge(global const float* partial, global float* out, int splits) {
    const int head = get_group_id(1)*32+get_group_id(0), lane = get_sub_group_local_id();
    partial += head*splits*144;
    float mx = -INFINITY;
    for (int s = lane; s < splits; s+=16) mx = fmax(mx,partial[s*144+128]);
    mx = sub_group_reduce_max(mx);
    float denom = 0.0f, result[8] = {0};
    for (int s = 0; s < splits; ++s) {
        if (!(partial[s*144+129] > 0.0f)) continue;
        const float scale = exp(partial[s*144+128]-mx);
        denom = fma(scale,partial[s*144+129],denom);
        #pragma unroll
        for (int i = 0; i < 8; ++i) result[i] = fma(scale,partial[s*144+i*16+lane],result[i]);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[head*128+i*16+lane] = denom > 0.0f ? result[i]/denom : 0.0f;
}

#undef ENC_WIDTH
#undef ENC_KV

// Magic Prompt uses the same Qwen attention and normalization kernels,
// with a persistent KV buffer and separate, adapter-merged language weights.
kernel void id46_magic_cast(global float* state, global ushort* panel, int mode) {
    const int i = get_global_id(0);
    if (mode == 0) panel[i] = bf(state[i]);
    else if (mode == 1) state[i] = expand_bf(panel[i]);
    else state[i] += expand_bf(panel[i]);
}

kernel void id46_magic_add(global float* state, global const float* deep) {
    const int i = get_global_id(0);
    state[i] += deep[i];
}

// Adapter A is [rank=128,K]. The existing vision projection kernel computes
// B @ W^T and accumulates into the expanded BF16 weight, with a zero bias.
kernel void id46_magic_transpose(global const ushort* src, global ushort* dst, int width) {
    const int i = get_global_id(0);
    dst[(i%width)*128 + i/width] = bf(expand_bf(src[i])*0.25f);
}

// Speed mode packs the merged BF16 adapter weights in groups of 128.
// Each subgroup owns one contiguous block with one FP32 scale. The
// runtime reuses the same bounded BF16 panel for every XMX prefill.
SG16 kernel void id46_magic_pack8(global const ushort* src, global char* codes, global float* scales) {
    const int block = get_group_id(0)*get_num_sub_groups()+get_sub_group_id();
    const int j = block*128+get_sub_group_local_id()*8;
    const float8 weights = as_float8(convert_uint8(vload8(0,src+j))<<16);
    const float4 a = fmax(fabs(weights.lo),fabs(weights.hi));
    const float2 b = fmax(a.lo,a.hi);
    const float mx = sub_group_reduce_max(fmax(b.x,b.y));
    const float scale = mx>0.0f ? mx*(1.0f/127.0f) : 1.0f;
    if (!get_sub_group_local_id()) scales[block] = scale;
    vstore8(convert_char8_sat_rte(weights/scale),0,codes+j);
}

SG16 kernel void id46_magic_unpack8(global const char* codes, global const float* scales,
                                     global ushort* panel) {
    const int j = get_global_id(0)*8;
    const float8 weights = convert_float8(vload8(0,codes+j))*scales[j/128];
    #pragma unroll
    for (int i=0; i<8; ++i) panel[j+i] = bf(weights[i]);
}

// One output channel per subgroup. Accumulate in FP32, keeping the
// residual and activation stream unquantized.
SG16 kernel void id46_magic_linear8(global const float* x, global const char* codes,
                                    global const float* scales, global float* out,
                                    int width, int residual) {
    const int col = get_group_id(0)*get_num_sub_groups()+get_sub_group_id();
    const int lane = get_sub_group_local_id();
    float8 sum = (float8)(0);
    codes += col*width;
    scales += col*(width/128);
    __attribute__((opencl_unroll_hint(4)))
    for (int j=0; j<width; j+=128) {
        const float8 w = convert_float8(as_char8(intel_sub_group_block_read_uc8((global const uchar*)codes+j)));
        const float8 activation = as_float8(intel_sub_group_block_read8((global const uint*)x+j));
        sum = fma(w*scales[j/128],activation,sum);
    }
    const float4 a = sum.lo+sum.hi;
    const float v = sub_group_reduce_add((a.x+a.z)+(a.y+a.w));
    if (!lane) out[col] = residual ? out[col]+v : v;
}

// Single-token decode streams each BF16 row exactly once. Layer input
// and residual stay FP32. Every 16-lane subgroup owns one output channel.
SG16 kernel void id46_magic_linear(global const float* x, global const ushort* weight,
                                   global float* out, int width, int residual) {
    int col = get_group_id(0)*4 + get_sub_group_id();
    int lane = get_sub_group_local_id();
    float4 sum = (float4)(0);
    for (int j = lane*4; j < width; j += 64) {
        ushort4 w = vload4(0,weight+col*width+j);
        sum = fma(as_float4(convert_uint4(w)<<16),vload4(0,x+j),sum);
    }
    const float v = sub_group_reduce_add((sum.x + sum.z) + (sum.y + sum.w));
    if (!lane) out[col] = residual ? out[col]+v : v;
}

// Verify short speculative blocks with the same FP32 summation order as
// single-token decode. Each subgroup streams one weight row for all M inputs.
#define VERIFY_BF(NAME,M) \
SG16 kernel void NAME(global const float* x, global const ushort* w, global float* out, \
                      int width, int residual) { \
    const int col = get_group_id(0)*4 + get_sub_group_id(), n = get_num_groups(0)*4; \
    const int lane = get_sub_group_local_id(); \
    float4 sum[M] = {0}; \
    __attribute__((opencl_unroll_hint(2))) \
    for (int j = lane*4; j < width; j += 64) { \
        const float4 weight = as_float4(convert_uint4(vload4(0,w+col*width+j))<<16); \
        _Pragma("unroll") \
        for (int r = 0; r < M; ++r) sum[r] = fma(weight,vload4(0,x+r*width+j),sum[r]); \
    } \
    _Pragma("unroll") \
    for (int r = 0; r < M; ++r) { \
        const float4 a = sum[r]; \
        const float v = sub_group_reduce_add((a.x+a.z)+(a.y+a.w)); \
        if (!lane) out[r*n+col] = residual ? out[r*n+col]+v : v; \
    } \
}
#define VERIFY_I8(NAME,M) \
SG16 kernel void NAME(global const float* x, global const char* codes, global const float* scales, \
                      global float* out, int width, int residual) { \
    const int col = get_group_id(0)*4 + get_sub_group_id(), n = get_num_groups(0)*4; \
    const int lane = get_sub_group_local_id(); \
    float8 sum[M] = {0}; \
    codes += col*width; \
    scales += col*(width/128); \
    __attribute__((opencl_unroll_hint(2))) \
    for (int j=0; j<width; j+=128) { \
        const float8 w = convert_float8(as_char8(intel_sub_group_block_read_uc8((global const uchar*)codes+j))); \
        const float8 weight = w*scales[j/128]; \
        _Pragma("unroll") \
        for (int r=0; r<M; ++r) \
            sum[r] = fma(weight,as_float8(intel_sub_group_block_read8((global const uint*)x+r*width+j)),sum[r]); \
    } \
    _Pragma("unroll") \
    for (int r=0; r<M; ++r) { \
        const float4 a = sum[r].lo+sum[r].hi; \
        const float v = sub_group_reduce_add((a.x+a.z)+(a.y+a.w)); \
        if (!lane) out[r*n+col] = residual ? out[r*n+col]+v : v; \
    } \
}

VERIFY_BF(id46_verify_b2,2)
VERIFY_BF(id46_verify_b3,3)
VERIFY_BF(id46_verify_b4,4)
VERIFY_BF(id46_draft_b8,8)
VERIFY_I8(id46_verify_i2,2)
VERIFY_I8(id46_verify_i3,3)
VERIFY_I8(id46_verify_i4,4)
#undef VERIFY_BF
#undef VERIFY_I8

// One winner per subgroup. Report non-finite logits even if they would
// lose. Break ties by token index exactly like std::max_element.
SG16 kernel void id46_magic_best(global const float* logits, global int2* winners, int n) {
    const int row = get_group_id(1), part = get_group_id(0);
    const int lane = get_sub_group_local_id();
    float best = -INFINITY;
    int id = n, bad = 0;
    for (int i = part*16+lane; i < n; i += get_num_groups(0)*16) {
        const float v = logits[row*n+i];
        bad |= !isfinite(v);
        if (v > best) { best = v; id = i; }
    }
    const float top = sub_group_reduce_max(best);
    const int token = sub_group_reduce_min(best == top ? id : n);
    const int invalid = sub_group_reduce_max(bad);
    if (!lane) winners[row*get_num_groups(0)+part] = (int2)(invalid ? -1 : token,as_int(top));
}

// Pack target block outputs for the VelaDraft context projection.
kernel void id46_draft_tap(global const float* state, global float* context, int tap) {
    const int i = get_global_id(0);
    context[(i/4096*3+tap)*4096+i%4096] = state[i];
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

// Speed uses the Xe2 base-2 exponential on centered logits. Quality retains exp().
// The two halves of a 16-query FLUX tile retain independent online
// softmax state and independent edit masks. A skipped half contributes
// zero even when its neighbor still needs the value projection.
static inline short8 attention_probs(float8 score, float8* result, float8* running, float8* total,
        int t, int rows, int fast, int i8, int head_size, int skip_small, int* live) {
    const int lane = get_sub_group_local_id(), tiles = head_size / 16;
    float8 maximum = *running, sum = *total;
    if (t + 16 > rows)
        score = select(score, (float8)(-INFINITY), (int8)(-(t + lane >= rows)));
    // The FLUX INT8 and Ideogram Speed kernels can reduce the
    // eight row comparisons to one subgroup maximum. Keep the vote
    // on the other specializations to avoid extra register pressure.
    const int reduce_peak = fast && (head_size == 256 || i8);
    int raised;
    if (reduce_peak) {
        const float8 delta = score - maximum;
        const float4 hi = fmax(delta.lo, delta.hi);
        const float2 pair = fmax(hi.lo, hi.hi);
        const float peak = sub_group_reduce_max(fmax(pair.x, pair.y));
        // Only FLUX edits omit a tile when all contributions are
        // small. Near the cutoff, compare in the original order
        // to avoid a rounding-sensitive change in the tile mask.
        const float margin = 1.e-4f;
        if (skip_small && (peak < -6.f - margin || (peak <= -6.f + margin &&
                !sub_group_ballot(any(score > maximum - 6.f) != 0).x))) {
            *live = 0;
            return (short8)0;
        }
        raised = peak > 0.f;
    } else {
        raised = sub_group_ballot(any(score > maximum) != 0).x != 0u;
    }
    // When no query sets a new running maximum, the rescaling
    // factor is exactly one for every row.
    if (raised) {
        float8 next;
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            next[r] = fmax(maximum[r], sub_group_reduce_max(score[r]));
        const float8 scale = fast ? native_exp2((maximum - next)*1.4426950408889634f) : exp(maximum - next);
        maximum = next;
        sum *= scale;
        #pragma unroll
        for (int d = 0; d < tiles; ++d) result[d] *= scale;
    }
    const float8 p = fast ? native_exp2((score - maximum)*1.4426950408889634f) : exp(score - maximum);
    sum += p;
    const short8 prob = as_short8(intel_convert_bfloat168_as_ushort8(p));
    *running = maximum;
    *total = sum;
    return prob;
}

static inline void id46_attention_panel(
    const short8 *q, float8 *result, float8 *running, float8 *total, float8 sq,
    global const float* scale, int pitch, int t, int rows, int fast, int i8, int head_size,
    local uint (*keys)[128], local uint (*values)[128]
) {
    const int tiles = head_size / 16;
    const int lane = get_sub_group_local_id();
    const int key_tiles = i8 ? tiles / 2 : tiles;
    const float inv_sqrt = head_size == 128 ? 0.08838834765f : 0.0625f;
    float8 score = (float8)(0);
    if (i8) {
        int8 dot = 0;
        #pragma unroll
        for (int d=0; d<key_tiles; ++d) {
            const int8 k = as_int8(intel_sub_group_block_read8(keys[d]));
            dot = intel_sub_group_i8_i8_matrix_mad_k32(q[d], k, dot);
        }
        // Clamping the last 16-wide scale read is safe. The
        // score mask below discards padded or absent keys.
        const float sk = scale[pitch+min(t+lane, pitch-1)];
        score = convert_float8(dot)*(sq*sk);
    } else {
        #pragma unroll
        for (int d=0; d < tiles; ++d) {
            const int8 k = as_int8(intel_sub_group_block_read8(keys[d]));
            score = intel_sub_group_bf16_bf16_matrix_mad_k16(q[d], k, score);
        }
        score *= inv_sqrt;
    }
    int live = 1;
    const short8 prob = attention_probs(score, result, running, total, t, rows, fast, i8, head_size,
                                       0, &live);
    #pragma unroll
    for (int d = 0; d < tiles; ++d) {
        const int8 v = as_int8(intel_sub_group_block_read8(values[d]));
        result[d] = intel_sub_group_bf16_bf16_matrix_mad_k16(prob, v, result[d]);
    }
}

// Project two 8x128 query tiles against the same 16 keys. One SLM
// read supplies both DPAS chains. Apply the same pairing to BF16 V.
static inline void flux_joint_panel(short8 q[2][16], float8 result[2][16],
        float8* maximum, float8* sum, float8* sq, global const float* scale,
        int pitch, int t, int rows, int skip_small, local uint (*keys)[128], local uint (*values)[128]) {
    const int lane = get_sub_group_local_id();
    const float sk = scale[pitch + min(t+lane,pitch-1)];
    int8 dot[2] = {0};
    #pragma unroll
    for (int d=0; d<4; ++d) {
        const int8 k = as_int8(intel_sub_group_block_read8(keys[d]));
        dot[0] = intel_sub_group_i8_i8_matrix_mad_k32(q[0][d], k, dot[0]);
        dot[1] = intel_sub_group_i8_i8_matrix_mad_k32(q[1][d], k, dot[1]);
    }
    short8 prob[2];
    int live[2] = {1,1};
    #pragma unroll
    for (int u=0; u<2; ++u)
        prob[u] = attention_probs(convert_float8(dot[u])*(sq[u]*sk), result[u], maximum+u, sum+u,
                                  t, rows, 1, 1, 128, skip_small, live+u);
    if (!(live[0] | live[1])) return;
    #pragma unroll
    for (int d=0; d<8; ++d) {
        const int8 v = as_int8(intel_sub_group_block_read8(values[d]));
        result[0][d] = intel_sub_group_bf16_bf16_matrix_mad_k16(prob[0], v, result[0][d]);
        result[1][d] = intel_sub_group_bf16_bf16_matrix_mad_k16(prob[1], v, result[1][d]);
    }
}

static inline void id46_attention_tiles(
    global const ushort* qkv, global ushort* out, int rows, int fast, int i8, global const uint* packed,
    int width, int head_size, int skip_small, local uint (*keys)[128], local uint (*values)[128]
) {
    // At 128 channels, two groups of eight INT8 queries share a K/V load.
    // Keep an independent FP32 softmax and BF16 value product for each.
    const int batch = head_size == 128 && i8 ? 2 : 1;
    const int first = (get_group_id(0) * (get_local_size(0)/16) + get_sub_group_id()) * 8 * batch;
    const int h = get_group_id(1) * head_size;
    const int tiles = head_size / 16;
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    // Each head owns two padded byte planes and two FP32 scale vectors.
    const int pitch = (rows+15)&~15;
    const int key_tiles = i8 ? tiles / 2 : tiles;
    const float inv_sqrt = head_size == 128 ? 0.08838834765f : 0.0625f;
    global const uint* qs = i8 ? packed + get_group_id(1)*pitch*(head_size/2+2) : 0;
    global const uint* ks = i8 ? qs + pitch*(head_size/4) : 0;
    global const float* scale = i8 ? (global const float*)(qs + pitch*(head_size/2)) : 0;
    // The last group must keep inactive subgroups participating in barriers.
    short8 q[2][16];
    float8 result[2][16], maximum[2], sum[2], sq[2];
    #pragma unroll
    for (int u = 0; u < batch; ++u) {
        const int q0 = first + 8*u;
        sq[u] = i8 ? vload8(0,scale+min(q0,pitch-8))*inv_sqrt : (float8)(0);
        #pragma unroll
        for (int d = 0; d < key_tiles; d += 2) {
            ushort tile[16];
            if (i8)
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qs,
                    head_size, rows, head_size, (int2)(d*16, min(q0, rows-1)), tile);
            else intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(qkv + h),
                2*head_size, rows, 2*(3*width), (int2)(d*16, min(q0, rows-1)), tile);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                q[u][d+i] = as_short8(vload8(i, tile));
            }
        }
        #pragma unroll
        for (int d=0; d < tiles; ++d) result[u][d] = (float8)(0);
        maximum[u] = (float8)(-INFINITY);
        sum[u] = (float8)(0);
    }
    // Each subgroup stages one 16x16 V tile. Use two panels for Ideogram
    // Speed and four for the narrower FLUX heads. The online softmax
    // still visits keys in groups of 16 in the original order.
    const int panels = head_size == 128 ? 4 : (fast ? 2 : 1);
    const int stride = panels * tiles;
    const int channel = sg % tiles;
    const int row = (sg / tiles) * 16;
    {
        const int t = min(row, rows - 1);
        uint key[8], val[8];
        if (i8) {
            if (channel<key_tiles) intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)ks,
                head_size, rows, head_size, (int2)(8*channel, t), key);
        } else if (sg<stride) intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)qkv,
            2*(3*width), rows, 2*(3*width), (int2)((width+h)/2 + 8*channel, t), key);
        if (sg<stride) intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)qkv,
            2*(3*width), rows, 2*(3*width), (int2)(2*width+h + 16*channel, t), val);
        if (channel < key_tiles) intel_sub_group_block_write8(keys[sg], vload8(0, key));
        if (sg<stride) intel_sub_group_block_write8(values[sg], vload8(0, val));
    }
    __attribute__((opencl_unroll_hint(1)))
    for (int base = 0; base < rows; base += 16 * panels) {
        const int bank = (base / (16 * panels)) & 1;
        // Issue the next K/V reads before the SLM fence so they can
        // overlap the barrier. The last iteration discards this load.
        const int ahead = min(base + 16 * panels + row, rows - 1);
        uint key[8], val[8];
        if (i8) {
            if (channel<key_tiles) intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)ks,
                head_size, rows, head_size, (int2)(8*channel, ahead), key);
        } else if (sg<stride) intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)qkv,
            2*(3*width), rows, 2*(3*width), (int2)((width+h)/2 + 8*channel, ahead), key);
        if (sg<stride) intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)qkv,
            2*(3*width), rows, 2*(3*width), (int2)(2*width+h + 16*channel, ahead), val);
        // Wait for this bank to be ready and all readers of the other
        // bank to finish before writing the next K/V tile there.
        barrier(CLK_LOCAL_MEM_FENCE);
        if (channel < key_tiles) intel_sub_group_block_write8(keys[(bank ^ 1)*stride+sg], vload8(0, key));
        if (sg<stride) intel_sub_group_block_write8(values[(bank ^ 1)*stride+sg], vload8(0, val));
        const int py = min(base + 32 * panels + row, rows - 1);
        if (i8) {
            // Each panel has twice as many V bytes as K bytes.
            if (channel<tiles/2)
                intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)qkv,
                    2*(3*width), rows, 2*(3*width), (int2)(2*width+h+channel*32,py));
            else if (channel<3*tiles/4)
                intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)ks,
                    head_size, rows, head_size, (int2)((channel-tiles/2)*32,py));
        } else {
            const int px = width + h + (sg % (tiles/2))*32 + ((sg & (tiles/2)) ? width : 0);
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)qkv,
                2*(3*width), rows, 2*(3*width), (int2)(px, py));
        }
        #pragma unroll
        for (int panel = 0; panel < panels; ++panel) {
            const int t = base + 16 * panel;
            const int offset = bank * stride + panel * tiles;
            if (batch == 2)
                flux_joint_panel(q, result, maximum, sum, sq, scale, pitch, t, rows, skip_small,
                                 keys+offset, values+offset);
            else
                id46_attention_panel(q[0], result[0], maximum, sum, sq[0], scale, pitch, t, rows,
                                     fast, i8, head_size, keys+offset, values+offset);
        }
    }
    #pragma unroll
    for (int u = 0; u < batch; ++u) {
        const int q0 = first + 8*u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float inv = 1.0f / sub_group_reduce_add(sum[u][r]);
            if (q0 + r < rows) {
                #pragma unroll
                for (int d = 0; d < tiles; ++d)
                    out[(q0+r)*width + h + 16*d + lane] = bf(result[u][d][r] * inv);
            }
        }
    }
}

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


__attribute__((reqd_work_group_size(512,1,1)))
SG16 kernel void flux3_attention(global const ushort* qkv, global ushort* out, int rows) {
    local uint keys[2][32][128] __attribute__((aligned(64)));
    local uint values[2][32][128] __attribute__((aligned(64)));
    id46_attention_tiles(qkv, out, rows, 1, 0, 0, 3072, 128, 0, keys[0], values[0]);
}

__attribute__((reqd_work_group_size(512,1,1)))
SG16 kernel void flux3_attention_i8(global const ushort* qkv, global ushort* out, int rows,
                                   global const uint* packed) {
    local uint keys[2][32][128] __attribute__((aligned(64)));
    local uint values[2][32][128] __attribute__((aligned(64)));
    id46_attention_tiles(qkv, out, rows, 1, 1, packed, 3072, 128, 1, keys[0], values[0]);
}

__attribute__((reqd_work_group_size(512,1,1)))
SG16 kernel void flux3_attention_i8_dense(global const ushort* qkv, global ushort* out, int rows,
                                   global const uint* packed) {
    local uint keys[2][32][128] __attribute__((aligned(64)));
    local uint values[2][32][128] __attribute__((aligned(64)));
    id46_attention_tiles(qkv, out, rows, 1, 1, packed, 3072, 128, 0, keys[0], values[0]);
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

// FWHT-256, with the normalization folded into the row scale.
inline float h256_lane_peak(ushort16 bits, float* a) {
    float b[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float x = expand_bf(bits[j]), y = sub_group_shuffle_xor(x, 1);
        x = (x + y) + sub_group_shuffle_xor(x - y, 2);
        y = sub_group_shuffle_xor(x, 4);
        a[j] = (x + y) + sub_group_shuffle_xor(x - y, 8);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        b[j] = (a[j] + a[j ^ 1]) + (a[j ^ 2] - a[j ^ 3]);
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        a[j] = (b[j] + b[j ^ 4]) + (b[j ^ 8] - b[j ^ 12]);
        m = fmax(m, fabs(a[j]));
    }
    return m;
}

inline float id46_h256_tile(ushort16 bits, float* a) {
    return sub_group_reduce_max(h256_lane_peak(bits, a));
}

inline float id46_h256(global const ushort* src, int base, float* a) {
    const ushort16 bits = (ushort16)(intel_sub_group_block_read_us8(src + base),
                                     intel_sub_group_block_read_us8(src + base + 128));
    return id46_h256_tile(bits, a);
}

inline void id46_store_codes(global uchar* dst, int base, float* a, float inv) {
    char16 codes;
    #pragma unroll
    for (int j = 0; j < 16; ++j) codes[j] = convert_char_sat_rte(inv * a[j]);
    intel_sub_group_block_write_uc8(dst + base, as_uchar8(codes.lo));
    intel_sub_group_block_write_uc8(dst + base + 128, as_uchar8(codes.hi));
}

// Pairs of adjacent BF16 panels share a local uint array. Each SG16
// reads a 16-by-16 panel in the lane order used by the H256 transform.
inline ushort16 h256_read_panel(local const uint* tile, int panel) {
    const int off = (panel / 2) * 256;
    const uint16 packed = (uint16)(intel_sub_group_block_read8(tile + off),
                                   intel_sub_group_block_read8(tile + off + 128));
    return convert_ushort16(packed >> ((panel & 1) * 16));
}

inline float h256_row_inverse(float peak, local float* maxima, global float* scales) {
    const int lane = get_sub_group_local_id();
    peak = sub_group_reduce_max(peak);
    if (!lane) maxima[get_sub_group_id()] = peak;
    barrier(CLK_LOCAL_MEM_FENCE);
    peak = sub_group_reduce_max(maxima[min(lane, (int)get_num_sub_groups() - 1)]);
    if (!get_local_id(0)) scales[get_group_id(0)] = peak / (127.f * 16.f);
    return peak > 0.f ? 127.f / peak : 0.f;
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

typedef ushort id46_ushort64 __attribute__((ext_vector_type(64)));
id46_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);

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
        __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)activation_codes, K - 1, M - 1, K - 1, (int2)((KB) * 16, (ROW)))
    #define W8_MM(XB, RB, B0, B1, C, D) { \
        const short8 _a = as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, \
                                    8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)); \
        C = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, C); \
        D = intel_sub_group_i8_i8_matrix_mad_k32(_a, B1, D); }
    // One k32 step of one 32-row chunk: 8-row blocks RB0..RB0+3 of XB (RB0 = 0: step KB, RB0 = 4: step KB + 1).
    #define W8_GRP(XB, RB0, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) \
        W8_MM(XB, (RB0) + 0, B0, B1, A0, E0); W8_MM(XB, (RB0) + 1, B0, B1, A1, E1); \
        W8_MM(XB, (RB0) + 2, B0, B1, A2, E2); W8_MM(XB, (RB0) + 3, B0, B1, A3, E3);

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
        const id46_ushort64 x0 = W8_LDX(kb, rm0);
        const id46_ushort64 x1 = W8_LDX(kb, rm0 + 32);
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
// Qwen3-VL short blocks. Store each [16 channels,128 K] tile as
// 32 interleaved words per channel for contiguous SIMD16 DPAS loads.
SG16 kernel void id46_xmx_pack(global const ushort* src, global uint* words,
                               global float* scales, int k) {
    const int block = get_group_id(0)*get_num_sub_groups()+get_sub_group_id();
    const int g = block%(k/128), n = block/(k/128), lane = get_sub_group_local_id();
    const int tile = (n/16)*(k/128)+g;
    const float8 w = as_float8(convert_uint8(vload8(0,src+block*128+lane*8))<<16);
    const float4 a = fmax(fabs(w.lo),fabs(w.hi));
    const float2 b = fmax(a.lo,a.hi);
    const float mx = sub_group_reduce_max(fmax(b.x,b.y));
    const float s = mx>0 ? mx*(1.f/127.f) : 1.f;
    if (!lane) scales[tile*16+n%16] = s;
    const uint2 v = as_uint2(convert_char8_sat_rte(w/s));
    words[tile*512+lane*32+n%16] = v.x;
    words[tile*512+lane*32+n%16+16] = v.y;
}

SG16 kernel void id46_xmx_unpack(global const uint* words, global const float* scales,
                                 global ushort* panel, int k) {
    const int block = get_group_id(0)*get_num_sub_groups()+get_sub_group_id();
    const int g = block%(k/128), n = block/(k/128), lane = get_sub_group_local_id();
    const int tile = (n/16)*(k/128)+g;
    const global uint* p = words+tile*512+lane*32+n%16;
    const float8 w = convert_float8(as_char8((uint2)(p[0],p[16])))*scales[tile*16+n%16];
    vstore8(intel_convert_bfloat168_as_ushort8(w),0,panel+block*128+lane*8);
}

// One subgroup quantizes 128 activations, with independent scales per
// token. Unused rows are zero to keep the eight-slot tile deterministic.
SG16 kernel void id46_xmx_act(global const float* src, global ushort* a, global float* scales,
                              int k, int m, int i8) {
    const int g = get_group_id(0), r = get_sub_group_id(), lane = get_sub_group_local_id();
    const float8 x = r<m ? vload8(0,src+r*k+g*128+lane*8) : (float8)0;
    if (i8) {
        const float4 u = fmax(fabs(x.lo),fabs(x.hi));
        const float2 v = fmax(u.lo,u.hi);
        const float mx = sub_group_reduce_max(fmax(v.x,v.y));
        const float s = mx>0 ? mx*(1.f/127.f) : 1.f;
        if (!lane) scales[g*8+r] = s;
        const ushort4 code = as_ushort4(convert_char8_sat_rte(x/s));
        #pragma unroll
        for (int j=0; j<4; j++)
            a[g*512+(lane/4)*128+r*16+lane%4*4+j] = code[j];
    } else {
        const ushort8 v = intel_convert_bfloat168_as_ushort8(x);
        vstore8(v,0,a+g*1024+(lane/2)*128+r*16+lane%2*8);
    }
}

// Split K across subgroups as in xe-serve's DFlash projections. The
// reduction order is independent of the number of proposed tokens.
inline void magic_drain(local float* scratch, float8 sum, global float* out, int m, int residual) {
    const int sg=get_sub_group_id(), lane=get_sub_group_local_id(), parts=get_num_sub_groups();
    const int col=get_group_id(0)*16+lane, n=get_num_groups(0)*16;
    #pragma unroll
    for (int r=0; r<8; ++r) scratch[(sg*8+r)*16+lane]=sum[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r=sg;r<m;r+=parts) {
        float v=0;
        for (int j=0;j<parts;j++) v+=scratch[(j*8+r)*16+lane];
        out[r*n+col]=residual ? v+out[r*n+col] : v;
    }
}

SG16 kernel void id46_xmx_w8(global const ushort* a, global const float* sx,
                             global const uint* words, global const float* scales,
                             global float* out, int k, int m, int residual, int i8) {
    const int sg=get_sub_group_id(), lane=get_sub_group_local_id();
    const int base=get_group_id(0)*(k/128);
    float8 sum=0;
    for (int g=sg;g<k/128;g+=get_num_sub_groups()) {
        const global uint* p=words+(base+g)*512;
        const float s=scales[(base+g)*16+lane];
        if (i8) {
            int8 dot=0;
            #pragma unroll
            for (int i=0;i<4;i++) {
                const int8 w=as_int8(intel_sub_group_block_read8(p+i*128));
                const short8 x=as_short8(intel_sub_group_block_read_us8(a+g*512+i*128));
                dot=intel_sub_group_i8_i8_matrix_mad_k32(x,w,dot);
            }
            sum=fma(convert_float8(dot),s*vload8(g,sx),sum);
        } else {
            float8 dot=0;
            #pragma unroll
            for (int i=0;i<8;i++) {
                const char16 bytes=as_char16(intel_sub_group_block_read4(p+i*64));
                const ushort8 lo=intel_convert_bfloat168_as_ushort8(convert_float8(bytes.lo));
                const ushort8 hi=intel_convert_bfloat168_as_ushort8(convert_float8(bytes.hi));
                const short8 x=as_short8(intel_sub_group_block_read_us8(a+g*1024+i*128));
                dot=intel_sub_group_bf16_bf16_matrix_mad_k16(x,as_int8((ushort16)(lo,hi)),dot);
            }
            sum=fma(dot,(float8)s,sum);
        }
    }
    local float scratch[16*8*16];
    magic_drain(scratch,sum,out,m,residual);
}

SG16 kernel void id46_xmx_bf(global const ushort* a, global const ushort* weight,
                              global float* out, int k, int m, int residual) {
    const int sg=get_sub_group_id(), lane=get_sub_group_local_id();
    const int col=get_group_id(0)*16+lane;
    float8 sum=0;
    for (int j=sg*64;j<k;j+=get_num_sub_groups()*64) {
        #pragma unroll
        for (int i=0;i<4;i++) {
            const int8 w=as_int8(vload16(0,weight+col*k+j+16*i));
            const short8 x=as_short8(intel_sub_group_block_read_us8(a+j*8+i*128));
            sum=intel_sub_group_bf16_bf16_matrix_mad_k16(x,w,sum);
        }
    }
    local float scratch[16*8*16];
    magic_drain(scratch,sum,out,m,residual);
}

// Split-KV attention for up to eight queries per tile. The same key
// always belongs to the same partition, independent of speculative width.
// Prefill uses one partition and writes its normalized output directly.
SG16 kernel void id46_xmx_attention(global const ushort* q, global const ushort* keys,
    global const ushort* values, global float* out, int past, int rows, int draft) {
    const int head=get_group_id(0), part=get_group_id(1), splits=get_num_groups(1);
    const int first=get_group_id(2)*8, lane=get_sub_group_local_id();
    const int count=past+rows, end=min(count,past+first+8);
    short8 query[8];
    float8 result[8]={0};
    #pragma unroll
    for (int d=0; d<8; d+=2) {
        ushort tile[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)q,8192,rows,8192,
                                                  (int2)(head*128+d*16,first),tile);
        query[d]=as_short8(vload8(0,tile));
        query[d+1]=as_short8(vload8(1,tile));
    }
    float8 mx=(float8)(-INFINITY), denom=0;
    for (int t=part*16; t<end; t+=splits*16) {
        float8 dot=0;
        #pragma unroll
        for (int d=0;d<8;d++) {
            uint w[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)keys,
                2048,count,2048,(int2)((head/4)*64+d*8,t),w);
            dot=intel_sub_group_bf16_bf16_matrix_mad_k16(query[d],as_int8(vload8(0,w)),dot);
        }
        float8 next;
        #pragma unroll
        for (int r=0;r<8;++r) {
            const int limit=draft ? count : past+first+r+1;
            dot[r]=(t+lane<limit && t+lane<count) ? dot[r]*0.08838834764831845f : -INFINITY;
            next[r]=fmax(mx[r],sub_group_reduce_max(dot[r]));
        }
        // A tail tile can be entirely masked for the earlier queries.
        const float8 safe=select(next,(float8)0,isinf(next));
        const float8 scale=exp(mx-safe);
        mx=next;
        const float8 p=exp(dot-safe);
        denom=fma(denom,scale,p);
        const short8 prob=as_short8(intel_convert_bfloat168_as_ushort8(p));
        #pragma unroll
        for (int d=0;d<8;d+=2) {
            uint val[16];
            intel_sub_group_2d_block_read_transform_16b_16r16x2c((global void*)values,
                2048,count,2048,(int2)((head/4)*128+d*16,t),val);
            #pragma unroll
            for (int j=0;j<2;j++)
                result[d+j]=intel_sub_group_bf16_bf16_matrix_mad_k16(
                    prob,as_int8(vload8(j,val)),result[d+j]*scale);
        }
    }
    #pragma unroll
    for (int r=0;r<8;r++) {
        const float sum=sub_group_reduce_add(denom[r]);
        if (first+r>=rows) continue;
        const int row=(first+r)*32+head;
        const int offset=splits==1 ? row*128 : (row*splits+part)*144;
        const float norm=splits==1 ? 1.f/sum : 1.f;
        #pragma unroll
        for (int d=0;d<8;d++) out[offset+d*16+lane]=result[d][r]*norm;
        if (splits>1 && !lane) {
            out[offset+128]=mx[r];
            out[offset+129]=sum;
        }
    }
}

// Keep each lane's 16 values in registers through the RMS reduction.
// The reduction tree matches the scalar encoder while avoiding a reread.
SG16 kernel void id46_xmx_rms(global const float* residual, global const ushort* gain,
                              global float* out) {
    const int base=get_group_id(0)*4096, tid=get_local_id(0);
    local float sums[16];
    float sum=0, x[16];
    #pragma unroll
    for (int i=0;i<16;++i) {
        x[i]=residual[base+tid+i*256];
        sum=fma(x[i],x[i],sum);
    }
    const float partial=sub_group_reduce_add(sum);
    if (!(tid&15)) sums[tid/16]=partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float total=sub_group_reduce_add(sums[tid%16]);
    const float inv=1.0f/sqrt(total/4096.0f+1e-6f);
    #pragma unroll
    for (int i=0;i<16;++i)
        out[base+tid+i*256]=x[i]*inv*expand_bf(gain[tid+i*256]);
}

// FLUX.3 uses a single adaptive LayerNorm per parallel attention/MLP block.
// The text span uses its own modulation, even inside joint attention.
static inline void flux3_norm_stats(global const ushort* x, local float* a, local float* b) {
    const int row = get_group_id(0), tid = get_local_id(0);
    float values[12], sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        values[j] = expand_bf(x[row*3072 + tid + j*256]);
        sum += values[j];
    }
    sum = sub_group_reduce_add(sum);
    if (!(tid&15)) a[tid/16] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float mean = sub_group_reduce_add(a[tid&15])/3072.f;
    float sq = 0.f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const float delta = values[j] - mean;
        sq = fma(delta,delta,sq);
    }
    sq = sub_group_reduce_add(sq);
    if (!(tid&15)) b[tid/16] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid<16) {
        const float var = sub_group_reduce_add(b[tid])/3072.f;
        if (!tid) { a[0]=mean; b[0]=rsqrt(var+1.e-6f); }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

SG16 kernel void flux3_norm(global const ushort* x, global const ushort* image,
        global const ushort* text, global ushort* out, int split, global const ushort* reference, int ref_end) {
    const int row = get_group_id(0), tid = get_local_id(0);
    global const ushort* mod = row < split ? image : row < ref_end ? reference : text;
    local float a[16], b[16];
    flux3_norm_stats(x,a,b);
    for (int j=tid; j<3072; j+=256) {
        float v = round_bf((expand_bf(x[row*3072+j])-a[0])*b[0]);
        out[row*3072+j] = bf(fma(v, round_bf(1+expand_bf(mod[3072+j])),expand_bf(mod[j])));
    }
}

inline float flux_round(float value) {
    return expand_bf(intel_convert_bfloat16_as_ushort(value));
}

// A joint block can feed the next one directly. Save the rounded residual
// for the next update, retaining it in SLM for the H256 quantizer.
SG16 kernel void flux3_update_quant(global ushort* x, global const ushort* attn, global const ushort* mlp,
        global const ushort* image, global const ushort* text, global uchar* dst, global float* scales,
        int split, global const ushort* reference, int ref_end) {
    const int row = get_group_id(0), tid = get_local_id(0);
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    global const ushort* mod = row < split ? image : row < ref_end ? reference : text;
    local float a[16], b[16], maxima[16];
    local uint tile[1536] __attribute__((aligned(64)));
    // View the 3072 channels as 12 rows of 256 BF16 values. The surface
    // height clips the second store to four rows. Each lane still updates
    // the same 12 values in the original order for the two FP32 reductions.
    ushort state[16], av[16], mv[16], gv[16];
    const int base = row * 3072;
    intel_sub_group_2d_block_read_16b_16r16x1c((global void*)(x + base), 512, 12, 512, (int2)(sg*16,0), state);
    if (attn) {
        intel_sub_group_2d_block_read_16b_16r16x1c((global void*)(attn + base), 512, 12, 512, (int2)(sg*16,0), av);
        intel_sub_group_2d_block_read_16b_16r16x1c((global void*)(mlp + base), 512, 12, 512, (int2)(sg*16,0), mv);
        intel_sub_group_2d_block_read_16b_16r16x1c((global void*)(mod + 6144), 512, 12, 512, (int2)(sg*16,0), gv);
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            const float update = flux_round(expand_bf(av[j]) + expand_bf(mv[j]));
            state[j] = intel_convert_bfloat16_as_ushort(fma(expand_bf(gv[j]), update, expand_bf(state[j])));
        }
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(x + base), 512, 12, 512, (int2)(sg*16,0), state);
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(x + base), 512, 12, 512, (int2)(sg*16,8), state+8);
    }
    #pragma unroll
    for (int j = 0; j < 6; ++j)
        tile[j*256+tid] = as_uint((ushort2)(state[2*j],state[2*j+1]));
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) sum += expand_bf(state[j]);
    sum = sub_group_reduce_add(sum);
    if (!lane) a[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float mean = sub_group_reduce_add(a[lane])/3072.f;
    float sq = 0.f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const float delta = expand_bf(state[j]) - mean;
        sq = fma(delta,delta,sq);
    }
    sq = sub_group_reduce_add(sq);
    if (!lane) b[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float var = sub_group_reduce_add(b[lane])/3072.f;
    const float inv = rsqrt(var+1.e-6f);
    float h[16], peak = 0.f;
    if (sg < 12) {
        const int start = sg*256;
        const ushort16 src = h256_read_panel(tile, sg);
        const ushort16 gain = (ushort16)(intel_sub_group_block_read_us8(mod + 3072 + start),
                                         intel_sub_group_block_read_us8(mod + 3072 + start + 128));
        const ushort16 bias = (ushort16)(intel_sub_group_block_read_us8(mod + start),
                                         intel_sub_group_block_read_us8(mod + start + 128));
        ushort16 bits;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = flux_round((expand_bf(src[i])-mean)*inv);
            bits[i] = intel_convert_bfloat16_as_ushort(fma(v, flux_round(1+expand_bf(gain[i])), expand_bf(bias[i])));
        }
        peak = id46_h256_tile(bits,h);
    }
    if (!lane) maxima[sg] = peak;
    barrier(CLK_LOCAL_MEM_FENCE);
    peak = sub_group_reduce_max(maxima[lane]);
    if (!tid) scales[row] = peak / (127.f * 16.f);
    if (sg < 12) id46_store_codes(dst, row*3072 + sg*256, h, peak > 0 ? 127.f / peak : 0.f);
}


// Each lane rotates four pairs. Keep the same BF16 rounding at the
// boundary whether the result goes to the reference cache or INT8 DPAS.
static inline ushort8 flux3_rotate(global const ushort* x, global const ushort* gain,
                                    global const float2* rope) {
    const int lane = get_sub_group_local_id();
    float2 v[4];
    float sum = 0.f;
    for (int i = 0; i < 4; ++i) {
        const int j = lane + 16*i;
        v[i] = (float2)(expand_bf(x[2*j]), expand_bf(x[2*j+1]));
        sum += dot(v[i], v[i]);
    }
    const float inv = rsqrt(sub_group_reduce_add(sum)/128.f + 1.e-6f);
    ushort8 rot;
    for (int i = 0; i < 4; ++i) {
        const int j = lane + 16*i;
        const float a = v[i].x*inv*expand_bf(gain[2*j]), b = v[i].y*inv*expand_bf(gain[2*j+1]);
        const float2 sc = rope[j];
        rot[2*i] = bf(a*sc.x - b*sc.y);
        rot[2*i+1] = bf(b*sc.x + a*sc.y);
    }
    return rot;
}

SG16 kernel void flux3_qk(global ushort* qkv, global const ushort* qgain,
        global const ushort* kgain, global const float2* rope) {
    const int row = get_group_id(1), head = get_group_id(0), lane = get_sub_group_local_id();
    global ushort* x = qkv + row*9216 + head*128;
    const ushort8 rot = flux3_rotate(x, head < 24 ? qgain : kgain, rope + row*64);
    for (int i = 0; i < 4; ++i) {
        const int j = lane + 16*i;
        x[2*j] = rot[2*i];
        x[2*j+1] = rot[2*i+1];
    }
}

// One head owns two padded planes of 128 bytes per row followed by
// two FP32 scale vectors. Cache the packed reference keys and BF16 values. On hits,
// caption queries remain next to the image but use their original RoPE.
SG16 kernel void flux3_pack_cached(global ushort* qkv, global const ushort* qgain,
        global const ushort* kgain, global const float2* rope, global uint* packed,
        int rows, int queries, global uint* cache, int split, int nr, int reuse) {
    const int row = get_group_id(1), head = get_group_id(0), lane = get_sub_group_local_id();
    const int pitch = (rows + 15) & ~15;
    global uint* base = packed + (head % 24) * pitch * 66;
    const int k = (head / 24) * pitch + row;
    global float* scales = (global float*)(base + pitch * 64);
    if (row >= (head < 24 ? queries : rows)) {
        if (!lane) scales[k] = 0.f;
        return;
    }
    // Each cached row needs 6144 V bytes, 3072 K bytes and 24 FP32 scales.
    // The full reference grid is retained. The three arrays are contiguous.
    global ushort* x = qkv + row*9216 + head*128;
    global ushort* dst = (global ushort*)(base + k * 32);
    const int ref = cache && head >= 24 && row >= split && row < split + nr;
    const int index = (row - split)*24 + head - 24;
    if (ref) {
        global uint* value = cache + index*64;
        global uint* key = cache + nr*1536 + index*32;
        global float* factors = (global float*)(cache + nr*(1536+768));
        global uint* v = (global uint*)(x+3072);
        if (reuse) {
            intel_sub_group_block_write4(v, intel_sub_group_block_read4(value));
            intel_sub_group_block_write_us4(dst, as_ushort4(intel_sub_group_block_read2(key)));
            if (!lane) scales[k] = factors[index];
            return;
        }
        intel_sub_group_block_write4(value, intel_sub_group_block_read4(v));
    }
    const int pos = reuse && head < 24 && row >= split ? row + nr : row;
    const ushort8 bits = flux3_rotate(x, head < 24 ? qgain : kgain, rope + pos*64);
    float8 v;
    float peak = 1.e-12f;
    for (int i = 0; i < 8; ++i) {
        v[i] = expand_bf(bits[i]);
        peak = fmax(peak, fabs(v[i]));
    }
    peak = sub_group_reduce_max(peak);
    if (!lane) scales[k] = peak / 127.f;
    const ushort4 bytes = as_ushort4(convert_char8_sat_rte(v * (127.f / peak)));
    intel_sub_group_block_write_us4(dst, bytes);
    if (ref) {
        intel_sub_group_block_write2(cache + nr*1536 + index*32, as_uint2(bytes));
        if (!lane) ((global float*)(cache + nr*(1536+768)))[index] = peak / 127.f;
    }
}

kernel void flux3_add(global ushort* x, global const ushort* attn, global const ushort* mlp,
        global const ushort* image, global const ushort* text, int split, global const ushort* reference, int ref_end) {
    const int i=get_global_id(0);
    float gate=expand_bf((i<split*3072?image:i<ref_end*3072?reference:text)[6144+i%3072]);
    x[i]=bf(fma(gate,round_bf(expand_bf(attn[i])+expand_bf(mlp[i])),expand_bf(x[i])));
}

kernel void flux3_silu(global ushort* x, global const ushort* residual) {
    const int i=get_global_id(0);
    float v=expand_bf(x[i]);
    if(residual) v=round_bf(v+expand_bf(residual[i%3072]));
    x[i]=bf(v/(1.f+exp(-v)));
}

// Anima uses widths of 2048 and 8192. Retain the original kernel entry point
// and its one- or two-panel layout for widths that do not divide into triples.
SG16 kernel void flux3_quant(global const ushort* src, global uchar* dst, global float* scales, int k) {
    int row=get_group_id(0), sg=get_sub_group_id(), lane=get_sub_group_local_id();
    int panels=k<=3072 ? 1:2;
    int base=row*k+sg*256*panels;
    float a[16],b[16];
    float m=id46_h256(src,base,a);
    if(panels==2) m=fmax(m,id46_h256(src,base+256,b));
    local float maxima[18];
    if(!lane) maxima[sg]=m;
    barrier(CLK_LOCAL_MEM_FENCE);
    int last=k/(256*panels)-1;
    m=sub_group_reduce_max(fmax(maxima[min(last,lane)],maxima[min(last,lane+16)]));
    if(get_local_id(0)==0) scales[row]=m/(127.f*16.f);
    float inv=m>0?127.f/m:0.f;
    id46_store_codes(dst,base,a,inv);
    if(panels==2) id46_store_codes(dst,base+256,b,inv);
}

// Keep the FP32 Euler trajectory in shared VAE order [row, patch, channel].
// The transformer both consumes and produces BF16 [row, channel, patch].
// A zero sigma is reserved for packing the initial draw.
kernel void flux3_euler(global float* latent, global ushort* io, float sigma, float next) {
    const int i = get_global_id(0);
    const int j = (i / 128) * 128 + (i % 4) * 32 + (i % 128) / 4;
    float z = latent[j];
    if (sigma > 0) {
        const float denoised = z - expand_bf(io[i]) * sigma;
        z += ((z - denoised) / sigma) * (next - sigma);
        latent[j] = z;
    }
    io[i] = bf(z);
}

// Save only the post-RoPE K and the BF16 V of the reference stream.
// Restoring leaves the query columns intact for compact caption queries.
kernel void flux3_ref_kv(global ushort *qkv, global ushort *cache, int restore) {
    const int row = get_group_id(1);
    const int col = get_global_id(0) * 8;
    global ushort *kv = qkv + row * 9216 + 3072 + col;
    global ushort *p = cache + row * 6144 + col;
    if (restore) vstore8(vload8(0, p), 0, kv);
    else vstore8(vload8(0, kv), 0, p);
}

// The image and caption form one compact stream on a FLUX cache hit.
// Do the finite difference and addition in FP32 before rounding once.
kernel void flux3_predict_residual(global ushort* state, global const ushort* current,
                                   global const ushort* previous, float scale) {
    const size_t i = get_global_id(0);
    const float now = expand_bf(current[i]);
    const float estimate = now + scale * (now - expand_bf(previous[i]));
    state[i] = bf(expand_bf(state[i]) + estimate);
}
