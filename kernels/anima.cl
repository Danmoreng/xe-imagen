// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// BF16 transformer operations for the Anima image model and text towers.
#pragma OPENCL FP_CONTRACT OFF
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))
inline float fp(ushort b) { return as_float(((uint)b) << 16); }
inline ushort bf(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
inline float rnd(float f) { return fp(bf(f)); }
inline float silu(float v) { return v / (1.f + exp(-v)); }

// The decoder retains its own BF16 rounding and vector length.
SG16 __attribute__((reqd_work_group_size(256,1,1))) kernel void an_vae_norm(global const ushort *x, global ushort *out, global const ushort *gain, int width,
                             int mode) {
    int t = get_local_id(0), off = get_group_id(0) * width;

    local float sums[16];
    float sq = 0;
    for (int j = t; j < width; j += 256) {
        float v = fp(x[off + j]);
        sq = fma(v, v, sq);
    }
    sq = sub_group_reduce_add(sq);
    if (!(t & 15))
        sums[t / 16] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float ss = sub_group_reduce_add(sums[t & 15]);
    float inv = 1.f / fmax(rnd(sqrt(ss)), 1.e-12f);
    for (int j = t; j < width; j += 256) {
        float v = rnd(rnd(rnd(fp(x[off + j]) * inv) * sqrt((float)width)) * fp(gain[j]));
        out[off + j] = bf(mode == 3 ? silu(v) : v);
    }
}

__attribute__((intel_reqd_sub_group_size(32))) __attribute__((reqd_work_group_size(256,1,1))) kernel void an_rms(global const ushort *x, global ushort *out,
                                                                  global const ushort *gain, int width) {
    int t = get_local_id(0), off = get_group_id(0) * width;
    local float partial[8];
    float sum = 0;
    for (int k = t * 4; k < width; k += 1024)
        for (int j = 0; j < 4; j++) {
            float v = fp(x[off + k + j]);
            sum = fma(v, v, sum);
        }
    for (int d = 16; d; d >>= 1)
        sum += sub_group_shuffle_down(sum, d);
    if (!(t & 31))
        partial[t / 32] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 4; s; s >>= 1) {
        if (t < s)
            partial[t] += partial[t + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(partial[0] / width + 1.e-6f);
    for (int j = t; j < width; j += 256)
        out[off + j] = bf(fp(x[off + j]) * inv * fp(gain[j]));
}

kernel void an_positions(global float2 *table, int width, float theta) {
    int i = get_global_id(0), row = i / 64, j = i % 64;
    int pos = width == 0 ? row : j < 22 ? 0 : j < 43 ? row / width : row % width;
    float exponent = width == 0 ? (float)j / 64.f : (float)((j + 20) % 21) / 21.f;
    float angle = pos * (1.f / pow(theta, exponent));
    table[i] = (float2)(cos(angle), sin(angle));
}

// Adapted for Anima from xe-serve and vllm.cpp native XPU vision
// LayerNorm, adapted from torch-xpu-ops. Apache-2.0 notice in
// third_party/torch-xpu-layer-norm-LICENSE.txt.
inline float3 moments_add(float3 a, float value) {
    const float count = a.z + 1.0f;
    const float delta = value - a.x;
    const float mean = fma(delta, native_recip(count), a.x);
    return (float3)(mean, fma(delta, value - mean, a.y), count);
}

inline float3 moments_merge(float3 a, float3 b) {
    const float count = a.z + b.z;
    if (count == 0.0f) return (float3)(0.0f);
    const float inverse = native_recip(count);
    const float na = b.z * inverse, nb = a.z * inverse;
    const float delta = a.x - b.x;
    return (float3)(fma(na, b.x, nb * a.x), fma(delta * delta * b.z, nb, b.y + a.y), count);
}

inline void reduce_moments(float3 moment, local float3 *partial) {
    const int lane = get_sub_group_local_id(), subgroup = get_sub_group_id();
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float3 shifted =
            (float3)(sub_group_shuffle_down(moment.x, d), sub_group_shuffle_down(moment.y, d),
                     sub_group_shuffle_down(moment.z, d));
        moment = moments_merge(moment, shifted);
    }
    if (lane == 0)
        partial[subgroup] = moment;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = 2; d > 0; d >>= 1) {
        if (lane == 0 && subgroup < d)
            moment = moments_merge(moment, partial[subgroup + d]);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane == 0 && subgroup < d)
            partial[subgroup] = moment;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__attribute__((intel_reqd_sub_group_size(32))) __attribute__((reqd_work_group_size(128,1,1))) kernel void
an_layer(global const ushort *x, global ushort *out, global const ushort *gain, int width) {
    const int row = get_group_id(0), tid = get_local_id(0);
    local float3 partial[4];
    float3 moment = (float3)(0.0f);
    for (int i = tid * 4; i < width; i += 128 * 4) {
        const ushort4 values = vload4(0, x + row * width + i);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            moment = moments_add(moment, fp(values[k]));
    }
    reduce_moments(moment, partial);
    const float mean = partial[0].x;
    const float scale = rsqrt(partial[0].y / (float)width + 1e-6f);
    for (int i = tid; i < width; i += 128) {
        float v = (fp(x[row * width + i]) - mean) * scale;
        out[row * width + i] = bf(rnd(rnd(v) * rnd(1.f + fp(gain[width + i]))) + fp(gain[i]));
    }
}
// One subgroup per head. Half-split rotary pairs for the LLM
// adapter and Cosmos. Cross attention in the image model has no RoPE.
__attribute__((intel_reqd_sub_group_size(32))) kernel void an_heads(global ushort *x,
                                                                    global const ushort *gain,
                                                                    global const float2 *rope, int dim,
                                                                    int heads, int mode) {
    int i = get_group_id(0), lane = get_sub_group_local_id(), off = i * dim;
    float sum = 0;
    for (int k = lane * 4; k < dim; k += 128)
        for (int j = 0; j < 4; j++) {
            float v = fp(x[off + k + j]);
            sum = fma(v, v, sum);
        }
    for (int d = 16; d; d >>= 1)
        sum += sub_group_shuffle_down(sum, d);
    float inv = rsqrt(sub_group_broadcast(sum, 0) / dim + 1.e-6f);
    for (int j = lane; j < dim / 2; j += 32) {
        float a = fp(x[off + j]) * inv * fp(gain[j]);
        float b = fp(x[off + j + dim / 2]) * inv * fp(gain[j + dim / 2]);
        float2 r = mode ? rope[(i / heads) * (dim / 2) + j] : (float2)(1, 0);
        // ComfyUI feeds the BF16 RMSNorm result into RoPE. The adapter
        // also rounds its sine, cosine and both products to BF16.
        if (mode) {
            a = rnd(a);
            b = rnd(b);
        }
        if (mode == 2) {
            r = (float2)(rnd(r.x), rnd(r.y));
            x[off + j] = bf(rnd(a * r.x) - rnd(b * r.y));
            x[off + j + dim / 2] = bf(rnd(b * r.x) + rnd(a * r.y));
        } else {
            x[off + j] = bf(fma(-b, r.y, a * r.x));
            x[off + j + dim / 2] = bf(fma(a, r.y, b * r.x));
        }
    }
}

// Bidirectional XMX attention for the adapter and diffusion transformer.
SG16 __attribute__((reqd_work_group_size(16,1,1))) kernel void an_attention(global const ushort *q, global const ushort *keys, global const ushort *values,
                              global ushort *out, int rows, int count, int dim) {
    const int head = get_group_id(0), first = get_group_id(1) * 8, lane = get_sub_group_local_id();
    const int pitch = 16 * dim, kv = pitch, kh = head;
    const int end = count;
    short8 query[8];
    float8 result[8] = {0};
#pragma unroll
    for (int d = 0; d < 8; d += 2) {
        ushort tile[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void *)q, 2 * pitch, rows, 2 * pitch,
                                                  (int2)(head * dim + d * 16, first), tile);
        query[d] = as_short8(vload8(0, tile));
        query[d + 1] = as_short8(vload8(1, tile));
    }
    // Match XPU SDPA's running maximum over 256 keys. Rounding the
    // probabilities at each 16-key DPAS tile changes the conditioning.
    local float8 logits[256];
    float8 mx = (float8)(-INFINITY), denom = 0;
    // Reduction width and key panel size are independent of the DPAS tile.
    const int stride = dim == 64 && count > 32 && count <= 64 ? 32 : 16;
    const int panel = dim == 64 ? 128 : 256;
    for (int base = 0; base < end; base += panel) {
        const int stop = min(base + panel, end);
        float8 next = mx;
        for (int t = base; t < stop; t += 16) {
            float8 dot = 0;
#pragma unroll
            for (int d = 0; d < 8; d++) {
                if (d * 16 >= dim)
                    break;
                uint w[8];
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
                    (global void *)keys, 2 * kv, count, 2 * kv, (int2)(kh * (dim / 2) + d * 8, t), w);
                dot = intel_sub_group_bf16_bf16_matrix_mad_k16(query[d], as_int8(vload8(0, w)), dot);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r)
                dot[r] = (t + lane < count) ? dot[r] : -INFINITY;
            next = fmax(next, dot);
            logits[t - base + lane] = dot;
        }
        for (int r = 0; r < 8; r++)
            next[r] = sub_group_reduce_max(next[r]);
        const float factor = dim == 64 ? 0.125f : 0.08838834764831845f;
        float8 scale = native_exp2((factor * 1.442695f) * (mx - next));
        mx = next;
        denom *= scale;
#pragma unroll
        for (int d = 0; d < 8; d++)
            result[d] *= scale;
        // Keep a separate FP32 accumulator for each panel. Reusing the
        // running numerator here also changes the contribution of later keys.
        float8 block[8] = {0};
        for (int t = base; t < stop; t += 16) {
            float8 p = native_exp2((logits[t - base + lane] - next) * factor * 1.442695f);
            logits[t - base + lane] = p;
            short8 prob = as_short8(intel_convert_bfloat168_as_ushort8(p));
#pragma unroll
            for (int d = 0; d < 8; d += 2) {
                if (d * 16 >= dim)
                    break;
                uint val[16];
                intel_sub_group_2d_block_read_transform_16b_16r16x2c(
                    (global void *)values, 2 * kv, count, 2 * kv, (int2)(kh * dim + d * 16, t), val);
#pragma unroll
                for (int j = 0; j < 2; j++)
                    block[d + j] =
                        intel_sub_group_bf16_bf16_matrix_mad_k16(prob, as_int8(vload8(j, val)), block[d + j]);
            }
        }
        for (int d = 0; d < 8; ++d)
            result[d] += block[d];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        float8 row = 0;
        for (int j = 0; j < stride && lane * stride + j < stop - base; ++j)
            row += logits[lane * stride + j];
        denom += row;
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
#pragma unroll
    for (int r = 0; r < 8; r++) {
        float sum = 0;
        for (int j = 0; j < panel / stride; ++j)
            sum += sub_group_broadcast(denom[r], j);
        if (first + r >= rows)
            return;
#pragma unroll
        for (int d = 0; d < 8; d++)
            if (d * 16 < dim)
                out[(first + r) * pitch + head * dim + d * 16 + lane] = bf(result[d][r] * native_recip(sum));
    }
}

kernel void an_act(global ushort *x, global const ushort *y, int count, int op) {
    const int i = get_global_id(0);
    if (i >= count)
        return;
    float v = fp(x[i]);
    if (op == 0)
        v = silu(v);
    if (op == 2)
        v = 0.5f * v * (1.f + erf(v * 0.7071067811865475f));
    if (op == 3)
        v += fp(y[i]);
    if (op == 4)
        v *= fp(y[i / 1024]);
    x[i] = bf(v);
}

kernel void an_skip(global ushort *x, global const ushort *delta, global const ushort *gate, int count) {
    int i = get_global_id(0);
    if (i < count)
        x[i] = bf(fma(fp(delta[i]), fp(gate[4096 + i % 2048]), fp(x[i])));
}

// Single-frame VAE. Split fused QKV and transpose V for the tiled score product.
kernel void an_split(global const ushort *src, global ushort *q, global ushort *k, global ushort *vt,
                     int rows, int stride, int dim) {
    int col = get_global_id(0), r = get_global_id(1);
    if (col >= dim)
        return;
    int pos = r * 3 * dim + col;
    q[r * dim + col] = r < rows ? src[pos] : 0;
    k[r * dim + col] = r < rows ? src[pos + dim] : 0;
    vt[col * stride + r] = r < rows ? src[pos + dim * 2] : 0;
}
// Qwen3 uses BF16 parameters with FP32 activations in the reference.
// Each lane accumulates eight rows of one output column.
SG16 kernel void an_text_linear(global const float *x, global const ushort *w, global float *out, int rows,
                                int cols, int width) {
    int col = get_global_id(0), lane = get_sub_group_local_id(), row = get_group_id(1) * 8;
    // FP32 GEMM on the reference device subdivides the inner dimension
    // for short sequences. Sum partial products before the residual add.
    int parts = 1;
    if (width >= 1024) {
        if (rows <= 32)
            parts = cols == 2048 ? 8 : 4;
        else if (rows <= 64)
            parts = cols == 1024 ? 8 : cols == 2048 ? 4 : 2;
        else if (rows <= 128)
            parts = cols == 1024 ? 4 : cols == 2048 ? 2 : 1;
    }
    float8 total = 0;
    for (int p = 0; p < parts; ++p) {
        float8 result = 0;
        for (int k = p * (width / parts); k < (p + 1) * (width / parts); k += 16) {
            float8 a;
#pragma unroll
            for (int i = 0; i < 8; i++)
                a[i] = x[min(row + i, rows - 1) * width + k + lane];
            ushort16 weights = vload16(0, w + col * width + k);
#pragma unroll
            for (int j = 0; j < 16; j++) {
                float8 src;
#pragma unroll
                for (int i = 0; i < 8; i++)
                    src[i] = sub_group_broadcast(a[i], j);
                result = fma(src, (float8)(fp(weights[j])), result);
            }
        }
        total += result;
    }
    for (int i = 0; i < 8 && row + i < rows; i++)
        out[(row + i) * cols + col] = total[i];
}

__attribute__((intel_reqd_sub_group_size(32))) kernel void
an_text_norm(global const float *x, global float *out, global const ushort *gain, global const float2 *rope,
             global ushort *context, int heads) {
    int row = get_group_id(0), t = get_local_id(0), width = heads > 1 ? 128 : 1024;
    int off = row * width;
    local float partial[8];
    float sum = 0;
    for (int k = t * 4; k < width; k += 1024)
        for (int j = 0; j < 4; j++) {
            float v = x[off + k + j];
            sum = fma(v, v, sum);
        }
    for (int d = 16; d; d >>= 1)
        sum += sub_group_shuffle_down(sum, d);
    if (!(t & 31))
        partial[t / 32] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 4; s; s >>= 1) {
        if (t < s)
            partial[t] += partial[t + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(partial[0] / width + 1.e-6f);
    if (heads > 1) {
        if (t < 64) {
            float a = x[off + t] * inv * fp(gain[t]), b = x[off + t + 64] * inv * fp(gain[t + 64]);
            float2 r = rope[(row / heads) * 64 + t];
            out[off + t] = fma(-b, r.y, a * r.x);
            out[off + t + 64] = fma(a, r.y, b * r.x);
        }
    } else {
        for (int j = t; j < 1024; j += 256) {
            float v = x[off + j] * inv * fp(gain[j]);
            if (heads)
                out[off + j] = v;
            else
                context[off + j] = bf(v);
        }
    }
}

SG16 __attribute__((reqd_work_group_size(16,1,1))) kernel void an_text_attention(global const float *q, global const float *k, global const float *v,
                                   global float *out) {
    int head = get_group_id(0), row = get_group_id(1), lane = get_sub_group_local_id();
    int offset = row * 2048 + head * 128, kv = (head / 2) * 128;
    int chunk = (get_num_groups(1) + 15) / 16;
    int begin = lane * chunk, end = min(begin + chunk, row + 1);
    // The tokenizer bounds both streams to 2048 tokens. Preserve FP32
    // accumulation order for QK, the causal softmax, and the value product.
    local float prob[2048];
    float mx = -INFINITY;
    for (int i = begin; i < end; i++) {
        float s = 0;
        for (int j = 0; j < 128; j++)
            s = fma(q[offset + j], k[i * 1024 + kv + j], s);
        prob[i] = s * 0.08838834764831845f;
        mx = fmax(mx, prob[i]);
    }
    mx = sub_group_reduce_max(mx);
    float sum = 0;
    for (int i = begin; i < end; i++) {
        prob[i] = exp(prob[i] - mx);
        sum += prob[i];
    }
    float inv = 1.f / sub_group_reduce_add(sum);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    float8 result = 0;
    for (int i = 0; i <= row; i++)
        result = fma(vload8(0, v + i * 1024 + kv + lane * 8), (float8)(prob[i] * inv), result);
    vstore8(result, 0, out + offset + lane * 8);
}

kernel void an_text_act(global float *x, global const float *y, global const ushort *embed, int op) {
    int i = get_global_id(0);
    if (op == 0)
        x[i] = fp(embed[i]);
    if (op == 1)
        x[i] = silu(x[i]) * y[i];
    if (op == 2)
        x[i] += y[i];
}

// The accumulator stays in FP32 through the complete reduction and bias.
// Split the contraction into contiguous slices, or interleave fixed-size
// chunks for the narrow time projection. A stream tail has at most one
// boundary per tile because each participating group covers at least K.
SG16 kernel void an_project(global const ushort *x, global const ushort *w, global const ushort *bias,
                            global ushort *out, int rows, int cols, int width, int parts, int stride,
                            int tail_tiles, int span) {
    int col = get_group_id(0) * 16, first = get_group_id(1) * 8, lane = get_sub_group_local_id();
    int chunk = stride ? stride : width / parts;
    int cut = width;
    if (span) {
        // Count 256 x 256 output tiles backwards from the last wave.
        int index = ((rows + 255) / 256 - 1 - first / 256) * (cols / 256) + (cols - 1 - col) / 256;
        if (index < tail_tiles)
            cut = clamp(width - (span - index * (width + 32) % span), 0, width);
    }
    float8 total = 0;
    for (int p = 0; p < parts; ++p) {
        float8 acc = 0;
        int start = span ? (p ? cut : 0) : p * chunk;
        int stop = span ? (p ? width : cut) : width;
        for (int s = start; s < stop; s += span ? width : chunk * parts) {
            int end = span ? stop : s + chunk;
            for (int k = s; k < end; k += 16) {
                ushort tile[8];
                uint weights[8];
                intel_sub_group_2d_block_read_16b_8r16x1c((global void *)x, 2 * width, rows, 2 * width,
                                                          (int2)(k, first), tile);
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)w, 2 * width, cols,
                                                                    2 * width, (int2)(k / 2, col), weights);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, tile)),
                                                               as_int8(vload8(0, weights)), acc);
            }
        }
        total += acc;
    }
    if (bias)
        total += fp(bias[col + lane]);
    for (int i = 0; i < 8 && first + i < rows; i++)
        out[(first + i) * cols + col + lane] = bf(total[i]);
}

// Packed MLP tail. Two independent 64 x 32 subgroups accumulate each
// output tile at the same stream boundary as the reference projection.
SG16 kernel void an_down_partial(global const ushort *x, global const ushort *w, global float *tmp, int rows,
                                 int span) {
    const int sg = get_sub_group_id();
    const int first = get_group_id(1) * 256 + (sg / 8) * 64;
    const int col = get_group_id(0) * 256 + (sg % 8) * 32;
    if (first >= rows)
        return;
    const int width = 8192, cols = 2048;
    const int idx = ((rows + 255) / 256 - 1 - first / 256) * 8 + (cols - 1 - col) / 256;
    const int cut = clamp(width - (span - idx * (width + 32) % span), 0, width);
    // Adjacent tiles have unequal K ranges. Alternate their assignment
    // to the two planes to distribute long segments across both waves.
    const int p = get_group_id(2) ^ ((idx * 2 / 3) % 2);
    const int begin = p ? cut : 0, stop = p ? width : cut;
    float8 acc[2][8] = {0};
    __attribute__((opencl_unroll_hint(1))) for (int k = begin; k < stop; k += 32) {
        if (sg % 8 == 0 && k + 64 < stop) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void *)x, 2 * width, rows, 2 * width,
                                                           (int2)(k + 64, first));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void *)x, 2 * width, rows, 2 * width,
                                                           (int2)(k + 64, first + 32));
        }
        if (sg < 8 && k + 64 < stop) {
            global const ushort *wp = w + col * width;
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void *)wp, 64, width, 64, (int2)(0, k + 64));
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void *)wp, 64, width, 64, (int2)(0, k + 80));
        }
        ushort tile[2][64];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            intel_sub_group_2d_block_read_16b_32r16x2c((global void *)x, width * 2, rows, width * 2,
                                                       (int2)(k, first + 32 * i), tile[i]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            global const uint *panel = (global const uint *)(w + col * width + k * 32);
            const int8 w0 = as_int8(intel_sub_group_block_read8(panel + j * 256));
            const int8 w1 = as_int8(intel_sub_group_block_read8(panel + j * 256 + 128));
#pragma unroll
            for (int i = 0; i < 8; i++) {
                short8 v = as_short8(vload8(j * 4 + i % 4, tile[i / 4]));
                acc[0][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(v, w0, acc[0][i]);
                acc[1][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(v, w1, acc[1][i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int d = 0; d < 2; d++) {
            // Scratch planes are padded to the final 64-row subgroup.
            const int pos = (p * ((rows + 63) / 64 * 64) + first + i * 8) * 2048 + col + 16 * d;
#pragma unroll
            for (int j = 0; j < 8; j++)
                tmp[pos + j * 2048 + get_sub_group_local_id()] = acc[d][i][j];
        }
}

// Merge once in FP32 before rounding to BF16.
SG16 kernel void an_down_merge(global const float *tmp, global ushort *y, int rows) {
    int i = get_global_id(0) * 4;
    float4 a = vload4(0, tmp + i);
    float4 b = vload4(0, tmp + i + ((rows + 63) / 64 * 64) * 2048);
    float4 s = a + b;
    vstore4((ushort4)(bf(s.x), bf(s.y), bf(s.z), bf(s.w)), 0, y + i);
}

// Transposed attention. Sixteen subgroups each own 16 keys and exchange
// probabilities through SLM. Each lane follows one query through the same
// 256-key softmax panels as the reference, including its 16 partial sums.
// Group SLM entries by the consuming subgroup's 16 queries. A single
// block read returns eight BF16 pairs per lane in the order DPAS needs.
// Each maximum panel has the same lane order as the final denominator.
inline __attribute__((always_inline)) void attention_panel(global const ushort* q, global const ushort* keys,
                                                           global const ushort* values, global ushort* out, int rows,
                                                           int count, int live, bool packed,
                                                           local uint maxima[4][16][16], local uint prob[16][4][128]) {
    const int head = get_group_id(0) + get_group_id(2) * get_num_groups(0);
    const int first = get_group_id(1) * 64;
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int col = head * 128, offset = 32 * (sg / 4);
    const int query = 16 * (sg % 4) + lane;
    const float factor = 0.08838834764831845f;

    float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, denom[4] = {0};
    float8 result[4] = {0};
    const bool padded_panel = !packed && live < 256 && count == 512;
    for (int base = 0; base < (padded_panel ? 256 : count); base += 256) {
        float mult = 1.f;
        const int row = base + sg * 16;
        float8 dot[4][2] = {0};
#pragma unroll
        for (int d = 0; d < 128; d += 16) {
            ushort tile[16];
            intel_sub_group_2d_block_read_16b_16r16x1c((global void *)keys, 4096, live, 4096,
                                                       (int2)(col + d, row), tile);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint8 weights;
                if (packed) {
                    const int panel = head * ((rows + 63) / 64) + first / 64;
                    weights = intel_sub_group_block_read8((global const uint *)q + (panel * 32 + d / 16 * 4 + i) * 128);
                } else {
                    uint tile_q[8];
                    intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
                        (global void *)q, 4096, rows, 4096, (int2)((col + d) / 2, first + i * 16), tile_q);
                    weights = vload8(0, tile_q);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    dot[i][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                        as_short8(vload8(j, tile)), as_int8(weights), dot[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row + 16 > count) {
#pragma unroll
                for (int r = 0; r < 16; r++)
                    if (row + r >= count)
                        dot[i][r / 8][r % 8] = -INFINITY;
            }
            float8 hi = fmax(dot[i][0], dot[i][1]);
            float4 mid = fmax(hi.lo, hi.hi);
            float2 lo = fmax(mid.lo, mid.hi);
            maxima[i][sg][lane] = as_uint(fmax(lo.x, lo.y));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float next = mx[i];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float8 vals = as_float8(intel_sub_group_block_read8(maxima[i][8 * j]));
                float4 hi = fmax(vals.hi, vals.lo);
                float2 lo = fmax(hi.hi, hi.lo);
                next = fmax(next, fmax(lo.x, lo.y));
            }
            float scale = native_exp2((factor * 1.442695f) * (mx[i] - next));
            mx[i] = next;
            if (i == sg % 4)
                mult = scale;
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float8 p = native_exp2((dot[i][j] - next) * factor * 1.442695f);
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    sum += p[k];
                uint4 pair = as_uint4(intel_convert_bfloat168_as_ushort8(p));
                intel_sub_group_block_write4(prob[sg][i] + j * 64, pair);
            }
            denom[i] = denom[i] * scale + sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float8 block[4] = {0};
        for (int t = 0; t < 16 && base + 16 * t < live; ++t) {
            uint8 p = intel_sub_group_block_read8(prob[t][sg % 4]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint8 value;
                if (packed) {
                    const int panel = head * ((live + 63) / 64) * 4 + base / 16 + t;
                    value = intel_sub_group_block_read8((global const uint *)values + (panel * 8 + offset / 16 + i) * 128);
                } else {
                    uint tile_v[8];
                    intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
                        (global void *)values, 4096, live, 4096, (int2)((col + offset) / 2 + i * 8, base + 16 * t), tile_v);
                    value = vload8(0, tile_v);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    block[2 * i + j] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(j ? value.hi : value.lo),
                                                                                as_int8(p), block[2 * i + j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            result[j] = result[j] * mult + block[j];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // The text context is padded to 512 keys. Zero keys still
        // contribute exp(0 - max) to the denominator. The first panel
        // already includes zero, so an all-padding panel cannot raise max.
        if (padded_panel) {
            float p = native_exp2((0.f - mx[i]) * factor * 1.442695f);
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                sum += p;
            denom[i] += sum;
        }
        maxima[i][sg][lane] = as_uint(denom[i]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Keep the 16 partial sums in their original order.
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float8 vals = as_float8(intel_sub_group_block_read8(maxima[sg % 4][8 * j]));
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sum += vals[i];
    }
    if (first + query < rows)
#pragma unroll
        for (int i = 0; i < 32; ++i)
            out[(first + query) * 2048 + col + offset + i] = bf(result[i / 8][i % 8] * native_recip(sum));
}

// The transformer pads every caption to 512 keys. For at most 128 live
// keys, one subgroup holds all scores for 16 queries. Each lane owns one
// query and can normalize it without workgroup barriers or shared memory.
static inline __attribute__((always_inline)) void short_cross(global const ushort* q, global const ushort* keys,
                                                              global const ushort* values, global ushort* out, int rows,
                                                              int live, int tiles) {
    const int first = get_group_id(0) * 64 + get_sub_group_id() * 16;
    const int col = get_group_id(1) * 128, lane = get_sub_group_local_id();
    const float factor = .08838834764831845f;
    if (first >= rows)
        return;
    float8 dot[8][2] = {0};
#pragma unroll 2
    for (int d = 0; d < 128; d += 16) {
        uint src[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)q, 4096, rows, 4096,
                                                            (int2)((col + d) / 2, first), src);
#pragma unroll
        for (int i = 0; i < tiles; i++) {
            ushort k[16];
            intel_sub_group_2d_block_read_16b_16r16x1c((global void*)keys, 4096, live, 4096, (int2)(col + d, i * 16),
                                                       k);
#pragma unroll
            for (int j = 0; j < 2; j++)
                dot[i][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(j, k)), as_int8(vload8(0, src)),
                                                                     dot[i][j]);
        }
    }
    // Zero-filled keys always participate in the first panel's maximum.
    float8 max8 = 0;
#pragma unroll
    for (int i = 0; i < tiles; i++)
        max8 = fmax(max8, fmax(dot[i][0], dot[i][1]));
    float4 max4 = fmax(max8.lo, max8.hi);
    float2 max2 = fmax(max4.lo, max4.hi);
    float maximum = fmax(max2.x, max2.y);
    // Match the reference addition order: sum 16 logits, add the same
    // stripe of the all-zero second panel, then reduce the 16 stripes.
    float z = native_exp2((0.f - maximum) * factor * 1.442695f), zero = 0;
#pragma unroll
    for (int j = 0; j < 16; j++)
        zero += z;
    float denom = 0;
    uint8 prob[8];
#pragma unroll
    for (int i = 0; i < tiles; i++) {
        float sum = 0;
        uint4 tmp[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float8 p = native_exp2((dot[i][j] - maximum) * factor * 1.442695f);
#pragma unroll
            for (int k = 0; k < 8; k++)
                sum += p[k];
            tmp[j] = as_uint4(intel_convert_bfloat168_as_ushort8(p));
        }
        prob[i] = (uint8)(tmp[0], tmp[1]);
        denom += sum + zero;
    }
#pragma unroll
    for (int i = tiles; i < 16; i++)
        denom += zero + zero;
#pragma unroll 4
    for (int d = 0; d < 128; d += 16) {
        float8 result[2] = {0};
#pragma unroll
        for (int t = 0; t < tiles; t++) {
            uint tile[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)values, 4096, live, 4096,
                                                                (int2)((col + d) / 2, t * 16), tile);
#pragma unroll
            for (int j = 0; j < 2; j++)
                result[j] =
                    intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload4(j, tile)), as_int8(prob[t]), result[j]);
        }
        if (first + lane < rows) {
            ushort16 o;
#pragma unroll
            for (int i = 0; i < 16; i++)
                o[i] = bf(result[i / 8][i % 8] * native_recip(denom));
            vstore16(o, 0, out + (first + lane) * 2048 + col + d);
        }
    }
}

SG16 kernel void an_cross_64(global const ushort* q, global const ushort* k, global const ushort* v, global ushort* out,
                             int rows, int live) {
    short_cross(q, k, v, out, rows, live, 4);
}

SG16 kernel void an_cross_128(global const ushort* q, global const ushort* k, global const ushort* v,
                              global ushort* out, int rows, int live) {
    short_cross(q, k, v, out, rows, live, 8);
}

SG16 kernel void an_panel(global const ushort *q, global const ushort *keys, global const ushort *values,
                          global ushort *out, int rows, int count, int live) {
    local uint maxima[4][16][16];
    local uint prob[16][4][128];
    attention_panel(q, keys, values, out, rows, count, live, false, maxima, prob);
}

SG16 kernel void an_flash(global const ushort *q, global const ushort *keys, global const ushort *values,
                          global ushort *out, int rows, int count, int live) {
    local uint maxima[4][16][16];
    local uint prob[16][4][128];
    attention_panel(q, keys, values, out, rows, count, live, true, maxima, prob);
}

kernel void an_gelu(global ushort4 *data, global const ushort *lut) {
    const int i = get_global_id(0);
    ushort4 v = data[i];
    data[i] = (ushort4)(lut[v.x], lut[v.y], lut[v.z], lut[v.w]);
}

// Speed uses two consecutive BF16 block residuals from this image only.
kernel void an_delta(global const ushort *x, global const ushort *start, global ushort *delta) {
    const int i = get_global_id(0);
    delta[i] = bf(fp(x[i]) - fp(start[i]));
}

kernel void an_predict(global ushort *x, global const ushort *older, global const ushort *latest) {
    const int i = get_global_id(0);
    const float last = fp(latest[i]);
    x[i] = bf(fp(x[i]) + fma(0.4f, last - fp(older[i]), last));
}

// Lossless BF16 layout shared by the projection kernels. Each 32-column
// panel contains contiguous pairs of 16 x 16 transposed DPAS operands.
SG16 kernel void an_pack(global const ushort *src, global uint *dst, int cols, int width) {
    const int col = get_group_id(1) * 16;
    const int k = get_group_id(0) * 256 + get_sub_group_id() * 16;
    uint tile[8];
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)src, width * 2, cols, width * 2,
                                                        (int2)(k / 2, col), tile);
    const int offset = (col & ~31) * width + k * 32 + (col & 16) * 16;
    intel_sub_group_block_write8(dst + offset / 2, vload8(0, tile));
}

// Each lane owns one token and all 128 channels of one image head.
// Transposing the product lets a lane normalize the whole head and write
// directly into the layout consumed by an_flash. The two projections use
// row-major weights and preserve the original order of DPAS products.
static inline __attribute__((always_inline)) void project_head(
    global const ushort* input, global const ushort* weights, global ushort* out, global const ushort* gain,
    global const float2* rope, int rows, int part, global const float* sx, global const float* sw, bool int8_path) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int head = get_group_id(0) * 2 + sg % 2;
    const int group = get_group_id(1) * 16 + sg / 2;
    const int first = group * 16;
    const int tiles = (rows + 63) / 64;
    // Q and V are zero-padded to 64 rows. K has exactly rows entries.
    if (group >= tiles * 4 || (part == 1 && first >= rows))
        return;
    const int pitch = int8_path ? 2048 : 4096;
    float8 dot[16] = {0};
    int8 codes[16] = {0};
    for (int k = 0; k < pitch; k += 64) {
        if (sg < 2 && k + 128 < pitch) {
#pragma unroll
            for (int p = 0; p < 4; ++p)
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)weights, pitch, 2048, pitch,
                                                               (int2)(k / 2 + 64, head * 128 + p * 32));
        }
        uint x0[8], x1[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)input, pitch, rows, pitch,
                                                            (int2)(k / 4, first), x0);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)input, pitch, rows, pitch,
                                                            (int2)(k / 4 + 8, first), x1);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            ushort w[64];
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)weights, pitch, 2048, pitch,
                                                       (int2)(k / 2, head * 128 + p * 32), w);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = p * 4 + j;
                short8 lo = as_short8(vload8(j, w)), hi = as_short8(vload8(j + 4, w));
                if (int8_path) {
                    codes[i] = intel_sub_group_i8_i8_matrix_mad_k32(lo, as_int8(vload8(0, x0)), codes[i]);
                    codes[i] = intel_sub_group_i8_i8_matrix_mad_k32(hi, as_int8(vload8(0, x1)), codes[i]);
                } else {
                    dot[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(lo, as_int8(vload8(0, x0)), dot[i]);
                    dot[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(hi, as_int8(vload8(0, x1)), dot[i]);
                }
            }
        }
    }
    const int row = min(rows - 1, first + lane);
    const int panel = (head * tiles + group / 4) * 32;
    ushort8 data[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float8 value = int8_path ? convert_float8(codes[i]) * sx[row] * vload8(head * 16 + i, sw) : dot[i];
        data[i] = intel_convert_bfloat168_as_ushort8(value);
    }
    if (part == 2) {
#pragma unroll
        for (int d = 0; d < 8; ++d)
            intel_sub_group_block_write8((global uint*)out + (panel + (group % 4) * 8 + d) * 128,
                                         as_uint8((ushort16)(data[d * 2], data[d * 2 + 1])));
        return;
    }

    // Reproduce an_heads exactly, including its 32-way reduction tree,
    // the BF16 boundary before RMSNorm and the second rounding before RoPE.
    float sum[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        float s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = fp(data[i / 2][(i % 2) * 4 + j]);
            s = fma(v, v, s);
        }
        sum[i] = s;
    }
#pragma unroll
    for (int stride = 16; stride; stride /= 2) {
#pragma unroll
        for (int j = 0; j < stride; ++j)
            sum[j] += sum[j + stride];
    }
    const float inv = rsqrt(sum[0] / 128.f + 1.e-6f);
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        ushort16 top, bottom;
        ushort16 x = vload16(d, gain), y = vload16(d + 4, gain);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float2 r = rope[row * 64 + d * 16 + j];
            float a = rnd(fp(data[2 * d + j / 8][j % 8]) * inv * fp(x[j]));
            float b = rnd(fp(data[2 * d + 8 + j / 8][j % 8]) * inv * fp(y[j]));
            top[j] = bf(fma(-b, r.y, a * r.x));
            bottom[j] = bf(fma(a, r.y, b * r.x));
        }
        if (part == 0) {
            if (first + lane >= rows) {
                top = 0;
                bottom = 0;
            }
            global uint* dest = (global uint*)out + (panel + d * 4 + group % 4) * 128;
            intel_sub_group_block_write8(dest, as_uint8(top));
            intel_sub_group_block_write8(dest + 16 * 128, as_uint8(bottom));
        } else if (first + lane < rows) {
            vstore16(top, d, out + row * 2048 + head * 128);
            vstore16(bottom, d + 4, out + row * 2048 + head * 128);
        }
    }
}

SG16 kernel void an_project_head(global const ushort* x, global const ushort* weight, global ushort* out,
                                 global const ushort* gain, global const float2* rope, int rows, int part) {
    project_head(x, weight, out, gain, rope, rows, part, 0, 0, false);
}

SG16 kernel void an_project_head_i8(global const ushort* x, global const ushort* weight, global ushort* out,
                                    global const ushort* gain, global const float2* rope, int rows, int part,
                                    global const float* sx, global const float* sw) {
    project_head(x, weight, out, gain, rope, rows, part, sx, sw, true);
}

// Prepare a 64-query panel in 16-query DPAS chunks. Values use the same
// transposing load but are traversed in key order. Block reads zero-fill
// the last tile when a side is not a multiple of 64 tokens.
SG16 kernel void an_qv_pack(global const ushort *q, global const ushort *v,
                            global uint *qp, global uint *vp, int rows) {
    const int head = get_group_id(0), block = get_group_id(1), sg = get_sub_group_id();
    const int r = block * 64 + (sg / 8) * 16, d = sg % 8;
    const int i = head * get_num_groups(1) + block;
    uint tile[8];
    const int2 pos = (int2)(head * 64 + d * 8, r);
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)q, 4096, rows, 4096, pos, tile);
    intel_sub_group_block_write8(qp + (i * 32 + d * 4 + sg / 8) * 128, vload8(0, tile));
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)v, 4096, rows, 4096, pos, tile);
    intel_sub_group_block_write8(vp + (i * 32 + sg) * 128, vload8(0, tile));
}

// One subgroup per 96- or 192-channel pixel. Match the two original
// reductions: first 16 channels, then 16 partial sums with zero padding.
SG16 kernel void an_pixel_norm(global const ushort* x, global ushort* out, global const ushort* gain, int width,
                               int mode) {
    const int lane = get_sub_group_local_id();
    const int offset = (get_global_id(0) / 16) * width + lane;
    float partial = 0;
#pragma unroll
    for (int j = 0; j < 12; j++) {
        if (j * 16 >= width)
            break;
        float v = fp(x[offset + j * 16]);
        float sum = sub_group_reduce_add(v * v);
        if (lane == j)
            partial = sum;
    }
    const float inv = 1.f / fmax(rnd(sqrt(sub_group_reduce_add(partial))), 1.e-12f);
#pragma unroll
    for (int j = 0; j < 12; j++) {
        if (j * 16 >= width)
            break;
        float v = rnd(rnd(rnd(fp(x[offset + j * 16]) * inv) * sqrt((float)width)) * fp(gain[lane + j * 16]));
        out[offset + j * 16] = bf(mode == 3 ? silu(v) : v);
    }
}

__attribute__((intel_reqd_sub_group_size(32))) __attribute__((reqd_work_group_size(128,1,1))) kernel void
an_resnorm(global ushort* x, global ushort* out, global const ushort* gain, int width, global const ushort* gate) {
    const int row = get_group_id(0), tid = get_local_id(0);
    local float3 partial[4];
    float3 moment = (float3)(0.0f);
    // Preserve the reference Welford update order even after adding the residual.
    ushort4 data[4];
#pragma unroll 1
    for (int r = 0; r < width / 512; ++r) {
        const int i = tid * 4 + r * 512;
        ushort4 values = vload4(0, x + row * width + i);
        const ushort4 delta = vload4(0, out + row * width + i);
        const ushort4 g = vload4(0, gate + 2 * width + i);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            values[j] = bf(fma(fp(delta[j]), fp(g[j]), fp(values[j])));
        vstore4(values, 0, x + row * width + i);
        data[r] = values;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            moment = moments_add(moment, fp(values[k]));
    }
    reduce_moments(moment, partial);
    const float mean = partial[0].x;
    const float scale = rsqrt(partial[0].y / (float)width + 1e-6f);
#pragma unroll
    for (int r = 0; r < width / 512; ++r) {
        const int i = tid * 4 + r * 512;
        ushort4 result;
        const ushort4 mul = vload4(0, gain + width + i), add = vload4(0, gain + i);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = (fp(data[r][j]) - mean) * scale;
            result[j] = bf(rnd(rnd(v) * rnd(1.f + fp(mul[j]))) + fp(add[j]));
        }
        vstore4(result, 0, out + row * width + i);
    }
}
