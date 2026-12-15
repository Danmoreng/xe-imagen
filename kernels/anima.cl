// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// BF16 transformer operations for the Anima image model and text towers.
#pragma OPENCL FP_CONTRACT OFF
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))
inline float fp(ushort b) { return as_float(((uint)b) << 16); }
inline ushort bf(float f) {
    const uint u = as_uint(f);
    return (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float rnd(float f) { return fp(bf(f)); }
inline float silu(float v) { return v / (1.f + exp(-v)); }

// The decoder retains its own BF16 rounding and vector length.
SG16 kernel void an_vae_norm(global const ushort *x, global ushort *out, global const ushort *gain, int width,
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

__attribute__((intel_reqd_sub_group_size(32))) kernel void an_rms(global const ushort *x, global ushort *out,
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
    const float inverse = native_recip(count);
    const float na = b.z * inverse, nb = a.z * inverse;
    const float delta = a.x - b.x;
    return (float3)(fma(na, b.x, nb * a.x), fma(delta * delta * b.z, nb, b.y + a.y), count);
}

__attribute__((intel_reqd_sub_group_size(32))) kernel void
an_layer(global const ushort *x, global ushort *out, global const ushort *gain, int width) {
    const int row = get_group_id(0), tid = get_local_id(0);
    const int lane = get_sub_group_local_id(), subgroup = get_sub_group_id();
    local float3 partial[4];
    float3 moment = (float3)(0.0f);
    for (int i = tid * 4; i < width; i += 128 * 4) {
        const ushort4 values = vload4(0, x + row * width + i);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            moment = moments_add(moment, fp(values[k]));
    }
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
SG16 kernel void an_attention(global const ushort *q, global const ushort *keys, global const ushort *values,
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

SG16 kernel void an_text_attention(global const float *q, global const float *k, global const float *v,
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
