// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "common_bf16.clh"

#include "attention_tiles.clh"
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
