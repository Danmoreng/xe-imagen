// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "common_bf16.clh"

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
