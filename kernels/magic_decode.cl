// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "common_bf16.clh"

#define ENC_WIDTH 4096
#define ENC_KV 1024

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
