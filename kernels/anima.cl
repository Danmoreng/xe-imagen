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
inline float silu(float v) { return v/(1.f+exp(-v)); }

// Each row is owned by one workgroup. RMS for text, adaptive LayerNorm
// for the image transformer and unit-length normalization for the VAE.
SG16 kernel void an_norm(global const ushort* x, global ushort* out,
                         global const ushort* gain, int width, int mode) {
    int t=get_local_id(0), off=get_group_id(0)*width;
    local float2 sums[16];
    float sum=0, sq=0;
    for (int j=t;j<width;j+=256) {
        float v=fp(x[off+j]);
        sum+=v;
        sq=fma(v,v,sq);
    }
    sum=sub_group_reduce_add(sum);
    sq=sub_group_reduce_add(sq);
    if (!(t&15)) sums[t/16]=(float2)(sum,sq);
    barrier(CLK_LOCAL_MEM_FENCE);
    float2 pair=sums[t&15];
    float mean=mode==1 ? sub_group_reduce_add(pair.x)/width : 0;
    float ss=sub_group_reduce_add(pair.y);
    float inv=rsqrt(fmax(ss/width-mean*mean,0.f)+1.e-6f);
    if (mode>=2) inv=1.f/fmax(rnd(sqrt(ss)),1.e-12f);
    for (int j=t;j<width;j+=256) {
        float v=fp(x[off+j]);
        if (mode==1)
            v=rnd(rnd((v-mean)*inv)*rnd(1.f+fp(gain[width+j])))+fp(gain[j]);
        else if (mode>=2) {
            v=rnd(rnd(rnd(v*inv)*sqrt((float)width))*fp(gain[j]));
            if (mode==3) v=silu(v);
        } else v=v*inv*fp(gain[j]);
        out[off+j]=bf(v);
    }
}

// One subgroup per head. Half-split rotary pairs for Qwen, the LLM
// adapter and Cosmos. Cross attention in the image model has no RoPE.
SG16 kernel void an_heads(global ushort* x, global const ushort* gain, global const float2* rope,
                          int dim, int heads, int mode) {
    int i=get_group_id(0), lane=get_sub_group_local_id(), off=i*dim;
    float sum=0;
    for(int k=lane;k<dim;k+=16) {
        float v=fp(x[off+k]);
        sum=fma(v,v,sum);
    }
    float inv=rsqrt(sub_group_reduce_add(sum)/dim+1.e-6f);
    for(int j=lane;j<dim/2;j+=16) {
        float a=fp(x[off+j])*inv*fp(gain[j]);
        float b=fp(x[off+j+dim/2])*inv*fp(gain[j+dim/2]);
        float2 r=mode ? rope[(i/heads)*(dim/2)+j] : (float2)(1,0);
        // ComfyUI feeds the BF16 RMSNorm result into RoPE. The adapter
        // also rounds its sine, cosine and both products to BF16.
        if(mode) { a=rnd(a); b=rnd(b); }
        if(mode==2) {
            r=(float2)(rnd(r.x),rnd(r.y));
            x[off+j]=bf(rnd(a*r.x)-rnd(b*r.y));
            x[off+j+dim/2]=bf(rnd(b*r.x)+rnd(a*r.y));
        } else {
            x[off+j]=bf(a*r.x-b*r.y);
            x[off+j+dim/2]=bf(b*r.x+a*r.y);
        }
    }
}

// Generalize the existing text XMX attention to variable head widths,
// grouped causal queries and unequal query/context lengths.
SG16 kernel void an_attention(global const ushort* q, global const ushort* keys,
    global const ushort* values, global ushort* out, int rows, int count, int dim, int causal) {
    const int head=get_group_id(0), first=get_group_id(1)*8, lane=get_sub_group_local_id();
    const int pitch=16*dim, kv=causal ? pitch/2 : pitch, kh=causal ? head/2 : head;
    const int end=causal ? min(count,first+8) : count;
    short8 query[8];
    float8 result[8]={0};
    #pragma unroll
    for(int d=0;d<8;d+=2) {
        ushort tile[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)q,2*pitch,rows,2*pitch,
                                                  (int2)(head*dim+d*16,first),tile);
        query[d]=as_short8(vload8(0,tile));
        query[d+1]=as_short8(vload8(1,tile));
    }
    float8 mx=(float8)(-INFINITY), denom=0;
    for(int t=0;t<end;t+=16) {
        float8 dot=0;
        #pragma unroll
        for(int d=0;d<8;d++) {
            if(d*16>=dim) break;
            uint w[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)keys,
                2*kv,count,2*kv,(int2)(kh*(dim/2)+d*8,t),w);
            dot=intel_sub_group_bf16_bf16_matrix_mad_k16(query[d],as_int8(vload8(0,w)),dot);
        }
        float8 next;
        #pragma unroll
        for(int r=0;r<8;++r) {
            dot[r]=(t+lane<count && (!causal || t+lane<=first+r)) ? dot[r]*rsqrt((float)dim) : -INFINITY;
            next[r]=fmax(mx[r],sub_group_reduce_max(dot[r]));
        }
        float8 scale=exp(mx-next), p=exp(dot-next);
        mx=next;
        denom=fma(denom,scale,p);
        short8 prob=as_short8(intel_convert_bfloat168_as_ushort8(p));
        #pragma unroll
        for(int d=0;d<8;d+=2) {
            if(d*16>=dim) break;
            uint val[16];
            intel_sub_group_2d_block_read_transform_16b_16r16x2c((global void*)values,
                2*kv,count,2*kv,(int2)(kh*dim+d*16,t),val);
            #pragma unroll
            for(int j=0;j<2;j++)
                result[d+j]=intel_sub_group_bf16_bf16_matrix_mad_k16(
                    prob,as_int8(vload8(j,val)),result[d+j]*scale);
        }
    }
    #pragma unroll
    for(int r=0;r<8;r++) {
        const float sum=sub_group_reduce_add(denom[r]);
        if(first+r>=rows) return;
        #pragma unroll
        for(int d=0;d<8;d++)
            if(d*16<dim) out[(first+r)*pitch+head*dim+d*16+lane]=bf(result[d][r]/sum);
    }
}

kernel void an_act(global ushort* x, global const ushort* y, int count, int op) {
    const int i=get_global_id(0);
    if(i>=count) return;
    float v=fp(x[i]);
    if(op==0) v=silu(v);
    if(op==1) v=rnd(silu(v))*fp(y[i]);
    if(op==2) v=0.5f*v*(1.f+erf(v*0.7071067811865475f));
    if(op==3) v+=fp(y[i]);
    if(op==4) v*=fp(y[i/1024]);
    x[i]=bf(v);
}

kernel void an_skip(global ushort* x, global const ushort* delta, global const ushort* gate, int count) {
    int i=get_global_id(0);
    if(i<count) x[i]=bf(fma(fp(delta[i]),fp(gate[4096+i%2048]),fp(x[i])));
}

// Single-frame VAE. Split fused QKV and transpose V for the tiled score product.
kernel void an_split(global const ushort* src, global ushort* q, global ushort* k,
                     global ushort* vt, int rows, int stride, int dim) {
    int col=get_global_id(0), r=get_global_id(1);
    if(col>=dim) return;
    int pos=r*3*dim+col;
    q[r*dim+col]=r<rows ? src[pos] : 0;
    k[r*dim+col]=r<rows ? src[pos+dim] : 0;
    vt[col*stride+r]=r<rows ? src[pos+dim*2] : 0;
}
