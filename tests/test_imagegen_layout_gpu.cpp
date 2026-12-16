// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
// Checkpoint-free differential checks for the image engine's Xe2 kernels.
#include "imagegen/device.hpp"
#include "imagegen/encoder_layout.hpp"
#include "imagegen/projection.hpp"
#include "host_util.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <random>

namespace {
using namespace xe2;
using namespace xe2::imagegen;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// A bijective table exposes any change to the BF16 bits used as the
// activation index, independently of saturation in the real GELU table.
template<class Dispatch>
void check_activation(IdeogramDevice& gpu, uint16_t* out, size_t count, Dispatch dispatch) {
    auto& rt = gpu.l0_;
    std::vector<uint16_t> table(65536), plain(count), fused(count);
    for (size_t i = 0; i < table.size(); ++i)
        table[i] = uint16_t(i ^ 0x5a5a);
    L0Runtime::DmaUnwindGuard drain(rt);
    auto* lut = static_cast<uint16_t*>(rt.alloc_device(table.size() * 2));
    rt.h2d(lut, table.data(), table.size() * 2);
    dispatch(out, nullptr);
    rt.d2h(plain.data(), out, count * 2);
    dispatch(out, lut);
    rt.d2h(fused.data(), out, count * 2);
    rt.sync();
    for (size_t i = 0; i < count; ++i)
        require(fused[i] == table[plain[i]], "Fused activation changed BF16 projection rounding");
}

// The direct kernels transpose the product and fuse RMSNorm, RoPE and
// panel stores. Compare every BF16 word, including Q/V tail padding.
void anima_project_heads(IdeogramDevice& gpu, const std::string& dir) {
    if (!gpu.packed_gemm) return;
    auto& rt = gpu.l0_;
    auto module = rt.load_module(dir,"anima");
    auto prefill = rt.get_kernel(rt.load_module(dir,"qwen4_i8_tiers"),"qwen4_i8_row_w8a8_prefill");
    constexpr int width=2048, max_rows=1088;
    std::vector<uint16_t> weights(width*width), input(max_rows*width), gains(256);
    std::vector<float> scales(max_rows+width);
    std::mt19937 rng(173);
    for (auto vec : {&weights,&input,&gains})
        for (auto& f : *vec) f=f32_to_bf16_rn(float(int(rng()%2049)-1024)/2048.f);
    for (auto& f : scales) f=float(1+rng()%1000)*1.e-6f;
    // Reuse the device's existing test buffers for both reference layouts.
    auto* raw=gpu.a;
    auto* packed=gpu.h;
    auto* x=raw+weights.size();
    auto* gain=x+input.size();
    auto* sx=reinterpret_cast<float*>(gain+gains.size());
    auto* sw=sx+max_rows;
    auto* rope=reinterpret_cast<float*>(packed+weights.size());
    L0Runtime::DmaUnwindGuard drain(rt);
    rt.h2d(raw,weights.data(),weights.size()*2);
    rt.h2d(x,input.data(),input.size()*2);
    rt.h2d(gain,gains.data(),gains.size()*2);
    rt.h2d(sx,scales.data(),scales.size()*4);
    rt.launch(rt.get_kernel(module,"an_positions"),max_rows,1,1,64,1,1,rope,32,10000.f);
    for (bool quantized : {false,true}) {
        if (quantized)
            rt.launch(gpu.kernel("id46_qkv_pack16"),8,128,1,128,1,1,raw,packed,width);
        else
            rt.launch(rt.get_kernel(module,"an_pack"),8,128,1,256,1,1,raw,packed,width,width);
        for (int n : {257,1024,1063}) {
            const int tiles=(n+63)/64, span=tiles*64*width;
            auto* q=gpu.qkv;
            auto* v=q+span;
            auto* ref=v+span;
            auto* actual=ref+3*span;
            std::vector<uint16_t> expected(3*span), got(3*span);
            for (auto* dest : {q,ref+span,v}) {
                if (quantized)
                    rt.launch(prefill,8,(n+127)/128,1,256,1,1,x,sx,packed,sw,dest,n,width,width);
                else
                    rt.launch(gpu.packed_gemm,4,(n+127)/128,1,512,1,1,x,packed,dest,n,width,width);
            }
            auto norm=rt.get_kernel(module,"an_heads");
            rt.launch(norm,n*16,1,1,32,1,1,q,gain,rope,128,16,1);
            rt.launch(norm,n*16,1,1,32,1,1,ref+span,gain+128,rope,128,16,1);
            rt.launch(rt.get_kernel(module,"an_qv_pack"),16,tiles,1,512,1,1,q,v,ref,ref+2*span,n);
            for (int part=0;part<3;part++) {
                auto* g=part==2 ? nullptr : gain+128*part;
                auto* dest=actual+span*part;
                if (quantized)
                    rt.launch(rt.get_kernel(module,"an_project_head_i8"),8,(n+255)/256,1,512,1,1,
                              x,raw,dest,g,rope,n,part,sx,sw);
                else
                    rt.launch(rt.get_kernel(module,"an_project_head"),8,(n+255)/256,1,512,1,1,
                              x,raw,dest,g,rope,n,part);
            }
            for (int part=0;part<3;part++) {
                const int start=part*span, count=part==1 ? n*width : span;
                rt.d2h(expected.data()+start,ref+start,count*2);
                rt.d2h(got.data()+start,actual+start,count*2);
            }
            rt.sync();
            require(expected==got,"Direct Anima Q/K/V projection changed BF16 output");
        }
    }
}

// Exercise uneven tails, grouped causal text heads, adapter cross attention
// and image attention against FP32 logits from the same BF16 inputs.
void anima_attention(IdeogramDevice& gpu, const std::string& dir) {
    auto& rt = gpu.l0_;
    auto module = rt.load_module(dir,"anima");
    auto kernel = rt.get_kernel(module,"an_attention");
    // Compare the wide down projection with the original split-K path,
    // including the last partial row tile and a nontrivial stream boundary.
    for (int rows : {37, 1408}) {
        constexpr int cols=2048, width=8192, tail=48, span=12352;
        std::vector<uint16_t> x(rows*width), w(cols*width), ref(rows*cols), actual(rows*cols);
        std::mt19937 gen(205);
        for (auto vec : {&x,&w})
            for (auto& f : *vec) f = f32_to_bf16_rn(float(int(gen()%8193)-4096)/8192.f);
        L0Runtime::DmaUnwindGuard drain(rt);
        auto* weights=static_cast<uint16_t*>(rt.alloc_device(w.size()*2));
        rt.h2d(gpu.a,x.data(),x.size()*2);
        rt.h2d(weights,w.data(),w.size()*2);
        rt.launch(rt.get_kernel(module,"an_project"),cols/16,(rows+7)/8,1,16,1,1,
                  gpu.a,weights,static_cast<uint16_t*>(nullptr),gpu.h,rows,cols,width,2,0,tail,span);
        rt.d2h(ref.data(),gpu.h,ref.size()*2);
        rt.launch(rt.get_kernel(module,"an_pack"),width/256,cols/16,1,256,1,1,weights,gpu.qkv,cols,width);
        if (gpu.packed_gemm) {
            check_activation(gpu, gpu.h, rows * cols, [&](uint16_t* out, const uint16_t* lut) {
                if (lut)
                    rt.launch(gpu.kernel("id46_packed_gelu"), cols/512, (rows+127)/128, 1, 512, 1, 1,
                              gpu.a, gpu.qkv, out, rows, cols, width, lut);
                else
                    rt.launch(gpu.packed_gemm, cols/512, (rows+127)/128, 1, 512, 1, 1,
                              gpu.a, gpu.qkv, out, rows, cols, width);
            });
        }
        // Packing freed the source buffer. Use it for both FP32 planes.
        require(size_t((rows+63)/64*64)*cols*8<=w.size()*2,"Split projection scratch");
        rt.launch(rt.get_kernel(module,"an_down_partial"),8,(rows+255)/256,2,512,1,1,
                  gpu.a,gpu.qkv,weights,rows,span);
        rt.launch(rt.get_kernel(module,"an_down_merge"),2*rows,1,1,256,1,1,weights,gpu.h,rows);
        rt.d2h(actual.data(),gpu.h,actual.size()*2);
        rt.sync();
        require(ref==actual,"Anima wide projection differs from split-K");
    }
    // Qwen activations stay in FP32 across projections. The two
    // nearly equal inputs would cancel completely if rounded to BF16.
    {
        constexpr int n=9, k=32, cols=16;
        std::vector<float> x(n*k), y(n*cols);
        std::vector<uint16_t> w(cols*k);
        for (int i=0;i<n;++i) {
            x[i*k]=1.f+float(i+1)/8192.f;
            x[i*k+1]=-1.f;
        }
        for (int j=0;j<cols;++j)
            w[j*k]=w[j*k+1]=f32_to_bf16_rn(float(j+1));
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(gpu.a,x.data(),x.size()*4);
        rt.h2d(gpu.qkv,w.data(),w.size()*2);
        rt.launch(rt.get_kernel(module,"an_text_linear"),1,2,1,16,1,1,gpu.a,gpu.qkv,gpu.h,n,cols,k);
        rt.d2h(y.data(),gpu.h,y.size()*4);
        rt.sync();
        for (int i=0;i<n;++i) for (int j=0;j<cols;++j)
            require(y[i*cols+j]==float((i+1)*(j+1))/8192.f,"Lost FP32 Qwen residual");
    }
    // The small projections sum independent FP32 slices before casting.
    // The first product in the second slice would erase the low bits of
    // the first slice if the whole dot product used a single accumulator.
    {
        constexpr int k=64, cols=16, n=5;
        std::vector<uint16_t> x(n*k), w(cols*k), y(n*cols);
        for(int i=0;i<n;++i) {
            x[i*k]=f32_to_bf16_rn(float(i+1));
            x[i*k+32]=f32_to_bf16_rn(0x1p35f);
            x[i*k+48]=f32_to_bf16_rn(-0x1p35f);
        }
        for(int j=0;j<cols;++j)
            w[j*k]=w[j*k+32]=w[j*k+48]=f32_to_bf16_rn(1.f);
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(gpu.a,x.data(),x.size()*2);
        rt.h2d(gpu.qkv,w.data(),w.size()*2);
        rt.launch(rt.get_kernel(module,"an_project"),1,1,1,16,1,1,
                  gpu.a,gpu.qkv,static_cast<uint16_t*>(nullptr),gpu.h,n,cols,k,2,0,0,0);
        rt.d2h(y.data(),gpu.h,y.size()*2);
        rt.sync();
        for(int i=0;i<n;++i) for(int j=0;j<cols;++j)
            require(y[i*cols+j]==x[i*k],"Anima split reduction order changed");
    }
    // A sub-ulp term must survive until the adapter bias cancels the leading one.
    {
        constexpr int n=9, k=32, cols=16;
        std::vector<uint16_t> x(n*k), w(cols*k), bias(cols,f32_to_bf16_rn(-1.f)), y(n*cols);
        for (int i=0;i<n;++i) {
            x[i*k]=f32_to_bf16_rn(1.f);
            x[i*k+1]=f32_to_bf16_rn(float(i+1)/4096.f);
        }
        for (int j=0;j<cols;++j)
            w[j*k]=w[j*k+1]=f32_to_bf16_rn(1.f);
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(gpu.a,x.data(),x.size()*2);
        rt.h2d(gpu.qkv,w.data(),w.size()*2);
        rt.h2d(gpu.qkv+w.size(),bias.data(),bias.size()*2);
        rt.launch(rt.get_kernel(module,"an_project"),1,2,1,16,1,1,
                  gpu.a,gpu.qkv,gpu.qkv+w.size(),gpu.h,n,cols,k,1,0,0,0);
        rt.d2h(y.data(),gpu.h,y.size()*2);
        rt.sync();
        for (int i=0;i<n;++i) for (int j=0;j<cols;++j)
            require(y[i*cols+j]==x[i*k+1],"Adapter GEMM rounded before bias");
    }
    {
        constexpr int n=11;
        std::vector<float> q(n*2048),k(n*1024),v(n*1024),out(q.size());
        for (int i=0;i<n;++i) for (int h=0;h<8;++h)
            std::fill_n(v.data()+1024*i+128*h,128,float(2*i+32*h));
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(gpu.a,q.data(),q.size()*4);
        rt.h2d(gpu.qkv,k.data(),k.size()*4);
        rt.h2d(gpu.qkv+2*k.size(),v.data(),v.size()*4);
        rt.launch(rt.get_kernel(module,"an_text_attention"),16,n,1,16,1,1,
                  gpu.a,gpu.qkv,gpu.qkv+2*k.size(),gpu.h);
        rt.d2h(out.data(),gpu.h,out.size()*4);
        rt.sync();
        // Softmax rounds each probability to FP32 before the V reduction.
        for (int i=0;i<n;++i) for (int j=0;j<2048;++j) {
            float expected=0;
            for (int t=0;t<=i;++t)
                expected=std::fma(1.f/(i+1),float(2*t+32*(j/256)),expected);
            require(out[i*2048+j]==expected,"Qwen grouped causal attention differs");
        }
    }
    std::mt19937 rng(1701);
    std::uniform_real_distribution<float> sample(-1,1);
    // The Cosmos path normalizes into BF16 before the FP32
    // rotation. A fused implementation must preserve that rounding point.
    {
        constexpr int heads = 8, rows = 7, dim = 128;
        std::vector<uint16_t> x(rows*heads*dim), gain(dim), out(x.size());
        for (auto& v : x) v = f32_to_bf16_rn(sample(rng));
        for (auto& v : gain) v = f32_to_bf16_rn(sample(rng));
        std::vector<float> rope(rows*dim);
        for (int i=0; i<rows*dim; i+=2) {
            rope[i] = std::cos(i*0.015625f);
            rope[i+1] = std::sin(i*0.015625f);
        }
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(gpu.a, x.data(), x.size()*2);
        rt.h2d(gpu.h, gain.data(), gain.size()*2);
        rt.h2d(gpu.qkv, rope.data(), rope.size()*4);
        rt.launch(rt.get_kernel(module, "an_heads"), rows*heads,1,1,32,1,1,
                  gpu.a, gpu.h, gpu.qkv, dim, heads, 1);
        rt.d2h(out.data(), gpu.a, out.size()*2);
        rt.sync();
        int mismatches = 0;
        for (int h=0; h<rows*heads; ++h) {
            float ss = 0;
            for (int i=0; i<dim; ++i) {
                float v = from_bf16(x[h*dim+i]);
                ss += v*v;
            }
            float inv = 1.f/std::sqrt(ss/dim + 1.e-6f);
            auto normalized = [&](int i) {
                return from_bf16(f32_to_bf16_rn(from_bf16(x[h*dim+i])*inv*from_bf16(gain[i])));
            };
            for (int i=0; i<dim/2; ++i) {
                int pos = (h/heads)*dim + i*2;
                float a = normalized(i), b = normalized(i+dim/2);
                mismatches += out[h*dim+i] != f32_to_bf16_rn(a*rope[pos]-b*rope[pos+1]);
                mismatches += out[h*dim+i+dim/2] != f32_to_bf16_rn(b*rope[pos]+a*rope[pos+1]);
            }
        }
        // Allow a few ties from the different reduction order.
        require(mismatches < 16, "Anima RMSNorm to RoPE BF16 rounding differs");
    }
    // Trimmed cross attention still includes the padded logits in softmax.
    // The 256th row can be live with a negative maximum before padding.
    for (auto [m,live] : {std::array{512,16}, {512,32}, {512,48}, {512,64}, {512,80}, {512,96},
                          {512,128}, {512,144}, {512,256}, {512,320}, {513,513}, {67,67}, {1063,1063}}) {
        constexpr int d=128, pitch=16*d;
        const int n = (m == live ? m : 67);
        std::vector<uint16_t> q(n*pitch),k(m*pitch),v(m*pitch),ref(q.size()),actual(q.size());
        for (auto& x : q) x=f32_to_bf16_rn(std::abs(sample(rng)));
        for (int i=0;i<live*pitch;++i) {
            k[i]=f32_to_bf16_rn((live==32 || live==96 ? 1.f : -1.f)*std::abs(sample(rng)));
            v[i]=f32_to_bf16_rn(sample(rng));
        }
        auto* keys=gpu.qkv;
        auto* values=keys+k.size();
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(gpu.a,q.data(),q.size()*2);
        rt.h2d(keys,k.data(),k.size()*2);
        rt.h2d(values,v.data(),v.size()*2);
        rt.launch(kernel,16,(n+7)/8,1,16,1,1,gpu.a,keys,values,gpu.h,n,m,d);
        rt.d2h(ref.data(),gpu.h,ref.size()*2);
        rt.launch(rt.get_kernel(module,"an_panel"),16,(n+63)/64,1,256,1,1,
                  gpu.a,keys,values,gpu.h,n,m,live);
        rt.d2h(actual.data(),gpu.h,actual.size()*2);
        rt.sync();
        require(ref==actual,"Anima panel softmax differs from reference");
        if (m == 512 && live <= 128) {
            for (int limit : {64,128}) {
                if (live > limit) continue;
                auto cross=rt.get_kernel(module,limit==64 ? "an_cross_64" : "an_cross_128");
                rt.launch(cross,(n+63)/64,16,1,64,1,1,gpu.a,keys,values,gpu.h,n,live);
                rt.d2h(actual.data(),gpu.h,actual.size()*2);
                rt.sync();
                require(ref==actual,"Anima short cross-attention differs from reference");
            }
        }
        if (m == n) {
            // Non-aligned last panel, including zero-filled Q and V tiles.
            auto* qp=values+v.size();
            const int tiles=(n+63)/64;
            auto* vp=qp+tiles*64*pitch;
            rt.launch(rt.get_kernel(module,"an_qv_pack"),16,tiles,1,512,1,1,gpu.a,values,qp,vp,n);
            for (int heads : {16,8,4,2}) {
                rt.launch(rt.get_kernel(module,"an_flash"),heads,tiles,16/heads,256,1,1,qp,keys,vp,gpu.h,n,m,live);
                rt.d2h(actual.data(),gpu.h,actual.size()*2);
                rt.sync();
                require(ref==actual,"Anima packed attention differs from reference");
            }
        }
    }
    // Both the stored residual and the normalized output are inputs to later layers.
    for (int width : {512,1024,1536,2048}) {
        const int rows=13, count=rows*width;
        std::vector<uint16_t> x(count), delta(count), mod(width*3), ref(2*count), fused(2*count);
        for (auto vec : {&x,&delta,&mod})
            for (auto& v : *vec) v=f32_to_bf16_rn(sample(rng));
        L0Runtime::DmaUnwindGuard drain(rt);
        auto reset=[&] {
            rt.h2d(gpu.a,x.data(),count*2);
            rt.h2d(gpu.h,delta.data(),count*2);
            rt.h2d(gpu.qkv,mod.data(),mod.size()*2);
        };
        auto read=[&](auto& y) {
            rt.d2h(y.data(),gpu.a,count*2);
            rt.d2h(y.data()+count,gpu.h,count*2);
            rt.sync();
        };
        reset();
        if (width == 2048) {
            rt.launch(rt.get_kernel(module,"an_skip"),count/256,1,1,256,1,1,gpu.a,gpu.h,gpu.qkv,count);
        } else {
            // an_skip has a fixed 2048-wide gate. Form the residual on the
            // host for the narrower an_resnorm contracts.
            auto fp = [](uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); };
            for (int i=0; i<count; ++i)
                ref[i] = f32_to_bf16_rn(std::fma(fp(delta[i]),fp(mod[2*width+i%width]),fp(x[i])));
            rt.h2d(gpu.a,ref.data(),count*2);
            rt.sync();
        }
        rt.launch(rt.get_kernel(module,"an_layer"),rows,1,1,128,1,1,gpu.a,gpu.h,gpu.qkv,width);
        read(ref);
        reset();
        rt.launch(rt.get_kernel(module,"an_resnorm"),rows,1,1,128,1,1,gpu.a,gpu.h,gpu.qkv,width,gpu.qkv);
        read(fused);
        require(ref==fused,"Anima fused residual or layer normalization mismatch");
        reset();
        for (int channels : {96,192}) for (int mode : {2,3}) {
            rt.launch(rt.get_kernel(module,"an_vae_norm"),16,1,1,256,1,1,gpu.a,gpu.h,gpu.qkv,channels,mode);
            rt.d2h(ref.data(),gpu.h,16*channels*2);
            rt.launch(rt.get_kernel(module,"an_pixel_norm"),2,1,1,128,1,1,gpu.a,gpu.h,gpu.qkv,channels,mode);
            rt.d2h(fused.data(),gpu.h,16*channels*2);
            rt.sync();
            require(std::equal(ref.begin(),ref.begin()+16*channels,fused.begin()),"Anima VAE pixel norm mismatch");
        }
    }
    for (auto [n,m,d] : {std::array{23,37,64}, {17,512,128}, {48,48,128}, {9,273,64}}) {
        const int pitch=16*d, kv=pitch;
        std::vector<uint16_t> q(n*pitch),k(m*kv),v(m*kv),out(q.size());
        for(auto* buffer : {&q,&k,&v})
            for(auto& x:*buffer) x=f32_to_bf16_rn(sample(rng));
        L0Runtime::DmaUnwindGuard drain(rt);
        auto* keys=gpu.qkv;
        auto* values=keys+((k.size()+63)/64*64);
        rt.h2d(gpu.a,q.data(),q.size()*2);
        rt.h2d(keys,k.data(),k.size()*2);
        rt.h2d(values,v.data(),v.size()*2);
        rt.launch(kernel,16,(n+7)/8,1,16,1,1,gpu.a,keys,values,gpu.h,n,m,d);
        rt.d2h(out.data(),gpu.h,out.size()*2);
        rt.sync();
        double error=0, energy=0;
        for(int i=0;i<n;++i) for(int h=0;h<16;++h) {
            int qi=i*pitch+h*d, ki=h*d;
            std::vector<float> logits(m);
            float total=0;
            for(size_t j=0;j<logits.size();++j) {
                float dot=0;
                for(int l=0;l<d;++l) dot+=from_bf16(q[qi+l])*from_bf16(k[j*kv+ki+l]);
                total+=logits[j]=std::exp(dot/std::sqrt(float(d)));
            }
            for(int l=0;l<d;++l) {
                float expected=0;
                for(size_t j=0;j<logits.size();++j) expected+=logits[j]*from_bf16(v[j*kv+ki+l]);
                expected/=total;
                double diff=from_bf16(out[qi+l])-expected;
                error+=diff*diff;
                energy+=expected*expected;
            }
        }
        require(std::sqrt(error/energy)<0.004,"Anima XMX attention differs from dense reference");
    }
}

// The first eight queries must omit the second key panel for edits,
// while the other eight require it. Dense attention retains both panels.
void flux_paired_mask(IdeogramDevice& gpu) {
    constexpr int n = 32, d = 3072;
    auto& rt = gpu.l0_;
    std::vector<uint32_t> packed(n*66, std::bit_cast<uint32_t>(1.f));
    std::vector<uint16_t> qkv(3*n*d), result(n*d);
    for (int i=0; i<n; ++i) {
        std::fill_n(packed.data()+i*32,32,i%16 < 8 ? 0xffffffffu : 0x01010101u);
        std::fill_n(packed.data()+(n+i)*32,32,i < 16 ? 0u : 0x01010101u);
        std::fill_n(qkv.data()+(3*i+2)*d,128,f32_to_bf16_rn(i < 16 ? 1.f : 1024.f));
    }
    L0Runtime::DmaUnwindGuard drain(rt);
    rt.h2d(gpu.h,packed.data(),packed.size()*4);
    rt.h2d(gpu.qkv,qkv.data(),qkv.size()*2);
    for (bool edit : {false,true}) {
        auto k = gpu.kernel(edit ? "flux3_attention_i8" : "flux3_attention_i8_dense");
        rt.launch(k,1,1,1,512,1,1,gpu.qkv,gpu.a,n,gpu.h);
        rt.d2h(result.data(),gpu.a,result.size()*2);
        rt.sync();
        for (int i=0; i<n; ++i) {
            for (int j=0; j<128; ++j) {
                const auto y = result[i*d+j];
                if (i%16 >= 8) require(y==f32_to_bf16_rn(1024.f),"live FLUX half lost its values");
                else if (edit) require(y==f32_to_bf16_rn(1.f),"skipped FLUX half leaked values");
                else require(y>f32_to_bf16_rn(1.f) && y<f32_to_bf16_rn(1.02f),"dense FLUX omitted a panel");
            }
        }
    }
}

void numeric_edges(IdeogramDevice& gpu) {
    auto& rt = gpu.l0_;
    auto rejects = [](auto call) {
        try { call(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Invalid projection shape accepted");
    };
    rejects([&] { gpu.gemm(nullptr,nullptr,nullptr,1,128,31); });
    for (auto [rows,cols,k] : {std::array{1,256,32}, {1,256,96}, {0,256,64}, {1,255,64}})
        rejects([&] { projection::w8a8(rt,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,rows,cols,k); });
    for (auto [rows,cols,k] : {std::array{1,256,32}, {4096,128,32}, {1,512,31}, {0,512,32}})
        rejects([&] { projection::packed_bf16(rt,nullptr,nullptr,nullptr,nullptr,nullptr,rows,cols,k,cols); });

    // Exercise every possible BF16 high word around rounding ties, including
    // NaN payloads that would otherwise round to infinity or signed zero.
    {
        std::vector<uint32_t> bits;
        for (uint32_t high=0; high<65536; ++high)
            for (uint32_t low : {0u,1u,0x7fffu,0x8000u,0x8001u,0xffffu})
                bits.push_back((high << 16) | low);
        std::vector<uint16_t> result(bits.size());
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(gpu.a,bits.data(),bits.size()*4);
        rt.launch(gpu.kernel("id46_magic_cast"),bits.size()/256,1,1,256,1,1,gpu.a,gpu.h,0);
        rt.d2h(result.data(),gpu.h,result.size()*2);
        rt.sync();
        for (size_t i=0; i<bits.size(); ++i)
            require(result[i] == f32_to_bf16_rn(std::bit_cast<float>(bits[i])), "BF16 conversion mismatch");
    }

    auto* out = reinterpret_cast<float*>(gpu.h);
    const auto merge = gpu.kernel("id46_magic_merge");
    std::vector<float> partial(32*144), result(32*128, 1.f);
    for (int head=0; head<32; ++head) partial[head*144+128] = -INFINITY;
    L0Runtime::DmaUnwindGuard drain(rt);
    rt.h2d(gpu.a,partial.data(),partial.size()*4);
    rt.launch(merge,32,1,1,16,1,1,gpu.a,out,1);
    rt.d2h(result.data(),out,result.size()*4);
    rt.sync();
    require(std::ranges::all_of(result, [](float x) { return x==0.f; }), "Empty attention split");
    std::fill(result.begin(),result.end(),1.f);
    rt.h2d(out,result.data(),result.size()*4);
    rt.launch(gpu.kernel("id46_euler"),16,1,1,256,1,1,out,gpu.a,0.f,0.f,int(result.size()));
    rt.d2h(result.data(),out,result.size()*4);
    rt.sync();
    require(std::ranges::all_of(result, [](float x) { return x==1.f; }), "Zero sigma Euler");

    // A non-square grid leaves padding in both dimensions of transposed V.
    constexpr int n=12, padded=32, heads=16, size=heads*96*n;
    std::vector<uint16_t> src(n*3456,0x3f80), v(heads*96*padded,0xbad), q(2*size,0xbad);
    auto* freq = reinterpret_cast<float*>(gpu.a + src.size());
    L0Runtime::DmaUnwindGuard vision_drain(rt);
    rt.memset_zero(freq,18*4);
    rt.h2d(gpu.a,src.data(),src.size()*2);
    rt.h2d(gpu.qkv,v.data(),v.size()*2);
    rt.h2d(gpu.h,q.data(),q.size()*2);
    rt.launch(rt.get_kernel(gpu.module("qwen4_vision"),"vis_rope_2d_bf16"),heads,n,1,64,1,1,
              gpu.a,freq,gpu.h,gpu.h+size,gpu.qkv,n,2,6,padded);
    rt.d2h(v.data(),gpu.qkv,v.size()*2);
    rt.d2h(q.data(),gpu.h,q.size()*2);
    rt.sync();
    for (size_t i=0; i<v.size(); ++i)
        require(v[i] == ((i%padded<n && i/padded%96<72) ? 0x3f80 : 0), "Vision V padding");
    for (size_t i=0; i<q.size(); ++i)
        require(q[i] == (i%96<72 ? 0x3f80 : 0), "Vision Q/K padding");
}

// A partial final statistics group and a partial eight-pixel store.
// Dyadic values make the expected arithmetic exact without a CPU exp.
void vae_normalization(IdeogramDevice& gpu) {
    auto& rt = gpu.l0_;
    auto spatial = gpu.kernel("id46_spatial");
    auto norm = gpu.kernel("id46_group_norm8");
    constexpr int n = 269;
    for (int channels : {128,256,512}) {
        std::vector<uint16_t> x(n*channels), y(n*channels+32,0xcafe), expected(y), gain(channels), bias(channels);
        std::vector<float> partial(4*channels), sums(4*channels), stats(64);
        for (int g=0; g<32; ++g) {
            stats[2*g] = (g-17)/16.f;
            stats[2*g+1] = (g+1)/32.f;
        }
        for (int c=0; c<channels; ++c) {
            const int g = c/(channels/32);
            const float m = (c%13-6)/8.f, b = (c%11-3)/16.f;
            gain[c] = f32_to_bf16_rn(m);
            bias[c] = f32_to_bf16_rn(b);
            for (int i=0; i<n; ++i) {
                const int idx = i*channels+c, t = ((i/256)*channels+c)*2;
                const float f = (idx%29-14)/8.f;
                x[idx] = f32_to_bf16_rn(f);
                sums[t] += f;
                sums[t+1] += f*f;
                expected[idx] = f32_to_bf16_rn((f-stats[2*g])*stats[2*g+1]*m+b);
            }
        }
        auto* offsets = gpu.a+x.size();
        auto* factors = offsets+channels;
        auto* st = factors+channels;
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(gpu.a,x.data(),x.size()*2);
        rt.h2d(gpu.h,y.data(),y.size()*2);
        rt.h2d(offsets,bias.data(),channels*2);
        rt.h2d(factors,gain.data(),channels*2);
        rt.h2d(st,stats.data(),stats.size()*4);
        rt.launch(spatial,channels/64,2,1,64,1,1,gpu.a,gpu.qkv,channels,n);
        rt.launch(norm,channels/128,(n+7)/8,1,128,1,1,gpu.a,gpu.h,st,factors,offsets,channels,0,n);
        rt.d2h(partial.data(),gpu.qkv,partial.size()*4);
        rt.d2h(y.data(),gpu.h,y.size()*2);
        rt.sync();
        // Each strip stores its sum and centered second moment, including
        // the 13-pixel tail. The host reference uses exact dyadic inputs.
        for (size_t t = 0; t < sums.size(); t += 2) {
            double count = t < 2u*channels ? 256 : n-256;
            double m2 = sums[t+1] - double(sums[t])*sums[t]/count;
            require(sums[t] == partial[t] && std::abs(m2-partial[t+1]) < 0.0002,
                    "VAE spatial reduction mismatch");
        }
        // A single BF16 step on a large constant background exposes loss
        // of the variance when subtracting the squared mean.
        std::fill(x.begin(), x.end(), f32_to_bf16_rn(4096.f));
        x.back() = f32_to_bf16_rn(4128.f);
        rt.h2d(gpu.a,x.data(),x.size()*2);
        rt.launch(spatial,channels/64,2,1,64,1,1,gpu.a,gpu.qkv,channels,n);
        rt.launch(gpu.kernel("id46_statistics"),32,1,1,256,1,1,gpu.qkv,st,2,channels,n);
        rt.d2h(stats.data(),st,stats.size()*4);
        rt.sync();
        const double population = n * (channels/32);
        const double variance = 1024.0*(population-1)/(population*population);
        require(std::abs(stats[63] - 1/std::sqrt(variance+1e-6)) < 0.0001 &&
                std::abs(stats[1] - 1000.f) < 0.001f, "VAE variance cancellation");
        require(y==expected,"VAE normalization or row clipping mismatch");
    }
}

// Compare direct 3x3 projection with the column builder, original BF16
// GEMM and separate bias. Include zero padding, odd tails and residuals.
void vae_convolution(IdeogramDevice& gpu) {
    auto& rt = gpu.l0_;
    auto columns = gpu.kernel("id46_columns");
    auto bias = gpu.kernel("id46_bias");
    std::mt19937 rng(1109);
    auto check = [&](const char* entry, int width, int height, int in, int out, int mode, bool add) {
        const int n = width*height, k = in*9;
        const int pixels = mode>0 ? n/4 : mode<0 ? 4*n : n;
        std::vector<uint16_t> x(pixels*in), w(k*out), b(out), skip(n*out), ref(n*out), y(n*out+32,0xcafe);
        for (auto vec : {&x,&w,&b,&skip})
            for (auto& f : *vec) f = f32_to_bf16_rn(float(int(rng()%513)-256)/1024.f);
        auto* weights = gpu.a+x.size();
        auto* offsets = weights+w.size();
        auto* residual = offsets+128*2;
        auto* dst = gpu.h;
        require(residual+skip.size() < gpu.a+5400*hidden && n*k<3*5400*hidden,"VAE test workspace");
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(gpu.a,x.data(),x.size()*2);
        rt.h2d(weights,w.data(),w.size()*2);
        rt.h2d(offsets,b.data(),b.size()*2);
        rt.h2d(residual,skip.data(),skip.size()*2);
        rt.launch(columns,(n*k/8+255)/256,1,1,256,1,1,gpu.a,gpu.qkv,0,width,height,in,mode,n);
        rt.launch(gpu.mm,(out+63)/64,(n+63)/64,1,128,1,1,gpu.qkv,weights,dst,n,out,k);
        rt.launch(bias,(n*out+255)/256,1,1,256,1,1,dst,offsets,residual,out,int(add),n*out);
        rt.d2h(ref.data(),dst,ref.size()*2);
        rt.h2d(dst,y.data(),y.size()*2);
        int strip = out==3 ? 1024 : 256;
        rt.launch(gpu.kernel(entry),out==3 ? 1 : (out+127)/128,(width+strip-1)/strip,height,
                  256,1,1,gpu.a,weights,dst,offsets,add ? residual : nullptr,width,height,in,out);
        rt.d2h(y.data(),dst,y.size()*2);
        rt.sync();
        require(std::equal(ref.begin(),ref.end(),y.begin()),entry);
        require(std::all_of(y.end()-32,y.end(),[](auto v){return v==0xcafe;}),"VAE write past final pixel");
    };
    check("id46_conv3_xmx",74,6,96,96,0,true);
    check("id46_expand_xmx",134,6,384,192,1,false);
    check("id46_conv3_xmx",74,6,32,128,0,false);
    check("id46_conv3_xmx",262,4,256,128,0,true);
    check("id46_expand_xmx",134,6,256,256,1,false);
    check("id46_reduce_xmx",67,5,128,128,-1,false);
    check("id46_rgb_xmx",1040,4,128,3,0,false);
}

// Exercise a partial 512-query group and partial K panel. A packed cache
// hit must restore exactly the same attention inputs as a fresh rotation.
void flux_reference(IdeogramDevice& gpu) {
    constexpr int d = 3072, split = 512, nr = 48, nt = 24;
    constexpr int rows = split + nr + nt, pitch = (rows + 15) & ~15;
    constexpr int live = split + nt, kv_bytes = nr * (3*d + 24*4);
    auto& rt = gpu.l0_;
    auto pack = gpu.kernel("flux3_pack_cached");
    auto attention = gpu.kernel("flux3_attention_i8");
    auto* cache = gpu.a;
    auto* gain = cache + kv_bytes/2 + 32;
    auto* rope = reinterpret_cast<float*>(gain+128);
    auto* out = reinterpret_cast<uint16_t*>(rope + rows*128);
    auto* codes = reinterpret_cast<uint32_t*>(gpu.h);
    std::mt19937 rng(173);
    std::vector<uint16_t> qkv(rows*3*d), weights(128, f32_to_bf16_rn(1.f));
    std::vector<float> positions(rows*128);
    for (auto& x : qkv) x = f32_to_bf16_rn((int(rng()%129)-64)/32.f);
    for (auto& f : positions) f = (int(rng()%257)-128)/128.f;
    std::vector<uint16_t> full(rows*d), hit(live*d);
    std::array<uint16_t,32> guard, check;
    guard.fill(0x5aa5);
    L0Runtime::DmaUnwindGuard drain(rt);
    rt.h2d(cache+kv_bytes/2,guard.data(),sizeof(guard));
    rt.h2d(gain,weights.data(),weights.size()*2);
    rt.h2d(rope,positions.data(),positions.size()*4);
    auto run = [&](bool reuse, std::vector<uint16_t>& y) {
        rt.h2d(gpu.qkv,qkv.data(),qkv.size()*2);
        rt.launch(pack,48,pitch,1,16,1,1,gpu.qkv,gain,gain,rope,codes,rows,
                  reuse ? live : rows,cache,split,nr,int(reuse));
        rt.launch(attention,2,24,1,512,1,1,gpu.qkv,out,rows,codes);
        rt.d2h(y.data(),out,y.size()*2);
        rt.sync();
    };
    run(false,full);
    // Duplicate the caption behind the image and poison discarded K/V.
    // The full-size copy at the end still supplies caption K/V.
    std::fill_n(qkv.begin()+split*3*d,nr*3*d,0);
    for (int i=0; i<nt; ++i)
        std::copy_n(qkv.begin()+(split+nr+i)*3*d,d,qkv.begin()+(split+i)*3*d);
    run(true,hit);
    rt.d2h(check.data(),cache+kv_bytes/2,sizeof(check));
    rt.sync();
    require(check==guard, "packed reference cache overrun");
    require(std::equal(hit.begin(),hit.begin()+split*d,full.begin()),"FLUX cached image attention drift");
    require(std::equal(hit.begin()+split*d,hit.end(),full.begin()+(split+nr)*d),"FLUX caption RoPE drift");
}

// Compare fused output, including BF16 rounding and the H256 scales,
// with the original three launches over image, reference and caption.
void flux_update(IdeogramDevice& gpu) {
    constexpr int d = 3072, n = 39, size = n*d;
    auto& rt = gpu.l0_;
    auto* attn = gpu.qkv;
    auto* mlp = attn+size;
    auto* mi = mlp+size;
    auto* mt = mi+3*d;
    auto* mr = mt+3*d;
    auto* codes = gpu.a + size;
    auto* scales = reinterpret_cast<float*>(codes + size/2);
    std::vector<uint16_t> x(size), inputs(2*size+9*d);
    std::mt19937 rng(471);
    for (auto* values : {&x,&inputs})
        for (auto& v : *values) v = f32_to_bf16_rn((int(rng()%513)-256)/128.f);
    std::vector<uint16_t> original(size+size/2+2*n), fused(original.size());
    L0Runtime::DmaUnwindGuard drain(rt);
    rt.h2d(attn,inputs.data(),inputs.size()*2);
    auto read = [&](std::vector<uint16_t>& y) {
        rt.d2h(y.data(),gpu.h,size*2);
        rt.d2h(y.data()+size,codes,size+4*n);
        rt.sync();
    };
    // The first block has no residual update. Check it as well as a joint
    // block and guard the last four rows of the clipped 16-row block store.
    std::vector<uint16_t> guard(4*256, 0x5aa5), after(guard.size());
    for (bool update : {false,true}) {
        rt.h2d(gpu.h,x.data(),size*2);
        if (update)
            rt.launch(gpu.kernel("flux3_add"),size/256,1,1,256,1,1,gpu.h,attn,mlp,mi,mt,17,mr,29);
        rt.launch(gpu.kernel("flux3_norm"),n,1,1,256,1,1,gpu.h,mi,mt,gpu.a,17,mr,29);
        projection::quantize_h256x3(rt, gpu.kernel("h256_quant3"), gpu.a, codes, scales, n, d);
        read(original);
        rt.h2d(gpu.h,x.data(),size*2);
        rt.h2d(gpu.h+size,guard.data(),guard.size()*2);
        rt.launch(gpu.kernel("flux3_update_quant"),n,1,1,256,1,1,
                  gpu.h,update ? attn : nullptr,update ? mlp : nullptr,mi,mt,codes,scales,17,mr,29);
        rt.d2h(after.data(),gpu.h+size,after.size()*2);
        read(fused);
        require(after == guard, "FLUX fused update exceeded the last row");
        require(original == fused, "FLUX fused residual or quantization mismatch");
    }
}

void cache_probe(IdeogramDevice& gpu) {
    auto& rt = gpu.l0_;
    const auto kernel = gpu.kernel("id46_cache_probe");
    // Exclude the prefix and exercise non-aligned patch counts. Exact
    // powers of two allow a bit-for-bit check of the reductions.
    constexpr int prefix = 3, patches = 517, rows = 256, panels = 1024;
    std::vector<uint16_t> h((prefix+patches)*hidden);
    auto* scratch = reinterpret_cast<float*>(gpu.qkv);
    auto* stats = scratch + 2*rows*panels;
    std::array<float,2*rows> sums;
    L0Runtime::DmaUnwindGuard guard(rt);
    for (int pass = 1; pass <= 2; ++pass) {
        std::fill(h.begin(),h.end(),f32_to_bf16_rn(float(pass)));
        rt.h2d(gpu.h,h.data(),h.size()*2);
        auto run = [&](int phase) {
            rt.launch(kernel,rows,1,1,256,1,1,gpu.h+prefix*hidden,scratch,stats,patches,phase);
        };
        run(0);
        rt.sync();
        for (int r = 0; r < patches; ++r)
            std::fill_n(h.data()+(r+prefix)*hidden,hidden,f32_to_bf16_rn(pass+2+(pass-1)*(r%8)));
        rt.h2d(gpu.h,h.data(),h.size()*2);
        run(pass);
        rt.sync();
    }
    rt.d2h(sums.data(),stats,sizeof(sums));
    rt.sync();
    for (int r = 0; r < rows; ++r) {
        const int patch = (2*r+1)*patches/(2*rows);
        require(sums[2*r] == (patch%8)*panels && sums[2*r+1] == 2*panels,
                "first-block probe difference or magnitude mismatch");
    }
}

void middle_residual(IdeogramDevice& gpu) {
    auto& rt = gpu.l0_;
    const auto kernel = gpu.kernel("id46_middle_residual");
    constexpr int n = 17*hidden;
    std::vector<uint16_t> first(n), last(n), fresh(n), stored(n), preserved(n), result(n);
    for (int i = 0; i < n; ++i) {
        first[i] = f32_to_bf16_rn((i%13-6)*0.065f);
        last[i] = f32_to_bf16_rn((i%23-11)*0.33f);
        fresh[i] = f32_to_bf16_rn((i%29-14)*0.19f);
    }
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.h2d(gpu.a,first.data(),n*2);
    rt.h2d(gpu.h,last.data(),n*2);
    rt.launch(kernel,n/256,1,1,256,1,1,gpu.h,gpu.a,0);
    rt.d2h(preserved.data(),gpu.h,n*2);
    rt.h2d(gpu.h,fresh.data(),n*2);
    rt.launch(kernel,n/256,1,1,256,1,1,gpu.h,gpu.a,1);
    rt.d2h(result.data(),gpu.h,n*2);
    rt.d2h(stored.data(),gpu.a,n*2);
    rt.sync();
    require(preserved == last, "residual capture changed the current state");
    for (int i = 0; i < n; ++i) {
        auto delta = f32_to_bf16_rn(from_bf16(last[i])-from_bf16(first[i]));
        require(stored[i] == delta, "incorrect middle residual");
        require(result[i] == f32_to_bf16_rn(from_bf16(fresh[i])+from_bf16(delta)), "incorrect residual reuse");
    }
}

// Magic Prompt decode. Check the partition tails, zero blocks, group
// scales, both K sizes and residual addition independently of a checkpoint.
void magic_decode(IdeogramDevice& gpu, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    auto* a = reinterpret_cast<float*>(gpu.a);
    auto* h = reinterpret_cast<float*>(gpu.h);
    auto* t = reinterpret_cast<float*>(gpu.qkv);
    auto sample = [&]() { return (int(rng()%2049)-1024)*(1.0f/1024); };
    const auto full = gpu.kernel("id46_enc_attention");
    const auto split = gpu.kernel("id46_magic_split");
    const auto merge = gpu.kernel("id46_magic_merge");
    for (int count : {65,127,128,513,2051}) {
        std::vector<float> q(4096), k(count*1024), v(k.size()), ref(4096), got(4096);
        for (auto& f : q) f = sample()*4;
        for (auto& f : k) f = sample();
        for (auto& f : v) f = sample();
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(a,k.data(),k.size()*4);
        l0_.h2d(h,v.data(),v.size()*4);
        l0_.h2d(t,q.data(),q.size()*4);
        const int parts = std::min(count/4,32);
        l0_.launch(full,32,1,1,16,1,1,t,a,h,t+4096,count-1);
        l0_.launch(split,32,parts,1,16,1,1,t,a,h,t+12288,count);
        l0_.launch(merge,32,1,1,16,1,1,t+12288,t+8192,parts);
        l0_.d2h(ref.data(),t+4096,ref.size()*4);
        l0_.d2h(got.data(),t+8192,got.size()*4);
        l0_.sync();
        for (int i=0; i<4096; ++i)
            require(std::abs(ref[i]-got[i]) < 1e-5f,"Magic Prompt split attention mismatch");
    }
    const auto pack = gpu.kernel("id46_magic_pack8");
    const auto unpack = gpu.kernel("id46_magic_unpack8");
    const auto gemv = gpu.kernel("id46_magic_linear8");
    for (int k : {4096,12288}) {
        constexpr int n = 64;
        std::vector<uint16_t> w(n*k), restored(n*k);
        std::vector<float> x(k), y(n,3.f), scales(n*k/128);
        std::vector<int8_t> codes(n*k);
        for (auto& f : x) f = sample();
        for (int i=128; i<n*k; ++i) w[i] = f32_to_bf16_rn(sample()*(1+i/128%4));
        L0Runtime::DmaUnwindGuard guard(l0_);
        auto* factors = h+n*k/4;
        l0_.h2d(gpu.a,w.data(),w.size()*2);
        l0_.h2d(t,x.data(),x.size()*4);
        l0_.h2d(t+k,y.data(),y.size()*4);
        l0_.launch(pack,n*k/1024,1,1,128,1,1,gpu.a,gpu.h,factors);
        l0_.launch(unpack,n*k/2048,1,1,256,1,1,gpu.h,factors,gpu.a);
        const int residual = k==12288;
        l0_.launch(gemv,n/4,1,1,64,1,1,t,gpu.h,factors,t+k,k,residual);
        l0_.d2h(codes.data(),gpu.h,codes.size());
        l0_.d2h(scales.data(),factors,scales.size()*4);
        l0_.d2h(restored.data(),gpu.a,restored.size()*2);
        l0_.d2h(y.data(),t+k,y.size()*4);
        l0_.sync();
        for (int i=0; i<n; ++i) {
            double dot = residual ? 3.0 : 0.0;
            for (int j=0; j<k; ++j) {
                const int idx = i*k+j;
                const float val = scales[idx/128]*codes[idx];
                const float src = std::bit_cast<float>(uint32_t(w[idx])<<16);
                require(std::abs(src-val) <= 0.501f*scales[idx/128],"Magic Prompt pack mismatch");
                require(f32_to_bf16_rn(val) == restored[idx],"Magic Prompt prefill unpack mismatch");
                dot += double(val)*x[j];
            }
            require(std::abs(dot-y[i]) < 0.001,"Magic Prompt INT8 projection mismatch");
        }
    }

    // All verification widths must match separate scalar projections bit
    // for bit. Check residual addition and the eight-slot draft block too.
    for (int k : {4096,12288}) {
        constexpr int n = 64;
        std::vector<uint16_t> w(n*k);
        std::vector<float> x(8*k), initial(8*n), got(8*n), ref(8*n);
        for (auto& f : x) f = sample();
        for (auto& f : initial) f = sample();
        for (auto& f : w) f = f32_to_bf16_rn(sample());
        auto* factors = h+n*k/4;
        auto* baseline = t+8*k;
        auto* verified = baseline+8*n;
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(gpu.a,w.data(),w.size()*2);
        l0_.h2d(t,x.data(),x.size()*4);
        l0_.launch(pack,n*k/1024,1,1,128,1,1,gpu.a,gpu.h,factors);
        const auto bf = gpu.kernel("id46_magic_linear");
        const int residual = k==12288;
        for (int rows : {2,3,4,8}) for (bool quantized : {false,true}) {
            if (quantized && rows==8) continue;
            const auto name = rows==8 ? "id46_draft_b8" :
                (quantized ? "id46_verify_i" : "id46_verify_b")+std::to_string(rows);
            const auto many = gpu.kernel(name);
            l0_.h2d(baseline,initial.data(),initial.size()*4);
            l0_.h2d(verified,initial.data(),initial.size()*4);
            for (int i=0; i<rows; ++i) {
                if (quantized) l0_.launch(gemv,n/4,1,1,64,1,1,t+i*k,gpu.h,factors,baseline+i*n,k,residual);
                else l0_.launch(bf,n/4,1,1,64,1,1,t+i*k,gpu.a,baseline+i*n,k,residual);
            }
            if (quantized) l0_.launch(many,n/4,1,1,64,1,1,t,gpu.h,factors,verified,k,residual);
            else l0_.launch(many,n/4,1,1,64,1,1,t,gpu.a,verified,k,residual);
            l0_.d2h(ref.data(),baseline,ref.size()*4);
            l0_.d2h(got.data(),verified,got.size()*4);
            l0_.sync();
            require(got==ref,"batched verification differs from scalar decode");
        }
    }

    // Prefix attention must hide the rejected tail. All noise slots in a
    // DFlash block instead see the complete block and the same prefix.
    for (bool draft : {false,true}) {
        constexpr int past=257, parts=32;
        const int rows=draft?8:4, count=past+rows;
        std::vector<float> q(rows*4096), k(count*1024), v(k.size()), ref(q.size()), got(q.size());
        for (auto& f:q) f=sample();
        for (auto& f:k) f=sample();
        for (auto& f:v) f=sample();
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(a,k.data(),k.size()*4);
        l0_.h2d(h,v.data(),v.size()*4);
        l0_.h2d(t,q.data(),q.size()*4);
        auto* baseline = t+q.size();
        auto* verified = baseline+q.size();
        auto* scratch = verified+q.size();
        for (int i=0; i<rows; ++i) {
            l0_.launch(split,32,parts,1,16,1,1,t+i*4096,a,h,scratch,draft?count:past+1+i);
            l0_.launch(merge,32,1,1,16,1,1,scratch,baseline+i*4096,parts);
        }
        l0_.launch(split,32,parts,rows,16,1,1,t,a,h,scratch,draft?-count:past+1);
        l0_.launch(merge,32,rows,1,16,1,1,scratch,verified,parts);
        l0_.d2h(ref.data(),baseline,ref.size()*4);
        l0_.d2h(got.data(),verified,got.size()*4);
        l0_.sync();
        require(got==ref,"incorrect speculative attention mask");
    }

    const auto best = gpu.kernel("id46_magic_best");
    std::vector<float> logits(2*151936,-5.f);
    logits[9]=logits[4096+2]=7.f;
    logits.back()=NAN;
    std::vector<int> winners(2*256*2);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(t,logits.data(),logits.size()*4);
    l0_.launch(best,256,2,1,16,1,1,t,a,151936);
    l0_.d2h(winners.data(),a,winners.size()*4);
    l0_.sync();
    require(winners[0]==9,"greedy tie did not select the lowest ID");
    require(winners[2*(256+(151935/16)%256)]==-1,"nonfinite logits were not detected");
}

// Exercise every short-block width with independently generated, exactly
// representable power-of-two scales. Also check zero groups and residuals.
void magic_xmx(IdeogramDevice& gpu, std::mt19937& rng) {
    auto& l=gpu.l0_;
    auto* a=gpu.a;
    auto* h=reinterpret_cast<float*>(gpu.h);
    auto* t=reinterpret_cast<float*>(gpu.qkv);
    const auto pack=gpu.kernel("id46_xmx_pack");
    const auto unpack=gpu.kernel("id46_xmx_unpack");
    const auto act=gpu.kernel("id46_xmx_act");
    const auto bf=gpu.kernel("id46_xmx_bf");
    const auto w8=gpu.kernel("id46_xmx_w8");
    auto sample=[&](int i) {
        const int group=i/128;
        if (group%13==0) return 0.f;
        const int code=i%128==0 ? 127 : int(rng()%63)-31;
        return std::ldexp(float(code),group%3-9);
    };
    for (int k : {4096,12288}) {
        constexpr int n=32;
        std::vector<uint16_t> w(n*k), restored(n*k);
        std::vector<float> x(k*8), expected(8*n), got(8*n), init(8*n);
        const int add=k==12288;
        for (int i=0;i<k*8;i++) x[i]=sample(i);
        for (int i=0;i<n*k;i++) w[i]=f32_to_bf16_rn(sample(i));
        for (int i=0;i<n*8;i++) {
            double dot=init[i]=sample(i+128);
            if (!add) dot=0;
            for (int j=0;j<k;j++)
                dot+=double(x[(i/n)*k+j])*std::bit_cast<float>(uint32_t(w[(i%n)*k+j])<<16);
            expected[i]=float(dot);
        }
        auto* scales=h+n*k/4;
        auto* out=t+8*k;
        auto* tile=a+n*k;
        auto* sx=tile+8*k;
        L0Runtime::DmaUnwindGuard guard(l);
        l.h2d(a,w.data(),w.size()*2);
        l.h2d(t,x.data(),x.size()*4);
        l.launch(pack,n*k/1024,1,1,128,1,1,a,h,scales,k);
        l.launch(unpack,n*k/2048,1,1,256,1,1,h,scales,tile,k);
        l.d2h(restored.data(),tile,w.size()*2);
        l.sync();
        require(restored==w,"interleaved Magic Prompt weights");
        for (int rows=1;rows<=8;rows++) for (int mode=0;mode<3;mode++) {
            const int i8=mode==2;
            l.h2d(out,init.data(),init.size()*4);
            l.launch(act,k/128,1,1,128,1,1,t,tile,sx,k,rows,i8);
            if (mode) l.launch(w8,n/16,1,1,256,1,1,tile,sx,h,scales,out,k,rows,add,i8);
            else l.launch(bf,n/16,1,1,128,1,1,tile,a,out,k,rows,add);
            l.d2h(got.data(),out,got.size()*4);
            l.sync();
            for (int i=0;i<8*n;i++) {
                if (i>=rows*n) require(got[i]==init[i],"XMX output past verification width");
                else require(std::abs(got[i]-expected[i])<0.0002f,"XMX short projection error");
            }
        }
    }

    // Test the causal tail across a tile boundary. A large value in the
    // last position must not affect earlier queries, even at empty splits.
    const auto attn=gpu.kernel("id46_xmx_attention");
    const auto merge=gpu.kernel("id46_magic_merge");
    for (int past : {0,15,129,509,1022}) {
        const int rows=8, count=past+rows;
        std::vector<uint16_t> q(rows*4096), k(count*1024), v(k.size());
        for (size_t i=0;i<q.size();i++) q[i]=f32_to_bf16_rn(sample(i));
        for (size_t i=0;i<k.size();i++) {
            k[i]=f32_to_bf16_rn(sample(i));
            v[i]=f32_to_bf16_rn(i/1024==size_t(count-1)?2.f:sample(i));
        }
        std::vector<float> got(q.size()), ref(got.size());
        L0Runtime::DmaUnwindGuard guard(l);
        auto* keys=a+q.size();
        auto* values=keys+k.size();
        l.h2d(a,q.data(),q.size()*2);
        l.h2d(keys,k.data(),k.size()*2);
        l.h2d(values,v.data(),v.size()*2);
        for (int draft : {0,1}) {
            l.launch(attn,32,32,1,16,1,1,a,keys,values,h,past,rows,draft);
            l.launch(merge,32,rows,1,16,1,1,h,t,32);
            l.d2h(got.data(),t,got.size()*4);
            for (int i=0;i<rows;i++) {
                l.launch(attn,32,32,1,16,1,1,a+i*4096,keys,values,h,draft?count-1:past+i,1,draft);
                l.launch(merge,32,1,1,16,1,1,h,t+i*4096,32);
            }
            l.d2h(ref.data(),t,ref.size()*4);
            l.sync();
            require(got==ref,"XMX verification differs from scalar attention");
            auto expand=[](uint16_t b) { return std::bit_cast<float>(uint32_t(b)<<16); };
            for (int i=0;i<rows;i++) for (int head : {0,7,31}) {
                double sum=0, denom=0;
                const int offset=(i*32+head)*128;
                for (int j=0;j<(draft?count:past+i+1);j++) {
                    const int base=j*1024+(head/4)*128;
                    double dot=0;
                    for (int d=0;d<128;d++) dot+=expand(q[offset+d])*expand(k[base+d]);
                    const double p=std::exp(dot/std::sqrt(128.0));
                    sum+=p*expand(v[base+37]);
                    denom+=p;
                }
                require(std::abs(got[offset+37]-sum/denom)<0.004,"BF16 attention vs CPU");
            }
        }
    }
}

// Rows in the two layouts contain identical BF16 values. Test the actual
// importer followed by both GEMMs, so independent layout bugs cannot cancel.
void check_projection(IdeogramDevice& gpu, int n, int k, int rows, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto convert = gpu.kernel("id46_convrot");
    const auto project = gpu.kernel("id46_packed_gemm");
    const size_t count = size_t(n)*k, outputs = size_t(rows)*n;
    constexpr size_t arena = size_t(5400)*hidden;
    require(n%512 == 0 && k%256 == 0 && count <= arena &&
            size_t(rows)*k + 2*outputs <= 3*arena && count+n*sizeof(float) <= 6*arena,
            "projection fixture exceeds device arena");
    std::vector<int8_t> codes(count);
    std::vector<float> factors(n);
    std::vector<uint16_t> input(rows*k), ref(count), packed(count);
    for (auto& v : codes) v = int(rng()%256)-128;
    for (auto& v : factors) v = 1e-4f + float(rng()%10000)/3000000;
    for (auto& v : input) v = (rng() & 0x807fu) | ((rng()%16 + 114)<<7);
    input[0] = 0;
    input[1] = 0x8000;
    input[2] = 1;
    auto* scales = gpu.qkv + count/2;
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.qkv, codes.data(), count);
    l0_.h2d(scales, factors.data(), n*sizeof(float));
    l0_.launch(convert, k/256,n,1,16,1,1,gpu.qkv,scales,gpu.a,k);
    l0_.launch(convert, k/256,n/16,1,256,1,1,gpu.qkv,scales,gpu.h,k);
    l0_.d2h(ref.data(), gpu.a, count*2);
    l0_.d2h(packed.data(), gpu.h, count*2);
    l0_.sync();
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < k; ++c)
            require(packed[packed_offset(r,c,k)] == ref[r*k+c], "ConvRot layout mismatch");

    ref.resize(outputs);
    packed.resize(outputs);
    auto* y = gpu.qkv + input.size();
    auto* z = y + outputs;
    l0_.h2d(gpu.qkv, input.data(), input.size()*2);
    if (rows < 128)
        l0_.launch(gpu.mm,n/64,(rows+63)/64,1,128,1,1,gpu.qkv,gpu.a,y,rows,n,k);
    else
        l0_.launch(gpu.wide,n/512,(rows+127)/128,1,512,1,1,gpu.qkv,gpu.a,y,rows,n,k,16);
    l0_.launch(project,n/512,(rows+127)/128,1,512,1,1,gpu.qkv,gpu.h,z,rows,n,k);
    l0_.d2h(ref.data(), y, outputs*2);
    l0_.d2h(packed.data(), z, outputs*2);
    l0_.sync();
    require(packed == ref, "packed GEMM mismatch");
    const auto tall = gpu.kernel("id46_packed_tall");
    for (auto& v : packed) v = ~v;
    l0_.h2d(z, packed.data(), outputs*2);
    l0_.launch(tall,n/256,(rows+255)/256,1,512,1,1,gpu.qkv,gpu.h,z,rows,n,k);
    l0_.d2h(packed.data(), z, outputs*2);
    l0_.sync();
    require(packed == ref, "tall packed GEMM mismatch");
}

void rotation(IdeogramDevice& gpu, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto original = gpu.kernel("id46_qk_rope");
    const auto blocked = gpu.kernel("id46_qk_rope_block");
    constexpr int rows = 131, n = rows*3*hidden;
    static_assert(n <= 5400*hidden && n+512+rows*512 <= 3*5400*hidden);
    std::vector<uint16_t> input(n + 512), ref(n), output(n);
    std::vector<float> rope(rows*256);
    for (auto& v : input) v = (rng() & 0x807fu) | ((rng()%16 + 114)<<7);
    for (float& v : rope) v = (int(rng()%20001)-10000)/10000.f;
    auto* q = gpu.qkv + n;
    auto* k = q + 256;
    auto* cs = k + 256;
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.qkv, input.data(), input.size()*2);
    l0_.h2d(cs, rope.data(), rope.size()*4);
    l0_.d2d(gpu.a, gpu.qkv, n*2);
    l0_.launch(original,rows,18,2,16,1,1,gpu.qkv,q,k,cs);
    l0_.launch(blocked,rows*36,1,1,16,1,1,gpu.a,q,k,cs);
    l0_.d2h(ref.data(), gpu.qkv, n*2);
    l0_.d2h(output.data(), gpu.a, n*2);
    l0_.sync();
    require(output == ref, "Q/K rotation or untouched V mismatch");

    // Compare the entire padded Q/K planes and their FP32 scales. The
    // fused kernel must leave input rows intact for the BF16 V reads.
    constexpr int pitch = (rows+15)&~15, bytes = pitch*18*130*4;
    std::vector<uint8_t> expected(bytes), actual(bytes);
    L0Runtime::DmaUnwindGuard packing_guard(l0_);
    for (int staged : {0,1}) {
        l0_.h2d(gpu.a,ref.data(),n*2);
        l0_.launch(gpu.kernel("id46_pack_qk"),pitch/16,18,1,256,1,1,gpu.a,gpu.h,rows,staged);
        l0_.d2h(expected.data(),gpu.h,bytes);
        l0_.h2d(gpu.a,input.data(),n*2);
        l0_.launch(gpu.kernel("id46_rotate_pack_qk"),pitch*36,1,1,16,1,1,gpu.a,q,k,cs,gpu.h,rows,staged);
        l0_.d2h(actual.data(),gpu.h,bytes);
        l0_.d2h(output.data(),gpu.a,n*2);
        l0_.sync();
        require(actual == expected, "fused Q/K rotation and quantization mismatch");
        require(std::equal(output.begin(),output.end(),input.begin()), "QKV changed during fused packing");
    }
}

void attention(IdeogramDevice& gpu, int rows, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto shared = gpu.kernel("id46_attention_slm");
    require(rows > 0 && rows <= 5400, "attention fixture exceeds device arena");
    const size_t count = size_t(rows)*hidden;
    std::vector<uint16_t> input(3*count), ref(count), output(count);
    for (auto& v : input) v = (rng() & 0x807fu) | ((rng()%10 + 119)<<7);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.qkv, input.data(), input.size()*2);
    l0_.launch(gpu.attention,(rows+127)/128,18,1,256,1,1,gpu.qkv,gpu.a,rows);
    l0_.launch(shared,(rows+127)/128,18,1,256,1,1,gpu.qkv,gpu.h,rows);
    l0_.d2h(ref.data(), gpu.a, count*2);
    l0_.d2h(output.data(), gpu.h, count*2);
    l0_.sync();
    require(output == ref, "shared attention mismatch");
    const auto fast = gpu.kernel("id46_attention_speed");
    l0_.launch(fast,(rows+255)/256,18,1,512,1,1,gpu.qkv,gpu.h,rows);
    l0_.d2h(output.data(), gpu.h, count*2);
    l0_.sync();
    require(compare(output,ref).relative_l2 < 0.001, "speed attention drift");
    // Also cover partial groups and both sides of the 16-key tile boundary
    // for the long-context kernel, independent of the production crossover.
    if (rows==1 || rows==127 || rows==128 || rows==129 || rows==4096 || rows==5149) {
        const auto pack = gpu.kernel("id46_pack_qk");
        const auto i8 = gpu.kernel("id46_attention_i8");
        const size_t bytes = size_t((rows+15)&~15)*18*130*4;
        std::vector<int8_t> packed(bytes);
        auto* scratch = l0_.alloc_device(bytes);
        l0_.launch(pack,(rows+15)/16,18,1,256,1,1,gpu.qkv,scratch,rows,1);
        l0_.launch(i8,(rows+255)/256,18,1,512,1,1,gpu.qkv,gpu.h,rows,scratch);
        l0_.d2h(output.data(),gpu.h,count*2);
        l0_.sync();
        require(compare(output,ref).relative_l2 < 0.02, "staged attention drift");
        l0_.launch(pack,(rows+15)/16,18,1,256,1,1,gpu.qkv,scratch,rows,0);
        l0_.launch(i8,(rows+255)/256,18,1,512,1,1,gpu.qkv,gpu.h,rows,scratch);
        l0_.d2h(packed.data(),scratch,bytes);
        l0_.d2h(output.data(),gpu.h,count*2);
        l0_.sync();
        // Check the scale and byte order independently, including replicated
        // tail rows that are masked by the attention kernel.
        for (int h : {0, 9, 17}) for (int k : {0,1}) {
            const int pitch = (rows+15)&~15;
            const size_t base = size_t(h)*pitch*130*4;
            for (int r : {0,rows/2,rows-1,pitch-1}) {
                const auto* src = input.data()+(3*std::min(r,rows-1)+k)*hidden+h*256;
                const auto* dst = packed.data()+base+(k*pitch+r)*256;
                float scale;
                std::memcpy(&scale,packed.data()+base+((128+k)*pitch+r)*4,4);
                float expected = 1e-12f;
                for (int d=0; d<256; ++d)
                    expected = std::max(expected,std::abs(from_bf16(src[d])));
                expected /= 127.f;
                require(scale == expected, "wrong attention vector scale");
                for (int d=0; d<256; ++d)
                    require(dst[d] == std::nearbyint(from_bf16(src[d])/expected), "wrong attention byte");
            }
        }
        const auto error = compare(output,ref).relative_l2;
        require(error < 0.02, "INT8 attention drift");
        // Exercise both halves of a 32-key panel, including inactive lanes.
        const int vp = (rows+31)&~31;
        const size_t vbytes = size_t(hidden)*(vp+4*(1+(rows+255)/256));
        std::vector<int8_t> v(vbytes);
        auto* panel = l0_.alloc_device(vbytes);
        l0_.launch(gpu.kernel("id46_v_peaks"),(rows+255)/256,18,1,256,1,1,gpu.qkv,panel,rows);
        l0_.launch(gpu.kernel("id46_v_scales"),1,18,1,256,1,1,panel,rows);
        l0_.launch(gpu.kernel("id46_pack_v"),vp/32,18,1,256,1,1,gpu.qkv,panel,rows);
        l0_.launch(gpu.kernel("id46_attention_qkv"),(rows+127)/128,18,1,256,1,1,
                   scratch,panel,gpu.qkv,rows);
        l0_.d2h(v.data(),panel,vbytes);
        l0_.d2h(output.data(),gpu.qkv,count*2);
        l0_.sync();
        l0_.free_device(scratch,bytes);
        l0_.free_device(panel,vbytes);
        for (int c : {0, 15, 16, 255, 256, 2331, hidden-1}) {
            auto value = [&](int r) { return from_bf16(input[(3*r+2)*hidden+c]); };
            float peak = 1e-12f;
            for (int r=0; r<rows; ++r) peak = std::max(peak,std::abs(value(r)));
            float scale;
            std::memcpy(&scale,v.data()+vp*hidden+c*4,4);
            require(scale == peak/127.f, "wrong V channel scale");
            for (int t=0; t<vp; t+=32) {
                float residual = 0;
                for (int i=0; i<32; ++i) {
                    const int r = t + i/2 + i%2*16;
                    const int offset = (c/256*vp+t)*256 + c%256/16*512 +
                                       i/4*64 + c%16*4 + i%4;
                    float u = r<rows ? value(r)*(1.f/scale)+residual : 0.f;
                    float expected = std::nearbyint(std::clamp(u,-127.f,127.f));
                    residual = u-expected;
                    require(v[offset] == expected, "wrong V interleave or padding");
                }
            }
        }
        const auto drift = compare(output,ref).relative_l2;
        require(drift < 0.05, "INT8 QKV attention drift");
    }
}

// Uniform scores give every key the largest weight. At 70,001 positions
// a fixed 254 x 127 product would overflow signed INT32. Submit one query
// workgroup and one head to keep this linear in the sequence length.
void attention_accumulator(IdeogramDevice& gpu) {
    constexpr int n = 70001, pitch = (n+15)&~15, vp = (n+31)&~31;
    static_assert(254LL*127*n > 2147483647);
    auto& rt = gpu.l0_;
    std::vector<uint32_t> zeros(130*pitch);
    std::vector<uint32_t> panel(64*vp);
    for (size_t i=0; i<panel.size(); ++i)
        panel[i] = i%2 ? 0x81818181u : 0x7f7f7f7fu;
    std::vector<float> scales(256,1.f);
    std::vector<uint16_t> output(128*hidden);
    constexpr size_t offset = size_t(vp)*hidden, bytes = offset+256*sizeof(float);
    auto* v = static_cast<uint8_t*>(rt.alloc_device(bytes));
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.h2d(gpu.qkv,zeros.data(),zeros.size()*4);
    rt.h2d(v,panel.data(),panel.size()*4);
    rt.h2d(v+offset,scales.data(),scales.size()*4);
    rt.launch(gpu.kernel("id46_attention_qkv"),1,1,1,256,1,1,gpu.qkv,v,gpu.a,int(n));
    rt.d2h(output.data(),gpu.a,output.size()*2);
    rt.sync();
    rt.free_device(v,bytes);
    for (int r=0; r<128; ++r)
        for (int c=0; c<256; ++c)
            require(from_bf16(output[r*hidden+c]) == (c%2 ? -127.f : 127.f), "INT8 attention overflow");
}

// All 65,280 finite BF16 encodings, including subnormals and both zeros.
// A unit up projection isolates SiLU in the original SwiGLU kernel.
void silu_values(IdeogramDevice& gpu) {
    auto& l0_ = gpu.l0_;
    constexpr int entries = 1 << 16;
    std::vector<uint16_t> gate(entries), one(entries,0x3f80), table(entries);
    for (int i = 0; i < entries; ++i) gate[i] = uint16_t(i);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.a,gate.data(),entries*2);
    l0_.h2d(gpu.h,one.data(),entries*2);
    l0_.launch(gpu.swiglu,entries/256,1,1,256,1,1,gpu.a,gpu.h);
    l0_.d2h(gate.data(),gpu.a,entries*2);
    l0_.d2h(table.data(),gpu.silu_table(),entries*2);
    l0_.sync();
    for (int i = 0; i < entries; ++i)
        if ((i & 0x7f80) != 0x7f80)
            require(table[i] == gate[i], "SiLU table mismatch");
}

// Ten 256-channel groups exercise a partial final panel. The reference uses
// row-major Qwen GEMMs so a flaw in the shared packed helper cannot cancel.
void packed_swiglu(IdeogramDevice& gpu, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto fused = gpu.kernel("id46_packed_swiglu");
    constexpr int n = 2560, k = hidden, max_rows = 129;
    static_assert(2*n*k <= 5400*hidden && max_rows*(k+3*n) <= 3*5400*hidden);
    std::vector<uint16_t> input(max_rows*k), gate(n*k), up(n*k), ref(max_rows*n), output(max_rows*n);
    std::vector<uint16_t> packed(2*n*k);
    for (auto* values : {&input,&gate,&up})
        for (auto& v : *values) v = (rng() & 0x807fu) | ((rng()%12 + 114)<<7);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < k; ++c) {
            packed[packed_offset(r,c,k)] = gate[r*k+c];
            packed[n*k+packed_offset(r,c,k)] = up[r*k+c];
        }
    auto* g = gpu.qkv + input.size();
    auto* u = g + ref.size();
    auto* y = u + ref.size();
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.qkv, input.data(), input.size()*2);
    l0_.h2d(gpu.a, gate.data(), gate.size()*2);
    l0_.h2d(gpu.a+n*k, up.data(), up.size()*2);
    l0_.h2d(gpu.h, packed.data(), packed.size()*2);
    for (int rows : {1,64,127,128,max_rows}) {
        const int tiles = (rows+127)/128, count = rows*n;
        l0_.launch(gpu.wide,n/512,tiles,1,512,1,1,gpu.qkv,gpu.a,g,rows,n,k,16);
        l0_.launch(gpu.wide,n/512,tiles,1,512,1,1,gpu.qkv,gpu.a+n*k,u,rows,n,k,16);
        l0_.launch(gpu.swiglu,count/256,1,1,256,1,1,g,u);
        l0_.d2d(y,u,count*2);
        l0_.launch(fused,n/256,tiles,1,512,1,1,gpu.qkv,gpu.h,gpu.h+n*k,y,rows,n,k,gpu.silu_table());
        l0_.d2h(ref.data(), g, count*2);
        l0_.d2h(output.data(), y, count*2);
        l0_.sync();
        require(std::equal(ref.begin(),ref.begin()+count,output.begin()), "packed SwiGLU mismatch");
    }
}

void norm_bridge(IdeogramDevice& gpu, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto bridge = gpu.kernel("id46_norm_bridge");
    const auto joined = gpu.kernel("id46_norm_quant");
    const auto quant = gpu.kernel("h256_quant3");
    constexpr int rows = 131, count = rows*hidden;
    static_assert(4*count + 7*hidden <= 3*5400*hidden);
    std::vector<uint16_t> input(2*count+7*hidden), ref(2*count), output(2*count);
    for (auto& v : input) v = (rng() & 0x807fu) | ((rng()%12 + 117)<<7);
    std::fill_n(input.begin(), hidden, 0); // exercise the RMS epsilon
    auto* src = gpu.qkv;
    auto* residual = src + count;
    auto* mod = residual + count;
    auto* post = mod + 5*hidden;
    auto* pre = post + hidden;
    L0Runtime::DmaUnwindGuard guard(l0_);
    for (int gate : {1,3}) for (int prepared : {0,1}) {
        // The last gate of a block is followed by the next block's first scale.
        l0_.h2d(src, input.data(), input.size()*2);
        l0_.launch(gpu.norm,rows,1,1,256,1,1,src,post,mod,residual,gpu.h,gate+4*prepared);
        l0_.launch(gpu.norm,rows,1,1,256,1,1,gpu.h,pre,mod+(gate==3 ? 4*hidden : 0),
                   gpu.h,gpu.a,(gate==3 ? 0 : 2)+4*prepared);
        l0_.d2h(ref.data(), gpu.h, count*2);
        l0_.d2h(ref.data()+count, gpu.a, count*2);
        // Separate outputs, in-place residual, then both inputs overwritten.
        for (int alias : {0,1,2}) {
            auto* h = alias ? residual : pre + hidden;
            auto* a = alias==2 ? src : pre + hidden + count;
            l0_.h2d(src, input.data(), 2*count*2);
            if (h != residual) l0_.d2d(h,residual,count*2);
            if (a != src) l0_.d2d(a,src,count*2);
            l0_.launch(bridge,rows,1,1,256,1,1,src,post,mod+gate*hidden,residual,h,pre,a,prepared);
            l0_.d2h(output.data(), h, count*2);
            l0_.d2h(output.data()+count, a, count*2);
            l0_.sync();
            require(output == ref, "fused residual or pre-norm mismatch");
            if (prepared && alias < 2) {
                // Reference and joined outputs both include row scales.
                std::vector<uint8_t> expected(count+rows*4), actual(count+rows*4);
                L0Runtime::DmaUnwindGuard quant_guard(l0_);
                auto* scales = gpu.h + count/2;
                projection::quantize_h256x3(l0_, quant, a, gpu.h, scales, rows, hidden);
                l0_.d2h(expected.data(),gpu.h,expected.size());
                l0_.h2d(src,input.data(),2*count*2);
                l0_.launch(joined,rows,1,1,256,1,1,src,post,mod+gate*hidden,residual,h,pre,gpu.h,scales);
                l0_.d2h(actual.data(),gpu.h,actual.size());
                l0_.d2h(output.data(),h,count*2);
                l0_.sync();
                require(output == ref && actual == expected, "fused norm or INT8 scale mismatch");
            }
        }
    }
}

void encoder_attention_layout(IdeogramDevice& gpu) {
    auto& rt = gpu.l0_;
    const auto attention = gpu.kernel("id46_enc_attention");
    for (int rows : {80, 160, 2000}) {
        const EncoderLayout layout(rows, 9728);
        const size_t count = size_t(rows) * 4096;
        require(layout.q >= count, "Q aliases the attention output");
        DeviceBuffer scratch(rt, layout.gate * sizeof(float)), separate(rt, count * sizeof(float));
        auto* x = scratch.get<float>();
        auto* q = x + layout.q;
        auto* k = x + layout.k;
        auto* v = x + layout.v;
        std::vector<float> input(layout.gate - layout.q), expected(count), actual(count), after(count);
        for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i % 113) - 56) / 128.f;
        L0Runtime::DmaUnwindGuard drain(rt);
        rt.h2d(q, input.data(), input.size() * sizeof(float));
        for (auto* dest : {separate.get<float>(), x})
            rt.launch(attention, 32, rows, 1, 16, 1, 1, q, k, v, dest, -(rows - 7));
        rt.d2h(expected.data(), separate.get(), count * sizeof(float));
        rt.d2h(actual.data(), x, count * sizeof(float));
        rt.d2h(after.data(), q, count * sizeof(float));
        rt.sync();
        require(expected == actual && std::equal(after.begin(), after.end(), input.begin()),
                "FLUX.3 Qwen attention output or query changed");
    }
    std::cout << "PASS disjoint Qwen attention workspace at 80, 160 and 2000 rows\n";
}

void encoder_panel(IdeogramDevice& gpu, int k, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto tiled = gpu.kernel("id46_enc_linear_tiled");
    const auto panel = gpu.kernel("id46_enc_linear_panel");
    constexpr int n = 768, max_rows = 386;
    require((k == 4096 || k == 12288) && max_rows*k*2 <= 5400*hidden &&
            n*k+n*4 <= 6*5400*hidden && 4*(max_rows+3)*n <= 5400*hidden,
            "encoder fixture exceeds device arena");
    std::vector<int8_t> codes(n*k);
    std::vector<float> x(max_rows*k), scales(n), residual((max_rows+3)*n);
    for (auto& v : codes) v = int(rng()%256)-128;
    for (auto& v : scales) v = 1e-4f + float(rng()%10000)/3000000;
    for (auto* values : {&x,&residual})
        for (auto& v : *values) v = (int(rng()%20000)-10000)/3711.f;
    auto* scale = gpu.qkv + codes.size()/2;
    auto* out = gpu.h + residual.size()*2;
    std::vector<uint32_t> ref(residual.size()), output(residual.size());
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.a, x.data(), x.size()*4);
    l0_.h2d(gpu.qkv, codes.data(), codes.size());
    l0_.h2d(scale, scales.data(), scales.size()*4);
    for (int rows : {1,4,15,max_rows}) for (int add : {0,1}) {
        const int tiles = (rows+3)/4, count = (rows+3)*n; // include three untouched guard rows
        l0_.h2d(gpu.h, residual.data(), count*4);
        l0_.d2d(out,gpu.h,count*4);
        l0_.launch(tiled,n/32,tiles,1,64,1,1,gpu.a,gpu.qkv,scale,gpu.h,k,add,rows);
        l0_.launch(panel,8*tiles,n/256,1,64,1,1,gpu.a,gpu.qkv,scale,out,k,add,rows);
        l0_.d2h(ref.data(), gpu.h, count*4);
        l0_.d2h(output.data(), out, count*4);
        l0_.sync();
        require(std::equal(ref.begin(),ref.begin()+count,output.begin()), "encoder panel mismatch");
    }
}

// Verify the quantized computation against integer arithmetic, independently
// of the BF16 path. Row zero is silent. Each other row stresses a different
// H256 group, including the last panel of each triple.
template<int k>
void check_w8a8(IdeogramDevice& gpu, const char* dir, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto quant = gpu.kernel("h256_quant3");
    const auto pack = gpu.kernel("id46_qkv_pack16");
    const auto tiers = l0_.load_module(dir, "qwen4_i8_tiers");
    const auto prefill = l0_.get_kernel(tiers, "qwen4_i8_row_w8a8_prefill");
    constexpr int samples = 1+k/256, n = 512;
    // Cover every 64-row slice of the 512-thread down tile and a second
    // workgroup with a single valid row. Reuse the CPU H256 samples.
    constexpr int rows = k == ffn ? 257 : samples;
    std::vector<uint16_t> input(rows*k), output(rows*n);
    std::vector<int8_t> weights(n*k), vnni(n*k), ref(rows*k), codes(rows*k);
    std::vector<float> scales(n), expected(rows), actual(rows);
    for (auto& v : weights) v = int(rng()%256)-128;
    for (auto& v : scales) v = 1e-4f + float(rng()%10000)/3000000;
    for (int r = 1; r < samples; ++r) {
        int rotated[k] = {}, peak = 0;
        for (int base = 0; base < k; base += 256) {
            const int range = base/256 == r-1 ? 48 : 6;
            for (int i = 0; i < 256; ++i) {
                // Exact BF16 multiples of 1/64. One odd numerator per group
                // gives an odd peak, excluding halfway cases in INT8 rounding.
                const int v = 2*(int(rng()%(2*range+1))-range) + (i == 0);
                input[r*k+base+i] = f32_to_bf16_rn(v/64.f);
                for (int j = 0; j < 256; ++j) {
                    const unsigned x = i ^ j;
                    rotated[base+j] += std::popcount(x & (x>>1) & 0x55u)%2 ? -v : v;
                }
            }
        }
        for (int v : rotated) peak = std::max(peak,std::abs(v));
        expected[r] = peak/(64.f*16*127);
        for (int j = 0; j < k; ++j) {
            const int q = (127*std::abs(rotated[j])+peak/2)/peak;
            ref[r*k+j] = rotated[j] < 0 ? -q : q;
        }
    }
    for (int r = samples; r < rows; ++r) {
        const int from = r % samples;
        std::copy_n(input.data()+from*k,k,input.data()+r*k);
        std::copy_n(ref.data()+from*k,k,ref.data()+r*k);
        expected[r] = expected[from];
    }
    static_assert(n*k+2*n <= 5400*hidden && rows*(k+k/2+2) <= 5400*hidden);
    auto* a8 = gpu.a + rows*k;
    auto* sx = a8 + rows*k/2;
    auto* packed = gpu.h + n*k/2;
    auto* sw = packed + n*k/2;
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.a, input.data(), input.size()*2);
    l0_.h2d(gpu.h, weights.data(), weights.size());
    l0_.h2d(sw, scales.data(), n*4);
    projection::quantize_h256x3(l0_, quant, gpu.a, a8, sx, rows, k);
    l0_.launch(pack,k/256,n/16,1,128,1,1,gpu.h,packed,k);
    const auto activated = l0_.get_kernel(tiers, "qwen4_i8_row_w8a8_gelu");
    for (int tile : {128, 256})
        check_activation(gpu, gpu.qkv, rows * n, [&](uint16_t* out, const uint16_t* lut) {
            if (lut)
                l0_.launch(activated, n/256, (rows+tile-1)/tile, 1, 2*tile, 1, 1,
                           a8, sx, packed, sw, out, rows, n, k, lut);
            else
                l0_.launch(prefill, n/256, (rows+tile-1)/tile, 1, 2*tile, 1, 1,
                           a8, sx, packed, sw, out, rows, n, k);
        });
    l0_.launch(prefill,n/256,(rows+127)/128,1,256,1,1,a8,sx,packed,sw,gpu.qkv,rows,n,k);
    if constexpr (k == ffn) {
        std::vector<uint16_t> both(rows*n*2);
        L0Runtime::DmaUnwindGuard wide_guard(l0_);
        l0_.launch(prefill,n/256,(rows+255)/256,1,512,1,1,a8,sx,packed,sw,gpu.qkv+rows*n,rows,n,k);
        l0_.d2h(both.data(),gpu.qkv,both.size()*2);
        l0_.sync();
        require(std::equal(both.begin(),both.begin()+rows*n,both.begin()+rows*n), "INT8 down tile mismatch");
    }
    if constexpr (k == hidden) {
        // Compare both 128-column halves of the combined projection to
        // standalone gate, up and SiLU. Include zero input and a row tail.
        const auto gu = gpu.kernel("id46_gu_w8");
        auto* combined = gpu.qkv + rows*n;
        l0_.launch(gu,n/2/128,(rows+127)/128,1,256,1,1,a8,sx,packed,sw,packed+n*k/4,sw+n,combined,rows,n/2,k,gpu.silu_table());
        auto* single = combined + rows*n/2;
        for (int i = 0; i < 2; ++i)
            l0_.launch(prefill,1,(rows+127)/128,1,256,1,1,a8,sx,packed+i*n*k/4,sw+i*n,
                       single+i*rows*n/2,rows,n/2,k);
        l0_.launch(gpu.swiglu,rows*n/2/256,1,1,256,1,1,single,single+rows*n/2);
        std::vector<uint16_t> both(rows*n);
        L0Runtime::DmaUnwindGuard read_guard(l0_);
        l0_.d2h(both.data(),combined,both.size()*2);
        l0_.sync();
        require(std::equal(both.begin(),both.begin()+rows*n/2,both.begin()+rows*n/2), "INT8 gate/up fusion mismatch");
    }
    l0_.d2h(codes.data(), a8, codes.size());
    l0_.d2h(actual.data(), sx, rows*4);
    l0_.d2h(vnni.data(), packed, vnni.size());
    l0_.d2h(output.data(), gpu.qkv, output.size()*2);
    l0_.sync();
    require(codes == ref && actual == expected, "W8A8 H256 activation or scale mismatch");
    for (int c = 0; c < n; ++c) {
        for (int j = 0; j < k; ++j)
            require(vnni[(c/16)*16*k+(j/4)*64+(c%16)*4+j%4] == weights[c*k+j], "W8A8 VNNI mismatch");
        for (int r = 0; r < rows; ++r) {
            int dot = 0;
            for (int j = 0; j < k; ++j) dot += int(ref[r*k+j])*weights[c*k+j];
            require(output[r*n+c] == f32_to_bf16_rn(dot*expected[r]*scales[c]), "W8A8 dot mismatch");
        }
    }
}
}

// An all-ones weight matrix is invariant under VNNI packing. Exercise the
// shortest legal K loop and one additional iteration, including a row tail.
static void short_w8a8(IdeogramDevice& gpu, const char* dir) {
    auto& rt = gpu.l0_;
    const auto kernel = rt.get_kernel(rt.load_module(dir, "qwen4_i8_tiers"), "qwen4_i8_row_w8a8_prefill");
    constexpr int m = 129, n = 256;
    for (int k : {64, 128}) {
        std::vector<int8_t> ones(n * k, 1);
        std::vector<float> scales(n, 1.f);
        std::vector<uint16_t> result(m * n);
        L0Runtime::DmaUnwindGuard drain(rt);
        auto* scale = gpu.a + n * k / 2;
        rt.h2d(gpu.a, ones.data(), ones.size());
        rt.h2d(gpu.h, ones.data(), ones.size());
        rt.h2d(scale, scales.data(), scales.size() * sizeof(float));
        projection::w8a8(rt, kernel, gpu.a, scale, gpu.h, scale, gpu.qkv, m, n, k);
        rt.d2h(result.data(), gpu.qkv, result.size() * sizeof(uint16_t));
        rt.sync();
        for (auto v : result) require(v == f32_to_bf16_rn(float(k)), "short W8A8 projection");
    }
}

int main(int argc, char** argv) try {
    const bool q8 = argc == 3 && std::string(argv[2]) == "--qkv-w8a8";
    require(argc == 2 || q8, "usage: test_imagegen_layout_gpu KERNEL_DIR [--qkv-w8a8]");
    static_assert(!IdeogramDevice::staged_range(8191) && IdeogramDevice::staged_range(8192));
    static_assert(IdeogramDevice::staged_range(16383) && !IdeogramDevice::staged_range(16384));
    IdeogramDevice gpu(5400,argv[1]);
    auto rejects = [](auto call) {
        try { call(); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Invalid projection dimensions accepted");
    };
    for (auto [rows, cols, k] : {std::array{1,256,32}, {1,256,96}, {0,256,64}, {1,0,64}, {1,128,64}})
        rejects([&] { projection::w8a8(gpu.l0_, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, rows, cols, k); });
    for (auto [rows, cols, k] : {std::array{1,512,31}, {1,256,32}, {0,512,32}, {4096,128,32}})
        rejects([&] { projection::packed_bf16(gpu.l0_, nullptr, nullptr, nullptr, nullptr, nullptr,
                                              rows, cols, k, 128); });
    rejects([&] { gpu.gemm(gpu.a, gpu.h, gpu.qkv, 64, 64, 31); });
    const auto quant = gpu.kernel("h256_quant3");
    for (int k : {0, 32, 64, 96, 128, 767, 769, 17 * 768}) {
        try {
            projection::quantize_h256x3(gpu.l0_, quant, gpu.a, gpu.h, gpu.qkv, 1, k);
            throw std::runtime_error("invalid triple-panel width accepted");
        } catch (const std::invalid_argument&) {}
    }
    if (q8) short_w8a8(gpu, argv[1]);
    anima_project_heads(gpu,argv[1]);
    anima_attention(gpu,argv[1]);
    std::cout << "PASS Anima BF16 RoPE, grouped causal, adapter, cross and image attention\n";
    numeric_edges(gpu);
    vae_normalization(gpu);
    vae_convolution(gpu);
    std::cout << "PASS 3 VAE normalization widths and 5 direct VAE convolutions against explicit BF16 projections\n";
    flux_paired_mask(gpu);
    flux_reference(gpu);
    flux_update(gpu);
    std::cout << "PASS FLUX packed reference attention and fused residual quantization\n";
    cache_probe(gpu);
    std::cout << "PASS first-block cache probe with caption and uneven patches\n";
    middle_residual(gpu);
    std::cout << "PASS BF16 middle-block residual capture and reuse\n";
    encoder_attention_layout(gpu);
    silu_values(gpu);
    attention_accumulator(gpu);
    std::cout << "PASS long INT8 attention accumulator limits\n";
    std::mt19937 magic_rng(1977);
    magic_decode(gpu,magic_rng);
    magic_xmx(gpu,magic_rng);
    std::cout << "PASS 48 XMX projections and 10 causal/bidirectional BF16 attention comparisons\n";
    std::cout << "PASS 5 Magic Prompt split attention lengths and both INT8 projection widths\n";
    for (unsigned seed : {481u,1349u}) {
        std::mt19937 rng(seed);
        for (int m : {1,63,64,127,128,129,2077})
            check_projection(gpu,512,12288,m,rng);
        check_projection(gpu,4608,4608,4125,rng);
        check_projection(gpu,12288,256,129,rng);
        for (int m : {1,17,127,128,129,597,598,767,768,769,800,4095,4096,4125,5149})
            attention(gpu,m,rng);
        rotation(gpu,rng);
        packed_swiglu(gpu,rng);
        norm_bridge(gpu,rng);
        for (int k : {4096,12288}) encoder_panel(gpu,k,rng);
        if (q8) {
            check_w8a8<hidden>(gpu,argv[1],rng);
            check_w8a8<ffn>(gpu,argv[1],rng);
            check_w8a8<3072>(gpu,argv[1],rng);
            check_w8a8<9216>(gpu,argv[1],rng);
        }
    }
    if (q8) std::cout << "PASS 8 Ideogram and FLUX W8A8 checks (H256, VNNI and scaled integer products)\n";
    std::cout << "PASS 65280 SiLU table values, 18 H256 imports with both projection tiles, 30 attention comparisons (Quality exact, Speed L2 < 0.001), 24 INT8 QK checks (L2 < 0.02), 12 INT8 QKV checks (L2 < 0.05), 2 Q/K rotations, 10 SwiGLU, "
                 "24 residual, 8 fused INT8 norm and pre-norm checks (exact BF16), 32 encoder checks (exact FP32)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
