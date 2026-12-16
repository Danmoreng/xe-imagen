// SPDX-License-Identifier: Apache-2.0
#include "proto_common.hpp"
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen Magic Prompt decode modes.
#include "output.hpp"
#include "progress.hpp"
#include "magic.hpp"
#include "vram_reserve.hpp"
#include "device_buffer.hpp"
#include "verified.hpp"
#include <optional>
#include "magic_lookup.hpp"
#include "magic_vision.hpp"
#include "magic_prompt.hpp"
#include "condition.hpp"
#include "prompt.hpp"
#include "request.hpp"
#include "plan.hpp"
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <utility>

namespace xe2::imagegen {
namespace {
namespace fs = std::filesystem;
constexpr int width = 4096, kv = 1024, inner = 12288, vocab = 151936, depth = 36;
constexpr int chunk = 512, max_verify = 8, draft_block = 8;
using Ids = std::vector<int64_t>;
using Position = IdeogramGeometry::Position;
using Vec = std::vector<float>;

// Fold the LoRA into BF16 once. W8 modes then requantize groups of 128
// weights, keeping only a reusable staging panel for multi-token XMX.
// The image conditioning encoder is separate and never sees these weights.
struct Language {
    IdeogramDevice& gpu;
    L0Runtime& l0_;
    const SafetensorsStore& encoder;
    Weights weights;
    ze_kernel_handle_t cvt, cast, add, gemv, rms, rope, attention, swiglu;
    ze_kernel_handle_t split, merge_kv, best;
    static constexpr int partitions = 32;
    const bool split_kv, compact, xmx, int8_activations;
    // The drafter scores an English-heavy vocabulary prefix. The target
    // always verifies against all 151936 IDs, including non-Latin text.
    static constexpr int shortlist = 49152;
    int logits_n = vocab;
    ze_kernel_handle_t xpack, xunpack, xact, xw8, xbf, xattention;
    ze_kernel_handle_t pack8{}, unpack8{}, gemv8{};
    uint16_t* staging = nullptr;
    float *state, *x, *q, *gate, *up, *angles, *logits;
    std::array<DeviceBuffer,depth+3> kv_storage;
    std::array<float*,depth+3> keys{},values{};
    std::array<ze_kernel_handle_t,draft_block+1> batch{},batch8{};
    ze_kernel_handle_t tap{};
    float* taps = nullptr;
    int capacity = 0;
    ImageCache* image_cache = nullptr;
    Language(IdeogramDevice& device, const SafetensorsStore& source, const SafetensorsStore& adapter,
             const MagicOptions& options)
        : gpu(device), l0_(gpu.l0_), encoder(source), split_kv(options.mode!="reference"),
          compact(options.compact_weights()),
          xmx(options.precision()!="legacy"), int8_activations(options.precision()=="w8a8") {
        xattention = l0_.get_kernel(gpu.image,"id46_xmx_attention");
        xpack = l0_.get_kernel(gpu.image,"id46_xmx_pack");
        xunpack = l0_.get_kernel(gpu.image,"id46_xmx_unpack");
        xact = l0_.get_kernel(gpu.image,"id46_xmx_act");
        xw8 = l0_.get_kernel(gpu.image,"id46_xmx_w8");
        xbf = l0_.get_kernel(gpu.image,"id46_xmx_bf");
        best = l0_.get_kernel(gpu.image,"id46_magic_best");
        split = l0_.get_kernel(gpu.image,"id46_magic_split");
        merge_kv = l0_.get_kernel(gpu.image,"id46_magic_merge");
        cvt = l0_.get_kernel(gpu.image,"id46_convrot");
        cast = l0_.get_kernel(gpu.image,"id46_magic_cast");
        add = l0_.get_kernel(gpu.image,"id46_magic_add");
        gemv = l0_.get_kernel(gpu.image,"id46_magic_linear");
        batch[1] = gemv;
        batch[draft_block] = l0_.get_kernel(gpu.image,"id46_draft_b8");
        for (int i=2; i<=4; ++i) {
            batch[i] = l0_.get_kernel(gpu.image,"id46_verify_b"+std::to_string(i));
            batch8[i] = l0_.get_kernel(gpu.image,"id46_verify_i"+std::to_string(i));
        }
        rms = l0_.get_kernel(gpu.image,xmx?"id46_xmx_rms":"id46_enc_rms");
        rope = l0_.get_kernel(gpu.image,"id46_enc_rope");
        attention = l0_.get_kernel(gpu.image,"id46_enc_attention");
        swiglu = l0_.get_kernel(gpu.image,"id46_enc_swiglu");
        auto transpose = l0_.get_kernel(gpu.image,"id46_magic_transpose");
        auto vision = gpu.module("qwen4_vision");
        auto merge = l0_.get_kernel(vision,"vis_gemm_bf16_bias");

        // Reuse the image workspaces as disjoint staging panels. Even the
        // language head is converted in bounded panels below maxMemAllocSize.
        constexpr int panel = inner*width;
        if (compact) {
            pack8 = l0_.get_kernel(gpu.image,"id46_magic_pack8");
            unpack8 = l0_.get_kernel(gpu.image,"id46_magic_unpack8");
            gemv8 = l0_.get_kernel(gpu.image,"id46_magic_linear8");
            batch8[1] = gemv8;
            staging = static_cast<uint16_t*>(l0_.alloc_device(2ULL*panel));
        }
        auto* codes = reinterpret_cast<int8_t*>(gpu.qkv);
        auto* scales = reinterpret_cast<float*>(codes+panel);
        auto* zeros = reinterpret_cast<uint16_t*>(scales+vocab);
        Vec empty(inner);
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(zeros,empty.data(),inner*2);
        l0_.sync();
        auto linear = [&](const std::string& name, int n, int k, bool patch = true) {
            if (options.base_model()) patch = false;
            const auto& sc = tensor(encoder,name+".weight_scale","F32",{n,1});
            const auto& src = tensor(encoder,name+".weight","I8",{n,k});
            const size_t count = size_t(n)*k;
            auto* dst = compact ? staging : static_cast<uint16_t*>(l0_.alloc_device(2*count));
            auto* packed = compact ? static_cast<int8_t*>(l0_.alloc_device(count+count/128*sizeof(float))) : nullptr;
            weights[name] = compact ? static_cast<void*>(packed) : static_cast<void*>(dst);
            auto encode = [&](int first, int rows) {
                auto* factors = reinterpret_cast<float*>(packed+count);
                if (xmx) l0_.launch(xpack,rows*k/(128*8),1,1,128,1,1,dst,packed+first*k,factors+first*k/128,k);
                else l0_.launch(pack8,rows*k/(128*8),1,1,128,1,1,dst,packed+first*k,factors+first*k/128);
            };
            gpu.upload(encoder,sc,scales);
            // The unpatched vocabulary head spans multiple panels. A
            // patched projection must fit in full before adapter merging.
            check(!patch || count <= panel, "Magic Prompt adapter exceeds the staging panel");
            for (int first = 0; first < n; first += panel/k) {
                const int rows = std::min(n-first,panel/k);
                auto part = src;
                part.file_off += size_t(first)*k;
                part.data += size_t(first)*k;
                part.nbytes = size_t(rows)*k;
                gpu.upload(encoder,part,codes);
                l0_.launch(cvt,k/256,rows,1,16,1,1,codes,scales+first,compact ? dst : dst+size_t(first)*k,k);
                if (compact && !patch) encode(first,rows);
            }
            if (!patch) return;
            const auto path = "text_encoders.transformer."+name+".";
            const auto& alpha = tensor(adapter,path+"alpha","F32",{});
            check(view<float>(alpha)[0] == 32.f,"unexpected Magic Prompt adapter alpha");
            auto* a = gpu.a;
            auto* at = a+inner*128;
            auto* b = gpu.h;
            gpu.upload(adapter,tensor(adapter,path+"lora_A.weight","BF16",{128,k}),a);
            gpu.upload(adapter,tensor(adapter,path+"lora_B.weight","BF16",{n,128}),b);
            l0_.launch(transpose,k*128/256,1,1,256,1,1,a,at,k);
            l0_.launch(merge,k/64,n/64,1,128,1,1,b,at,zeros,dst,n,k,128,3);
            if (compact) encode(0,n);
        };
        auto gain = [&](const std::string& name, int size) {
            weights[name] = gpu.upload(encoder,tensor(encoder,name+".weight","BF16",{size}));
        };
        for (int i = 0; i < depth; ++i) {
            const auto p = "model.layers."+std::to_string(i)+".";
            gain(p+"input_layernorm",width);
            gain(p+"post_attention_layernorm",width);
            gain(p+"self_attn.q_norm",128);
            gain(p+"self_attn.k_norm",128);
            linear(p+"self_attn.q_proj",width,width);
            linear(p+"self_attn.k_proj",kv,width);
            linear(p+"self_attn.v_proj",kv,width);
            linear(p+"self_attn.o_proj",width,width);
            linear(p+"mlp.gate_proj",inner,width);
            linear(p+"mlp.up_proj",inner,width);
            linear(p+"mlp.down_proj",width,inner);
        }
        gain("model.norm",width);
        linear("lm_head",vocab,width,false);
        l0_.sync();
        // Float activations, BF16 XMX panels, permanent KV pages by layer.
        state = reinterpret_cast<float*>(gpu.qkv);
        x = state + width*chunk;
        q = x + width*chunk;
        gate = q + width*chunk;
        up = gate + inner*chunk;
        angles = up + inner*chunk;
        logits = angles + 128*chunk;
        static_assert(4*((3*width+2*inner+128)*chunk+max_verify*vocab) < 6*image_rows*hidden);
        static_assert(inner*chunk < image_rows*hidden);
    }

    // Qwen3-VL-8B VelaDraft DFlash. The target's input
    // embeddings and vocabulary head are shared, its KV pages are not.
    void load_draft(const SafetensorsStore& source) {
        tap = l0_.get_kernel(gpu.image,"id46_draft_tap");
        taps = static_cast<float*>(l0_.alloc_device(4ULL*chunk*inner));
        auto load = [&](const std::string& name, Shape shape) {
            const auto t = tensor(source,name+".weight","BF16",shape);
            if (xmx && shape.size()==2) {
                const int n=shape[0], k=shape[1], count=n*k;
                if (!staging) staging=static_cast<uint16_t*>(l0_.alloc_device(2ULL*inner*width));
                gpu.upload(source,t,staging);
                auto* codes=static_cast<int8_t*>(l0_.alloc_device(count+count/128*sizeof(float)));
                l0_.launch(xpack,count/1024,1,1,128,1,1,staging,codes,codes+count,k);
                weights["draft."+name]=codes;
            } else weights["draft."+name]=gpu.upload(source,t);
        };
        load("fc",{width,inner});
        load("hidden_norm",{width});
        load("norm",{width});
        for (int i=0; i<3; ++i) {
            const auto p = "layers."+std::to_string(i)+".";
            load(p+"input_layernorm",{width});
            load(p+"post_attention_layernorm",{width});
            load(p+"self_attn.q_norm",{128});
            load(p+"self_attn.k_norm",{128});
            load(p+"self_attn.q_proj",{width,width});
            load(p+"self_attn.k_proj",{kv,width});
            load(p+"self_attn.v_proj",{kv,width});
            load(p+"self_attn.o_proj",{width,width});
            load(p+"mlp.gate_proj",{inner,width});
            load(p+"mlp.up_proj",{inner,width});
            load(p+"mlp.down_proj",{width,inner});
        }
        l0_.sync();
    }

    // Only the accepted prefix of a verification block is visible to
    // subsequent drafts. Rebuild the speculative tail at the same offset.
    void append_context(int past, int rows) {
        const bool small = rows <= (xmx ? max_verify : 4);
        // The context projection has no residual. Keep it out of state.
        project("draft.fc",taps,q,width,inner,rows,small);
        l0_.launch(rms,rows,1,1,256,1,1,q,weights.at("draft.hidden_norm"),x);
        for (int i=0; i<3; ++i) {
            const auto p = "draft.layers."+std::to_string(i)+".self_attn.";
            auto* k = xmx ? gate : keys[depth+i]+past*kv;
            auto* v = xmx ? up : values[depth+i]+past*kv;
            project(p+"k_proj",x,k,kv,width,rows,small);
            project(p+"v_proj",x,v,kv,width,rows,small,true);
            l0_.launch(rope,8,rows,1,16,1,1,k,weights.at(p+"k_norm"),angles);
            if (xmx) save_kv(depth+i,past,rows,k,v);
        }
    }

    void save_kv(int cache, int past, int rows, float* k, float* v) {
        l0_.launch(cast,rows*kv/256,1,1,256,1,1,k,keys[cache]+past*kv/2,0);
        l0_.launch(cast,rows*kv/256,1,1,256,1,1,v,values[cache]+past*kv/2,0);
    }

    void reserve(int n) {
        check(n <= magic_detail::context_limit,"Magic Prompt context exceeds 32768 tokens");
        if (n <= capacity) return;
        if (image_cache) {
            const uint64_t growth = uint64_t(n-capacity)*kv*(xmx?4:8)*(depth+(taps?3:0));
            image_cache->make_room(l0_.alloc_device_bytes_.load()+growth+(1ULL<<20));
        }
        // Only grow between independent conversations. Old KV contents
        // are never used by the next pass.
        capacity = 0;
        keys.fill(nullptr);
        values.fill(nullptr);
        for (auto& buffer : kv_storage) buffer.reset();
        decltype(kv_storage) staged;
        const int count = depth+(taps?3:0);
        for (int i = 0; i < count; ++i) {
            const int pad = i>=depth ? draft_block : 0;
            staged[i] = DeviceBuffer(l0_,size_t(n+pad)*kv*(xmx?4:8));
        }
        kv_storage = std::move(staged);
        for (int i = 0; i < count; ++i) {
            const int pad = i>=depth ? draft_block : 0;
            keys[i] = kv_storage[i].get<float>();
            values[i] = keys[i]+(n+pad)*kv/(xmx?2:1);
        }
        capacity = n;
    }

    void project(const std::string& name, float* input, float* output, int n, int k, int rows, bool decode, bool reuse = false) {
        auto* w = weights.at(name);
        const bool packed = name.starts_with("draft.") ? xmx : compact;
        if (xmx && (decode || rows==1)) {
            const int parts = packed ? 16 : 8;
            auto* sx=reinterpret_cast<float*>(gpu.a+8*inner);
            const int i8=packed && int8_activations;
            // The input tile is shared by Q/K/V and by gate/up.
            if (!reuse) l0_.launch(xact,k/128,1,1,128,1,1,input,gpu.a,sx,k,rows,i8);
            if (packed) {
                auto* scales=reinterpret_cast<float*>(static_cast<int8_t*>(w)+size_t(name=="lm_head"?vocab:n)*k);
                l0_.launch(xw8,n/16,1,1,parts*16,1,1,gpu.a,sx,w,scales,output,k,rows,int(output==state),i8);
            } else l0_.launch(xbf,n/16,1,1,parts*16,1,1,gpu.a,w,output,k,rows,int(output==state));
            return;
        }
        if (packed) {
            auto* scales = reinterpret_cast<float*>(static_cast<int8_t*>(w)+size_t(n)*k);
            if (decode || rows == 1) {
                l0_.launch(batch8.at(rows),n/4,1,1,64,1,1,input,w,scales,output,k,int(output==state));
                return;
            }
            check(n*k <= inner*width,"invalid Magic Prompt prefill panel");
            if (xmx) l0_.launch(xunpack,n*k/(8*256),1,1,256,1,1,w,scales,staging,k);
            else l0_.launch(unpack8,n*k/(8*256),1,1,256,1,1,w,scales,staging);
            w = staging;
        }
        if (decode || rows == 1) {
            l0_.launch(batch.at(rows),n/4,1,1,64,1,1,input,w,output,k,int(output==state));
            return;
        }
        l0_.launch(cast,rows*k/256,1,1,256,1,1,input,gpu.a,0);
        if (gpu.use_wide && rows >= 128)
            l0_.launch(gpu.wide,n/256,(rows+255)/256,1,512,1,1,gpu.a,w,gpu.h,rows,n,k,8);
        else l0_.launch(gpu.mm,n/64,(rows+63)/64,1,128,1,1,gpu.a,w,gpu.h,rows,n,k);
        l0_.launch(cast,rows*n/256,1,1,256,1,1,output,gpu.h,output==state?2:1);
    }

    struct Token {
        int64_t id;
        Position pos;
        const VisionInput* vision = nullptr;
        int patch = 0;
    };

    // Embeddings for one bounded chunk. Image positions consume one KV
    // slot per merged patch, but advance the text coordinate only by
    // max(grid_height, grid_width), including across chunk boundaries.
    void forward(std::span<const Token> sequence, int past, bool need_logits,
                bool decode = false, int proposals = 0) {
        const bool draft = proposals > 0;
        const int rows = int(sequence.size());
        check(draft ? (decode && rows == draft_block && past <= capacity && proposals < max_verify && taps)
                    : (rows > 0 && rows <= (decode ? max_verify : chunk) && past+rows <= capacity),
              "invalid Magic Prompt block");
        const auto& embedding = tensor(encoder,"model.embed_tokens.weight","I8",{vocab,width});
        const auto s = view<float>(tensor(encoder,"model.embed_tokens.weight_scale","F32",{vocab,1}));
        Vec factors(rows),table(rows*128);
        std::vector<uint8_t> selected(rows*width);
        for (int j = 0; j < rows; ++j) {
            const auto& t = sequence[j];
            check(t.id >= 0 && t.id < vocab,"invalid Magic Prompt token");
            std::memcpy(selected.data()+j*width,embedding.data+t.id*width,width);
            factors[j] = s[t.id];
            for (int i = 0; i < 64; ++i) {
                const auto [c,sine] = qwen_rotary(t.pos,i);
                table[j*128+2*i] = c;
                table[j*128+2*i+1] = sine;
            }
        }
        auto* scale = reinterpret_cast<float*>(gpu.a+chunk*width);
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(gpu.a,selected.data(),selected.size());
        l0_.h2d(scale,factors.data(),rows*4);
        l0_.h2d(angles,table.data(),table.size()*4);
        l0_.sync();
        l0_.launch(cvt,width/256,rows,1,16,1,1,gpu.a,scale,gpu.h,width);
        l0_.launch(cast,rows*width/256,1,1,256,1,1,state,gpu.h,1);
        auto inject = [&](int layer) {
            for (int i = 0; i < rows;) {
                const auto& t = sequence[i];
                if (!t.vision) { ++i; continue; }
                int end = i+1;
                while (end < rows && sequence[end].vision == t.vision) ++end;
                const auto& values = layer < 0 ? t.vision->main : t.vision->deep.at(layer);
                check(values.size() >= size_t(t.patch+end-i)*width,"invalid vision feature buffer");
                const int count = (end-i)*width;
                if (layer < 0) {
                    l0_.h2d(state+i*width,values.data()+t.patch*width,count*4);
                    l0_.sync();
                } else {
                    l0_.h2d(gpu.a,values.data()+t.patch*width,count*4);
                    l0_.sync();
                    l0_.launch(add,count/256,1,1,256,1,1,state+i*width,gpu.a);
                }
                i = end;
            }
        };
        inject(-1);
        for (int layer = 0; layer < (draft ? 3 : depth); ++layer) {
            const int cache = draft ? depth+layer : layer;
            const auto p = (draft ? "draft.layers." : "model.layers.")+std::to_string(layer)+".";
            const auto attn = p+"self_attn.";
            auto* k = xmx ? gate : keys[cache] + past*kv;
            auto* v = xmx ? up : values[cache] + past*kv;
            l0_.launch(rms,rows,1,1,256,1,1,state,weights.at(p+"input_layernorm"),x);
            project(attn+"q_proj",x,q,width,width,rows,decode);
            project(attn+"k_proj",x,k,kv,width,rows,decode,true);
            project(attn+"v_proj",x,v,kv,width,rows,decode,true);
            l0_.launch(rope,32,rows,1,16,1,1,q,weights.at(attn+"q_norm"),angles);
            l0_.launch(rope,8,rows,1,16,1,1,k,weights.at(attn+"k_norm"),angles);
            // Decode projections never use gpu.h. Reuse it for
            // aligned [head, partition, 128 values + 16 stats/pad] tiles.
            static_assert(draft_block*32*partitions*144*sizeof(float) <= 2ULL*image_rows*hidden);
            if (xmx) {
                save_kv(cache,past,rows,k,v);
                l0_.launch(cast,rows*width/256,1,1,256,1,1,q,gpu.a,0);
                const int splits=decode ? partitions : 1;
                auto* scratch=reinterpret_cast<float*>(gpu.h);
                l0_.launch(xattention,32,splits,(rows+7)/8,16,1,1,gpu.a,keys[cache],values[cache],
                           splits>1?scratch:x,past,rows,int(draft));
                if (splits>1) l0_.launch(merge_kv,32,rows,1,16,1,1,scratch,x,splits);
            } else if ((decode || rows == 1) && past >= 64 && split_kv) {
                const int parts = std::min(partitions,(past+1)/4);
                auto* scratch = reinterpret_cast<float*>(gpu.h);
                l0_.launch(split,32,parts,rows,16,1,1,q,keys[cache],values[cache],scratch,
                           draft ? -(past+rows) : past+1);
                l0_.launch(merge_kv,32,rows,1,16,1,1,scratch,x,parts);
            } else l0_.launch(attention,32,rows,1,16,1,1,q,keys[cache],values[cache],x,past);
            project(attn+"o_proj",x,state,width,width,rows,decode);
            l0_.launch(rms,rows,1,1,256,1,1,state,weights.at(p+"post_attention_layernorm"),x);
            project(p+"mlp.gate_proj",x,gate,inner,width,rows,decode);
            project(p+"mlp.up_proj",x,up,inner,width,rows,decode);
            l0_.launch(swiglu,rows*inner/256,1,1,256,1,1,gate,up);
            project(p+"mlp.down_proj",gate,state,width,inner,rows,decode);
            if (layer < 3) inject(layer);
            if (taps && !draft && (layer == 1 || layer == 17 || layer == 33))
                l0_.launch(tap,rows*width/256,1,1,256,1,1,state,taps,(layer-1)/16);
        }
        if (!need_logits) { l0_.sync(); return; }
        const int outputs = draft ? proposals : decode ? rows : 1;
        const int first = draft ? 1 : rows-outputs;
        l0_.launch(rms,outputs,1,1,256,1,1,state+first*width,weights.at(draft?"draft.norm":"model.norm"),x);
        logits_n = draft && xmx ? shortlist : vocab;
        project("lm_head",x,logits,logits_n,width,outputs,true);
    }

    Ids predict(int outputs, const MagicOptions& options, std::mt19937_64& gen) {
        if (options.temperature == 0) {
            // Transfer a few KiB of candidates instead of a full vocabulary per row.
            constexpr int parts = 256;
            struct Winner { int id; float score; };
            static_assert(sizeof(Winner)==8);
            std::vector<Winner> candidates(outputs*parts);
            L0Runtime::DmaUnwindGuard guard(l0_);
            l0_.launch(best,parts,outputs,1,16,1,1,logits,gpu.h,logits_n);
            l0_.d2h(candidates.data(),gpu.h,candidates.size()*sizeof(Winner));
            l0_.sync();
            Ids ids;
            for (int i=0; i<outputs; ++i) {
                Winner top{-1,-INFINITY};
                for (auto v : std::span(candidates).subspan(i*parts,parts)) {
                    check(v.id>=0 && v.id<vocab,"nonfinite Magic Prompt logits");
                    if (v.score>top.score || (v.score==top.score && v.id<top.id)) top = v;
                }
                ids.push_back(top.id);
            }
            return ids;
        }
        check(outputs==1,"sampling does not support speculation");
        Vec scores(vocab);
        L0Runtime::DmaUnwindGuard readback(l0_);
        l0_.d2h(scores.data(),logits,scores.size()*4);
        l0_.sync();
        for (float v : scores) check(std::isfinite(v),"nonfinite Magic Prompt logits");
        std::vector<int> idx(vocab);
        std::iota(idx.begin(),idx.end(),0);
        const int count = options.top_k ? options.top_k : vocab;
        std::partial_sort(idx.begin(),idx.begin()+count,idx.end(),[&](int a,int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        std::vector<double> p;
        double total = 0;
        for (int i = 0; i < count; ++i) {
            total += std::exp((scores[idx[i]]-scores[idx.front()])/options.temperature);
            p.push_back(total);
        }
        const auto last = std::lower_bound(p.begin(),p.end(),options.top_p*total);
        const double draw = std::generate_canonical<double,53>(gen) * *last;
        return {idx[std::lower_bound(p.begin(),last,draw)-p.begin()]};
    }

    struct Answer {
        Ids ids;
        size_t prefill;
        double prefill_ms, decode_ms;
        int decode_steps, forwards, offered, accepted;
        double draft_ms;
        std::array<int,8> windows;
    };

    Answer complete(const Ids& ids, const std::vector<VisionInput>& vision, const MagicOptions& options,
                    const Ids& schema, int pass) {
        magic_detail::Lookup lookup;
        const bool copy = options.drafter()=="lookup" || options.drafter()=="hybrid";
        if (copy) {
            lookup.append(ids);
            lookup.append(schema);
        }
        std::vector<Token> tokens;
        size_t image = 0;
        int pos = 0;
        for (const auto id : ids) {
            if (id == 151655 && image < vision.size()) {
                const auto& entry = vision[image++];
                for (int y = 0; y < entry.height; ++y)
                    for (int x = 0; x < entry.width; ++x)
                        tokens.push_back({id,{pos,pos+y,pos+x},&entry,y*entry.width+x});
                pos += std::max(entry.height,entry.width);
            } else {
                tokens.push_back({id,{pos,pos,pos}});
                ++pos;
            }
        }
        check(image == vision.size(),"missing Magic Prompt reference placeholder");
        reserve(magic_detail::context_capacity(tokens.size(),options.max_length));
        const auto prefill_start = Clock::now();
        int past = 0;
        while (past < int(tokens.size())) {
            ObserveJob::report(Phase::prefill,past,tokens.size(),pass);
            const int n = std::min(int(tokens.size())-past,chunk);
            forward(std::span(tokens).subspan(past,n),past,past+n == int(tokens.size()));
            if (taps) append_context(past,n);
            past += n;
        }
        std::mt19937_64 rng(options.seed);
        int next = predict(1,options,rng).front();
        const auto prefill_ms = elapsed_ms(prefill_start);
        const auto decode_start = Clock::now();
        Ids result;
        int forwards = 0, offered = 0, accepted = 0;
        double draft_ms = 0;
        std::array<int,8> windows{};
        magic_detail::DraftWindow copy_window, neural_window;
        while (magic_detail::emit_token(next,past)) {
            if (forwards%4 == 0) ObserveJob::report(Phase::enhancing,result.size(),0,pass);
            result.push_back(next);
            const int remaining = options.max_length-int(result.size());
            if (!remaining) break;
            // Keep the same partition count as scalar attention at short prefixes.
            int proposal_count = (copy || taps) && past >= 128 ?
                std::min({options.window(),remaining-1,capacity-past-1}) : 0;
            std::array<Token,draft_block> block;
            for (int i=0; i<draft_block; ++i)
                block[i] = {i ? 151669 : next,{pos+i,pos+i,pos+i}};
            bool neural = taps && proposal_count;
            if (copy) {
                lookup.append(std::span(result).last(1));
                auto guesses = lookup.propose(copy_window.limit(proposal_count));
                if (!neural || guesses.size()>=2) {
                    neural = false;
                    proposal_count = int(guesses.size());
                    for (int i=0; i<proposal_count; ++i) block[i+1].id = guesses[i];
                }
            }
            if (neural) {
                proposal_count = neural_window.limit(proposal_count);
                const auto start = Clock::now();
                forward(block,past,true,true,proposal_count);
                const auto draft = predict(proposal_count,options,rng);
                for (int i=0; i<proposal_count; ++i)
                    block[i+1].id = draft[i];
                draft_ms += elapsed_ms(start);
            }
            forward(std::span(block).first(proposal_count+1),past,true,true);
            const auto decisions = predict(proposal_count+1,options,rng);
            ++windows[proposal_count];
            ++forwards;
            offered += proposal_count;
            int consumed = 1;
            for (;;) {
                next = decisions[consumed-1];
                if (consumed > proposal_count || next != block[consumed].id ||
                    !magic_detail::emit_token(next,past+consumed)) break;
                result.push_back(next);
                ++accepted;
                ++consumed;
            }
            if (proposal_count)
                (neural ? neural_window : copy_window).observe(proposal_count,consumed-1);
            if (copy) lookup.append(std::span(result).last(consumed-1));
            if (taps) append_context(past,consumed);
            past += consumed;
            pos += consumed;
        }
        l0_.sync();
        return {std::move(result),tokens.size(),prefill_ms,elapsed_ms(decode_start),past-int(tokens.size()),
                forwards,offered,accepted,draft_ms,windows};
    }
};

void save(const fs::path& path, const std::string& data) {
    std::ofstream out(path,std::ios::binary);
    out.write(data.data(),data.size());
    out.close();
    check(bool(out),"Magic Prompt output failed");
}
// A single owner keeps the model, not request data. The GPU drains before
// any of the mapped weights or staging sources are destroyed.
struct Prepared {
    std::vector<std::string> identity;
    PromptTokenizer tokenizer;
    SafetensorsStore encoder,adapter,drafter;
    std::optional<IdeogramDevice> device;
    std::optional<Language> language;
    bool ready() const { return device && language; }
    Prepared(std::vector<std::string> key, const fs::path& dir)
        : identity(std::move(key)), tokenizer(dir/"tokenizer") {}
};

std::string expand(std::unique_ptr<Prepared>& resident, const fs::path& manifest, const std::string& kernels,
                   const fs::path& lora, const fs::path& output, const MagicOptions& options,
                   ImageCache* image = nullptr, bool preload = false) {
    const auto start = Clock::now();
    if (!preload) check_output(output);
    ObserveJob::report(Phase::loading);
    const auto doc = JsonParser::parse_document(read_input(manifest),true);
    const auto dir = fs::canonical(manifest).parent_path();
    const auto& files = doc.at("components").at("encoder").arr();
    check(doc.at("precision").as_str()=="int8_convrot" && files.size()==1,"Magic Prompt needs INT8 Qwen3-VL");
    const auto path = dir / files[0].at("path").as_str();
    auto identity = [&] {
        std::vector<std::string> key{options.mode,std::string(options.precision()),
            file_version(path),options.base_model() ? "base" : file_version(lora),file_version(dir/"tokenizer/vocab.json"),
            file_version(dir/"tokenizer/merges.txt"),file_version(dir/"tokenizer/tokenizer_config.json")};
        if (!options.dflash.empty()) key.push_back(file_version(options.dflash));
        return key;
    };
    const auto key = identity();
    std::string checkpoint = "none";
    if (options.base_model()) verify_grounding_weights(path);
    else checkpoint = verify_magic_weights(path,lora,options.dflash);
    const bool warm = resident && resident->ready() && resident->identity == key;
    std::unique_ptr<Prepared> staged;
    if (!warm) {
        resident.reset();
        staged = std::make_unique<Prepared>(key,dir);
        staged->encoder.open_file(path.string());
        if (!options.base_model()) staged->adapter.open_file(lora.string());
    }
    auto& prepared = warm ? *resident : *staged;
    auto& tokenizer = prepared.tokenizer;
    const auto preflight_ms = elapsed_ms(start);
    const auto setup = Clock::now();
    if (image) {
        // Bound the cold load, or charge live KV plus the temporary vision arena.
        uint64_t need = warm ? prepared.device->l0_.alloc_device_bytes_.load() : options.cold_device_budget();
        if (warm && !options.images.empty()) need += 1280ULL<<20;
        image->make_room(need);
    }
    if (!warm) prepared.device.emplace(image_rows,kernels);
    auto& gpu = *prepared.device;
    constexpr uint64_t head = uint64_t(vocab)*width;
    const auto head_bytes = options.compact_weights() ? head + (head/128)*sizeof(float) : 2*head;
    check(available(gpu.l0_.total_vram_bytes_, vram_reserve_bytes()) >= options.cold_device_budget() &&
          gpu.l0_.max_alloc_bytes_ >= head_bytes, "Magic Prompt exceeds GPU memory or allocation limit");
    if (warm) gpu.l0_.image_peak_bytes_ = gpu.l0_.alloc_device_bytes_.load();
    auto references = magic_vision(gpu,prepared.encoder,options.base_model() ? nullptr : &prepared.adapter,options.images,options.studio_uploads);
    const auto& images = references.dimensions;
    const auto language = Clock::now();
    if (!warm) {
        prepared.language.emplace(gpu,prepared.encoder,prepared.adapter,options);
        if (!options.dflash.empty()) {
            prepared.drafter.open_file(options.dflash.string());
            prepared.language->load_draft(prepared.drafter);
        }
    }
    check(identity()==key,"Magic Prompt files changed during setup");
    if (!warm) {
        gpu.l0_.sync_pending();
        resident = std::move(staged);
    }
    auto& model = *resident->language;
    model.image_cache = image;
    if (preload) { gpu.l0_.sync(); return {}; }
    const auto loaded = Clock::now();
    check(fs::create_directories(output),"cannot create Magic Prompt run directory");
    std::ostringstream passes;
    int pass = 0;
    auto caption = magic_caption(dir/"tokenizer",options,images,[&](const std::string& raw) {
        const auto begin = Clock::now();
        auto ids = tokenizer.encode_raw(raw);
        // Seed the lookup table with syntax from the current template.
        // Values are suggestions only. Every ID is checked by the target.
        Ids schema;
        if (options.drafter()=="lookup" || options.drafter()=="hybrid") {
            const char* pattern = options.relationship ? R"({"scene":"...","subject":"...","target":"..."})"
                : options.grounding ? R"([{"bbox_2d": [0, 0, 1000, 1000], "label": "1"}])" : !images.empty()
                ? R"({"target_canvas":{"aspect_ratio":"1:1"},"instruction_caption":{"high_level_instruction":"...","content_change_instructions":[{"type":"object_reference:object_modify","desc":"..."}],"content_that_stay_the_same":[{"type":"object_reference:object_same","desc":"..."}],"style_change_instructions":[{"type":"color_palette","desc":"..."}],"style_that_stay_the_same":[{"type":"style_reference","desc":"..."}]}})"
                : pass == 0 ? R"({"aspect_ratio":"1:1","prompt":"medium: ...\nscene: ...\nelements:\n  - ...\ntext:\n  - text: '...'\n    position: '...'\ndescription: ..."})"
                : R"({"aspect_ratio":"1:1","high_level_description":"...","compositional_deconstruction":{"background":"...","elements":[{"type":"text","text":"...","desc":"..."},{"type":"obj","desc":"..."}]}})";
            schema = tokenizer.encode_raw(pattern);
            schema.push_back(-1);
        }
        auto result = model.complete(ids,references.features,options,schema,pass+1);
        const auto text = tokenizer.decode(result.ids);
        save(output/("pass-"+std::to_string(pass)+".txt"),text);
        const auto stop = int(result.ids.size()) == options.max_length ? "max_length" : "eos";
        passes << (pass?",":"") << "{\"tokens\":" << result.ids.size() << ",\"prefill_tokens\":" << result.prefill
               << ",\"prefill_ms\":" << result.prefill_ms << ",\"decode_ms\":" << result.decode_ms
               << ",\"decode_steps\":" << result.decode_steps << ",\"decode_tokens_s\":"
               << (result.decode_ms > 0 ? 1000.0*result.decode_steps/result.decode_ms : 0.0)
               << ",\"target_forwards\":" << result.forwards << ",\"drafted\":" << result.offered
               << ",\"accepted\":" << result.accepted << ",\"draft_ms\":" << result.draft_ms
               << ",\"proposal_histogram\":[";
        for (size_t i=0; i<result.windows.size(); ++i)
            passes << (i?",":"") << result.windows[i];
        passes << "],\"kv_capacity\":" << model.capacity << ",\"stop\":\"" << stop << "\",\"ms\":" << elapsed_ms(begin) << '}';
        ++pass;
        std::cerr << "Magic Prompt pass " << pass << " produced " << result.ids.size() << " tokens\n";
        return text;
    });
    ObserveJob::report(Phase::saving);
    const auto rendered = tokenizer.tokenize(caption);
    check(identity()==key,"Magic Prompt files changed during inference");
    save(output/"caption.json",caption);
    std::ostringstream report;
    report << "{\"mode\":\"" << (options.flux_caption ? "flux_caption" : options.relationship ? "relationship" : options.grounding ? "grounding" : "native_magic") << "\",\"complete\":true,\"seed\":" << options.seed
           << ",\"drafter\":\"" << options.drafter() << "\""
           << ",\"draft_model\":\"" << checkpoint << "\""
           << ",\"draft_tokens\":" << (options.drafter()=="off"?0:options.window())
           << ",\"text_precision\":\"" << options.precision() << "\""
           << ",\"decode_mode\":\"" << options.mode << "\",\"preflight_ms\":" << preflight_ms
           << ",\"temperature\":" << options.temperature << ",\"top_p\":" << options.top_p
           << ",\"top_k\":" << options.top_k << ",\"max_length\":" << options.max_length
           << ",\"weights_reused\":" << (warm?"true":"false")
           << ",\"patches\":" << (options.base_model() ? 0 : 252)
           << ",\"vision_patches\":" << (options.base_model() || images.empty()?0:116)
           << ",\"references\":" << images.size() << ",\"caption_tokens\":" << rendered.size()
           << ",\"setup_and_vision_ms\":" << std::chrono::duration<double,std::milli>(language-setup).count()
           << ",\"load_ms\":" << std::chrono::duration<double,std::milli>(loaded-language).count()
           << ",\"passes\":[" << passes.str() << "],\"total_ms\":" << elapsed_ms(start)
           << ",\"peak_device_bytes\":" << gpu.l0_.image_peak_bytes_ << '}';
    save(output/"report.json",report.str());
    return caption;
}

} // namespace

std::string expand_prompt(const fs::path& manifest, const std::string& kernels, const fs::path& lora,
                          const fs::path& output, const MagicOptions& options) {
    std::unique_ptr<Prepared> single;
    return expand(single,manifest,kernels,lora,output,options);
}

// The server's single GPU thread owns the model and calls the engine directly.
struct StudioSession::State {
    fs::path manifest;
    std::string kernels;
    fs::path lora;
    ImageCache image;
    std::unique_ptr<Prepared> resident;

    Residency info() const {
        auto result = image.info();
        if (resident && resident->ready()) result.magic = resident->device->l0_.alloc_device_bytes_.load();
        return result;
    }

    void render(const fs::path& output, Request job, const std::string& hash, bool preload) {
        const auto retain = [&](uint64_t room) -> uint64_t {
            if (!resident || !resident->ready()) return 0;
            const auto used = info().magic;
            if (resident->language->compact && used <= room) return used;
            resident.reset();
            return 0;
        };
        generate(manifest,kernels,output,{std::move(job)},hash,false,retain,true,&image,preload);
    }
};

StudioSession::StudioSession(const fs::path& manifest, const std::string& kernels, const fs::path& lora)
    : state(new State{manifest,kernels,lora,{},{}}) {}
StudioSession::~StudioSession() = default;

Residency StudioSession::info() const { return state->info(); }

void StudioSession::enhance(const fs::path& output, const MagicOptions& options) {
    state->image.prepare_magic(options.compact_weights());
    expand(state->resident,state->manifest,state->kernels,state->lora,output,options,&state->image);
}

void StudioSession::render(const fs::path& output, Request job, const std::string& hash) {
    state->render(output,std::move(job),hash,false);
}

void StudioSession::preload(bool speed, const fs::path& draft, Family family) {
    const auto& model = model_profile(family);
    // Use normal request defaults and the selected backend's configure()
    // so preload sees the same model-specific time grid as generation.
    auto fields = proto::jv_obj();
    fields.obj()["model"] = proto::jv_str(std::string(model.id));
    fields.obj()["mode"] = proto::jv_str(speed ? "speed" : "quality");
    fields.obj()["prompt"] = proto::jv_str("");
    state->render({},parse_request(fields),{},true);
    if (model.caption == Caption::layout && speed && !state->lora.empty()) {
        MagicOptions options;
        options.mode = "speed";
        options.temperature = 0;
        options.dflash = draft;
        if (!draft.empty()) options.draft = "hybrid";
        expand(state->resident,state->manifest,state->kernels,state->lora,{},options,&state->image,true);
    }
}

int magic(const fs::path& manifest, const std::string& kernels, const fs::path& lora,
          const fs::path& output, int count, char** args) {
    const auto caption = expand_prompt(manifest,kernels,lora,output,magic_options(count,args));
    std::cout << caption << '\n';
    return 0;
}
} // namespace xe2::imagegen
