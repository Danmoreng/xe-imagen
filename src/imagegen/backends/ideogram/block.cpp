// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/compute.hpp"
#include "imagegen/projection.hpp"

namespace xe2::imagegen {
void IdeogramDevice::block(const Weights& dev, void* x, void* modulation, void* rope,
                   bool precomputed, const Weights* next, bool staged) {
    constexpr int d = hidden, m = ffn;
    const int n = rows;
    auto gemm = [&](const void* input, const char* weight, void* output, int rows, int cols, int k) {
        if (packed) {
            static_assert(d%512 == 0 && m%512 == 0);
            projection::packed_bf16(l0_, packed_gemm, packed_tall, input, dev.at(weight),
                                    output, rows, cols, k, hidden);
        } else if (use_wide && rows >= 128) {
            // B70 sweep at 4125 rows selected 16 subgroups across channels.
            constexpr int mm_sg = 32, mm_nsg = 16, tm = 128, tn = 512;
            l0_.launch(wide, (cols+tn-1)/tn, (rows+tm-1)/tm, 1, mm_sg*16, 1, 1,
                       input, dev.at(weight), output, rows, cols, k, mm_nsg);
        } else
            l0_.launch(mm, cols/64, (rows+63)/64, 1, 128, 1, 1, input, dev.at(weight), output, rows, cols, k);
    };
    auto rms = [&](const void* input, const char* weight, void* output, const void* residual, int mode, int rows) {
        l0_.launch(norm, rows, 1, 1, 256, 1, 1,
                   input, dev.at(weight), modulation, residual, output, mode + (prepared_mods ? 4 : 0));
    };
    // A previous FFN can leave the next input in a, or in the INT8
    // scratch when norm_quant is active. Each prediction starts fresh.
    const auto* mod = static_cast<const uint16_t*>(modulation);
    if (!norm_bridge || !precomputed) rms(x, "attention_norm1.weight", a, x, 0, n);
    // The row quantizer is shared by QKV, attention output and gate/up.
    // The down projection spans 48 H256 panels instead of 18.
    auto quantize = [&](const uint16_t* input, bool down) {
        projection::quantize_h256x3(l0_, qkv_quant, input, activation_codes, activation_scales, n, down ? m : d);
    };
    auto project_i8 = [&](const char* key, uint16_t* output, int cols, int k) {
        projection::w8a8(l0_, qkv_prefill, activation_codes, activation_scales, dev.at(key),
                         dev.at(std::string(key)+"_scale"), output, n, cols, k);
    };
    if (qkv_prefill) {
        if (!norm_quant || !precomputed) quantize(a, false);
        project_i8("attention.qkv.weight", qkv, 3*d, d);
    } else {
        gemm(a, "attention.qkv.weight", qkv, n, 3*d, d);
    }
    const bool packed_qk = use_i8_attention(n) || (staged && attention_i8 && staged_range(n));
    const bool fuse_qk = packed_qk && rotate_pack_qk;
    if (!fuse_qk)
        l0_.launch(rotate, block_rope ? n*36 : n, block_rope ? 1 : 18, block_rope ? 1 : 2, 16, 1, 1, qkv,
                   dev.at("attention.norm_q.weight"), dev.at("attention.norm_k.weight"), rope);
    // Both Speed kernels stage two 16-key panels. The experimental
    // INT8 V kernel still uses a single panel per bank.
    const bool wide_attention = packed_qk ? !use_i8_v(n) : speed_attention && use_shared_attention(n);
    const int attn_sg = wide_attention ? 32 : 16, queries = attn_sg * 8;
    auto* attn_out = a;
    if (packed_qk) {
        // The QKV projection has consumed the quantized activations. Reuse
        // their FFN-sized storage until the output projection needs it again.
        static_assert(18ULL*130*4*(staged_min_rows+15) <= uint64_t(staged_min_rows)*ffn);
        if (fuse_qk)
            l0_.launch(rotate_pack_qk,((n+15)&~15)*36,1,1,16,1,1,qkv,
                       dev.at("attention.norm_q.weight"),dev.at("attention.norm_k.weight"),rope,activation_codes,n,int(staged));
        else
            l0_.launch(pack_qk,(n+15)/16,18,1,256,1,1,qkv,activation_codes,n,int(staged));
        if (use_i8_v(n)) {
            // Store V panels, scales and reduction scratch in a. Once the
            // panels are ready the original QKV buffer is free for output.
            // Per channel: round_up(n,32) bytes + 4*(1+ceil(n/256)).
            // Overhead increases by at most 4 bytes per 256 extra rows.
            static_assert(31+4*(2+i8_min_rows/256) <= i8_min_rows);
            l0_.launch(v_peaks,(n+255)/256,18,1,256,1,1,qkv,a,n);
            l0_.launch(v_scales,1,18,1,256,1,1,a,n);
            l0_.launch(pack_v,(n+31)/32,18,1,256,1,1,qkv,a,n);
            attn_out = qkv;
            l0_.launch(attention_qkv,(n+queries-1)/queries,18,1,attn_sg*16,1,1,activation_codes,a,attn_out,n);
        } else {
            l0_.launch(attention_i8,(n+queries-1)/queries,18,1,attn_sg*16,1,1,qkv,a,n,activation_codes);
        }
    } else if (use_shared_attention(n))
        l0_.launch(speed_attention ? speed_attention : shared_attention,
                   (n+queries-1)/queries, 18, 1, attn_sg*16, 1, 1, qkv, a, n);
    else
        l0_.launch(attention, (n+queries-1)/queries, 18, 1, attn_sg*16, 1, 1, qkv, a, n);
    if (gu_w8) {
        quantize(attn_out, false);
        project_i8("attention.o.weight", qkv, d, d);
    } else {
        gemm(a, "attention.o.weight", qkv, n, d, d);
    }
    if (norm_quant)
        l0_.launch(norm_quant, n, 1, 1, 256, 1, 1, qkv, dev.at("attention_norm2.weight"),
                   mod+d, x, h, dev.at("ffn_norm1.weight"), activation_codes, activation_scales);
    else if (norm_bridge)
        l0_.launch(norm_bridge, n, 1, 1, 256, 1, 1, qkv, dev.at("attention_norm2.weight"),
                   mod+d, x, h, dev.at("ffn_norm1.weight"), a, int(prepared_mods));
    else {
        rms(qkv, "attention_norm2.weight", h, x, 1, n);
        rms(h, "ffn_norm1.weight", a, h, 2, n);
    }
    auto finish = [&](const uint16_t* down, int offset, int count) {
        // mod + 4*d starts the next block's scale. Never read past the final gate.
        // This tile of a has been consumed and may alias down.
        if (norm_quant && next) {
            check(offset == 0, "Fused INT8 normalization requires an untiled output");
            l0_.launch(norm_quant, count, 1, 1, 256, 1, 1, down, dev.at("ffn_norm2.weight"),
                       mod+3*d, h, h, next->at("attention_norm1.weight"), activation_codes, activation_scales);
        } else if (norm_bridge && next)
            l0_.launch(norm_bridge, count, 1, 1, 256, 1, 1, down, dev.at("ffn_norm2.weight"),
                       mod+3*d, h + size_t(offset)*d, h + size_t(offset)*d, next->at("attention_norm1.weight"),
                       a + size_t(offset)*d, int(prepared_mods));
        else
            rms(down, "ffn_norm2.weight", h + size_t(offset)*d, h + size_t(offset)*d, 3, count);
    };

    // The fused projection writes one FFN activation matrix in the QKV
    // arena. Once all input rows have been consumed, a can hold the down
    // projection and then the next attention input, with no extra workspace.
    if (gu_w8 || packed_swiglu) {
        static_assert(m <= 3*d);
        if (gu_w8) {
            if (!norm_quant) quantize(a, false);
            l0_.launch(gu_w8, m/128, (n+127)/128, 1, 256, 1, 1, activation_codes, activation_scales,
                       dev.at("feed_forward.w1.weight"), dev.at("feed_forward.w1.weight_scale"),
                       dev.at("feed_forward.w3.weight"), dev.at("feed_forward.w3.weight_scale"), qkv, n, m, d, silu_table());
            quantize(qkv, true);
            project_i8("feed_forward.w2.weight", a, d, m);
        } else {
            l0_.launch(packed_swiglu, m/256, (n+127)/128, 1, 512, 1, 1, a,
                       dev.at("feed_forward.w1.weight"), dev.at("feed_forward.w3.weight"), qkv, n, m, d, silu_table());
            gemm(qkv, "feed_forward.w2.weight", a, n, d, m);
        }
        finish(a, 0, n);
        return;
    }
    // Separate projections need two matrices. Balance up to two tiles,
    // reusing up for down as soon as SwiGLU finishes.
    constexpr int min_capacity = image_rows * 3 * hidden / (2 * ffn);
    static_assert(hidden <= ffn && min_capacity % 128 == 0);
    const int tile = n <= min_capacity ? min_capacity : ((n+255)/256)*128;
    if (size_t(tile) * 2 * m > size_t(std::max(n,image_rows)) * 3 * d)
        throw std::logic_error("FFN exceeds the QKV arena");
    auto* gate = qkv;
    auto* up = gate + size_t(tile)*m;
    for (int offset = 0; offset < n; offset += tile) {
        const int count = std::min(tile, n-offset);
        gemm(a + size_t(offset)*d, "feed_forward.w1.weight", gate, count, m, d);
        gemm(a + size_t(offset)*d, "feed_forward.w3.weight", up, count, m, d);
        l0_.launch(swiglu, size_t(count)*m/256, 1, 1, 256, 1, 1, gate, up);
        gemm(gate, "feed_forward.w2.weight", up, count, d, m);
        finish(up, offset, count);
    }
}

} // namespace xe2::imagegen
