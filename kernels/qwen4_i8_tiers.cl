// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen. Only image pipeline entry points are retained.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
inline ushort q4t_f32_to_bf16(float f) {
    const uint u = as_uint(f);
    const uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}
// -------------------------------------------------------------------------
// 2c. Wave 2B-2: W8A8 Native INT8 DPAS Dense Prefill for int8_had128 (256-GRF, 0-spill)
//     Activations are ALREADY FWHT-128 rotated (Gaussian crest factor ~3.2x -> zero outliers) and
//     quantized via fused_fwht128_actq / qwen4_actq8_rows into [M, K] INT8 + [M] FP32 scale.
//     W_vnni ([N/16, K/32, 128] uint32) is ALREADY in exact i8_i8_matrix_mad_k32 B-operand layout!
//     Tile: 128M x 256N per WG (16 SGs = 2M x 8N, each SG = 64M x 32N, 16 int8 accumulators): half the
//     L2->L1 bytes per MAC of a 64M x 128N WG. W blocks are register-prefetched one k32 step ahead
//     (ping-pong, no loop-carried copies). Xi8 is loaded once per k64 step as two 32-row x 64-byte tiles
//     (2D block array length 2): every row read covers a full 64-byte line, where two 32-byte-wide k32
//     tiles each touched half of the same lines. The Xi8 tiles are loaded in the step that consumes them,
//     behind an L1 prefetch 4 k32 steps ahead. PANEL_N=4 WG columns (1024 N) per L2 swizzle panel.
//     Grid: (ceil(N / 256), ceil(M / 128), 1), Local: (256, 1, 1). K % 64 == 0, N % 16 == 0.
// -------------------------------------------------------------------------
typedef ushort q4t_ushort64 __attribute__((ext_vector_type(64)));
q4t_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_row_w8a8_prefill(
    global const char*   restrict Xi8,    // [M, K] INT8 (FWHT-128 rotated & actq8'd)
    global const float*  restrict Sx,     // [M] FP32 per-row activation scale
    global const uint*   restrict W_vnni, // [N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,   // [N] FP32 per-row weight scale
    global ushort*       restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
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
    const int m_tile = (int)(get_local_size(0) >> 1); // 128 for Local=256 (2 M-SGs), 256 for Local=512 (4 M-SGs)
    const int rm0    = wg_y * m_tile + (sg >> 3) * 64;
    const int nb0    = wg_x * 16 + (sg & 7) * 2;
    const int nb1    = nb0 + 1;
    const int rn0    = nb0 * 16 + lane;
    const int rn1    = nb1 * 16 + lane;
    const bool live1 = (nb1 * 16 < N);
    if (nb0 * 16 >= N || rm0 >= M) return;

    const int kb_tot = K >> 5;
    global const uint* wt0 = W_vnni + (long)nb0 * kb_tot * 128;
    global const uint* wt1 = live1 ? (W_vnni + (long)nb1 * kb_tot * 128) : wt0;

    // Initial prefetch of kb=0 and kb=2 before K-loop (eliminates cold-start stalls on short K=512 sh_down)
    if ((sg & 7) == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(0, rm0));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(0, rm0 + 32));
        if (2 < kb_tot) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(32, rm0));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(32, rm0 + 32));
        }
    }
    if ((sg >> 3) == 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, 0));
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, 0));
        if (2 < kb_tot) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, 16));
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, 16));
        }
    }

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);   // col block 0, rows  0..31
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);   // col block 0, rows 32..63
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);   // col block 1, rows  0..31
    int8 d4 = (int8)(0), d5 = (int8)(0), d6 = (int8)(0), d7 = (int8)(0);   // col block 1, rows 32..63

    #define W8_LDB(WT, KB) as_int8(intel_sub_group_block_read8((WT) + (long)(KB) * 128))
    // 32 rows x k64: elements 0..31 are the k32 step KB, elements 32..63 the step KB + 1 (one row per element).
    #define W8_LDX(KB, ROW) \
        __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Xi8, K - 1, M - 1, K - 1, (int2)((KB) * 16, (ROW)))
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
        if (kb + 4 < kb_tot) {
            if ((sg & 7) == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)((kb + 4) * 16, rm0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)((kb + 4) * 16, rm0 + 32));
            }
            if ((sg >> 3) == 0) {
                // A column block's W is [K/32 x 512 B] contiguous: view it as 64-byte rows, 8 rows per k32 block.
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, (kb + 4) * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, (kb + 4) * 8));
            }
        }
        const q4t_ushort64 x0 = W8_LDX(kb, rm0);
        const q4t_ushort64 x1 = W8_LDX(kb, rm0 + 32);
        // Start x0 DPAS immediately while x1 finishes arriving; hide bb0/bb1 loads behind x1 DPAS.
        W8_GRP(x0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);
        const int8 bb0 = W8_LDB(wt0, kb + 1), bb1 = W8_LDB(wt1, kb + 1);
        W8_GRP(x1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);
        const int kn = min(kb + 2, kb_tot - 2);   // stay inside this column block's W on the last step
        ba0 = W8_LDB(wt0, kn); ba1 = W8_LDB(wt1, kn);
        W8_GRP(x0, 4, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        W8_GRP(x1, 4, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }
    #undef W8_GRP
    #undef W8_MM
    #undef W8_LDX
    #undef W8_LDB

    const float sc0 = W_sc[rn0];
    const float sc1 = live1 ? W_sc[rn1] : 0.0f;
    const int yb = N * 2;
    #define Q4T_W8_ST2(C, D, ROFF) if (rm0 + (ROFF) < M) { \
        if (rm0 + (ROFF) + 8 <= M) { \
            ushort _ob0[8], _ob1[8]; \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const float _sx = Sx[rm0 + (ROFF) + _r]; \
                _ob0[_r] = q4t_f32_to_bf16((float)(C)[_r] * _sx * sc0); \
                _ob1[_r] = q4t_f32_to_bf16((float)(D)[_r] * _sx * sc1); \
            } \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, yb, M, yb, (int2)(nb0 * 16, rm0 + (ROFF)), _ob0); \
            if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, yb, M, yb, (int2)(nb1 * 16, rm0 + (ROFF)), _ob1); \
        } else { \
            for (int _r = 0; _r < 8; ++_r) { \
                const int _gm = rm0 + (ROFF) + _r; \
                if (_gm < M) { \
                    const float _sx = Sx[_gm]; \
                    Y[(long)_gm * N + rn0] = q4t_f32_to_bf16((float)(C)[_r] * _sx * sc0); \
                    if (live1) Y[(long)_gm * N + rn1] = q4t_f32_to_bf16((float)(D)[_r] * _sx * sc1); \
                } \
            } \
        } \
    }
    Q4T_W8_ST2(c0, d0,  0); Q4T_W8_ST2(c1, d1,  8); Q4T_W8_ST2(c2, d2, 16); Q4T_W8_ST2(c3, d3, 24);
    Q4T_W8_ST2(c4, d4, 32); Q4T_W8_ST2(c5, d5, 40); Q4T_W8_ST2(c6, d6, 48); Q4T_W8_ST2(c7, d7, 56);
    #undef Q4T_W8_ST2
}
