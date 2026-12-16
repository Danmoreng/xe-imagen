// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen. Only image pipeline entry points are retained.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

// W8A8 DPAS with H256 activations and VNNI weights. Each subgroup owns
// 64 rows and 32 output channels. Workgroups cover 128 or 256 rows by
// 256 columns. Eight workgroup columns share an L2 swizzle panel.
// Read each K64 activation tile once, prefetch one tile ahead and keep
// the two K32 weight blocks in registers. K is a multiple of 64.
typedef ushort q4t_ushort64 __attribute__((ext_vector_type(64)));
q4t_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);

static inline __attribute__((always_inline)) void w8a8_project(
    global const char*   restrict Xi8,    // [M, K] INT8 (H256 rotated & actq8'd)
    global const float*  restrict Sx,     // [M] FP32 per-row activation scale
    global const uint*   restrict W_vnni, // [N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,   // [N] FP32 per-row weight scale
    global ushort*       restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K, global const ushort* gelu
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

    // Prime K64 once. The loop prefetches the following K64.
    if ((sg & 7) == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(0, rm0));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(0, rm0 + 32));
    }
    if ((sg >> 3) == 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, 0));
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, 0));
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
        if (kb + 2 < kb_tot) {
            if ((sg & 7) == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)((kb + 2) * 16, rm0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)((kb + 2) * 16, rm0 + 32));
            }
            if ((sg >> 3) == 0) {
                // A column block's W is [K/32 x 512 B] contiguous: view it as 64-byte rows, 8 rows per k32 block.
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, (kb + 2) * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, (kb + 2) * 8));
            }
        }
        const q4t_ushort64 x0 = W8_LDX(kb, rm0);
        const q4t_ushort64 x1 = W8_LDX(kb, rm0 + 32);
        // Start x0 DPAS immediately while x1 finishes arriving; hide bb0/bb1 loads behind x1 DPAS.
        W8_GRP(x0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);
        const int8 bb0 = W8_LDB(wt0, min(kb + 1, kb_tot - 1)), bb1 = W8_LDB(wt1, min(kb + 1, kb_tot - 1));
        W8_GRP(x1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);
        const int kn = min(kb + 2, kb_tot - 1);   // stay inside this column block's W on the last step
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
    // Broadcast 64 activation scales from four SIMD16 loads. The 2D
    // stores clip dead rows and the scale reads stay inside the tensor.
    float stripe[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        stripe[i] = Sx[min(rm0 + i*16 + lane, M-1)];
    #define Q4T_W8_ST2(C, D, ROFF) { \
        float8 sx; \
        _Pragma("unroll") \
        for (int r = 0; r < 8; ++r) \
            sx[r] = sub_group_broadcast(stripe[(ROFF)/16], ((ROFF)+r)&15); \
        ushort lo[8], hi[8]; \
        vstore8(intel_convert_bfloat168_as_ushort8(convert_float8(C) * sx * sc0), 0, lo); \
        vstore8(intel_convert_bfloat168_as_ushort8(convert_float8(D) * sx * sc1), 0, hi); \
        if (gelu) { \
            _Pragma("unroll") \
            for (int u = 0; u < 8; ++u) { \
                lo[u] = gelu[lo[u]]; \
                hi[u] = gelu[hi[u]]; \
            } \
        } \
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, yb, M, yb, (int2)(nb0 * 16, rm0 + (ROFF)), lo); \
        if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, yb, M, yb, (int2)(nb1 * 16, rm0 + (ROFF)), hi); \
    }
    Q4T_W8_ST2(c0, d0,  0); Q4T_W8_ST2(c1, d1,  8); Q4T_W8_ST2(c2, d2, 16); Q4T_W8_ST2(c3, d3, 24);
    Q4T_W8_ST2(c4, d4, 32); Q4T_W8_ST2(c5, d5, 40); Q4T_W8_ST2(c6, d6, 48); Q4T_W8_ST2(c7, d7, 56);
    #undef Q4T_W8_ST2
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_row_w8a8_prefill(
    global const char* restrict x, global const float* restrict sx,
    global const uint* restrict w, global const float* restrict sw,
    global ushort* restrict y, int m, int n, int k
) {
    w8a8_project(x, sx, w, sw, y, m, n, k, 0);
}

// Look up GELU after rounding the scaled integer product to BF16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_row_w8a8_gelu(
    global const char* restrict x, global const float* restrict sx,
    global const uint* restrict w, global const float* restrict sw,
    global ushort* restrict y, int m, int n, int k, global const ushort* gelu
) {
    w8a8_project(x, sx, w, sw, y, m, n, k, gelu);
}
