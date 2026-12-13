// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen. Only image pipeline entry points are retained.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}
// =========================================================================
// 5d. Zero-SLM 64x64 XMX BF16 GEMM.
//     Y[M, N] = A[M, K] @ W[N, K]^T. K % 32 == 0.
//     Grid (ceil(N / 64), ceil(M / 64), 1), Local (128, 1, 1).
//     8 subgroups cover the tile as 2 row-groups of 32 x 4 col-groups of 16; a
//     lane is one output column. A feeds DPAS as the row operand, so a K step is
//     one 2 KiB 32r16x2c read of full cache lines (shared by the 4 col-groups),
//     and W feeds the per-lane operand through two transposed 16r8x1c reads
//     (16 columns x 16 K each). Both K steps of a 64-wide block are loaded together,
//     so one round trip feeds 16 DPAS. Results are row-contiguous: 2D block writes, or lane-contiguous
//     d16 stores when N is not a multiple of 32 (the N=257 router tail, whose
//     row pitch is not cache-line aligned). Per output element DPAS sees the same
//     BF16 pairs in the same K order, with the two factors of each product swapped.
//     2D reads past M, N or K return 0 and 2D writes past M or N are dropped.
// =========================================================================
#define GEMM_LOAD(K0, AB, WB) { \
    intel_sub_group_2d_block_read_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)((K0), m0), AB); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)((K0) >> 1, n0), &WB[0]); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)(((K0) >> 1) + 8, n0), &WB[8]); \
}
#define GEMM_DPAS_ROWS(AB, B0, B1, Q, ACC) { \
    ACC = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &AB[8 * (Q)])),      B0, ACC); \
    ACC = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &AB[32 + 8 * (Q)])), B1, ACC); \
}
#define GEMM_DPAS(AB, WB) { \
    const int8 b0 = as_int8(vload8(0, WB)), b1 = as_int8(vload8(1, WB)); \
    GEMM_DPAS_ROWS(AB, b0, b1, 0, acc0); GEMM_DPAS_ROWS(AB, b0, b1, 1, acc1); \
    GEMM_DPAS_ROWS(AB, b0, b1, 2, acc2); GEMM_DPAS_ROWS(AB, b0, b1, 3, acc3); \
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_bf16_gemm_xmx_fast(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16
    global ushort*       restrict Y, // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + (sg & 3) * 16;
    const int m0   = (int)get_group_id(1) * 64 + (sg >> 2) * 32;
    if (n0 >= N || m0 >= M) return;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < K; k0 += 64) {
        ushort a0[64], a1[64];
        uint   w0[16], w1[16];
        GEMM_LOAD(k0,      a0, w0);
        GEMM_LOAD(k0 + 32, a1, w1);
        GEMM_DPAS(a0, w0);
        if (k0 + 32 < K) GEMM_DPAS(a1, w1);
    }

    if ((N & 31) == 0) {
        #define GEMM_STORE8(Q, ACC) { \
            ushort y[8]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) y[r] = f32_to_bf16(ACC[r]); \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, N * 2, M, N * 2, (int2)(n0, m0 + 8 * (Q)), y); \
        }
        GEMM_STORE8(0, acc0); GEMM_STORE8(1, acc1); GEMM_STORE8(2, acc2); GEMM_STORE8(3, acc3);
        #undef GEMM_STORE8
    } else if (n0 + lane < N) {
        global ushort* ycol = Y + (long)m0 * N + n0 + lane;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r      < M) ycol[(long)r * N]        = f32_to_bf16(acc0[r]);
            if (m0 + 8  + r < M) ycol[(long)(8  + r) * N] = f32_to_bf16(acc1[r]);
            if (m0 + 16 + r < M) ycol[(long)(16 + r) * N] = f32_to_bf16(acc2[r]);
            if (m0 + 24 + r < M) ycol[(long)(24 + r) * N] = f32_to_bf16(acc3[r]);
        }
    }
}
#undef GEMM_DPAS
#undef GEMM_DPAS_ROWS
#undef GEMM_LOAD

// =========================================================================
// 5e. High-reuse 64Mx32N/SG XMX BF16 GEMM (256-GRF, 0-spill, bit-exact with 5d).
//     Y[M, N] = A[M, K] @ W[N, K]^T. K % 32 == 0.
//     Supports dynamic (n_sgs, m_sgs) via Local=(128|256|512) & n_sgs=(2|4|8|16):
//       N <=  64: Local=128, n_sgs=2  -> 256M x  64N (gx=1, 1x A read)
//       N <= 128: Local=256, n_sgs=4  -> 256M x 128N (gx=1, 1x A read)
//       N <= 512: Local=512, n_sgs=16 -> 128M x 512N (gx=1, 1x A read — 5x less A traffic on N=257 router!)
//       N >  512: Local=512, n_sgs=8  -> 256M x 256N (panel_n=8 L2 swizzle, 4x L1 W sharing, 8x L1 A sharing)
//     Exact same k=0,16,32,... DPAS K-order as qwen4_bf16_gemm_xmx_fast -> KL=0.000, ndiff=0.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_bf16_gemm_xmx_v2(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16
    global ushort*       restrict Y, // [M, N] BF16
    const int M,
    const int N,
    const int K,
    const int n_sgs
) {
    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);
    if (gx_tot > 1) {
        const int lin_wg = wg_y * gx_tot + wg_x;
        const int panel_n = 8;
        const int wg_per_panel = panel_n * gy_tot;
        const int panel_id = lin_wg / wg_per_panel;
        const int rem      = lin_wg - panel_id * wg_per_panel;
        const int first_nx = panel_id * panel_n;
        const int pn_w     = min(panel_n, gx_tot - first_nx);
        wg_y = rem / pn_w;
        wg_x = first_nx + (rem - wg_y * pn_w);
    }

    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int sg_n  = sg & (n_sgs - 1);
    const int sg_m  = sg / n_sgs;
    const int m_sgs = ((int)get_local_size(0) >> 4) / n_sgs;
    const int n0    = wg_x * (n_sgs * 32) + sg_n * 32;
    const int m0    = wg_y * (m_sgs * 64) + sg_m * 64;
    if (n0 >= N || m0 >= M) return;
    const bool live1 = (n0 + 16 < N);
    const int  n1_s  = live1 ? (n0 + 16) : n0;

    // Initial prefetch of k0=0 and k0=32 before K-loop
    if (sg_n == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(0, m0));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(0, m0 + 32));
        if (32 < K) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(32, m0));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(32, m0 + 32));
        }
    }
    if (sg_m == 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(0, n0));
        if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(0, n0 + 16));
        if (32 < K) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(16, n0));
            if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(16, n0 + 16));
        }
    }

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
    float8 c4 = (float8)(0.0f), c5 = (float8)(0.0f), c6 = (float8)(0.0f), c7 = (float8)(0.0f);
    float8 d0 = (float8)(0.0f), d1 = (float8)(0.0f), d2 = (float8)(0.0f), d3 = (float8)(0.0f);
    float8 d4 = (float8)(0.0f), d5 = (float8)(0.0f), d6 = (float8)(0.0f), d7 = (float8)(0.0f);

    #define BG2_MM(AB, OFF, B0, B1, C, D) { \
        const short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
        C = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B0, C); \
        D = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B1, D); }
    #define BG2_GRP(AB, KOFF, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) \
        BG2_MM(AB, (KOFF) +  0, B0, B1, A0, E0); \
        BG2_MM(AB, (KOFF) +  8, B0, B1, A1, E1); \
        BG2_MM(AB, (KOFF) + 16, B0, B1, A2, E2); \
        BG2_MM(AB, (KOFF) + 24, B0, B1, A3, E3);

    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < K; k0 += 32) {
        if (k0 + 64 < K) {
            if (sg_n == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(k0 + 64, m0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(k0 + 64, m0 + 32));
            }
            if (sg_m == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 + 64) >> 1, n0));
                if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 + 64) >> 1, n0 + 16));
            }
        }
        ushort a0[64], a1[64];
        uint   w0a[8], w1a[8], w0b[8], w1b[8];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(k0, m0),      a0);
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(k0, m0 + 32), a1);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)(k0 >> 1,       n0),   w0a);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)(k0 >> 1,       n1_s), w1a);
        const int8 ba0 = as_int8(vload8(0, w0a)), ba1 = as_int8(vload8(0, w1a));
        BG2_GRP(a0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 >> 1) + 8, n0),   w0b);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 >> 1) + 8, n1_s), w1b);
        BG2_GRP(a1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);
        const int8 bb0 = as_int8(vload8(0, w0b)), bb1 = as_int8(vload8(0, w1b));
        BG2_GRP(a0, 32, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        BG2_GRP(a1, 32, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }
    #undef BG2_GRP
    #undef BG2_MM

    if ((N & 31) == 0) {
        #define BG2_ST2(C, D, ROFF) { \
            ushort _y0[8], _y1[8]; \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { _y0[_r] = f32_to_bf16((C)[_r]); _y1[_r] = f32_to_bf16((D)[_r]); } \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, N * 2, M, N * 2, (int2)(n0,      m0 + (ROFF)), _y0); \
            if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, N * 2, M, N * 2, (int2)(n0 + 16, m0 + (ROFF)), _y1); \
        }
        BG2_ST2(c0, d0,  0); BG2_ST2(c1, d1,  8); BG2_ST2(c2, d2, 16); BG2_ST2(c3, d3, 24);
        BG2_ST2(c4, d4, 32); BG2_ST2(c5, d5, 40); BG2_ST2(c6, d6, 48); BG2_ST2(c7, d7, 56);
        #undef BG2_ST2
    } else {
        const bool ok0 = (n0 + lane < N);
        const bool ok1 = (n0 + 16 + lane < N);
        #define BG2_SC2(C, D, ROFF) { \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const int _gm = m0 + (ROFF) + _r; \
                if (_gm < M) { \
                    if (ok0) Y[(long)_gm * N + n0 + lane]      = f32_to_bf16((C)[_r]); \
                    if (ok1) Y[(long)_gm * N + n0 + 16 + lane] = f32_to_bf16((D)[_r]); \
                } \
            } \
        }
        BG2_SC2(c0, d0,  0); BG2_SC2(c1, d1,  8); BG2_SC2(c2, d2, 16); BG2_SC2(c3, d3, 24);
        BG2_SC2(c4, d4, 32); BG2_SC2(c5, d5, 40); BG2_SC2(c6, d6, 48); BG2_SC2(c7, d7, 56);
        #undef BG2_SC2
    }
}
