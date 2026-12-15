// SPDX-License-Identifier: Apache-2.0
// Experimental Xe2 W8A8 projection. Same tensor ABI and workgroup grid
// as qwen4_i8_tiers.cl. A subgroup shares 32 rows across four 16-column
// DPAS chains. Each subgroup prefetches a distinct slice of the next K64.
#pragma OPENCL FP_CONTRACT OFF
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_row_w8a8_prefill(
    global const char* restrict x, global const float* restrict sx,
    global const uint* restrict w, global const float* restrict sw,
    global ushort* restrict out, int rows, int cols, int k
) {
    // All callers use a multiple of 256 columns and a multiple of 64 K.
    const int gx = get_num_groups(0), gy = get_num_groups(1);
    const int linear = get_group_id(1)*gx + get_group_id(0);
    const int panel = linear/(8*gy);
    const int offset = linear%(8*gy);
    const int span = min(8,gx-panel*8);
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int m = get_local_size(0)/2;
    const int row = (offset/span)*m + (sg/4)*32;
    const int col = (panel*8+offset%span)*256 + (sg%4)*64;
    if (row >= rows) return;
    int8 acc[4][4] = {0};
    #pragma unroll 1
    for (int i=0; i<k; i+=64) {
        intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)x, k, rows, k,
                                                       (int2)(i/2+32,row+(sg%4)*8));
        #pragma unroll
        for (int n=0; n<4; ++n) {
            global const uint* panel_w = w + (col+16*n)*(k/4);
            intel_sub_group_2d_block_prefetch_32b_2r16x1c((global void*)panel_w,64,k/4,64,
                                                          (int2)(0,i/4+16+(sg/4)*2));
        }
        ushort a[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)x,k,rows,k,(int2)(i/2,row),a);
        #pragma unroll
        for (int p=0; p<2; ++p) {
            int8 b[4];
            #pragma unroll
            for (int n=0; n<4; ++n) {
                global const uint* panel_w = w + (col+16*n)*(k/4);
                b[n] = as_int8(intel_sub_group_block_read8(panel_w+i*4+p*128));
            }
            #pragma unroll
            for (int r=0; r<4; ++r) {
                const short8 v = as_short8(vload8(4*p+r,a));
                #pragma unroll
                for (int n=0; n<4; ++n)
                    acc[r][n] = intel_sub_group_i8_i8_matrix_mad_k32(v,b[n],acc[r][n]);
            }
        }
    }
    #pragma unroll
    for (int r=0; r<4; ++r) {
        const float stripe = sx[min(row+(r/2)*16+lane,rows-1)];
        float8 scale;
        #pragma unroll
        for (int j=0; j<8; ++j) scale[j] = sub_group_broadcast(stripe,(r%2)*8+j);
        #pragma unroll
        for (int n=0; n<4; ++n) {
            const int c = col+16*n;
            const float8 f = convert_float8(acc[r][n])*scale*sw[c+lane];
            ushort tile[8];
            vstore8(intel_convert_bfloat168_as_ushort8(f),0,tile);
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)out,cols*2,rows,cols*2,
                                                       (int2)(c,row+r*8),tile);
        }
    }
}
