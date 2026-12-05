// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Sparse Tree O(1) KV Gather into EXACT S=2048 compact buffer (reuses v16_qk_2048 & v16_pv_2048!):
// Layout of sel_k / sel_v bf16 [256, 2048, 2]:
//   rows    0 .. 2027 : 507 selected committed history blocks (4 rows each) from k_cache / v_cache
//   rows 2028 .. 2031 : 0..3 uncommitted prefix tail rows [pos0 & ~3 .. pos0 - 1] (zero-padded)
//   rows 2032 .. 2047 : 16 speculative tree nodes [0 .. 15] directly from k_new / v_new!
// Tensors (dim 0 fastest):
//   sel_blks i32  [512]
//   k_cache  bf16 [256, cap, 2]
//   v_cache  bf16 [256, cap, 2]
//   k_new    bf16 [256, 16, 2]
//   v_new    bf16 [256, 16, 2]
//   pos0     i32  [1]
//   k_sel    bf16 [256, 2048, 2]
//   v_sel    bf16 [256, 2048, 2]
// Index space: [512, 2] (0..506 history blocks, 507 prefix tail, 508..511 tree nodes). Params: none.

void main(tensor sel_blks, tensor k_cache, tensor v_cache, tensor k_new, tensor v_new,
          tensor pos0, tensor k_sel, tensor v_sel)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int tail_start = p0 & ~3;
    const int tail_len   = p0 & 3;
    const int n_new      = get_dim_size(k_new, 1);
    const bfloat128 z = (bfloat128)0;

    for (int kv = start[1]; kv < end[1]; ++kv) {
        #pragma loop_unroll(1)
        for (int b = start[0]; b < end[0]; ++b) {
            if (b < 507) {
                int5 bc = {b, 0, 0, 0, 0};
                int blk = s_i32_ld_g((__global__ int*)gen_addr(bc, sel_blks));
                if (blk < 0) blk = 0;  // masked out in softmax
                const int src0 = blk << 2;
                const int dst0 = b << 2;
                #pragma loop_unroll(4)
                for (int r = 0; r < 4; ++r) {
                    int5 sc = {0, src0 + r, kv, 0, 0};
                    int5 dc = {0, dst0 + r, kv, 0, 0};
                    v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_cache, SW_L0CS));
                    v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_cache, SW_L0CS));
                    sc[0] = 128; dc[0] = 128;
                    v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_cache, SW_L0CS));
                    v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_cache, SW_L0CS));
                }
            } else if (b == 507) {
                for (int r = 0; r < 4; ++r) {
                    int5 dc = {0, 2028 + r, kv, 0, 0};
                    if (r < tail_len) {
                        int5 sc = {0, tail_start + r, kv, 0, 0};
                        v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_cache, SW_L0CS));
                        v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_cache, SW_L0CS));
                        sc[0] = 128; dc[0] = 128;
                        v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_cache, SW_L0CS));
                        v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_cache, SW_L0CS));
                    } else {
                        v_bf16_st_tnsr(dc, k_sel, z);
                        v_bf16_st_tnsr(dc, v_sel, z);
                        dc[0] = 128;
                        v_bf16_st_tnsr(dc, k_sel, z);
                        v_bf16_st_tnsr(dc, v_sel, z);
                    }
                }
            } else {
                // b in 508..511 -> tree nodes (b - 508)*4 .. +3 copied directly from k_new / v_new into 2032..2047!
                const int t0 = (b - 508) << 2;
                const int d0 = 2032 + t0;
                if (t0 < n_new) {
                    #pragma loop_unroll(4)
                    for (int r = 0; r < 4; ++r) {
                        int5 sc = {0, t0 + r, kv, 0, 0};
                        int5 dc = {0, d0 + r, kv, 0, 0};
                        v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_new, SW_L0CS));
                        v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_new, SW_L0CS));
                        sc[0] = 128; dc[0] = 128;
                        v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_new, SW_L0CS));
                        v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_new, SW_L0CS));
                    }
                } else {
                    #pragma loop_unroll(4)
                    for (int r = 0; r < 4; ++r) {
                        int5 dc = {0, d0 + r, kv, 0, 0};
                        v_bf16_st_tnsr(dc, k_sel, z);
                        v_bf16_st_tnsr(dc, v_sel, z);
                        dc[0] = 128;
                        v_bf16_st_tnsr(dc, k_sel, z);
                        v_bf16_st_tnsr(dc, v_sel, z);
                    }
                }
            }
        }
    }
}
