// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp QSA sparse KV gather for O(1) decode attention (up to 256K context -> <= 2051 selected rows):
// Gathers 512 selected 4-token blocks (2048 rows) + incomplete tail (0..3 rows) from [D=256, cap, KV=2]
// into compact [D=256, 2052, KV=2], plus writes exact valid mask bf16 [2052] (0.0f valid, -1e30f padding).
// Tensors (dim 0 fastest):
//   top_b   i32  [512]
//   k_cache bf16 [256, cap, 2]
//   v_cache bf16 [256, cap, 2]
//   pos0    i32  [1]             (current position pos >= 2048; total visible tokens L = pos + 1)
//   k_sel   bf16 [256, 2052, 2]
//   v_sel   bf16 [256, 2052, 2]
//   mask    bf16 [2052]
// Index space: [513, 2] (b = 0..511 selected blocks; b = 512 tail block of 0..3 rows + mask). Params: none.

void main(tensor top_b, tensor k_cache, tensor v_cache, tensor pos0, tensor k_sel, tensor v_sel, tensor mask)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int L = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0)) + 1;
    const int tail_start = L & ~3;
    const int tail_len = L & 3;

    for (int kv = start[1]; kv < end[1]; ++kv) {
        for (int b = start[0]; b < end[0]; ++b) {
            if (b < 512) {
                int5 bc = {b, 0, 0, 0, 0};
                const int blk = s_i32_ld_g((__global__ int*)gen_addr(bc, top_b));
                const int src0 = blk << 2;
                const int dst0 = b << 2;
                #pragma loop_unroll(4)
                for (int r = 0; r < 4; ++r) {
                    int5 sc = {0, src0 + r, kv, 0, 0};
                    int5 dc = {0, dst0 + r, kv, 0, 0};
                    v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_cache));
                    v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_cache));
                    sc[0] = 128; dc[0] = 128;
                    v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_cache));
                    v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_cache));
                }
            } else {
                const int SEL_S = get_dim_size(mask, 0);
                // Tail rows [2048 .. SEL_S-1] (0..3 real tail rows + zero padding to 128-aligned SEL_S)
                for (int r = 0; r < SEL_S - 2048; ++r) {
                    int5 dc = {0, 2048 + r, kv, 0, 0};
                    if (r < tail_len) {
                        int5 sc = {0, tail_start + r, kv, 0, 0};
                        v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_cache));
                        v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_cache));
                        sc[0] = 128; dc[0] = 128;
                        v_bf16_st_tnsr(dc, k_sel, v_bf16_ld_tnsr_b(sc, k_cache));
                        v_bf16_st_tnsr(dc, v_sel, v_bf16_ld_tnsr_b(sc, v_cache));
                    } else {
                        v_bf16_st_tnsr(dc, k_sel, (bfloat128)0);
                        v_bf16_st_tnsr(dc, v_sel, (bfloat128)0);
                        dc[0] = 128;
                        v_bf16_st_tnsr(dc, k_sel, (bfloat128)0);
                        v_bf16_st_tnsr(dc, v_sel, (bfloat128)0);
                    }
                }
                // Write additive mask bf16 [SEL_S] once (kv == 0) using 100% vector stores
                if (kv == 0) {
                    const bfloat128 z = (bfloat128)0;
                    const bfloat128 neg = (bfloat128)(bf16)(-1.0e30f);
                    for (int m = 0; m < 2048; m += 128) {
                        int5 mc = {m, 0, 0, 0, 0};
                        v_bf16_st_tnsr(mc, mask, z);
                    }
                    const ushort128 lanes = read_lane_id_2b_b();
                    const bfloat128 tail_m = v_bf16_sel_less_u16_b(lanes, (unsigned short)tail_len, z, neg);
                    for (int m = 2048; m < SEL_S; m += 128) {
                        int5 mc = {m, 0, 0, 0, 0};
                        v_bf16_st_tnsr(mc, mask, (m == 2048) ? tail_m : neg);
                    }
                }
            }
        }
    }
}
