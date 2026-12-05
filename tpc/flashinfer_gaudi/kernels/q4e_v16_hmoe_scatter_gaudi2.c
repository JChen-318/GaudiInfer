// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Verify16 Hybrid Heavy-MME Down-Proj De-Interleave + Rescale + Scatter to ys [2560, J=10, T=16]!
// Index space: [h_max] (1 TPC per heavy expert slot h). Params: none.

#define HSC_F32_4_TO_BF16_2(Q0, Q1, Q2, Q3, BA, BB) do { \
    const bfloat128 sp0_ = v_convert_f32_to_bf16_b((Q0), 0, SW_RHNE, (bfloat128)0); \
    const bfloat128 sp1_ = v_convert_f32_to_bf16_b((Q1), 0, SW_RHNE, (bfloat128)0); \
    const bfloat128 sp2_ = v_convert_f32_to_bf16_b((Q2), 0, SW_RHNE, (bfloat128)0); \
    const bfloat128 sp3_ = v_convert_f32_to_bf16_b((Q3), 0, SW_RHNE, (bfloat128)0); \
    bfloat128 pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
    bfloat128 pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
    bfloat128 pk2_ = v_bf16_pack_b(sp2_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
    bfloat128 pk3_ = v_bf16_pack_b(sp3_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
    pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, pk0_); \
    pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, pk1_); \
    pk2_ = v_bf16_pack_b(sp2_, SW_GROUP_1 | SW_STRIDE_2, pk2_); \
    pk3_ = v_bf16_pack_b(sp3_, SW_GROUP_1 | SW_STRIDE_2, pk3_); \
    bfloat128 lo0_ = v_bf16_mov_dual_group_pack_b(pk0_, SW_PACK21, (bfloat128)0); \
    const bfloat128 lo1_ = v_bf16_mov_dual_group_pack_b(pk1_, SW_PACK21, (bfloat128)0); \
    bfloat128 lo2_ = v_bf16_mov_dual_group_pack_b(pk2_, SW_PACK21, (bfloat128)0); \
    const bfloat128 lo3_ = v_bf16_mov_dual_group_pack_b(pk3_, SW_PACK21, (bfloat128)0); \
    lo0_ = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 0, 2, MkWr(1, 1), lo0_); \
    lo2_ = v_bf16_mov_dual_group_b(lo3_, 0xffffffff, 0, 2, MkWr(1, 1), lo2_); \
    (BA) = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 1, 3, MkWr(1, 1), lo0_); \
    (BB) = v_bf16_mov_dual_group_b(lo3_, 0xffffffff, 1, 3, MkWr(1, 1), lo2_); \
} while (0)

void main(tensor hm_c_dn, tensor hm_asc, tensor h_exp, tensor h_cnt,
          tensor h_tok, tensor h_slot, tensor w2_g, tensor ys)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int NG     = get_dim_size(hm_c_dn, 0) >> 8;
    const int HMAX   = get_dim_size(h_exp, 0);

    // Load-balanced across 24 TPCs at 1-row granularity (each ys row is 5120 B = 20 * 256 B -> 0 SRAM RMW races!)
    for (int tid = start[0]; tid < end[0]; ++tid) {
        int rem = tid;
        #pragma loop_unroll(1)
        for (int h = 0; h < HMAX; ++h) {
            int5 hc = {h, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(hc, h_exp));
            if (e < 0) break;
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(hc, h_cnt));
            if (rem >= cnt) {
                rem -= cnt;
                continue;
            }
            int5 gc = {e, 0, 0, 0, 0};
            const float w2g = s_f32_ld_g((__global__ float*)gen_addr(gc, w2_g)) * 0.03125f;

            #pragma loop_unroll(1)
            for (; rem < cnt; rem += 24) {
                const int m = rem;
                int5 mc = {m, h, 0, 0, 0};
                const int tok  = s_i32_ld_g((__global__ int*)gen_addr(mc, h_tok));
                const int slot = s_i32_ld_g((__global__ int*)gen_addr(mc, h_slot));
                if (slot < 0) continue;
                int5 sc_c = {0, m, h, 0, 0};
                const float64 sc = (float64)(w2g * s_f32_ld_g((__global__ float*)gen_addr(sc_c, hm_asc)));

                #pragma loop_unroll(1)
                for (int g = 0; g < NG; ++g) {
                    const int col = g << 8;
                    int5 ic0 = {col,       m, h, 0, 0};
                    int5 ic1 = {col + 128, m, h, 0, 0};
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic0, hm_c_dn));
                    const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic1, hm_c_dn));
                    bfloat128 ba, bb;
                    HSC_F32_4_TO_BF16_2(p0.v1 * sc, p1.v1 * sc, p0.v2 * sc, p1.v2 * sc, ba, bb);
                    int5 oc0 = {col,       slot, tok, 0, 0};
                    int5 oc1 = {col + 128, slot, tok, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, ba);
                    v_bf16_st_tnsr(oc1, ys, bb);
                }
            }
            rem -= cnt;
        }
    }
}
