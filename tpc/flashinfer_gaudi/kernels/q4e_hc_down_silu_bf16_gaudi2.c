// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=1 fused TPC GEMV: hc_down [320, 10240] + silu(x * 0.25) + optional hc_inj [4, 10240].
// Replaces MME d_hc_down + MME d_hc_inj + TPC hc_silu_qtr + 2 MME<->TPC barriers with ONE 24-TPC launch (~4 us vs 18 us!).
// Tensors (dim 0 fastest):
//   hn      bf16 [10240, 1]
//   w_down  bf16 [10240, 320]
//   w_inj   bf16 [10240, 4]    (only read for work item q == 80 when with_inj != 0)
//   hc_d1   bf16 [320, 1]      (output of silu(bf16(hn @ w_down^T) * 0.25))
//   inj_raw bf16 [4, 1]        (output of bf16(hn @ w_inj^T) when with_inj != 0)
// Index space: [80 + with_inj] (each item computes 4 output rows using 4-way SWP + SUM64_4; 100% vector stores!).
// Params: with_inj (i32: 0 or 1).
#include "ink_math_gaudi2.h"

#define HC_SUM64_4(X0, X1, X2, X3) do {                                                             \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, all_dg, (X0));                 \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, all_dg, (X1));                 \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, all_dg, (X2));                 \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, all_dg, (X3));                 \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, all_dg, (X0));                 \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, all_dg, (X1));                 \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, all_dg, (X2));                 \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, all_dg, (X3));                 \
    (X0) += v_f32_mov_group_b((X0), 0xffffffff, swap_g, (X0));                                      \
    (X1) += v_f32_mov_group_b((X1), 0xffffffff, swap_g, (X1));                                      \
    (X2) += v_f32_mov_group_b((X2), 0xffffffff, swap_g, (X2));                                      \
    (X3) += v_f32_mov_group_b((X3), 0xffffffff, swap_g, (X3));                                      \
    (X0) += v_f32_shuffle_b((X0), c4, 0, (X0));                                                     \
    (X1) += v_f32_shuffle_b((X1), c4, 0, (X1));                                                     \
    (X2) += v_f32_shuffle_b((X2), c4, 0, (X2));                                                     \
    (X3) += v_f32_shuffle_b((X3), c4, 0, (X3));                                                     \
    (X0) += v_f32_shuffle_b((X0), c2, 0, (X0));                                                     \
    (X1) += v_f32_shuffle_b((X1), c2, 0, (X1));                                                     \
    (X2) += v_f32_shuffle_b((X2), c2, 0, (X2));                                                     \
    (X3) += v_f32_shuffle_b((X3), c2, 0, (X3));                                                     \
    (X0) += v_f32_shuffle_b((X0), c1, 0, (X0));                                                     \
    (X1) += v_f32_shuffle_b((X1), c1, 0, (X1));                                                     \
    (X2) += v_f32_shuffle_b((X2), c1, 0, (X2));                                                     \
    (X3) += v_f32_shuffle_b((X3), c1, 0, (X3));                                                     \
} while (0)

void main(tensor hn, tensor w_down, tensor w_inj, tensor hc_d1, tensor inj_raw, int with_inj)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(hn, 0);  // 10240
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7;
    const uint64 c4u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const int64 ilanes = (int64)lanes;

    for (int q = start[0]; q < end[0]; ++q) {
        const int is_inj = (q >= 80);
        if (is_inj && !with_inj) continue;
        const int r0 = is_inj ? 0 : (q << 2);

        float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        if (!is_inj) {
            for (int k = 0; k < K; k += 128) {
                int5 xc = {k, 0, 0, 0, 0};
                const bfloat128 xv = v_bf16_ld_tnsr_b(xc, hn);
                int5 w0 = {k, r0 + 0, 0, 0, 0}, w1 = {k, r0 + 1, 0, 0, 0};
                int5 w2 = {k, r0 + 2, 0, 0, 0}, w3 = {k, r0 + 3, 0, 0, 0};
                a0 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w0, w_down, SW_L0CS), a0, 0);
                a1 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w1, w_down, SW_L0CS), a1, 0);
                a2 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w2, w_down, SW_L0CS), a2, 0);
                a3 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w3, w_down, SW_L0CS), a3, 0);
            }
        } else {
            for (int k = 0; k < K; k += 128) {
                int5 xc = {k, 0, 0, 0, 0};
                const bfloat128 xv = v_bf16_ld_tnsr_b(xc, hn);
                int5 w0 = {k, 0, 0, 0, 0}, w1 = {k, 1, 0, 0, 0};
                int5 w2 = {k, 2, 0, 0, 0}, w3 = {k, 3, 0, 0, 0};
                a0 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w0, w_inj, SW_L0CS), a0, 0);
                a1 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w1, w_inj, SW_L0CS), a1, 0);
                a2 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w2, w_inj, SW_L0CS), a2, 0);
                a3 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w3, w_inj, SW_L0CS), a3, 0);
            }
        }

        float64 s0 = a0.v1 + a0.v2;
        float64 s1 = a1.v1 + a1.v2;
        float64 s2 = a2.v1 + a2.v2;
        float64 s3 = a3.v1 + a3.v2;
        HC_SUM64_4(s0, s1, s2, s3);

        // Pack 4 outputs into ev[0..1], od[0..1] (lanes 0,1 of v1 and v2 -> elements 0,1,2,3 of bfloat128!)
        float64_pair_t p;
        p.v1 = v_f32_sel_eq_i32_b(ilanes, 0, s0, s2);
        p.v2 = v_f32_sel_eq_i32_b(ilanes, 0, s1, s3);
        if (!is_inj) {
            // Round to BF16 first (matching MME output), then silu(0.25 * x)
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p));
            const float64 q1 = bf.v1 * 0.25f;
            const float64 q2 = bf.v2 * 0.25f;
            p.v1 = q1 * ink_sigmoid(q1);
            p.v2 = q2 * ink_sigmoid(q2);
            int5 oc = {r0, 0, 0, 0, 0};
            v_bf16_st_tnsr_partial(oc, hc_d1, v_convert_f32_to_bf16_all_b(p), 3, 0);
        } else {
            int5 oc = {0, 0, 0, 0, 0};
            v_bf16_st_tnsr_partial(oc, inj_raw, v_convert_f32_to_bf16_all_b(p), 3, 0);
        }
    }
}
