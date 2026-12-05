// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct T=1 Pure-FP8 Fused HC Down [256, 8192] + silu(0.25*x) + BF16 HC Inj [4, 8192]!
// Reuses the exact same FP8 w_down [8192, 256] weight tensor used by MME in Verify/Prefill (0 duplicate weights,
// 2.0 MiB vs 4.0 MiB BF16 -> 2x faster!).
// Tensors (dim 0 fastest):
//   hn_f8     f8   [8192, 1]
//   hn_sc     f32  [64, 1]
//   w_down_f8 f8   [8192, 256]
//   w_down_s  f32  [256]       (natural per-output-row FP8 weight scale)
//   hn_bf16   bf16 [8192, 1]   (only read for work item q == 64 when with_inj != 0)
//   w_inj     bf16 [8192, 4]   (only read for work item q == 64 when with_inj != 0)
//   hc_d1     bf16 [256, 1]
//   inj_raw   bf16 [4, 1]
// Index space: [64 + with_inj] (64 x 4 = 256 down rows + optional 4 inj rows across 24 TPCs). Params: with_inj (i32).
#include "ink_math_gaudi2.h"

#define Q4HCD_SUM64_4(X0, X1, X2, X3) do {                                                          \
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
    (X0) += v_f32_shuffle_b((X0), c4, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c4, 0, (X1));         \
    (X2) += v_f32_shuffle_b((X2), c4, 0, (X2)); (X3) += v_f32_shuffle_b((X3), c4, 0, (X3));         \
    (X0) += v_f32_shuffle_b((X0), c2, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c2, 0, (X1));         \
    (X2) += v_f32_shuffle_b((X2), c2, 0, (X2)); (X3) += v_f32_shuffle_b((X3), c2, 0, (X3));         \
    (X0) += v_f32_shuffle_b((X0), c1, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c1, 0, (X1));         \
    (X2) += v_f32_shuffle_b((X2), c1, 0, (X2)); (X3) += v_f32_shuffle_b((X3), c1, 0, (X3));         \
} while (0)

void main(tensor hn_f8, tensor hn_sc, tensor w_down_f8, tensor w_down_s,
          tensor hn_bf16, tensor w_inj, tensor hc_d1, tensor inj_raw, int with_inj)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int K      = get_dim_size(hn_f8, 0);        // 8192
    const int NQ     = get_dim_size(w_down_f8, 1) >> 2; // 64
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const int64 ilanes = (int64)lanes;

    int5 scc = {0, 0, 0, 0, 0};
    const float hsc = s_f32_ld_g((__global__ float*)gen_addr(scc, hn_sc));

    for (int q = start[0]; q < end[0]; ++q) {
        const int is_inj = (q >= NQ);
        if (is_inj && !with_inj) continue;

        if (!is_inj) {
            const int r0 = q << 2;
            float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            #pragma loop_unroll(1)
            for (int k = 0; k < K; k += 256) {
                int5 xc = {k, 0, 0, 0, 0};
                const minifloat256 xv = v_f8_ld_tnsr_b(xc, hn_f8);
                int5 w0 = {k, r0 + 0, 0, 0, 0}, w1 = {k, r0 + 1, 0, 0, 0};
                int5 w2 = {k, r0 + 2, 0, 0, 0}, w3 = {k, r0 + 3, 0, 0, 0};
                a0 = v_f8_mac_acc32_b(xv, v_f8_ld_tnsr_b(w0, w_down_f8, SW_L0CS), a0, 0);
                a1 = v_f8_mac_acc32_b(xv, v_f8_ld_tnsr_b(w1, w_down_f8, SW_L0CS), a1, 0);
                a2 = v_f8_mac_acc32_b(xv, v_f8_ld_tnsr_b(w2, w_down_f8, SW_L0CS), a2, 0);
                a3 = v_f8_mac_acc32_b(xv, v_f8_ld_tnsr_b(w3, w_down_f8, SW_L0CS), a3, 0);
            }
            float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4);
            float64 s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
            float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4);
            float64 s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
            Q4HCD_SUM64_4(s0, s1, s2, s3);

            int5 ws0 = {r0 + 0, 0, 0, 0, 0}, ws1 = {r0 + 1, 0, 0, 0, 0};
            int5 ws2 = {r0 + 2, 0, 0, 0, 0}, ws3 = {r0 + 3, 0, 0, 0, 0};
            s0 *= (float64)(s_f32_ld_g((__global__ float*)gen_addr(ws0, w_down_s)) * hsc);
            s1 *= (float64)(s_f32_ld_g((__global__ float*)gen_addr(ws1, w_down_s)) * hsc);
            s2 *= (float64)(s_f32_ld_g((__global__ float*)gen_addr(ws2, w_down_s)) * hsc);
            s3 *= (float64)(s_f32_ld_g((__global__ float*)gen_addr(ws3, w_down_s)) * hsc);

            float64_pair_t p;
            p.v1 = v_f32_sel_eq_i32_b(ilanes, 0, s0, s2);
            p.v2 = v_f32_sel_eq_i32_b(ilanes, 0, s1, s3);
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p));
            const float64 q1 = bf.v1 * 0.25f;
            const float64 q2 = bf.v2 * 0.25f;
            p.v1 = q1 * ink_sigmoid(q1);
            p.v2 = q2 * ink_sigmoid(q2);
            int5 oc = {r0, 0, 0, 0, 0};
            v_bf16_st_tnsr_partial(oc, hc_d1, v_convert_f32_to_bf16_all_b(p), 3, 0);
        } else {
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            #pragma loop_unroll(1)
            for (int k = 0; k < K; k += 128) {
                int5 xc = {k, 0, 0, 0, 0};
                const bfloat128 xv = v_bf16_ld_tnsr_b(xc, hn_bf16);
                int5 w0 = {k, 0, 0, 0, 0}, w1 = {k, 1, 0, 0, 0};
                int5 w2 = {k, 2, 0, 0, 0}, w3 = {k, 3, 0, 0, 0};
                a0 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w0, w_inj, SW_L0CS), a0, 0);
                a1 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w1, w_inj, SW_L0CS), a1, 0);
                a2 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w2, w_inj, SW_L0CS), a2, 0);
                a3 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w3, w_inj, SW_L0CS), a3, 0);
            }
            float64 s0 = a0.v1 + a0.v2, s1 = a1.v1 + a1.v2;
            float64 s2 = a2.v1 + a2.v2, s3 = a3.v1 + a3.v2;
            Q4HCD_SUM64_4(s0, s1, s2, s3);
            float64_pair_t p;
            p.v1 = v_f32_sel_eq_i32_b(ilanes, 0, s0, s2);
            p.v2 = v_f32_sel_eq_i32_b(ilanes, 0, s1, s3);
            int5 oc = {0, 0, 0, 0, 0};
            v_bf16_st_tnsr_partial(oc, inj_raw, v_convert_f32_to_bf16_all_b(p), 3, 0);
        }
    }
}
