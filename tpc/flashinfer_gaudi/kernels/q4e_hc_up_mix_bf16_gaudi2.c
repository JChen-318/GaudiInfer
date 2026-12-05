// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=1 fused TPC GEMV: hc_up [10240, 320] + sigmoid + 4-stream HC mix -> x_in [2560, 1].
// Replaces MME d_hc_up + TPC q4e_hc_mix + MME<->TPC barrier with ONE 24-TPC launch (~4 us vs 17.4 us!).
// Tensors (dim 0 fastest):
//   hc_d1 bf16 [320, 1]
//   w_up  bf16 [320, 10240]
//   hn    bf16 [10240, 1]
//   x_in  bf16 [2560, 1]
// Index space: [160] (160 x 16 = 2560 channels across 24 TPCs; each channel computes all 4 streams via SUM64_4!).
#include "ink_math_gaudi2.h"

#define HCU_SUM64_4(X0, X1, X2, X3) do {                                                            \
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

void main(tensor hc_d1, tensor w_up, tensor hn, tensor x_in)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = 2560;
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

    // Load all 320 elements of hc_d1 ONCE into 3 VRF registers (OOB lanes 64..127 of d2 zeroed by HW!)
    int5 dc = {0, 0, 0, 0, 0};
    const bfloat128 d0 = v_bf16_ld_tnsr_b(dc, hc_d1);
    dc[0] = 128; const bfloat128 d1 = v_bf16_ld_tnsr_b(dc, hc_d1);
    dc[0] = 256; const bfloat128 d2 = v_bf16_ld_tnsr_b(dc, hc_d1);

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int c0 = blk << 4;  // 16 channels per block
        float64 u0e = 0.0f, u0o = 0.0f;
        float64 u1e = 0.0f, u1o = 0.0f;
        float64 u2e = 0.0f, u2o = 0.0f;
        float64 u3e = 0.0f, u3o = 0.0f;

        for (int j = 0; j < 16; ++j) {
            const int c = c0 + j;
            int5 w0 = {0, c,         0, 0, 0};
            int5 w1 = {0, c + H,     0, 0, 0};
            int5 w2 = {0, c + 2 * H, 0, 0, 0};
            int5 w3 = {0, c + 3 * H, 0, 0, 0};

            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            a0 = v_bf16_mac_acc32_b(d0, v_bf16_ld_tnsr_b(w0, w_up, SW_L0CS), a0, 0);
            a1 = v_bf16_mac_acc32_b(d0, v_bf16_ld_tnsr_b(w1, w_up, SW_L0CS), a1, 0);
            a2 = v_bf16_mac_acc32_b(d0, v_bf16_ld_tnsr_b(w2, w_up, SW_L0CS), a2, 0);
            a3 = v_bf16_mac_acc32_b(d0, v_bf16_ld_tnsr_b(w3, w_up, SW_L0CS), a3, 0);
            w0[0] = 128; w1[0] = 128; w2[0] = 128; w3[0] = 128;
            a0 = v_bf16_mac_acc32_b(d1, v_bf16_ld_tnsr_b(w0, w_up, SW_L0CS), a0, 0);
            a1 = v_bf16_mac_acc32_b(d1, v_bf16_ld_tnsr_b(w1, w_up, SW_L0CS), a1, 0);
            a2 = v_bf16_mac_acc32_b(d1, v_bf16_ld_tnsr_b(w2, w_up, SW_L0CS), a2, 0);
            a3 = v_bf16_mac_acc32_b(d1, v_bf16_ld_tnsr_b(w3, w_up, SW_L0CS), a3, 0);
            w0[0] = 256; w1[0] = 256; w2[0] = 256; w3[0] = 256;
            a0 = v_bf16_mac_acc32_b(d2, v_bf16_ld_tnsr_b(w0, w_up, SW_L0CS), a0, 0);
            a1 = v_bf16_mac_acc32_b(d2, v_bf16_ld_tnsr_b(w1, w_up, SW_L0CS), a1, 0);
            a2 = v_bf16_mac_acc32_b(d2, v_bf16_ld_tnsr_b(w2, w_up, SW_L0CS), a2, 0);
            a3 = v_bf16_mac_acc32_b(d2, v_bf16_ld_tnsr_b(w3, w_up, SW_L0CS), a3, 0);

            float64 s0 = a0.v1 + a0.v2;
            float64 s1 = a1.v1 + a1.v2;
            float64 s2 = a2.v1 + a2.v2;
            float64 s3 = a3.v1 + a3.v2;
            HCU_SUM64_4(s0, s1, s2, s3);

            const int p = j >> 1;
            if ((j & 1) == 0) {
                u0e = v_f32_sel_eq_i32_b(ilanes, p, s0, u0e);
                u1e = v_f32_sel_eq_i32_b(ilanes, p, s1, u1e);
                u2e = v_f32_sel_eq_i32_b(ilanes, p, s2, u2e);
                u3e = v_f32_sel_eq_i32_b(ilanes, p, s3, u3e);
            } else {
                u0o = v_f32_sel_eq_i32_b(ilanes, p, s0, u0o);
                u1o = v_f32_sel_eq_i32_b(ilanes, p, s1, u1o);
                u2o = v_f32_sel_eq_i32_b(ilanes, p, s2, u2o);
                u3o = v_f32_sel_eq_i32_b(ilanes, p, s3, u3o);
            }
        }

        // Load the 4 HC stream vectors AFTER the dot-product loop (frees 8 VRF regs -> 0 spills!)
        int5 hc0 = {c0,         0, 0, 0, 0};
        int5 hc1 = {c0 + H,     0, 0, 0, 0};
        int5 hc2 = {c0 + 2 * H, 0, 0, 0, 0};
        int5 hc3 = {c0 + 3 * H, 0, 0, 0, 0};
        const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, hn));
        const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, hn));
        const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc2, hn));
        const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc3, hn));

        // Exact sigmoid(u) * hn mean over 4 streams -> store 16 elements to x_in
        float64_pair_t x;
        x.v1 = (ink_sigmoid(u0e) * h0.v1 + ink_sigmoid(u1e) * h1.v1 +
                ink_sigmoid(u2e) * h2.v1 + ink_sigmoid(u3e) * h3.v1) * 0.25f;
        x.v2 = (ink_sigmoid(u0o) * h0.v2 + ink_sigmoid(u1o) * h1.v2 +
                ink_sigmoid(u2o) * h2.v2 + ink_sigmoid(u3o) * h3.v2) * 0.25f;
        int5 oc = {c0, 0, 0, 0, 0};
        v_bf16_st_tnsr_partial(oc, x_in, v_convert_f32_to_bf16_all_b(x), 15, 0);
    }
}
