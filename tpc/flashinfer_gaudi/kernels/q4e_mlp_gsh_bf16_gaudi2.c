// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=1 fused TPC GEMV: mlp.gate_sh [1792, 2560] + mlp.sh_gate [1, 2560].
// Replaces MME d_mlp_gsh + MME d_mlp_shg + barrier with ONE 24-TPC launch (~4.5 us vs 16 us on MME!).
// Tensors (dim 0 fastest):
//   x_in     bf16 [2560, 1]
//   w_gsh    bf16 [2560, 1792]
//   w_shg    bf16 [2560, 1]
//   mlp_gsh  bf16 [1792, 1]
//   mlp_shg  bf16 [1, 1]
// Index space: [449] (448 quads of 4 rows for gate_sh + 1 item for sh_gate; 100% vector stores!).

#define GSH_SUM64_4(X0, X1, X2, X3) do {                                                            \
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

__local__ bfloat128 gsh_x[20];

void main(tensor x_in, tensor w_gsh, tensor w_shg, tensor mlp_gsh, tensor mlp_shg)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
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

    // Preload x_in [2560] into SLM once (5 KiB!)
    for (int i = 0; i < 20; ++i) {
        int5 xc = {i << 7, 0, 0, 0, 0};
        gsh_x[i] = v_bf16_ld_tnsr_b(xc, x_in);
    }

    for (int q = start[0]; q < end[0]; ++q) {
        if (q < 448) {
            const int r0 = q << 2;
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            for (int i = 0; i < 20; ++i) {
                const int k = i << 7;
                const bfloat128 xv = gsh_x[i];
                int5 w0 = {k, r0 + 0, 0, 0, 0}, w1 = {k, r0 + 1, 0, 0, 0};
                int5 w2 = {k, r0 + 2, 0, 0, 0}, w3 = {k, r0 + 3, 0, 0, 0};
                a0 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w0, w_gsh, SW_L0CS), a0, 0);
                a1 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w1, w_gsh, SW_L0CS), a1, 0);
                a2 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w2, w_gsh, SW_L0CS), a2, 0);
                a3 = v_bf16_mac_acc32_b(xv, v_bf16_ld_tnsr_b(w3, w_gsh, SW_L0CS), a3, 0);
            }
            float64 s0 = a0.v1 + a0.v2;
            float64 s1 = a1.v1 + a1.v2;
            float64 s2 = a2.v1 + a2.v2;
            float64 s3 = a3.v1 + a3.v2;
            GSH_SUM64_4(s0, s1, s2, s3);

            float64_pair_t p;
            p.v1 = v_f32_sel_eq_i32_b(ilanes, 0, s0, s2);
            p.v2 = v_f32_sel_eq_i32_b(ilanes, 0, s1, s3);
            int5 oc = {r0, 0, 0, 0, 0};
            v_bf16_st_tnsr_partial(oc, mlp_gsh, v_convert_f32_to_bf16_all_b(p), 3, 0);
        } else {
            float128 a0 = {0};
            for (int i = 0; i < 20; ++i) {
                int5 w0 = {i << 7, 0, 0, 0, 0};
                a0 = v_bf16_mac_acc32_b(gsh_x[i], v_bf16_ld_tnsr_b(w0, w_shg, SW_L0CS), a0, 0);
            }
            float64 s0 = a0.v1 + a0.v2;
            float64 d1 = s0, d2 = s0, d3 = s0;
            GSH_SUM64_4(s0, d1, d2, d3);
            float64_pair_t p;
            p.v1 = s0; p.v2 = s0;
            int5 oc = {0, 0, 0, 0, 0};
            v_bf16_st_tnsr_partial(oc, mlp_shg, v_convert_f32_to_bf16_all_b(p), 0, 0);
        }
    }
}
