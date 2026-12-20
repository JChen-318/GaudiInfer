// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp / Qwen4Moe DFlash2 VeriCompact: gather from linear unrotated (K_raw, V)
// + exact NeoX compact Re-RoPE (0..2047) into existing (ctx_k_ring, ctx_v_ring).
// Generalized for KV=2 (Qwen4-35B-A3B) and KV=8 (Qwen3.8-Flash-Next).
// Tensors (dim 0 fastest):
//   k_raw      bf16 [128, cap, KV, 5]
//   v_raw      bf16 [128, cap, KV, 5]
//   sel_pos    i32  [2048]
//   cs_compact f32  [64, 4, 2048]
//   k_ring     bf16 [128, 2048, KV, 5]
//   v_ring     bf16 [128, 2048, KV, 5]
// Index space: [64, 5*KV]. Params: n_valid (<= 2048).
#include "norm_math_gaudi2.h"

void main(tensor k_raw, tensor v_raw, tensor sel_pos, tensor cs_compact,
          tensor k_ring, tensor v_ring, int n_valid)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int KV = get_dim_size(k_ring, 2);
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;

    for (int bg = start[0]; bg < end[0]; ++bg) {
        const int m0 = bg << 5;
        if (m0 >= n_valid) continue;
        int m1 = m0 + 32;
        if (m1 > n_valid) m1 = n_valid;

        for (int m = m0; m < m1; ++m) {
            int5 sc = {m, 0, 0, 0, 0};
            const int src_p = s_i32_ld_g((__global__ int*)gen_addr(sc, sel_pos));
            int5 rc = {0, 0, m, 0, 0};
            const float64 cos_e = v_f32_ld_tnsr_b(rc, cs_compact, SW_L0CS);
            rc[1] = 1; const float64 cos_o = v_f32_ld_tnsr_b(rc, cs_compact, SW_L0CS);
            rc[1] = 2; const float64 sin_e = v_f32_ld_tnsr_b(rc, cs_compact, SW_L0CS);
            rc[1] = 3; const float64 sin_o = v_f32_ld_tnsr_b(rc, cs_compact, SW_L0CS);

            for (int lh = start[1]; lh < end[1]; ++lh) {
                const int L = lh / KV;
                const int kv = lh - L * KV;
                int5 ic = {0, src_p, kv, L, 0};
                int5 oc = {0, m, kv, L, 0};
                const float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, k_raw, SW_L0CS));
                const bfloat128 vb = v_bf16_ld_tnsr_b(ic, v_raw, SW_L0CS);

                const float64 p1 = v_f32_mov_dual_group_all_b(kf.v1, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v1);
                const float64 p2 = v_f32_mov_dual_group_all_b(kf.v2, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v2);
                float64_pair_t rk;
                rk.v1 = v_f32_mac_b(p1, sin_e, kf.v1 * cos_e);
                rk.v2 = v_f32_mac_b(p2, sin_o, kf.v2 * cos_o);

                v_bf16_st_tnsr(oc, k_ring, v_convert_f32_to_bf16_all_b(rk));
                v_bf16_st_tnsr(oc, v_ring, vb);
            }
        }
    }
}
