// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 Fused FP8-Rescale(ctx_kv) + K/V Prep + Sliding-Window-2048 Ring Commit (2 launches -> 1 launch!).
// Tensors (dim 0 fastest):
//   ctx_kv_raw bf16 [10240, T]
//   x_sc       f32  [64, T]
//   w_sint     f32  [10240]
//   k_norms    bf16 [128, 5]
//   cs_ctx     f32  [64, 4, T]
//   pos0       i32  [2]
//   ctx_k_ring bf16 [128, 2048, 8, 5]
//   ctx_v_ring bf16 [128, 2048, 8, 5]
// Index space: [40, T]. Params: eps (f32).
#include "norm_math_gaudi2.h"

void main(tensor ctx_kv_raw, tensor x_sc, tensor w_sint, tensor k_norms,
          tensor cs_ctx, tensor pos0, tensor ctx_k_ring, tensor ctx_v_ring, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int KV     = get_dim_size(ctx_k_ring, 2);  // 8 or 2
    const int K_DIM  = KV << 7;                      // 1024 or 256
    const int L_STR  = K_DIM << 1;                   // 2048 or 512
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    pc[0] = 1;
    const int vt_in = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    int t_lim = end[1];
    if (vt_in > 0 && vt_in < t_lim) t_lim = vt_in;

    bfloat128 kw_arr[5];
    for (int L = 0; L < 5; ++L) {
        int5 nc = {0, L, 0, 0, 0};
        kw_arr[L] = v_bf16_ld_tnsr_b(nc, k_norms);
    }

    for (int t = start[1]; t < t_lim; ++t) {
        const int slot = (p0 + t) & 2047;
        int5 scc = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(scc, x_sc));
        int5 rc = {0, 0, t, 0, 0};
        const float64 cos_e = v_f32_ld_tnsr_b(rc, cs_ctx);
        rc[1] = 1; const float64 cos_o = v_f32_ld_tnsr_b(rc, cs_ctx);
        rc[1] = 2; const float64 sin_e = v_f32_ld_tnsr_b(rc, cs_ctx);
        rc[1] = 3; const float64 sin_o = v_f32_ld_tnsr_b(rc, cs_ctx);

        for (int lh = start[0]; lh < end[0]; ++lh) {
            const int L = lh / KV;
            const int kv = lh - L * KV;
            const int lbase = L * L_STR;
            const int kcol = lbase + (kv << 7);
            const int vcol = lbase + K_DIM + (kv << 7);
            const bfloat128 kw = kw_arr[L];

            int5 kc = {kcol, t, 0, 0, 0};
            int5 vc = {vcol, t, 0, 0, 0};
            int5 ks0 = {kcol, 0, 0, 0, 0}, ks1 = {kcol + 64, 0, 0, 0, 0};
            int5 vs0 = {vcol, 0, 0, 0, 0}, vs1 = {vcol + 64, 0, 0, 0, 0};
            float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, ctx_kv_raw, SW_L0CS));
            float64_pair_t vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(vc, ctx_kv_raw, SW_L0CS));
            kf.v1 = kf.v1 * (v_f32_ld_tnsr_b(ks0, w_sint) * xs);
            kf.v2 = kf.v2 * (v_f32_ld_tnsr_b(ks1, w_sint) * xs);
            vf.v1 = vf.v1 * (v_f32_ld_tnsr_b(vs0, w_sint) * xs);
            vf.v2 = vf.v2 * (v_f32_ld_tnsr_b(vs1, w_sint) * xs);

            const float64 sq = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
            const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps);
            kf.v1 = kf.v1 * inv;
            kf.v2 = kf.v2 * inv;
            const bfloat128 kn = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(kf), kw);
            kf = v_convert_bf16_to_f32_all_b(kn);

            const float64 p1 = v_f32_mov_dual_group_all_b(kf.v1, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v1);
            const float64 p2 = v_f32_mov_dual_group_all_b(kf.v2, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v2);
            float64_pair_t rk;
            rk.v1 = v_f32_mac_b(p1, sin_e, kf.v1 * cos_e);
            rk.v2 = v_f32_mac_b(p2, sin_o, kf.v2 * cos_o);

            int5 oc = {0, slot, kv, L, 0};
            v_bf16_st_tnsr(oc, ctx_k_ring, v_convert_f32_to_bf16_all_b(rk));
            v_bf16_st_tnsr(oc, ctx_v_ring, v_convert_f32_to_bf16_all_b(vf));
        }
    }
}
