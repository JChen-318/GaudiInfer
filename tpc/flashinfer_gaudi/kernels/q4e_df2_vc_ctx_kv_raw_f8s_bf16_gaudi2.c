// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp / Qwen4Moe DFlash2 VeriCompact: fused FP8-rescale + linear unrotated RMSNorm'd (K_raw, V) [128, cap, KV, 5].
// Matches q4e_df2_ctx_kv_prep_f8s_bf16_gaudi2.c bit-for-bit, minus RoPE and ring wrap (& 2047).
// Tensors (dim 0 fastest):
//   ctx_kv_raw bf16 [N_kv, T]
//   x_sc       f32  [64, T]
//   w_sint     f32  [N_kv]
//   k_norms    bf16 [128, 5]
//   pos0       i32  [2]
//   k_raw_out  bf16 [128, cap, KV, 5]
//   v_raw_out  bf16 [128, cap, KV, 5]
// Index space: [5*KV, T]. Params: eps (f32).
#include "norm_math_gaudi2.h"

void main(tensor ctx_kv_raw, tensor x_sc, tensor w_sint, tensor k_norms,
          tensor pos0, tensor k_raw_out, tensor v_raw_out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int KV     = get_dim_size(k_raw_out, 2);
    const int K_DIM  = KV << 7;
    const int L_STR  = K_DIM << 1;
    const int cap    = get_dim_size(k_raw_out, 1);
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
        const int pos = p0 + t;
        if (pos < 0 || pos >= cap) continue;
        int5 scc = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(scc, x_sc));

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

            int5 oc = {0, pos, kv, L, 0};
            v_bf16_st_tnsr(oc, k_raw_out, kn);
            v_bf16_st_tnsr(oc, v_raw_out, v_convert_f32_to_bf16_all_b(vf));
        }
    }
}
