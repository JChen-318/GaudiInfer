// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp / Qwen4Moe DFlash2 VeriCompact: BF16 ingest -> linear unrotated RMSNorm'd (K_raw, V) [128, cap, KV, 5].
// Matches q4e_df2_ctx_kv_prep_bf16_gaudi2.c bit-for-bit, minus RoPE and ring wrap (& 2047).
// Tensors (dim 0 fastest):
//   ctx_kv_raw bf16 [N_kv, T]
//   k_norms    bf16 [128, 5]
//   pos0       i32  [2]            (p0 = start pos, vt_in = valid tokens)
//   k_raw_out  bf16 [128, cap, KV, 5]
//   v_raw_out  bf16 [128, cap, KV, 5]
// Index space: [5*KV, T]. Params: eps (f32).
#include "norm_math_gaudi2.h"

void main(tensor ctx_kv_raw, tensor k_norms, tensor pos0,
          tensor k_raw_out, tensor v_raw_out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    pc[0] = 1;
    const int vt_in = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int cap = get_dim_size(k_raw_out, 1);
    int t_lim = end[1];
    if (vt_in > 0 && vt_in < t_lim) t_lim = vt_in;

    bfloat128 kw_arr[5];
    for (int L = 0; L < 5; ++L) {
        int5 nc = {0, L, 0, 0, 0};
        kw_arr[L] = v_bf16_ld_tnsr_b(nc, k_norms);
    }

    const int KV = get_dim_size(k_raw_out, 2);
    const int k_str = KV << 7;
    const int l_str = k_str << 1;

    for (int t = start[1]; t < t_lim; ++t) {
        const int pos = p0 + t;
        if (pos < 0 || pos >= cap) continue;
        for (int lh = start[0]; lh < end[0]; ++lh) {
            const int L = lh / KV;
            const int kv = lh - L * KV;
            const int lbase = L * l_str;
            const bfloat128 kw = kw_arr[L];

            int5 kc = {lbase + (kv << 7), t, 0, 0, 0};
            int5 vc = {lbase + k_str + (kv << 7), t, 0, 0, 0};
            const bfloat128 kb = v_bf16_ld_tnsr_b(kc, ctx_kv_raw, SW_L0CS);
            const bfloat128 vb = v_bf16_ld_tnsr_b(vc, ctx_kv_raw, SW_L0CS);
            float64_pair_t kf = v_convert_bf16_to_f32_all_b(kb);
            const float64 sq = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
            const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps);
            kf.v1 = kf.v1 * inv;
            kf.v2 = kf.v2 * inv;
            const bfloat128 kn = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(kf), kw);

            int5 oc = {0, pos, kv, L, 0};
            v_bf16_st_tnsr(oc, k_raw_out, kn);
            v_bf16_st_tnsr(oc, v_raw_out, vb);
        }
    }
}
