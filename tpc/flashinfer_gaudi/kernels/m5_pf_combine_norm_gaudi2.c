// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct Prefill 24-TPC weighted gather-combine + BF16 round + RMSNorm (L=768, J=10).
// Computes comb[t] = RMSNorm(bf16(sum_{j=0..9} rw[j, t] * y_flat[slot_row[j, t]]), norm_w, eps).
// Bit-exact match to m5_moe_combine_norm_gaudi2.c.
// Tensors (dim 0 fastest):
//   y_flat   bf16 [L=768, R_flat]
//   slot_row i32  [J=10, T]
//   rw       f32  [J=10, T]
//   norm_w   bf16 [L=768]
//   comb     bf16 [L=768, T]
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [24].
#include "m5_math_gaudi2.h"

void main(tensor y_flat, tensor slot_row, tensor rw, tensor norm_w, tensor comb, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int L  = get_dim_size(y_flat, 0);
    const int NV = L >> 7;  // 6 (6 x 128 = 768)
    const int JJ = get_dim_size(slot_row, 0);
    const int T  = get_dim_size(slot_row, 1);
    const int per = (T + 23) / 24;
    const float inv_L = ink_srecip((float)L);

    float64 nw1[6], nw2[6];
    for (int v = 0; v < NV; ++v) {
        int5 nc = {v << 7, 0, 0, 0, 0};
        const float64_pair_t p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(nc, norm_w));
        nw1[v] = p.v1;
        nw2[v] = p.v2;
    }

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > T) t1 = T;
        for (int t = t0; t < t1; ++t) {
            float64 a1[6], a2[6];
            for (int v = 0; v < NV; ++v) { a1[v] = (float64)0; a2[v] = (float64)0; }

            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int r = s_i32_ld_g((__global__ int*)gen_addr(ic, slot_row));
                if (r < 0) continue;
                const float64 vw = (float64)s_f32_ld_g((__global__ float*)gen_addr(ic, rw));
                for (int v = 0; v < NV; ++v) {
                    int5 yc = {v << 7, r, 0, 0, 0};
                    const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_flat, SW_L0CS));
                    a1[v] = v_f32_mac_b(yf.v1, vw, a1[v]);
                    a2[v] = v_f32_mac_b(yf.v2, vw, a2[v]);
                }
            }

            bfloat128 mb[6];
            float64 sq = 0.0f;
            for (int v = 0; v < NV; ++v) {
                float64_pair_t ap;
                ap.v1 = a1[v]; ap.v2 = a2[v];
                mb[v] = v_convert_f32_to_bf16_all_b(ap);
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb[v]);
                sq = v_f32_mac_b(mf.v1, mf.v1, sq);
                sq = v_f32_mac_b(mf.v2, mf.v2, sq);
            }
            const float64 var = m5_r_sum64(sq) * inv_L;
            const float64 inv_rms = m5_rsqrt64(var + eps);

            for (int v = 0; v < NV; ++v) {
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb[v]);
                float64_pair_t op;
                op.v1 = (mf.v1 * inv_rms) * nw1[v];
                op.v2 = (mf.v2 * inv_rms) * nw2[v];
                int5 oc = {v << 7, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, comb, v_convert_f32_to_bf16_all_b(op));
            }
        }
    }
}
