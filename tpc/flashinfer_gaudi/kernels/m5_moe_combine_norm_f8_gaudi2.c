// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Fused MoE Combine (KS=1 or 4) + RMSNorm + Row-Wide FP8 E4M3 Quant (dim=768).
// Kills m5_row_quant_f8(comb) on all 28 MoE blocks!
// Tensors (dim 0 fastest):
//   ys     bf16 [D=768, J*KS, T]
//   rw     f32  [J=10, T]
//   norm_w bf16 [D=768]
//   out_f8 f8   [D=768, T]
//   out_sc f32  [1, T]
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_cn_vlm[6];

void main(tensor ys, tensor rw, tensor norm_w, tensor out_f8, tensor out_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D  = get_dim_size(out_f8, 0);
    const int NB = D >> 7;                   // 6
    const int J  = get_dim_size(rw, 0);      // 10
    const int KS = get_dim_size(ys, 1) / J;  // 4
    const float inv_d = ink_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        float wj[16];
        for (int j = 0; j < J; ++j) {
            int5 rc = {j, t, 0, 0, 0};
            wj[j] = s_f32_ld_g((__global__ float*)gen_addr(rc, rw));
        }

        float64 sq = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            float64 a1 = 0.0f, a2 = 0.0f;
            for (int j = 0; j < J; ++j) {
                const float64 vw = (float64)wj[j];
                float64 p1 = 0.0f, p2 = 0.0f;
                for (int ks = 0; ks < KS; ++ks) {
                    int5 yc = {d, j * KS + ks, t, 0, 0};
                    const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS));
                    p1 = p1 + yf.v1;
                    p2 = p2 + yf.v2;
                }
                a1 = v_f32_mac_b(p1, vw, a1);
                a2 = v_f32_mac_b(p2, vw, a2);
            }
            float64_pair_t ap;
            ap.v1 = a1; ap.v2 = a2;
            const bfloat128 mb = v_convert_f32_to_bf16_all_b(ap);
            m5_cn_vlm[b] = mb;
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb);
            sq = v_f32_mac_b(mf.v1, mf.v1, sq);
            sq = v_f32_mac_b(mf.v2, mf.v2, sq);
        }

        const float64 var = m5_r_sum64(sq) * inv_d;
        const float64 inv_rms = m5_rsqrt64(var + eps);
        float64 vmax = (float64)1.0e-12f;

        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(m5_cn_vlm[b]);
            float64_pair_t op;
            op.v1 = (mf.v1 * inv_rms) * wf.v1;
            op.v2 = (mf.v2 * inv_rms) * wf.v2;
            const bfloat128 ob = v_convert_f32_to_bf16_all_b(op);
            m5_cn_vlm[b] = ob;
            const float64_pair_t of = v_convert_bf16_to_f32_all_b(ob);
            vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(of.v1), v_f32_abs_b(of.v2)));
        }

        const float64 rmax = m5_r_max64(vmax);
        const float64 sc_v = (rmax + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_s = m5_recip64(sc_v);
        int5 sc_c = {0, t, 0, 0, 0};
        v_f32_st_tnsr(sc_c, out_sc, sc_v);

        for (int b = 0; b < NB; b += 2) {
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(m5_cn_vlm[b]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(m5_cn_vlm[b + 1]);
            float64_pair_t q0, q1;
            q0.v1 = f0.v1 * inv_s; q0.v2 = f0.v2 * inv_s;
            q1.v1 = f1.v1 * inv_s; q1.v2 = f1.v2 * inv_s;
            int5 oc = {b << 7, t, 0, 0, 0};
            v_f8_st_tnsr(oc, out_f8, m5_pack_f8_pair256(v_convert_f32_to_bf16_all_b(q0),
                                                        v_convert_f32_to_bf16_all_b(q1)));
        }
    }
}
