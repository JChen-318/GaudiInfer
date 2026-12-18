// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL MTP Post-Linear Rescale + Dual RMSNorm + FP8 E4M3 Quant (attn_norm & sc_norm).
// Tensors (dim 0 fastest):
//   raw      bf16 [H=3072, T]
//   x_sc     f32  [1, T]
//   w_sc_int f32  [H=3072]    (pre-interleaved)
//   attn_nw  bf16 [H=3072]
//   sc_nw    bf16 [H=3072]
//   res_out  bf16 [H=3072, T]
//   xa_bf    bf16 [H=3072, T]
//   xa_f8    f8   [H=3072, T]
//   xa_sc    f32  [1, T]
//   xsc_bf   bf16 [H=3072, T]
//   xsc_f8   f8   [H=3072, T]
//   xsc_sc   f32  [1, T]
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_mdn_r[24];
__local__ bfloat128 m5_mdn_t[24];

void main(tensor raw, tensor x_sc, tensor w_sc_int, tensor attn_nw, tensor sc_nw,
          tensor res_out, tensor xa_bf, tensor xa_f8, tensor xa_sc,
          tensor xsc_bf, tensor xsc_f8, tensor xsc_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(raw, 0);
    const int NB = H >> 7;  // 24
    const int NP = H >> 8;  // 12
    const float inv_h = ink_srecip((float)H);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 xc = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));

        float64 sq = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 rc = {d, t, 0, 0, 0};
            int5 w0 = {d, 0, 0, 0, 0}, w1 = {d + 64, 0, 0, 0, 0};
            const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, raw, SW_L0CS));
            float64_pair_t rp;
            rp.v1 = (rf.v1 * xs) * v_f32_ld_tnsr_b(w0, w_sc_int, SW_L0CS);
            rp.v2 = (rf.v2 * xs) * v_f32_ld_tnsr_b(w1, w_sc_int, SW_L0CS);
            const bfloat128 rb = v_convert_f32_to_bf16_all_b(rp);
            v_bf16_st_tnsr(rc, res_out, rb);
            m5_mdn_r[b] = rb;
            const float64_pair_t rbf = v_convert_bf16_to_f32_all_b(rb);
            sq = v_f32_mac_b(rbf.v1, rbf.v1, sq);
            sq = v_f32_mac_b(rbf.v2, rbf.v2, sq);
        }
        const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_h + eps);

        // Pass A: attn_norm -> xa_bf, xa_f8, xa_sc
        bfloat128 mx_a = (bfloat128)(bf16)0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, attn_nw, SW_L0CS));
            const float64_pair_t rf = v_convert_bf16_to_f32_all_b(m5_mdn_r[b]);
            float64_pair_t op;
            op.v1 = (rf.v1 * inv_rms) * wf.v1;
            op.v2 = (rf.v2 * inv_rms) * wf.v2;
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(op);
            m5_mdn_t[b] = yb;
            mx_a = v_bf16_max_b(mx_a, v_bf16_abs_b(yb));
            int5 oc = {d, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, xa_bf, yb);
        }
        {
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx_a);
            const float64 sc_v = (m5_r_max64(v_f32_max_b(mxf.v1, mxf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_v = m5_recip64(sc_v);
            const float64_pair_t invp = {inv_v, inv_v};
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
            int5 scc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(scc, xa_sc, sc_v);
            for (int p = 0; p < NP; ++p) {
                int5 oc = {p << 8, t, 0, 0, 0};
                v_f8_st_tnsr(oc, xa_f8, m5_pack_f8_pair256(m5_mdn_t[p * 2] * inv_b, m5_mdn_t[p * 2 + 1] * inv_b));
            }
        }

        // Pass B: sc_norm -> xsc_bf, xsc_f8, xsc_sc
        bfloat128 mx_s = (bfloat128)(bf16)0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, sc_nw, SW_L0CS));
            const float64_pair_t rf = v_convert_bf16_to_f32_all_b(m5_mdn_r[b]);
            float64_pair_t op;
            op.v1 = (rf.v1 * inv_rms) * wf.v1;
            op.v2 = (rf.v2 * inv_rms) * wf.v2;
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(op);
            m5_mdn_t[b] = yb;
            mx_s = v_bf16_max_b(mx_s, v_bf16_abs_b(yb));
            int5 oc = {d, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, xsc_bf, yb);
        }
        {
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx_s);
            const float64 sc_v = (m5_r_max64(v_f32_max_b(mxf.v1, mxf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_v = m5_recip64(sc_v);
            const float64_pair_t invp = {inv_v, inv_v};
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
            int5 scc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(scc, xsc_sc, sc_v);
            for (int p = 0; p < NP; ++p) {
                int5 oc = {p << 8, t, 0, 0, 0};
                v_f8_st_tnsr(oc, xsc_f8, m5_pack_f8_pair256(m5_mdn_t[p * 2] * inv_b, m5_mdn_t[p * 2 + 1] * inv_b));
            }
        }
    }
}
