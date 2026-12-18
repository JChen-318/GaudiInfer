// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL MTP Fused FP8-Rescale + Single-Stream Residual Add + RMSNorm + FP8 E4M3 Quant.
// Handles both mid-block (add_two=0: res_mid = res_in + wo, ffn_norm -> x_ffn)
// and final block (add_two=1: res_fin = res_mid + (routed + shared), mtp_norm -> h_out + h_out_f8).
// Tensors (dim 0 fastest):
//   res_in  bf16 [H=3072, T]
//   raw1    bf16 [H=3072, T]
//   sc1     f32  [1, T]
//   wsc1    f32  [H=3072]   (pre-interleaved)
//   raw2    bf16 [H=3072, T]
//   sc2     f32  [1, T]
//   wsc2    f32  [H=3072]   (pre-interleaved)
//   norm_w  bf16 [H=3072]
//   res_out bf16 [H=3072, T]
//   y_bf    bf16 [H=3072, T]
//   y_f8    f8   [H=3072, T]
//   y_sc    f32  [1, T]
// Scalar params: eps (float, 1e-5f), add_two (int: 0 or 1).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_man_vlm[24];

void main(tensor res_in, tensor raw1, tensor sc1, tensor wsc1,
          tensor raw2, tensor sc2, tensor wsc2, tensor norm_w,
          tensor res_out, tensor y_bf, tensor y_f8, tensor y_sc,
          float eps, int add_two)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(res_in, 0);
    const int NB = H >> 7;  // 24
    const int NP = H >> 8;  // 12
    const float inv_h = ink_srecip((float)H);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 xc = {0, t, 0, 0, 0};
        const float64 xs1 = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, sc1));
        const float64 xs2 = add_two ? (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, sc2)) : (float64)0.0f;

        float64 sq = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 rc = {d, t, 0, 0, 0};
            int5 w0 = {d, 0, 0, 0, 0}, w1 = {d + 64, 0, 0, 0, 0};

            const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, raw1, SW_L0CS));
            float64_pair_t yp;
            yp.v1 = (r1.v1 * xs1) * v_f32_ld_tnsr_b(w0, wsc1, SW_L0CS);
            yp.v2 = (r1.v2 * xs1) * v_f32_ld_tnsr_b(w1, wsc1, SW_L0CS);
            float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yp));

            if (add_two) {
                const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, raw2, SW_L0CS));
                float64_pair_t y2p;
                y2p.v1 = (r2.v1 * xs2) * v_f32_ld_tnsr_b(w0, wsc2, SW_L0CS);
                y2p.v2 = (r2.v2 * xs2) * v_f32_ld_tnsr_b(w1, wsc2, SW_L0CS);
                const float64_pair_t y2f = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y2p));
                float64_pair_t sp;
                sp.v1 = yf.v1 + y2f.v1;
                sp.v2 = yf.v2 + y2f.v2;
                yf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(sp));
            }

            const float64_pair_t ri = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, res_in, SW_L0CS));
            float64_pair_t rp;
            rp.v1 = ri.v1 + yf.v1;
            rp.v2 = ri.v2 + yf.v2;
            const bfloat128 rb = v_convert_f32_to_bf16_all_b(rp);
            v_bf16_st_tnsr(rc, res_out, rb);
            m5_man_vlm[b] = rb;
            const float64_pair_t rbf = v_convert_bf16_to_f32_all_b(rb);
            sq = v_f32_mac_b(rbf.v1, rbf.v1, sq);
            sq = v_f32_mac_b(rbf.v2, rbf.v2, sq);
        }

        const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_h + eps);
        bfloat128 mx = (bfloat128)(bf16)0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
            const float64_pair_t rf = v_convert_bf16_to_f32_all_b(m5_man_vlm[b]);
            float64_pair_t op;
            op.v1 = (rf.v1 * inv_rms) * wf.v1;
            op.v2 = (rf.v2 * inv_rms) * wf.v2;
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(op);
            m5_man_vlm[b] = yb;
            mx = v_bf16_max_b(mx, v_bf16_abs_b(yb));
            int5 oc = {d, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, y_bf, yb);
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
        const float64 sc_v = (m5_r_max64(v_f32_max_b(mxf.v1, mxf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_v = m5_recip64(sc_v);
        const float64_pair_t invp = {inv_v, inv_v};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, y_sc, sc_v);

        for (int p = 0; p < NP; ++p) {
            int5 oc = {p << 8, t, 0, 0, 0};
            v_f8_st_tnsr(oc, y_f8, m5_pack_f8_pair256(m5_man_vlm[p * 2] * inv_b, m5_man_vlm[p * 2 + 1] * inv_b));
        }
    }
}
