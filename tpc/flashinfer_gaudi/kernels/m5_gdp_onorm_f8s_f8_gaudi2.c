// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Fused FP8-Rescale Gate + Mamba-2 Gated RMSNorm + Row-Wide FP8 E4M3 Quantization.
// Kills both m5_fp8_rescale_bf16(gate) AND m5_row_quant_f8(gdp_og) on all 32 GDP blocks!
// Tensors (dim 0 fastest):
//   y_in     f32  [64, 24, T]
//   qkvg_raw bf16 [18432, T]     (gate lives at offset 16896..18431)
//   x_sc     f32  [1, T]         (input FP8 scale for qkvg)
//   w_sc_lin f32  [18432]        (linear FP8 weight scale for qkvg)
//   o_norm   bf16 [1536]
//   out_f8   f8   [1536, T]
//   out_sc   f32  [1, T]
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_og_vlm[12];

void main(tensor y_in, tensor qkvg_raw, tensor x_sc, tensor w_sc_lin, tensor o_norm,
          tensor out_f8, tensor out_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float inv64 = 1.0f / 64.0f;

    for (int t = start[0]; t < end[0]; ++t) {
        int5 xc = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
        float64 vmax = (float64)1.0e-12f;

        for (int p = 0; p < 12; ++p) {
            const int h0 = p << 1;
            const int off = p << 7;
            int5 wc = {off, 0, 0, 0, 0};
            const float64_pair_t wf = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, o_norm, SW_L0CS));

            int5 yc0 = {0, h0,     t, 0, 0};
            int5 yc1 = {0, h0 + 1, t, 0, 0};
            const float64 y0 = m5_bf16_round(v_f32_ld_tnsr_b(yc0, y_in, SW_L0CS));
            const float64 y1 = m5_bf16_round(v_f32_ld_tnsr_b(yc1, y_in, SW_L0CS));

            int5 gc = {16896 + off, t, 0, 0, 0};
            const float64_pair_t gr = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(gc, qkvg_raw, SW_L0CS));
            int5 ws0c = {16896 + off,      0, 0, 0, 0};
            int5 ws1c = {16896 + off + 64, 0, 0, 0, 0};
            const float64 g0 = m5_bf16_round((gr.v1 * xs) * v_f32_ld_tnsr_b(ws0c, w_sc_lin, SW_L0CS));
            const float64 g1 = m5_bf16_round((gr.v2 * xs) * v_f32_ld_tnsr_b(ws1c, w_sc_lin, SW_L0CS));

            const float64 yg0 = y0 * (g0 * ink_sigmoid(g0));
            const float64 yg1 = y1 * (g1 * ink_sigmoid(g1));

            const float64 inv0 = m5_rsqrt64(m5_r_sum64(yg0 * yg0) * inv64 + eps);
            const float64 inv1 = m5_rsqrt64(m5_r_sum64(yg1 * yg1) * inv64 + eps);

            const float64 o0 = (yg0 * inv0) * wf.v1;
            const float64 o1 = (yg1 * inv1) * wf.v2;
            const bfloat128 ob = m5_f32_pair_to_bf16_linear(o0, o1);
            m5_og_vlm[p] = ob;
            const float64_pair_t of = v_convert_bf16_to_f32_all_b(ob);
            vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(of.v1), v_f32_abs_b(of.v2)));
        }

        const float64 rmax = m5_r_max64(vmax);
        const float64 sc_v = (rmax + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_s = m5_recip64(sc_v);
        int5 sc_c = {0, t, 0, 0, 0};
        v_f32_st_tnsr(sc_c, out_sc, sc_v);

        for (int p = 0; p < 12; p += 2) {
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(m5_og_vlm[p]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(m5_og_vlm[p + 1]);
            float64_pair_t q0, q1;
            q0.v1 = f0.v1 * inv_s; q0.v2 = f0.v2 * inv_s;
            q1.v1 = f1.v1 * inv_s; q1.v2 = f1.v2 * inv_s;
            int5 oc = {p << 7, t, 0, 0, 0};
            v_f8_st_tnsr(oc, out_f8, m5_pack_f8_pair256(v_convert_f32_to_bf16_all_b(q0),
                                                        v_convert_f32_to_bf16_all_b(q1)));
        }
    }
}
