// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MoE router: 512 experts, sigmoid + score-space load-balancing bias, top-10 with
// lower-index tie-break, normalized unbiased sigmoid weights * routed_scale (3.16), LUT-free.
// Tensors (dim 0 fastest):
//   logits f32 [512, T]
//   bias   f32 [512]
//   idx    i32 [10, T]
//   rw     f32 [10, T]
// Scalar param (SRF 0): routed_scale (float, 3.16f).
// Index space: [T].
#include "m5_math_gaudi2.h"

void main(tensor logits, tensor bias, tensor idx, tensor rw, float routed_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const uint64 ulanes = read_lane_id_4b_b();
    const float64 lane_f = v_convert_i32_to_f32_b((int64)ulanes, 0);
    const float64 i0 = lane_f,         i1 = lane_f + 64.0f;
    const float64 i2 = lane_f + 128.0f, i3 = lane_f + 192.0f;
    const float64 i4 = lane_f + 256.0f, i5 = lane_f + 320.0f;
    const float64 i6 = lane_f + 384.0f, i7 = lane_f + 448.0f;

    int5 bc = {0, 0, 0, 0, 0};
    const float64 b0 = v_f32_ld_tnsr_b(bc, bias); bc[0] = 64;
    const float64 b1 = v_f32_ld_tnsr_b(bc, bias); bc[0] = 128;
    const float64 b2 = v_f32_ld_tnsr_b(bc, bias); bc[0] = 192;
    const float64 b3 = v_f32_ld_tnsr_b(bc, bias); bc[0] = 256;
    const float64 b4 = v_f32_ld_tnsr_b(bc, bias); bc[0] = 320;
    const float64 b5 = v_f32_ld_tnsr_b(bc, bias); bc[0] = 384;
    const float64 b6 = v_f32_ld_tnsr_b(bc, bias); bc[0] = 448;
    const float64 b7 = v_f32_ld_tnsr_b(bc, bias);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 lc = {0, t, 0, 0, 0};
        const float64 s0 = ink_sigmoid(v_f32_ld_tnsr_b(lc, logits)); lc[0] = 64;
        const float64 s1 = ink_sigmoid(v_f32_ld_tnsr_b(lc, logits)); lc[0] = 128;
        const float64 s2 = ink_sigmoid(v_f32_ld_tnsr_b(lc, logits)); lc[0] = 192;
        const float64 s3 = ink_sigmoid(v_f32_ld_tnsr_b(lc, logits)); lc[0] = 256;
        const float64 s4 = ink_sigmoid(v_f32_ld_tnsr_b(lc, logits)); lc[0] = 320;
        const float64 s5 = ink_sigmoid(v_f32_ld_tnsr_b(lc, logits)); lc[0] = 384;
        const float64 s6 = ink_sigmoid(v_f32_ld_tnsr_b(lc, logits)); lc[0] = 448;
        const float64 s7 = ink_sigmoid(v_f32_ld_tnsr_b(lc, logits));

        // Keys for top-10 selection = sigmoid(logits) + bias (score space)
        float64 p0 = s0 + b0, p1 = s1 + b1, p2 = s2 + b2, p3 = s3 + b3;
        float64 p4 = s4 + b4, p5 = s5 + b5, p6 = s6 + b6, p7 = s7 + b7;

        float64 out_e = 0.0f, out_s = 0.0f;
        #pragma loop_unroll(1)
        for (int k = 0; k < 10; ++k) {
            const float64 a0 = v_f32_max_b(p0, p1), a1 = v_f32_max_b(p2, p3);
            const float64 a2 = v_f32_max_b(p4, p5), a3 = v_f32_max_b(p6, p7);
            const float64 m = m5_r_max64(v_f32_max_b(v_f32_max_b(a0, a1), v_f32_max_b(a2, a3)));

            const float64 e0 = v_f32_min_b(v_f32_sel_eq_f32_b(p0, m, i0, 1.0e9f), v_f32_sel_eq_f32_b(p1, m, i1, 1.0e9f));
            const float64 e1 = v_f32_min_b(v_f32_sel_eq_f32_b(p2, m, i2, 1.0e9f), v_f32_sel_eq_f32_b(p3, m, i3, 1.0e9f));
            const float64 e2 = v_f32_min_b(v_f32_sel_eq_f32_b(p4, m, i4, 1.0e9f), v_f32_sel_eq_f32_b(p5, m, i5, 1.0e9f));
            const float64 e3 = v_f32_min_b(v_f32_sel_eq_f32_b(p6, m, i6, 1.0e9f), v_f32_sel_eq_f32_b(p7, m, i7, 1.0e9f));
            const float64 best_e = m5_r_min64(v_f32_min_b(v_f32_min_b(e0, e1), v_f32_min_b(e2, e3)));

            // Extract unbiased sigmoid score at best_e
            float64 sc = v_f32_sel_eq_f32_b(i0, best_e, s0, 0.0f);
            sc += v_f32_sel_eq_f32_b(i1, best_e, s1, 0.0f);
            sc += v_f32_sel_eq_f32_b(i2, best_e, s2, 0.0f);
            sc += v_f32_sel_eq_f32_b(i3, best_e, s3, 0.0f);
            sc += v_f32_sel_eq_f32_b(i4, best_e, s4, 0.0f);
            sc += v_f32_sel_eq_f32_b(i5, best_e, s5, 0.0f);
            sc += v_f32_sel_eq_f32_b(i6, best_e, s6, 0.0f);
            sc += v_f32_sel_eq_f32_b(i7, best_e, s7, 0.0f);
            const float64 best_s = m5_r_sum64(sc);

            out_e = v_f32_sel_eq_f32_b(lane_f, (float)k, best_e, out_e);
            out_s = v_f32_sel_eq_f32_b(lane_f, (float)k, best_s, out_s);

            p0 = v_f32_sel_eq_f32_b(i0, best_e, -1.0e30f, p0);
            p1 = v_f32_sel_eq_f32_b(i1, best_e, -1.0e30f, p1);
            p2 = v_f32_sel_eq_f32_b(i2, best_e, -1.0e30f, p2);
            p3 = v_f32_sel_eq_f32_b(i3, best_e, -1.0e30f, p3);
            p4 = v_f32_sel_eq_f32_b(i4, best_e, -1.0e30f, p4);
            p5 = v_f32_sel_eq_f32_b(i5, best_e, -1.0e30f, p5);
            p6 = v_f32_sel_eq_f32_b(i6, best_e, -1.0e30f, p6);
            p7 = v_f32_sel_eq_f32_b(i7, best_e, -1.0e30f, p7);
        }

        const float64 w_sum = m5_r_sum64(v_f32_sel_less_f32_b(lane_f, 10.0f, out_s, 0.0f));
        const float64 wn = out_s * (ink_recip(w_sum) * routed_scale);

        int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, idx, v_convert_f32_to_i32_b(out_e, SW_RHNE), 9, 0);
        v_f32_st_tnsr_partial(oc, rw, wn, 9, 0);
    }
}
