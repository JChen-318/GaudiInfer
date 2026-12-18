// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Wide-Residual Read + RMSNorm (3 streams -> 1 normed hidden vector, LUT-free).
// Tensors (dim 0 fastest):
//   streams    bf16 [3*H=9216, T]
//   read_logit f32  [3]
//   norm_w     bf16 [H=3072]
//   out        bf16 [H=3072, T]
// Scalar param (SRF 0): eps (float).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ bfloat128 mix_buf[32];

void main(tensor streams, tensor read_logit, tensor norm_w, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(out, 0);
    const int NB = H >> 7;  // 3072 / 128 = 24

    int5 lc = {0, 0, 0, 0, 0};
    const float f0 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    lc[0] = 1;
    const float f1 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    lc[0] = 2;
    const float f2 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    const float64 vf0 = (float64)f0, vf1 = (float64)f1, vf2 = (float64)f2;
    const float inv_h = ink_srecip((float)H);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 sq = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 c0 = {d,         t, 0, 0, 0};
            int5 c1 = {d + H,     t, 0, 0, 0};
            int5 c2 = {d + 2 * H, t, 0, 0, 0};
            const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, streams));
            const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, streams));
            const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, streams));
            float64_pair_t mp;
            mp.v1 = v_f32_mac_b(x2.v1, vf2, v_f32_mac_b(x1.v1, vf1, x0.v1 * vf0));
            mp.v2 = v_f32_mac_b(x2.v2, vf2, v_f32_mac_b(x1.v2, vf1, x0.v2 * vf0));
            const bfloat128 mb = v_convert_f32_to_bf16_all_b(mp);
            mix_buf[b] = mb;
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb);
            sq = v_f32_mac_b(mf.v1, mf.v1, sq);
            sq = v_f32_mac_b(mf.v2, mf.v2, sq);
        }
        const float64 var = m5_r_sum64(sq) * inv_h;
        const float64 inv_rms = m5_rsqrt64(var + eps);
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mix_buf[b]);
            float64_pair_t op;
            op.v1 = (mf.v1 * inv_rms) * wf.v1;
            op.v2 = (mf.v2 * inv_rms) * wf.v2;
            int5 oc = {d, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
