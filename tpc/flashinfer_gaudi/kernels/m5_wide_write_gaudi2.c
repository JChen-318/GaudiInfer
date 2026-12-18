// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Wide-Residual Write (updates 3 residual streams with retention + write scale, LUT-free).
// Tensors (dim 0 fastest):
//   streams_in  bf16 [3*H=9216, T]
//   upd         bf16 [H=3072, T]
//   write_logit f32  [3]
//   ret_logit   f32  [3]
//   streams_out bf16 [3*H=9216, T]
// Scalar param (SRF 0): max_forget (float, 0.1f).
// Index space: [H/128 = 24, T].
#include "m5_math_gaudi2.h"

void main(tensor streams_in, tensor upd, tensor write_logit, tensor ret_logit, tensor streams_out, float max_forget)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(upd, 0);

    float w[3], ret[3];
    for (int s = 0; s < 3; ++s) {
        int5 lc = {s, 0, 0, 0, 0};
        const float wl = s_f32_ld_g((__global__ float*)gen_addr(lc, write_logit));
        const float rl = s_f32_ld_g((__global__ float*)gen_addr(lc, ret_logit));
        w[s] = 2.0f * m5_s_sigmoid(wl);
        ret[s] = 1.0f - max_forget * m5_s_sigmoid(-rl);
    }
    const float64 vw0 = (float64)w[0], vw1 = (float64)w[1], vw2 = (float64)w[2];
    const float64 vr0 = (float64)ret[0], vr1 = (float64)ret[1], vr2 = (float64)ret[2];

    for (int t = start[1]; t < end[1]; ++t) {
        for (int b = start[0]; b < end[0]; ++b) {
            const int d = b << 7;
            int5 uc = {d, t, 0, 0, 0};
            const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, upd, SW_L0CS));

            int5 c0 = {d,         t, 0, 0, 0};
            int5 c1 = {d + H,     t, 0, 0, 0};
            int5 c2 = {d + 2 * H, t, 0, 0, 0};
            const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, streams_in, SW_L0CS));
            const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, streams_in, SW_L0CS));
            const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, streams_in, SW_L0CS));

            float64_pair_t o0, o1, o2;
            o0.v1 = v_f32_mac_b(uf.v1, vw0, x0.v1 * vr0);
            o0.v2 = v_f32_mac_b(uf.v2, vw0, x0.v2 * vr0);
            o1.v1 = v_f32_mac_b(uf.v1, vw1, x1.v1 * vr1);
            o1.v2 = v_f32_mac_b(uf.v2, vw1, x1.v2 * vr1);
            o2.v1 = v_f32_mac_b(uf.v1, vw2, x2.v1 * vr2);
            o2.v2 = v_f32_mac_b(uf.v2, vw2, x2.v2 * vr2);

            v_bf16_st_tnsr(c0, streams_out, v_convert_f32_to_bf16_all_b(o0));
            v_bf16_st_tnsr(c1, streams_out, v_convert_f32_to_bf16_all_b(o1));
            v_bf16_st_tnsr(c2, streams_out, v_convert_f32_to_bf16_all_b(o2));
        }
    }
}
