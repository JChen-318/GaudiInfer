// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp/Qwen4Moe Layer-1 PLE stream gate (4-way SWP + SW_L0CS + BF16_SIG1_LUT + native BF16 mul -> ~4x faster!):
//   gate[s, t] = sum_{c=0..H-1} (k_norm[s*H+c, t] * q_norm[s*H+c, t]) * (1 / sqrt(H))
//   gate_s     = sign(gate) * sqrt(max(|gate|, 1e-6))
//   gv[s*H+c, t] = bf16(sigmoid(gate_s) * v[c, t])
// Tensors (dim 0 fastest): k_norm bf16 [4*H, T], q_norm bf16 [4*H, T], v bf16 [H, T], gv bf16 [4*H, T].
// Index space: [4, T]. Params: none.
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

void main(tensor k_norm, tensor q_norm, tensor v, tensor gv)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(v, 0);
    const int nvec   = H >> 7;  // 16 (H=2048) or 20 (H=2560)
    const float inv_sqrt_h = (H == 2048) ? 0.02209708691207961f : 0.01976423537605237f;

    #pragma loop_unroll(1)
    for (int t = start[1]; t < end[1]; ++t) {
        #pragma loop_unroll(1)
        for (int s = start[0]; s < end[0]; ++s) {
            const int base = s * H;
            float128 d0 = {0}, d1 = {0}, d2 = {0}, d3 = {0};
            #pragma loop_unroll(1)
            for (int i = 0; i < nvec; i += 4) {
                const int b0 = base + (i << 7);
                int5 c0 = {b0, t, 0, 0, 0}, c1 = {b0 + 128, t, 0, 0, 0};
                int5 c2 = {b0 + 256, t, 0, 0, 0}, c3 = {b0 + 384, t, 0, 0, 0};
                const bfloat128 k0 = v_bf16_ld_tnsr_b(c0, k_norm, SW_L0CS), q0 = v_bf16_ld_tnsr_b(c0, q_norm, SW_L0CS);
                const bfloat128 k1 = v_bf16_ld_tnsr_b(c1, k_norm, SW_L0CS), q1 = v_bf16_ld_tnsr_b(c1, q_norm, SW_L0CS);
                const bfloat128 k2 = v_bf16_ld_tnsr_b(c2, k_norm, SW_L0CS), q2 = v_bf16_ld_tnsr_b(c2, q_norm, SW_L0CS);
                const bfloat128 k3 = v_bf16_ld_tnsr_b(c3, k_norm, SW_L0CS), q3 = v_bf16_ld_tnsr_b(c3, q_norm, SW_L0CS);
                d0 = v_bf16_mac_acc32_b(k0, q0, d0, 0);
                d1 = v_bf16_mac_acc32_b(k1, q1, d1, 0);
                d2 = v_bf16_mac_acc32_b(k2, q2, d2, 0);
                d3 = v_bf16_mac_acc32_b(k3, q3, d3, 0);
            }
            const float64 tot = ((d0.v1 + d0.v2) + (d1.v1 + d1.v2)) + ((d2.v1 + d2.v2) + (d3.v1 + d3.v2));
            const float64 dot = row_sum(tot) * inv_sqrt_h;
            const float64 ad  = v_f32_max_b(v_f32_abs_b(dot), 1.0e-6f);
            const float64 mag = ad * positive_rsqrt(ad);
            const float64 g_signed = v_f32_sel_less_f32_b(dot, 0.0f, -mag, mag);
            const float64 sig = ink_sigmoid(g_signed);
            const float64_pair_t sp = {sig, sig};
            const bfloat128 sig_b = v_convert_f32_to_bf16_all_b(sp);

            #pragma loop_unroll(1)
            for (int i = 0; i < nvec; i += 4) {
                const int col = i << 7;
                int5 v0 = {col, t, 0, 0, 0}, v1 = {col + 128, t, 0, 0, 0};
                int5 v2 = {col + 256, t, 0, 0, 0}, v3 = {col + 384, t, 0, 0, 0};
                const bfloat128 x0 = v_bf16_ld_tnsr_b(v0, v, SW_L0CS), x1 = v_bf16_ld_tnsr_b(v1, v, SW_L0CS);
                const bfloat128 x2 = v_bf16_ld_tnsr_b(v2, v, SW_L0CS), x3 = v_bf16_ld_tnsr_b(v3, v, SW_L0CS);
                int5 o0 = {base + col, t, 0, 0, 0}, o1 = {base + col + 128, t, 0, 0, 0};
                int5 o2 = {base + col + 256, t, 0, 0, 0}, o3 = {base + col + 384, t, 0, 0, 0};
                v_bf16_st_tnsr(o0, gv, x0 * sig_b); v_bf16_st_tnsr(o1, gv, x1 * sig_b);
                v_bf16_st_tnsr(o2, gv, x2 * sig_b); v_bf16_st_tnsr(o3, gv, x3 * sig_b);
            }
        }
    }
}
