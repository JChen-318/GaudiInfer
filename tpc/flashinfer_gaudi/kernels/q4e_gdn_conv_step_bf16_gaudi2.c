// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=1 GDN causal depthwise conv1d (k=4, C=10240) + LUT-free SiLU + state shift.
// Reads current qkv [0..10239] from fused qkvz [16384, 1], applies conv with state_in [10240, 3] and w [10240, 4],
// writes silu(conv) to qkv_c [10240, 1] and updated [s1, s2, qkv] to state_out [10240, 3].
// Tensors (dim 0 fastest): qkvz bf16 [16384, 1], state_in bf16 [10240, 3], w bf16 [10240, 4],
//                          qkv_c bf16 [10240, 1], state_out bf16 [10240, 3].
// Index space: [80] (80 x 128 = 10240). Params: none.
#include "ink_math_gaudi2.h"

void main(tensor qkvz, tensor state_in, tensor w, tensor qkv_c, tensor state_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        int5 wc = {col, 0, 0, 0, 0};
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
        wc[1] = 1;
        const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
        wc[1] = 2;
        const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
        wc[1] = 3;
        const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));

        int5 sc = {col, 0, 0, 0, 0};
        const bfloat128 h0 = v_bf16_ld_tnsr_b(sc, state_in);
        sc[1] = 1;
        const bfloat128 h1 = v_bf16_ld_tnsr_b(sc, state_in);
        sc[1] = 2;
        const bfloat128 h2 = v_bf16_ld_tnsr_b(sc, state_in);
        int5 xc = {col, 0, 0, 0, 0};
        const bfloat128 cur = v_bf16_ld_tnsr_b(xc, qkvz);

        sc[1] = 0; v_bf16_st_tnsr(sc, state_out, h1);
        sc[1] = 1; v_bf16_st_tnsr(sc, state_out, h2);
        sc[1] = 2; v_bf16_st_tnsr(sc, state_out, cur);

        const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(h0);
        const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(h1);
        const float64_pair_t s2 = v_convert_bf16_to_f32_all_b(h2);
        const float64_pair_t s3 = v_convert_bf16_to_f32_all_b(cur);

        float64_pair_t o;
        o.v1 = v_f32_mac_b(s3.v1, w3.v1, v_f32_mac_b(s2.v1, w2.v1, v_f32_mac_b(s1.v1, w1.v1, s0.v1 * w0.v1)));
        o.v2 = v_f32_mac_b(s3.v2, w3.v2, v_f32_mac_b(s2.v2, w2.v2, v_f32_mac_b(s1.v2, w1.v2, s0.v2 * w0.v2)));
        o.v1 = o.v1 * ink_sigmoid(o.v1);
        o.v2 = o.v2 * ink_sigmoid(o.v2);
        v_bf16_st_tnsr(xc, qkv_c, v_convert_f32_to_bf16_all_b(o));
    }
}
