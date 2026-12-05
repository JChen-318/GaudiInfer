// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Speculative Tree (and Linear) GDN Causal Depthwise Conv1d (k=4, SL=3) + SiLU + raw save.
// Works identically for linear chain (par[t]=t-1) and arbitrary 16-node speculative trees (par[0]=-1, par[t]<t)!
// Tensors (dim 0 fastest):
//   qkvz     bf16 [16384, 16]
//   conv_in  bf16 [10240, 3]
//   conv_w   bf16 [10240, 4]
//   par_buf  i32  [16]
//   qkv_c    bf16 [10240, 16]
//   conv_raw bf16 [10240, 16]
// Index space: [80] (80 x 128 = 10240 across 24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

__local__ int cv16_a1[16], cv16_a2[16], cv16_a3[16];
__local__ bfloat128 cv16_buf[19];

void main(tensor qkvz, tensor conv_in, tensor conv_w, tensor par_buf, tensor qkv_c, tensor conv_raw)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(qkv_c, 1);
    int par[16];
    for (int t = 0; t < T; ++t) {
        int5 pc = {t, 0, 0, 0, 0};
        par[t] = s_i32_ld_g((__global__ int*)gen_addr(pc, par_buf));
    }
    for (int t = 0; t < T; ++t) {
        const int a1 = par[t];
        const int a2 = (a1 >= 0) ? par[a1] : (a1 - 1);
        const int a3 = (a2 >= 0) ? par[a2] : (a2 - 1);
        cv16_a1[t] = 3 + a1;
        cv16_a2[t] = 3 + a2;
        cv16_a3[t] = 3 + a3;
    }

    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        int5 wc = {col, 0, 0, 0, 0};
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 1; const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 2; const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 3; const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));

        for (int k = 0; k < 3; ++k) {
            int5 sc = {col, k, 0, 0, 0};
            cv16_buf[k] = v_bf16_ld_tnsr_b(sc, conv_in);
        }
        #pragma loop_unroll(1)
        for (int t = 0; t < T; ++t) {
            int5 tc = {col, t, 0, 0, 0};
            const bfloat128 cur = v_bf16_ld_tnsr_b(tc, qkvz);
            cv16_buf[3 + t] = cur;
            v_bf16_st_tnsr(tc, conv_raw, cur);

            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(cv16_buf[cv16_a3[t]]);
            const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(cv16_buf[cv16_a2[t]]);
            const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(cv16_buf[cv16_a1[t]]);
            const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(cur);

            float64 a0 = u0.v1 * w0.v1, a1 = u0.v2 * w0.v2;
            a0 = v_f32_mac_b(u1.v1, w1.v1, a0); a1 = v_f32_mac_b(u1.v2, w1.v2, a1);
            a0 = v_f32_mac_b(u2.v1, w2.v1, a0); a1 = v_f32_mac_b(u2.v2, w2.v2, a1);
            a0 = v_f32_mac_b(u3.v1, w3.v1, a0); a1 = v_f32_mac_b(u3.v2, w3.v2, a1);

            float64_pair_t y = {a0 * ink_sigmoid(a0), a1 * ink_sigmoid(a1)};
            v_bf16_st_tnsr(tc, qkv_c, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
