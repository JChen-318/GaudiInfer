// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Speculative Tree (and Linear) Layer-1 PLE Dilated Conv1d (k=4, d=3, SL=9) + SiLU + residual.
// Tensors (dim 0 fastest):
//   gvn      bf16 [10240, 16]
//   gv       bf16 [10240, 16]
//   h        bf16 [10240, 16]
//   state_in bf16 [10240, 9]
//   w        bf16 [10240, 4]
//   par_buf  i32  [16]
//   h_out    bf16 [10240, 16]
// Index space: [80] (80 x 128 = 10240 across 24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

__local__ int ple16_a3[16], ple16_a6[16], ple16_a9[16];
__local__ bfloat128 ple16_buf[25];  // [0..8]=state_in, [9..24]=gvn[0..15]

void main(tensor gvn, tensor gv, tensor h, tensor state_in, tensor w, tensor par_buf, tensor h_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(gvn, 1);
    int par[16];
    for (int t = 0; t < T; ++t) {
        int5 pc = {t, 0, 0, 0, 0};
        par[t] = s_i32_ld_g((__global__ int*)gen_addr(pc, par_buf));
    }
    for (int t = 0; t < T; ++t) {
        int cur = t;
        for (int s = 0; s < 3; ++s) cur = (cur >= 0) ? par[cur] : (cur - 1);
        ple16_a3[t] = 9 + cur;
        for (int s = 0; s < 3; ++s) cur = (cur >= 0) ? par[cur] : (cur - 1);
        ple16_a6[t] = 9 + cur;
        for (int s = 0; s < 3; ++s) cur = (cur >= 0) ? par[cur] : (cur - 1);
        ple16_a9[t] = 9 + cur;
    }

    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        int5 wc = {col, 0, 0, 0, 0};
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
        wc[1] = 1; const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
        wc[1] = 2; const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
        wc[1] = 3; const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));

        for (int k = 0; k < 9; ++k) {
            int5 sc = {col, k, 0, 0, 0};
            ple16_buf[k] = v_bf16_ld_tnsr_b(sc, state_in);
        }
        #pragma loop_unroll(1)
        for (int t = 0; t < T; ++t) {
            int5 tc = {col, t, 0, 0, 0};
            const bfloat128 cur_b = v_bf16_ld_tnsr_b(tc, gvn);
            ple16_buf[9 + t] = cur_b;

            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(ple16_buf[ple16_a9[t]]);
            const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(ple16_buf[ple16_a6[t]]);
            const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(ple16_buf[ple16_a3[t]]);
            const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(cur_b);

            float64 a0 = u0.v1 * w0.v1, a1 = u0.v2 * w0.v2;
            a0 = v_f32_mac_b(u1.v1, w1.v1, a0); a1 = v_f32_mac_b(u1.v2, w1.v2, a1);
            a0 = v_f32_mac_b(u2.v1, w2.v1, a0); a1 = v_f32_mac_b(u2.v2, w2.v2, a1);
            a0 = v_f32_mac_b(u3.v1, w3.v1, a0); a1 = v_f32_mac_b(u3.v2, w3.v2, a1);

            float64_pair_t cp = {a0, a1};
            const float64_pair_t cb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(cp));
            float64_pair_t act = {cb.v1 * ink_sigmoid(cb.v1), cb.v2 * ink_sigmoid(cb.v2)};
            const float64_pair_t act_b = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(act));
            const float64_pair_t gvf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, gv));
            const float64_pair_t hf  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, h));
            float64_pair_t ple_o = {gvf.v1 + act_b.v1, gvf.v2 + act_b.v2};
            const float64_pair_t ple_b = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(ple_o));
            float64_pair_t hout = {hf.v1 + ple_b.v1, hf.v2 + ple_b.v2};
            v_bf16_st_tnsr(tc, h_out, v_convert_f32_to_bf16_all_b(hout));
        }
    }
}
