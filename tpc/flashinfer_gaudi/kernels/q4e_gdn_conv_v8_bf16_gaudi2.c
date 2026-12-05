// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct multi-token (T <= 8) GDN causal depthwise conv1d (k=4) + SiLU + rollback raw save (LUT-free).
// Also supports commit-only rollback when mode == 1: copies 3 rows [acc-3 .. acc-1] from [conv_in, conv_raw] -> conv_out.
// Tensors (dim 0 fastest):
//   qkvz     bf16 [16384, T]   (first 10240 cols are raw qkv; unused in mode==1)
//   conv_in  bf16 [10240, 3]
//   conv_w   bf16 [10240, 4]   (unused in mode==1)
//   qkv_c    bf16 [10240, T]   (output SiLU'd conv; unused in mode==1)
//   conv_raw bf16 [10240, T]   (saved raw qkv[0..T-1] for rollback; input in mode==1)
//   conv_out bf16 [10240, 3]   (output 3-row state after T steps in mode==0, or after acc steps in mode==1)
//   acc_buf  i32  [1]          (only read when mode==1)
// Index space: [80] (80 x 128 = 10240 across 24 TPCs). Params: mode (i32: 0=conv+save, 1=rollback commit).
#include "ink_math_gaudi2.h"

void main(tensor qkvz, tensor conv_in, tensor conv_w, tensor qkv_c, tensor conv_raw, tensor conv_out,
          tensor acc_buf, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(qkv_c, 1);

    if (mode != 0) {
        int5 ac = {0, 0, 0, 0, 0};
        const int acc = s_i32_ld_g((__global__ int*)gen_addr(ac, acc_buf));
        const int SL = get_dim_size(conv_in, 1);  // 3 for GDN, 9 for PLE!
        for (int cg = start[0]; cg < end[0]; ++cg) {
            const int col = cg << 7;
            for (int k = 0; k < SL; ++k) {
                const int idx = acc - SL + k;  // relative to conv_raw[0]; <0 reads conv_in[SL + idx]
                bfloat128 v;
                if (idx < 0) {
                    int5 sc = {col, SL + idx, 0, 0, 0};
                    v = v_bf16_ld_tnsr_b(sc, conv_in);
                } else {
                    int5 sc = {col, idx, 0, 0, 0};
                    v = v_bf16_ld_tnsr_b(sc, conv_raw);
                }
                int5 oc = {col, k, 0, 0, 0};
                v_bf16_st_tnsr(oc, conv_out, v);
            }
        }
        return;
    }

    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        int5 wc = {col, 0, 0, 0, 0};
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 1; const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 2; const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 3; const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));

        int5 sc = {col, 0, 0, 0, 0};
        bfloat128 s0 = v_bf16_ld_tnsr_b(sc, conv_in);
        sc[1] = 1; bfloat128 s1 = v_bf16_ld_tnsr_b(sc, conv_in);
        sc[1] = 2; bfloat128 s2 = v_bf16_ld_tnsr_b(sc, conv_in);

        for (int t = 0; t < T; ++t) {
            int5 tc = {col, t, 0, 0, 0};
            const bfloat128 cur = v_bf16_ld_tnsr_b(tc, qkvz);
            v_bf16_st_tnsr(tc, conv_raw, cur);

            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(s0);
            const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(s1);
            const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(s2);
            const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(cur);

            float64 a0 = u0.v1 * w0.v1;
            float64 a1 = u0.v2 * w0.v2;
            a0 = v_f32_mac_b(u1.v1, w1.v1, a0);
            a1 = v_f32_mac_b(u1.v2, w1.v2, a1);
            a0 = v_f32_mac_b(u2.v1, w2.v1, a0);
            a1 = v_f32_mac_b(u2.v2, w2.v2, a1);
            a0 = v_f32_mac_b(u3.v1, w3.v1, a0);
            a1 = v_f32_mac_b(u3.v2, w3.v2, a1);

            float64_pair_t y;
            y.v1 = a0 * ink_sigmoid(a0);
            y.v2 = a1 * ink_sigmoid(a1);
            v_bf16_st_tnsr(tc, qkv_c, v_convert_f32_to_bf16_all_b(y));

            s0 = s1;
            s1 = s2;
            s2 = cur;
        }
        sc[1] = 0; v_bf16_st_tnsr(sc, conv_out, s0);
        sc[1] = 1; v_bf16_st_tnsr(sc, conv_out, s1);
        sc[1] = 2; v_bf16_st_tnsr(sc, conv_out, s2);
    }
}
