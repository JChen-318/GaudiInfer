// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct shared expert SwiGLU activation (10-op Shuffle-LUT BF16 sigmoid, 2-token 10-vec fast path!):
//   sh_act[0..639, t] = bf16(silu(gsh[512..1151, t]) * gsh[1152..1791, t]).
// LUT-free (Direct & Synapse safe). Tensors (dim 0 fastest): gsh bf16 [1792, T], sh_act bf16 [640, T].
// Index space: [5, T] (5 x 128 = 640). Params: none.
#include "bf16_sig_lut_gaudi2.h"

void main(tensor gsh, tensor sh_act)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    if (start[0] == 0 && end[0] == 5) {
        int t = start[1];
        #pragma loop_unroll(1)
        for (; t + 1 < end[1]; t += 2) {
            // Group A: t cols 0..511 (4 vectors)
            int5 g0c = {512, t, 0, 0, 0}, g1c = {640, t, 0, 0, 0}, g2c = {768, t, 0, 0, 0}, g3c = {896, t, 0, 0, 0};
            int5 u0c = {1152, t, 0, 0, 0}, u1c = {1280, t, 0, 0, 0}, u2c = {1408, t, 0, 0, 0}, u3c = {1536, t, 0, 0, 0};
            const bfloat128 g0 = v_bf16_ld_tnsr_b(g0c, gsh, SW_L0CS);
            const bfloat128 g1 = v_bf16_ld_tnsr_b(g1c, gsh, SW_L0CS);
            const bfloat128 g2 = v_bf16_ld_tnsr_b(g2c, gsh, SW_L0CS);
            const bfloat128 g3 = v_bf16_ld_tnsr_b(g3c, gsh, SW_L0CS);
            const bfloat128 u0 = v_bf16_ld_tnsr_b(u0c, gsh, SW_L0CS);
            const bfloat128 u1 = v_bf16_ld_tnsr_b(u1c, gsh, SW_L0CS);
            const bfloat128 u2 = v_bf16_ld_tnsr_b(u2c, gsh, SW_L0CS);
            const bfloat128 u3 = v_bf16_ld_tnsr_b(u3c, gsh, SW_L0CS);
            bfloat128 s0, s1, s2, s3;
            BF16_SIG4_LUT(g0, g1, g2, g3, tab0, tab1, s0, s1, s2, s3);
            int5 o0 = {0, t, 0, 0, 0}, o1 = {128, t, 0, 0, 0}, o2 = {256, t, 0, 0, 0}, o3 = {384, t, 0, 0, 0};
            v_bf16_st_tnsr(o0, sh_act, (g0 * s0) * u0);
            v_bf16_st_tnsr(o1, sh_act, (g1 * s1) * u1);
            v_bf16_st_tnsr(o2, sh_act, (g2 * s2) * u2);
            v_bf16_st_tnsr(o3, sh_act, (g3 * s3) * u3);

            // Group B: t col 512 + (t+1) cols 0..383 (4 vectors)
            int5 g4c = {1024, t, 0, 0, 0}, g5c = {512, t + 1, 0, 0, 0}, g6c = {640, t + 1, 0, 0, 0}, g7c = {768, t + 1, 0, 0, 0};
            int5 u4c = {1664, t, 0, 0, 0}, u5c = {1152, t + 1, 0, 0, 0}, u6c = {1280, t + 1, 0, 0, 0}, u7c = {1408, t + 1, 0, 0, 0};
            const bfloat128 g4 = v_bf16_ld_tnsr_b(g4c, gsh, SW_L0CS);
            const bfloat128 g5 = v_bf16_ld_tnsr_b(g5c, gsh, SW_L0CS);
            const bfloat128 g6 = v_bf16_ld_tnsr_b(g6c, gsh, SW_L0CS);
            const bfloat128 g7 = v_bf16_ld_tnsr_b(g7c, gsh, SW_L0CS);
            const bfloat128 u4 = v_bf16_ld_tnsr_b(u4c, gsh, SW_L0CS);
            const bfloat128 u5 = v_bf16_ld_tnsr_b(u5c, gsh, SW_L0CS);
            const bfloat128 u6 = v_bf16_ld_tnsr_b(u6c, gsh, SW_L0CS);
            const bfloat128 u7 = v_bf16_ld_tnsr_b(u7c, gsh, SW_L0CS);
            bfloat128 s4, s5, s6, s7;
            BF16_SIG4_LUT(g4, g5, g6, g7, tab0, tab1, s4, s5, s6, s7);
            int5 o4 = {512, t, 0, 0, 0}, o5 = {0, t + 1, 0, 0, 0}, o6 = {128, t + 1, 0, 0, 0}, o7 = {256, t + 1, 0, 0, 0};
            v_bf16_st_tnsr(o4, sh_act, (g4 * s4) * u4);
            v_bf16_st_tnsr(o5, sh_act, (g5 * s5) * u5);
            v_bf16_st_tnsr(o6, sh_act, (g6 * s6) * u6);
            v_bf16_st_tnsr(o7, sh_act, (g7 * s7) * u7);

            // Group C: (t+1) cols 384..639 (2 vectors)
            int5 g8c = {896, t + 1, 0, 0, 0}, g9c = {1024, t + 1, 0, 0, 0};
            int5 u8c = {1536, t + 1, 0, 0, 0}, u9c = {1664, t + 1, 0, 0, 0};
            const bfloat128 g8 = v_bf16_ld_tnsr_b(g8c, gsh, SW_L0CS);
            const bfloat128 g9 = v_bf16_ld_tnsr_b(g9c, gsh, SW_L0CS);
            const bfloat128 u8 = v_bf16_ld_tnsr_b(u8c, gsh, SW_L0CS);
            const bfloat128 u9 = v_bf16_ld_tnsr_b(u9c, gsh, SW_L0CS);
            bfloat128 s8, s9;
            BF16_SIG2_LUT(g8, g9, tab0, tab1, s8, s9);
            int5 o8 = {384, t + 1, 0, 0, 0}, o9 = {512, t + 1, 0, 0, 0};
            v_bf16_st_tnsr(o8, sh_act, (g8 * s8) * u8);
            v_bf16_st_tnsr(o9, sh_act, (g9 * s9) * u9);
        }
        if (t < end[1]) {
            int5 g0c = {512, t, 0, 0, 0}, g1c = {640, t, 0, 0, 0}, g2c = {768, t, 0, 0, 0}, g3c = {896, t, 0, 0, 0};
            int5 u0c = {1152, t, 0, 0, 0}, u1c = {1280, t, 0, 0, 0}, u2c = {1408, t, 0, 0, 0}, u3c = {1536, t, 0, 0, 0};
            const bfloat128 g0 = v_bf16_ld_tnsr_b(g0c, gsh, SW_L0CS);
            const bfloat128 g1 = v_bf16_ld_tnsr_b(g1c, gsh, SW_L0CS);
            const bfloat128 g2 = v_bf16_ld_tnsr_b(g2c, gsh, SW_L0CS);
            const bfloat128 g3 = v_bf16_ld_tnsr_b(g3c, gsh, SW_L0CS);
            const bfloat128 u0 = v_bf16_ld_tnsr_b(u0c, gsh, SW_L0CS);
            const bfloat128 u1 = v_bf16_ld_tnsr_b(u1c, gsh, SW_L0CS);
            const bfloat128 u2 = v_bf16_ld_tnsr_b(u2c, gsh, SW_L0CS);
            const bfloat128 u3 = v_bf16_ld_tnsr_b(u3c, gsh, SW_L0CS);
            bfloat128 s0, s1, s2, s3;
            BF16_SIG4_LUT(g0, g1, g2, g3, tab0, tab1, s0, s1, s2, s3);
            int5 o0 = {0, t, 0, 0, 0}, o1 = {128, t, 0, 0, 0}, o2 = {256, t, 0, 0, 0}, o3 = {384, t, 0, 0, 0};
            v_bf16_st_tnsr(o0, sh_act, (g0 * s0) * u0);
            v_bf16_st_tnsr(o1, sh_act, (g1 * s1) * u1);
            v_bf16_st_tnsr(o2, sh_act, (g2 * s2) * u2);
            v_bf16_st_tnsr(o3, sh_act, (g3 * s3) * u3);
            int5 g4c = {1024, t, 0, 0, 0}, u4c = {1664, t, 0, 0, 0}, o4 = {512, t, 0, 0, 0};
            const bfloat128 g4 = v_bf16_ld_tnsr_b(g4c, gsh, SW_L0CS);
            const bfloat128 u4 = v_bf16_ld_tnsr_b(u4c, gsh, SW_L0CS);
            bfloat128 s4;
            BF16_SIG1_LUT(g4, tab0, tab1, s4);
            v_bf16_st_tnsr(o4, sh_act, (g4 * s4) * u4);
        }
        return;
    }

    for (int t = start[1]; t < end[1]; ++t) {
        for (int cg = start[0]; cg < end[0]; ++cg) {
            const int col = cg << 7;
            int5 gc = {512 + col, t, 0, 0, 0};
            int5 uc = {1152 + col, t, 0, 0, 0};
            const bfloat128 g = v_bf16_ld_tnsr_b(gc, gsh, SW_L0CS);
            const bfloat128 u = v_bf16_ld_tnsr_b(uc, gsh, SW_L0CS);
            bfloat128 s;
            BF16_SIG1_LUT(g, tab0, tab1, s);
            int5 oc = {col, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, sh_act, (g * s) * u);
        }
    }
}
