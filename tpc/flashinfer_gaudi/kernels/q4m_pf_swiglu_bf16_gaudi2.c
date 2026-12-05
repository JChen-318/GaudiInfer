// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Prefill Contiguous BF16 SwiGLU (10-op Shuffle-LUT BF16 Sigmoid, 0 spills!):
// Reads contiguous gu bf16 [1024, R_flat] = [gate(0..511) | up(512..1023)] -> writes act bf16 [512, R_flat]!
// Tensors (dim 0 fastest):
//   gu       bf16 [1024, R_flat]
//   exp_base i32  [E+1]          (exp_base[E] = R_tot)
//   act      bf16 [512, R_flat]
// Index space: [24]. Params: none.
#include "bf16_sig_lut_gaudi2.h"

void main(tensor gu, tensor exp_base, tensor act)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int E      = get_dim_size(exp_base, 0) - 1;
    int5 rtc = {E, 0, 0, 0, 0};
    const int R_tot  = s_i32_ld_g((__global__ int*)gen_addr(rtc, exp_base));
    if (R_tot <= 0) return;

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    const int per = (R_tot + 23) / 24;
    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int r0 = tid * per;
        int r1 = r0 + per;
        if (r1 > R_tot) r1 = R_tot;
        #pragma loop_unroll(1)
        for (int r = r0; r < r1; ++r) {
            int5 g0c = {0, r, 0, 0, 0}, g1c = {128, r, 0, 0, 0}, g2c = {256, r, 0, 0, 0}, g3c = {384, r, 0, 0, 0};
            int5 u0c = {512, r, 0, 0, 0}, u1c = {640, r, 0, 0, 0}, u2c = {768, r, 0, 0, 0}, u3c = {896, r, 0, 0, 0};
            const bfloat128 g0 = v_bf16_ld_tnsr_b(g0c, gu, SW_L0CS);
            const bfloat128 g1 = v_bf16_ld_tnsr_b(g1c, gu, SW_L0CS);
            const bfloat128 g2 = v_bf16_ld_tnsr_b(g2c, gu, SW_L0CS);
            const bfloat128 g3 = v_bf16_ld_tnsr_b(g3c, gu, SW_L0CS);
            const bfloat128 u0 = v_bf16_ld_tnsr_b(u0c, gu, SW_L0CS);
            const bfloat128 u1 = v_bf16_ld_tnsr_b(u1c, gu, SW_L0CS);
            const bfloat128 u2 = v_bf16_ld_tnsr_b(u2c, gu, SW_L0CS);
            const bfloat128 u3 = v_bf16_ld_tnsr_b(u3c, gu, SW_L0CS);
            bfloat128 s0, s1, s2, s3;
            BF16_SIG4_LUT(g0, g1, g2, g3, tab0, tab1, s0, s1, s2, s3);
            v_bf16_st_tnsr(g0c, act, (g0 * s0) * u0);
            v_bf16_st_tnsr(g1c, act, (g1 * s1) * u1);
            v_bf16_st_tnsr(g2c, act, (g2 * s2) * u2);
            v_bf16_st_tnsr(g3c, act, (g3 * s3) * u3);
        }
    }
}
