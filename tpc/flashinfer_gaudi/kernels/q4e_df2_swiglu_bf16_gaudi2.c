// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 MLP SwiGLU activation (LUT-free, Direct safe):
//   gu bf16 [2*F=15360, B] -> act bf16 [F=7680, B], act = bf16(silu(gate) * up)
// Index space: [F / 128, B] = [60, B] (split dim 0 across 24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

void main(tensor gu, tensor act)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(act, 0);

    for (int b = start[1]; b < end[1]; ++b) {
        for (int cg = start[0]; cg < end[0]; ++cg) {
            const int col = cg << 7;
            int5 gc = {col, b, 0, 0, 0};
            int5 uc = {F + col, b, 0, 0, 0};
            const float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gc, gu));
            const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, gu));
            float64_pair_t y;
            y.v1 = (gf.v1 * ink_sigmoid(gf.v1)) * uf.v1;
            y.v2 = (gf.v2 * ink_sigmoid(gf.v2)) * uf.v2;
            v_bf16_st_tnsr(gc, act, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
