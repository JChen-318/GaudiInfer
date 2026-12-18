// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL 24-TPC BF16 -> F32 linear cast (used for exact F32 MoE router input x_sc).
// Tensors (dim 0 fastest):
//   x   bf16 [D, T]
//   out f32  [D, T]
// Index space: [T * (D / 128)]. Params: none.
#include "m5_math_gaudi2.h"

void main(tensor x, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(x, 0);
    const int NV = D >> 7;

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi / NV;
        const int v = wi - t * NV;
        const int d = v << 7;
        int5 xc = {d, t, 0, 0, 0};
        const float64_pair_t f = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(xc, x, SW_L0CS));
        int5 o0 = {d,      t, 0, 0, 0};
        int5 o1 = {d + 64, t, 0, 0, 0};
        v_f32_st_tnsr(o0, out, f.v1);
        v_f32_st_tnsr(o1, out, f.v2);
    }
}
