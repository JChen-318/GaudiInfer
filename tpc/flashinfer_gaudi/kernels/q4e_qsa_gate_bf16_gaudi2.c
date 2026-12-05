// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=1 QSA output gate: gated[h*256 + col] = bf16(pv[col, g, kv] * sigmoid(gate[h*256 + col])).
// LUT-free. Tensors (dim 0 fastest): pv bf16 [256, 12, 2], gate bf16 [6144, 1], out bf16 [6144, 1].
// Index space: [48] (24 heads x 2 chunks of 128). Params: none.
#include "ink_math_gaudi2.h"

void main(tensor pv, tensor gate, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    const int G = get_dim_size(pv, 1);  // 12 (NH=24) or 8 (NH=16)
    for (int p = start[0]; p < end[0]; ++p) {
        const int h = p >> 1;
        const int col = (p & 1) << 7;
        const int kv = (h >= G) ? 1 : 0;
        const int g  = h - kv * G;
        int5 pc = {col, g, kv, 0, 0};
        int5 gc = {(h << 8) + col, 0, 0, 0, 0};
        const float64_pair_t af = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pc, pv));
        const float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gc, gate));
        float64_pair_t y;
        y.v1 = af.v1 * ink_sigmoid(gf.v1);
        y.v2 = af.v2 * ink_sigmoid(gf.v2);
        v_bf16_st_tnsr(gc, out, v_convert_f32_to_bf16_all_b(y));
    }
}
