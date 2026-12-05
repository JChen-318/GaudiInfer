// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T<=8 QSA sigmoid output gate + transpose [256, 12*T, 2] -> [6144, T] (LUT-free):
//   out[(kv*12 + g)*256 + d, t] = bf16(pv[d, t*12 + g, kv] * sigmoid(gate[(kv*12 + g)*256 + d, t]))
// Index space: [48 * T] (2 x 128-elem halves per head x 24 heads x T tokens). Params: none.
#include "ink_math_gaudi2.h"

void main(tensor pv, tensor gate, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t = idx / 48;
        const int hg = idx - t * 48;
        const int h = hg >> 1;
        const int hf = hg & 1;
        const int kv = h / 12;
        const int g  = h - kv * 12;
        const int col = (h << 8) + (hf << 7);

        int5 pc = {hf << 7, t * 12 + g, kv, 0, 0};
        int5 gc = {col, t, 0, 0, 0};
        const float64_pair_t pf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pc, pv));
        const float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gc, gate));
        float64_pair_t y;
        y.v1 = pf.v1 * ink_sigmoid(gf.v1);
        y.v2 = pf.v2 * ink_sigmoid(gf.v2);
        v_bf16_st_tnsr(gc, out, v_convert_f32_to_bf16_all_b(y));
    }
}
