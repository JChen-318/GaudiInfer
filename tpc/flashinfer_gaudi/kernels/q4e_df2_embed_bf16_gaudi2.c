// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 block token embedding gather (LUT-free, Direct safe):
//   ids i32 [B], embed bf16 [H=2560, vocab] -> out bf16 [H=2560, B]
// Index space: [20, B] (split dim 0 across 20 TPCs). Params: none.

void main(tensor embed, tensor ids, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int b = start[1]; b < end[1]; ++b) {
        int5 ic = {b, 0, 0, 0, 0};
        const int tok = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
        for (int cg = start[0]; cg < end[0]; ++cg) {
            const int col = cg << 7;
            int5 ec = {col, tok, 0, 0, 0};
            int5 oc = {col, b, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, v_bf16_ld_tnsr_b(ec, embed));
        }
    }
}
