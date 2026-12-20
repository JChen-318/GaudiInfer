// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 DFlash2 raw un-normed token embedding gather:
//   ids i32 [B], embed bf16 [H=6656, vocab] -> out bf16 [H=6656, B]
// Note: DFlash2 MUST receive raw un-normed embeddings (NOT target's RMSNorm'd embeddings!).
// Index space: [H/128, B].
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
            v_bf16_st_tnsr(oc, out, v_bf16_ld_tnsr_b(ec, embed, SW_L0CS));
        }
    }
}
