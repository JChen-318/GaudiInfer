// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct embedding lookup (T >= 1) replicated across all 4 Hyper-Connection streams (LUT-free).
// Tensors (dim 0 fastest): embed bf16 [H=2560, V], ids i32 [T], h_out bf16 [10240, T].
// Index space: [20, T] (20 x 128 = 2560). Params: none.
void main(tensor embed, tensor ids, tensor h_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(embed, 0);

    for (int t = start[1]; t < end[1]; ++t) {
        int5 ic = {t, 0, 0, 0, 0};
        const int tok = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
        for (int cg = start[0]; cg < end[0]; ++cg) {
            const int col = cg << 7;
            int5 ec = {col, tok, 0, 0, 0};
            const bfloat128 v = v_bf16_ld_tnsr_b(ec, embed);
            for (int s = 0; s < 4; ++s) {
                int5 oc = {s * H + col, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, h_out, v);
            }
        }
    }
}
