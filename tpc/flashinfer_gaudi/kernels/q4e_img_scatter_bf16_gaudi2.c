// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp fast 24-TPC vision feature scatter: replicates feats [H, N_tok] BF16 across all 4 HC streams
// into h_out [4*H, N_tok] BF16 in ONE launch (replaces up to 16,384 individual stream_.copy() calls!).
// Tensors (dim 0 fastest): feats bf16 [H, N_tok], h_out bf16 [4*H, N_tok].
// Index space: [N_tok]. Params: none.

void main(tensor feats, tensor h_out)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H  = get_dim_size(feats, 0);
    const int H2 = H << 1;
    const int H3 = H + H2;

    for (int t = start[0]; t < end[0]; ++t) {
        #pragma loop_unroll(2)
        for (int k = 0; k < H; k += 128) {
            int5 sc = {k, t, 0, 0, 0};
            const bfloat128 v = v_bf16_ld_tnsr_b(sc, feats, SW_L0CS);
            int5 d0 = {k,      t, 0, 0, 0};
            int5 d1 = {k + H,  t, 0, 0, 0};
            int5 d2 = {k + H2, t, 0, 0, 0};
            int5 d3 = {k + H3, t, 0, 0, 0};
            v_bf16_st_tnsr(d0, h_out, v);
            v_bf16_st_tnsr(d1, h_out, v);
            v_bf16_st_tnsr(d2, h_out, v);
            v_bf16_st_tnsr(d3, h_out, v);
        }
    }
}
