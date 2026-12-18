// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL 24-TPC Embedding Gather + 3x WideResidual Stream Tile (H=3072 -> 3*H=9216).
// Tensors (dim 0 fastest):
//   embed   bf16 [H=3072, V=262144]
//   toks    i32  [T]
//   streams bf16 [3*H=9216, T]
// Index space: [T * (H / 128)]. Params: none.

void main(tensor embed, tensor toks, tensor streams)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(embed, 0);
    const int NV = H >> 7;  // 24

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi / NV;
        const int v = wi - t * NV;
        const int d = v << 7;
        int5 tc = {t, 0, 0, 0, 0};
        const int tok = s_i32_ld_g((__global__ int*)gen_addr(tc, toks));

        int5 ec = {d, tok, 0, 0, 0};
        const bfloat128 x = v_bf16_ld_tnsr_b(ec, embed, SW_L0CS);

        int5 oc0 = {d,         t, 0, 0, 0};
        int5 oc1 = {d + H,     t, 0, 0, 0};
        int5 oc2 = {d + 2 * H, t, 0, 0, 0};
        v_bf16_st_tnsr(oc0, streams, x);
        v_bf16_st_tnsr(oc1, streams, x);
        v_bf16_st_tnsr(oc2, streams, x);
    }
}
