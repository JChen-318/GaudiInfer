// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Speculative Tree (and Linear) Conv State Path Commit (handles BOTH GDN SL=3 and PLE SL=9!).
// Copies the last SL rows of [conv_in[0..SL-1], conv_raw[path[0..acc-1]]] into conv_out[0..SL-1].
// Tensors (dim 0 fastest):
//   conv_in  bf16 [10240, SL]
//   conv_raw bf16 [10240, 16]
//   acc_buf  i32  [1]
//   path_buf i32  [16]
//   conv_out bf16 [10240, SL]
// Index space: [80] (80 x 128 = 10240 across 24 TPCs). Params: none.

void main(tensor conv_in, tensor conv_raw, tensor acc_buf, tensor path_buf, tensor conv_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int SL = get_dim_size(conv_in, 1);

    int5 ac = {0, 0, 0, 0, 0};
    const int acc = s_i32_ld_g((__global__ int*)gen_addr(ac, acc_buf));
    int path[16];
    for (int i = 0; i < acc && i < 16; ++i) {
        int5 pc = {i, 0, 0, 0, 0};
        path[i] = s_i32_ld_g((__global__ int*)gen_addr(pc, path_buf));
    }

    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        for (int k = 0; k < SL; ++k) {
            const int idx = acc - SL + k;
            bfloat128 v;
            if (idx < 0) {
                int5 sc = {col, SL + idx, 0, 0, 0};
                v = v_bf16_ld_tnsr_b(sc, conv_in);
            } else {
                int5 sc = {col, path[idx], 0, 0, 0};
                v = v_bf16_ld_tnsr_b(sc, conv_raw);
            }
            int5 oc = {col, k, 0, 0, 0};
            v_bf16_st_tnsr(oc, conv_out, v);
        }
    }
}
