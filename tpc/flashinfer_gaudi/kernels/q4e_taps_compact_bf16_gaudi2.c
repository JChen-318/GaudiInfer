// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Speculative Tree DFlash2 Taps Path Compaction (hazard-free in-place: path[k] >= k!).
// Copies taps[0..12799, path[k]] -> taps[0..12799, k] for k = 0..acc-1 whenever path[k] != k.
// Tensors (dim 0 fastest):
//   taps     bf16 [12800, 16]
//   acc_buf  i32  [1]
//   path_buf i32  [16]
// Index space: [100] (100 x 128 = 12800 across 24 TPCs -> < 2 us!). Params: none.

void main(tensor taps, tensor acc_buf, tensor path_buf)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 zc = {0, 0, 0, 0, 0};
    const int acc = s_i32_ld_g((__global__ int*)gen_addr(zc, acc_buf));

    int path[16];
    int need = 0;
    for (int k = 0; k < acc && k < 16; ++k) {
        int5 pc = {k, 0, 0, 0, 0};
        path[k] = s_i32_ld_g((__global__ int*)gen_addr(pc, path_buf));
        if (path[k] != k) need = 1;
    }
    if (!need) return;

    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        for (int k = 0; k < acc; ++k) {
            const int src = path[k];
            if (src == k) continue;
            int5 sc = {col, src, 0, 0, 0}, dc = {col, k, 0, 0, 0};
            v_bf16_st_tnsr(dc, taps, v_bf16_ld_tnsr_b(sc, taps));
        }
    }
}
