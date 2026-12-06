// SPDX-License-Identifier: Apache-2.0
// g2e Direct SCAL arbitrary-path tree KV commit for ONE attention layer (head-addressed, cap-independent, ZERO per-round patching):
//   Gathers m = acc_path[0] accepted tree nodes (acc_path[1..m]) from k_tree/v_tree [256, 32, 4] (BF16 or F8)
//   and scatters them into k0..k3 / v0..v3 [256, 262144] at rows pos..pos+m-1 where pos = acc_path[33].
// Index space: dim 1 = idx in [0..128) where h = idx >> 5 (0..3), step = idx & 31 (0..31).

void main(tensor k_tree, tensor v_tree,
          tensor k0, tensor k1, tensor k2, tensor k3,
          tensor v0, tensor v1, tensor v2, tensor v3,
          tensor acc_path)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(k_tree, 1);
    int5 c0 = {0, 0, 0, 0, 0};
    int5 cp = {33, 0, 0, 0, 0};
    const int m = s_i32_ld_g((__global__ int*)gen_addr(c0, acc_path));
    const int pos = s_i32_ld_g((__global__ int*)gen_addr(cp, acc_path));
    if (m <= 0 || pos < 0) return;

    for (int idx = start[1]; idx < end[1]; ++idx) {
        const int h = idx / T;
        const int step = idx - h * T;
        if (step >= m) continue;
        int5 pc = {step + 1, 0, 0, 0, 0};
        const int node = s_i32_ld_g((__global__ int*)gen_addr(pc, acc_path));
        int5 sc0 = {0, node, h, 0, 0};
        int5 dc0 = {0, pos + step, 0, 0, 0};
#ifdef KV_FP8
        const minifloat256 kv = v_f8_ld_tnsr_b(sc0, k_tree);
        const minifloat256 vv = v_f8_ld_tnsr_b(sc0, v_tree);
        if (h == 0) { v_f8_st_tnsr(dc0, k0, kv); v_f8_st_tnsr(dc0, v0, vv); }
        else if (h == 1) { v_f8_st_tnsr(dc0, k1, kv); v_f8_st_tnsr(dc0, v1, vv); }
        else if (h == 2) { v_f8_st_tnsr(dc0, k2, kv); v_f8_st_tnsr(dc0, v2, vv); }
        else { v_f8_st_tnsr(dc0, k3, kv); v_f8_st_tnsr(dc0, v3, vv); }
#else
        int5 sc1 = {128, node, h, 0, 0};
        int5 dc1 = {128, pos + step, 0, 0, 0};
        const bfloat128 ka = v_bf16_ld_tnsr_b(sc0, k_tree);
        const bfloat128 kb = v_bf16_ld_tnsr_b(sc1, k_tree);
        const bfloat128 va = v_bf16_ld_tnsr_b(sc0, v_tree);
        const bfloat128 vb = v_bf16_ld_tnsr_b(sc1, v_tree);
        if (h == 0) {
            v_bf16_st_tnsr(dc0, k0, ka); v_bf16_st_tnsr(dc1, k0, kb);
            v_bf16_st_tnsr(dc0, v0, va); v_bf16_st_tnsr(dc1, v0, vb);
        } else if (h == 1) {
            v_bf16_st_tnsr(dc0, k1, ka); v_bf16_st_tnsr(dc1, k1, kb);
            v_bf16_st_tnsr(dc0, v1, va); v_bf16_st_tnsr(dc1, v1, vb);
        } else if (h == 2) {
            v_bf16_st_tnsr(dc0, k2, ka); v_bf16_st_tnsr(dc1, k2, kb);
            v_bf16_st_tnsr(dc0, v2, va); v_bf16_st_tnsr(dc1, v2, vb);
        } else {
            v_bf16_st_tnsr(dc0, k3, ka); v_bf16_st_tnsr(dc1, k3, kb);
            v_bf16_st_tnsr(dc0, v3, va); v_bf16_st_tnsr(dc1, v3, vb);
        }
#endif
    }
}
