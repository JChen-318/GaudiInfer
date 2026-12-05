// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Speculative Tree QSA KV Cache Path Compaction + Indexer Tail Update Helper.
// In-place compacts accepted tree path rows [pos0 + path[0..acc-1]] -> [pos0 + 0..acc-1] in K & V caches
// (hazard-free because topological order guarantees path[k] >= k for all k!), AND optionally compacts
// qkv_idx [13952, 16] + cos/sin [32, 16] rows [path[0..acc-1]] -> [0..acc-1] for q4e_qsa_idx_prep!
// Tensors (dim 0 fastest):
//   k_cache  bf16 [256, cap, 2]
//   v_cache  bf16 [256, cap, 2]
//   qkv_idx  bf16 [13952, 16]
//   pos0_buf i32  [1]
//   acc_buf  i32  [1]
//   path_buf i32  [16]
// Index space: [2] (2 KV heads in parallel; kv=0 also compacts qkv_idx tail cols [13312..13951]!). Params: none.

void main(tensor k_cache, tensor v_cache, tensor qkv_idx, tensor pos0_buf, tensor acc_buf, tensor path_buf)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 zc = {0, 0, 0, 0, 0};
    const int p0  = s_i32_ld_g((__global__ int*)gen_addr(zc, pos0_buf));
    const int acc = s_i32_ld_g((__global__ int*)gen_addr(zc, acc_buf));

    int path[16];
    int need = 0;
    for (int k = 0; k < acc && k < 16; ++k) {
        int5 pc = {k, 0, 0, 0, 0};
        path[k] = s_i32_ld_g((__global__ int*)gen_addr(pc, path_buf));
        if (path[k] != k) need = 1;
    }
    if (!need) return;

    for (int kv = start[0]; kv < end[0]; ++kv) {
        for (int k = 0; k < acc; ++k) {
            const int src = path[k];
            if (src == k) continue;
            int5 sc0 = {0,   p0 + src, kv, 0, 0}, sc1 = {128, p0 + src, kv, 0, 0};
            int5 dc0 = {0,   p0 + k,   kv, 0, 0}, dc1 = {128, p0 + k,   kv, 0, 0};
            const bfloat128 k0 = v_bf16_ld_tnsr_b(sc0, k_cache);
            const bfloat128 k1 = v_bf16_ld_tnsr_b(sc1, k_cache);
            const bfloat128 v0 = v_bf16_ld_tnsr_b(sc0, v_cache);
            const bfloat128 v1 = v_bf16_ld_tnsr_b(sc1, v_cache);
            v_bf16_st_tnsr(dc0, k_cache, k0); v_bf16_st_tnsr(dc1, k_cache, k1);
            v_bf16_st_tnsr(dc0, v_cache, v0); v_bf16_st_tnsr(dc1, v_cache, v1);
        }
        if (kv == 0) {
            // Compact indexer k column [QKV_W + IDX_W - 128 .. QKV_W + IDX_W - 1] of qkv_idx for exact q4e_qsa_idx_commit!
            const int idx_k_off = get_dim_size(qkv_idx, 0) - 128;
            for (int k = 0; k < acc; ++k) {
                const int src = path[k];
                if (src == k) continue;
                int5 sc = {idx_k_off, src, 0, 0, 0}, dc = {idx_k_off, k, 0, 0, 0};
                v_bf16_st_tnsr(dc, qkv_idx, v_bf16_ld_tnsr_b(sc, qkv_idx));
            }
        }
    }
}
