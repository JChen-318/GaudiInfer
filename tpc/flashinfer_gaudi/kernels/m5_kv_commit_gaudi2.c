// SPDX-License-Identifier: Apache-2.0
// Mistral 5 fused Sparse-MQA KV + DSA Indexer-K cache commit (KV=1, D=256, ID=128).
// Reads K [4096..4351] and V [4352..4607] directly from fused qkv [4608, T] (zero slice copy!).
// Tensors (dim 0 fastest):
//   qkv   bf16 [4608, T]
//   ik    bf16 [128, T]
//   rows  i32  [T]        (row < 0 skipped)
//   kc    bf16 [256, cap] (mutated in-place)
//   vc    bf16 [256, cap] (mutated in-place)
//   ikc   bf16 [128, cap] (mutated in-place)
// Index space: [T]. Params: none.

void main(tensor qkv, tensor ik, tensor rows, tensor kc, tensor vc, tensor ikc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int t = start[0]; t < end[0]; ++t) {
        int5 rc = {t, 0, 0, 0, 0};
        const int r = s_i32_ld_g((__global__ int*)gen_addr(rc, rows));
        if (r < 0) continue;

        int5 ksrc = {4096, t, 0, 0, 0};
        int5 vsrc = {4352, t, 0, 0, 0};
        int5 dst  = {0, r, 0, 0, 0};
        v_bf16_st_tnsr(dst, kc, v_bf16_ld_tnsr_b(ksrc, qkv));
        v_bf16_st_tnsr(dst, vc, v_bf16_ld_tnsr_b(vsrc, qkv));
        ksrc[0] = 4224; vsrc[0] = 4480; dst[0] = 128;
        v_bf16_st_tnsr(dst, kc, v_bf16_ld_tnsr_b(ksrc, qkv));
        v_bf16_st_tnsr(dst, vc, v_bf16_ld_tnsr_b(vsrc, qkv));

        int5 isrc = {0, t, 0, 0, 0};
        dst[0] = 0;
        v_bf16_st_tnsr(dst, ikc, v_bf16_ld_tnsr_b(isrc, ik));
    }
}
