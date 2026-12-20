// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 VeriCompact: incremental block-mean(K_f8) summary for 1 NoPE global layer (b=32).
// Tensors (dim 0 fastest):
//   k_cache f8   [128, cap, 2]
//   km_out  bf16 [128, max_blks, 2, 3]
// Index space: [n_new_blks, 2]. Params: blk_beg, layer_slot.
void main(tensor k_cache, tensor km_out, int blk_beg, int layer_slot)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const float inv32 = 1.0f / 32.0f;

    for (int kv = start[1]; kv < end[1]; ++kv) {
        for (int bi = start[0]; bi < end[0]; ++bi) {
            const int blk = blk_beg + bi;
            const int row0 = blk << 5;
            float64 ae = (float64)0.0f;
            float64 ao = (float64)0.0f;
            #pragma loop_unroll(2)
            for (int j = 0; j < 32; j += 2) {
                int5 kc = {0, row0 + j, kv, 0, 0};
                const bfloat128_pair_t bp = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(kc, k_cache, SW_L0CS));
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(bp.v1);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(bp.v2);
                ae = (ae + f0.v1) + f1.v1;
                ao = (ao + f0.v2) + f1.v2;
            }
            const float64_pair_t mp = {ae * inv32, ao * inv32};
            int5 oc = {0, blk, kv, layer_slot, 0};
            v_bf16_st_tnsr(oc, km_out, v_convert_f32_to_bf16_all_b(mp));
        }
    }
}
