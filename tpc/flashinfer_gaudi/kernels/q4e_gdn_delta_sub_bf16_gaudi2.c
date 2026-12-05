// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp GDN Prefill fused delta_b = bf16(u - wst) (replaces sub + cast, eliminates 48 MB/L F32 delta HBM!).
// Tensors (dim 0 fastest): u f32 [128, C, HV], wst f32 [128, C, HV], delta_b bf16 [128, C, HV].
// Index space: [C, HV]. Params: none.

static inline bfloat128 dsub_f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

static inline bfloat128 dsub_pair_bf16(float64 lo, float64 hi) {
    bfloat128 p0 = dsub_f32_to_bf16_lo64(lo);
    const bfloat128 p1 = dsub_f32_to_bf16_lo64(hi);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

void main(tensor u, tensor wst, tensor delta_b)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int r0 = start[0], r1 = end[0];
    if (r0 >= r1) return;

    for (int h = start[1]; h < end[1]; ++h) {
        int5 c0 = {0, r0, h, 0, 0}, c1 = {64, r0, h, 0, 0};
        float64 u0 = v_f32_ld_tnsr_b(c0, u, SW_L0CS),   u1 = v_f32_ld_tnsr_b(c1, u, SW_L0CS);
        float64 w0 = v_f32_ld_tnsr_b(c0, wst, SW_L0CS), w1 = v_f32_ld_tnsr_b(c1, wst, SW_L0CS);
        #pragma loop_unroll(1)
        for (int r = r0; r < r1 - 1; ++r) {
            c0[1] = r + 1; c1[1] = r + 1;
            const float64 nu0 = v_f32_ld_tnsr_b(c0, u, SW_L0CS),   nu1 = v_f32_ld_tnsr_b(c1, u, SW_L0CS);
            const float64 nw0 = v_f32_ld_tnsr_b(c0, wst, SW_L0CS), nw1 = v_f32_ld_tnsr_b(c1, wst, SW_L0CS);
            int5 oc = {0, r, h, 0, 0};
            v_bf16_st_tnsr(oc, delta_b, dsub_pair_bf16(u0 - w0, u1 - w1));
            u0 = nu0; u1 = nu1; w0 = nw0; w1 = nw1;
        }
        int5 oc = {0, r1 - 1, h, 0, 0};
        v_bf16_st_tnsr(oc, delta_b, dsub_pair_bf16(u0 - w0, u1 - w1));
    }
}
