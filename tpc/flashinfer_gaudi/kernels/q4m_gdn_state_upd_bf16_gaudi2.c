// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe GDN Prefill Fused BF16-ds State Update: S_next = S * gl[h] + f32(ds_bf16); Sb_next = bf16(S_next).
// Keeps delta^T @ kd on Gaudi2's 432-TFLOPS BF16 MME (8x faster than F32!) AND replaces 4 Synapse TPC ops
// (cast(ds) + mul(S,gl) + add + cast(S->Sb)) with 1 HBM-bound TPC launch per chunk step!
// Tensors (dim 0 fastest):
//   S       f32  [128, 128, HV]
//   gl      f32  [1, 1, HV]
//   ds      bf16 [128, 128, HV]
//   S_next  f32  [128, 128, HV]
//   Sb_next bf16 [128, 128, HV]
// Index space: [128, HV]. Params: none.

static inline bfloat128 supdb_f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

static inline bfloat128 supdb_pair_bf16(float64 lo, float64 hi) {
    bfloat128 p0 = supdb_f32_to_bf16_lo64(lo);
    const bfloat128 p1 = supdb_f32_to_bf16_lo64(hi);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

// Exact natural-order BF16 -> F32 unpack (columns 0..63 -> .v1, columns 64..127 -> .v2)
static inline float64_pair_t supdb_bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t unpacked;
    unpacked.v1 = v_bf16_unpack_b(
        input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    unpacked.v2 = v_bf16_unpack_b(
        input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    const bfloat128 first_groups = unpacked.v1;
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 1, 2, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), unpacked.v1);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 2, 0, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 3, 2, MkWr(1, 1), unpacked.v2);
    const float64_pair_t first = v_convert_bf16_to_f32_all_b(unpacked.v1);
    const float64_pair_t second = v_convert_bf16_to_f32_all_b(unpacked.v2);
    float64_pair_t result;
    result.v1 = first.v1;
    result.v2 = second.v1;
    return result;
}

void main(tensor S, tensor gl, tensor ds, tensor S_next, tensor Sb_next)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int r0 = start[0], r1 = end[0];
    if (r0 >= r1) return;

    for (int h = start[1]; h < end[1]; ++h) {
        int5 gc = {0, 0, h, 0, 0};
        const float64 gv = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, gl));
        int5 c0 = {0, r0, h, 0, 0}, c1 = {64, r0, h, 0, 0};
        float64 s0 = v_f32_ld_tnsr_b(c0, S, SW_L0CS), s1 = v_f32_ld_tnsr_b(c1, S, SW_L0CS);
        bfloat128 db = v_bf16_ld_tnsr_b(c0, ds, SW_L0CS);
        #pragma loop_unroll(1)
        for (int r = r0; r < r1 - 1; ++r) {
            c0[1] = r + 1; c1[1] = r + 1;
            const float64 ns0 = v_f32_ld_tnsr_b(c0, S, SW_L0CS), ns1 = v_f32_ld_tnsr_b(c1, S, SW_L0CS);
            const bfloat128 ndb = v_bf16_ld_tnsr_b(c0, ds, SW_L0CS);
            const float64_pair_t d = supdb_bf16_to_f32_linear(db);
            const float64 o0 = v_f32_mac_b(s0, gv, d.v1);
            const float64 o1 = v_f32_mac_b(s1, gv, d.v2);
            int5 oc0 = {0, r, h, 0, 0}, oc1 = {64, r, h, 0, 0};
            v_f32_st_tnsr(oc0, S_next, o0);
            v_f32_st_tnsr(oc1, S_next, o1);
            v_bf16_st_tnsr(oc0, Sb_next, supdb_pair_bf16(o0, o1));
            s0 = ns0; s1 = ns1; db = ndb;
        }
        const float64_pair_t d = supdb_bf16_to_f32_linear(db);
        const float64 o0 = v_f32_mac_b(s0, gv, d.v1);
        const float64 o1 = v_f32_mac_b(s1, gv, d.v2);
        int5 oc0 = {0, r1 - 1, h, 0, 0}, oc1 = {64, r1 - 1, h, 0, 0};
        v_f32_st_tnsr(oc0, S_next, o0);
        v_f32_st_tnsr(oc1, S_next, o1);
        v_bf16_st_tnsr(oc0, Sb_next, supdb_pair_bf16(o0, o1));
    }
}
