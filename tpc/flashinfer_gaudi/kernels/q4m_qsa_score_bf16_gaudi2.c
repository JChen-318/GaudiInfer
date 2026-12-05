// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe QSA BF16 Indexer Scorer (2x smaller sc4 HBM than F32!):
//   out[b, t] = (b < (pos0 + t + 1) / 4) ? (sum_{h=0..3} ReLU(scores_4h[b, h, t])) * (1 / sqrt(128)) : -1e30f
// Tensors (dim 0 fastest):
//   scores_4h  bf16 [NB, 4, T]   (NB % 128 == 0)
//   pos0       i32  [1]
//   out        f32  [NB, T]
// Index space: [NB / 128, T]. Params: none.

static inline float64_pair_t q4sb_bf16_to_f32_linear(bfloat128 input) {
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

void main(tensor scores_4h, tensor pos0, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float scale = 0.08838834764831845f;
    const bfloat128 zb = (bfloat128)(bf16)0.0f;

    #pragma loop_unroll(1)
    for (int t = start[1]; t < end[1]; ++t) {
        const int valid_nb = (p0 + t + 1) >> 2;
        #pragma loop_unroll(1)
        for (int bg = start[0]; bg < end[0]; ++bg) {
            const int b0 = bg << 7;
            int5 o0 = {b0, t, 0, 0, 0}, o1 = {b0 + 64, t, 0, 0, 0};
            if (b0 >= valid_nb) {
                v_f32_st_tnsr(o0, out, (float64)(-1.0e30f));
                v_f32_st_tnsr(o1, out, (float64)(-1.0e30f));
                continue;
            }
            int5 s0 = {b0, 0, t, 0, 0}, s1 = {b0, 1, t, 0, 0};
            int5 s2 = {b0, 2, t, 0, 0}, s3 = {b0, 3, t, 0, 0};
            const bfloat128 h0 = v_bf16_max_b(v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS), zb);
            const bfloat128 h1 = v_bf16_max_b(v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS), zb);
            const bfloat128 h2 = v_bf16_max_b(v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS), zb);
            const bfloat128 h3 = v_bf16_max_b(v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS), zb);
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(h0);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(h1);
            const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(h2);
            const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(h3);
            const float64_pair_t sum_eo = {((f0.v1 + f1.v1) + (f2.v1 + f3.v1)) * scale,
                                           ((f0.v2 + f1.v2) + (f2.v2 + f3.v2)) * scale};
            const float64_pair_t lin = q4sb_bf16_to_f32_linear(v_convert_f32_to_bf16_all_b(sum_eo));
            v_f32_st_tnsr(o0, out, v_f32_sel_less_i32_b(lanes + b0,      valid_nb, lin.v1, -1.0e30f));
            v_f32_st_tnsr(o1, out, v_f32_sel_less_i32_b(lanes + b0 + 64, valid_nb, lin.v2, -1.0e30f));
        }
    }
}
