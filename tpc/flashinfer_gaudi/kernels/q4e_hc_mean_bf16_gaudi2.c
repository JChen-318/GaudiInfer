// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 target hidden tap extractor (LUT-free, Direct & Synapse safe):
// Averages the 4 Hyper-Connection streams of h [10240, T] BF16 -> writes [2560, T] into slice tap_idx of
// taps_out [12800, T] BF16 (i.e. dst_col = tap_idx * 2560 + col).
// Matches PyTorch: h.reshape(T, 4, 2560).mean(dim=1) -> concat across 5 taps -> [T, 12800].
// Tensors (dim 0 fastest): h bf16 [10240, T], taps_out bf16 [12800, T].
// Index space: [20, T]. Params: tap_idx (i32 in 0..4).

void main(tensor h, tensor taps_out, int tap_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(h, 0) >> 2;
    const int dst_base = tap_idx * H;

    for (int t = start[1]; t < end[1]; ++t) {
        for (int cg = start[0]; cg < end[0]; ++cg) {
            const int col = cg << 7;
            int5 c0 = {col,         t, 0, 0, 0};
            int5 c1 = {col + H,     t, 0, 0, 0};
            int5 c2 = {col + 2 * H, t, 0, 0, 0};
            int5 c3 = {col + 3 * H, t, 0, 0, 0};
            const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, h));
            const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, h));
            const float64_pair_t s2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, h));
            const float64_pair_t s3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c3, h));
            float64_pair_t avg;
            avg.v1 = ((s0.v1 + s1.v1) + (s2.v1 + s3.v1)) * 0.25f;
            avg.v2 = ((s0.v2 + s1.v2) + (s2.v2 + s3.v2)) * 0.25f;
            int5 oc = {dst_base + col, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, taps_out, v_convert_f32_to_bf16_all_b(avg));
        }
    }
}
