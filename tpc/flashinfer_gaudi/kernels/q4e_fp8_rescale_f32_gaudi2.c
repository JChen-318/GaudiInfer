// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp in-place FP8 MME F32 logits rescale (for lm_head when full F32 logits are needed):
//   logits[n, m] = logits[n, m] * (x_scale[m] * w_scale[n])
// Tensors (dim 0 fastest): logits f32 [V, M], x_scale f32 [1, M], w_scale f32 [V] (natural order!).
// Index space: [24, M] (24 TPCs split V evenly per row m). Params: none.

void main(tensor logits, tensor x_scale, tensor w_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(logits, 0);
    const int chunks = (V + 63) >> 6;
    const int per = (chunks + 23) / 24;

    for (int m = start[1]; m < end[1]; ++m) {
        int5 xc = {0, m, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_scale));
        for (int p = start[0]; p < end[0]; ++p) {
            const int c0 = p * per;
            int c1 = c0 + per;
            if (c1 > chunks) c1 = chunks;
            if (c0 >= c1) continue;
            int col = c0 << 6;
            int5 lc = {col, m, 0, 0, 0}, wc = {col, 0, 0, 0, 0};
            float64 lv = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
            float64 wv = v_f32_ld_tnsr_b(wc, w_scale, SW_L0CS);
            #pragma loop_unroll(1)
            for (int c = c0; c < c1 - 1; ++c) {
                const int ncol = (c + 1) << 6;
                int5 nlc = {ncol, m, 0, 0, 0}, nwc = {ncol, 0, 0, 0, 0};
                const float64 nlv = v_f32_ld_tnsr_b(nlc, logits, SW_L0CS);
                const float64 nwv = v_f32_ld_tnsr_b(nwc, w_scale, SW_L0CS);
                v_f32_st_tnsr(lc, logits, lv * (wv * xs));
                lv = nlv; wv = nwv; lc = nlc; wc = nwc;
            }
            v_f32_st_tnsr(lc, logits, lv * (wv * xs));
        }
    }
}
