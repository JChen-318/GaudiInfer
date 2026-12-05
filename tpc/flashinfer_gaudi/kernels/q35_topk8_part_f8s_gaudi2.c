// SPDX-License-Identifier: Apache-2.0
// Qwen3.5/3.8-27B Ultra-Fast 1-Pass Streaming Fused-Scale Top-2-per-lane Candidate Extractor (for Top-8 BF16 Rerank):
//   - Single streaming pass (SW_L0CS on logits, cached w_scale, 2-deep SWP) over raw FP8-MME F32 logits [V, T].
//   - Computes exact rescaled logit `lv * (wv * row_xsc)` and keeps per-lane Top-2 (3 * 64 * 2 = 384 candidates/row)
//     in SRAM (96 KiB total for T=32 -> ZERO HBM write!).
// Tensors (dim 0 fastest):
//   0 logits    f32 [V=248320, T]  (raw FP8-MME F32 output, V % 64 == 0)
//   1 w_scale   f32 [V=248320]     (natural per-row weight scale lm8s_)
//   2 xq_sc     f32 [1, T]         (per-row activation scale s_xs in SRAM)
//   3 part_val  f32 [128, 3, T]    (m1[64], m2[64] in SRAM)
//   4 part_idx  i32 [128, 3, T]    (i1[64], i2[64] in SRAM)
// Index space: [3 * T]. Params: none.

void main(tensor logits, tensor w_scale, tensor xq_sc, tensor part_val, tensor part_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(logits, 0);
    const int nv_total = V >> 6;
    const int P = 3;
    const int64 lanes = (int64)read_lane_id_4b_b();

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int s = wi / P;
        const int p = wi - s * P;
        const int nv_per = (nv_total + P - 1) / P;
        const int v_beg = p * nv_per;
        int v_end = v_beg + nv_per;
        if (v_end > nv_total) v_end = nv_total;

        int5 xsc_c = {0, s, 0, 0, 0};
        const float row_xsc = s_f32_ld_g((__global__ float*)gen_addr(xsc_c, xq_sc));

        float64 m1 = -3.402823466e+38f;
        float64 m2 = -3.402823466e+38f;
        int64 i1 = 0, i2 = 0;

        if (v_beg < v_end) {
            int base = v_beg << 6;
            int5 lc = {base, s, 0, 0, 0}, wc = {base, 0, 0, 0, 0};
            float64 lv = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
            float64 wv = v_f32_ld_tnsr_b(wc, w_scale);

            #pragma loop_unroll(1)
            for (int v = v_beg; v < v_end - 1; ++v) {
                const int nbase = (v + 1) << 6;
                lc[0] = nbase; wc[0] = nbase;
                const float64 nlv = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
                const float64 nwv = v_f32_ld_tnsr_b(wc, w_scale);

                const float64 x = lv * (wv * row_xsc);
                const int64 idx = lanes + base;

                const bool64 c2 = v_f32_cmp_grt_b(x, m2);
                const bool64 c1 = v_f32_cmp_grt_b(x, m1);

                m2 = v_f32_mov_vb(x,   0, m2, c2, 0);
                i2 = v_i32_mov_vb(idx, 0, i2, c2, 0);
                m2 = v_f32_mov_vb(m1,  0, m2, c1, 0);
                i2 = v_i32_mov_vb(i1,  0, i2, c1, 0);

                m1 = v_f32_mov_vb(x,   0, m1, c1, 0);
                i1 = v_i32_mov_vb(idx, 0, i1, c1, 0);

                lv = nlv; wv = nwv; base = nbase;
            }
            {
                const float64 x = lv * (wv * row_xsc);
                const int64 idx = lanes + base;

                const bool64 c2 = v_f32_cmp_grt_b(x, m2);
                const bool64 c1 = v_f32_cmp_grt_b(x, m1);

                m2 = v_f32_mov_vb(x,   0, m2, c2, 0);
                i2 = v_i32_mov_vb(idx, 0, i2, c2, 0);
                m2 = v_f32_mov_vb(m1,  0, m2, c1, 0);
                i2 = v_i32_mov_vb(i1,  0, i2, c1, 0);

                m1 = v_f32_mov_vb(x,   0, m1, c1, 0);
                i1 = v_i32_mov_vb(idx, 0, i1, c1, 0);
            }
        }

        int5 oc = {0, p, s, 0, 0};
        v_f32_st_tnsr(oc, part_val, m1);
        v_i32_st_tnsr(oc, part_idx, i1);
        oc[0] = 64;
        v_f32_st_tnsr(oc, part_val, m2);
        v_i32_st_tnsr(oc, part_idx, i2);
    }
}
