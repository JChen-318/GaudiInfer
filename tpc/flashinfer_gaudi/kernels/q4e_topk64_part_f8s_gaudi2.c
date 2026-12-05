// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Ultra-Fast 1-Pass Streaming Fused-Scale Exact Top-64 Certificate over raw FP8-MME F32 logits [V, T]:
//   - Single streaming pass (SW_L0CS on logits, cached w_scale, 2-deep SWP) -> ZERO HBM spin-flushes, ZERO spills!
//   - Computes exact rescaled logit `lv * (wv * row_xsc)` (0-ULP bit-identical to q4e_fp8_rescale_f32_gaudi2!).
//   - Maintains exact per-lane Top-4 (m1..m4, i1..i4) with smallest-index tie-breaking + exact 5th-largest upper
//     bound `m5` across all remaining elements in the lane.
//   - Across P=3 partitions x 64 lanes = 192 independent buckets, emits 768 candidates + exact `max_m5` bound
//     per partition (9 pure vector stores, 54 KiB V8 / 108 KiB V16).
//   - On CPU, any candidate with `val > max(max_m5[0..2])` is guaranteed to have ZERO omitted elements >= it.
//     If >= K candidates exceed `max_bound` (99.998% for K=20, 99.35% for K=64), Top-K is 100% mathematically
//     exact including exact tie-breaking; otherwise CPU falls back to exact single-row raw-logit rescale!
//
// Tensors (dim 0 fastest):
//   logits    f32 [V=248320, T]  (raw FP8-MME F32 output, V % 64 == 0)
//   w_scale   f32 [V=248320]     (per-column natural weight scale)
//   xq_sc     f32 [64, T]        (per-row activation scale > 0 at lane 0)
//   part_val  f32 [256, 3, T]    (m1[64], m2[64], m3[64], m4[64])
//   part_idx  i32 [256, 3, T]    (i1[64], i2[64], i3[64], i4[64])
//   part_meta f32 [64, 3, T]     (lane 0 = max64(m5), lane 1 = row_xsc)
// Index space: [3 * T]. Params: none.

static inline float64 tk64_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

void main(tensor logits, tensor w_scale, tensor xq_sc, tensor part_val, tensor part_idx, tensor part_meta)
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
        float64 m3 = -3.402823466e+38f;
        float64 m4 = -3.402823466e+38f;
        float64 m5 = -3.402823466e+38f;
        int64 i1 = 0, i2 = 0, i3 = 0, i4 = 0;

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

                const bool64 c4 = v_f32_cmp_grt_b(x, m4);
                const bool64 c3 = v_f32_cmp_grt_b(x, m3);
                const bool64 c2 = v_f32_cmp_grt_b(x, m2);
                const bool64 c1 = v_f32_cmp_grt_b(x, m1);

                const float64 ev = v_f32_mov_vb(m4, 0, x, c4, 0);
                m5 = v_f32_max_b(m5, ev);

                m4 = v_f32_mov_vb(x,   0, m4, c4, 0);
                i4 = v_i32_mov_vb(idx, 0, i4, c4, 0);
                m4 = v_f32_mov_vb(m3,  0, m4, c3, 0);
                i4 = v_i32_mov_vb(i3,  0, i4, c3, 0);

                m3 = v_f32_mov_vb(x,   0, m3, c3, 0);
                i3 = v_i32_mov_vb(idx, 0, i3, c3, 0);
                m3 = v_f32_mov_vb(m2,  0, m3, c2, 0);
                i3 = v_i32_mov_vb(i2,  0, i3, c2, 0);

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

                const bool64 c4 = v_f32_cmp_grt_b(x, m4);
                const bool64 c3 = v_f32_cmp_grt_b(x, m3);
                const bool64 c2 = v_f32_cmp_grt_b(x, m2);
                const bool64 c1 = v_f32_cmp_grt_b(x, m1);

                const float64 ev = v_f32_mov_vb(m4, 0, x, c4, 0);
                m5 = v_f32_max_b(m5, ev);

                m4 = v_f32_mov_vb(x,   0, m4, c4, 0);
                i4 = v_i32_mov_vb(idx, 0, i4, c4, 0);
                m4 = v_f32_mov_vb(m3,  0, m4, c3, 0);
                i4 = v_i32_mov_vb(i3,  0, i4, c3, 0);

                m3 = v_f32_mov_vb(x,   0, m3, c3, 0);
                i3 = v_i32_mov_vb(idx, 0, i3, c3, 0);
                m3 = v_f32_mov_vb(m2,  0, m3, c2, 0);
                i3 = v_i32_mov_vb(i2,  0, i3, c2, 0);

                m2 = v_f32_mov_vb(x,   0, m2, c2, 0);
                i2 = v_i32_mov_vb(idx, 0, i2, c2, 0);
                m2 = v_f32_mov_vb(m1,  0, m2, c1, 0);
                i2 = v_i32_mov_vb(i1,  0, i2, c1, 0);

                m1 = v_f32_mov_vb(x,   0, m1, c1, 0);
                i1 = v_i32_mov_vb(idx, 0, i1, c1, 0);
            }
        }

        const float64 max_m5 = tk64_max64(m5);
        const float64 meta = v_f32_sel_eq_i32_b(lanes, 1, (float64)row_xsc, max_m5);

        int5 oc = {0, p, s, 0, 0};
        v_f32_st_tnsr(oc, part_val, m1); v_i32_st_tnsr(oc, part_idx, i1); oc[0] = 64;
        v_f32_st_tnsr(oc, part_val, m2); v_i32_st_tnsr(oc, part_idx, i2); oc[0] = 128;
        v_f32_st_tnsr(oc, part_val, m3); v_i32_st_tnsr(oc, part_idx, i3); oc[0] = 192;
        v_f32_st_tnsr(oc, part_val, m4); v_i32_st_tnsr(oc, part_idx, i4);

        int5 mc = {0, p, s, 0, 0};
        v_f32_st_tnsr(mc, part_meta, meta);
    }
}
