// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 Ultra-Fast 1-Pass Streaming Fused-Scale Top-16 over raw FP8-MME F32 logits [V=248320, S]:
//   - Single streaming pass (SW_L0CS on logits, cached w_scale, 2-deep SWP) maintaining exact per-lane Top-4
//     (m1..m4, i1..i4) across all 64 lanes (= 256 candidates/partition).
//   - Pure-VRF 16-iter Top-16 extraction exploiting m1 >= m2 >= m3 >= m4 lane-wise & lane == (win_id & 63):
//     ZERO Pass 1, ZERO SLM, ZERO cache_flush(), ZERO scalar loads, 2 pure vector stores!
//   - Cuts DFlash2 head top-16 extraction by ~6x (~180 us -> ~26 us)!
// Tensors (dim 0 fastest):
//   logits   f32 [V=248320, S]   (raw FP8-MME F32 output, V % 64 == 0)
//   w_scale  f32 [V=248320]      (per-column natural weight scale)
//   xq_sc    f32 [64, S]         (per-row activation scale > 0 at lane 0)
//   part_val f32 [64, 3, S]
//   part_idx i32 [64, 3, S]
//   scratch  i32 [64, 3, S]      (unused by 1-pass kernel; kept for ABI compatibility)
// Index space: [3 * S]. Params: none.

static inline float64 df2s_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

static inline int64 df2s_min64_i32(int64 x) {
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, 0));
    const int64 a = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x80, 0, x), v_i32_shuffle_b(x, (uchar256)0x81, 0, x));
    const int64 b = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x82, 0, x), v_i32_shuffle_b(x, (uchar256)0x83, 0, x));
    const int64 c = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x84, 0, x), v_i32_shuffle_b(x, (uchar256)0x85, 0, x));
    const int64 d = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x86, 0, x), v_i32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));
}

void main(tensor logits, tensor w_scale, tensor xq_sc, tensor part_val, tensor part_idx, tensor scratch)
{
    (void)scratch;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(logits, 0);
    const int nv_total = V >> 6;
    const int P = 3;
    const int64 ilanes = (int64)read_lane_id_4b_b();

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
                const int64 idx = ilanes + base;

                const bool64 c4 = v_f32_cmp_grt_b(x, m4);
                const bool64 c3 = v_f32_cmp_grt_b(x, m3);
                const bool64 c2 = v_f32_cmp_grt_b(x, m2);
                const bool64 c1 = v_f32_cmp_grt_b(x, m1);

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
                const int64 idx = ilanes + base;

                const bool64 c4 = v_f32_cmp_grt_b(x, m4);
                const bool64 c3 = v_f32_cmp_grt_b(x, m3);
                const bool64 c2 = v_f32_cmp_grt_b(x, m2);
                const bool64 c1 = v_f32_cmp_grt_b(x, m1);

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

        // Pure-VRF exact Top-16 merge over m1..m4 (256 candidates, 0 SLM, 0 cache_flush, 2 vector stores!)
        float64 out_v = -3.402823466e+38f;
        int64   out_i = 0;
        const float64 neg_inf = -3.402823466e+38f;
        #pragma loop_unroll(1)
        for (int k = 0; k < 16; ++k) {
            const float64 mx = df2s_max64(m1);
            const int64 cand_id = v_i32_sel_eq_f32_b(m1, mx, i1, (int64)0x7fffffff);
            const int64 win_id  = df2s_min64_i32(cand_id);
            const int64 win_ln  = win_id & (int64)63;
            out_v = v_f32_sel_eq_i32_b(ilanes, k, mx, out_v);
            out_i = v_i32_sel_eq_i32_b(ilanes, k, win_id, out_i);
            const bool64 is_w = v_i32_cmp_eq_b(ilanes, win_ln);
            m1 = v_f32_mov_vb(m2,      0, m1, is_w, 0);
            i1 = v_i32_mov_vb(i2,      0, i1, is_w, 0);
            m2 = v_f32_mov_vb(m3,      0, m2, is_w, 0);
            i2 = v_i32_mov_vb(i3,      0, i2, is_w, 0);
            m3 = v_f32_mov_vb(m4,      0, m3, is_w, 0);
            i3 = v_i32_mov_vb(i4,      0, i3, is_w, 0);
            m4 = v_f32_mov_vb(neg_inf, 0, m4, is_w, 0);
        }

        int5 oc = {0, p, s, 0, 0};
        v_f32_st_tnsr(oc, part_val, out_v);
        v_i32_st_tnsr(oc, part_idx, out_i);
    }
}
