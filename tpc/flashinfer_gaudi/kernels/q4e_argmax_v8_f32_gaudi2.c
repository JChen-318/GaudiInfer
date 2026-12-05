// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct batched argmax over F32 logits [V=248320, T] (LUT-free):
// Splits each row into 3 partitions (3 * 8 = 24 TPCs = 1 wave for T=8!) -> writes am_val f32 [3, T], am_idx i32 [3, T].
// Host reduces 3 candidates per row in < 0.2 us!
// Tensors (dim 0 fastest): logits f32 [V, T], am_val f32 [3, T], am_idx i32 [3, T].
// Index space: [3 * T]. Params: none.

void main(tensor logits, tensor am_val, tensor am_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(logits, 0);
    const int nv_total = V >> 6;
    const int P = 3;
    const int64 lanes = (int64)read_lane_id_4b_b();

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi / P;
        const int p = wi - t * P;
        const int nv_per = (nv_total + P - 1) / P;
        const int v_beg = p * nv_per;
        int v_end = v_beg + nv_per;
        if (v_end > nv_total) v_end = nv_total;

        float64 best_v = -3.402823466e+38f;
        int64 best_i = 0;
        for (int v = v_beg; v < v_end; ++v) {
            const int base = v << 6;
            int5 lc = {base, t, 0, 0, 0};
            const float64 x = v_f32_ld_tnsr_b(lc, logits);
            const int64 idx = lanes + base;
            const bool64 gt = v_f32_cmp_grt_b(x, best_v);
            best_v = v_f32_mov_vb(x, 0, best_v, gt, 0);
            best_i = v_i32_mov_vb(idx, 0, best_i, gt, 0);
        }

        // Reduce 64 lanes via single SLM-free vector-to-global bridge (write best_v/best_i? Even simpler: 64-lane
        // VRF max-reduce to find exact max, then lowest matching index!)
        float64 mv = best_v;
        mv = v_f32_max_b(mv, v_f32_mov_dual_group_all_b(mv, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
        mv = v_f32_max_b(mv, v_f32_mov_dual_group_all_b(mv, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
        mv = v_f32_max_b(mv, v_f32_mov_group_b(mv, 0xffffffff, 63, 0));
        const float64 a = v_f32_max_b(v_f32_shuffle_b(mv, (uchar256)0x80, 0, mv), v_f32_shuffle_b(mv, (uchar256)0x81, 0, mv));
        const float64 b = v_f32_max_b(v_f32_shuffle_b(mv, (uchar256)0x82, 0, mv), v_f32_shuffle_b(mv, (uchar256)0x83, 0, mv));
        const float64 c = v_f32_max_b(v_f32_shuffle_b(mv, (uchar256)0x84, 0, mv), v_f32_shuffle_b(mv, (uchar256)0x85, 0, mv));
        const float64 d = v_f32_max_b(v_f32_shuffle_b(mv, (uchar256)0x86, 0, mv), v_f32_shuffle_b(mv, (uchar256)0x87, 0, mv));
        mv = v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));

        int64 mi = v_i32_sel_eq_f32_b(best_v, mv, best_i, 0x7fffffff);
        mi = v_i32_min_b(mi, v_i32_mov_dual_group_all_b(mi, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
        mi = v_i32_min_b(mi, v_i32_mov_dual_group_all_b(mi, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
        mi = v_i32_min_b(mi, v_i32_mov_group_b(mi, 0xffffffff, 63, 0));
        const int64 ia = v_i32_min_b(v_i32_shuffle_b(mi, (uchar256)0x80, 0, mi), v_i32_shuffle_b(mi, (uchar256)0x81, 0, mi));
        const int64 ib = v_i32_min_b(v_i32_shuffle_b(mi, (uchar256)0x82, 0, mi), v_i32_shuffle_b(mi, (uchar256)0x83, 0, mi));
        const int64 ic = v_i32_min_b(v_i32_shuffle_b(mi, (uchar256)0x84, 0, mi), v_i32_shuffle_b(mi, (uchar256)0x85, 0, mi));
        const int64 id = v_i32_min_b(v_i32_shuffle_b(mi, (uchar256)0x86, 0, mi), v_i32_shuffle_b(mi, (uchar256)0x87, 0, mi));
        mi = v_i32_min_b(v_i32_min_b(ia, ib), v_i32_min_b(ic, id));

        int5 oc = {p, t, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, am_val, mv, 0, 0);
        v_i32_st_tnsr_partial(oc, am_idx, mi, 0, 0);
    }
}
