// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct 24-TPC partial argmax over F32 logits [V=248320] (LUT-free).
// Writes 24 per-chunk (max_val, max_idx) pairs (chunk 0..23); host reads 192 B via PDMA (<1 us) and picks max of 24!
// Tensors (dim 0 fastest): logits f32 [V], out_val f32 [24], out_idx i32 [24].
// Index space: [24]. Params: none.
static inline float64 am_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

static inline int64 am_min64_i32(int64 x) {
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, 0));
    const int64 a = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x80, 0, x), v_i32_shuffle_b(x, (uchar256)0x81, 0, x));
    const int64 b = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x82, 0, x), v_i32_shuffle_b(x, (uchar256)0x83, 0, x));
    const int64 c = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x84, 0, x), v_i32_shuffle_b(x, (uchar256)0x85, 0, x));
    const int64 d = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x86, 0, x), v_i32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));
}

void main(tensor logits, tensor out_val, tensor out_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(logits, 0);
    const int nvec = (V + 63) >> 6;
    const int per = (nvec + 23) / 24;
    const int64 lanes = (int64)read_lane_id_4b_b();

    for (int t = start[0]; t < end[0]; ++t) {
        const int v0 = t * per;
        int v1 = v0 + per;
        if (v1 > nvec) v1 = nvec;
        float64 best_v = -1.0e38f;
        int64 best_i = 0x7fffffff;
        for (int v = v0; v < v1; ++v) {
            const int base = v << 6;
            int5 lc = {base, 0, 0, 0, 0};
            const int64 idx = lanes + base;
            const float64 x = v_f32_sel_less_i32_b(idx, V, v_f32_ld_tnsr_b(lc, logits), -1.0e38f);
            const float64 nv = v_f32_max_b(best_v, x);
            best_i = v_i32_sel_grt_f32_b(x, best_v, idx, best_i);
            best_v = nv;
        }
        const float64 gmax = am_max64(best_v);
        const int64 cand = v_i32_sel_eq_f32_b(best_v, gmax, best_i, 0x7fffffff);
        const int64 gidx = am_min64_i32(cand);
        int5 oc = {t, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, out_val, gmax, 0, 0);
        v_i32_st_tnsr_partial(oc, out_idx, gidx, 0, 0);
    }
}
