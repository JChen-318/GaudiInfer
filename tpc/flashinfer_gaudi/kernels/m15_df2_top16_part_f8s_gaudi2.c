// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 DFlash2 exact partitioned top-16 over FP8 LM-head raw F32 logits [V=202048, S]
// with on-the-fly per-row weight scale w_sc[v] and output rescale by x_sc[s].
// Isolated variant of m15_df2_top16_part_gaudi2.c for df2_15_lmhead_f8 (592 us vs 1167 us BF16!).
// Tensors (dim 0 fastest):
//   logits   f32 [V, S]      (V % 64 == 0; raw dot(x_f8, w_f8))
//   w_sc     f32 [V]         (linear per-row FP8 scale, L2-hot read-only)
//   x_sc     f32 [64, S]     (per-token FP8 activation scale)
//   part_val f32 [16, 3, S]  (rescaled to true logit units via w_sc[v] * x_sc[s])
//   part_idx i32 [16, 3, S]
//   scratch  i32 [64, 3, S]
// Index space: [3 * S]. Params: none.

static inline uint64 df2s_f32_to_ord(float64 x) {
    const uint64 u = as_uint64(x);
    const uint64 o = v_u32_sel_geq_u32_b(u, 0x80000000u, ~u, u ^ 0x80000000u);
    return v_u32_sel_eq_u32_b(o, 0x7fffffffu, 0x80000000u, o);
}

static inline float64 df2s_ord_to_f32(uint64 o) {
    const uint64 u = v_u32_sel_geq_u32_b(o, 0x80000000u, o ^ 0x80000000u, ~o);
    return as_float64(u);
}

static inline float64 df2s_t16_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

static inline float64 df2s_t16_min64(float64 x) {
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_min_b(v_f32_min_b(a, b), v_f32_min_b(c, d));
}

static inline int64 df2s_t16_min64_i32(int64 x) {
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, 0));
    const int64 a = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x80, 0, x), v_i32_shuffle_b(x, (uchar256)0x81, 0, x));
    const int64 b = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x82, 0, x), v_i32_shuffle_b(x, (uchar256)0x83, 0, x));
    const int64 c = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x84, 0, x), v_i32_shuffle_b(x, (uchar256)0x85, 0, x));
    const int64 d = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x86, 0, x), v_i32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));
}

static inline int64 df2s_t16_sum64(int64 x) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    const int64 a = v_i32_shuffle_b(x, (uchar256)0x80, 0, x) + v_i32_shuffle_b(x, (uchar256)0x81, 0, x);
    const int64 b = v_i32_shuffle_b(x, (uchar256)0x82, 0, x) + v_i32_shuffle_b(x, (uchar256)0x83, 0, x);
    const int64 c = v_i32_shuffle_b(x, (uchar256)0x84, 0, x) + v_i32_shuffle_b(x, (uchar256)0x85, 0, x);
    const int64 d = v_i32_shuffle_b(x, (uchar256)0x86, 0, x) + v_i32_shuffle_b(x, (uchar256)0x87, 0, x);
    return (a + b) + (c + d);
}

__local__ unsigned df2s_bm[48];

void main(tensor logits, tensor w_sc, tensor x_sc, tensor part_val, tensor part_idx, tensor scratch)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int V      = get_dim_size(logits, 0);
    const int nv_total = V >> 6;
    const int P = 3;
    const int K = 16;

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int s = wi / P;
        const int p = wi - s * P;
        const int nv_per = (nv_total + P - 1) / P;
        const int v_beg = p * nv_per;
        int v_end = v_beg + nv_per;
        if (v_end > nv_total) v_end = nv_total;
        const int nv = v_end - v_beg;

        int5 xsc = {0, s, 0, 0, 0};
        const float xs_s = s_f32_ld_g((__global__ float*)gen_addr(xsc, x_sc));

        // 1. FAST PATH: 1-pass streaming exact Top-4/lane certificate (same math as m15_lm_softcap_topk mode==3)
        //    + 16 VRF pops (sorted desc, tie-break smallest idx!). Exact whenever pop[15] > max(m5); else falls
        //    back to the 11-iter binary threshold search below (100% lossless!).
        const int64 lanes  = (int64)read_lane_id_4b_b();
        const uint64 ulanes = (uint64)lanes;
        float64 tm1 = -3.402823466e+38f, tm2 = -3.402823466e+38f;
        float64 tm3 = -3.402823466e+38f, tm4 = -3.402823466e+38f;
        float64 tm5 = -3.402823466e+38f;
        int64 ti1 = 0, ti2 = 0, ti3 = 0, ti4 = 0;

        for (int vi = v_beg; vi < v_end; ++vi) {
            const int j = vi << 6;
            int5 lc = {j, s, 0, 0, 0};
            int5 wc = {j, 0, 0, 0, 0};
            const float64 x = v_f32_ld_tnsr_b(lc, logits, SW_L0CS) * v_f32_ld_tnsr_b(wc, w_sc, SW_L0CS);
            const int64 idx = lanes + j;
            const bool64 c4 = v_f32_cmp_grt_b(x, tm4);
            const bool64 c3 = v_f32_cmp_grt_b(x, tm3);
            const bool64 c2 = v_f32_cmp_grt_b(x, tm2);
            const bool64 c1 = v_f32_cmp_grt_b(x, tm1);
            const float64 ev = v_f32_mov_vb(tm4, 0, x, c4, 0);
            tm5 = v_f32_max_b(tm5, ev);
            tm4 = v_f32_mov_vb(x,   0, tm4, c4, 0); ti4 = v_i32_mov_vb(idx, 0, ti4, c4, 0);
            tm4 = v_f32_mov_vb(tm3, 0, tm4, c3, 0); ti4 = v_i32_mov_vb(ti3, 0, ti4, c3, 0);
            tm3 = v_f32_mov_vb(x,   0, tm3, c3, 0); ti3 = v_i32_mov_vb(idx, 0, ti3, c3, 0);
            tm3 = v_f32_mov_vb(tm2, 0, tm3, c2, 0); ti3 = v_i32_mov_vb(ti2, 0, ti3, c2, 0);
            tm2 = v_f32_mov_vb(x,   0, tm2, c2, 0); ti2 = v_i32_mov_vb(idx, 0, ti2, c2, 0);
            tm2 = v_f32_mov_vb(tm1, 0, tm2, c1, 0); ti2 = v_i32_mov_vb(ti1, 0, ti2, c1, 0);
            tm1 = v_f32_mov_vb(x,   0, tm1, c1, 0); ti1 = v_i32_mov_vb(idx, 0, ti1, c1, 0);
        }
        const float64 max_m5 = df2s_t16_max64(tm5);
        float64 out_v = (float64)0.0f;
        int64 out_i = 0;
        float64 last_rmax = -3.402823466e+38f;
        const float64 neg_inf_v = (float64)(-3.402823466e+38f);
        #pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const float64 rmax = df2s_t16_max64(tm1);
            const int64 cand = v_i32_sel_eq_f32_b(tm1, rmax, ti1, 0x7fffffff);
            const int64 rmin = df2s_t16_min64_i32(cand);
            last_rmax = rmax;
            out_v = v_f32_sel_eq_i32_b(lanes, k, rmax * (float64)xs_s, out_v);
            out_i = v_i32_sel_eq_u32_b(ulanes, (uint64)k, rmin, out_i);
            const bool64 win = v_i32_cmp_eq_b(ti1, rmin);
            tm1 = v_f32_mov_vb(tm2,       0, tm1, win, 0); ti1 = v_i32_mov_vb(ti2, 0, ti1, win, 0);
            tm2 = v_f32_mov_vb(tm3,       0, tm2, win, 0); ti2 = v_i32_mov_vb(ti3, 0, ti2, win, 0);
            tm3 = v_f32_mov_vb(tm4,       0, tm3, win, 0); ti3 = v_i32_mov_vb(ti4, 0, ti3, win, 0);
            tm4 = v_f32_mov_vb(neg_inf_v, 0, tm4, win, 0);
        }
        const uint64 ok_v = v_u32_mov_vb((uint64)1u, 0, (uint64)0u, v_f32_cmp_grt_b(last_rmax, max_m5), 0);
        int5 fm0c = {31, p, s, 0, 0}, fm1c = {63, p, s, 0, 0}, fokc = {0, p, s, 0, 0};
        const unsigned fmag0 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(fm0c, scratch), SW_L0CD)) ^ 0xA5A55A5Au;
        const unsigned fmag1 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(fm1c, scratch), SW_L0CD)) ^ 0x5A5AA5A5u;
        uint64 hvec = v_u32_sel_eq_u32_b(ulanes, (uint64)0u,  ok_v, (uint64)0u);
        hvec = v_u32_sel_eq_u32_b(ulanes, (uint64)31u, (uint64)fmag0, hvec);
        hvec = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)fmag1, hvec);
        v_u32_st_tnsr(fokc, scratch, hvec);
        #pragma loop_unroll(1)
        for (int spin = 0; spin < 4096; ++spin) {
            cache_invalidate(SW_D | SW_RST_D_PREF);
            const unsigned g0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(fm0c, scratch), SW_L0CD);
            const unsigned g1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(fm1c, scratch), SW_L0CD);
            if (g0 == fmag0 && g1 == fmag1) break;
        }
        if (s_i32_ld_g((__global__ int*)gen_addr(fokc, scratch), SW_L0CD) != 0) {
            int5 oc = {0, p, s, 0, 0};
            v_f32_st_tnsr_partial(oc, part_val, out_v, K - 1, 0);
            v_i32_st_tnsr_partial(oc, part_idx, out_i, K - 1, 0);
            continue;
        }

        // 2. RARE FALLBACK: Global [min, max] + 11-iteration 8-way VRF threshold search (exact to last ULP!)
        float64 gmin = 1.0e38f;
        float64 gmax = -1.0e38f;
        int vv = v_beg;
        for (; vv + 1 < v_end; vv += 2) {
            int5 c0 = {vv << 6, s, 0, 0, 0}, c1 = {(vv + 1) << 6, s, 0, 0, 0};
            int5 w0 = {vv << 6, 0, 0, 0, 0}, w1 = {(vv + 1) << 6, 0, 0, 0, 0};
            const float64 x0 = v_f32_ld_tnsr_b(c0, logits) * v_f32_ld_tnsr_b(w0, w_sc);
            const float64 x1 = v_f32_ld_tnsr_b(c1, logits) * v_f32_ld_tnsr_b(w1, w_sc);
            gmin = v_f32_min_b(gmin, v_f32_min_b(x0, x1));
            gmax = v_f32_max_b(gmax, v_f32_max_b(x0, x1));
        }
        if (vv < v_end) {
            int5 c0 = {vv << 6, s, 0, 0, 0};
            int5 w0 = {vv << 6, 0, 0, 0, 0};
            const float64 x0 = v_f32_ld_tnsr_b(c0, logits) * v_f32_ld_tnsr_b(w0, w_sc);
            gmin = v_f32_min_b(gmin, x0);
            gmax = v_f32_max_b(gmax, x0);
        }
        uint64 lo = df2s_f32_to_ord(df2s_t16_min64(gmin));
        uint64 hi = df2s_f32_to_ord(df2s_t16_max64(gmax));

        // 2. 11-iteration 8-way VRF threshold search (exact to last ULP!)
        #pragma loop_unroll(1)
        for (int iter = 0; iter < 11; ++iter) {
            const uint64 span = hi - lo;
            const uint64 q  = v_u32_max_b(span >> 3, (uint64)1u);
            const uint64 d1 = v_u32_min_b(q,      span);
            const uint64 d2 = v_u32_min_b(d1 + q, span);
            const uint64 d3 = v_u32_min_b(d2 + q, span);
            const uint64 d4 = v_u32_min_b(d3 + q, span);
            const uint64 d5 = v_u32_min_b(d4 + q, span);
            const uint64 d6 = v_u32_min_b(d5 + q, span);
            const uint64 d7 = v_u32_min_b(d6 + q, span);
            const uint64 m1 = lo + d1, m2 = lo + d2, m3 = lo + d3, m4 = lo + d4;
            const uint64 m5 = lo + d5, m6 = lo + d6, m7 = lo + d7;
            const float64 f1 = df2s_ord_to_f32(m1), f2 = df2s_ord_to_f32(m2), f3 = df2s_ord_to_f32(m3), f4 = df2s_ord_to_f32(m4);
            const float64 f5 = df2s_ord_to_f32(m5), f6 = df2s_ord_to_f32(m6), f7 = df2s_ord_to_f32(m7);

            int64 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
            for (int v = v_beg; v < v_end; ++v) {
                int5 lc = {v << 6, s, 0, 0, 0};
                int5 wc = {v << 6, 0, 0, 0, 0};
                const float64 x = v_f32_ld_tnsr_b(lc, logits) * v_f32_ld_tnsr_b(wc, w_sc);
                c1 = c1 + v_i32_sel_less_f32_b(x, f1, 0, 1);
                c2 = c2 + v_i32_sel_less_f32_b(x, f2, 0, 1);
                c3 = c3 + v_i32_sel_less_f32_b(x, f3, 0, 1);
                c4 = c4 + v_i32_sel_less_f32_b(x, f4, 0, 1);
                c5 = c5 + v_i32_sel_less_f32_b(x, f5, 0, 1);
                c6 = c6 + v_i32_sel_less_f32_b(x, f6, 0, 1);
                c7 = c7 + v_i32_sel_less_f32_b(x, f7, 0, 1);
            }
            const int64 n1 = df2s_t16_sum64(c1), n2 = df2s_t16_sum64(c2), n3 = df2s_t16_sum64(c3), n4 = df2s_t16_sum64(c4);
            const int64 n5 = df2s_t16_sum64(c5), n6 = df2s_t16_sum64(c6), n7 = df2s_t16_sum64(c7);

            const uint64 nlo = v_u32_sel_geq_i32_b(n7, K, m7,
                               v_u32_sel_geq_i32_b(n6, K, m6,
                               v_u32_sel_geq_i32_b(n5, K, m5,
                               v_u32_sel_geq_i32_b(n4, K, m4,
                               v_u32_sel_geq_i32_b(n3, K, m3,
                               v_u32_sel_geq_i32_b(n2, K, m2,
                               v_u32_sel_geq_i32_b(n1, K, m1, lo)))))));
            const uint64 nhi = v_u32_sel_geq_i32_b(n7, K, hi,
                               v_u32_sel_geq_i32_b(n6, K, m7 - 1u,
                               v_u32_sel_geq_i32_b(n5, K, m6 - 1u,
                               v_u32_sel_geq_i32_b(n4, K, m5 - 1u,
                               v_u32_sel_geq_i32_b(n3, K, m4 - 1u,
                               v_u32_sel_geq_i32_b(n2, K, m3 - 1u,
                               v_u32_sel_geq_i32_b(n1, K, m2 - 1u, m1 - 1u)))))));
            const uint64 olo = lo;
            lo = v_u32_sel_eq_u32_b(olo, hi, olo, nlo);
            hi = v_u32_sel_eq_u32_b(olo, hi, hi, nhi);
        }
        const float64 thr_v = df2s_ord_to_f32(lo);

        // 3. Build candidate-vector bitmap in 256B bridge vector (dual sentinels lanes 31 & 63) + SW_L0CD
        const int nwords = (nv + 31) >> 5;
        int64 cgt = 0;
        uint64 bm_vec = 0u;
        for (int w = 0; w < nwords; ++w) {
            uint64 word = 0;
            const int lv0 = w << 5;
            int lv1 = lv0 + 32;
            if (lv1 > nv) lv1 = nv;
            for (int lv = lv0; lv < lv1; ++lv) {
                int5 lc = {(v_beg + lv) << 6, s, 0, 0, 0};
                int5 wc = {(v_beg + lv) << 6, 0, 0, 0, 0};
                const float64 x = v_f32_ld_tnsr_b(lc, logits) * v_f32_ld_tnsr_b(wc, w_sc);
                cgt = cgt + v_i32_sel_grt_f32_b(x, thr_v, 1, 0);
                const float64 vm = df2s_t16_max64(x);
                const uint64 bit = v_u32_sel_less_f32_b(vm, thr_v, 0u, 1u << (lv - lv0));
                word = word | bit;
            }
            const unsigned dst_lane = (w < 31) ? (unsigned)w : (unsigned)(w + 1);
            bm_vec = v_u32_sel_eq_u32_b(ulanes, (uint64)dst_lane, word, bm_vec);
        }
        const int64 n_gt_v = df2s_t16_sum64(cgt);
        cache_flush();
        int5 m0c = {31, p, s, 0, 0}, m1c = {63, p, s, 0, 0};
        const unsigned mag0 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, scratch), SW_L0CD)) ^ 0xA5A55A5Au;
        const unsigned mag1 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, scratch), SW_L0CD)) ^ 0x5A5AA5A5u;
        bm_vec = v_u32_sel_eq_u32_b(ulanes, (uint64)31u, (uint64)mag0, bm_vec);
        bm_vec = v_u32_sel_eq_u32_b(ulanes, (uint64)48u, as_uint64(thr_v), bm_vec);
        bm_vec = v_u32_sel_eq_u32_b(ulanes, (uint64)49u, as_uint64(n_gt_v), bm_vec);
        bm_vec = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mag1, bm_vec);
        int5 tc = {0, p, s, 0, 0};
        v_u32_st_tnsr(tc, scratch, bm_vec);
        #pragma loop_unroll(1)
        for (int spin = 0; spin < 4096; ++spin) {
            cache_invalidate(SW_D | SW_RST_D_PREF);
            const unsigned g0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, scratch), SW_L0CD);
            const unsigned g1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, scratch), SW_L0CD);
            if (g0 == mag0 && g1 == mag1) break;
        }

        for (int w = 0; w < nwords; ++w) {
            const int src_lane = (w < 31) ? w : (w + 1);
            int5 sc = {src_lane, p, s, 0, 0};
            df2s_bm[w] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc, scratch), SW_L0CD);
        }
        tc[0] = 48;
        const float thr = as_float((unsigned)s_i32_ld_g((__global__ int*)gen_addr(tc, scratch), SW_L0CD));
        tc[0] = 49;
        const int n_gt_total = s_i32_ld_g((__global__ int*)gen_addr(tc, scratch), SW_L0CD);
        const int eq_need = K - n_gt_total;

        int n_gt = 0, n_eq = 0;
        for (int w = 0; w < nwords && (n_gt < n_gt_total || n_eq < eq_need); ++w) {
            unsigned m = df2s_bm[w];
            if (m == 0u) continue;
            const int lv0 = w << 5;
            for (int b = 0; b < 32 && m != 0u; ++b, m >>= 1) {
                if ((m & 1u) == 0u) continue;
                const int base = (v_beg + lv0 + b) << 6;
                for (int j = 0; j < 64; ++j) {
                    int5 ec = {base + j, s, 0, 0, 0};
                    int5 wc = {base + j, 0, 0, 0, 0};
                    const float val = s_f32_ld_g((__global__ float*)gen_addr(ec, logits)) *
                                      s_f32_ld_g((__global__ float*)gen_addr(wc, w_sc));
                    if (val > thr) {
                        if (n_gt < K) {
                            int5 oc = {n_gt++, p, s, 0, 0};
                            s_f32_st_g((__global__ float*)gen_addr(oc, part_val), val * xs_s);
                            s_i32_st_g((__global__ int*)gen_addr(oc, part_idx), base + j);
                        }
                    } else if (val == thr && n_eq < eq_need) {
                        int5 oc = {K - 1 - n_eq, p, s, 0, 0};
                        s_f32_st_g((__global__ float*)gen_addr(oc, part_val), val * xs_s);
                        s_i32_st_g((__global__ int*)gen_addr(oc, part_idx), base + j);
                        ++n_eq;
                    }
                }
            }
        }
    }
    cache_flush();
}
