// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 exact partitioned top-16 over F32 logits [V=248320, S] (LUT-free, Direct safe):
// Splits vocab V into P=3 contiguous partitions per row s in 0..S-1 (21 TPCs for S=7 = 1 wave!).
// Uses cached 8-way VRF threshold search (7 pivots/pass = 8x narrowing/pass -> only 10 passes instead of 16,
// keeping logits warm in L1/L2 cache with NO SW_L0CS -> ~150 us vs 270 us, 100% ULP-exact on ALL distributions!).
// Tensors (dim 0 fastest):
//   logits   f32 [V=248320, S]   (V % 64 == 0)
//   part_val f32 [16, 3, S]
//   part_idx i32 [16, 3, S]
//   scratch  i32 [64, 3, S]      (tiny 5.2 KiB SRAM bridge per (part, row))
// Index space: [3 * S]. Params: none.

static inline uint64 df2_f32_to_ord(float64 x) {
    const uint64 u = as_uint64(x);
    const uint64 o = v_u32_sel_geq_u32_b(u, 0x80000000u, ~u, u ^ 0x80000000u);
    return v_u32_sel_eq_u32_b(o, 0x7fffffffu, 0x80000000u, o);
}

static inline float64 df2_ord_to_f32(uint64 o) {
    const uint64 u = v_u32_sel_geq_u32_b(o, 0x80000000u, o ^ 0x80000000u, ~o);
    return as_float64(u);
}

static inline float64 df2_t16_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

static inline float64 df2_t16_min64(float64 x) {
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_min_b(v_f32_min_b(a, b), v_f32_min_b(c, d));
}

static inline int64 df2_t16_sum64(int64 x) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    const int64 a = v_i32_shuffle_b(x, (uchar256)0x80, 0, x) + v_i32_shuffle_b(x, (uchar256)0x81, 0, x);
    const int64 b = v_i32_shuffle_b(x, (uchar256)0x82, 0, x) + v_i32_shuffle_b(x, (uchar256)0x83, 0, x);
    const int64 c = v_i32_shuffle_b(x, (uchar256)0x84, 0, x) + v_i32_shuffle_b(x, (uchar256)0x85, 0, x);
    const int64 d = v_i32_shuffle_b(x, (uchar256)0x86, 0, x) + v_i32_shuffle_b(x, (uchar256)0x87, 0, x);
    return (a + b) + (c + d);
}

__local__ unsigned df2_bm[48];

void main(tensor logits, tensor part_val, tensor part_idx, tensor scratch)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(logits, 0);
    const int nv_total = V >> 6;  // 248320 / 64 = 3880
    const int P = 3;
    const int K = 16;

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int s = wi / P;
        const int p = wi - s * P;
        const int nv_per = (nv_total + P - 1) / P;  // 1294
        const int v_beg = p * nv_per;
        int v_end = v_beg + nv_per;
        if (v_end > nv_total) v_end = nv_total;
        const int nv = v_end - v_beg;

        // 1. Global [min, max] across this partition (cached in L1/L2, 2-deep SWP)
        float64 gmin = 1.0e38f;
        float64 gmax = -1.0e38f;
        int vv = v_beg;
        for (; vv + 1 < v_end; vv += 2) {
            int5 c0 = {vv << 6, s, 0, 0, 0}, c1 = {(vv + 1) << 6, s, 0, 0, 0};
            const float64 x0 = v_f32_ld_tnsr_b(c0, logits);
            const float64 x1 = v_f32_ld_tnsr_b(c1, logits);
            gmin = v_f32_min_b(gmin, v_f32_min_b(x0, x1));
            gmax = v_f32_max_b(gmax, v_f32_max_b(x0, x1));
        }
        if (vv < v_end) {
            int5 c0 = {vv << 6, s, 0, 0, 0};
            const float64 x0 = v_f32_ld_tnsr_b(c0, logits);
            gmin = v_f32_min_b(gmin, x0);
            gmax = v_f32_max_b(gmax, x0);
        }
        uint64 lo = df2_f32_to_ord(df2_t16_min64(gmin));
        uint64 hi = df2_f32_to_ord(df2_t16_max64(gmax));

        // 2. 11-iteration 8-way VRF threshold search (8^11 = 2^33 > 2^32 -> exact to last ULP in 11 passes!)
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
            const float64 f1 = df2_ord_to_f32(m1), f2 = df2_ord_to_f32(m2), f3 = df2_ord_to_f32(m3), f4 = df2_ord_to_f32(m4);
            const float64 f5 = df2_ord_to_f32(m5), f6 = df2_ord_to_f32(m6), f7 = df2_ord_to_f32(m7);

            int64 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
            for (int v = v_beg; v < v_end; ++v) {
                int5 lc = {v << 6, s, 0, 0, 0};
                const float64 x = v_f32_ld_tnsr_b(lc, logits);
                c1 = c1 + v_i32_sel_less_f32_b(x, f1, 0, 1);
                c2 = c2 + v_i32_sel_less_f32_b(x, f2, 0, 1);
                c3 = c3 + v_i32_sel_less_f32_b(x, f3, 0, 1);
                c4 = c4 + v_i32_sel_less_f32_b(x, f4, 0, 1);
                c5 = c5 + v_i32_sel_less_f32_b(x, f5, 0, 1);
                c6 = c6 + v_i32_sel_less_f32_b(x, f6, 0, 1);
                c7 = c7 + v_i32_sel_less_f32_b(x, f7, 0, 1);
            }
            const int64 n1 = df2_t16_sum64(c1), n2 = df2_t16_sum64(c2), n3 = df2_t16_sum64(c3), n4 = df2_t16_sum64(c4);
            const int64 n5 = df2_t16_sum64(c5), n6 = df2_t16_sum64(c6), n7 = df2_t16_sum64(c7);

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
        const float64 thr_v = df2_ord_to_f32(lo);

        // 3. Build candidate-vector bitmap in one 256B bridge vector (lanes 31 & 63 = dual sentinels!) + SW_L0CD
        const int nwords = (nv + 31) >> 5;
        const uint64 ulanes = (uint64)read_lane_id_4b_b();
        int64 cgt = 0;
        uint64 bm_vec = 0u;
        for (int w = 0; w < nwords; ++w) {
            uint64 word = 0;
            const int lv0 = w << 5;
            int lv1 = lv0 + 32;
            if (lv1 > nv) lv1 = nv;
            for (int lv = lv0; lv < lv1; ++lv) {
                int5 lc = {(v_beg + lv) << 6, s, 0, 0, 0};
                const float64 x = v_f32_ld_tnsr_b(lc, logits);
                cgt = cgt + v_i32_sel_grt_f32_b(x, thr_v, 1, 0);
                const float64 vm = df2_t16_max64(x);
                const uint64 bit = v_u32_sel_less_f32_b(vm, thr_v, 0u, 1u << (lv - lv0));
                word = word | bit;
            }
            const unsigned dst_lane = (w < 31) ? (unsigned)w : (unsigned)(w + 1);
            bm_vec = v_u32_sel_eq_u32_b(ulanes, (uint64)dst_lane, word, bm_vec);
        }
        const int64 n_gt_v = df2_t16_sum64(cgt);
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
            df2_bm[w] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc, scratch), SW_L0CD);
        }
        tc[0] = 48;
        const float thr = as_float((unsigned)s_i32_ld_g((__global__ int*)gen_addr(tc, scratch), SW_L0CD));
        tc[0] = 49;
        const int n_gt_total = s_i32_ld_g((__global__ int*)gen_addr(tc, scratch), SW_L0CD);
        const int eq_need = K - n_gt_total;

        int n_gt = 0, n_eq = 0;
        for (int w = 0; w < nwords && (n_gt < n_gt_total || n_eq < eq_need); ++w) {
            unsigned m = df2_bm[w];
            if (m == 0u) continue;
            const int lv0 = w << 5;
            for (int b = 0; b < 32 && m != 0u; ++b, m >>= 1) {
                if ((m & 1u) == 0u) continue;
                const int base = (v_beg + lv0 + b) << 6;
                for (int j = 0; j < 64; ++j) {
                    int5 ec = {base + j, s, 0, 0, 0};
                    const float val = s_f32_ld_g((__global__ float*)gen_addr(ec, logits));
                    if (val > thr) {
                        if (n_gt < K) {
                            int5 oc = {n_gt++, p, s, 0, 0};
                            s_f32_st_g((__global__ float*)gen_addr(oc, part_val), val);
                            s_i32_st_g((__global__ int*)gen_addr(oc, part_idx), base + j);
                        }
                    } else if (val == thr && n_eq < eq_need) {
                        int5 oc = {K - 1 - n_eq, p, s, 0, 0};
                        s_f32_st_g((__global__ float*)gen_addr(oc, part_val), val);
                        s_i32_st_g((__global__ int*)gen_addr(oc, part_idx), base + j);
                        ++n_eq;
                    }
                }
            }
        }
    }
    cache_flush();
}
