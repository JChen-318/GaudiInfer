// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp QSA per-query exact Top-512 threshold finder (O(T * NB), zero mask writes, 256B-aligned race-free output!).
// Tensors (dim 0 fastest):
//   bsc  f32 [NB, T]    (NB % 64 == 0, NB <= 16384)
//   pos0 i32 [1]
//   thr  f32 [64, T]    (lane-broadcast 512th largest score per row; 256B-aligned -> ZERO L0D RMW races!)
// Index space: [T]. Params: row_off (i32).

static inline uint64 qrt_f32_to_ord(float64 x) {
    const uint64 u = as_uint64(x);
    const uint64 o = v_u32_sel_geq_u32_b(u, 0x80000000u, ~u, u ^ 0x80000000u);
    return v_u32_sel_eq_u32_b(o, 0x7fffffffu, 0x80000000u, o);
}

static inline float64 qrt_ord_to_f32(uint64 o) {
    const uint64 u = v_u32_sel_geq_u32_b(o, 0x80000000u, o ^ 0x80000000u, ~o);
    return as_float64(u);
}

static inline float64 qrt_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 qrt_min64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline int64 qrt_sum64(int64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    x = x + v_i32_shuffle_b(x, c4, 0, x);
    x = x + v_i32_shuffle_b(x, c2, 0, x);
    x = x + v_i32_shuffle_b(x, c1, 0, x);
    return x;
}

#define QRT_MAX_VECS 256  // covers NB up to 16384 (context up to 65536!)
__local__ float64 qrt_bsc[QRT_MAX_VECS];

void main(tensor bsc, tensor pos0, tensor thr, int row_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NB = get_dim_size(bsc, 0);
    const int NV = NB >> 6;
    const int K  = 512;

    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 ilanes64 = (int64)read_lane_id_4b_b();
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u), c2 = *((uchar256*)&c2u), c1 = *((uchar256*)&c1u);
    const float64 neg_inf = -3.402823466e+38f;

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        const int L  = p0 + row_off + t + 1;
        const int nb = L >> 2;
        if (nb <= K) {
            int5 tc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(tc, thr, neg_inf);
            continue;
        }
        const int nv_act = (nb + 63) >> 6;
        const int nv_use = (nv_act < NV) ? nv_act : NV;
        const int64 nb_v = (int64)nb;

        float64 gmin = 3.402823466e+38f;
        float64 gmax = -3.402823466e+38f;
        #pragma loop_unroll(1)
        for (int v = 0; v < nv_use; ++v) {
            int5 bc = {v << 6, t, 0, 0, 0};
            float64 x = v_f32_ld_tnsr_b(bc, bsc, SW_L0CS);
            if (((v + 1) << 6) > nb) {
                const int64 bid = ilanes64 + (int64)(v << 6);
                x = v_f32_sel_less_i32_b(bid, nb_v, x, neg_inf);
            }
            qrt_bsc[v] = x;
            gmin = v_f32_min_b(gmin, x);
            gmax = v_f32_max_b(gmax, x);
        }

        uint64 lo = qrt_f32_to_ord(qrt_min64(gmin, c4, c2, c1));
        uint64 hi = qrt_f32_to_ord(qrt_max64(gmax, c4, c2, c1));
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
            const float64 f1 = qrt_ord_to_f32(m1), f2 = qrt_ord_to_f32(m2), f3 = qrt_ord_to_f32(m3), f4 = qrt_ord_to_f32(m4);
            const float64 f5 = qrt_ord_to_f32(m5), f6 = qrt_ord_to_f32(m6), f7 = qrt_ord_to_f32(m7);

            int64 s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            #pragma loop_unroll(1)
            for (int v = 0; v < nv_use; ++v) {
                const float64 x = qrt_bsc[v];
                s1 = s1 + v_i32_sel_less_f32_b(x, f1, 0, 1);
                s2 = s2 + v_i32_sel_less_f32_b(x, f2, 0, 1);
                s3 = s3 + v_i32_sel_less_f32_b(x, f3, 0, 1);
                s4 = s4 + v_i32_sel_less_f32_b(x, f4, 0, 1);
                s5 = s5 + v_i32_sel_less_f32_b(x, f5, 0, 1);
                s6 = s6 + v_i32_sel_less_f32_b(x, f6, 0, 1);
                s7 = s7 + v_i32_sel_less_f32_b(x, f7, 0, 1);
            }
            const int64 n1 = qrt_sum64(s1, c4, c2, c1), n2 = qrt_sum64(s2, c4, c2, c1);
            const int64 n3 = qrt_sum64(s3, c4, c2, c1), n4 = qrt_sum64(s4, c4, c2, c1);
            const int64 n5 = qrt_sum64(s5, c4, c2, c1), n6 = qrt_sum64(s6, c4, c2, c1);
            const int64 n7 = qrt_sum64(s7, c4, c2, c1);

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
        int5 tc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(tc, thr, qrt_ord_to_f32(lo));
    }
}
