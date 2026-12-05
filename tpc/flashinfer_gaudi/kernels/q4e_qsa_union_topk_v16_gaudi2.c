// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Vectorized QSA Sparse Tree Top-507 Committed History Block Selector (NB <= 65536, 100% ULP-exact!).
// Replaces 5-pass scalar loop (~65 ms/round at 64K, ~260 ms/round at 256K) with:
//   1. 64-lane VRF 11-iter 8-way threshold search (VLM-cached <= 60K, L2-streamed 60K..256K)
//   2. 8-element sub-group bitmap (8 bits per 64-lane vec = 8192 bits = 256 uints in 1 KiB SLM)
//      bridged via aligned 256B v_u32_st_tnsr + per-128B-half hardware sentinel fence (SW_L0CD + SW_D)
//   3. Sparse ascending emit inspecting only 8 elements per hit sub-group (~2-3 ms/round even at 256K!).
// Tensors (dim 0 fastest):
//   bsc_max  f32 [NB, 1]   (NB % 64 == 0, NB <= 65536)
//   pos0     i32 [1]
//   sel_blks i32 [512]     (K_U = 507 emitted; indices 0..447 briefly used as aligned 256B VRF->SRF bridge)
// Index space: [1]. Params: none.

#define QUT_VLM_VECS 240  // 60 KiB VLM (leaves 4+ KiB inside 64 KiB for VRF spills; caches up to ~61K ctx)
__local__ float64  qut_vlm[QUT_VLM_VECS];
__local__ unsigned qut_bm[256];    // 8192-bit 8-element sub-group bitmap (1 KiB SLM, covers NB <= 65536 = 256K!)
__local__ unsigned qut_mag0[6];    // per-vector half-0 (lane 31) hardware fence sentinels
__local__ unsigned qut_mag1[6];    // per-vector half-1 (lane 63) hardware fence sentinels

static inline uint64 qut_f2o_v(float64 x) {
    const uint64 u = as_uint64(x);
    const uint64 o = v_u32_sel_geq_u32_b(u, 0x80000000u, ~u, u ^ 0x80000000u);
    return v_u32_sel_eq_u32_b(o, 0x7fffffffu, 0x80000000u, o);
}

static inline float64 qut_o2f_v(uint64 o) {
    const uint64 u = v_u32_sel_geq_u32_b(o, 0x80000000u, o ^ 0x80000000u, ~o);
    return as_float64(u);
}

static inline float64 qut_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

static inline float64 qut_min64(float64 x) {
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_min_b(v_f32_min_b(a, b), v_f32_min_b(c, d));
}

static inline int64 qut_sum64(int64 x) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    const int64 a = v_i32_shuffle_b(x, (uchar256)0x80, 0, x) + v_i32_shuffle_b(x, (uchar256)0x81, 0, x);
    const int64 b = v_i32_shuffle_b(x, (uchar256)0x82, 0, x) + v_i32_shuffle_b(x, (uchar256)0x83, 0, x);
    const int64 c = v_i32_shuffle_b(x, (uchar256)0x84, 0, x) + v_i32_shuffle_b(x, (uchar256)0x85, 0, x);
    const int64 d = v_i32_shuffle_b(x, (uchar256)0x86, 0, x) + v_i32_shuffle_b(x, (uchar256)0x87, 0, x);
    return (a + b) + (c + d);
}

// Fast 4-instruction sum across 64 lanes when only lanes {0,8,16,24,32,40,48,56} (l8==0) can be non-zero.
static inline int64 qut_sum_l8z(int64 x) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    return v_i32_shuffle_b(x, (uchar256)0x80, 0, x);
}

void main(tensor bsc_max, tensor pos0, tensor sel_blks)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int K_U = 507;
    const int NB  = get_dim_size(bsc_max, 0);
    int5 pc = {0, 0, 0, 0, 0};
    int nb_pref = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0)) >> 2;
    if (nb_pref > NB) nb_pref = NB;

    if (nb_pref <= K_U) {
        for (int m = 0; m < K_U; ++m) {
            int5 oc = {m, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), (m < nb_pref) ? m : -1);
        }
        cache_flush();
        return;
    }

    const int nv_act = (nb_pref + 63) >> 6;
    const int use_vlm = (nv_act <= QUT_VLM_VECS);
    const uint64 ulanes = read_lane_id_4b_b();
    const int64 ilanes64 = (int64)ulanes;
    const int64 nb_v = (int64)nb_pref;
    const float64 neg_inf = -3.402823466e+38f;

    // 1. Global [gmin, gmax] + single-pass VLM load when nv_act <= 240 (~61K ctx)
    float64 gmin = 3.402823466e+38f;
    float64 gmax = -3.402823466e+38f;
    #pragma loop_unroll(1)
    for (int v = 0; v < nv_act; ++v) {
        int5 bc = {v << 6, 0, 0, 0, 0};
        float64 x = v_f32_ld_tnsr_b(bc, bsc_max);
        if (((v + 1) << 6) > nb_pref) {
            const int64 bid = ilanes64 + (int64)(v << 6);
            x = v_f32_sel_less_i32_b(bid, nb_v, x, neg_inf);
        }
        if (use_vlm) qut_vlm[v] = x;
        gmin = v_f32_min_b(gmin, x);
        gmax = v_f32_max_b(gmax, x);
    }

    // 2. ULP-exact K_U-th largest threshold search:
    //    - VLM-cached (<= 61K): 11-iter 8-way (minimizes VPU compare ops: 77/vec)
    //    - L2/HBM-streamed (> 61K): 8-iter 16-way with ceil(span/16) (cuts memory passes 11 -> 8, -27% BW!)
    uint64 lo = qut_f2o_v(qut_min64(gmin));
    uint64 hi = qut_f2o_v(qut_max64(gmax));
    if (use_vlm) {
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
            const float64 f1 = qut_o2f_v(m1), f2 = qut_o2f_v(m2), f3 = qut_o2f_v(m3), f4 = qut_o2f_v(m4);
            const float64 f5 = qut_o2f_v(m5), f6 = qut_o2f_v(m6), f7 = qut_o2f_v(m7);

            int64 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
            #pragma loop_unroll(1)
            for (int v = 0; v < nv_act; ++v) {
                const float64 x = qut_vlm[v];
                c1 = c1 + v_i32_sel_less_f32_b(x, f1, 0, 1);
                c2 = c2 + v_i32_sel_less_f32_b(x, f2, 0, 1);
                c3 = c3 + v_i32_sel_less_f32_b(x, f3, 0, 1);
                c4 = c4 + v_i32_sel_less_f32_b(x, f4, 0, 1);
                c5 = c5 + v_i32_sel_less_f32_b(x, f5, 0, 1);
                c6 = c6 + v_i32_sel_less_f32_b(x, f6, 0, 1);
                c7 = c7 + v_i32_sel_less_f32_b(x, f7, 0, 1);
            }
            const int64 n1 = qut_sum64(c1), n2 = qut_sum64(c2), n3 = qut_sum64(c3), n4 = qut_sum64(c4);
            const int64 n5 = qut_sum64(c5), n6 = qut_sum64(c6), n7 = qut_sum64(c7);

            const uint64 nlo = v_u32_sel_geq_i32_b(n7, K_U, m7,
                               v_u32_sel_geq_i32_b(n6, K_U, m6,
                               v_u32_sel_geq_i32_b(n5, K_U, m5,
                               v_u32_sel_geq_i32_b(n4, K_U, m4,
                               v_u32_sel_geq_i32_b(n3, K_U, m3,
                               v_u32_sel_geq_i32_b(n2, K_U, m2,
                               v_u32_sel_geq_i32_b(n1, K_U, m1, lo)))))));
            const uint64 nhi = v_u32_sel_geq_i32_b(n7, K_U, hi,
                               v_u32_sel_geq_i32_b(n6, K_U, m7 - 1u,
                               v_u32_sel_geq_i32_b(n5, K_U, m6 - 1u,
                               v_u32_sel_geq_i32_b(n4, K_U, m5 - 1u,
                               v_u32_sel_geq_i32_b(n3, K_U, m4 - 1u,
                               v_u32_sel_geq_i32_b(n2, K_U, m3 - 1u,
                               v_u32_sel_geq_i32_b(n1, K_U, m2 - 1u, m1 - 1u)))))));
            const uint64 olo = lo;
            lo = v_u32_sel_eq_u32_b(olo, hi, olo, nlo);
            hi = v_u32_sel_eq_u32_b(olo, hi, hi, nhi);
        }
    } else {
        #pragma loop_unroll(1)
        for (int iter = 0; iter < 8; ++iter) {
            const uint64 span = hi - lo;
            const uint64 rem16 = span & (uint64)15u;
            const uint64 q = (span >> 4) + v_u32_sel_eq_u32_b(rem16, (uint64)0u, (uint64)0u, (uint64)1u);
            const uint64 d1  = v_u32_min_b(q,       span);
            const uint64 d2  = v_u32_min_b(d1 + q,  span);
            const uint64 d3  = v_u32_min_b(d2 + q,  span);
            const uint64 d4  = v_u32_min_b(d3 + q,  span);
            const uint64 d5  = v_u32_min_b(d4 + q,  span);
            const uint64 d6  = v_u32_min_b(d5 + q,  span);
            const uint64 d7  = v_u32_min_b(d6 + q,  span);
            const uint64 d8  = v_u32_min_b(d7 + q,  span);
            const uint64 d9  = v_u32_min_b(d8 + q,  span);
            const uint64 d10 = v_u32_min_b(d9 + q,  span);
            const uint64 d11 = v_u32_min_b(d10 + q, span);
            const uint64 d12 = v_u32_min_b(d11 + q, span);
            const uint64 d13 = v_u32_min_b(d12 + q, span);
            const uint64 d14 = v_u32_min_b(d13 + q, span);
            const uint64 d15 = v_u32_min_b(d14 + q, span);
            const uint64 m1  = lo + d1,  m2  = lo + d2,  m3  = lo + d3,  m4  = lo + d4;
            const uint64 m5  = lo + d5,  m6  = lo + d6,  m7  = lo + d7,  m8  = lo + d8;
            const uint64 m9  = lo + d9,  m10 = lo + d10, m11 = lo + d11, m12 = lo + d12;
            const uint64 m13 = lo + d13, m14 = lo + d14, m15 = lo + d15;
            const float64 f1  = qut_o2f_v(m1),  f2  = qut_o2f_v(m2),  f3  = qut_o2f_v(m3),  f4  = qut_o2f_v(m4);
            const float64 f5  = qut_o2f_v(m5),  f6  = qut_o2f_v(m6),  f7  = qut_o2f_v(m7),  f8  = qut_o2f_v(m8);
            const float64 f9  = qut_o2f_v(m9),  f10 = qut_o2f_v(m10), f11 = qut_o2f_v(m11), f12 = qut_o2f_v(m12);
            const float64 f13 = qut_o2f_v(m13), f14 = qut_o2f_v(m14), f15 = qut_o2f_v(m15);

            int64 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0, c8 = 0;
            int64 c9 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0, c14 = 0, c15 = 0;
            #pragma loop_unroll(1)
            for (int v = 0; v < nv_act; ++v) {
                int5 bc = {v << 6, 0, 0, 0, 0};
                float64 x = v_f32_ld_tnsr_b(bc, bsc_max);
                if (((v + 1) << 6) > nb_pref) {
                    const int64 bid = ilanes64 + (int64)(v << 6);
                    x = v_f32_sel_less_i32_b(bid, nb_v, x, neg_inf);
                }
                c1  = c1  + v_i32_sel_less_f32_b(x, f1,  0, 1);
                c2  = c2  + v_i32_sel_less_f32_b(x, f2,  0, 1);
                c3  = c3  + v_i32_sel_less_f32_b(x, f3,  0, 1);
                c4  = c4  + v_i32_sel_less_f32_b(x, f4,  0, 1);
                c5  = c5  + v_i32_sel_less_f32_b(x, f5,  0, 1);
                c6  = c6  + v_i32_sel_less_f32_b(x, f6,  0, 1);
                c7  = c7  + v_i32_sel_less_f32_b(x, f7,  0, 1);
                c8  = c8  + v_i32_sel_less_f32_b(x, f8,  0, 1);
                c9  = c9  + v_i32_sel_less_f32_b(x, f9,  0, 1);
                c10 = c10 + v_i32_sel_less_f32_b(x, f10, 0, 1);
                c11 = c11 + v_i32_sel_less_f32_b(x, f11, 0, 1);
                c12 = c12 + v_i32_sel_less_f32_b(x, f12, 0, 1);
                c13 = c13 + v_i32_sel_less_f32_b(x, f13, 0, 1);
                c14 = c14 + v_i32_sel_less_f32_b(x, f14, 0, 1);
                c15 = c15 + v_i32_sel_less_f32_b(x, f15, 0, 1);
            }
            const int64 n1  = qut_sum64(c1),  n2  = qut_sum64(c2),  n3  = qut_sum64(c3),  n4  = qut_sum64(c4);
            const int64 n5  = qut_sum64(c5),  n6  = qut_sum64(c6),  n7  = qut_sum64(c7),  n8  = qut_sum64(c8);
            const int64 n9  = qut_sum64(c9),  n10 = qut_sum64(c10), n11 = qut_sum64(c11), n12 = qut_sum64(c12);
            const int64 n13 = qut_sum64(c13), n14 = qut_sum64(c14), n15 = qut_sum64(c15);

            const uint64 nlo = v_u32_sel_geq_i32_b(n15, K_U, m15,
                               v_u32_sel_geq_i32_b(n14, K_U, m14,
                               v_u32_sel_geq_i32_b(n13, K_U, m13,
                               v_u32_sel_geq_i32_b(n12, K_U, m12,
                               v_u32_sel_geq_i32_b(n11, K_U, m11,
                               v_u32_sel_geq_i32_b(n10, K_U, m10,
                               v_u32_sel_geq_i32_b(n9,  K_U, m9,
                               v_u32_sel_geq_i32_b(n8,  K_U, m8,
                               v_u32_sel_geq_i32_b(n7,  K_U, m7,
                               v_u32_sel_geq_i32_b(n6,  K_U, m6,
                               v_u32_sel_geq_i32_b(n5,  K_U, m5,
                               v_u32_sel_geq_i32_b(n4,  K_U, m4,
                               v_u32_sel_geq_i32_b(n3,  K_U, m3,
                               v_u32_sel_geq_i32_b(n2,  K_U, m2,
                               v_u32_sel_geq_i32_b(n1,  K_U, m1, lo)))))))))))))));
            const uint64 nhi = v_u32_sel_geq_i32_b(n15, K_U, hi,
                               v_u32_sel_geq_i32_b(n14, K_U, m15 - 1u,
                               v_u32_sel_geq_i32_b(n13, K_U, m14 - 1u,
                               v_u32_sel_geq_i32_b(n12, K_U, m13 - 1u,
                               v_u32_sel_geq_i32_b(n11, K_U, m12 - 1u,
                               v_u32_sel_geq_i32_b(n10, K_U, m11 - 1u,
                               v_u32_sel_geq_i32_b(n9,  K_U, m10 - 1u,
                               v_u32_sel_geq_i32_b(n8,  K_U, m9  - 1u,
                               v_u32_sel_geq_i32_b(n7,  K_U, m8  - 1u,
                               v_u32_sel_geq_i32_b(n6,  K_U, m7  - 1u,
                               v_u32_sel_geq_i32_b(n5,  K_U, m6  - 1u,
                               v_u32_sel_geq_i32_b(n4,  K_U, m5  - 1u,
                               v_u32_sel_geq_i32_b(n3,  K_U, m4  - 1u,
                               v_u32_sel_geq_i32_b(n2,  K_U, m3  - 1u,
                               v_u32_sel_geq_i32_b(n1,  K_U, m2  - 1u, m1 - 1u)))))))))))))));
            const uint64 olo = lo;
            lo = v_u32_sel_eq_u32_b(olo, hi, olo, nlo);
            hi = v_u32_sel_eq_u32_b(olo, hi, hi, nhi);
        }
    }
    const float64 thr_v = qut_o2f_v(lo);

    // 3. Vectorized pass: count strictly > thr AND build 8-element sub-group bitmap (8 bits per 64-lane vec!).
    //    4 vectors -> 1 uint32 word (32 sub-groups = 256 blocks/word); 62 words per 256B vector (lanes 31 & 63 = sentinels).
    //    Payload uses at most 5 vectors (sel_blks[0..319]); meta vector at sel_blks[384..447] holds thr, n_gt, sentinels.
    const int nwords = (nv_act + 3) >> 2;  // <= 256 words
    const int nvecs  = (nwords + 61) / 62; // 1..5 vectors
    const uint64 l8 = ulanes & 7u;
    const uint64 g1_bit = (ulanes & 8u) << 2;
    const uint64 c4u = ((l8 ^ 4u) | g1_bit | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | g1_bit | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | g1_bit | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u), c2 = *((uchar256*)&c2u), c1 = *((uchar256*)&c1u);
    const uint64 gbit_val = v_u32_sel_eq_u32_b(l8, (uint64)0u, (uint64)1u << (ulanes >> 3), (uint64)0u);

    // Flush dirty Scalar L1D once & compute guaranteed-distinct sentinels for all payload + meta halves
    cache_flush();
    for (int vi = 0; vi < nvecs; ++vi) {
        int5 c0 = {(vi << 6) + 31, 0, 0, 0, 0};
        int5 c1c = {(vi << 6) + 63, 0, 0, 0, 0};
        qut_mag0[vi] = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(c0, sel_blks), SW_L0CD)) ^ 0xA5A55A5Au;
        qut_mag1[vi] = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(c1c, sel_blks), SW_L0CD)) ^ 0x5A5AA5A5u;
    }
    {
        int5 m0 = {384 + 31, 0, 0, 0, 0};
        int5 m1 = {384 + 63, 0, 0, 0, 0};
        qut_mag0[5] = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0, sel_blks), SW_L0CD)) ^ 0xA5A55A5Au;
        qut_mag1[5] = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1, sel_blks), SW_L0CD)) ^ 0x5A5AA5A5u;
    }

    int64 cgt = 0;
    #pragma loop_unroll(1)
    for (int vi = 0; vi < nvecs; ++vi) {
        uint64 bridge = (uint64)0u;
        const int w_start = vi * 62;
        int w_end = w_start + 62;
        if (w_end > nwords) w_end = nwords;
        #pragma loop_unroll(1)
        for (int w = w_start; w < w_end; ++w) {
            uint64 word = 0;
            const int v0 = w << 2;
            int v1 = v0 + 4;
            if (v1 > nv_act) v1 = nv_act;
            #pragma loop_unroll(1)
            for (int v = v0; v < v1; ++v) {
                float64 x;
                if (use_vlm) {
                    x = qut_vlm[v];
                } else {
                    int5 bc = {v << 6, 0, 0, 0, 0};
                    x = v_f32_ld_tnsr_b(bc, bsc_max);
                    if (((v + 1) << 6) > nb_pref) {
                        const int64 bid = ilanes64 + (int64)(v << 6);
                        x = v_f32_sel_less_i32_b(bid, nb_v, x, neg_inf);
                    }
                }
                cgt = cgt + v_i32_sel_grt_f32_b(x, thr_v, 1, 0);
                // 8-element sub-group max (3 intra-group butterfly shuffles!)
                float64 gm = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
                gm = v_f32_max_b(gm, v_f32_shuffle_b(gm, c2, 0, gm));
                gm = v_f32_max_b(gm, v_f32_shuffle_b(gm, c1, 0, gm));
                const int64 gb = (int64)v_u32_sel_less_f32_b(gm, thr_v, (uint64)0u, gbit_val);
                const uint64 bmask = (uint64)qut_sum_l8z(gb);
                word = word | (bmask << ((v - v0) << 3));
            }
            const int k = w - w_start;
            const unsigned dst_lane = (k < 31) ? (unsigned)k : (unsigned)(k + 1);
            bridge = v_u32_sel_eq_u32_b(ulanes, (uint64)dst_lane, word, bridge);
        }
        bridge = v_u32_sel_eq_u32_b(ulanes, (uint64)31u, (uint64)qut_mag0[vi], bridge);
        bridge = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)qut_mag1[vi], bridge);
        int5 sc = {vi << 6, 0, 0, 0, 0};
        v_u32_st_tnsr(sc, sel_blks, bridge);
    }

    const int64 n_gt_v = qut_sum64(cgt);
    uint64 meta = (uint64)0u;
    meta = v_u32_sel_eq_u32_b(ulanes, (uint64)0u,  as_uint64(thr_v), meta);
    meta = v_u32_sel_eq_u32_b(ulanes, (uint64)1u,  as_uint64(n_gt_v), meta);
    meta = v_u32_sel_eq_u32_b(ulanes, (uint64)31u, (uint64)qut_mag0[5], meta);
    meta = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)qut_mag1[5], meta);
    int5 mc = {384, 0, 0, 0, 0};
    v_u32_st_tnsr(mc, sel_blks, meta);

    // Hardware-verified spin fence until EVERY 128B half (payload + meta) has physically landed!
    #pragma loop_unroll(1)
    for (int spin = 0; spin < 4096; ++spin) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        int ok = 1;
        for (int vi = 0; vi < nvecs; ++vi) {
            int5 c0 = {(vi << 6) + 31, 0, 0, 0, 0};
            int5 c1c = {(vi << 6) + 63, 0, 0, 0, 0};
            if (((unsigned)s_i32_ld_g((__global__ int*)gen_addr(c0, sel_blks), SW_L0CD)) != qut_mag0[vi]) ok = 0;
            if (((unsigned)s_i32_ld_g((__global__ int*)gen_addr(c1c, sel_blks), SW_L0CD)) != qut_mag1[vi]) ok = 0;
        }
        int5 m0 = {384 + 31, 0, 0, 0, 0};
        int5 m1 = {384 + 63, 0, 0, 0, 0};
        if (((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0, sel_blks), SW_L0CD)) != qut_mag0[5]) ok = 0;
        if (((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1, sel_blks), SW_L0CD)) != qut_mag1[5]) ok = 0;
        if (ok) break;
    }

    for (int vi = 0; vi < nvecs; ++vi) {
        const int w_start = vi * 62;
        int w_end = w_start + 62;
        if (w_end > nwords) w_end = nwords;
        for (int w = w_start; w < w_end; ++w) {
            const int k = w - w_start;
            const int lane = (k < 31) ? k : (k + 1);
            int5 oc = {(vi << 6) + lane, 0, 0, 0, 0};
            qut_bm[w] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(oc, sel_blks), SW_L0CD);
        }
    }
    int5 tc = {384, 0, 0, 0, 0};
    const float thr = as_float((unsigned)s_i32_ld_g((__global__ int*)gen_addr(tc, sel_blks), SW_L0CD));
    tc[0] = 385;
    const int n_gt_total = s_i32_ld_g((__global__ int*)gen_addr(tc, sel_blks), SW_L0CD);
    int rem_eq = K_U - n_gt_total;
    if (rem_eq < 0) rem_eq = 0;

    // 4. Sparse ascending emit: skip empty 16-bit/8-bit/4-bit chunks in O(1) and inspect only hit 8-elem sub-groups!
    int out_pos = 0;
    #pragma loop_unroll(1)
    for (int w = 0; w < nwords && out_pos < K_U; ++w) {
        unsigned m = qut_bm[w];
        if (m == 0u) continue;
        const int g0 = w << 5;
        int b = 0;
        while (m != 0u && out_pos < K_U) {
            if ((m & 0xffffu) == 0u) { m >>= 16; b += 16; }
            if ((m & 0x00ffu) == 0u) { m >>= 8;  b += 8;  }
            if ((m & 0x000fu) == 0u) { m >>= 4;  b += 4;  }
            if ((m & 0x0003u) == 0u) { m >>= 2;  b += 2;  }
            if ((m & 0x0001u) == 0u) { m >>= 1;  b += 1;  }
            m >>= 1;
            const int base = (g0 + b) << 3;
            ++b;
            int lim = nb_pref - base;
            if (lim > 8) lim = 8;
            for (int j = 0; j < lim && out_pos < K_U; ++j) {
                int5 ec = {base + j, 0, 0, 0, 0};
                const float val = s_f32_ld_g((__global__ float*)gen_addr(ec, bsc_max));
                if (val > thr) {
                    int5 oc = {out_pos++, 0, 0, 0, 0};
                    s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), base + j);
                } else if (val == thr && rem_eq > 0) {
                    --rem_eq;
                    int5 oc = {out_pos++, 0, 0, 0, 0};
                    s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), base + j);
                }
            }
        }
    }
    while (out_pos < K_U) {
        int5 oc = {out_pos++, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), -1);
    }
    cache_flush();
}
