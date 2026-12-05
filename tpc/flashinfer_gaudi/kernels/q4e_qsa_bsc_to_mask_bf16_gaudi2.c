// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp QSA Fused Top-512 + Sparse Causal Mask Builder (LUT-free, 100% vectorized, ZERO o.topk, ZERO scalar loops!):
// Takes indexer block scores `bsc f32 [NB, T]` + `pos0 i32 [1]` and directly writes additive attention mask `mask bf16 [Sb, T]`:
//   - Replaces BOTH Synapse `o.topk(512)` (7.1 ms/12L) AND scalar `q4e_qsa_mask_bf16` (30.6 ms/12L) -> ~1.5 ms/12L (-36 ms!!)!
//   - Supports NB up to 16384 (256 float64 vectors in VLM = 64 KiB; for NB=1024 only 16 vectors = 4 KiB!)
//   - Params: row_off (i32: query row offset relative to pos0, e.g. 0 or 2048 for Q_hi split!)
// Tensors (dim 0 fastest):
//   bsc  f32  [NB, T]   (NB % 64 == 0, NB <= 16384)
//   pos0 i32  [1]
//   mask bf16 [Sb, T]   (Sb % 256 == 0, Sb == 4 * NB or Sb <= 4 * NB)
// Index space: [T] (split across 24 TPCs). Params: row_off (i32).

static inline uint64 qbm_f32_to_ord(float64 x) {
    const uint64 u = as_uint64(x);
    const uint64 o = v_u32_sel_geq_u32_b(u, 0x80000000u, ~u, u ^ 0x80000000u);
    return v_u32_sel_eq_u32_b(o, 0x7fffffffu, 0x80000000u, o);
}

static inline float64 qbm_ord_to_f32(uint64 o) {
    const uint64 u = v_u32_sel_geq_u32_b(o, 0x80000000u, o ^ 0x80000000u, ~o);
    return as_float64(u);
}

static inline float64 qbm_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

static inline float64 qbm_min64(float64 x) {
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_min_b(v_f32_min_b(a, b), v_f32_min_b(c, d));
}

static inline int64 qbm_sum64(int64 x) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    const int64 a = v_i32_shuffle_b(x, (uchar256)0x80, 0, x) + v_i32_shuffle_b(x, (uchar256)0x81, 0, x);
    const int64 b = v_i32_shuffle_b(x, (uchar256)0x82, 0, x) + v_i32_shuffle_b(x, (uchar256)0x83, 0, x);
    const int64 c = v_i32_shuffle_b(x, (uchar256)0x84, 0, x) + v_i32_shuffle_b(x, (uchar256)0x85, 0, x);
    const int64 d = v_i32_shuffle_b(x, (uchar256)0x86, 0, x) + v_i32_shuffle_b(x, (uchar256)0x87, 0, x);
    return (a + b) + (c + d);
}

#define QBM_MAX_VECS 256  // covers NB up to 16384 (Sb up to 65536!) = 64 KiB VLM
__local__ float64 qbm_bsc[QBM_MAX_VECS];

void main(tensor bsc, tensor pos0, tensor mask, int row_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NB = get_dim_size(bsc, 0);
    const int S  = get_dim_size(mask, 0);
    const int NV = NB >> 6;  // 16 for NB=1024
    const int K  = 512;

    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));

    const bfloat128 zero = (bfloat128)0;
    const bfloat128 neg  = (bfloat128)(bf16)(-1.0e30f);
    const uint64 neg32   = *((uint64*)&neg);  // 2x bf16(-1e30) per uint32 lane!
    const ushort128 lanes128 = read_lane_id_2b_b();
    const int64 ilanes64 = (int64)read_lane_id_4b_b();

    // Shuffle masks for 2x uint32 duplication within every 8-lane group:
    //   NOTE: Gaudi2 shuffle.u32 uses bit 5 (0x20) to select Group 0 vs Group 1 inside each Dual Group!
    //   sh_lo: lane l -> (l >> 1)       = {0,0,1,1,2,2,3,3}
    //   sh_hi: lane l -> (l >> 1) + 4   = {4,4,5,5,6,6,7,7}
    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7u;
    const uint64 g1_bit = (lanes & 8u) << 2;
    const uint64 sh_lo_u = ((l8 >> 1) | g1_bit | 0x80u) * 0x01010101u;
    const uint64 sh_hi_u = (((l8 >> 1) + 4u) | g1_bit | 0x80u) * 0x01010101u;
    const uchar256 sh_lo = *((uchar256*)&sh_lo_u);
    const uchar256 sh_hi = *((uchar256*)&sh_hi_u);

    const int wr_lo_02 = SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP2;
    const int wr_lo_13 = SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP3;
    const int wr_hi_02 = SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP2;
    const int wr_hi_13 = SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP3;

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        const int L  = p0 + row_off + t + 1;
        const int nb = L >> 2;

        // Fast pure-causal path when nb <= 512 (zero bsc reads!)
        if (nb <= K) {
            const int lim = L < S ? (L > 0 ? L : 0) : S;
            const int full = lim & ~127;
            for (int s = 0; s < full; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, zero);
            }
            int s_next = full;
            const int rest = lim - full;
            if (rest > 0) {
                int5 mc = {full, t, 0, 0, 0};
                const bfloat128 mv = v_bf16_sel_less_u16_b(lanes128, (unsigned short)rest, zero, neg);
                v_bf16_st_tnsr(mc, mask, mv);
                s_next += 128;
            }
            for (int s = s_next; s < S; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, neg);
            }
            continue;
        }

        // Active block count is nb (<= NB); only NV_act = ceil(nb / 64) vectors can be valid!
        const int nv_act = (nb + 63) >> 6;
        const int nv_use = (nv_act < NV) ? nv_act : NV;
        const int64 nb_v = (int64)nb;
        const float64 neg_inf = -3.402823466e+38f;

        // 1. Load active bsc vectors ONCE into VLM and compute exact [gmin, gmax]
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
            qbm_bsc[v] = x;
            gmin = v_f32_min_b(gmin, x);
            gmax = v_f32_max_b(gmax, x);
        }

        // 2. 11-iteration 8-way VRF threshold search over VLM vectors (8^11 > 2^32 -> ULP-exact 512th largest!)
        uint64 lo = qbm_f32_to_ord(qbm_min64(gmin));
        uint64 hi = qbm_f32_to_ord(qbm_max64(gmax));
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
            const float64 f1 = qbm_ord_to_f32(m1), f2 = qbm_ord_to_f32(m2), f3 = qbm_ord_to_f32(m3), f4 = qbm_ord_to_f32(m4);
            const float64 f5 = qbm_ord_to_f32(m5), f6 = qbm_ord_to_f32(m6), f7 = qbm_ord_to_f32(m7);

            int64 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
            #pragma loop_unroll(1)
            for (int v = 0; v < nv_use; ++v) {
                const float64 x = qbm_bsc[v];
                c1 = c1 + v_i32_sel_less_f32_b(x, f1, 0, 1);
                c2 = c2 + v_i32_sel_less_f32_b(x, f2, 0, 1);
                c3 = c3 + v_i32_sel_less_f32_b(x, f3, 0, 1);
                c4 = c4 + v_i32_sel_less_f32_b(x, f4, 0, 1);
                c5 = c5 + v_i32_sel_less_f32_b(x, f5, 0, 1);
                c6 = c6 + v_i32_sel_less_f32_b(x, f6, 0, 1);
                c7 = c7 + v_i32_sel_less_f32_b(x, f7, 0, 1);
            }
            const int64 n1 = qbm_sum64(c1), n2 = qbm_sum64(c2), n3 = qbm_sum64(c3), n4 = qbm_sum64(c4);
            const int64 n5 = qbm_sum64(c5), n6 = qbm_sum64(c6), n7 = qbm_sum64(c7);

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
        const float64 thr_v = qbm_ord_to_f32(lo);

        // Compute Kogge-Stone masks AFTER the binary search loop so they don't spill across 11 iters!
        const uint64 sm1_u = (v_u32_sel_geq_u32_b(l8, 1u, l8 - 1u, 0u) | g1_bit | 0x80u) * 0x01010101u;
        const uint64 sm2_u = (v_u32_sel_geq_u32_b(l8, 2u, l8 - 2u, 0u) | g1_bit | 0x80u) * 0x01010101u;
        const uint64 sm4_u = (v_u32_sel_geq_u32_b(l8, 4u, l8 - 4u, 0u) | g1_bit | 0x80u) * 0x01010101u;
        const uchar256 sm1 = *((uchar256*)&sm1_u);
        const uchar256 sm2 = *((uchar256*)&sm2_u);
        const uchar256 sm4 = *((uchar256*)&sm4_u);
        const uint64 is_g1 = lanes & 8u;

        // Count strictly greater elements so ties at x == thr_v keep exactly rem_eq = K - n_gt lowest block IDs!
        int64 c_gt = 0;
        #pragma loop_unroll(1)
        for (int v = 0; v < nv_use; ++v) {
            c_gt = c_gt + v_i32_sel_grt_f32_b(qbm_bsc[v], thr_v, 1, 0);
        }
        const int64 rem_eq = (int64)K - qbm_sum64(c_gt);
        int64 eq_seen = 0;

        // 3. Vectorized 4x block->token expansion directly to mask [S, T] (100% 256B-aligned coalesced stores!)
        const int tail_beg = nb << 2;
        const int tail_end = L;
        const int s_lim = S >> 8;  // chunks of 256 tokens (= 64 blocks = 1 VLM vector!)
        const int v_lim = (nv_use < s_lim) ? nv_use : s_lim;

        #pragma loop_unroll(1)
        for (int v = 0; v < v_lim; ++v) {
            const float64 x = qbm_bsc[v];
            // Inclusive 64-lane prefix sum of (x == thr_v) for exact low-index tie-breaking
            int64 eq_p = v_i32_sel_eq_f32_b(x, thr_v, 1, 0);
            eq_p = v_i32_sel_geq_u32_b(l8, 1u, eq_p + v_i32_shuffle_b(eq_p, sm1, 0, eq_p), eq_p);
            eq_p = v_i32_sel_geq_u32_b(l8, 2u, eq_p + v_i32_shuffle_b(eq_p, sm2, 0, eq_p), eq_p);
            eq_p = v_i32_sel_geq_u32_b(l8, 4u, eq_p + v_i32_shuffle_b(eq_p, sm4, 0, eq_p), eq_p);
            eq_p = v_i32_sel_eq_u32_b(is_g1, 0u, eq_p, eq_p + v_i32_shuffle_b(eq_p, (uchar256)0x87, 0, eq_p));
            const int64 dg_t = v_i32_shuffle_b(eq_p, (uchar256)0xa7, 0, eq_p);
            const int64 s0d = v_i32_mov_dual_group_all_b(dg_t, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            const int64 s1d = v_i32_mov_dual_group_all_b(dg_t, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            const int64 s2d = v_i32_mov_dual_group_all_b(dg_t, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            eq_p = v_i32_sel_geq_u32_b(lanes, 16u, eq_p + s0d, eq_p);
            eq_p = v_i32_sel_geq_u32_b(lanes, 32u, eq_p + s1d, eq_p);
            eq_p = v_i32_sel_geq_u32_b(lanes, 48u, eq_p + s2d, eq_p);
            const int64 eq_tot = v_i32_mov_dual_group_all_b(v_i32_shuffle_b(eq_p, (uchar256)0xa7, 0, eq_p),
                                                           0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
            const uint64 w_eq = v_u32_sel_leq_i32_b(eq_seen + eq_p, rem_eq, (uint64)0u, neg32);
            const uint64 w_ge = v_u32_sel_eq_f32_b(x, thr_v, w_eq, neg32);
            const uint64 w    = v_u32_sel_grt_f32_b(x, thr_v, (uint64)0u, w_ge);
            eq_seen = eq_seen + eq_tot;
            const uint64 a = v_u32_shuffle_b(w, sh_lo, 0, w);
            const uint64 b = v_u32_shuffle_b(w, sh_hi, 0, w);
            const uint64 a_sw = v_u32_mov_group_b(a, 0xffffffff, 63, a);
            const uint64 b_sw = v_u32_mov_group_b(b, 0xffffffff, 63, b);

            uint64 lo_u = v_u32_mov_dual_group_all_b(a,    0xffffffff, 0, 0, 1, 1, wr_lo_02, (uint64)0u);
            lo_u        = v_u32_mov_dual_group_all_b(a_sw, 0xffffffff, 0, 0, 1, 1, wr_lo_13, lo_u);
            lo_u        = v_u32_mov_dual_group_all_b(b_sw, 0xffffffff, 0, 0, 1, 1, wr_hi_02, lo_u);
            lo_u        = v_u32_mov_dual_group_all_b(b,    0xffffffff, 0, 0, 1, 1, wr_hi_13, lo_u);

            uint64 hi_u = v_u32_mov_dual_group_all_b(a,    0xffffffff, 2, 2, 3, 3, wr_lo_02, (uint64)0u);
            hi_u        = v_u32_mov_dual_group_all_b(a_sw, 0xffffffff, 2, 2, 3, 3, wr_lo_13, hi_u);
            hi_u        = v_u32_mov_dual_group_all_b(b_sw, 0xffffffff, 2, 2, 3, 3, wr_hi_02, hi_u);
            hi_u        = v_u32_mov_dual_group_all_b(b,    0xffffffff, 2, 2, 3, 3, wr_hi_13, hi_u);

            bfloat128 m0 = *((bfloat128*)&lo_u);
            bfloat128 m1 = *((bfloat128*)&hi_u);
            const int s0 = v << 8;
            const int s1 = s0 + 128;

            // Blend any partial causal tail tokens [tail_beg, tail_end) in-register -> ZERO partial stores!
            if (tail_end > tail_beg) {
                if (tail_beg >= s0 && tail_beg < s0 + 128) {
                    const ushort128 t0u = (ushort128)(unsigned short)(tail_beg - s0);
                    const ushort128 t1u = (ushort128)(unsigned short)(tail_end - s0);
                    const bfloat128 m_ge = v_bf16_sel_geq_u16_b(lanes128, t0u, zero, m0);
                    m0 = v_bf16_sel_less_u16_b(lanes128, t1u, m_ge, m0);
                } else if (tail_beg >= s1 && tail_beg < s1 + 128) {
                    const ushort128 t0u = (ushort128)(unsigned short)(tail_beg - s1);
                    const ushort128 t1u = (ushort128)(unsigned short)(tail_end - s1);
                    const bfloat128 m_ge = v_bf16_sel_geq_u16_b(lanes128, t0u, zero, m1);
                    m1 = v_bf16_sel_less_u16_b(lanes128, t1u, m_ge, m1);
                }
            }
            int5 mc0 = {s0, t, 0, 0, 0};
            int5 mc1 = {s1, t, 0, 0, 0};
            v_bf16_st_tnsr(mc0, mask, m0);
            v_bf16_st_tnsr(mc1, mask, m1);
        }
        // Remaining future chunks (v >= v_lim): pure -1e30 (with optional tail if tail_beg == v_lim*256!)
        for (int v = v_lim; v < s_lim; ++v) {
            const int s0 = v << 8;
            const int s1 = s0 + 128;
            bfloat128 m0 = neg;
            if (tail_end > tail_beg && tail_beg == s0) {
                m0 = v_bf16_sel_less_u16_b(lanes128, (unsigned short)(tail_end - s0), zero, neg);
            }
            int5 mc0 = {s0, t, 0, 0, 0};
            int5 mc1 = {s1, t, 0, 0, 0};
            v_bf16_st_tnsr(mc0, mask, m0);
            v_bf16_st_tnsr(mc1, mask, neg);
        }
    }
}
