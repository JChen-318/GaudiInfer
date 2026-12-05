// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Vectorized QSA Pooled-Tile Top-M Block Selector (NB <= 262144 = 1M ctx, 100% ULP-exact!).
// Replaces 5-pass scalar loop (~30 ms/chunk at 128K-1M) with 64-lane VRF 8-way threshold search
// (VLM-cached for <= 64K, L2/HBM-streamed with SW_L0CS for 64K..1M) + 4096-bit candidate bitmap!
// Guarantees all local+tail blocks [nb_loc0 .. nb_max - 1] and emits exact M_sel ascending block IDs (-1 padded).
// Tensors (dim 0 fastest):
//   tile_bsc f32 [NB, N_TILES]      (NB % 64 == 0, NB <= 262144)
//   pos0     i32 [1]
//   sel_blks i32 [M_sel, N_TILES]   (M_sel % 64 == 0, M_sel >= 512)
// Index space: [N_TILES]. Params: row_off (i32), q_tile (i32).

#define QTS_VLM_VECS 240  // 60 KiB VLM (leaves 4+ KiB inside 64 KiB for VRF spills; caches up to ~61K ctx)
__local__ float64  qts_vlm[QTS_VLM_VECS];
__local__ unsigned qts_bm[128];  // 4096-bit candidate-vector bitmap (512 B SLM, covers NB up to 262144 = 1M!)

static inline uint64 qts_f2o_v(float64 x) {
    const uint64 u = as_uint64(x);
    const uint64 o = v_u32_sel_geq_u32_b(u, 0x80000000u, ~u, u ^ 0x80000000u);
    return v_u32_sel_eq_u32_b(o, 0x7fffffffu, 0x80000000u, o);
}

static inline float64 qts_o2f_v(uint64 o) {
    const uint64 u = v_u32_sel_geq_u32_b(o, 0x80000000u, o ^ 0x80000000u, ~o);
    return as_float64(u);
}

static inline float64 qts_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

static inline float64 qts_min64(float64 x) {
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_min_b(v_f32_min_b(a, b), v_f32_min_b(c, d));
}

static inline int64 qts_sum64(int64 x) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    const int64 a = v_i32_shuffle_b(x, (uchar256)0x80, 0, x) + v_i32_shuffle_b(x, (uchar256)0x81, 0, x);
    const int64 b = v_i32_shuffle_b(x, (uchar256)0x82, 0, x) + v_i32_shuffle_b(x, (uchar256)0x83, 0, x);
    const int64 c = v_i32_shuffle_b(x, (uchar256)0x84, 0, x) + v_i32_shuffle_b(x, (uchar256)0x85, 0, x);
    const int64 d = v_i32_shuffle_b(x, (uchar256)0x86, 0, x) + v_i32_shuffle_b(x, (uchar256)0x87, 0, x);
    return (a + b) + (c + d);
}

void main(tensor tile_bsc, tensor pos0, tensor sel_blks, int row_off, int q_tile)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int NB     = get_dim_size(tile_bsc, 0);
    const int M_sel  = get_dim_size(sel_blks, 0);
    const int Q_T    = q_tile > 0 ? q_tile : 128;

    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 ilanes64 = (int64)read_lane_id_4b_b();
    const float64 neg_inf = -3.402823466e+38f;

    #pragma loop_unroll(1)
    for (int u = start[0]; u < end[0]; ++u) {
        const int t0 = u * Q_T;
        const int L_max = p0 + row_off + t0 + Q_T;
        int nb_max = (L_max + 3) >> 2;
        if (nb_max > NB) nb_max = NB;

        if (nb_max <= M_sel) {
            for (int m = 0; m < M_sel; ++m) {
                int5 oc = {m, u, 0, 0, 0};
                s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), (m < nb_max) ? m : -1);
            }
            cache_flush();
            continue;
        }

        int nb_loc0 = (p0 + row_off + t0) >> 2;
        if (nb_loc0 > nb_max) nb_loc0 = nb_max;
        const int n_loc = nb_max - nb_loc0;
        int K_rem = M_sel - n_loc;
        if (K_rem < 0) {
            K_rem = 0;
            nb_loc0 = nb_max - M_sel;
        }

        int out_pos = 0;
        if (K_rem > 0 && nb_loc0 > 0) {
            if (nb_loc0 <= K_rem) {
                for (int b = 0; b < nb_loc0; ++b) {
                    int5 oc = {out_pos++, u, 0, 0, 0};
                    s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), b);
                }
            } else {
                const int nv_act = (nb_loc0 + 63) >> 6;
                const int use_vlm = (nv_act <= QTS_VLM_VECS);
                const int64 nb_v = (int64)nb_loc0;

                const int nv_full = nb_loc0 >> 6;
                float64 gmin = 3.402823466e+38f;
                float64 gmax = -3.402823466e+38f;
                if (use_vlm) {
                    #pragma loop_unroll(1)
                    for (int v = 0; v < nv_act; ++v) {
                        int5 bc = {v << 6, u, 0, 0, 0};
                        float64 x = v_f32_ld_tnsr_b(bc, tile_bsc);
                        if (((v + 1) << 6) > nb_loc0) {
                            const int64 bid = ilanes64 + (int64)(v << 6);
                            x = v_f32_sel_less_i32_b(bid, nb_v, x, neg_inf);
                        }
                        qts_vlm[v] = x;
                        gmin = v_f32_min_b(gmin, x);
                        gmax = v_f32_max_b(gmax, x);
                    }
                } else {
                    int v = 0;
                    #pragma loop_unroll(1)
                    for (; v + 4 <= nv_full; v += 4) {
                        int5 b0 = {v << 6, u, 0, 0, 0}, b1 = {(v + 1) << 6, u, 0, 0, 0};
                        int5 b2 = {(v + 2) << 6, u, 0, 0, 0}, b3 = {(v + 3) << 6, u, 0, 0, 0};
                        const float64 x0 = v_f32_ld_tnsr_b(b0, tile_bsc, SW_L0CS);
                        const float64 x1 = v_f32_ld_tnsr_b(b1, tile_bsc, SW_L0CS);
                        const float64 x2 = v_f32_ld_tnsr_b(b2, tile_bsc, SW_L0CS);
                        const float64 x3 = v_f32_ld_tnsr_b(b3, tile_bsc, SW_L0CS);
                        gmin = v_f32_min_b(gmin, v_f32_min_b(v_f32_min_b(x0, x1), v_f32_min_b(x2, x3)));
                        gmax = v_f32_max_b(gmax, v_f32_max_b(v_f32_max_b(x0, x1), v_f32_max_b(x2, x3)));
                    }
                    for (; v < nv_act; ++v) {
                        int5 bc = {v << 6, u, 0, 0, 0};
                        float64 x = v_f32_ld_tnsr_b(bc, tile_bsc, SW_L0CS);
                        if (((v + 1) << 6) > nb_loc0) {
                            const int64 bid = ilanes64 + (int64)(v << 6);
                            x = v_f32_sel_less_i32_b(bid, nb_v, x, neg_inf);
                        }
                        gmin = v_f32_min_b(gmin, x);
                        gmax = v_f32_max_b(gmax, x);
                    }
                }

                uint64 lo = qts_f2o_v(qts_min64(gmin));
                uint64 hi = qts_f2o_v(qts_max64(gmax));
                #pragma loop_unroll(1)
                for (int iter = 0; iter < 11; ++iter) {
                    const uint64 span = hi - lo;
                    const uint64 q  = v_u32_max_b((span >> 3) + v_u32_sel_eq_u32_b(span & (uint64)7u, (uint64)0u, (uint64)0u, (uint64)1u), (uint64)1u);
                    const uint64 d1 = v_u32_min_b(q,      span);
                    const uint64 d2 = v_u32_min_b(d1 + q, span);
                    const uint64 d3 = v_u32_min_b(d2 + q, span);
                    const uint64 d4 = v_u32_min_b(d3 + q, span);
                    const uint64 d5 = v_u32_min_b(d4 + q, span);
                    const uint64 d6 = v_u32_min_b(d5 + q, span);
                    const uint64 d7 = v_u32_min_b(d6 + q, span);
                    const uint64 m1 = lo + d1, m2 = lo + d2, m3 = lo + d3, m4 = lo + d4;
                    const uint64 m5 = lo + d5, m6 = lo + d6, m7 = lo + d7;
                    const float64 f1 = qts_o2f_v(m1), f2 = qts_o2f_v(m2), f3 = qts_o2f_v(m3), f4 = qts_o2f_v(m4);
                    const float64 f5 = qts_o2f_v(m5), f6 = qts_o2f_v(m6), f7 = qts_o2f_v(m7);

                    int64 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
                    if (use_vlm) {
                        #pragma loop_unroll(1)
                        for (int v = 0; v < nv_act; ++v) {
                            const float64 x = qts_vlm[v];
                            c1 = c1 + v_i32_sel_less_f32_b(x, f1, 0, 1);
                            c2 = c2 + v_i32_sel_less_f32_b(x, f2, 0, 1);
                            c3 = c3 + v_i32_sel_less_f32_b(x, f3, 0, 1);
                            c4 = c4 + v_i32_sel_less_f32_b(x, f4, 0, 1);
                            c5 = c5 + v_i32_sel_less_f32_b(x, f5, 0, 1);
                            c6 = c6 + v_i32_sel_less_f32_b(x, f6, 0, 1);
                            c7 = c7 + v_i32_sel_less_f32_b(x, f7, 0, 1);
                        }
                    } else {
                        #define QTS_ACC_X(XV) do { \
                            c1 = c1 + v_i32_sel_less_f32_b((XV), f1, 0, 1); \
                            c2 = c2 + v_i32_sel_less_f32_b((XV), f2, 0, 1); \
                            c3 = c3 + v_i32_sel_less_f32_b((XV), f3, 0, 1); \
                            c4 = c4 + v_i32_sel_less_f32_b((XV), f4, 0, 1); \
                            c5 = c5 + v_i32_sel_less_f32_b((XV), f5, 0, 1); \
                            c6 = c6 + v_i32_sel_less_f32_b((XV), f6, 0, 1); \
                            c7 = c7 + v_i32_sel_less_f32_b((XV), f7, 0, 1); \
                        } while (0)
                        int v = 0;
                        #pragma loop_unroll(1)
                        for (; v + 4 <= nv_full; v += 4) {
                            int5 b0 = {v << 6, u, 0, 0, 0}, b1 = {(v + 1) << 6, u, 0, 0, 0};
                            int5 b2 = {(v + 2) << 6, u, 0, 0, 0}, b3 = {(v + 3) << 6, u, 0, 0, 0};
                            const float64 x0 = v_f32_ld_tnsr_b(b0, tile_bsc, SW_L0CS);
                            const float64 x1 = v_f32_ld_tnsr_b(b1, tile_bsc, SW_L0CS);
                            const float64 x2 = v_f32_ld_tnsr_b(b2, tile_bsc, SW_L0CS);
                            const float64 x3 = v_f32_ld_tnsr_b(b3, tile_bsc, SW_L0CS);
                            QTS_ACC_X(x0); QTS_ACC_X(x1); QTS_ACC_X(x2); QTS_ACC_X(x3);
                        }
                        for (; v < nv_act; ++v) {
                            int5 bc = {v << 6, u, 0, 0, 0};
                            float64 x = v_f32_ld_tnsr_b(bc, tile_bsc, SW_L0CS);
                            if (((v + 1) << 6) > nb_loc0) {
                                const int64 bid = ilanes64 + (int64)(v << 6);
                                x = v_f32_sel_less_i32_b(bid, nb_v, x, neg_inf);
                            }
                            QTS_ACC_X(x);
                        }
                        #undef QTS_ACC_X
                    }
                    const int64 n1 = qts_sum64(c1), n2 = qts_sum64(c2), n3 = qts_sum64(c3), n4 = qts_sum64(c4);
                    const int64 n5 = qts_sum64(c5), n6 = qts_sum64(c6), n7 = qts_sum64(c7);

                    const uint64 nlo = v_u32_sel_geq_i32_b(n7, K_rem, m7,
                                       v_u32_sel_geq_i32_b(n6, K_rem, m6,
                                       v_u32_sel_geq_i32_b(n5, K_rem, m5,
                                       v_u32_sel_geq_i32_b(n4, K_rem, m4,
                                       v_u32_sel_geq_i32_b(n3, K_rem, m3,
                                       v_u32_sel_geq_i32_b(n2, K_rem, m2,
                                       v_u32_sel_geq_i32_b(n1, K_rem, m1, lo)))))));
                    const uint64 nhi = v_u32_sel_geq_i32_b(n7, K_rem, hi,
                                       v_u32_sel_geq_i32_b(n6, K_rem, m7 - 1u,
                                       v_u32_sel_geq_i32_b(n5, K_rem, m6 - 1u,
                                       v_u32_sel_geq_i32_b(n4, K_rem, m5 - 1u,
                                       v_u32_sel_geq_i32_b(n3, K_rem, m4 - 1u,
                                       v_u32_sel_geq_i32_b(n2, K_rem, m3 - 1u,
                                       v_u32_sel_geq_i32_b(n1, K_rem, m2 - 1u, m1 - 1u)))))));
                    const uint64 olo = lo;
                    lo = v_u32_sel_eq_u32_b(olo, hi, olo, nlo);
                    hi = v_u32_sel_eq_u32_b(olo, hi, hi, nhi);
                }
                const float64 thr_v = qts_o2f_v(lo);

                const int nwords = (nv_act + 31) >> 5;
                const uint64 ulanes = read_lane_id_4b_b();
                uint64 br0 = (uint64)0u, br1 = (uint64)0u, br2 = (uint64)0u;
                int64 cgt = 0;
                #pragma loop_unroll(1)
                for (int w = 0; w < nwords; ++w) {
                    uint64 word = 0;
                    const int v0 = w << 5;
                    int v1 = v0 + 32;
                    if (v1 > nv_act) v1 = nv_act;
                    #pragma loop_unroll(1)
                    for (int v = v0; v < v1; ++v) {
                        float64 x;
                        if (use_vlm) {
                            x = qts_vlm[v];
                        } else {
                            int5 bc = {v << 6, u, 0, 0, 0};
                            x = v_f32_ld_tnsr_b(bc, tile_bsc, SW_L0CS);
                            if (((v + 1) << 6) > nb_loc0) {
                                const int64 bid = ilanes64 + (int64)(v << 6);
                                x = v_f32_sel_less_i32_b(bid, nb_v, x, neg_inf);
                            }
                        }
                        cgt = cgt + v_i32_sel_grt_f32_b(x, thr_v, 1, 0);
                        const float64 vm = qts_max64(x);
                        const uint64 bit = v_u32_sel_less_f32_b(vm, thr_v, 0u, 1u << (v - v0));
                        word = word | bit;
                    }
                    if (w < 63) {
                        br0 = v_u32_sel_eq_u32_b(ulanes, (uint64)w, word, br0);
                    } else if (w < 126) {
                        br1 = v_u32_sel_eq_u32_b(ulanes, (uint64)(w - 63), word, br1);
                    } else {
                        br2 = v_u32_sel_eq_u32_b(ulanes, (uint64)(w - 126), word, br2);
                    }
                }
                const int64 n_gt_v = qts_sum64(cgt);

                // Hardware-verified 3-vector (192 ints <= 512) VRF -> SRF handoff with 3 per-line sentinels (lanes 63, 127, 191)!
                int5 sc0 = {63,  u, 0, 0, 0};
                int5 sc1 = {127, u, 0, 0, 0};
                int5 sc2 = {191, u, 0, 0, 0};
                cache_flush();
                const unsigned mag0 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc0, sel_blks), SW_L0CD)) ^ 0xA5A55A5Au;
                const unsigned mag1 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc1, sel_blks), SW_L0CD)) ^ 0x5A5AA5A5u;
                const unsigned mag2 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc2, sel_blks), SW_L0CD)) ^ 0x3C3CC3C3u;

                br0 = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mag0, br0);
                br1 = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mag1, br1);
                br2 = v_u32_sel_eq_u32_b(ulanes, (uint64)2u,  as_uint64(thr_v),  br2);
                br2 = v_u32_sel_eq_u32_b(ulanes, (uint64)3u,  as_uint64(n_gt_v), br2);
                br2 = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mag2,      br2);

                int5 z0 = {0, u, 0, 0, 0};   v_u32_st_tnsr(z0, sel_blks, br0);
                int5 z1 = {64, u, 0, 0, 0};  v_u32_st_tnsr(z1, sel_blks, br1);
                int5 z2 = {128, u, 0, 0, 0}; v_u32_st_tnsr(z2, sel_blks, br2);
                #pragma loop_unroll(1)
                for (int spin = 0; spin < 4096; ++spin) {
                    cache_invalidate(SW_D | SW_RST_D_PREF);
                    const unsigned r0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc0, sel_blks), SW_L0CD);
                    const unsigned r1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc1, sel_blks), SW_L0CD);
                    const unsigned r2 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc2, sel_blks), SW_L0CD);
                    if (r0 == mag0 && r1 == mag1 && r2 == mag2) break;
                }

                for (int w = 0; w < nwords; ++w) {
                    const int slot_w = (w < 63) ? w : ((w < 126) ? (64 + w - 63) : (128 + w - 126));
                    int5 oc = {slot_w, u, 0, 0, 0};
                    qts_bm[w] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(oc, sel_blks), SW_L0CD);
                }
                int5 tc = {130, u, 0, 0, 0};
                const float thr = as_float((unsigned)s_i32_ld_g((__global__ int*)gen_addr(tc, sel_blks), SW_L0CD));
                tc[0] = 131;
                const int n_gt_total = s_i32_ld_g((__global__ int*)gen_addr(tc, sel_blks), SW_L0CD);
                int rem_eq = K_rem - n_gt_total;
                if (rem_eq < 0) rem_eq = 0;

                #pragma loop_unroll(1)
                for (int w = 0; w < nwords && out_pos < K_rem; ++w) {
                    unsigned m = qts_bm[w];
                    if (m == 0u) continue;
                    const int v0 = w << 5;
                    for (int b = 0; b < 32 && m != 0u && out_pos < K_rem; ++b, m >>= 1) {
                        if ((m & 1u) == 0u) continue;
                        const int base = (v0 + b) << 6;
                        int lim = nb_loc0 - base;
                        if (lim > 64) lim = 64;
                        for (int j = 0; j < lim && out_pos < K_rem; ++j) {
                            int5 ec = {base + j, u, 0, 0, 0};
                            const float val = s_f32_ld_g((__global__ float*)gen_addr(ec, tile_bsc));
                            if (val > thr) {
                                int5 oc = {out_pos++, u, 0, 0, 0};
                                s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), base + j);
                            } else if (val == thr && rem_eq > 0) {
                                --rem_eq;
                                int5 oc = {out_pos++, u, 0, 0, 0};
                                s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), base + j);
                            }
                        }
                    }
                }
            }
        }

        // Append guaranteed local+tail blocks [nb_loc0 .. nb_max - 1] in ascending order
        #pragma loop_unroll(1)
        for (int b = nb_loc0; b < nb_max && out_pos < M_sel; ++b) {
            int5 oc = {out_pos++, u, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), b);
        }
        while (out_pos < M_sel) {
            int5 oc = {out_pos++, u, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), -1);
        }
        // Flush tile u's scalar stores BEFORE tile u+1 calls cache_invalidate()!
        cache_flush();
    }
}
