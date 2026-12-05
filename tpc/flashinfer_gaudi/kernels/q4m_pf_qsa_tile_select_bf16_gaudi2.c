// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Ultra-Fast 128-Lane 5-Iteration BF16/i16 Pooled-Tile Top-M Block Selector (NB <= 262144 = 1M ctx, 100% Exact!):
//   - Reads tile_bsc bf16 [NB, N_TILES] (16 MiB @ 1M) as signed short128 keys in [-1..32639]
//     (where valid non-negative BF16 ReLU-sum scores are monotonically ordered in [0..32639], invalid = -1).
//   - Stage 1: Fixed [0..32639] 15-bit domain converges 100% exact in 5 8-way iterations (8^5 = 32768), ZERO min/max pass!
//   - Stage 2: 32-vector batched qtsb_or64 bitmap pass splits bm_gt (x > thr) & bm_eq (x == thr) with 32x fewer reductions!
//   - Stage 3: ZERO-scalar-scan VPU 128-bit lane-mask extractor packs 15 hit vectors per 64-int vector (120 hits/batch!)
//     into 4x32-bit exact block masks (m0..m3) via qtsb_or16_per_dg, then scalar emits ONLY set bits (O(K_rem) <= 640)!
// Tensors (dim 0 fastest):
//   tile_bsc bf16 [NB, N_TILES]     (NB % 128 == 0, NB <= 262144)
//   pos0     i32  [1]
//   sel_blks i32  [M_sel, N_TILES]  (M_sel % 64 == 0, M_sel >= 512, M_sel <= 1024)
// Index space: [N_TILES]. Params (SRFs): row_off (i32), q_tile (i32).

#define QTSB_VLM_VECS 240  // 60 KiB VLM -> caches up to 30,720 blocks = 122K context!
__local__ short128 qtsb_vlm[QTSB_VLM_VECS];
__local__ unsigned qtsb_bm_gt[64];  // 2048-bit bitmap of vectors with any x > thr
__local__ unsigned qtsb_bm_eq[64];  // 2048-bit bitmap of vectors with any x == thr
__local__ int      qtsb_hits[1024]; // Hit vector indices (<= K_rem <= 1024)
__local__ int      qtsb_out[1024];  // Emitted top-K block IDs (copied to sel_blks once at end)

static inline int64 qtsb_sum64(int64 x) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    const int64 a = v_i32_shuffle_b(x, (uchar256)0x80, 0, x) + v_i32_shuffle_b(x, (uchar256)0x81, 0, x);
    const int64 b = v_i32_shuffle_b(x, (uchar256)0x82, 0, x) + v_i32_shuffle_b(x, (uchar256)0x83, 0, x);
    const int64 c = v_i32_shuffle_b(x, (uchar256)0x84, 0, x) + v_i32_shuffle_b(x, (uchar256)0x85, 0, x);
    const int64 d = v_i32_shuffle_b(x, (uchar256)0x86, 0, x) + v_i32_shuffle_b(x, (uchar256)0x87, 0, x);
    return (a + b) + (c + d);
}

static inline int64 qtsb_sum128_u16(short128 c) {
    const uint64 u = as_uint64(c);
    return qtsb_sum64((int64)(u & (uint64)0xFFFFu) + (int64)(u >> 16));
}

static inline uint64 qtsb_or16_per_dg(uint64 m) {
    // Reduces lanes within each 16-lane dual-group INDEPENDENTLY:
    // DG0 (0..15) -> OR(0..15), DG1 (16..31) -> OR(16..31), DG2 (32..47) -> OR(32..47), DG3 (48..63) -> OR(48..63)!
    m = m | v_u32_mov_group_b(m, 0xffffffff, 63, 0);
    const uint64 a = v_u32_shuffle_b(m, (uchar256)0x80, 0, m) | v_u32_shuffle_b(m, (uchar256)0x81, 0, m);
    const uint64 b = v_u32_shuffle_b(m, (uchar256)0x82, 0, m) | v_u32_shuffle_b(m, (uchar256)0x83, 0, m);
    const uint64 c = v_u32_shuffle_b(m, (uchar256)0x84, 0, m) | v_u32_shuffle_b(m, (uchar256)0x85, 0, m);
    const uint64 d = v_u32_shuffle_b(m, (uchar256)0x86, 0, m) | v_u32_shuffle_b(m, (uchar256)0x87, 0, m);
    return (a | b) | (c | d);
}

static inline uint64 qtsb_or64(uint64 x) {
    x = x | v_u32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x | v_u32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    return qtsb_or16_per_dg(x);
}

static inline short128 qtsb_bcast_i32_to_i16(int64 v) {
    const uint64 u = as_uint64(v) & (uint64)0xFFFFu;
    return as_short128(u | (u << 16));
}

static inline int qtsb_ctz32(unsigned x) {
    int n = 0;
    if ((x & 0x0000FFFFu) == 0u) { n += 16; x >>= 16; }
    if ((x & 0x000000FFu) == 0u) { n += 8;  x >>= 8;  }
    if ((x & 0x0000000Fu) == 0u) { n += 4;  x >>= 4;  }
    if ((x & 0x00000003u) == 0u) { n += 2;  x >>= 2;  }
    if ((x & 0x00000001u) == 0u) { n += 1; }
    return n;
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
    const ushort128 lanes128 = read_lane_id_2b_b();
    const uint64 ulanes      = read_lane_id_4b_b();
    const uint64 ulanes_m16  = ulanes & (uint64)15u;
    const uint64 b_lo        = (uint64)1u << (ulanes_m16 << 1);
    const uint64 b_hi        = b_lo << 1;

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
                    qtsb_out[out_pos++] = b;
                }
            } else {
                const int nv_act  = (nb_loc0 + 127) >> 7;
                const int nv_full = nb_loc0 >> 7;
                const int tail_n  = nb_loc0 & 127;
                const int use_vlm = (nv_act <= QTSB_VLM_VECS);

                // Stage 1: Fixed [0 .. 32639] 15-bit 5-iter 8-way exact binary search (8^5 = 32768)
                int64 lo = (int64)0;
                int64 hi = (int64)0x7F7F;

                #pragma loop_unroll(1)
                for (int iter = 0; iter < 5; ++iter) {
                    const int64 span = hi - lo;
                    const int64 q  = v_i32_max_b((span >> 3) + v_i32_sel_eq_i32_b(span & (int64)7, (int64)0, (int64)0, (int64)1), (int64)1);
                    const int64 d1 = v_i32_min_b(q,      span);
                    const int64 d2 = v_i32_min_b(d1 + q, span);
                    const int64 d3 = v_i32_min_b(d2 + q, span);
                    const int64 d4 = v_i32_min_b(d3 + q, span);
                    const int64 d5 = v_i32_min_b(d4 + q, span);
                    const int64 d6 = v_i32_min_b(d5 + q, span);
                    const int64 d7 = v_i32_min_b(d6 + q, span);
                    const int64 m1 = lo + d1, m2 = lo + d2, m3 = lo + d3, m4 = lo + d4;
                    const int64 m5 = lo + d5, m6 = lo + d6, m7 = lo + d7;
                    const short128 f1 = qtsb_bcast_i32_to_i16(m1), f2 = qtsb_bcast_i32_to_i16(m2);
                    const short128 f3 = qtsb_bcast_i32_to_i16(m3), f4 = qtsb_bcast_i32_to_i16(m4);
                    const short128 f5 = qtsb_bcast_i32_to_i16(m5), f6 = qtsb_bcast_i32_to_i16(m6);
                    const short128 f7 = qtsb_bcast_i32_to_i16(m7);

                    short128 c1 = (short128)0, c2 = (short128)0, c3 = (short128)0, c4 = (short128)0;
                    short128 c5 = (short128)0, c6 = (short128)0, c7 = (short128)0;
                    #define QTSB_ACC_X(XV) do { \
                        c1 = c1 + v_i16_sel_less_i16_b((XV), f1, (short128)0, (short128)1); \
                        c2 = c2 + v_i16_sel_less_i16_b((XV), f2, (short128)0, (short128)1); \
                        c3 = c3 + v_i16_sel_less_i16_b((XV), f3, (short128)0, (short128)1); \
                        c4 = c4 + v_i16_sel_less_i16_b((XV), f4, (short128)0, (short128)1); \
                        c5 = c5 + v_i16_sel_less_i16_b((XV), f5, (short128)0, (short128)1); \
                        c6 = c6 + v_i16_sel_less_i16_b((XV), f6, (short128)0, (short128)1); \
                        c7 = c7 + v_i16_sel_less_i16_b((XV), f7, (short128)0, (short128)1); \
                    } while (0)

                    if (use_vlm) {
                        if (iter == 0) {
                            #pragma loop_unroll(1)
                            for (int v = 0; v < nv_act; ++v) {
                                int5 bc = {v << 7, u, 0, 0, 0};
                                short128 x = as_short128(v_bf16_ld_tnsr_b(bc, tile_bsc, SW_L0CS));
                                if (v == nv_full) {
                                    x = v_i16_sel_less_u16_b(lanes128, (unsigned short)tail_n, x, (short128)(-1));
                                }
                                qtsb_vlm[v] = x;
                                QTSB_ACC_X(x);
                            }
                        } else {
                            #pragma loop_unroll(1)
                            for (int v = 0; v < nv_act; ++v) {
                                const short128 x = qtsb_vlm[v];
                                QTSB_ACC_X(x);
                            }
                        }
                    } else {
                        int v = 0;
                        #pragma loop_unroll(1)
                        for (; v + 4 <= nv_full; v += 4) {
                            int5 b0 = {v << 7, u, 0, 0, 0}, b1 = {(v + 1) << 7, u, 0, 0, 0};
                            int5 b2 = {(v + 2) << 7, u, 0, 0, 0}, b3 = {(v + 3) << 7, u, 0, 0, 0};
                            const short128 x0 = as_short128(v_bf16_ld_tnsr_b(b0, tile_bsc, SW_L0CS));
                            const short128 x1 = as_short128(v_bf16_ld_tnsr_b(b1, tile_bsc, SW_L0CS));
                            const short128 x2 = as_short128(v_bf16_ld_tnsr_b(b2, tile_bsc, SW_L0CS));
                            const short128 x3 = as_short128(v_bf16_ld_tnsr_b(b3, tile_bsc, SW_L0CS));
                            QTSB_ACC_X(x0); QTSB_ACC_X(x1); QTSB_ACC_X(x2); QTSB_ACC_X(x3);
                        }
                        for (; v < nv_act; ++v) {
                            int5 bc = {v << 7, u, 0, 0, 0};
                            short128 x = as_short128(v_bf16_ld_tnsr_b(bc, tile_bsc, SW_L0CS));
                            if (v == nv_full) {
                                x = v_i16_sel_less_u16_b(lanes128, (unsigned short)tail_n, x, (short128)(-1));
                            }
                            QTSB_ACC_X(x);
                        }
                    }
                    #undef QTSB_ACC_X

                    const int64 n1 = qtsb_sum128_u16(c1), n2 = qtsb_sum128_u16(c2), n3 = qtsb_sum128_u16(c3);
                    const int64 n4 = qtsb_sum128_u16(c4), n5 = qtsb_sum128_u16(c5), n6 = qtsb_sum128_u16(c6);
                    const int64 n7 = qtsb_sum128_u16(c7);

                    const int64 nlo = v_i32_sel_geq_i32_b(n7, K_rem, m7,
                                      v_i32_sel_geq_i32_b(n6, K_rem, m6,
                                      v_i32_sel_geq_i32_b(n5, K_rem, m5,
                                      v_i32_sel_geq_i32_b(n4, K_rem, m4,
                                      v_i32_sel_geq_i32_b(n3, K_rem, m3,
                                      v_i32_sel_geq_i32_b(n2, K_rem, m2,
                                      v_i32_sel_geq_i32_b(n1, K_rem, m1, lo)))))));
                    const int64 nhi = v_i32_sel_geq_i32_b(n7, K_rem, hi,
                                      v_i32_sel_geq_i32_b(n6, K_rem, m7 - 1,
                                      v_i32_sel_geq_i32_b(n5, K_rem, m6 - 1,
                                      v_i32_sel_geq_i32_b(n4, K_rem, m5 - 1,
                                      v_i32_sel_geq_i32_b(n3, K_rem, m4 - 1,
                                      v_i32_sel_geq_i32_b(n2, K_rem, m3 - 1,
                                      v_i32_sel_geq_i32_b(n1, K_rem, m2 - 1, m1 - 1)))))));
                    const int64 olo = lo;
                    lo = v_i32_sel_eq_i32_b(olo, hi, olo, nlo);
                    hi = v_i32_sel_eq_i32_b(olo, hi, hi, nhi);
                }
                const short128 thr_v = qtsb_bcast_i32_to_i16(lo);

                // Stage 2: 32-vector batched qtsb_or64 bitmap pass (bm_gt + bm_eq)
                const int nwords = (nv_act + 31) >> 5;  // <= 64 words
                uint64 br0 = (uint64)0u, br1 = (uint64)0u, br2 = (uint64)0u;
                short128 cgt = (short128)0;
                #pragma loop_unroll(1)
                for (int w = 0; w < nwords; ++w) {
                    uint64 acc_gt = (uint64)0u, acc_eq = (uint64)0u;
                    const int v0 = w << 5;
                    int v1 = v0 + 32;
                    if (v1 > nv_act) v1 = nv_act;
                    #pragma loop_unroll(1)
                    for (int v = v0; v < v1; ++v) {
                        short128 x;
                        if (use_vlm) {
                            x = qtsb_vlm[v];
                        } else {
                            int5 bc = {v << 7, u, 0, 0, 0};
                            x = as_short128(v_bf16_ld_tnsr_b(bc, tile_bsc, SW_L0CS));
                            if (v == nv_full) {
                                x = v_i16_sel_less_u16_b(lanes128, (unsigned short)tail_n, x, (short128)(-1));
                            }
                        }
                        const short128 gt_s = v_i16_sel_grt_i16_b(x, thr_v, (short128)1, (short128)0);
                        const short128 eq_s = v_i16_sel_eq_i16_b(x, thr_v, (short128)1, (short128)0);
                        cgt = cgt + gt_s;
                        const uint64 bit_k = (uint64)(1u << (v - v0));
                        acc_gt = acc_gt | v_u32_sel_eq_u32_b(as_uint64(gt_s), (uint64)0u, (uint64)0u, bit_k);
                        acc_eq = acc_eq | v_u32_sel_eq_u32_b(as_uint64(eq_s), (uint64)0u, (uint64)0u, bit_k);
                    }
                    const uint64 w_gt = qtsb_or64(acc_gt);
                    const uint64 w_eq = qtsb_or64(acc_eq);
                    if (w < 63) {
                        br0 = v_u32_sel_eq_u32_b(ulanes, (uint64)w, w_gt, br0);
                        br1 = v_u32_sel_eq_u32_b(ulanes, (uint64)w, w_eq, br1);
                    } else {
                        br2 = v_u32_sel_eq_u32_b(ulanes, (uint64)0u, w_gt, br2);
                        br2 = v_u32_sel_eq_u32_b(ulanes, (uint64)1u, w_eq, br2);
                    }
                }
                const int64 n_gt_v = qtsb_sum128_u16(cgt);

                int5 sc0 = {63,  u, 0, 0, 0};
                int5 sc1 = {127, u, 0, 0, 0};
                int5 sc2 = {191, u, 0, 0, 0};
                cache_flush();
                const unsigned mag0 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc0, sel_blks), SW_L0CD)) ^ 0xA5A55A5Au;
                const unsigned mag1 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc1, sel_blks), SW_L0CD)) ^ 0x5A5AA5A5u;
                const unsigned mag2 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc2, sel_blks), SW_L0CD)) ^ 0x3C3CC3C3u;

                br0 = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mag0,      br0);
                br1 = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mag1,      br1);
                br2 = v_u32_sel_eq_u32_b(ulanes, (uint64)3u,  as_uint64(n_gt_v), br2);
                br2 = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mag2,      br2);

                int5 z0 = {0,   u, 0, 0, 0}; v_u32_st_tnsr(z0, sel_blks, br0);
                int5 z1 = {64,  u, 0, 0, 0}; v_u32_st_tnsr(z1, sel_blks, br1);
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
                    int5 og = {(w < 63) ? w : 128, u, 0, 0, 0};
                    int5 oe = {(w < 63) ? (64 + w) : 129, u, 0, 0, 0};
                    qtsb_bm_gt[w] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(og, sel_blks), SW_L0CD);
                    qtsb_bm_eq[w] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(oe, sel_blks), SW_L0CD);
                }
                int5 tc = {131, u, 0, 0, 0};
                const int n_gt_total = s_i32_ld_g((__global__ int*)gen_addr(tc, sel_blks), SW_L0CD);
                const int gt_cap = (n_gt_total < K_rem) ? n_gt_total : K_rem;

                // Stage 3: ZERO-scalar-scan VPU 128-bit lane-mask extractor (2 passes: pass 0 = x > thr, pass 1 = x == thr)
                #pragma loop_unroll(1)
                for (int pass = 0; pass < 2; ++pass) {
                    const int cap_lim = (pass == 0) ? gt_cap : K_rem;
                    const int need_max = cap_lim - out_pos;
                    if (need_max <= 0) continue;

                    // Extract compact list of hit vector IDs from bm_gt (pass 0) or bm_eq (pass 1)
                    // Each hit vector yields >= 1 block, so we NEVER need more than need_max hit vectors!
                    int n_hits = 0;
                    const int hit_cap = (need_max < 1024) ? need_max : 1024;
                    #pragma loop_unroll(1)
                    for (int w = 0; w < nwords && n_hits < hit_cap; ++w) {
                        unsigned m = (pass == 0) ? qtsb_bm_gt[w] : qtsb_bm_eq[w];
                        const int v0 = w << 5;
                        while (m != 0u && n_hits < hit_cap) {
                            const int b = qtsb_ctz32(m);
                            qtsb_hits[n_hits++] = v0 + b;
                            m &= (m - 1u);
                        }
                    }

                    // Process hit vectors in batches of 120 (8 VPU vectors x 15 hits = 512 ints <= M_sel in sel_blks!)
                    #pragma loop_unroll(1)
                    for (int h0 = 0; h0 < n_hits && out_pos < cap_lim; h0 += 120) {
                        int cnt = n_hits - h0;
                        if (cnt > 120) cnt = 120;
                        const int n_vecs = (cnt + 14) / 15;  // 1..8

                        unsigned mags[8];
                        #pragma loop_unroll(1)
                        for (int vv = 0; vv < n_vecs; ++vv) {
                            int5 sc = {(vv << 6) + 63, u, 0, 0, 0};
                            mags[vv] = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc, sel_blks), SW_L0CD)) ^
                                       (0xA5A55A5Au + (unsigned)(vv * 0x11111111u));
                        }

                        #pragma loop_unroll(1)
                        for (int vv = 0; vv < n_vecs; ++vv) {
                            uint64 pack = (uint64)0u;
                            int take = cnt - vv * 15;
                            if (take > 15) take = 15;
                            const int base_h = h0 + vv * 15;
                            #pragma loop_unroll(1)
                            for (int k = 0; k < take; ++k) {
                                const int v = qtsb_hits[base_h + k];
                                short128 x;
                                if (use_vlm) {
                                    x = qtsb_vlm[v];
                                } else {
                                    int5 bc = {v << 7, u, 0, 0, 0};
                                    x = as_short128(v_bf16_ld_tnsr_b(bc, tile_bsc, SW_L0CS));
                                    if (v == nv_full) {
                                        x = v_i16_sel_less_u16_b(lanes128, (unsigned short)tail_n, x, (short128)(-1));
                                    }
                                }
                                const short128 pred = (pass == 0)
                                    ? v_i16_sel_grt_i16_b(x, thr_v, (short128)1, (short128)0)
                                    : v_i16_sel_eq_i16_b(x, thr_v, (short128)1, (short128)0);
                                const uint64 pu = as_uint64(pred);
                                const uint64 m = v_u32_sel_eq_u32_b(pu & (uint64)0xFFFFu, (uint64)0u, (uint64)0u, b_lo) |
                                                 v_u32_sel_eq_u32_b(pu >> 16,             (uint64)0u, (uint64)0u, b_hi);
                                const uint64 qm = qtsb_or16_per_dg(m);
                                pack = v_u32_sel_eq_u32_b(ulanes_m16, (uint64)k, qm, pack);
                            }
                            pack = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mags[vv], pack);
                            int5 zv = {vv << 6, u, 0, 0, 0};
                            v_u32_st_tnsr(zv, sel_blks, pack);
                        }

                        #pragma loop_unroll(1)
                        for (int spin = 0; spin < 4096; ++spin) {
                            cache_invalidate(SW_D | SW_RST_D_PREF);
                            int ok = 1;
                            for (int vv = 0; vv < n_vecs; ++vv) {
                                int5 sc = {(vv << 6) + 63, u, 0, 0, 0};
                                if ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc, sel_blks), SW_L0CD) != mags[vv]) {
                                    ok = 0;
                                    break;
                                }
                            }
                            if (ok) break;
                        }

                        // Emit ONLY the exact set bits from (m0, m1, m2, m3) -> O(K_rem) total work!
                        #pragma loop_unroll(1)
                        for (int vv = 0; vv < n_vecs && out_pos < cap_lim; ++vv) {
                            int take = cnt - vv * 15;
                            if (take > 15) take = 15;
                            const int base_h = h0 + vv * 15;
                            const int v_off = vv << 6;
                            #pragma loop_unroll(1)
                            for (int k = 0; k < take && out_pos < cap_lim; ++k) {
                                const int base = qtsb_hits[base_h + k] << 7;
                                for (int q = 0; q < 4 && out_pos < cap_lim; ++q) {
                                    int5 mc = {v_off + (q << 4) + k, u, 0, 0, 0};
                                    unsigned wmask = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(mc, sel_blks), SW_L0CD);
                                    const int qbase = base + (q << 5);
                                    while (wmask != 0u && out_pos < cap_lim) {
                                        const int bit = qtsb_ctz32(wmask);
                                        qtsb_out[out_pos++] = qbase + bit;
                                        wmask &= (wmask - 1u);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Write final selected blocks [0..out_pos-1] + guaranteed local+tail [nb_loc0..nb_max-1] + (-1) pad!
        #pragma loop_unroll(1)
        for (int i = 0; i < out_pos; ++i) {
            int5 oc = {i, u, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), qtsb_out[i]);
        }
        #pragma loop_unroll(1)
        for (int b = nb_loc0; b < nb_max && out_pos < M_sel; ++b) {
            int5 oc = {out_pos++, u, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), b);
        }
        while (out_pos < M_sel) {
            int5 oc = {out_pos++, u, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_blks), -1);
        }
        cache_flush();
    }
}
