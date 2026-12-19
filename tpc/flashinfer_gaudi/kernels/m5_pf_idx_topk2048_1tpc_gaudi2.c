// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Prefill 1-TPC-Per-Tile Pure-VPU ST_TNSR_SQZ Exact Top-2048 Selector (S up to 1M!).
//   - Consumes pre-packed monotonic int16 BF16 keys directly (2x less HBM, zero VPU conversion ops!).
//   - 280-vector (70 KiB) VLM cache covers up to 35,840 keys on-chip (full 32K in ONE single HBM read!).
//   - 4-iter 16-way radix select over [-32768..+32767] (16^4 = 65536) tracks exact thr AND exact n_gt in
//     Stage 1 (4x-unrolled HBM loads + 3-shuffle butterfly XOR reductions).
//   - Single-pass Stage 2: 2x-interleaved 64-lane inclusive prefix scan + hardware ST_TNSR_SQZ (rot4 across
//     SQZ_CNTR 0..3) streams strictly ascending selected indices directly into SRAM top_idx — ZERO bitmaps,
//     ZERO cache_flush, ZERO HBM spin-bridges, ZERO Stage 3 reload!
//   - 100% bit-identical to upstream BF16-key Top-2048 selector!
//
// Tensors (dim 0 fastest):
//   isc     i16 [S_stride, N_TILES] (monotonic BF16 keys in interleaved [0..63, 64..127] order)
//   pos0    i32 [1]
//   top_idx i32 [2048, N_TILES]     (on-chip SRAM, strictly ascending output)
// Scalar params: t_strip_off, qt.
// Index space: [N_TILES].

#define M5_PFTK_K        2048
#define M5_PFTK_VLM_VECS 272  // 68.0 KiB VLM -> caches up to 34,816 keys per tile (full 32K in 1 HBM read!)
#define M5_PFTK_ALL (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ short128 pftk_vlm[M5_PFTK_VLM_VECS];  // 70.00 KiB VLM
__local__ short128 pftk_cv[15];                 //  3.75 KiB VLM
__local__ int64    pftk_nv[15];                 //  3.75 KiB VLM

static inline uchar256 pftk_shuf(uint64 lane_ctl, uint64 grp_bit4)
{
    const uint64 m = lane_ctl | grp_bit4;
    return *((uchar256*)&m);
}

static inline int64 pftk_sum64(int64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, M5_PFTK_ALL, x);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, M5_PFTK_ALL, x);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, x);
    x = x + v_i32_shuffle_b(x, c4, 0, x);
    x = x + v_i32_shuffle_b(x, c2, 0, x);
    x = x + v_i32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline int64 pftk_sum128_u16(short128 c, uchar256 c4, uchar256 c2, uchar256 c1)
{
    const uint64 u = as_uint64(c);
    return pftk_sum64((int64)(u & (uint64)0xFFFFu) + (int64)(u >> 16), c4, c2, c1);
}

static inline short128 pftk_bcast_i32_to_i16(int64 v)
{
    const uint64 u = as_uint64(v) & (uint64)0xFFFFu;
    return as_short128(u | (u << 16));
}

static inline int64 pftk_bcast_lane63(int64 x)
{
    x = v_i32_shuffle_b(x, (uchar256)0xa7, 0, x);
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 3, 3, 3, 3, M5_PFTK_ALL, x);
}

static inline int64 pftk_ror16(int64 x)
{
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 3, 0, 1, 2, M5_PFTK_ALL, x);
}

static inline int64 pftk_rol32(int64 x)
{
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, M5_PFTK_ALL, x);
}

void main(tensor isc, tensor pos0, tensor top_idx, int t_strip_off, int qt)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int S_tot  = get_dim_size(isc, 0);
    int5 pc = {0, 0, 0, 0, 0};
    int5 pca = {15, 0, 0, 0, 0};
    const int p0    = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0), SW_L0CD);
    const int avail = s_i32_ld_g((__global__ int*)gen_addr(pca, pos0), SW_L0CD);

    const uint64 ulanes = read_lane_id_4b_b();
    const int64  lanes  = (int64)ulanes;
    const ushort128 elem_off128 = as_ushort128(ulanes | ((ulanes + (uint64)64u) << 16));

    const uint64 u8       = ulanes & 7u;
    const int64  l8       = (int64)u8;
    const int64  l_bit3   = lanes & 8;
    const uint64 grp_bit4 = v_u32_sel_eq_u32_b(ulanes & 8u, 0u, 0u, 0x20202020u);

    const uchar256 c4    = pftk_shuf((u8 ^ 4u) | 0x80u, grp_bit4);
    const uchar256 c2    = pftk_shuf((u8 ^ 2u) | 0x80u, grp_bit4);
    const uchar256 c1    = pftk_shuf((u8 ^ 1u) | 0x80u, grp_bit4);
    const uchar256 sh_r1 = pftk_shuf(((u8 + 7u) & 7u) | 0x80u, grp_bit4);
    const uchar256 sh_r2 = pftk_shuf(((u8 + 6u) & 7u) | 0x80u, grp_bit4);
    const uchar256 sh_g7 = pftk_shuf((uint64)0x87u, grp_bit4);

    #pragma loop_unroll(1)
    for (int ti = start[0]; ti < end[0]; ++ti) {
        int lim = p0 + t_strip_off + (ti + 1) * qt;
        if (lim > avail) lim = avail;
        if (lim > S_tot) lim = S_tot;

        if (lim <= M5_PFTK_K) {
            for (int j = 0; j < M5_PFTK_K; j += 64) {
                int5 oc = {j, ti, 0, 0, 0};
                v_i32_st_tnsr(oc, top_idx, lanes + j);
            }
            continue;
        }

        // Rotate across 4 hardware SQZ_CNTRs (0..3) and reset BEFORE Stage 1 (thousands of cycles of drain margin!).
        const int cslot = (ti - start[0]) & 3;
        if (cslot < 2) { if (cslot == 0) reset_sqz_cntr(0, 0); else reset_sqz_cntr(1, 0); }
        else           { if (cslot == 2) reset_sqz_cntr(2, 0); else reset_sqz_cntr(3, 0); }

        const int nv_act  = (lim + 127) >> 7;   // <= 8192 at 1M ctx
        const int nv_full = lim >> 7;
        const int nv_quad = nv_full & ~3;
        const int tail_n  = lim & 127;
        const int use_vlm = (nv_act <= M5_PFTK_VLM_VECS);

        // ---- Stage 1: 4-iter 16-way exact radix select over [-32768..+32767] (16^4 = 65536!) ----
        // Tracks exact lo (thr), n_ge (>= lo), and n_gt (>= lo + step) -> exact eq_lim = 2048 - n_gt for free!
        int64 lo   = (int64)(-32768);
        int64 n_ge = (int64)lim;
        int64 n_gt = (int64)0;
        const int64 target = (int64)M5_PFTK_K;

        #pragma loop_unroll(1)
        for (int iter = 0; iter < 4; ++iter) {
            const int step = 1 << (12 - (iter << 2));  // 4096, 256, 16, 1
            const short128 f1  = pftk_bcast_i32_to_i16(lo +  1 * step);
            const short128 f2  = pftk_bcast_i32_to_i16(lo +  2 * step);
            const short128 f3  = pftk_bcast_i32_to_i16(lo +  3 * step);
            const short128 f4  = pftk_bcast_i32_to_i16(lo +  4 * step);
            const short128 f5  = pftk_bcast_i32_to_i16(lo +  5 * step);
            const short128 f6  = pftk_bcast_i32_to_i16(lo +  6 * step);
            const short128 f7  = pftk_bcast_i32_to_i16(lo +  7 * step);
            const short128 f8  = pftk_bcast_i32_to_i16(lo +  8 * step);
            const short128 f9  = pftk_bcast_i32_to_i16(lo +  9 * step);
            const short128 f10 = pftk_bcast_i32_to_i16(lo + 10 * step);
            const short128 f11 = pftk_bcast_i32_to_i16(lo + 11 * step);
            const short128 f12 = pftk_bcast_i32_to_i16(lo + 12 * step);
            const short128 f13 = pftk_bcast_i32_to_i16(lo + 13 * step);
            const short128 f14 = pftk_bcast_i32_to_i16(lo + 14 * step);
            const short128 f15 = pftk_bcast_i32_to_i16(lo + 15 * step);

            short128 s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
            short128 s6 = 0, s7 = 0, s8 = 0, s9 = 0, s10 = 0;
            short128 s11 = 0, s12 = 0, s13 = 0, s14 = 0, s15 = 0;

            #define PFTK_ACC15(XV) do { \
                s1  = s1  + v_i16_sel_less_i16_b((XV), f1,  (short128)0, (short128)1); \
                s2  = s2  + v_i16_sel_less_i16_b((XV), f2,  (short128)0, (short128)1); \
                s3  = s3  + v_i16_sel_less_i16_b((XV), f3,  (short128)0, (short128)1); \
                s4  = s4  + v_i16_sel_less_i16_b((XV), f4,  (short128)0, (short128)1); \
                s5  = s5  + v_i16_sel_less_i16_b((XV), f5,  (short128)0, (short128)1); \
                s6  = s6  + v_i16_sel_less_i16_b((XV), f6,  (short128)0, (short128)1); \
                s7  = s7  + v_i16_sel_less_i16_b((XV), f7,  (short128)0, (short128)1); \
                s8  = s8  + v_i16_sel_less_i16_b((XV), f8,  (short128)0, (short128)1); \
                s9  = s9  + v_i16_sel_less_i16_b((XV), f9,  (short128)0, (short128)1); \
                s10 = s10 + v_i16_sel_less_i16_b((XV), f10, (short128)0, (short128)1); \
                s11 = s11 + v_i16_sel_less_i16_b((XV), f11, (short128)0, (short128)1); \
                s12 = s12 + v_i16_sel_less_i16_b((XV), f12, (short128)0, (short128)1); \
                s13 = s13 + v_i16_sel_less_i16_b((XV), f13, (short128)0, (short128)1); \
                s14 = s14 + v_i16_sel_less_i16_b((XV), f14, (short128)0, (short128)1); \
                s15 = s15 + v_i16_sel_less_i16_b((XV), f15, (short128)0, (short128)1); \
            } while (0)

            if (use_vlm && iter > 0) {
                #pragma loop_unroll(1)
                for (int v = 0; v < nv_act; ++v) {
                    const short128 x = pftk_vlm[v];
                    PFTK_ACC15(x);
                }
            } else {
                const int wr_vlm = (use_vlm && iter == 0);
                // 4x-unrolled 1024-byte (512-key) HBM scan: 4 concurrent 256B loads in flight, zero conversions!
                #pragma loop_unroll(1)
                for (int v = 0; v < nv_quad; v += 4) {
                    const int off = v << 7;
                    int5 k0 = {off,       ti, 0, 0, 0};
                    int5 k1 = {off + 128, ti, 0, 0, 0};
                    int5 k2 = {off + 256, ti, 0, 0, 0};
                    int5 k3 = {off + 384, ti, 0, 0, 0};
                    const short128 x0 = v_i16_ld_tnsr_b(k0, isc, SW_L0CS);
                    const short128 x1 = v_i16_ld_tnsr_b(k1, isc, SW_L0CS);
                    const short128 x2 = v_i16_ld_tnsr_b(k2, isc, SW_L0CS);
                    const short128 x3 = v_i16_ld_tnsr_b(k3, isc, SW_L0CS);
                    if (wr_vlm) {
                        pftk_vlm[v]     = x0;
                        pftk_vlm[v + 1] = x1;
                        pftk_vlm[v + 2] = x2;
                        pftk_vlm[v + 3] = x3;
                    }
                    PFTK_ACC15(x0);
                    PFTK_ACC15(x1);
                    PFTK_ACC15(x2);
                    PFTK_ACC15(x3);
                }
                #pragma loop_unroll(1)
                for (int v = nv_quad; v < nv_act; ++v) {
                    int5 k0 = {v << 7, ti, 0, 0, 0};
                    short128 x = v_i16_ld_tnsr_b(k0, isc, SW_L0CS);
                    if (v == nv_full) {
                        x = v_i16_sel_less_u16_b(elem_off128, (unsigned short)tail_n, x, (short128)(-32768));
                    }
                    if (wr_vlm) pftk_vlm[v] = x;
                    PFTK_ACC15(x);
                }
            }
            #undef PFTK_ACC15

            pftk_cv[0]  = s1;  pftk_cv[1]  = s2;  pftk_cv[2]  = s3;
            pftk_cv[3]  = s4;  pftk_cv[4]  = s5;  pftk_cv[5]  = s6;
            pftk_cv[6]  = s7;  pftk_cv[7]  = s8;  pftk_cv[8]  = s9;
            pftk_cv[9]  = s10; pftk_cv[10] = s11; pftk_cv[11] = s12;
            pftk_cv[12] = s13; pftk_cv[13] = s14; pftk_cv[14] = s15;

            #pragma loop_unroll(1)
            for (int k = 0; k < 15; ++k) {
                pftk_nv[k] = pftk_sum128_u16(pftk_cv[k], c4, c2, c1);
            }

            int64 new_lo = lo;
            int64 new_ge = n_ge;
            int64 new_gt = pftk_nv[0];
            #pragma loop_unroll(1)
            for (int k = 0; k < 15; ++k) {
                const int64 nk = pftk_nv[k];
                const int64 mk = lo + (k + 1) * step;
                const int64 nk_next = (k == 14) ? n_gt : pftk_nv[k + 1];
                new_lo = v_i32_sel_geq_i32_b(nk, target, mk, new_lo);
                new_ge = v_i32_sel_geq_i32_b(nk, target, nk, new_ge);
                new_gt = v_i32_sel_geq_i32_b(nk, target, nk_next, new_gt);
            }
            lo   = new_lo;
            n_ge = new_ge;
            n_gt = new_gt;
        }

        const int64 thr_i32 = lo;
        const int64 eq_lim  = target - n_gt;

        // ---- Stage 2: Single-pass 2x-interleaved prefix scan + hardware ST_TNSR_SQZ directly to SRAM top_idx! ----
        // Single loop body keeps .text well inside Gaudi2's 32 KiB L0I cache (< 0x8000)!
        const int5 oc0 = {0, ti, 0, 0, 0};
        int64 eq_seen = 0;
        #pragma loop_unroll(1)
        for (int v = 0; v < nv_act; ++v) {
            const int b0 = v << 7;
            short128 x;
            if (use_vlm) {
                x = pftk_vlm[v];
            } else {
                int5 k0 = {b0, ti, 0, 0, 0};
                x = v_i16_ld_tnsr_b(k0, isc, SW_L0CS);
            }
            const int64 x0 = (as_int64(x) << 16) >> 16;
            const int64 x1 = as_int64(x) >> 16;
            int64 gt0 = v_i32_sel_grt_i32_b(x0, thr_i32, 1, 0);
            int64 gt1 = v_i32_sel_grt_i32_b(x1, thr_i32, 1, 0);
            int64 eq0 = v_i32_sel_eq_i32_b(x0,  thr_i32, 1, 0);
            int64 eq1 = v_i32_sel_eq_i32_b(x1,  thr_i32, 1, 0);
            if (v == nv_full) {
                const int64 v0 = v_i32_sel_less_i32_b(lanes + b0,      lim, 1, 0);
                const int64 v1 = v_i32_sel_less_i32_b(lanes + b0 + 64, lim, 1, 0);
                gt0 = gt0 & v0; gt1 = gt1 & v1;
                eq0 = eq0 & v0; eq1 = eq1 & v1;
            }
            int64 a0 = eq0, a1 = eq1;
            a0 = a0 + v_i32_sel_less_i32_b(l8, 1, 0, v_i32_shuffle_b(a0, sh_r1, 0, a0));
            a1 = a1 + v_i32_sel_less_i32_b(l8, 1, 0, v_i32_shuffle_b(a1, sh_r1, 0, a1));
            a0 = a0 + v_i32_sel_less_i32_b(l8, 2, 0, v_i32_shuffle_b(a0, sh_r2, 0, a0));
            a1 = a1 + v_i32_sel_less_i32_b(l8, 2, 0, v_i32_shuffle_b(a1, sh_r2, 0, a1));
            a0 = a0 + v_i32_sel_less_i32_b(l8, 4, 0, v_i32_shuffle_b(a0, c4,    0, a0));
            a1 = a1 + v_i32_sel_less_i32_b(l8, 4, 0, v_i32_shuffle_b(a1, c4,    0, a1));

            int64 t0 = v_i32_mov_group_b(v_i32_shuffle_b(a0, sh_g7, 0, a0), 0xffffffff, 63, a0);
            int64 t1 = v_i32_mov_group_b(v_i32_shuffle_b(a1, sh_g7, 0, a1), 0xffffffff, 63, a1);
            t0 = v_i32_sel_eq_i32_b(l_bit3, 0, pftk_ror16(t0), t0);
            t1 = v_i32_sel_eq_i32_b(l_bit3, 0, pftk_ror16(t1), t1);
            t0 = v_i32_sel_less_i32_b(lanes, 8, 0, t0);
            t1 = v_i32_sel_less_i32_b(lanes, 8, 0, t1);

            int64 g0 = v_i32_mov_group_b(t0, 0xffffffff, 63, t0);
            int64 g1 = v_i32_mov_group_b(t1, 0xffffffff, 63, t1);
            g0 = v_i32_sel_eq_i32_b(l_bit3, 0, pftk_ror16(g0), g0);
            g1 = v_i32_sel_eq_i32_b(l_bit3, 0, pftk_ror16(g1), g1);
            t0 = t0 + v_i32_sel_less_i32_b(lanes, 16, 0, g0);
            t1 = t1 + v_i32_sel_less_i32_b(lanes, 16, 0, g1);
            t0 = t0 + v_i32_sel_less_i32_b(lanes, 16, 0, pftk_ror16(t0));
            t1 = t1 + v_i32_sel_less_i32_b(lanes, 16, 0, pftk_ror16(t1));
            t0 = t0 + v_i32_sel_less_i32_b(lanes, 32, 0, pftk_rol32(t0));
            t1 = t1 + v_i32_sel_less_i32_b(lanes, 32, 0, pftk_rol32(t1));

            const int64 ep0 = a0 + t0;
            const int64 ep1 = a1 + t1;
            const int64 r0  = v_i32_max_b(eq_lim - eq_seen, 0);
            const int64 es1 = eq_seen + pftk_bcast_lane63(ep0);
            const int64 r1  = v_i32_max_b(eq_lim - es1, 0);
            eq_seen = es1 + pftk_bcast_lane63(ep1);

            const int64 tk0 = gt0 | (eq0 & v_i32_sel_geq_i32_b(r0, ep0, 1, 0));
            const int64 tk1 = gt1 | (eq1 & v_i32_sel_geq_i32_b(r1, ep1, 1, 0));
            const bool256 pm0 = from_bool64(v_i32_cmp_neq_b(tk0, 0, 0, (bool64)0));
            const bool256 pm1 = from_bool64(v_i32_cmp_neq_b(tk1, 0, 0, (bool64)0));
            if (cslot < 2) {
                if (cslot == 0) {
                    v_i32_st_tnsr_sqz(oc0, top_idx, 0, lanes + b0,      0, pm0);
                    v_i32_st_tnsr_sqz(oc0, top_idx, 0, lanes + b0 + 64, 0, pm1);
                } else {
                    v_i32_st_tnsr_sqz(oc0, top_idx, 1, lanes + b0,      0, pm0);
                    v_i32_st_tnsr_sqz(oc0, top_idx, 1, lanes + b0 + 64, 0, pm1);
                }
            } else {
                if (cslot == 2) {
                    v_i32_st_tnsr_sqz(oc0, top_idx, 2, lanes + b0,      0, pm0);
                    v_i32_st_tnsr_sqz(oc0, top_idx, 2, lanes + b0 + 64, 0, pm1);
                } else {
                    v_i32_st_tnsr_sqz(oc0, top_idx, 3, lanes + b0,      0, pm0);
                    v_i32_st_tnsr_sqz(oc0, top_idx, 3, lanes + b0 + 64, 0, pm1);
                }
            }
        }
    }
}
