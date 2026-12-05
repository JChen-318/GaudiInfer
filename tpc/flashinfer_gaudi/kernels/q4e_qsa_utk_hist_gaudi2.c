// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp 24-TPC Parallel Radix QSA Union Top-507 — Stage 1: 16x-Finer 11-bit Histogram + 128-Entry Super-Hist (V5).
//   - Strictly monotonic 11-bit bin mapping covering [2^-15, 129024) with 6 mantissa bits (16x fewer ties!).
//   - Emits 128-entry 16-bin super-histogram at hist[2048..2175, p] + {sup_lo, sup_hi} at hist[2176..2177, p].
//   - Emits active 64-bin blocks via 256B-aligned v_i32_st_tnsr -> ZERO cache_flush() stall!
// Tensors (dim 0 fastest):
//   bsc_max  f32 [NB, 1]
//   pos0     i32 [1]
//   hist     i32 [2240, 24]   (bins 0..2047; [2048..2175]=super16[0..127]; [2176]=sup_lo, [2177]=sup_hi; 256B-aligned rows)
// Index space: [24]. Params: none.

__local__ int uh_hist[2048];
__local__ int uh_sup[128];

static inline int uh_bin_from_u(unsigned u) {
    // Positive normal floats in [2^-15, 129024): u in [0x38000000, 0x47FC0000) -> bin 1..2046
    // Negative, -0, +0, subnormal, < 2^-15 -> bin 0; >= 129024 -> bin 2047.
    const unsigned d = u - 0x38000000u;
    if (d < 0x0FFC0000u) return (int)(d >> 17) + 1;
    return ((int)u >= (int)0x47FC0000u) ? 2047 : 0;
}

void main(tensor bsc_max, tensor pos0, tensor hist)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int K_U = 507;
    const int NB  = get_dim_size(bsc_max, 0);
    const int64 ilanes = (int64)read_lane_id_4b_b();

    int5 pc = {0, 0, 0, 0, 0};
    int nb_pref = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0)) >> 2;
    if (nb_pref > NB) nb_pref = NB;
    if (nb_pref <= K_U) return;

    const int per = (nb_pref + 23) / 24;

    for (int p = start[0]; p < end[0]; ++p) {
        const int i0 = p * per;
        int i1 = i0 + per;
        if (i1 > nb_pref) i1 = nb_pref;
        if (i0 >= i1) {
            int64 vm = 0;
            vm = v_i32_sel_eq_i32_b(ilanes, 0, 128, vm);
            vm = v_i32_sel_eq_i32_b(ilanes, 1, -1,  vm);
            int5 mc = {2176, p, 0, 0, 0};
            v_i32_st_tnsr(mc, hist, vm);
            continue;
        }

        #pragma loop_unroll(8)
        for (int b = 0; b < 2048; ++b) uh_hist[b] = 0;

        for (int pf = i0; pf < i1 && pf < i0 + 128; pf += 32) {
            int5 pfc = {pf, 0, 0, 0, 0};
            prefetch((__global__ void*)gen_addr(pfc, bsc_max));
        }

        int b_min = 2047, b_max = 0;
        int i = i0;
        #pragma loop_unroll(1)
        for (; i + 4 <= i1; i += 4) {
            if (((i - i0) & 31) == 0 && i + 128 < i1) {
                int5 pfc = {i + 128, 0, 0, 0, 0};
                prefetch((__global__ void*)gen_addr(pfc, bsc_max));
            }
            int5 bc0 = {i,     0, 0, 0, 0};
            int5 bc1 = {i + 1, 0, 0, 0, 0};
            int5 bc2 = {i + 2, 0, 0, 0, 0};
            int5 bc3 = {i + 3, 0, 0, 0, 0};
            const unsigned u0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(bc0, bsc_max));
            const unsigned u1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(bc1, bsc_max));
            const unsigned u2 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(bc2, bsc_max));
            const unsigned u3 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(bc3, bsc_max));
            const int b0 = uh_bin_from_u(u0);
            const int b1 = uh_bin_from_u(u1);
            const int b2 = uh_bin_from_u(u2);
            const int b3 = uh_bin_from_u(u3);
            uh_hist[b0] = uh_hist[b0] + 1;
            uh_hist[b1] = uh_hist[b1] + 1;
            uh_hist[b2] = uh_hist[b2] + 1;
            uh_hist[b3] = uh_hist[b3] + 1;
            int lo = b0 < b1 ? b0 : b1, hi = b0 > b1 ? b0 : b1;
            if (b2 < lo) lo = b2;
            if (b2 > hi) hi = b2;
            if (b3 < lo) lo = b3;
            if (b3 > hi) hi = b3;
            if (lo < b_min) b_min = lo;
            if (hi > b_max) b_max = hi;
        }
        for (; i < i1; ++i) {
            int5 bc = {i, 0, 0, 0, 0};
            const int bin = uh_bin_from_u((unsigned)s_i32_ld_g((__global__ int*)gen_addr(bc, bsc_max)));
            uh_hist[bin] = uh_hist[bin] + 1;
            if (bin < b_min) b_min = bin;
            if (bin > b_max) b_max = bin;
        }

        // Exact lower-bound pruning at 64-bin vector granularity while computing 16-bin super-bins!
        const int blk_min = b_min >> 6;
        const int blk_hi  = b_max >> 6;
        int blk_lo = blk_min;
        int cum_p = 0;
        const int need_prune = (i1 - i0 >= K_U);
        #pragma loop_unroll(1)
        for (int blk = blk_hi; blk >= blk_min; --blk) {
            const int base = blk << 6;
            int64 v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            int s_blk = 0;
            #pragma loop_unroll(1)
            for (int q = 0; q < 4; ++q) {
                const int qb = base + (q << 4);
                int sq = 0;
                #pragma loop_unroll(1)
                for (int k = 0; k < 16; k += 4) {
                    const int h0 = uh_hist[qb + k];
                    const int h1 = uh_hist[qb + k + 1];
                    const int h2 = uh_hist[qb + k + 2];
                    const int h3 = uh_hist[qb + k + 3];
                    sq += (h0 + h1) + (h2 + h3);
                    const int l = (q << 4) + k;
                    v0 = v_i32_sel_eq_i32_b(ilanes, l,     h0, v0);
                    v1 = v_i32_sel_eq_i32_b(ilanes, l + 1, h1, v1);
                    v2 = v_i32_sel_eq_i32_b(ilanes, l + 2, h2, v2);
                    v3 = v_i32_sel_eq_i32_b(ilanes, l + 3, h3, v3);
                }
                uh_sup[(blk << 2) + q] = sq;
                s_blk += sq;
            }
            int5 hc = {base, p, 0, 0, 0};
            v_i32_st_tnsr(hc, hist, (v0 | v1) | (v2 | v3));
            cum_p += s_blk;
            if (need_prune && cum_p >= K_U) {
                blk_lo = blk;
                break;
            }
        }

        int sup_hi = b_max >> 4;
        int sup_lo = blk_lo << 2;
        if (sup_lo < (b_min >> 4)) sup_lo = b_min >> 4;
        if (need_prune) {
            int cp2 = 0;
            for (int s = sup_hi; s >= sup_lo; --s) {
                cp2 += uh_sup[s];
                if (cp2 >= K_U) { sup_lo = s; break; }
            }
        }

        const int sv_lo = sup_lo >> 6;
        const int sv_hi = sup_hi >> 6;
        for (int sv = sv_lo; sv <= sv_hi; ++sv) {
            const int sbase = sv << 6;
            int l0 = sup_lo - sbase; if (l0 < 0) l0 = 0;
            int l1 = sup_hi - sbase; if (l1 > 63) l1 = 63;
            int64 vs0 = 0, vs1 = 0;
            #pragma loop_unroll(1)
            for (int l = l0; l <= l1; ++l) {
                if (l & 1) vs1 = v_i32_sel_eq_i32_b(ilanes, l, uh_sup[sbase + l], vs1);
                else       vs0 = v_i32_sel_eq_i32_b(ilanes, l, uh_sup[sbase + l], vs0);
            }
            int5 sc = {2048 + sbase, p, 0, 0, 0};
            v_i32_st_tnsr(sc, hist, vs0 | vs1);
        }
        int64 vm = 0;
        vm = v_i32_sel_eq_i32_b(ilanes, 0, sup_lo, vm);
        vm = v_i32_sel_eq_i32_b(ilanes, 1, sup_hi, vm);
        int5 mc = {2176, p, 0, 0, 0};
        v_i32_st_tnsr(mc, hist, vm);
    }
}
