// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe 24-TPC Parallel Radix QSA T=1/MTP Top-512 — Stage 2: O(1) Top-Down 2-Level Super-Hist Reduction.
// Tensors (dim 0 fastest):
//   hist   i32 [2240, 24]
//   pos0   i32 [1]
//   meta   i32 [128]   ([0]=B*, [1]=n_gt, [2]=cnt_eq, [3]=nb_pref, [4]=all_eq, [8..31]=cnt_gt, [32..55]=off_gt, [64..87]=cnt_eq_p, [88..111]=off_eq)
// Index space: [1]. Params: NB (i32).

__local__ int tkr_sup_sum[16];
__local__ int tkr_sup_row[24 * 16];
__local__ int tkr_bin_sum[16];
__local__ int tkr_bin_row[24 * 16];

void main(tensor hist, tensor pos0, tensor meta, int NB)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int K_U = 512;
    const int64 ilanes = (int64)read_lane_id_4b_b();

    int5 pc = {0, 0, 0, 0, 0};
    int nb_pref = (s_i32_ld_g((__global__ int*)gen_addr(pc, pos0)) + 1) >> 2;
    if (nb_pref > NB) nb_pref = NB;

    if (nb_pref <= K_U) {
        int64 m0 = v_i32_sel_eq_i32_b(ilanes, 3, nb_pref, 0);
        int5 mc0 = {0, 0, 0, 0, 0};  v_i32_st_tnsr(mc0, meta, m0);
        int5 mc1 = {64, 0, 0, 0, 0}; v_i32_st_tnsr(mc1, meta, (int64)0);
        return;
    }

    for (int p = 0; p < 24; ++p) {
        int5 mc0 = {2176, p, 0, 0, 0};
        prefetch((__global__ void*)gen_addr(mc0, hist));
    }

    int sup_lo[24], sup_hi[24], cnt_gt[24], cnt_eq[24];
    int g_lo = 127, g_hi = 0;
    int tot_zero = 0;
    #pragma loop_unroll(1)
    for (int p = 0; p < 24; ++p) {
        int5 rc = {2176, p, 0, 0, 0};
        const int lo = s_i32_ld_g((__global__ int*)gen_addr(rc, hist));
        rc[0] = 2177;
        const int hi = s_i32_ld_g((__global__ int*)gen_addr(rc, hist));
        sup_lo[p] = lo;
        sup_hi[p] = hi;
        cnt_gt[p] = 0;
        cnt_eq[p] = 0;
        if (lo <= hi) {
            rc[0] = 2178;
            tot_zero += s_i32_ld_g((__global__ int*)gen_addr(rc, hist));
            if (lo < g_lo) g_lo = lo;
            if (hi > g_hi) g_hi = hi;
        }
    }

    int cum = 0;
    int sup_star = g_lo;
    int p_lo[24], p_hi[24], p_sum[24];
    #pragma loop_unroll(1)
    for (int s_hi = g_hi; s_hi >= g_lo; s_hi -= 16) {
        int s_lo = s_hi - 15;
        if (s_lo < g_lo) s_lo = g_lo;
        const int slen = s_hi - s_lo + 1;
        #pragma loop_unroll(8)
        for (int k = 0; k < 16; ++k) tkr_sup_sum[k] = 0;

        for (int p = 0; p < 24; ++p) {
            int lo = sup_lo[p]; if (lo < s_lo) lo = s_lo;
            int hi = sup_hi[p]; if (hi > s_hi) hi = s_hi;
            p_lo[p] = lo; p_hi[p] = hi;
            if (lo <= hi) {
                int5 sc = {2048 + lo, p, 0, 0, 0};
                prefetch((__global__ void*)gen_addr(sc, hist));
            }
        }
        int chk_tot = 0;
        #pragma loop_unroll(1)
        for (int p = 0; p < 24; ++p) {
            const int lo = p_lo[p], hi = p_hi[p];
            int ps = 0;
            if (lo <= hi) {
                const int rbase = p << 4;
                #pragma loop_unroll(1)
                for (int s = lo; s <= hi; ++s) {
                    int5 sc = {2048 + s, p, 0, 0, 0};
                    const int v = s_i32_ld_g((__global__ int*)gen_addr(sc, hist));
                    const int k = s - s_lo;
                    tkr_sup_row[rbase + k] = v;
                    tkr_sup_sum[k] = tkr_sup_sum[k] + v;
                    ps += v;
                }
            }
            p_sum[p] = ps;
            chk_tot += ps;
        }
        if (cum + chk_tot < K_U) {
            cum += chk_tot;
            for (int p = 0; p < 24; ++p) cnt_gt[p] += p_sum[p];
            continue;
        }
        int sk_star = 0;
        for (int k = slen - 1; k >= 0; --k) {
            const int ss = tkr_sup_sum[k];
            if (cum + ss >= K_U) {
                sk_star = k;
                sup_star = s_lo + k;
                break;
            }
            cum += ss;
        }
        for (int p = 0; p < 24; ++p) {
            if (p_lo[p] <= p_hi[p]) {
                const int rbase = p << 4;
                const int k0 = p_lo[p] - s_lo;
                const int k1 = p_hi[p] - s_lo;
                int ks = sk_star + 1;
                if (ks < k0) ks = k0;
                int add = 0;
                for (int kk = ks; kk <= k1; ++kk) add += tkr_sup_row[rbase + kk];
                cnt_gt[p] += add;
            }
        }
        break;
    }

    const int base = sup_star << 4;
    for (int p = 0; p < 24; ++p) {
        if (sup_star >= sup_lo[p] && sup_star <= sup_hi[p]) {
            int5 hc = {base, p, 0, 0, 0};
            prefetch((__global__ void*)gen_addr(hc, hist));
        }
    }
    #pragma loop_unroll(8)
    for (int k = 0; k < 16; ++k) tkr_bin_sum[k] = 0;

    #pragma loop_unroll(1)
    for (int p = 0; p < 24; ++p) {
        if (sup_star < sup_lo[p] || sup_star > sup_hi[p]) continue;
        const int rbase = p << 4;
        #pragma loop_unroll(4)
        for (int k = 0; k < 16; ++k) {
            int5 hc = {base + k, p, 0, 0, 0};
            const int v = s_i32_ld_g((__global__ int*)gen_addr(hc, hist));
            tkr_bin_row[rbase + k] = v;
            tkr_bin_sum[k] = tkr_bin_sum[k] + v;
        }
    }

    int k_star = 0, b_sum_star = 0;
    for (int k = 15; k >= 0; --k) {
        const int bs = tkr_bin_sum[k];
        if (cum + bs >= K_U) {
            k_star = k;
            b_sum_star = bs;
            break;
        }
        cum += bs;
    }
    const int b_star = base + k_star;

    for (int p = 0; p < 24; ++p) {
        if (sup_star < sup_lo[p] || sup_star > sup_hi[p]) continue;
        const int rbase = p << 4;
        cnt_eq[p] = tkr_bin_row[rbase + k_star];
        int add = 0;
        for (int kk = k_star + 1; kk < 16; ++kk) add += tkr_bin_row[rbase + kk];
        cnt_gt[p] += add;
    }

    // Exact bin-0 all-+0.0f cap: when b_star==0 and EVERY bin-0 element is exact +0.0f (ReLU>=0 guarantees this!),
    // cap cand_eq to the first (K_U - cum) <= 512 elements -> O(512) scatter & merge even with 262K zeros!
    int b0_zcap = 0;
    if (b_star == 0 && tot_zero == b_sum_star) {
        b0_zcap = 1;
        int rem_cap = K_U - cum;
        if (rem_cap < 0) rem_cap = 0;
        int cap_tot = 0;
        for (int p = 0; p < 24; ++p) {
            int tp = cnt_eq[p] < rem_cap ? cnt_eq[p] : rem_cap;
            cnt_eq[p] = tp;
            rem_cap -= tp;
            cap_tot += tp;
        }
        b_sum_star = cap_tot;
    }

    int64 m0a = 0, m0b = 0, m1a = 0, m1b = 0;
    m0a = v_i32_sel_eq_i32_b(ilanes, 0, b_star,     m0a);
    m0b = v_i32_sel_eq_i32_b(ilanes, 1, cum,        m0b);
    m0a = v_i32_sel_eq_i32_b(ilanes, 2, b_sum_star, m0a);
    m0b = v_i32_sel_eq_i32_b(ilanes, 3, nb_pref,    m0b);
    m0a = v_i32_sel_eq_i32_b(ilanes, 4, b0_zcap,    m0a);

    int cur_ogt = 0, cur_oeq = 0;
    for (int p = 0; p < 24; ++p) {
        m0a = v_i32_sel_eq_i32_b(ilanes,  8 + p, cnt_gt[p], m0a);
        m0b = v_i32_sel_eq_i32_b(ilanes, 32 + p, cur_ogt,   m0b);
        m1a = v_i32_sel_eq_i32_b(ilanes,      p, cnt_eq[p], m1a);
        m1b = v_i32_sel_eq_i32_b(ilanes, 24 + p, cur_oeq,   m1b);
        cur_ogt += (cnt_gt[p] + 63) & ~63;
        cur_oeq += (cnt_eq[p] + 63) & ~63;
    }
    int5 mc0 = {0, 0, 0, 0, 0};  v_i32_st_tnsr(mc0, meta, m0a | m0b);
    int5 mc1 = {64, 0, 0, 0, 0}; v_i32_st_tnsr(mc1, meta, m1a | m1b);
}
