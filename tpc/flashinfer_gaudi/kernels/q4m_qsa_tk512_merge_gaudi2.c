// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe 24-TPC Parallel Radix QSA T=1/MTP Top-512 — Stage 4: Fast SLM Rank / 6+6+5 Radix Finish & Vector SRAM Emit.
//   - Fast Path 0 (nb_pref <= 512 || all_eq): O(1) vector emit [0..511]!
//   - Fast Path A (cnt_eq <= 64): Direct exact SLM rank-select + bulk SLM cand_gt merge.
//   - Fast Path B (64 < cnt_eq <= 512, bin 1..2046): 6+6+5-bit single-read SLM radix + bulk SLM cand_gt.
//   - Large / Edge Fallback: Exact 11+6-bit or 32-bit 11+11+10-bit radix with tie fast-skip -> 100% ULP-exact!
// Tensors (dim 0 fastest):
//   meta         i32 [128]
//   cand_gt      i32 [2048]
//   cand_eq_idx  i32 [264192]
//   cand_eq_ord  i32 [264192]
//   top_b        i32 [512]
// Index space: [1]. Params: none.

__local__ int tkm_hmid[2048];
__local__ int tkm_buf[1024];
__local__ int tkm_out[512];

void main(tensor meta, tensor cand_gt, tensor cand_eq_idx, tensor cand_eq_ord, tensor top_b)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int K_U = 512;
    const int64 ilanes = (int64)read_lane_id_4b_b();

    int5 mc = {3, 0, 0, 0, 0};
    const int nb_pref = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    mc[0] = 4;
    const int b0_zcap = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    if (nb_pref <= K_U) {
        const int lim = (nb_pref < K_U) ? nb_pref : K_U;
        for (int base = 0; base < 512; base += 64) {
            const int64 idx_v = ilanes + base;
            const int64 valid = v_i32_sel_less_i32_b(idx_v, lim, idx_v, 0);
            int5 oc = {base, 0, 0, 0, 0};
            v_i32_st_tnsr(oc, top_b, valid);
        }
        return;
    }

    mc[0] = 0; const int b_star     = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    mc[0] = 1; const int n_gt       = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    mc[0] = 2; const int cnt_eq_tot = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    const int need = K_U - n_gt;

    int cgt_p[24], ogt_p[24], ceq_p[24], oeq_p[24];
    for (int p = 0; p < 24; ++p) {
        mc[0] = 8 + p;  cgt_p[p] = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
        mc[0] = 32 + p; ogt_p[p] = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
        mc[0] = 64 + p; ceq_p[p] = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
        mc[0] = 88 + p; oeq_p[p] = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
        if (ceq_p[p] > 0) {
            int5 ec = {oeq_p[p], 0, 0, 0, 0};
            prefetch((__global__ void*)gen_addr(ec, cand_eq_ord));
            prefetch((__global__ void*)gen_addr(ec, cand_eq_idx));
        }
        if (cgt_p[p] > 0) {
            int5 gc = {ogt_p[p], 0, 0, 0, 0};
            prefetch((__global__ void*)gen_addr(gc, cand_gt));
        }
    }

    int out_pos = 0;
    if (need <= 0) {
        for (int p = 0; p < 24 && out_pos < K_U; ++p) {
            const int c = cgt_p[p];
            const int base = ogt_p[p];
            for (int k = 0; k < c && out_pos < K_U; ++k) {
                int5 gc = {base + k, 0, 0, 0, 0};
                tkm_out[out_pos++] = s_i32_ld_g((__global__ int*)gen_addr(gc, cand_gt));
            }
        }
    } else if (b0_zcap != 0) {
        // Exact O(512) sorted merge of cand_gt (<=511) and capped all-zero cand_eq_idx (==need)!
        int n_g = 0;
        for (int p = 0; p < 24; ++p) {
            const int c = cgt_p[p];
            if (c == 0) continue;
            const int base = ogt_p[p];
            for (int k = 0; k < c && n_g < 512; ++k) {
                int5 gc = {base + k, 0, 0, 0, 0};
                tkm_hmid[n_g++] = s_i32_ld_g((__global__ int*)gen_addr(gc, cand_gt));
            }
        }
        int gi = 0;
        for (int p = 0; p < 24 && out_pos < K_U; ++p) {
            const int c = ceq_p[p];
            if (c == 0) continue;
            const int base = oeq_p[p];
            for (int k = 0; k < c && out_pos < K_U; ++k) {
                int5 ec = {base + k, 0, 0, 0, 0};
                const int e_idx = s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_idx));
                while (gi < n_g && tkm_hmid[gi] < e_idx && out_pos < K_U) tkm_out[out_pos++] = tkm_hmid[gi++];
                if (out_pos < K_U) tkm_out[out_pos++] = e_idx;
            }
        }
        while (gi < n_g && out_pos < K_U) tkm_out[out_pos++] = tkm_hmid[gi++];
    } else if (cnt_eq_tot <= 64) {
        int n_eq = 0;
        for (int p = 0; p < 24; ++p) {
            const int c = ceq_p[p];
            if (c == 0) continue;
            const int base = oeq_p[p];
            #pragma loop_unroll(1)
            for (int k = 0; k < c; ++k) {
                int5 ec = {base + k, 0, 0, 0, 0};
                tkm_buf[n_eq]       = s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_ord));
                tkm_buf[512 + n_eq] = s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_idx));
                ++n_eq;
            }
        }
        int n_g = 0;
        for (int p = 0; p < 24; ++p) {
            const int c = cgt_p[p];
            if (c == 0) continue;
            const int base = ogt_p[p];
            int k = 0;
            #pragma loop_unroll(1)
            for (; k + 4 <= c; k += 4) {
                int5 g0 = {base + k,     0, 0, 0, 0}, g1 = {base + k + 1, 0, 0, 0, 0};
                int5 g2 = {base + k + 2, 0, 0, 0, 0}, g3 = {base + k + 3, 0, 0, 0, 0};
                tkm_hmid[n_g]     = s_i32_ld_g((__global__ int*)gen_addr(g0, cand_gt));
                tkm_hmid[n_g + 1] = s_i32_ld_g((__global__ int*)gen_addr(g1, cand_gt));
                tkm_hmid[n_g + 2] = s_i32_ld_g((__global__ int*)gen_addr(g2, cand_gt));
                tkm_hmid[n_g + 3] = s_i32_ld_g((__global__ int*)gen_addr(g3, cand_gt));
                n_g += 4;
            }
            for (; k < c; ++k) {
                int5 gc = {base + k, 0, 0, 0, 0};
                tkm_hmid[n_g++] = s_i32_ld_g((__global__ int*)gen_addr(gc, cand_gt));
            }
        }
        int gi = 0;
        #pragma loop_unroll(1)
        for (int j = 0; j < n_eq && out_pos < K_U; ++j) {
            const unsigned oj = (unsigned)tkm_buf[j];
            int rank = 0;
            #pragma loop_unroll(1)
            for (int i = 0; i < n_eq; ++i) {
                const unsigned oi = (unsigned)tkm_buf[i];
                if (oi > oj || (oi == oj && i < j)) ++rank;
            }
            if (rank >= need) continue;
            const int e_idx = tkm_buf[512 + j];
            while (gi < n_g && tkm_hmid[gi] < e_idx && out_pos < K_U) tkm_out[out_pos++] = tkm_hmid[gi++];
            if (out_pos < K_U) tkm_out[out_pos++] = e_idx;
        }
        while (gi < n_g && out_pos < K_U) tkm_out[out_pos++] = tkm_hmid[gi++];
    } else if (b_star >= 1 && b_star <= 2046 && cnt_eq_tot <= 512) {
        int h6[64];
        #pragma loop_unroll(8)
        for (int b = 0; b < 64; ++b) h6[b] = 0;

        const unsigned thr_eq = 0xB8000000u + ((unsigned)(b_star - 1) << 17);
        int b1_min = 63, b1_max = 0;
        int n_eq = 0;
        for (int p = 0; p < 24; ++p) {
            const int c = ceq_p[p];
            if (c == 0) continue;
            const int base = oeq_p[p];
            #pragma loop_unroll(1)
            for (int k = 0; k < c; ++k) {
                int5 ec = {base + k, 0, 0, 0, 0};
                const unsigned rem = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_ord)) - thr_eq;
                const int idx      = s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_idx));
                tkm_buf[n_eq]       = (int)rem;
                tkm_buf[512 + n_eq] = idx;
                ++n_eq;
                const int b1 = (int)(rem >> 11);
                h6[b1] = h6[b1] + 1;
                if (b1 < b1_min) b1_min = b1;
                if (b1 > b1_max) b1_max = b1;
            }
        }
        int n_gt1 = 0, b1_star = b1_min;
        for (int b = b1_max; b >= b1_min; --b) {
            const int cb = h6[b];
            if (n_gt1 + cb >= need) { b1_star = b; break; }
            n_gt1 += cb;
        }
        #pragma loop_unroll(8)
        for (int b = 0; b < 64; ++b) h6[b] = 0;
        int b2_min = 63, b2_max = 0;
        #pragma loop_unroll(1)
        for (int j = 0; j < n_eq; ++j) {
            const unsigned rem = (unsigned)tkm_buf[j];
            if ((int)(rem >> 11) == b1_star) {
                const int b2 = (int)((rem >> 5) & 63u);
                h6[b2] = h6[b2] + 1;
                if (b2 < b2_min) b2_min = b2;
                if (b2 > b2_max) b2_max = b2;
            }
        }
        int n_gt2 = 0, b2_star = b2_min;
        const int need2 = need - n_gt1;
        for (int b = b2_max; b >= b2_min; --b) {
            const int cb = h6[b];
            if (n_gt2 + cb >= need2) { b2_star = b; break; }
            n_gt2 += cb;
        }
        #pragma loop_unroll(8)
        for (int b = 0; b < 32; ++b) h6[b] = 0;
        int b3_min = 31, b3_max = 0;
        const unsigned p12 = (((unsigned)b1_star) << 6) | (unsigned)b2_star;
        #pragma loop_unroll(1)
        for (int j = 0; j < n_eq; ++j) {
            const unsigned rem = (unsigned)tkm_buf[j];
            if ((rem >> 5) == p12) {
                const int b3 = (int)(rem & 31u);
                h6[b3] = h6[b3] + 1;
                if (b3 < b3_min) b3_min = b3;
                if (b3 > b3_max) b3_max = b3;
            }
        }
        int n_gt3 = 0, b3_star = b3_min;
        const int need3 = need2 - n_gt2;
        for (int b = b3_max; b >= b3_min; --b) {
            const int cb = h6[b];
            if (n_gt3 + cb >= need3) { b3_star = b; break; }
            n_gt3 += cb;
        }
        const unsigned thr_rem = (p12 << 5) | (unsigned)b3_star;
        int rem_eq = need3 - n_gt3;
        if (rem_eq < 0) rem_eq = 0;

        int n_g = 0;
        for (int p = 0; p < 24; ++p) {
            const int c = cgt_p[p];
            if (c == 0) continue;
            const int base = ogt_p[p];
            int k = 0;
            #pragma loop_unroll(1)
            for (; k + 4 <= c; k += 4) {
                int5 g0 = {base + k,     0, 0, 0, 0}, g1 = {base + k + 1, 0, 0, 0, 0};
                int5 g2 = {base + k + 2, 0, 0, 0, 0}, g3 = {base + k + 3, 0, 0, 0, 0};
                tkm_hmid[n_g]     = s_i32_ld_g((__global__ int*)gen_addr(g0, cand_gt));
                tkm_hmid[n_g + 1] = s_i32_ld_g((__global__ int*)gen_addr(g1, cand_gt));
                tkm_hmid[n_g + 2] = s_i32_ld_g((__global__ int*)gen_addr(g2, cand_gt));
                tkm_hmid[n_g + 3] = s_i32_ld_g((__global__ int*)gen_addr(g3, cand_gt));
                n_g += 4;
            }
            for (; k < c; ++k) {
                int5 gc = {base + k, 0, 0, 0, 0};
                tkm_hmid[n_g++] = s_i32_ld_g((__global__ int*)gen_addr(gc, cand_gt));
            }
        }
        int gi = 0;
        #pragma loop_unroll(1)
        for (int j = 0; j < n_eq && out_pos < K_U; ++j) {
            const unsigned rem = (unsigned)tkm_buf[j];
            int take = 0;
            if (rem > thr_rem) { take = 1; }
            else if (rem == thr_rem && rem_eq > 0) { --rem_eq; take = 1; }
            if (!take) continue;
            const int e_idx = tkm_buf[512 + j];
            while (gi < n_g && tkm_hmid[gi] < e_idx && out_pos < K_U) tkm_out[out_pos++] = tkm_hmid[gi++];
            if (out_pos < K_U) tkm_out[out_pos++] = e_idx;
        }
        while (gi < n_g && out_pos < K_U) tkm_out[out_pos++] = tkm_hmid[gi++];
    } else if (b_star >= 1 && b_star <= 2046) {
        #pragma loop_unroll(8)
        for (int m = 0; m < 2048; ++m) tkm_hmid[m] = 0;
        const unsigned thr_eq = 0xB8000000u + ((unsigned)(b_star - 1) << 17);
        int m_min = 2047, m_max = 0;
        for (int p = 0; p < 24; ++p) {
            const int c = ceq_p[p];
            if (c == 0) continue;
            const int base = oeq_p[p];
            #pragma loop_unroll(1)
            for (int k = 0; k < c; ++k) {
                int5 ec = {base + k, 0, 0, 0, 0};
                const unsigned rem = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_ord)) - thr_eq;
                const int mid = (int)(rem >> 6);
                tkm_hmid[mid] = tkm_hmid[mid] + 1;
                if (mid < m_min) m_min = mid;
                if (mid > m_max) m_max = mid;
            }
        }
        int n_gt_m = 0, m_star = m_min;
        for (int m = m_max; m >= m_min; --m) {
            const int cm = tkm_hmid[m];
            if (n_gt_m + cm >= need) { m_star = m; break; }
            n_gt_m += cm;
        }
        int hlow[64];
        #pragma loop_unroll(8)
        for (int l = 0; l < 64; ++l) hlow[l] = 0;
        int l_min = 63, l_max = 0;
        for (int p = 0; p < 24; ++p) {
            const int c = ceq_p[p];
            if (c == 0) continue;
            const int base = oeq_p[p];
            #pragma loop_unroll(1)
            for (int k = 0; k < c; ++k) {
                int5 ec = {base + k, 0, 0, 0, 0};
                const unsigned rem = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_ord)) - thr_eq;
                if ((int)(rem >> 6) == m_star) {
                    const int low = (int)(rem & 63u);
                    hlow[low] = hlow[low] + 1;
                    if (low < l_min) l_min = low;
                    if (low > l_max) l_max = low;
                }
            }
        }
        int n_gt_l = 0, l_star = l_min;
        const int need_l = need - n_gt_m;
        for (int l = l_max; l >= l_min; --l) {
            const int cl = hlow[l];
            if (n_gt_l + cl >= need_l) { l_star = l; break; }
            n_gt_l += cl;
        }
        const unsigned thr_o = thr_eq + (((unsigned)m_star << 6) | (unsigned)l_star);
        int rem_eq = need - n_gt_m - n_gt_l;
        if (rem_eq < 0) rem_eq = 0;

        int gp = 0, gk = 0;
        while (gp < 24 && gk >= cgt_p[gp]) { ++gp; gk = 0; }
        int cur_g_idx = (gp < 24) ? s_i32_ld_g((__global__ int*)gen_addr((int5){ogt_p[gp] + gk, 0, 0, 0, 0}, cand_gt)) : 0x7fffffff;

        for (int p = 0; p < 24 && out_pos < K_U; ++p) {
            const int c = ceq_p[p];
            if (c == 0) continue;
            const int base = oeq_p[p];
            #pragma loop_unroll(1)
            for (int k = 0; k < c && out_pos < K_U; ++k) {
                int5 ec = {base + k, 0, 0, 0, 0};
                const unsigned o = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_ord));
                int take = 0;
                if (o > thr_o) { take = 1; }
                else if (o == thr_o && rem_eq > 0) { --rem_eq; take = 1; }
                if (!take) continue;
                const int e_idx = s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_idx));
                while (gp < 24 && cur_g_idx < e_idx && out_pos < K_U) {
                    tkm_out[out_pos++] = cur_g_idx;
                    ++gk;
                    while (gp < 24 && gk >= cgt_p[gp]) { ++gp; gk = 0; }
                    cur_g_idx = (gp < 24) ? s_i32_ld_g((__global__ int*)gen_addr((int5){ogt_p[gp] + gk, 0, 0, 0, 0}, cand_gt)) : 0x7fffffff;
                }
                if (out_pos < K_U) tkm_out[out_pos++] = e_idx;
            }
        }
        while (gp < 24 && out_pos < K_U) {
            tkm_out[out_pos++] = cur_g_idx;
            ++gk;
            while (gp < 24 && gk >= cgt_p[gp]) { ++gp; gk = 0; }
            cur_g_idx = (gp < 24) ? s_i32_ld_g((__global__ int*)gen_addr((int5){ogt_p[gp] + gk, 0, 0, 0, 0}, cand_gt)) : 0x7fffffff;
        }
    } else {
        #pragma loop_unroll(8)
        for (int h = 0; h < 2048; ++h) tkm_hmid[h] = 0;
        int h_min = 2047, h_max = 0;
        unsigned o_min = 0xffffffffu, o_max = 0u;
        for (int p = 0; p < 24; ++p) {
            const int c = ceq_p[p];
            if (c == 0) continue;
            const int base = oeq_p[p];
            #pragma loop_unroll(1)
            for (int k = 0; k < c; ++k) {
                int5 ec = {base + k, 0, 0, 0, 0};
                const unsigned o = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_ord));
                if (o < o_min) o_min = o;
                if (o > o_max) o_max = o;
                const int hi = (int)(o >> 21);
                tkm_hmid[hi] = tkm_hmid[hi] + 1;
                if (hi < h_min) h_min = hi;
                if (hi > h_max) h_max = hi;
            }
        }
        unsigned thr_o = o_min;
        int rem_eq = need;
        if (o_min != o_max) {
            int n_gt_h = 0, h_star = h_min;
            for (int h = h_max; h >= h_min; --h) {
                const int ch = tkm_hmid[h];
                if (n_gt_h + ch >= need) { h_star = h; break; }
                n_gt_h += ch;
            }
            #pragma loop_unroll(8)
            for (int m = 0; m < 2048; ++m) tkm_hmid[m] = 0;
            int m_min = 2047, m_max = 0;
            for (int p = 0; p < 24; ++p) {
                const int c = ceq_p[p];
                if (c == 0) continue;
                const int base = oeq_p[p];
                #pragma loop_unroll(1)
                for (int k = 0; k < c; ++k) {
                    int5 ec = {base + k, 0, 0, 0, 0};
                    const unsigned o = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_ord));
                    if ((int)(o >> 21) == h_star) {
                        const int mid = (int)((o >> 10) & 2047u);
                        tkm_hmid[mid] = tkm_hmid[mid] + 1;
                        if (mid < m_min) m_min = mid;
                        if (mid > m_max) m_max = mid;
                    }
                }
            }
            int n_gt_m = 0, m_star = m_min;
            const int need_m = need - n_gt_h;
            for (int m = m_max; m >= m_min; --m) {
                const int cm = tkm_hmid[m];
                if (n_gt_m + cm >= need_m) { m_star = m; break; }
                n_gt_m += cm;
            }
            #pragma loop_unroll(8)
            for (int l = 0; l < 1024; ++l) tkm_buf[l] = 0;
            int l_min = 1023, l_max = 0;
            const unsigned m_prefix = (((unsigned)h_star) << 11) | (unsigned)m_star;
            for (int p = 0; p < 24; ++p) {
                const int c = ceq_p[p];
                if (c == 0) continue;
                const int base = oeq_p[p];
                #pragma loop_unroll(1)
                for (int k = 0; k < c; ++k) {
                    int5 ec = {base + k, 0, 0, 0, 0};
                    const unsigned o = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_ord));
                    if ((o >> 10) == m_prefix) {
                        const int low = (int)(o & 1023u);
                        tkm_buf[low] = tkm_buf[low] + 1;
                        if (low < l_min) l_min = low;
                        if (low > l_max) l_max = low;
                    }
                }
            }
            int n_gt_l = 0, l_star = l_min;
            const int need_l = need_m - n_gt_m;
            for (int l = l_max; l >= l_min; --l) {
                const int cl = tkm_buf[l];
                if (n_gt_l + cl >= need_l) { l_star = l; break; }
                n_gt_l += cl;
            }
            thr_o = (m_prefix << 10) | (unsigned)l_star;
            rem_eq = need_l - n_gt_l;
            if (rem_eq < 0) rem_eq = 0;
        }

        int gp = 0, gk = 0;
        while (gp < 24 && gk >= cgt_p[gp]) { ++gp; gk = 0; }
        int cur_g_idx = (gp < 24) ? s_i32_ld_g((__global__ int*)gen_addr((int5){ogt_p[gp] + gk, 0, 0, 0, 0}, cand_gt)) : 0x7fffffff;

        for (int p = 0; p < 24 && out_pos < K_U; ++p) {
            const int c = ceq_p[p];
            if (c == 0) continue;
            const int base = oeq_p[p];
            #pragma loop_unroll(1)
            for (int k = 0; k < c && out_pos < K_U; ++k) {
                int5 ec = {base + k, 0, 0, 0, 0};
                const unsigned o = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_ord));
                int take = 0;
                if (o > thr_o) { take = 1; }
                else if (o == thr_o && rem_eq > 0) { --rem_eq; take = 1; }
                if (!take) continue;
                const int e_idx = s_i32_ld_g((__global__ int*)gen_addr(ec, cand_eq_idx));
                while (gp < 24 && cur_g_idx < e_idx && out_pos < K_U) {
                    tkm_out[out_pos++] = cur_g_idx;
                    ++gk;
                    while (gp < 24 && gk >= cgt_p[gp]) { ++gp; gk = 0; }
                    cur_g_idx = (gp < 24) ? s_i32_ld_g((__global__ int*)gen_addr((int5){ogt_p[gp] + gk, 0, 0, 0, 0}, cand_gt)) : 0x7fffffff;
                }
                if (out_pos < K_U) tkm_out[out_pos++] = e_idx;
            }
        }
        while (gp < 24 && out_pos < K_U) {
            tkm_out[out_pos++] = cur_g_idx;
            ++gk;
            while (gp < 24 && gk >= cgt_p[gp]) { ++gp; gk = 0; }
            cur_g_idx = (gp < 24) ? s_i32_ld_g((__global__ int*)gen_addr((int5){ogt_p[gp] + gk, 0, 0, 0, 0}, cand_gt)) : 0x7fffffff;
        }
    }
    while (out_pos < 512) tkm_out[out_pos++] = 0;

    for (int base = 0; base < 512; base += 64) {
        int64 v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        #pragma loop_unroll(1)
        for (int i = 0; i < 64; i += 4) {
            v0 = v_i32_sel_eq_i32_b(ilanes, i,     tkm_out[base + i],     v0);
            v1 = v_i32_sel_eq_i32_b(ilanes, i + 1, tkm_out[base + i + 1], v1);
            v2 = v_i32_sel_eq_i32_b(ilanes, i + 2, tkm_out[base + i + 2], v2);
            v3 = v_i32_sel_eq_i32_b(ilanes, i + 3, tkm_out[base + i + 3], v3);
        }
        int5 oc = {base, 0, 0, 0, 0};
        v_i32_st_tnsr(oc, top_b, (v0 | v1) | (v2 | v3));
    }
}
