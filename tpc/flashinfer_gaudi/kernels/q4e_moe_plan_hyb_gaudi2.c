// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=16 or T=8) O(N) Bucket-Sorted Hybrid Heavy-MME + Light-TPC MoE Planner (~28 us).
// Uses O(1) 512-entry SLM hash + 17-bucket count sort + fast s_i32_st_tnsr_s stores (ZERO cache_flush stalls!).
//   - Picks up to H_MAX (<=16) heaviest experts with cnt >= abs(h_min) into Heavy-MME tables:
//       h_exp[16], h_cnt[16], h_tok[16, 16], h_slot[16, 16]
//   - Packs ALL remaining experts into Light-TPC tables (u_exp, u_tok, u_slot, u_m1, u_m2, u_m4).
//   - When h_min < 0 (no_m4 mode), ALL overflow cnt >= 3 experts split into u_m2 pairs + u_m1 (eliminates 96 m4 launches!).
// Index space: [1] (1 TPC). Params: h_max (i32, <=16), h_min (i32; <0 enables no_m4 mode with threshold -h_min).

__local__ int hyb_e2u[512];
__local__ int hyb_exp[160];
__local__ int hyb_cnt[160];
__local__ int hyb_head[160];
__local__ int hyb_next[160];
__local__ int hyb_tok[160];
__local__ int hyb_slot[160];
__local__ int hyb_bhead[17];
__local__ int hyb_bnext[160];

void main(tensor idx,
          tensor h_exp, tensor h_cnt, tensor h_tok, tensor h_slot,
          tensor u_exp, tensor u_tok, tensor u_slot,
          tensor u_m1, tensor u_m2, tensor u_m4,
          int h_max, int h_min)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int N     = get_dim_size(idx, 0);
    const int JJ    = 10;
    const int T     = N / 10;
    const int MAX_U = (T <= 8) ? 80 : 160;
    const int u_sh  = (T <= 8) ? 5 : 6;
    const int HMAX  = (h_max > 16) ? 16 : (h_max < 0 ? 0 : h_max);
    const int no_m4 = (h_min < 0) ? 1 : 0;
    const int raw_m = no_m4 ? -h_min : h_min;
    const int HMIN  = (raw_m < 1) ? 1 : raw_m;

    #pragma loop_unroll(8)
    for (int i = 0; i < 512; ++i) hyb_e2u[i] = -1;
    #pragma loop_unroll(4)
    for (int c = 0; c <= 16; ++c) hyb_bhead[c] = -1;

    int U = 0;
    int node_i = 0;
    for (int t = 0; t < T; ++t) {
        const int base = t * JJ;
        for (int j = 0; j < JJ; ++j) {
            int5 ic = {base + j, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
            if (e < 0 || e >= 512) continue;
            int u = hyb_e2u[e];
            if (u < 0) {
                u = U++;
                hyb_e2u[e] = u;
                hyb_exp[u] = e;
                hyb_cnt[u] = 0;
                hyb_head[u] = -1;
            }
            const int ni = node_i++;
            hyb_tok[ni]  = t;
            hyb_slot[ni] = j;
            hyb_next[ni] = hyb_head[u];
            hyb_head[u]  = ni;
            hyb_cnt[u]   = hyb_cnt[u] + 1;
        }
    }

    for (int u = 0; u < U; ++u) {
        int c = hyb_cnt[u];
        if (c > 16) c = 16;
        hyb_bnext[u] = hyb_bhead[c];
        hyb_bhead[c] = u;
    }

    int h = 0;
    int lu = 0, c1 = 0, c2 = 0, c4 = 0;
    for (int c = 16; c >= 1; --c) {
        for (int u = hyb_bhead[c]; u >= 0; u = hyb_bnext[u]) {
            const int m = hyb_cnt[u];
            if (c >= HMIN && h < HMAX) {
                int5 hc = {h, 0, 0, 0, 0};
                s_i32_st_tnsr_s(hc, h_exp, hyb_exp[u]);
                s_i32_st_tnsr_s(hc, h_cnt, m);
                int k = 0;
                for (int ni = hyb_head[u]; ni >= 0; ni = hyb_next[ni]) {
                    int5 mc = {k++, h, 0, 0, 0};
                    s_i32_st_tnsr_s(mc, h_tok,  hyb_tok[ni]);
                    s_i32_st_tnsr_s(mc, h_slot, hyb_slot[ni]);
                }
                ++h;
            } else {
                const int cur_u = lu++;
                int5 uc = {cur_u, 0, 0, 0, 0};
                s_i32_st_tnsr_s(uc, u_exp, hyb_exp[u]);
                int k = 0;
                for (int ni = hyb_head[u]; ni >= 0; ni = hyb_next[ni]) {
                    int5 tc = {k++, cur_u, 0, 0, 0};
                    s_i32_st_tnsr_s(tc, u_tok,  hyb_tok[ni]);
                    s_i32_st_tnsr_s(tc, u_slot, hyb_slot[ni]);
                }
                int ii = 0;
                if (!no_m4) {
                    while (ii + 4 <= m) {
                        int5 mc = {c4++, 0, 0, 0, 0};
                        s_i32_st_tnsr_s(mc, u_m4, (cur_u << u_sh) | (ii << 2) | 3);
                        ii += 4;
                    }
                    const int rem = m - ii;
                    if (rem == 3) {
                        int5 mc = {c4++, 0, 0, 0, 0};
                        s_i32_st_tnsr_s(mc, u_m4, (cur_u << u_sh) | (ii << 2) | 2);
                    } else if (rem == 2) {
                        int5 mc = {c2++, 0, 0, 0, 0};
                        s_i32_st_tnsr_s(mc, u_m2, (cur_u << u_sh) | (ii << 2) | 1);
                    } else if (rem == 1) {
                        int5 mc = {c1++, 0, 0, 0, 0};
                        s_i32_st_tnsr_s(mc, u_m1, (cur_u << u_sh) | (ii << 2) | 0);
                    }
                } else {
                    while (ii + 2 <= m) {
                        int5 mc = {c2++, 0, 0, 0, 0};
                        s_i32_st_tnsr_s(mc, u_m2, (cur_u << u_sh) | (ii << 2) | 1);
                        ii += 2;
                    }
                    if (ii < m) {
                        int5 mc = {c1++, 0, 0, 0, 0};
                        s_i32_st_tnsr_s(mc, u_m1, (cur_u << u_sh) | (ii << 2) | 0);
                    }
                }
            }
        }
    }

    for (; h < 16; ++h) {
        int5 hc = {h, 0, 0, 0, 0};
        s_i32_st_tnsr_s(hc, h_exp, -1);
        s_i32_st_tnsr_s(hc, h_cnt, 0);
    }

    int5 endc = {MAX_U, 0, 0, 0, 0};
    s_i32_st_tnsr_s(endc, u_exp, lu);
    s_i32_st_tnsr_s(endc, u_m1, c1);
    s_i32_st_tnsr_s(endc, u_m2, c2);
    s_i32_st_tnsr_s(endc, u_m4, c4);
}
