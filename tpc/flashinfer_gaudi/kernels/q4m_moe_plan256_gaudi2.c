// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Batched (T=2..16) O(1) MoE Expert Deduplicator & Exact 24-TPC LPT Scheduler (V8!).
// Uses a 256-entry SLM hash table + s_i32_st_tnsr_s (NO cache_flush!).
// When u_m4 has shape [MAX_Q+1, 24] (V8 mode):
//   - Packs u_tok[m, u] = (tok | (slot << 8)) in ONE write.
//   - Emits exact 24-TPC cost-weighted LPT per-TPC work queues into u_m4[0..NT-1, tid], u_m4[MAX_Q, tid] = NT.
//   - Task code (19 bits): (cnt-1) [0..1] | k0 [2..5] | u [6..12] | grp0 [13..15] | (gs-1) [16..18]
//     (w13 uses grp0, gs directly over NG=4; w2 uses grp0<<1, gs<<1 over NG=8 -> ONE queue for both!).
//   - Adaptive silicon-calibrated GS:
//       UC <= 12 (small):  gs4=2, gs2=2, gs1=2  (1-wave 40.6 us!)
//       UC <= 28 (V=4):    gs4=2, gs2=4, gs1=2  (80 us!)
//       UC >  28 (V8/V16): gs4=4, gs2=4, gs1=4  (full-expert HBM locality!)
//   - Sets u_m2[0] = 0x5638 ("V8").
// Legacy mode (dim1(u_m4) != 24): emits unified LPT queue into u_m1 with u_m2[0] = 0x5637 ("V7").
// Index space: [1] (1 TPC). Params: none.

__local__ int q4p_e2u[256];
__local__ int q4p_exp[128];
__local__ int q4p_cnt[128];
__local__ int q4p_q4[128];
__local__ int q4p_q2[128];
__local__ int q4p_q1[128];
__local__ int q4p_load[24];
__local__ int q4p_qcnt[24];

void main(tensor idx, tensor u_exp, tensor u_tok, tensor u_slot, tensor u_m1, tensor u_m2, tensor u_m4)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int JJ    = get_dim_size(idx, 0);    // 8
    const int T     = get_dim_size(idx, 1);    // 2..16
    const int MAX_M = get_dim_size(u_tok, 0);
    const int MAX_U = get_dim_size(u_exp, 0) - 1;
    const int is_v8 = (get_dim_size(u_m4, 1) == 24);
    const int u_sh  = is_v8 ? 6 : ((MAX_M <= 8) ? 5 : 6);

    #pragma loop_unroll(16)
    for (int i = 0; i < 256; ++i) q4p_e2u[i] = -1;

    int U = 0;
    for (int t = 0; t < T; ++t) {
        int5 ic = {0, t, 0, 0, 0};
        __global__ int* ip = (__global__ int*)gen_addr(ic, idx);
        for (int j = 0; j < JJ; ++j) {
            const int e = s_i32_ld_g_inc(&ip);
            if (e < 0 || e >= 256) continue;
            int u = q4p_e2u[e];
            if (u < 0) {
                u = U++;
                q4p_e2u[e] = u;
                q4p_exp[u] = e;
                q4p_cnt[u] = 0;
            }
            const int m = q4p_cnt[u];
            int5 tc = {m, u, 0, 0, 0};
            // Pack (tok | (slot << 8)) in ONE write -> 2x fewer SRAM stores + 2x fewer loads in MoE up/dn!
            s_i32_st_tnsr_s(tc, u_tok, t | (j << 8));
            q4p_cnt[u] = m + 1;
        }
    }

    int c1 = 0, c2 = 0, c4 = 0;
    for (int u = 0; u < U; ++u) {
        int5 uc = {u, 0, 0, 0, 0};
        s_i32_st_tnsr_s(uc, u_exp, q4p_exp[u]);
        const int m = q4p_cnt[u];
        int ii = 0;
        while (ii + 4 <= m) {
            q4p_q4[c4++] = (u << u_sh) | (ii << 2) | 3;
            ii += 4;
        }
        const int rem = m - ii;
        if (rem == 3) {
            q4p_q4[c4++] = (u << u_sh) | (ii << 2) | 2;
        } else if (rem == 2) {
            q4p_q2[c2++] = (u << u_sh) | (ii << 2) | 1;
        } else if (rem == 1) {
            q4p_q1[c1++] = (u << u_sh) | (ii << 2) | 0;
        }
    }

    int5 endc = {MAX_U, 0, 0, 0, 0};
    s_i32_st_tnsr_s(endc, u_exp, U);

    if (is_v8) {
        const int MAX_Q = get_dim_size(u_m4, 0) - 1;
        const int UC    = c4 + c2 + c1;
        const int gs4   = (UC <= 28) ? 2 : 4;
        const int gs2   = (UC <= 12) ? 2 : 4;
        const int gs1   = (UC <= 28) ? 2 : 4;
        const int cost4 = 24 + gs4 * 12;
        const int cost2 = 12 + gs2 * 8;
        const int cost1 =  4 + gs1 * 7;

        #pragma loop_unroll(8)
        for (int c = 0; c < 24; ++c) { q4p_load[c] = 0; q4p_qcnt[c] = 0; }

        // 1. Emit cnt=4/3 tasks sequentially mod 24 (O(1) exact LPT!)
        // Track first empty TPC `cur_empty < 24` so the first 24 tasks skip O(24) min-scan completely (exact same LPT)!
        int cur = 0, cur_empty = 0;
        for (int i = 0; i < c4; ++i) {
            const int base_code = q4p_q4[i];
            for (int g = 0; g < 4; g += gs4) {
                const int best = cur;
                cur = (cur == 23) ? 0 : (cur + 1);
                if (cur_empty < 24) ++cur_empty;
                const int qi = q4p_qcnt[best]++;
                int5 qc = {qi, best, 0, 0, 0};
                s_i32_st_tnsr_s(qc, u_m4, base_code | (g << 13) | ((gs4 - 1) << 16));
                q4p_load[best] += cost4;
            }
        }
        // 2. Emit cnt=2 tasks to minimum-load TPC (O(1) while any TPC has load == 0, else 4-way branchless min-tree!)
        for (int i = 0; i < c2; ++i) {
            const int base_code = q4p_q2[i];
            for (int g = 0; g < 4; g += gs2) {
                int best, bl;
                if (cur_empty < 24) {
                    best = cur_empty++;
                    bl = 0;
                } else {
                    int b0 = 0,  l0 = q4p_load[0],  b1 = 6,  l1 = q4p_load[6];
                    int b2 = 12, l2 = q4p_load[12], b3 = 18, l3 = q4p_load[18];
                    #pragma loop_unroll(5)
                    for (int k = 1; k < 6; ++k) {
                        const int v0 = q4p_load[0  + k]; if (v0 < l0) { l0 = v0; b0 = 0  + k; }
                        const int v1 = q4p_load[6  + k]; if (v1 < l1) { l1 = v1; b1 = 6  + k; }
                        const int v2 = q4p_load[12 + k]; if (v2 < l2) { l2 = v2; b2 = 12 + k; }
                        const int v3 = q4p_load[18 + k]; if (v3 < l3) { l3 = v3; b3 = 18 + k; }
                    }
                    if (l1 < l0) { l0 = l1; b0 = b1; }
                    if (l3 < l2) { l2 = l3; b2 = b3; }
                    best = (l2 < l0) ? b2 : b0;
                    bl   = (l2 < l0) ? l2 : l0;
                }
                const int qi = q4p_qcnt[best]++;
                int5 qc = {qi, best, 0, 0, 0};
                s_i32_st_tnsr_s(qc, u_m4, base_code | (g << 13) | ((gs2 - 1) << 16));
                q4p_load[best] = bl + cost2;
            }
        }
        // 3. Emit cnt=1 tasks to minimum-load TPC (O(1) while any TPC has load == 0, else 4-way branchless min-tree!)
        for (int i = 0; i < c1; ++i) {
            const int base_code = q4p_q1[i];
            for (int g = 0; g < 4; g += gs1) {
                int best, bl;
                if (cur_empty < 24) {
                    best = cur_empty++;
                    bl = 0;
                } else {
                    int b0 = 0,  l0 = q4p_load[0],  b1 = 6,  l1 = q4p_load[6];
                    int b2 = 12, l2 = q4p_load[12], b3 = 18, l3 = q4p_load[18];
                    #pragma loop_unroll(5)
                    for (int k = 1; k < 6; ++k) {
                        const int v0 = q4p_load[0  + k]; if (v0 < l0) { l0 = v0; b0 = 0  + k; }
                        const int v1 = q4p_load[6  + k]; if (v1 < l1) { l1 = v1; b1 = 6  + k; }
                        const int v2 = q4p_load[12 + k]; if (v2 < l2) { l2 = v2; b2 = 12 + k; }
                        const int v3 = q4p_load[18 + k]; if (v3 < l3) { l3 = v3; b3 = 18 + k; }
                    }
                    if (l1 < l0) { l0 = l1; b0 = b1; }
                    if (l3 < l2) { l2 = l3; b2 = b3; }
                    best = (l2 < l0) ? b2 : b0;
                    bl   = (l2 < l0) ? l2 : l0;
                }
                const int qi = q4p_qcnt[best]++;
                int5 qc = {qi, best, 0, 0, 0};
                s_i32_st_tnsr_s(qc, u_m4, base_code | (g << 13) | ((gs1 - 1) << 16));
                q4p_load[best] = bl + cost1;
            }
        }
        for (int c = 0; c < 24; ++c) {
            int5 nc = {MAX_Q, c, 0, 0, 0};
            s_i32_st_tnsr_s(nc, u_m4, q4p_qcnt[c]);
        }
        int5 c0 = {0, 0, 0, 0, 0};
        s_i32_st_tnsr_s(c0, u_m2, 0x5638);  // magic "V8": 24-TPC LPT queue in u_m4!
        s_i32_st_tnsr_s(endc, u_m1, UC);
        s_i32_st_tnsr_s(endc, u_m2, 0);
        return;
    }

    // Legacy V7 fallback: unified queue in u_m1
    int out_i = 0;
    for (int i = 0; i < c4; ++i) { int5 mc = {out_i++, 0, 0, 0, 0}; s_i32_st_tnsr_s(mc, u_m1, q4p_q4[i]); }
    for (int i = 0; i < c2; ++i) { int5 mc = {out_i++, 0, 0, 0, 0}; s_i32_st_tnsr_s(mc, u_m1, q4p_q2[i]); }
    for (int i = 0; i < c1; ++i) { int5 mc = {out_i++, 0, 0, 0, 0}; s_i32_st_tnsr_s(mc, u_m1, q4p_q1[i]); }
    int5 c0 = {0, 0, 0, 0, 0};
    s_i32_st_tnsr_s(c0, u_m2, 0x5637);
    s_i32_st_tnsr_s(endc, u_m1, out_i);
    s_i32_st_tnsr_s(endc, u_m2, 0);
    s_i32_st_tnsr_s(endc, u_m4, 0);
}
