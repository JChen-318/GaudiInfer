// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Batched (T=2..16) O(1) MoE Expert Deduplicator & Regime-Optimal 24-TPC Scheduler (V12).
// Uses a 256-entry SLM hash table + s_i32_st_tnsr_s (NO cache_flush!).
// Two hardware-calibrated regimes (always emitting even GS in {2, 4} so UP/DN stay compact in L0I):
//   - Low-UC (UC <= 28 && UC + c4 + c3 <= 30; V=4 & correlated V=6 layers):
//       gs4=2 (48), gs3=2 (48), gs2=(UC<=12?2:4) (28/44), gs1=2 (18).
//   - High-UC (V=6/8/16 & heavy-m4/m3 layers):
//       Separates m4 (62) > m3 (48) > m2 (36) > m1 (30) at full gs=4 (zero M4/M3 gs=2 SLM tax, 1,746 GB/s M1_Q4);
//       for UC > 40 (V=16 & heavy V=8 layers), water-fills overflow m1 chunks 4->2 (16) above target=max(68, avg+4).
// Index space: [1] (1 TPC). Params: plan_mode (int; 0=default split UP/DN, 4=fused MoE).

__local__ int q4p_e2u[256];
__local__ int q4p_exp[128];
__local__ int q4p_cnt[128];
__local__ int q4p_q4[128];
__local__ int q4p_q3[128];
__local__ int q4p_q2[128];
__local__ int q4p_q1[128];
__local__ int q4p_load[24];
__local__ int q4p_qcnt[24];

void main(tensor idx, tensor u_exp, tensor u_tok, tensor u_slot, tensor u_m1, tensor u_m2, tensor u_m4, int plan_mode)
{
    (void)u_slot;
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int JJ    = get_dim_size(idx, 0);    // 8
    const int T     = get_dim_size(idx, 1);    // 2..16
    const int MAX_U = get_dim_size(u_exp, 0) - 1;
    const int MAX_Q = get_dim_size(u_m4, 0) - 1;

    #pragma loop_unroll(2)
    for (int i = 0; i < 256; ++i) q4p_e2u[i] = -1;

    int U = 0, uc2_tot = 0;
    #pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
        int5 ic = {0, t, 0, 0, 0};
        __global__ int* ip = (__global__ int*)gen_addr(ic, idx);
        #pragma loop_unroll(1)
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
            if ((m & 1) == 0) ++uc2_tot;
            int5 tc = {m, u, 0, 0, 0};
            s_i32_st_tnsr_s(tc, u_tok, t | (j << 8));
            q4p_cnt[u] = m + 1;
        }
    }

    const int use_m2_only = (plan_mode != 4 && plan_mode != 5 && (T <= 6 || uc2_tot <= 24));

    int c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    #pragma loop_unroll(1)
    for (int u = 0; u < U; ++u) {
        int5 uc = {u, 0, 0, 0, 0};
        s_i32_st_tnsr_s(uc, u_exp, q4p_exp[u]);
        const int m = q4p_cnt[u];
        int ii = 0;
        if (use_m2_only) {
            if (m >= 2) {
                const int n2 = m >> 1;
                #pragma loop_unroll(1)
                for (int k2 = 0; k2 < n2; ++k2) {
                    q4p_q2[c2++] = (u << 6) | (ii << 2) | 1;
                    ii += 2;
                }
            }
            if (m - ii == 1) q4p_q1[c1++] = (u << 6) | (ii << 2) | 0;
        } else {
            if (m >= 4) {
                const int n4 = m >> 2;
                #pragma loop_unroll(1)
                for (int k4 = 0; k4 < n4; ++k4) {
                    q4p_q4[c4++] = (u << 6) | (ii << 2) | 3;
                    ii += 4;
                }
            }
            const int rem = m - ii;
            if (rem == 3) {
                if (plan_mode != 4) q4p_q3[c3++] = (u << 6) | (ii << 2) | 2;
                else                q4p_q4[c4++] = (u << 6) | (ii << 2) | 2;
            } else if (rem == 2) {
                q4p_q2[c2++] = (u << 6) | (ii << 2) | 1;
            } else if (rem == 1) {
                q4p_q1[c1++] = (u << 6) | (ii << 2) | 0;
            }
        }
    }

    int5 endc = {MAX_U, 0, 0, 0, 0};
    s_i32_st_tnsr_s(endc, u_exp, U);

    const int UC = c4 + c3 + c2 + c1;

    #pragma loop_unroll(1)
    for (int c = 0; c < 24; ++c) { q4p_load[c] = 0; q4p_qcnt[c] = 0; }

        int cur_empty = 0;

        #define Q4P_FIND_MIN(BEST, BL) do {                                                        \
            if (cur_empty < 24) {                                                                  \
                (BEST) = cur_empty++;                                                              \
                (BL) = 0;                                                                          \
            } else {                                                                               \
                int b0 = 0,  l0 = q4p_load[0],  b1 = 6,  l1 = q4p_load[6];                         \
                int b2 = 12, l2 = q4p_load[12], b3 = 18, l3 = q4p_load[18];                        \
                _Pragma("loop_unroll(1)")                                                          \
                for (int k_ = 1; k_ < 6; ++k_) {                                                   \
                    const int v0 = q4p_load[0  + k_]; if (v0 < l0) { l0 = v0; b0 = 0  + k_; }      \
                    const int v1 = q4p_load[6  + k_]; if (v1 < l1) { l1 = v1; b1 = 6  + k_; }      \
                    const int v2 = q4p_load[12 + k_]; if (v2 < l2) { l2 = v2; b2 = 12 + k_; }      \
                    const int v3 = q4p_load[18 + k_]; if (v3 < l3) { l3 = v3; b3 = 18 + k_; }      \
                }                                                                                  \
                if (l1 < l0) { l0 = l1; b0 = b1; }                                                 \
                if (l3 < l2) { l2 = l3; b2 = b3; }                                                 \
                (BEST) = (l2 < l0) ? b2 : b0;                                                      \
                (BL)   = (l2 < l0) ? l2 : l0;                                                      \
            }                                                                                      \
        } while (0)

        #define Q4P_PUSH(TID, BL, CODE, G0, GS, COST) do {                                         \
            const int qi_ = q4p_qcnt[(TID)]++;                                                     \
            int5 qc_ = {qi_, (TID), 0, 0, 0};                                                      \
            s_i32_st_tnsr_s(qc_, u_m4, (CODE) | ((G0) << 13) | (((GS) - 1) << 16));                \
            q4p_load[(TID)] = (BL) + (COST);                                                       \
        } while (0)

        // Single unified 4-class loop (ONE Q4P_FIND_MIN -> shrinks .text from 47 KiB -> ~7 KiB, 100% fits in 16 KiB I-Cache!)
        int cls_cnt[4] = {c4, c3, c2, c1};
        int cls_gs[4], cls_cost[4];
        int wf_on = 0, wf_target = 68, wf_half = 16;
        if (plan_mode == 5) {
            // 4-way quarter-split fused MoE (gs=1 -> 4 quarters/expert across 24 TPCs, ZERO weight duplication!)
            cls_gs[0] = 1; cls_cost[0] = 22;
            cls_gs[1] = 1; cls_cost[1] = 18;
            cls_gs[2] = 1; cls_cost[2] = 15;
            cls_gs[3] = 1; cls_cost[3] = 12;
        } else if (plan_mode == 4) {
            cls_cnt[1] = 0;
            cls_gs[0] = 4; cls_cost[0] = 60;
            cls_gs[1] = 4; cls_cost[1] = 48;
            cls_gs[2] = 4; cls_cost[2] = 44;
            cls_gs[3] = 4; cls_cost[3] = 40;
        } else if (UC <= 28 && (UC + c4 + c3) <= 30) {
            const int gs2 = (UC <= 12) ? 2 : 4;
            cls_gs[0] = 2;   cls_cost[0] = 48;
            cls_gs[1] = 2;   cls_cost[1] = 48;
            cls_gs[2] = gs2; cls_cost[2] = (gs2 == 2) ? 28 : 44;
            cls_gs[3] = 2;   cls_cost[3] = 18;
        } else {
            cls_gs[0] = 4; cls_cost[0] = 62;
            cls_gs[1] = 4; cls_cost[1] = 48;
            cls_gs[2] = 4; cls_cost[2] = 36;
            cls_gs[3] = 4; cls_cost[3] = 30;
            if (UC > 40) {
                wf_on = 1;
                const int tot_work = c4 * 62 + c3 * 48 + c2 * 36 + c1 * 30;
                wf_target = (((tot_work + 23) * 2731) >> 16) + 4;
                if (wf_target < 68) wf_target = 68;
            }
        }

        #pragma loop_unroll(1)
        for (int cls = 0; cls < 4; ++cls) {
            const int cnt = cls_cnt[cls];
            const int gstep = cls_gs[cls];
            const int cost = cls_cost[cls];
            const int do_wf = (cls == 3 && wf_on);
            #pragma loop_unroll(1)
            for (int i = 0; i < cnt; ++i) {
                const int code = (cls == 0) ? q4p_q4[i] : ((cls == 1) ? q4p_q3[i] : ((cls == 2) ? q4p_q2[i] : q4p_q1[i]));
                int g = 0;
                #pragma loop_unroll(1)
                for (; g < 4; ) {
                    int best_, bl_;
                    Q4P_FIND_MIN(best_, bl_);
                    int g0_, gs_, c_;
                    if (do_wf && g == 0 && bl_ + cost > wf_target) {
                        g0_ = 0; gs_ = 2; c_ = wf_half; g = 2;
                    } else if (do_wf && g == 2) {
                        g0_ = 2; gs_ = 2; c_ = wf_half; g = 4;
                    } else {
                        g0_ = g; gs_ = gstep; c_ = cost; g += gstep;
                    }
                    Q4P_PUSH(best_, bl_, code, g0_, gs_, c_);
                }
            }
        }

        #undef Q4P_FIND_MIN
        #undef Q4P_PUSH

        #pragma loop_unroll(1)
        for (int c = 0; c < 24; ++c) {
            int5 nc = {MAX_Q, c, 0, 0, 0};
            s_i32_st_tnsr_s(nc, u_m4, q4p_qcnt[c]);
        }
        int5 c0 = {0, 0, 0, 0, 0};
        s_i32_st_tnsr_s(c0, u_m2, 0x5638);
        s_i32_st_tnsr_s(endc, u_m1, UC);
        s_i32_st_tnsr_s(endc, u_m2, 0);
}
