// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Fused Top-8-of-256 MoE Router + Batched 1-Shot Softmax + V14 24-TPC LPT Scheduler (1 Launch!).
// Eliminates 40 separate q4m_route256 launches + 40 SOB barriers on Verify V=4/6/8/16!
// Bit-identical top-8 expert selection and BF16-rounded softmax weights to q4m_route256_gaudi2.c!
// Key V14 optimizations:
//   - Compact < 16 KiB .text (100% L0I resident vs old 42.9 KiB!).
//   - Packs all T<=8 (or 2x8 for T<=16) tokens into ONE float64 vector -> 1-shot exp1 + intra-8 sum + recip!
//   - Stores pack0/pack1/sent to idx_scr BEFORE softmax + rp_e2u init -> 100% hides VPU->SRAM drain latency!
//   - Exact V14 plan256 scheduler (adaptive use_m2_only for T<=6 || uc2_tot<=24, unified 4-class loop, UC>40 waterfill).
// Tensors (dim 0 fastest):
//   0: logits  bf16 [>=256, T]
//   1: w_sint  f32  [>=256]
//   2: x_sc    f32  [64, T]
//   3: idx_scr i32  [64, 3]       (>= 768 B SRAM scratch: slots [0..63, 0]=t0..7, [0..63, 1]=t8..15, [0..63, 2]=sentinel)
//   4: rw      f32  [8, T]
//   5: u_exp   i32  [MAX_U + 1]
//   6: u_tok   i32  [MAX_M, MAX_U]
//   7: u_m1    i32  [MAX_U + 1]
//   8: u_m2    i32  [MAX_U + 1]
//   9: u_m4    i32  [MAX_Q + 1, 24]
// Index space: [1] (1 TPC). Params: plan_mode (i32: 0=default, 4=fused MoE).
#include "ink_math_gaudi2.h"

__local__ float64 rp_ws[4];
__local__ int     rp_e2u[256];
__local__ int     rp_exp[128];
__local__ int     rp_cnt[128];
__local__ int     rp_q4[128];
__local__ int     rp_q3[128];
__local__ int     rp_q2[128];
__local__ int     rp_q1[128];
__local__ int     rp_load[24];
__local__ int     rp_qcnt[24];

#define RP256_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline int64 rp_imax64(int64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, RP256_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, RP256_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c4, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c2, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 rp_sum8(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline float64 rp_exp1(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -87.0f), 88.0f);
    const float64 t  = xc * 1.4426950408889634f;
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 q = 0.0013333558f;
    q = v_f32_mac_b(q, f, 0.0096181291f);
    q = v_f32_mac_b(q, f, 0.0555041087f);
    q = v_f32_mac_b(q, f, 0.2402265070f);
    q = v_f32_mac_b(q, f, 0.6931471806f);
    q = v_f32_mac_b(q, f, 1.0f);
    return q * as_float64((n + 127) << 23);
}

static inline int64 rp_pack_key(float64 f, int64 rev_e) {
    const int64 u   = as_int64(f + 0.0f);
    const int64 ord = u ^ ((u >> 31) & (int64)0x7fffffff);
    return (ord & (int64)0xffffff00) | rev_e;
}

static inline float64 rp_key_to_f32(int64 key) {
    const int64 hi = key & (int64)0xffffff00;
    const int64 u  = hi ^ ((hi >> 31) & (int64)0x7fffff00);
    return as_float64(u);
}

static inline void rp_store_rw_grp8(tensor rw, float64 df, int t_base, int n_tok,
                                    uchar256 c4, uchar256 c2, uchar256 c1) {
    const float64 ow = rp_exp1(df);
    const float64 wn = ow * ink_recip(rp_sum8(ow, c4, c2, c1));
    const float64_pair_t wp = {wn, wn};
    const float64 wb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wp)).v1;
    // Extract each 8-lane token slice from its dual-group and store 8 floats to rw[0..7, t]
    for (int dg = 0; dg < 4; ++dg) {
        const int t0 = t_base + (dg << 1);
        if (t0 >= t_base + n_tok) break;
        float64 dv;
        if (dg == 0)      dv = wb;
        else if (dg == 1) dv = v_f32_mov_dual_group_all_b(wb, 0xffffffff, 1, 1, 1, 1, RP256_ALL_DG, wb);
        else if (dg == 2) dv = v_f32_mov_dual_group_all_b(wb, 0xffffffff, 2, 2, 2, 2, RP256_ALL_DG, wb);
        else              dv = v_f32_mov_dual_group_all_b(wb, 0xffffffff, 3, 3, 3, 3, RP256_ALL_DG, wb);
        int5 rc0 = {0, t0, 0, 0, 0};
        v_f32_st_tnsr_partial(rc0, rw, dv, 7, 0);
        if (t0 + 1 < t_base + n_tok) {
            int5 rc1 = {0, t0 + 1, 0, 0, 0};
            v_f32_st_tnsr_partial(rc1, rw, v_f32_mov_group_b(dv, 0xffffffff, 63, dv), 7, 0);
        }
    }
}

void main(tensor logits, tensor w_sint, tensor x_sc, tensor idx_scr, tensor rw,
          tensor u_exp, tensor u_tok, tensor u_m1, tensor u_m2, tensor u_m4, int plan_mode)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int T     = get_dim_size(rw, 1);         // 2..16
    const int MAX_U = get_dim_size(u_exp, 0) - 1;
    const int MAX_Q = get_dim_size(u_m4, 0) - 1;

    const int64 ulanes = (int64)read_lane_id_4b_b();
    const int64 g_id   = ulanes >> 3;
    const uint64 l16   = read_lane_id_4b_b() & 15u;
    const uint64 g16   = (l16 & 8u) << 2;
    const uint64 c4u   = (((l16 ^ 4u) & 7u) | g16 | 0x80u) * 0x01010101u;
    const uint64 c2u   = (((l16 ^ 2u) & 7u) | g16 | 0x80u) * 0x01010101u;
    const uint64 c1u   = (((l16 ^ 1u) & 7u) | g16 | 0x80u) * 0x01010101u;
    const uchar256 c4  = *((uchar256*)&c4u);
    const uchar256 c2  = *((uchar256*)&c2u);
    const uchar256 c1  = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int s = 0; s < 4; ++s) {
        int5 sc = {s << 6, 0, 0, 0, 0};
        rp_ws[s] = v_f32_ld_tnsr_b(sc, w_sint);
    }

    // Read dual sentinels BEFORE VPU writes so we can fence the single VPU->SPU handoff safely
    int5 m0c = {0, 2, 0, 0, 0}, m1c = {63, 2, 0, 0, 0};
    const unsigned mag0 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, idx_scr), SW_L0CD)) ^ 0xA5A55A5Au;
    const unsigned mag1 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, idx_scr), SW_L0CD)) ^ 0x5A5AA5A5u;

    const int64 re0 = (int64)255 - (ulanes << 1);
    const int64 re1 = re0 - (int64)1;
    const int64 kmin = (int64)0x80000000;

    // Phase 1: Exact Top-8-of-256 selection (pack IDs + (ov-mx) diffs into 1-2 vectors!)
    int64 pack0 = (int64)0, pack1 = (int64)0;
    float64 diff0 = (float64)0.0f, diff1 = (float64)0.0f;
    #pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
        int5 c0 = {0, t, 0, 0, 0}, c1c = {128, t, 0, 0, 0};
        const float64_pair_t f01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, logits, SW_L0CS));
        const float64_pair_t f23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, logits, SW_L0CS));
        const float xa = s_f32_ld_g((__global__ float*)gen_addr(c0, x_sc));
        const float64_pair_t q01 = {f01.v1 * (rp_ws[0] * xa), f01.v2 * (rp_ws[1] * xa)};
        const float64_pair_t q23 = {f23.v1 * (rp_ws[2] * xa), f23.v2 * (rp_ws[3] * xa)};
        const float64_pair_t b01 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(q01));
        const float64_pair_t b23 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(q23));

        int64 k0 = rp_pack_key(b01.v1, re0),              k1 = rp_pack_key(b01.v2, re1);
        int64 k2 = rp_pack_key(b23.v1, re0 - (int64)128), k3 = rp_pack_key(b23.v2, re1 - (int64)128);

        int64 ok = (int64)0, tmax = (int64)0;
        #pragma loop_unroll(1)
        for (int j = 0; j < 8; ++j) {
            const int64 ma = rp_imax64(v_i32_max_b(v_i32_max_b(k0, k1), v_i32_max_b(k2, k3)), c4, c2, c1);
            if (j == 0) tmax = ma;
            ok = v_i32_sel_eq_i32_b(ulanes, (int64)j, ma, ok);
            k0 = v_i32_sel_eq_i32_b(k0, ma, kmin, k0);
            k1 = v_i32_sel_eq_i32_b(k1, ma, kmin, k1);
            k2 = v_i32_sel_eq_i32_b(k2, ma, kmin, k2);
            k3 = v_i32_sel_eq_i32_b(k3, ma, kmin, k3);
        }

        const int64 e8 = (int64)255 - (ok & (int64)0xff);
        const float64 df = rp_key_to_f32(ok) - rp_key_to_f32(tmax);

        const int64 e_sw  = v_i32_mov_group_b(e8, 0xffffffff, 63, e8);
        const int64 e_dg0 = v_i32_sel_less_i32_b(ulanes, (int64)8, e8, e_sw);
        const int64 e_rep = v_i32_mov_dual_group_all_b(e_dg0, 0xffffffff, 0, 0, 0, 0, RP256_ALL_DG, e_dg0);

        const float64 d_sw  = v_f32_mov_group_b(df, 0xffffffff, 63, df);
        const float64 d_dg0 = v_f32_sel_less_i32_b(ulanes, (int64)8, df, d_sw);
        const float64 d_rep = v_f32_mov_dual_group_all_b(d_dg0, 0xffffffff, 0, 0, 0, 0, RP256_ALL_DG, d_dg0);

        if (t < 8) {
            pack0 = v_i32_sel_eq_i32_b(g_id, (int64)t, e_rep, pack0);
            diff0 = v_f32_sel_eq_i32_b(g_id, (int64)t, d_rep, diff0);
        } else {
            pack1 = v_i32_sel_eq_i32_b(g_id, (int64)(t - 8), e_rep, pack1);
            diff1 = v_f32_sel_eq_i32_b(g_id, (int64)(t - 8), d_rep, diff1);
        }
    }

    // Issue idx_scr stores IMMEDIATELY so VPU->SRAM drain overlaps 100% with 1-shot softmax + rp_e2u init!
    {
        int5 sc0 = {0, 0, 0, 0, 0}, sc1 = {0, 1, 0, 0, 0}, sc2 = {0, 2, 0, 0, 0};
        v_i32_st_tnsr(sc0, idx_scr, pack0);
        if (T > 8) v_i32_st_tnsr(sc1, idx_scr, pack1);
        const int64 sent = v_i32_sel_eq_i32_b(ulanes, (int64)0, (int64)(int)mag0, (int64)(int)mag1);
        v_i32_st_tnsr(sc2, idx_scr, sent);
    }

    // Batched 1-shot softmax + BF16 round + rw stores (1 exp1+recip for T<=8, 2 for T=9..16!)
    rp_store_rw_grp8(rw, diff0, 0, (T < 8) ? T : 8, c4, c2, c1);
    if (T > 8) rp_store_rw_grp8(rw, diff1, 8, T - 8, c4, c2, c1);

    // Overlap SLM hash init with remaining VPU store drain
    #pragma loop_unroll(2)
    for (int i = 0; i < 256; ++i) rp_e2u[i] = -1;

    // Wait for VPU stores to become visible to SPU L0D (typically hits on poll == 0!)
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 4096; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        const unsigned g0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, idx_scr), SW_L0CD);
        const unsigned g1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, idx_scr), SW_L0CD);
        if (g0 == mag0 && g1 == mag1) break;
    }

    // Phase 2: Exact V14 O(1) Expert Deduplicator + Adaptive 24-TPC LPT Scheduler!
    int U = 0, uc2_tot = 0;
    #pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
        int5 ic = {(t & 7) << 3, t >> 3, 0, 0, 0};
        __global__ int* ip = (__global__ int*)gen_addr(ic, idx_scr);
        #pragma loop_unroll(1)
        for (int j = 0; j < 8; ++j) {
            const int e = s_i32_ld_g_inc(&ip);
            if (e < 0 || e >= 256) continue;
            int u = rp_e2u[e];
            if (u < 0) {
                u = U++;
                rp_e2u[e] = u;
                rp_exp[u] = e;
                rp_cnt[u] = 0;
            }
            const int m = rp_cnt[u];
            if ((m & 1) == 0) ++uc2_tot;
            int5 tc = {m, u, 0, 0, 0};
            s_i32_st_tnsr_s(tc, u_tok, t | (j << 8));
            rp_cnt[u] = m + 1;
        }
    }

    const int use_m2_only = (plan_mode != 4 && (T <= 6 || uc2_tot <= 24));
    int c1_n = 0, c2_n = 0, c3_n = 0, c4_n = 0;
    #pragma loop_unroll(1)
    for (int u = 0; u < U; ++u) {
        int5 uc = {u, 0, 0, 0, 0};
        s_i32_st_tnsr_s(uc, u_exp, rp_exp[u]);
        const int m = rp_cnt[u];
        int ii = 0;
        if (use_m2_only) {
            if (m >= 2) {
                const int n2 = m >> 1;
                #pragma loop_unroll(1)
                for (int k2 = 0; k2 < n2; ++k2) {
                    rp_q2[c2_n++] = (u << 6) | (ii << 2) | 1;
                    ii += 2;
                }
            }
            if (m - ii == 1) rp_q1[c1_n++] = (u << 6) | (ii << 2) | 0;
        } else {
            if (m >= 4) {
                const int n4 = m >> 2;
                #pragma loop_unroll(1)
                for (int k4 = 0; k4 < n4; ++k4) {
                    rp_q4[c4_n++] = (u << 6) | (ii << 2) | 3;
                    ii += 4;
                }
            }
            const int rem = m - ii;
            if (rem == 3) {
                if (plan_mode != 4) rp_q3[c3_n++] = (u << 6) | (ii << 2) | 2;
                else                rp_q4[c4_n++] = (u << 6) | (ii << 2) | 2;
            } else if (rem == 2) {
                rp_q2[c2_n++] = (u << 6) | (ii << 2) | 1;
            } else if (rem == 1) {
                rp_q1[c1_n++] = (u << 6) | (ii << 2) | 0;
            }
        }
    }

    int5 endc = {MAX_U, 0, 0, 0, 0};
    s_i32_st_tnsr_s(endc, u_exp, U);

    const int UC = c4_n + c3_n + c2_n + c1_n;
    #pragma loop_unroll(1)
    for (int c = 0; c < 24; ++c) { rp_load[c] = 0; rp_qcnt[c] = 0; }

    int cls_cnt[4] = {c4_n, c3_n, c2_n, c1_n};
    int cls_gs[4], cls_cost[4];
    int wf_on = 0, wf_target = 68;
    if (plan_mode == 4) {
        cls_cnt[1] = 0;
        cls_gs[0] = 4; cls_cost[0] = 60;
        cls_gs[1] = 4; cls_cost[1] = 48;
        cls_gs[2] = 4; cls_cost[2] = 44;
        cls_gs[3] = 4; cls_cost[3] = 40;
    } else if (UC <= 28 && (UC + c4_n + c3_n) <= 30) {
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
            const int tot_work = c4_n * 62 + c3_n * 48 + c2_n * 36 + c1_n * 30;
            wf_target = (((tot_work + 23) * 2731) >> 16) + 4;
            if (wf_target < 68) wf_target = 68;
        }
    }

    int cur_empty = 0;
    #pragma loop_unroll(1)
    for (int cls = 0; cls < 4; ++cls) {
        const int cnt = cls_cnt[cls];
        const int gstep = cls_gs[cls];
        const int cost = cls_cost[cls];
        const int do_wf = (cls == 3 && wf_on);
        #pragma loop_unroll(1)
        for (int i = 0; i < cnt; ++i) {
            const int code = (cls == 0) ? rp_q4[i] : ((cls == 1) ? rp_q3[i] : ((cls == 2) ? rp_q2[i] : rp_q1[i]));
            int g = 0;
            #pragma loop_unroll(1)
            for (; g < 4; ) {
                int best_, bl_;
                if (cur_empty < 24) {
                    best_ = cur_empty++;
                    bl_ = 0;
                } else {
                    int b0 = 0,  l0 = rp_load[0],  b1 = 6,  l1 = rp_load[6];
                    int b2 = 12, l2 = rp_load[12], b3 = 18, l3 = rp_load[18];
                    #pragma loop_unroll(1)
                    for (int k_ = 1; k_ < 6; ++k_) {
                        const int v0 = rp_load[0  + k_]; if (v0 < l0) { l0 = v0; b0 = 0  + k_; }
                        const int v1 = rp_load[6  + k_]; if (v1 < l1) { l1 = v1; b1 = 6  + k_; }
                        const int v2 = rp_load[12 + k_]; if (v2 < l2) { l2 = v2; b2 = 12 + k_; }
                        const int v3 = rp_load[18 + k_]; if (v3 < l3) { l3 = v3; b3 = 18 + k_; }
                    }
                    if (l1 < l0) { l0 = l1; b0 = b1; }
                    if (l3 < l2) { l2 = l3; b2 = b3; }
                    best_ = (l2 < l0) ? b2 : b0;
                    bl_   = (l2 < l0) ? l2 : l0;
                }
                int g0_, gs_, c_;
                if (do_wf && g == 0 && bl_ + cost > wf_target) {
                    g0_ = 0; gs_ = 2; c_ = 16; g = 2;
                } else if (do_wf && g == 2) {
                    g0_ = 2; gs_ = 2; c_ = 16; g = 4;
                } else {
                    g0_ = g; gs_ = gstep; c_ = cost; g += gstep;
                }
                const int qi_ = rp_qcnt[best_]++;
                int5 qc_ = {qi_, best_, 0, 0, 0};
                s_i32_st_tnsr_s(qc_, u_m4, code | (g0_ << 13) | ((gs_ - 1) << 16));
                rp_load[best_] = bl_ + c_;
            }
        }
    }

    #pragma loop_unroll(1)
    for (int c = 0; c < 24; ++c) {
        int5 nc = {MAX_Q, c, 0, 0, 0};
        s_i32_st_tnsr_s(nc, u_m4, rp_qcnt[c]);
    }
    int5 c0 = {0, 0, 0, 0, 0};
    s_i32_st_tnsr_s(c0, u_m2, 0x5638);
    s_i32_st_tnsr_s(endc, u_m1, UC);
    s_i32_st_tnsr_s(endc, u_m2, 0);
}
