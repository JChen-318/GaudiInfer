// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Fused Top-8-of-256 MoE Router + Exact Softmax Renorm + 24-TPC LPT Scheduler (1 Launch!).
// Eliminates 40 separate q4m_route256 launches + 40 SOB barriers on V=4/6/8/16!
// Bit-identical top-8 expert selection and BF16-rounded softmax weights to q4m_route256_gaudi2.c!
// Uses a single sentinel-fenced VPU->SPU SRAM handoff across all T tokens (ZERO per-token sync!).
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
// Index space: [1] (1 TPC). Params: plan_mode (i32: 0=default, 1=m4-split, 2=m4+m2-split).
#include "ink_math_gaudi2.h"

__local__ float64 rp_ws[4];
__local__ int     rp_e2u[256];
__local__ int     rp_exp[128];
__local__ int     rp_cnt[128];
__local__ int     rp_q4[128];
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

static inline float64 rp_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, RP256_ALL_DG, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, RP256_ALL_DG, x);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, x);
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

void main(tensor logits, tensor w_sint, tensor x_sc, tensor idx_scr, tensor rw,
          tensor u_exp, tensor u_tok, tensor u_m1, tensor u_m2, tensor u_m4, int plan_mode)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int T     = get_dim_size(rw, 1);         // 2..16
    const int MAX_U = get_dim_size(u_exp, 0) - 1;
    const int MAX_Q = get_dim_size(u_m4, 0) - 1;

    const int64 ulanes = (int64)read_lane_id_4b_b();
    const uint64 l8    = read_lane_id_4b_b() & 7u;
    const uint64 c4u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4  = *((uchar256*)&c4u);
    const uchar256 c2  = *((uchar256*)&c2u);
    const uchar256 c1  = *((uchar256*)&c1u);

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
    const float64 lane_f = v_convert_i32_to_f32_b(ulanes, 0);

    // Phase 1: Exact Top-8-of-256 routing + softmax renorm for all T tokens
    // Pack each token's 8 expert IDs into a single 64-lane vector per 8 tokens (2 vector stores total!)
    int64 pack0 = (int64)0, pack1 = (int64)0;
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

        const float64 ov = rp_key_to_f32(ok);
        const float64 mx = rp_key_to_f32(tmax);
        const float64 ow = v_f32_sel_less_f32_b(lane_f, 8.0f, rp_exp1(ov - mx), 0.0f);
        const float64 wn = ow * ink_recip(rp_sum64(ow, c4, c2, c1));
        const float64_pair_t wp = {wn, wn};
        v_f32_st_tnsr_partial(c0, rw, v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wp)).v1, 7, 0);

        const int64 e8 = (int64)255 - (ok & (int64)0xff);
        // Replicate lanes 0..7 across all 8 groups of 8 lanes, then insert into token slot t's 8-lane slice!
        const int64 e_sw  = v_i32_mov_group_b(e8, 0xffffffff, 63, e8);
        const int64 e_dg0 = v_i32_sel_less_i32_b(ulanes, (int64)8, e8, e_sw);
        const int64 e_rep = v_i32_mov_dual_group_all_b(e_dg0, 0xffffffff, 0, 0, 0, 0, RP256_ALL_DG, e_dg0);
        // Lane (g*8 + l8) gets e8[l8] when g == (t & 7)!
        const int64 g_id = ulanes >> 3;
        if (t < 8) {
            pack0 = v_i32_sel_eq_i32_b(g_id, (int64)t, e_rep, pack0);
        } else {
            pack1 = v_i32_sel_eq_i32_b(g_id, (int64)(t - 8), e_rep, pack1);
        }
    }

    // Store packed expert IDs + dual sentinel vector (1-2 vector stores total!)
    {
        int5 sc0 = {0, 0, 0, 0, 0}, sc1 = {0, 1, 0, 0, 0}, sc2 = {0, 2, 0, 0, 0};
        v_i32_st_tnsr(sc0, idx_scr, pack0);
        if (T > 8) v_i32_st_tnsr(sc1, idx_scr, pack1);
        const int64 sent = v_i32_sel_eq_i32_b(ulanes, (int64)0, (int64)(int)mag0, (int64)(int)mag1);
        v_i32_st_tnsr(sc2, idx_scr, sent);
    }

    // Overlap SLM zero-init while VPU stores drain to SRAM!
    #pragma loop_unroll(16)
    for (int i = 0; i < 256; ++i) rp_e2u[i] = -1;

    // Wait for VPU stores to become visible to SPU L0D
    for (int poll = 0; poll < 4096; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        const unsigned g0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, idx_scr), SW_L0CD);
        const unsigned g1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, idx_scr), SW_L0CD);
        if (g0 == mag0 && g1 == mag1) break;
    }

    // Phase 2: O(1) Expert Deduplicator + Exact 24-TPC LPT Scheduler!
    int U = 0;
    for (int t = 0; t < T; ++t) {
        int5 ic = {(t & 7) << 3, t >> 3, 0, 0, 0};
        __global__ int* ip = (__global__ int*)gen_addr(ic, idx_scr);
        for (int j = 0; j < 8; ++j) {
            const int e = s_i32_ld_g_inc(&ip, SW_L0CD);
            if (e < 0 || e >= 256) continue;
            int u = rp_e2u[e];
            if (u < 0) {
                u = U++;
                rp_e2u[e] = u;
                rp_exp[u] = e;
                rp_cnt[u] = 0;
            }
            const int m = rp_cnt[u];
            int5 tc = {m, u, 0, 0, 0};
            s_i32_st_tnsr_s(tc, u_tok, t | (j << 8));
            rp_cnt[u] = m + 1;
        }
    }

    int c1_n = 0, c2_n = 0, c4_n = 0;
    for (int u = 0; u < U; ++u) {
        int5 uc = {u, 0, 0, 0, 0};
        s_i32_st_tnsr_s(uc, u_exp, rp_exp[u]);
        const int m = rp_cnt[u];
        int ii = 0;
        while (ii + 4 <= m) {
            rp_q4[c4_n++] = (u << 6) | (ii << 2) | 3;
            ii += 4;
        }
        const int rem = m - ii;
        if (rem == 3)      rp_q4[c4_n++] = (u << 6) | (ii << 2) | 2;
        else if (rem == 2) rp_q2[c2_n++] = (u << 6) | (ii << 2) | 1;
        else if (rem == 1) rp_q1[c1_n++] = (u << 6) | (ii << 2) | 0;
    }

    int5 endc = {MAX_U, 0, 0, 0, 0};
    s_i32_st_tnsr_s(endc, u_exp, U);

    const int UC = c4_n + c2_n + c1_n;
    int gs4 = (UC <= 28) ? 2 : 4;
    int gs2 = (UC <= 12) ? 2 : 4;
    int gs1 = (UC <= 28) ? 2 : 4;
    if (plan_mode == 1) {
        gs4 = (UC <= 48) ? 2 : 4;
        gs2 = (UC <= 12) ? 2 : 4;
        gs1 = (UC <= 28) ? 2 : 4;
    } else if (plan_mode == 2) {
        gs4 = (UC <= 52) ? 2 : 4;
        gs2 = (UC <= 48) ? 2 : 4;
        gs1 = (UC <= 28) ? 2 : 4;
    }
    const int cost4 = (gs4 == 2) ? 30 : 60;
    const int cost2 = (gs2 == 2) ? 22 : 44;
    const int cost1 = (gs1 == 2) ? 18 : 34;

    #pragma loop_unroll(8)
    for (int c = 0; c < 24; ++c) { rp_load[c] = 0; rp_qcnt[c] = 0; }

    int cur = 0, cur_empty = 0;
    // Emit largest tasks first for optimal LPT packing:
    // If gs1 == 4 (cost1=34) > cost4 (30 when gs4=2), emit whole-m1 BEFORE half-m4/half-m2 so LPT stays strictly descending!
    #define RP_EMIT_TASK(CODE, GSTEP, COST) do {                                                    \
        for (int g_ = 0; g_ < 4; g_ += (GSTEP)) {                                                   \
            int best_, bl_;                                                                         \
            if (cur_empty < 24) {                                                                   \
                best_ = cur_empty++;                                                                \
                bl_ = 0;                                                                            \
            } else {                                                                                \
                int b0 = 0,  l0 = rp_load[0],  b1 = 6,  l1 = rp_load[6];                            \
                int b2 = 12, l2 = rp_load[12], b3 = 18, l3 = rp_load[18];                           \
                _Pragma("loop_unroll(5)")                                                           \
                for (int k_ = 1; k_ < 6; ++k_) {                                                    \
                    const int v0 = rp_load[0  + k_]; if (v0 < l0) { l0 = v0; b0 = 0  + k_; }        \
                    const int v1 = rp_load[6  + k_]; if (v1 < l1) { l1 = v1; b1 = 6  + k_; }        \
                    const int v2 = rp_load[12 + k_]; if (v2 < l2) { l2 = v2; b2 = 12 + k_; }        \
                    const int v3 = rp_load[18 + k_]; if (v3 < l3) { l3 = v3; b3 = 18 + k_; }        \
                }                                                                                   \
                if (l1 < l0) { l0 = l1; b0 = b1; }                                                  \
                if (l3 < l2) { l2 = l3; b2 = b3; }                                                  \
                best_ = (l2 < l0) ? b2 : b0;                                                        \
                bl_   = (l2 < l0) ? l2 : l0;                                                        \
            }                                                                                       \
            const int qi_ = rp_qcnt[best_]++;                                                       \
            int5 qc_ = {qi_, best_, 0, 0, 0};                                                       \
            s_i32_st_tnsr_s(qc_, u_m4, (CODE) | (g_ << 13) | (((GSTEP) - 1) << 16));                \
            rp_load[best_] = bl_ + (COST);                                                          \
        }                                                                                           \
    } while (0)

    if (cost2 >= cost1 && cost1 >= cost4) {
        // plan_mode=1: m2(44) >= m1(34) >= m4_split(30)
        for (int i = 0; i < c2_n; ++i) RP_EMIT_TASK(rp_q2[i], gs2, cost2);
        for (int i = 0; i < c1_n; ++i) RP_EMIT_TASK(rp_q1[i], gs1, cost1);
        for (int i = 0; i < c4_n; ++i) RP_EMIT_TASK(rp_q4[i], gs4, cost4);
    } else if (cost1 >= cost4 && cost4 >= cost2) {
        // plan_mode=2: m1(34) >= m4_split(30) >= m2_split(22)
        for (int i = 0; i < c1_n; ++i) RP_EMIT_TASK(rp_q1[i], gs1, cost1);
        for (int i = 0; i < c4_n; ++i) RP_EMIT_TASK(rp_q4[i], gs4, cost4);
        for (int i = 0; i < c2_n; ++i) RP_EMIT_TASK(rp_q2[i], gs2, cost2);
    } else {
        // plan_mode=0 (or small UC): m4 >= m2 >= m1
        for (int i = 0; i < c4_n; ++i) {
            const int base_code = rp_q4[i];
            for (int g = 0; g < 4; g += gs4) {
                const int best = cur;
                cur = (cur == 23) ? 0 : (cur + 1);
                if (cur_empty < 24) ++cur_empty;
                const int qi = rp_qcnt[best]++;
                int5 qc = {qi, best, 0, 0, 0};
                s_i32_st_tnsr_s(qc, u_m4, base_code | (g << 13) | ((gs4 - 1) << 16));
                rp_load[best] += cost4;
            }
        }
        for (int i = 0; i < c2_n; ++i) RP_EMIT_TASK(rp_q2[i], gs2, cost2);
        for (int i = 0; i < c1_n; ++i) RP_EMIT_TASK(rp_q1[i], gs1, cost1);
    }
    #undef RP_EMIT_TASK

    for (int c = 0; c < 24; ++c) {
        int5 nc = {MAX_Q, c, 0, 0, 0};
        s_i32_st_tnsr_s(nc, u_m4, rp_qcnt[c]);
    }
    int5 c0 = {0, 0, 0, 0, 0};
    s_i32_st_tnsr_s(c0, u_m2, 0x5638);
    s_i32_st_tnsr_s(endc, u_m1, UC);
    s_i32_st_tnsr_s(endc, u_m2, 0);
}
