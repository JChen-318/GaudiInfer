// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Fused T=1 Top-8-of-256 MoE Router + Softmax Renorm + Native [128,128]-Block FP8 MoE Gate+Up+SwiGLU + Quant!
// Eliminates 40 separate q4m_route256 launches + 40 SOB barriers on T=1 decode!
// Each of the 16 TPCs uses its own private row [0..63, tid] of u_exp (4 KiB SRAM) -> 100% race/deadlock-free,
// ZERO cross-TPC polling! tid==0 also writes u_exp[0..7, 0] (consumed by moe_dn_t1) and rw[0..7, 0] (consumed by moe_combine).
// Tensors (dim 0 fastest):
//   0: x_f8    f8   [H, 1]
//   1: x_sc    f32  [64, 1]
//   2: logits  bf16 [>=256, 1]
//   3: w_sint  f32  [>=256]
//   4: u_exp   i32  [64, 16]     (row 0 lanes 0..7 = top-8 expert IDs for moe_dn_t1; lane 63 = per-TPC sentinel)
//   5: rw      f32  [8, 1]
//   6: w13_q   f8   [2*F, H, E]
//   7: w13_s   f32  [((2*F)/128)*(H/128), E]
//   8: act_f8  f8   [256, F/128, J, 1]
//   9: act_sc  f32  [F/128, J, 1]
// Index space: [16] (16 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define Q4RMU_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

volatile __local__ float64 q4rmu_wraw[2];
volatile __local__ float64 q4rmu_vlm[8];

static inline minifloat q4rmu_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline int64 q4rmu_imax64(int64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4RMU_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4RMU_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c4, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c2, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 q4rmu_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4RMU_ALL_DG, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4RMU_ALL_DG, x);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline float64 q4rmu_exp1(float64 x) {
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

static inline int64 q4rmu_pack_key(float64 f, int64 rev_e) {
    const int64 u   = as_int64(f + 0.0f);
    const int64 ord = u ^ ((u >> 31) & (int64)0x7fffffff);
    return (ord & (int64)0xffffff00) | rev_e;
}

static inline float64 q4rmu_key_to_f32(int64 key) {
    const int64 hi = key & (int64)0xffffff00;
    const int64 u  = hi ^ ((hi >> 31) & (int64)0x7fffff00);
    return as_float64(u);
}

static inline float64 q4rmu_bcast_dg(float64 wsv, int dg) {
    if (dg == 0)      return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 0, 0, 0, 0, Q4RMU_ALL_DG, wsv);
    else if (dg == 1) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 1, 1, 1, 1, Q4RMU_ALL_DG, wsv);
    else if (dg == 2) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 2, 2, 2, 2, Q4RMU_ALL_DG, wsv);
    else              return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 3, 3, 3, 3, Q4RMU_ALL_DG, wsv);
}

static inline float64 q4rmu_shuf16(float64 r_dg, unsigned int mask32) {
    const uint64 idx = (uint64)mask32;
    return v_f32_shuffle_b(r_dg, *((uchar256*)&idx), 0, r_dg);
}

static inline float64 q4rmu_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4RMU_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4RMU_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 q4rmu_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

#define Q4RMU_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                    \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = q4rmu_b2f8((PV));                                                    \
        const minifloat _x1 = q4rmu_b2f8((PV) >> 8);                                               \
        const minifloat _x2 = q4rmu_b2f8((PV) >> 16);                                              \
        const minifloat _x3 = q4rmu_b2f8((PV) >> 24);                                              \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

void main(tensor x_f8, tensor x_sc, tensor logits, tensor w_sint, tensor u_exp, tensor rw,
          tensor w13_q, tensor w13_s, tensor act_f8, tensor act_sc)
{
    const int tid = get_index_space_offset()[0];
    if (tid >= 16) return;

    const int u    = tid >> 1;
    const int grp  = (tid & 1) << 1;
    const int n0   = grp << 8;
    const int n1   = (grp + 1) << 8;
    const int KB   = get_dim_size(w13_q, 1) >> 7; // 16

    // ---- Phase 0: Exact Top-8-of-256 MoE Router (all 16 TPCs private sentinel; tid==0 writes rw + row 0!) ----
    const int64 ulanes = (int64)read_lane_id_4b_b();
    const uint64 l8    = read_lane_id_4b_b() & 7u;
    const uint64 c4u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4  = *((uchar256*)&c4u);
    const uchar256 c2  = *((uchar256*)&c2u);
    const uchar256 c1  = *((uchar256*)&c1u);

    int5 scc0 = {0, 0, 0, 0, 0};
    const float xs_s = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));

    int5 mc = {63, tid, 0, 0, 0};
    const unsigned mag = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(mc, u_exp), SW_L0CD)) ^ 0xA5A55A5Au;

    int5 lc0 = {0, 0, 0, 0, 0}, lc1 = {128, 0, 0, 0, 0};
    int5 wsc0 = {0, 0, 0, 0, 0}, wsc1 = {64, 0, 0, 0, 0}, wsc2 = {128, 0, 0, 0, 0}, wsc3 = {192, 0, 0, 0, 0};
    const float64_pair_t f01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(lc0, logits, SW_L0CS));
    const float64_pair_t f23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(lc1, logits, SW_L0CS));
    const float64_pair_t q01 = {f01.v1 * (v_f32_ld_tnsr_b(wsc0, w_sint) * xs_s),
                                f01.v2 * (v_f32_ld_tnsr_b(wsc1, w_sint) * xs_s)};
    const float64_pair_t q23 = {f23.v1 * (v_f32_ld_tnsr_b(wsc2, w_sint) * xs_s),
                                f23.v2 * (v_f32_ld_tnsr_b(wsc3, w_sint) * xs_s)};
    const float64_pair_t b01 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(q01));
    const float64_pair_t b23 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(q23));

    const int64 re0  = (int64)255 - (ulanes << 1);
    const int64 re1  = re0 - (int64)1;
    const int64 kmin = (int64)0x80000000;
    int64 k0 = q4rmu_pack_key(b01.v1, re0),              k1 = q4rmu_pack_key(b01.v2, re1);
    int64 k2 = q4rmu_pack_key(b23.v1, re0 - (int64)128), k3 = q4rmu_pack_key(b23.v2, re1 - (int64)128);

    int64 ok = (int64)0, tmax = (int64)0;
    #pragma loop_unroll(1)
    for (int j = 0; j < 8; ++j) {
        const int64 ma = q4rmu_imax64(v_i32_max_b(v_i32_max_b(k0, k1), v_i32_max_b(k2, k3)), c4, c2, c1);
        if (j == 0) tmax = ma;
        ok = v_i32_sel_eq_i32_b(ulanes, (int64)j, ma, ok);
        k0 = v_i32_sel_eq_i32_b(k0, ma, kmin, k0);
        k1 = v_i32_sel_eq_i32_b(k1, ma, kmin, k1);
        k2 = v_i32_sel_eq_i32_b(k2, ma, kmin, k2);
        k3 = v_i32_sel_eq_i32_b(k3, ma, kmin, k3);
    }

    // Store e8 [0..7] + sentinel mag [8..63] to private row [0..63, tid] IMMEDIATELY!
    const int64 e8 = (int64)255 - (ok & (int64)0xff);
    const int64 out_v = v_i32_sel_less_i32_b(ulanes, (int64)8, e8, (int64)(int)mag);
    int5 stc = {0, tid, 0, 0, 0};
    v_i32_st_tnsr(stc, u_exp, out_v);

    // Overlap VLM zeroing + (tid==0 softmax rw store) while u_exp store drains to SRAM!
    {
        const float64 z = (float64)0.0f;
        #pragma loop_unroll(8)
        for (int i = 0; i < 8; ++i) q4rmu_vlm[i] = z;
    }
    if (tid == 0) {
        const float64 lane_f = v_convert_i32_to_f32_b(ulanes, 0);
        const float64 ov = q4rmu_key_to_f32(ok);
        const float64 mx = q4rmu_key_to_f32(tmax);
        const float64 ow = v_f32_sel_less_f32_b(lane_f, 8.0f, q4rmu_exp1(ov - mx), 0.0f);
        const float64 wn = ow * ink_recip(q4rmu_sum64(ow, c4, c2, c1));
        const float64_pair_t wp = {wn, wn};
        int5 rwc = {0, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(rwc, rw, v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wp)).v1, 7, 0);
    }

    // Fence own SRAM write (single line; typically hits on poll == 0!)
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 4096; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(mc, u_exp), SW_L0CD) == mag) break;
    }

    int5 uc = {u, tid, 0, 0, 0};
    const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
    if (e < 0) return;

    // ---- Phase 1: Native [128,128]-Block FP8 MoE Gate+Up+SwiGLU + Quant (bit-identical to q4m_moe_up_t1!) ----
    int5 sf0 = {0, e, 0, 0, 0}, sf1 = {64, e, 0, 0, 0};
    const float64 ws_lo_in = v_f32_ld_tnsr_b(sf0, w13_s, SW_L0CS);
    const float64 ws_hi_in = v_f32_ld_tnsr_b(sf1, w13_s, SW_L0CS);

    {
        int5 pc = {0, 0, 0, 0, 0};
        #pragma loop_unroll(8)
        for (int pf = 0; pf < 8; ++pf) {
            prefetch((__global__ void*)gen_addr(pc, x_f8));
            pc[0] += 256;
        }
    }

    int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
    int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
    minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
    minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);
    wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
    uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
    minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
    minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
    minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
    minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);

    const unsigned int m_g0 = ((unsigned int)((grp << 1) + 0) | 0x80u) * 0x01010101u;
    const unsigned int m_u0 = ((unsigned int)((grp << 1) + 1) | 0x80u) * 0x01010101u;
    const unsigned int m_g1 = ((unsigned int)((grp << 1) + 2) | 0x80u) * 0x01010101u;
    const unsigned int m_u1 = ((unsigned int)((grp << 1) + 3) | 0x80u) * 0x01010101u;

    int5 xc = {0, 0, 0, 0, 0};
    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
    unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
    unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);

    #pragma loop_unroll(1)
    for (int kb = 0; kb < KB; ++kb) {
        const int last_kb = (kb == KB - 1);
        float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
        #pragma loop_unroll(1)
        for (int s = 0; s < 7; ++s) {
            Q4RMU_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
            Q4RMU_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
            Q4RMU_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
            Q4RMU_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
        }
        if (!last_kb) {
            Q4RMU_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
            Q4RMU_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
            Q4RMU_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
            Q4RMU_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
        } else {
            Q4RMU_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
            Q4RMU_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
            Q4RMU_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
            Q4RMU_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
        }
        if (kb == 0) { q4rmu_wraw[0] = ws_lo_in; q4rmu_wraw[1] = ws_hi_in; }
        const float64 r_dg = q4rmu_bcast_dg((kb == 0) ? ws_lo_in : q4rmu_wraw[kb >> 3], (kb & 7) >> 1);
        const unsigned int hi = (kb & 1) ? 0x20202020u : 0u;
        const float64 sg0_b = q4rmu_shuf16(r_dg, m_g0 | hi), su0_b = q4rmu_shuf16(r_dg, m_u0 | hi);
        const float64 sg1_b = q4rmu_shuf16(r_dg, m_g1 | hi), su1_b = q4rmu_shuf16(r_dg, m_u1 | hi);
        float64 t0 = q4rmu_vlm[0], t1 = q4rmu_vlm[1], t2 = q4rmu_vlm[2], t3 = q4rmu_vlm[3];
        q4rmu_vlm[0] = v_f32_mac_b(b0.v1 + b1.v1, sg0_b, t0); q4rmu_vlm[1] = v_f32_mac_b(b0.v2 + b1.v2, su0_b, t1);
        q4rmu_vlm[2] = v_f32_mac_b(b0.v3 + b1.v3, sg0_b, t2); q4rmu_vlm[3] = v_f32_mac_b(b0.v4 + b1.v4, su0_b, t3);
        t0 = q4rmu_vlm[4]; t1 = q4rmu_vlm[5]; t2 = q4rmu_vlm[6]; t3 = q4rmu_vlm[7];
        q4rmu_vlm[4] = v_f32_mac_b(c0.v1 + c1.v1, sg1_b, t0); q4rmu_vlm[5] = v_f32_mac_b(c0.v2 + c1.v2, su1_b, t1);
        q4rmu_vlm[6] = v_f32_mac_b(c0.v3 + c1.v3, sg1_b, t2); q4rmu_vlm[7] = v_f32_mac_b(c0.v4 + c1.v4, su1_b, t3);
    }

    // Straight-line 2x-parallel SwiGLU + Per-128-Group FP8 Quant
    const float64 xsv = (float64)xs_s;
    const float64_pair_t gp_a = {q4rmu_vlm[0] * xsv, q4rmu_vlm[2] * xsv};
    const float64_pair_t gp_b = {q4rmu_vlm[4] * xsv, q4rmu_vlm[6] * xsv};
    const float64_pair_t gfa = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp_a));
    const float64_pair_t gfb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp_b));
    const float64 ca1 = v_f32_max_b(-v_f32_abs_b(gfa.v1), -87.0f), ca2 = v_f32_max_b(-v_f32_abs_b(gfa.v2), -87.0f);
    const float64 cb1 = v_f32_max_b(-v_f32_abs_b(gfb.v1), -87.0f), cb2 = v_f32_max_b(-v_f32_abs_b(gfb.v2), -87.0f);
    const float64 ta1 = ca1 * 1.4426950408889634f, ta2 = ca2 * 1.4426950408889634f;
    const float64 tb1 = cb1 * 1.4426950408889634f, tb2 = cb2 * 1.4426950408889634f;
    const int64 na1 = v_convert_f32_to_i32_b(ta1, SW_RHNE), na2 = v_convert_f32_to_i32_b(ta2, SW_RHNE);
    const int64 nb1 = v_convert_f32_to_i32_b(tb1, SW_RHNE), nb2 = v_convert_f32_to_i32_b(tb2, SW_RHNE);
    const float64 fa1 = ta1 - v_convert_i32_to_f32_b(na1, 0), fa2 = ta2 - v_convert_i32_to_f32_b(na2, 0);
    const float64 fb1 = tb1 - v_convert_i32_to_f32_b(nb1, 0), fb2 = tb2 - v_convert_i32_to_f32_b(nb2, 0);
    const float64 sk0 = (float64)0.0096181291f, sk1 = (float64)0.0555041087f, sk2 = (float64)0.2402265070f;
    const float64 sk3 = (float64)0.6931471806f, sk4 = (float64)1.0f;
    float64 pa1 = v_f32_mac_b(0.0013333558f, fa1, sk0), pa2 = v_f32_mac_b(0.0013333558f, fa2, sk0);
    float64 pb1 = v_f32_mac_b(0.0013333558f, fb1, sk0), pb2 = v_f32_mac_b(0.0013333558f, fb2, sk0);
    pa1 = v_f32_mac_b(pa1, fa1, sk1); pa2 = v_f32_mac_b(pa2, fa2, sk1);
    pb1 = v_f32_mac_b(pb1, fb1, sk1); pb2 = v_f32_mac_b(pb2, fb2, sk1);
    pa1 = v_f32_mac_b(pa1, fa1, sk2); pa2 = v_f32_mac_b(pa2, fa2, sk2);
    pb1 = v_f32_mac_b(pb1, fb1, sk2); pb2 = v_f32_mac_b(pb2, fb2, sk2);
    pa1 = v_f32_mac_b(pa1, fa1, sk3); pa2 = v_f32_mac_b(pa2, fa2, sk3);
    pb1 = v_f32_mac_b(pb1, fb1, sk3); pb2 = v_f32_mac_b(pb2, fb2, sk3);
    pa1 = v_f32_mac_b(pa1, fa1, sk4); pa2 = v_f32_mac_b(pa2, fa2, sk4);
    pb1 = v_f32_mac_b(pb1, fb1, sk4); pb2 = v_f32_mac_b(pb2, fb2, sk4);
    const float64 ea1 = pa1 * as_float64((na1 + 127) << 23), ea2 = pa2 * as_float64((na2 + 127) << 23);
    const float64 eb1 = pb1 * as_float64((nb1 + 127) << 23), eb2 = pb2 * as_float64((nb2 + 127) << 23);
    const float64 da1 = 1.0f + ea1, da2 = 1.0f + ea2, db1 = 1.0f + eb1, db2 = 1.0f + eb2;
    const float64 nda1 = -da1, nda2 = -da2, ndb1 = -db1, ndb2 = -db2;
    const float64 two = (float64)2.0f;
    float64 ra1 = as_float64((int64)0x7ef311c3 - as_int64(da1)), ra2 = as_float64((int64)0x7ef311c3 - as_int64(da2));
    float64 rb1 = as_float64((int64)0x7ef311c3 - as_int64(db1)), rb2 = as_float64((int64)0x7ef311c3 - as_int64(db2));
    ra1 = ra1 * v_f32_mac_b(nda1, ra1, two); ra2 = ra2 * v_f32_mac_b(nda2, ra2, two);
    rb1 = rb1 * v_f32_mac_b(ndb1, rb1, two); rb2 = rb2 * v_f32_mac_b(ndb2, rb2, two);
    ra1 = ra1 * v_f32_mac_b(nda1, ra1, two); ra2 = ra2 * v_f32_mac_b(nda2, ra2, two);
    rb1 = rb1 * v_f32_mac_b(ndb1, rb1, two); rb2 = rb2 * v_f32_mac_b(ndb2, rb2, two);
    ra1 = ra1 * v_f32_mac_b(nda1, ra1, two); ra2 = ra2 * v_f32_mac_b(nda2, ra2, two);
    rb1 = rb1 * v_f32_mac_b(ndb1, rb1, two); rb2 = rb2 * v_f32_mac_b(ndb2, rb2, two);
    const float64_pair_t up_a = {q4rmu_vlm[1] * xsv, q4rmu_vlm[3] * xsv};
    const float64_pair_t up_b = {q4rmu_vlm[5] * xsv, q4rmu_vlm[7] * xsv};
    const float64_pair_t ufa = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up_a));
    const float64_pair_t ufb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up_b));
    const float64 ya1 = (gfa.v1 * v_f32_sel_less_f32_b(gfa.v1, 0.0f, ea1 * ra1, ra1)) * ufa.v1;
    const float64 ya2 = (gfa.v2 * v_f32_sel_less_f32_b(gfa.v2, 0.0f, ea2 * ra2, ra2)) * ufa.v2;
    const float64 yb1 = (gfb.v1 * v_f32_sel_less_f32_b(gfb.v1, 0.0f, eb1 * rb1, rb1)) * ufb.v1;
    const float64 yb2 = (gfb.v2 * v_f32_sel_less_f32_b(gfb.v2, 0.0f, eb2 * rb2, rb2)) * ufb.v2;
    const float64 mxa = q4rmu_max64(v_f32_max_b(v_f32_abs_b(ya1), v_f32_abs_b(ya2)), c4, c2, c1);
    const float64 mxb = q4rmu_max64(v_f32_max_b(v_f32_abs_b(yb1), v_f32_abs_b(yb2)), c4, c2, c1);
    const float64 scva = (mxa + 1e-8f) * (1.0f / 240.0f), scvb = (mxb + 1e-8f) * (1.0f / 240.0f);
    const float64 nsa = -scva, nsb = -scvb;
    float64 inva = as_float64((int64)0x7ef311c3 - as_int64(scva)), invb = as_float64((int64)0x7ef311c3 - as_int64(scvb));
    inva = inva * v_f32_mac_b(nsa, inva, two); invb = invb * v_f32_mac_b(nsb, invb, two);
    inva = inva * v_f32_mac_b(nsa, inva, two); invb = invb * v_f32_mac_b(nsb, invb, two);
    inva = inva * v_f32_mac_b(nsa, inva, two); invb = invb * v_f32_mac_b(nsb, invb, two);
    const float64_pair_t qra = {ya1 * inva, ya2 * inva}, qrb = {yb1 * invb, yb2 * invb};
    int5 oca = {0, grp + 0, u, 0, 0}, ocb = {0, grp + 1, u, 0, 0};
    int5 sca = {grp + 0, u, 0, 0, 0}, scb = {grp + 1, u, 0, 0, 0};
    v_f8_st_tnsr(oca, act_f8, q4rmu_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qra)));
    v_f8_st_tnsr(ocb, act_f8, q4rmu_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qrb)));
    v_f32_st_tnsr_partial(sca, act_sc, scva, 0, 0);
    v_f32_st_tnsr_partial(scb, act_sc, scvb, 0, 0);
}
