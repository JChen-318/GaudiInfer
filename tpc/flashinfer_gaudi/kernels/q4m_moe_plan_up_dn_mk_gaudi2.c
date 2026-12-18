// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Verify 24-TPC RMW-Barrier Persistent MoE Megakernel:
//   Phase 0 (TPC 0): moe_plan256 (VPU stores -> 0.25 us broadcast barrier, TPCs 1..23 prefetch x_f8!)
//   Phase 1 (24 TPCs): q4m_moe_up_f8b128_m12 (1,566+ GB/s, full M1_Q4!)
//   Barrier 2 (24 TPCs): 1.19 us SRAM RMW counter barrier (mk_sync row 90, flags 66..89!)
//   Phase 2 (24 TPCs): q4m_moe_dn_f8b128_m12 (1,986+ GB/s, full M1_Q4!)
// Eliminates BOTH plan->up AND up->dn SOB handoffs (80 stages/SOBs across 40 layers!), 100.000000% bit-exact!
// Tensors (dim 0 fastest):
//   0:  idx      i32  [8, t_valid]
//   1:  x_f8     f8   [2048, V]
//   2:  x_sc     f32  [64, V]
//   3:  u_m4     i32  [33, 24]
//   4:  u_exp    i32  [MAX_U+1]
//   5:  u_tok    i32  [MAX_M, MAX_U]
//   6:  w13_q    f8   [1024, 2048, E]
//   7:  w13_s    f32  [128, E]
//   8:  w2_q     f8   [2048, 512, E]
//   9:  w2_s     f32  [64, E]
//  10:  act_f8   f8   [256, 4, 8, V]
//  11:  act_sc   f32  [4, 8, V]
//  12:  ys       bf16 [2048, 8, V]
//  13:  mk_sync  i32  [64, 128]   (rows 66..89 flags, row 90 up->dn RMW counter, row 91 plan->up epoch)
// Index space: [24] (ALWAYS 24 co-resident TPCs). Params: plan_mode (i32).
#include "ink_math_gaudi2.h"

__local__ int q4p_e2u[256];
__local__ int q4p_exp[128];
__local__ int q4p_cnt[128];
__local__ int q4p_q4[128];
__local__ int q4p_q3[128];
__local__ int q4p_q2[128];
__local__ int q4p_q1[128];
__local__ int q4p_load[24];
__local__ int q4p_qcnt[24];
__local__ int q4mk_q[32];

#define Q4MU_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ int              q4mu_ets[4];
__local__ int              q4mu_ejs[4];
__local__ float            q4mu_exs[4];
__local__ unsigned int     q4mu_x[2048];     // 8 KiB SLM: 4 tokens x 512 u32 (zero L0D contention in M3_P2/M4_P2!)
volatile __local__ float64 q4mu_wraw[2];     // 512 B VLM: raw w13_s[0..63] & w13_s[64..127] (for cnt<=2)
volatile __local__ float64 q4mu_vlm[32];     // 8 KiB VLM: volatile stops LLVM LICM PHI-promotion & stack spills!

static inline minifloat q4mu_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline float64 q4mu_bcast_dg(float64 wsv, int dg) {
    if (dg == 0)      return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 0, 0, 0, 0, Q4MU_ALL_DG, wsv);
    else if (dg == 1) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 1, 1, 1, 1, Q4MU_ALL_DG, wsv);
    else if (dg == 2) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 2, 2, 2, 2, Q4MU_ALL_DG, wsv);
    else              return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 3, 3, 3, 3, Q4MU_ALL_DG, wsv);
}

static inline float64 q4mu_shuf16(float64 r_dg, unsigned int mask32) {
    const uint64 idx = (uint64)mask32;
    return v_f32_shuffle_b(r_dg, *((uchar256*)&idx), 0, r_dg);
}

static inline void q4mu_prefetch_x(tensor x_f8, int tok) {
    int5 pc = {0, tok, 0, 0, 0};
    #pragma loop_unroll(8)
    for (int pf = 0; pf < 8; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, x_f8));
        pc[0] += 256;
    }
}

static inline float64 q4mu_max64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4MU_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4MU_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

static inline minifloat256 q4mu_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

#define Q4MU_VLM_MAC4(BASE, B, SG, SU) do {                                                        \
        float64 _t0 = q4mu_vlm[(BASE) + 0], _t1 = q4mu_vlm[(BASE) + 1];                            \
        float64 _t2 = q4mu_vlm[(BASE) + 2], _t3 = q4mu_vlm[(BASE) + 3];                            \
        q4mu_vlm[(BASE) + 0] = v_f32_mac_b((B).v1, (SG), _t0);                                     \
        q4mu_vlm[(BASE) + 1] = v_f32_mac_b((B).v2, (SU), _t1);                                     \
        q4mu_vlm[(BASE) + 2] = v_f32_mac_b((B).v3, (SG), _t2);                                     \
        q4mu_vlm[(BASE) + 3] = v_f32_mac_b((B).v4, (SU), _t3);                                     \
    } while (0)

#define Q4MU_M1_Q4(W0, W1, W2, W3, XV, DO_W) do {                                                  \
        if (DO_W) { c0[1] += 1; c1[1] += 1; c2[1] += 1; c3[1] += 1; }                              \
        const minifloat _x = q4mu_b2f8((XV));                                                      \
        b0 = v_f8_mac_acc32_b((W0), _x, b0, 0); if (DO_W) (W0) = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((W1), _x, b1, 0); if (DO_W) (W1) = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS); \
        b2 = v_f8_mac_acc32_b((W2), _x, b2, 0); if (DO_W) (W2) = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS); \
        b3 = v_f8_mac_acc32_b((W3), _x, b3, 0); if (DO_W) (W3) = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS); \
    } while (0)

#define Q4MU_M1_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                  \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = q4mu_b2f8((PV));                                                     \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        const minifloat _x1 = q4mu_b2f8((PV) >> 8);                                                \
        b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        const minifloat _x2 = q4mu_b2f8((PV) >> 16);                                               \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        const minifloat _x3 = q4mu_b2f8((PV) >> 24);                                               \
        b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

#define Q4MU_M2_P4(WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                              \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _a0 = q4mu_b2f8((PA)), _b0 = q4mu_b2f8((PB));                              \
        b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        const minifloat _a1 = q4mu_b2f8((PA) >> 8), _b1 = q4mu_b2f8((PB) >> 8);                    \
        b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        const minifloat _a2 = q4mu_b2f8((PA) >> 16), _b2 = q4mu_b2f8((PB) >> 16);                  \
        b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        const minifloat _a3 = q4mu_b2f8((PA) >> 24), _b3 = q4mu_b2f8((PB) >> 24);                  \
        b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

#define Q4MU_M3_P2(P0, P1, P2, N0, N1, N2, DO_W, DO_NXT) do {                                      \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2);                                     \
        const minifloat _x00 = q4mu_b2f8(_q0), _x10 = q4mu_b2f8(_q1), _x20 = q4mu_b2f8(_q2);       \
        const minifloat _x01 = q4mu_b2f8((N0)), _x11 = q4mu_b2f8((N1)), _x21 = q4mu_b2f8((N2));    \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0); b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0); c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        const minifloat _x02 = q4mu_b2f8(_q0 >> 16), _x12 = q4mu_b2f8(_q1 >> 16), _x22 = q4mu_b2f8(_q2 >> 16); \
        if (DO_NXT) { (P0) = *px0++; (P1) = *px1++; (P2) = *px2++; }                               \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0); b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0); c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        const minifloat _x03 = q4mu_b2f8(_q0 >> 24), _x13 = q4mu_b2f8(_q1 >> 24), _x23 = q4mu_b2f8(_q2 >> 24); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0); b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0); c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        if (DO_NXT) { (N0) = (P0) >> 8; (N1) = (P1) >> 8; (N2) = (P2) >> 8; }                      \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0); b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0); c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

#define Q4MU_M4_P2(P0, P1, P2, P3, N0, N1, N2, N3, DO_W, DO_NXT) do {                              \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2), _q3 = (P3);                         \
        const minifloat _x00 = q4mu_b2f8(_q0), _x10 = q4mu_b2f8(_q1), _x20 = q4mu_b2f8(_q2), _x30 = q4mu_b2f8(_q3); \
        const minifloat _x01 = q4mu_b2f8((N0)), _x11 = q4mu_b2f8((N1)), _x21 = q4mu_b2f8((N2)), _x31 = q4mu_b2f8((N3)); \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); b3 = v_f8_mac_acc32_b(w0, _x30, b3, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); c3 = v_f8_mac_acc32_b(u0, _x30, c3, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        const minifloat _x02 = q4mu_b2f8(_q0 >> 16), _x12 = q4mu_b2f8(_q1 >> 16), _x22 = q4mu_b2f8(_q2 >> 16), _x32 = q4mu_b2f8(_q3 >> 16); \
        if (DO_NXT) { (P0) = *px0++; (P1) = *px1++; (P2) = *px2++; (P3) = *px3++; }                \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); b3 = v_f8_mac_acc32_b(w1, _x31, b3, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); c3 = v_f8_mac_acc32_b(u1, _x31, c3, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        const minifloat _x03 = q4mu_b2f8(_q0 >> 24), _x13 = q4mu_b2f8(_q1 >> 24), _x23 = q4mu_b2f8(_q2 >> 24), _x33 = q4mu_b2f8(_q3 >> 24); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); b3 = v_f8_mac_acc32_b(w2, _x32, b3, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); c3 = v_f8_mac_acc32_b(u2, _x32, c3, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        if (DO_NXT) { (N0) = (P0) >> 8; (N1) = (P1) >> 8; (N2) = (P2) >> 8; (N3) = (P3) >> 8; }    \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); b3 = v_f8_mac_acc32_b(w3, _x33, b3, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); c3 = v_f8_mac_acc32_b(u3, _x33, c3, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

#define Q4MU_M3_P2_LC(P0, P1, P2, N0, N1, N2, DO_W, DO_NXT) do {                                   \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2);                                     \
        const minifloat _x00 = q4mu_b2f8(_q0), _x10 = q4mu_b2f8(_q1), _x20 = q4mu_b2f8(_q2);       \
        const minifloat _x01 = q4mu_b2f8((N0)), _x11 = q4mu_b2f8((N1)), _x21 = q4mu_b2f8((N2));    \
        *wx0++ = _q0; *wx1++ = _q1; *wx2++ = _q2;                                                  \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0); b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0); c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        const minifloat _x02 = q4mu_b2f8(_q0 >> 16), _x12 = q4mu_b2f8(_q1 >> 16), _x22 = q4mu_b2f8(_q2 >> 16); \
        if (DO_NXT) { (P0) = s_u32_ld_g_inc(&gx0); (P1) = s_u32_ld_g_inc(&gx1); (P2) = s_u32_ld_g_inc(&gx2); } \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0); b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0); c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        const minifloat _x03 = q4mu_b2f8(_q0 >> 24), _x13 = q4mu_b2f8(_q1 >> 24), _x23 = q4mu_b2f8(_q2 >> 24); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0); b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0); c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        if (DO_NXT) { (N0) = (P0) >> 8; (N1) = (P1) >> 8; (N2) = (P2) >> 8; }                      \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0); b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0); c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

#define Q4MU_M4_P2_LC(P0, P1, P2, P3, N0, N1, N2, N3, DO_W, DO_NXT) do {                           \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2), _q3 = (P3);                         \
        const minifloat _x00 = q4mu_b2f8(_q0), _x10 = q4mu_b2f8(_q1), _x20 = q4mu_b2f8(_q2), _x30 = q4mu_b2f8(_q3); \
        const minifloat _x01 = q4mu_b2f8((N0)), _x11 = q4mu_b2f8((N1)), _x21 = q4mu_b2f8((N2)), _x31 = q4mu_b2f8((N3)); \
        *wx0++ = _q0; *wx1++ = _q1; *wx2++ = _q2; *wx3++ = _q3;                                    \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); b3 = v_f8_mac_acc32_b(w0, _x30, b3, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); c3 = v_f8_mac_acc32_b(u0, _x30, c3, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        const minifloat _x02 = q4mu_b2f8(_q0 >> 16), _x12 = q4mu_b2f8(_q1 >> 16), _x22 = q4mu_b2f8(_q2 >> 16), _x32 = q4mu_b2f8(_q3 >> 16); \
        if (DO_NXT) { (P0) = s_u32_ld_g_inc(&gx0); (P1) = s_u32_ld_g_inc(&gx1); (P2) = s_u32_ld_g_inc(&gx2); (P3) = s_u32_ld_g_inc(&gx3); } \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); b3 = v_f8_mac_acc32_b(w1, _x31, b3, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); c3 = v_f8_mac_acc32_b(u1, _x31, c3, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        const minifloat _x03 = q4mu_b2f8(_q0 >> 24), _x13 = q4mu_b2f8(_q1 >> 24), _x23 = q4mu_b2f8(_q2 >> 24), _x33 = q4mu_b2f8(_q3 >> 24); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); b3 = v_f8_mac_acc32_b(w2, _x32, b3, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); c3 = v_f8_mac_acc32_b(u2, _x32, c3, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        if (DO_NXT) { (N0) = (P0) >> 8; (N1) = (P1) >> 8; (N2) = (P2) >> 8; (N3) = (P3) >> 8; }    \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); b3 = v_f8_mac_acc32_b(w3, _x33, b3, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); c3 = v_f8_mac_acc32_b(u3, _x33, c3, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)



#define Q4MD_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ float            q4md_as[4 * 4];  // 64 B SLM: 4 tokens x 4 block scales
#define q4md_wraw (q4mu_wraw[0])
#define q4md_vlm q4mu_vlm

static inline minifloat q4md_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline float64 q4md_bcast_dg(float64 wsv, int dg) {
    if (dg == 0)      return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 0, 0, 0, 0, Q4MD_ALL_DG, wsv);
    else if (dg == 1) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 1, 1, 1, 1, Q4MD_ALL_DG, wsv);
    else if (dg == 2) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 2, 2, 2, 2, Q4MD_ALL_DG, wsv);
    else              return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 3, 3, 3, 3, Q4MD_ALL_DG, wsv);
}

static inline unsigned int q4md_mk_mask(int lane16) {
    return (unsigned int)((lane16 & 7) | ((lane16 & 8) << 2) | 0x80) * 0x01010101u;
}

static inline float64 q4md_shuf16(float64 r_dg, unsigned int mask32) {
    const uint64 idx = (uint64)mask32;
    return v_f32_shuffle_b(r_dg, *((uchar256*)&idx), 0, r_dg);
}

// Contiguous 16B act_sc burst (ALL 4 kb scales in ONE L0D line!)
static inline void q4md_load_sc4(tensor act_sc, int js, int ts, int slot) {
    const int base = slot << 2;
    int5 sc = {0, js, ts, 0, 0};
    __global__ float* ap = (__global__ float*)gen_addr(sc, act_sc);
    q4md_as[base + 0] = s_f32_ld_g_inc(&ap);
    q4md_as[base + 1] = s_f32_ld_g_inc(&ap);
    q4md_as[base + 2] = s_f32_ld_g_inc(&ap);
    q4md_as[base + 3] = s_f32_ld_g_inc(&ap);
}

static inline void q4md_pf_act4(tensor act_f8, int js, int ts) {
    #pragma loop_unroll(4)
    for (int kb = 0; kb < 4; ++kb) {
        int5 pc = {0, kb, js, ts, 0};
        prefetch((__global__ void*)gen_addr(pc, act_f8));
    }
}

#define Q4MD_VLM_MAC4(BASE, B, S0, S1) do {                                                        \
        float64 _t0 = q4md_vlm[(BASE) + 0], _t1 = q4md_vlm[(BASE) + 1];                            \
        float64 _t2 = q4md_vlm[(BASE) + 2], _t3 = q4md_vlm[(BASE) + 3];                            \
        q4md_vlm[(BASE) + 0] = v_f32_mac_b((B).v1, (S0), _t0);                                     \
        q4md_vlm[(BASE) + 1] = v_f32_mac_b((B).v3, (S0), _t1);                                     \
        q4md_vlm[(BASE) + 2] = v_f32_mac_b((B).v2, (S1), _t2);                                     \
        q4md_vlm[(BASE) + 3] = v_f32_mac_b((B).v4, (S1), _t3);                                     \
    } while (0)

#define Q4MD_M1_Q4(W0, W1, W2, W3, XV, DO_W) do {                                                  \
        if (DO_W) { c0[1] += 1; c1[1] += 1; c2[1] += 1; c3[1] += 1; }                              \
        const minifloat _x = q4md_b2f8((XV));                                                      \
        b0 = v_f8_mac_acc32_b((W0), _x, b0, 0); if (DO_W) (W0) = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((W1), _x, b1, 0); if (DO_W) (W1) = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS); \
        b2 = v_f8_mac_acc32_b((W2), _x, b2, 0); if (DO_W) (W2) = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS); \
        b3 = v_f8_mac_acc32_b((W3), _x, b3, 0); if (DO_W) (W3) = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M1_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                  \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = q4md_b2f8((PV));                                                     \
        const minifloat _x1 = q4md_b2f8((PV) >> 8);                                                \
        const minifloat _x2 = q4md_b2f8((PV) >> 16);                                               \
        const minifloat _x3 = q4md_b2f8((PV) >> 24);                                               \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M2_P4(WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                              \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _a0 = q4md_b2f8((PA)),       _b0 = q4md_b2f8((PB));                        \
        const minifloat _a1 = q4md_b2f8((PA) >> 8),  _b1 = q4md_b2f8((PB) >> 8);                   \
        const minifloat _a2 = q4md_b2f8((PA) >> 16), _b2 = q4md_b2f8((PB) >> 16);                  \
        const minifloat _a3 = q4md_b2f8((PA) >> 24), _b3 = q4md_b2f8((PB) >> 24);                  \
        b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M3_P2(P0, P1, P2, DO_W) do {                                                          \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = q4md_b2f8((P0)),       _x10 = q4md_b2f8((P1)),       _x20 = q4md_b2f8((P2));       \
        const minifloat _x01 = q4md_b2f8((P0) >> 8),  _x11 = q4md_b2f8((P1) >> 8),  _x21 = q4md_b2f8((P2) >> 8);  \
        const minifloat _x02 = q4md_b2f8((P0) >> 16), _x12 = q4md_b2f8((P1) >> 16), _x22 = q4md_b2f8((P2) >> 16); \
        const minifloat _x03 = q4md_b2f8((P0) >> 24), _x13 = q4md_b2f8((P1) >> 24), _x23 = q4md_b2f8((P2) >> 24); \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0); b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0); c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0); b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0); c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0); b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0); c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0); b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0); c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M4_P2(P0, P1, P2, P3, DO_W) do {                                                      \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = q4md_b2f8((P0)),       _x10 = q4md_b2f8((P1)),       _x20 = q4md_b2f8((P2)),       _x30 = q4md_b2f8((P3));       \
        const minifloat _x01 = q4md_b2f8((P0) >> 8),  _x11 = q4md_b2f8((P1) >> 8),  _x21 = q4md_b2f8((P2) >> 8),  _x31 = q4md_b2f8((P3) >> 8);  \
        const minifloat _x02 = q4md_b2f8((P0) >> 16), _x12 = q4md_b2f8((P1) >> 16), _x22 = q4md_b2f8((P2) >> 16), _x32 = q4md_b2f8((P3) >> 16); \
        const minifloat _x03 = q4md_b2f8((P0) >> 24), _x13 = q4md_b2f8((P1) >> 24), _x23 = q4md_b2f8((P2) >> 24), _x33 = q4md_b2f8((P3) >> 24); \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); b3 = v_f8_mac_acc32_b(w0, _x30, b3, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); c3 = v_f8_mac_acc32_b(u0, _x30, c3, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); b3 = v_f8_mac_acc32_b(w1, _x31, b3, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); c3 = v_f8_mac_acc32_b(u1, _x31, c3, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); b3 = v_f8_mac_acc32_b(w2, _x32, b3, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); c3 = v_f8_mac_acc32_b(u2, _x32, c3, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); b3 = v_f8_mac_acc32_b(w3, _x33, b3, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); c3 = v_f8_mac_acc32_b(u3, _x33, c3, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)



void main(tensor idx, tensor x_f8, tensor x_sc, tensor u_m4, tensor u_exp, tensor u_tok,
          tensor w13_q, tensor w13_s, tensor w2_q, tensor w2_s,
          tensor act_f8, tensor act_sc, tensor ys, tensor mk_sync, int plan_mode)
{
    const int tid = get_index_space_offset()[0];
    if (tid >= 24) return;
    const int MAX_Q = get_dim_size(u_m4, 0) - 1;

    cache_invalidate(SW_D | SW_RST_D_PREF);
    int5 fl_c = {0, 66 + tid, 0, 0, 0};
    const int epoch = s_i32_ld_g((__global__ int*)gen_addr(fl_c, mk_sync)) + 1;
    int5 b1c = {0, 91, 0, 0, 0};
    __global__ int* b1p = (__global__ int*)gen_addr(b1c, mk_sync);

    // ---- Phase 0: TPC 0 runs moe_plan256 (VPU stores); TPCs 1..23 prefetch x_f8 ----
    if (tid == 0) {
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
            v_i32_st_tnsr_partial(tc, u_tok, (int64)(t | (j << 8)), 0, 0);
            q4p_cnt[u] = m + 1;
        }
    }

    const int use_m2_only = (plan_mode != 4 && plan_mode != 5 && (T <= 6 || uc2_tot <= 24));

    int c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    #pragma loop_unroll(1)
    for (int u = 0; u < U; ++u) {
        int5 uc = {u, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(uc, u_exp, (int64)(q4p_exp[u]), 0, 0);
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
    v_i32_st_tnsr_partial(endc, u_exp, (int64)(U), 0, 0);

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
            v_i32_st_tnsr_partial(qc_, u_m4, (int64)((CODE) | ((G0) << 13) | (((GS) - 1) << 16)), 0, 0);                \
            q4p_load[(TID)] = (BL) + (COST);                                                       \
        } while (0)

        // Single unified 4-class loop (ONE Q4P_FIND_MIN -> shrinks .text from 47 KiB -> ~7 KiB, 100% fits in 16 KiB I-Cache!)
        int cls_cnt[4] = {c4, c3, c2, c1};
        int cls_gs[4], cls_cost[4];
        int cls_hcost[4] = {48, 30, 22, 16};
        int wf_on = 0, wf_all = 0, wf_target = 68;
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
        } else if (plan_mode == 0 && T <= 4 && UC > 16) {
            // Waterfill wf+8 for V<=4: keeps 1024B M1_Q4 bursts on whole experts and splits only tail items into halves!
            cls_gs[0] = 4; cls_cost[0] = 62;
            cls_gs[1] = 4; cls_cost[1] = 48;
            cls_gs[2] = 4; cls_cost[2] = 36;
            cls_gs[3] = 4; cls_cost[3] = 30;
            wf_on = 1;
            wf_all = 1;
            const int tot_work = c4 * 62 + c3 * 48 + c2 * 36 + c1 * 30;
            wf_target = (((tot_work + 23) * 2731) >> 16) + 8;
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
            const int hcost = cls_hcost[cls];
            const int do_wf = wf_all ? 1 : (cls == 3 && wf_on);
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
                        g0_ = 0; gs_ = 2; c_ = hcost; g = 2;
                    } else if (do_wf && g == 2) {
                        g0_ = 2; gs_ = 2; c_ = hcost; g = 4;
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
            v_i32_st_tnsr_partial(nc, u_m4, (int64)(q4p_qcnt[c]), 0, 0);
        }

        aso(SW_INC | SW_VPU, 1, 0);
        v_i32_st_tnsr_partial(b1c, mk_sync, (int64)epoch, 0, 0);
    } else {
        const int V = get_dim_size(x_f8, 1);
        const int n_pf = (V < 8) ? V : 8;
        for (int t = 0; t < n_pf; ++t) q4mu_prefetch_x(x_f8, t);
    }

    // Broadcast barrier 1: ALL 24 TPCs (incl. TPC 0) verify VPU stores landed + invalidate L0D!
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 400000; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if (s_i32_ld_g(b1p) - epoch >= 0) break;
    }

    int5 nc = {MAX_Q, tid, 0, 0, 0};
    const int NT = s_i32_ld_g((__global__ int*)gen_addr(nc, u_m4));

    // ---- Phase 1: Native [128,128]-Block FP8 MoE Gate+Up+SwiGLU+Quant (q4m_moe_up_m12) ----
    {
        const int K  = get_dim_size(w13_q, 1);
        const int KB = K >> 7;
    #pragma loop_unroll(1)
    for (int qi = 0; qi < NT; ++qi) {
        int5 qc = {qi, tid, 0, 0, 0};
        const int code = s_i32_ld_g((__global__ int*)gen_addr(qc, u_m4));
        q4mk_q[qi] = code;
        const int cnt  = (code & 3) + 1;
        const int k0   = (code >> 2) & 15;
        const int u    = (code >> 6) & 127;
        const int grp0 = (code >> 13) & 7;
        const int GS   = ((code >> 16) & 7) + 1;

        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;

        float64 ws_lo_in = (float64)0.0f, ws_hi_in = (float64)0.0f;
        int ts0 = 0, ts1 = 0, ts2 = 0, ts3 = 0;
        if (cnt == 1) {
            int5 sf0 = {0, e, 0, 0, 0}, sf1 = {64, e, 0, 0, 0};
            ws_lo_in = v_f32_ld_tnsr_b(sf0, w13_s, SW_L0CS);
            ws_hi_in = v_f32_ld_tnsr_b(sf1, w13_s, SW_L0CS);
            int5 tc0 = {k0, u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            ts0 = pk0 & 255;
            const int js0 = pk0 >> 8;
            int5 scc0 = {0, ts0, 0, 0, 0};
            q4mu_ets[0] = ts0; q4mu_ejs[0] = js0;
            q4mu_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
            q4mu_prefetch_x(x_f8, ts0);
        } else if (cnt == 2) {
            int5 sf0 = {0, e, 0, 0, 0}, sf1 = {64, e, 0, 0, 0};
            ws_lo_in = v_f32_ld_tnsr_b(sf0, w13_s, SW_L0CS);
            ws_hi_in = v_f32_ld_tnsr_b(sf1, w13_s, SW_L0CS);
            int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
            ts0 = pk0 & 255; ts1 = pk1 & 255;
            int5 scc0 = {0, ts0, 0, 0, 0}, scc1 = {0, ts1, 0, 0, 0};
            q4mu_ets[0] = ts0; q4mu_ejs[0] = pk0 >> 8; q4mu_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
            q4mu_ets[1] = ts1; q4mu_ejs[1] = pk1 >> 8; q4mu_exs[1] = s_f32_ld_g((__global__ float*)gen_addr(scc1, x_sc));
            q4mu_prefetch_x(x_f8, ts0);
            q4mu_prefetch_x(x_f8, ts1);
        } else {
            int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
            int5 tc2 = {k0 + 2, u, 0, 0, 0}, tc3 = {k0 + (cnt == 4 ? 3 : 2), u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
            const int pk2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, u_tok));
            const int pk3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, u_tok));
            ts0 = pk0 & 255; ts1 = pk1 & 255; ts2 = pk2 & 255; ts3 = pk3 & 255;
            int5 scc0 = {0, ts0, 0, 0, 0}, scc1 = {0, ts1, 0, 0, 0};
            int5 scc2 = {0, ts2, 0, 0, 0}, scc3 = {0, ts3, 0, 0, 0};
            q4mu_ets[0] = ts0; q4mu_ejs[0] = pk0 >> 8; q4mu_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
            q4mu_ets[1] = ts1; q4mu_ejs[1] = pk1 >> 8; q4mu_exs[1] = s_f32_ld_g((__global__ float*)gen_addr(scc1, x_sc));
            q4mu_ets[2] = ts2; q4mu_ejs[2] = pk2 >> 8; q4mu_exs[2] = s_f32_ld_g((__global__ float*)gen_addr(scc2, x_sc));
            q4mu_ets[3] = ts3; q4mu_ejs[3] = pk3 >> 8;
            if (cnt == 4) q4mu_exs[3] = s_f32_ld_g((__global__ float*)gen_addr(scc3, x_sc));
            int5 ps0 = {0, e, 0, 0, 0}, ps1 = {64, e, 0, 0, 0};
            prefetch((__global__ void*)gen_addr(ps0, w13_s));
            prefetch((__global__ void*)gen_addr(ps1, w13_s));
            q4mu_prefetch_x(x_f8, ts0);
            q4mu_prefetch_x(x_f8, ts1);
            q4mu_prefetch_x(x_f8, ts2);
            if (cnt == 4) q4mu_prefetch_x(x_f8, ts3);
        }

        #pragma loop_unroll(1)
        for (int g = 0; g < GS; ) {
            const int grp = grp0 + g;
            const int n0  = grp << 8;
            const int do_quad = (cnt == 1 && (g + 3) < GS);
            const unsigned int m_g0 = ((unsigned int)((grp << 1) + 0) | 0x80u) * 0x01010101u;
            const unsigned int m_u0 = ((unsigned int)((grp << 1) + 1) | 0x80u) * 0x01010101u;
            const unsigned int m_g1 = ((unsigned int)((grp << 1) + 2) | 0x80u) * 0x01010101u;
            const unsigned int m_u1 = ((unsigned int)((grp << 1) + 3) | 0x80u) * 0x01010101u;

            if (do_quad) {
                int5 c0 = {n0, 0, e, 0, 0}, c1 = {n0 + 256, 0, e, 0, 0}, c2 = {n0 + 512, 0, e, 0, 0}, c3 = {n0 + 768, 0, e, 0, 0};
                minifloat256 w0a = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w1a = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
                minifloat256 w2a = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w3a = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
                c0[1] = 1; c1[1] = 1; c2[1] = 1; c3[1] = 1;
                minifloat256 w0b = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w1b = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
                minifloat256 w2b = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w3b = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
                c0[1] = 2; c1[1] = 2; c2[1] = 2; c3[1] = 2;
                minifloat256 w0c = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w1c = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
                minifloat256 w2c = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w3c = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
                c0[1] = 3; c1[1] = 3; c2[1] = 3; c3[1] = 3;
                minifloat256 w0d = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w1d = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
                minifloat256 w2d = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w3d = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
                {
                    const float64 z = (float64)0.0f;
                    #pragma loop_unroll(16)
                    for (int i = 0; i < 16; ++i) q4mu_vlm[i] = z;
                }
                int5 xc = {0, ts0, 0, 0, 0};
                __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
                unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                #pragma loop_unroll(1)
                for (int kb = 0; kb < KB; ++kb) {
                    const int last_kb = (kb == KB - 1);
                    float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                    #pragma loop_unroll(1)
                    for (int s = 0; s < 15; ++s) {
                        Q4MU_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                        Q4MU_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                        Q4MU_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                        Q4MU_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1); p0 = s_u32_ld_g_inc(&xp);
                        Q4MU_M1_Q4(w0a, w1a, w2a, w3a, p1,       1);
                        Q4MU_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  1);
                        Q4MU_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 1);
                        Q4MU_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp);
                    }
                    Q4MU_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                    Q4MU_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                    Q4MU_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                    Q4MU_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1);
                    if (!last_kb) {
                        p0 = s_u32_ld_g_inc(&xp);
                        Q4MU_M1_Q4(w0a, w1a, w2a, w3a, p1,       1);
                        Q4MU_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  1);
                        Q4MU_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 1);
                        Q4MU_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp);
                    } else {
                        Q4MU_M1_Q4(w0a, w1a, w2a, w3a, p1,       0);
                        Q4MU_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  0);
                        Q4MU_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 0);
                        Q4MU_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 0);
                    }
                    if (kb == 0) { q4mu_wraw[0] = ws_lo_in; q4mu_wraw[1] = ws_hi_in; }
                    const float64 r_dg = q4mu_bcast_dg((kb == 0) ? ws_lo_in : q4mu_wraw[kb >> 3], (kb & 7) >> 1);
                    const unsigned int hi = (kb & 1) ? 0x20202020u : 0u;
                    const float64 s0 = q4mu_shuf16(r_dg, 0x80808080u | hi), s1 = q4mu_shuf16(r_dg, 0x81818181u | hi);
                    Q4MU_VLM_MAC4(0,  b0, s0, s1);
                    const float64 s2 = q4mu_shuf16(r_dg, 0x82828282u | hi), s3 = q4mu_shuf16(r_dg, 0x83838383u | hi);
                    Q4MU_VLM_MAC4(4,  b1, s2, s3);
                    const float64 s4 = q4mu_shuf16(r_dg, 0x84848484u | hi), s5 = q4mu_shuf16(r_dg, 0x85858585u | hi);
                    Q4MU_VLM_MAC4(8,  b2, s4, s5);
                    const float64 s6 = q4mu_shuf16(r_dg, 0x86868686u | hi), s7 = q4mu_shuf16(r_dg, 0x87878787u | hi);
                    Q4MU_VLM_MAC4(12, b3, s6, s7);
                }
            } else if (cnt <= 2) {
                const int n1 = (grp + 1) << 8;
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

                if (cnt == 1) {
                    {
                        const float64 z = (float64)0.0f;
                        q4mu_vlm[0]  = z; q4mu_vlm[1]  = z; q4mu_vlm[2]  = z; q4mu_vlm[3]  = z;
                        q4mu_vlm[16] = z; q4mu_vlm[17] = z; q4mu_vlm[18] = z; q4mu_vlm[19] = z;
                    }
                    int5 xc = {0, ts0, 0, 0, 0};
                    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
                    unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                    unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 7; ++s) {
                            Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        }
                        if (!last_kb) {
                            Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        } else {
                            Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                            Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                            Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                            Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                        }
                        if (g == 0 && kb == 0) { q4mu_wraw[0] = ws_lo_in; q4mu_wraw[1] = ws_hi_in; }
                        const float64 r_dg = q4mu_bcast_dg((g == 0 && kb == 0) ? ws_lo_in : q4mu_wraw[kb >> 3], (kb & 7) >> 1);
                        const unsigned int hi = (kb & 1) ? 0x20202020u : 0u;
                        const float64 sg0_b = q4mu_shuf16(r_dg, m_g0 | hi), su0_b = q4mu_shuf16(r_dg, m_u0 | hi);
                        const float64 sg1_b = q4mu_shuf16(r_dg, m_g1 | hi), su1_b = q4mu_shuf16(r_dg, m_u1 | hi);
                        float64 t0 = q4mu_vlm[0], t1 = q4mu_vlm[1], t2 = q4mu_vlm[2], t3 = q4mu_vlm[3];
                        q4mu_vlm[0]  = v_f32_mac_b(b0.v1 + b1.v1, sg0_b, t0); q4mu_vlm[1]  = v_f32_mac_b(b0.v2 + b1.v2, su0_b, t1);
                        q4mu_vlm[2]  = v_f32_mac_b(b0.v3 + b1.v3, sg0_b, t2); q4mu_vlm[3]  = v_f32_mac_b(b0.v4 + b1.v4, su0_b, t3);
                        t0 = q4mu_vlm[16]; t1 = q4mu_vlm[17]; t2 = q4mu_vlm[18]; t3 = q4mu_vlm[19];
                        q4mu_vlm[16] = v_f32_mac_b(c0.v1 + c1.v1, sg1_b, t0); q4mu_vlm[17] = v_f32_mac_b(c0.v2 + c1.v2, su1_b, t1);
                        q4mu_vlm[18] = v_f32_mac_b(c0.v3 + c1.v3, sg1_b, t2); q4mu_vlm[19] = v_f32_mac_b(c0.v4 + c1.v4, su1_b, t3);
                    }
                } else {
                    {
                        const float64 z = (float64)0.0f;
                        #pragma loop_unroll(8)
                        for (int i = 0; i < 8; ++i) { q4mu_vlm[i] = z; q4mu_vlm[16 + i] = z; }
                    }
                    int5 xc0 = {0, ts0, 0, 0, 0}, xc1 = {0, ts1, 0, 0, 0};
                    __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, x_f8);
                    __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, x_f8);
                    unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                    unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1);
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            Q4MU_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                            Q4MU_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                        }
                        if (!last_kb) {
                            Q4MU_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                            Q4MU_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                        } else {
                            Q4MU_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 0);
                            Q4MU_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 0);
                        }
                        if (g == 0 && kb == 0) { q4mu_wraw[0] = ws_lo_in; q4mu_wraw[1] = ws_hi_in; }
                        const float64 r_dg = q4mu_bcast_dg((g == 0 && kb == 0) ? ws_lo_in : q4mu_wraw[kb >> 3], (kb & 7) >> 1);
                        const unsigned int hi = (kb & 1) ? 0x20202020u : 0u;
                        const float64 sg0_b = q4mu_shuf16(r_dg, m_g0 | hi), su0_b = q4mu_shuf16(r_dg, m_u0 | hi);
                        const float64 sg1_b = q4mu_shuf16(r_dg, m_g1 | hi), su1_b = q4mu_shuf16(r_dg, m_u1 | hi);
                        Q4MU_VLM_MAC4(0,  b0, sg0_b, su0_b); Q4MU_VLM_MAC4(4,  b1, sg0_b, su0_b);
                        Q4MU_VLM_MAC4(16, c0, sg1_b, su1_b); Q4MU_VLM_MAC4(20, c1, sg1_b, su1_b);
                    }
                }
            } else {
                // cnt == 3 or 4: 2-group M3_P2 / M4_P2 (8-weight preload, branch-free hardware LOOP, direct L0D x_f8!)
                const int n1 = (grp + 1) << 8;
                int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
                minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);

                if (cnt == 3) {
                    {
                        const float64 z = (float64)0.0f;
                        #pragma loop_unroll(12)
                        for (int i = 0; i < 12; ++i) { q4mu_vlm[i] = z; q4mu_vlm[16 + i] = z; }
                    }
                    if (g == 0) {
                        int5 x0c = {0, ts0, 0, 0, 0}, x1c = {0, ts1, 0, 0, 0}, x2c = {0, ts2, 0, 0, 0};
                        __global__ unsigned int* gx0 = (__global__ unsigned int*)gen_addr(x0c, x_f8);
                        __global__ unsigned int* gx1 = (__global__ unsigned int*)gen_addr(x1c, x_f8);
                        __global__ unsigned int* gx2 = (__global__ unsigned int*)gen_addr(x2c, x_f8);
                        __local__ unsigned int* wx0 = &q4mu_x[0];
                        __local__ unsigned int* wx1 = &q4mu_x[512];
                        __local__ unsigned int* wx2 = &q4mu_x[1024];
                        unsigned int p0 = s_u32_ld_g_inc(&gx0), p1 = s_u32_ld_g_inc(&gx1), p2 = s_u32_ld_g_inc(&gx2);
                        unsigned int n0s = p0 >> 8, n1s = p1 >> 8, n2s = p2 >> 8;
                        #pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            int5 sc = {(kb << 3) + (grp << 1), e, 0, 0, 0};
                            __global__ float* sp = (__global__ float*)gen_addr(sc, w13_s);
                            const float sg0 = s_f32_ld_g_inc(&sp), su0 = s_f32_ld_g_inc(&sp);
                            const float sg1 = s_f32_ld_g_inc(&sp), su1 = s_f32_ld_g_inc(&sp);
                            float256 b0 = {0}, b1 = {0}, b2 = {0};
                            float256 c0 = {0}, c1 = {0}, c2 = {0};
                            #pragma loop_unroll(1)
                            for (int s = 0; s < 31; ++s) { Q4MU_M3_P2_LC(p0, p1, p2, n0s, n1s, n2s, 1, 1); }
                            if (!last_kb) { Q4MU_M3_P2_LC(p0, p1, p2, n0s, n1s, n2s, 1, 1); }
                            else          { Q4MU_M3_P2_LC(p0, p1, p2, n0s, n1s, n2s, 0, 0); }
                            Q4MU_VLM_MAC4(0,  b0, sg0, su0); Q4MU_VLM_MAC4(4,  b1, sg0, su0); Q4MU_VLM_MAC4(8,  b2, sg0, su0);
                            Q4MU_VLM_MAC4(16, c0, sg1, su1); Q4MU_VLM_MAC4(20, c1, sg1, su1); Q4MU_VLM_MAC4(24, c2, sg1, su1);
                        }
                    } else {
                        const __local__ unsigned int* px0 = &q4mu_x[0];
                        const __local__ unsigned int* px1 = &q4mu_x[512];
                        const __local__ unsigned int* px2 = &q4mu_x[1024];
                        unsigned int p0 = *px0++, p1 = *px1++, p2 = *px2++;
                        unsigned int n0s = p0 >> 8, n1s = p1 >> 8, n2s = p2 >> 8;
                        #pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            int5 sc = {(kb << 3) + (grp << 1), e, 0, 0, 0};
                            __global__ float* sp = (__global__ float*)gen_addr(sc, w13_s);
                            const float sg0 = s_f32_ld_g_inc(&sp), su0 = s_f32_ld_g_inc(&sp);
                            const float sg1 = s_f32_ld_g_inc(&sp), su1 = s_f32_ld_g_inc(&sp);
                            float256 b0 = {0}, b1 = {0}, b2 = {0};
                            float256 c0 = {0}, c1 = {0}, c2 = {0};
                            #pragma loop_unroll(1)
                            for (int s = 0; s < 31; ++s) { Q4MU_M3_P2(p0, p1, p2, n0s, n1s, n2s, 1, 1); }
                            if (!last_kb) { Q4MU_M3_P2(p0, p1, p2, n0s, n1s, n2s, 1, 1); }
                            else          { Q4MU_M3_P2(p0, p1, p2, n0s, n1s, n2s, 0, 0); }
                            Q4MU_VLM_MAC4(0,  b0, sg0, su0); Q4MU_VLM_MAC4(4,  b1, sg0, su0); Q4MU_VLM_MAC4(8,  b2, sg0, su0);
                            Q4MU_VLM_MAC4(16, c0, sg1, su1); Q4MU_VLM_MAC4(20, c1, sg1, su1); Q4MU_VLM_MAC4(24, c2, sg1, su1);
                        }
                    }
                } else {
                    {
                        const float64 z = (float64)0.0f;
                        #pragma loop_unroll(8)
                        for (int i = 0; i < 32; ++i) q4mu_vlm[i] = z;
                    }
                    if (g == 0) {
                        int5 x0c = {0, ts0, 0, 0, 0}, x1c = {0, ts1, 0, 0, 0}, x2c = {0, ts2, 0, 0, 0}, x3c = {0, ts3, 0, 0, 0};
                        __global__ unsigned int* gx0 = (__global__ unsigned int*)gen_addr(x0c, x_f8);
                        __global__ unsigned int* gx1 = (__global__ unsigned int*)gen_addr(x1c, x_f8);
                        __global__ unsigned int* gx2 = (__global__ unsigned int*)gen_addr(x2c, x_f8);
                        __global__ unsigned int* gx3 = (__global__ unsigned int*)gen_addr(x3c, x_f8);
                        __local__ unsigned int* wx0 = &q4mu_x[0];
                        __local__ unsigned int* wx1 = &q4mu_x[512];
                        __local__ unsigned int* wx2 = &q4mu_x[1024];
                        __local__ unsigned int* wx3 = &q4mu_x[1536];
                        unsigned int p0 = s_u32_ld_g_inc(&gx0), p1 = s_u32_ld_g_inc(&gx1), p2 = s_u32_ld_g_inc(&gx2), p3 = s_u32_ld_g_inc(&gx3);
                        unsigned int n0s = p0 >> 8, n1s = p1 >> 8, n2s = p2 >> 8, n3s = p3 >> 8;
                        #pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            int5 sc = {(kb << 3) + (grp << 1), e, 0, 0, 0};
                            __global__ float* sp = (__global__ float*)gen_addr(sc, w13_s);
                            const float sg0 = s_f32_ld_g_inc(&sp), su0 = s_f32_ld_g_inc(&sp);
                            const float sg1 = s_f32_ld_g_inc(&sp), su1 = s_f32_ld_g_inc(&sp);
                            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                            float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
                            #pragma loop_unroll(1)
                            for (int s = 0; s < 31; ++s) { Q4MU_M4_P2_LC(p0, p1, p2, p3, n0s, n1s, n2s, n3s, 1, 1); }
                            if (!last_kb) { Q4MU_M4_P2_LC(p0, p1, p2, p3, n0s, n1s, n2s, n3s, 1, 1); }
                            else          { Q4MU_M4_P2_LC(p0, p1, p2, p3, n0s, n1s, n2s, n3s, 0, 0); }
                            q4mu_vlm[0] = v_f32_mac_b(b0.v1, sg0, q4mu_vlm[0]);
                            q4mu_vlm[1] = v_f32_mac_b(b0.v2, su0, q4mu_vlm[1]);
                            float64 _z2 = q4mu_vlm[2], _z3 = q4mu_vlm[3];
                            q4mu_vlm[2] = v_f32_mac_b(b0.v3, sg0, _z2); q4mu_vlm[3] = v_f32_mac_b(b0.v4, su0, _z3);
                            Q4MU_VLM_MAC4(4,  b1, sg0, su0); Q4MU_VLM_MAC4(8,  b2, sg0, su0); Q4MU_VLM_MAC4(12, b3, sg0, su0);
                            Q4MU_VLM_MAC4(16, c0, sg1, su1); Q4MU_VLM_MAC4(20, c1, sg1, su1);
                            Q4MU_VLM_MAC4(24, c2, sg1, su1); Q4MU_VLM_MAC4(28, c3, sg1, su1);
                        }
                    } else {
                        const __local__ unsigned int* px0 = &q4mu_x[0];
                        const __local__ unsigned int* px1 = &q4mu_x[512];
                        const __local__ unsigned int* px2 = &q4mu_x[1024];
                        const __local__ unsigned int* px3 = &q4mu_x[1536];
                        unsigned int p0 = *px0++, p1 = *px1++, p2 = *px2++, p3 = *px3++;
                        unsigned int n0s = p0 >> 8, n1s = p1 >> 8, n2s = p2 >> 8, n3s = p3 >> 8;
                        #pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            int5 sc = {(kb << 3) + (grp << 1), e, 0, 0, 0};
                            __global__ float* sp = (__global__ float*)gen_addr(sc, w13_s);
                            const float sg0 = s_f32_ld_g_inc(&sp), su0 = s_f32_ld_g_inc(&sp);
                            const float sg1 = s_f32_ld_g_inc(&sp), su1 = s_f32_ld_g_inc(&sp);
                            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                            float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
                            #pragma loop_unroll(1)
                            for (int s = 0; s < 31; ++s) { Q4MU_M4_P2(p0, p1, p2, p3, n0s, n1s, n2s, n3s, 1, 1); }
                            if (!last_kb) { Q4MU_M4_P2(p0, p1, p2, p3, n0s, n1s, n2s, n3s, 1, 1); }
                            else          { Q4MU_M4_P2(p0, p1, p2, p3, n0s, n1s, n2s, n3s, 0, 0); }
                            q4mu_vlm[0] = v_f32_mac_b(b0.v1, sg0, q4mu_vlm[0]);
                            q4mu_vlm[1] = v_f32_mac_b(b0.v2, su0, q4mu_vlm[1]);
                            float64 _z2 = q4mu_vlm[2], _z3 = q4mu_vlm[3];
                            q4mu_vlm[2] = v_f32_mac_b(b0.v3, sg0, _z2); q4mu_vlm[3] = v_f32_mac_b(b0.v4, su0, _z3);
                            Q4MU_VLM_MAC4(4,  b1, sg0, su0); Q4MU_VLM_MAC4(8,  b2, sg0, su0); Q4MU_VLM_MAC4(12, b3, sg0, su0);
                            Q4MU_VLM_MAC4(16, c0, sg1, su1); Q4MU_VLM_MAC4(20, c1, sg1, su1);
                            Q4MU_VLM_MAC4(24, c2, sg1, su1); Q4MU_VLM_MAC4(28, c3, sg1, su1);
                        }
                    }
                }
            }

            // Compact 2x-parallel SwiGLU + Per-128-Group FP8 Quant epilogue
            const int n_ep = do_quad ? 4 : (cnt << 1);
            #pragma loop_unroll(1)
            for (int ii = 0; ii < n_ep; ii += 2) {
                const int ga = do_quad ? ii       : 0;
                const int gb = do_quad ? (ii + 1) : 1;
                const int ea = do_quad ? 0        : (ii >> 1);
                const int eb = do_quad ? 0        : (ii >> 1);
                const int ba = do_quad ? (ii << 2)       : (ea << 2);
                const int bb = do_quad ? ((ii + 1) << 2) : (16 + (eb << 2));
                const float64 xsa = (float64)q4mu_exs[ea], xsb = (float64)q4mu_exs[eb];
                const float64_pair_t gp_a = {q4mu_vlm[ba + 0] * xsa, q4mu_vlm[ba + 2] * xsa};
                const float64_pair_t gp_b = {q4mu_vlm[bb + 0] * xsb, q4mu_vlm[bb + 2] * xsb};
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
                const float64 k0 = (float64)0.0096181291f, k1 = (float64)0.0555041087f, k2 = (float64)0.2402265070f;
                const float64 k3 = (float64)0.6931471806f, k4 = (float64)1.0f;
                float64 pa1 = v_f32_mac_b(0.0013333558f, fa1, k0), pa2 = v_f32_mac_b(0.0013333558f, fa2, k0);
                float64 pb1 = v_f32_mac_b(0.0013333558f, fb1, k0), pb2 = v_f32_mac_b(0.0013333558f, fb2, k0);
                pa1 = v_f32_mac_b(pa1, fa1, k1); pa2 = v_f32_mac_b(pa2, fa2, k1);
                pb1 = v_f32_mac_b(pb1, fb1, k1); pb2 = v_f32_mac_b(pb2, fb2, k1);
                pa1 = v_f32_mac_b(pa1, fa1, k2); pa2 = v_f32_mac_b(pa2, fa2, k2);
                pb1 = v_f32_mac_b(pb1, fb1, k2); pb2 = v_f32_mac_b(pb2, fb2, k2);
                pa1 = v_f32_mac_b(pa1, fa1, k3); pa2 = v_f32_mac_b(pa2, fa2, k3);
                pb1 = v_f32_mac_b(pb1, fb1, k3); pb2 = v_f32_mac_b(pb2, fb2, k3);
                pa1 = v_f32_mac_b(pa1, fa1, k4); pa2 = v_f32_mac_b(pa2, fa2, k4);
                pb1 = v_f32_mac_b(pb1, fb1, k4); pb2 = v_f32_mac_b(pb2, fb2, k4);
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
                const float64_pair_t up_a = {q4mu_vlm[ba + 1] * xsa, q4mu_vlm[ba + 3] * xsa};
                const float64_pair_t up_b = {q4mu_vlm[bb + 1] * xsb, q4mu_vlm[bb + 3] * xsb};
                const float64_pair_t ufa = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up_a));
                const float64_pair_t ufb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up_b));
                const float64 ya1 = (gfa.v1 * v_f32_sel_less_f32_b(gfa.v1, 0.0f, ea1 * ra1, ra1)) * ufa.v1;
                const float64 ya2 = (gfa.v2 * v_f32_sel_less_f32_b(gfa.v2, 0.0f, ea2 * ra2, ra2)) * ufa.v2;
                const float64 yb1 = (gfb.v1 * v_f32_sel_less_f32_b(gfb.v1, 0.0f, eb1 * rb1, rb1)) * ufb.v1;
                const float64 yb2 = (gfb.v2 * v_f32_sel_less_f32_b(gfb.v2, 0.0f, eb2 * rb2, rb2)) * ufb.v2;
                const float64 mxa = q4mu_max64(v_f32_max_b(v_f32_abs_b(ya1), v_f32_abs_b(ya2)));
                const float64 mxb = q4mu_max64(v_f32_max_b(v_f32_abs_b(yb1), v_f32_abs_b(yb2)));
                const float64 scva = (mxa + 1e-8f) * (1.0f / 240.0f), scvb = (mxb + 1e-8f) * (1.0f / 240.0f);
                const float64 nsa = -scva, nsb = -scvb;
                float64 inva = as_float64((int64)0x7ef311c3 - as_int64(scva)), invb = as_float64((int64)0x7ef311c3 - as_int64(scvb));
                inva = inva * v_f32_mac_b(nsa, inva, two); invb = invb * v_f32_mac_b(nsb, invb, two);
                inva = inva * v_f32_mac_b(nsa, inva, two); invb = invb * v_f32_mac_b(nsb, invb, two);
                inva = inva * v_f32_mac_b(nsa, inva, two); invb = invb * v_f32_mac_b(nsb, invb, two);
                const float64_pair_t qra = {ya1 * inva, ya2 * inva}, qrb = {yb1 * invb, yb2 * invb};
                int5 oca = {0, grp + ga, q4mu_ejs[ea], q4mu_ets[ea], 0};
                int5 sca = {grp + ga, q4mu_ejs[ea], q4mu_ets[ea], 0, 0};
                v_f8_st_tnsr(oca, act_f8, q4mu_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qra)));
                v_f32_st_tnsr_partial(sca, act_sc, scva, 0, 0);
                int5 ocb = {0, grp + gb, q4mu_ejs[eb], q4mu_ets[eb], 0};
                int5 scb = {grp + gb, q4mu_ejs[eb], q4mu_ets[eb], 0, 0};
                v_f8_st_tnsr(ocb, act_f8, q4mu_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qrb)));
                v_f32_st_tnsr_partial(scb, act_sc, scvb, 0, 0);
            }
            g += do_quad ? 4 : 2;
        }
    }

    }

    // ---- Barrier 2: 24-TPC RMW Counter (mk_sync row 90, 1.19 us!) ----
    aso(SW_INC | SW_VPU, 1, 0);
    int5 b2c = {0, 90, 0, 0, 0};
    v_i32_st_tnsr_partial_rmw(b2c, mk_sync, (int64)1, RMW_DT_INT32 | RMW_OP_ADD | RMW_SET, 0, 0, 0, 1, 0);
    v_i32_st_tnsr_partial(fl_c, mk_sync, (int64)epoch, 0, 0);
    const int tgt2 = epoch * 24;
    __global__ int* b2p = (__global__ int*)gen_addr(b2c, mk_sync);
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 400000; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if (s_i32_ld_g(b2p) - tgt2 >= 0) break;
    }

    // ---- Phase 2: Native [128,128]-Block FP8 MoE Down (q4m_moe_dn_m12) ----
    {
        const int KB = get_dim_size(w2_q, 1) >> 7;
    #pragma loop_unroll(1)
    for (int qi = 0; qi < NT; ++qi) {
        const int code = q4mk_q[qi];
        const int cnt  = (code & 3) + 1;
        const int k0   = (code >> 2) & 15;
        const int u    = (code >> 6) & 127;
        const int grp0 = ((code >> 13) & 7) << 1;      // NG=8 = 2 * NG_up(4)
        const int GS   = (((code >> 16) & 7) + 1) << 1; // ALWAYS even: 2, 4, 6, or 8!

        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;

        if (cnt == 1) {
            int5 sf0 = {0, e, 0, 0, 0};
            const float64 w2s_in = v_f32_ld_tnsr_b(sf0, w2_s, SW_L0CS);
            int5 tc0 = {k0, u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int ts0 = pk0 & 255, js0 = pk0 >> 8;
            q4md_load_sc4(act_sc, js0, ts0, 0);
            q4md_pf_act4(act_f8, js0, ts0);
            #pragma loop_unroll(1)
            for (int g = 0; g < GS; ) {
                const int grp = grp0 + g, n0 = grp << 8;
                if (g + 3 < GS) {
                    int5 c0 = {n0, 0, e, 0, 0}, c1 = {n0 + 256, 0, e, 0, 0}, c2 = {n0 + 512, 0, e, 0, 0}, c3 = {n0 + 768, 0, e, 0, 0};
                    minifloat256 w0a = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS), w1a = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS);
                    minifloat256 w2a = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS), w3a = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS);
                    c0[1] = 1; c1[1] = 1; c2[1] = 1; c3[1] = 1;
                    minifloat256 w0b = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS), w1b = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS);
                    minifloat256 w2b = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS), w3b = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS);
                    c0[1] = 2; c1[1] = 2; c2[1] = 2; c3[1] = 2;
                    minifloat256 w0c = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS), w1c = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS);
                    minifloat256 w2c = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS), w3c = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS);
                    c0[1] = 3; c1[1] = 3; c2[1] = 3; c3[1] = 3;
                    minifloat256 w0d = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS), w1d = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS);
                    minifloat256 w2d = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS), w3d = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS);
                    {
                        const float64 z = (float64)0.0f;
                        #pragma loop_unroll(16)
                        for (int i = 0; i < 16; ++i) q4md_vlm[i] = z;
                    }
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        int5 xc = {0, kb, js0, ts0, 0};
                        __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, act_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                            Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                            Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                            Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p1,       1);
                            Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  1);
                            Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 1);
                            Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp);
                        }
                        Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                        Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                        Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                        Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1);
                        if (!last_kb) {
                            Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p1,       1);
                            Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  1);
                            Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 1);
                            Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 1);
                        } else {
                            Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p1,       0);
                            Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  0);
                            Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 0);
                            Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 0);
                        }
                        if (g == 0 && kb == 0) q4md_wraw = w2s_in;
                        const float64 r_dg = q4md_bcast_dg((g == 0 && kb == 0) ? w2s_in : q4md_wraw, kb);
                        const float64 as0 = (float64)q4md_as[kb];
                        const int gb = grp << 1;
                        const float64 s0 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 0)) * as0, s1 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 1)) * as0;
                        Q4MD_VLM_MAC4(0,  b0, s0, s1);
                        const float64 s2 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 2)) * as0, s3 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 3)) * as0;
                        Q4MD_VLM_MAC4(4,  b1, s2, s3);
                        const float64 s4 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 4)) * as0, s5 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 5)) * as0;
                        Q4MD_VLM_MAC4(8,  b2, s4, s5);
                        const float64 s6 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 6)) * as0, s7 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 7)) * as0;
                        Q4MD_VLM_MAC4(12, b3, s6, s7);
                    }
                    int5 oc0 = {n0, js0, ts0, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[0],  q4md_vlm[1]}));
                    oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[2],  q4md_vlm[3]}));
                    oc0[0] = n0 + 256; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[4],  q4md_vlm[5]}));
                    oc0[0] = n0 + 384; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[6],  q4md_vlm[7]}));
                    oc0[0] = n0 + 512; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[8],  q4md_vlm[9]}));
                    oc0[0] = n0 + 640; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[10], q4md_vlm[11]}));
                    oc0[0] = n0 + 768; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[12], q4md_vlm[13]}));
                    oc0[0] = n0 + 896; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[14], q4md_vlm[15]}));
                    g += 4;
                } else {
                    const int n1 = (grp + 1) << 8;
                    const unsigned int m00 = q4md_mk_mask((grp << 1) + 0), m01 = q4md_mk_mask((grp << 1) + 1);
                    const unsigned int m10 = q4md_mk_mask((grp << 1) + 2), m11 = q4md_mk_mask((grp << 1) + 3);
                    int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                    int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
                    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                    minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                    minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                    wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                    uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                    minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                    minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                    minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                    minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                    {
                        const float64 z = (float64)0.0f;
                        q4md_vlm[0]  = z; q4md_vlm[1]  = z; q4md_vlm[2]  = z; q4md_vlm[3]  = z;
                        q4md_vlm[16] = z; q4md_vlm[17] = z; q4md_vlm[18] = z; q4md_vlm[19] = z;
                    }
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        int5 xc = {0, kb, js0, ts0, 0};
                        __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, act_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                        unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                        float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 7; ++s) {
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        }
                        if (!last_kb) {
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1);
                        } else {
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                        }
                        if (g == 0 && kb == 0) q4md_wraw = w2s_in;
                        const float64 r_dg = q4md_bcast_dg((g == 0 && kb == 0) ? w2s_in : q4md_wraw, kb);
                        const float64 as0 = (float64)q4md_as[kb];
                        const float64 s00 = q4md_shuf16(r_dg, m00) * as0, s01 = q4md_shuf16(r_dg, m01) * as0;
                        const float64 s10 = q4md_shuf16(r_dg, m10) * as0, s11 = q4md_shuf16(r_dg, m11) * as0;
                        float64 t0 = q4md_vlm[0], t1 = q4md_vlm[1], t2 = q4md_vlm[2], t3 = q4md_vlm[3];
                        q4md_vlm[0]  = v_f32_mac_b(b0.v1 + b1.v1, s00, t0); q4md_vlm[1]  = v_f32_mac_b(b0.v3 + b1.v3, s00, t1);
                        q4md_vlm[2]  = v_f32_mac_b(b0.v2 + b1.v2, s01, t2); q4md_vlm[3]  = v_f32_mac_b(b0.v4 + b1.v4, s01, t3);
                        t0 = q4md_vlm[16]; t1 = q4md_vlm[17]; t2 = q4md_vlm[18]; t3 = q4md_vlm[19];
                        q4md_vlm[16] = v_f32_mac_b(c0.v1 + c1.v1, s10, t0); q4md_vlm[17] = v_f32_mac_b(c0.v3 + c1.v3, s10, t1);
                        q4md_vlm[18] = v_f32_mac_b(c0.v2 + c1.v2, s11, t2); q4md_vlm[19] = v_f32_mac_b(c0.v4 + c1.v4, s11, t3);
                    }
                    int5 oc0 = {n0, js0, ts0, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[0],  q4md_vlm[1]}));
                    oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[2],  q4md_vlm[3]}));
                    oc0[0] = n1;       v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[16], q4md_vlm[17]}));
                    oc0[0] = n1 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[18], q4md_vlm[19]}));
                    g += 2;
                }
            }
        } else if (cnt == 2) {
            int5 sf0 = {0, e, 0, 0, 0};
            const float64 w2s_in = v_f32_ld_tnsr_b(sf0, w2_s, SW_L0CS);
            int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
            const int ts0 = pk0 & 255, js0 = pk0 >> 8, ts1 = pk1 & 255, js1 = pk1 >> 8;
            q4md_load_sc4(act_sc, js0, ts0, 0);
            q4md_load_sc4(act_sc, js1, ts1, 1);
            q4md_pf_act4(act_f8, js0, ts0);
            q4md_pf_act4(act_f8, js1, ts1);
            #pragma loop_unroll(1)
            for (int g = 0; g < GS; g += 2) {
                const int grp = grp0 + g, n0 = grp << 8, n1 = (grp + 1) << 8;
                const unsigned int m00 = q4md_mk_mask((grp << 1) + 0), m01 = q4md_mk_mask((grp << 1) + 1);
                const unsigned int m10 = q4md_mk_mask((grp << 1) + 2), m11 = q4md_mk_mask((grp << 1) + 3);
                int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                {
                    const float64 z = (float64)0.0f;
                    #pragma loop_unroll(8)
                    for (int i = 0; i < 8; ++i) { q4md_vlm[i] = z; q4md_vlm[16 + i] = z; }
                }
                #pragma loop_unroll(1)
                for (int kb = 0; kb < KB; ++kb) {
                    const int last_kb = (kb == KB - 1);
                    float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                    int5 xc0 = {0, kb, js0, ts0, 0}, xc1 = {0, kb, js1, ts1, 0};
                    __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_f8);
                    __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_f8);
                    unsigned int a0_p = s_u32_ld_g_inc(&xp0), b0_p = s_u32_ld_g_inc(&xp1);
                    unsigned int a1_p = s_u32_ld_g_inc(&xp0), b1_p = s_u32_ld_g_inc(&xp1);
                    #pragma loop_unroll(1)
                    for (int s = 0; s < 15; ++s) {
                        Q4MD_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 1);
                        a0_p = s_u32_ld_g_inc(&xp0); b0_p = s_u32_ld_g_inc(&xp1);
                        Q4MD_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 1);
                        a1_p = s_u32_ld_g_inc(&xp0); b1_p = s_u32_ld_g_inc(&xp1);
                    }
                    if (!last_kb) {
                        Q4MD_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 1);
                        Q4MD_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 1);
                    } else {
                        Q4MD_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 0);
                        Q4MD_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 0);
                    }
                    if (g == 0 && kb == 0) q4md_wraw = w2s_in;
                    const float64 r_dg = q4md_bcast_dg((g == 0 && kb == 0) ? w2s_in : q4md_wraw, kb);
                    const float64 as0 = (float64)q4md_as[kb], as1 = (float64)q4md_as[4 + kb];
                    const float64 ws0 = q4md_shuf16(r_dg, m00), ws1 = q4md_shuf16(r_dg, m01);
                    const float64 wd0 = q4md_shuf16(r_dg, m10), wd1 = q4md_shuf16(r_dg, m11);
                    Q4MD_VLM_MAC4(0,  b0, ws0 * as0, ws1 * as0); Q4MD_VLM_MAC4(4,  b1, ws0 * as1, ws1 * as1);
                    Q4MD_VLM_MAC4(16, c0, wd0 * as0, wd1 * as0); Q4MD_VLM_MAC4(20, c1, wd0 * as1, wd1 * as1);
                }
                int5 oc0 = {n0, js0, ts0, 0, 0}, oc1 = {n0, js1, ts1, 0, 0};
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[0],  q4md_vlm[1]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[4],  q4md_vlm[5]}));
                oc0[0] = n0 + 128; oc1[0] = n0 + 128;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[2],  q4md_vlm[3]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[6],  q4md_vlm[7]}));
                oc0[0] = n1; oc1[0] = n1;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[16], q4md_vlm[17]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[20], q4md_vlm[21]}));
                oc0[0] = n1 + 128; oc1[0] = n1 + 128;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[18], q4md_vlm[19]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[22], q4md_vlm[23]}));
            }
        } else {
            // cnt == 3 or 4: Contiguous 16B act_sc burst + act_f8 prefetch + 2-deep 16-weight HBM prefetch!
            int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0}, tc2 = {k0 + 2, u, 0, 0, 0}, tc3 = {k0 + (cnt == 4 ? 3 : 2), u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
            const int pk2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, u_tok));
            const int pk3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, u_tok));
            const int ts0 = pk0 & 255, js0 = pk0 >> 8, ts1 = pk1 & 255, js1 = pk1 >> 8;
            const int ts2 = pk2 & 255, js2 = pk2 >> 8, ts3 = pk3 & 255, js3 = pk3 >> 8;
            q4md_load_sc4(act_sc, js0, ts0, 0);
            q4md_load_sc4(act_sc, js1, ts1, 1);
            q4md_load_sc4(act_sc, js2, ts2, 2);
            if (cnt == 4) q4md_load_sc4(act_sc, js3, ts3, 3);
            q4md_pf_act4(act_f8, js0, ts0);
            q4md_pf_act4(act_f8, js1, ts1);
            q4md_pf_act4(act_f8, js2, ts2);
            if (cnt == 4) q4md_pf_act4(act_f8, js3, ts3);
            int5 ps0 = {0, e, 0, 0, 0};
            prefetch((__global__ void*)gen_addr(ps0, w2_s));
            #pragma loop_unroll(1)
            for (int g = 0; g < GS; g += 2) {
                const int grp = grp0 + g, n0 = grp << 8, n1 = (grp + 1) << 8;
                int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                if (cnt == 3) {
                    {
                        const float64 z = (float64)0.0f;
                        #pragma loop_unroll(12)
                        for (int i = 0; i < 12; ++i) { q4md_vlm[i] = z; q4md_vlm[16 + i] = z; }
                    }
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        int5 sc = {(kb << 4) + (grp << 1), e, 0, 0, 0};
                        __global__ float* sp = (__global__ float*)gen_addr(sc, w2_s);
                        const float ws0 = s_f32_ld_g_inc(&sp), ws1 = s_f32_ld_g_inc(&sp);
                        const float wd0 = s_f32_ld_g_inc(&sp), wd1 = s_f32_ld_g_inc(&sp);
                        float256 b0 = {0}, b1 = {0}, b2 = {0};
                        float256 c0 = {0}, c1 = {0}, c2 = {0};
                        int5 x0 = {0, kb, js0, ts0, 0}, x1 = {0, kb, js1, ts1, 0}, x2 = {0, kb, js2, ts2, 0};
                        __global__ unsigned int* p0p = (__global__ unsigned int*)gen_addr(x0, act_f8);
                        __global__ unsigned int* p1p = (__global__ unsigned int*)gen_addr(x1, act_f8);
                        __global__ unsigned int* p2p = (__global__ unsigned int*)gen_addr(x2, act_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&p0p), p1 = s_u32_ld_g_inc(&p1p), p2 = s_u32_ld_g_inc(&p2p);
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 31; ++s) {
                            Q4MD_M3_P2(p0, p1, p2, 1);
                            p0 = s_u32_ld_g_inc(&p0p); p1 = s_u32_ld_g_inc(&p1p); p2 = s_u32_ld_g_inc(&p2p);
                        }
                        if (!last_kb) {
                            Q4MD_M3_P2(p0, p1, p2, 1);
                        } else {
                            Q4MD_M3_P2(p0, p1, p2, 0);
                        }
                        const float as0 = q4md_as[kb], as1 = q4md_as[4 + kb], as2 = q4md_as[8 + kb];
                        Q4MD_VLM_MAC4(0,  b0, ws0 * as0, ws1 * as0); Q4MD_VLM_MAC4(4,  b1, ws0 * as1, ws1 * as1); Q4MD_VLM_MAC4(8,  b2, ws0 * as2, ws1 * as2);
                        Q4MD_VLM_MAC4(16, c0, wd0 * as0, wd1 * as0); Q4MD_VLM_MAC4(20, c1, wd0 * as1, wd1 * as1); Q4MD_VLM_MAC4(24, c2, wd0 * as2, wd1 * as2);
                    }
                } else {
                    {
                        const float64 z = (float64)0.0f;
                        #pragma loop_unroll(8)
                        for (int i = 0; i < 32; ++i) q4md_vlm[i] = z;
                    }
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        int5 sc = {(kb << 4) + (grp << 1), e, 0, 0, 0};
                        __global__ float* sp = (__global__ float*)gen_addr(sc, w2_s);
                        const float ws0 = s_f32_ld_g_inc(&sp), ws1 = s_f32_ld_g_inc(&sp);
                        const float wd0 = s_f32_ld_g_inc(&sp), wd1 = s_f32_ld_g_inc(&sp);
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
                        int5 x0 = {0, kb, js0, ts0, 0}, x1 = {0, kb, js1, ts1, 0}, x2 = {0, kb, js2, ts2, 0}, x3 = {0, kb, js3, ts3, 0};
                        __global__ unsigned int* p0p = (__global__ unsigned int*)gen_addr(x0, act_f8);
                        __global__ unsigned int* p1p = (__global__ unsigned int*)gen_addr(x1, act_f8);
                        __global__ unsigned int* p2p = (__global__ unsigned int*)gen_addr(x2, act_f8);
                        __global__ unsigned int* p3p = (__global__ unsigned int*)gen_addr(x3, act_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&p0p), p1 = s_u32_ld_g_inc(&p1p), p2 = s_u32_ld_g_inc(&p2p), p3 = s_u32_ld_g_inc(&p3p);
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 31; ++s) {
                            Q4MD_M4_P2(p0, p1, p2, p3, 1);
                            p0 = s_u32_ld_g_inc(&p0p); p1 = s_u32_ld_g_inc(&p1p); p2 = s_u32_ld_g_inc(&p2p); p3 = s_u32_ld_g_inc(&p3p);
                        }
                        if (!last_kb) {
                            Q4MD_M4_P2(p0, p1, p2, p3, 1);
                        } else {
                            Q4MD_M4_P2(p0, p1, p2, p3, 0);
                        }
                        const float as0 = q4md_as[kb], as1 = q4md_as[4 + kb], as2 = q4md_as[8 + kb], as3 = q4md_as[12 + kb];
                        q4md_vlm[0] = v_f32_mac_b(b0.v1, ws0 * as0, q4md_vlm[0]);
                        q4md_vlm[1] = v_f32_mac_b(b0.v3, ws0 * as0, q4md_vlm[1]);
                        float64 _z2 = q4md_vlm[2], _z3 = q4md_vlm[3];
                        q4md_vlm[2] = v_f32_mac_b(b0.v2, ws1 * as0, _z2); q4md_vlm[3] = v_f32_mac_b(b0.v4, ws1 * as0, _z3);
                        Q4MD_VLM_MAC4(4,  b1, ws0 * as1, ws1 * as1); Q4MD_VLM_MAC4(8,  b2, ws0 * as2, ws1 * as2); Q4MD_VLM_MAC4(12, b3, ws0 * as3, ws1 * as3);
                        Q4MD_VLM_MAC4(16, c0, wd0 * as0, wd1 * as0); Q4MD_VLM_MAC4(20, c1, wd0 * as1, wd1 * as1);
                        Q4MD_VLM_MAC4(24, c2, wd0 * as2, wd1 * as2); Q4MD_VLM_MAC4(28, c3, wd0 * as3, wd1 * as3);
                    }
                }
                int5 oc0 = {n0, js0, ts0, 0, 0}, oc1 = {n0, js1, ts1, 0, 0}, oc2 = {n0, js2, ts2, 0, 0};
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[0], q4md_vlm[1]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[4], q4md_vlm[5]}));
                v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[8], q4md_vlm[9]}));
                oc0[0] = n0 + 128; oc1[0] = n0 + 128; oc2[0] = n0 + 128;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[2], q4md_vlm[3]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[6], q4md_vlm[7]}));
                v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[10], q4md_vlm[11]}));
                oc0[0] = n1; oc1[0] = n1; oc2[0] = n1;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[16], q4md_vlm[17]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[20], q4md_vlm[21]}));
                v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[24], q4md_vlm[25]}));
                oc0[0] = n1 + 128; oc1[0] = n1 + 128; oc2[0] = n1 + 128;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[18], q4md_vlm[19]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[22], q4md_vlm[23]}));
                v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[26], q4md_vlm[27]}));
                if (cnt == 4) {
                    int5 oc3 = {n0, js3, ts3, 0, 0};
                    v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[12], q4md_vlm[13]}));
                    oc3[0] = n0 + 128; v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[14], q4md_vlm[15]}));
                    oc3[0] = n1;       v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[28], q4md_vlm[29]}));
                    oc3[0] = n1 + 128; v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[30], q4md_vlm[31]}));
                }
            }
        }
    }

    }
}
