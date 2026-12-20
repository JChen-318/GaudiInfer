// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct-SCAL 24-TPC RMW-Barrier Persistent Zero-Split-K MoE Megakernel
// (`qwen4_fp8_vmoe_mk.o`):
//   Phase 0 (TPC 0):      Deterministic LPT + Waterfill plan (u_exp, u_tok, u_m4) while TPCs 1..23 prefetch x_f8
//   Barrier 1 (24 TPCs):  0.25 us SRAM broadcast epoch barrier (mk_sync row 91)
//   Phase 1 (24 TPCs):    Full-K w13 (M1_Q4 / M2_P4 / M3_P2 / M4_P2, ZERO spills!) + in-reg SwiGLU + per-128 FP8 quant
//   Barrier 2 (24 TPCs):  1.19 us SRAM RMW counter barrier (mk_sync row 90, per-TPC epoch flags rows 66..89)
//   Phase 2 (24 TPCs):    Full-K w2 (M1_Q4 / M2_P4 / M3_P2 / M4_P2, ZERO spills!) -> permuted BF16 out_ys [256, 8, 8, R_pad]
//
// ZERO live vector constants across inner loops -> 0 inner-loop VRF spills!
// Permuted BF16 out_ys pairs directly with qwen4_fp8_vmoe_fin (bit 27 bf16_perm -> 1x unpermute per 256 cols!).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int vmk_e2u[256];
__local__ int vmk_exp[128];
__local__ int vmk_cnt[128];
__local__ int vmk_q4[128];
__local__ int vmk_q3[128];
__local__ int vmk_q2[128];
__local__ int vmk_q1[128];
__local__ int vmk_load[24];
__local__ int vmk_qcnt[24];
__local__ int vmk_q[32];

__local__ int                   vmk_ets[4];
__local__ int                   vmk_ejs[4];
__local__ float                 vmk_exs[4];
__local__ float                 vmk_as[16];     // 4 tokens x 4 kb block scales
__local__ unsigned int          vmk_x[2048];    // 8 KiB SLM: 4 tokens x 512 u32
volatile __local__ float64      vmk_wraw[2];    // 512 B VLM
volatile __local__ float64      vmk_vlm[32];    // 8 KiB VLM
volatile __local__ uchar256     vmk_sh[8];      // 0..3: sh01..sh67, 4: sh_lh, 5..7: c4, c2, c1 (ZERO live VRFs in loops!)
volatile __local__ uint64       vmk_um[2];      // 0: g1_mask, 1: odd_mask

static inline minifloat vmk_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline float64 vmk_pair_dg_f32(float s0, float s1) {
    const float64 a = (float64)s0;
    const float64 b = (float64)s1;
    return v_f32_mov_dual_group_all_b(
        b, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, a);
}

static inline float64 vmk_select_ws_kb_nh(float64 ws_vec, int kb, int nh) {
    float64 w_kb;
    if      (kb == 0) w_kb = v_f32_mov_dual_group_all_b(ws_vec, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
    else if (kb == 1) w_kb = v_f32_mov_dual_group_all_b(ws_vec, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
    else if (kb == 2) w_kb = v_f32_mov_dual_group_all_b(ws_vec, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
    else              w_kb = v_f32_mov_dual_group_all_b(ws_vec, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
    const float64 w_sw = v_f32_mov_group_b(w_kb, DM_ALL_MASK, DM_SWAP_GRP, 0);
    if (nh == 0) {
        return v_f32_mov_dual_group_all_b(w_sw, DM_ALL_MASK, 0, 1, 2, 3,
            SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, w_kb);
    } else {
        return v_f32_mov_dual_group_all_b(w_sw, DM_ALL_MASK, 0, 1, 2, 3,
            SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, w_kb);
    }
}

static inline float64 vmk_combine_lo_f32(float64 a, float64 b) {
    return v_f32_mov_dual_group_all_b(
        b, DM_ALL_MASK, 0, 1, 0, 1,
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, a);
}

static inline float64 vmk_combine_hi_f32(float64 a, float64 b) {
    const float64 a_lo = v_f32_mov_dual_group_all_b(a, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a);
    return v_f32_mov_dual_group_all_b(
        b, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, a_lo);
}

static inline float64 vmk_interleave_halves_f32(float64 x, uchar256 sh_lh, uint64 g1_mask, uint64 odd_mask) {
    const float64 x_sw = v_f32_mov_group_b(x, DM_ALL_MASK, DM_SWAP_GRP, x);
    const float64 a_ev = v_f32_mov_dual_group_all_b(x,    DM_ALL_MASK, 0, 0, 1, 1, DM_ALL_DG, x);
    const float64 a_od = v_f32_mov_dual_group_all_b(x_sw, DM_ALL_MASK, 0, 0, 1, 1, DM_ALL_DG, x_sw);
    float64 tA = v_f32_mov_dual_group_all_b(
        a_od, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, a_ev);
    const float64 tA_sw = v_f32_mov_group_b(tA, DM_ALL_MASK, DM_SWAP_GRP, tA);
    tA = as_float64(v_u32_sel_eq_u32_b(g1_mask, 8u, as_uint64(tA_sw), as_uint64(tA)));

    const float64 b_ev = v_f32_mov_dual_group_all_b(x,    DM_ALL_MASK, 2, 2, 3, 3, DM_ALL_DG, x);
    const float64 b_od = v_f32_mov_dual_group_all_b(x_sw, DM_ALL_MASK, 2, 2, 3, 3, DM_ALL_DG, x_sw);
    float64 tB = v_f32_mov_dual_group_all_b(
        b_od, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, b_ev);
    const float64 tB_sw = v_f32_mov_group_b(tB, DM_ALL_MASK, DM_SWAP_GRP, tB);
    tB = as_float64(v_u32_sel_eq_u32_b(g1_mask, 8u, as_uint64(tB_sw), as_uint64(tB)));

    const float64 sA = v_f32_shuffle_b(tA, sh_lh, 0, tA);
    const float64 sB = v_f32_shuffle_b(tB, sh_lh, 0, tB);
    return as_float64(v_u32_sel_eq_u32_b(odd_mask, 1u, as_uint64(sB), as_uint64(sA)));
}

static inline float64 vmk_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, DM_ALL_MASK, DM_SWAP_GRP, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, vmk_sh[5], 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, vmk_sh[6], 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, vmk_sh[7], 0, x));
    return x;
}

static inline float128 vmk_sigmoid_x2(float128 zc) {
    const float64 knle = -1.4426950408889634f;
    const float64 kone =  1.0f;
    const float64 kc5  =  0.0013333558f;
    const float128 cl = {v_f32_min_b(v_f32_max_b(zc.v1, -87.0f), 87.0f),
                         v_f32_min_b(v_f32_max_b(zc.v2, -87.0f), 87.0f)};
    const float128 u  = v_f32_madd_x2_vvsv_b(cl, knle, 12583039.0f, knle, 0);
    const float128 nk = v_f32_madd_x2_vvsv_b(u, kone, 12583039.0f, kone, SW_NEG);
    const float128 t  = v_f32_madd_x2_b(cl, knle, nk, knle, 0);
    float128 p = v_f32_madd_x2_vvsv_b(t, kc5, 0.0096181291f, kc5, 0);
    p = v_f32_madd_x2_vvsv_b(p, t.v1, 0.0555041087f, t.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, t.v1, 0.2402265070f, t.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, t.v1, 0.6931471806f, t.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, t.v1, 1.0f, t.v2, 0);
    const float128 pw = {as_float64(as_int64(u.v1) << 23), as_float64(as_int64(u.v2) << 23)};
    const float128 d  = v_f32_madd_x2_vvsv_b(p, pw.v1, 1.0f, pw.v2, 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
                  as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

static inline minifloat256 vmk_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

// 2-instruction permuted BF16 store (ZERO unpermute in vmoe_mk -> 1x unpermute in vmoe_fin!)
static inline void vmk_st_perm256(tensor out_ys, int g, int js, int ts, int base) {
    int5 oc = {0, g, js, ts, 0};
    v_bf16_st_tnsr(oc, out_ys, v_convert_f32_to_bf16_all_b((float64_pair_t){vmk_vlm[base + 0], vmk_vlm[base + 1]}));
    oc[0] = 128;
    v_bf16_st_tnsr(oc, out_ys, v_convert_f32_to_bf16_all_b((float64_pair_t){vmk_vlm[base + 2], vmk_vlm[base + 3]}));
}

static inline void vmk_prefetch_x(tensor x_f8, int tok) {
    int5 pc = {0, tok, 0, 0, 0};
#pragma loop_unroll(8)
    for (int pf = 0; pf < 8; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, x_f8));
        pc[0] += 256;
    }
}

static inline void vmk_load_sc4(tensor act_sc, int js, int ts, int slot) {
    const int base = slot << 2;
    int5 sc = {0, js, ts, 0, 0};
    __global__ float* ap = (__global__ float*)gen_addr(sc, act_sc);
    vmk_as[base + 0] = s_f32_ld_g_inc(&ap);
    vmk_as[base + 1] = s_f32_ld_g_inc(&ap);
    vmk_as[base + 2] = s_f32_ld_g_inc(&ap);
    vmk_as[base + 3] = s_f32_ld_g_inc(&ap);
}

static inline void vmk_pf_act4(tensor act_f8, int js, int ts) {
#pragma loop_unroll(4)
    for (int kb = 0; kb < 4; ++kb) {
        int5 pc = {0, kb, js, ts, 0};
        prefetch((__global__ void*)gen_addr(pc, act_f8));
    }
}

#define VMK_VLM_MAC4(BASE, B, SV) do {                                                             \
        float64 _t0 = vmk_vlm[(BASE) + 0], _t1 = vmk_vlm[(BASE) + 1];                              \
        float64 _t2 = vmk_vlm[(BASE) + 2], _t3 = vmk_vlm[(BASE) + 3];                              \
        vmk_vlm[(BASE) + 0] = v_f32_mac_b((B).v1, (SV), _t0);                                      \
        vmk_vlm[(BASE) + 1] = v_f32_mac_b((B).v2, (SV), _t1);                                      \
        vmk_vlm[(BASE) + 2] = v_f32_mac_b((B).v3, (SV), _t2);                                      \
        vmk_vlm[(BASE) + 3] = v_f32_mac_b((B).v4, (SV), _t3);                                      \
    } while (0)

#define VMK_M1_Q4(WT, W0, W1, W2, W3, XV, DO_W) do {                                               \
        if (DO_W) { c0[1] += 1; c1[1] += 1; c2[1] += 1; c3[1] += 1; }                              \
        const minifloat _x = vmk_b2f8((XV));                                                       \
        b0 = v_f8_mac_acc32_b((W0), _x, b0, 0); if (DO_W) (W0) = v_f8_ld_tnsr_b(c0, (WT), SW_L0CS);\
        b1 = v_f8_mac_acc32_b((W1), _x, b1, 0); if (DO_W) (W1) = v_f8_ld_tnsr_b(c1, (WT), SW_L0CS);\
        b2 = v_f8_mac_acc32_b((W2), _x, b2, 0); if (DO_W) (W2) = v_f8_ld_tnsr_b(c2, (WT), SW_L0CS);\
        b3 = v_f8_mac_acc32_b((W3), _x, b3, 0); if (DO_W) (W3) = v_f8_ld_tnsr_b(c3, (WT), SW_L0CS);\
    } while (0)

#define VMK_M1_P4(WT, WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                               \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = vmk_b2f8((PV));                                                      \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        const minifloat _x1 = vmk_b2f8((PV) >> 8);                                                 \
        b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        const minifloat _x2 = vmk_b2f8((PV) >> 16);                                                \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        const minifloat _x3 = vmk_b2f8((PV) >> 24);                                                \
        b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define VMK_M2_P4(WT, WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                           \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _a0 = vmk_b2f8((PA)), _b0 = vmk_b2f8((PB));                                \
        b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        const minifloat _a1 = vmk_b2f8((PA) >> 8), _b1 = vmk_b2f8((PB) >> 8);                      \
        b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        const minifloat _a2 = vmk_b2f8((PA) >> 16), _b2 = vmk_b2f8((PB) >> 16);                    \
        b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        const minifloat _a3 = vmk_b2f8((PA) >> 24), _b3 = vmk_b2f8((PB) >> 24);                    \
        b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define VMK_M3_P2_SLM(WT, P0, P1, P2, N0, N1, N2, DO_W, DO_NXT) do {                               \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2);                                     \
        const minifloat _x00 = vmk_b2f8(_q0), _x10 = vmk_b2f8(_q1), _x20 = vmk_b2f8(_q2);          \
        const minifloat _x01 = vmk_b2f8((N0)), _x11 = vmk_b2f8((N1)), _x21 = vmk_b2f8((N2));       \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0); b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0); c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        const minifloat _x02 = vmk_b2f8(_q0 >> 16), _x12 = vmk_b2f8(_q1 >> 16), _x22 = vmk_b2f8(_q2 >> 16); \
        if (DO_NXT) { (P0) = *px0++; (P1) = *px1++; (P2) = *px2++; }                               \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0); b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0); c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        const minifloat _x03 = vmk_b2f8(_q0 >> 24), _x13 = vmk_b2f8(_q1 >> 24), _x23 = vmk_b2f8(_q2 >> 24); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0); b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0); c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        if (DO_NXT) { (N0) = (P0) >> 8; (N1) = (P1) >> 8; (N2) = (P2) >> 8; }                      \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0); b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0); c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define VMK_M3_P2_LC(WT, P0, P1, P2, N0, N1, N2, DO_W, DO_NXT) do {                                \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2);                                     \
        const minifloat _x00 = vmk_b2f8(_q0), _x10 = vmk_b2f8(_q1), _x20 = vmk_b2f8(_q2);          \
        const minifloat _x01 = vmk_b2f8((N0)), _x11 = vmk_b2f8((N1)), _x21 = vmk_b2f8((N2));       \
        *wx0++ = _q0; *wx1++ = _q1; *wx2++ = _q2;                                                  \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0); b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0); c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        const minifloat _x02 = vmk_b2f8(_q0 >> 16), _x12 = vmk_b2f8(_q1 >> 16), _x22 = vmk_b2f8(_q2 >> 16); \
        if (DO_NXT) { (P0) = s_u32_ld_g_inc(&gx0); (P1) = s_u32_ld_g_inc(&gx1); (P2) = s_u32_ld_g_inc(&gx2); } \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0); b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0); c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        const minifloat _x03 = vmk_b2f8(_q0 >> 24), _x13 = vmk_b2f8(_q1 >> 24), _x23 = vmk_b2f8(_q2 >> 24); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0); b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0); c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        if (DO_NXT) { (N0) = (P0) >> 8; (N1) = (P1) >> 8; (N2) = (P2) >> 8; }                      \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0); b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0); c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define VMK_M4_P2_SLM(WT, P0, P1, P2, P3, N0, N1, N2, N3, DO_W, DO_NXT) do {                       \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2), _q3 = (P3);                         \
        const minifloat _x00 = vmk_b2f8(_q0), _x10 = vmk_b2f8(_q1), _x20 = vmk_b2f8(_q2), _x30 = vmk_b2f8(_q3); \
        const minifloat _x01 = vmk_b2f8((N0)), _x11 = vmk_b2f8((N1)), _x21 = vmk_b2f8((N2)), _x31 = vmk_b2f8((N3)); \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); b3 = v_f8_mac_acc32_b(w0, _x30, b3, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); c3 = v_f8_mac_acc32_b(u0, _x30, c3, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        const minifloat _x02 = vmk_b2f8(_q0 >> 16), _x12 = vmk_b2f8(_q1 >> 16), _x22 = vmk_b2f8(_q2 >> 16), _x32 = vmk_b2f8(_q3 >> 16); \
        if (DO_NXT) { (P0) = *px0++; (P1) = *px1++; (P2) = *px2++; (P3) = *px3++; }                \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); b3 = v_f8_mac_acc32_b(w1, _x31, b3, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); c3 = v_f8_mac_acc32_b(u1, _x31, c3, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        const minifloat _x03 = vmk_b2f8(_q0 >> 24), _x13 = vmk_b2f8(_q1 >> 24), _x23 = vmk_b2f8(_q2 >> 24), _x33 = vmk_b2f8(_q3 >> 24); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); b3 = v_f8_mac_acc32_b(w2, _x32, b3, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); c3 = v_f8_mac_acc32_b(u2, _x32, c3, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        if (DO_NXT) { (N0) = (P0) >> 8; (N1) = (P1) >> 8; (N2) = (P2) >> 8; (N3) = (P3) >> 8; }    \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); b3 = v_f8_mac_acc32_b(w3, _x33, b3, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); c3 = v_f8_mac_acc32_b(u3, _x33, c3, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define VMK_M4_P2_LC(WT, P0, P1, P2, P3, N0, N1, N2, N3, DO_W, DO_NXT) do {                        \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2), _q3 = (P3);                         \
        const minifloat _x00 = vmk_b2f8(_q0), _x10 = vmk_b2f8(_q1), _x20 = vmk_b2f8(_q2), _x30 = vmk_b2f8(_q3); \
        const minifloat _x01 = vmk_b2f8((N0)), _x11 = vmk_b2f8((N1)), _x21 = vmk_b2f8((N2)), _x31 = vmk_b2f8((N3)); \
        *wx0++ = _q0; *wx1++ = _q1; *wx2++ = _q2; *wx3++ = _q3;                                    \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); b3 = v_f8_mac_acc32_b(w0, _x30, b3, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); c3 = v_f8_mac_acc32_b(u0, _x30, c3, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        const minifloat _x02 = vmk_b2f8(_q0 >> 16), _x12 = vmk_b2f8(_q1 >> 16), _x22 = vmk_b2f8(_q2 >> 16), _x32 = vmk_b2f8(_q3 >> 16); \
        if (DO_NXT) { (P0) = s_u32_ld_g_inc(&gx0); (P1) = s_u32_ld_g_inc(&gx1); (P2) = s_u32_ld_g_inc(&gx2); (P3) = s_u32_ld_g_inc(&gx3); } \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); b3 = v_f8_mac_acc32_b(w1, _x31, b3, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); c3 = v_f8_mac_acc32_b(u1, _x31, c3, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        const minifloat _x03 = vmk_b2f8(_q0 >> 24), _x13 = vmk_b2f8(_q1 >> 24), _x23 = vmk_b2f8(_q2 >> 24), _x33 = vmk_b2f8(_q3 >> 24); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); b3 = v_f8_mac_acc32_b(w2, _x32, b3, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); c3 = v_f8_mac_acc32_b(u2, _x32, c3, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        if (DO_NXT) { (N0) = (P0) >> 8; (N1) = (P1) >> 8; (N2) = (P2) >> 8; (N3) = (P3) >> 8; }    \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); b3 = v_f8_mac_acc32_b(w3, _x33, b3, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); c3 = v_f8_mac_acc32_b(u3, _x33, c3, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define VMK_DN_M3_P2(WT, P0, P1, P2, DO_W) do {                                                    \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = vmk_b2f8((P0)),       _x10 = vmk_b2f8((P1)),       _x20 = vmk_b2f8((P2));       \
        const minifloat _x01 = vmk_b2f8((P0) >> 8),  _x11 = vmk_b2f8((P1) >> 8),  _x21 = vmk_b2f8((P2) >> 8);  \
        const minifloat _x02 = vmk_b2f8((P0) >> 16), _x12 = vmk_b2f8((P1) >> 16), _x22 = vmk_b2f8((P2) >> 16); \
        const minifloat _x03 = vmk_b2f8((P0) >> 24), _x13 = vmk_b2f8((P1) >> 24), _x23 = vmk_b2f8((P2) >> 24); \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0); b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0); c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0); b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0); c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0); b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0); c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0); b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0); c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define VMK_DN_M4_P2(WT, P0, P1, P2, P3, DO_W) do {                                                \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = vmk_b2f8((P0)),       _x10 = vmk_b2f8((P1)),       _x20 = vmk_b2f8((P2)),       _x30 = vmk_b2f8((P3));       \
        const minifloat _x01 = vmk_b2f8((P0) >> 8),  _x11 = vmk_b2f8((P1) >> 8),  _x21 = vmk_b2f8((P2) >> 8),  _x31 = vmk_b2f8((P3) >> 8);  \
        const minifloat _x02 = vmk_b2f8((P0) >> 16), _x12 = vmk_b2f8((P1) >> 16), _x22 = vmk_b2f8((P2) >> 16), _x32 = vmk_b2f8((P3) >> 16); \
        const minifloat _x03 = vmk_b2f8((P0) >> 24), _x13 = vmk_b2f8((P1) >> 24), _x23 = vmk_b2f8((P2) >> 24), _x33 = vmk_b2f8((P3) >> 24); \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); b3 = v_f8_mac_acc32_b(w0, _x30, b3, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); c3 = v_f8_mac_acc32_b(u0, _x30, c3, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); b3 = v_f8_mac_acc32_b(w1, _x31, b3, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); c3 = v_f8_mac_acc32_b(u1, _x31, c3, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); b3 = v_f8_mac_acc32_b(w2, _x32, b3, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); c3 = v_f8_mac_acc32_b(u2, _x32, c3, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); b3 = v_f8_mac_acc32_b(w3, _x33, b3, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); c3 = v_f8_mac_acc32_b(u3, _x33, c3, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

void main(tensor topk_idx,   //  0: [8, R_pad] I32 (SRAM)
          tensor x_f8,       //  1: [2048, R_pad] FP8_143 (SRAM)
          tensor x_sc,       //  2: [R_pad] F32 (SRAM)
          tensor u_m4,       //  3: [33, 24] I32 (SRAM)
          tensor u_exp,      //  4: [129] I32 (SRAM)
          tensor u_tok,      //  5: [16, 128] I32 (SRAM)
          tensor w13_q,      //  6: [1024, 2048, 256] FP8_143 (HBM)
          tensor w13_s,      //  7: [64, 2, 256] F32 (HBM)
          tensor w2_q,       //  8: [2048, 512, 256] FP8_143 (HBM)
          tensor w2_s,       //  9: [64, 256] F32 (HBM)
          tensor act_f8,     // 10: [256, 4, 8, R_pad] FP8_143 (SRAM)
          tensor act_sc,     // 11: [4, 8, R_pad] F32 (SRAM)
          tensor out_ys,     // 12: [256, 8, 8, R_pad] BF16 (SRAM, permuted for vmoe_fin bit 27!)
          tensor mk_sync,    // 13: [64, 128] I32 (permanent zero-init SRAM, rows 66..91)
          int R_valid, int plan_mode) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || R_valid <= 0 || R_valid > 16) return;
    const int tid = start[1];
    if (tid < 0 || tid >= 24) return;
    const int MAX_Q = 32;

    cache_invalidate(SW_D | SW_RST_D_PREF);
    int5 fl_c = {0, 66 + tid, 0, 0, 0};
    const int epoch = s_i32_ld_g((__global__ int*)gen_addr(fl_c, mk_sync)) + 1;
    int5 b1c = {0, 91, 0, 0, 0};
    __global__ int* b1p = (__global__ int*)gen_addr(b1c, mk_sync);

    // ---- Phase 0: TPC 0 runs LPT + Waterfill plan; TPCs 1..23 prefetch x_f8 ----
    if (tid == 0) {
        const int T = R_valid;
        const int MAX_U = 128;

#pragma loop_unroll(2)
        for (int i = 0; i < 256; ++i) vmk_e2u[i] = -1;

        int U = 0, uc2_tot = 0;
#pragma loop_unroll(1)
        for (int t = 0; t < T; ++t) {
            int5 ic = {0, t, 0, 0, 0};
            __global__ int* ip = (__global__ int*)gen_addr(ic, topk_idx);
#pragma loop_unroll(1)
            for (int j = 0; j < 8; ++j) {
                const int e = s_i32_ld_g_inc(&ip) & 255;
                int u = vmk_e2u[e];
                if (u < 0) {
                    u = U++;
                    vmk_e2u[e] = u;
                    vmk_exp[u] = e;
                    vmk_cnt[u] = 0;
                }
                const int m = vmk_cnt[u];
                if ((m & 1) == 0) ++uc2_tot;
                int5 tc = {m, u, 0, 0, 0};
                v_i32_st_tnsr_partial(tc, u_tok, (int64)(t | (j << 8)), 0, 0);
                vmk_cnt[u] = m + 1;
            }
        }

        const int use_m2_only = (plan_mode != 4 && plan_mode != 5 && (T <= 6 || uc2_tot <= 24));
        int c1 = 0, c2 = 0, c3 = 0, c4 = 0;
#pragma loop_unroll(1)
        for (int u = 0; u < U; ++u) {
            int5 uc = {u, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(uc, u_exp, (int64)(vmk_exp[u]), 0, 0);
            const int m = vmk_cnt[u];
            int ii = 0;
            if (use_m2_only) {
                if (m >= 2) {
                    const int n2 = m >> 1;
#pragma loop_unroll(1)
                    for (int k2 = 0; k2 < n2; ++k2) {
                        vmk_q2[c2++] = (u << 6) | (ii << 2) | 1;
                        ii += 2;
                    }
                }
                if (m - ii == 1) vmk_q1[c1++] = (u << 6) | (ii << 2) | 0;
            } else {
                if (m >= 4) {
                    const int n4 = m >> 2;
#pragma loop_unroll(1)
                    for (int k4 = 0; k4 < n4; ++k4) {
                        vmk_q4[c4++] = (u << 6) | (ii << 2) | 3;
                        ii += 4;
                    }
                }
                const int rem = m - ii;
                if (rem == 3) {
                    if (plan_mode != 4) vmk_q3[c3++] = (u << 6) | (ii << 2) | 2;
                    else                vmk_q4[c4++] = (u << 6) | (ii << 2) | 2;
                } else if (rem == 2) {
                    vmk_q2[c2++] = (u << 6) | (ii << 2) | 1;
                } else if (rem == 1) {
                    vmk_q1[c1++] = (u << 6) | (ii << 2) | 0;
                }
            }
        }
        int5 endc = {MAX_U, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(endc, u_exp, (int64)U, 0, 0);

        const int UC = c4 + c3 + c2 + c1;
#pragma loop_unroll(1)
        for (int c = 0; c < 24; ++c) { vmk_load[c] = 0; vmk_qcnt[c] = 0; }
        int cur_empty = 0;

#define VMK_FIND_MIN(BEST, BL) do {                                                                \
            if (cur_empty < 24) {                                                                  \
                (BEST) = cur_empty++;                                                              \
                (BL) = 0;                                                                          \
            } else {                                                                               \
                int b0 = 0,  l0 = vmk_load[0],  b1 = 6,  l1 = vmk_load[6];                         \
                int b2 = 12, l2 = vmk_load[12], b3 = 18, l3 = vmk_load[18];                        \
                _Pragma("loop_unroll(1)")                                                          \
                for (int k_ = 1; k_ < 6; ++k_) {                                                   \
                    const int v0 = vmk_load[0  + k_]; if (v0 < l0) { l0 = v0; b0 = 0  + k_; }      \
                    const int v1 = vmk_load[6  + k_]; if (v1 < l1) { l1 = v1; b1 = 6  + k_; }      \
                    const int v2 = vmk_load[12 + k_]; if (v2 < l2) { l2 = v2; b2 = 12 + k_; }      \
                    const int v3 = vmk_load[18 + k_]; if (v3 < l3) { l3 = v3; b3 = 18 + k_; }      \
                }                                                                                  \
                if (l1 < l0) { l0 = l1; b0 = b1; }                                                 \
                if (l3 < l2) { l2 = l3; b2 = b3; }                                                 \
                (BEST) = (l2 < l0) ? b2 : b0;                                                      \
                (BL)   = (l2 < l0) ? l2 : l0;                                                      \
            }                                                                                      \
        } while (0)

#define VMK_PUSH(TID, BL, CODE, G0, GS, COST) do {                                                 \
            const int qi_ = vmk_qcnt[(TID)]++;                                                     \
            int5 qc_ = {qi_, (TID), 0, 0, 0};                                                      \
            v_i32_st_tnsr_partial(qc_, u_m4, (int64)((CODE) | ((G0) << 13) | (((GS) - 1) << 16)), 0, 0); \
            vmk_load[(TID)] = (BL) + (COST);                                                       \
        } while (0)

        int cls_cnt[4]   = {c4, c3, c2, c1};
        int cls_gs[4], cls_cost[4];
        int cls_hcost[4] = {48, 30, 22, 16};
        int wf_on = 0, wf_all = 0, wf_target = 68;
        if (plan_mode == 4) {
            cls_cnt[1] = 0;
            cls_gs[0] = 4; cls_cost[0] = 60;
            cls_gs[1] = 4; cls_cost[1] = 48;
            cls_gs[2] = 4; cls_cost[2] = 44;
            cls_gs[3] = 4; cls_cost[3] = 40;
        } else if (plan_mode == 0 && T <= 4 && UC > 16) {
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
                const int code = (cls == 0) ? vmk_q4[i] : ((cls == 1) ? vmk_q3[i] : ((cls == 2) ? vmk_q2[i] : vmk_q1[i]));
                int g = 0;
#pragma loop_unroll(1)
                for (; g < 4; ) {
                    int best_, bl_;
                    VMK_FIND_MIN(best_, bl_);
                    int g0_, gs_, c_;
                    if (do_wf && g == 0 && bl_ + cost > wf_target) {
                        g0_ = 0; gs_ = 2; c_ = hcost; g = 2;
                    } else if (do_wf && g == 2) {
                        g0_ = 2; gs_ = 2; c_ = hcost; g = 4;
                    } else {
                        g0_ = g; gs_ = gstep; c_ = cost; g += gstep;
                    }
                    VMK_PUSH(best_, bl_, code, g0_, gs_, c_);
                }
            }
        }
#undef VMK_FIND_MIN
#undef VMK_PUSH

#pragma loop_unroll(1)
        for (int c = 0; c < 24; ++c) {
            int5 nc = {MAX_Q, c, 0, 0, 0};
            v_i32_st_tnsr_partial(nc, u_m4, (int64)(vmk_qcnt[c]), 0, 0);
        }
        aso(SW_INC | SW_VPU, 1, 0);
        v_i32_st_tnsr_partial(b1c, mk_sync, (int64)epoch, 0, 0);
    } else {
        const int n_pf = (R_valid < 8) ? R_valid : 8;
        for (int t = 0; t < n_pf; ++t) vmk_prefetch_x(x_f8, t);
    }

    // Populate volatile VLM shuffle masks (ZERO live VRFs carried into inner loops!)
    {
        const uint64 ulanes = read_lane_id_4b_b();
        const uint64 l8     = ulanes & 7u;
        const uint64 g1m    = ulanes & 8u;
        const uint64 oddm   = ulanes & 1u;
        const uint64 is_hi  = (ulanes >> 5) & 1u;
        const uint64 s0 = ((0u + is_hi) | 0x80u) * 0x01010101u;
        const uint64 s1 = ((2u + is_hi) | 0x80u) * 0x01010101u;
        const uint64 s2 = ((4u + is_hi) | 0x80u) * 0x01010101u;
        const uint64 s3 = ((6u + is_hi) | 0x80u) * 0x01010101u;
        const uint64 sl = ((((g1m) >> 1) | (l8 >> 1)) | 0x80u) * 0x01010101u;
        const uint64 c4 = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2 = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1 = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        vmk_sh[0] = *((const uchar256*)&s0); vmk_sh[1] = *((const uchar256*)&s1);
        vmk_sh[2] = *((const uchar256*)&s2); vmk_sh[3] = *((const uchar256*)&s3);
        vmk_sh[4] = *((const uchar256*)&sl);
        vmk_sh[5] = *((const uchar256*)&c4); vmk_sh[6] = *((const uchar256*)&c2); vmk_sh[7] = *((const uchar256*)&c1);
        vmk_um[0] = g1m; vmk_um[1] = oddm;
    }

    // ---- Barrier 1: Broadcast epoch poll (ALL 24 TPCs incl. TPC 0!) ----
#pragma loop_unroll(1)
    for (int poll = 0; poll < 400000; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if (s_i32_ld_g(b1p) - epoch >= 0) break;
    }

    int5 nc = {MAX_Q, tid, 0, 0, 0};
    const int NT = s_i32_ld_g((__global__ int*)gen_addr(nc, u_m4));

    // ---- Phase 1: Native [128,128]-Block FP8 MoE Gate+Up+SwiGLU+Quant ----
    {
        const int KB = 16;
#pragma loop_unroll(1)
        for (int qi = 0; qi < NT; ++qi) {
            const int code = s_i32_ld_g((__global__ int*)gen_addr((int5){qi, tid, 0, 0, 0}, u_m4));
            vmk_q[qi] = code;
            const int cnt  = (code & 3) + 1;
            const int k0   = (code >> 2) & 15;
            const int u    = (code >> 6) & 127;
            const int grp0 = (code >> 13) & 7;
            const int GS   = ((code >> 16) & 7) + 1;

            const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){u, 0, 0, 0, 0}, u_exp));
            if (e < 0) continue;

            float64 ws_lo_in = (float64)0.0f, ws_hi_in = (float64)0.0f;
            int ts0 = 0, ts1 = 0, ts2 = 0, ts3 = 0;
            if (cnt == 1) {
                ws_lo_in = v_f32_ld_tnsr_b((int5){0, 0, e, 0, 0}, w13_s, SW_L0CS);
                ws_hi_in = v_f32_ld_tnsr_b((int5){0, 1, e, 0, 0}, w13_s, SW_L0CS);
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0, u, 0, 0, 0}, u_tok));
                ts0 = pk0 & 255;
                vmk_ets[0] = ts0; vmk_ejs[0] = pk0 >> 8;
                vmk_exs[0] = s_f32_ld_g((__global__ float*)gen_addr((int5){ts0, 0, 0, 0, 0}, x_sc));
                vmk_prefetch_x(x_f8, ts0);
            } else if (cnt == 2) {
                ws_lo_in = v_f32_ld_tnsr_b((int5){0, 0, e, 0, 0}, w13_s, SW_L0CS);
                ws_hi_in = v_f32_ld_tnsr_b((int5){0, 1, e, 0, 0}, w13_s, SW_L0CS);
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0,     u, 0, 0, 0}, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0 + 1, u, 0, 0, 0}, u_tok));
                ts0 = pk0 & 255; ts1 = pk1 & 255;
                vmk_ets[0] = ts0; vmk_ejs[0] = pk0 >> 8; vmk_exs[0] = s_f32_ld_g((__global__ float*)gen_addr((int5){ts0, 0, 0, 0, 0}, x_sc));
                vmk_ets[1] = ts1; vmk_ejs[1] = pk1 >> 8; vmk_exs[1] = s_f32_ld_g((__global__ float*)gen_addr((int5){ts1, 0, 0, 0, 0}, x_sc));
                vmk_prefetch_x(x_f8, ts0);
                vmk_prefetch_x(x_f8, ts1);
            } else {
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0,     u, 0, 0, 0}, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0 + 1, u, 0, 0, 0}, u_tok));
                const int pk2 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0 + 2, u, 0, 0, 0}, u_tok));
                const int pk3 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0 + (cnt == 4 ? 3 : 2), u, 0, 0, 0}, u_tok));
                ts0 = pk0 & 255; ts1 = pk1 & 255; ts2 = pk2 & 255; ts3 = pk3 & 255;
                vmk_ets[0] = ts0; vmk_ejs[0] = pk0 >> 8; vmk_exs[0] = s_f32_ld_g((__global__ float*)gen_addr((int5){ts0, 0, 0, 0, 0}, x_sc));
                vmk_ets[1] = ts1; vmk_ejs[1] = pk1 >> 8; vmk_exs[1] = s_f32_ld_g((__global__ float*)gen_addr((int5){ts1, 0, 0, 0, 0}, x_sc));
                vmk_ets[2] = ts2; vmk_ejs[2] = pk2 >> 8; vmk_exs[2] = s_f32_ld_g((__global__ float*)gen_addr((int5){ts2, 0, 0, 0, 0}, x_sc));
                vmk_ets[3] = ts3; vmk_ejs[3] = pk3 >> 8;
                if (cnt == 4) vmk_exs[3] = s_f32_ld_g((__global__ float*)gen_addr((int5){ts3, 0, 0, 0, 0}, x_sc));
                prefetch((__global__ void*)gen_addr((int5){0, 0, e, 0, 0}, w13_s));
                prefetch((__global__ void*)gen_addr((int5){0, 1, e, 0, 0}, w13_s));
                vmk_prefetch_x(x_f8, ts0);
                vmk_prefetch_x(x_f8, ts1);
                vmk_prefetch_x(x_f8, ts2);
                if (cnt == 4) vmk_prefetch_x(x_f8, ts3);
            }

#pragma loop_unroll(1)
            for (int g = 0; g < GS; ) {
                const int grp = grp0 + g;
                const int n0  = grp << 8;
                const int do_quad = (cnt == 1 && (g + 3) < GS);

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
                        for (int i = 0; i < 16; ++i) vmk_vlm[i] = z;
                    }
                    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr((int5){0, ts0, 0, 0, 0}, x_f8);
                    unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
#pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
#pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            VMK_M1_Q4(w13_q, w0a, w1a, w2a, w3a, p0,       1);
                            VMK_M1_Q4(w13_q, w0b, w1b, w2b, w3b, p0 >> 8,  1);
                            VMK_M1_Q4(w13_q, w0c, w1c, w2c, w3c, p0 >> 16, 1);
                            VMK_M1_Q4(w13_q, w0d, w1d, w2d, w3d, p0 >> 24, 1); p0 = s_u32_ld_g_inc(&xp);
                            VMK_M1_Q4(w13_q, w0a, w1a, w2a, w3a, p1,       1);
                            VMK_M1_Q4(w13_q, w0b, w1b, w2b, w3b, p1 >> 8,  1);
                            VMK_M1_Q4(w13_q, w0c, w1c, w2c, w3c, p1 >> 16, 1);
                            VMK_M1_Q4(w13_q, w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp);
                        }
                        VMK_M1_Q4(w13_q, w0a, w1a, w2a, w3a, p0,       1);
                        VMK_M1_Q4(w13_q, w0b, w1b, w2b, w3b, p0 >> 8,  1);
                        VMK_M1_Q4(w13_q, w0c, w1c, w2c, w3c, p0 >> 16, 1);
                        VMK_M1_Q4(w13_q, w0d, w1d, w2d, w3d, p0 >> 24, 1);
                        if (!last_kb) {
                            p0 = s_u32_ld_g_inc(&xp);
                            VMK_M1_Q4(w13_q, w0a, w1a, w2a, w3a, p1,       1);
                            VMK_M1_Q4(w13_q, w0b, w1b, w2b, w3b, p1 >> 8,  1);
                            VMK_M1_Q4(w13_q, w0c, w1c, w2c, w3c, p1 >> 16, 1);
                            VMK_M1_Q4(w13_q, w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp);
                        } else {
                            VMK_M1_Q4(w13_q, w0a, w1a, w2a, w3a, p1,       0);
                            VMK_M1_Q4(w13_q, w0b, w1b, w2b, w3b, p1 >> 8,  0);
                            VMK_M1_Q4(w13_q, w0c, w1c, w2c, w3c, p1 >> 16, 0);
                            VMK_M1_Q4(w13_q, w0d, w1d, w2d, w3d, p1 >> 24, 0);
                        }
                        if (kb == 0) { vmk_wraw[0] = ws_lo_in; vmk_wraw[1] = ws_hi_in; }
                        const float64 w8 = vmk_select_ws_kb_nh((kb == 0) ? ws_lo_in : vmk_wraw[kb >> 3], (kb & 7) >> 1, kb & 1);
                        VMK_VLM_MAC4(0,  b0, v_f32_shuffle_b(w8, vmk_sh[0], 0, 0));
                        VMK_VLM_MAC4(4,  b1, v_f32_shuffle_b(w8, vmk_sh[1], 0, 0));
                        VMK_VLM_MAC4(8,  b2, v_f32_shuffle_b(w8, vmk_sh[2], 0, 0));
                        VMK_VLM_MAC4(12, b3, v_f32_shuffle_b(w8, vmk_sh[3], 0, 0));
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
                    const int sh_idx = (grp == 0) ? 0 : 2;

                    if (cnt == 1) {
                        {
                            const float64 z = (float64)0.0f;
                            vmk_vlm[0]  = z; vmk_vlm[1]  = z; vmk_vlm[2]  = z; vmk_vlm[3]  = z;
                            vmk_vlm[16] = z; vmk_vlm[17] = z; vmk_vlm[18] = z; vmk_vlm[19] = z;
                        }
                        __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr((int5){0, ts0, 0, 0, 0}, x_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                        unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
#pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
#pragma loop_unroll(1)
                            for (int s = 0; s < 7; ++s) {
                                VMK_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                                VMK_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                                VMK_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                                VMK_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                            }
                            if (!last_kb) {
                                VMK_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                                VMK_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                                VMK_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                                VMK_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                            } else {
                                VMK_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                                VMK_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                                VMK_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                                VMK_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                            }
                            if (g == 0 && kb == 0) { vmk_wraw[0] = ws_lo_in; vmk_wraw[1] = ws_hi_in; }
                            const float64 w8  = vmk_select_ws_kb_nh((g == 0 && kb == 0) ? ws_lo_in : vmk_wraw[kb >> 3], (kb & 7) >> 1, kb & 1);
                            const float64 sva = v_f32_shuffle_b(w8, vmk_sh[sh_idx + 0], 0, 0);
                            const float64 svb = v_f32_shuffle_b(w8, vmk_sh[sh_idx + 1], 0, 0);
                            float64 t0 = vmk_vlm[0], t1 = vmk_vlm[1], t2 = vmk_vlm[2], t3 = vmk_vlm[3];
                            vmk_vlm[0]  = v_f32_mac_b(b0.v1 + b1.v1, sva, t0); vmk_vlm[1]  = v_f32_mac_b(b0.v2 + b1.v2, sva, t1);
                            vmk_vlm[2]  = v_f32_mac_b(b0.v3 + b1.v3, sva, t2); vmk_vlm[3]  = v_f32_mac_b(b0.v4 + b1.v4, sva, t3);
                            t0 = vmk_vlm[16]; t1 = vmk_vlm[17]; t2 = vmk_vlm[18]; t3 = vmk_vlm[19];
                            vmk_vlm[16] = v_f32_mac_b(c0.v1 + c1.v1, svb, t0); vmk_vlm[17] = v_f32_mac_b(c0.v2 + c1.v2, svb, t1);
                            vmk_vlm[18] = v_f32_mac_b(c0.v3 + c1.v3, svb, t2); vmk_vlm[19] = v_f32_mac_b(c0.v4 + c1.v4, svb, t3);
                        }
                    } else {
                        {
                            const float64 z = (float64)0.0f;
#pragma loop_unroll(8)
                            for (int i = 0; i < 8; ++i) { vmk_vlm[i] = z; vmk_vlm[16 + i] = z; }
                        }
                        __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, ts0, 0, 0, 0}, x_f8);
                        __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, ts1, 0, 0, 0}, x_f8);
                        unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                        unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1);
#pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
#pragma loop_unroll(1)
                            for (int s = 0; s < 15; ++s) {
                                VMK_M2_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                                VMK_M2_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                            }
                            if (!last_kb) {
                                VMK_M2_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                                VMK_M2_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                            } else {
                                VMK_M2_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 0);
                                VMK_M2_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 0);
                            }
                            if (g == 0 && kb == 0) { vmk_wraw[0] = ws_lo_in; vmk_wraw[1] = ws_hi_in; }
                            const float64 w8  = vmk_select_ws_kb_nh((g == 0 && kb == 0) ? ws_lo_in : vmk_wraw[kb >> 3], (kb & 7) >> 1, kb & 1);
                            const float64 sva = v_f32_shuffle_b(w8, vmk_sh[sh_idx + 0], 0, 0);
                            const float64 svb = v_f32_shuffle_b(w8, vmk_sh[sh_idx + 1], 0, 0);
                            VMK_VLM_MAC4(0,  b0, sva); VMK_VLM_MAC4(4,  b1, sva);
                            VMK_VLM_MAC4(16, c0, svb); VMK_VLM_MAC4(20, c1, svb);
                        }
                    }
                } else {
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
                            for (int i = 0; i < 12; ++i) { vmk_vlm[i] = z; vmk_vlm[16 + i] = z; }
                        }
                        if (g == 0) {
                            __global__ unsigned int* gx0 = (__global__ unsigned int*)gen_addr((int5){0, ts0, 0, 0, 0}, x_f8);
                            __global__ unsigned int* gx1 = (__global__ unsigned int*)gen_addr((int5){0, ts1, 0, 0, 0}, x_f8);
                            __global__ unsigned int* gx2 = (__global__ unsigned int*)gen_addr((int5){0, ts2, 0, 0, 0}, x_f8);
                            __local__ unsigned int* wx0 = &vmk_x[0];
                            __local__ unsigned int* wx1 = &vmk_x[512];
                            __local__ unsigned int* wx2 = &vmk_x[1024];
                            unsigned int p0 = s_u32_ld_g_inc(&gx0), p1 = s_u32_ld_g_inc(&gx1), p2 = s_u32_ld_g_inc(&gx2);
                            unsigned int n0s = p0 >> 8, n1s = p1 >> 8, n2s = p2 >> 8;
#pragma loop_unroll(1)
                            for (int kb = 0; kb < KB; ++kb) {
                                const int last_kb = (kb == KB - 1);
                                __global__ float* sp = (__global__ float*)gen_addr((int5){((kb & 7) << 3) + (grp << 1), kb >> 3, e, 0, 0}, w13_s);
                                const float sg0 = s_f32_ld_g_inc(&sp), su0 = s_f32_ld_g_inc(&sp);
                                const float sg1 = s_f32_ld_g_inc(&sp), su1 = s_f32_ld_g_inc(&sp);
                                float256 b0 = {0}, b1 = {0}, b2 = {0};
                                float256 c0 = {0}, c1 = {0}, c2 = {0};
#pragma loop_unroll(1)
                                for (int s = 0; s < 31; ++s) { VMK_M3_P2_LC(w13_q, p0, p1, p2, n0s, n1s, n2s, 1, 1); }
                                if (!last_kb) { VMK_M3_P2_LC(w13_q, p0, p1, p2, n0s, n1s, n2s, 1, 1); }
                                else          { VMK_M3_P2_LC(w13_q, p0, p1, p2, n0s, n1s, n2s, 0, 0); }
                                const float64 sva = vmk_pair_dg_f32(sg0, su0), svb = vmk_pair_dg_f32(sg1, su1);
                                VMK_VLM_MAC4(0,  b0, sva); VMK_VLM_MAC4(4,  b1, sva); VMK_VLM_MAC4(8,  b2, sva);
                                VMK_VLM_MAC4(16, c0, svb); VMK_VLM_MAC4(20, c1, svb); VMK_VLM_MAC4(24, c2, svb);
                            }
                        } else {
                            const __local__ unsigned int* px0 = &vmk_x[0];
                            const __local__ unsigned int* px1 = &vmk_x[512];
                            const __local__ unsigned int* px2 = &vmk_x[1024];
                            unsigned int p0 = *px0++, p1 = *px1++, p2 = *px2++;
                            unsigned int n0s = p0 >> 8, n1s = p1 >> 8, n2s = p2 >> 8;
#pragma loop_unroll(1)
                            for (int kb = 0; kb < KB; ++kb) {
                                const int last_kb = (kb == KB - 1);
                                __global__ float* sp = (__global__ float*)gen_addr((int5){((kb & 7) << 3) + (grp << 1), kb >> 3, e, 0, 0}, w13_s);
                                const float sg0 = s_f32_ld_g_inc(&sp), su0 = s_f32_ld_g_inc(&sp);
                                const float sg1 = s_f32_ld_g_inc(&sp), su1 = s_f32_ld_g_inc(&sp);
                                float256 b0 = {0}, b1 = {0}, b2 = {0};
                                float256 c0 = {0}, c1 = {0}, c2 = {0};
#pragma loop_unroll(1)
                                for (int s = 0; s < 31; ++s) { VMK_M3_P2_SLM(w13_q, p0, p1, p2, n0s, n1s, n2s, 1, 1); }
                                if (!last_kb) { VMK_M3_P2_SLM(w13_q, p0, p1, p2, n0s, n1s, n2s, 1, 1); }
                                else          { VMK_M3_P2_SLM(w13_q, p0, p1, p2, n0s, n1s, n2s, 0, 0); }
                                const float64 sva = vmk_pair_dg_f32(sg0, su0), svb = vmk_pair_dg_f32(sg1, su1);
                                VMK_VLM_MAC4(0,  b0, sva); VMK_VLM_MAC4(4,  b1, sva); VMK_VLM_MAC4(8,  b2, sva);
                                VMK_VLM_MAC4(16, c0, svb); VMK_VLM_MAC4(20, c1, svb); VMK_VLM_MAC4(24, c2, svb);
                            }
                        }
                    } else {
                        {
                            const float64 z = (float64)0.0f;
#pragma loop_unroll(8)
                            for (int i = 0; i < 32; ++i) vmk_vlm[i] = z;
                        }
                        if (g == 0) {
                            __global__ unsigned int* gx0 = (__global__ unsigned int*)gen_addr((int5){0, ts0, 0, 0, 0}, x_f8);
                            __global__ unsigned int* gx1 = (__global__ unsigned int*)gen_addr((int5){0, ts1, 0, 0, 0}, x_f8);
                            __global__ unsigned int* gx2 = (__global__ unsigned int*)gen_addr((int5){0, ts2, 0, 0, 0}, x_f8);
                            __global__ unsigned int* gx3 = (__global__ unsigned int*)gen_addr((int5){0, ts3, 0, 0, 0}, x_f8);
                            __local__ unsigned int* wx0 = &vmk_x[0];
                            __local__ unsigned int* wx1 = &vmk_x[512];
                            __local__ unsigned int* wx2 = &vmk_x[1024];
                            __local__ unsigned int* wx3 = &vmk_x[1536];
                            unsigned int p0 = s_u32_ld_g_inc(&gx0), p1 = s_u32_ld_g_inc(&gx1), p2 = s_u32_ld_g_inc(&gx2), p3 = s_u32_ld_g_inc(&gx3);
                            unsigned int n0s = p0 >> 8, n1s = p1 >> 8, n2s = p2 >> 8, n3s = p3 >> 8;
#pragma loop_unroll(1)
                            for (int kb = 0; kb < KB; ++kb) {
                                const int last_kb = (kb == KB - 1);
                                __global__ float* sp = (__global__ float*)gen_addr((int5){((kb & 7) << 3) + (grp << 1), kb >> 3, e, 0, 0}, w13_s);
                                const float sg0 = s_f32_ld_g_inc(&sp), su0 = s_f32_ld_g_inc(&sp);
                                const float sg1 = s_f32_ld_g_inc(&sp), su1 = s_f32_ld_g_inc(&sp);
                                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                                float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
#pragma loop_unroll(1)
                                for (int s = 0; s < 31; ++s) { VMK_M4_P2_LC(w13_q, p0, p1, p2, p3, n0s, n1s, n2s, n3s, 1, 1); }
                                if (!last_kb) { VMK_M4_P2_LC(w13_q, p0, p1, p2, p3, n0s, n1s, n2s, n3s, 1, 1); }
                                else          { VMK_M4_P2_LC(w13_q, p0, p1, p2, p3, n0s, n1s, n2s, n3s, 0, 0); }
                                const float64 sva = vmk_pair_dg_f32(sg0, su0);
                                vmk_vlm[0] = v_f32_mac_b(b0.v1, sva, vmk_vlm[0]);
                                vmk_vlm[1] = v_f32_mac_b(b0.v2, sva, vmk_vlm[1]);
                                float64 _z2 = vmk_vlm[2], _z3 = vmk_vlm[3];
                                vmk_vlm[2] = v_f32_mac_b(b0.v3, sva, _z2); vmk_vlm[3] = v_f32_mac_b(b0.v4, sva, _z3);
                                VMK_VLM_MAC4(4,  b1, sva); VMK_VLM_MAC4(8,  b2, sva); VMK_VLM_MAC4(12, b3, sva);
                                const float64 svb = vmk_pair_dg_f32(sg1, su1);
                                VMK_VLM_MAC4(16, c0, svb); VMK_VLM_MAC4(20, c1, svb);
                                VMK_VLM_MAC4(24, c2, svb); VMK_VLM_MAC4(28, c3, svb);
                            }
                        } else {
                            const __local__ unsigned int* px0 = &vmk_x[0];
                            const __local__ unsigned int* px1 = &vmk_x[512];
                            const __local__ unsigned int* px2 = &vmk_x[1024];
                            const __local__ unsigned int* px3 = &vmk_x[1536];
                            unsigned int p0 = *px0++, p1 = *px1++, p2 = *px2++, p3 = *px3++;
                            unsigned int n0s = p0 >> 8, n1s = p1 >> 8, n2s = p2 >> 8, n3s = p3 >> 8;
#pragma loop_unroll(1)
                            for (int kb = 0; kb < KB; ++kb) {
                                const int last_kb = (kb == KB - 1);
                                __global__ float* sp = (__global__ float*)gen_addr((int5){((kb & 7) << 3) + (grp << 1), kb >> 3, e, 0, 0}, w13_s);
                                const float sg0 = s_f32_ld_g_inc(&sp), su0 = s_f32_ld_g_inc(&sp);
                                const float sg1 = s_f32_ld_g_inc(&sp), su1 = s_f32_ld_g_inc(&sp);
                                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                                float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
#pragma loop_unroll(1)
                                for (int s = 0; s < 31; ++s) { VMK_M4_P2_SLM(w13_q, p0, p1, p2, p3, n0s, n1s, n2s, n3s, 1, 1); }
                                if (!last_kb) { VMK_M4_P2_SLM(w13_q, p0, p1, p2, p3, n0s, n1s, n2s, n3s, 1, 1); }
                                else          { VMK_M4_P2_SLM(w13_q, p0, p1, p2, p3, n0s, n1s, n2s, n3s, 0, 0); }
                                const float64 sva = vmk_pair_dg_f32(sg0, su0);
                                vmk_vlm[0] = v_f32_mac_b(b0.v1, sva, vmk_vlm[0]);
                                vmk_vlm[1] = v_f32_mac_b(b0.v2, sva, vmk_vlm[1]);
                                float64 _z2 = vmk_vlm[2], _z3 = vmk_vlm[3];
                                vmk_vlm[2] = v_f32_mac_b(b0.v3, sva, _z2); vmk_vlm[3] = v_f32_mac_b(b0.v4, sva, _z3);
                                VMK_VLM_MAC4(4,  b1, sva); VMK_VLM_MAC4(8,  b2, sva); VMK_VLM_MAC4(12, b3, sva);
                                const float64 svb = vmk_pair_dg_f32(sg1, su1);
                                VMK_VLM_MAC4(16, c0, svb); VMK_VLM_MAC4(20, c1, svb);
                                VMK_VLM_MAC4(24, c2, svb); VMK_VLM_MAC4(28, c3, svb);
                            }
                        }
                    }
                }

                // Compact SwiGLU + Per-128-Group FP8 Quant epilogue
                const int n_ep = do_quad ? 4 : (cnt << 1);
                const uchar256 sh_lh = vmk_sh[4];
                const uint64 g1_mask = vmk_um[0], odd_mask = vmk_um[1];
#pragma loop_unroll(1)
                for (int ii = 0; ii < n_ep; ++ii) {
                    const int gd = do_quad ? ii : (ii & 1);
                    const int ei = do_quad ? 0  : (ii >> 1);
                    const int ba = do_quad ? (ii << 2) : ((gd ? 16 : 0) + (ei << 2));
                    const float64 xs = (float64)vmk_exs[ei];
                    const float64 v0 = vmk_vlm[ba + 0] * xs;
                    const float64 v1 = vmk_vlm[ba + 1] * xs;
                    const float64 v2 = vmk_vlm[ba + 2] * xs;
                    const float64 v3 = vmk_vlm[ba + 3] * xs;
                    const float128 gv = {vmk_combine_lo_f32(v0, v2), vmk_combine_lo_f32(v1, v3)};
                    const float128 uv = {vmk_combine_hi_f32(v0, v2), vmk_combine_hi_f32(v1, v3)};
                    const float128 sv = vmk_sigmoid_x2(gv);
                    const float128 hv = v_f32_mul_x2_b(v_f32_mul_x2_b(gv, sv.v1, sv.v2), uv.v1, uv.v2);
                    const float64 mx  = vmk_max64(v_f32_max_b(v_f32_abs_b(hv.v1), v_f32_abs_b(hv.v2)));
                    const float64 scv = (mx + 1e-8f) * (1.0f / 240.0f);
                    const float64 inv = dm_rcp(scv);
                    const float64 h_ev = vmk_interleave_halves_f32(hv.v1 * inv, sh_lh, g1_mask, odd_mask);
                    const float64 h_od = vmk_interleave_halves_f32(hv.v2 * inv, sh_lh, g1_mask, odd_mask);
                    const bfloat128 qbf = v_convert_f32_to_bf16_all_b((float64_pair_t){h_ev, h_od});
                    const minifloat256 pf8 = vmk_bf16_to_f8_lo128(qbf);
                    const int og = grp + gd;
                    const int oj = vmk_ejs[ei];
                    const int ot = vmk_ets[ei];
                    v_f8_st_tnsr((int5){0, og, oj, ot, 0}, act_f8, pf8);
                    v_f32_st_tnsr_partial((int5){og, oj, ot, 0, 0}, act_sc, scv, 0, 0);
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

    // ---- Phase 2: Native [128,128]-Block FP8 MoE Down -> permuted BF16 out_ys [256, 8, 8, R_pad] ----
    {
        const int KB = 4;
#pragma loop_unroll(1)
        for (int qi = 0; qi < NT; ++qi) {
            const int code = vmk_q[qi];
            const int cnt  = (code & 3) + 1;
            const int k0   = (code >> 2) & 15;
            const int u    = (code >> 6) & 127;
            const int grp0 = ((code >> 13) & 7) << 1;
            const int GS   = (((code >> 16) & 7) + 1) << 1;

            const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){u, 0, 0, 0, 0}, u_exp));
            if (e < 0) continue;

            if (cnt == 1) {
                const float64 w2s_in = v_f32_ld_tnsr_b((int5){0, e, 0, 0, 0}, w2_s, SW_L0CS);
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0, u, 0, 0, 0}, u_tok));
                const int ts0 = pk0 & 255, js0 = pk0 >> 8;
                vmk_load_sc4(act_sc, js0, ts0, 0);
                vmk_pf_act4(act_f8, js0, ts0);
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
                            for (int i = 0; i < 16; ++i) vmk_vlm[i] = z;
                        }
                        const int nh = grp >> 2;
#pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr((int5){0, kb, js0, ts0, 0}, act_f8);
                            unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
#pragma loop_unroll(1)
                            for (int s = 0; s < 15; ++s) {
                                VMK_M1_Q4(w2_q, w0a, w1a, w2a, w3a, p0,       1);
                                VMK_M1_Q4(w2_q, w0b, w1b, w2b, w3b, p0 >> 8,  1);
                                VMK_M1_Q4(w2_q, w0c, w1c, w2c, w3c, p0 >> 16, 1);
                                VMK_M1_Q4(w2_q, w0d, w1d, w2d, w3d, p0 >> 24, 1); p0 = s_u32_ld_g_inc(&xp);
                                VMK_M1_Q4(w2_q, w0a, w1a, w2a, w3a, p1,       1);
                                VMK_M1_Q4(w2_q, w0b, w1b, w2b, w3b, p1 >> 8,  1);
                                VMK_M1_Q4(w2_q, w0c, w1c, w2c, w3c, p1 >> 16, 1);
                                VMK_M1_Q4(w2_q, w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp);
                            }
                            VMK_M1_Q4(w2_q, w0a, w1a, w2a, w3a, p0,       1);
                            VMK_M1_Q4(w2_q, w0b, w1b, w2b, w3b, p0 >> 8,  1);
                            VMK_M1_Q4(w2_q, w0c, w1c, w2c, w3c, p0 >> 16, 1);
                            VMK_M1_Q4(w2_q, w0d, w1d, w2d, w3d, p0 >> 24, 1);
                            if (!last_kb) {
                                VMK_M1_Q4(w2_q, w0a, w1a, w2a, w3a, p1,       1);
                                VMK_M1_Q4(w2_q, w0b, w1b, w2b, w3b, p1 >> 8,  1);
                                VMK_M1_Q4(w2_q, w0c, w1c, w2c, w3c, p1 >> 16, 1);
                                VMK_M1_Q4(w2_q, w0d, w1d, w2d, w3d, p1 >> 24, 1);
                            } else {
                                VMK_M1_Q4(w2_q, w0a, w1a, w2a, w3a, p1,       0);
                                VMK_M1_Q4(w2_q, w0b, w1b, w2b, w3b, p1 >> 8,  0);
                                VMK_M1_Q4(w2_q, w0c, w1c, w2c, w3c, p1 >> 16, 0);
                                VMK_M1_Q4(w2_q, w0d, w1d, w2d, w3d, p1 >> 24, 0);
                            }
                            if (g == 0 && kb == 0) vmk_wraw[0] = w2s_in;
                            const float64 w8 = vmk_select_ws_kb_nh((g == 0 && kb == 0) ? w2s_in : vmk_wraw[0], kb, nh) * (float64)vmk_as[kb];
                            VMK_VLM_MAC4(0,  b0, v_f32_shuffle_b(w8, vmk_sh[0], 0, 0));
                            VMK_VLM_MAC4(4,  b1, v_f32_shuffle_b(w8, vmk_sh[1], 0, 0));
                            VMK_VLM_MAC4(8,  b2, v_f32_shuffle_b(w8, vmk_sh[2], 0, 0));
                            VMK_VLM_MAC4(12, b3, v_f32_shuffle_b(w8, vmk_sh[3], 0, 0));
                        }
                        vmk_st_perm256(out_ys, grp + 0, js0, ts0, 0);
                        vmk_st_perm256(out_ys, grp + 1, js0, ts0, 4);
                        vmk_st_perm256(out_ys, grp + 2, js0, ts0, 8);
                        vmk_st_perm256(out_ys, grp + 3, js0, ts0, 12);
                        g += 4;
                    } else {
                        const int n1 = (grp + 1) << 8;
                        const int nh = grp >> 2;
                        const int sh_idx = ((grp & 2) == 0) ? 0 : 2;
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
                            vmk_vlm[0]  = z; vmk_vlm[1]  = z; vmk_vlm[2]  = z; vmk_vlm[3]  = z;
                            vmk_vlm[16] = z; vmk_vlm[17] = z; vmk_vlm[18] = z; vmk_vlm[19] = z;
                        }
#pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr((int5){0, kb, js0, ts0, 0}, act_f8);
                            unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                            unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                            float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
#pragma loop_unroll(1)
                            for (int s = 0; s < 7; ++s) {
                                VMK_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                                VMK_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                                VMK_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                                VMK_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                            }
                            if (!last_kb) {
                                VMK_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                                VMK_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                                VMK_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1);
                                VMK_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1);
                            } else {
                                VMK_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                                VMK_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                                VMK_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                                VMK_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                            }
                            if (g == 0 && kb == 0) vmk_wraw[0] = w2s_in;
                            const float64 w8  = vmk_select_ws_kb_nh((g == 0 && kb == 0) ? w2s_in : vmk_wraw[0], kb, nh) * (float64)vmk_as[kb];
                            const float64 sva = v_f32_shuffle_b(w8, vmk_sh[sh_idx + 0], 0, 0);
                            const float64 svb = v_f32_shuffle_b(w8, vmk_sh[sh_idx + 1], 0, 0);
                            float64 t0 = vmk_vlm[0], t1 = vmk_vlm[1], t2 = vmk_vlm[2], t3 = vmk_vlm[3];
                            vmk_vlm[0]  = v_f32_mac_b(b0.v1 + b1.v1, sva, t0); vmk_vlm[1]  = v_f32_mac_b(b0.v2 + b1.v2, sva, t1);
                            vmk_vlm[2]  = v_f32_mac_b(b0.v3 + b1.v3, sva, t2); vmk_vlm[3]  = v_f32_mac_b(b0.v4 + b1.v4, sva, t3);
                            t0 = vmk_vlm[16]; t1 = vmk_vlm[17]; t2 = vmk_vlm[18]; t3 = vmk_vlm[19];
                            vmk_vlm[16] = v_f32_mac_b(c0.v1 + c1.v1, svb, t0); vmk_vlm[17] = v_f32_mac_b(c0.v2 + c1.v2, svb, t1);
                            vmk_vlm[18] = v_f32_mac_b(c0.v3 + c1.v3, svb, t2); vmk_vlm[19] = v_f32_mac_b(c0.v4 + c1.v4, svb, t3);
                        }
                        vmk_st_perm256(out_ys, grp + 0, js0, ts0, 0);
                        vmk_st_perm256(out_ys, grp + 1, js0, ts0, 16);
                        g += 2;
                    }
                }
            } else if (cnt == 2) {
                const float64 w2s_in = v_f32_ld_tnsr_b((int5){0, e, 0, 0, 0}, w2_s, SW_L0CS);
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0,     u, 0, 0, 0}, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0 + 1, u, 0, 0, 0}, u_tok));
                const int ts0 = pk0 & 255, js0 = pk0 >> 8, ts1 = pk1 & 255, js1 = pk1 >> 8;
                vmk_load_sc4(act_sc, js0, ts0, 0);
                vmk_load_sc4(act_sc, js1, ts1, 1);
                vmk_pf_act4(act_f8, js0, ts0);
                vmk_pf_act4(act_f8, js1, ts1);
#pragma loop_unroll(1)
                for (int g = 0; g < GS; g += 2) {
                    const int grp = grp0 + g, n0 = grp << 8, n1 = (grp + 1) << 8;
                    const int nh = grp >> 2;
                    const int sh_idx = ((grp & 2) == 0) ? 0 : 2;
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
                        for (int i = 0; i < 8; ++i) { vmk_vlm[i] = z; vmk_vlm[16 + i] = z; }
                    }
#pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                        __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, kb, js0, ts0, 0}, act_f8);
                        __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, kb, js1, ts1, 0}, act_f8);
                        unsigned int a0_p = s_u32_ld_g_inc(&xp0), b0_p = s_u32_ld_g_inc(&xp1);
                        unsigned int a1_p = s_u32_ld_g_inc(&xp0), b1_p = s_u32_ld_g_inc(&xp1);
#pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            VMK_M2_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 1); a0_p = s_u32_ld_g_inc(&xp0); b0_p = s_u32_ld_g_inc(&xp1);
                            VMK_M2_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 1); a1_p = s_u32_ld_g_inc(&xp0); b1_p = s_u32_ld_g_inc(&xp1);
                        }
                        if (!last_kb) {
                            VMK_M2_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 1);
                            VMK_M2_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 1);
                        } else {
                            VMK_M2_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 0);
                            VMK_M2_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 0);
                        }
                        if (g == 0 && kb == 0) vmk_wraw[0] = w2s_in;
                        const float64 w8  = vmk_select_ws_kb_nh((g == 0 && kb == 0) ? w2s_in : vmk_wraw[0], kb, nh);
                        const float64 as0 = (float64)vmk_as[kb], as1 = (float64)vmk_as[4 + kb];
                        const float64 wsa = v_f32_shuffle_b(w8, vmk_sh[sh_idx + 0], 0, 0);
                        const float64 wsb = v_f32_shuffle_b(w8, vmk_sh[sh_idx + 1], 0, 0);
                        VMK_VLM_MAC4(0,  b0, wsa * as0); VMK_VLM_MAC4(4,  b1, wsa * as1);
                        VMK_VLM_MAC4(16, c0, wsb * as0); VMK_VLM_MAC4(20, c1, wsb * as1);
                    }
                    vmk_st_perm256(out_ys, grp + 0, js0, ts0, 0);
                    vmk_st_perm256(out_ys, grp + 0, js1, ts1, 4);
                    vmk_st_perm256(out_ys, grp + 1, js0, ts0, 16);
                    vmk_st_perm256(out_ys, grp + 1, js1, ts1, 20);
                }
            } else {
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0,     u, 0, 0, 0}, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0 + 1, u, 0, 0, 0}, u_tok));
                const int pk2 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0 + 2, u, 0, 0, 0}, u_tok));
                const int pk3 = s_i32_ld_g((__global__ int*)gen_addr((int5){k0 + (cnt == 4 ? 3 : 2), u, 0, 0, 0}, u_tok));
                const int ts0 = pk0 & 255, js0 = pk0 >> 8, ts1 = pk1 & 255, js1 = pk1 >> 8;
                const int ts2 = pk2 & 255, js2 = pk2 >> 8, ts3 = pk3 & 255, js3 = pk3 >> 8;
                vmk_load_sc4(act_sc, js0, ts0, 0);
                vmk_load_sc4(act_sc, js1, ts1, 1);
                vmk_load_sc4(act_sc, js2, ts2, 2);
                if (cnt == 4) vmk_load_sc4(act_sc, js3, ts3, 3);
                vmk_pf_act4(act_f8, js0, ts0);
                vmk_pf_act4(act_f8, js1, ts1);
                vmk_pf_act4(act_f8, js2, ts2);
                if (cnt == 4) vmk_pf_act4(act_f8, js3, ts3);
                prefetch((__global__ void*)gen_addr((int5){0, e, 0, 0, 0}, w2_s));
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
                            for (int i = 0; i < 12; ++i) { vmk_vlm[i] = z; vmk_vlm[16 + i] = z; }
                        }
#pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            __global__ float* sp = (__global__ float*)gen_addr((int5){(kb << 4) + (grp << 1), e, 0, 0, 0}, w2_s);
                            const float ws0 = s_f32_ld_g_inc(&sp), ws1 = s_f32_ld_g_inc(&sp);
                            const float wd0 = s_f32_ld_g_inc(&sp), wd1 = s_f32_ld_g_inc(&sp);
                            float256 b0 = {0}, b1 = {0}, b2 = {0};
                            float256 c0 = {0}, c1 = {0}, c2 = {0};
                            __global__ unsigned int* p0p = (__global__ unsigned int*)gen_addr((int5){0, kb, js0, ts0, 0}, act_f8);
                            __global__ unsigned int* p1p = (__global__ unsigned int*)gen_addr((int5){0, kb, js1, ts1, 0}, act_f8);
                            __global__ unsigned int* p2p = (__global__ unsigned int*)gen_addr((int5){0, kb, js2, ts2, 0}, act_f8);
                            unsigned int p0 = s_u32_ld_g_inc(&p0p), p1 = s_u32_ld_g_inc(&p1p), p2 = s_u32_ld_g_inc(&p2p);
#pragma loop_unroll(1)
                            for (int s = 0; s < 31; ++s) {
                                VMK_DN_M3_P2(w2_q, p0, p1, p2, 1);
                                p0 = s_u32_ld_g_inc(&p0p); p1 = s_u32_ld_g_inc(&p1p); p2 = s_u32_ld_g_inc(&p2p);
                            }
                            if (!last_kb) { VMK_DN_M3_P2(w2_q, p0, p1, p2, 1); }
                            else          { VMK_DN_M3_P2(w2_q, p0, p1, p2, 0); }
                            const float64 wsv = vmk_pair_dg_f32(ws0, ws1), wdv = vmk_pair_dg_f32(wd0, wd1);
                            const float64 as0 = (float64)vmk_as[kb], as1 = (float64)vmk_as[4 + kb], as2 = (float64)vmk_as[8 + kb];
                            VMK_VLM_MAC4(0,  b0, wsv * as0); VMK_VLM_MAC4(4,  b1, wsv * as1); VMK_VLM_MAC4(8,  b2, wsv * as2);
                            VMK_VLM_MAC4(16, c0, wdv * as0); VMK_VLM_MAC4(20, c1, wdv * as1); VMK_VLM_MAC4(24, c2, wdv * as2);
                        }
                    } else {
                        {
                            const float64 z = (float64)0.0f;
#pragma loop_unroll(8)
                            for (int i = 0; i < 32; ++i) vmk_vlm[i] = z;
                        }
#pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            __global__ float* sp = (__global__ float*)gen_addr((int5){(kb << 4) + (grp << 1), e, 0, 0, 0}, w2_s);
                            const float ws0 = s_f32_ld_g_inc(&sp), ws1 = s_f32_ld_g_inc(&sp);
                            const float wd0 = s_f32_ld_g_inc(&sp), wd1 = s_f32_ld_g_inc(&sp);
                            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                            float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
                            __global__ unsigned int* p0p = (__global__ unsigned int*)gen_addr((int5){0, kb, js0, ts0, 0}, act_f8);
                            __global__ unsigned int* p1p = (__global__ unsigned int*)gen_addr((int5){0, kb, js1, ts1, 0}, act_f8);
                            __global__ unsigned int* p2p = (__global__ unsigned int*)gen_addr((int5){0, kb, js2, ts2, 0}, act_f8);
                            __global__ unsigned int* p3p = (__global__ unsigned int*)gen_addr((int5){0, kb, js3, ts3, 0}, act_f8);
                            unsigned int p0 = s_u32_ld_g_inc(&p0p), p1 = s_u32_ld_g_inc(&p1p), p2 = s_u32_ld_g_inc(&p2p), p3 = s_u32_ld_g_inc(&p3p);
#pragma loop_unroll(1)
                            for (int s = 0; s < 31; ++s) {
                                VMK_DN_M4_P2(w2_q, p0, p1, p2, p3, 1);
                                p0 = s_u32_ld_g_inc(&p0p); p1 = s_u32_ld_g_inc(&p1p); p2 = s_u32_ld_g_inc(&p2p); p3 = s_u32_ld_g_inc(&p3p);
                            }
                            if (!last_kb) { VMK_DN_M4_P2(w2_q, p0, p1, p2, p3, 1); }
                            else          { VMK_DN_M4_P2(w2_q, p0, p1, p2, p3, 0); }
                            const float64 wsv = vmk_pair_dg_f32(ws0, ws1);
                            const float64 s0 = wsv * (float64)vmk_as[kb];
                            vmk_vlm[0] = v_f32_mac_b(b0.v1, s0, vmk_vlm[0]);
                            vmk_vlm[1] = v_f32_mac_b(b0.v2, s0, vmk_vlm[1]);
                            float64 _z2 = vmk_vlm[2], _z3 = vmk_vlm[3];
                            vmk_vlm[2] = v_f32_mac_b(b0.v3, s0, _z2); vmk_vlm[3] = v_f32_mac_b(b0.v4, s0, _z3);
                            VMK_VLM_MAC4(4,  b1, wsv * (float64)vmk_as[4  + kb]);
                            VMK_VLM_MAC4(8,  b2, wsv * (float64)vmk_as[8  + kb]);
                            VMK_VLM_MAC4(12, b3, wsv * (float64)vmk_as[12 + kb]);
                            const float64 wdv = vmk_pair_dg_f32(wd0, wd1);
                            VMK_VLM_MAC4(16, c0, wdv * (float64)vmk_as[kb]);
                            VMK_VLM_MAC4(20, c1, wdv * (float64)vmk_as[4  + kb]);
                            VMK_VLM_MAC4(24, c2, wdv * (float64)vmk_as[8  + kb]);
                            VMK_VLM_MAC4(28, c3, wdv * (float64)vmk_as[12 + kb]);
                        }
                    }
                    vmk_st_perm256(out_ys, grp + 0, js0, ts0, 0);
                    vmk_st_perm256(out_ys, grp + 0, js1, ts1, 4);
                    vmk_st_perm256(out_ys, grp + 0, js2, ts2, 8);
                    vmk_st_perm256(out_ys, grp + 1, js0, ts0, 16);
                    vmk_st_perm256(out_ys, grp + 1, js1, ts1, 20);
                    vmk_st_perm256(out_ys, grp + 1, js2, ts2, 24);
                    if (cnt == 4) {
                        vmk_st_perm256(out_ys, grp + 0, js3, ts3, 12);
                        vmk_st_perm256(out_ys, grp + 1, js3, ts3, 28);
                    }
                }
            }
        }
    }
}
