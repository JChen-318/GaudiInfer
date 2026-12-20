// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   qwen4_fp8_route_24tpc.o — 1-Launch 24-TPC RMW-Barrier Fused Router GEMV + Exact Top-8 Softmax!
//
// Replaces FP32 `m_rt` MME (`3.1 us`) + SOB + `qwen4_moe_route` (`5.0 us`) = `8.1 us/L` with ONE 24-TPC launch
// (`~3.8-4.5 us/L`, 100% overlapped with `m_2k1k_f`, saving ~0.16-0.20 ms across 40 MoE layers!):
//   Phase 1 (24 TPCs): BF16 [256, 2048] x xin [2048, R] -> FP32 logits_buf [256, R] (10-11 experts/TPC, 0 spills!)
//   Barrier 1 (24-TPC SRAM RMW counter on mk_sync row 160, per-TPC flags rows 161..184, ~1.2 us)
//   Phase 2 (R_valid TPCs, 1 token/TPC, < 0.5 us): exact lowest-eid Top-8 + Cody-Waite exp renorm -> topk_idx + topk_w!
//
// Compact 32 KiB VLM (<= 80 KiB Large-VLM, small_vlm = 0), 6 tensors, 1 SRF!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 rt24_x[128]; // 32 KiB VLM: up to 8 tokens x 16 chunks of 128 BF16

static inline float64 rt24_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}
static inline int64 rt24_undef_i32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    int64 u;
    return u;
#pragma clang diagnostic pop
}

#define RT24_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                              \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));     \
} while (0)

static inline float64 rt24_rmax1(float64 a, uchar256 m4, uchar256 m2, uchar256 m1) {
    a = v_f32_max_b(a, v_f32_mov_dual_group_all_b(a, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, rt24_undef_f32()));
    a = v_f32_max_b(a, v_f32_mov_dual_group_all_b(a, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, rt24_undef_f32()));
    a = v_f32_max_b(a, v_f32_mov_group_b(a, DM_ALL_MASK, DM_SWAP_GRP, rt24_undef_f32()));
    a = v_f32_max_b(a, v_f32_shuffle_b(a, m4, 0, rt24_undef_f32()));
    a = v_f32_max_b(a, v_f32_shuffle_b(a, m2, 0, rt24_undef_f32()));
    a = v_f32_max_b(a, v_f32_shuffle_b(a, m1, 0, rt24_undef_f32()));
    return a;
}

static inline int64 rt24_rmin1_i32(int64 a, uchar256 m4, uchar256 m2, uchar256 m1) {
    a = v_i32_min_b(a, v_i32_mov_dual_group_all_b(a, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, rt24_undef_i32()));
    a = v_i32_min_b(a, v_i32_mov_dual_group_all_b(a, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, rt24_undef_i32()));
    a = v_i32_min_b(a, v_i32_mov_group_b(a, DM_ALL_MASK, DM_SWAP_GRP, rt24_undef_i32()));
    a = v_i32_min_b(a, v_i32_shuffle_b(a, m4, 0, rt24_undef_i32()));
    a = v_i32_min_b(a, v_i32_shuffle_b(a, m2, 0, rt24_undef_i32()));
    a = v_i32_min_b(a, v_i32_shuffle_b(a, m1, 0, rt24_undef_i32()));
    return a;
}

// Exact Cody-Waite Deg-6 exp(x) + 8-lane Group-0 Sum + 3-NR rcp (identical to qwen4_moe_route_turbo.c!)
static inline float64 rt24_exp_renorm_g0(float64 d, uchar256 m4, uchar256 m2, uchar256 m1) {
    const float64 xc = v_f32_min_b(d, 87.33654475f);
    const float64 t  = v_f32_max_b(xc * 1.44269504088896341f, -127.0f);
    const float64 ti = v_f32_nearbyint_b(t);
    float64 g = v_f32_mac_b(ti, -0.693145751953125f, xc, 0);
    g = v_f32_mac_b(ti, -1.4286068203094172e-6f, g, 0);
    float64 p = (float64)(1.0f / 720.0f);
    p = v_f32_mac_b(p, g, (float64)(1.0f / 120.0f), 0);
    p = v_f32_mac_b(p, g, (float64)(1.0f / 24.0f), 0);
    p = v_f32_mac_b(p, g, (float64)(1.0f / 6.0f), 0);
    p = v_f32_mac_b(p, g, (float64)0.5f, 0);
    p = v_f32_mac_b(p, g, (float64)1.0f, 0);
    p = v_f32_mac_b(p, g, (float64)1.0f, 0);
    const int64 ei = v_convert_f32_to_i32_b(ti, SW_RHNE) << 23;
    const float64 e = v_f32_sel_less_f32_b(t, -126.0f, 0.0f, as_float64(as_int64(p) + ei));
    float64 s = e + v_f32_shuffle_b(e, m4, 0, rt24_undef_f32());
    s += v_f32_shuffle_b(s, m2, 0, rt24_undef_f32());
    s += v_f32_shuffle_b(s, m1, 0, rt24_undef_f32());
    s += (float64)1.0e-20f;
    float64 inv = as_float64((int64)0x7ef311c3 - as_int64(s));
    inv = inv * v_f32_mac_b(s, inv, (float64)2.0f, SW_NEG);
    inv = inv * v_f32_mac_b(s, inv, (float64)2.0f, SW_NEG);
    inv = v_f32_mac_b(inv, v_f32_mac_b(s, inv, (float64)1.0f, SW_NEG), inv, 0);
    return e * inv;
}

void main(tensor x_in,       // 0: [2048, R_pad] BF16 (SRAM, sl.xin)
          tensor w_router,   // 1: [2048, 256]   BF16 (HBM, lw.moe.router)
          tensor logits_buf, // 2: [256, R_pad]  F32  (SRAM, s_router_logits_)
          tensor topk_idx,   // 3: [8, R_pad]    I32  (SRAM, sl.topk_idx)
          tensor topk_w,     // 4: [8, R_pad]    F32  (SRAM, sl.topk_w)
          tensor mk_sync,    // 5: [64, 256]     I32  (SRAM, sram_mk_sync)
          int R_valid_srf)
{
    const int tid = get_index_space_offset()[1];
    if (tid < 0 || tid >= 24) return;
    const int R = (R_valid_srf > 8) ? 8 : ((R_valid_srf < 1) ? 1 : R_valid_srf);
    cache_invalidate(SW_D | SW_RST_D_PREF);

    int5 fl_c = {0, 161 + tid, 0, 0, 0};
    const int epoch = s_i32_ld_g((__global__ int*)gen_addr(fl_c, mk_sync)) + 1;
    v_i32_st_tnsr_partial(fl_c, mk_sync, (int64)epoch, 0, 0);

    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 lanes    = as_int64(u_lanes);
    const uint64 l8      = u_lanes & 7u;
    const uint64 grp_bit = (u_lanes & 8u) << 2;
    const uint64 c4_u    = ((l8 ^ 4u) | grp_bit | 0x80u) * 0x01010101u;
    const uint64 c2_u    = ((l8 ^ 2u) | grp_bit | 0x80u) * 0x01010101u;
    const uint64 c1_u    = ((l8 ^ 1u) | grp_bit | 0x80u) * 0x01010101u;
    const uint64 c0_u    = (grp_bit | 0x80u) * 0x01010101u;
    const uchar256 m4    = *((const uchar256*)&c4_u);
    const uchar256 m2    = *((const uchar256*)&c2_u);
    const uchar256 m1    = *((const uchar256*)&c1_u);
    const uchar256 m0    = *((const uchar256*)&c0_u);

    // Load all R tokens of x_in into VLM ONCE
#pragma loop_unroll(1)
    for (int r = 0; r < R; ++r) {
        const int base = r << 4;
#pragma loop_unroll(4)
        for (int k = 0; k < 16; ++k) {
            rt24_x[base + k] = v_bf16_ld_tnsr_b((int5){k << 7, r, 0, 0, 0}, x_in, SW_L0CS);
        }
    }

    // Balanced partition of 256 experts across 24 TPCs: TPC 0..15 get 11, TPC 16..23 get 10 (16*11 + 8*10 = 256!)
    const int e_beg = (tid < 16) ? (tid * 11) : (176 + (tid - 16) * 10);
    const int e_end = e_beg + ((tid < 16) ? 11 : 10);
    const float128 z128 = {0.0f, 0.0f};

    // =========================================================================
    // Phase 1 (24 TPCs): BF16 [256, 2048] Router GEMV -> logits_buf [256, R]
    // =========================================================================
    if (R <= 2) {
        // Fast path R <= 2: 4 experts x 2 tokens = 8 float128 (16 VRFs, 0 spills!)
        const int r1 = (R > 1) ? 1 : 0;
#pragma loop_unroll(1)
        for (int e = e_beg; e < e_end; e += 4) {
            const int e0 = e;
            const int e1 = (e + 1 < e_end) ? (e + 1) : e0;
            const int e2 = (e + 2 < e_end) ? (e + 2) : e0;
            const int e3 = (e + 3 < e_end) ? (e + 3) : e0;
            float128 a00 = z128, a01 = z128, a10 = z128, a11 = z128;
            float128 a20 = z128, a21 = z128, a30 = z128, a31 = z128;
#pragma loop_unroll(1)
            for (int k = 0; k < 16; ++k) {
                const int col = k << 7;
                const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){col, e0, 0, 0, 0}, w_router, SW_L0CS);
                const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){col, e1, 0, 0, 0}, w_router, SW_L0CS);
                const bfloat128 w2 = v_bf16_ld_tnsr_b((int5){col, e2, 0, 0, 0}, w_router, SW_L0CS);
                const bfloat128 w3 = v_bf16_ld_tnsr_b((int5){col, e3, 0, 0, 0}, w_router, SW_L0CS);
                const bfloat128 x0 = rt24_x[k];
                const bfloat128 x1 = rt24_x[(r1 << 4) + k];
                a00 = v_bf16_mac_acc32_b(w0, x0, a00, 0); a01 = v_bf16_mac_acc32_b(w0, x1, a01, 0);
                a10 = v_bf16_mac_acc32_b(w1, x0, a10, 0); a11 = v_bf16_mac_acc32_b(w1, x1, a11, 0);
                a20 = v_bf16_mac_acc32_b(w2, x0, a20, 0); a21 = v_bf16_mac_acc32_b(w2, x1, a21, 0);
                a30 = v_bf16_mac_acc32_b(w3, x0, a30, 0); a31 = v_bf16_mac_acc32_b(w3, x1, a31, 0);
            }
            float64 s00 = a00.v1 + a00.v2, s10 = a10.v1 + a10.v2, s20 = a20.v1 + a20.v2, s30 = a30.v1 + a30.v2;
            RT24_ROW_SUM4(s00, s10, s20, s30, m4, m2, m1);
            v_f32_st_tnsr_partial((int5){e0, 0, 0, 0, 0}, logits_buf, s00, 0, 0);
            if (e + 1 < e_end) v_f32_st_tnsr_partial((int5){e1, 0, 0, 0, 0}, logits_buf, s10, 0, 0);
            if (e + 2 < e_end) v_f32_st_tnsr_partial((int5){e2, 0, 0, 0, 0}, logits_buf, s20, 0, 0);
            if (e + 3 < e_end) v_f32_st_tnsr_partial((int5){e3, 0, 0, 0, 0}, logits_buf, s30, 0, 0);
            if (R > 1) {
                float64 s01 = a01.v1 + a01.v2, s11 = a11.v1 + a11.v2, s21 = a21.v1 + a21.v2, s31 = a31.v1 + a31.v2;
                RT24_ROW_SUM4(s01, s11, s21, s31, m4, m2, m1);
                v_f32_st_tnsr_partial((int5){e0, 1, 0, 0, 0}, logits_buf, s01, 0, 0);
                if (e + 1 < e_end) v_f32_st_tnsr_partial((int5){e1, 1, 0, 0, 0}, logits_buf, s11, 0, 0);
                if (e + 2 < e_end) v_f32_st_tnsr_partial((int5){e2, 1, 0, 0, 0}, logits_buf, s21, 0, 0);
                if (e + 3 < e_end) v_f32_st_tnsr_partial((int5){e3, 1, 0, 0, 0}, logits_buf, s31, 0, 0);
            }
        }
    } else {
        // General path R in {3..8}: 2 experts x 4 tokens = 8 float128 (16 VRFs, 0 spills!)
#pragma loop_unroll(1)
        for (int e = e_beg; e < e_end; e += 2) {
            const int e0 = e;
            const int e1 = (e + 1 < e_end) ? (e + 1) : e0;
#pragma loop_unroll(1)
            for (int t0 = 0; t0 < R; t0 += 4) {
                const int r0 = t0;
                const int r1 = (t0 + 1 < R) ? (t0 + 1) : r0;
                const int r2 = (t0 + 2 < R) ? (t0 + 2) : r0;
                const int r3 = (t0 + 3 < R) ? (t0 + 3) : r0;
                float128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
                float128 b0 = z128, b1 = z128, b2 = z128, b3 = z128;
#pragma loop_unroll(1)
                for (int k = 0; k < 16; ++k) {
                    const int col = k << 7;
                    const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){col, e0, 0, 0, 0}, w_router, SW_L0CS);
                    const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){col, e1, 0, 0, 0}, w_router, SW_L0CS);
                    const bfloat128 x0 = rt24_x[(r0 << 4) + k];
                    const bfloat128 x1 = rt24_x[(r1 << 4) + k];
                    const bfloat128 x2 = rt24_x[(r2 << 4) + k];
                    const bfloat128 x3 = rt24_x[(r3 << 4) + k];
                    a0 = v_bf16_mac_acc32_b(w0, x0, a0, 0); b0 = v_bf16_mac_acc32_b(w1, x0, b0, 0);
                    a1 = v_bf16_mac_acc32_b(w0, x1, a1, 0); b1 = v_bf16_mac_acc32_b(w1, x1, b1, 0);
                    a2 = v_bf16_mac_acc32_b(w0, x2, a2, 0); b2 = v_bf16_mac_acc32_b(w1, x2, b2, 0);
                    a3 = v_bf16_mac_acc32_b(w0, x3, a3, 0); b3 = v_bf16_mac_acc32_b(w1, x3, b3, 0);
                }
                float64 sa0 = a0.v1 + a0.v2, sa1 = a1.v1 + a1.v2, sa2 = a2.v1 + a2.v2, sa3 = a3.v1 + a3.v2;
                float64 sb0 = b0.v1 + b0.v2, sb1 = b1.v1 + b1.v2, sb2 = b2.v1 + b2.v2, sb3 = b3.v1 + b3.v2;
                RT24_ROW_SUM4(sa0, sa1, sa2, sa3, m4, m2, m1);
                RT24_ROW_SUM4(sb0, sb1, sb2, sb3, m4, m2, m1);
                v_f32_st_tnsr_partial((int5){e0, r0, 0, 0, 0}, logits_buf, sa0, 0, 0);
                if (t0 + 1 < R) v_f32_st_tnsr_partial((int5){e0, r1, 0, 0, 0}, logits_buf, sa1, 0, 0);
                if (t0 + 2 < R) v_f32_st_tnsr_partial((int5){e0, r2, 0, 0, 0}, logits_buf, sa2, 0, 0);
                if (t0 + 3 < R) v_f32_st_tnsr_partial((int5){e0, r3, 0, 0, 0}, logits_buf, sa3, 0, 0);
                if (e + 1 < e_end) {
                    v_f32_st_tnsr_partial((int5){e1, r0, 0, 0, 0}, logits_buf, sb0, 0, 0);
                    if (t0 + 1 < R) v_f32_st_tnsr_partial((int5){e1, r1, 0, 0, 0}, logits_buf, sb1, 0, 0);
                    if (t0 + 2 < R) v_f32_st_tnsr_partial((int5){e1, r2, 0, 0, 0}, logits_buf, sb2, 0, 0);
                    if (t0 + 3 < R) v_f32_st_tnsr_partial((int5){e1, r3, 0, 0, 0}, logits_buf, sb3, 0, 0);
                }
            }
        }
    }

    // ---- Barrier 1: 24-TPC RMW Counter (mk_sync row 160) ----
    aso(SW_INC | SW_VPU, 1, 0);
    int5 c1c = {0, 160, 0, 0, 0};
    v_i32_st_tnsr_partial_rmw(c1c, mk_sync, (int64)1, RMW_DT_INT32 | RMW_OP_ADD | RMW_SET, 0, 0, 0, 1, 0);
    if (tid >= R) return;

    const int tgt = epoch * 24;
    __global__ int* c1p = (__global__ int*)gen_addr(c1c, mk_sync);
#pragma loop_unroll(1)
    for (int poll = 0; poll < 400000; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if (s_i32_ld_g(c1p) - tgt >= 0) break;
    }

    // =========================================================================
    // Phase 2 (R TPCs, 1 token per TPC): Exact Top-8 + Cody-Waite Softmax Renorm!
    // =========================================================================
    const int r = tid;
    float64 a0 = v_f32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, logits_buf, SW_L0CS);
    float64 a1 = v_f32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, logits_buf, SW_L0CS);
    float64 a2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, logits_buf, SW_L0CS);
    float64 a3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, logits_buf, SW_L0CS);

    const int64 idx0 = lanes;
    const int64 idx1 = lanes + 64;
    const int64 idx2 = lanes + 128;
    const int64 idx3 = lanes + 192;
    const int64 big_i = (int64)999;
    const float64 neg_inf = (float64)(-1.0e38f);

    int64 si = 0;
    float64 sv = 0.0f;
#pragma loop_unroll(1)
    for (int k = 0; k < 8; ++k) {
        float64 mA = rt24_rmax1(v_f32_max_b(v_f32_max_b(a0, a1), v_f32_max_b(a2, a3)), m4, m2, m1);
        int64 eA = v_i32_sel_eq_f32_b(a3, mA, idx3, big_i);
        eA = v_i32_sel_eq_f32_b(a2, mA, idx2, eA);
        eA = v_i32_sel_eq_f32_b(a1, mA, idx1, eA);
        eA = v_i32_sel_eq_f32_b(a0, mA, idx0, eA);
        eA = rt24_rmin1_i32(eA, m4, m2, m1);
        sv = v_f32_sel_eq_i32_b(lanes, k, mA, sv);
        si = v_i32_sel_eq_i32_b(lanes, k, eA, si);
        a0 = v_f32_sel_eq_i32_b(idx0, eA, neg_inf, a0);
        a1 = v_f32_sel_eq_i32_b(idx1, eA, neg_inf, a1);
        a2 = v_f32_sel_eq_i32_b(idx2, eA, neg_inf, a2);
        a3 = v_f32_sel_eq_i32_b(idx3, eA, neg_inf, a3);
    }

    const float64 d0 = sv - v_f32_shuffle_b(sv, m0, 0, rt24_undef_f32());
    const float64 w0 = rt24_exp_renorm_g0(d0, m4, m2, m1);
    v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_idx, si, 7, 0);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_w,   w0, 7, 0);
}
