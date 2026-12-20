// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   qwen4_fp8_route_1tok.o — Ultra-Compact (< 4 KiB .text) 1-Token/TPC Exact Top-8 MoE Router!
//
// For decode/verify where R_valid <= 24 (1 token per TPC), eliminates 4x duplicate work in
// qwen4_moe_route_turbo.c's 4-token loop AND fits in 1/8 of L1 I-Cache!
// 100% bit-exact lowest-eid tie-breaking + exact Cody-Waite Deg-6 exp renorm vs qwen4_moe_route_turbo.c!
// Tensors (3): logits[256, R] F32, topk_idx[8, R] I32, topk_w[8, R] F32. SRFs (1): int R_valid.
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 r1t_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}
static inline int64 r1t_undef_i32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    int64 u;
    return u;
#pragma clang diagnostic pop
}

static inline float64 r1t_rmax1(float64 a, uchar256 m4, uchar256 m2, uchar256 m1) {
    a = v_f32_max_b(a, v_f32_mov_dual_group_all_b(a, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, r1t_undef_f32()));
    a = v_f32_max_b(a, v_f32_mov_dual_group_all_b(a, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, r1t_undef_f32()));
    a = v_f32_max_b(a, v_f32_mov_group_b(a, DM_ALL_MASK, DM_SWAP_GRP, r1t_undef_f32()));
    a = v_f32_max_b(a, v_f32_shuffle_b(a, m4, 0, r1t_undef_f32()));
    a = v_f32_max_b(a, v_f32_shuffle_b(a, m2, 0, r1t_undef_f32()));
    a = v_f32_max_b(a, v_f32_shuffle_b(a, m1, 0, r1t_undef_f32()));
    return a;
}

static inline int64 r1t_rmin1_i32(int64 a, uchar256 m4, uchar256 m2, uchar256 m1) {
    a = v_i32_min_b(a, v_i32_mov_dual_group_all_b(a, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, r1t_undef_i32()));
    a = v_i32_min_b(a, v_i32_mov_dual_group_all_b(a, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, r1t_undef_i32()));
    a = v_i32_min_b(a, v_i32_mov_group_b(a, DM_ALL_MASK, DM_SWAP_GRP, r1t_undef_i32()));
    a = v_i32_min_b(a, v_i32_shuffle_b(a, m4, 0, r1t_undef_i32()));
    a = v_i32_min_b(a, v_i32_shuffle_b(a, m2, 0, r1t_undef_i32()));
    a = v_i32_min_b(a, v_i32_shuffle_b(a, m1, 0, r1t_undef_i32()));
    return a;
}

static inline float64 r1t_exp_renorm_g0(float64 d, uchar256 m4, uchar256 m2, uchar256 m1) {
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
    float64 s = e + v_f32_shuffle_b(e, m4, 0, r1t_undef_f32());
    s += v_f32_shuffle_b(s, m2, 0, r1t_undef_f32());
    s += v_f32_shuffle_b(s, m1, 0, r1t_undef_f32());
    s += (float64)1.0e-20f;
    float64 inv = as_float64((int64)0x7ef311c3 - as_int64(s));
    inv = inv * v_f32_mac_b(s, inv, (float64)2.0f, SW_NEG);
    inv = inv * v_f32_mac_b(s, inv, (float64)2.0f, SW_NEG);
    inv = v_f32_mac_b(inv, v_f32_mac_b(s, inv, (float64)1.0f, SW_NEG), inv, 0);
    return e * inv;
}

void main(tensor in_logits, // 0: [256, R_pad] F32 (SRAM)
          tensor out_idx,   // 1: [8, R_pad]   I32 (SRAM)
          tensor out_w,     // 2: [8, R_pad]   F32 (SRAM)
          int R_valid)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int r_end  = (end[1] < R_valid) ? end[1] : R_valid;
    if (start[1] >= r_end) return;
    cache_invalidate(SW_D);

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

    const int64 idx0 = lanes;
    const int64 idx1 = lanes + 64;
    const int64 idx2 = lanes + 128;
    const int64 idx3 = lanes + 192;
    const int64 big_i = (int64)999;
    const float64 neg_inf = (float64)(-1.0e38f);

#pragma loop_unroll(1)
    for (int r = start[1]; r < r_end; ++r) {
        float64 a0 = v_f32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in_logits, SW_L0CS);
        float64 a1 = v_f32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, in_logits, SW_L0CS);
        float64 a2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, in_logits, SW_L0CS);
        float64 a3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, in_logits, SW_L0CS);

        int64 si = 0;
        float64 sv = 0.0f;
#pragma loop_unroll(1)
        for (int k = 0; k < 8; ++k) {
            float64 mA = r1t_rmax1(v_f32_max_b(v_f32_max_b(a0, a1), v_f32_max_b(a2, a3)), m4, m2, m1);
            int64 eA = v_i32_sel_eq_f32_b(a3, mA, idx3, big_i);
            eA = v_i32_sel_eq_f32_b(a2, mA, idx2, eA);
            eA = v_i32_sel_eq_f32_b(a1, mA, idx1, eA);
            eA = v_i32_sel_eq_f32_b(a0, mA, idx0, eA);
            eA = r1t_rmin1_i32(eA, m4, m2, m1);
            sv = v_f32_sel_eq_i32_b(lanes, k, mA, sv);
            si = v_i32_sel_eq_i32_b(lanes, k, eA, si);
            a0 = v_f32_sel_eq_i32_b(idx0, eA, neg_inf, a0);
            a1 = v_f32_sel_eq_i32_b(idx1, eA, neg_inf, a1);
            a2 = v_f32_sel_eq_i32_b(idx2, eA, neg_inf, a2);
            a3 = v_f32_sel_eq_i32_b(idx3, eA, neg_inf, a3);
        }

        const float64 d0 = sv - v_f32_shuffle_b(sv, m0, 0, r1t_undef_f32());
        const float64 w0 = r1t_exp_renorm_g0(d0, m4, m2, m1);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_idx, si, 7, 0);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_w,   w0, 7, 0);
    }
}
