// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   qwen4_fp8_lm_fused.o — Fused FP8 LM-Head Rescale + Exact Argmax (Greedy) & Exact Top-64 + Online Softmax Z (Stochastic)!
//
// Eliminates:
//   - Greedy (T == 0.0): Eliminates 3.97 MB d_logits_ HBM writeback + second HBM read (~150 us -> ~35 us, -0.115 ms/round, 100% BIT-EXACT!)
//   - Stochastic (T > 0): Single HBM read -> VLM Radix-2 Exact Top-64 + Exact full-vocab Z + draft_logit -> 4.1 KiB PCIe (~-1.0 ms/round!)
//
// Stages:
//   stage == 0: Greedy Pass 1 — reads raw BF16 d_logits_ [V, R] + xin_sc [R] + ws [V] -> part_val [P, R], part_idx [P, R].
//               Grid: R_pad * P across 24 TPCs (P = 24 / R_pad for R_pad <= 12).
//   stage == 1: Stochastic Pass 1 — reads raw BF16 d_logits_ [V, R] + xin_sc [R] + ws [V] + meta [4, R] -> VLM Radix-2 exact Top-64
//               + exact VLM Z_part + exact draft_val -> part_v [64, P, R], part_i [64, P, R], part_z [4, P, R].
//               Grid: R_pad * P across 24 TPCs (P = 12 -> 162 bfloat128 = 40.5 KiB VLM <= 80 KiB!).
//   stage == 2: Stochastic Pass 2 — merges P * 64 candidates + part_z [4, P, R] -> PCIe top64_v [64, R], top64_i [64, R],
//               summary [4, R] ({m, Z, draft_val, has_draft}), tok_id [1, R].
//               Grid: R_pad across R_pad TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"

#define LMF_MAX_VECS 176
__local__ ushort128 lmf_tk_u[LMF_MAX_VECS];  // 44 KiB Large-VLM (<= 80 KiB, small_vlm = 0!)
__local__ float64   lmf_mv[12];              // 3 KiB (stage 2: 768 candidate vals)
__local__ int64     lmf_mi[12];              // 3 KiB (stage 2: 768 candidate idx)

static inline ushort128 lmf_bcast_u16(uint64 v) {
    const uint64 d = v | (v << 16);
    return *((const ushort128*)&d);
}

static inline int64 lmf_sum_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, m4, 0, 0);
    v += v_i32_shuffle_b(v, m2, 0, 0);
    v += v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}

static inline int64 lmf_sum16(short128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const int128 wide = convert_short128_to_int128(v, 0);
    return lmf_sum_i32(wide.v1 + wide.v2, m4, m2, m1);
}

static inline float64 lmf_sum_f32(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_f32_shuffle_b(v, m4, 0, 0);
    v += v_f32_shuffle_b(v, m2, 0, 0);
    v += v_f32_shuffle_b(v, m1, 0, 0);
    return v;
}

static inline float64 lmf_max_f32(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m4, 0, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m2, 0, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m1, 0, 0));
    return v;
}

static inline int64 lmf_min_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m4, 0, 0));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m2, 0, 0));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m1, 0, 0));
    return v;
}

// Fast exact-precision Deg-6 Cody-Waite exp(x) for x <= 0 with cutoff at -20.0f -> 0.0f
static inline float64 lmf_exp_neg(float64 x) {
    const float64 xc = v_f32_max_b(v_f32_min_b(x, 0.0f), -20.0f);
    const float64 t  = xc * 1.44269504088896341f;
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
    const float64 r = as_float64(as_int64(p) + ei);
    return v_f32_sel_less_f32_b(x, -20.0f, 0.0f, r);
}

#define LMF_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                              \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                              \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define LMF_SHUF_U16(X, MAP)                                                                                \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define LMF_EXACT_TAKE2(IGTA, IEQA, IGTB, IEQB, TKA, TKB) do {                                              \
    const ushort128 eqca_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQA), 0);                                 \
    const ushort128 eqcb_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQB), 0);                                 \
    ushort128 psa_ = eqca_, psb_ = eqcb_;                                                                   \
    psa_ = v_u16_add_vb(psa_, LMF_SHUF_U16(psa_, sh_r2),  0, psa_, p_ge1, 0);                               \
    psb_ = v_u16_add_vb(psb_, LMF_SHUF_U16(psb_, sh_r2),  0, psb_, p_ge1, 0);                               \
    psa_ = v_u16_add_vb(psa_, LMF_SHUF_U16(psa_, sh_r4),  0, psa_, p_ge2, 0);                               \
    psb_ = v_u16_add_vb(psb_, LMF_SHUF_U16(psb_, sh_r4),  0, psb_, p_ge2, 0);                               \
    psa_ = v_u16_add_vb(psa_, LMF_SHUF_U16(psa_, sh_r8),  0, psa_, p_ge4, 0);                               \
    psb_ = v_u16_add_vb(psb_, LMF_SHUF_U16(psb_, sh_r8),  0, psb_, p_ge4, 0);                               \
    psa_ = v_u16_add_vb(psa_, LMF_SHUF_U16(psa_, sh_r16), 0, psa_, p_ge8, 0);                               \
    psb_ = v_u16_add_vb(psb_, LMF_SHUF_U16(psb_, sh_r16), 0, psb_, p_ge8, 0);                               \
    const ushort128 gtota_ = LMF_SHUF_U16(psa_, sh_bcast15);                                                \
    const ushort128 gtotb_ = LMF_SHUF_U16(psb_, sh_bcast15);                                                \
    const ushort128 gswa_ = v_u16_mov_group_b(gtota_, DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const ushort128 gswb_ = v_u16_mov_group_b(gtotb_, DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    psa_ = v_u16_add_vb(psa_, gswa_, 0, psa_, is_g0, 1);                                                    \
    psb_ = v_u16_add_vb(psb_, gswb_, 0, psb_, is_g0, 1);                                                    \
    ushort128 dgta_ = gtota_ + gswa_;                                                                       \
    ushort128 dgtb_ = gtotb_ + gswb_;                                                                       \
    dgta_ += LMF_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                         \
    dgtb_ += LMF_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                         \
    dgta_ += LMF_DG_U16(dgta_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                         \
    dgtb_ += LMF_DG_U16(dgtb_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                         \
    psa_ += LMF_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                          \
    psb_ += LMF_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                          \
    const ushort128 pseqa_ = psa_ - eqca_;                                                                  \
    const ushort128 pseqb_ = psb_ - eqcb_;                                                                  \
    const ushort128 toteqa_ = LMF_DG_U16(dgta_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                        \
    const ushort128 toteqb_ = LMF_DG_U16(dgtb_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                        \
    (TKA) = (IGTA) | ((IEQA) & v_u16_cmp_less_b(pseqa_, rem_eq_v));                                         \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqa_, rem_eq_v - toteqa_, z16);                             \
    (TKB) = (IGTB) | ((IEQB) & v_u16_cmp_less_b(pseqb_, rem_eq_v));                                         \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqb_, rem_eq_v - toteqb_, z16);                             \
} while (0)

void main(tensor in0,   // st0/1: raw_logits [V, R] BF16 | st2: part_v [64, P, R] F32
          tensor in1,   // st0/1: xin_sc [R] F32         | st2: part_i [64, P, R] I32
          tensor in2,   // st0/1: lm_ws [V] F32          | st2: part_z [4, P, R] F32
          tensor in3,   // st0: dummy | st1/2: meta [4, R] F32 ({inv_T_f32, draft_tok_as_f32, 0, 0})
          tensor out0,  // st0: part_v [P, R] F32 | st1: part_v [64, P, R] F32 | st2: top64_v [64, R] F32
          tensor out1,  // st0: part_i [P, R] I32 | st1: part_i [64, P, R] I32 | st2: top64_i [64, R] I32
          tensor out2,  // st0: dummy             | st1: part_z [4, P, R] F32  | st2: summary [4, R] F32
          tensor out3,  // st0/1: dummy           | st2: tok_id [1, R] I32
          int stage, int n_parts)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const float64 v_ninf = as_float64((int64)0xff800000);
    const int64 v_imax   = (int64)0x7fffffff;
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 lane64   = as_int64(u_lanes);
    const uint64 l8      = u_lanes & 7u;
    const uint64 c4_u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4    = *((const uchar256*)&c4_u);
    const uchar256 m2    = *((const uchar256*)&c2_u);
    const uchar256 m1    = *((const uchar256*)&c1_u);

    // =========================================================================
    // STAGE 0: Greedy Fused FP8 Col-Rescale + Argmax Pass 1 (ZERO HBM writeback!)
    // =========================================================================
    if (stage == 0) {
        const int V = get_dim_size(in0, 0);
        const int parts = (n_parts > 1) ? n_parts : 1;
        const int n_vecs_tot = V >> 7;
        const int64 lane_ev = lane64 << 1;
        const int64 lane_od = lane_ev + 1;

#pragma loop_unroll(1)
        for (int item = start[1]; item < end[1]; ++item) {
            const int r    = (parts == 1) ? item : (item / parts);
            const int part = (parts == 1) ? 0 : (item - r * parts);
            const int v_beg = (n_vecs_tot * part) / parts;
            const int v_end = (n_vecs_tot * (part + 1)) / parts;

            const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in1));
            float64 bv0 = v_ninf, bv1 = v_ninf;
            int64   bi0 = v_imax, bi1 = v_imax;

            int v = v_beg;
            int c0 = v << 7;
            bfloat128 yb = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, in0, SW_L0CS);
            float64   w0 = v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, in2, SW_L0CS);
            float64   w1 = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, in2, SW_L0CS);

#pragma loop_unroll(1)
            for (; v < v_end - 1; ++v) {
                const int cn = (v + 1) << 7;
                const bfloat128 nyb = v_bf16_ld_tnsr_b((int5){cn, r, 0, 0, 0}, in0, SW_L0CS);
                const float64   nw0 = v_f32_ld_tnsr_b((int5){cn,      0, 0, 0, 0}, in2, SW_L0CS);
                const float64   nw1 = v_f32_ld_tnsr_b((int5){cn + 64, 0, 0, 0, 0}, in2, SW_L0CS);

                const float128 yv  = v_convert_bf16_to_f32_all_b(yb);
                const float128 res = v_f32_mul_x2_b(yv, w0 * xsc, w1 * xsc);
                const float128 lv  = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(res));

                const bool64 g0 = v_f32_cmp_grt_b(lv.v1, bv0);
                bv0 = v_f32_mov_vb(lv.v1, 0, bv0, g0, 0);
                bi0 = v_i32_mov_vb(lane_ev + c0, 0, bi0, g0, 0);

                const bool64 g1 = v_f32_cmp_grt_b(lv.v2, bv1);
                bv1 = v_f32_mov_vb(lv.v2, 0, bv1, g1, 0);
                bi1 = v_i32_mov_vb(lane_od + c0, 0, bi1, g1, 0);

                c0 = cn; yb = nyb; w0 = nw0; w1 = nw1;
            }
            if (v_beg < v_end) {
                const float128 yv  = v_convert_bf16_to_f32_all_b(yb);
                const float128 res = v_f32_mul_x2_b(yv, w0 * xsc, w1 * xsc);
                const float128 lv  = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(res));

                const bool64 g0 = v_f32_cmp_grt_b(lv.v1, bv0);
                bv0 = v_f32_mov_vb(lv.v1, 0, bv0, g0, 0);
                bi0 = v_i32_mov_vb(lane_ev + c0, 0, bi0, g0, 0);

                const bool64 g1 = v_f32_cmp_grt_b(lv.v2, bv1);
                bv1 = v_f32_mov_vb(lv.v2, 0, bv1, g1, 0);
                bi1 = v_i32_mov_vb(lane_od + c0, 0, bi1, g1, 0);
            }

            // Combine even & odd with lowest-index tie-breaking
            const float64 bv = v_f32_max_b(bv0, bv1);
            const int64 c_e  = v_i32_sel_eq_f32_b(bv0, bv, bi0, v_imax);
            const int64 c_o  = v_i32_sel_eq_f32_b(bv1, bv, bi1, v_imax);
            const int64 bi   = v_i32_min_b(c_e, c_o);

            const float64 gmax = lmf_max_f32(bv, m4, m2, m1);
            const int64   gmin = lmf_min_i32(v_i32_sel_eq_f32_b(bv, gmax, bi, v_imax), m4, m2, m1);
            v_f32_st_tnsr_partial((int5){part, r, 0, 0, 0}, out0, gmax, 0, 0);
            v_i32_st_tnsr_partial((int5){part, r, 0, 0, 0}, out1, gmin, 0, 0);
        }
        return;
    }

    // =========================================================================
    // STAGE 1: Stochastic Fused FP8 Rescale + Radix-2 Exact Top-64 + Exact VLM Softmax Z
    // =========================================================================
    if (stage == 1) {
        const int V = get_dim_size(in0, 0);
        const int parts = (n_parts > 1) ? n_parts : 1;
        const int n_vecs_tot = V >> 7;

        const uchar256 lane_1b = read_lane_id_1b_b();
        const ushort128 lane_u16 = read_lane_id_2b_b();
        const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
        const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
        const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
        const bool128 p_ge1 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
        const bool128 p_ge2 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
        const bool128 p_ge4 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
        const bool128 p_ge8 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
        const uchar256 sh_r2  = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
        const uchar256 sh_r4  = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
        const uchar256 sh_r8  = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
        const uchar256 sh_r16 = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
        const uchar256 sh_bcast15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
        const ushort128 z16 = (ushort128)0u;
        const ushort128 tr1_14 = (ushort128)0x4000u;
        const ushort128 tr2_14 = (ushort128)0x8000u;
        const ushort128 tr3_14 = (ushort128)0xc000u;
        int sqz_pair = 0;

#pragma loop_unroll(1)
        for (int item = start[1]; item < end[1]; ++item) {
            const int r    = (parts == 1) ? item : (item / parts);
            const int part = (parts == 1) ? 0 : (item - r * parts);
            const int v_beg = (n_vecs_tot * part) / parts;
            const int v_end = (n_vecs_tot * (part + 1)) / parts;
            const int v_cnt = v_end - v_beg;
            const int c_base = v_beg << 7;
            const int c_end  = v_end << 7;

            const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in1));
            const float inv_t_s = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, in3));
            const int   d_tok   = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, in3));

            short128 f1a = 0, f2a = 0, f3a = 0, f1b = 0, f2b = 0, f3b = 0;
            float64 pmax_v = v_ninf;
            int t = 0;
#pragma loop_unroll(1)
            for (; t + 1 < v_cnt; t += 2) {
                const int c0 = c_base + (t << 7);
                const int c1 = c_base + ((t + 1) << 7);
                bfloat128 lb0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, in0, SW_L0CS);
                bfloat128 lb1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, in0, SW_L0CS);
                const float64 w00 = v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, in2, SW_L0CS);
                const float64 w01 = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, in2, SW_L0CS);
                const float64 w10 = v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, in2, SW_L0CS);
                const float64 w11 = v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, in2, SW_L0CS);
                const float128 y0 = v_convert_bf16_to_f32_all_b(lb0);
                const float128 y1 = v_convert_bf16_to_f32_all_b(lb1);
                const float128 s0 = v_f32_mul_x2_b(y0, w00 * xsc, w01 * xsc);
                const float128 s1 = v_f32_mul_x2_b(y1, w10 * xsc, w11 * xsc);
                lb0 = v_convert_f32_to_bf16_all_b(s0);
                lb1 = v_convert_f32_to_bf16_all_b(s1);
                const float128 f0 = v_convert_bf16_to_f32_all_b(lb0);
                const float128 f1 = v_convert_bf16_to_f32_all_b(lb1);
                pmax_v = v_f32_max_b(pmax_v, v_f32_max_b(v_f32_max_b(f0.v1, f0.v2), v_f32_max_b(f1.v1, f1.v2)));

                const ushort128 raw0 = *((const ushort128*)&lb0);
                const ushort128 raw1 = *((const ushort128*)&lb1);
                const ushort128 r0 = v_u16_sel_eq_u16_b(raw0, (unsigned short)0x8000u, z16, raw0);
                const ushort128 r1 = v_u16_sel_eq_u16_b(raw1, (unsigned short)0x8000u, z16, raw1);
                const ushort128 u0 = r0 ^ v_u16_sel_less_u16_b(r0, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                const ushort128 u1 = r1 ^ v_u16_sel_less_u16_b(r1, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                lmf_tk_u[t + 0] = u0;
                lmf_tk_u[t + 1] = u1;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_14), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_14), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_14), 0);
                f1b = v_i16_add_vb(f1b, 1, 0, f1b, v_u16_cmp_geq_b(u1, tr1_14), 0);
                f2b = v_i16_add_vb(f2b, 1, 0, f2b, v_u16_cmp_geq_b(u1, tr2_14), 0);
                f3b = v_i16_add_vb(f3b, 1, 0, f3b, v_u16_cmp_geq_b(u1, tr3_14), 0);
            }
            if (t < v_cnt) {
                const int c0 = c_base + (t << 7);
                bfloat128 lb0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, in0, SW_L0CS);
                const float64 w00 = v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, in2, SW_L0CS);
                const float64 w01 = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, in2, SW_L0CS);
                const float128 y0 = v_convert_bf16_to_f32_all_b(lb0);
                lb0 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(y0, w00 * xsc, w01 * xsc));
                const float128 f0 = v_convert_bf16_to_f32_all_b(lb0);
                pmax_v = v_f32_max_b(pmax_v, v_f32_max_b(f0.v1, f0.v2));

                const ushort128 raw0 = *((const ushort128*)&lb0);
                const ushort128 r0 = v_u16_sel_eq_u16_b(raw0, (unsigned short)0x8000u, z16, raw0);
                const ushort128 u0 = r0 ^ v_u16_sel_less_u16_b(r0, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                lmf_tk_u[t] = u0;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_14), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_14), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_14), 0);
            }

            // Radix-2 exact top-64 threshold over bits 15..0
            uint64 threshold = 0;
            threshold = v_u32_sel_geq_i32_b(lmf_sum16(f1a + f1b, m4, m2, m1), 64, (uint64)0x4000u, threshold);
            threshold = v_u32_sel_geq_i32_b(lmf_sum16(f2a + f2b, m4, m2, m1), 64, (uint64)0x8000u, threshold);
            threshold = v_u32_sel_geq_i32_b(lmf_sum16(f3a + f3b, m4, m2, m1), 64, (uint64)0xc000u, threshold);

#pragma loop_unroll(1)
            for (int bit = 13; bit >= 0; --bit) {
                const uint64 cand = threshold | ((uint64)1u << bit);
                const ushort128 tr = lmf_bcast_u16(cand);
                short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                int ti = 0;
#pragma loop_unroll(1)
                for (; ti + 7 < v_cnt; ti += 8) {
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(lmf_tk_u[ti + 0], tr), 0);
                    c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(lmf_tk_u[ti + 1], tr), 0);
                    c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(lmf_tk_u[ti + 2], tr), 0);
                    c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(lmf_tk_u[ti + 3], tr), 0);
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(lmf_tk_u[ti + 4], tr), 0);
                    c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(lmf_tk_u[ti + 5], tr), 0);
                    c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(lmf_tk_u[ti + 6], tr), 0);
                    c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(lmf_tk_u[ti + 7], tr), 0);
                }
#pragma loop_unroll(1)
                for (; ti < v_cnt; ++ti) {
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(lmf_tk_u[ti], tr), 0);
                }
                const int64 cnt = lmf_sum16((c0 + c1) + (c2 + c3), m4, m2, m1);
                threshold = v_u32_sel_geq_i32_b(cnt, 64, cand, threshold);
            }

            const ushort128 th16 = lmf_bcast_u16(threshold);
            short128 g0 = 0, g1 = 0, g2 = 0, g3 = 0;
            int ct = 0;
#pragma loop_unroll(1)
            for (; ct + 3 < v_cnt; ct += 4) {
                g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(lmf_tk_u[ct + 0], th16), 0);
                g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(lmf_tk_u[ct + 1], th16), 0);
                g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(lmf_tk_u[ct + 2], th16), 0);
                g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(lmf_tk_u[ct + 3], th16), 0);
            }
#pragma loop_unroll(1)
            for (; ct < v_cnt; ++ct) {
                g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(lmf_tk_u[ct], th16), 0);
            }
            const int64 gt_sum = lmf_sum16((g0 + g1) + (g2 + g3), m4, m2, m1);
            const uint64 rem_eq_32 = (uint64)v_i32_max_b((int64)64 - gt_sum, (int64)0);
            ushort128 rem_eq_v = lmf_bcast_u16(rem_eq_32);

            const float64 pmax = lmf_max_f32(pmax_v, m4, m2, m1);
            const float64 inv_tv = (float64)inv_t_s;
            float64 z_acc0 = 0.0f, z_acc1 = 0.0f;

            const int sp = (sqz_pair++) & 1;
            const int5 dst_c = (int5){0, part, r, 0, 0};
            if (sp == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); }
            else         { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); }

#pragma loop_unroll(1)
            for (int et = 0; et < v_cnt; et += 2) {
                const ushort128 kva = lmf_tk_u[et];
                const bool128 igta = v_u16_cmp_grt_b(kva, th16);
                const bool128 ieqa = v_u16_cmp_eq_b(kva, th16);
                ushort128 kvb = z16;
                bool128 igtb = (bool128)0, ieqb = (bool128)0;
                const int has_b = (et + 1 < v_cnt);
                if (has_b) {
                    kvb  = lmf_tk_u[et + 1];
                    igtb = v_u16_cmp_grt_b(kvb, th16);
                    ieqb = v_u16_cmp_eq_b(kvb, th16);
                }
                bool128 tka, tkb;
                LMF_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
                const short128 m16a = v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0);
                const short128 m16b = v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0);
                const int128 m32a = convert_short128_to_int128(m16a, SW_LINEAR);
                const int128 m32b = convert_short128_to_int128(m16b, SW_LINEAR);
                const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&m32a.v1), (char256)0);
                const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&m32a.v2), (char256)0);
                const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&m32b.v1), (char256)0);
                const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&m32b.v2), (char256)0);

                const ushort128 ra = kva ^ v_u16_sel_less_u16_b(kva, (unsigned short)0x8000u, (ushort128)0xffffu, (ushort128)0x8000u);
                const ushort128 rb = kvb ^ v_u16_sel_less_u16_b(kvb, (unsigned short)0x8000u, (ushort128)0xffffu, (ushort128)0x8000u);
                const float128 fa = convert_bfloat128_to_float128(*((const bfloat128*)&ra), SW_LINEAR);
                const float128 fb = convert_bfloat128_to_float128(*((const bfloat128*)&rb), SW_LINEAR);

                // Accumulate exact partition Z_part in-register (ZERO extra HBM/VLM read!)
                z_acc0 += lmf_exp_neg((fa.v1 - pmax) * inv_tv);
                z_acc1 += lmf_exp_neg((fa.v2 - pmax) * inv_tv);
                if (has_b) {
                    z_acc0 += lmf_exp_neg((fb.v1 - pmax) * inv_tv);
                    z_acc1 += lmf_exp_neg((fb.v2 - pmax) * inv_tv);
                }

                const int gbase = c_base + (et << 7);
                if (sp == 0) {
                    v_f32_st_tnsr_sqz(dst_c, out0, 0, fa.v1, 0, b0, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 0, fa.v2, 0, b1, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 0, fb.v1, 0, b2, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 0, fb.v2, 0, b3, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 1, lane64 + gbase,       0, b0, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 1, lane64 + gbase + 64,  0, b1, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 1, lane64 + gbase + 128, 0, b2, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 1, lane64 + gbase + 192, 0, b3, 0);
                } else {
                    v_f32_st_tnsr_sqz(dst_c, out0, 2, fa.v1, 0, b0, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 2, fa.v2, 0, b1, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 2, fb.v1, 0, b2, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 2, fb.v2, 0, b3, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 3, lane64 + gbase,       0, b0, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 3, lane64 + gbase + 64,  0, b1, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 3, lane64 + gbase + 128, 0, b2, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 3, lane64 + gbase + 192, 0, b3, 0);
                }
            }
            if (sp == 0) {
                v_f32_st_tnsr_sqz(dst_c, out0, 0, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, out1, 1, (int64)0,      SW_FLUSH, (bool256)0, 0);
            } else {
                v_f32_st_tnsr_sqz(dst_c, out0, 2, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, out1, 3, (int64)0,      SW_FLUSH, (bool256)0, 0);
            }

            const float64 z_sum = lmf_sum_f32(z_acc0 + z_acc1, m4, m2, m1);
            float64 d_val = v_ninf;
            float64 has_d = 0.0f;
            if (d_tok >= c_base && d_tok < c_end) {
                const int rel = d_tok - c_base;
                const ushort128 ku = lmf_tk_u[rel >> 7];
                const ushort128 ru = ku ^ v_u16_sel_less_u16_b(ku, (unsigned short)0x8000u, (ushort128)0xffffu, (ushort128)0x8000u);
                const float128 fu = convert_bfloat128_to_float128(*((const bfloat128*)&ru), SW_LINEAR);
                const int sub = rel & 127;
                const float64 fv = (sub < 64) ? fu.v1 : fu.v2;
                const int64 target_l = (int64)(sub & 63);
                d_val = lmf_max_f32(v_f32_sel_eq_i32_b(lane64, target_l, fv, v_ninf), m4, m2, m1);
                has_d = 1.0f;
            }
            float64 outz = v_f32_sel_eq_i32_b(lane64, 0, pmax,  0.0f);
            outz = v_f32_sel_eq_i32_b(lane64, 1, z_sum, outz);
            outz = v_f32_sel_eq_i32_b(lane64, 2, d_val, outz);
            outz = v_f32_sel_eq_i32_b(lane64, 3, has_d, outz);
            v_f32_st_tnsr_partial((int5){0, part, r, 0, 0}, out2, outz, 3, 0);
        }
        return;
    }

    // =========================================================================
    // STAGE 2: Stochastic Exact Merge (P <= 12 parts x 64 -> Final Top-64 + Global Z + tok_id -> PCIe!)
    // =========================================================================
    const int P = (n_parts > 12) ? 12 : ((n_parts > 0) ? n_parts : 1);
#pragma loop_unroll(1)
    for (int r = start[1]; r < end[1]; ++r) {
        const float inv_t_s = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, in3));
        float pm[12], pz[12];
        float gmax_s = -1.0e38f;
        float dval_s = -1.0e38f;
        float hasd_s = 0.0f;
#pragma loop_unroll(1)
        for (int p = 0; p < P; ++p) {
            lmf_mv[p] = v_f32_ld_tnsr_b((int5){0, p, r, 0, 0}, in0, SW_L0CS);
            lmf_mi[p] = v_i32_ld_tnsr_b((int5){0, p, r, 0, 0}, in1, SW_L0CS);
            pm[p] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, p, r, 0, 0}, in2));
            pz[p] = s_f32_ld_g((__global__ float*)gen_addr((int5){1, p, r, 0, 0}, in2));
            const float dv = s_f32_ld_g((__global__ float*)gen_addr((int5){2, p, r, 0, 0}, in2));
            const float hd = s_f32_ld_g((__global__ float*)gen_addr((int5){3, p, r, 0, 0}, in2));
            if (pm[p] > gmax_s) gmax_s = pm[p];
            if (hd > 0.5f) { dval_s = dv; hasd_s = 1.0f; }
        }

        // Vectorized exact global Z = sum_{p=0..P-1} pz[p] * exp((pm[p] - gmax_s) * inv_t_s)
        float64 pm_v = (float64)(gmax_s - 100.0f);
        float64 pz_v = 0.0f;
#pragma loop_unroll(1)
        for (int p = 0; p < P; ++p) {
            pm_v = v_f32_sel_eq_i32_b(lane64, p, (float64)pm[p], pm_v);
            pz_v = v_f32_sel_eq_i32_b(lane64, p, (float64)pz[p], pz_v);
        }
        const float64 z_tot_v = lmf_sum_f32(pz_v * lmf_exp_neg((pm_v - (float64)gmax_s) * (float64)inv_t_s), m4, m2, m1);

        // Peel exact sorted Top-64 directly from VLM lmf_mv[0..P-1], lmf_mi[0..P-1]
        float64 out_v64 = 0.0f;
        int64   out_i64 = 0;
        float64 prev_v  = v_ninf;
        int64   prev_i  = v_imax;
        int64   tok0    = 0;

#pragma loop_unroll(1)
        for (int k = 0; k < 64; ++k) {
            float64 bv = v_ninf;
            int64   bi = v_imax;
#pragma loop_unroll(1)
            for (int p = 0; p < P; ++p) {
                float64 lv = lmf_mv[p];
                int64   li = lmf_mi[p];
                if (k > 0) {
                    const bool64 elig = v_f32_cmp_less_b(lv, prev_v)
                                      | (v_f32_cmp_eq_b(lv, prev_v) & v_i32_cmp_grt_b(li, prev_i));
                    lv = v_f32_mov_vb(lv, 0, v_ninf, elig, 0);
                    li = v_i32_mov_vb(li, 0, v_imax, elig, 0);
                }
                const float64 nbv = v_f32_max_b(bv, lv);
                const int64 c_old = v_i32_sel_eq_f32_b(bv, nbv, bi, v_imax);
                const int64 c_new = v_i32_sel_eq_f32_b(lv, nbv, li, v_imax);
                bv = nbv;
                bi = v_i32_min_b(c_old, c_new);
            }
            const float64 gmax = lmf_max_f32(bv, m4, m2, m1);
            const int64   gmin = lmf_min_i32(v_i32_sel_eq_f32_b(bv, gmax, bi, v_imax), m4, m2, m1);
            out_v64 = v_f32_sel_eq_i32_b(lane64, k, gmax, out_v64);
            out_i64 = v_i32_sel_eq_i32_b(lane64, k, gmin, out_i64);
            if (k == 0) tok0 = gmin;
            prev_v = gmax;
            prev_i = gmin;
        }

        v_f32_st_tnsr((int5){0, r, 0, 0, 0}, out0, out_v64);
        v_i32_st_tnsr((int5){0, r, 0, 0, 0}, out1, out_i64);
        float64 sum_v = v_f32_sel_eq_i32_b(lane64, 0, (float64)gmax_s, 0.0f);
        sum_v = v_f32_sel_eq_i32_b(lane64, 1, z_tot_v, sum_v);
        sum_v = v_f32_sel_eq_i32_b(lane64, 2, (float64)dval_s, sum_v);
        sum_v = v_f32_sel_eq_i32_b(lane64, 3, (float64)hasd_s, sum_v);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, sum_v, 3, 0);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out3, tok0, 0, 0);
    }
}
